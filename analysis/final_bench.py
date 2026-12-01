"""Reproduzierbarer Laufzeit- und Speicherbenchmark der finalen Modelle.

Reale Laufzeit und Speicher sind die **primaeren** praktischen Effizienzmasse;
``analytic_conv_linear_macs`` ist nur eine ergaenzende theoretische Groesse.

Je Modell x Datensatz (Eingangsform und Klassenzahl des Datensatzes) und je Modus:

    inference_fp32   model.eval(), no_grad, float32  (so wird evaluiert)
    inference_bf16   dasselbe unter bfloat16-Autocast
    train_bf16       ein vollstaendiger Optimierer-Schritt wie im Training:
                     Autocast bf16, Backward, GradScaler, Clipping, AdamW-Step

Batchgroessen 1 und 64.  Messung: Aufwaermen, dann jede Wiederholung einzeln mit
CUDA-Events (``torch.cuda.synchronize`` davor und danach); drei Runden, in denen die
Modelle verschraenkt drankommen, damit Drift nicht ein Modell allein trifft.
Ausgegeben: Median und IQR (ms je Batch), ms je Bild, Bilder je Sekunde, Peak-Speicher
ueber dem Grundbedarf des Modells (``reset_peak_memory_stats``).  Zusaetzlich
``profiled_supported_flops`` aus ``torch.utils.flop_counter`` -- der Profiler kennt
nicht alle elementweisen Operationen, die Zahl ist also eine Untergrenze.

Eingaben sind Zufallstensoren der richtigen Form: keines der Modelle hat
datenabhaengigen Kontrollfluss, die Laufzeit haengt also nicht von den Werten ab.

    python analysis/final_bench.py            # GPU noetig
"""
from __future__ import annotations

import sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from paths import RESULTS  # noqa: E402
from train import DATASETS  # noqa: E402

REPS = {1: 200, 64: 100}
WARMUP = 25
ROUNDS = 3
MODES = ("inference_fp32", "inference_bf16", "train_bf16")


def make(key, ds_name, device):
    spec = DATASETS[ds_name]
    ds = dict(channels=spec["channels"], classes=spec["classes"], size=spec["size"])
    torch.manual_seed(0)
    model, _ = FT.build_model(key, ds, 1, device)
    return model, ds


def measure(model, ds, mode, bs, device):
    x = torch.randn(bs, ds["channels"], ds["size"], ds["size"], device=device)
    y = torch.randint(0, ds["classes"], (bs,), device=device)
    if mode.startswith("train"):
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda")

        def fn():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x)["class_logits"].float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
    else:
        model.eval()
        amp = mode.endswith("bf16")

        def fn():
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                model(x)
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(REPS[bs]):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record(); fn(); b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    peak = torch.cuda.max_memory_allocated() - base
    return np.array(ts), int(peak)


def flops(model, ds, device):
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randn(1, ds["channels"], ds["size"], ds["size"], device=device)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model.eval()(x)
    return int(fc.get_total_flops())


def main(models=None):
    """``models=None``: die acht v1-Modelle; die Erweiterung misst alle Modelle in EINEM Job."""
    models = list(models or FP.MODELS)
    ext = any(k not in FP.MODELS for k in models)
    if not torch.cuda.is_available():
        print("GPU noetig"); return 1
    dev = "cuda"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    env = FT.environment(dev)
    print(f"{env['gpu_name']} | torch {env['torch']} | Knoten {env['hostname']}")
    raw = {}
    for rnd in range(ROUNDS):
        for ds_name in FP.DATASETS:
            for key in models:
                model, ds = make(key, ds_name, dev)
                for mode in MODES:
                    for bs in (1, 64):
                        r = measure(model, ds, mode, bs, dev)
                        if r is None:
                            continue
                        raw.setdefault((key, ds_name, mode, bs), []).append(r)
                del model; torch.cuda.empty_cache()
        print(f"  Runde {rnd + 1}/{ROUNDS} fertig", flush=True)
    rows = []
    for (key, ds_name, mode, bs), rs in raw.items():
        ts = np.concatenate([r[0] for r in rs])
        rmed = [float(np.median(r[0])) for r in rs]
        med = float(np.median(rmed))
        q75, q25 = np.percentile(ts, [75, 25])
        model, ds = make(key, ds_name, dev)
        rows.append(dict(model_key=key, dataset=ds_name, mode=mode, batch_size=bs,
                         amp=("bfloat16" if mode.endswith("bf16") else "float32"),
                         median_ms=med, round_medians_ms=rmed, iqr_ms=float(q75 - q25),
                         ms_per_sample=med / bs, samples_per_s=1000.0 * bs / med,
                         peak_mem_bytes=max(r[1] for r in rs), reps=REPS[bs], rounds=len(rs),
                         warmup=WARMUP,
                         params=FT.param_counts(model)["allocated_trainable"],
                         analytic_conv_linear_macs=FT.analytic_conv_linear_macs(
                             model, torch.randn(1, ds["channels"], ds["size"], ds["size"], device=dev))["total"],
                         profiled_supported_flops_fwd=flops(model, ds, dev)))
        del model
    out = FP.result_dirs(RESULTS)["bench"] / \
        f"bench_{(env['gpu_name'] or 'gpu').replace(' ', '_')}_{env['slurm']['job_id'] or FT.utc_now().replace(':', '')}.json"
    FT.atomic_write_json(out, dict(schema_version=FP.SCHEMA_VERSION, status="complete",
                                   protocol_sha256=FP.ext_protocol_sha256() if ext else FP.protocol_sha256(), created_utc=FT.utc_now(),
                                   environment=env, reps=REPS, warmup=WARMUP, rounds=ROUNDS,
                                   note="Zufallseingaben gleicher Form; BatchNorm im Training auch bei bs=1 definiert (Statistik ueber N*H*W)",
                                   rows=rows))
    for r in sorted(rows, key=lambda r: (r["dataset"], r["mode"], r["batch_size"], r["model_key"])):
        if r["dataset"] == FP.DEV_DATASET:
            print(f"  {r['mode']:15} bs{r['batch_size']:<3} {r['model_key']:12} {r['median_ms']:8.3f} ms "
                  f"(IQR {r['iqr_ms']:.3f})  {r['samples_per_s']:10.0f} Bilder/s  "
                  f"Peak {r['peak_mem_bytes'] / 2**20:7.1f} MiB")
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

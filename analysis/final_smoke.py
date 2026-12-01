"""Smoke-Test der finalen Pipeline auf echten Daten -- vor jedem Clusterstart.

    python analysis/final_smoke.py --device cpu            # lokal, ~5 min
    sbatch ... scripts/slurm_horn.sh analysis/final_smoke.py --device cuda --timing

Je Modell x Datensatz ein Minilauf (1 Epoche auf einer Teilmenge, ``kind="smoke"``):
Ergebnis-JSON schreiben und wieder einlesen, Checkpoint laden und die Testmetriken
ohne Retraining nachrechnen, Split-Pruefsummen ueber alle Modelle vergleichen.

``--timing`` (nur GPU) misst zusaetzlich eine volle Trainingsepoche und eine
Validierung je Modell x Datensatz auf den kompletten Daten und schaetzt daraus die
Laufzeit eines 40-Epochen-Laufs -- Grundlage des Jobplans.  Nichts davon landet in
den finalen Ergebnissen; alles geht nach ``results/final/smoke/<Zeitstempel>/``.
"""
from __future__ import annotations

import argparse, json, math, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from paths import RESULTS  # noqa: E402
from train import load_dataset  # noqa: E402


def timing(device, out):
    rows = {}
    for ds_name in (FP.DEV_DATASET,):          # andere Datensaetze: nach Trainingsgroesse skaliert
        ds = load_dataset(ds_name, device, with_test=False)
        ntr, bs = len(ds["xtr"]), FP.TRAIN["batch_size"]
        for key in FP.ALL_MODELS:
            torch.manual_seed(0)
            model, _ = FT.build_model(key, ds, 1, device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler("cuda")
            def step(b):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(ds["xtr"][b])["class_logits"].float(), ds["ytr"][b])
                opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            idx = torch.randperm(ntr, device=device)
            model.train()
            for i in range(0, 5 * bs, bs):                      # Aufwaermen
                step(idx[i:i + bs])
            torch.cuda.synchronize(); t = time.perf_counter()
            for i in range(0, ntr, bs):
                step(idx[i:i + bs])
            torch.cuda.synchronize(); ep = time.perf_counter() - t
            t = time.perf_counter()
            FT.eval_split(model, ds["xval"], ds["yval"], ds["classes"], FP.TRAIN["eval_batch_size"])
            ev = time.perf_counter() - t
            est = FP.TRAIN["epochs"] * (ep + ev)
            rows[f"{key}/{ds_name}"] = dict(epoch_s=ep, val_eval_s=ev, est_run_s=est)
            print(f"  {ds_name:12} {key:12} Epoche {ep:7.2f}s  Val {ev:5.2f}s  "
                  f"-> 40 Epochen ~{est / 60:5.1f} min", flush=True)
            del model, opt
        del ds; torch.cuda.empty_cache()
    FT.atomic_write_json(out / "timing.json", dict(gpu=torch.cuda.get_device_name(0),
                                                   utc=FT.utc_now(), rows=rows))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    dev = a.device
    if dev.startswith("cuda") and not torch.cuda.is_available():
        print("FEHLER: keine GPU sichtbar"); return 1
    limit = a.limit or (2048 if dev.startswith("cuda") else 384)
    out = FP.result_dirs(RESULTS)["smoke"] / FT.utc_now().replace(":", "")
    env = FT.environment(dev)
    print(f"Geraet {dev} | {env.get('gpu_name')} | torch {env['torch']} | sklearn {env['sklearn']}")
    print(f"Git {env['git'].get('commit', '?')[:10]} dirty={env['git'].get('dirty')}  -> {out}\n")

    bad, md5 = 0, {}
    # alle Modelle auf den drei v1-Datensaetzen, je Architekturfamilie eines auf den neuen
    cases = [(ds, k) for ds in FP.DATASETS for k in FP.ALL_MODELS] + \
            [(ds, k) for ds in FP.EXT_DATASETS for k in ("ms_dho", "pt_dho", "bn_dho", "tinycnn12")]
    for ds_name, key in cases:
        tag = f"smoke_{key}_{ds_name}"
        spec = FT.RunSpec(tag=tag, kind="smoke", model_key=key, dataset=ds_name, seed=1,
                          lr=FP.ALL_MODELS[key]["lr_grid"][1], out_dir=out, ckpt_dir=out / "ckpt",
                          epochs=1, limit=limit)
        t = time.time()
        st = FT.run_one(spec, device=dev, allow_dirty=True, verbose=False)
        state, r = FT.result_state(out / f"{tag}.json")
        ok = st == "done" and state == "complete"
        msg = ""
        if ok:
            model, meta = FT.load_checkpoint(out / "ckpt" / f"{tag}.pt", device=dev)
            ds = load_dataset(ds_name, dev)
            x, y = ds["xte"][:limit], ds["yte"][:limit]
            re = FT.eval_split(model, x, y, ds["classes"], FP.TRAIN["eval_batch_size"])
            same = abs(re["macro_auroc"] - r["test"]["macro_auroc"]) < 1e-9 and \
                abs(re["accuracy"] - r["test"]["accuracy"]) < 1e-12
            dead = r["model_info"]["grad_audit"]["grad_dead_params"]
            md5.setdefault(ds_name, set()).add(json.dumps(r["dataset"]["split_md5"], sort_keys=True))
            ok = ok and same and not r["training"]["nan_inf_loss_events"]
            msg = (f"test auroc {r['test']['macro_auroc']:.3f}  Checkpoint-Nachrechnung "
                   f"{'identisch' if same else 'ABWEICHEND'}  ohne Gradient {dead}  "
                   f"MD5-Daten {r['dataset'].get('file_md5_matches_medmnist_info')}")
            del ds, model
        print(f"  {'ok ' if ok else 'FEHLER'} {ds_name:12} {key:12} {time.time() - t:5.1f}s  {msg}",
              flush=True)
        bad += not ok
    for ds_name, s in md5.items():
        same = len(s) == 1
        print(f"  {'ok ' if same else 'FEHLER'} {ds_name}: alle Modelle sehen denselben Split")
        bad += not same
    if a.timing and dev.startswith("cuda"):
        print("\n--- Laufzeitmessung auf vollen Daten ---")
        timing(dev, out)
    print("\n" + ("Alles in Ordnung." if not bad else f"{bad} Fehler."))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

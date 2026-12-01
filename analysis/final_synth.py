"""B3 -- Synthetischer Frequenztest mit Conv1D-Skalierungskurve (finales Protokoll).

Aufgabe wie in E24 (``exp_synth_frequency.make_data``): 8 Klassen, Klasse k <=>
Frequenzband k, Phase/Amplitude/Rauschen zufaellig und klassenunabhaengig, T = 64.

Vorab festgelegt (siehe ``FINAL_PROTOKOLL.md``, Abschnitt B3):

* Daten: Training 20.000 (Seed 0), **Validierung 4.000 (Seed 2, neu)**, Test 4.000
  (Seed 1, identisch mit E24).  Fuer alle Modelle dieselben Sequenzen.
* Modelle: HORN ``dho`` / ``inertia`` / ``leaky`` (je 1.480 Parameter) und Conv1D in
  sechs Breiten, **allein nach Parameterzahl** gewaehlt: Ziel 1.500 / 3.000 / 6.000 /
  12.000 / 25.000 / 53.064  ->  Breite 5 / 7 / 10 / 15 / 22 / 32.
* Training: 30 Epochen, Batch 1.024, AdamW (wd 1e-4), Cosine je Epoche, Clipping 1,0,
  float32 -- wie E24.
* LR je Modell aus {1e-3, 3e-3, 1e-2, 3e-2}, Development-Seed 0, nur Validierung.
* Checkpoint: beste **Validierungs-Accuracy** (Klassen balanciert, Accuracy ist hier
  der Endpunkt), frueheste Epoche bei Gleichstand.
* Final: Seeds 1-5, Test erst am Ende.

    python analysis/final_synth.py plan
    python analysis/final_synth.py run hp <task>      # task = Modellindex
    python analysis/final_synth.py run main <task>
"""
from __future__ import annotations

import json, math, sys, time, uuid
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from exp_synth_frequency import Conv1D, SeqModel, make_data  # noqa: E402
from metrics import classification_metrics  # noqa: E402
from paths import RESULTS  # noqa: E402
from train import set_seed  # noqa: E402

SYNTH = dict(n_train=20000, n_val=4000, n_test=4000, seed_train=0, seed_val=2, seed_test=1,
             T=64, n_classes=8, epochs=30, batch_size=1024, optimizer="AdamW",
             weight_decay=1e-4, schedule="CosineAnnealingLR je Epoche", grad_clip=1.0,
             dtype="float32", checkpoint_metric="val_accuracy", lr_grid=(1e-3, 3e-3, 1e-2, 3e-2),
             dev_seed=0, seeds=(1, 2, 3, 4, 5))
CONV_WIDTHS = {1500: 5, 3000: 7, 6000: 10, 12000: 15, 25000: 22, 53064: 32}
MODELS = {"horn_dho": dict(kind="seq", cell="dho"),
          "horn_inertia": dict(kind="seq", cell="inertia"),
          "horn_leaky": dict(kind="seq", cell="leaky")}
MODELS.update({f"conv1d_w{w}": dict(kind="conv1d", width=w, target_params=t)
               for t, w in CONV_WIDTHS.items()})
KEYS = list(MODELS)
DIRS = FP.result_dirs(RESULTS)["synth"]


def build(key, seed):
    m = MODELS[key]
    if m["kind"] == "seq":
        return SeqModel(n_nodes=32, n_classes=SYNTH["n_classes"], cell=m["cell"], readout="last",
                        seed=seed)
    return Conv1D(n_classes=SYNTH["n_classes"], width=m["width"])


_DATA = {}


def data(device):
    if device not in _DATA:
        S = SYNTH
        tr = make_data(S["n_train"], T=S["T"], n_classes=S["n_classes"], seed=S["seed_train"])
        va = make_data(S["n_val"], T=S["T"], n_classes=S["n_classes"], seed=S["seed_val"])
        te = make_data(S["n_test"], T=S["T"], n_classes=S["n_classes"], seed=S["seed_test"])
        md5 = {n: FT.hashlib.md5(d[0].numpy().tobytes() + d[1].numpy().tobytes()).hexdigest()
               for n, d in (("train", tr), ("val", va), ("test", te))}
        _DATA[device] = dict(xtr=tr[0].to(device), ytr=tr[1].to(device), xval=va[0].to(device),
                             yval=va[1].to(device), xte=te[0].to(device), yte=te[1].to(device),
                             md5=md5)
    return _DATA[device]


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    lg = torch.cat([model(x[i:i + 2048]).float().cpu() for i in range(0, len(x), 2048)])
    return classification_metrics(y.cpu().numpy(), lg.double().numpy(), SYNTH["n_classes"])


def train_one(tag, kind, key, seed, lr, out_dir, device):
    path = Path(out_dir) / f"{tag}.json"
    st, _ = FT.result_state(path)
    if st == "complete":
        print(f"  [skip] {tag}", flush=True); return "skipped"
    if st == "incomplete":
        FT.quarantine(path)
    lock = FT.acquire_lock(path)
    if lock is None:
        print(f"  [lock] {tag}", flush=True); return "locked"
    try:
        gi = FT.git_info()
        if gi.get("dirty"):
            raise RuntimeError("Arbeitsbaum nicht sauber")
        S = SYNTH
        set_seed(seed)
        d = data(device)
        model = build(key, seed).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=S["weight_decay"])
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=S["epochs"])
        g = torch.Generator(device=device); g.manual_seed(seed)
        n = len(d["xtr"])
        hist, best, best_state, best_ep = [], -1.0, None, None
        t0, train_t = time.time(), 0.0
        for ep in range(S["epochs"]):
            model.train()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            ts = time.perf_counter()
            idx = torch.randperm(n, device=device, generator=g)
            for i in range(0, n, S["batch_size"]):
                b = idx[i:i + S["batch_size"]]
                loss = F.cross_entropy(model(d["xtr"][b]), d["ytr"][b])
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), S["grad_clip"]); opt.step()
            sch.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            train_t += time.perf_counter() - ts
            vm = evaluate(model, d["xval"], d["yval"])
            hist.append(dict(epoch=ep + 1, val=vm, wall_s=time.time() - t0))
            if vm["accuracy"] > best:
                best, best_ep = vm["accuracy"], ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        res = dict(schema_version=FP.SCHEMA_VERSION, protocol_version=FP.PROTOCOL_VERSION,
                   protocol_sha256=FP.protocol_sha256(), status="complete", run_id=uuid.uuid4().hex,
                   tag=tag, kind=kind, created_utc=FT.utc_now(),
                   config=dict(model_key=key, model=MODELS[key], seed=seed, lr=lr, synth=SYNTH),
                   dataset=dict(name="synth_frequency", split_md5=d["md5"],
                                sizes=dict(train=S["n_train"], val=S["n_val"], test=S["n_test"])),
                   environment=FT.environment(device),
                   model_info=dict(params=FT.param_counts(model)),
                   training=dict(train_time_s=train_t, wall_s=time.time() - t0),
                   history=hist, best=dict(epoch=best_ep, val=hist[best_ep - 1]["val"],
                                           metric="val_accuracy"))
        if kind == "main":
            res["test"] = evaluate(model, d["xte"], d["yte"])
        FT.write_new_result(path, res)
        print(f"  [done] {tag}  val {best:.4f}" + (f"  test {res['test']['accuracy']:.4f}"
                                                   if kind == "main" else ""), flush=True)
        return "done"
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"  [ERR ] {tag}: {e}\n{tb}", flush=True)
        FT.atomic_write_json(Path(out_dir) / f"{tag}.failed-{FT.utc_now().replace(':', '')}.json",
                             dict(status="failed", tag=tag, error=str(e), traceback=tb))
        return "failed"
    finally:
        try:
            Path(lock).unlink()
        except OSError:
            pass


def hp_tag(key, lr):
    return f"finalsynthhp_{key}_lr{lr:g}_s{SYNTH['dev_seed']}"


def main_tag(key, seed):
    return f"finalsynth_{key}_s{seed}"


def freeze(key):
    """Waehlt die LR nach Validierungs-Accuracy; schreibt frozen/<key>.json exklusiv."""
    f = DIRS / "frozen" / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    rows = []
    for lr in SYNTH["lr_grid"]:
        st, r = FT.result_state(DIRS / "hp" / f"{hp_tag(key, lr)}.json")
        if st != "complete":
            raise RuntimeError(f"HP-Lauf {hp_tag(key, lr)} fehlt ({st}) -- kein Einfrieren")
        rows.append(dict(lr=lr, val_accuracy=r["best"]["val"]["accuracy"],
                         val_macro_auroc=r["best"]["val"]["macro_auroc"], run_id=r["run_id"]))
    best = sorted(rows, key=lambda r: (-r["val_accuracy"], -r["val_macro_auroc"], r["lr"]))[0]
    obj = dict(model_key=key, lr=best["lr"], grid=rows, rule="beste Validierungs-Accuracy; "
               "Gleichstand: hoehere Val-AUROC, dann kleinere LR",
               at_grid_edge=best["lr"] in (min(SYNTH["lr_grid"]), max(SYNTH["lr_grid"])),
               created_utc=FT.utc_now())
    return exclusive_json(f, obj)


def exclusive_json(path, obj):
    """Schreibt nur, wenn die Datei noch nicht existiert (sicher bei parallelen Tasks)."""
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    return json.loads(path.read_text(encoding="utf-8"))


def run_task(phase, task, device="cuda"):
    key = KEYS[int(task)]
    bad = 0
    if phase == "hp":
        for lr in SYNTH["lr_grid"]:
            bad += train_one(hp_tag(key, lr), "hp", key, SYNTH["dev_seed"], lr, DIRS / "hp",
                             device) == "failed"
    elif phase == "main":
        lr = freeze(key)["lr"]
        for s in SYNTH["seeds"]:
            bad += train_one(main_tag(key, s), "main", key, s, lr, DIRS / "main", device) == "failed"
    else:
        raise ValueError(phase)
    return bad


def plan_rows():
    rows = []
    for i, k in enumerate(KEYS):
        for lr in SYNTH["lr_grid"]:
            rows.append(dict(job="fsyn_hp", phase="synth_hp", task=i, dataset="synth", model=k,
                             seed=SYNTH["dev_seed"], lr=f"{lr:g}", depends_on="—", priority="B",
                             est_min=0.5, result=f"results/final/synth/hp/{hp_tag(k, lr)}.json",
                             checkpoint="—"))
        for s in SYNTH["seeds"]:
            rows.append(dict(job=f"fsyn_{k}", phase="synth_main", task=i, dataset="synth", model=k,
                             seed=s, lr="gefroren (Val-Acc)", depends_on=f"fsyn_hp[{i}]",
                             priority="B", est_min=0.5,
                             result=f"results/final/synth/main/{main_tag(k, s)}.json",
                             checkpoint="—"))
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["plan"]:
        for k in KEYS:
            print(k, sum(p.numel() for p in build(k, 0).parameters()))
    elif a[:1] == ["run"]:
        raise SystemExit(1 if run_task(a[1], a[2], "cuda" if torch.cuda.is_available() else "cpu") else 0)
    else:
        print(__doc__)

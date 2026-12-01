"""Tests der finalen Pipeline -- vor jedem Clusterstart laufen lassen (CPU, ~1 min).

    python analysis/test_final.py

Deckt ab: Metriken gegen sklearn (binaer, multiclass, Gleichstaende, fehlende
Klasse, Batchaufteilung), atomisches Schreiben, Nicht-Ueberschreiben, Erkennen
unvollstaendiger Ergebnisse, Sperren, JSON- und Checkpoint-Rundlauf, Parameter-
und Gradientenbilanz der finalen Architekturen, ``alloc_unused_stages=False``,
Augmentierung (keine auf Val/Test, keine Spiegelung bei OrganA/S) und dass die
Hyperparametersuche das Testset weder laedt noch auswertet.
"""
import json, math, os, sys, tempfile, warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from metrics import classification_metrics, legacy_macro_auroc, macro_auroc_ovr, softmax_np  # noqa: E402
from train import DATASETS, augment  # noqa: E402
from sklearn.metrics import (balanced_accuracy_score, f1_score, log_loss,  # noqa: E402
                             roc_auc_score)

warnings.filterwarnings("ignore")
OK, FAIL = 0, 0


def check(name, cond, info=""):
    global OK, FAIL
    if cond:
        OK += 1; print(f"  [ok]   {name}")
    else:
        FAIL += 1; print(f"  [FAIL] {name}  {info}")


rng = np.random.default_rng(0)

print("=== 1. Macro-AUROC gegen sklearn ===")
y = rng.integers(0, 2, 400)
lg = rng.normal(size=(400, 2)) + np.stack([np.zeros(400), y * 1.0], 1)
p = softmax_np(lg)
a, n = macro_auroc_ovr(y, p)
check("binaer == roc_auc_score(y, p[:,1])", abs(a - roc_auc_score(y, p[:, 1])) < 1e-12,
      f"{a} vs {roc_auc_score(y, p[:, 1])}")

y = rng.integers(0, 7, 900)
lg = rng.normal(size=(900, 7)) + np.eye(7)[y] * 1.5
p = softmax_np(lg)
ref = roc_auc_score(y, p, multi_class="ovr", average="macro")
a, n = macro_auroc_ovr(y, p)
check("multiclass == sklearn ovr/macro", abs(a - ref) < 1e-12 and n == 7, f"{a} vs {ref}")

# Gleichstaende: Logits aus {0,1,2} -> viele identische Wahrscheinlichkeitszeilen
lg = rng.integers(0, 3, size=(600, 5)).astype(float)
y = rng.integers(0, 5, 600)
p = softmax_np(lg)
ref = roc_auc_score(y, p, multi_class="ovr", average="macro")
a, _ = macro_auroc_ovr(y, p)
check("Gleichstaende == sklearn (Mittelrang)", abs(a - ref) < 1e-12, f"{a} vs {ref}")
leg = legacy_macro_auroc(y, p)
print(f"    (alte argsort-Rechnung auf denselben Daten: {leg:.4f} statt {ref:.4f})")
check("Gleichstaende: alte Rechnung weicht ab (Bug belegt)", abs(leg - ref) > 1e-4, str(leg))
yy = np.array([1, 1, 0, 0]); pp = np.full((4, 2), 0.5)
a, _ = macro_auroc_ovr(yy, pp)
check("alle Scores gleich -> exakt 0,5", a == 0.5, str(a))

y = rng.integers(0, 3, 300)                     # Klassen 3 und 4 fehlen
p = softmax_np(rng.normal(size=(300, 5)) + np.eye(5)[y])
try:                                            # sklearn liefert je nach Version nan oder wirft
    sk = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=list(range(5)))
    sk_undefined = bool(np.isnan(sk))
except ValueError:
    sk_undefined = True
a, n = macro_auroc_ovr(y, p, 5)
manual = np.mean([roc_auc_score(y == c, p[:, c]) for c in range(3)])
check("fehlende Klasse: sklearn undefiniert, wir mitteln ueber die 3 definierten",
      sk_undefined and n == 3 and abs(a - manual) < 1e-12, f"sklearn undef={sk_undefined} n={n}")
a1, n1 = macro_auroc_ovr(np.zeros(10, int), softmax_np(rng.normal(size=(10, 3))))
check("nur eine Klasse im Split -> nan, 0 definiert", math.isnan(a1) and n1 == 0)

print("\n=== 2. Uebrige Metriken gegen sklearn ===")
y = rng.integers(0, 6, 700)
lg = rng.normal(size=(700, 6)) * 2 + np.eye(6)[y]
m = classification_metrics(y, lg, 6)
pred = lg.argmax(1)
check("Accuracy", abs(m["accuracy"] - (pred == y).mean()) < 1e-12)
check("Macro-F1", abs(m["macro_f1"] - f1_score(y, pred, average="macro")) < 1e-12)
check("Balanced Accuracy", abs(m["balanced_accuracy"] - balanced_accuracy_score(y, pred)) < 1e-12)
check("NLL == log_loss", abs(m["nll"] - log_loss(y, softmax_np(lg), labels=list(range(6)))) < 1e-9,
      f"{m['nll']} vs {log_loss(y, softmax_np(lg))}")
perm = rng.permutation(700)
m2 = classification_metrics(y[perm], lg[perm], 6)
check("Reihenfolge der Samples egal", all(abs(m[k] - m2[k]) < 1e-12 for k in
                                          ("accuracy", "macro_auroc", "macro_f1", "nll")))

print("\n=== 3. Unabhaengig von der Batchaufteilung ===")
torch.manual_seed(0)
from tiny_cnn import TinyCNN  # noqa: E402
net = TinyCNN(num_input=3, num_output=5, image_size=28, width=8).eval()
xx = torch.randn(203, 3, 28, 28); yt = torch.randint(0, 5, (203,))
e7 = FT.eval_split(net, xx, yt, 5, bs=7)
e999 = FT.eval_split(net, xx, yt, 5, bs=999)
check("Batch 7 vs 999: identische Metriken",
      all(abs(e7[k] - e999[k]) < 1e-9 for k in ("accuracy", "macro_auroc", "macro_f1", "nll")),
      f"{e7['macro_auroc']} vs {e999['macro_auroc']}")

print("\n=== 4. Atomisches Schreiben, kein Ueberschreiben, Unvollstaendiges erkennen ===")
tmpd = Path(tempfile.mkdtemp(prefix="horn_test_final_"))
p1 = tmpd / "a.json"
FT.atomic_write_json(p1, dict(x=1))
check("atomisch geschrieben, keine .tmp-Reste",
      json.loads(p1.read_text())["x"] == 1 and not list(tmpd.glob("*.tmp")))
try:
    FT.write_new_result(p1, dict(x=2)); refused = False
except FT.ResultExists:
    refused = True
check("vorhandenes Ergebnis wird nicht ueberschrieben", refused and json.loads(p1.read_text())["x"] == 1)
p2 = tmpd / "b.json"
orig = json.dump
def boom(*a, **k):
    raise KeyboardInterrupt("simulierter Abbruch")
json.dump = boom
try:
    FT.atomic_write_json(p2, dict(x=1))
except KeyboardInterrupt:
    pass
json.dump = orig
check("Abbruch beim Schreiben -> kein Ergebnis unter dem Zielnamen", FT.result_state(p2)[0] == "missing")
p3 = tmpd / "c.json"
p3.write_text('{"schema_version": "horn-final-result-1", "status": "compl')
check("abgeschnittene JSON -> incomplete", FT.result_state(p3)[0] == "incomplete")
p4 = tmpd / "d.json"
p4.write_text(json.dumps(dict(schema_version="alt", status="complete")))
check("fremdes Schema -> incomplete", FT.result_state(p4)[0] == "incomplete")
q = FT.quarantine(p3)
check("Quarantaene benennt um, loescht nichts", q.exists() and not p3.exists())
l1 = FT.acquire_lock(tmpd / "e.json"); l2 = FT.acquire_lock(tmpd / "e.json")
check("Sperre: zweiter Zugriff wird abgewiesen", l1 is not None and l2 is None)
os.remove(l1)

print("\n=== 5. Finale Architekturen: Parameter, Gradienten, tote Module ===")
from horn_bottleneck import HornMultiStage  # noqa: E402
MSKW = FP.MODELS["ms_dho"]["model"]
xb = torch.randn(16, 3, 28, 28); yb = torch.randint(0, 9, (16,))
counts, dead = {}, {}
for cell in ("dho", "inertia", "leaky", "residual"):
    m = HornMultiStage(num_input=3, num_output=9, image_size=28, **dict(MSKW, cell=cell), init_seed=1)
    names = [n for n, _ in m.named_parameters()]
    counts[cell] = sum(p.numel() for p in m.parameters())
    au = FT.grad_audit(m, xb, yb)
    dead[cell] = sorted(d["name"] for d in au["grad_dead_tensors"])
    check(f"{cell:8}: keine Module fuer Stufen ohne Schritte",
          not any(n.startswith(("couplings.1", "couplings.2", "cells.1", "cells.2")) for n in names))
print(f"    allokiert: {counts}")
print(f"    ohne Gradient: {dead}")
check("allokierte Parameter identisch ueber alle Zellen", len(set(counts.values())) == 1)
check("dho: jeder Parameter bekommt einen Gradienten", dead["dho"] == [])
check("inertia: nur omega ungenutzt", dead["inertia"] == ["cells.0.intr.omega_raw"])
check("leaky: nur omega ungenutzt", dead["leaky"] == ["cells.0.intr.omega_raw"])
check("residual: omega und gamma ungenutzt",
      dead["residual"] == ["cells.0.intr.gamma_raw", "cells.0.intr.omega_raw"])
m32 = HornMultiStage(num_input=3, num_output=10, image_size=32, **MSKW)
check("CIFAR-Form: 14.254 Parameter (E30)", sum(p.numel() for p in m32.parameters()) == 14254)
old = HornMultiStage(num_input=3, num_output=10, image_size=32, **dict(MSKW, alloc_unused_stages=True))
au = FT.grad_audit(old, torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,)))
check("alloc_unused_stages=True: 18.142 / 3.888 tot (E29)",
      sum(p.numel() for p in old.parameters()) == 18142 and au["grad_dead_params"] == 3888,
      f"{sum(p.numel() for p in old.parameters())} / {au['grad_dead_params']}")

m = HornMultiStage(num_input=3, num_output=9, image_size=28, **MSKW, init_seed=3).eval()
with torch.no_grad():
    a = m(xb)["class_logits"]; r = m(xb, record=True)
check("record=True aendert die Logits nicht", torch.equal(a, r["class_logits"]))
check("Trajektorie (B, 8, 12, 28, 28)", tuple(r["trajectory"].shape) == (16, 8, 12, 28, 28))
mac = FT.analytic_conv_linear_macs(m, xb)
check("Hook-MACs == HornMultiStage.macs()", mac["total"] == m.macs()["total"],
      f"{mac['total']} vs {m.macs()['total']}")
tc = TinyCNN(num_input=3, num_output=9, image_size=28, width=12)
check("Hook-MACs == TinyCNN.macs()", FT.analytic_conv_linear_macs(tc, xb)["total"] == tc.macs()["total"])
se = {c: FT.state_elements(HornMultiStage(num_input=3, num_output=9, image_size=28,
                                          **dict(MSKW, cell=c)), 28)["state_elements_per_sample"]
      for c in ("dho", "inertia", "leaky", "residual")}
check("Zustand je Bild: 2x/2x/1x/1x 12x28x28", se == dict(dho=18816, inertia=18816, leaky=9408,
                                                          residual=9408), str(se))

print("\n=== 6. Datenprotokoll ===")
check("OrganAMNIST/OrganSMNIST: keine Spiegelung",
      not DATASETS["organamnist"]["hflip"] and not DATASETS["organsmnist"]["hflip"])
check("finales Protokoll: augment = none", FP.TRAIN["augment"] == "none")
x = torch.randn(32, 1, 28, 28)
g = torch.Generator().manual_seed(0)
check("augment('none') ist die Identitaet", torch.equal(augment(x, "none", g), x))
img = torch.zeros(64, 1, 28, 28); img[..., :14] = 1.0
out = augment(img, "mild", torch.Generator().manual_seed(1), hflip=False)
check("hflip=False: nie gespiegelt", bool((out[..., :14].mean((1, 2, 3)) > out[..., 14:].mean((1, 2, 3))).all()))
out = augment(img, "mild", torch.Generator().manual_seed(1), hflip=True)
check("Gegenprobe hflip=True: spiegelt tatsaechlich",
      bool((out[..., :14].mean((1, 2, 3)) < out[..., 14:].mean((1, 2, 3))).any()))

print("\n=== 7. Lauf-Engine auf Minidaten: HP ohne Testset, JSON- und Checkpoint-Rundlauf ===")
def tiny_loader(name, device, with_test=True, hashes=False, **kw):
    calls.append(with_test)
    g = torch.Generator().manual_seed(5)
    d = dict(xtr=torch.randn(96, 3, 28, 28, generator=g), ytr=torch.randint(0, 4, (96,), generator=g),
             xval=torch.randn(40, 3, 28, 28, generator=g), yval=torch.randint(0, 4, (40,), generator=g),
             hflip=True, channels=3, size=28, classes=4)
    if with_test:
        d.update(xte=torch.randn(40, 3, 28, 28, generator=g), yte=torch.randint(0, 4, (40,), generator=g))
    if hashes:
        d["split_md5"] = dict(train="t", val="v", test="x"); d["split_sizes"] = dict(train=96, val=40, test=40)
    return d

aug_calls = []
_aug = FT.augment
def spy_aug(x, policy, gen, hflip=True):
    aug_calls.append(len(x)); return _aug(x, policy, gen, hflip=hflip)

calls = []
_ld = FT.load_dataset
FT.load_dataset, FT.augment = tiny_loader, spy_aug
saved_train = dict(FP.TRAIN)
FP.TRAIN.update(epochs=2, batch_size=32)
try:
    for key in ("ms_dho", "tinycnn12", "resnet20w4"):
        spec = FT.RunSpec(tag=f"t_hp_{key}", kind="hp", model_key=key, dataset="pathmnist",
                          seed=0, lr=0.01, out_dir=tmpd / "hp")
        st = FT.run_one(spec, device="cpu", allow_dirty=True, verbose=False)
        r = json.loads((tmpd / "hp" / f"t_hp_{key}.json").read_text())
        check(f"HP {key}: fertig, ohne Testmetriken, Testset nicht geladen",
              st == "done" and "test" not in r and calls[-1] is False, f"{st} {list(r)}")
    check("augment nur auf Trainingsbatches (2 Epochen x 3 Batches x 3 Modelle)",
          aug_calls == [32] * 18, str(aug_calls))
    ck = tmpd / "ckpt"
    spec = FT.RunSpec(tag="t_final", kind="final", model_key="ms_dho", dataset="pathmnist",
                      seed=1, lr=0.01, out_dir=tmpd / "main", ckpt_dir=ck)
    st = FT.run_one(spec, device="cpu", allow_dirty=True, verbose=False)
    state, r = FT.result_state(tmpd / "main" / "t_final.json")
    check("final: Ergebnis vollstaendig und wieder einlesbar", st == "done" and state == "complete")
    need = ("schema_version", "run_id", "created_utc", "protocol_sha256")
    check("final: Pflichtfelder und Metadaten", all(k in r for k in need)
          and r["environment"]["git"].get("commit") and "split_md5" in r["dataset"]
          and r["model_info"]["grad_audit"]["grad_dead_params"] == 0)
    check("final: alle Testmetriken", all(k in r["test"] for k in FP.METRICS))
    check("final: Validierungsmetriken je Epoche", len(r["history"]) == 2
          and all(k in r["history"][0]["val"] for k in FP.METRICS))
    model, meta = FT.load_checkpoint(ck / "t_final.pt")
    d = tiny_loader("pathmnist", "cpu")
    re = FT.eval_split(model, d["xte"], d["yte"], 4, 1024)
    check("Checkpoint neu geladen -> identische Testmetriken ohne Retraining",
          abs(re["macro_auroc"] - r["test"]["macro_auroc"]) < 1e-12
          and abs(re["nll"] - r["test"]["nll"]) < 1e-12 and meta["seed"] == 1 and meta["git_commit"])
    check("Checkpoint-SHA256 im Ergebnis stimmt", FT.sha256_file(ck / "t_final.pt") == r["checkpoint"]["sha256"])
    mt = (tmpd / "main" / "t_final.json").stat().st_mtime
    st2 = FT.run_one(spec, device="cpu", allow_dirty=True, verbose=False)
    check("zweiter Aufruf ueberspringt, Datei unveraendert",
          st2 == "skipped" and (tmpd / "main" / "t_final.json").stat().st_mtime == mt)
    bad = FT.RunSpec(tag="t_bad", kind="final", model_key="ms_dho", dataset="pathmnist",
                     seed=1, lr=0.01, out_dir=tmpd / "main", epochs=1)
    st3 = FT.run_one(bad, device="cpu", allow_dirty=True, verbose=False)
    check("final mit abweichender Epochenzahl wird abgelehnt (Fehlerprotokoll)",
          st3 == "failed" and list((tmpd / "main").glob("t_bad.failed-*.json"))
          and not (tmpd / "main" / "t_bad.json").exists())

    print("\n=== 8. Jobs: HP-Gitter -> Einfrieren -> finale Seeds, idempotent ===")
    import final_jobs as FJ
    _gi, _D, _CK = FT.git_info, FJ.D, FJ.CHECKPOINTS
    FT.git_info = lambda: dict(commit="test", dirty=False, n_changed=0, changed=[])
    FJ.D, FJ.CHECKPOINTS = FP.result_dirs(tmpd / "jobs"), tmpd / "jobs_ck"
    try:
        i = FJ.KEYS.index("tinycnn12")
        try:
            FJ.freeze("tinycnn12"); early = False
        except RuntimeError:
            early = True
        check("Einfrieren ohne vollstaendige Suche wird verweigert", early)
        rc = FJ.run("hp", i, "cpu")
        hp = sorted(p.name for p in FJ.D["hp"].glob("*.json"))
        check("HP-Task: ein Lauf je LR des Gitters", rc == 0 and len(hp) == len(FP.LR_GRID_COMPACT), str(hp))
        fz = FJ.freeze("tinycnn12")
        best = max((json.loads((FJ.D["hp"] / f"{FP.hp_tag('tinycnn12', lr)}.json").read_text())
                    for lr in FP.LR_GRID_COMPACT),
                   key=lambda r: (r["best"]["val"]["macro_auroc"], r["best"]["val"]["accuracy"], -r["config"]["lr"]))
        check("eingefrorene LR = beste Validierungs-AUROC", fz["lr"] == best["config"]["lr"],
              f"{fz['lr']} vs {best['config']['lr']}")
        check("zweites Einfrieren liefert dasselbe", FJ.freeze("tinycnn12") == fz)
        rc = FJ.run("main", len(FP.ALL_DATASETS) * i + FP.ALL_DATASETS.index("pathmnist"), "cpu")
        mains = sorted(FJ.D["main"].glob("final_tinycnn12_pathmnist_s*.json"))
        r1 = json.loads(mains[0].read_text())
        check("Main-Task: 5 Seeds mit der eingefrorenen LR und Herkunftsangabe",
              rc == 0 and len(mains) == 5 and r1["config"]["lr"] == fz["lr"]
              and r1["config"]["lr_source"]["file"] == "frozen/tinycnn12.json"
              and (FJ.CHECKPOINTS / "final" / "final_tinycnn12_pathmnist_s1.pt").exists())
        mt = [p.stat().st_mtime for p in mains]
        rc = FJ.run("main", len(FP.ALL_DATASETS) * i + FP.ALL_DATASETS.index("pathmnist"), "cpu")
        check("Wiederholung ueberspringt alles, nichts ueberschrieben",
              rc == 0 and [p.stat().st_mtime for p in mains] == mt)
    finally:
        FT.git_info, FJ.D, FJ.CHECKPOINTS = _gi, _D, _CK

    print("\n=== 9. Worker: Prioritaet, Abhaengigkeiten, seed-weise Reihenfolge ===")
    import final_worker as FW
    saved = (dict(FP.MODELS), FP.SEEDS, FP.DATASETS, list(FJ.KEYS), FW.CHECKPOINTS)
    FT.git_info = lambda: dict(commit="test", dirty=False, n_changed=0, changed=[])
    FJ.D = FP.result_dirs(tmpd / "worker")
    FW.CHECKPOINTS = tmpd / "worker_ck"
    keep = {k: saved[0][k] for k in ("ms_dho", "tinycnn12")}
    FP.MODELS.clear(); FP.MODELS.update(keep)
    FP.SEEDS, FP.DATASETS = (1, 2), ("pathmnist",)
    FJ.KEYS[:] = list(FP.MODELS)
    argv = sys.argv
    try:
        sys.argv = ["final_worker.py", "--device", "cpu", "--only", "hp,main", "--hours", "1",
                    "--max-idle-min", "0"]
        rc = FW.main()
        hp_ok = all(FT.result_state(FJ.D["hp"] / f"{FP.hp_tag(k, lr)}.json")[0] == "complete"
                    for k in keep for lr in keep[k]["lr_grid"])
        mains = {(k, s): json.loads((FJ.D["main"] / f"{FP.final_tag(k, 'pathmnist', s)}.json").read_text())
                 for k in keep for s in (1, 2)}
        check("Worker: komplette Suche, Einfrieren, alle finalen Laeufe", rc == 0 and hp_ok and len(mains) == 4
              and all((FJ.D["frozen"] / f"{k}.json").exists() for k in keep))
        t = {ks: r["created_utc"] + r["run_id"] for ks, r in mains.items()}
        check("seed-weise: Seed 1 aller Modelle vor Seed 2",
              max(mains[(k, 1)]["created_utc"] for k in keep) <= min(mains[(k, 2)]["created_utc"] for k in keep))
        sys.argv = ["final_worker.py", "--device", "cpu", "--only", "hp,main", "--hours", "1",
                    "--max-idle-min", "0"]
        n_before = len(list(FJ.D["main"].glob("*.json")))
        rc2 = FW.main()
        check("zweiter Worker findet nichts mehr zu tun", rc2 == 0 and len(list(FJ.D["main"].glob("*.json"))) == n_before)
        class _Out:
            def __init__(self, s): self.stdout = s
        _run = FW.subprocess.run
        os.environ.pop("SLURM_JOB_ID", None)
        try:
            FW.subprocess.run = lambda *a, **k: _Out("1824848 RUNNING\n1824845 RUNNING\n1824843 RUNNING\n")
            alive_array = FW._job_alive("1824843")
            FW.subprocess.run = lambda *a, **k: _Out("1824844 RUNNING\n1824845 RUNNING\n")
            gone = not FW._job_alive("1824843")
            FW.subprocess.run = lambda *a, **k: _Out("")
            gone2 = not FW._job_alive("1824843")
        finally:
            FW.subprocess.run = _run
        check("Sperre eines Array-Tasks mit Array-ID gilt als lebend (Fehler vom 28.09.)", alive_array)
        check("Sperre eines beendeten Jobs gilt als verwaist", gone and gone2)
    finally:
        sys.argv = argv
        FP.MODELS.clear(); FP.MODELS.update(saved[0])
        FP.SEEDS, FP.DATASETS = saved[1], saved[2]
        FJ.KEYS[:] = saved[3]
        FW.CHECKPOINTS = saved[4]
        FT.git_info, FJ.D = _gi, _D
finally:
    FT.load_dataset, FT.augment = _ld, _aug
    FP.TRAIN.clear(); FP.TRAIN.update(saved_train)

print("\n=== 10. Erweiterung vom 29.09.: v1 unberuehrt, neue Architekturen korrekt ===")
check("v1-Protokoll-Hash unveraendert (6a3b5e94...)", FP.protocol_sha256() == FP.V1_SHA256)
check("Laeufe werden dem richtigen Protokoll zugeordnet",
      FP.protocol_for("ms_dho", "pathmnist")[1] == FP.V1_SHA256
      and FP.protocol_for("ms_dho", "dermamnist")[1] == FP.ext_protocol_sha256()
      and FP.protocol_for("pt_dho", "pathmnist")[1] == FP.ext_protocol_sha256()
      and FP.ext_protocol_sha256() != FP.V1_SHA256)
check("acht Datensaetze, 16 Modelle, v1-Liste unveraendert",
      len(FP.ALL_DATASETS) == 8 and len(FP.ALL_MODELS) == 16 and len(FP.MODELS) == 8
      and FP.DATASETS == ("bloodmnist", "pathmnist", "organamnist"))
xb3, yb3 = torch.randn(8, 3, 28, 28), torch.randint(0, 9, (8,))
exp_dead = dict(dho=[], inertia=["omega_raw"], leaky=["omega_raw"], residual=["gamma_raw", "omega_raw"])
exp_state = dict(pt=dict(dho=1024, inertia=1024, leaky=512, residual=512),
                 bn=dict(dho=4704, inertia=4704, leaky=2352, residual=2352))
for pre in ("pt", "bn"):
    cnt, ok_dead, ok_state, ok_rec = set(), True, True, True
    for c in ("dho", "inertia", "leaky", "residual"):
        m, _ = FT.build_model(f"{pre}_{c}", dict(channels=3, classes=9, size=28), 1, "cpu")
        cnt.add(sum(p.numel() for p in m.parameters()))
        au = FT.grad_audit(m, xb3, yb3)
        ok_dead &= sorted(d["name"].split(".")[-1] for d in au["grad_dead_tensors"]) == exp_dead[c]
        ok_state &= FT.state_elements(m, 28)["state_elements_per_sample"] == exp_state[pre][c]
        with torch.no_grad():
            m.eval(); o = m(xb3, record=True)
            ok_rec &= torch.equal(o["class_logits"], m(xb3)["class_logits"]) and o["trajectory"].dim() == 5
    check(f"{pre}: vier Zellen mit identischer Parameterzahl", len(cnt) == 1, str(cnt))
    check(f"{pre}: ungenutzte Intrinsics wie erwartet (dho alles aktiv)", ok_dead)
    check(f"{pre}: Zustandsgroesse 2x / 1x", ok_state)
    check(f"{pre}: record=True liefert Trajektorie, Logits unveraendert", ok_rec)
import final_statenorm as FSN
check("Zustandsnorm-Vergleiche je Architektur", len(FSN.pairs_for(FW.STATENORM_EXT_CELLS)) == 9)
eu = FW.ext_units()
kinds = {}
for u in eu:
    kinds[u["kind"]] = kinds.get(u["kind"], 0) + 1
check("Erweiterung: 40 Suchlaeufe, 520 finale Laeufe, Benchmark, Zustandsnorm",
      kinds == dict(hp=40, main=520, bench_ext=1, statenorm_ext=1), str(kinds))
check("keine Einheit der Erweiterung ueberschneidet sich mit v1",
      not ({str(u["result"]) for u in eu} & {str(u["result"]) for u in FW.units()[:len(FW.units()) - len(eu)]}))

print(f"\n{'=' * 60}\n{OK} Tests ok, {FAIL} fehlgeschlagen")
sys.exit(1 if FAIL else 0)

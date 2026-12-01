"""Trainiert ein Modell auf einem Zeitreihen-Datensatz (Folgeprojekt, Pilotphase).

Datensaetze (aufbereitet mit ``seq_prepare.py``, liegen in ``$HORN_DATA/seq``):

    sleepedf20     EEG Fpz-Cz, 5 Schlafstadien, personenreiner Split      -> Macro-F1
    ptbxl_super    12-Kanal-EKG, 5 Superklassen (mehrfach), Folds 1-8/9/10 -> Macro-AUROC
    ptbxl_rhythm   12-Kanal-EKG, Rhythmuscodes (mehrfach)                  -> Macro-AUROC

Modelle: die HORN-Leiter ``dho`` / ``inertia`` / ``leaky`` / ``residual`` (``HornSeq``,
identische Parameter, nur die Zelle verschieden) und ``cnn1d`` (``CNN1D``, Breite allein
nach der Parameterzahl von ``HornSeq`` mit denselben Einstellungen).

Training wie B3 (synthetische Frequenzaufgabe): AdamW (wd 1e-4), Cosine je Epoche,
Gradient-Clipping 1,0, float32, alle Daten im GPU-Speicher.  Checkpoint nach der
Primaermetrik auf der **Validierung**; das Testset wird nur mit ``--test`` ausgewertet
(im Piloten nicht).  Jede Epoche geht nach W&B (``--no-wandb`` schaltet ab,
``WANDB_MODE=offline`` fuer den Cluster, ``WANDB_ENTITY`` waehlt das Ziel).
W&B ist reines Monitoring und beeinflusst kein Ergebnis.

    python analysis/seq_train.py --dataset sleepedf20 --model dho --epochs 10
    python analysis/seq_train.py --dataset ptbxl_super --model cnn1d --epochs 10
    python analysis/seq_train.py --dataset sleepedf20 --model dho --dry   # nur Aufbau/Zeit
"""
from __future__ import annotations

import argparse, json, math, os, sys, time, uuid
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CHECKPOINTS, DATA, RESULTS, add_models_to_syspath  # noqa: E402
import final_train as FT  # noqa: E402
import seq_protocol as SP  # noqa: E402
from metrics import classification_metrics  # noqa: E402
from train import set_seed  # noqa: E402

add_models_to_syspath()
from cnn1d import CNN1D, width_for_params  # noqa: E402
from horn_seq import HornSeq, max_hz, omega_for_hz  # noqa: E402

# W&B is optional and purely for live monitoring; it has no effect on any result.
# Set WANDB_ENTITY to log into your own team/account, or pass --no-wandb.
ENTITY = os.environ.get("WANDB_ENTITY") or None
SCHEMA = "horn-seq-pilot-1"
HORN_CELLS = ("dho", "inertia", "leaky", "residual")

# Frequenzband fuer die omega-Initialisierung; patch_len so, dass das Band darstellbar ist
DATASETS = {
    "sleepedf20": dict(file="sleepedf20.npz", task="stage", patch_len=2, band_hz=(0.5, 15.0),
                       primary="macro_f1"),
    "ptbxl_super": dict(file="ptbxl100.npz", task="super", patch_len=1, band_hz=(0.5, 25.0),
                        primary="macro_auroc"),
    "ptbxl_rhythm": dict(file="ptbxl100.npz", task="rhythm", patch_len=1, band_hz=(0.5, 25.0),
                         primary="macro_auroc"),
}


# =========================================================================== Daten
def load(name: str, device: str, train_subset: int = 0, with_test: bool = False, seed: int = 0):
    spec = DATASETS[name]
    path = DATA / "seq" / spec["file"]
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    task = meta["tasks"][spec["task"]]
    y_all, split = z[task["key"]], z["split"]
    keep = np.ones(len(split), bool)
    if task["type"] == "multi":
        keep = y_all.sum(1) > 0                      # EKGs ohne Label dieser Aufgabe fallen weg
    out = dict(meta=meta, task=task, name=name, file=path.name,
               file_md5=FT.hashlib.md5(path.read_bytes()).hexdigest())
    x_all = z["x"]
    for sname, sval in (("train", 0), ("val", 1)) + ((("test", 2),) if with_test else ()):
        idx = np.flatnonzero((split == sval) & keep)
        if sname == "train" and train_subset and train_subset < len(idx):
            idx = np.sort(np.random.default_rng(seed).choice(idx, train_subset, replace=False))
        out[f"x_{sname}"] = torch.from_numpy(x_all[idx].astype(np.float32)).to(device)
        yy = y_all[idx]
        out[f"y_{sname}"] = torch.from_numpy(yy.astype(np.float32 if task["type"] == "multi"
                                                       else np.int64)).to(device)
        if sname == "test" and "subject" in z.files:  # Sleep-EDF: Auswertung je Person
            out["subject_test"] = z["subject"][idx]
    out["channels"], out["length"] = int(x_all.shape[1]), int(x_all.shape[2])
    out["n_classes"] = len(task["classes"])
    out["sizes"] = {k[2:]: int(len(v)) for k, v in out.items() if k.startswith("x_")}
    return out


# ========================================================================== Modelle
def horn_kwargs(ds, spec, cell, nodes, readout, patch_len, seed):
    fs = ds["meta"]["fs"]
    lo, hi = spec["band_hz"]
    hi = min(hi, 0.97 * max_hz(fs, patch_len))
    return dict(num_input=ds["channels"], num_output=ds["n_classes"], seq_len=ds["length"],
                patch_len=patch_len, num_nodes=nodes, cell=cell, readout=readout,
                omega_min=omega_for_hz(lo, fs, patch_len), omega_max=omega_for_hz(hi, fs, patch_len),
                init_seed=seed)


def build(args, ds, spec):
    p = args.patch_len or spec["patch_len"]
    ref = horn_kwargs(ds, spec, "dho", args.nodes, args.readout, p, args.seed)
    if args.model in HORN_CELLS:
        kw = horn_kwargs(ds, spec, args.model, args.nodes, args.readout, p, args.seed)
        return HornSeq(**kw), dict(arch="horn_seq", **kw)
    target = sum(q.numel() for q in HornSeq(**ref).parameters())
    w = width_for_params(target, ds["channels"], ds["n_classes"])
    return CNN1D(ds["channels"], ds["n_classes"], w), dict(
        arch="cnn1d", width=w, target_params=target, num_input=ds["channels"],
        num_output=ds["n_classes"])


def macs(model, ds):
    return model.macs() if isinstance(model, HornSeq) else model.macs(ds["length"])


# ======================================================================= Auswertung
@torch.no_grad()
def logits_of(model, x, bs):
    model.eval()
    return torch.cat([model(x[i:i + bs]).float() for i in range(0, len(x), bs)]).cpu()


def metrics_of(ds, logits, y):
    y = y.cpu().numpy()
    lg = logits.double().numpy()
    if ds["task"]["type"] == "single":
        m = classification_metrics(y, lg, ds["n_classes"])
        from sklearn.metrics import cohen_kappa_score
        m["kappa"] = float(cohen_kappa_score(y, lg.argmax(1)))
        return m
    from sklearn.metrics import roc_auc_score
    prob = 1.0 / (1.0 + np.exp(-lg))
    per = {c: float(roc_auc_score(y[:, k], prob[:, k])) for k, c in
           enumerate(ds["task"]["classes"]) if 0 < y[:, k].sum() < len(y)}
    bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(lg),
                                                   torch.from_numpy(y.astype(np.float64))))
    return dict(macro_auroc=float(np.mean(list(per.values()))), bce=bce,
                auroc_classes_defined=len(per), per_class_auroc=per, n=int(len(y)))


def loss_fn(ds):
    if ds["task"]["type"] == "multi":
        return F.binary_cross_entropy_with_logits
    return F.cross_entropy


# ========================================================================= Training
def make_tag(args) -> str:
    return args.tag or (f"seq{args.phase}_{args.dataset}_{args.model}"
                        + (f"_{args.readout}" if args.model in HORN_CELLS else "")
                        + f"_n{args.nodes}_lr{args.lr:g}_e{args.epochs}_s{args.seed}"
                        + (f"_sub{args.train_subset}" if args.train_subset else ""))


def result_path(args) -> Path:
    return RESULTS / "seq" / args.phase / f"{make_tag(args)}.json"


def model_key(args) -> str:
    return "cnn1d" if args.model == "cnn1d" else f"{args.model}_{args.readout}"


def apply_protocol(args) -> dict:
    """``--protocol``: alles ausser Datensatz, Modell, Readout und Seed kommt aus
    ``seq_protocol.py`` bzw. ``results/seq/frozen/`` (SEQ_PROTOKOLL.md §5-§8)."""
    if args.force:
        raise SystemExit("--force ist im Protokoll-Modus nicht erlaubt (nichts wird ueberschrieben)")
    if args.dataset not in SP.DATASETS:
        raise SystemExit(f"{args.dataset} gehoert nicht zum Protokoll")
    mk = model_key(args)
    if not args.smoke and args.seed not in SP.SEEDS:
        raise SystemExit(f"Seed {args.seed} gehoert nicht zum Protokoll (Seeds {SP.SEEDS})")
    fz = RESULTS / "seq" / "frozen" / SP.frozen_name(args.dataset, mk)
    if not fz.exists():
        raise SystemExit(f"LR nicht eingefroren: {fz} (python analysis/seq_freeze.py)")
    frozen = json.loads(fz.read_text(encoding="utf-8"))
    if frozen["protocol_sha256"] != SP.protocol_sha256():
        raise SystemExit(f"{fz.name} gehoert zu einem anderen Protokoll-Hash")
    T = SP.TRAIN
    args.lr = frozen["lr"]
    args.epochs, args.batch_size = (1 if args.smoke else T["epochs"]), T["batch_size"]
    args.eval_batch_size, args.nodes, args.patch_len = T["eval_batch_size"], T["nodes"], 0
    args.train_subset = 512 if args.smoke else 0
    args.test, args.cuda_graph, args.project = True, "auto", "HORN_seq"
    args.phase = "final_smoke" if args.smoke else "final"
    args.tag = ("smoke_" if args.smoke else "") + SP.final_tag(args.dataset, mk, args.seed)
    return dict(model_key=mk, frozen_file=fz.name, frozen_lr=frozen["lr"],
                frozen_at_grid_edge=frozen["at_grid_edge"],
                frozen_sha256=FT.sha256_file(fz), smoke=bool(args.smoke))


@torch.no_grad()
def intrinsics_hz(model, fs) -> dict:
    """omega in Hz, zeta = gamma/omega und alpha je Knoten (fuer SEQ_PROTOKOLL.md §10 C)."""
    al, om, ga = (v.flatten().double().cpu() for v in model.intrinsics())
    return dict(omega_hz=(om * fs / (2 * math.pi * model.patch_len)).tolist(),
                zeta=(ga / om).tolist(), alpha=al.tolist(), fs=fs, patch_len=model.patch_len)


def run(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = DATASETS[args.dataset]
    proto = apply_protocol(args) if args.protocol else None
    if proto is not None:
        if not args.smoke and FT.git_info().get("dirty"):
            raise SystemExit("Arbeitsbaum nicht sauber -- Seed-Laeufe nur von einem eingecheckten Stand")
        torch.backends.cudnn.deterministic = SP.TRAIN["cudnn_deterministic"]
        torch.backends.cudnn.benchmark = SP.TRAIN["cudnn_benchmark"]
        if result_path(args).exists():
            print(f"  [skip] {result_path(args).name} existiert")
            return 0
    set_seed(args.seed)
    ds = load(args.dataset, device, args.train_subset, args.test, args.seed)
    if proto is not None and ds["file_md5"] != SP.DATASETS[args.dataset]["file_md5"]:
        raise SystemExit(f"Daten-MD5 {ds['file_md5']} weicht vom Protokoll ab")
    mem_data = torch.cuda.memory_allocated() if device.startswith("cuda") else 0
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    model, mcfg = build(args, ds, spec)
    model = model.to(device)
    n_params = FT.param_counts(model)
    tag, out_path = make_tag(args), result_path(args)
    print(f"{tag}\n  {ds['sizes']}  params {n_params['allocated_trainable']}  "
          f"T={getattr(model, 'num_timesteps', '-')}  MACs {macs(model, ds)['total']:,}  "
          f"device {device}", flush=True)
    if out_path.exists() and not args.force and not args.dry:
        print(f"  [skip] {out_path.name} existiert (--force zum Wiederholen)")
        return 0

    # CUDA Graph fuer den Trainingsschritt (Forward + Backward): gleiche Gradienten wie
    # eager (test_seq.py), aber ohne den Start-Overhead von ~40 Kernels je Zeitschritt.
    # Evaluation laeuft eager (model.eval() umgeht den Graphen).  Braucht feste Batchgroesse,
    # deshalb faellt der letzte unvollstaendige Trainingsbatch weg -- fuer alle Modelle.
    use_graph = device.startswith("cuda") and (
        args.cuda_graph == "on" or (args.cuda_graph == "auto" and isinstance(model, HornSeq)))
    crit = loss_fn(ds)
    dead = []
    if use_graph:
        # Der Graph verlangt, dass jeder Parameter mit requires_grad benutzt wird.  Tote
        # Parameter der Kontrollzellen (omega bei inertia/leaky, dazu gamma bei residual)
        # bekommen nie einen Gradienten; AdamW ueberspringt sie ohnehin (auch beim Weight
        # Decay).  requires_grad=False aendert also nichts am Training.
        model.train()
        crit(model(ds["x_train"][:args.batch_size]), ds["y_train"][:args.batch_size]).backward()
        dead = [nm for nm, q in model.named_parameters() if q.grad is None]
        for nm, q in model.named_parameters():
            q.grad = None
            if nm in dead:
                q.requires_grad_(False)
        t_cap = time.perf_counter()
        model = torch.cuda.make_graphed_callables(
            model, (ds["x_train"][:args.batch_size].clone(),), num_warmup_iters=3)
        for q in model.parameters():
            q.grad = None
        print(f"  CUDA Graph aufgezeichnet ({time.perf_counter() - t_cap:.1f} s)"
              + (f", tote Parameter eingefroren: {dead}" if dead else ""), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    g = torch.Generator(device=device); g.manual_seed(args.seed)
    n = len(ds["x_train"])
    steps_per_epoch = n // args.batch_size              # drop_last

    if args.dry:                                         # Zeit fuer ein paar Schritte
        model.train()
        for i in range(3):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t = time.perf_counter()
            b = torch.randint(0, n, (args.batch_size,), device=device, generator=g)
            loss = crit(model(ds["x_train"][b]), ds["y_train"][b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.perf_counter() - t
            print(f"  Schritt {i}: {dt:.3f} s  loss {loss.item():.4f}  "
                  f"-> ~{dt * steps_per_epoch / 60:.1f} min/Epoche", flush=True)
        if device.startswith("cuda"):
            print(f"  GPU-Speicher max {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        return 0

    wb = None
    config = dict(dataset=args.dataset, task=ds["task"], model=args.model, model_cfg=mcfg,
                  params=n_params, macs=macs(model, ds), epochs=args.epochs, lr=args.lr,
                  batch_size=args.batch_size, seed=args.seed, weight_decay=1e-4, grad_clip=1.0,
                  schedule="CosineAnnealingLR je Epoche", dtype="float32", drop_last=True,
                  cuda_graph=use_graph, dead_params=dead, steps_per_epoch=steps_per_epoch,
                  phase=args.phase,
                  train_subset=args.train_subset, primary=spec["primary"], sizes=ds["sizes"],
                  data_file=ds["file"], data_md5=ds["file_md5"],
                  schema=SP.SCHEMA_VERSION if proto else SCHEMA,
                  cudnn_deterministic=torch.backends.cudnn.deterministic, protocol=proto)
    if args.wandb:
        try:
            import wandb
        except ImportError:
            wandb = None
            print("  [warn] wandb nicht installiert -- Lauf ohne W&B "
                  "-- der Lauf selbst ist davon unberuehrt", flush=True)
    if args.wandb and wandb is not None:
        wb = wandb.init(entity=ENTITY, project=args.project, name=tag, config=config,
                        group=args.group or args.dataset,
                        tags=[args.dataset, args.model, args.phase], reinit="finish_previous")
        wandb.define_metric("epoch")
        for k in ("val/*", "train/epoch_*", "diag/*", "time/*"):
            wandb.define_metric(k, step_metric="epoch")

    hist, best, best_ep, t0, train_t, step = [], -math.inf, None, time.time(), 0.0, 0
    ckpt = CHECKPOINTS / "seq" / (args.phase if proto else "") / f"{tag}.pt"
    status = "complete"
    for ep in range(1, args.epochs + 1):
        model.train()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        ts = time.perf_counter()
        idx = torch.randperm(n, device=device, generator=g)
        losses, gnorms = [], []
        for i in range(0, steps_per_epoch * args.batch_size, args.batch_size):
            b = idx[i:i + args.batch_size]
            loss = crit(model(ds["x_train"][b]), ds["y_train"][b])
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            losses.append(loss.item()); gnorms.append(gn.item())
            if not math.isfinite(losses[-1]):
                break
            if wb is not None and step % args.log_every == 0:
                wb.log({"train/loss": losses[-1], "train/grad_norm": gnorms[-1],
                        "train/lr": opt.param_groups[0]["lr"], "train/step": step})
        sch.step()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        ep_t = time.perf_counter() - ts
        train_t += ep_t
        if not math.isfinite(losses[-1]):
            status = "diverged"
            print(f"  Epoche {ep}: Loss nicht endlich -- Abbruch", flush=True)
            break
        vm = metrics_of(ds, logits_of(model, ds["x_val"], args.eval_batch_size), ds["y_val"])
        diag = {}
        if isinstance(model, HornSeq):
            d = model.diagnostics()
            fs, p = ds["meta"]["fs"], model.patch_len
            diag = dict(omega_median_hz=d["omega_median"] * fs / (2 * math.pi * p),
                        zeta_median=d["zeta_median"], frac_resonant=d["frac_resonant"],
                        frac_overdamped=d["frac_overdamped"], alpha_median=d["alpha_median"],
                        frac_stable=d["frac_stable"])
        row = dict(epoch=ep, train_loss=float(np.mean(losses)), grad_norm_mean=float(np.mean(gnorms)),
                   grad_norm_max=float(np.max(gnorms)), epoch_s=ep_t, val=vm, diag=diag,
                   wall_s=time.time() - t0)
        hist.append(row)
        prim = vm[spec["primary"]]
        if prim > best:
            best, best_ep = prim, ep
            FT.atomic_torch_save(ckpt, dict(state_dict=model.state_dict(), config=config, epoch=ep))
        print(f"  Epoche {ep:2d}  loss {row['train_loss']:.4f}  val {spec['primary']} {prim:.4f}"
              + (f"  acc {vm['accuracy']:.4f}  kappa {vm['kappa']:.4f}" if "kappa" in vm else "")
              + (f"  f_med {diag['omega_median_hz']:.2f} Hz  zeta {diag['zeta_median']:.3f}"
                 if diag else "") + f"  {ep_t:.0f} s", flush=True)
        if wb is not None:
            log = {"epoch": ep, "train/epoch_loss": row["train_loss"],
                   "train/epoch_grad_norm_max": row["grad_norm_max"], "time/epoch_s": ep_t}
            log.update({f"val/{k}": v for k, v in vm.items() if isinstance(v, (int, float))})
            log.update({f"val/auroc_{k}": v for k, v in vm.get("per_class_auroc", {}).items()})
            log.update({f"diag/{k}": v for k, v in diag.items()})
            wb.log(log)

    training = dict(train_time_s=train_t, wall_s=time.time() - t0,
                    epoch_s_median=float(np.median([h["epoch_s"] for h in hist])) if hist else None)
    if device.startswith("cuda"):
        peak = torch.cuda.max_memory_allocated()
        training.update(peak_vram_gb=peak / 1e9, data_vram_gb=mem_data / 1e9,
                        peak_vram_without_data_gb=(peak - mem_data) / 1e9)
    res = dict(schema_version=SP.SCHEMA_VERSION if proto else SCHEMA, status=status,
               run_id=uuid.uuid4().hex, tag=tag,
               created_utc=FT.utc_now(), config=config, environment=FT.environment(device),
               dataset=dict(name=args.dataset, file=ds["file"], file_md5=ds["file_md5"],
                            sizes=ds["sizes"], split_rule=ds["meta"]["split_rule"]),
               training=training,
               history=hist, best=dict(epoch=best_ep, metric=spec["primary"],
                                       val=hist[best_ep - 1]["val"] if best_ep else None),
               checkpoint=ckpt.name if best_ep else None)
    if proto is not None:
        res.update(protocol_version=SP.PROTOCOL_VERSION, protocol_sha256=SP.protocol_sha256(),
                   model_key=proto["model_key"])
    if args.test and best_ep:
        model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
        lg = logits_of(model, ds["x_test"], args.eval_batch_size)
        res["test"] = metrics_of(ds, lg, ds["y_test"])
        if "subject_test" in ds:
            subj = ds["subject_test"]
            res["test_per_subject"] = {
                str(int(s)): metrics_of(ds, lg[torch.from_numpy(subj == s)],
                                        ds["y_test"][torch.from_numpy(subj == s).to(ds["y_test"].device)])
                for s in np.unique(subj)}
        if isinstance(model, HornSeq):
            res["intrinsics_best"] = intrinsics_hz(model, ds["meta"]["fs"])
        if proto is not None:
            extra = {"subject": ds["subject_test"]} if "subject_test" in ds else {}
            np.savez_compressed(ckpt.with_name(f"{tag}_test.npz"), logits=lg.numpy(),
                                y=ds["y_test"].cpu().numpy(), **extra)
            res["test_logits"] = f"{tag}_test.npz"
    FT.atomic_write_json(out_path, res)
    if wb is not None:
        wb.summary.update({"best/epoch": best_ep, f"best/val_{spec['primary']}": best,
                           "params": n_params["allocated_trainable"], "status": status})
        wb.finish()
    print(f"  -> {out_path}  beste Epoche {best_ep}  val {spec['primary']} {best:.4f}", flush=True)
    return 0 if status == "complete" else 1


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--model", required=True, choices=list(HORN_CELLS) + ["cnn1d"])
    ap.add_argument("--phase", default="pilot", help="Unterordner in results/seq und Tag-Praefix")
    ap.add_argument("--readout", default="last", choices=["last", "power"])
    ap.add_argument("--nodes", type=int, default=128)
    ap.add_argument("--patch-len", type=int, default=0, help="0 = Vorgabe des Datensatzes")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-subset", type=int, default=0, help="0 = alle Trainingsbeispiele")
    ap.add_argument("--test", action="store_true", help="Testset am Ende auswerten")
    ap.add_argument("--wandb", dest="wandb", action="store_true", default=True)
    ap.add_argument("--no-wandb", dest="wandb", action="store_false")
    ap.add_argument("--project", default="HORN_seq_pilot")
    ap.add_argument("--group", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default="")
    ap.add_argument("--cuda-graph", default="auto", choices=["auto", "on", "off"],
                    help="auto = fuer HornSeq auf CUDA")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--protocol", action="store_true",
                    help="Seed-Lauf nach seq_protocol.py (LR aus results/seq/frozen, Test am Ende)")
    ap.add_argument("--smoke", action="store_true",
                    help="mit --protocol: 1 Epoche, 512 Trainingsbeispiele, Phase final_smoke")
    ap.add_argument("--dry", action="store_true", help="nur Aufbau und Zeit je Schritt")
    return ap.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse()))

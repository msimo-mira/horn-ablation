"""Lauf-Engine der finalen Experimentrunde (BVM 2027).

Das Training selbst ist bewusst dasselbe wie in ``train.run`` (AdamW, Warmup+Cosine je
Schritt, bfloat16-Autocast, Gradient-Clipping, gleicher Datenpfad) -- sonst waeren die
finalen Laeufe nicht mit E1-E31 vergleichbar.  Neu ist alles darum herum:

* Checkpoint nach **Validierungs-Macro-AUROC** (``final_protocol.CHECKPOINT_RULE``)
* alle Metriken aus ``metrics.py`` je Epoche auf der Validierung, am Ende auf dem Test
* ``kind="hp"``: das Testset wird **weder geladen noch ausgewertet**
* vollstaendige Metadaten (Schema, Git, Umgebung, Daten-Pruefsummen, SLURM)
* Parameterbilanz: allokiert, gradientenaktiv nach einem echten Batch
* ``analytic_conv_linear_macs`` ueber Hooks -- zaehlt JEDEN Aufruf einer Conv/Linear-
  Schicht, also auch die T-fache Wiederverwendung im Oszillatorblock
* atomisches Schreiben (temporaere Datei + ``os.replace``), Sperrdatei je Lauf,
  kein Ueberschreiben vorhandener Ergebnisse, Fehlerprotokoll je Lauf
* bester Checkpoint ausserhalb des Repos (``HORN_CHECKPOINTS``)
"""
from __future__ import annotations

import copy, datetime, hashlib, inspect, json, math, os, platform, socket, subprocess
import sys, time, traceback, uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CHECKPOINTS, DATA, RESULTS, ROOT  # noqa: E402
from train import ARCHS, DATASETS, augment, load_dataset, set_seed  # noqa: E402
from metrics import SKLEARN_VERSION, classification_metrics, legacy_macro_auroc, softmax_np  # noqa: E402
import final_protocol as FP  # noqa: E402

REQUIRED_KEYS = ("schema_version", "status", "run_id", "tag", "kind", "config", "dataset",
                 "environment", "model_info", "training", "history", "best")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# =========================================================================== Dateien
def atomic_write_json(path: Path, obj) -> None:
    """Schreibt erst in eine temporaere Datei im selben Ordner, dann ``os.replace``.

    Ein abgebrochener Job hinterlaesst hoechstens eine ``*.tmp``-Datei, nie eine
    gueltig aussehende halbe JSON unter dem eigentlichen Namen.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (tuple, set)):
        return list(o)
    if isinstance(o, Path):
        return o.name
    raise TypeError(f"nicht serialisierbar: {type(o)}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def result_state(path: Path):
    """``missing`` | ``complete`` | ``incomplete``  (+ geladenes Objekt oder None).

    ``complete`` heisst: JSON lesbar, ``status == "complete"``, passende Schema-Version
    und alle Pflichtfelder vorhanden.  Alles andere unter dem Ergebnisnamen ist
    ``incomplete`` -- das darf es bei atomischem Schreiben nicht geben, wird aber
    erkannt statt uebersprungen.
    """
    path = Path(path)
    if not path.exists():
        return "missing", None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return "incomplete", None
    if (obj.get("status") == "complete" and obj.get("schema_version") == FP.SCHEMA_VERSION
            and all(k in obj for k in REQUIRED_KEYS)):
        return "complete", obj
    return "incomplete", obj


class ResultExists(RuntimeError):
    pass


def write_new_result(path: Path, obj) -> None:
    """Wie ``atomic_write_json``, verweigert aber das Ueberschreiben."""
    if Path(path).exists():
        raise ResultExists(f"{path} existiert bereits -- wird nicht ueberschrieben")
    atomic_write_json(path, obj)


def quarantine(path: Path) -> Path:
    """Benennt ein unvollstaendiges Ergebnis um (nichts wird geloescht)."""
    stamp = utc_now().replace(":", "")
    dest = Path(path).with_name(f"{Path(path).name}.incomplete-{stamp}")
    os.replace(path, dest)
    print(f"  [warn] unvollstaendiges Ergebnis beiseitegelegt: {dest.name}", flush=True)
    return dest


def acquire_lock(result_path: Path) -> Optional[Path]:
    lock = Path(result_path).with_name(Path(result_path).name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    with os.fdopen(fd, "w") as f:
        json.dump(dict(host=socket.gethostname(), pid=os.getpid(), utc=utc_now(),
                       slurm_job=os.environ.get("SLURM_JOB_ID")), f)
    return lock


# =========================================================================== Umgebung
def git_info() -> Dict:
    def g(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True, timeout=30).stdout.strip()
    try:
        commit = g("rev-parse", "HEAD")
        changed = [l for l in g("status", "--porcelain").splitlines() if l.strip()]
        return dict(commit=commit or None, dirty=bool(changed), n_changed=len(changed),
                    changed=[l[3:] for l in changed[:20]])
    except Exception as e:                              # pragma: no cover
        return dict(commit=None, dirty=None, error=f"{type(e).__name__}: {e}")


def _cuda_runtime_version():
    try:
        import ctypes
        for name in ("libcudart.so", "libcudart.so.12", "cudart64_12.dll", "cudart64_120.dll"):
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            v = ctypes.c_int()
            if lib.cudaRuntimeGetVersion(ctypes.byref(v)) == 0:
                return f"{v.value // 1000}.{(v.value % 1000) // 10}"
    except Exception:
        pass
    return None


def _driver_version():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return out.splitlines()[0] if out else None
    except Exception:
        return None


def environment(device: str) -> Dict:
    """Software, Hardware, SLURM.  Bewusst OHNE Benutzernamen, Pfade oder Schluessel."""
    try:
        import torchvision
        tv = torchvision.__version__
    except Exception as e:
        tv = f"nicht verwendet ({type(e).__name__})"
    cuda = device.startswith("cuda") and torch.cuda.is_available()
    return dict(
        git=git_info(),
        python=platform.python_version(),
        torch=torch.__version__,
        torchvision=tv,
        numpy=np.__version__,
        sklearn=SKLEARN_VERSION,
        cuda_torch_built_with=torch.version.cuda,
        cuda_runtime=_cuda_runtime_version() if cuda else None,
        cuda_driver=_driver_version() if cuda else None,
        cudnn=torch.backends.cudnn.version() if cuda else None,
        gpu_name=torch.cuda.get_device_name(0) if cuda else None,
        gpu_count=torch.cuda.device_count() if cuda else 0,
        device=device,
        hostname=socket.gethostname(),
        platform=platform.platform(terse=True),
        slurm=dict(job_id=os.environ.get("SLURM_JOB_ID"),
                   array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID"),
                   array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID"),
                   job_name=os.environ.get("SLURM_JOB_NAME"),
                   partition=os.environ.get("SLURM_JOB_PARTITION")),
        determinism=dict(cudnn_deterministic=torch.backends.cudnn.deterministic,
                         cudnn_benchmark=torch.backends.cudnn.benchmark,
                         deterministic_algorithms=torch.are_deterministic_algorithms_enabled()),
    )


_NPZ_MD5: Dict[str, str] = {}


def dataset_info(name: str, ds: Dict) -> Dict:
    """Version und Pruefsummen.  MedMNIST: MD5 der npz gegen ``medmnist.INFO``."""
    info = dict(name=name, split="offizieller MedMNIST-v2-Split train/val/test (28x28)",
                sizes=ds.get("split_sizes"), split_md5=ds.get("split_md5"),
                channels=ds["channels"], image_size=ds["size"], n_classes=ds["classes"],
                hflip_allowed=bool(ds["hflip"]), augment=FP.TRAIN["augment"])
    f = DATA / "medmnist" / f"{name}.npz"
    if f.exists():
        if name not in _NPZ_MD5:
            h = hashlib.md5()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            _NPZ_MD5[name] = h.hexdigest()
        info["file"] = f.name
        info["file_md5"] = _NPZ_MD5[name]
        try:
            import medmnist
            want = medmnist.INFO[name].get("MD5")
            info["medmnist_package"] = medmnist.__version__
            info["file_md5_matches_medmnist_info"] = (want == _NPZ_MD5[name]) if want else None
        except Exception:
            info["medmnist_package"] = None
    return info


# =========================================================================== Modell
def build_model(model_key: str, ds: Dict, seed: int, device: str):
    mdef = FP.ALL_MODELS[model_key]
    kw = dict(num_input=ds["channels"], num_output=ds["classes"], image_size=ds["size"])
    kw.update(mdef["model"])
    if mdef["arch"] in FP.HORN_ARCHS:
        kw.setdefault("init_seed", seed)           # wie train.run
    model = ARCHS[mdef["arch"]](**kw).to(device)
    return model, kw


def resolved_kwargs(arch: str, kw: Dict) -> Dict:
    """Alle Konstruktorargumente inklusive Vorgabewerten -- 'vollstaendige Konfiguration'."""
    sig = inspect.signature(ARCHS[arch].__init__)
    out = {n: p.default for n, p in sig.parameters.items()
           if n != "self" and p.default is not inspect.Parameter.empty}
    out.update(kw)
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in out.items()}


def param_counts(model: nn.Module) -> Dict:
    return dict(allocated_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                allocated_total=sum(p.numel() for p in model.parameters()))


def grad_audit(model: nn.Module, xb: torch.Tensor, yb: torch.Tensor) -> Dict:
    """Ein echter Vorwaerts-/Rueckwaertspass auf einer KOPIE (float32, Trainingsmodus).

    Die Kopie verhindert, dass BatchNorm-Laufstatistiken des eigentlichen Modells
    veraendert werden.  Gezaehlt werden Parameter, deren Gradient existiert und nicht
    identisch null ist -- je Tensor und je Element.
    """
    m = copy.deepcopy(model).train()
    m.zero_grad(set_to_none=True)
    F.cross_entropy(m(xb)["class_logits"].float(), yb).backward()
    dead, active_tensors_numel, nonzero_elems = [], 0, 0
    for n, p in m.named_parameters():
        if p.grad is None or not torch.any(p.grad != 0):
            dead.append(dict(name=n, numel=p.numel()))
        else:
            active_tensors_numel += p.numel()
            nonzero_elems += int((p.grad != 0).sum().item())
    del m
    return dict(grad_active_params=active_tensors_numel,
                grad_nonzero_elements=nonzero_elems,
                grad_dead_params=sum(d["numel"] for d in dead),
                grad_dead_tensors=dead,
                audit_batch=int(len(xb)))


@torch.no_grad()
def analytic_conv_linear_macs(model: nn.Module, sample: torch.Tensor) -> Dict:
    """Multiply-Accumulates aller Conv- und Linear-Aufrufe fuer EIN Bild.

    Zaehlt ausschliesslich Faltungen und lineare Schichten (jeder Aufruf, also auch
    die T-fache Wiederverwendung im Oszillatorblock).  Elementweise Operationen
    (Zustandsupdates, Normalisierung, Aktivierungen, Pooling) sind NICHT enthalten --
    diese Zahl ist deshalb kein vollstaendiges Mass fuer den Rechenaufwand.
    """
    m = copy.deepcopy(model).eval()
    acc = dict(conv=0, linear=0, conv_calls=0, linear_calls=0)

    def conv_hook(mod, inp, out):
        k = mod.kernel_size[0] * mod.kernel_size[1]
        acc["conv"] += out.numel() // out.shape[0] * (mod.in_channels // mod.groups) * k
        acc["conv_calls"] += 1

    def lin_hook(mod, inp, out):
        acc["linear"] += out.numel() // out.shape[0] * mod.in_features
        acc["linear_calls"] += 1

    hs = []
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d) or isinstance(mod, nn.Conv1d):
            hs.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hs.append(mod.register_forward_hook(lin_hook))
    m(sample[:1])
    for h in hs:
        h.remove()
    acc["total"] = acc["conv"] + acc["linear"]
    del m
    return acc


def state_elements(model: nn.Module, image_size: int) -> Dict:
    """Rekurrenter Zustand je Bild (Anzahl Werte), analytisch aus der Architektur."""
    name = type(model).__name__
    if name == "HornV2":                     # Zustand lebt auf der Patchflaeche p x p
        p, n_state = model.patch_size, model.cell.n_state
        n = n_state * model.num_nodes * p * p
        return dict(state_elements_per_sample=n, stages=[dict(stage=0, n_state=n_state,
                    channels=model.num_nodes, resolution=p, steps=model.num_timesteps, elements=n)])
    if name == "HornBottleneck":             # Zustand am tiefsten Punkt
        c, r, n_state = model.c_bottleneck, model.res_bottleneck, model.cell.n_state
        n = n_state * c * r * r
        return dict(state_elements_per_sample=n, stages=[dict(stage=len(model._stem_shapes) - 1,
                    n_state=n_state, channels=c, resolution=r, steps=model.steps, elements=n)])
    if name != "HornMultiStage":
        return dict(state_elements_per_sample=0, detail="kein rekurrenter Zustand")
    total, parts = 0, []
    for s, ((c, r), t) in enumerate(zip(model._block_shapes, model.stage_steps)):
        if t > 0:
            n = model.cells[s].n_state * c * r * r
            parts.append(dict(stage=s, n_state=model.cells[s].n_state, channels=c,
                              resolution=r, steps=t, elements=n))
            total += n
    return dict(state_elements_per_sample=total, stages=parts)


# =========================================================================== Evaluation
@torch.no_grad()
def collect_logits(model: nn.Module, x: torch.Tensor, bs: int) -> np.ndarray:
    model.eval()
    out = [model(x[i:i + bs])["class_logits"].float().cpu() for i in range(0, len(x), bs)]
    return torch.cat(out).double().numpy()


def eval_split(model, x, y, n_classes, bs, legacy=False) -> Dict:
    logits = collect_logits(model, x, bs)
    yy = y.cpu().numpy()
    m = classification_metrics(yy, logits, n_classes)
    m["finite"] = bool(np.isfinite(logits).all())
    if legacy:
        m["macro_auroc_legacy_argsort"] = legacy_macro_auroc(yy, softmax_np(logits))
    return m


@torch.no_grad()
def quick_latency(model, sample: torch.Tensor, reps: int = 30, warmup: int = 10) -> Dict:
    """Kurzmessung je Lauf (Inferenz, float32).  Primaer ist ``final_bench.py``."""
    if not sample.is_cuda:
        return {}
    model.eval()
    out = {}
    for bs in (1, 64):
        xb = sample[:1].expand(bs, *sample.shape[1:]).contiguous()
        for _ in range(warmup):
            model(xb)
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); model(xb); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        ts = np.array(ts)
        med = float(np.median(ts))
        out[f"bs{bs}"] = dict(median_ms=med, iqr_ms=float(np.subtract(*np.percentile(ts, [75, 25]))),
                              ms_per_sample=med / bs, samples_per_s=1000.0 * bs / med, reps=reps)
    return out


# =========================================================================== Lauf
@dataclass
class RunSpec:
    tag: str
    kind: str                      # "hp" | "final" | "smoke"
    model_key: str
    dataset: str
    seed: int
    lr: float
    out_dir: Path
    ckpt_dir: Optional[Path] = None
    lr_source: Dict = field(default_factory=dict)
    epochs: Optional[int] = None   # nur "smoke" darf abweichen
    limit: Optional[int] = None    # nur "smoke": Teilmenge je Split


def run_one(spec: RunSpec, device: str = "cuda", allow_dirty: bool = False,
            verbose: bool = True) -> str:
    """Fuehrt einen Lauf idempotent aus.  Rueckgabe: skipped | locked | done | failed."""
    path = Path(spec.out_dir) / f"{spec.tag}.json"
    state, _ = result_state(path)
    if state == "complete":
        if verbose:
            print(f"  [skip] {spec.tag}", flush=True)
        return "skipped"
    if state == "incomplete":
        quarantine(path)
    lock = acquire_lock(path)
    if lock is None:
        print(f"  [lock] {spec.tag} -- Sperrdatei vorhanden (laeuft woanders oder Abbruch)",
              flush=True)
        return "locked"
    t0 = time.time()
    try:
        if verbose:
            print(f"  [run ] {spec.tag}  lr={spec.lr:g}", flush=True)
        res = _train(spec, device, allow_dirty, verbose)
        write_new_result(path, res)
        st, _ = result_state(path)                 # Lesen und Pruefen des Geschriebenen
        if st != "complete":
            raise RuntimeError(f"geschriebenes Ergebnis nicht als vollstaendig lesbar: {st}")
        if verbose:
            b = res["best"]
            te = res.get("test", {})
            print(f"         -> best ep {b['epoch']}  val auroc {b['val'].get('macro_auroc', float('nan')):.4f}"
                  + (f"  test auroc {te['macro_auroc']:.4f} acc {te['accuracy']:.4f}" if te else "")
                  + f"  {time.time() - t0:.0f}s", flush=True)
        return "done"
    except Exception as e:
        tb = traceback.format_exc()
        print(f"  [ERR ] {spec.tag}: {type(e).__name__}: {e}\n{tb}", flush=True)
        fail = Path(spec.out_dir) / f"{spec.tag}.failed-{utc_now().replace(':', '')}.json"
        atomic_write_json(fail, dict(status="failed", tag=spec.tag, kind=spec.kind,
                                     error=f"{type(e).__name__}: {e}", traceback=tb,
                                     utc=utc_now(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                                     host=socket.gethostname()))
        return "failed"
    finally:
        try:
            os.remove(lock)
        except OSError:
            pass


def _train(spec: RunSpec, device: str, allow_dirty: bool, verbose: bool) -> Dict:
    if spec.kind not in ("hp", "final", "smoke"):
        raise ValueError(spec.kind)
    if spec.kind != "smoke" and (spec.epochs is not None or spec.limit is not None):
        raise ValueError("epochs/limit duerfen nur im Smoke-Test abweichen")
    if SKLEARN_VERSION is None:
        raise RuntimeError("scikit-learn fehlt")
    gi = git_info()
    if spec.kind in ("hp", "final") and gi.get("dirty") and not allow_dirty:
        raise RuntimeError(f"Arbeitsbaum nicht sauber ({gi.get('n_changed')} Aenderungen): "
                           "finale Laeufe nur von einem eingecheckten Stand")
    P = dict(FP.TRAIN)
    if spec.epochs is not None:
        P["epochs"] = int(spec.epochs)
    mdef = FP.ALL_MODELS[spec.model_key]
    proto_version, proto_sha = FP.protocol_for(spec.model_key, spec.dataset)
    cuda = device.startswith("cuda")
    use_amp = bool(P["amp"]) and cuda

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    created = utc_now()
    set_seed(spec.seed)
    with_test = spec.kind != "hp"
    ds = load_dataset(spec.dataset, device, with_test=with_test, hashes=True)
    if spec.limit:
        for k in ("xtr", "ytr", "xval", "yval", "xte", "yte"):
            if k in ds:
                ds[k] = ds[k][:spec.limit]
    if not with_test:
        assert "xte" not in ds and "yte" not in ds
    vram_data = torch.cuda.memory_allocated() if cuda else 0

    model, kw = build_model(spec.model_key, ds, spec.seed, device)
    pc = param_counts(model)
    audit = grad_audit(model, ds["xtr"][:P["batch_size"]], ds["ytr"][:P["batch_size"]])
    macs = analytic_conv_linear_macs(model, ds["xtr"][:1])
    reported = model.macs() if hasattr(model, "macs") else None
    st_el = state_elements(model, ds["size"])

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=P["weight_decay"])
    ntr = len(ds["xtr"])
    spe = math.ceil(ntr / P["batch_size"])
    total = spe * P["epochs"]
    warm = max(1, int(P["warmup_frac"] * total))

    def lr_at(s):
        if s < warm:
            return s / warm
        p = (s - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * p))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator(device=device); gen.manual_seed(spec.seed)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if cuda:
        torch.cuda.reset_peak_memory_stats()

    hist: List[Dict] = []
    best_ep, best_auc, best_state, best_val = None, -math.inf, None, None
    nan_events, train_time, eval_time = 0, 0.0, 0.0
    t_start = time.time()
    for ep in range(P["epochs"]):
        model.train()
        if cuda:
            torch.cuda.synchronize()
        te0 = time.perf_counter()
        idx = torch.randperm(ntr, device=device, generator=gen)
        tot_loss, n_ok = 0.0, 0
        for i in range(0, ntr, P["batch_size"]):
            b = idx[i:i + P["batch_size"]]
            xb = augment(ds["xtr"][b], P["augment"], gen, hflip=ds["hflip"])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(xb)["class_logits"].float(), ds["ytr"][b])
            if not torch.isfinite(loss):
                nan_events += 1
                opt.zero_grad(set_to_none=True); sch.step(); continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), P["grad_clip"])
            scaler.step(opt); scaler.update(); sch.step()
            tot_loss += loss.item(); n_ok += 1
        if cuda:
            torch.cuda.synchronize()
        train_time += time.perf_counter() - te0
        ev0 = time.perf_counter()
        vm = eval_split(model, ds["xval"], ds["yval"], ds["classes"], P["eval_batch_size"])
        eval_time += time.perf_counter() - ev0
        hist.append(dict(epoch=ep + 1, train_loss=(tot_loss / n_ok) if n_ok else float("nan"),
                         lr=opt.param_groups[0]["lr"], val=vm, wall_s=time.time() - t_start))
        auc = vm["macro_auroc"]
        if np.isfinite(auc) and auc > best_auc:            # strikt groesser: fruehere Epoche gewinnt
            best_auc, best_ep, best_val = auc, ep + 1, vm
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose and (ep < 2 or (ep + 1) % 10 == 0 or ep == P["epochs"] - 1):
            print(f"    ep {ep + 1:3d}  loss {hist[-1]['train_loss']:.4f}  val acc {vm['accuracy']:.4f}"
                  f"  auroc {auc:.4f}  [{hist[-1]['wall_s']:.0f}s]", flush=True)
    peak_train = torch.cuda.max_memory_allocated() if cuda else 0

    diverged = best_state is None
    if not diverged:
        model.load_state_dict(best_state)
    n_early = min(FP.EARLY_AULC_EPOCHS, len(hist))
    early = [h["val"]["macro_auroc"] for h in hist[:n_early]]

    res = dict(
        schema_version=FP.SCHEMA_VERSION, protocol_version=proto_version,
        protocol_sha256=proto_sha, status="complete", run_id=uuid.uuid4().hex,
        tag=spec.tag, kind=spec.kind, created_utc=created,
        config=dict(model_key=spec.model_key, arch=mdef["arch"], label=mdef["label"],
                    role=mdef["role"], model_kwargs=kw,
                    model_kwargs_resolved=resolved_kwargs(mdef["arch"], kw),
                    dataset=spec.dataset, seed=spec.seed, lr=spec.lr, lr_source=spec.lr_source,
                    train=P, checkpoint_rule=FP.CHECKPOINT_RULE, limit=spec.limit),
        dataset=dataset_info(spec.dataset, ds),
        environment=dict(environment(device), amp=dict(enabled=use_amp, dtype=P["amp_dtype"] if use_amp else None,
                                                       eval_dtype=P["eval_dtype"])),
        model_info=dict(params=pc, grad_audit=audit, analytic_conv_linear_macs=macs,
                        model_reported_macs=reported, state=st_el),
        training=dict(train_time_s=train_time, val_eval_time_s=eval_time,
                      wall_s=time.time() - t_start, epochs_run=len(hist),
                      steps_per_epoch=spe, nan_inf_loss_events=nan_events,
                      diverged=diverged, peak_vram_train_bytes=int(peak_train),
                      vram_dataset_bytes=int(vram_data),
                      peak_vram_train_minus_dataset_bytes=int(peak_train - vram_data)),
        history=hist,
        best=dict(epoch=best_ep, val=best_val or {}, metric=FP.CHECKPOINT_RULE["metric"]),
        val_early_aulc_macro_auroc=dict(epochs=n_early,
                                        value=float(np.mean(early)) if early else float("nan")),
    )

    if spec.kind == "hp":
        return res                                  # kein Testset, keine Testmetriken

    if diverged:
        res["test"] = dict(macro_auroc=float("nan"), accuracy=float("nan"),
                           note="kein endlicher Validierungswert -- Lauf divergiert")
    else:
        res["test"] = eval_split(model, ds["xte"], ds["yte"], ds["classes"],
                                 P["eval_batch_size"], legacy=True)
    res["inference_benchmark_quick"] = quick_latency(model, ds["xtr"][:1]) if cuda else {}
    res["finished_utc"] = utc_now()

    if spec.ckpt_dir is not None and not diverged:
        ck = Path(spec.ckpt_dir) / f"{spec.tag}.pt"
        if ck.exists():
            raise ResultExists(f"Checkpoint {ck} existiert bereits")
        atomic_torch_save(ck, dict(
            schema_version=FP.SCHEMA_VERSION, tag=spec.tag, run_id=res["run_id"],
            model_key=spec.model_key, arch=mdef["arch"], model_kwargs=kw,
            dataset=spec.dataset, seed=spec.seed, lr=spec.lr, best_epoch=best_ep,
            best_val_macro_auroc=best_auc, git_commit=gi.get("commit"),
            protocol_sha256=proto_sha, created_utc=utc_now(),
            state_dict={k: v.cpu() for k, v in model.state_dict().items()}))
        res["checkpoint"] = dict(file=ck.name, sha256=sha256_file(ck))
    return res


def load_checkpoint(path: Path, device: str = "cpu"):
    """Baut das Modell aus einem Checkpoint wieder auf -- ohne Retraining auswertbar."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = ARCHS[ck["arch"]](**ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck

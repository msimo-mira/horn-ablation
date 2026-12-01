"""Eigenstaendiges Trainingsgeruest fuer HORN-v2-Experimente.

Bewusst ohne Lightning/Hydra: exakte Seed-Kontrolle, keine Abhaengigkeit von der
defekten Projektumgebung, und alles Relevante wird als JSON abgelegt.

Datensaetze werden direkt aus den lokalen Rohdateien gelesen (kein torchvision).
"""
from __future__ import annotations

import json, math, os, pickle, random, struct, sys, time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ROOT, add_models_to_syspath  # noqa: E402
from paths import DATA, RESULTS  # noqa: E402

add_models_to_syspath()
from horn_v2 import HornV2  # noqa: E402
from tiny_cnn import TinyCNN  # noqa: E402
from horn_bottleneck import HornBottleneck, HornMultiStage  # noqa: E402
from resnet_small import ResNetSmall  # noqa: E402

ARCHS = {"horn": HornV2, "tinycnn": TinyCNN, "bottleneck": HornBottleneck,
         "multistage": HornMultiStage,
         "resnet": ResNetSmall}

# DATA / RESULTS kommen aus paths.py (Umgebungsvariablen HORN_DATA, HORN_RESULTS)


# --------------------------------------------------------------------------- Daten
def _cifar10():
    tr_x, tr_y = [], []
    for i in range(1, 6):
        with open(DATA / "cifar-10-batches-py" / f"data_batch_{i}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        tr_x.append(d[b"data"]); tr_y.append(d[b"labels"])
    with open(DATA / "cifar-10-batches-py" / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = np.concatenate(tr_x).reshape(-1, 3, 32, 32)
    y = np.concatenate(tr_y)
    return x, y, d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"])


def _idx(path):
    with open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def _mnist():
    r = DATA / "MNIST" / "raw"
    return (_idx(r / "train-images-idx3-ubyte")[:, None], _idx(r / "train-labels-idx1-ubyte"),
            _idx(r / "t10k-images-idx3-ubyte")[:, None], _idx(r / "t10k-labels-idx1-ubyte"))


def _medmnist(flag):
    """MedMNIST v2, offizielle Train/Val/Test-Splits aus der 28x28-npz."""
    def loader():
        z = np.load(DATA / "medmnist" / f"{flag}.npz")
        def img(a):
            a = a if a.ndim == 4 else a[..., None]      # (N,H,W[,C])
            return np.ascontiguousarray(a.transpose(0, 3, 1, 2))
        return (img(z["train_images"]), z["train_labels"].squeeze(-1),
                img(z["val_images"]), z["val_labels"].squeeze(-1),
                img(z["test_images"]), z["test_labels"].squeeze(-1))
    return loader


DATASETS = {
    "cifar10": dict(loader=_cifar10, channels=3, size=32, classes=10, official_val=False,
                    mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616), hflip=True),
    "mnist":   dict(loader=_mnist, channels=1, size=28, classes=10, official_val=False,
                    mean=(0.1307,), std=(0.3081,), hflip=False),
    # MedMNIST: offizielle Splits, Normalisierung wie im MedMNIST-Referenzcode (0.5/0.5)
    "pathmnist":   dict(loader=_medmnist("pathmnist"), channels=3, size=28, classes=9,
                        official_val=True, mean=(.5,) * 3, std=(.5,) * 3, hflip=True),
    "bloodmnist":  dict(loader=_medmnist("bloodmnist"), channels=3, size=28, classes=8,
                        official_val=True, mean=(.5,) * 3, std=(.5,) * 3, hflip=True),
    # Achtung: OrganAMNIST NICHT horizontal spiegeln -- linke/rechte Organe sind
    # verschiedene Klassen.
    "organamnist": dict(loader=_medmnist("organamnist"), channels=1, size=28, classes=11,
                        official_val=True, mean=(.5,), std=(.5,), hflip=False),
    # Die fuenf Datensaetze mit der niedrigsten ResNet-18(28)-Accuracy im
    # offiziellen MedMNIST-Benchmark.
    "retinamnist":  dict(loader=_medmnist("retinamnist"), channels=3, size=28, classes=5,
                         official_val=True, mean=(.5,) * 3, std=(.5,) * 3, hflip=True),
    "tissuemnist":  dict(loader=_medmnist("tissuemnist"), channels=1, size=28, classes=8,
                         official_val=True, mean=(.5,), std=(.5,), hflip=True),
    "dermamnist":   dict(loader=_medmnist("dermamnist"), channels=3, size=28, classes=7,
                         official_val=True, mean=(.5,) * 3, std=(.5,) * 3, hflip=True),
    "octmnist":     dict(loader=_medmnist("octmnist"), channels=1, size=28, classes=4,
                         official_val=True, mean=(.5,), std=(.5,), hflip=True),
    # OrganSMNIST: sagittale Schnitte -- Spiegeln waere hier nicht labelerhaltend.
    "organsmnist":  dict(loader=_medmnist("organsmnist"), channels=1, size=28, classes=11,
                         official_val=True, mean=(.5,), std=(.5,), hflip=False),
}


def _md5(*arrays):
    import hashlib
    h = hashlib.md5()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    return h.hexdigest()


def load_dataset(name, device, val_frac=0.1, seed=42, with_test=True, hashes=False):
    """Laedt einen Datensatz komplett auf ``device``.

    ``with_test=False`` laesst das Testset weg (Hyperparametersuche: es wird dann gar
    nicht erst in den Speicher geholt).  ``hashes=True`` legt unter ``split_md5`` eine
    Pruefsumme je Split (Bilder und Labels, vor der Normalisierung) ab -- damit laesst
    sich nachweisen, dass alle Modelle exakt dieselben Splits gesehen haben.
    """
    spec = DATASETS[name]
    mean = torch.tensor(spec["mean"], device=device).view(1, -1, 1, 1)
    std = torch.tensor(spec["std"], device=device).view(1, -1, 1, 1)

    def prep(a):
        t = torch.from_numpy(np.ascontiguousarray(a)).to(device).float().div_(255.0)
        return (t - mean) / std

    if spec["official_val"]:
        xtr, ytr, xval, yval, xte, yte = spec["loader"]()
    else:
        xa, ya, xte, yte = spec["loader"]()
        perm = np.random.default_rng(seed).permutation(len(xa))
        n_val = int(val_frac * len(xa))
        vi, ti = perm[:n_val], perm[n_val:]
        xtr, ytr, xval, yval = xa[ti], ya[ti], xa[vi], ya[vi]

    out = dict(
        xtr=prep(xtr), ytr=torch.from_numpy(np.asarray(ytr)).to(device).long(),
        xval=prep(xval), yval=torch.from_numpy(np.asarray(yval)).to(device).long(),
        hflip=spec["hflip"], **{k: spec[k] for k in ("channels", "size", "classes")})
    if with_test:
        out.update(xte=prep(xte), yte=torch.from_numpy(np.asarray(yte)).to(device).long())
    if hashes:
        out["split_md5"] = dict(train=_md5(xtr, ytr), val=_md5(xval, yval),
                                test=_md5(xte, yte))
        out["split_sizes"] = dict(train=int(len(xtr)), val=int(len(xval)), test=int(len(xte)))
    return out


def augment(x, policy, gen, hflip=True):
    """Label-erhaltende Augmentierung auf dem Batch (GPU, kein Dataloader noetig)."""
    if policy == "none":
        return x
    b, c, h, w = x.shape
    if policy in ("mild", "strong"):
        if hflip:
            flip = torch.rand(b, device=x.device, generator=gen) < 0.5
            x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        pad = 4 if policy == "strong" else 2
        xp = F.pad(x, (pad,) * 4, mode="reflect")
        ox = torch.randint(0, 2 * pad + 1, (2,), device=x.device, generator=gen)
        x = xp[:, :, ox[0]:ox[0] + h, ox[1]:ox[1] + w]
    if policy == "strong":
        x = x + 0.05 * torch.randn(x.shape, device=x.device, generator=gen)
    return x


def corrupt(x, kind, sev, gen):
    """Deterministische Testzeit-Stoerungen. Training bleibt davon unberuehrt."""
    if kind == "clean":
        return x
    if kind == "noise":
        return x + sev * torch.randn(x.shape, device=x.device, generator=gen)
    if kind == "blur":
        k = torch.tensor([1.0, 2.0, 1.0], device=x.device)
        k = (k[:, None] * k[None, :]); k = k / k.sum()
        k = k.expand(x.shape[1], 1, 3, 3)
        out = x
        for _ in range(int(sev)):
            out = F.conv2d(F.pad(out, (1, 1, 1, 1), mode="reflect"), k, groups=x.shape[1])
        return out
    if kind == "bright":
        return x + sev
    if kind == "contrast":
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        return m + (x - m) * sev
    if kind == "shift":
        return torch.roll(x, shifts=(int(sev), int(sev)), dims=(2, 3))
    raise ValueError(kind)


CORRUPTIONS = [("clean", 0.0), ("noise", 0.1), ("noise", 0.25), ("blur", 1), ("blur", 3),
               ("bright", 0.3), ("contrast", 0.6), ("contrast", 1.6), ("shift", 3)]


@torch.no_grad()
def evaluate_corrupted(model, x, y, device):
    """Accuracy UND Macro-AUROC je Stoerung.

    AUROC ist noetig, weil Accuracy auf unbalancierten Datensaetzen nicht zwischen
    "degradiert zur Mehrheitsklasse" und "behaelt Information" unterscheidet.
    """
    gen = torch.Generator(device=device); gen.manual_seed(12345)
    acc_out, auc_out = {}, {}
    for kind, sev in CORRUPTIONS:
        a, u = evaluate(model, corrupt(x, kind, sev, gen), y)
        acc_out[f"{kind}_{sev}"] = a
        auc_out[f"{kind}_{sev}"] = u
    return acc_out, auc_out


# --------------------------------------------------------------------------- Config
@dataclass
class Cfg:
    dataset: str = "cifar10"
    seed: int = 1
    epochs: int = 40
    batch_size: int = 512
    lr: float = 3e-3
    weight_decay: float = 1e-4
    warmup_frac: float = 0.05
    augment: str = "none"
    arch: str = "horn"
    grad_clip: float = 1.0
    amp: bool = True
    model: Dict = field(default_factory=dict)
    tag: str = ""


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, x, y, bs=1024):
    """Accuracy und Macro-AUROC (One-vs-Rest).

    Seit 25.09.2026 ueber ``metrics.macro_auroc_ovr`` (sklearn, Gleichstaende mit
    Mittelrang).  Vorher wurden Raenge per ``argsort(argsort)`` vergeben, was bei
    gleichen Scores falsch ist; alle JSONs bis E31 enthalten noch diese Werte.
    """
    from metrics import macro_auroc_ovr
    model.eval()
    correct, probs = 0, []
    for i in range(0, len(x), bs):
        lg = model(x[i:i + bs])["class_logits"].float()
        correct += (lg.argmax(1) == y[i:i + bs]).sum().item()
        probs.append(torch.softmax(lg, 1))
    p = torch.cat(probs)
    auroc, _ = macro_auroc_ovr(y.cpu().numpy(), p.cpu().double().numpy())
    return correct / len(x), auroc


# --------------------------------------------------------------------------- Intrinsics
def collect_intrinsics(model):
    """Zusammenfassung UND vollstaendige (omega, gamma, alpha, zeta)-Vektoren.

    ``model.intrinsics`` gibt es nur in ``HornV2`` und ``HornBottleneck``.  In
    ``HornMultiStage`` sitzt je Stufe ein eigenes ``Intrinsics``-Modul unter
    ``cells.<s>.intr`` -- deshalb wurden fuer MultiStage-Laeufe bisher gar keine
    Diagnosen gespeichert.  Hier werden alle Module eingesammelt.

    Rueckgabe: (summary, full).  ``summary`` ist die Diagnose des OBERSTEN Moduls
    (rueckwaertskompatibel zu allen bisherigen JSONs), ``full`` eine Liste mit einem
    Eintrag je Modul: Name, Knotenzahl und die gelernten Vektoren.
    """
    mods = [(n, m) for n, m in model.named_modules()
            if type(m).__name__ == "Intrinsics"]
    if not mods:
        return {}, []
    full = []
    for name, m in mods:
        with torch.no_grad():
            al, om, ga = m()
        om = om.flatten().float().cpu()
        ga = ga.flatten().float().cpu()
        al = al.flatten().float().cpu()
        zeta = (ga / om.clamp(min=1e-8))
        full.append(dict(module=name or "intrinsics", n=int(om.numel()),
                         omega=om.tolist(), gamma=ga.tolist(),
                         alpha=al.tolist(), zeta=zeta.tolist(),
                         diagnostics=m.diagnostics()))
    top = getattr(model, "intrinsics", None)
    summary = top.diagnostics() if top is not None else mods[0][1].diagnostics()
    return summary, full


def run(cfg: Cfg, device="cuda", verbose=True) -> Dict:
    set_seed(cfg.seed)
    ds = load_dataset(cfg.dataset, device)
    mkw = dict(num_input=ds["channels"], num_output=ds["classes"], image_size=ds["size"])
    mkw.update(cfg.model)
    if cfg.arch in ("horn", "bottleneck", "multistage"):
        mkw.setdefault("init_seed", cfg.seed)
    model = ARCHS[cfg.arch](**mkw).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    macs = model.macs()

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ntr = len(ds["xtr"])
    steps_per_epoch = math.ceil(ntr / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    warm = max(1, int(cfg.warmup_frac * total))

    def lr_at(s):
        if s < warm:
            return s / warm
        p = (s - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * p))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator(device=device); gen.manual_seed(cfg.seed)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)

    hist, t0, step = [], time.time(), 0
    best_val, best_state, nan_events = -1.0, None, 0
    for ep in range(cfg.epochs):
        model.train()
        idx = torch.randperm(ntr, device=device, generator=gen)
        tot_loss = 0.0
        for i in range(0, ntr, cfg.batch_size):
            b = idx[i:i + cfg.batch_size]
            xb = augment(ds["xtr"][b], cfg.augment, gen, hflip=ds["hflip"])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
                loss = F.cross_entropy(model(xb)["class_logits"].float(), ds["ytr"][b])
            if not torch.isfinite(loss):
                nan_events += 1
                opt.zero_grad(set_to_none=True); step += 1; sch.step(); continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update(); sch.step()
            tot_loss += loss.item(); step += 1
        va, vauc = evaluate(model, ds["xval"], ds["yval"])
        hist.append(dict(epoch=ep, train_loss=tot_loss / steps_per_epoch, val_acc=va,
                         val_auroc=vauc, wall=time.time() - t0))
        if va > best_val:
            best_val = va
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose and (ep < 3 or (ep + 1) % 10 == 0 or ep == cfg.epochs - 1):
            print(f"    ep {ep:3d}  loss {hist[-1]['train_loss']:.4f}  val {va:.4f}  "
                  f"auroc {vauc:.4f}  [{hist[-1]['wall']:.0f}s]", flush=True)

    model.load_state_dict(best_state)
    te, teauc = evaluate(model, ds["xte"], ds["yte"])
    corr, corr_auc = evaluate_corrupted(model, ds["xte"], ds["yte"], device)
    diag, diag_full = collect_intrinsics(model)
    res = dict(cfg=asdict(cfg), params=n_par, macs=macs, history=hist,
               best_val_acc=best_val, test_acc=te, test_auroc=teauc, corrupted=corr, corrupted_auroc=corr_auc,
               wall_total=time.time() - t0, nan_events=nan_events, intrinsics=diag,
               intrinsics_full=diag_full,
               T=getattr(model, "num_timesteps", 1))
    return res


def save(res, name):
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return p


if __name__ == "__main__":
    # Schneller Durchsatz-Test
    cfg = Cfg(epochs=2, model=dict(num_nodes=32, patch_size=4, cell="dho"))
    r = run(cfg)
    print(json.dumps({k: r[k] for k in ("params", "macs", "T", "best_val_acc", "wall_total")}, indent=1))

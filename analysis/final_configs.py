"""Finale Konfigurationsuebersicht und Architektur-Audit (vor den finalen Laeufen).

Baut jedes finale Modell fuer jeden der drei Datensaetze und misst:

* allokierte trainierbare Parameter
* gradientenaktive Parameter nach einem echten Trainingsbatch (erste 512 Bilder des
  offiziellen Trainingssplits, float32, Kopie des Modells)
* rekurrenten Zustand je Bild
* ``analytic_conv_linear_macs`` je Bild (Hooks auf Conv/Linear, jeder Aufruf)
* ``profiled_supported_flops`` je Bild (``torch.utils.flop_counter``; zaehlt nur die
  vom Profiler unterstuetzten Operationen, im Wesentlichen Conv und MatMul --
  elementweise Operationen fehlen)
* ``elementwise_op_outputs`` je Bild: Summe der Ausgabeelemente aller Tensor-
  operationen AUSSER Conv/MatMul/reinen Umformungen -- eine grobe Groesse fuer den
  elementweisen Anteil (Zustandsupdates, Normalisierung, Aktivierung, Pooling);
  keine FLOPs

Schreibt ``analysis/final/final_configs.json`` und ``FINAL_KONFIGURATION.md``.

    python analysis/final_configs.py            # CPU genuegt
"""
from __future__ import annotations

import json, sys
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_protocol as FP  # noqa: E402
import final_train as FT  # noqa: E402
from paths import ROOT  # noqa: E402
from train import load_dataset  # noqa: E402

OUT_JSON = ROOT / "analysis" / "final" / "final_configs.json"
OUT_MD = ROOT / "FINAL_KONFIGURATION.md"
# --ext: Erweiterung vom 29.09. (alle 16 Modelle, alle 8 Datensaetze) in eigene Dateien
EXT = "--ext" in sys.argv
if EXT:
    OUT_JSON = ROOT / "analysis" / "final" / "final_configs_ext.json"
    OUT_MD = ROOT / "FINAL_KONFIGURATION_ERWEITERUNG.md"
MODELS = FP.ALL_MODELS if EXT else FP.MODELS
DATASETS = FP.ALL_DATASETS if EXT else FP.DATASETS
PROTO = (FP.EXT_VERSION, FP.ext_protocol_sha256()) if EXT else (FP.PROTOCOL_VERSION, FP.protocol_sha256())

_MATMUL = {"convolution", "addmm", "mm", "bmm", "matmul", "linear", "_convolution",
           "cudnn_convolution", "mkldnn_convolution", "convolution_overrideable"}
_SHAPE = {"view", "_unsafe_view", "reshape", "expand", "permute", "t", "transpose",
          "unsqueeze", "squeeze", "slice", "select", "detach", "alias", "as_strided",
          "clone", "contiguous", "_to_copy", "copy_", "empty_like", "zeros_like", "zeros",
          "empty", "lift_fresh", "stack", "cat", "split", "unbind", "flatten", "new_zeros",
          "full", "scalar_tensor", "_local_scalar_dense", "fill_", "ones_like"}


class _Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.elems, self.ops = 0, Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func.__name__.split(".")[0]
        if name not in _MATMUL and name not in _SHAPE:
            outs = out if isinstance(out, (tuple, list)) else (out,)
            n = sum(o.numel() for o in outs if isinstance(o, torch.Tensor))
            self.elems += n
            self.ops[name] += n
        return out


@torch.no_grad()
def elementwise_outputs(model, sample):
    m = model.eval()
    with _Count() as c:
        m(sample[:1])
    return int(c.elems), dict(c.ops.most_common(12))


@torch.no_grad()
def profiled_flops(model, sample):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        model.eval()(sample[:1])
    return int(fc.get_total_flops())


UPDATES = {
    "dho": "y <- e^(-2γh)·y + h·(α·tanh(u + g·K(y)) − ω²·x);  x <- x + h·y",
    "inertia": "y <- e^(-2γh)·y + h·α·tanh(u + g·K(y));  x <- x + h·y",
    "leaky": "x <- (1 − 2γh)·x + h·α·tanh(u + g·K(x))",
    "residual": "x <- x + h·α·tanh(u + g·K(x))",
}


def main():
    rows = []
    for ds_name in DATASETS:
        ds = load_dataset(ds_name, "cpu", with_test=False, hashes=True)
        xb, yb = ds["xtr"][:512], ds["ytr"][:512]
        for key, mdef in MODELS.items():
            torch.manual_seed(0)
            model, kw = FT.build_model(key, ds, seed=1, device="cpu")
            pc = FT.param_counts(model)
            au = FT.grad_audit(model, xb, yb)
            macs = FT.analytic_conv_linear_macs(model, xb)
            ew, ew_ops = elementwise_outputs(model, xb)
            row = dict(model_key=key, label=mdef["label"], role=mdef["role"],
                       priority=mdef["priority"], wave=mdef["wave"], arch=mdef["arch"],
                       model_kwargs=mdef["model"], lr_grid=mdef["lr_grid"], dataset=ds_name,
                       params_allocated=pc["allocated_trainable"],
                       params_grad_active=au["grad_active_params"],
                       params_grad_dead=au["grad_dead_params"],
                       grad_dead_tensors=[d["name"] for d in au["grad_dead_tensors"]],
                       state=FT.state_elements(model, ds["size"]),
                       analytic_conv_linear_macs=macs,
                       model_reported_macs=model.macs(),
                       profiled_supported_flops=profiled_flops(model, xb),
                       elementwise_op_outputs=ew, elementwise_top_ops=ew_ops,
                       state_update=UPDATES.get(mdef["model"].get("cell")),
                       split_md5=ds["split_md5"])
            rows.append(row)
            print(f"  {ds_name:12} {key:12} params {pc['allocated_trainable']:>9,}  aktiv "
                  f"{au['grad_active_params']:>9,}  MACs {macs['total'] / 1e6:7.2f} M  "
                  f"elementw. {ew / 1e6:6.2f} M  Zustand {row['state']['state_elements_per_sample']:>6,}",
                  flush=True)
        del ds
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(dict(protocol_sha256=PROTO[1],
                                        protocol=FP.ext_protocol_dict() if EXT else FP.protocol_dict(), rows=rows),
                                   indent=1, default=list), encoding="utf-8")
    write_md(rows)
    print(f"\n-> {OUT_JSON.relative_to(ROOT)}\n-> {OUT_MD.relative_to(ROOT)}")


def _f(n):
    return f"{n:,}".replace(",", ".")


def write_md(rows):
    L = ["# Finale Konfiguration — BVM 2027", "",
         f"> Erzeugt von `analysis/final_configs.py{' --ext' if EXT else ''}`. Protokoll `{PROTO[0]}`, "
         f"SHA-256 `{PROTO[1][:16]}…`. Maschinenlesbar: "
         "[`analysis/final/final_configs.json`](analysis/final/final_configs.json).", "",
         "## Modelle", "",
         "| Schlüssel | Modell | Zweck | Priorität | Konfiguration | LR-Gitter |",
         "|---|---|---|---|---|---|"]
    for k, m in MODELS.items():
        cfg = ", ".join(f"{a}={b}" for a, b in m["model"].items())
        L.append(f"| `{k}` | {m['label']} | {m['role']} | {m['priority']} (Welle {m['wave']}) | "
                 f"`{m['arch']}`: {cfg} | {', '.join(f'{x:g}' for x in m['lr_grid'])} |")
    L += ["", "## Parameter, Zustand und Rechenaufwand je Bild", "",
          "Parameter: allokiert / mit Gradient ≠ 0 nach einem echten Trainingsbatch. "
          "**Conv/Linear-MACs** zählen nur Faltungen und lineare Schichten (jeder Aufruf, "
          "also auch die 8 Oszillatorschritte). **Elementweise Ausgaben** ist die Summe der "
          "Ausgabeelemente aller übrigen Tensoroperationen (Zustandsupdate, Normalisierung, "
          "Aktivierung, Pooling) — eine grobe Größe, keine FLOPs. Beide Zahlen sind "
          "**kein** vollständiges Maß des Rechenaufwands; maßgeblich sind die gemessenen "
          "Laufzeiten (`final_bench.py`).", ""]
    for ds_name in DATASETS:
        L += [f"### {ds_name}", "",
              "| Modell | Parameter | gradientenaktiv | ohne Gradient | Zustand je Bild | "
              "Conv/Linear-MACs | profilierte FLOPs | elementweise Ausgaben |",
              "|---|---:|---:|---|---:|---:|---:|---:|"]
        for r in (r for r in rows if r["dataset"] == ds_name):
            dead = ", ".join(t.split(".")[-1] for t in r["grad_dead_tensors"]) or "—"
            st = r["state"]["state_elements_per_sample"]
            L.append(f"| {r['label']} | {_f(r['params_allocated'])} | {_f(r['params_grad_active'])} | "
                     f"{dead} | {_f(st) if st else '—'} | "
                     f"{r['analytic_conv_linear_macs']['total'] / 1e6:.2f} M | "
                     f"{r['profiled_supported_flops'] / 1e6:.2f} M | "
                     f"{r['elementwise_op_outputs'] / 1e6:.2f} M |")
        L.append("")
    L += ["## Zustandsupdates der mechanistischen Leiter", "",
          "Alle vier Varianten sind **dieselbe** MultiStage-Architektur (Conv-Stem, 8 "
          "Oszillatorschritte auf der ersten Stufe, separable Kopplung K, GroupNorm+SiLU), "
          "nur die Zelle wechselt. Allokierte Parameter und Conv/Linear-MACs sind identisch; "
          "**nicht** identisch sind der Zustandsspeicher (2 gegen 1 Variable je Knoten und "
          "Ort) und die elementweisen Operationen je Schritt. Deshalb heißt es im Paper "
          "„identische Conv/Linear-MACs“, nicht „gleicher Rechenaufwand“.", "",
          "| Zelle | Zustandsupdate je Schritt | Zustandsvariablen | ungenutzte Intrinsics |",
          "|---|---|---:|---|"]
    ex = {r["model_key"]: r for r in rows if r["dataset"] == FP.DEV_DATASET}
    for cell in ("dho", "inertia", "leaky", "residual"):
        r = ex[f"ms_{cell}"]
        n_state = r["state"]["stages"][0]["n_state"]
        dead = ", ".join(t.split(".")[-1] for t in r["grad_dead_tensors"]) or "keine"
        L.append(f"| `{cell}` | `{UPDATES[cell]}` | {n_state} | {dead} |")
    L += ["", "u: Stem-Merkmale (in jedem Schritt eingespeist), g = C^(-1/2), h = 1. Ungenutzte "
          "Intrinsics bekommen keinen Gradienten; sie sind im Parameterbudget enthalten "
          "(12 bzw. 24 von rund 14.200 Parametern, < 0,2 %).", ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

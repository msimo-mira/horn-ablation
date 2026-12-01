"""Audit: welche Parameter bekommen im Vorwaertspass nie einen Gradienten?

Anlass: in der besten Konfiguration (MultiStage, stage_steps=(8,0,0)) werden die
Kopplungen und Intrinsics der Stufen 1 und 2 im Konstruktor angelegt, aber nie
aufgerufen -- 3.888 von 18.142 Parametern.  Alle Vergleiche "bei gleicher
Parameterzahl" haben HORN damit schlechter gerechnet, als es ist.

Dieses Skript geht ueber ALLE in results/ verwendeten Konfigurationen und meldet,
welche davon betroffen sind.  Laeuft auf der CPU, braucht keine GPU.

Aufruf:  python analysis/audit_dead_params.py
"""
from __future__ import annotations

import json, sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import ARCHS, DATASETS, RESULTS  # noqa: E402


def dead_params(arch, model_kw, channels, classes, size):
    torch.manual_seed(0)
    m = ARCHS[arch](num_input=channels, num_output=classes, image_size=size, **model_kw)
    total = sum(p.numel() for p in m.parameters())
    m(torch.randn(2, channels, size, size))["class_logits"].sum().backward()
    dead = [(n, p.numel()) for n, p in m.named_parameters()
            if p.grad is None or p.grad.abs().sum().item() == 0.0]
    return total, dead


def main():
    seen, rows = {}, []
    for f in sorted(RESULTS.glob("*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        c = d.get("cfg") or {}
        arch, ds = c.get("arch"), c.get("dataset")
        if arch not in ARCHS or ds not in DATASETS:
            continue
        kw = dict(c.get("model") or {})
        kw.pop("init_seed", None)
        key = (arch, ds, json.dumps(kw, sort_keys=True))
        if key in seen:
            seen[key]["tags"].append(f.stem)
            continue
        spec = DATASETS[ds]
        try:
            total, dead = dead_params(arch, kw, spec["channels"], spec["size"],
                                      spec["classes"]) if False else dead_params(
                arch, kw, spec["channels"], spec["classes"], spec["size"])
        except Exception as e:                       # Konfiguration nicht baubar
            seen[key] = dict(skip=str(e)[:60], tags=[f.stem])
            continue
        seen[key] = dict(arch=arch, ds=ds, kw=kw, total=total,
                         n_dead=sum(k for _, k in dead),
                         names=sorted({n.rsplit(".", 1)[0] for n, _ in dead}),
                         tags=[f.stem])

    print(f"{len(seen)} verschiedene Konfigurationen geprueft\n")
    bad = [v for v in seen.values() if v.get("n_dead")]
    if not bad:
        print("Keine Konfiguration mit toten Parametern.")
    bad.sort(key=lambda v: -v["n_dead"] / v["total"])
    print(f"{'arch':11}{'Datensatz':13}{'gesamt':>9}{'tot':>8}{'Anteil':>8}  Konfiguration")
    for v in bad:
        short = {k: v["kw"][k] for k in ("width", "stage_steps", "steps", "cell",
                                         "coupling", "coupling_every")
                 if k in v["kw"]}
        print(f"{v['arch']:11}{v['ds']:13}{v['total']:>9,}{v['n_dead']:>8,}"
              f"{v['n_dead']/v['total']:>7.1%}  {short}")
        print(f"{'':41}betroffen: {', '.join(v['names'])}")
        print(f"{'':41}{len(v['tags'])} Laeufe, z.B. {v['tags'][0]}")
    n_runs = sum(len(v["tags"]) for v in bad)
    print(f"\nInsgesamt {n_runs} Laeufe mit toten Parametern.")


if __name__ == "__main__":
    main()

"""Friert die Learning Rate je Datensatz x Modell x Readout ein (SEQ_PROTOKOLL.md §7).

Quelle sind die Suchlaeufe der Phase ``lr`` (Seed 0, 30 Epochen, 128 Knoten).  Eingefroren
wird erst, wenn **jede** Zeile der Joblisten ``lr_v1``-``lr_v3`` ein Ergebnis hat
(``complete`` oder ``diverged``).  Die Dateien in ``results/seq/frozen/`` werden exklusiv
geschrieben; ein vorhandener Wert wird nie ersetzt.

    python analysis/seq_freeze.py --dry      # Vollstaendigkeit pruefen, Auswahl zeigen
    python analysis/seq_freeze.py            # einfrieren
"""
from __future__ import annotations

import argparse, json, math, os, shlex, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seq_protocol as SP  # noqa: E402
from paths import RESULTS, ROOT  # noqa: E402

FROZEN = RESULTS / "seq" / "frozen"


def select_lr(cands: list[dict]) -> dict:
    """``cands``: [{lr, status, val, ...}] -> {lr, val, at_grid_edge}.  Regel aus §7."""
    ok = [c for c in cands if c["status"] == "complete" and c["val"] is not None
          and math.isfinite(c["val"])]
    if not ok:
        raise ValueError("kein vollstaendig gelaufener Suchlauf -- nichts waehlbar")
    best = sorted(ok, key=lambda c: (-c["val"], c["lr"]))[0]
    lrs = [c["lr"] for c in cands]
    return dict(lr=best["lr"], val=best["val"],
                at_grid_edge=best["lr"] in (min(lrs), max(lrs)),
                searched=sorted(set(lrs)))


def check_complete() -> list[str]:
    """Zeilen der Joblisten ohne Ergebnis (leer = vollstaendig)."""
    import seq_jobs as SJ
    import seq_train as ST
    missing = []
    for jf in SP.LR_SEARCH["jobfiles"]:
        for line in SJ.read_lines(ROOT / jf):
            args = ST.parse(shlex.split(line))
            p = ST.result_path(args)
            st = json.loads(p.read_text(encoding="utf-8")).get("status") if p.exists() else None
            if st not in ("complete", "diverged"):
                missing.append(f"{jf}: {ST.make_tag(args)} ({st or 'fehlt'})")
    return missing


def candidates(dataset: str, model_key: str) -> list[dict]:
    m, S = SP.MODELS[model_key], SP.LR_SEARCH
    prim = SP.DATASETS[dataset]["primary"]
    out = []
    for f in sorted((RESULTS / "seq" / S["phase"]).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        c = r["config"]
        if (c["dataset"], c["model"], c["seed"], c["epochs"]) != (dataset, m["model"], S["seed"], S["epochs"]):
            continue
        if m["model"] != "cnn1d" and (c["model_cfg"].get("readout") != m["readout"]
                                      or c["model_cfg"].get("num_nodes") != S["nodes"]):
            continue
        best = r.get("best") or {}
        out.append(dict(lr=c["lr"], status=r["status"], tag=r["tag"], run_id=r["run_id"],
                        val=(best.get("val") or {}).get(prim), best_epoch=best.get("epoch")))
    return out


def exclusive_json(path: Path, obj) -> bool:
    """Schreibt nur, wenn die Datei noch nicht existiert.  True = neu geschrieben."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    missing = check_complete()
    if missing:
        print(f"{len(missing)} Suchlaeufe ohne Ergebnis -- nichts eingefroren:")
        print("\n".join("  " + m for m in missing[:20]))
        raise SystemExit(1)
    import final_train as FT
    for ds in SP.DATASETS:
        print(f"{ds} ({SP.DATASETS[ds]['primary']})")
        for mk in SP.MODELS:
            cands = candidates(ds, mk)
            sel = select_lr(cands)
            line = (f"  {mk:15} lr {sel['lr']:<6g} val {sel['val']:.4f}"
                    + ("  RAND" if sel["at_grid_edge"] else "")
                    + f"  gesucht {', '.join(f'{x:g}' for x in sel['searched'])}"
                    + "".join(f"  [{c['lr']:g} divergiert]" for c in cands if c["status"] != "complete"))
            if not a.dry:
                obj = dict(dataset=ds, model_key=mk, **SP.MODELS[mk], **sel, candidates=cands,
                           rule=SP.LR_SELECTION, protocol_version=SP.PROTOCOL_VERSION,
                           protocol_sha256=SP.protocol_sha256(), created_utc=FT.utc_now())
                new = exclusive_json(FROZEN / SP.frozen_name(ds, mk), obj)
                line += "" if new else "  (war schon eingefroren, unveraendert)"
            print(line)


if __name__ == "__main__":
    main()

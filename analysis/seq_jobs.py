"""Joblisten fuer die Zeitreihen-Experimente auf dem Cluster.

Eine Jobliste (``configs/seq/<name>.txt``) hat je Zeile die Argumente fuer
``seq_train.py``; ``#`` leitet Kommentare ein.  ``scripts/slurm_seq.sh`` fuehrt Zeile(n)
je Array-Task aus, ``scripts/seq_submit.sh`` schickt eine Liste ab.

    python analysis/seq_jobs.py grid --phase lr --datasets sleepedf20 ptbxl_super \\
        --models dho inertia leaky residual cnn1d --lrs 1e-3 3e-3 1e-2 --seeds 0 \\
        --epochs 30 > configs/seq/lr.txt
    python analysis/seq_jobs.py status configs/seq/lr.txt     # fertig / offen je Zeile
    python analysis/seq_jobs.py count configs/seq/lr.txt
    python analysis/seq_jobs.py line configs/seq/lr.txt 3     # Zeile 3 (1-basiert)
"""
from __future__ import annotations

import argparse, itertools, json, shlex, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def read_lines(path: str) -> list[str]:
    out = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def grid(a) -> None:
    print(f"# erzeugt mit: python analysis/seq_jobs.py {' '.join(shlex.quote(v) for v in sys.argv[1:])}")
    for ds, model, lr, seed in itertools.product(a.datasets, a.models, a.lrs, a.seeds):
        readouts = ["last"] if model == "cnn1d" else a.readouts
        for ro in readouts:
            parts = [f"--phase {a.phase}", f"--dataset {ds}", f"--model {model}",
                     f"--readout {ro}", f"--lr {lr:g}", f"--seed {seed}",
                     f"--epochs {a.epochs}", f"--nodes {a.nodes}"]
            if a.extra:
                parts.append(a.extra)
            print(" ".join(parts))


def status(path: str) -> int:
    import seq_train as ST
    open_ = 0
    for i, line in enumerate(read_lines(path), 1):
        args = ST.parse(shlex.split(line))
        state = "offen"
        if args.protocol:                    # Phase, Tag und LR setzt erst das Protokoll
            try:
                ST.apply_protocol(args)
            except SystemExit as e:
                state = f"blockiert ({e})"
        res = ST.result_path(args)
        if res.exists():
            try:
                state = json.loads(res.read_text(encoding="utf-8")).get("status", "?")
            except Exception:
                state = "defekt"
        open_ += state != "complete"
        print(f"{i:4d}  {state:9}  {ST.make_tag(args)}")
    print(f"{open_} von {len(read_lines(path))} nicht fertig")
    return open_


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--phase", required=True)
    g.add_argument("--datasets", nargs="+", required=True)
    g.add_argument("--models", nargs="+", required=True)
    g.add_argument("--readouts", nargs="+", default=["last"])
    g.add_argument("--lrs", nargs="+", type=float, required=True)
    g.add_argument("--seeds", nargs="+", type=int, default=[0])
    g.add_argument("--epochs", type=int, default=30)
    g.add_argument("--nodes", type=int, default=128)
    g.add_argument("--extra", default="", help="weitere Argumente fuer jede Zeile")
    for name in ("status", "count"):
        sub.add_parser(name).add_argument("file")
    ln = sub.add_parser("line")
    ln.add_argument("file"); ln.add_argument("index", type=int)
    a = ap.parse_args()
    if a.cmd == "grid":
        grid(a)
    elif a.cmd == "count":
        print(len(read_lines(a.file)))
    elif a.cmd == "line":
        lines = read_lines(a.file)
        if not 1 <= a.index <= len(lines):
            raise SystemExit(f"Zeile {a.index} gibt es nicht (1..{len(lines)})")
        print(lines[a.index - 1])
    else:
        raise SystemExit(1 if status(a.file) else 0)

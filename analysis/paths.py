"""Zentrale Pfadauflösung — funktioniert lokal wie auf dem Cluster.

Historie: die Experimentskripte lagen ursprünglich **neben** dem Repository, die
Modelle entsprechend unter ``<repo>/src/...``.  Seit dem Umzug liegt ``analysis/``
**im** Repository, die Modelle also unter ``src/...``.  Damit kein Skript an der
Stelle kaputtgeht, an der es gerade ausgecheckt ist, werden hier beide Layouts
probiert.

Überschreiben per Umgebungsvariable (auf einem Cluster der Normalfall; dort gehören
Daten, Ergebnisse und Checkpoints auf ein schnelles Scratch-Dateisystem, nicht ins
Checkout):

    HORN_DATA=<scratch>/horn-data
    HORN_RESULTS=<scratch>/horn-results
    HORN_CHECKPOINTS=<scratch>/horn-checkpoints

Checkpoints landen lokal in ``checkpoints/`` (per .gitignore ausgeschlossen).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_MODELS_REL = "src/models/architectures/classification"
_LAYOUTS = (ROOT, ROOT / "mira-horn" / "HORN")


def _first_existing(rel: str) -> Path:
    """Erster existierender Kandidat über beide Layouts; sonst der bevorzugte."""
    for base in _LAYOUTS:
        p = base / rel
        if p.exists():
            return p
    return _LAYOUTS[0] / rel


def _env_or(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


MODELS = _first_existing(_MODELS_REL)
DATA = _env_or("HORN_DATA", _first_existing("data"))
RESULTS = _env_or("HORN_RESULTS", ROOT / "results")
FIGURES = _env_or("HORN_FIGURES", ROOT / "figures")
CHECKPOINTS = _env_or("HORN_CHECKPOINTS", ROOT / "checkpoints")

RESULTS.mkdir(parents=True, exist_ok=True)


def add_models_to_syspath() -> Path:
    """Macht ``horn_v2``, ``tiny_cnn`` usw. importierbar.  Gibt den Pfad zurück."""
    import sys
    s = str(MODELS)
    if s not in sys.path:
        sys.path.insert(0, s)
    return MODELS


if __name__ == "__main__":
    print(f"ROOT     {ROOT}")
    print(f"MODELS   {MODELS}   {'ok' if MODELS.exists() else 'FEHLT'}")
    print(f"DATA     {DATA}   {'ok' if DATA.exists() else 'FEHLT'}")
    print(f"RESULTS  {RESULTS}   ({len(list(RESULTS.glob('*.json')))} JSON)")
    print(f"FIGURES  {FIGURES}")
    print(f"CKPT     {CHECKPOINTS}")

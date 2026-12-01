"""Datensätze bereitstellen — für einen frischen Checkout auf dem Cluster.

Die Rohdaten liegen bewusst **nicht** im Repository (901 MB, `/data/` ist in
`.gitignore`). Dieses Skript prüft, was fehlt, und lädt es nach.

    python analysis/fetch_data.py            # prüfen und fehlendes laden
    python analysis/fetch_data.py --check    # nur prüfen, nichts laden

Zielverzeichnis ist ``paths.DATA`` — auf dem Cluster also überschreibbar:

    export HORN_DATA=/scratch/$USER/horn-data
    python analysis/fetch_data.py

MedMNIST v2 wird direkt von Zenodo geladen, CIFAR-10 von der Seite der
Universität Toronto — beides über ``urllib``, das die Proxy-Variablen beachtet.
Der Downloader des ``medmnist``-Pakets tut das nicht und scheitert auf dem
Cluster; ist das Paket installiert, werden daraus nur die MD5-Prüfsummen
genommen.
"""
from __future__ import annotations

import argparse, hashlib, sys, tarfile, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA  # noqa: E402

MED_FLAGS = ("pathmnist", "bloodmnist", "organamnist", "organsmnist",
             "dermamnist", "octmnist", "retinamnist", "tissuemnist")
ZENODO = "https://zenodo.org/records/10519652/files"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_DIR = "cifar-10-batches-py"
CIFAR_FILES = ("data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4",
               "data_batch_5", "test_batch", "batches.meta")


def status():
    med = DATA / "medmnist"
    missing_med = [f for f in MED_FLAGS if not (med / f"{f}.npz").exists()]
    cif = DATA / CIFAR_DIR
    missing_cif = [f for f in CIFAR_FILES if not (cif / f).exists()]
    return missing_med, missing_cif


def report():
    missing_med, missing_cif = status()
    print(f"Datenverzeichnis: {DATA}")
    have = len(MED_FLAGS) - len(missing_med)
    print(f"  MedMNIST v2   {have}/{len(MED_FLAGS)} vorhanden"
          + (f"   fehlt: {', '.join(missing_med)}" if missing_med else ""))
    print(f"  CIFAR-10      {'vollständig' if not missing_cif else 'fehlt'}")
    return missing_med, missing_cif


def fetch_medmnist(flags):
    """Direkt von Zenodo laden.

    Der Downloader des ``medmnist``-Pakets beachtet die Proxy-Variablen nicht und
    scheitert auf dem Cluster.  ``urllib`` liest ``http_proxy``/``https_proxy``,
    deshalb hier der direkte Weg.  Die Prüfsummen kommen aus ``medmnist.INFO``,
    falls das Paket installiert ist.
    """
    target = DATA / "medmnist"
    target.mkdir(parents=True, exist_ok=True)
    try:
        from medmnist import INFO
    except ImportError:
        INFO = {}
        print("  (medmnist nicht installiert — lade ohne Prüfsummenkontrolle)")
    ok = True
    for flag in flags:
        url = f"{ZENODO}/{flag}.npz?download=1"
        dest = target / f"{flag}.npz"
        tmp = dest.with_suffix(".npz.part")
        print(f"  lade {flag} ...", end="", flush=True)
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as e:
            print(f" FEHLER: {type(e).__name__}: {e}")
            tmp.unlink(missing_ok=True)
            ok = False
            continue
        want = (INFO.get(flag) or {}).get("MD5")
        if want:
            got = hashlib.md5(tmp.read_bytes()).hexdigest()
            if got != want:
                print(f" FEHLER: MD5 {got} statt {want}")
                tmp.unlink(missing_ok=True)
                ok = False
                continue
            tmp.replace(dest)
            print(f" ok ({dest.stat().st_size / 1e6:.0f} MB, MD5 geprüft)")
        else:
            tmp.replace(dest)
            print(f" ok ({dest.stat().st_size / 1e6:.0f} MB)")
    return ok


def fetch_cifar():
    DATA.mkdir(parents=True, exist_ok=True)
    tgz = DATA / "cifar-10-python.tar.gz"
    if not tgz.exists():
        print(f"  lade CIFAR-10 von {CIFAR_URL} ...", flush=True)
        urllib.request.urlretrieve(CIFAR_URL, tgz)
    print("  entpacke ...", flush=True)
    with tarfile.open(tgz) as t:
        # nur die erwarteten Dateien entpacken, keine absoluten Pfade zulassen
        safe = [m for m in t.getmembers()
                if not m.name.startswith(("/", "..")) and ".." not in Path(m.name).parts]
        t.extractall(DATA, members=safe)
    tgz.unlink(missing_ok=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="nur prüfen, nichts laden")
    a = ap.parse_args()

    missing_med, missing_cif = report()
    if a.check:
        return 0 if not (missing_med or missing_cif) else 1
    if not missing_med and not missing_cif:
        print("\nAlles vorhanden, nichts zu tun.")
        return 0
    if missing_med:
        fetch_medmnist(missing_med)
    if missing_cif:
        fetch_cifar()
    print()
    missing_med, missing_cif = report()
    ok = not (missing_med or missing_cif)
    print("\nFertig." if ok else "\nEs fehlt noch etwas — siehe oben.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

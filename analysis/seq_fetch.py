"""Laedt die Rohdaten der sequenziellen Datensaetze (PhysioNet, offener Zugang).

* Sleep-EDF Expanded 1.0.0, Sleep-Cassette, Personen 0-19 (``SC-20``, 39 Naechte,
  ~2,0 GB) -- Lizenz ODC-By 1.0.
* PTB-XL 1.0.3, nur ``records100/`` und die CSV-Dateien (~540 MB) -- Lizenz CC-BY 4.0.

Quelle ist der offizielle AWS-Spiegel von PhysioNet (``physionet-open``, auf den
Datensatzseiten verlinkt); physionet.org selbst liefert hier nur ~35 KB/s.  Die
Pruefsummen kommen immer von physionet.org (``SHA256SUMS.txt``), jede Datei wird
dagegen geprueft.  Vorhandene, korrekte Dateien werden uebersprungen.

Auf dem Cluster laeuft der Download ueber den Proxy (``https_proxy`` setzen), Ziel ist
``$HORN_DATA/raw``.

    python analysis/seq_fetch.py sleep_edf
    python analysis/seq_fetch.py ptbxl
    python analysis/seq_fetch.py ptbxl --source physionet     # ohne Spiegel (langsam)
"""
from __future__ import annotations

import argparse, hashlib, shutil, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA  # noqa: E402

RAW = DATA / "raw"
SUMS = {"sleep_edf": "https://physionet.org/files/sleep-edfx/1.0.0/SHA256SUMS.txt",
        "ptbxl": "https://physionet.org/files/ptb-xl/1.0.3/SHA256SUMS.txt"}
BASE = {"mirror": {"sleep_edf": "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/",
                   "ptbxl": "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"},
        "physionet": {"sleep_edf": "https://physionet.org/files/sleep-edfx/1.0.0/",
                      "ptbxl": "https://physionet.org/files/ptb-xl/1.0.3/"}}
DIRS = {"sleep_edf": "sleep-edf", "ptbxl": "ptbxl"}
SLEEP_SUBJECTS = range(20)                       # SC-20 (Supratak et al., DeepSleepNet)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(dest)
            return
        except Exception as e:                          # noqa: BLE001
            print(f"  [retry {i + 1}/{tries}] {dest.name}: {e}", flush=True)
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"Download fehlgeschlagen: {url}")


def read_sums(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[name.strip()] = digest
    return out


def wanted(name: str, sums: dict[str, str]) -> list[str]:
    if name == "sleep_edf":
        pre = "sleep-cassette/SC4"
        return sorted(n for n in sums if n.startswith(pre) and int(n[len(pre):][:2]) in SLEEP_SUBJECTS)
    return sorted(n for n in sums if n.startswith("records100/") or n.endswith(".csv"))


def fetch(name: str, source: str, workers: int) -> None:
    root = RAW / DIRS[name]
    sums_path = root / "SHA256SUMS.txt"
    if not sums_path.exists():
        download(SUMS[name], sums_path)
    sums = read_sums(sums_path)
    files = wanted(name, sums)

    def one(rel: str) -> int:
        dest = root / rel
        if dest.exists() and sha256(dest) == sums[rel]:
            return 0
        download(BASE[source][name] + rel, dest)
        if sha256(dest) != sums[rel]:
            dest.replace(dest.with_name(dest.name + ".bad"))
            raise RuntimeError(f"SHA-256 stimmt nicht: {rel}")
        return dest.stat().st_size

    t0, total, done = time.time(), 0, 0
    with ThreadPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(one, f) for f in files]):
            total += fut.result(); done += 1
            if done % max(1, len(files) // 20) == 0 or done == len(files):
                mb = total / 1e6
                print(f"  {name}: {done}/{len(files)} Dateien, {mb:.0f} MB neu "
                      f"({mb / max(time.time() - t0, 1e-9):.1f} MB/s)", flush=True)
    print(f"{name}: {len(files)} Dateien gegen SHA256SUMS geprueft -> {root}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="*", default=["sleep_edf", "ptbxl"], choices=list(DIRS))
    ap.add_argument("--source", default="mirror", choices=list(BASE))
    ap.add_argument("--workers", type=int, default=0, help="0 = 4 (Sleep-EDF) bzw. 16 (PTB-XL)")
    a = ap.parse_args()
    for w in a.what:
        fetch(w, a.source, a.workers or (4 if w == "sleep_edf" else 16))

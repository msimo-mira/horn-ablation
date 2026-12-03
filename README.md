# HORN — a mechanistic ablation of harmonic-oscillator networks (BVM 2027)

Code, frozen protocols and result files behind the BVM 2027 contribution

> **Do Second-order Neural Dynamics Help Medical Image Classification?**
> *A Controlled Ablation of the Restoring Force in Three Oscillator Architectures*
> Paper ID 4027, BVM 2027, Hannover, 14–16 March 2027 (poster).
> *Full bibliographic data are added once the proceedings appear; see `CITATION.cff`.*

The study asks whether the two ingredients that turn a leaky integrator into a damped
harmonic oscillator — inertia and a restoring force — buy anything in small image
classifiers. It walks a four-cell ladder

```
Residual  →  Leaky  →  Inertia  →  DHO (damped harmonic oscillator)
```

through three architectures (MultiStage, Bottleneck, Patch-sequence) on eight
MedMNIST v2 datasets, with positive controls on a synthetic frequency task, on
Sleep-EDF-20 (EEG) and on PTB-XL (ECG).

**The central result is negative:** across the eight datasets the oscillatory terms give
no consistent benefit over parameter-matched CNNs, while costing substantially more
compute. This repository exists so that the negative result can be checked rather than
taken on trust.

---

## What is in here

| Path | Contents |
|---|---|
| `src/models/architectures/classification/` | The models. `horn_v2.py` holds `Intrinsics` and the four cells (Residual, Leaky, Inertia, DHO); `horn_bottleneck.py` holds `HornBottleneck` and `HornMultiStage`; `horn_seq.py` the 1-D patch-sequence variant; `cnn1d.py`, `tiny_cnn.py`, `resnet_small.py` the parameter-matched baselines. |
| `analysis/` | The experiment layer: deliberately without Lightning or Hydra, so that seeds are controlled exactly and every run is one self-contained JSON file. `final_protocol.py` is the frozen protocol of the confirmatory round; `final_train.py` and `train.py` are the training code; `final_report*.py`, `final_figures*.py`, `seq_report_final.py`, `power_report.py` produce the tables and figures. |
| `configs/seq/`, `configs/power/` | Generated job lists (one run per line) for the EEG/ECG follow-up and the exploratory energy readout. |
| `results/` | Every result file the paper's numbers are computed from: 640 final MedMNIST runs, the learning-rate search, the frozen learning rates, the benchmark, the post-hoc frequencies, the synthetic control, 90 EEG/ECG runs and 80 power-readout runs. |
| `figures/final/` | Analysis figures of the confirmatory round, each with the CSV it was drawn from. These are working views, **not** the two figures printed in the paper: the manuscript shows one schematic and one data figure, the latter drawn from `figE1_leiter_architekturen_daten.csv`. `paper_numbers.py` reads `figE3_zustand_daten.csv`. |
| `paper/bvm2027/tools/paper_numbers.py` | The single script that turns the result files into `paper/bvm2027/ZAHLEN.md`. |
| `paper/bvm2027/ZAHLEN.md` | The number sheet. Every figure quoted in the manuscript comes from here — nothing in the paper is typed in by hand. (German, like the frozen protocol documents.) |
| `paper/bvm2027/figsrc/fig_ladder.py` | Draws the manuscript's data figure from `figures/final/figE1_leiter_architekturen_daten.csv`. The rendered figure itself is not redistributed here. |
| `FINAL_PROTOKOLL*.md`, `FINAL_KONFIGURATION*.md`, `SEQ_PROTOKOLL.md`, `POWER_PROTOKOLL.md`, `JOBPLAN.md` | The human-readable protocols, frozen before the respective runs. German; `analysis/final_protocol.py` and `analysis/seq_protocol.py` are the machine-readable versions that every run hashes. |
| `scripts/` | SLURM launchers. Site-specific by nature — see "Running on a cluster" below. |

### Where the paper's numbers come from

Every number in the manuscript is produced by one script from frozen result files:

```powershell
python paper/bvm2027/tools/paper_numbers.py     # rewrites paper/bvm2027/ZAHLEN.md
```

`ZAHLEN.md` is regenerated, never edited. Running the command on a fresh clone must
reproduce the committed `ZAHLEN.md` **byte for byte** — that is the cheapest way to check
that this repository is complete and that the numbers in the paper are the numbers in the
runs. The script reads only `results/` and `figures/final/figE3_zustand_daten.csv`; it
needs no GPU and finishes in seconds.

### How a protocol is pinned

Every confirmatory run stores the SHA-256 of the protocol module it ran under
(`protocol_sha256` in the result JSON), and the analysis refuses to mix runs from
different protocols. Changing a protocol after its runs have started therefore cannot go
unnoticed: it changes the hash, and the old runs stop matching.

| Protocol | Module | Role |
|---|---|---|
| `bvm2027-final-1` | `analysis/final_protocol.py` | the confirmatory MedMNIST round and the synthetic control |
| `seq-1` | `analysis/seq_protocol.py` | the pre-specified EEG/ECG follow-up |
| `power-1` | `analysis/power_run.py` | the exploratory energy readout (**exploratory**, decided after the image results) |

---

## Installation

Python 3.12 (3.12.10 was used). From a fresh virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` pins the versions the published runs were produced with; see the notes
in that file about CUDA builds. For regenerating `ZAHLEN.md` or re-running the analysis,
a CPU-only install is enough and `medmnist` is not needed.

---

## Reproducing

### 1. The numbers and figures, from the shipped results (minutes, CPU)

```powershell
python paper/bvm2027/tools/paper_numbers.py
```

```powershell
python analysis/final_report.py
```

```powershell
python analysis/final_report_ext.py
```

```powershell
python analysis/final_figures.py
```

```powershell
python analysis/final_figures_ext.py
```

```powershell
python analysis/seq_report_final.py
```

```powershell
python analysis/power_report.py
```

### 2. The runs themselves (GPU)

Paths are set by environment variable, so that data, results and checkpoints live outside
the checkout:

```powershell
$env:HORN_DATA = "<scratch>/horn-data"; $env:HORN_RESULTS = "<scratch>/horn-results"; $env:HORN_CHECKPOINTS = "<scratch>/horn-checkpoints"
```

Fetch the public datasets (MedMNIST v2 and the synthetic task need only
`fetch_data.py`; the EEG/ECG follow-up additionally needs `seq_fetch.py` and
`seq_prepare.py`, about 900 MB in total):

```powershell
python analysis/fetch_data.py
```

```powershell
python analysis/seq_fetch.py
```

```powershell
python analysis/seq_prepare.py
```

Check the installation against the protocol before spending GPU time — the smoke gate runs
the model tests, `test_final.py` and a short timing run, and writes
`results/final/smoke_ok.json`:

```powershell
python analysis/final_worker.py --smoke-only
```

Then work through the shared priority list (smoke gate → learning-rate search → final runs
seed by seed → benchmark). A worker is resumable: finished runs are skipped, so the same
command can simply be called again.

```powershell
python analysis/final_worker.py --hours 4
```

The EEG/ECG follow-up and the exploratory energy readout run from their job lists:

```powershell
python analysis/seq_train.py --dataset sleepedf20 --model dho --epochs 30
```

```powershell
python analysis/power_run.py --help
```

The full matrix is 640 MedMNIST runs plus 79 learning-rate runs, 90 EEG/ECG runs and 80
power runs — roughly a few hundred GPU hours on an RTX 3080. Results from a partial
re-run are still comparable: each run is an independent JSON file carrying its own
protocol hash, git commit and software versions.

### Running on a cluster

`scripts/` holds the SLURM launchers used for the published runs. They are **site-specific**:
the `#SBATCH` lines assume a single-GPU partition with RTX 3080 cards, and the environment
block expects `HORN_DATA`, `HORN_RESULTS` and `HORN_CHECKPOINTS` to be set, with the
optional `HORN_MODULE` and `HORN_ENV` naming a module and a virtualenv activate script.
Nothing in the frozen protocols depends on any of this — adapt freely.

All final image runs were made on the same GPU model so that the reported training times
and latencies stay comparable.

---

## Data

All datasets are public, de-identified secondary data and are **not** redistributed here;
the fetch scripts download them from their original sources.

* **MedMNIST v2** — eight datasets at 28×28 with their official splits (Yang et al., 2023).
* **Sleep-EDF-20** — EEG Fpz-Cz, 30-second epochs, five sleep stages (Kemp et al., 2000; PhysioNet).
* **PTB-XL** — 12 leads, five diagnostic superclasses, official folds (Wagner et al., 2020).

Each dataset keeps its own licence and terms of use; please consult the original sources.

---

## Notes and limitations

* **Language.** The README and `CITATION.cff` are English. The frozen protocol documents,
  `ZAHLEN.md` and most code comments are German, as they were when the protocols were
  frozen. They are reproduced unchanged rather than retranslated, because a translation
  after the fact would no longer be the document the runs were hashed against.
* **Companion documents not released.** The protocol documents and some docstrings refer to
  `EXPERIMENTE_LOG.md`, `FINAL_ERGEBNISSE*.md`, `SEQ_ERGEBNISSE.md`, `SEQ_EXPERIMENTE.md`,
  `POWER_ERGEBNISSE.md` and `PAPER_PLAN.md`. These are the working logs of the exploratory
  phase and the narrative result write-ups; they are not part of this release. Everything
  the manuscript relies on is in `ZAHLEN.md`, in the frozen protocols and in the result
  files here.
* **Exploratory versus confirmatory.** The architectures and hyperparameter ranges come
  from an exploratory phase (largely on CIFAR-10) whose results are not used as evidence.
  The confirmatory protocols, including their analysis code, were fixed before their runs.
  The `power-1` energy readout is explicitly exploratory and labelled as such everywhere.
* **Intervals.** All intervals are descriptive, uncorrected for multiplicity, and quantify
  optimisation variability on a fixed test set — not uncertainty over patients or samples.
* **Implementation.** The oscillator models are implemented from the equations in
  Effenberger et al. (2025), *The functional role of oscillatory dynamics in neocortical
  circuits: a computational perspective*, PNAS 122(4):e2412830122,
  [doi:10.1073/pnas.2412830122](https://doi.org/10.1073/pnas.2412830122). The formulation
  differs deliberately: there, damping and the restoring force sit *inside* the `tanh`.
  `horn_v2.py` separates the patch encoding, the spatial coupling, the cell and the readout so
  that the ablation is a one-argument change, and parameterises the oscillator so that the
  discrete system is provably stable.
* **Upstream.** The repository layout (`src/`, `configs/`) descends from
  [lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) (MIT).
  The experiment layer in `analysis/` deliberately does not use Lightning or Hydra.

---

## Licence

MIT — see [`LICENSE`](LICENSE), which also carries the third-party notice for the
`lightning-hydra-template` layout this repository descends from.

No dataset is redistributed here; MedMNIST v2, Sleep-EDF-20 and PTB-XL each keep their own
licence and terms of use.

---

## Citation

See `CITATION.cff`. The bibliographic details of the proceedings are placeholders until the
volume appears.

#!/bin/bash
# Submits one job list of the EEG/ECG follow-up -- call inside the checkout on the cluster.
#
#     bash scripts/seq_submit.sh configs/seq/lr.txt --dry     # nur anzeigen
#     bash scripts/seq_submit.sh configs/seq/lr.txt           # K=4 Zeilen je Task, max. 8 parallel
#     K=2 P=4 T=00:30:00 bash scripts/seq_submit.sh configs/seq/lr.txt
#
# Fertige Laeufe ueberspringt seq_train.py selbst; ein erneuter Aufruf setzt also fort.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
JOBFILE="${1:?Jobliste fehlt}"
K="${K:-4}"; P="${P:-8}"; T="${T:-01:00:00}"
DRY=0; [ "${2:-}" = "--dry" ] && DRY=1

if [ -n "$(git status --porcelain)" ]; then
    echo "Arbeitsbaum nicht sauber -- nur von einem eingecheckten Stand abschicken." >&2
    exit 1
fi
DATA="${HORN_DATA:?set HORN_DATA to the dataset directory}/seq"
need() {
    if [ ! -f "$DATA/$1" ]; then
        echo "missing data: $DATA/$1 -- see analysis/seq_fetch.py and analysis/seq_prepare.py" >&2
        exit 1
    fi
}
if grep -q sleepedf20 "$JOBFILE"; then need sleepedf20.npz; fi
if grep -q ptbxl "$JOBFILE"; then need ptbxl100.npz; fi
N=$(python3 analysis/seq_jobs.py count "$JOBFILE")
TASKS=$(( (N + K - 1) / K ))
CMD=(sbatch --parsable --job-name=seq-"$(basename "$JOBFILE" .txt)" --array=1-"$TASKS"%"$P"
     --time="$T" scripts/slurm_seq.sh "$JOBFILE" "$K")
echo "Commit $(git rev-parse --short HEAD): $N Zeilen -> $TASKS Tasks a $K" >&2
echo "${CMD[*]}" >&2
[ $DRY -eq 1 ] && exit 0
ID=$("${CMD[@]}")
echo "-> Job $ID  (squeue -u \$USER; python analysis/seq_jobs.py status $JOBFILE)" >&2

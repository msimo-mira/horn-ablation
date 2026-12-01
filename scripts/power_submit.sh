#!/bin/bash
# Submits the exploratory power-1 test -- call inside the checkout on the cluster.
#
#     bash scripts/power_submit.sh --dry
#     bash scripts/power_submit.sh            # LR-Suche (10) und danach 80 Hauptlaeufe
#
# Die Hauptlaeufe haengen per afterok an der LR-Suche; der erste Haupt-Task friert die LR ein
# (power_run.freeze, exklusiv).  Fertige Laeufe werden uebersprungen.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P="${P:-8}"
DRY=0; [ "${1:-}" = "--dry" ] && DRY=1
if [ -n "$(git status --porcelain)" ]; then
    echo "Arbeitsbaum nicht sauber -- nur von einem eingecheckten Stand abschicken." >&2
    exit 1
fi
n() { grep -c -v -E '^\s*(#|$)' "$1"; }
NH=$(n configs/power/hp.txt); NM=$(n configs/power/main.txt)
echo "Commit $(git rev-parse --short HEAD): LR-Suche $NH, Hauptlaeufe $NM, max. $P parallel" >&2
if [ $DRY -eq 1 ]; then
    echo "sbatch --array=1-$NH%$P scripts/slurm_power.sh configs/power/hp.txt" >&2
    echo "sbatch --dependency=afterok:<HP> --array=1-$NM%$P scripts/slurm_power.sh configs/power/main.txt" >&2
    exit 0
fi
HP=$(sbatch --parsable --job-name=power-hp --array=1-"$NH"%"$P" scripts/slurm_power.sh configs/power/hp.txt)
MAIN=$(sbatch --parsable --job-name=power-main --dependency=afterok:"$HP" --array=1-"$NM"%"$P" \
       scripts/slurm_power.sh configs/power/main.txt)
echo "-> LR-Suche $HP, Hauptlaeufe $MAIN (startet nach $HP)" >&2

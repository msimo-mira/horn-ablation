#!/bin/bash -l
# SLURM launcher for the exploratory power-1 test (protocol: analysis/power_run.py).
# One array task runs one line of the job list.
# Normally invoked through scripts/power_submit.sh, not by hand.
#
# SITE-SPECIFIC: adapt the #SBATCH lines and the environment block below.

#SBATCH --job-name=horn-power
#SBATCH --time=00:45:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.err

set -uo pipefail
JOBFILE="${1:?Jobliste fehlt}"
TASK="${SLURM_ARRAY_TASK_ID:-1}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs/slurm

# Environment: adapt to your site.  HORN_MODULE / HORN_ENV are optional; leave them
# unset if the interpreter on PATH already satisfies requirements.txt.
[ -n "${HORN_MODULE:-}" ] && module load "$HORN_MODULE"
[ -n "${HORN_ENV:-}" ] && source "$HORN_ENV"
# Data, results and checkpoints belong on a fast scratch filesystem, not in the checkout.
export HORN_DATA="${HORN_DATA:?set HORN_DATA to the dataset directory}"
export HORN_RESULTS="${HORN_RESULTS:?set HORN_RESULTS to the result directory}"
export HORN_CHECKPOINTS="${HORN_CHECKPOINTS:?set HORN_CHECKPOINTS to the checkpoint directory}"

LINE=$(grep -v -E '^\s*(#|$)' "$JOBFILE" | sed -n "${TASK}p")
echo "Knoten     : $(hostname)"
echo "Job        : ${SLURM_JOB_NAME:-?} ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-?}}_${TASK}"
echo "GPU        : $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)"
echo "Commit     : $(git rev-parse --short HEAD) ($(git status --porcelain | wc -l) Aenderungen)"
echo "Zeile      : $TASK: $LINE"
echo "---------------------------------------------------------------"
[ -n "$LINE" ] || { echo "Zeile $TASK gibt es nicht" >&2; exit 1; }
# shellcheck disable=SC2086
srun python -u analysis/power_run.py $LINE

#!/bin/bash -l
# SLURM launcher for the EEG/ECG follow-up.  One array task runs PER_TASK consecutive
# lines of a job list (task i: lines (i-1)*K+1 .. i*K).
# Normally invoked through scripts/seq_submit.sh, not by hand.
#
# SITE-SPECIFIC: adapt the #SBATCH lines and the environment block below.
#
#   sbatch --array=1-8 scripts/slurm_seq.sh configs/seq/lr.txt 4

#SBATCH --job-name=horn-seq
#SBATCH --time=01:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.err

set -uo pipefail

JOBFILE="${1:?Jobliste fehlt}"
PER_TASK="${2:-1}"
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
# W&B is optional monitoring only and has no effect on any result.  Offline on compute
# nodes; `wandb sync` afterwards, or pass --no-wandb to seq_train.py to skip it.
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WANDB_DIR:-$PWD/logs/wandb}"
mkdir -p "$WANDB_DIR"

N=$(python analysis/seq_jobs.py count "$JOBFILE")
FIRST=$(( (TASK - 1) * PER_TASK + 1 ))
LAST=$(( TASK * PER_TASK < N ? TASK * PER_TASK : N ))

echo "Knoten     : $(hostname)"
echo "Job        : ${SLURM_JOB_NAME:-?} ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-?}}_${TASK}"
echo "GPU        : $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)"
echo "Commit     : $(git rev-parse --short HEAD) ($(git status --porcelain | wc -l) Aenderungen)"
echo "Jobliste   : $JOBFILE  Zeilen $FIRST-$LAST von $N"
echo "---------------------------------------------------------------"

FAILED=0
for i in $(seq "$FIRST" "$LAST"); do
    LINE=$(python analysis/seq_jobs.py line "$JOBFILE" "$i")
    echo "[$i] $LINE"
    # shellcheck disable=SC2086
    srun python -u analysis/seq_train.py $LINE || FAILED=$((FAILED + 1))
done
echo "fertig: $((LAST - FIRST + 1 - FAILED)) ok, $FAILED fehlgeschlagen"
exit $(( FAILED > 0 ))

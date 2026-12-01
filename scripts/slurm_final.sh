#!/bin/bash -l
# SLURM launcher for the final round.  One array task = one task of
# analysis/final_jobs.py.
#
# SITE-SPECIFIC.  The original runs used a single-GPU SLURM partition with RTX 3080
# cards.  Adapt the #SBATCH lines and the environment block below to your own
# cluster; nothing in the frozen protocol depends on them.
#
#   sbatch --array=1-6 --time=04:00:00 --signal=TERM@180 scripts/slurm_final.sh worker 4
#   sbatch --time=00:45:00 scripts/slurm_final.sh smoke
#   sbatch --array=0-7 scripts/slurm_final.sh hp          # Einzelphasen, nur von Hand
#
# Normally invoked through scripts/final_submit.sh, not by hand.
# All final runs used the same GPU model (RTX 3080) so that the reported training
# times stay comparable; each task gets its own GPU.

#SBATCH --job-name=horn-final
#SBATCH --time=03:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.err

set -euo pipefail

PHASE="${1:?Phase fehlt (worker|smoke|hp|main|bench|statenorm|synth_hp|synth_main)}"
TASK="${SLURM_ARRAY_TASK_ID:-0}"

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

echo "Knoten     : $(hostname)"
echo "Job        : ${SLURM_JOB_NAME:-?} ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-?}}_${TASK}"
echo "GPU        : $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)"
echo "Commit     : $(git rev-parse --short HEAD) ($(git status --porcelain | wc -l) Aenderungen)"
echo "Phase/Task : $PHASE / $TASK"
echo "---------------------------------------------------------------"

if [ "$PHASE" = "worker" ]; then
    # Zeitlimit in Stunden als zweites Argument (muss zu --time passen)
    srun python -u analysis/final_worker.py --hours "${2:-4}"
elif [ "$PHASE" = "smoke" ]; then
    # Smoke-Gate allein: 37 HORN-Tests, test_final.py, final_smoke.py --timing auf der GPU.
    # Schreibt results/final/smoke_ok.json fuer den aktuellen Commit -- die Worker pruefen das.
    srun python -u analysis/final_worker.py --smoke-only
else
    srun python -u analysis/final_jobs.py run "$PHASE" "$TASK"
fi

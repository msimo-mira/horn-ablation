#!/bin/bash
# Submits the final round -- call inside the checkout on the cluster.
#
#     bash scripts/final_submit.sh --dry            # nur anzeigen
#     bash scripts/final_submit.sh                  # 6 Worker a 4 h
#     N=8 H=3 bash scripts/final_submit.sh          # andere Aufteilung
#
# The workers (analysis/final_worker.py) walk one shared priority list: smoke gate ->
# LR search -> final runs (block A, seed by seed) -> benchmark -> block B.
# Calling it again simply resumes; finished runs are skipped.
# The job id is written to $HORN_RESULTS/final/submitted.json (for final_jobs.py status).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
N="${N:-6}"; H="${H:-4}"
DRY=0; [ "${1:-}" = "--dry" ] && DRY=1

if [ -n "$(git status --porcelain)" ]; then
    echo "Arbeitsbaum nicht sauber -- finale Laeufe nur von einem eingecheckten Stand." >&2
    exit 1
fi
RES="${HORN_RESULTS:?set HORN_RESULTS to the result directory}"
CMD=(sbatch --parsable --job-name=fworker --array=1-"$N" --time="$(printf '%02d' "$H")":00:00
     --signal=TERM@180 scripts/slurm_final.sh worker "$H")
echo "Commit $(git rev-parse --short HEAD): ${CMD[*]}" >&2
[ $DRY -eq 1 ] && exit 0
ID=$("${CMD[@]}")
mkdir -p "$RES/final"
python3 - "$RES/final/submitted.json" "$ID" <<'EOF'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text()) if p.exists() else {}
d[f"fworker_{len(d) + 1}"] = sys.argv[2]
p.write_text(json.dumps(d, indent=1))
EOF
echo "fworker -> $ID  (squeue -u \$USER; python analysis/final_jobs.py status)" >&2

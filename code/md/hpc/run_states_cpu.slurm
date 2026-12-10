#!/bin/bash
# CPU-only alternative (no GPU partition): the 19 windows of a state run in parallel, one core each,
# with the OpenMM CPU platform. Slower: allow ~2 days per state point.
# Submit from the MD_everolimus folder:   sbatch hpc/run_states_cpu.slurm
#
# ---- EDIT THESE for BRIN HPC (check partition names with: sinfo) ---------------------------
#SBATCH --partition=medium
##SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
# ---------------------------------------------------------------------------------------------
#SBATCH --job-name=evr-scco2-cpu
#SBATCH --array=0-23
#SBATCH --output=logs/state_cpu_%a.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR}"
export PATH="$ROOT/env/bin:$PATH"
cd "$ROOT/scripts"
python 03_run_md.py --state-index "$SLURM_ARRAY_TASK_ID" --platform CPU --gpu-workers 19 \
       --cpu-workers 2 --eq-threads 2
python 03_run_md.py --state-index "$SLURM_ARRAY_TASK_ID" --status

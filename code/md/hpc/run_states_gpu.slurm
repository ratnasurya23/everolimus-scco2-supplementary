#!/bin/bash
# One array task = one (T, P) state point: GROMACS equilibration + pure-CO2 density on CPU,
# then the 19 alchemical windows with OpenMM on one GPU (4 windows at a time).
# Submit from the MD_everolimus folder:   sbatch hpc/run_states_gpu.slurm
#
# ---- EDIT THESE for BRIN HPC (check partition names with: sinfo) ---------------------------
#SBATCH --partition=gpu
##SBATCH --account=YOUR_ACCOUNT
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
# ---------------------------------------------------------------------------------------------
#SBATCH --job-name=evr-scco2
#SBATCH --array=0-23
#SBATCH --output=logs/state_%a.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR}"
export PATH="$ROOT/env/bin:$PATH"
export OPENMM_CPU_THREADS=1
cd "$ROOT/scripts"
nvidia-smi --query-gpu=name,driver_version --format=csv || true
python 03_run_md.py --state-index "$SLURM_ARRAY_TASK_ID" --platform CUDA --gpu-workers 4 \
       --cpu-workers 2 --eq-threads $(( SLURM_CPUS_PER_TASK / 2 ))
python 03_run_md.py --state-index "$SLURM_ARRAY_TASK_ID" --status

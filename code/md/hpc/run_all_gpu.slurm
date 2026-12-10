#!/bin/bash
# ONE job for everything: 24 state points (GROMACS equilibration + pure CO2 on the CPU cores,
# 19 OpenMM lambda windows per state on the GPU(s), 4 windows per GPU at a time), then the analysis.
# Submit from the MD_everolimus folder:   sbatch hpc/run_all.slurm
# If the job hits the time limit, submit the same command again: finished parts are skipped.
#
# ---- EDIT THESE for BRIN HPC -----------------------------------------------------------------
#SBATCH --partition=gpu
##SBATCH --account=YOUR_ACCOUNT
#SBATCH --nodes=1
#SBATCH --gres=gpu:1            # more GPUs on the node = proportionally faster (e.g. gpu:2, gpu:4)
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
# ---------------------------------------------------------------------------------------------
#SBATCH --job-name=evr-scco2
#SBATCH --output=logs/run_all.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR}"
export PATH="$ROOT/env/bin:$PATH" JAX_PLATFORMS=cpu
cd "$ROOT/scripts"
NGPU=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | grep -c .)
echo "GPUs: $NGPU  CPUs: ${SLURM_CPUS_PER_TASK}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv || true
python 03_run_md.py --platform CUDA --ngpu "$NGPU" --gpu-workers $(( 4 * NGPU )) \
       --cpu-workers 4 --eq-threads $(( (SLURM_CPUS_PER_TASK - 4 * NGPU) / 4 > 0 ? (SLURM_CPUS_PER_TASK - 4 * NGPU) / 4 : 1 )) || true
python 03_run_md.py --status
python 04_analyze.py
echo "ALL DONE"

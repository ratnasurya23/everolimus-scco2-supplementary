#!/bin/bash
# ONE job, 64 cores (BRIN limit per job): all 24 state points + analysis.
#   4 GROMACS runs at a time (equilibration, pure CO2; 2 threads each)
#   57 OpenMM lambda windows at a time (1 core each) -> 456 windows in 8 rounds
#   per window: L-BFGS -> NVT 50 ps -> NPT 200 ps -> NPT production 500 ps (1 ns for lambda = 0)
# Submit from the MD_everolimus folder:   sbatch hpc/run_all.slurm
# If the job hits the time limit, submit the same command again: finished parts are skipped
# (OPLS-AA windows take ~5.6 h, lambda = 0 ~9.4 h, so the 24 states need two 1-day jobs).
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=evr-scco2
#SBATCH --output=logs/run_all_%j.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR}"
export PATH="$ROOT/env/bin:$PATH" JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1
cd "$ROOT/scripts"
echo "node: $(hostname)  cpus: ${SLURM_CPUS_PER_TASK}  start: $(date)"
# Resubmission after the time limit: once all 24 equilibrations are done, the cores used for GROMACS are free,
# so 63 windows run at a time and the 1 ns lambda = 0 windows start first (they take ~1.7x longer).
if [ "$(ls "$ROOT"/runs/*/eq/.done 2>/dev/null | wc -l)" -ge 24 ]; then
    WORKERS="--gpu-workers 63 --cpu-workers 1 --long-first"
else
    WORKERS="--gpu-workers 57 --cpu-workers 4"
fi
echo "workers: $WORKERS"
python 03_run_md.py --platform CPU $WORKERS --eq-threads 2 \
       --win-nvt 50 --win-eq 200 --win-prod 500 --win-prod0 1000 || true
python 03_run_md.py --win-nvt 50 --win-eq 200 --win-prod 500 --win-prod0 1000 --status
python 04_analyze.py
echo "ALL DONE $(date)"

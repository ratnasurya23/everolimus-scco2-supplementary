#!/bin/bash
# Free energies, densities, structure (RDF, SDF, contacts) for all finished state points -> results/
# Submit after the array:   sbatch --dependency=afterany:<ARRAY_JOB_ID> hpc/run_analysis.slurm
#SBATCH --partition=medium
##SBATCH --account=YOUR_ACCOUNT
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --job-name=evr-analysis
#SBATCH --output=logs/analysis.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR}"
export PATH="$ROOT/env/bin:$PATH" JAX_PLATFORMS=cpu
cd "$ROOT/scripts"
python 04_analyze.py

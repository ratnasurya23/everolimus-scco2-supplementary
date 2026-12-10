#!/bin/bash
# Job B of the OPLS-AA reparametrisation (paper route), ONE job, 64 cores:
#   amorphous box of 46 Everolimus molecules -> Nelder-Mead fit of the charges to the density 1.18 g/cm3
#   (4 GROMACS evaluations side by side, 16 cores each) -> final check 1 ns NVT + 20 ns NPT (all 64 cores)
#   -> forcefield/EVR.itp rewritten with the fitted charges.
# Needs forcefield/EVR.itp with the CHELPG charges (scripts/12_build_opls_itp.py --charges chelpg, after job A).
# Submit from the MD_everolimus folder:   sbatch hpc/jobB_charge_fit.slurm
# Evaluations are cached, so if the job hits the time limit, submit the same command again.
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=evr-qfit
#SBATCH --output=logs/jobB_charge_fit_%j.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR}"
export PATH="$ROOT/env/bin:$PATH" GMX_MAXBACKUP=-1
cd "$ROOT/scripts"
echo "node: $(hostname)  cpus: ${SLURM_CPUS_PER_TASK}  start: $(date)"
python 13_charge_fit.py --threads 64 --slots 4 --nm-hours 13
python 12_build_opls_itp.py --charges fit
echo "ALL DONE $(date)"

#!/usr/bin/env bash
# Creates ./env (inside MD_everolimus) with everything the runs need. Run once, on the login node:
#   bash hpc/setup_env.sh
# Uses an existing conda/mamba/micromamba if available, otherwise downloads micromamba (official static binary).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-12.0}"   # login nodes usually have no GPU; pretend CUDA 12 for the solver
if command -v micromamba >/dev/null 2>&1; then
  MM=micromamba
elif command -v mamba >/dev/null 2>&1; then
  MM=mamba
elif command -v conda >/dev/null 2>&1; then
  MM=conda
else
  mkdir -p "$ROOT/.mamba/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$ROOT/.mamba" bin/micromamba
  MM="$ROOT/.mamba/bin/micromamba"
  export MAMBA_ROOT_PREFIX="$ROOT/.mamba"
fi
echo "using $MM"
if [ "$MM" = "conda" ] || [ "$MM" = "mamba" ]; then
  "$MM" env create -p "$ROOT/env" -f hpc/environment.yml
else
  "$MM" create -y -p "$ROOT/env" -f hpc/environment.yml
fi
"$ROOT/env/bin/python" -c "import openmm, mdtraj, pymbar, CoolProp; print('OpenMM', openmm.__version__, 'ok')"
"$ROOT/env/bin/gmx" --version | grep "GROMACS version"
echo "Environment ready: $ROOT/env"
echo "Next: test the GPU with  srun -p <gpu-partition> --gres=gpu:1 -t 00:10:00 env/bin/python -m openmm.testInstallation"

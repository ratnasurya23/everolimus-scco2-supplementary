#!/bin/bash
# Job A of the OPLS-AA reparametrisation (paper route), ONE job, 64 cores:
#   - Everolimus B3LYP/6-311G optimisation -> analytic Hessian -> CHELPG charges (ORCA 6.1.1 on 48 cores)
#   - 216 fragment optimisations with one dihedral frozen (9 dihedrals x 24 angles), serial ORCA, 16 side by side
#     (the other rotatable heavy-atom dihedrals of each fragment are held at their parent values)
#   - once the scans are done, the Hessian and CHELPG steps use all 64 cores
# Inputs are made locally by scripts/09_opls_prep.py (param_opls/orca/).
# Submit from the MD_everolimus folder:   sbatch hpc/jobA_orca.slurm
# Finished calculations are skipped and an unfinished optimisation restarts from its last geometry, so if the job
# hits the time limit, submit the same command again.
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=240G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=evr-orca
#SBATCH --output=logs/jobA_orca_%j.out

module purge
module load nuclear/orca/6.1.1
module load openmpi4/4.1.4          # the full-molecule runs use ORCA in parallel (%pal)
export ORCA="$(command -v orca)"    # parallel ORCA must be called with its full path
export ROOT="${SLURM_SUBMIT_DIR}"
cd "$ROOT/param_opls/orca" || exit 1
echo "node: $(hostname)  tasks: ${SLURM_NTASKS}  orca: $ORCA  start: $(date)"

ok() { [ -s "$1" ] && grep -q "ORCA TERMINATED NORMALLY" "$1"; }
export -f ok

full_molecule() {
  cd "$ROOT/param_opls/orca/full" || return 1
  local t0
  if ! { ok evr_opt.out && grep -q "THE OPTIMIZATION HAS CONVERGED" evr_opt.out; }; then
    if [ -s evr_opt.xyz ]; then                    # restart: last geometry (ORCA reuses evr_opt.gbw itself)
      cp evr_opt.xyz evr_restart.xyz
      [ -s evr_opt.out ] && mv evr_opt.out "evr_opt.part$(date +%s).out"
      sed "s/START_XYZ/evr_restart.xyz/" evr_opt.tmpl > evr_opt.inp
    else
      sed "s/START_XYZ/evr_start.xyz/" evr_opt.tmpl > evr_opt.inp
    fi
    t0=$(date +%s); "$ORCA" evr_opt.inp > evr_opt.out 2> evr_opt.err
    echo "[opt] $(( ($(date +%s) - t0) / 60 )) min  $(grep -c 'GEOMETRY OPTIMIZATION CYCLE' evr_opt.out) cycles  $(date)"
    grep -q "THE OPTIMIZATION HAS CONVERGED" evr_opt.out || { echo "[opt] NOT converged"; return 1; }
  fi
  if [ -f ../scans_done.flag ]; then                # scans finished: Hessian and CHELPG get all 64 cores
    sed -i -e "s/nprocs [0-9]*/nprocs 64/" -e "s/maxcore [0-9]*/maxcore 3000/" evr_freq.inp evr_chelpg.inp
  fi
  if ! ok evr_freq.out; then
    t0=$(date +%s); "$ORCA" evr_freq.inp > evr_freq.out 2> evr_freq.err
    echo "[freq] $(( ($(date +%s) - t0) / 60 )) min  $(date)"
  fi
  if ! ok evr_chelpg.out; then
    t0=$(date +%s); "$ORCA" evr_chelpg.inp > evr_chelpg.out 2> evr_chelpg.err
    echo "[chelpg] $(( ($(date +%s) - t0) / 60 )) min  $(date)"
  fi
  rm -f ./*.tmp ./*.tmp.* 2>/dev/null
  ok evr_freq.out && ok evr_chelpg.out && echo "[full] done $(date)"
}

scan_point() {                        # scan_point <dir>/pNN.inp  (serial ORCA)
  local dir name
  dir=$(dirname "$1"); name=$(basename "$1" .inp)
  cd "$dir" || return 1
  ok "$name.out" && return 0
  "$ORCA" "$name.inp" > "$name.out" 2> "$name.err"
  if ok "$name.out"; then rm -f "$name.gbw" "$name.err" "$name".tmp*; else echo "[FAIL] $dir/$name"; fi
}
export -f scan_point

rm -f scans_done.flag
full_molecule > full_molecule.log 2>&1 &
FULL=$!

echo "== fragment scans: $(ls scans/*/p*.inp | wc -l) points  $(date)"
ls scans/*/p*.inp | xargs -P 16 -I{} bash -c 'scan_point "$ROOT/param_opls/orca/$1"' _ {}
touch scans_done.flag
echo "== fragment scans finished: $(grep -l 'ORCA TERMINATED NORMALLY' scans/*/p*.out | wc -l) ok  $(date)"

wait "$FULL"
cat full_molecule.log
echo "ALL DONE $(date)"

#!/usr/bin/env bash
# GAFF2 parameters with AM1-BCC charges for Everolimus (AmberTools antechamber + parmchk2, converted to GROMACS by acpype).
# Charges are AM1-BCC on the MMFF-minimised conformer (sqm single point, maxcyc=0, as in the OpenFF/AmberTools route).
# Output: forcefield/EVR.itp, forcefield/EVR_atomtypes.itp, forcefield/EVR.gro
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="$ROOT/build/param"
mkdir -p "$W"
cd "$W"

antechamber -i "$ROOT/build/everolimus.sdf" -fi mdl -o EVR_bcc.mol2 -fo mol2 -c bcc -at gaff2 -nc 0 -rn EVR -s 2 -pf y \
  -ek "qm_theory='AM1', grms_tol=0.0005, scfconv=1.d-10, maxcyc=0, ndiis_attempts=700"
parmchk2 -i EVR_bcc.mol2 -f mol2 -o EVR.frcmod -s gaff2
acpype -i EVR_bcc.mol2 -c user -a gaff2 -b EVR -o gmx -f

G="$W/EVR.acpype"
python - "$G" "$ROOT/forcefield" <<'PY'
import re, sys, pathlib
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
itp = (src / "EVR_GMX.itp").read_text()
# split [ atomtypes ] block into its own file so all atom types can precede the molecule definitions
m = re.search(r"\[ atomtypes \].*?(?=\n\[ moleculetype \])", itp, re.S)
(dst / "EVR_atomtypes.itp").write_text("; GAFF2 atom types for Everolimus (acpype)\n" + m.group(0) + "\n")
(dst / "EVR.itp").write_text(itp.replace(m.group(0), ""))
(dst / "EVR.gro").write_text((src / "EVR_GMX.gro").read_text())
print("wrote", dst / "EVR.itp")
PY

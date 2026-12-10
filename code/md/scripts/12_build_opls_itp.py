"""Write the Everolimus OPLS-AA topology used by the MD: forcefield/EVR.itp + forcefield/EVR_atomtypes.itp.

  --charges chelpg   B3LYP/6-311G CHELPG charges, symmetrised (start of the Nelder-Mead fit; after job A)
  --charges fit      Nelder-Mead charges from param_opls/charge_fit/result.json (after job B)

Bonds/angles: Seminario (10_seminario.py); 9 dihedrals: B3LYP scans (11_torsion_fit.py); everything else and the
atom types / Lennard-Jones: LigParGen (OPLS-AA). See scripts/opls_build.py.
"""
import argparse
import json

import numpy as np

import config as C
import opls_build as B
import opls_itp as oi

FF = C.ROOT / "forcefield"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--charges", choices=["chelpg", "fit"], default="chelpg")
    a = ap.parse_args()
    if a.charges == "fit":
        res = json.load(open(B.P / "charge_fit" / "result.json"))
        charges, qlabel = np.array(res["charges"]), (f"Nelder-Mead fit to the density {res['target_density']} g/cm3 "
                                                    f"(simulated {res['best_density']:.4f}), from CHELPG")
    else:
        charges, qlabel = "chelpg", "B3LYP/6-311G CHELPG (symmetrised), before the Nelder-Mead density fit"
    top = B.assemble(seminario=True, torsions=True, charges=charges)
    q = np.array([x["charge"] for x in top["atoms"]])
    header = ("Everolimus, OPLS-AA, parameters following Behjati Rad et al., J. Mol. Liq. 294 (2019) 111636\n"
              "atom types, Lennard-Jones, impropers, other dihedrals: LigParGen 3.0.1 / BOSS 5.1 (OPLS-AA)\n"
              "bonds, angles: B3LYP/6-311G Hessian (ORCA 6.1.1), Seminario; angles with the modified Seminario "
              "scaling\n"
              "9 exocyclic dihedrals: Ryckaert-Bellemans fitted to B3LYP/6-311G fragment scans\n"
              f"charges: {qlabel}\n"
              "made by scripts/12_build_opls_itp.py; [ defaults ] 1 3 yes 0.5 0.5 (set in scripts/config.py)")
    oi.write_atomtypes(top, FF / "EVR_atomtypes.itp", "OPLS-AA atom types for Everolimus (LigParGen 3.0.1 / BOSS 5.1)")
    oi.write_itp(top, FF / "EVR.itp", C.SOLUTE, B.atom_names(), C.SOLUTE, header)
    print(f"wrote {FF / 'EVR.itp'}: {len(top['atoms'])} atoms, net charge {q.sum():+.1e}, charges {a.charges}, "
          f"{len(top['bonds'])} bonds, {len(top['angles'])} angles, {len(top['propers'])} propers, "
          f"{len(top['impropers'])} impropers")


if __name__ == "__main__":
    main()

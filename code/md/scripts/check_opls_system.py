"""Checks of the solute topology inside the MD machinery (run locally, a few minutes, no MD).

  1. GROMACS (grompp + mdrun -rerun) vs OpenMM plain system: potential energy of the same box, per term.
  2. OpenMM alchemical system (omm_alchemy.build) at lambda = 0 vs the plain system.
  3. Decoupling: at lambda_ele = lambda_vdw = 1 the energy does not change when the solute is moved.

Usage:  python check_opls_system.py [box.gro]       (topology from config: EVR_FORCEFIELD / EVR_FF_DIR)
Default box: runs/T308.15_P12/eq/npt.gro (Everolimus + 512 CO2 from the first run).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

import config as C
import omm_alchemy as A

KJ = u.kilojoule_per_mole
GMX = str(Path(sys.executable).parent / "gmx")


def omm_energy(system, pos, box, groups=None):
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(pos)
    st = ctx.getState(getEnergy=True) if groups is None else ctx.getState(getEnergy=True, groups=groups)
    return st.getPotentialEnergy().value_in_unit(KJ)


def per_force(system, pos, box):
    for i, f in enumerate(system.getForces()):
        f.setForceGroup(i)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(pos)
    return {f"{i}:{f.getName()}": ctx.getState(getEnergy=True, groups={i}).getPotentialEnergy().value_in_unit(KJ)
            for i, f in enumerate(system.getForces())}


def main():
    gro_path = Path(sys.argv[1]) if len(sys.argv) > 1 else C.RUNS / "T308.15_P12" / "eq" / "npt.gro"
    work = Path(tempfile.mkdtemp(prefix="opls_check_"))
    print(f"force field {C.FORCEFIELD} ({C.FF}), comb-rule {C.COMB_RULE}, box {gro_path}\nwork dir {work}")
    gro = app.GromacsGroFile(str(gro_path))
    box = gro.getPeriodicBoxVectors()
    pos = gro.getPositions()

    # plain OpenMM system
    (work / "topol.top").write_text(A.omm_topology_text(C.N_CO2))
    top = app.GromacsTopFile(str(work / "topol.top"), periodicBoxVectors=box)
    plain = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=A.CUTOFF * u.nanometer,
                             constraints=None, ewaldErrorTolerance=1e-5, useDispersionCorrection=True)
    terms = per_force(plain, pos, box)
    e_plain = sum(terms.values())
    print("\nOpenMM plain system, per force (kJ/mol):")
    for k, v in terms.items():
        print(f"  {k:32s} {v:14.3f}")
    print(f"  {'total':32s} {e_plain:14.3f}")

    # 1. GROMACS rerun of the same configuration
    mdp = work / "rerun.mdp"
    mdp.write_text("integrator = md\nnsteps = 0\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 1.2\n"
                   "rvdw = 1.2\nvdwtype = cut-off\nvdw-modifier = None\ncoulomb-modifier = None\nDispCorr = EnerPres\nfourierspacing = 0.10\n"
                   "pme-order = 6\newald-rtol = 1e-6\nconstraints = none\nverlet-buffer-tolerance = -1\nrlist = 1.3\n")
    gtop = (work / "topol.top").read_text()
    (work / "gmx.top").write_text(gtop)
    run = lambda *a: subprocess.run([GMX, *a], cwd=work, capture_output=True, text=True)
    r = run("grompp", "-f", "rerun.mdp", "-c", str(gro_path), "-p", "gmx.top", "-o", "rerun.tpr", "-maxwarn", "5")
    if r.returncode:
        print(r.stderr[-2000:])
        raise SystemExit("grompp failed")
    run("mdrun", "-s", "rerun.tpr", "-rerun", str(gro_path), "-deffnm", "rerun", "-nt", "4")
    r = subprocess.run([GMX, "energy", "-f", "rerun.edr", "-o", "rerun_e.xvg"], cwd=work, capture_output=True,
                       text=True, input="\n".join(str(i) for i in range(1, 20)) + "\n0\n")
    names, vals = [], None
    for line in (work / "rerun_e.xvg").read_text().splitlines():
        if line.startswith("@ s") and "legend" in line:
            names.append(line.split('"')[1])
        elif line and line[0] not in "#@":
            vals = [float(x) for x in line.split()[1:]]
    g = dict(zip(names, vals))
    print("\nGROMACS rerun (kJ/mol):")
    for k, v in g.items():
        print(f"  {k:32s} {v:14.3f}")
    e_gmx = g["Potential"]
    print(f"\n1. GROMACS - OpenMM total potential: {e_gmx - e_plain:+.3f} kJ/mol "
          f"({(e_gmx - e_plain) / abs(e_plain) * 100:+.4f} %)")

    # 2. alchemical system at lambda = 0 (the same physics except: intramolecular solute non-bonded pairs are exact
    #    exceptions without cut-off instead of cut-off LJ + PME; CO2-CO2 LJ unchanged)
    #    The plain reference here uses the alchemical system's settings (X-H bonds constrained, so their bond
    #    energy is not counted; Ewald tolerance 1e-4).
    alc, _, _, solute = A.build(gro_path, 308.15, 12.0, workdir=work)
    alc.removeForce(alc.getNumForces() - 1)                 # barostat
    plain_hb = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=A.CUTOFF * u.nanometer,
                                constraints=app.HBonds, ewaldErrorTolerance=1e-4, useDispersionCorrection=True)
    e0, e_hb = omm_energy(alc, pos, box), omm_energy(plain_hb, pos, box)
    print(f"2. alchemical (lambda 0) - plain: {e0 - e_hb:+.3f} kJ/mol (expected: intramolecular LJ beyond the "
          f"cut-off, exact in the alchemical system, plus PME/dispersion-correction differences)")
    alc_nc = alc

    # 3. decoupled state: moving the solute does not change the energy
    ctx = mm.Context(alc_nc, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*box)
    ctx.setParameter("lambda_ele", 1.0)
    ctx.setParameter("lambda_vdw", 1.0)
    ctx.setPositions(pos)
    e1 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
    p2 = np.array(pos.value_in_unit(u.nanometer))
    p2[solute] += np.array([0.31, -0.17, 0.23])
    ctx.setPositions(p2 * u.nanometer)
    e2 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
    ctx.setParameter("lambda_ele", 0.0)
    ctx.setParameter("lambda_vdw", 0.0)
    ctx.setPositions(pos)
    e00 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)
    print(f"3. decoupled, solute moved 0.43 nm: energy change {e2 - e1:+.4f} kJ/mol "
          f"(coupled - decoupled here = {e00 - e1:+.1f} kJ/mol)")


if __name__ == "__main__":
    main()

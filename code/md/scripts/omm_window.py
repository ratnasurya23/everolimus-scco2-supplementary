#!/usr/bin/env python
"""Run one alchemical window (state point T, P; lambda index k) with OpenMM.

Start: runs/<state>/eq/npt.gro (GROMACS NVT + NPT equilibration at lambda = 0).
Steps (as in the paper, per lambda): energy minimisation (L-BFGS, Fmax 100 kJ/mol/nm) -> NVT 100 ps ->
NPT equilibration -> NPT production. Langevin thermostat (friction 0.5 /ps = 2 ps time constant), Monte-Carlo
barostat, 2 fs time step.
Every --sample ps the potential energy of the configuration is evaluated in all lambda states (for BAR/MBAR)
together with dU/dlambda (central differences). The fully coupled window (k = 0) also writes the trajectory.

Output: runs/<state>/lamXX/samples.npz (+ traj.dcd for k = 0), .done
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import omm_alchemy as A  # noqa: E402

KJ = u.kilojoule_per_mole


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=float, required=True)
    ap.add_argument("--P", type=float, required=True, help="MPa")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--nvt", type=float, default=100.0, help="ps")
    ap.add_argument("--eq", type=float, default=1000.0, help="ps (NPT)")
    ap.add_argument("--prod", type=float, default=1000.0, help="ps")
    ap.add_argument("--prod0", type=float, default=2000.0, help="ps, production of the fully coupled window")
    ap.add_argument("--sample", type=float, default=1.0, help="ps between energy samples")
    ap.add_argument("--traj-every", type=float, default=2.0, help="ps between trajectory frames (k = 0)")
    ap.add_argument("--dt", type=float, default=0.002, help="ps")
    ap.add_argument("--platform", default="OpenCL")
    ap.add_argument("--device", type=int, default=None, help="GPU index (CUDA/OpenCL DeviceIndex)")
    a = ap.parse_args()

    base = C.RUNS / C.state_name(a.T, a.P)
    d = base / f"lam{a.k:02d}"
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    system, top, pos, solute = A.build(base / "eq" / "npt.gro", a.T, a.P, workdir=d)
    integ = mm.LangevinMiddleIntegrator(a.T * u.kelvin, 0.5 / u.picosecond, a.dt * u.picoseconds)
    integ.setRandomNumberSeed(1000 * a.k + int(a.T) + int(10 * a.P))
    plat = mm.Platform.getPlatformByName(a.platform)
    props = {"OpenCL": {"Precision": "single"},          # Apple GPUs have no double precision
             "CUDA": {"Precision": "mixed"},
             "CPU": {"Threads": "1"}}.get(a.platform, {})
    if a.device is not None and a.platform in ("CUDA", "OpenCL"):
        props["DeviceIndex"] = str(a.device)
    baro = [f for f in system.getForces() if isinstance(f, mm.MonteCarloBarostat)][0]
    baro.setFrequency(0)  # NVT first
    ctx = mm.Context(system, integ, plat, props)
    gro = app.GromacsGroFile(str(base / "eq" / "npt.gro"))
    ctx.setPeriodicBoxVectors(*gro.getPeriodicBoxVectors())
    ctx.setPositions(pos)
    A.set_lambda(ctx, a.k)
    mm.LocalEnergyMinimizer.minimize(ctx, 100.0, 5000)
    ctx.setVelocitiesToTemperature(a.T * u.kelvin, 7 + a.k)
    integ.step(int(round(a.nvt / a.dt)))
    baro.setFrequency(25)
    ctx.reinitialize(preserveState=True)
    integ.step(int(round(a.eq / a.dt)))

    if a.k == 0:
        tevery = max(1, int(round(a.traj_every / a.sample)))
        dcd = app.DCDFile(open(d / "traj.dcd", "wb"), top, a.dt, 0, int(round(tevery * a.sample / a.dt)))
    prod = a.prod0 if a.k == 0 else a.prod
    n = int(round(prod / a.sample))
    stride = int(round(a.sample / a.dt))
    lam_e, lam_v = C.COUL_LAMBDAS[a.k], C.VDW_LAMBDAS[a.k]
    U = np.zeros((n, C.N_WIN))
    dudl = np.zeros((n, 2))
    vol = np.zeros(n)
    e_lj = np.zeros(n)
    times = np.zeros(n)
    h = 1e-3
    grp = {1, 2}

    def e(le, lv):
        ctx.setParameter("lambda_ele", le)
        ctx.setParameter("lambda_vdw", lv)
        return ctx.getState(getEnergy=True, groups=grp).getPotentialEnergy().value_in_unit(KJ)

    for i in range(n):
        integ.step(stride)
        st = ctx.getState(getEnergy=False, getPositions=(a.k == 0))
        bx = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        vol[i] = bx[0, 0] * bx[1, 1] * bx[2, 2]
        times[i] = (i + 1) * a.sample
        for kk in range(C.N_WIN):
            U[i, kk] = e(C.COUL_LAMBDAS[kk], C.VDW_LAMBDAS[kk])
        le0, le1 = max(lam_e - h, 0.0), min(lam_e + h, 1.0)
        lv0, lv1 = max(lam_v - h, 0.0), min(lam_v + h, 1.0)
        dudl[i, 0] = (e(le1, lam_v) - e(le0, lam_v)) / (le1 - le0)
        dudl[i, 1] = (e(lam_e, lv1) - e(lam_e, lv0)) / (lv1 - lv0)
        ctx.setParameter("lambda_ele", lam_e)
        ctx.setParameter("lambda_vdw", lam_v)
        e_lj[i] = ctx.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(KJ)
        if a.k == 0 and (i + 1) % tevery == 0:
            dcd.writeModel(st.getPositions(), periodicBoxVectors=st.getPeriodicBoxVectors())

    np.savez_compressed(d / "samples.npz", time_ps=times, U_kJmol=U, dUdl=dudl, volume_nm3=vol, E_LJ_solute_CO2=e_lj,
                        T=a.T, P_MPa=a.P, k=a.k, coul_lambdas=np.array(C.COUL_LAMBDAS),
                        vdw_lambdas=np.array(C.VDW_LAMBDAS), wall_s=time.time() - t0)
    final = ctx.getState(getPositions=True)
    with open(d / "final.pdb", "w") as fh:
        app.PDBFile.writeFile(top, final.getPositions(), fh)
    (d / ".done").write_text(f"{time.time() - t0:.0f}")


if __name__ == "__main__":
    main()

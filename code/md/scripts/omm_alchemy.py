"""OpenMM system for Everolimus + CO2 with alchemical decoupling of the solute-solvent interactions.

Why OpenMM: Everolimus is ~2.5 nm long, longer than the 1.2 nm cut-off. GROMACS cannot keep the intramolecular
interactions of such a solute un-perturbed (couple-intramol = no) with PME or reaction-field
("excluded and perturbed atom pairs beyond the cut-off"). Here the intramolecular non-bonded interactions are
exact exceptions (no cut-off) that never change, and only the solute-CO2 interactions are switched off:

  electrostatics: solute charges scaled q_i (1 - lambda_ele) through NonbondedForce parameter offsets (exact PME)
  Lennard-Jones:  solute-CO2 pairs in a CustomNonbondedForce with the Beutler soft-core used by GROMACS
                  (sc-alpha 0.5, sc-power 1, sc-r-power 6):
                  V = (1 - lambda_vdw) 4 eps [x^2 - x],  x = sigma^6 / (alpha sigma^6 lambda_vdw + r^6)
                  with long-range dispersion correction.

Combining rule follows the force field (config.COMB_RULE): Lorentz-Berthelot for GAFF2, geometric sigma and epsilon
for OPLS-AA. With comb-rule 3, OpenMM's GromacsTopFile puts all LJ in its own CustomNonbondedForce
(A1*A2/r^12 - C1*C2/r^6) and the 1-4 LJ in a CustomBondForce; that LJ force is kept but restricted to CO2-CO2
pairs, and sigma/epsilon per atom are read back from it.

lambda = 0 fully coupled, lambda = 1 decoupled (the paper's convention).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import openmm as mm
import openmm.app as app
import openmm.unit as u

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

CUTOFF = 1.2  # nm
SC_ALPHA = 0.5


def omm_topology_text(n_co2: int) -> str:
    """GROMACS-format topology for OpenMM, [ defaults ] as in config (comb-rule 2 GAFF2, 3 OPLS-AA)."""
    at = (C.FF / "co2_epm2_atomtypes.itp").read_text().split("[ nonbond_params ]")[0]
    return f"""[ defaults ]
{C.DEFAULTS_LINE}

{(C.FF / 'EVR_atomtypes.itp').read_text()}
{at}
{(C.FF / 'EVR.itp').read_text()}
{(C.FF / 'co2_epm2.itp').read_text()}

[ system ]
Everolimus in supercritical CO2

[ molecules ]
{C.SOLUTE} 1
CO2 {n_co2}
"""


def build(gro_path: Path, T: float, P_mpa: float, n_co2: int = C.N_CO2, workdir: Path | None = None):
    gro = app.GromacsGroFile(str(gro_path))
    top_path = (workdir or gro_path.parent) / "omm_topol.top"
    top_path.write_text(omm_topology_text(n_co2))
    top = app.GromacsTopFile(str(top_path), periodicBoxVectors=gro.getPeriodicBoxVectors())
    system = top.createSystem(nonbondedMethod=app.PME, nonbondedCutoff=CUTOFF * u.nanometer,
                              constraints=app.HBonds, ewaldErrorTolerance=1e-4, useDispersionCorrection=True)
    nb = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    solute = [a.index for a in top.topology.atoms() if a.residue.name == C.SOLUTE]
    solvent = [a.index for a in top.topology.atoms() if a.residue.name != C.SOLUTE]
    sset = set(solute)
    geometric = C.COMB_RULE == 3

    # ---- per-atom charge (e), sigma (nm), epsilon (kJ/mol)
    params = []
    if geometric:
        lj_top = [f for f in system.getForces() if isinstance(f, mm.CustomNonbondedForce)]
        assert len(lj_top) == 1, "expected GromacsTopFile's comb-rule-3 LJ force"
        lj_top = lj_top[0]
        for i in range(system.getNumParticles()):
            q = nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
            c, a = lj_top.getParticleParameters(i)          # C = sqrt(4 eps sig^6), A = sqrt(4 eps sig^12)
            sig, eps = ((a / c) ** (1.0 / 3.0), c ** 4 / (4.0 * a * a)) if c > 0 else (0.0, 0.0)
            params.append((q, sig, eps))
        lj_top.addInteractionGroup(solvent, solvent)        # GromacsTopFile's LJ now acts on CO2-CO2 pairs only
    else:
        lj_top = None
        for i in range(system.getNumParticles()):
            q, sig, eps = nb.getParticleParameters(i)
            params.append((q.value_in_unit(u.elementary_charge), sig.value_in_unit(u.nanometer),
                           eps.value_in_unit(u.kilojoule_per_mole)))

    def mix(i, j):
        si, ei = params[i][1:]
        sj, ej = params[j][1:]
        eps = (ei * ej) ** 0.5
        if eps == 0.0:
            return 1.0, 0.0
        return ((si * sj) ** 0.5 if geometric else 0.5 * (si + sj)), eps

    # ---- custom soft-core LJ for solute-solvent pairs
    sig_rule = "sqrt(sigma1*sigma2)" if geometric else "0.5*(sigma1+sigma2)"
    expr = ("(1-lambda_vdw)*4*eps*x*(x-1);"
            f"x = sig6/({SC_ALPHA}*sig6*lambda_vdw + r^6);"
            f"sig6 = sig^6; sig = {sig_rule}; eps = sqrt(epsilon1*epsilon2)")
    lj = mm.CustomNonbondedForce(expr)
    lj.addGlobalParameter("lambda_vdw", 0.0)
    lj.addPerParticleParameter("sigma")
    lj.addPerParticleParameter("epsilon")
    lj.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    lj.setCutoffDistance(CUTOFF * u.nanometer)
    lj.setUseLongRangeCorrection(True)
    for q, sig, eps in params:
        lj.addParticle([sig, eps])
    lj.addInteractionGroup(solute, solvent)

    # ---- intramolecular solute pairs: make every pair an exception with its full, un-scaled interaction
    #      (1-2/1-3 exclusions and the 1-4 pairs made by GromacsTopFile are kept as they are)
    existing = set()
    for k in range(nb.getNumExceptions()):
        i, j, *_ = nb.getExceptionParameters(k)
        if i in sset and j in sset:
            existing.add((min(i, j), max(i, j)))
    for i, j in itertools.combinations(solute, 2):
        if (i, j) in existing:
            continue
        sig, eps = mix(i, j)
        nb.addException(i, j, params[i][0] * params[j][0], sig, eps)
        if lj_top is not None:
            lj_top.addExclusion(i, j)
    # identical exclusion lists in the non-bonded forces (the custom force only acts on solute-CO2 anyway)
    for k in range(nb.getNumExceptions()):
        i, j, *_ = nb.getExceptionParameters(k)
        lj.addExclusion(i, j)

    # ---- solute LJ removed from the standard force (it now lives in exceptions + custom force);
    #      solute charges scaled by (1 - lambda_ele) through parameter offsets (exact with PME)
    nb.addGlobalParameter("lambda_ele", 0.0)
    for i in solute:
        q, sig_nb, _ = nb.getParticleParameters(i)
        nb.setParticleParameters(i, q, sig_nb, 0.0)
        nb.addParticleParameterOffset("lambda_ele", i, -params[i][0], 0.0, 0.0)
    nb.setForceGroup(1)
    lj.setForceGroup(2)
    system.addForce(lj)
    system.addForce(mm.MonteCarloBarostat(P_mpa * 10 * u.bar, T * u.kelvin, 25))
    return system, top.topology, gro.getPositions(), solute


def set_lambda(context, k: int):
    context.setParameter("lambda_ele", C.COUL_LAMBDAS[k])
    context.setParameter("lambda_vdw", C.VDW_LAMBDAS[k])


def platform(name: str):
    p = mm.Platform.getPlatformByName(name)
    props = {}
    if name == "CPU":
        props = {"Threads": "1"}
    elif name == "OpenCL":
        props = {"Precision": "mixed"}
    return p, props

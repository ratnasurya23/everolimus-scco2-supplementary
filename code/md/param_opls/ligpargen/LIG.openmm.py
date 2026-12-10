"""Load these OPLS-AA parameters into OpenMM, with the combination rule OPLS uses.

Written by LigParGen for LIG.

WHY THIS FILE EXISTS. The obvious two lines

    pdb = PDBFile("LIG.openmm.pdb")
    system = ForceField("LIG.openmm.xml").createSystem(pdb.topology)

build a system whose Lennard-Jones energies are wrong for OPLS. OpenMM's NonbondedForce combines
the sigma of two atom types as an arithmetic mean (Lorentz-Berthelot); OPLS-AA is parameterised
with the GEOMETRIC mean, and the force field XML format has no way of saying so. On LIG
alone the difference is about half a kcal/mol; in a solvated box, where far more pairs are between
unlike types, it is larger. The same parameters in GROMACS, which reads the combination rule from
the topology, give the geometric answer.

So build the system through this file. `opls_lj` moves the Lennard-Jones into a CustomNonbondedForce
that mixes geometrically, and rescales the 1-4 pairs the same way; charges stay where they were.
With it, OpenMM and GROMACS agree on the energy of this molecule to about 0.02 kcal/mol, which is
the precision of the coordinates themselves.

    from LIG.openmm import build
    pdb, system = build()                      # ready for a Simulation

The impropers are the second thing the XML cannot say. An <Improper> names atom types, and
OpenMM decides the order of the four atoms itself (forcefield.py: the centre atom goes third, or
first; the other two by element and index). BOSS gives each improper as four atoms in a fixed
order, the centre atom second, and the angle depends on that order: with a flat ring every order
gives the same energy, but once the ring bends they differ (0.4 kcal/mol on salicylic acid). So
`build` leaves the XML's impropers out and adds BOSS's own, atom for atom, from IMPROPERS below,
exactly as the GROMACS and AMBER files have them.

The third is which atom is which. OpenMM fits the PDB's atoms onto the XML's residue by the shape
of the bond graph, not by name, so in a symmetric molecule it can put one atom where its mirror
image belongs, and the atom takes the other's charge (36 of the 42 atoms of 18-crown-6, 2.4
kcal/mol). So `build` also sets every atom's charge and Lennard-Jones parameters from ATOMS below,
in the PDB's order, and the 1-4 pairs from them.

Running this file prints the potential energy, as a check that it still agrees with GROMACS.
"""
import io
import math
import os
import re

import openmm
import openmm.app as app
from openmm import unit

HERE = os.path.dirname(os.path.abspath(__file__))
MOLECULE = 'LIG'
PDB = os.path.join(HERE, MOLECULE + ".openmm.pdb")
XML = os.path.join(HERE, MOLECULE + ".openmm.xml")

# BOSS's impropers: four atoms (positions in the PDB, from 0) in BOSS's order, then the force
# constants in kJ/mol of the cosine terms of multiplicity 1 to 4 (phases 0, 180, 0, 180 degrees).
IMPROPERS = [(0, 17, 18, 19, [0.0, 43.932, 0.0, 0.0]), (19, 21, 22, 123, [0.0, 10.46, 0.0, 0.0]), (21, 22, 23, 24, [0.0, 10.46, 0.0, 0.0]), (26, 29, 30, 31, [0.0, 43.932, 0.0, 0.0]), (34, 36, 37, 143, [0.0, 10.46, 0.0, 0.0]), (36, 37, 38, 144, [0.0, 10.46, 0.0, 0.0]), (37, 38, 39, 145, [0.0, 10.46, 0.0, 0.0]), (38, 39, 40, 146, [0.0, 10.46, 0.0, 0.0]), (39, 40, 41, 147, [0.0, 10.46, 0.0, 0.0]), (40, 41, 42, 43, [0.0, 10.46, 0.0, 0.0]), (50, 53, 54, 55, [0.0, 43.932, 0.0, 0.0]), (53, 55, 56, 57, [0.0, 43.932, 0.0, 0.0]), (55, 57, 58, 62, [0.0, 10.46, 0.0, 0.0]), (62, 63, 64, 65, [0.0, 43.932, 0.0, 0.0])]

# Every atom's charge (e), sigma (nm) and epsilon (kJ/mol), in the PDB's order.
ATOMS = [(-0.253628, 0.35, 0.276144), (0.082945, 0.35, 0.276144), (-0.118665, 0.35, 0.276144), (-0.249444, 0.35, 0.276144), (-0.161178, 0.35, 0.276144), (-0.098213, 0.35, 0.276144), (-0.165736, 0.35, 0.276144), (-0.166586, 0.35, 0.276144), (0.085848, 0.35, 0.276144), (-0.400875, 0.29, 0.58576), (-0.052892, 0.35, 0.276144), (0.114865, 0.35, 0.276144), (-0.690454, 0.312, 0.71128), (0.050255, 0.35, 0.276144), (-0.378733, 0.29, 0.58576), (-0.053328, 0.35, 0.276144), (-0.195119, 0.35, 0.276144), (0.375023, 0.355, 0.29288), (-0.436363, 0.296, 0.87864), (-0.124696, 0.35, 0.276144), (-0.223924, 0.35, 0.276144), (-0.191184, 0.355, 0.317984), (-0.09844, 0.355, 0.317984), (-0.204101, 0.35, 0.276144), (0.20918, 0.35, 0.276144), (-0.671123, 0.312, 0.71128), (-0.032916, 0.35, 0.276144), (-0.385583, 0.29, 0.58576), (-0.055872, 0.35, 0.276144), (0.392131, 0.355, 0.29288), (-0.454604, 0.296, 0.87864), (-0.142547, 0.35, 0.276144), (-0.227019, 0.35, 0.276144), (-0.153012, 0.35, 0.276144), (-0.065545, 0.35, 0.276144), (-0.228567, 0.35, 0.276144), (-0.188222, 0.355, 0.317984), (-0.152639, 0.355, 0.317984), (-0.141421, 0.355, 0.317984), (-0.144719, 0.355, 0.317984), (-0.146535, 0.355, 0.317984), (-0.119927, 0.355, 0.317984), (-0.195839, 0.35, 0.276144), (0.122293, 0.35, 0.276144), (-0.200907, 0.35, 0.276144), (0.102938, 0.35, 0.276144), (-0.209216, 0.35, 0.276144), (-0.1632, 0.35, 0.276144), (-0.12634, 0.35, 0.276144), (-0.220909, 0.35, 0.276144), (0.313835, 0.35, 0.276144), (-0.58316, 0.312, 0.71128), (-0.413762, 0.29, 0.58576), (0.328979, 0.355, 0.29288), (-0.372215, 0.296, 0.87864), (0.538353, 0.355, 0.29288), (-0.429178, 0.296, 0.87864), (-0.832041, 0.325, 0.71128), (0.113495, 0.35, 0.276144), (-0.191387, 0.35, 0.276144), (-0.17859, 0.35, 0.276144), (-0.17458, 0.35, 0.276144), (0.179007, 0.35, 0.276144), (0.446198, 0.355, 0.29288), (-0.486821, 0.296, 0.87864), (-0.335576, 0.29, 0.58576), (-0.376582, 0.29, 0.58576), (-0.04887, 0.35, 0.276144), (0.078153, 0.25, 0.12552), (0.078153, 0.25, 0.12552), (0.078153, 0.25, 0.12552), (0.091111, 0.25, 0.12552), (0.110983, 0.25, 0.12552), (0.110983, 0.25, 0.12552), (0.129082, 0.25, 0.12552), (0.100242, 0.25, 0.12552), (0.100242, 0.25, 0.12552), (0.096524, 0.25, 0.12552), (0.096524, 0.25, 0.12552), (0.121501, 0.25, 0.12552), (0.086289, 0.25, 0.12552), (0.086289, 0.25, 0.12552), (0.086289, 0.25, 0.12552), (0.446598, 0.0, 0.0), (0.117683, 0.25, 0.12552), (0.117683, 0.25, 0.12552), (0.106345, 0.25, 0.12552), (0.106345, 0.25, 0.12552), (0.105796, 0.25, 0.12552), (0.105796, 0.25, 0.12552), (0.118053, 0.25, 0.12552), (0.118053, 0.25, 0.12552), (0.164461, 0.25, 0.12552), (0.124137, 0.25, 0.12552), (0.119065, 0.25, 0.12552), (0.094013, 0.25, 0.12552), (0.094013, 0.25, 0.12552), (0.094013, 0.25, 0.12552), (0.093796, 0.25, 0.12552), (0.093796, 0.25, 0.12552), (0.096987, 0.25, 0.12552), (0.099452, 0.25, 0.12552), (0.099452, 0.25, 0.12552), (0.104181, 0.25, 0.12552), (0.104181, 0.25, 0.12552), (0.102414, 0.25, 0.12552), (0.087496, 0.25, 0.12552), (0.087496, 0.25, 0.12552), (0.101163, 0.25, 0.12552), (0.101163, 0.25, 0.12552), (0.432348, 0.0, 0.0), (0.087836, 0.25, 0.12552), (0.084203, 0.25, 0.12552), (0.084203, 0.25, 0.12552), (0.084203, 0.25, 0.12552), (0.097393, 0.25, 0.12552), (0.097393, 0.25, 0.12552), (0.137401, 0.25, 0.12552), (0.137401, 0.25, 0.12552), (0.132421, 0.25, 0.12552), (0.094934, 0.25, 0.12552), (0.094934, 0.25, 0.12552), (0.094934, 0.25, 0.12552), (0.133095, 0.25, 0.12552), (0.106546, 0.25, 0.12552), (0.106546, 0.25, 0.12552), (0.106546, 0.25, 0.12552), (0.097626, 0.25, 0.12552), (0.426583, 0.0, 0.0), (0.12577, 0.25, 0.12552), (0.092347, 0.25, 0.12552), (0.092347, 0.25, 0.12552), (0.092347, 0.25, 0.12552), (0.123285, 0.25, 0.12552), (0.091578, 0.25, 0.12552), (0.091578, 0.25, 0.12552), (0.091578, 0.25, 0.12552), (0.098176, 0.25, 0.12552), (0.098176, 0.25, 0.12552), (0.099583, 0.25, 0.12552), (0.084283, 0.25, 0.12552), (0.084283, 0.25, 0.12552), (0.084283, 0.25, 0.12552), (0.138033, 0.25, 0.12552), (0.147817, 0.25, 0.12552), (0.157952, 0.25, 0.12552), (0.133619, 0.25, 0.12552), (0.162488, 0.25, 0.12552), (0.092471, 0.25, 0.12552), (0.092471, 0.25, 0.12552), (0.092478, 0.25, 0.12552)]


def opls_lj(system):
    """Give `system` OPLS's geometric combination rule, in place. Returns it."""
    nonbonded = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)][0]
    lj = openmm.CustomNonbondedForce(
        "4*epsilon*((sigma/r)^12-(sigma/r)^6); sigma=sqrt(sigma1*sigma2); epsilon=sqrt(epsilon1*epsilon2)")
    lj.addPerParticleParameter("sigma")
    lj.addPerParticleParameter("epsilon")
    lj.setNonbondedMethod(
        openmm.CustomNonbondedForce.CutoffPeriodic
        if nonbonded.getNonbondedMethod() in (openmm.NonbondedForce.PME,
                                              openmm.NonbondedForce.Ewald,
                                              openmm.NonbondedForce.CutoffPeriodic)
        else openmm.CustomNonbondedForce.NoCutoff)
    lj.setCutoffDistance(nonbonded.getCutoffDistance())
    lj.setUseLongRangeCorrection(nonbonded.getUseDispersionCorrection())

    original = [nonbonded.getParticleParameters(i) for i in range(nonbonded.getNumParticles())]
    for charge, sigma, epsilon in original:
        lj.addParticle([sigma, epsilon])
    for i, (charge, sigma, epsilon) in enumerate(original):
        nonbonded.setParticleParameters(i, charge, sigma, epsilon * 0)   # charges stay here

    # 1-2, 1-3 and 1-4 pairs are handled by the exceptions, so the new force must not see them.
    # The 1-4 pairs keep their OPLS half-strength, but mixed geometrically like everything else.
    for i in range(nonbonded.getNumExceptions()):
        a, b, charge, sigma, epsilon = nonbonded.getExceptionParameters(i)
        lj.addExclusion(a, b)
        if epsilon.value_in_unit(unit.kilojoule_per_mole) == 0:
            continue
        sigma_a, epsilon_a = original[a][1], original[a][2]
        sigma_b, epsilon_b = original[b][1], original[b][2]
        mixed_sigma = math.sqrt(sigma_a.value_in_unit(unit.nanometer) *
                                sigma_b.value_in_unit(unit.nanometer)) * unit.nanometer
        mixed_epsilon = 0.5 * math.sqrt(epsilon_a.value_in_unit(unit.kilojoule_per_mole) *
                                        epsilon_b.value_in_unit(unit.kilojoule_per_mole))
        nonbonded.setExceptionParameters(i, a, b, charge, mixed_sigma,
                                         mixed_epsilon * unit.kilojoule_per_mole)
    system.addForce(lj)
    return system


def boss_atoms(pdb, system):
    """Give each atom its own charge and Lennard-Jones parameters from ATOMS, in place, and the
    1-4 pairs OPLS's half of them. Returns `system`."""
    nonbonded = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)][0]
    for i, (charge, sigma, epsilon) in enumerate(ATOMS):
        nonbonded.setParticleParameters(i, charge, sigma, epsilon)
    bonded = [set() for _ in ATOMS]
    for bond in pdb.topology.bonds():
        bonded[bond[0].index].add(bond[1].index)
        bonded[bond[1].index].add(bond[0].index)
    for i in range(nonbonded.getNumExceptions()):
        a, b = nonbonded.getExceptionParameters(i)[:2]
        near = b in bonded[a] or bonded[a] & bonded[b]
        if near or not any(bonded[x] & bonded[b] for x in bonded[a]):
            continue                                   # 1-2 and 1-3 pairs stay excluded
        (qa, sa, ea), (qb, sb, eb) = ATOMS[a], ATOMS[b]
        nonbonded.setExceptionParameters(i, a, b, 0.5 * qa * qb, 0.5 * (sa + sb), 0.5 * math.sqrt(ea * eb))
    return system


def boss_impropers(system):
    """Add BOSS's impropers to `system`, in BOSS's atom order, in place. Returns it."""
    torsions = [f for f in system.getForces() if isinstance(f, openmm.PeriodicTorsionForce)]
    if torsions:
        force = torsions[0]
    else:
        force = openmm.PeriodicTorsionForce()
        system.addForce(force)
    for a, b, c, d, constants in IMPROPERS:
        for n, k in enumerate(constants, 1):
            if k != 0:
                force.addTorsion(a, b, c, d, n, 0.0 if n % 2 else math.pi, k)
    return system


def build(nonbondedMethod=app.NoCutoff, **kwargs):
    """(pdb, system) for this molecule: each atom its own parameters, BOSS's impropers, and OPLS's
    combination rule."""
    pdb = app.PDBFile(PDB)
    with open(XML) as f:
        xml = re.sub(r"<Improper [^>]*/>\s*", "", f.read())
    system = app.ForceField(io.StringIO(xml)).createSystem(pdb.topology, nonbondedMethod=nonbondedMethod, **kwargs)
    return pdb, opls_lj(boss_impropers(boss_atoms(pdb, system)))


if __name__ == "__main__":
    pdb, system = build()
    simulation = app.Simulation(pdb.topology, system, openmm.VerletIntegrator(1 * unit.femtosecond))
    simulation.context.setPositions(pdb.positions)
    energy = simulation.context.getState(getEnergy=True).getPotentialEnergy()
    print("%s: %.3f kcal/mol" % (MOLECULE, energy.value_in_unit(unit.kilocalorie_per_mole)))

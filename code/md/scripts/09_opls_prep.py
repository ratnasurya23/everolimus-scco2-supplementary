"""Step 1 of the OPLS-AA reparametrisation (paper route, Behjati Rad 2019).

1. Maps the LigParGen OPLS-AA topology (param_opls/ligpargen/LIG.gmx.itp, built from the SMILES) onto the atom order
   of build/everolimus.sdf / forcefield_gaff2/EVR.itp by graph isomorphism, and writes the unmodified LigParGen
   topology in that order: param_opls/EVR_lpg.itp + EVR_lpg_atomtypes.itp (+ ligpargen_map.csv).
2. Builds H-capped fragments for the 9 exocyclic rotatable dihedrals and writes ORCA relaxed-scan inputs
   (B3LYP/6-311G, 24 points x 15 deg): param_opls/orca/scans/<label>/.
3. Writes the full-molecule ORCA inputs (B3LYP/6-311G opt -> analytic Hessian -> CHELPG charges):
   param_opls/orca/full/.
"""
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdMolTransforms as T

import config as C
import opls_itp as oi

P = C.ROOT / "param_opls"
LPG = P / "ligpargen"
LEVEL = "B3LYP 6-311G RIJCOSX AutoAux TightSCF"   # paper: B3LYP/6-311G (ORCA 4.0.1.2)

# exocyclic rotatable dihedrals (0-based, build/everolimus.sdf order) and short labels
TORSIONS = [
    ((5, 6, 66, 67), "C16_OMe"),        # macrocycle methoxy
    ((16, 18, 61, 62), "C27_OMe"),      # macrocycle methoxy
    ((25, 26, 43, 44), "linker_a"),     # macrocycle -> cyclohexyl linker
    ((26, 43, 45, 46), "linker_b"),
    ((43, 45, 46, 47), "linker_c"),
    ((48, 49, 54, 55), "ring_O_ether"),  # cyclohexyl C-O of the hydroxyethyl ether
    ((49, 50, 52, 53), "ring_OMe"),     # cyclohexyl methoxy
    ((49, 54, 55, 56), "OCCO_a"),       # hydroxyethyl chain
    ((54, 55, 56, 57), "OCCO_b"),
]
XH = {6: 1.09, 7: 1.01, 8: 0.96}       # cap bond lengths (A)


def generic(m):
    """Copy of `m` with every bond single and no aromaticity, for a pure connectivity match."""
    rw = Chem.RWMol(m)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
    for a in rw.GetAtoms():
        a.SetIsAromatic(False)
        a.SetNoImplicit(True)
        a.SetFormalCharge(0)
    return rw.GetMol()


def map_ligpargen(sdf):
    lpg = Chem.MolFromPDBFile(str(LPG / "LIG.openmm.pdb"), removeHs=False, sanitize=False, proximityBonding=False)
    assert lpg.GetNumAtoms() == sdf.GetNumAtoms() == 151, (lpg.GetNumAtoms(), sdf.GetNumAtoms())
    g_sdf, g_lpg = generic(sdf), generic(lpg)
    match = g_lpg.GetSubstructMatch(g_sdf, useChirality=False)   # match[i_sdf] = i_lpg
    assert len(match) == 151, "LigParGen structure is not the same molecule"
    assert g_lpg.GetNumBonds() == g_sdf.GetNumBonds() == 154
    sdf_of_lpg = [None] * 151
    for i_sdf, i_lpg in enumerate(match):
        sdf_of_lpg[i_lpg] = i_sdf
    return sdf_of_lpg


def gaff2_names():
    names, sec = [], None
    for raw in open(C.ROOT / "forcefield_gaff2" / "EVR.itp"):
        s = raw.split(";")[0].strip()
        if s.startswith("["):
            sec = s
            continue
        if sec == "[ atoms ]" and s:
            names.append(s.split()[4])
    assert len(names) == 151
    return names


def fragment(m, conf, dih):
    """Heavy atoms within 2 bonds of the central bond; grow across every bond that cuttable() refuses (double bonds,
    small rings, bonds whose kept atom is O or N); hydrogens of kept atoms kept; each cut bond capped with H along
    the bond. Returns kept parent indices, cap list, elements and xyz."""
    j, k = dih[1], dih[2]
    dm = Chem.GetDistanceMatrix(m)
    heavy = {a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() > 1}
    keep = {a for a in heavy if min(dm[a, j], dm[a, k]) <= 2}
    ri = m.GetRingInfo()

    def cuttable(a, b):
        # cut a single bond outside small rings when the kept atom is an sp3 carbon (cap = C-H), or an sp2
        # carbon bonded to another carbon (cap = vinyl/aldehyde H); never leave a capped O or N
        bd = m.GetBondBetweenAtoms(a, b)
        A, B = m.GetAtomWithIdx(a), m.GetAtomWithIdx(b)
        small_ring = any(len(r) <= 7 for r in ri.BondRings() if bd.GetIdx() in r)
        if bd.GetBondType() != Chem.BondType.SINGLE or small_ring or A.GetAtomicNum() != 6:
            return False
        return (A.GetHybridization() == Chem.HybridizationType.SP3
                or (A.GetHybridization() == Chem.HybridizationType.SP2 and B.GetAtomicNum() == 6))

    grown = True
    while grown:
        grown = False
        for a in list(keep):
            for nb in m.GetAtomWithIdx(a).GetNeighbors():
                b = nb.GetIdx()
                if b in heavy and b not in keep and not cuttable(a, b):
                    keep.add(b)
                    grown = True
    for a in list(keep):
        keep |= {nb.GetIdx() for nb in m.GetAtomWithIdx(a).GetNeighbors() if nb.GetAtomicNum() == 1}
    kept = sorted(keep)
    X = conf.GetPositions()
    caps, xyz, el = [], [X[i] for i in kept], [m.GetAtomWithIdx(i).GetSymbol() for i in kept]
    for a in kept:
        for nb in m.GetAtomWithIdx(a).GetNeighbors():
            b = nb.GetIdx()
            if b not in keep:
                u = (X[b] - X[a]) / np.linalg.norm(X[b] - X[a])
                xyz.append(X[a] + XH[m.GetAtomWithIdx(a).GetAtomicNum()] * u)
                el.append("H")
                caps.append((a, b))
    return kept, caps, el, np.array(xyz)


def frag_mol(m, kept, caps):
    """RDKit molecule of the fragment: kept parent atoms (parent bond orders) followed by the cap hydrogens."""
    rw = Chem.RWMol()
    for i in kept:
        rw.AddAtom(Chem.Atom(m.GetAtomWithIdx(i).GetAtomicNum()))
    for b in m.GetBonds():
        a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if a1 in kept and a2 in kept:
            rw.AddBond(kept.index(a1), kept.index(a2), b.GetBondType())
    for a, _ in caps:
        h = rw.AddAtom(Chem.Atom(1))
        rw.AddBond(kept.index(a), h, Chem.BondType.SINGLE)
    fm = rw.GetMol()
    Chem.SanitizeMol(fm)
    return fm


def dihedral(p):
    """Dihedral angle (rad) of four points."""
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - np.dot(b0, b1) * b1, b2 - np.dot(b2, b1) * b1
    return np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))


def rotation(axis, ang):
    """Rotation matrix about a unit axis (right-handed)."""
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def write_xyz(path, el, xyz, title=""):
    with open(path, "w") as fh:
        fh.write(f"{len(el)}\n{title}\n")
        for e, (x, y, z) in zip(el, xyz):
            fh.write(f"{e:2s} {x:12.6f} {y:12.6f} {z:12.6f}\n")


def main():
    sdf = Chem.MolFromMolFile(str(C.BUILD / "everolimus.sdf"), removeHs=False)
    conf = sdf.GetConformer()

    # 1. LigParGen topology in our atom order
    sdf_of_lpg = map_ligpargen(sdf)
    top = oi.reindex(oi.parse_itp(LPG / "LIG.gmx.itp"), sdf_of_lpg)
    names = gaff2_names()
    for i, a in enumerate(top["atoms"]):
        assert round(a["mass"]) == round(sdf.GetAtomWithIdx(i).GetMass()), (i, a)
    for b in top["bonds"]:
        assert sdf.GetBondBetweenAtoms(*b["idx"]) is not None, b
    q = sum(a["charge"] for a in top["atoms"])
    oi.write_atomtypes(top, P / "EVR_lpg_atomtypes.itp", "OPLS-AA atom types for Everolimus (LigParGen 3.0.1 / BOSS 5.1)")
    oi.write_itp(top, P / "EVR_lpg.itp", C.SOLUTE, names, C.SOLUTE,
                 "Everolimus, OPLS-AA as generated by LigParGen 3.0.1 (1.14*CM1A-LBCC charges), unmodified,\n"
                 "atoms renumbered to build/everolimus.sdf order (param_opls/ligpargen_map.csv)")
    lpg_names = [a["name"] for a in oi.parse_itp(LPG / "LIG.gmx.itp")["atoms"]]
    with open(P / "ligpargen_map.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sdf_index0", "atom_name", "element", "hybridisation", "ligpargen_index0", "ligpargen_name",
                    "opls_type", "bond_type", "sigma_nm", "epsilon_kJmol", "cm1a_lbcc_charge"])
        tdict = {t["name"]: t for t in top["atomtypes"]}
        lpg_of_sdf = {s: l for l, s in enumerate(sdf_of_lpg)}
        for i, a in enumerate(top["atoms"]):
            t = tdict[a["type"]]
            at = sdf.GetAtomWithIdx(i)
            w.writerow([i, names[i], at.GetSymbol(), str(at.GetHybridization()), lpg_of_sdf[i],
                        lpg_names[lpg_of_sdf[i]], a["type"], t["btype"], t["sigma"], t["eps"], a["charge"]])
    print(f"LigParGen mapped: 151 atoms, {len(top['bonds'])} bonds, {len(top['angles'])} angles, "
          f"{len(top['propers'])} propers, {len(top['impropers'])} impropers, net charge {q:+.2e}")
    by_hyb = {}
    tdict = {t["name"]: t["btype"] for t in top["atomtypes"]}
    for i, a in enumerate(top["atoms"]):
        at = sdf.GetAtomWithIdx(i)
        by_hyb.setdefault((at.GetSymbol(), str(at.GetHybridization())), set()).add(tdict[a["type"]])
    for k, v in sorted(by_hyb.items()):
        print(f"  {k[0]:2s} {k[1]:5s} -> OPLS bond types {sorted(v)}")

    # 2. fragments + constrained optimisations at 24 dihedral values (-180, -165, ..., 165 deg). Each point starts
    #    from the fragment rotated rigidly about the central bond to its target value, relaxed with MMFF94 (removes
    #    the clashes rigid rotation makes), and is then optimised by ORCA with the dihedral frozen ({ D i j k l C }),
    #    so no point depends on the previous one and all can run side by side. Every other rotatable heavy-atom
    #    dihedral of the fragment (acyclic single bond, heavy neighbours on both sides) is held at its value in the
    #    parent conformation, in MMFF and in ORCA: otherwise independent points fall into different backbone
    #    conformers and the profile mixes conformer energies with the scanned rotation (seen in the first run).
    #    Ring torsions and X-H rotors (OH, CH3) stay free.
    scans = P / "orca" / "scans"
    meta = []
    for dih, label in TORSIONS:
        els = [sdf.GetAtomWithIdx(i).GetSymbol() for i in dih]
        kept, caps, el, xyz = fragment(sdf, conf, dih)
        fidx = [kept.index(i) for i in dih]
        n = len(el)
        fm = frag_mol(sdf, kept, caps)
        assert [a.GetSymbol() for a in fm.GetAtoms()] == el
        j, k = fidx[1], fidx[2]
        side, stack = {k}, [k]                     # atoms on the k side of the j-k bond rotate
        while stack:
            for nb in fm.GetAtomWithIdx(stack.pop()).GetNeighbors():
                if nb.GetIdx() not in side and nb.GetIdx() != j:
                    side.add(nb.GetIdx())
                    stack.append(nb.GetIdx())
        assert j not in side, f"{label}: central bond is in a ring"
        mov = sorted(side - {k})
        ring = fm.GetRingInfo()
        context = []                               # other rotatable heavy-atom dihedrals, held at parent values
        for bd in fm.GetBonds():
            b, c = bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()
            if {b, c} == {j, k} or bd.GetBondType() != Chem.BondType.SINGLE or ring.NumBondRings(bd.GetIdx()):
                continue
            na = sorted(x.GetIdx() for x in fm.GetAtomWithIdx(b).GetNeighbors() if x.GetIdx() != c and x.GetAtomicNum() > 1)
            nd = sorted(x.GetIdx() for x in fm.GetAtomWithIdx(c).GetNeighbors() if x.GetIdx() != b and x.GetAtomicNum() > 1)
            if na and nd and fm.GetAtomWithIdx(b).GetAtomicNum() > 1 and fm.GetAtomWithIdx(c).GetAtomicNum() > 1:
                context.append((na[0], b, c, nd[0]))
        far = Chem.GetDistanceMatrix(fm) >= 3      # pairs >= 3 bonds apart, for the clash check
        mp = AllChem.MMFFGetMoleculeProperties(fm)
        phi0 = T.GetDihedralDeg(conf, *dih)
        d = scans / label
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()
        dmin, drigid, ctx_dev = [], [], []

        def set_dihedral(X, target):
            axis = (X[k] - X[j]) / np.linalg.norm(X[k] - X[j])
            R = rotation(axis, np.radians(target - np.degrees(dihedral(X[fidx]))))
            X = X.copy()
            X[mov] = (X[mov] - X[k]) @ R.T + X[k]
            assert abs(((np.degrees(dihedral(X[fidx])) - target + 180) % 360) - 180) < 1e-6
            return X

        for p in range(24):
            target = -180.0 + 15.0 * p
            X = set_dihedral(xyz, target)
            drigid.append(np.linalg.norm(X[:, None] - X[None], axis=-1)[far].min())
            cf = Chem.Conformer(n)
            for i, x in enumerate(X):
                cf.SetAtomPosition(i, x.tolist())
            fm.RemoveAllConformers()
            fm.AddConformer(cf, assignId=True)
            ff = AllChem.MMFFGetMoleculeForceField(fm, mp)
            ff.MMFFAddTorsionConstraint(*fidx, False, target, target, 1.0e4)
            for q in context:
                ff.MMFFAddTorsionConstraint(*q, True, 0.0, 0.0, 1.0e4)
            ff.Minimize(maxIts=10000)
            X = set_dihedral(fm.GetConformer().GetPositions(), target)   # remove the last few 0.01 deg
            ctx_dev.append(max([abs(((np.degrees(dihedral(X[list(q)])) - np.degrees(dihedral(xyz[list(q)])) + 180)
                                     % 360) - 180) for q in context] or [0.0]))
            dmin.append(np.linalg.norm(X[:, None] - X[None], axis=-1)[far].min())
            write_xyz(d / f"p{p:02d}.xyz", el, X, f"{label} dihedral {target:.0f} deg")
            (d / f"p{p:02d}.inp").write_text(
                f"# {label}: fragment ({n} atoms) of Everolimus around parent atoms {'-'.join(map(str, dih))}, "
                f"dihedral frozen at {target:.0f} deg\n! {LEVEL} Opt\n%maxcore 3000\n"
                f"# other rotatable heavy-atom dihedrals held at their parent values: {len(context)}\n"
                f"%geom\n  MaxIter 200\n  Constraints\n    {{ D {fidx[0]} {fidx[1]} {fidx[2]} {fidx[3]} C }}\n"
                + "".join(f"    {{ D {a} {b} {c} {e} C }}\n" for a, b, c, e in context)
                + f"  end\nend\n* xyzfile 0 1 p{p:02d}.xyz\n")
        meta.append(dict(label=label, parent_dihedral=dih, elements=els, fragment_dihedral=fidx, phi0=phi0,
                         targets=[-180.0 + 15.0 * p for p in range(24)], n_atoms=n, parent_atoms=kept,
                         caps=[dict(kept=a, removed=b) for a, b in caps], min_contact_A=dmin,
                         min_contact_rigid_A=drigid, context_dihedrals=[list(q) for q in context],
                         context_max_dev_deg=ctx_dev, smiles=Chem.MolToSmiles(Chem.RemoveHs(fm))))
        print(f"  {label:13s} {'-'.join(els):8s} phi0 {phi0:7.1f}  fragment {n:3d} atoms "
              f"({len(kept)} parent + {len(caps)} cap H), closest 1-4+ contact: rigid {min(drigid):.2f} A, "
              f"after MMFF {min(dmin):.2f} A; {len(context)} context dihedrals held (max drift {max(ctx_dev):.3f} deg)")
    json.dump(meta, open(P / "fragments.json", "w"), indent=1)

    # 3. full molecule
    full = P / "orca" / "full"
    full.mkdir(parents=True, exist_ok=True)
    write_xyz(full / "evr_start.xyz", [a.GetSymbol() for a in sdf.GetAtoms()], conf.GetPositions(),
              "Everolimus, build/everolimus.sdf (RDKit ETKDG + MMFF)")
    (full / "evr_opt.tmpl").write_text(   # job A fills in START_XYZ (restart-aware)
        f"# Everolimus geometry optimisation, B3LYP/6-311G (paper level)\n! {LEVEL} Opt\n"
        "%pal nprocs 48 end\n%maxcore 3500\n%geom MaxIter 600 end\n* xyzfile 0 1 START_XYZ\n")
    (full / "evr_freq.inp").write_text(
        f"# Everolimus analytic Hessian at the optimised geometry (for Seminario bond/angle constants)\n"
        f"! {LEVEL} Freq MORead\n%moinp \"evr_opt.gbw\"\n%pal nprocs 48 end\n%maxcore 3500\n"
        "* xyzfile 0 1 evr_opt.xyz\n")
    (full / "evr_chelpg.inp").write_text(
        "# Everolimus CHELPG charges at the optimised geometry (initial guess for the Nelder-Mead fit)\n"
        "! B3LYP 6-311G TightSCF CHELPG MORead\n%moinp \"evr_opt.gbw\"\n%pal nprocs 48 end\n%maxcore 3500\n"
        "* xyzfile 0 1 evr_opt.xyz\n")
    print(f"ORCA inputs written to {P / 'orca'}")


if __name__ == "__main__":
    main()

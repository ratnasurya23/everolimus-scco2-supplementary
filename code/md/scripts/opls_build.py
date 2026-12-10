"""Assemble the Everolimus OPLS-AA topology from its pieces (all in build/everolimus.sdf atom order):

  LigParGen (param_opls/EVR_lpg.itp)  atom types, Lennard-Jones, impropers, all dihedrals not refitted, pairs
  seminario.json  (10_seminario.py)   r0, k_b of every bond and theta0, k_theta of every angle (B3LYP/6-311G Hessian)
  torsion_fit.json (11_torsion_fit)   Ryckaert-Bellemans C0..C5 of the 9 scanned dihedrals (B3LYP/6-311G scans)
  charges                             CHELPG from evr_chelpg.out (symmetrised, neutral), or a given list
                                      (Nelder-Mead result, 13_charge_fit.py)
"""
import json
import re

import numpy as np

import config as C
import opls_itp as oi

P = C.ROOT / "param_opls"


def symmetry_classes():
    """Topologically equivalent atoms (RDKit canonical ranks without tie breaking), cached in
    param_opls/symmetry_classes.json so the HPC environment (no RDKit) can use them."""
    cache = P / "symmetry_classes.json"
    if cache.exists():
        return json.load(open(cache))
    from rdkit import Chem
    sdf = Chem.MolFromMolFile(str(C.BUILD / "everolimus.sdf"), removeHs=False)
    rank = list(Chem.CanonicalRankAtoms(sdf, breakTies=False))
    classes = {}
    for i, r in enumerate(rank):
        classes.setdefault(r, []).append(i)
    classes = [sorted(v) for _, v in sorted(classes.items(), key=lambda kv: min(kv[1]))]
    json.dump(classes, open(cache, "w"))
    return classes


def read_chelpg(path=P / "orca" / "full" / "evr_chelpg.out"):
    lines = open(path).read().splitlines()
    i = max(k for k, l in enumerate(lines) if l.strip().startswith("CHELPG Charges"))
    q = []
    for line in lines[i + 2:]:
        m = re.match(r"\s*(\d+)\s+\w+\s*:\s*(-?\d+\.\d+)", line)
        if not m:
            break
        q.append(float(m.group(2)))
    assert len(q) == 151, len(q)
    return np.array(q)


def symmetrise(q):
    """Average over topologically equivalent atoms, then remove the residual net charge evenly."""
    q = np.array(q, float)
    for cl in symmetry_classes():
        q[cl] = q[cl].mean()
    return q - q.mean()


def assemble(seminario=True, torsions=True, charges="chelpg"):
    top = oi.parse_itp(P / "EVR_lpg.itp")
    top["atomtypes"] = oi.parse_itp(P / "EVR_lpg_atomtypes.itp")["atomtypes"]
    if seminario:
        s = json.load(open(P / "seminario.json"))
        bmap = {tuple(sorted(b["idx"])): b for b in s["bonds"]}
        amap = {}
        for a in s["angles"]:
            amap[tuple(a["idx"])] = a
            amap[tuple(a["idx"][::-1])] = a
        for b in top["bonds"]:
            v = bmap[tuple(sorted(b["idx"]))]
            b["b0"], b["kb"] = v["b0"], v["kb"]
        for a in top["angles"]:
            v = amap[tuple(a["idx"])]
            a["th0"], a["kth"] = v["th0"], v["kth"]
    if torsions:
        for t in json.load(open(P / "torsion_fit.json")):
            q = tuple(t["parent_dihedral"])
            hit = [d for d in top["propers"] if d["idx"] in (q, q[::-1])]
            if hit:
                hit[0]["par"] = list(t["rb"])
                hit[0]["funct"] = 3
            else:
                top["propers"].append(dict(idx=q, funct=3, par=list(t["rb"])))
    if isinstance(charges, str) and charges == "chelpg":
        charges = symmetrise(read_chelpg())
    if charges is not None and not isinstance(charges, str):
        assert len(charges) == len(top["atoms"])
        for a, q in zip(top["atoms"], charges):
            a["charge"] = float(q)
    return top


def atom_names():
    return [a["name"] for a in oi.parse_itp(P / "EVR_lpg.itp")["atoms"]]

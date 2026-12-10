"""Bond-stretch and angle-bend force constants from the B3LYP/6-311G Hessian (Seminario 1996, paper ref. 72).

Seminario, Int. J. Quantum Chem. 60 (1996) 1271: for atoms A, B the 3x3 block k_AB = -d2E/dx_A dx_B of the
Cartesian Hessian is diagonalised (eigenvalues l_i, eigenvectors v_i);
  bond A-B:     k_b = sum_i l_i |u_AB . v_i|                                   (averaged over k_AB and k_BA)
  angle A-B-C:  1/k_theta = 1/(R_AB^2 sum_i l^AB_i |u_PA . v^AB_i|) + 1/(R_CB^2 sum_i l^CB_i |u_PC . v^CB_i|)
                u_N = unit normal of the plane ABC, u_PA = u_N x u_AB, u_PC = u_CB x u_N
with r0 and theta0 taken from the optimised geometry. GROMACS harmonic terms are V = 1/2 k (x - x0)^2, so k is used
as it comes (no factor 2). Values of topologically equivalent bonds and angles (RDKit canonical ranks) are averaged.

Angles: the original projection also picks up the other angles that share the bond A-B at the same centre, which
makes angle constants about twice too stiff (tested on an OPLS Hessian with known constants: median 1.95 x). The
topology therefore uses the modified Seminario method (Allen, Payne & Cole, J. Chem. Theory Comput. 14 (2018) 274):
each side sum is divided by S_A = 1 + mean over the other angles A-B-X (X != C) of |u_PA(ABC) . u_PA(ABX)|^2, and
the result is averaged over the orders A-B-C and C-B-A. The original values are kept in the CSV for comparison.

Input:  param_opls/orca/full/evr_freq.hess (ORCA), or --hess FILE (any ORCA-format .hess, e.g. a test Hessian)
Output: param_opls/seminario_bonds.csv, param_opls/seminario_angles.csv, param_opls/seminario.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

import config as C
import opls_itp as oi

P = C.ROOT / "param_opls"
EH = 2625.4996394799            # kJ/mol per hartree
BOHR = 0.0529177210903          # nm
K_BOND = EH / BOHR ** 2         # Eh/bohr^2 -> kJ/mol/nm^2
K_ANGLE = EH                    # Eh/rad^2  -> kJ/mol/rad^2


def read_hess(path):
    """Cartesian Hessian (Eh/bohr^2), elements and coordinates (bohr) from an ORCA .hess file."""
    lines = Path(path).read_text().splitlines()
    i = lines.index("$hessian") + 1
    n = int(lines[i].split()[0])
    H = np.zeros((n, n))
    i += 1
    filled = 0
    while filled < n:
        cols = [int(x) for x in lines[i].split()]
        for r in range(n):
            f = lines[i + 1 + r].split()
            H[int(f[0]), cols] = [float(x) for x in f[1:1 + len(cols)]]
        filled += len(cols)
        i += n + 1
    j = lines.index("$atoms") + 1
    na = int(lines[j].split()[0])
    el, X = [], []
    for line in lines[j + 1:j + 1 + na]:
        f = line.split()
        el.append(f[0])
        X.append([float(x) for x in f[2:5]])
    assert 3 * na == n
    return 0.5 * (H + H.T), el, np.array(X)


def eig_block(H, a, b):
    k = -H[3 * a:3 * a + 3, 3 * b:3 * b + 3]
    w, v = np.linalg.eig(k)
    return w.real, v.real


def bond_k(H, X, a, b):
    u = (X[b] - X[a]) / np.linalg.norm(X[b] - X[a])
    ks = []
    for p, q, uu in ((a, b, u), (b, a, -u)):
        w, v = eig_block(H, p, q)
        ks.append(sum(w[i] * abs(np.dot(uu, v[:, i])) for i in range(3)))
    return 0.5 * (ks[0] + ks[1])


def u_perp(X, a, b, c):
    """Unit vector in the plane A-B-C, perpendicular to B->A (u_PA of the angle A-B-C)."""
    u_ab = (X[a] - X[b]) / np.linalg.norm(X[a] - X[b])
    u_cb = (X[c] - X[b]) / np.linalg.norm(X[c] - X[b])
    u_n = np.cross(u_cb, u_ab)
    u_n /= np.linalg.norm(u_n)
    v = np.cross(u_n, u_ab)
    return v / np.linalg.norm(v)


def angle_k(H, X, a, b, c, others=None):
    """Seminario angle constant (Eh/rad^2). others = {atom: [outer atoms X of the other angles atom-b-X]} switches on
    the modified-Seminario scaling; None gives the original 1996 formula."""
    r_ab, r_cb = np.linalg.norm(X[a] - X[b]), np.linalg.norm(X[c] - X[b])
    u_pa, u_pc = u_perp(X, a, b, c), u_perp(X, c, b, a)
    w1, v1 = eig_block(H, a, b)
    w2, v2 = eig_block(H, c, b)
    s1 = sum(w1[i] * abs(np.dot(u_pa, v1[:, i])) for i in range(3))
    s2 = sum(w2[i] * abs(np.dot(u_pc, v2[:, i])) for i in range(3))
    if others is not None:
        for side, (o, partner, u) in enumerate(((a, c, u_pa), (c, a, u_pc))):
            xs = [x for x in others[o] if x != partner]
            f = 1.0 + (np.mean([np.dot(u, u_perp(X, o, b, x)) ** 2 for x in xs]) if xs else 0.0)
            if side == 0:
                s1 /= f
            else:
                s2 /= f
    return 1.0 / (1.0 / (r_ab ** 2 * s1) + 1.0 / (r_cb ** 2 * s2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hess", default=str(P / "orca" / "full" / "evr_freq.hess"))
    ap.add_argument("--out", default=str(P), help="output folder")
    a = ap.parse_args()
    out = Path(a.out)
    H, el, X = read_hess(a.hess)
    sdf = Chem.MolFromMolFile(str(C.BUILD / "everolimus.sdf"), removeHs=False)
    assert el == [at.GetSymbol() for at in sdf.GetAtoms()], "Hessian atoms are not in build/everolimus.sdf order"
    rank = list(Chem.CanonicalRankAtoms(sdf, breakTies=False))
    lpg = oi.parse_itp(P / "EVR_lpg.itp")
    names = [at["name"] for at in lpg["atoms"]]

    bonds = []
    for b in lpg["bonds"]:
        i, j = b["idx"]
        bonds.append(dict(i=i, j=j, key=tuple(sorted((rank[i], rank[j]))), r0=np.linalg.norm(X[i] - X[j]) * BOHR,
                          k=bond_k(H, X, i, j) * K_BOND, r0_lpg=b["b0"], k_lpg=b["kb"]))
    nbrs = {n: set() for n in range(len(el))}
    for b in lpg["bonds"]:
        nbrs[b["idx"][0]].add(b["idx"][1])
        nbrs[b["idx"][1]].add(b["idx"][0])
    angles = []
    for t in lpg["angles"]:
        i, j, k = t["idx"]
        v1, v2 = X[i] - X[j], X[k] - X[j]
        th = np.degrees(np.arccos(np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2)))
        others = {o: [x for x in nbrs[j] if x != o] for o in (i, k)}   # other angles o-j-x share the bond o-j
        k_mod = 0.5 * (angle_k(H, X, i, j, k, others) + angle_k(H, X, k, j, i, others))
        k_orig = 0.5 * (angle_k(H, X, i, j, k) + angle_k(H, X, k, j, i))
        angles.append(dict(i=i, j=j, k_=k, key=(min(rank[i], rank[k]), rank[j], max(rank[i], rank[k])), th0=th,
                           k=k_mod * K_ANGLE, k_orig=k_orig * K_ANGLE, th0_lpg=t["th0"], k_lpg=t["kth"]))
    for rows, fields in ((bonds, ("r0", "k")), (angles, ("th0", "k", "k_orig"))):
        groups = {}
        for r in rows:
            groups.setdefault(r["key"], []).append(r)
        for g in groups.values():
            for f in fields:
                m = float(np.mean([r[f] for r in g]))
                for r in g:
                    r[f + "_avg"] = m
                    r["n_equiv"] = len(g)

    with open(out / "seminario_bonds.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["atom_i", "atom_j", "name_i", "name_j", "r0_nm", "kb_kJmol_nm2", "n_equivalent", "r0_avg_nm",
                    "kb_avg_kJmol_nm2", "r0_ligpargen_nm", "kb_ligpargen_kJmol_nm2"])
        for r in bonds:
            w.writerow([r["i"] + 1, r["j"] + 1, names[r["i"]], names[r["j"]], f"{r['r0']:.5f}", f"{r['k']:.1f}",
                        r["n_equiv"], f"{r['r0_avg']:.5f}", f"{r['k_avg']:.1f}", r["r0_lpg"], r["k_lpg"]])
    with open(out / "seminario_angles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["atom_i", "atom_j", "atom_k", "name_i", "name_j", "name_k", "theta0_deg", "ktheta_kJmol_rad2",
                    "n_equivalent", "theta0_avg_deg", "ktheta_avg_kJmol_rad2", "ktheta_original_seminario_avg",
                    "theta0_ligpargen_deg", "ktheta_ligpargen_kJmol_rad2"])
        for r in angles:
            w.writerow([r["i"] + 1, r["j"] + 1, r["k_"] + 1, names[r["i"]], names[r["j"]], names[r["k_"]],
                        f"{r['th0']:.3f}", f"{r['k']:.2f}", r["n_equiv"], f"{r['th0_avg']:.3f}",
                        f"{r['k_avg']:.2f}", f"{r['k_orig_avg']:.2f}", r["th0_lpg"], r["k_lpg"]])
    json.dump(dict(source=str(a.hess),
                   bonds=[dict(idx=[r["i"], r["j"]], b0=r["r0_avg"], kb=r["k_avg"]) for r in bonds],
                   angles=[dict(idx=[r["i"], r["j"], r["k_"]], th0=r["th0_avg"], kth=r["k_avg"]) for r in angles]),
              open(out / "seminario.json", "w"), indent=0)
    kb = np.array([r["k_avg"] / r["k_lpg"] for r in bonds])
    ka = np.array([r["k_avg"] / r["k_lpg"] for r in angles])
    ko = np.array([r["k_orig_avg"] / r["k_lpg"] for r in angles])
    neg = sum(r["k"] <= 0 for r in bonds + angles)
    print(f"{len(bonds)} bonds, {len(angles)} angles from {a.hess}")
    print(f"  k_bond / LigParGen: median {np.median(kb):.2f} (range {kb.min():.2f}-{kb.max():.2f}); "
          f"k_angle / LigParGen: median {np.median(ka):.2f} (range {ka.min():.2f}-{ka.max():.2f}); "
          f"non-positive constants: {neg}")
    print(f"  original (1996) Seminario angles / LigParGen: median {np.median(ko):.2f} "
          f"(range {ko.min():.2f}-{ko.max():.2f})")
    dr = np.array([r["r0_avg"] - r["r0_lpg"] for r in bonds]) * 10
    dth = np.array([r["th0_avg"] - r["th0_lpg"] for r in angles])
    print(f"  r0 - LigParGen: {np.mean(dr):+.3f} +- {np.std(dr):.3f} A; theta0 - LigParGen: {np.mean(dth):+.2f} "
          f"+- {np.std(dth):.2f} deg")


if __name__ == "__main__":
    main()

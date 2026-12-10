#!/usr/bin/env python
"""Spatial distribution function of CO2 around Everolimus, rendered like Fig. 8 of Behjati Rad et al. (2019).

Fig. 8 of the paper: the solute as thick sticks (carbon cyan, oxygen red, nitrogen blue, hydrogen white) inside a
translucent light-blue isosurface of the CO2 density. Here: CO2-carbon density from the lambda = 0 trajectory
(results/sdf_<state>.npz from 04_analyze.py: frames superposed on Everolimus' heavy atoms, 0.05 nm grid, in units of
the bulk density), Gaussian-smoothed, kept within --shell nm of Everolimus, ray-traced with PyMOL.

Writes results/figures/fig05_sdf.png (main condition) and, with --all, fig05b_sdf_all_temperatures.png.
Usage: python 08_sdf_render.py [--state T318.15_P12] [--level 1.25] [--all]
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

FIG = C.RESULTS / "figures"
BOHR = 18.897259886  # bohr per nm


def write_pdb(path, xyz_nm, el, bonds):
    lines = []
    for i, (p, e) in enumerate(zip(xyz_nm * 10, el), 1):
        lines.append(f"HETATM{i:5d} {e:>2}{i % 100:<2} EVR A   1    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00  0.00          {e:>2}")
    for a, b in bonds:
        lines.append(f"CONECT{a + 1:5d}{b + 1:5d}")
    path.write_text("\n".join(lines) + "\nEND\n")


def write_cube(path, grid, origin_nm, dx_nm, xyz_nm, el):
    z = {"H": 1, "C": 6, "N": 7, "O": 8}
    n = grid.shape
    o = origin_nm * BOHR
    out = ["SDF of CO2 carbon around Everolimus", "g(r) relative to bulk",
           f"{len(el):5d} {o[0]:12.6f} {o[1]:12.6f} {o[2]:12.6f}"]
    for k in range(3):
        v = [0.0, 0.0, 0.0]
        v[k] = dx_nm * BOHR
        out.append(f"{n[k]:5d} {v[0]:12.6f} {v[1]:12.6f} {v[2]:12.6f}")
    for p, e in zip(xyz_nm * BOHR, el):
        out.append(f"{z.get(e, 6):5d} {0.0:12.6f} {p[0]:12.6f} {p[1]:12.6f} {p[2]:12.6f}")
    flat = grid.reshape(n[0] * n[1], n[2])
    for row in flat:
        for j in range(0, len(row), 6):
            out.append(" ".join(f"{v:12.5e}" for v in row[j:j + 6]))
    path.write_text("\n".join(out) + "\n")


def load(state, sigma, shell):
    z = np.load(C.SDF / f"sdf_{state}.npz")
    e = z["edges_nm"]
    dx = float(e[1] - e[0])
    g = gaussian_filter(z["gC"], sigma)
    xyz, el, bonds = z["solute_xyz_nm"], z["elements"].astype(str), z["bonds"]
    centers = e[:-1] + dx / 2
    gx, gy, gz = np.meshgrid(centers, centers, centers, indexing="ij")
    d, _ = cKDTree(xyz[el != "H"]).query(np.c_[gx.ravel(), gy.ravel(), gz.ravel()])
    d = d.reshape(g.shape)
    g = np.where(d < shell, g, 0.0)
    g = np.pad(g, 2)                       # zero border: surfaces close at the edge of the grid
    return g, centers[0] - 2 * dx, dx, xyz, el, bonds


def shell_values(state, sigma=2.0, inner=0.3, outer=0.8):
    """Smoothed g in the solvation shell (inner..outer nm from the nearest Everolimus heavy atom)."""
    z = np.load(C.SDF / f"sdf_{state}.npz")
    e = z["edges_nm"]
    dx = float(e[1] - e[0])
    g = gaussian_filter(z["gC"], sigma)
    xyz, el = z["solute_xyz_nm"], z["elements"].astype(str)
    c = e[:-1] + dx / 2
    gx, gy, gz = np.meshgrid(c, c, c, indexing="ij")
    d, _ = cKDTree(xyz[el != "H"]).query(np.c_[gx.ravel(), gy.ravel(), gz.ravel()])
    m = (d > inner) & (d < outer)
    return g.ravel()[m]


def render(state, out_png, level, sigma=2.0, shell=0.8, width=1600, height=1900, turn=None):
    from pymol import cmd
    g, origin, dx, xyz, el, bonds = load(state, sigma, shell)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        write_pdb(td / "evr.pdb", xyz, el, bonds)
        write_cube(td / "sdf.cube", g, np.array([origin] * 3), dx, xyz, el)
        cmd.reinitialize()
        cmd.load(str(td / "evr.pdb"), "evr")
        cmd.load(str(td / "sdf.cube"), "sdfmap")
    cmd.isosurface("co2sdf", "sdfmap", level)
    cmd.hide("everything", "evr")
    cmd.show("sticks", "evr")
    cmd.set_color("vmd_c", [0.25, 0.75, 0.78])
    cmd.set_color("vmd_o", [0.88, 0.18, 0.18])
    cmd.set_color("vmd_n", [0.20, 0.30, 0.95])
    cmd.set_color("vmd_h", [0.95, 0.95, 0.95])
    cmd.set_color("sdf_blue", [0.45, 0.83, 0.95])
    cmd.color("vmd_c", "evr and elem C")
    cmd.color("vmd_o", "evr and elem O")
    cmd.color("vmd_n", "evr and elem N")
    cmd.color("vmd_h", "evr and elem H")
    cmd.color("sdf_blue", "co2sdf")
    cmd.set("stick_radius", 0.20)
    cmd.set("stick_quality", 20)
    cmd.set("transparency", 0.45, "co2sdf")
    cmd.set("bg_rgb", [1, 1, 1])
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_shadows", 0)
    cmd.set("ambient", 0.45)
    cmd.set("specular", 0.25)
    cmd.set("antialias", 2)
    cmd.set("surface_quality", 2)
    cmd.orient("evr")
    cmd.turn("z", 90)          # long axis vertical, as in the paper's figure
    if turn:
        for ax, ang in turn:
            cmd.turn(ax, ang)
    cmd.zoom("evr", 6.5)
    FIG.mkdir(parents=True, exist_ok=True)
    cmd.png(str(out_png), width=width, height=height, dpi=300, ray=1)
    print("  ", out_png.name, f"level {level}")


def panel_all(press=12.0, level=1.25, sigma=2.0, ref="T318.15_P12"):
    """One render per temperature at the same pressure. Near the critical point CO2 crowds around the solute much more
    (relative to the thin bulk), so one fixed multiple of the bulk density would engulf the molecule at 328-338 K.
    Each panel therefore encloses the same densest fraction of its solvation shell as `level` does at `ref`;
    the level and the mean shell density (both relative to bulk) are printed in the panel titles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]})
    temps = [t for t in C.TEMPS if (C.SDF / f"sdf_{C.state_name(t, press)}.npz").exists()]
    fig, axes = plt.subplots(1, len(temps), figsize=(3.1 * len(temps), 3.9))
    frac = float(np.mean(shell_values(ref, sigma) >= level))
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for ax, t in zip(np.atleast_1d(axes), temps):
            st = C.state_name(t, press)
            sv = shell_values(st, sigma)
            lev = float(np.quantile(sv, 1 - frac))
            p = Path(td) / f"{t}.png"
            render(st, p, lev, sigma, width=900, height=1100)
            ax.imshow(plt.imread(p))
            ax.set_axis_off()
            ax.set_title(f"{t:.2f} K, {press * 10:.0f} bar\nshell {sv.mean():.2f}× bulk · surface {lev:.2f}× bulk",
                         fontsize=9.5, color="#0b0b0b")
            rows.append((t, press, sv.mean(), lev))
    import pandas as pd
    pd.DataFrame(rows, columns=["T_K", "P_MPa", "mean_shell_density_rel_bulk", "surface_level_rel_bulk"]).to_csv(
        C.RESULTS / "sdf_shell_density_120bar.csv", index=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig05b_sdf_all_temperatures.png", dpi=220, bbox_inches="tight", facecolor="white")
    print("   fig05b_sdf_all_temperatures.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="T318.15_P12", help="paper's Fig. 8: 318.15 K, 12 MPa")
    ap.add_argument("--level", type=float, default=1.25, help="isosurface level, multiples of the bulk CO2 density")
    ap.add_argument("--sigma", type=float, default=2.0, help="Gaussian smoothing, grid points (0.05 nm)")
    ap.add_argument("--shell", type=float, default=0.8, help="keep density within this distance (nm) of Everolimus")
    ap.add_argument("--out", default="fig05_sdf.png")
    ap.add_argument("--all", action="store_true", help="also render all temperatures at 120 bar")
    a = ap.parse_args()
    render(a.state, FIG / a.out, a.level, a.sigma, a.shell)
    if a.all:
        panel_all(level=a.level, sigma=a.sigma)


if __name__ == "__main__":
    main()

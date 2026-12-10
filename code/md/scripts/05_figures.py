#!/usr/bin/env python
"""Figures for the Everolimus / scCO2 MD study (same information as Behjati Rad et al. 2019, project style).

Reads results/MD_results.xlsx and results/sdf_*.npz (from 04_analyze.py); writes results/figures/*.png.

  fig01_structure              Everolimus 2-D structure (paper Fig. 2)
  fig02_convergence            dG_solv vs simulation time, forward + reverse (paper Fig. 5)
  fig03_dGsolv                 dG_solv vs pressure and vs CO2 density, per temperature (paper Fig. 6, Table 5)
  fig04_dG_ele_LJ              electrostatic and Lennard-Jones contributions vs pressure (paper Fig. 7a, b)
  fig05_sdf                    spatial distribution of CO2 around Everolimus (paper Fig. 8)
  fig06_co2_density            EPM2 CO2 density vs Span-Wagner EOS (paper Table 4 densities)
  fig07_interaction_energy     Everolimus-CO2 Coulomb / LJ interaction energies vs density
  fig08_solvation_shell        first-shell CO2, radius of gyration, SASA vs density
  fig09_rdf                    site-site RDFs (solute O / OH / C=O / C to CO2)
  fig10_contact_map            CO2 contact frequency per Everolimus atom on the 2-D structure
  fig11_enhancement            log10 enhancement factor E = y2 P / Psat (Eq. 5, Psat-free) vs density
  fig12_diagnostics            <dU/dlambda> curves, BAR per interval, MBAR overlap
Usage: python 05_figures.py [--sdf-state T318.15_P12]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

FIG = C.RESULTS / "figures"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#e34948"
T_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]          # 308 -> 348 K
P_RAMP = ["#c9c7bf", "#a9a7a0", "#898781", "#6b6a65", "#3d3c39", "#0b0b0b"]  # 120 -> 270 bar (neutral ramp)
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                "#256abf", "#184f95", "#0d366b"])
ELEM = {"C": "#6b6a65", "O": RED, "N": BLUE, "H": "#d9d8d2"}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelsize": 9, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": INK, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
    "figure.titlesize": 11, "figure.titleweight": "bold", "mathtext.default": "regular",
})
KJ = "kJ mol$^{-1}$"


def t_color(T):
    return T_RAMP[int(np.clip(round((float(T) - 308.0) / 10.0), 0, 4))]


def p_color(P):
    ps = sorted(C.PRESS_MPA)
    return P_RAMP[int(np.clip(np.argmin([abs(P - x) for x in ps]), 0, len(P_RAMP) - 1))]


def tlab(T):
    return f"{T:.2f} K"


def savefig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("  ", name)


def by_T(df):
    for T, g in df.groupby("T_K"):
        yield T, g.sort_values("P_MPa")


def legend_T(ax, loc="best"):
    ax.legend(title="Temperature", title_fontsize=8, loc=loc)


# ----------------------------------------------------------------------------------------------------------
def fig_structure():
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    m = Chem.RemoveHs(Chem.MolFromMolFile(str(C.BUILD / "everolimus.sdf")))
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(m)
    d = rdMolDraw2D.MolDraw2DCairo(1400, 900)
    o = d.drawOptions()
    o.addStereoAnnotation = False
    o.bondLineWidth = 2
    o.clearBackground = True
    d.DrawMolecule(m)
    d.FinishDrawing()
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / "fig01_structure.png").write_bytes(d.GetDrawingText())
    print("   fig01_structure")
    return m


def fig_convergence(conv, fe, rep=(318.15, 12.0)):
    if conv.empty:
        return
    temps = sorted(conv.T_K.unique())
    fig, axes = plt.subplots(1, len(temps), figsize=(3.0 * len(temps), 2.9), sharey=False, squeeze=False)
    for ax, T in zip(axes[0], temps):
        for P, g in conv[conv.T_K == T].groupby("P_MPa"):
            ax.plot(g.time_ps, g.forward_dG_solv, color=p_color(P), lw=1.6, label=f"{P * 10:.0f} bar")
        ax.set_title(tlab(T))
        ax.set_xlabel("Simulation time per window (ps)")
    axes[0, 0].set_ylabel(f"ΔG$_{{solv}}$ ({KJ})")
    axes[0, -1].legend(title="Pressure", title_fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Convergence of the free energy of solvation (forward BAR estimate)", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "fig02b_convergence_all")

    T0 = min(conv.T_K.unique(), key=lambda t: abs(t - rep[0]))
    P0 = min(conv.P_MPa.unique(), key=lambda p: abs(p - rep[1]))
    g = conv[(conv.T_K == T0) & (conv.P_MPa == P0)]
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    ax.fill_between(g.time_ps, g.forward_dG_solv - g.forward_err, g.forward_dG_solv + g.forward_err, color=BLUE,
                    alpha=0.15, lw=0)
    ax.plot(g.time_ps, g.forward_dG_solv, color=BLUE, marker="o", ms=4, label="forward (first t ps)")
    ax.plot(g.time_ps, g.reverse_dG_solv, color=ORANGE, marker="s", ms=4, ls="--", lw=1.4, label="reverse (last t ps)")
    ax.set_xlabel("Simulation time per window (ps)")
    ax.set_ylabel(f"ΔG$_{{solv}}$ ({KJ})")
    ax.set_title(f"Everolimus, {T0:.2f} K, {P0 * 10:.0f} bar")
    ax.legend(loc="best")
    savefig(fig, "fig02_convergence")


def errbar(ax, x, y, e, color, label, marker="o"):
    ax.errorbar(x, y, yerr=e, color=color, marker=marker, ms=5, mfc=color, mec="white", mew=0.8, lw=1.8,
                capsize=2.5, elinewidth=1, label=label)


def fig_dGsolv(fe):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for T, g in by_T(fe):
        errbar(axes[0], g.P_MPa * 10, g.BAR_dG_solv, g.BAR_err_solv, t_color(T), tlab(T))
        errbar(axes[1], g.rho_EOS_kmol_m3, g.BAR_dG_solv, g.BAR_err_solv, t_color(T), tlab(T))
    axes[0].set_xlabel("Pressure (bar)")
    axes[1].set_xlabel("CO$_2$ density (kmol m$^{-3}$)")
    for ax in axes:
        ax.set_ylabel(f"ΔG$_{{solv}}$ ({KJ})")
    axes[0].set_title("(a) Free energy of solvation vs pressure")
    axes[1].set_title("(b) vs CO$_2$ density")
    legend_T(axes[1])
    fig.tight_layout()
    savefig(fig, "fig03_dGsolv")


def fig_ele_lj(fe):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for T, g in by_T(fe):
        errbar(axes[0], g.P_MPa * 10, g.BAR_dG_ele, g.BAR_err_ele, t_color(T), tlab(T))
        errbar(axes[1], g.P_MPa * 10, g.BAR_dG_LJ, g.BAR_err_LJ, t_color(T), tlab(T))
    axes[0].set_title("(a) Electrostatic contribution, ΔG$_{ele}$")
    axes[1].set_title("(b) Lennard-Jones contribution, ΔG$_{LJ}$")
    for ax in axes:
        ax.set_xlabel("Pressure (bar)")
        ax.set_ylabel(f"ΔG ({KJ})")
    legend_T(axes[1])
    fig.tight_layout()
    savefig(fig, "fig04_dG_ele_LJ")


def fig_sdf(state, level=None):
    f = C.SDF / f"sdf_{state}.npz"
    if not f.exists():
        cands = sorted(C.SDF.glob("sdf_*.npz"))
        if not cands:
            return
        f = cands[0]
        state = f.stem[4:]
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    z = np.load(f)
    g = gaussian_filter(z["gC"], 1.5)
    e = z["edges_nm"]
    dx = e[1] - e[0]
    xyz, el, bonds = z["solute_xyz_nm"], z["elements"], z["bonds"]
    # keep the first solvation shell only (grid points within 0.65 nm of an Everolimus heavy atom)
    from scipy.spatial import cKDTree
    centers = e[:-1] + dx / 2
    gx, gy, gz = np.meshgrid(centers, centers, centers, indexing="ij")
    d_min, _ = cKDTree(xyz[el != "H"]).query(np.c_[gx.ravel(), gy.ravel(), gz.ravel()])
    g = np.where(d_min.reshape(g.shape) < 0.65, g, 0.0)
    if level is None:  # densest ~10 % of the first shell (at least twice the bulk density)
        shell = g[g > 0.5]
        level = max(float(np.quantile(shell, 0.90)) if shell.size > 50 else 2.0, 2.0)
    fig = plt.figure(figsize=(9.6, 4.4))
    for i, (elev, azim) in enumerate(((20, 30), (20, 120))):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        try:
            verts, faces, _, _ = marching_cubes(g, level=level, spacing=(dx, dx, dx))
            verts = verts + e[0] + dx / 2
            ax.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2], color=AQUA, alpha=0.28, lw=0,
                            shade=True)
        except (ValueError, RuntimeError):
            pass
        for a, b in bonds:
            ax.plot(*zip(xyz[a], xyz[b]), color="#3d3c39", lw=1.1)
        heavy = el != "H"
        for sym in ("C", "O", "N"):
            s = el == sym
            ax.scatter(*xyz[s].T, s=22 if sym != "C" else 12, color=ELEM[sym], depthshade=False,
                       edgecolor="white", lw=0.3)
        lim = np.abs(xyz[heavy]).max() + 0.45
        for setlim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
            setlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1), zoom=1.75)
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
    T, P = state.split("_")
    fig.suptitle(f"Spatial distribution of CO$_2$ (carbon) around Everolimus, {T[1:]} K, {float(P[1:]) * 10:.0f} bar "
                 f"(isosurface g = {level:.1f})", x=0.02, ha="left")
    fig.text(0.02, 0.02, "Atoms: carbon gray, oxygen red, nitrogen blue. Surface: CO$_2$ carbon density "
             f"{level:.1f}× the bulk value.", color=INK2, fontsize=8)
    savefig(fig, "fig05_sdf")


def fig_density(dens):
    d = dens.dropna(subset=["rho_EOS_kg_m3"])
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for T, g in by_T(d):
        axes[0].plot(g.P_bar, g.rho_EOS_kg_m3, color=t_color(T), lw=1.6, label=f"{tlab(T)} EOS")
        ok = g.rho_EPM2_kg_m3.notna()
        if ok.any():
            axes[0].errorbar(g.P_bar[ok], g.rho_EPM2_kg_m3[ok], yerr=g.rho_EPM2_err[ok], ls="none", marker="o",
                             ms=5, color=t_color(T), mec="white", mew=0.8, capsize=2)
            axes[1].plot(g.P_bar[ok], g.dev_pct[ok], color=t_color(T), marker="o", ms=5, mec="white", label=tlab(T))
    axes[0].set_xlabel("Pressure (bar)")
    axes[0].set_ylabel("CO$_2$ density (kg m$^{-3}$)")
    axes[0].set_title("(a) Span-Wagner EOS (lines) vs EPM2 MD (points)")
    axes[1].axhline(0, color=AXIS, lw=1)
    axes[1].set_xlabel("Pressure (bar)")
    axes[1].set_ylabel("EPM2 − EOS (%)")
    axes[1].set_title("(b) Deviation of the CO$_2$ model")
    handles = [plt.Line2D([], [], color=t_color(T), marker="o", mec="white", label=tlab(T)) for T in sorted(d.T_K.unique())]
    axes[1].legend(handles=handles, title="Temperature", title_fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig06_co2_density")


def fig_interaction(fe):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for T, g in by_T(fe):
        for ax, col in zip(axes, ("E_int_coul", "E_int_LJ", "E_int_total")):
            ax.plot(g.rho_EOS_kmol_m3, g[col], color=t_color(T), marker="o", ms=5, mec="white", label=tlab(T))
    for ax, t in zip(axes, ("(a) Coulomb", "(b) Lennard-Jones", "(c) Total")):
        ax.set_title(f"{t} Everolimus–CO$_2$ energy")
        ax.set_xlabel("CO$_2$ density (kmol m$^{-3}$)")
        ax.set_ylabel(r"$\langle E\rangle$ (" + KJ + ")")
    legend_T(axes[2])
    fig.tight_layout()
    savefig(fig, "fig07_interaction_energy")


def fig_shell(st, fe):
    if st.empty:
        return
    st = st.merge(fe[["T_K", "P_MPa", "rho_EOS_kmol_m3"]], on=["T_K", "P_MPa"], how="left")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for T, g in by_T(st):
        for ax, (col, sd) in zip(axes, (("first_shell_CO2", "first_shell_CO2_sd"), ("Rg_nm", "Rg_sd"),
                                        ("SASA_nm2", "SASA_sd"))):
            errbar(ax, g.rho_EOS_kmol_m3, g[col], g[sd], t_color(T), tlab(T))
    labels = (("(a) CO$_2$ in the first solvation shell", "Molecules (C within 0.55 nm)"),
              ("(b) Radius of gyration of Everolimus", "R$_g$ (nm)"),
              ("(c) Solvent-accessible surface area", "SASA (nm$^2$)"))
    for ax, (t, y) in zip(axes, labels):
        ax.set_title(t)
        ax.set_ylabel(y)
        ax.set_xlabel("CO$_2$ density (kmol m$^{-3}$)")
    legend_T(axes[0])
    fig.tight_layout()
    savefig(fig, "fig08_solvation_shell")


def fig_rdf(rdf, T=318.15):
    if rdf.empty:
        return
    T0 = min(rdf.T_K.unique(), key=lambda t: abs(t - T))
    r = rdf[rdf.T_K == T0]
    pairs = [p for p in ("O=C (carbonyl)", "O-H (hydroxyl)", "C-O-C (ether/ester)", "H(O-H) ... O(CO2)",
                         "C (solute)", "O (all)") if p in r.pair.unique()]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), squeeze=False)
    for ax, p in zip(axes.flat, pairs):
        for P, g in r[r.pair == p].groupby("P_MPa"):
            ax.plot(g.r_nm, g.g_r, color=p_color(P), lw=1.5, label=f"{P * 10:.0f} bar")
        ax.axhline(1, color=AXIS, lw=0.8)
        target = "O(CO$_2$)" if "O(CO2)" in p else "C(CO$_2$)"
        ax.set_title(f"{p.split(' ...')[0]} to {target}")
        ax.set_xlabel("r (nm)")
        ax.set_ylabel("g(r)")
        ax.set_xlim(0, 1.5)
    for ax in axes.flat[len(pairs):]:
        ax.set_visible(False)
    axes[0, -1].legend(title="Pressure", title_fontsize=8)
    fig.suptitle(f"Site–site radial distribution functions, Everolimus sites to CO$_2$, {T0:.2f} K", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "fig09_rdf")


def fig_contacts(cont, mol, T=318.15, P=12.0):
    if cont.empty or mol is None:
        return
    from rdkit.Chem.Draw import rdMolDraw2D
    T0 = min(cont.T_K.unique(), key=lambda t: abs(t - T))
    P0 = min(cont.P_MPa.unique(), key=lambda p: abs(p - P))
    col = "mean_CO2_within_045nm" if "mean_CO2_within_045nm" in cont else "contact_frequency"
    c = cont[(cont.T_K == T0) & (cont.P_MPa == P0)].set_index("atom_index")[col]
    cmap = SEQ
    lo, hi = float(c.min()), float(c.max()) if c.max() > c.min() else float(c.min()) + 1
    hl = {int(i): tuple(cmap(0.12 + 0.88 * (float(v) - lo) / (hi - lo))[:3]) for i, v in c.items()
          if int(i) < mol.GetNumAtoms()}
    d = rdMolDraw2D.MolDraw2DCairo(1400, 900)
    o = d.drawOptions()
    o.addStereoAnnotation = False
    o.highlightRadius = 0.36
    o.fillHighlights = True
    d.DrawMolecule(mol, highlightAtoms=list(hl), highlightAtomColors=hl, highlightBonds=[])
    d.FinishDrawing()
    tmp = FIG / "_contact_mol.png"
    tmp.write_bytes(d.GetDrawingText())
    img = plt.imread(tmp)
    tmp.unlink()
    fig = plt.figure(figsize=(8.2, 5.6))
    ax = fig.add_axes([0, 0.08, 1, 0.84])
    ax.imshow(img)
    ax.set_axis_off()
    cax = fig.add_axes([0.25, 0.06, 0.5, 0.025])
    sm = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("c", [cmap(0.12), cmap(1.0)]),
                               norm=plt.Normalize(lo, hi))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("Mean number of CO$_2$ carbons within 0.45 nm of the atom" if col != "contact_frequency"
                 else "Fraction of frames with a CO$_2$ carbon within 0.55 nm", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle(f"CO$_2$ contacts per Everolimus atom, {T0:.2f} K, {P0 * 10:.0f} bar", x=0.02, ha="left")
    savefig(fig, "fig10_contact_map")


def fig_enhancement(fe):
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    for T, g in by_T(fe):
        ax.plot(np.log(g.rho_EOS_kmol_m3 * C.MW_CO2), g.log10_enhancement_E, color=t_color(T), marker="o", ms=5,
                mec="white", label=tlab(T))
    ax.set_xlabel("ln ρ$_{CO_2}$ (ρ in kg m$^{-3}$)")
    ax.set_ylabel("log$_{10}$ E = log$_{10}$(y$_2$P/P$^{sat}$)")
    ax.set_title("Enhancement factor from ΔG$_{solv}$ (Eq. 5)")
    legend_T(ax)
    savefig(fig, "fig11_enhancement")


def fig_diagnostics(ti, adj, overlap, T=318.15, P=12.0):
    if ti.empty:
        return
    T0 = min(ti.T_K.unique(), key=lambda t: abs(t - T))
    P0 = min(ti.P_MPa.unique(), key=lambda p: abs(p - P))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for Pp, g in ti[ti.T_K == T0].groupby("P_MPa"):
        c = g[g.window < C.N_COUL]
        v = g[g.window >= C.N_COUL - 1]
        axes[0].plot(c.coul_lambda, c.dUdl_coul, color=p_color(Pp), marker="o", ms=3.5, lw=1.4, label=f"{Pp * 10:.0f} bar")
        axes[1].plot(v.vdw_lambda, v.dUdl_vdw, color=p_color(Pp), marker="o", ms=3.5, lw=1.4)
    axes[0].set_title(r"(a) $\langle\partial U/\partial\lambda\rangle$, charges off")
    axes[1].set_title(r"(b) $\langle\partial U/\partial\lambda\rangle$, Lennard-Jones off")
    axes[0].set_xlabel("λ$_{ele}$")
    axes[1].set_xlabel("λ$_{LJ}$")
    for ax in axes[:2]:
        ax.set_ylabel(r"$\langle\partial U/\partial\lambda\rangle$ (" + KJ + ")")
    axes[0].legend(title=f"{T0:.2f} K", title_fontsize=8)
    key = C.state_name(T0, P0)
    if key in overlap:
        ov = np.array(overlap[key])
        im = axes[2].imshow(ov, cmap=SEQ, vmin=0, vmax=max(0.5, ov.max()))
        axes[2].set_title(f"(c) MBAR overlap, {T0:.2f} K, {P0 * 10:.0f} bar")
        axes[2].set_xlabel("λ window")
        axes[2].set_ylabel("λ window")
        axes[2].grid(False)
        axes[2].set_xticks(range(0, C.N_WIN, 3))
        axes[2].set_yticks(range(0, C.N_WIN, 3))
        fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04).outline.set_visible(False)
    fig.tight_layout()
    savefig(fig, "fig12_diagnostics")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf-state", default="T318.15_P12", help="state for the SDF figure (paper: 318.15 K, 12 MPa)")
    a = ap.parse_args()
    x = pd.read_excel(C.RESULTS / "MD_results.xlsx", sheet_name=None)
    fe = x.get("Free_energy", pd.DataFrame())
    get = lambda k: x.get(k, pd.DataFrame())  # noqa: E731
    overlap = json.loads((C.RESULTS / "summary.json").read_text()).get("overlap", {})
    mol = fig_structure()
    fig_convergence(get("Convergence"), fe)
    if not fe.empty:
        fig_dGsolv(fe)
        fig_ele_lj(fe)
        fig_interaction(fe)
        fig_enhancement(fe)
    # fig05_sdf (paper Fig. 8 style, ray-traced) is made by 08_sdf_render.py; fig_sdf() is the quick matplotlib version
    fig_density(get("CO2_density"))
    fig_shell(get("Structure"), fe)
    fig_rdf(get("RDF"))
    fig_contacts(get("CO2_contacts_per_atom"), mol)
    fig_diagnostics(get("dUdlambda_TI"), get("BAR_per_interval"), overlap)


if __name__ == "__main__":
    main()

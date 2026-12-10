#!/usr/bin/env python
"""Self-contained HTML report (MD_everolimus/report.html) from results/ (04_analyze.py, 05_figures.py).

The comparison with experimental solubility (06_solubility.py) is added once the experimental data are confirmed.
"""
from __future__ import annotations

import ast
import base64
import html
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

FIG = C.RESULTS / "figures"
OPLS = C.FORCEFIELD == "opls"
RHO_SOLID = 1.18     # g/cm3, ACD/Labs prediction for solid Everolimus (same value in 04, 06, 06b)
OUT = C.ROOT / "report.html"
X = pd.read_excel(C.RESULTS / "MD_results.xlsx", sheet_name=None)
SET = ast.literal_eval((C.RUNS / "settings.txt").read_text()) if (C.RUNS / "settings.txt").exists() else {}


def esc(x):
    return html.escape(str(x))


def sci(v, digits=1):
    """3.2 × 10<sup>−31</sup>; a power of ten only when digits=0."""
    e = int(round(np.log10(abs(v)))) if digits == 0 else int(np.floor(np.log10(abs(v))))
    m = v / 10 ** e
    pw = f"10<sup>{e}</sup>".replace("-", "−")
    return pw if digits == 0 else f"{m:.{digits}f} × {pw}"


def img(name, caption, wide=False):
    p = FIG / f"{name}.png"
    if not p.exists():
        return f"<p class='missing'>[missing figure {esc(name)}]</p>"
    im = Image.open(p).convert("RGB")
    maxw = 2000 if wide else 1600
    if im.width > maxw:
        im = im.resize((maxw, int(im.height * maxw / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return (f"<figure><div class='plate'><img loading='lazy' alt='{esc(caption)}' "
            f"src='data:image/jpeg;base64,{b64}'></div><figcaption>{caption}</figcaption></figure>")


def table(df, fmts=None):
    fmts = fmts or {}
    out = ["<div class='tbl'><table><thead><tr>"] + [f"<th>{c}</th>" for c in df.columns] + ["</tr></thead><tbody>"]
    for _, row in df.iterrows():
        out.append("<tr>")
        for c in df.columns:
            v = row[c]
            num = isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
            f = fmts.get(c)
            s = f.format(v) if (f and num and pd.notna(v)) else esc(v)
            out.append(f"<td class='{'n' if num else ''}'>{s}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def kpi(lab, val, sub):
    return f"<div class='kpi'><span class='lab'>{lab}</span><span class='val'>{val}</span><span class='sub'>{sub}</span></div>"


def atom_groups():
    """Chemical description of each Everolimus atom (index = topology index)."""
    from rdkit import Chem
    m = Chem.MolFromMolFile(str(C.BUILD / "everolimus.sdf"), removeHs=False)
    # the 40-O-(2-hydroxyethyl) group, the part that distinguishes Everolimus from sirolimus
    he = set()
    for match in m.GetSubstructMatches(Chem.MolFromSmarts("[CX4;R][OX2;!R][CH2][CH2][OX2H]")):
        he.update(match[1:])
    out = {}
    for a in m.GetAtoms():
        i, s = a.GetIdx(), a.GetSymbol()
        nb = a.GetNeighbors()
        nH = sum(n.GetSymbol() == "H" for n in nb)
        heavy = [n for n in nb if n.GetSymbol() != "H"]
        if i in he:
            d = {"O": "O of the 2-hydroxyethyl group", "C": "CH₂ of the 2-hydroxyethyl group"}.get(s, s)
            if s == "O" and nH:
                d = "OH of the 2-hydroxyethyl group"
        elif s == "O":
            d = "hydroxyl O" if nH else ("carbonyl O" if len(heavy) == 1 else
                                         ("methoxy O" if any(sum(x.GetSymbol() == "H" for x in n.GetNeighbors()) == 3
                                                             for n in heavy) else "ether/ester O"))
        elif s == "C":
            if nH == 3:
                d = "methoxy CH₃" if heavy[0].GetSymbol() == "O" else "methyl CH₃"
            else:
                d = f"{'ring' if a.IsInRing() else 'chain'} C{('H' + str(nH)) if nH > 1 else ('H' if nH else '')}"
        elif s == "N":
            d = "amide N (pipecolate ring)"
        else:
            d = s
        out[i] = d
    return out


def main():
    fe = X["Free_energy"].sort_values(["T_K", "P_MPa"]).reset_index(drop=True)
    dens = X["CO2_density"]
    st = X.get("Structure", pd.DataFrame())
    conv = X.get("Convergence", pd.DataFrame())
    cont = X.get("CO2_contacts_per_atom", pd.DataFrame())

    # ---------------------------------------------------------------- numbers for the text
    g = fe.BAR_dG_solv
    i_min, i_max = g.idxmin(), g.idxmax()
    lj_share = fe.BAR_dG_LJ / fe.BAR_dG_solv * 100
    est_diff = np.maximum((fe.BAR_dG_solv - fe.MBAR_dG_solv).abs(), (fe.BAR_dG_solv - fe.TI_dG_solv).abs())
    rho = fe.rho_EOS_kmol_m3
    Xr = np.c_[np.ones(len(fe)), rho, rho ** 2, fe.T_K - 323.15]
    coef, *_ = np.linalg.lstsq(Xr, g, rcond=None)
    resid = g - Xr @ coef
    r2 = 1 - resid.var() / g.var()
    scatter = float(resid.std(ddof=4))
    per10K = 10 * coef[3]
    dev = dens.dev_pct
    last = conv[conv.fraction == conv.fraction.max()].set_index(["T_K", "P_MPa"])
    half = conv[np.isclose(conv.fraction, 0.5)].set_index(["T_K", "P_MPa"])
    drift = (last.forward_dG_solv - half.forward_dG_solv).abs()
    fr = (half.forward_dG_solv - half.reverse_dG_solv).abs()   # first half vs second half

    def dg_at(T, P):
        r = fe[np.isclose(fe.T_K, T) & np.isclose(fe.P_MPa, P)]
        return float(r.BAR_dG_solv.iloc[0])

    t_lo, t_hi, p_lo, p_hi = fe.T_K.min(), fe.T_K.max(), fe.P_MPa.min(), fe.P_MPa.max()
    span_lo, span_hi = dg_at(t_hi, p_lo) - dg_at(t_lo, p_lo), dg_at(t_hi, p_hi) - dg_at(t_lo, p_hi)
    g308 = fe[np.isclose(fe.T_K, t_lo)].BAR_dG_solv

    # structure
    st = st.merge(fe[["T_K", "P_MPa", "E_int_coul", "E_int_LJ", "rho_EOS_kmol_m3"]], on=["T_K", "P_MPa"], how="left")
    sh = st.first_shell_CO2
    i_sh_lo, i_sh_hi = sh.idxmin(), sh.idxmax()
    rg = st.Rg_nm
    rg_med = rg.median()
    rg_out = st[(rg - rg_med).abs() > 0.05]
    rdf = X.get("RDF", pd.DataFrame())
    rr = rdf[(np.isclose(rdf.T_K, 318.15)) & (rdf.pair == "O=C (carbonyl)") & (rdf.r_nm < 0.4)]
    co_peak = pd.DataFrame([d.loc[d.g_r.idxmax(), ["r_nm", "g_r"]] for _, d in rr.groupby("P_MPa")]) if not rr.empty else None

    def first_peak(pair):
        """median r and g range of the first peak below 0.4 nm at 318.15 K, and peak / following minimum"""
        out = []
        for _, d in rdf[np.isclose(rdf.T_K, 318.15) & (rdf.pair == pair)].groupby("P_MPa"):
            d = d.sort_values("r_nm")
            r, gr = d.r_nm.values, d.g_r.values
            i = int(np.argmax(np.where(r < 0.4, gr, -1)))
            after = gr[(r > r[i]) & (r < 0.5)]
            out.append((r[i], gr[i], gr[i] / max(after.min(), 1e-6) if after.size else 1.0))
        a = np.array(out)
        return dict(r=float(np.median(a[:, 0])), lo=float(a[:, 1].min()), hi=float(a[:, 1].max()), ratio=float(np.median(a[:, 2])))

    peaks = {name: first_peak(pair) for pair, name in (("O=C (carbonyl)", "carbonyl"), ("O-H (hydroxyl)", "hydroxyl"),
                                                       ("C-O-C (ether/ester)", "ether/ester")) if (rdf.pair == pair).any()}
    clear = [k for k, v in peaks.items() if v["ratio"] > 1.6] or ["carbonyl"]
    pk_lo = min(peaks[k]["lo"] for k in clear) if peaks else np.nan
    pk_hi = max(peaks[k]["hi"] for k in clear) if peaks else np.nan
    pk_r = float(np.median([peaks[k]["r"] for k in clear])) if peaks else np.nan
    rdf_cap = ("Site–site radial distribution functions from Everolimus oxygens, hydroxyl hydrogens and carbons to CO₂, 318.15 K. "
               + (f"Only the carbonyl oxygen shows a clear first peak ({pk_r:.2f} nm)." if clear == ["carbonyl"] else
                  f"The {' and '.join(clear)} oxygens show a clear first peak ({pk_r:.2f} nm)."))
    import importlib
    sdfm = importlib.import_module("08_sdf_render")
    shd = pd.Series({(T, P): float(sdfm.shell_values(C.state_name(T, P)).mean())
                     for T in sorted(fe.T_K.unique()) for P in sorted(fe.P_MPa.unique())
                     if (C.SDF / f"sdf_{C.state_name(T, P)}.npz").exists()})
    shd.index = pd.MultiIndex.from_tuples(shd.index)
    shd_tab = shd.unstack()
    shd_tab.columns = [f"{p * 10:.0f} bar" for p in shd_tab.columns]
    shd_tab = shd_tab.reset_index().rename(columns={"index": "T (K)"})
    groups = atom_groups()
    cc = cont[(np.isclose(cont.T_K, 318.15)) & (np.isclose(cont.P_MPa, 12.0))].copy()
    cc["group"] = cc.atom_index.map(groups)
    by_group = (cc.groupby("group").mean_CO2_within_045nm.agg(["mean", "count"]).sort_values("mean", ascending=False)
                .reset_index())
    top = cc.sort_values("mean_CO2_within_045nm", ascending=False).head(8)
    low = cc.sort_values("mean_CO2_within_045nm").head(6)

    sol = X.get("Solubility_vs_experiment", pd.DataFrame())
    fit = X.get("Solubility_fit", pd.DataFrame())
    subl = X.get("Sublimation_pressure", pd.DataFrame())
    iso = X.get("Isotherm_shape", pd.DataFrame())
    has_sol = not sol.empty
    if has_sol:
        fa = fit.iloc[0]
        fc = fit[fit.model.str.contains("left out")].iloc[0]
        frr = fit[fit.model.str.contains("real CO2")].iloc[0]
        dHs = float(subl.dH_sub_kJmol_A.iloc[0])
        i270 = iso[iso.P_bar == iso.P_bar.max()].set_index("T_K")
        poy = float(i270.poynting_term_kJmol.iloc[0])
        rat_e = i270.y_ratio_exp
        rat_m = i270.y_ratio_MD
        hot = i270[i270.index >= 328]
        nc = hot.dG_change_MD_kJmol / hot.dG_change_needed_without_Poynting
        nc_lo, nc_hi = float(nc.min()), float(nc.max())
        cold = i270.iloc[:2]
        cold_gap = float((cold.dG_change_MD_kJmol - cold.dG_change_needed_without_Poynting).abs().max())
        dens_part = float(i270.dG_change_MD_real_density.iloc[-1] - i270.dG_change_MD_kJmol.iloc[-1])
        dens_dev_hot = float(dens[dens.T_K >= 328].dev_pct.abs().max())
        vs_cm3 = 958.2 / RHO_SOLID
    psm = X.get("Psat_methods", pd.DataFrame())
    chk = X.get("Paper_check_valsartan", pd.DataFrame())
    has_theo = has_sol and not psm.empty and {"S", "P"} <= set(psm.key)
    if has_theo:
        mk = psm.set_index("key")
        mS, mP = mk.loc["S"], mk.loc["P"]
        need308 = np.exp(sol[np.isclose(sol.T_K, t_lo)].lnPsat_implied)
        span = np.log10(psm[~psm.fitted.astype(bool)].Psat_308K_Pa)

    gv0 = X.get("GAFF2_vs_OPLS", pd.DataFrame())
    findings = [
        f"Everolimus is strongly solvated by CO₂. The free energy of solvation ranges from {g[i_max]:.1f} kJ mol⁻¹ "
        f"({fe.T_K[i_max]:.2f} K, {fe.P_MPa[i_max] * 10:.0f} bar) to {g[i_min]:.1f} kJ mol⁻¹ ({fe.T_K[i_min]:.2f} K, "
        f"{fe.P_MPa[i_min] * 10:.0f} bar). At the densest conditions that is about {g.min() / -101.5:.1f} times the value the paper reports for "
        "the smaller valsartan (−100 to −103 kJ mol⁻¹).",
        f"CO₂ density controls ΔG<sub>solv</sub>: the denser the CO₂, the more negative it is. Temperature has its own effect "
        f"on top: at equal density, ΔG<sub>solv</sub> is {per10K:.1f} kJ mol⁻¹ less negative per 10 K "
        f"(a smooth fit in density and temperature explains {100 * r2:.0f} % of the variation).",
        f"Temperature matters most at low pressure. At {p_lo * 10:.0f} bar, ΔG<sub>solv</sub> rises by {span_lo:.0f} kJ mol⁻¹ "
        f"from {t_lo:.2f} to {t_hi:.2f} K because the CO₂ thins out near its critical point; at {p_hi * 10:.0f} bar only "
        f"by {span_hi:.0f} kJ mol⁻¹. At {t_lo:.2f} K, where CO₂ is already dense at {p_lo * 10:.0f} bar, ΔG<sub>solv</sub> "
        f"stays between {g308.max():.0f} and {g308.min():.0f} kJ mol⁻¹ with no clear pressure trend.",
        f"Lennard-Jones (dispersion) interactions dominate, as in the paper: ΔG<sub>LJ</sub> is {lj_share.min():.0f}–"
        f"{lj_share.max():.0f} % of ΔG<sub>solv</sub>; the electrostatic part is {fe.BAR_dG_ele.max():.0f} to "
        f"{fe.BAR_dG_ele.min():.0f} kJ mol⁻¹.",
        f"CO₂ crowds around Everolimus more as density rises: {sh[i_sh_lo]:.0f} CO₂ molecules in the first solvation shell at "
        f"{st.T_K[i_sh_lo]:.2f} K and {st.P_MPa[i_sh_lo] * 10:.0f} bar, {sh[i_sh_hi]:.0f} at {st.T_K[i_sh_hi]:.2f} K and "
        f"{st.P_MPa[i_sh_hi] * 10:.0f} bar. The molecule keeps the same compact shape (radius of gyration {rg_med:.2f} nm).",
        (f"The most specific contact is CO₂'s carbon sitting {co_peak.r_nm.median():.2f} nm from Everolimus's carbonyl oxygens "
         f"(the only clear first peak in the radial distribution functions, g ≈ {co_peak.g_r.min():.1f}–{co_peak.g_r.max():.1f}), "
         "the Lewis acid–base interaction known for CO₂ and C=O groups." if clear == ["carbonyl"] else
         f"The most specific contacts are CO₂'s carbon sitting {pk_r:.2f} nm from Everolimus's {' and '.join(clear)} oxygens "
         f"(the clear first peaks in the radial distribution functions, g ≈ {pk_lo:.1f}–{pk_hi:.1f}), the Lewis acid–base "
         "interaction of CO₂'s carbon with oxygen lone pairs.") +
        " Hydrogen bonds from Everolimus's OH groups to CO₂ are rare "
        f"(about {st.OH_to_OCO2_contacts.mean():.1f} at a time).",
        f"Near the critical point CO₂ crowds around Everolimus: at {p_lo * 10:.0f} bar the CO₂ density within 0.3–0.8 nm of the "
        f"molecule is {shd.loc[(t_lo, p_lo)]:.2f}× the bulk value at {t_lo:.2f} K and {shd.loc[(t_hi, p_lo)]:.2f}× at {t_hi:.2f} K; "
        f"at {p_hi * 10:.0f} bar it is {shd.xs(p_hi, level=1).min():.2f}–{shd.xs(p_hi, level=1).max():.2f}× everywhere. The 3-D "
        "density (paper Fig. 8) shows a continuous CO₂ shell around the whole molecule, as the paper found for valsartan.",
        f"The most solvated parts are the 2-hydroxyethyl tail (the group that distinguishes Everolimus from sirolimus), the "
        "methoxy groups and the carbonyl oxygens; the backbone CH groups and the amide nitrogen inside the macrocycle are "
        "least exposed.",
        *([f"Force field: with OPLS-AA built as in the paper (B3LYP/6-311G bonded terms, CHELPG charges), ΔG<sub>solv</sub> is "
           f"{abs(gv0['OPLS - GAFF2 dG_solv'].mean()):.0f} kJ mol⁻¹ {'less' if gv0['OPLS - GAFF2 dG_solv'].mean() > 0 else 'more'} "
           f"negative on average than in the first run with GAFF2, mostly from a weaker Lennard-Jones part "
           f"({gv0['OPLS - GAFF2 dG_LJ'].mean():+.0f} kJ mol⁻¹); the electrostatic part is slightly stronger "
           f"({gv0['OPLS - GAFF2 dG_ele'].mean():+.0f} kJ mol⁻¹). All trends and conclusions are unchanged."]
          if OPLS and not gv0.empty else []),
        f"The CO₂ model (EPM2) is {abs(dev).min():.0f}–{abs(dev).max():.0f} % less dense than real CO₂ (Span–Wagner), most near "
        "the critical point (low pressure, high temperature).",
        *([f"Against the measured solubility (predict sheet), the paper's Eq. (5) with a fitted sublimation pressure gives "
           f"AARD {fa.AARD_pct:.0f} % (median {fa.MedARD_pct:.0f} %, {fa.within_x2_pct:.0f} % of points within a factor 2); the "
           f"paper reported 15 % for valsartan. The simulation predicts a much steeper rise with pressure: from "
           f"{iso.P_bar.min():.0f} to {iso.P_bar.max():.0f} bar the measured solubility increases {rat_e.min():.1f}× ({t_lo:.2f} K) "
           f"to {rat_e.max():.0f}× ({t_hi:.2f} K), the simulated one {rat_m.min():.0f}× to about {rat_m.max() / 1e6:.0f} million×.",
           f"Two things cause the gap. First, Eq. (5) contains a Poynting term that, for a molecule as large as Everolimus, "
           f"adds {poy:.1f} kJ mol⁻¹ (a factor of about 100 at {t_lo:.2f} K) between {iso.P_bar.min():.0f} and "
           f"{iso.P_bar.max():.0f} bar; to match the data ΔG<sub>solv</sub> would have to become less favourable with "
           f"pressure (by {i270.dG_change_needed_kJmol.loc[t_lo]:.0f} kJ mol⁻¹ at {t_lo:.2f} K), while the simulation gives "
           f"{i270.dG_change_MD_kJmol.loc[t_lo]:+.0f} kJ mol⁻¹. Second, near the critical point "
           f"(328–338 K) the simulated ΔG<sub>solv</sub> drops with density {nc_lo:.1f}–{nc_hi:.1f} times faster than the data allow even without "
           f"the Poynting term ({i270.dG_change_MD_kJmol.loc[t_hi]:.0f} vs {i270.dG_change_needed_without_Poynting.loc[t_hi]:.0f} "
           f"kJ mol⁻¹ at {t_hi:.2f} K)."] if has_sol else []),
        *([f"With a theoretical sublimation pressure instead of a fitted one (Bu Ratna's question), the simulated solubility "
           f"misses by many orders of magnitude: from the structure (group contribution) the median simulated/measured ratio is "
           f"about {sci(mS.median_ysim_over_yexp, 0)}, with the paper's own route (database value at 25 °C + Clausius–Clapeyron) "
           f"about {sci(mP.median_ysim_over_yexp, 0)}. Theoretical P<sup>sat</sup> estimates for Everolimus at {t_lo:.2f} K span "
           f"{sci(10 ** span.min(), 0)} to {sci(10 ** span.max(), 0)} Pa, so they cannot test the simulation; the paper's "
           "valsartan agreement rests on its choice of database value."] if has_theo else []),
        f"Precision: BAR error ±{fe.BAR_err_solv.min():.1f}–{fe.BAR_err_solv.max():.1f} kJ mol⁻¹; BAR, MBAR and TI agree within "
        f"{est_diff.max():.1f} kJ mol⁻¹. Points scatter by about ±{scatter:.1f} kJ mol⁻¹ around the smooth trend, because a "
        "large flexible molecule changes shape only slowly; single values are uncertain by about 2 kJ mol⁻¹, the trends are robust.",
    ]

    # ---------------------------------------------------------------- tables
    t5 = pd.DataFrame({
        "T (K)": fe.T_K, "P (bar)": (fe.P_MPa * 10).round(0).astype(int), "ρ CO₂ (kmol m⁻³)": fe.rho_EOS_kmol_m3,
        "ΔG<sub>solv</sub>": fe.BAR_dG_solv, "±": fe.BAR_err_solv, "ΔG<sub>ele</sub>": fe.BAR_dG_ele,
        "ΔG<sub>LJ</sub>": fe.BAR_dG_LJ, "MBAR ΔG<sub>solv</sub>": fe.MBAR_dG_solv, "TI ΔG<sub>solv</sub>": fe.TI_dG_solv})
    f2 = {c: "{:.2f}" for c in t5.columns if c != "P (bar)"}
    t4 = pd.DataFrame({"T (K)": dens.T_K, "P (bar)": dens.P_bar.round(0).astype(int),
                       "ρ EOS (kmol m⁻³)": dens.rho_EOS_kmol_m3, "ρ EPM2 (kmol m⁻³)": dens.rho_EPM2_kmol_m3,
                       "EPM2 − EOS (%)": dens.dev_pct})
    tst = pd.DataFrame({"T (K)": st.T_K, "P (bar)": (st.P_MPa * 10).round(0).astype(int),
                        "CO₂ in 1st shell": st.first_shell_CO2, "R<sub>g</sub> (nm)": st.Rg_nm, "SASA (nm²)": st.SASA_nm2,
                        "OH···O=C=O contacts": st.OH_to_OCO2_contacts, "intramolecular H-bonds": st.intra_Hbonds,
                        "E<sub>Coul</sub> (kJ mol⁻¹)": st.E_int_coul, "E<sub>LJ</sub> (kJ mol⁻¹)": st.E_int_LJ})
    tgrp = by_group.rename(columns={"group": "Atom group", "mean": "CO₂ within 0.45 nm (mean)", "count": "atoms"})
    tatoms = pd.concat([top.assign(rank="most"), low.assign(rank="least")])[["rank", "atom", "group", "mean_CO2_within_045nm"]]
    tatoms = tatoms.rename(columns={"rank": "", "atom": "Atom", "group": "Group", "mean_CO2_within_045nm": "CO₂ within 0.45 nm"})

    meth = pd.DataFrame([
        ("Solute", "Valsartan (435.5 g mol⁻¹)", "Everolimus, C₅₃H₈₃NO₁₄ (958.2 g mol⁻¹, PubChem CID 6442177), 1 molecule"),
        ("Solvent", "512 CO₂, EPM2", "512 CO₂, EPM2 with the paper's Table 2 parameters"),
        ("Conditions", "308.15–328.15 K × 12–24 MPa (12 points)", "308.15–338.15 K × 12–27 MPa (24 points, Bu Ratna's grid)"),
        ("Solute force field", "OPLS-AA, bonded terms and charges fitted with B3LYP/6-311G + density fit",
         ("OPLS-AA: atom types and Lennard-Jones from LigParGen; bonds and angles from the B3LYP/6-311G Hessian "
          "(Seminario); 9 dihedrals fitted to B3LYP/6-311G scans; symmetrised CHELPG charges (the density fit was "
          "tested and not used; see the Force field section)") if OPLS else
         "GAFF2 with AM1-BCC charges (a QM fit of a 151-atom macrocycle was not feasible)"),
        *([("Quantum chemistry", "ORCA 4.0.1.2, B3LYP/6-311G",
            "ORCA 6.1.1, B3LYP/6-311G with RIJCOSX: optimisation, analytic Hessian, CHELPG; 9 relaxed fragment scans (24 × 15°)"),
           ("Combining rule", "geometric (OPLS-AA); EPM2 C–O cross term 0.2892 nm / 47.59 K (Table 2)",
            "geometric (OPLS-AA); EPM2 C–O cross term 0.2892 nm / 47.59 K, as in Table 2")] if OPLS else []),
        ("Engine", "GROMACS 2016.4, double precision",
         "GROMACS 2024 (box, minimisation, equilibration, pure CO₂) + OpenMM 8.6 (λ windows)"),
        ("Electrostatics / cut-off", "PME, 1.2 nm, Fourier spacing 0.12 nm", "PME, 1.2 nm, 0.12 nm"),
        ("Thermostat / barostat", "Langevin τ 2 ps / Parrinello–Rahman τ 2 ps",
         "Langevin τ 2 ps / C-rescale τ 2 ps (GROMACS), Monte Carlo barostat (OpenMM)"),
        ("Time step", "1 fs", "2 fs (bonds to H and CO₂ C=O constrained)"),
        ("Minimisation", "steepest descent + L-BFGS, 100 kJ mol⁻¹ nm⁻¹", "steepest descent + L-BFGS, 100 kJ mol⁻¹ nm⁻¹"),
        ("Equilibration", "NVT 100 ps + NPT 1 ns per λ",
         f"per condition NVT 100 ps + NPT 1 ns; per λ NVT {SET.get('win_nvt', 50):.0f} ps + NPT {SET.get('win_eq', 200):.0f} ps"),
        ("Data collection", "1 ns per λ", f"{SET.get('win_prod', 500):.0f} ps per λ ({SET.get('win_prod0', 1000):.0f} ps at λ = 0)"),
        ("λ windows", "11", f"{C.N_WIN}: {C.N_COUL} electrostatic, then {C.N_WIN - C.N_COUL} Lennard-Jones (soft-core α 0.5)"),
        ("Free energy", "BAR (gmx bar)", "BAR (pymbar), checked with MBAR and TI"),
        ("CO₂ density", "Peng–Robinson EOS", "Span–Wagner EOS; EPM2 density also simulated (pure CO₂, 1 ns)"),
    ], columns=["Item", "Paper (valsartan)", "This study (Everolimus)"])

    kp = "".join([
        kpi("ΔG<sub>solv</sub>", f"{g.max():.0f} to {g.min():.0f}", "kJ mol⁻¹ over 24 conditions"),
        kpi("Lennard-Jones share", f"{lj_share.mean():.0f} %", "of ΔG<sub>solv</sub> on average"),
        kpi("Temperature at equal density", f"+{per10K:.1f}", "kJ mol⁻¹ per 10 K"),
        kpi("CO₂ in the first shell", f"{sh.min():.0f}–{sh.max():.0f}", "molecules, low to high density"),
        kpi("Solubility vs experiment", f"{fa.AARD_pct:.0f} %" if has_sol else "–",
            "AARD, Eq. (5) with fitted P<sup>sat</sup> (paper: 15 %)"),
    ])

    if has_sol:
        tfit = fit.rename(columns={"model": "P<sup>sat</sup> model / variant", "fitted_parameters": "fitted",
                                   "AARD_pct": "AARD (%)", "MedARD_pct": "median ARD (%)", "MaxARD_pct": "max ARD (%)",
                                   "within_x2_pct": "within ×2 (%)", "RMSE_log10": "RMSE log₁₀ y",
                                   "mean_log10_sim_over_exp": "mean log₁₀(y<sub>sim</sub>/y<sub>exp</sub>)"})
        theo_html = ""
        if has_theo:
            tm = psm.rename(columns={"method": "P<sup>sat</sup> estimate", "Psat_298K_Pa": "P<sup>sat</sup> 298 K (Pa)",
                                      "Psat_308K_Pa": "P<sup>sat</sup> 308 K (Pa)", "Psat_338K_Pa": "P<sup>sat</sup> 338 K (Pa)",
                                      "dHsub_kJmol": "ΔH<sub>sub</sub> (kJ mol⁻¹)",
                                      "median_ysim_over_yexp": "median y<sub>sim</sub>/y<sub>exp</sub>",
                                      "within_x2_pct": "within ×2 (%)"})[
                ["P<sup>sat</sup> estimate", "P<sup>sat</sup> 298 K (Pa)", "P<sup>sat</sup> 308 K (Pa)",
                 "P<sup>sat</sup> 338 K (Pa)", "ΔH<sub>sub</sub> (kJ mol⁻¹)", "median y<sub>sim</sub>/y<sub>exp</sub>",
                 "within ×2 (%)"]]
            e3 = "{:.1e}"
            fm = {c: e3 for c in tm.columns if "Pa" in c or "median" in c} | {"ΔH<sub>sub</sub> (kJ mol⁻¹)": "{:.0f}",
                                                                              "within ×2 (%)": "{:.0f}"}

            def t4tab(sheet):
                t = X[sheet]
                t = pd.DataFrame({"T (K)": t["T (K)"], "P (MPa)": t["P (MPa)"], "ρ<sup>SC-CO₂</sup> (kmol m⁻³)": t["rho SC-CO2 (kmol m-3)"],
                                  "10⁵ y₂<sup>exp</sup> (Bu Ratna)": t["1e5 y2 exp (Bu Ratna)"],
                                  "10⁵ y₂<sup>sim</sup> (this MD)": t["1e5 y2 sim (this MD, Eq. 5)"],
                                  "P<sup>sat</sup> used (Pa)": t["Psat used (Pa)"], "y<sub>sim</sub>/y<sub>exp</sub>": t["y2 sim / y2 exp"]})
                return table(t, {"T (K)": "{:.2f}", "P (MPa)": "{:.1f}", "ρ<sup>SC-CO₂</sup> (kmol m⁻³)": "{:.2f}",
                                 "10⁵ y₂<sup>exp</sup> (Bu Ratna)": "{:.2f}", "10⁵ y₂<sup>sim</sup> (this MD)": e3,
                                 "P<sup>sat</sup> used (Pa)": e3, "y<sub>sim</sub>/y<sub>exp</sub>": e3})
            dev_chk = float((chk["1e6 y sim rebuilt here"] / chk["1e6 y sim (paper Table 4)"] - 1).abs().max() * 100)
            theo_html = f"""
<h3>Table 4 with a theoretical sublimation pressure (not fitted)</h3>
<p>Bu Ratna asked whether P<sup>sat</sup> can be calculated theoretically instead of fitted to her data. The paper
(Behjati Rad et al. 2019, section 3.1) took a vapour pressure of valsartan at 25 °C, 1.06 × 10⁻¹⁹ mmHg, from the supplier
(its ref. 65) and carried it to 308–328 K with the Clausius–Clapeyron equation (ref. 66). EPA's CompTox database lists exactly
this number as the ACD/Labs Percepta prediction, so it is a computed value, not a measurement. The paper does not give the
sublimation enthalpy; its Table 4 is reproduced from its Table 5 within {dev_chk:.1f} % with v<sub>s</sub> =
{chk['v_s used (cm3/mol)'].iloc[0]:.0f} cm³ mol⁻¹ and ΔH<sub>sub</sub> = {chk['dHsub implied (kJ/mol)'].iloc[0]:.0f} kJ mol⁻¹
(sheet Paper_check_valsartan).</p>
<p>Two theoretical routes for Everolimus, neither fitted to the measurements:</p>
<ul>
<li><strong>S, from the structure.</strong> Group contribution (GC+, Hukkerikar et al. 2012) gives the normal boiling point
T<sub>b</sub>, ΔH<sub>vap</sub> and ΔH<sub>fus</sub>; with the measured T<sub>m</sub> = 381 K,
ln(P<sup>sat</sup>/1 atm) = −(ΔH<sub>vap</sub>/R)(1/T − 1/T<sub>b</sub>) − (ΔH<sub>fus</sub>/R)(1/T − 1/T<sub>m</sub>).
P<sup>sat</sup>(308.15 K) = {sci(mS.Psat_308K_Pa)} Pa; simulated/measured solubility, median {sci(mS.median_ysim_over_yexp)}.</li>
<li><strong>P, as in the paper.</strong> Database prediction at 25 °C carried to T with Clausius–Clapeyron. ACD/Labs (the
paper's source) gives 0.0 mmHg for Everolimus, below what it reports, so the only numeric value is EPA's OPERA 2.6 prediction,
7.2 × 10⁻⁹ mmHg; ΔH<sub>sub</sub> = ΔH<sub>vap</sub> + ΔH<sub>fus</sub> from GC+. P<sup>sat</sup>(308.15 K) =
{sci(mP.Psat_308K_Pa)} Pa; simulated/measured, median {sci(mP.median_ysim_over_yexp)}, i.e. y<sub>sim</sub> far above 1, which is
impossible.</li>
</ul>
{img('fig16_Psat_methods', 'Sublimation pressure of Everolimus: fitted to the measurements (blue), from the structure (orange: GC+ cycle; yellow: Mackay 1982 equation), as in the paper (green), and the same routes with other predicted boiling points or ΔH<sub>sub</sub> (grey dashed). Grey dots: the P<sup>sat</sup> each measured point needs through Eq. (5) with the MD ΔG<sub>solv</sub>.')}
{table(tm, fm)}
<p class="note">Given the simulated ΔG<sub>solv</sub>, the measured points need P<sup>sat</sup> ≈
{sci(need308.min(), 0)}–{sci(need308.max(), 0)} Pa at {t_lo:.2f} K. The theoretical estimates span about
{span.max() - span.min():.0f} orders of magnitude depending only on which predicted boiling point and which equation are used.
Eq. (5) is proportional to P<sup>sat</sup>, so judging the simulation within a factor 2 needs P<sup>sat</sup> within a factor 2.
For valsartan the two database predictions also differ by 9 orders (ACD/Labs 1.06 × 10⁻¹⁹ mmHg, OPERA 4.2 × 10⁻¹⁰ mmHg).
For a molecule as large as Everolimus (958 g mol⁻¹, decomposes before boiling) a theoretical P<sup>sat</sup> can only bracket
the value; the fitted P<sup>sat</sup> (model A) lies inside that bracket.</p>
<details><summary>Table 4 with P<sup>sat</sup> from the structure (S), all 24 points</summary>{t4tab('Table4_Psat_structure')}</details>
<details><summary>Table 4 with P<sup>sat</sup> as in the paper (P), all 24 points</summary>{t4tab('Table4_Psat_paper_method')}</details>
<p class="note">The same tables as pictures: results/figures/table04b_Psat_from_structure.png and
table04c_Psat_as_in_paper.png; inputs in results/Psat_estimates.json (scripts/06a_psat_estimates.py).</p>
"""
        tiso = pd.DataFrame({"T (K)": i270.index, "measured y(270)/y(120)": rat_e.values,
                             "simulated y(270)/y(120)": rat_m.values,
                             "ΔG change needed by the data": i270.dG_change_needed_kJmol.values,
                             "…without the Poynting term": i270.dG_change_needed_without_Poynting.values,
                             "ΔG change in the MD": i270.dG_change_MD_kJmol.values,
                             "MD at the real CO₂ density": i270.dG_change_MD_real_density.values})
        tsub = subl[["T_K", "Psat_A_Pa", "Psat_B_Pa"]].rename(columns={"T_K": "T (K)", "Psat_A_Pa": "P<sup>sat</sup>, Clausius–Clapeyron (Pa)",
                                                                   "Psat_B_Pa": "P<sup>sat</sup>, per isotherm (Pa)"})
        tpts = pd.DataFrame({"T (K)": sol.T_K, "P (MPa)": sol.P_MPa, "ρ<sup>SC-CO₂</sup> (kmol m⁻³)": sol.rho_EOS_kmol_m3,
                             "10⁵ y₂<sup>exp</sup> (Bu Ratna)": sol.y_exp * 1e5, "10⁵ y₂<sup>sim</sup> (this MD)": sol.y_sim_A * 1e5,
                             "ARD (%)": sol.ARD_A_pct})
        sol_html = f"""
<p>The paper turns ΔG<sub>solv</sub> into solubility with its Eq. (5),
y₂ = P<sup>sat</sup> exp(v<sub>s</sub>(P − P<sup>sat</sup>)/RT) / (ρk<sub>B</sub>T exp(ΔG<sub>solv</sub>/RT)).
The sublimation pressure P<sup>sat</sup> of Everolimus is not published, so it was fitted to the 24 measured points with
Clausius–Clapeyron (ln P<sup>sat</sup> = A − B/T, two parameters); the change with pressure along each isotherm is then a pure
prediction of the simulation. v<sub>s</sub> = MW / {RHO_SOLID} g cm⁻³ (ACD/Labs predicted density of solid Everolimus). The paper's own simulated solubilities follow Eq. (5) within 0.2 %
with v<sub>s</sub> = MW / 1.20 g cm⁻³ (its printed 63 × 10⁻⁴ m³ mol⁻¹ is a misprint for 3.6 × 10⁻⁴), so this is the same method.
Measured values: <code>predict</code> sheet, Everolimus (the values are unchanged in Bu Ratna's corrected file of 30 November 2026).</p>
{img('fig13_solubility_vs_experiment', 'Measured (orange points) and simulated (blue lines) solubility of Everolimus, one panel per temperature, log scale (paper Fig. 4). Solid line: P<sup>sat</sup>(T) by Clausius–Clapeyron; dashed line: one P<sup>sat</sup> per isotherm, which tests only the shape along each isotherm.')}
<div class="two">{img('fig14_solubility_parity', 'Parity plot, P<sup>sat</sup> by Clausius–Clapeyron; colour and marker shape = temperature (308.15 K blue circles, 318.15 K aqua squares, 328.15 K yellow triangles, 338.15 K red diamonds). The band marks agreement within a factor 2.')}
<div>{table(tfit, {"AARD (%)": "{:.3g}", "median ARD (%)": "{:.3g}", "max ARD (%)": "{:.3g}", "within ×2 (%)": "{:.0f}", "RMSE log₁₀ y": "{:.2f}", "mean log₁₀(y<sub>sim</sub>/y<sub>exp</sub>)": "{:+.1f}"})}
<p class="note">Fitted sublimation enthalpy {dHs:.0f} kJ mol⁻¹. A 1 kJ mol⁻¹ change in ΔG<sub>solv</sub> changes y by about 50 % at
308 K, so the ±{scatter:.1f} kJ mol⁻¹ point scatter of the simulation alone means about a factor 2 per point; the paper's 15 %
would need ΔG<sub>solv</sub> accurate to about 0.4 kJ mol⁻¹.</p></div></div>
<h3>Where the mismatch comes from</h3>
<p>Along an isotherm, Eq. (5) fixes how much ΔG<sub>solv</sub> must change between two pressures to give the measured change in
solubility, without needing P<sup>sat</sup>. The figure compares that with the simulation.</p>
{img('fig15_dG_change_needed_vs_MD', 'Change of ΔG<sub>solv</sub> from 120 bar: needed by the measurements through Eq. (5) (orange, solid), the same without the Poynting term (orange, dashed), and the simulation (blue).')}
{table(tiso, {c: "{:.1f}" for c in tiso.columns if c not in ("T (K)", "simulated y(270)/y(120)")} | {"T (K)": "{:.2f}", "simulated y(270)/y(120)": "{:.3g}"})}
<ul>
<li><strong>Poynting term.</strong> Everolimus's molar volume (about {vs_cm3:.0f} cm³ mol⁻¹) makes the factor exp(v<sub>s</sub>ΔP/RT) worth
{poy:.1f} kJ mol⁻¹ between 120 and 270 bar, about a factor 100 in y at 308 K, while the measured solubility rises only
{rat_e.min():.1f}×. To match, ΔG<sub>solv</sub> would have to become less favourable with pressure (by
{i270.dG_change_needed_kJmol.loc[t_lo]:.0f} kJ mol⁻¹ at 308 K). The simulation gives {i270.dG_change_MD_kJmol.loc[t_lo]:+.0f}
kJ mol⁻¹ at 308 K and {i270.dG_change_MD_kJmol.iloc[1]:+.0f} kJ mol⁻¹ at 318 K, within about {np.ceil(cold_gap):.0f} kJ mol⁻¹ of what the data need
if the Poynting term is left out. One possible reason is that Eq. (5)
treats the solid as pure; if CO₂ dissolves in solid Everolimus at high pressure, the solid's chemical potential rises less than
the Poynting term assumes.</li>
<li><strong>Near-critical region.</strong> At 328–338 K, where CO₂ is thin at 120 bar, the simulated ΔG<sub>solv</sub> becomes more
favourable with density much faster than the data allow, even without the Poynting term. Part of this (about {dens_part:.0f} kJ mol⁻¹ at {t_hi:.0f} K)
comes from the EPM2 model being up to {dens_dev_hot:.0f} % less dense than real CO₂ there; using ΔG<sub>solv</sub> at the real CO₂ density lowers
the AARD to {frr.AARD_pct:.0f} %. The rest points to the Everolimus–CO₂ interaction strength of the force field
({'OPLS-AA with EPM2 and geometric combining rules' if OPLS else 'GAFF2 with EPM2 and standard combining rules'}) or to the limited sampling of this large, flexible molecule.</li>
<li><strong>Temperature.</strong> Predicting a whole isotherm with P<sup>sat</sup> fitted to the other three gives AARD
{fc.AARD_pct:.0f} %. The fitted sublimation enthalpy, {dHs:.0f} kJ mol⁻¹, is high and probably absorbs part of the simulation's
temperature dependence.</li>
</ul>
<p>Possible next steps: longer λ windows to reduce the scatter; a scaling factor for the Everolimus–CO₂ Lennard-Jones
interaction fitted to a few measured points (a common correction for CO₂ systems); or a measured sublimation pressure or
solid density for Everolimus, which would remove the fitted parameters.</p>
{table(tsub, {"T (K)": "{:.2f}", "P<sup>sat</sup>, Clausius–Clapeyron (Pa)": "{:.2e}", "P<sup>sat</sup>, per isotherm (Pa)": "{:.2e}"})}
<h3>Table 4 analog: measured and simulated solubility (same layout as the paper's Table 4)</h3>
{table(tpts, {"T (K)": "{:.2f}", "P (MPa)": "{:.1f}", "ρ<sup>SC-CO₂</sup> (kmol m⁻³)": "{:.2f}", "10⁵ y₂<sup>exp</sup> (Bu Ratna)": "{:.2f}",
              "10⁵ y₂<sup>sim</sup> (this MD)": "{:.3g}", "ARD (%)": "{:.0f}"})}
<p class="note">Simulated values: Eq. (5) with the MD ΔG<sub>solv</sub> and P<sup>sat</sup>(T) fitted by Clausius–Clapeyron
(the sublimation pressure of Everolimus is not published). The same table as a picture: results/figures/table04_solubility_like_paper.png.</p>
{theo_html}
{img('fig11_enhancement', 'Enhancement factor E = y₂P/P<sup>sat</sup> from Eq. (5), which needs no sublimation pressure, against ln ρ.')}
"""
    else:
        sol_html = "<p>No experimental comparison yet (run 06_solubility.py).</p>"

    ff_html = ""
    if OPLS:
        s3 = X.get("Table_S3_dihedrals", pd.DataFrame())
        cf = X.get("Charge_fit", pd.DataFrame())
        gv = X.get("GAFF2_vs_OPLS", pd.DataFrame())
        s1, s2 = X.get("Table_S1_bonds", pd.DataFrame()), X.get("Table_S2_angles", pd.DataFrame())
        cfv = dict(zip(cf.iloc[:12, 0], cf.iloc[:12, 1])) if not cf.empty else {}
        rho_chelpg = next((float(v) for k, v in cfv.items() if str(k).startswith("density at CHELPG")), np.nan)
        dmax = next((abs(float(v)) for k, v in cfv.items() if str(k).startswith("largest change")), np.nan)
        tors = ""
        if not s3.empty:
            better = int((s3["RMSE accessible, fitted"] < s3["RMSE accessible, LigParGen term"]).sum())
            tors = (f"The fitted terms reproduce the B3LYP energies below {s3.columns[s3.columns.str.startswith('points <=')][0][10:]} "
                    f"better than LigParGen's own terms for {better} of the {len(s3)} dihedrals (RMSE "
                    f"{s3['RMSE accessible, fitted'].min():.1f}–{s3['RMSE accessible, fitted'].max():.1f} kJ mol⁻¹).")
        comp = ""
        if not gv.empty:
            d = gv["OPLS - GAFF2 dG_solv"]
            comp = (f"<p>Compared with the first run (GAFF2 / AM1-BCC, same protocol), ΔG<sub>solv</sub> with OPLS-AA is "
                    f"{abs(d.mean()):.1f} kJ mol⁻¹ {'less' if d.mean() > 0 else 'more'} negative on average (OPLS − GAFF2 "
                    f"{d.min():+.1f} to {d.max():+.1f} kJ mol⁻¹ over the 24 conditions). The Lennard-Jones part changes by "
                    f"{gv['OPLS - GAFF2 dG_LJ'].mean():+.1f} and the electrostatic part by {gv['OPLS - GAFF2 dG_ele'].mean():+.1f} "
                    "kJ mol⁻¹ on average; the trends with pressure and temperature are the same. "
                    "The GAFF2 report is kept as report_gaff2.html.</p>"
                    + img('fig19_gaff2_vs_opls', 'ΔG<sub>solv</sub>, ΔG<sub>ele</sub> and ΔG<sub>LJ</sub> with OPLS-AA (filled, solid) and GAFF2 (open, dashed) against pressure, coloured by temperature.'))
        ff_html = f"""
<section id="ff"><h2>Force field (paper route)</h2>
<p>As in the paper, the Everolimus parameters come from quantum chemistry at the B3LYP/6-311G level (ORCA 6.1.1).
Atom types and Lennard-Jones parameters are OPLS-AA from LigParGen. The {len(s1) or 154} bond and {len(s2) or 291} angle
force constants and equilibrium values come from the Hessian of the optimised molecule by the Seminario method (Tables S1, S2).
Nine dihedrals that decide the shape of the side groups and the hydroxyethyl tail were fitted to relaxed B3LYP scans of capped
fragments (Table S3, Figure S1). {tors}</p>
{img('fig17_torsion_profiles', 'Torsion profiles of the 9 fitted dihedrals: B3LYP/6-311G (blue points), OPLS-AA with the fitted term (red) and with the LigParGen term (grey dotted). Shaded: the energy range used for the fit (paper Fig. 3).')}
<p>The paper refined the starting charges with a Nelder–Mead search against the measured density. Everolimus has no measured
density, only an ACD/Labs prediction of 1.18 ± 0.1 g cm⁻³. The amorphous solid with the symmetrised CHELPG charges gave
{rho_chelpg:.3f} g cm⁻³, {RHO_SOLID - rho_chelpg:.2f} g cm⁻³ below the prediction ({'within' if RHO_SOLID - rho_chelpg <= 0.1 else 'just outside'} its uncertainty).
Moving one charge class by 0.05 e changed the density by at most {dmax:.3f} g cm⁻³, so reaching 1.18 would have needed charge
changes about {(RHO_SOLID - rho_chelpg) / dmax:.0f} times larger than that on several atoms, to match a predicted rather than a measured value. The search was stopped after the first simplex and the CHELPG charges were used
in all simulations (Table S4, Charge_fit sheet, Figure S2).</p>
{img('fig18_charge_fit', 'Density test of the charges: density of the amorphous solid for the points of the initial simplex against the predicted 1.18 g cm⁻³ (left), and the density change when one charge class is raised by 0.05 e (right; red = beyond 3 noise SD).')}
{comp}
</section>"""

    body = f"""
<header class="top"><div class="wrap">
<p class="eyebrow">Molecular dynamics · Everolimus in supercritical CO₂ · method of Behjati Rad et al., J. Mol. Liq. 294 (2019) 111636</p>
<h1>Everolimus in scCO₂: free energy of solvation and molecular picture</h1>
<p class="lede">One Everolimus molecule in 512 EPM2 CO₂ molecules at 308.15, 318.15, 328.15 and 338.15 K and 120–270 bar.
The free energy of solvation was computed by switching off the Everolimus–CO₂ interactions in {C.N_WIN} λ windows (BAR) and split
into electrostatic and Lennard-Jones parts, as in the paper.</p>
<nav class="toc"><a href="#findings">Findings</a><a href="#method">Method</a>{'<a href="#ff">Force field</a>' if OPLS else ''}<a href="#dg">Free energy</a>
<a href="#conv">Convergence</a><a href="#rho">CO₂ density</a><a href="#struct">Molecular picture</a><a href="#sol">Solubility vs experiment</a>
<a href="#files">Files</a></nav>
</div></header>
<main class="wrap">
<section id="findings"><h2>Findings</h2>
<div class="kpis">{kp}</div>
<ul>{''.join(f'<li>{f}</li>' for f in findings)}</ul>
</section>

<section id="method"><h2>Method</h2>
<p>The conditions follow the paper; where something differs, the table says what and why.</p>
{table(meth)}
<p>Only the Everolimus–CO₂ interactions are switched off; the molecule's own internal interactions stay unchanged. GROMACS
cannot do this for a solute longer than the cut-off (Everolimus is about 2.5 nm long), so the λ windows run in OpenMM with the same
force field, PME and cut-off; at λ = 0 the OpenMM energy matched the unmodified system within 0.2 kJ mol⁻¹. All runs: BRIN HPC,
{'two consecutive 64-core jobs (the first reached the 1-day limit; the second continued from the finished windows)' if OPLS else 'one 64-core job'},
24 conditions × {C.N_WIN} windows, 0 failures.</p>
{img('fig01_structure', 'Everolimus (C₅₃H₈₃NO₁₄), the structure used in the simulation (paper Fig. 2).')}
</section>
{ff_html}

<section id="dg"><h2>Free energy of solvation</h2>
<p>ΔG<sub>solv</sub> = ΔG<sub>ele</sub> + ΔG<sub>LJ</sub> in kJ mol⁻¹ (negative = favourable), the paper's Table 5 for Everolimus.
± is the BAR statistical error.</p>
{table(t5, f2)}
{img('fig03_dGsolv', 'ΔG<sub>solv</sub> against pressure (a, paper Fig. 6) and against CO₂ density (b). Error bars (BAR) are smaller than the markers.')}
{img('fig04_dG_ele_LJ', 'Electrostatic (a) and Lennard-Jones (b) contributions against pressure (paper Fig. 7a, b).')}
</section>

<section id="conv"><h2>Convergence and checks</h2>
<ul>
<li>Between half and all of the production data, ΔG<sub>solv</sub> changed by {drift.median():.1f} kJ mol⁻¹ (median; largest {drift.max():.1f}).
The first and second halves differ by {fr.median():.1f} kJ mol⁻¹ (median; largest {fr.max():.1f}).</li>
<li>Neighbouring λ windows overlap well: the smallest MBAR overlap is {fe.min_adjacent_overlap.min():.2f} (above 0.03 is considered enough).</li>
<li>BAR, MBAR and TI agree within {est_diff.max():.1f} kJ mol⁻¹ at every condition.</li>
<li>Around a smooth trend in density and temperature the points scatter by ±{scatter:.1f} kJ mol⁻¹, more than the BAR error, because
Everolimus changes conformation slowly{(' (for example a more compact shape at ' + ', '.join(f'{r.T_K:.2f} K / {r.P_MPa * 10:.0f} bar' for r in rg_out.itertuples()) + ')') if len(rg_out) else ''}.</li>
</ul>
{img('fig02_convergence', 'ΔG<sub>solv</sub> against the simulation time used, 318.15 K and 120 bar (paper Fig. 5). Forward: first t ps of every window; reverse: last t ps.')}
{img('fig02b_convergence_all', 'Forward convergence for all 24 conditions.')}
{img('fig12_diagnostics', 'Mean ∂U/∂λ along the electrostatic (a) and Lennard-Jones (b) paths at 318.15 K, and the MBAR overlap matrix (c).')}
</section>

<section id="rho"><h2>CO₂ density</h2>
<p>Pure EPM2 CO₂ (512 molecules, NPT 1 ns) against the Span–Wagner equation of state, in the units of the paper's Table 4.</p>
{img('fig06_co2_density', 'CO₂ density: EOS (lines) and EPM2 simulation (points) (a), and the deviation (b).')}
<details><summary>Density table</summary>{table(t4, {"T (K)": "{:.2f}", "ρ EOS (kmol m⁻³)": "{:.2f}", "ρ EPM2 (kmol m⁻³)": "{:.2f}", "EPM2 − EOS (%)": "{:.1f}"})}</details>
</section>

<section id="struct"><h2>Molecular picture</h2>
<p>From the fully coupled window (λ = 0, {SET.get('win_prod0', 1000):.0f} ps per condition).</p>
<div class="two">{img('fig05_sdf', 'Spatial distribution function of CO₂ around Everolimus at 318.15 K and 120 bar (the condition of the paper’s Fig. 8). Surface: CO₂-carbon density 1.25 times the bulk value, within 0.8 nm of the molecule. Carbon cyan, oxygen red, nitrogen blue, hydrogen white.')}
<div><p>As the paper found for valsartan, CO₂ wraps Everolimus in a continuous shell rather than sitting at a few isolated
sites. The per-atom contacts below show where the shell is densest: the 2-hydroxyethyl tail, the methoxy groups and the
carbonyl oxygens.</p>
<p>Near the critical point CO₂ crowds around the solute: at {p_lo * 10:.0f} bar the CO₂ density in the shell (0.3–0.8 nm from
Everolimus) rises from {shd.loc[(t_lo, p_lo)]:.2f}× the bulk value at {t_lo:.2f} K to {shd.loc[(t_hi, p_lo)]:.2f}× at
{t_hi:.2f} K; at {p_hi * 10:.0f} bar it is {shd.xs(p_hi, level=1).min():.2f}–{shd.xs(p_hi, level=1).max():.2f}× at every
temperature.</p></div></div>
{img('fig05b_sdf_all_temperatures', 'The same at 120 bar for all four temperatures. Each surface encloses the same densest fraction of the solvation shell as the 1.25× level at 318.15 K; the titles give the mean shell density and the surface level, both relative to bulk CO₂.')}
<details><summary>Shell density relative to bulk CO₂, all conditions</summary>{table(shd_tab, {c: "{:.2f}" for c in shd_tab.columns if c != "T (K)"} | {"T (K)": "{:.2f}"})}</details>
{img('fig10_contact_map', 'Mean number of CO₂ carbons within 0.45 nm of each Everolimus atom, 318.15 K and 120 bar (darker = more solvated).')}
<div class="two"><div>{table(tgrp, {"CO₂ within 0.45 nm (mean)": "{:.2f}"})}</div>
<div>{table(tatoms, {"CO₂ within 0.45 nm": "{:.2f}"})}</div></div>
{img('fig09_rdf', rdf_cap)}
{img('fig07_interaction_energy', 'Average Everolimus–CO₂ interaction energy against CO₂ density.')}
{img('fig08_solvation_shell', 'CO₂ molecules in the first solvation shell, radius of gyration and solvent-accessible surface of Everolimus.')}
<details><summary>Structure table (all conditions)</summary>{table(tst, {c: "{:.2f}" for c in tst.columns if c != "P (bar)"})}</details>
</section>

<section id="sol"><h2>Solubility: simulation against experiment</h2>
{sol_html}
</section>

<section id="files"><h2>Files</h2>
<ul>
<li><code>results/MD_results.xlsx</code>: all numbers (README, Free_energy, CO2_density, Convergence, dUdlambda_TI, BAR_per_interval,
Structure, RDF, CO2_contacts_per_atom, Solubility_vs_experiment, Solubility_fit, Sublimation_pressure, Isotherm_shape{', and the force field: Table_S1_bonds, Table_S2_angles, Table_S3_dihedrals, Table_S4_charges, Torsion_scans, Charge_fit, GAFF2_vs_OPLS' if OPLS else ''}).</li>
<li><code>results/figures/</code>: the figures above (PNG, 300 dpi).</li>
<li><code>runs/</code>: raw output per condition (<code>eq</code>, <code>co2</code>, <code>lam00</code>–<code>lam18</code>).</li>
<li><code>scripts/</code>: 01 structure, 02 parameters, 03 run, 04 analysis, 05 figures, 06 solubility (for the experimental comparison),
07 this report{'; 09–14 the OPLS-AA parameters (fragments and ORCA inputs, Seminario, torsion fit, topology, charge test, tables); <code>param_opls/</code>: QM output and fits' if OPLS else ''}; <code>hpc/</code>: BRIN job scripts.</li>
</ul>
</section>
</main>
<footer class="wrap foot">Generated by MD_everolimus/scripts/07_report.py · {'OPLS-AA (B3LYP/6-311G bonded terms, CHELPG charges)' if OPLS else 'GAFF2/AM1-BCC'} Everolimus, EPM2 CO₂ · GROMACS 2024 + OpenMM 8.6</footer>
"""
    tpl = (C.ROOT.parent / "ml" / "make_report.py").read_text()
    style = tpl[tpl.index("<style>"): tpl.index("</style>") + len("</style>")]
    head = ("<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
            "<title>Everolimus scCO₂ MD Report</title>\n<meta name=\"claude:viewport-fit-sides\" content=\"cover\">\n"
            "<link rel=\"stylesheet\" href=\"https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&"
            "family=IBM+Plex+Mono:wght@400;500&family=Space+Grotesk:wght@500;600&display=swap\">\n")
    OUT.write_text(head + style + body, encoding="utf-8")
    print(f"report: {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    print("\n".join(f"- {f}" for f in findings))
    print(tgrp.to_string())
    print("compact outliers:", rg_out[["T_K", "P_MPa", "Rg_nm"]].values.tolist())


if __name__ == "__main__":
    main()

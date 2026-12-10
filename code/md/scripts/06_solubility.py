#!/usr/bin/env python
"""Simulated vs experimental solubility of Everolimus in scCO2 (paper Eq. 5, Fig. 4, Table 4).

Eq. (5):  y2 = Psat(T) exp(v_s (P - Psat)/RT) / (rho kB T exp(dG_solv / RT))
dG_solv(T, P) from the MD (BAR); rho = CO2 number density (Span-Wagner EOS; the paper used an EOS too);
v_s = MW / 1.18 g cm-3 (ACD/Labs predicted solid density, +- 0.1; no measured value). Psat of Everolimus is not published, so it is fitted:
  model A (main): ln Psat = A - B/T (Clausius-Clapeyron), 2 parameters for all 24 points (B R = sublimation enthalpy);
                  the change with pressure along each isotherm is then predicted entirely by the MD;
  model B:        one Psat per temperature (4 parameters): tests only the shape along each isotherm;
  model C:        model A fitted without the isotherm being predicted (leave-one-temperature-out).
Theoretical Psat, NOT fitted (Bu Ratna, 1 Dec 2026; inputs from 06a_psat_estimates.py -> results/Psat_estimates.json):
  model S:        from the structure: GC+ normal boiling point, dHvap and dHfus, measured Tm = 381 K,
                  ln(Psat/1 atm) = -(dHvap/R)(1/T - 1/Tb) - (dHfus/R)(1/T - 1/Tm);
  model P:        as the paper: database vapour pressure at 25 °C (OPERA 2.6, EPA CompTox; ACD/Labs, the paper's
                  source, gives 0.0 mmHg for Everolimus) + Clausius-Clapeyron with dHsub = dHvap + dHfus (GC+).
Psat-free diagnostic: along an isotherm, Eq. (5) fixes how much dG_solv must change between pressures to give the
measured solubility change,
  dG(P) - dG(P0) = -RT ln[y(P)/y(P0)] + v_s (P - P0) - RT ln[rho(P)/rho(P0)],
which is compared with the MD's dG(P) - dG(P0) (fig15).

Experimental data: predict sheet (Everolimus; solubility values identical in Bu Ratna's corrected file of 30 Nov 2026).
Writes sheets Solubility_vs_experiment, Solubility_fit, Sublimation_pressure, Isotherm_shape to results/MD_results.xlsx
and figures fig13 (paper Fig. 4), fig14 (parity), fig15 (dG change implied by the data vs MD).
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

F = importlib.import_module("05_figures")
R = 8.314462618  # J/mol/K
EXP = C.ROOT.parents[1] / "S1_solubility_data" / "results_10mey_dataset_revised.xlsx"
RHO_SOLID = 1.18  # g/cm3, ACD/Labs prediction (+- 0.1); the density target of the charge test in 13_charge_fit.py
VS = C.MW_SOLUTE / RHO_SOLID * 1e-6  # m3/mol
PSAT_EST = C.RESULTS / "Psat_estimates.json"  # written by 06a_psat_estimates.py
ATM = 101325.0


def psat_cycle(T, Tb, dHvap, dHfus, Tm):
    """Solid -> subcooled liquid -> vapour, integrated from the normal boiling point (Pa); enthalpies in kJ/mol."""
    return ATM * np.exp(-dHvap * 1e3 / R * (1 / T - 1 / Tb) - dHfus * 1e3 / R * (1 / T - 1 / Tm))


def psat_mackay(T, Tb, Tm):
    """Mackay et al. (1982): liquid vapour pressure from Tb, solid by -6.8 (Tm/T - 1) (Pa)."""
    lnpl = -(4.4 + np.log(Tb)) * (1.803 * (Tb / T - 1) - 0.803 * np.log(Tb / T))
    return ATM * np.exp(lnpl - 6.8 * (Tm / T - 1))


def psat_anchor(T, p298, dHsub):
    """Value at 25 °C carried to T with Clausius-Clapeyron, as in the paper (Pa)."""
    return p298 * np.exp(-dHsub * 1e3 / R * (1 / T - 1 / 298.15))


def psat_variants(e):
    """All Psat(T) estimates that are NOT fitted to the solubility data: name -> (function of T, description)."""
    g, tm = e["gc_plus"], e["Tm_exp_K"]
    pm = e["paper_method"]
    tb_db = {k: v + 273.15 for k, v in e["comptox"]["Everolimus"]["Tb_C"].items()}
    v = {"S": (lambda T: psat_cycle(T, g["Tb_K"], g["dHvap298_kJmol"], g["dHfus_kJmol"], tm),
               f"S (main): structure, GC+ Tb {g['Tb_K']:.0f} K, dHvap {g['dHvap298_kJmol']:.0f} and dHfus "
               f"{g['dHfus_kJmol']:.0f} kJ/mol, Tm {tm:.0f} K"),
         "S-Mackay": (lambda T: psat_mackay(T, g["Tb_K"], tm), f"structure, Mackay 1982 equation, GC+ Tb {g['Tb_K']:.0f} K"),
         "P": (lambda T: psat_anchor(T, pm["VP_25C_Pa"], pm["dHsub_kJmol"]),
               f"P (main): as the paper, OPERA 2.6 value at 25 °C ({pm['VP_25C_Pa'] / 133.322368:.2e} mmHg) + "
               f"Clausius-Clapeyron, dHsub {pm['dHsub_kJmol']:.0f} kJ/mol (GC+)"),
         "P-137": (lambda T: psat_anchor(T, pm["VP_25C_Pa"], e["paper_check_valsartan"]["dHsub_kJmol"]),
                   f"as P, but dHsub {e['paper_check_valsartan']['dHsub_kJmol']:.0f} kJ/mol (the value the paper's "
                   "valsartan table implies)")}
    for src, tb in tb_db.items():
        if tb > tm + 50:
            v[f"S-Mackay-{src.split()[0]}"] = (lambda T, tb=tb: psat_mackay(T, tb, tm),
                                               f"structure, Mackay 1982 equation, Tb {tb:.0f} K ({src}, EPA CompTox)")
            v[f"S-cycle-{src.split()[0]}"] = (
                lambda T, tb=tb: psat_cycle(T, tb, g["dHvap298_kJmol"], g["dHfus_kJmol"], tm),
                f"structure, cycle as S but Tb {tb:.0f} K ({src}, EPA CompTox)")
    return v


def load():
    fe = pd.read_excel(C.RESULTS / "MD_results.xlsx", sheet_name="Free_energy")
    ex = pd.read_excel(EXP, sheet_name="predict")
    ycol = [c for c in ex.columns if "olubility" in str(c)][0]
    ex = ex.rename(columns={"T (K)": "T_exp", "P (bar)": "P_bar", ycol: "y_exp"})
    fe["T_round"] = fe.T_K.round(0)
    fe["P_bar"] = (fe.P_MPa * 10).round(0)
    ex["T_round"] = ex.T_exp.round(0)
    d = fe.merge(ex[["T_round", "P_bar", "y_exp"]], on=["T_round", "P_bar"], how="inner")
    return d.sort_values(["T_K", "P_MPa"]).reset_index(drop=True)


def ln_y_over_psat(d, dG):
    """ln(y2/Psat) from Eq. (5) (Psat << P)."""
    rho_mol = d.rho_EOS_kmol_m3 * 1e3
    T, P = d.T_K, d.P_MPa * 1e6
    return VS * P / (R * T) - np.log(rho_mol * R * T) - dG * 1e3 / (R * T)


def fit_cc(T, L):
    X = np.c_[np.ones_like(T), -1.0 / T]
    (A, B), *_ = np.linalg.lstsq(X, L, rcond=None)
    return A, B


def metrics(y, ys):
    ard = np.abs(ys - y) / y
    return dict(AARD_pct=100 * ard.mean(), MedARD_pct=100 * np.median(ard), MaxARD_pct=100 * ard.max(),
                within_x2_pct=100 * np.mean((ys / y < 2) & (y / ys < 2)),
                RMSE_log10=float(np.sqrt(np.mean((np.log10(ys) - np.log10(y)) ** 2))),
                mean_log10_sim_over_exp=float(np.mean(np.log10(ys) - np.log10(y))))


def table4(d, col="y_sim_A", ard="ARD_A_pct", psat=None):
    """The paper's Table 4 layout: P, CO2 density, 10^5 y2 measured, 10^5 y2 simulated (Eq. 5)."""
    t = pd.DataFrame({"T (K)": d.T_K, "P (MPa)": d.P_MPa, "rho SC-CO2 (kmol m-3)": d.rho_EOS_kmol_m3.round(2),
                      "1e5 y2 exp (Bu Ratna)": d.y_exp * 1e5, "1e5 y2 sim (this MD, Eq. 5)": d[col] * 1e5,
                      "dG_solv BAR (kJ/mol)": d.BAR_dG_solv, "ARD (%)": d[ard]})
    if psat is not None:
        t.insert(5, "y2 sim (mole fraction)", d[col])
        t.insert(6, "Psat used (Pa)", d[psat])
        t["y2 sim / y2 exp"] = d[col] / d.y_exp
    return t


def _f5(v):
    """10^5 y in the paper's style; very small or very large values as m x 10^n."""
    if 0.01 <= v < 1e4:
        return f"{v:.2f}"
    m, e = f"{v:.1e}".split("e")
    return f"{m}" + r"$\times10^{" + str(int(e)) + "}$"


def _pct(v):
    return f"{v:.0f} %" if v < 1e5 else _f5(v) + " %"


def fig_table4(d, foot, col="y_sim_A", name="table04_solubility_like_paper", title="Table 4 (Everolimus, this work)"):
    """Table 4 of the paper, same layout, as a picture (for sharing)."""
    rows = []
    for Tk, g in d.groupby("T_K"):
        rows.append(("T", f"Temperature = {Tk:.2f} K"))
        for _, r in g.iterrows():
            rows.append(("r", (f"{r.P_MPa:.1f}", f"{r.rho_EOS_kmol_m3:.2f}", f"{r.y_exp * 1e5:.2f}", _f5(r[col] * 1e5))))
    h = 0.24 * (len(rows) + 6)
    fig = plt.figure(figsize=(6.4, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    xs = [0.10, 0.33, 0.58, 0.84]
    y = 1 - 0.30 / h
    ax.text(0.04, y, title, fontsize=9, fontweight="bold", va="top")
    y -= 0.20 / h
    ax.text(0.04, y, "Comparison between experimental and simulated solubility of Everolimus ($y_2$) in SC-CO$_2$\n"
            "at different temperatures and pressures (same layout as Behjati Rad et al. 2019, Table 4).", fontsize=8,
            va="top", color=F.INK2)
    y -= 0.52 / h
    ax.plot([0.04, 0.96], [y, y], color=F.INK, lw=0.9)
    heads = ["$P$ [MPa]", "$\\rho^{\\mathrm{SC-CO_2}}$ [kmol m$^{-3}$]", "$10^5\\,y_2^{\\mathrm{exp}}$ (Bu Ratna)",
             "$10^5\\,y_2^{\\mathrm{sim}}$ (this MD)"]
    y -= 0.05 / h
    for x, t in zip(xs, heads):
        ax.text(x, y, t, ha="center", va="top", fontsize=8.5)
    y -= 0.27 / h
    ax.plot([0.04, 0.96], [y, y], color=F.INK, lw=0.6)
    for kind, val in rows:
        y -= 0.24 / h
        if kind == "T":
            ax.text(0.04, y + 0.02 / h, val, fontsize=8.5, va="center", fontstyle="italic")
        else:
            for x, t in zip(xs, val):
                ax.text(x, y + 0.02 / h, t, ha="center", va="center", fontsize=8.5)
    y -= 0.16 / h
    ax.plot([0.04, 0.96], [y, y], color=F.INK, lw=0.9)
    y -= 0.08 / h
    ax.text(0.04, y, foot, fontsize=7.2, va="top", color=F.INK2)
    F.savefig(fig, name)


def main():
    d = load()
    T = d.T_K.values
    lyp = ln_y_over_psat(d, d.BAR_dG_solv)
    L = np.log(d.y_exp) - lyp
    d["lnPsat_implied"] = L
    A, B = fit_cc(T, L.values)
    d["Psat_A_Pa"] = np.exp(A - B / T)
    d["y_sim_A"] = np.exp(lyp + A - B / T)
    lnps_T = d.groupby("T_K").lnPsat_implied.transform("mean")
    d["Psat_B_Pa"] = np.exp(lnps_T)
    d["y_sim_B"] = np.exp(lyp + lnps_T)
    yc = np.zeros(len(d))
    for Tk in d.T_K.unique():
        m = d.T_K.values == Tk
        a, b = fit_cc(T[~m], L.values[~m])
        yc[m] = np.exp(lyp[m] + a - b / T[m])
    d["y_sim_C_LOTO"] = yc
    lyp_m = ln_y_over_psat(d, d.MBAR_dG_solv)
    Am, Bm = fit_cc(T, (np.log(d.y_exp) - lyp_m).values)
    d["y_sim_A_MBAR"] = np.exp(lyp_m + Am - Bm / T)
    # smooth dG over (rho, T) to remove MD point scatter
    X = np.c_[np.ones(len(d)), d.rho_EOS_kmol_m3, d.rho_EOS_kmol_m3 ** 2, d.T_K - 323.15]
    coef, *_ = np.linalg.lstsq(X, d.BAR_dG_solv, rcond=None)
    d["dG_smooth_kJmol"] = X @ coef
    lyp_s = ln_y_over_psat(d, d.dG_smooth_kJmol)
    As, Bs = fit_cc(T, (np.log(d.y_exp) - lyp_s).values)
    d["y_sim_A_smooth"] = np.exp(lyp_s + As - Bs / T)
    # sensitivity: MD dG shifted from the EPM2 density to the real (EOS) CO2 density at the same T, P,
    # using the slope of the smooth dG(rho, T) fit (EPM2 is 2-10 % less dense than real CO2)
    dn = pd.read_excel(C.RESULTS / "MD_results.xlsx", sheet_name="CO2_density")[["T_K", "P_MPa", "rho_EPM2_kmol_m3"]]
    d = d.merge(dn, on=["T_K", "P_MPa"], how="left")
    slope = coef[1] + 2 * coef[2] * d.rho_EPM2_kmol_m3
    d["dG_at_real_density"] = d.BAR_dG_solv + slope * (d.rho_EOS_kmol_m3 - d.rho_EPM2_kmol_m3)
    lyp_r = ln_y_over_psat(d, d.dG_at_real_density)
    Ar, Br = fit_cc(T, (np.log(d.y_exp) - lyp_r).values)
    d["y_sim_A_realrho"] = np.exp(lyp_r + Ar - Br / T)
    # theoretical (not fitted) sublimation pressures
    est = json.loads(PSAT_EST.read_text()) if PSAT_EST.exists() else None
    variants = psat_variants(est) if est else {}
    theo = [k for k in ("S", "P") if k in variants]
    for k in theo:
        d[f"Psat_{k}_Pa"] = variants[k][0](T)
        d[f"y_sim_{k}"] = np.exp(lyp) * d[f"Psat_{k}_Pa"]
    for c in ("y_sim_A", "y_sim_B", "y_sim_C_LOTO", *[f"y_sim_{k}" for k in theo]):
        d[f"ARD_{c[6:]}_pct"] = 100 * (d[c] - d.y_exp).abs() / d.y_exp

    fit = pd.DataFrame([
        dict(model="A: Psat(T) by Clausius-Clapeyron (main)", fitted_parameters=2, **metrics(d.y_exp, d.y_sim_A)),
        dict(model="B: one Psat per temperature", fitted_parameters=4, **metrics(d.y_exp, d.y_sim_B)),
        dict(model="C: as A, isotherm left out of the fit", fitted_parameters=2, **metrics(d.y_exp, d.y_sim_C_LOTO)),
        dict(model="A with MBAR free energies", fitted_parameters=2, **metrics(d.y_exp, d.y_sim_A_MBAR)),
        dict(model="A with dG smoothed over density and T", fitted_parameters=2, **metrics(d.y_exp, d.y_sim_A_smooth)),
        dict(model="A with dG shifted to the real CO2 density", fitted_parameters=2,
             **metrics(d.y_exp, d.y_sim_A_realrho)),
        *[dict(model=f"{variants[k][1]} - not fitted", fitted_parameters=0, **metrics(d.y_exp, d[f"y_sim_{k}"]))
          for k in theo],
    ])
    sub = pd.DataFrame(dict(T_K=sorted(d.T_K.unique())))
    sub["Psat_A_Pa"] = np.exp(A - B / sub.T_K)
    sub["Psat_B_Pa"] = [float(np.exp(d[d.T_K == t].lnPsat_implied.mean())) for t in sub.T_K]
    sub["dH_sub_kJmol_A"] = B * R / 1000
    for k in theo:
        sub[f"Psat_{k}_Pa"] = variants[k][0](sub.T_K.values)

    # all Psat estimates side by side: fitted (A) and every theoretical variant
    meth = [dict(key="A", method="A: fitted to Bu Ratna's 24 points (Clausius-Clapeyron, 2 parameters)", fitted=True,
                 Psat_298K_Pa=float(np.exp(A - B / 298.15)), Psat_308K_Pa=float(np.exp(A - B / 308.15)),
                 Psat_338K_Pa=float(np.exp(A - B / 338.15)), dHsub_kJmol=B * R / 1000,
                 median_ysim_over_yexp=float(np.median(d.y_sim_A / d.y_exp)), **metrics(d.y_exp, d.y_sim_A))]
    for k, (f, desc) in variants.items():
        ys = np.exp(lyp) * f(T)
        p308, p338 = float(f(308.15)), float(f(338.15))
        meth.append(dict(key=k, method=desc, fitted=False, Psat_298K_Pa=float(f(298.15)), Psat_308K_Pa=p308,
                         Psat_338K_Pa=p338, dHsub_kJmol=R * np.log(p338 / p308) / (1 / 308.15 - 1 / 338.15) / 1000,
                         median_ysim_over_yexp=float(np.median(ys / d.y_exp)), **metrics(d.y_exp, ys)))
    meth = pd.DataFrame(meth)
    if est:
        pc = est["paper_check_valsartan"]
        chk = pd.DataFrame(pc["rows"]).rename(columns={
            "T_K": "T (K)", "P_MPa": "P (MPa)", "rho_kmol_m3": "rho (kmol/m3, paper)", "y_exp_1e6": "1e6 y exp (paper)",
            "y_sim_paper_1e6": "1e6 y sim (paper Table 4)", "y_rebuilt_1e6": "1e6 y sim rebuilt here",
            "dG_kJmol": "dG_solv (paper Table 5, kJ/mol)"})
        chk["v_s used (cm3/mol)"] = pc["vs_cm3mol"]
        chk["Psat 25 C (Pa) = 1.06e-19 mmHg (ACD/Labs)"] = pc["Psat_298_Pa"]
        chk["dHsub implied (kJ/mol)"] = pc["dHsub_kJmol"]

    # Psat-free isotherm diagnostic: dG change needed by the data vs the MD, relative to the lowest pressure
    rows = []
    for Tk, g in d.groupby("T_K"):
        g = g.sort_values("P_MPa")
        g0 = g.iloc[0]
        RT = R * Tk / 1000
        need = (-RT * np.log(g.y_exp / g0.y_exp) + VS * (g.P_MPa - g0.P_MPa) * 1e6 / 1000
                - RT * np.log(g.rho_EOS_kmol_m3 / g0.rho_EOS_kmol_m3))
        need_nopoy = need - VS * (g.P_MPa - g0.P_MPa) * 1e6 / 1000
        md = g.BAR_dG_solv - g0.BAR_dG_solv
        md_s = g.dG_smooth_kJmol - g0.dG_smooth_kJmol
        md_r = g.dG_at_real_density - g0.dG_at_real_density
        for (_, r), n, n0, m_, ms, mr in zip(g.iterrows(), need, need_nopoy, md, md_s, md_r):
            rows.append(dict(T_K=Tk, P_bar=r.P_bar, dG_change_needed_kJmol=n, dG_change_needed_without_Poynting=n0,
                             dG_change_MD_kJmol=m_, dG_change_MD_smooth=ms, dG_change_MD_real_density=mr,
                             poynting_term_kJmol=VS * (r.P_MPa - g0.P_MPa) * 1e6 / 1000,
                             err_MD=float(np.hypot(r.BAR_err_solv, g0.BAR_err_solv))))
    iso = pd.DataFrame(rows)
    slopes = []
    for Tk, g in d.groupby("T_K"):
        lr = np.log(g.rho_EOS_kmol_m3)
        slopes.append(dict(T_K=Tk, slope_exp=np.polyfit(lr, np.log(g.y_exp), 1)[0],
                           slope_MD=np.polyfit(lr, np.log(g.y_sim_B), 1)[0],
                           y_ratio_exp=g.y_exp.iloc[-1] / g.y_exp.iloc[0],
                           y_ratio_MD=g.y_sim_B.iloc[-1] / g.y_sim_B.iloc[0]))
    slopes = pd.DataFrame(slopes)
    print(fit.round(2).to_string())
    print(sub.to_string())
    print(slopes.round(2).to_string())
    print(iso[iso.P_bar == 270].round(1).to_string())

    with pd.ExcelWriter(C.RESULTS / "MD_results.xlsx", mode="a", if_sheet_exists="replace") as xw:
        d[["T_K", "P_MPa", "P_bar", "rho_EOS_kmol_m3", "BAR_dG_solv", "BAR_err_solv", "y_exp", "y_sim_A", "y_sim_B",
           "y_sim_C_LOTO", "y_sim_A_MBAR", "y_sim_A_smooth", "ARD_A_pct", "ARD_B_pct", "ARD_C_LOTO_pct", "Psat_A_Pa",
           "Psat_B_Pa", "lnPsat_implied", "dG_smooth_kJmol", "dG_at_real_density", "y_sim_A_realrho",
           *[c for k in theo for c in (f"Psat_{k}_Pa", f"y_sim_{k}", f"ARD_{k}_pct")]]].to_excel(
            xw, sheet_name="Solubility_vs_experiment", index=False)
        fit.to_excel(xw, sheet_name="Solubility_fit", index=False)
        sub.to_excel(xw, sheet_name="Sublimation_pressure", index=False)
        iso.merge(slopes, on="T_K").to_excel(xw, sheet_name="Isotherm_shape", index=False)
        table4(d).to_excel(xw, sheet_name="Table4_paper_format", index=False)
        if "S" in theo:
            table4(d, "y_sim_S", "ARD_S_pct", "Psat_S_Pa").to_excel(xw, sheet_name="Table4_Psat_structure", index=False)
        if "P" in theo:
            table4(d, "y_sim_P", "ARD_P_pct", "Psat_P_Pa").to_excel(xw, sheet_name="Table4_Psat_paper_method",
                                                                    index=False)
        meth.to_excel(xw, sheet_name="Psat_methods", index=False)
        if est:
            chk.to_excel(xw, sheet_name="Paper_check_valsartan", index=False)
    fig_table4(d, "Simulated: Eq. (5) with $\\Delta G_\\mathrm{solv}$ (BAR) from the MD and $\\rho$ from the Span-Wagner EOS; the "
               "sublimation pressure of\nEverolimus is not published, so $P^\\mathrm{sat}(T)$ was fitted to the measured points "
               f"(Clausius-Clapeyron, 2 parameters). AARD = {_pct(fit.iloc[0].AARD_pct)}.")
    if "S" in theo:
        g, m = est["gc_plus"], meth.set_index("key").loc["S"]
        fig_table4(d, "Simulated: Eq. (5) with $\\Delta G_\\mathrm{solv}$ (BAR) from the MD, NOT fitted: $P^\\mathrm{sat}$ from the "
                   "structure, ln($P^\\mathrm{sat}$/1 atm) = $-(\\Delta H_\\mathrm{vap}/R)(1/T-1/T_b)-(\\Delta H_\\mathrm{fus}/R)(1/T-1/T_m)$,\n"
                   f"$T_b$ = {g['Tb_K']:.0f} K, $\\Delta H_\\mathrm{{vap}}$ = {g['dHvap298_kJmol']:.0f} kJ/mol, $\\Delta H_\\mathrm{{fus}}$ = "
                   f"{g['dHfus_kJmol']:.0f} kJ/mol (group contribution GC+, Hukkerikar et al. 2012), $T_m$ = {est['Tm_exp_K']:.0f} K "
                   f"(measured).\n$P^\\mathrm{{sat}}$(308.15 K) = {_f5(m.Psat_308K_Pa)} Pa. AARD = {_pct(m.AARD_pct)}; "
                   f"simulated/measured, median {_f5(m.median_ysim_over_yexp)}.",
                   col="y_sim_S", name="table04b_Psat_from_structure",
                   title="Table 4 (Everolimus, this work): $P^\\mathrm{sat}$ from the structure, not fitted")
    if "P" in theo:
        pm, m = est["paper_method"], meth.set_index("key").loc["P"]
        fig_table4(d, "Simulated: Eq. (5) with $\\Delta G_\\mathrm{solv}$ (BAR) from the MD, NOT fitted: $P^\\mathrm{sat}$ as in the "
                   "paper, a database prediction at 25 °C carried to T with Clausius-Clapeyron.\n"
                   f"25 °C value {pm['VP_25C_Pa'] / 133.322368:.1e} mmHg (OPERA 2.6, EPA CompTox; ACD/Labs, the paper's source, "
                   f"gives 0.0 mmHg for Everolimus); $\\Delta H_\\mathrm{{sub}}$ = {pm['dHsub_kJmol']:.0f} kJ/mol (GC+).\n"
                   f"$P^\\mathrm{{sat}}$(308.15 K) = {_f5(m.Psat_308K_Pa)} Pa. AARD = {_pct(m.AARD_pct)}; "
                   f"simulated/measured, median {_f5(m.median_ysim_over_yexp)}.",
                   col="y_sim_P", name="table04c_Psat_as_in_paper",
                   title="Table 4 (Everolimus, this work): $P^\\mathrm{sat}$ as in the paper, not fitted")

    # ---- fig16: every sublimation-pressure estimate against what each measured point needs
    if variants:
        tt = np.linspace(298.15, 340.0, 60)
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        ax.scatter(d.T_K, np.exp(d.lnPsat_implied), s=16, color=F.AXIS, zorder=2,
                   label="needed by each measured point (Eq. 5 with the MD ΔG)")
        others = [k for k in variants if k not in ("S", "P", "S-Mackay")]
        for i, k in enumerate(others):
            ax.plot(tt, variants[k][0](tt), color=F.AXIS, lw=0.9, ls="--",
                    label="other boiling-point / ΔH choices" if i == 0 else None)
        ax.plot(tt, np.exp(A - B / tt), color=F.BLUE, lw=2.2, label="A: fitted to the measured points")
        ax.plot(tt, variants["S"][0](tt), color=F.ORANGE, lw=2.0, label="S: from the structure (GC+ cycle)")
        ax.plot(tt, variants["S-Mackay"][0](tt), color=F.YELLOW, lw=2.0, label="S, Mackay 1982 equation")
        ax.plot(tt, variants["P"][0](tt), color=F.AQUA, lw=2.0, label="P: as in the paper (database value + C–C)")
        ax.set_yscale("log")
        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel("Sublimation pressure of Everolimus, P$^{sat}$ (Pa)")
        ax.set_title("Theoretical P$^{sat}$ estimates span many orders of magnitude", loc="left")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5)
        F.savefig(fig, "fig16_Psat_methods")

    # ---- fig13: paper Fig. 4, one panel per temperature (four overlapping colours fail the palette check);
    #      colour = what the mark is: experiment orange points, simulation blue lines
    EXPC, MDC = F.ORANGE, F.BLUE
    temps = sorted(d.T_K.unique())
    fa, fb = fit.iloc[0], fit.iloc[1]
    fig, axes = plt.subplots(1, len(temps), figsize=(3.0 * len(temps), 3.4), sharey=True)
    for ax, Tk in zip(np.atleast_1d(axes), temps):
        g = d[d.T_K == Tk]
        ax.plot(g.P_bar, g.y_sim_B, color=MDC, lw=1.3, ls="--", alpha=0.75,
                label="MD, one P$^{sat}$ per isotherm")
        ax.plot(g.P_bar, g.y_sim_A, color=MDC, lw=2.0, marker="o", ms=3.5, mfc="white", mec=MDC, mew=1.2,
                label="MD, P$^{sat}$ by Clausius–Clapeyron")
        ax.plot(g.P_bar, g.y_exp, ls="none", marker="o", ms=7, mfc=EXPC, mec="white", mew=1.0, label="Experiment",
                zorder=5)
        ax.set_yscale("log")
        ax.set_title(f"{Tk:.2f} K")
        ax.set_xlabel("Pressure (bar)")
        ax.set_xticks([120, 150, 180, 210, 240, 270])
        ax.tick_params(axis="x", labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel("Solubility, y$_2$ (mole fraction)")
    np.atleast_1d(axes)[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle(f"Everolimus solubility in scCO$_2$: experiment vs MD (Eq. 5). AARD {fa.AARD_pct:.0f} % "
                 f"(Clausius–Clapeyron), {fb.AARD_pct:.0f} % (one P$^{{sat}}$ per isotherm)", x=0.01, ha="left",
                 fontsize=10)
    fig.tight_layout()
    F.savefig(fig, "fig13_solubility_vs_experiment")

    # ---- fig14: parity; temperature by colour (cool -> warm) and marker shape.
    #      blue / aqua / yellow / red passes the all-pairs palette check (CVD 6.9 -> shapes kept as second cue)
    shapes = dict(zip(temps, ["o", "s", "^", "D"]))
    tcols = dict(zip(temps, [F.BLUE, F.AQUA, F.YELLOW, F.RED]))
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    lo, hi = min(d.y_exp.min(), d.y_sim_A.min()) / 1.6, max(d.y_exp.max(), d.y_sim_A.max()) * 1.6
    ax.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2], color="#e1e0d9", alpha=0.6, lw=0, label="within ×2")
    ax.plot([lo, hi], [lo, hi], color=F.AXIS, lw=1)
    for Tk, g in d.groupby("T_K"):
        ax.plot(g.y_exp, g.y_sim_A, ls="none", marker=shapes[Tk], ms=7, mfc=tcols[Tk], mec="#3d3c39", mew=0.6,
                label=f"{Tk:.2f} K")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Experimental y$_2$")
    ax.set_ylabel("Simulated y$_2$ (Eq. 5, P$^{sat}$ by Clausius–Clapeyron)")
    ax.set_title("Parity, Everolimus in scCO$_2$")
    ax.legend(loc="upper left", fontsize=7.5)
    F.savefig(fig, "fig14_solubility_parity")

    # ---- fig15: change of dG_solv from 120 bar, needed by the data vs MD
    fig, axes = plt.subplots(1, len(temps), figsize=(3.0 * len(temps), 3.2), sharey=True)
    for ax, Tk in zip(axes, temps):
        g = iso[iso.T_K == Tk]
        c = F.BLUE
        ax.axhline(0, color=F.AXIS, lw=0.8)
        ax.errorbar(g.P_bar, g.dG_change_MD_kJmol, yerr=g.err_MD, color=c, marker="o", ms=5, mec="white", mew=0.8,
                    lw=1.8, capsize=2, label="MD")
        ax.plot(g.P_bar, g.dG_change_needed_kJmol, color=F.ORANGE, marker="s", ms=5, mec="white", mew=0.8, lw=1.6,
                label="needed by the data")
        ax.plot(g.P_bar, g.dG_change_needed_without_Poynting, color=F.ORANGE, lw=1.2, ls="--",
                label="needed, without Poynting term")
        ax.set_title(f"{Tk:.2f} K")
        ax.set_xlabel("Pressure (bar)")
    axes[0].set_ylabel("ΔG$_{solv}$(P) − ΔG$_{solv}$(120 bar) (kJ mol$^{-1}$)")
    axes[0].legend(loc="lower left", fontsize=7.5)
    fig.suptitle("How much ΔG$_{solv}$ must change with pressure to reproduce the measured solubility (Eq. 5), and what the MD gives",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    F.savefig(fig, "fig15_dG_change_needed_vs_MD")


if __name__ == "__main__":
    main()

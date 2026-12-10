#!/usr/bin/env python
"""
Figures with the same information as Sodeifian, Sheikhshoaei, Bagheri, Noubigh, Rashidi-Nooshabadi, Alwi & Derakhsheshpour,
"Determination of Oxaliplatin solubility in SC-CO2 ...", J. CO2 Util. 109 (2026) 103491
(doi:10.1016/j.jcou.2026.103491), applied to this project's results.

  Fig2_like  experimental solubility vs P (a) and vs CO2 density (b) per temperature
  Fig3_like  predicted vs experimental parity plots (train / test), coloured by error, +/-10 % and +/-20 % lines
  Fig4_like  residual error vs experimental solubility + train/test violins
  Fig5_like  (a) AARD % bar chart, (b) residual box + strip plot per model  (external compound)
  Fig6_like  measured vs model isotherms per temperature, against pressure (a) and density (b)
  Fig7_like  SHAP: mean |SHAP| bars + beeswarm (green = low, pink = high)
  + the six semi-empirical density-based correlations of the paper's Table 2 (Chrastil, MST, Bartle,
    Keshmiri, Sodeifian I and II), fitted to every compound; table in semi_empirical_correlations.xlsx

Run after run_ml.py:   python paper_figures.py [results-folder]
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from sklearn.model_selection import train_test_split

import run_ml as R

RES = R.HERE / (sys.argv[1] if len(sys.argv) > 1 else "results")
OUTF = RES / "figures_paper"
MCO2 = 44.01

# Same information as the paper's figures, drawn in the project's own style (rcParams set by run_ml on import)
TSTYLE = {t: dict(marker="o", mfc=c, mec="white", color=c) for t, c in zip((308, 318, 328, 338, 348), R.T_RAMP)}
FLAB = {"T": "T (K)", "P": "P (bar)", "rho": r"$\rho$ (kg/m$^3$)", "MW": "MW (g/mol)", "Tm": r"T$_m$ (K)",
        "dD": r"$\delta_D$ (MPa$^{0.5}$)", "dP": r"$\delta_P$ (MPa$^{0.5}$)", "dH": r"$\delta_H$ (MPa$^{0.5}$)"}
ERRMAP = LinearSegmentedColormap.from_list("err", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SHAPMAP = R.SHAPCMAP
LINECOL = [R.BLUE, R.ORANGE, R.AQUA, R.YELLOW]


def tkey(T):
    return int(round(float(T) / 10.0) * 10 - 2)


def sexp(ymax):
    return int(np.floor(-np.log10(ymax))) + 2  # scale so the largest value is between 10 and 100


def save(fig, name):
    OUTF.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTF / f"{name}.png")
    plt.close(fig)
    print("   ", name)


def box(ax):
    return None  # keep the project's open-axes style


# ------------------------------------------------------------------------------------------------ correlations
def semi_empirical(g, MW):
    """Fit the six density-based correlations of the paper's Table 2 (linear least squares on the linearised form)."""
    T, P, rho, y = (g[c].values.astype(float) for c in ("T", "P", "rho", "y"))
    S = y * rho * MW / (MCO2 * (1 - y))  # g/L
    lr, one = np.log(rho), np.ones(len(T))
    spec = {
        "Chrastil": (np.c_[one, lr, 1 / T], np.log(S), "S"),
        "MST": (np.c_[one, rho, T], T * np.log(y * P), "MST"),
        "Bartle": (np.c_[one, rho - 700.0, 1 / T], np.log(y * P / 1.0), "P"),
        "Keshmiri": (np.c_[one, 1 / T, P ** 2, lr, lr / T], np.log(y), "y"),
        "Sodeifian (II)": (np.c_[one, P ** -0.5 / T, lr / T ** 2, np.log(rho ** -3.0) / T], np.log(y), "y"),
        "Sodeifian (I)": (np.c_[one, P ** 2 / T, np.log(rho * T), rho * lr, P * np.log(T), lr / T], np.log(y), "y"),
    }
    out = {}
    for name, (X, Yt, kind) in spec.items():
        sc = np.abs(X).max(0)
        coef_s, *_ = np.linalg.lstsq(X / sc, Yt, rcond=None)
        coef = coef_s / sc
        Yh = X @ coef
        if kind == "S":
            Sh = np.exp(Yh)
            yh = Sh * MCO2 / (rho * MW + Sh * MCO2)
        elif kind == "MST":
            yh = np.exp(Yh / T) / P
        elif kind == "P":
            yh = np.exp(Yh) / P
        else:
            yh = np.exp(Yh)
        out[name] = {"coef": coef, "pred": yh, "AARD": float(np.mean(np.abs(yh - y) / y) * 100)}
    return out


def main():
    S = json.loads((RES / "summary.json").read_text())
    ev = joblib.load(RES / "cache" / "evaluation.joblib")
    sh = joblib.load(RES / "cache" / "shap.joblib")
    df, ext, *_ = R.load_data()
    y = df.ly.values
    strat = pd.qcut(y, 10, labels=False)
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=R.SEED, stratify=strat)
    idx_tr, idx_te = np.sort(idx_tr), np.sort(idx_te)
    P = {m: ev[m] for m in R.MODELS}
    ENS = R.ENSEMBLE
    P[ENS] = {k: np.mean([ev[m][k] for m in S["top3"]], 0) for k in ("pred_train", "pred_test", "loco", "pred_ext")}
    best = S["best"]
    focus = list(dict.fromkeys([best, "CatBoost", "AdaBoost", "Random Forest"]))[:4]
    print("[paper-style figures]", focus)

    # ---------------------------------------------------------------- correlations for every compound
    rows_par, rows_aard = [], []
    corr_ext = semi_empirical(ext, float(ext.MW.iloc[0]))
    for name, r in corr_ext.items():
        rows_par.append({"compound": "External (predict sheet)", "model": name, "AARD_%": r["AARD"],
                         **{f"a{i}": v for i, v in enumerate(r["coef"])}})
    for c, g in df.groupby("compound", sort=False):
        res = semi_empirical(g, float(g.MW.iloc[0]))
        rows_aard.append({"compound": c, "n": len(g), **{n: r["AARD"] for n, r in res.items()}})
        for name, r in res.items():
            rows_par.append({"compound": c, "model": name, "AARD_%": r["AARD"],
                             **{f"a{i}": v for i, v in enumerate(r["coef"])}})
    rows_aard.append({"compound": "External (predict sheet)", "n": len(ext),
                      **{n: r["AARD"] for n, r in corr_ext.items()}})
    aard_tbl = pd.DataFrame(rows_aard)
    par_tbl = pd.DataFrame(rows_par)
    ext_pred = ext[["T", "P", "rho", "y"]].copy()
    for m in focus + [ENS]:
        ext_pred[f"{m} (ML prediction)"] = 10 ** P[m]["pred_ext"]
    for n, r in corr_ext.items():
        ext_pred[f"{n} (fitted correlation)"] = r["pred"]
    with pd.ExcelWriter(RES / "semi_empirical_correlations.xlsx") as xw:
        pd.DataFrame({"Note": [
            "Six density-based correlations from Sodeifian et al., J. CO2 Util. 109 (2026) 103491, Table 2, fitted "
            "separately to each compound by linear least squares on their linearised forms (Bartle: P_ref = 1 bar, "
            "rho_ref = 700 kg/m3; Chrastil fitted on S in g/L and converted back to mole fraction).",
            "These are CORRELATIONS: they are fitted to the compound's own measurements. The ML models in this "
            "project PREDICT the external compound without ever seeing its data, so the two AARD values answer "
            "different questions."]}).to_excel(xw, sheet_name="README", index=False)
        aard_tbl.to_excel(xw, sheet_name="AARD_per_compound", index=False)
        par_tbl.to_excel(xw, sheet_name="Parameters", index=False)
        ext_pred.to_excel(xw, sheet_name="External_predictions", index=False)

    # ---------------------------------------------------------------- Fig 2-like
    n = sexp(ext.y.max())
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for T, g in ext.groupby(ext["T"].map(tkey)):
        g = g.sort_values("P")
        st = TSTYLE[T]
        axs[0].plot(g.P, g.y * 10 ** n, ls="-", lw=1.4, color=st["color"], marker=st["marker"], ms=6,
                    mfc=st["mfc"], mec=st["mec"], mew=1, label=f"Exp, {T}K")
        axs[1].plot(g.rho, g.y * 10 ** n, ls="none", marker=st["marker"], ms=7, mfc=st["mfc"], mec=st["mec"],
                    mew=0.8, label=f"Exp, {T}K")
    for ax, xl, lab in zip(axs, ("P (bar)", r"$\rho$ (kg/m$^3$)"), ("(a)", "(b)")):
        ax.set_xlabel(xl)
        ax.set_ylabel(fr"y $\times$ 10$^{n}$")
        ax.legend(loc="upper left")
        ax.set_title(lab + (" Solubility vs pressure" if lab == "(a)" else " Solubility vs CO$_2$ density"), loc="left")
        ax.set_ylim(bottom=0)
        box(ax)
    save(fig, "Fig2_like_external_solubility_vs_P_and_density")

    comps = list(dict.fromkeys(df.compound)) + ["Everolimus"]
    fig, axs = plt.subplots(5, 4, figsize=(12, 13))
    for ax, c in zip(axs.flat, comps):
        g0 = ext if c == "Everolimus" else df[df.compound == c]
        nn = sexp(g0.y.max())
        for T, g in g0.groupby(g0["T"].map(tkey)):
            g = g.sort_values("P")
            st = TSTYLE[T]
            ax.plot(g.P, g.y * 10 ** nn, ls="-", lw=1.1, color=st["color"], marker=st["marker"], ms=4.5,
                    mfc=st["mfc"], mec=st["mec"], mew=0.8)
        ax.set_title(c, loc="left")
        ax.set_ylabel(fr"y $\times$ 10$^{{{nn}}}$")
        ax.set_xlabel("P (bar)")
        ax.set_ylim(bottom=0)
        box(ax)
    for ax in axs.flat[len(comps):]:
        ax.set_visible(False)
    h = [Line2D([0], [0], ls="-", color=TSTYLE[t]["color"], marker=TSTYLE[t]["marker"], mfc=TSTYLE[t]["mfc"],
                mec=TSTYLE[t]["mec"], label=f"Exp, {t}K") for t in TSTYLE]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, "FigS1_like_all_compounds_solubility_vs_P")

    # ---------------------------------------------------------------- Fig 3-like (hold-out, log axes)
    def parity_panel(ax, sets, lo, hi, log, title, cax_fig):
        errs = np.concatenate([np.abs(p - e) / e * 100 for e, p, *_ in sets])
        norm = Normalize(0, max(5, np.percentile(errs, 95)))
        xx = np.geomspace(lo, hi, 50) if log else np.linspace(lo, hi, 50)
        ax.plot(xx, xx, "-", color=R.INK2, lw=1.2, label="Y=X", zorder=1)
        for f, ls, lab in ((0.10, (0, (6, 2, 1, 2)), r"$\pm$10% error"), (0.20, ":", r"$\pm$20% error")):
            ax.plot(xx, xx * (1 + f), ls=ls, color=R.MUTED, lw=1.0, label=lab, zorder=1)
            ax.plot(xx, xx * (1 - f), ls=ls, color=R.MUTED, lw=1.0, zorder=1)
        sc = None
        for e, p, mk, lab, s in sets:
            sc = ax.scatter(e, p, c=np.abs(p - e) / e * 100, cmap=ERRMAP, norm=norm, marker=mk, s=s,
                            edgecolor=R.INK2, linewidth=0.5, label=lab, zorder=3)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left")
        h, l = ax.get_legend_handles_labels()
        order = [l.index(x) for x in [s[3] for s in sets] + ["Y=X", r"$\pm$10% error", r"$\pm$20% error"]]
        leg = ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper left")
        for hh in leg.legend_handles[:len(sets)]:
            hh.set_array(None)
            hh.set_facecolor(R.GRAYBAR)
            hh.set_edgecolor(R.INK2)
        cb = cax_fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Absolute relative deviation (%)")
        box(ax)

    fig, axs = plt.subplots(2, 2, figsize=(10.5, 10))
    for ax, m in zip(axs.flat, focus):
        parity_panel(ax, [(10 ** y[idx_tr], 10 ** P[m]["pred_train"], "v", "Training data", 45),
                          (10 ** y[idx_te], 10 ** P[m]["pred_test"], "o", "Test data", 55)],
                     5e-8, 3e-3, True, m, fig)
        ax.set_xlabel("Experimental solubility (mole fraction)")
        ax.set_ylabel("Predicted solubility (mole fraction)")
    fig.tight_layout()
    save(fig, "Fig3_like_parity_holdout")

    nE = sexp(ext.y.max())
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.8))
    hiE = max(ext.y.max(), max(10 ** P[m]["pred_ext"].max() for m in focus)) * 10 ** nE * 1.08
    for ax, m in zip(axs, focus):
        parity_panel(ax, [(ext.y.values * 10 ** nE, 10 ** P[m]["pred_ext"] * 10 ** nE, "o", "External data", 60)],
                     0, hiE, False, m, fig)
        ax.set_xlabel(fr"Experimental solubility (y $\times$ 10$^{nE}$)")
        ax.set_ylabel(fr"Predicted solubility (y $\times$ 10$^{nE}$)")
    fig.tight_layout()
    save(fig, "Fig3_like_parity_external_compound")

    # ---------------------------------------------------------------- Fig 4-like (hold-out residuals + violins)
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 5, width_ratios=[3.2, 1.1, 0.35, 3.2, 1.1], hspace=0.3, wspace=0.08)
    for k, m in enumerate(focus):
        r0, c0 = divmod(k, 2)
        c0 = 0 if c0 == 0 else 3
        ax = fig.add_subplot(gs[r0, c0])
        av = fig.add_subplot(gs[r0, c0 + 1], sharey=ax)
        rtr = P[m]["pred_train"] - y[idx_tr]
        rte = P[m]["pred_test"] - y[idx_te]
        ax.scatter(10 ** y[idx_tr], rtr, marker="v", s=22, color=R.LIGHTBLUE, edgecolor=R.BLUE, lw=0.5,
                   label="Train", zorder=3)
        ax.scatter(10 ** y[idx_te], rte, marker="o", s=26, color=R.ORANGE, edgecolor="white", lw=0.6,
                   label="Test", zorder=3)
        ax.axhline(0, ls="-", color=R.MUTED, lw=1, label="Y=0")
        ax.set_xscale("log")
        ax.set_xlabel("Experimental solubility (mole fraction)")
        ax.set_ylabel(r"Residual error, log$_{10}$(y$_{pred}$/y$_{exp}$)")
        ax.set_title(m, loc="left")
        ax.legend(loc="upper right")
        lim = max(0.5, np.abs(np.r_[rtr, rte]).max() * 1.1)
        ax.set_ylim(-lim, lim)
        box(ax)
        vp = av.violinplot([rtr, rte], positions=[1, 2], showextrema=False, widths=0.8)
        for body, fc, ec in zip(vp["bodies"], (R.LIGHTBLUE, "#f6c3a8"), (R.BLUE, R.ORANGE)):
            body.set_facecolor(fc)
            body.set_edgecolor(ec)
            body.set_alpha(0.95)
            body.set_linewidth(1.3)
        av.axhline(0, ls="-", color=R.MUTED, lw=1)
        av.set_xticks([1, 2])
        av.set_xticklabels(["Train", "Test"])
        av.tick_params(axis="y", labelleft=False)
        box(av)
    save(fig, "Fig4_like_residuals_holdout")

    # ---------------------------------------------------------------- Fig 5-like (external compound)
    ml_models = [m for m in R.MODELS + [ENS] if np.mean(np.abs(10 ** P[m]["pred_ext"] - ext.y) / ext.y) * 100 <= 200]
    dropped = [m for m in R.MODELS if m not in ml_models]
    names = ml_models + list(corr_ext)
    aard = [np.mean(np.abs(10 ** P[m]["pred_ext"] - ext.y) / ext.y) * 100 for m in ml_models] + \
           [corr_ext[c]["AARD"] for c in corr_ext]
    fig, axs = plt.subplots(2, 1, figsize=(12, 10), gridspec_kw={"height_ratios": [1, 1.05]})
    ax = axs[0]
    xs = np.arange(len(names))
    for i, (nm, v) in enumerate(zip(names, aard)):
        isml = nm in ml_models
        ax.bar(i, v, width=0.66, color=R.BLUE if isml else R.ORANGE, edgecolor="white", linewidth=1.0)
        ax.text(i, v + max(aard) * 0.015, f"{v:.2f}" if v < 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=R.INK2)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylabel("AARD (%)")
    ax.set_title("(a) AARD for the external compound", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=R.BLUE), plt.Rectangle((0, 0), 1, 1, fc=R.ORANGE)],
              labels=["ML prediction (compound never seen in training)",
                      "Semi-empirical correlation (fitted to this compound's data)"], loc="upper right")
    ax.set_ylim(0, max(aard) * 1.15)
    box(ax)
    ax = axs[1]
    resid = [(10 ** P[m]["pred_ext"] - ext.y.values) * 10 ** nE for m in ml_models] + \
            [(corr_ext[c]["pred"] - ext.y.values) * 10 ** nE for c in corr_ext]
    cols = [matplotlib.colors.to_rgba(R.BLUE if nm in ml_models else R.ORANGE) for nm in names]
    bp = ax.boxplot(resid, positions=xs, widths=0.45, patch_artist=True, showfliers=False)
    for patch, cc in zip(bp["boxes"], cols):
        patch.set_facecolor((*cc[:3], 0.35))
        patch.set_edgecolor(cc)
        patch.set_linewidth(1.4)
    for el in ("whiskers", "caps", "medians"):
        for line, cc in zip(bp[el], [c for c in cols for _ in range(2 if el != "medians" else 1)]):
            line.set_color(cc)
            line.set_linewidth(1.3)
    rs = np.random.default_rng(1)
    for i, (r_, cc) in enumerate(zip(resid, cols)):
        ax.scatter(i + 0.32 + rs.uniform(-0.07, 0.07, len(r_)), r_, marker="v", s=16, color=cc, zorder=3)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylabel(fr"Residual error (y $\times$ 10$^{nE}$)")
    ax.set_title("(b) Residual error distribution for the external compound", loc="left")
    ax.grid(axis="x", visible=False)
    box(ax)
    fig.tight_layout()
    if dropped:
        fig.text(0.01, -0.01, "Not shown (external AARD > 200 %): " + ", ".join(dropped), fontsize=8, color=R.INK2)
    save(fig, "Fig5_like_AARD_and_residuals_external_compound")

    # ---------------------------------------------------------------- Fig 6-like (external isotherms)
    ml_lines = list(dict.fromkeys([best, "CatBoost"]))
    best_corr = min(corr_ext, key=lambda c: corr_ext[c]["AARD"])
    lines = [(m, 10 ** P[m]["pred_ext"]) for m in ml_lines] + [("Chrastil", corr_ext["Chrastil"]["pred"])]
    if best_corr != "Chrastil":
        lines.append((best_corr, corr_ext[best_corr]["pred"]))
    temps = sorted(ext["T"].map(tkey).unique())
    fig, axs = plt.subplots(4, 2, figsize=(10, 14))
    for blk, xvar, xl in ((0, "P", "Pressure (bar)"), (1, "rho", r"Density (kg/m$^3$)")):
        for j, T in enumerate(temps):
            ax = axs[blk * 2 + j // 2, j % 2]
            msk = (ext["T"].map(tkey) == T).values
            o = np.argsort(ext[xvar].values[msk])
            xv = ext[xvar].values[msk][o]
            for (nm, pr), cc in zip(lines, LINECOL):
                ax.plot(xv, pr[msk][o] * 10 ** nE, color=cc, lw=1.6, label=nm)
            ax.plot(xv, ext.y.values[msk][o] * 10 ** nE, "o", color=R.INK, ms=5, mec="white", label="Experimental")
            ax.set_title(f"{'(a)' if blk == 0 else '(b)'}  T = {T} K", loc="left")
            ax.set_xlabel(xl)
            ax.set_ylabel(fr"y $\times$ 10$^{nE}$")
            box(ax)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "Fig6_like_isotherms_external_compound")

    # ---------------------------------------------------------------- Fig 7-like (SHAP)
    import shap
    X = df[R.FEATURES].copy()
    for m in focus:
        sv = np.asarray(sh[m]["sv"])
        mabs = np.abs(sv).mean(0)
        o = np.argsort(mabs)
        fig = plt.figure(figsize=(13, 4.4))
        a1 = fig.add_axes([0.06, 0.12, 0.38, 0.8])
        a1.barh(range(len(o)), mabs[o], color=R.BLUE, height=0.7, edgecolor="white")
        for i, v in enumerate(mabs[o]):
            a1.text(v + mabs.max() * 0.01, i, f"+{v:.2f}", va="center", color=R.INK2, fontsize=8)
        a1.set_yticks(range(len(o)))
        a1.set_yticklabels([FLAB[R.FEATURES[i]] for i in o])
        a1.set_xlabel("Mean (|SHAP value|)")
        a1.set_ylabel("Features")
        a1.set_xlim(0, mabs.max() * 1.15)
        a1.grid(axis="y", visible=False)
        a1.set_title(f"{m}: mean |SHAP|", loc="left")
        a2 = fig.add_axes([0.56, 0.12, 0.40, 0.8])
        plt.sca(a2)
        shap.summary_plot(sv, X.rename(columns=FLAB), show=False, cmap=SHAPMAP, plot_size=None,
                          color_bar_label="Feature value", max_display=8)
        a2 = plt.gca()
        a2.set_xlabel("SHAP value (impact on model output, log$_{10}$ y)")
        save(fig, f"Fig7_like_SHAP_{m.replace(' ', '_').replace('(', '').replace(')', '')}")

    print("done:", OUTF)


if __name__ == "__main__":
    main()

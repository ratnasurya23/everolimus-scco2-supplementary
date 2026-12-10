#!/usr/bin/env python
"""Builds a self-contained HTML report (report.html) from results/ produced by run_ml.py."""
from __future__ import annotations

import base64
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
RES = HERE / (sys.argv[1] if len(sys.argv) > 1 else "results")
FIG = RES / "figures"
S = json.loads((RES / "summary.json").read_text())
XL = RES / "ML_results.xlsx"
OUTFILE = HERE / "report.html"
GDIR = HERE / "results_group_tuned"
G = json.loads((GDIR / "summary.json").read_text()) if (GDIR / "summary.json").exists() else None

FL = {"T": "T", "P": "P", "rho": "ρ<sub>CO₂</sub>", "MW": "MW", "Tm": "T<sub>m</sub>", "dD": "δ<sub>D</sub>",
      "dP": "δ<sub>P</sub>", "dH": "δ<sub>H</sub>"}
FEX = {"T (K)": "T", "P (bar)": "P", "CO2 density (kg/m3)": "rho", "Molecular weight": "MW",
       "Melting point (K)": "Tm", "Hansen dD": "dD", "Hansen dP": "dP", "Hansen dH": "dH"}
MODELS = [r["model"] for r in S["loco"]]
BEST = S["best"]
ENS = "Ensemble (top-3 mean)"


def esc(x):
    return html.escape(str(x))


def img(name, caption, wide=False, base=None):
    p = (base or FIG) / f"{name}.png"
    if not p.exists():
        return f"<p class='missing'>[missing figure {esc(name)}]</p>"
    im = Image.open(p).convert("RGB")
    maxw = 2000 if wide else 1600
    if im.width > maxw:
        im = im.resize((maxw, int(im.height * maxw / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=84, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return (f"<figure class='{'wide' if wide else ''}'><div class='plate'><img loading='lazy' alt='{esc(caption)}' "
            f"src='data:image/jpeg;base64,{b64}'></div><figcaption>{caption}</figcaption></figure>")


def table(df, fmts=None, highlight_col=None, highlight_min=True, cls=""):
    fmts = fmts or {}
    hl_idx = None
    if highlight_col is not None and highlight_col in df:
        col = pd.to_numeric(df[highlight_col], errors="coerce")
        hl_idx = col.idxmin() if highlight_min else col.idxmax()
    out = [f"<div class='tbl {cls}'><table><thead><tr>"]
    out += [f"<th>{c}</th>" for c in df.columns]
    out.append("</tr></thead><tbody>")
    for i, row in df.iterrows():
        out.append(f"<tr class='{'hl' if i == hl_idx else ''}'>")
        for c in df.columns:
            v = row[c]
            f = fmts.get(c)
            if f and isinstance(v, (int, float)) and pd.notna(v):
                s = f.format(v)
            else:
                s = esc(v)
            num = isinstance(v, (int, float))
            out.append(f"<td class='{'n' if num else ''}'>{s}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def rec(lst, key, model):
    return next(r for r in lst if r["model"] == model)[key]


def main():
    ho = pd.DataFrame(S["holdout_test"]).set_index("model")
    hotr = pd.DataFrame(S["holdout_train"]).set_index("model")
    lo = pd.DataFrame(S["loco"]).set_index("model")
    ex = pd.DataFrame(S["external"]).set_index("model")
    pi = pd.DataFrame(S["pi"]).set_index("model")
    rcv = pd.DataFrame(S["rcv"]).set_index("model")
    order = list(lo.sort_values("RMSE_log").index)
    best_ext = ex.drop(index=[ENS])["RMSE_log"].idxmin()
    best_ho = ho["RMSE_log"].idxmin()
    user = ["CatBoost", "AdaBoost", "Random Forest"]

    # ---------------- tables
    t_overview = pd.DataFrame({
        "Model": order,
        "Hold-out test R² (log)": [ho.loc[m, "R2_log"] for m in order],
        "Hold-out test AARD %": [ho.loc[m, "AARD_%"] for m in order],
        "LOCO R² (log)": [lo.loc[m, "R2_log"] for m in order],
        "LOCO AARD %": [lo.loc[m, "AARD_%"] for m in order],
        "External R² (log)": [ex.loc[m, "R2_log"] for m in order],
        "External RMSE (log)": [ex.loc[m, "RMSE_log"] for m in order],
        "External AARD %": [ex.loc[m, "AARD_%"] for m in order],
        "External within ×2 %": [ex.loc[m, "Within_2x_%"] for m in order],
    })
    f3 = "{:.3f}"
    f1 = "{:.1f}"
    f0 = "{:.0f}"
    ov_f = {"Hold-out test R² (log)": f3, "Hold-out test AARD %": f1, "LOCO R² (log)": f3, "LOCO AARD %": f0,
            "External R² (log)": f3, "External RMSE (log)": f3, "External AARD %": f0, "External within ×2 %": f0}

    t_ho = pd.DataFrame({"Model": list(ho.sort_values("RMSE_log").index)})
    for lab, key, src in (("Train R² (log)", "R2_log", hotr), ("Test R² (log)", "R2_log", ho),
                          ("Test RMSE (log)", "RMSE_log", ho), ("Test MAE (log)", "MAE_log", ho),
                          ("Test R² (y)", "R2", ho), ("Test RMSE (y)", "RMSE", ho), ("Test AARD %", "AARD_%", ho),
                          ("Test within ×2 %", "Within_2x_%", ho)):
        t_ho[lab] = [src.loc[m, key] for m in t_ho.Model]
    ho_f = {c: f3 for c in t_ho.columns if "R²" in c or "(log)" in c}
    ho_f.update({"Test RMSE (y)": "{:.2e}", "Test AARD %": f1, "Test within ×2 %": f0})

    t_rcv = rcv.reset_index().rename(columns={"model": "Model"})
    t_rcv = t_rcv[["Model", "R2_log_mean", "R2_log_std", "RMSE_log_mean", "RMSE_log_std", "AARD_%_mean",
                   "AARD_%_std"]].sort_values("RMSE_log_mean")
    t_rcv.columns = ["Model", "R² (log) mean", "± sd", "RMSE (log) mean", "± sd ", "AARD % mean", "± sd  "]
    rcv_f = {"R² (log) mean": f3, "± sd": f3, "RMSE (log) mean": f3, "± sd ": f3, "AARD % mean": f1, "± sd  ": f1}

    t_lo = lo.reset_index().rename(columns={"model": "Model"}).sort_values("RMSE_log")
    t_lo = t_lo[["Model", "R2_log", "RMSE_log", "MAE_log", "Bias_log", "AARD_%", "MedARD_%", "Within_2x_%"]]
    t_lo.columns = ["Model", "R² (log)", "RMSE (log)", "MAE (log)", "Bias (log)", "AARD %", "Median ARD %",
                    "Within ×2 %"]
    lo_f = {"R² (log)": f3, "RMSE (log)": f3, "MAE (log)": f3, "Bias (log)": "{:+.3f}", "AARD %": f0,
            "Median ARD %": f0, "Within ×2 %": f0}

    t_ex = ex.join(pi).reset_index().rename(columns={"model": "Model"}).sort_values("RMSE_log")
    t_ex = t_ex[["Model", "R2_log", "RMSE_log", "Bias_log", "AARD_%", "MedARD_%", "MaxARD_%", "Within_2x_%",
                 "PI90_factor", "external_coverage_PI90_%"]]
    t_ex.columns = ["Model", "R² (log)", "RMSE (log)", "Bias (log)", "AARD %", "Median ARD %", "Max ARD %",
                    "Within ×2 %", "90% PI (± factor)", "PI90 coverage %"]
    ex_f = {"R² (log)": f3, "RMSE (log)": f3, "Bias (log)": "{:+.3f}", "AARD %": f0, "Median ARD %": f0,
            "Max ARD %": f0, "Within ×2 %": f0, "90% PI (± factor)": "×{:.1f}", "PI90 coverage %": f0}

    t_hp = pd.DataFrame([{"Model": m, "Inner group-CV RMSE (log)": S["tuning"][m]["cv_rmse"],
                          "Trials": S["tuning"][m]["n_trials"],
                          "Best hyper-parameters": ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                                                            for k, v in S["tuning"][m]["params"].items()) or "—"}
                         for m in S["tuning"]])
    cons = pd.DataFrame(S["consensus"])
    cons["feature"] = cons["index"] if "index" in cons else cons.iloc[:, 0]
    t_cons = pd.DataFrame({"Feature": [FL.get(f, f) for f in cons["feature"]],
                           "Native": cons["Native (impurity/gain)"],
                           "Permutation": cons["Permutation (hold-out test)"],
                           "SHAP": cons["SHAP mean |value|"], "Drop-column (LOCO)": cons["Drop-column (LOCO)"],
                           "Overall share": cons["overall_mean_normalised_importance"],
                           "Mean rank": cons["overall_mean_rank"]})
    cons_f = {c: f3 for c in t_cons.columns if c not in ("Feature", "Mean rank")}
    cons_f["Mean rank"] = f1
    t_cons_html = table(t_cons, cons_f).replace("&lt;sub&gt;", "<sub>").replace("&lt;/sub&gt;", "</sub>")

    grp = pd.DataFrame(S["group"])
    rows = []
    for fs in ["State only (T, P, ρ)", "Solute only (MW, Tm, δD, δP, δH)", "State + MW + Tm",
               "State + Hansen (δD, δP, δH)", "All 8 features"]:
        r = {"Feature set (RMSE, log₁₀ y)": fs}
        for m in S["focus"]:
            g = grp[(grp.model == m) & (grp.feature_set == fs)].iloc[0]
            r[f"{m} · LOCO"] = g["RMSE_log"]
            r[f"{m} · external"] = g["ext_RMSE_log"]
        rows.append(r)
    t_grp = pd.DataFrame(rows)

    t_cmp, cmp_html = None, ""
    if G:
        hoG = pd.DataFrame(G["holdout_test"]).set_index("model")
        loG = pd.DataFrame(G["loco"]).set_index("model")
        exG = pd.DataFrame(G["external"]).set_index("model")
        allm = list(lo.index)
        t_cmp = pd.DataFrame({
            "Model": allm,
            "Hold-out R² · random-tuned": [ho.loc[m, "R2_log"] for m in allm],
            "Hold-out R² · group-tuned": [hoG.loc[m, "R2_log"] for m in allm],
            "LOCO RMSE · random-tuned": [lo.loc[m, "RMSE_log"] for m in allm],
            "LOCO RMSE · group-tuned": [loG.loc[m, "RMSE_log"] for m in allm],
            "External RMSE · random-tuned": [ex.loc[m, "RMSE_log"] for m in allm],
            "External RMSE · group-tuned": [exG.loc[m, "RMSE_log"] for m in allm],
            "External AARD % · random-tuned": [ex.loc[m, "AARD_%"] for m in allm],
            "External AARD % · group-tuned": [exG.loc[m, "AARD_%"] for m in allm],
        })
        fm = {c: ("{:.0f}" if "AARD" in c else "{:.3f}") for c in t_cmp.columns if c != "Model"}
        cmp_html = table(t_cmp, fm)

    flags = pd.DataFrame(S["flags"])
    rng = pd.DataFrame(S["range"])
    t_rng = rng[["feature", "train_min", "train_max", "external_min", "external_max", "status"]]
    t_rng.columns = ["Feature", "Train min", "Train max", "External min", "External max", "Status"]
    near = pd.DataFrame(S["nearest"]).iloc[:, :2]
    near.columns = ["Nearest training compound", "Distance (std. units)"]

    pc = pd.DataFrame(S["per_comp_best"])[["compound", "n", "R2_log", "RMSE_log", "Bias_log", "AARD_%"]]
    pc = pc.sort_values("RMSE_log")
    pc.columns = ["Held-out compound", "n", "R² (log)", "RMSE (log)", "Bias (log)", "AARD %"]

    # ---------------- key numbers
    k = {
        "best": BEST, "best_ext": best_ext, "best_ho": best_ho,
        "ho_best_r2": ho.loc[best_ho, "R2_log"], "ho_best_aard": ho.loc[best_ho, "AARD_%"],
        "lo_best_r2": lo.loc[BEST, "R2_log"], "lo_best_aard": lo.loc[BEST, "AARD_%"],
        "lo_best_rmse": lo.loc[BEST, "RMSE_log"],
        "ex_best_aard": ex.loc[best_ext, "AARD_%"], "ex_best_rmse": ex.loc[best_ext, "RMSE_log"],
        "ex_bestloco_aard": ex.loc[BEST, "AARD_%"], "ex_bestloco_rmse": ex.loc[BEST, "RMSE_log"],
    }
    before_after = ""
    BDIR = HERE / "before_revision"
    if (BDIR / "summary_standard.json").exists():
        B = json.loads((BDIR / "summary_standard.json").read_text())
        hoB = pd.DataFrame(B["holdout_test"]).set_index("model")
        loB = pd.DataFrame(B["loco"]).set_index("model")
        exB = pd.DataFrame(B["external"]).set_index("model")
        rows = []
        for m in ["CatBoost", "AdaBoost", "Random Forest", "Extra Trees", "LightGBM", "Gaussian Process", ENS]:
            rows.append({"Model": m,
                         "Hold-out R² before": hoB.loc[m, "R2_log"], "Hold-out R² after": ho.loc[m, "R2_log"],
                         "LOCO RMSE before": loB.loc[m, "RMSE_log"], "LOCO RMSE after": lo.loc[m, "RMSE_log"],
                         "External AARD % before": exB.loc[m, "AARD_%"], "External AARD % after": ex.loc[m, "AARD_%"],
                         "External RMSE before": exB.loc[m, "RMSE_log"], "External RMSE after": ex.loc[m, "RMSE_log"]})
        tb = pd.DataFrame(rows)
        fmb = {c: ("{:.0f}" if "AARD" in c else "{:.3f}") for c in tb.columns if c != "Model"}
        before_after = ("<h3>Effect of the revision</h3><p class='note'>Same pipeline and settings, before (original sheet with the "
                        "Esomeprazole and Montelukast fixes applied in code) and after (revised workbook). R² and RMSE on log₁₀(y). "
                        "The ensemble's members can differ between the two runs.</p>" + table(tb, fmb))
    PFIG = RES / "figures_paper"
    imgp = lambda name, cap, wide=False: img(name, cap, wide, PFIG) if (PFIG / f"{name}.png").exists() else ""
    corr_html = ""
    if (RES / "semi_empirical_correlations.xlsx").exists():
        ca = pd.read_excel(RES / "semi_empirical_correlations.xlsx", sheet_name="AARD_per_compound")
        ca = ca.rename(columns={"compound": "Compound (AARD %, fitted correlation)"})
        corr_html = ("<h3>Semi-empirical correlations fitted to each compound</h3>"
                     + table(ca, {c: "{:.1f}" for c in ca.columns[2:]}))
    xl = pd.ExcelFile(XL)
    dsc = pd.read_excel(xl, "Descriptive_stats")
    k["train_mean_ly"] = float(dsc[dsc.variable == "log10(solubility)"]["mean"].iloc[0])
    k["ext_mean_ly"] = float(pd.read_excel(xl, "External_data")["log10 solubility"].mean())
    mv = pd.read_excel(xl, "MI_VIF")
    k["mi"] = {"MI": mv.mutual_information.tolist(), "r": mv.pearson_r_with_log10y.tolist(), "VIF": mv.VIF.tolist()}
    si = pd.read_excel(xl, "SHAP_interaction").iloc[:, 1:].values.astype(float)
    labs = ["T", "P", "ρ", "MW", "Tm", "δD", "δP", "δH"]
    off = [(si[i, j], f"{labs[i]}×{labs[j]}") for i in range(8) for j in range(i + 1, 8)]
    off.sort(reverse=True)
    k["inter"] = {"main_max": float(np.diag(si).max()), "main_arg": labs[int(np.diag(si).argmax())],
                  "off_max": float(off[0][0]), "top_pairs": ", ".join(f"{p} ({v:.3f})" for v, p in off[:3])}
    from narrative import narrative  # hand-written interpretation (written after inspecting the results)
    N = narrative(S, ho, hotr, lo, ex, pi, rcv, k, G)

    figs_gallery = []
    body = f"""
<header class="top">
  <div class="wrap">
    <p class="eyebrow">Supercritical CO₂ · drug solubility · {S['n_train']} training points · {S['n_compounds']} compounds · {S['n_ext']} external points</p>
    <h1>Predicting drug solubility in scCO₂ with machine learning</h1>
    <p class="lede">{N['lede']}</p>
    <nav class="toc" aria-label="Sections">
      <a href="#findings">Findings</a><a href="#data">Data</a><a href="#methods">Methods</a>
      <a href="#holdout">Hold-out</a><a href="#cv">Repeated CV</a><a href="#loco">Leave-one-compound-out</a>
      <a href="#external">External test</a><a href="#tuning">Tuning strategies</a><a href="#importance">Feature importance</a>
      <a href="#diagnostics">Diagnostics</a><a href="#domain">Applicability domain</a>
      <a href="#paperfigs">Figures as in Sodeifian et al.</a><a href="#conclusions">Conclusions</a><a href="#files">Files</a>
    </nav>
  </div>
</header>
<main class="wrap">

<section id="findings">
  <h2>Key findings</h2>
  <div class="kpis">
    <div class="kpi"><span class="lab">Hold-out test, best ({esc(best_ho)})</span><span class="val">R² {k['ho_best_r2']:.3f}</span><span class="sub">AARD {k['ho_best_aard']:.1f}% · interpolation within known compounds</span></div>
    <div class="kpi"><span class="lab">Leave-one-compound-out, best ({esc(BEST)})</span><span class="val">R² {k['lo_best_r2']:.2f}</span><span class="sub">AARD {k['lo_best_aard']:.0f}% · RMSE {k['lo_best_rmse']:.2f} log units</span></div>
    <div class="kpi"><span class="lab">Everolimus (external), best ({esc(best_ext)})</span><span class="val">RMSE {k['ex_best_rmse']:.2f}</span><span class="sub">log units · AARD {k['ex_best_aard']:.0f}% · {ex.loc[best_ext, 'Within_2x_%']:.0f}% of points within ×2</span></div>
  </div>
  {N['findings']}
  <h3>All models at a glance</h3>
  <p class="note">Sorted by leave-one-compound-out RMSE (the model-selection criterion). R² and RMSE are on log₁₀(y); AARD is on mole fraction. The highlighted row is the lowest external RMSE.</p>
  {table(t_overview, ov_f, highlight_col="External RMSE (log)")}
  {img("35_validation_overview", "Figure 1. The same model is asked three different questions. Errors grow from interpolation (blue) to an unseen training compound (orange) to the external compound (aqua).", True)}
</section>

<section id="data">
  <h2>Data</h2>
  {N['data']}
  <h3>Data revision</h3>
  <p>At Bu Ratna's request, the errors found in the data audit were corrected in a new workbook,
  <code>results_10mey_dataset_revised.xlsx</code>, and every model in this report was trained on it. The original
  <code>.xls</code> is unchanged. In the revised file each edited cell is yellow, with its original value in a cell comment, and the
  <code>Change_log</code> sheet lists every edit with its reason and source. <code>make_revised_excel.py</code> rebuilds it.</p>
  {N['corrections']}
  {before_after}
  {img("02_isotherms_all_compounds", "Figure 2. Experimental isotherms for every compound (after correction) and for the external compound (orange title). Shared logarithmic y-axis; colour = temperature.", True)}
  <div class="two">
    {img("01_target_distribution", "Figure 3. Solubility spans four orders of magnitude and is strongly right-skewed, so log₁₀(y) is modelled.")}
    {img("03_logy_vs_density", "Figure 4. log₁₀(y) against CO₂ density, coloured by temperature.")}
  </div>
  <div class="two">
    {img("04_correlation_heatmaps", "Figure 5. Pearson and Spearman correlations between inputs and log₁₀(y).")}
    {img("05_mutual_information_vif", "Figure 6. Mutual information, rank correlation, and variance inflation factors.")}
  </div>
  {N['eda']}
</section>

<section id="methods">
  <h2>Methods</h2>
  {img("00_ml_workflow", "Machine-learning workflow, from data collection to outputs (also saved as PDF and SVG in results/figures/).", True)}
  {N['methods']}
  <details><summary>Tuned hyper-parameters for every model</summary>{table(t_hp, {"Inner group-CV RMSE (log)": f3}, highlight_col="Inner group-CV RMSE (log)")}</details>
  {img("34_optuna_history", "Figure 7. Optuna optimisation history per model (dots = trials, line = best so far).", True)}
</section>

<section id="holdout">
  <h2>(A) Random 80/20 hold-out</h2>
  {N['holdout']}
  {table(t_ho, ho_f, highlight_col="Test RMSE (log)")}
  {img("07_holdout_model_comparison", "Figure 8. Hold-out test metrics; the best model in each panel is blue.", True)}
  {img("08_parity_holdout_all_models", "Figure 9. Hold-out parity plots (train = light blue, test = orange). Grey band = within a factor of 2.", True)}
</section>

<section id="cv">
  <h2>(B) Repeated random 5-fold cross-validation</h2>
  {N['cv']}
  {table(t_rcv, rcv_f, highlight_col="RMSE (log) mean")}
  {img("09_repeated_cv_boxplots", "Figure 10. Distribution of fold scores over 15 folds, sorted by Friedman average rank.", True)}
</section>

<section id="loco">
  <h2>(C) Leave-one-compound-out</h2>
  {N['loco']}
  {table(t_lo, lo_f, highlight_col="RMSE (log)")}
  {img("10_loco_model_comparison", "Figure 11. LOCO metrics. The selected model (lowest LOCO RMSE) is blue.", True)}
  {img("11_parity_loco_all_models", "Figure 12. LOCO parity plots: every point is predicted by a model that never saw that compound.", True)}
  {img("12_loco_per_compound_heatmap", "Figure 13. LOCO AARD (%) per held-out compound and model (log colour scale).", True)}
  <h3>Per-compound errors for {esc(BEST)}</h3>
  {table(pc, {"R² (log)": f3, "RMSE (log)": f3, "Bias (log)": "{:+.2f}", "AARD %": f0})}
  {img("13_loco_isotherms_" + BEST.replace(' ', '_').replace('(', '').replace(')', ''), f"Figure 14. {esc(BEST)}: LOCO-predicted isotherms (lines) against experiment (dots).", True)}
  <details><summary>LOCO isotherms for CatBoost, AdaBoost and Random Forest</summary>
  {''.join(img("13_loco_isotherms_" + m.replace(' ', '_'), f"LOCO isotherms — {m}", True) for m in user if m != BEST)}
  </details>
</section>

<section id="external">
  <h2>(D) External validation on the “predict” sheet</h2>
  {N['external']}
  {table(t_ex, ex_f, highlight_col="RMSE (log)")}
  {img("28_external_isotherms_all_models", "Figure 15. Everolimus (external compound): model predictions (lines) against experimental solubility (dots) for every model.", True)}
  {img("29_external_parity_all_models", "Figure 16. External parity plots, coloured by temperature.", True)}
  {img("30_external_metrics", "Figure 17. External metrics ranked.", True)}
  {img("31_external_prediction_intervals", "Figure 18. Predictions with 90% split-conformal intervals derived from LOCO residuals.", True)}
  {img("32_external_shap_contributions", "Figure 19. Mean SHAP contribution of each input for the external compound: what pushes each model's prediction up (red) or down (blue).", True)}
  {N['external2']}
</section>

<section id="tuning">
  <h2>Tuning for new compounds: a second strategy</h2>
  {N['tuning_cmp']}
  {cmp_html}
  {img("28_external_isotherms_all_models", "External isotherms predicted by the group-tuned models (compare with Figure 15).", True, GDIR / "figures") if G else ""}
  {img("10_loco_model_comparison", "LOCO metrics for the group-tuned models.", True, GDIR / "figures") if G else ""}
</section>

<section id="importance">
  <h2>Feature importance</h2>
  {N['importance']}
  {t_cons_html}
  {img("27_consensus_feature_importance", "Consensus importance: each method's normalised importance averaged across models.")}
  <div class="two">
    {img("17_fi_native_heatmap", "Native (impurity / gain / PredictionValuesChange) importance per tree model.")}
    {img("18_fi_permutation_heatmap", "Permutation importance on the hold-out test set.")}
  </div>
  {img("19_fi_shap_heatmap", "Mean |SHAP| share for all 13 models (TreeExplainer for tree models, permutation explainer for the rest).", True)}
  {img("18b_permutation_importance_bars", "Permutation importance with ±1 sd over 30 shuffles.", True)}
  <h3>SHAP</h3>
  <div class="two">
    {''.join(img("20_shap_beeswarm_" + m.replace(' ', '_').replace('(', '').replace(')', ''), f"SHAP summary — {esc(m)}") for m in S['focus'])}
  </div>
  {img("21_shap_dependence_best", f"SHAP dependence plots for {esc(BEST)}; colour = temperature, orange = external compound.", True)}
  <div class="two">
    {img("22_shap_interaction_heatmap", f"Mean |SHAP interaction| for {esc(S['inter_model'])}; the diagonal holds main effects.")}
    {img("24_pdp_2d_best", f"Two-way partial dependence for {esc(BEST)}.")}
  </div>
  {img("23_pdp_ice_best", f"Partial dependence (blue) and ICE curves (light) for {esc(BEST)}. The orange line marks the training maximum where the external compound lies beyond it.", True)}
  <h3>Drop-column importance and feature-group ablation</h3>
  {N['ablation']}
  {table(t_grp, {c: f3 for c in t_grp.columns[1:]})}
  {img("25_drop_column_importance", "Drop-column importance (LOCO). Negative values mean the model generalises better to new compounds without that input.", True)}
  {img("26_feature_group_ablation", "Feature-group ablation (LOCO).", True)}
</section>

<section id="diagnostics">
  <h2>Diagnostics</h2>
  {N['diagnostics']}
  {''.join(img("14_residuals_" + m.replace(' ', '_').replace('(', '').replace(')', ''), f"Residual diagnostics — {esc(m)}", True) for m in S['focus'])}
  {img("15_learning_curves", "Learning curves under random folds (top) and compound-grouped folds (bottom).", True)}
</section>

<section id="domain">
  <h2>Applicability domain</h2>
  {N['domain']}
  {table(t_rng, {"Train min": "{:.4g}", "Train max": "{:.4g}", "External min": "{:.4g}", "External max": "{:.4g}"})}
  <div class="two">
    {img("06_applicability_domain_ranges", "Each input of the external compound relative to the training range.")}
    {img("16_williams_plot", "Williams plot (leverage vs standardised residual).")}
  </div>
  <div class="two">
    {img("33_nearest_training_compounds", "Training compounds closest to the external compound in descriptor space.")}
    <div>{table(near, {"Distance (std. units)": "{:.2f}"})}</div>
  </div>
</section>

<section id="paperfigs">
  <h2>Figures with the same information as Sodeifian et al. (2026)</h2>
  <p>These figures carry the same information as the figures in <i>Determination of Oxaliplatin solubility in SC-CO₂</i> (Sodeifian, Sheikhshoaei, Bagheri,
  Noubigh, Rashidi-Nooshabadi, Alwi, Derakhsheshpour; J. CO₂ Util. 109 (2026) 103491,
  <a href="https://doi.org/10.1016/j.jcou.2026.103491">doi:10.1016/j.jcou.2026.103491</a>). All are saved at 300 dpi in
  <code>results/figures_paper/</code>. For the comparison in Fig. 5 and Fig. 6, the paper's six density-based correlations were fitted
  to the external compound. Those correlations are fitted to that compound's own measurements; the ML models predict it
  without seeing it, so their AARD values answer different questions.</p>
  {corr_html}
  {imgp("Fig2_like_external_solubility_vs_P_and_density", "Like Fig. 2: effect of (a) pressure and (b) CO₂ density on the solubility of the external compound.", True)}
  {imgp("FigS1_like_all_compounds_solubility_vs_P", "Supplementary: solubility versus pressure for every compound in the revised dataset.", True)}
  {imgp("Fig3_like_parity_holdout", "Like Fig. 3: predicted versus experimental solubility on the random 80/20 split (log axes, because the 17 compounds span four orders of magnitude). Colour = absolute relative deviation.", True)}
  {imgp("Fig3_like_parity_external_compound", "Like Fig. 3, for the external compound (linear axes).", True)}
  {imgp("Fig4_like_residuals_holdout", "Like Fig. 4: residual error distribution for the training and test sets.", True)}
  {imgp("Fig5_like_AARD_and_residuals_external_compound", "Like Fig. 5: (a) AARD % and (b) residual error distribution for the external compound, ML predictions next to fitted semi-empirical correlations.", True)}
  {imgp("Fig6_like_isotherms_external_compound", "Like Fig. 6: measured and model solubility of the external compound against (a) pressure and (b) density at each temperature.", True)}
  {''.join(imgp("Fig7_like_SHAP_" + m.replace(' ', '_').replace('(', '').replace(')', ''), f"Like Fig. 7: SHAP summary for {esc(m)} (left: mean |SHAP|; right: blue = low, red = high feature value).", True) for m in S['focus'])}
</section>

<section id="conclusions">
  <h2>Conclusions and recommendations</h2>
  {N['conclusions']}
</section>

<section id="files">
  <h2>Files</h2>
  {N['files']}
</section>
</main>
<footer class="wrap foot">Generated by run_ml.py and make_report.py · random seed 42 · all numbers recomputable with ./run.sh</footer>
"""
    page = TEMPLATE.replace("%%BODY%%", body)
    OUTFILE.write_text(page, encoding="utf-8")
    print(f"report: {OUTFILE}  ({OUTFILE.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = """<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>scCO₂ Solubility ML Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=Space+Grotesk:wght@500;600&display=swap">
<style>
/* Layout: single reading column (~72ch) for prose; figures and tables break out to a wider measure. */
:root {
  --bg: #fbfbfa; --surface: #ffffff; --ink: #14181f; --ink-2: #4b5260; --muted: #7c8290;
  --rule: #e2e4e8; --accent: #2a78d6; --accent-soft: #e8f1fc; --warn: #b25a1e; --warn-soft: #fbefe6;
  --plate: #ffffff;
  --f-display: "Space Grotesk", "IBM Plex Sans", system-ui, sans-serif;
  --f-body: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --f-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #121418; --surface: #1a1d23; --ink: #eceef2; --ink-2: #b9beca; --muted: #8a909c;
  --rule: #2b2f37; --accent: #5a9cec; --accent-soft: #1b2a3d; --warn: #ec9a62; --warn-soft: #2e2119;
  --plate: #ffffff; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #121418; --surface: #1a1d23; --ink: #eceef2; --ink-2: #b9beca; --muted: #8a909c;
  --rule: #2b2f37; --accent: #5a9cec; --accent-soft: #1b2a3d; --warn: #ec9a62; --warn-soft: #2e2119;
  --plate: #ffffff; color-scheme: dark; }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--ink); font-family: var(--f-body); font-size: 15.5px; line-height: 1.6; }
.wrap { max-width: 1180px; margin: 0 auto; padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
header.top { border-bottom: 1px solid var(--rule); background: var(--surface); }
header.top .wrap { padding-block: 2.4rem 1.6rem; }
.eyebrow { font-family: var(--f-mono); font-size: 0.78rem; letter-spacing: 0.04em; color: var(--muted); margin: 0 0 0.6rem; }
h1 { font-family: var(--f-display); font-weight: 600; font-size: clamp(1.7rem, 3.4vw, 2.5rem); line-height: 1.15; margin: 0 0 0.8rem; text-wrap: balance; max-width: 28ch; }
.lede { font-size: 1.08rem; color: var(--ink-2); max-width: 72ch; margin: 0 0 1.4rem; }
.toc { display: flex; flex-wrap: wrap; gap: 0.4rem 1.1rem; font-size: 0.86rem; }
.toc a { color: var(--accent); text-decoration: none; border-bottom: 1px solid transparent; }
.toc a:hover, .toc a:focus-visible { border-bottom-color: var(--accent); outline: none; }
main { padding-block: 1rem 3rem; }
section { padding-block: 2.2rem 0.6rem; border-bottom: 1px solid var(--rule); }
h2 { font-family: var(--f-display); font-weight: 600; font-size: 1.55rem; margin: 0 0 0.9rem; text-wrap: balance; }
h3 { font-family: var(--f-display); font-weight: 500; font-size: 1.12rem; margin: 1.8rem 0 0.6rem; }
p, ul, ol { max-width: 76ch; }
li { margin-bottom: 0.35rem; }
code { font-family: var(--f-mono); font-size: 0.86em; background: var(--accent-soft); padding: 0.05em 0.35em; border-radius: 3px; }
.note { font-size: 0.86rem; color: var(--muted); }
.callout { border-left: 3px solid var(--warn); background: var(--warn-soft); padding: 0.8rem 1rem; margin: 1rem 0; max-width: 80ch; }
.callout p { margin: 0.3rem 0; }
.callout.info { border-left-color: var(--accent); background: var(--accent-soft); }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 0.9rem; margin: 0.4rem 0 1.4rem; }
.kpi { background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 0.9rem 1rem; display: flex; flex-direction: column; gap: 0.2rem; }
.kpi .lab { font-size: 0.78rem; color: var(--muted); letter-spacing: 0.02em; }
.kpi .val { font-family: var(--f-display); font-size: 1.7rem; font-weight: 600; }
.kpi .sub { font-size: 0.84rem; color: var(--ink-2); }
.tbl { overflow-x: auto; margin: 0.8rem 0 1.2rem; border: 1px solid var(--rule); border-radius: 6px; background: var(--surface); }
table { border-collapse: collapse; width: 100%; font-size: 0.84rem; }
th { text-align: left; font-weight: 600; color: var(--ink-2); background: var(--bg); padding: 0.5rem 0.65rem; border-bottom: 1px solid var(--rule); white-space: nowrap; position: sticky; top: 0; }
td { padding: 0.42rem 0.65rem; border-bottom: 1px solid var(--rule); vertical-align: top; }
td.n { font-family: var(--f-mono); font-variant-numeric: tabular-nums; text-align: right; white-space: nowrap; font-size: 0.8rem; }
tr:last-child td { border-bottom: none; }
tr.hl td { background: var(--accent-soft); }
tr.hl td:first-child { box-shadow: inset 3px 0 0 var(--accent); }
figure { margin: 1.2rem 0 1.6rem; min-width: 0; }
.plate { background: var(--plate); border: 1px solid var(--rule); border-radius: 6px; padding: 0.6rem; overflow-x: auto; }
.plate img { display: block; width: 100%; height: auto; max-width: 100%; }
figcaption { font-size: 0.84rem; color: var(--ink-2); margin-top: 0.45rem; max-width: 90ch; }
.two { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr)); gap: 1.2rem; align-items: start; }
.two > * { min-width: 0; }
details { margin: 0.8rem 0 1.2rem; }
summary { cursor: pointer; color: var(--accent); font-weight: 500; }
summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.foot { font-size: 0.8rem; color: var(--muted); padding-block: 1.6rem 2.4rem; }
.missing { color: var(--warn); }
@media (max-width: 640px) { body { font-size: 15px; } h2 { font-size: 1.3rem; } }
</style>
%%BODY%%
"""

if __name__ == "__main__":
    main()

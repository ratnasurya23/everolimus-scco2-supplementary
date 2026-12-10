"""Prose for report.html. Numbers are pulled from summary.json; interpretation written after inspecting results."""
import html


def e(x):
    return html.escape(str(x))


def narrative(S, ho, hotr, lo, ex, pi, rcv, k, G=None):
    best = S["best"]
    top3 = S["top3"]
    focus = S["focus"]
    ens = "Ensemble (top-3 mean)"
    user = ["CatBoost", "AdaBoost", "Random Forest"]
    rng = {r["feature"]: r for r in S["range"]}
    near = S["nearest"]
    best_ext = k["best_ext"]
    ext_rank = ex.sort_values("AARD_%")
    cons = sorted(S["consensus"], key=lambda r: -r["overall_mean_normalised_importance"])
    top_feats = [c.get("index", c.get("feature")) for c in cons]
    FN = {"T": "temperature", "P": "pressure", "rho": "CO₂ density", "MW": "molecular weight", "Tm": "melting point",
          "dD": "δD", "dP": "δP", "dH": "δH"}
    pi_best = pi.loc[best]
    fixed = S.get("fixed", True)

    def u(m, df, key, fmt):
        return fmt.format(df.loc[m, key])

    def bias_txt(b):
        if abs(b) < 0.15:
            return f"nearly unbiased (mean bias {b:+.2f} log units)"
        return (f"but over-predicts on average by a factor of about {10 ** b:.1f} (bias {b:+.2f} log units)" if b > 0 else
                f"but under-predicts on average by a factor of about {10 ** -b:.1f} (bias {b:+.2f} log units)")

    def dir_txt(m, df):
        b = df.loc[m, "Bias_log"]
        return "over-predicts" if b > 0.15 else ("under-predicts" if b < -0.15 else "is nearly unbiased")

    def rv(feat):
        r = rng[feat]
        return r["external_min"], r["train_min"], r["train_max"]
    mw_e, _, mw_max = rv("Molecular weight")
    tm_e, tm_min, tm_max = rv("Melting point (K)")
    dd_e, _, dd_max = rv("Hansen dD")
    dp_e, dp_min, _ = rv("Hansen dP")
    dh_e, _, dh_max = rv("Hansen dH")

    N = {}
    N["lede"] = (
        f"Thirteen regression models (CatBoost, AdaBoost, Random Forest and ten others) plus a top-3 ensemble were "
        f"trained on the revised dataset (Sheet1 of <code>results_10mey_dataset_revised.xlsx</code>) to predict mole-fraction solubility from T, P, CO₂ density, "
        f"molecular weight, melting point and the three Hansen parameters. They were then used to predict the "
        f"experimental isotherms of a compound they had never seen: Everolimus (the “predict” sheet). The models interpolate very "
        f"well within known compounds. Predicting a new compound is much harder, and this external compound also lies "
        f"outside the training range in molecular weight and δ<sub>H</sub>.")

    N["findings"] = f"""
<ul>
  <li><b>Interpolation is excellent.</b> On a random 20% hold-out, {e(k['best_ho'])} reaches R² = {k['ho_best_r2']:.3f} on log₁₀(y)
  (AARD {k['ho_best_aard']:.1f}%). CatBoost: R² {u('CatBoost', ho, 'R2_log', '{:.3f}')}, AARD {u('CatBoost', ho, 'AARD_%', '{:.1f}')}%;
  AdaBoost: R² {u('AdaBoost', ho, 'R2_log', '{:.3f}')}, AARD {u('AdaBoost', ho, 'AARD_%', '{:.1f}')}%;
  Random Forest: R² {u('Random Forest', ho, 'R2_log', '{:.3f}')}, AARD {u('Random Forest', ho, 'AARD_%', '{:.1f}')}%.
  These are the numbers usually reported in papers. The test rows come from compounds the model has already seen, so the
  scores measure interpolation along isotherms.</li>
  <li><b>Generalising to a new compound is the real difficulty.</b> When each of the {S['n_compounds']} compounds is held out in turn
  (leave-one-compound-out, LOCO), the best model ({e(best)}) gets R² = {k['lo_best_r2']:.2f} and AARD = {k['lo_best_aard']:.0f}%.
  Most of the error is a constant offset for the whole held-out compound: the isotherm shape is captured, the absolute level is not.</li>
  <li><b>Everolimus (external compound).</b> The closest predictions come from {e(best_ext)} (RMSE {k['ex_best_rmse']:.2f} log units, AARD
  {k['ex_best_aard']:.0f}%, {ex.loc[best_ext, 'Within_2x_%']:.0f}% of points within a factor of 2). The model chosen beforehand by LOCO ({e(best)}) gives
  RMSE {k['ex_bestloco_rmse']:.2f}, AARD {k['ex_bestloco_aard']:.0f}%. Requested models: CatBoost RMSE {u('CatBoost', ex, 'RMSE_log', '{:.2f}')}
  (AARD {u('CatBoost', ex, 'AARD_%', '{:.0f}')}%), AdaBoost {u('AdaBoost', ex, 'RMSE_log', '{:.2f}')} ({u('AdaBoost', ex, 'AARD_%', '{:.0f}')}%), Random Forest
  {u('Random Forest', ex, 'RMSE_log', '{:.2f}')} ({u('Random Forest', ex, 'AARD_%', '{:.0f}')}%). Most other tree models are biased for this compound,
  and SVR and linear regression extrapolate far beyond physical values. %%GROUPED%%</li>
  <li><b>Everolimus lies outside the training data.</b> Its molecular weight ({mw_e:.1f} vs max {mw_max:.0f}), δ<sub>H</sub>
  ({dh_e:.1f} vs max {dh_max:.1f}) and δ<sub>D</sub> ({dd_e:.2f} vs max {dd_max:.2f}) are beyond every training compound, and its leverage is far above the
  warning limit h* (Williams plot). Tree models cannot extrapolate, so for these inputs they behave as if the compound were the
  nearest training compound at the edge of the range.</li>
  <li><b>What drives solubility.</b> In consensus over four importance methods the ranking is
  {', '.join(FN.get(f, f) for f in top_feats[:4])} …; the state variables (density, pressure, temperature) explain the
  isotherm shape, while the solute descriptors set the level for each compound. With only 16 compounds, the solute descriptors mostly act as a fingerprint that tells compounds apart, not as transferable physics.</li>
  <li><b>All models were trained on the revised data.</b> The errors found in the data audit (Esomeprazole entered in g/L instead of mole fraction with shifted
  T/P labels and four missing points, a Montelukast row with another compound's Hansen parameters, typos in the Letrozole melting point
  and two molecular weights) were corrected in
  <code>results_10mey_dataset_revised.xlsx</code> at Bu Ratna's request (details in <a href="#data">Data</a>).</li>
</ul>"""

    N["data"] = f"""
<p><b>Training set:</b> Sheet1 of the revised workbook <code>{e(S.get('data_file', 'results_10mey_dataset_revised.xlsx'))}</code>, {S['n_train']} rows, {S['n_compounds']} compounds, T = 308–348 K, P = 120–360 bar, y = {S['train_y_range'][0]:.2e} to
{S['train_y_range'][1]:.2e} (mole fraction). Compound names were taken from the <code>results1</code> sheet by matching the Hansen parameters.
<b>External set:</b> “predict” sheet, {S['n_ext']} rows (4 isotherms, 308–338 K, 120–270 bar), y = {S['ext_y_range'][0]:.2e} to {S['ext_y_range'][1]:.2e}.
The compound is Everolimus (C₅₃H₈₃NO₁₄): MW {mw_e:.2f} g/mol and T<sub>m</sub> {tm_e:.0f} K from Bu Ratna's corrected sheet of
30 November 2026. The earlier sheet carried paclitaxel's MW (853.91) and T<sub>m</sub> (489.15 K); the solubility values did not change.</p>
<p><b>Inputs (8):</b> T (K), P (bar), CO₂ density ρ (kg/m³), molecular weight MW (g/mol), melting point T<sub>m</sub> (K), and the Hansen solubility
parameters δ<sub>D</sub>, δ<sub>P</sub>, δ<sub>H</sub> (MPa<sup>½</sup>). <b>Target:</b> log₁₀(y). All metrics are reported on the log scale and, after
back-transforming, on the mole-fraction scale (AARD = mean |y<sub>pred</sub> − y<sub>exp</sub>| / y<sub>exp</sub> × 100, the usual metric in scCO₂ solubility work).</p>"""

    N["corrections"] = """
<div class="tbl"><table><thead><tr><th>Compound (Excel rows)</th><th>What was wrong</th><th>Correction in the revised workbook</th><th>Confidence</th></tr></thead><tbody>
<tr><td>Esomeprazole (85–104)</td><td>T/P labels shifted: 6-pressure isotherms typed as 5 pressures per temperature. Each row's CO₂ density matches the Span–Wagner EOS (NIST) at a different T, P</td><td>T and P re-assigned from the density</td><td>High</td></tr>
<tr><td>Esomeprazole (85–104)</td><td>The solubility column held S in g/L × 10⁻⁵, not mole fraction (true y is 14–37 times larger). Converting the published mole fractions with the sheet's densities reproduces every sheet value within 1%</td><td>Published mole fractions (1.11×10⁻⁵ to 9.10×10⁻⁴) from Sodeifian et al., J. Supercrit. Fluids 154 (2019) 104606</td><td>High</td></tr>
<tr><td>Esomeprazole (104)</td><td>Row is 338.2 K/150 bar (S = 0.57 g/L), but carried the 180-bar density</td><td>P = 150 bar, ρ = 553.24 kg/m³</td><td>High</td></tr>
<tr><td>Esomeprazole (new rows 105–108)</td><td>Four 338.2 K points (180, 210, 240, 270 bar) missing from the sheet</td><td>Added from the same publication; densities from the Span–Wagner EOS</td><td>High</td></tr>
<tr><td>Esomeprazole (85–108)</td><td>T<sub>m</sub> 527 K matches no form of the compound</td><td>428.15 K, the value used with this dataset in the scCO₂ literature (Bahrami et al., Sci. Rep. 2025)</td><td>Medium</td></tr>
<tr><td>Montelukast (280)</td><td>Hansen parameters of Sulfabenzamide (fill-down error)</td><td>Montelukast's δ<sub>D</sub>, δ<sub>P</sub>, δ<sub>H</sub></td><td>High</td></tr>
<tr><td>Letrozole (50–69)</td><td>T<sub>m</sub> 657.3 K; literature 181–185 °C</td><td>457.3 K (184.15 °C)</td><td>High</td></tr>
<tr><td>Fludrocortisone acetate (105–132)</td><td>MW 442.9 (digits swapped)</td><td>422.49 g/mol (C₂₃H₃₁FO₆)</td><td>High</td></tr>
<tr><td>Ketoconazole (133–160)</td><td>MW rounded to 531.0</td><td>531.43 g/mol</td><td>High</td></tr>
<tr><td>Lenalidomide (197–224)</td><td>T<sub>m</sub> 560.8 K, 19–23 K above every literature value (265–269 °C)</td><td>540.15 K (267 °C)</td><td>Medium</td></tr>
<tr><td>All sheets</td><td>CO₂ densities came from mixed sources (some rounded to integers, up to 1% off)</td><td>All densities recomputed with the Span–Wagner equation (NIST) at each row's T and P, 2 decimals</td><td>High</td></tr>
<tr><td>Several compounds</td><td>Molecular weights rounded inconsistently (e.g. 392.5, 586.2, 287.359)</td><td>2 decimals from the molecular formula (392.46, 586.19, 287.36 …)</td><td>High</td></tr>
<tr><td>Imatinib mesylate, Sorafenib tosylate</td><td>Solubilities with 10–11 digits from a unit conversion</td><td>Rounded to 4 significant figures</td><td>High</td></tr>
<tr><td>Everolimus, predict sheet (2–25)</td><td>MW 853.91 g/mol and T<sub>m</sub> 489.15 K were paclitaxel's values</td><td>MW 958.22 g/mol (C₅₃H₈₃NO₁₄) and T<sub>m</sub> 381 K from Bu Ratna's corrected sheet (30 Nov 2026); solubilities unchanged</td><td>High</td></tr>
<tr><td>Layout</td><td>Pressure and Hansen δP both headed “P”; trailing spaces; no compound column; misspelled or missing labels in the data sheet</td><td>Headers with units, a Compound column in Sheet1, one correct label per block in the data sheet</td><td>–</td></tr>
</tbody></table></div>
<p class="note">Reviewed but not changed, because the correct value depends on which solid form was measured: the melting points
of Metoprolol (375 K) and Fludrocortisone acetate (483.4 K), and the Hansen parameters of Imatinib mesylate and Sorafenib tosylate
(computed for the free base while MW and T<sub>m</sub> are the salt's).</p>"""

    N["eda"] = """
<p>Solubility rises with CO₂ density and pressure on every isotherm. Most compounds show the familiar crossover pressure
(roughly 150–250 bar): below it, raising the temperature lowers solubility because density falls, and above it the higher solute
vapour pressure wins. The external compound, Everolimus, shows the same pattern. T, P and ρ are strongly collinear (ρ is a function of T and P),
which is why their VIFs are high. This does not hurt tree models, but it spreads importance across the three state variables. The
five solute descriptors are constant within a compound, so with 16 compounds the models effectively see only 16 distinct points in
descriptor space. That is the root cause of the weak new-compound generalisation reported below.</p>"""

    N["methods"] = f"""
<ol>
<li><b>Models (13):</b> CatBoost, AdaBoost (decision-tree base learner), Random Forest, Extra Trees, Gradient Boosting (scikit-learn),
XGBoost, LightGBM, Decision Tree, Support Vector Regression (RBF), k-Nearest Neighbours, Gaussian Process Regression (ARD kernel),
Multilayer Perceptron (ANN) and multiple linear regression as a baseline. Scale-sensitive models (SVR, KNN, GPR, MLP, MLR) use
standardised inputs, and SVR and MLP also use a standardised target. An <b>ensemble</b> averages the log-predictions of the three
models with the lowest LOCO RMSE ({', '.join(e(m) for m in top3)}).</li>
<li><b>Hyper-parameter tuning:</b> Optuna (TPE sampler, seed 42), 40–60 trials per model (6 for GPR, whose kernel parameters are
fitted by maximum likelihood). The default configuration was always evaluated first. The objective was the mean RMSE of log₁₀(y) over
random 5-fold CV on the 80% training split, the usual practice. A second, complete run tuned on <i>compound-grouped</i> folds instead
(whole compounds held out) is compared in its own section.</li>
<li><b>Validation, four views:</b>
 (A) random 80/20 hold-out stratified on log₁₀(y) ({S['n_holdout_train']} / {S['n_holdout_test']} rows);
 (B) repeated random 5-fold CV (3 repeats, 15 folds) on all data, with a Friedman test and Holm-corrected Wilcoxon tests;
 (C) leave-one-compound-out (LOCO, {S['n_compounds']} folds), the closest analogue of predicting a new drug;
 (D) external validation: each model refit on all {S['n_train']} rows predicts the {S['n_ext']} “predict” rows.
 The best model was chosen by LOCO RMSE, so the external data played no part in model selection.</li>
<li><b>Feature importance:</b> native importance (impurity, gain, CatBoost PredictionValuesChange); permutation importance on the
hold-out test set (30 shuffles); SHAP (exact TreeExplainer for tree models, permutation explainer for the others), with dependence
and interaction values; partial-dependence and ICE curves; drop-column importance (retrain without each input, LOCO); and
feature-group ablation. A consensus ranking averages the normalised importances over methods and models.</li>
<li><b>Uncertainty and domain:</b> split-conformal 90% / 95% prediction intervals from the LOCO residuals; applicability domain via
training ranges, leverage (Williams plot, h* = 3(p+1)/n = {S['h_star']:.3f}) and nearest-compound distance.</li>
</ol>"""

    # ---------------- results prose: every number below is computed from this run's results
    import pandas as pd
    R_MODELS = [m for m in ho.index if m != ens]
    fac = lambda bias: 10 ** abs(bias)
    gp = "Gaussian Process"
    hs = ho.drop(index=[ens]).sort_values("RMSE_log")
    hb, hb2 = hs.index[0], hs.index[1]
    boost = ["XGBoost", "CatBoost", "LightGBM", "Gradient Boosting"]
    br2, baard = ho.loc[boost, "R2_log"], ho.loc[boost, "AARD_%"]
    N["holdout"] = f"""
<p>{S['n_holdout_test']} randomly chosen rows were held out, stratified on log₁₀(y). Every compound appears in both training and test
data, so this measures how well each model fills in an isotherm it has partly seen. The best are {e(hb)} (R² = {ho.loc[hb, 'R2_log']:.3f},
AARD = {ho.loc[hb, 'AARD_%']:.1f}%) and {e(hb2)} (R² = {ho.loc[hb2, 'R2_log']:.3f}, AARD = {ho.loc[hb2, 'AARD_%']:.1f}%). The gradient-boosting family
(XGBoost, CatBoost, LightGBM, Gradient Boosting) reaches R² {br2.min():.3f}–{br2.max():.3f} and AARD {baard.min():.0f}–{baard.max():.0f}%. Random Forest
(R² {ho.loc['Random Forest', 'R2_log']:.3f}, AARD {ho.loc['Random Forest', 'AARD_%']:.0f}%) and AdaBoost (R² {ho.loc['AdaBoost', 'R2_log']:.3f},
AARD {ho.loc['AdaBoost', 'AARD_%']:.0f}%) are a step behind; their averaged, piecewise-constant predictions are coarser along an isotherm.
Linear regression fails (R² = {ho.loc['Linear (MLR)', 'R2_log']:.2f}), which confirms the relationship is strongly non-linear.</p>"""

    rr = rcv.sort_values("RMSE_log_mean")
    rb = S["rcv_best"]
    N["cv"] = f"""
<p>Over 15 random folds the ranking is stable. The Friedman test rejects equal performance (χ² = {S['friedman']['chi2']:.0f},
p = {S['friedman']['p']:.1e}). {e(rb)} has the best average rank (R² = {rcv.loc[rb, 'R2_log_mean']:.3f} ± {rcv.loc[rb, 'R2_log_std']:.3f},
AARD = {rcv.loc[rb, 'AARD_%_mean']:.1f}%), and the Holm-corrected Wilcoxon tests show it is significantly better than every other model
(sheet <code>Stats_tests</code>). Next by mean RMSE come {', '.join(e(m) for m in rr.index[1:5] if m != rb)}. CatBoost reaches
R² = {rcv.loc['CatBoost', 'R2_log_mean']:.3f} and AARD = {rcv.loc['CatBoost', 'AARD_%_mean']:.1f}%. For new T–P conditions of a compound that is
already in the dataset, the Gaussian Process or CatBoost is the model to use.</p>"""

    grp = pd.DataFrame(S["group"])
    so = grp[grp.feature_set == "State only (T, P, ρ)"]
    trees = ["CatBoost", "AdaBoost", "Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost", "LightGBM", "Decision Tree"]
    pcb = pd.DataFrame(S["per_comp_best"])
    under = pcb.nsmallest(2, "Bias_log")
    over = pcb.nlargest(3, "Bias_log")
    good = pcb.nsmallest(3, "AARD_%")
    N["loco"] = f"""
<p>Here each compound is removed completely, the model is trained on the other {S['n_compounds'] - 1}, and the removed compound is
predicted. This is the same task as predicting the external compound. <b>Every model has a negative pooled R²</b> (best {e(best)}:
R² = {lo.loc[best, 'R2_log']:.2f}, RMSE = {lo.loc[best, 'RMSE_log']:.2f} log units, only {lo.loc[best, 'Within_2x_%']:.0f}% of points within a factor of 2).
The models therefore predict a new compound's solubility level worse than the dataset's average log-solubility would. The
feature-group ablation shows the same thing: a model given <i>only</i> T, P and ρ, with no compound information, reaches LOCO RMSE
{so.RMSE_log.min():.2f}–{so.RMSE_log.max():.2f}, better than any tree model given all eight inputs ({lo.loc[trees, 'RMSE_log'].min():.2f}–{lo.loc[trees, 'RMSE_log'].max():.2f}).</p>
<p>The per-compound table shows the error is mostly a <b>constant offset</b> (the “Bias” column) rather than a wrong isotherm shape.
Compounds at the extremes of the solubility range are pulled toward the middle. {e(under.compound.iloc[0])} and {e(under.compound.iloc[1])}
are under-predicted by factors of about {fac(under.Bias_log.iloc[0]):.0f} and {fac(under.Bias_log.iloc[1]):.0f}, while
{', '.join(e(c) for c in over.compound)} are over-predicted by factors of {fac(over.Bias_log.min()):.0f}–{fac(over.Bias_log.max()):.0f}.
Compounds with typical solubility levels ({', '.join(e(c) for c in good.compound)}) are predicted within
{good['AARD_%'].min():.0f}–{good['AARD_%'].max():.0f}%. With {S['n_compounds']} compounds, the models cannot learn a transferable link between
MW, T<sub>m</sub>, δ<sub>D</sub>, δ<sub>P</sub>, δ<sub>H</sub> and the solubility level; they learn which compound is which. AARD is capped
at 100% for under-prediction but unbounded for over-prediction, so RMSE on the log scale is the fairer error measure here.</p>"""

    exs = ex.drop(index=[ens]).sort_values("RMSE_log")
    bE = exs.index[0]
    overs = [m for m in ["Extra Trees", "XGBoost", "Gradient Boosting", "Random Forest", "LightGBM", "Decision Tree"]
             if ex.loc[m, "Bias_log"] > 0.2]
    unders = [m for m in ["AdaBoost", "KNN", "Extra Trees", "Random Forest", "LightGBM"] if ex.loc[m, "Bias_log"] < -0.2]
    min_aard = ex.drop(index=[ens])["AARD_%"].idxmin()
    so_ext = so.ext_RMSE_log
    N["external"] = f"""
<p>Each model was refit on all {S['n_train']} rows and asked to predict the {S['n_ext']} points of the “predict” sheet.
<b>{e(bE)}</b> gives the closest predictions: RMSE {ex.loc[bE, 'RMSE_log']:.2f} log units, R² {ex.loc[bE, 'R2_log']:.2f},
{ex.loc[bE, 'Within_2x_%']:.0f}% of points within a factor of 2 and AARD {ex.loc[bE, 'AARD_%']:.0f}%, {bias_txt(ex.loc[bE, 'Bias_log'])}.
The top-3 ensemble gives RMSE {ex.loc[ens, 'RMSE_log']:.2f} (AARD {ex.loc[ens, 'AARD_%']:.0f}%).</p>
<p>The other tree models are biased for this compound. {', '.join(f"{e(m)} (×{fac(ex.loc[m, 'Bias_log']):.1f})" for m in overs)}
over-predict the whole isotherm set{(', while ' + ' and '.join(f"{e(m)} (÷{fac(ex.loc[m, 'Bias_log']):.1f})" for m in unders) + (' under-predicts it' if len(unders) == 1 else ' under-predict it')) if unders else ''}.
{e(min_aard)} has the lowest AARD ({ex.loc[min_aard, 'AARD_%']:.0f}%) even so, because AARD cannot exceed 100% for under-prediction; RMSE on
the log scale ranks the models more fairly. The Gaussian Process, best at interpolation, reaches RMSE {ex.loc[gp, 'RMSE_log']:.2f}
(AARD {ex.loc[gp, 'AARD_%']:.0f}%). SVR and linear regression extrapolate badly (over-prediction by factors of about
{fac(ex.loc['SVR', 'Bias_log']):.0f} and {fac(ex.loc['Linear (MLR)', 'Bias_log']):.0f}), because their fitted functions keep growing beyond the training
MW and δ<sub>H</sub>, while trees stay bounded by the training data. Strong cross-validation scores did not predict external performance.</p>
<div class="callout info"><p><b>How to read the external result.</b> Everolimus's solubility (mean log₁₀y = {k['ext_mean_ly']:.2f}) is
close to the training average ({k['train_mean_ly']:.2f}). A state-only model that ignores the compound entirely scores external
RMSE {so_ext.min():.2f}–{so_ext.max():.2f} (feature-group table), {'better than' if so_ext.max() < ex.loc[bE, 'RMSE_log'] else 'comparable to'} the best full model ({ex.loc[bE, 'RMSE_log']:.2f}):
the solute descriptors, all outside the training range for Everolimus, add error instead of information. The external numbers therefore
reflect this compound having a typical solubility level more than a proven ability to predict new drugs. The 90%
conformal intervals derived from LOCO (about ±{pi.loc[best, 'PI90_halfwidth_log10']:.1f} log units for {e(best)}, a factor of
~{pi.loc[best, 'PI90_factor']:.0f}) are the honest uncertainty for a new compound; {pi.loc[best, 'external_coverage_PI90_%']:.0f}% of the 24 points fall inside them.</p></div>"""

    es = pd.DataFrame(S["ext_shap_best"]).T
    N["external2"] = f"""
<p>The SHAP decomposition shows why. For every focus model the external compound's high molecular weight <i>raises</i> the predicted
solubility (+{es['MW'].min():.2f} to +{es['MW'].max():.2f} log units). That is physically backwards: solubility in scCO₂ generally falls with
molecular size. It happens because the only training compound with MW above 600 is Sorafenib tosylate (637), which is also the most
soluble compound in the set, so the trees learn that very high MW means high solubility. Its δ<sub>D</sub>, above every training compound,
also raises the prediction (+{es['dD'].min():.2f} to +{es['dD'].max():.2f}). {(f"Its low melting point ({tm_e:.0f} K) raises it too (+{es['Tm'].min():.2f} to +{es['Tm'].max():.2f}), the physically expected direction: a lower melting point means a weaker solid lattice." if es['Tm'].min() > 0 else (f"Its melting point lowers it ({es['Tm'].min():.2f} to {es['Tm'].max():.2f})." if es['Tm'].max() < 0 else f"Its melting point changes it by {es['Tm'].min():+.2f} to {es['Tm'].max():+.2f}, depending on the model."))}</p>"""

    bG = None
    if G is not None:
        hoG = pd.DataFrame(G["holdout_test"]).set_index("model")
        loG = pd.DataFrame(G["loco"]).set_index("model")
        exG = pd.DataFrame(G["external"]).set_index("model")
        bG = exG.drop(index=[ens], errors="ignore")["RMSE_log"].idxmin()
        ho_lo = hoG.drop(index=[ens, "Linear (MLR)"], errors="ignore")["R2_log"]
        improved = [m for m in exG.index if m != ens and m in ex.index and exG.loc[m, "RMSE_log"] < ex.loc[m, "RMSE_log"]]
        worst_ho = ho_lo.idxmin()
        chg = "; ".join(f"{e(m)} {ex.loc[m, 'RMSE_log']:.2f} → {exG.loc[m, 'RMSE_log']:.2f}"
                        for m in ["CatBoost", "AdaBoost", "Random Forest", "Extra Trees"])
        N["tuning_cmp"] = f"""
<p>The main analysis tunes hyper-parameters on random folds, which is standard practice. Because the real goal is a new compound, the
whole pipeline was repeated with hyper-parameters tuned on <b>compound-grouped</b> folds (<code>./run.sh --tuning group</code>, results in
<code>results_group_tuned/</code>), so each tuning fold held out whole compounds.</p>
<ul>
<li><b>Everolimus (external compound):</b> grouped tuning improves the prediction for {len(improved)} of {len(R_MODELS)} models. The best is
<b>{e(bG)}</b>: RMSE {exG.loc[bG, 'RMSE_log']:.2f} log units, R² {exG.loc[bG, 'R2_log']:.2f}, AARD {exG.loc[bG, 'AARD_%']:.0f}%,
{exG.loc[bG, 'Within_2x_%']:.0f}% of points within a factor of 2 and a bias of {exG.loc[bG, 'Bias_log']:+.2f}, while it keeps a hold-out R² of
{hoG.loc[bG, 'R2_log']:.3f}. External RMSE of the requested models, standard → grouped: {chg}.</li>
<li><b>Leave-one-compound-out:</b> best RMSE {loG['RMSE_log'].min():.2f} ({e(loG['RMSE_log'].idxmin())}) against {lo['RMSE_log'].min():.2f}
in the main analysis; {e(bG)} itself has {loG.loc[bG, 'RMSE_log']:.2f}. The state-only baseline ({so.RMSE_log.min():.2f}) is still better, so grouped
tuning does not make the models reliably better at new compounds in general.</li>
<li><b>Interpolation:</b> hold-out R² ranges {ho_lo.min():.2f}–{ho_lo.max():.2f} (lowest: {e(worst_ho)}), against
{ho.drop(index=[ens, 'Linear (MLR)'])['R2_log'].min():.2f}–{ho.drop(index=[ens, 'Linear (MLR)'])['R2_log'].max():.2f} in the main analysis.</li>
</ul>
<p>In short, grouped-tuned {e(bG)} is the best predictor of this particular compound and still interpolates well, but the
leave-one-compound-out test says the gain may not carry over to other new drugs. Report it together with that caveat; the standard models
remain the reference for interpolation.</p>"""
    else:
        N["tuning_cmp"] = "<p>Group-tuned results not available.</p>"

    fs = pd.DataFrame(S["fi_shap"])
    share = fs / fs.sum()
    tr_share = share[[m for m in trees if m in share]].loc["P"]
    not_top = [m for m in trees if m in share and share[m].idxmax() != "P"]
    tsh = share[[m for m in trees if m in share]]
    p_beats = bool((tsh.loc["P"] > tsh.loc["T"] + tsh.loc["rho"]).all())
    drop = pd.DataFrame(S["drop"])
    dpiv = drop.pivot(index="key", columns="model", values="delta_RMSE_log")
    helps = [FN.get(f, f) for f in dpiv.index if (dpiv.loc[f] < 0).all()]
    hurts = dpiv.max(1).sort_values(ascending=False)
    mi = k["mi"]
    inter = k["inter"]
    N["importance"] = f"""
<p>Importance was measured four ways on every applicable model and then averaged (table and consensus figure). Read the results in
two layers.</p>
<ul>
<li><b>Within a compound (isotherm shape):</b> pressure is by far the most important state variable: it carries
{tr_share.min() * 100:.0f}–{tr_share.max() * 100:.0f}% of total mean |SHAP| in every tree model{', more than temperature and density together' if p_beats else ''}.
{(', '.join(e(m) for m in not_top) + ' rank a solute descriptor above it, ' + str(len(not_top)) + ' of ' + str(len(tr_share)) + ' tree models. ') if not_top else ''}CO₂ density and temperature carry
less individually because T, P and ρ overlap (VIF {min(mi['VIF'][:3]):.0f}–{max(mi['VIF'][:3]):.0f}) and the trees split the credit between them. The SHAP
plots show the expected physics: solubility rises with P and ρ, and the low-density 120-bar points carry the largest negative contributions.</li>
<li><b>Between compounds (solubility level):</b> the five solute descriptors have high mutual information with log₁₀y
({min(mi['MI'][3:]):.2f}–{max(mi['MI'][3:]):.2f} nats) but almost no linear correlation (|r| ≤ {max(abs(v) for v in mi['r'][3:]):.2f}). They act as a
<i>compound fingerprint</i>. Removing {' or '.join(helps) if helps else 'any single descriptor'} {'improves' if helps else 'changes'} LOCO for every focus model, so
{'these add' if len(helps) > 1 else 'it adds'} noise when predicting a new compound; removing {FN.get(hurts.index[0], hurts.index[0])} hurts most
(+{hurts.iloc[0]:.2f} RMSE for at least one model).</li>
</ul>
<p>Consensus ranking (standard models): {', '.join(FN.get(f, f) for f in top_feats)}. In the SHAP interaction values ({e(S['inter_model'])}) the
main effects dominate (diagonal, up to {inter['main_max']:.2f} for {inter['main_arg']}). Pairwise interactions are small (≤ {inter['off_max']:.2f}); the largest
are {inter['top_pairs']}.</p>"""

    sets = ["State only (T, P, ρ)", "Solute only (MW, Tm, δD, δP, δH)", "State + MW + Tm", "State + Hansen (δD, δP, δH)",
            "All 8 features"]
    best_set = {m: grp[grp.model == m].set_index("feature_set").loc[sets, "ext_RMSE_log"].idxmin() for m in focus}
    worst_set = {m: grp[grp.model == m].set_index("feature_set").loc[sets, "ext_RMSE_log"].idxmax() for m in focus}
    sl = grp[grp.feature_set == "State only (T, P, ρ)"].set_index("model")
    sh_ = grp[grp.feature_set == "State + Hansen (δD, δP, δH)"].set_index("model")
    N["ablation"] = f"""
<p>Each focus model was retrained with groups of inputs removed and scored both by LOCO and on the external compound:</p>
<ul>
<li><b>State only (T, P, ρ)</b> gives the lowest LOCO error for every model ({sl.RMSE_log.min():.2f}–{sl.RMSE_log.max():.2f}). Without
compound information the model predicts the “average drug” isotherm, and that beats trying to identify the compound.</li>
<li>On the external compound the best input set is: {'; '.join(f"{e(m)}: {e(best_set[m])} (RMSE {grp[(grp.model == m) & (grp.feature_set == best_set[m])].ext_RMSE_log.iloc[0]:.2f})" for m in focus)}.
With the Hansen parameters added to T, P and ρ, Random Forest reaches RMSE {sh_.loc['Random Forest', 'ext_RMSE_log']:.2f} (AARD {sh_.loc['Random Forest', 'ext_AARD_%']:.0f}%) and
CatBoost {sh_.loc['CatBoost', 'ext_RMSE_log']:.2f} (AARD {sh_.loc['CatBoost', 'ext_AARD_%']:.0f}%).</li>
<li>The worst sets contain MW and T<sub>m</sub> ({'; '.join(f"{e(m)}: {e(worst_set[m])}" for m in focus)}). MW is the input on which the external
compound extrapolates furthest.</li>
</ul>
<p>Practical consequence: for compounds outside the training range, a reduced model (T, P, ρ, optionally with δ<sub>D</sub>, δ<sub>P</sub>,
δ<sub>H</sub>) is more robust than the full 8-input model.</p>"""

    N["diagnostics"] = """
<p>Hold-out residuals are centred on zero with no trend against the predicted value; the Q–Q plots show heavier tails than a normal
distribution, from a handful of large test errors. LOCO residuals are much wider and grouped by compound (right-hand panels): each
compound's residuals sit together, away from zero, which is the offset effect described above. The learning curves show the same split.
Under random folds the validation error keeps falling as data are added, so more T–P points per compound help. Under compound-grouped
folds it stays near 1 log unit, so more points for the same compounds will not help; only <i>more compounds</i> will.</p>"""

    N["domain"] = f"""
<p>Everolimus is outside the training domain in three of the five solute descriptors: molecular weight {mw_e:.1f} (training
max {mw_max:.1f}, +{100 * (mw_e / mw_max - 1):.0f}%), δ<sub>H</sub> {dh_e:.2f} (max {dh_max:.2f}, +{100 * (dh_e / dh_max - 1):.0f}%) and δ<sub>D</sub> {dd_e:.2f} (max {dd_max:.2f});
δ<sub>P</sub> sits just below the training minimum. Its melting point ({tm_e:.0f} K) is inside the training range ({tm_min:.0f}–{tm_max:.0f} K), near the low end.
Its leverage ({S['lev_ext_min']:.2f}–{S['lev_ext_max']:.2f}) is about {S['lev_ext_min'] / S['h_star']:.0f} times the warning limit h* = {S['h_star']:.3f}; the highest
training leverage is {S['lev_train_max']:.3f}. In descriptor space its nearest training compounds are {e(near[0]['compound'])} and
{e(near[1]['compound'])}, but even these are about {near[0]['distance_to_external (std. units)']:.0f} standard units away. Every prediction for this compound is an
extrapolation; tree models treat it as if it sat at the edge of the training range (flat partial dependence beyond the training maximum).</p>"""

    N["conclusions"] = f"""
<ol>
<li><b>Interpolation within known drugs:</b> use the Gaussian Process (repeated-CV R² {rcv.loc[gp, 'R2_log_mean']:.3f}, AARD
{rcv.loc[gp, 'AARD_%_mean']:.0f}%) or CatBoost (R² {rcv.loc['CatBoost', 'R2_log_mean']:.3f}, AARD {rcv.loc['CatBoost', 'AARD_%_mean']:.0f}%). Both are
significantly better than Random Forest and AdaBoost for this task.</li>
<li><b>Everolimus (external compound):</b> {e(bE)} predicts it best (RMSE {ex.loc[bE, 'RMSE_log']:.2f} log units, {ex.loc[bE, 'Within_2x_%']:.0f}% of points within a
factor of 2, AARD {ex.loc[bE, 'AARD_%']:.0f}%), {bias_txt(ex.loc[bE, 'Bias_log'])}. {(f"Random Forest (AARD {ex.loc['Random Forest', 'AARD_%']:.0f}%) and AdaBoost (AARD {ex.loc['AdaBoost', 'AARD_%']:.0f}%) both " + ('over-predict' if ex.loc['AdaBoost', 'Bias_log'] > 0 else 'under-predict') + " it.") if dir_txt('Random Forest', ex) == dir_txt('AdaBoost', ex) else f"Random Forest (AARD {ex.loc['Random Forest', 'AARD_%']:.0f}%) {dir_txt('Random Forest', ex)} and AdaBoost (AARD {ex.loc['AdaBoost', 'AARD_%']:.0f}%) {dir_txt('AdaBoost', ex)}."}{(f" Models using only T, P and ρ predict it better than the full models (RMSE {so_ext.min():.2f}–{so_ext.max():.2f})." if so_ext.max() < ex.loc[bE, 'RMSE_log'] else "")} Avoid SVR and linear regression for compounds outside the training
range: they extrapolate far beyond physical values.{(' With compound-grouped tuning, ' + e(bG) + ' predicts it better still (RMSE ' + f"{exG.loc[bG, 'RMSE_log']:.2f}" + ', AARD ' + f"{exG.loc[bG, 'AARD_%']:.0f}" + '%, ' + f"{exG.loc[bG, 'Within_2x_%']:.0f}" + '% within a factor of 2).') if bG else ''}</li>
<li><b>Be careful with the claim of generalisation.</b> LOCO shows that, with {S['n_compounds']} compounds, the descriptors do not reliably
transfer to a new drug (pooled R² &lt; 0). The external result relies partly on Everolimus having an average solubility level.
Report the LOCO results and the conformal intervals (factor ~{pi.loc[best, 'PI90_factor']:.0f}) next to the external AARD.</li>
<li><b>Most useful next steps:</b> (a) add more compounds, especially high-MW and high-δ<sub>H</sub> drugs, to widen the domain;
(b) add physically motivated features such as sublimation pressure, molar volume, or the Chrastil/Bartle terms (ln ρ, 1/T);
(c) for a new compound, combine the ML prediction with one or two measured points (for example fitting the Chrastil constant), which
removes most of the offset error that dominates LOCO; (d) for out-of-range compounds, use a reduced input set (T, P, ρ, optionally with
the Hansen parameters).</li>
<li><b>Remaining data questions:</b> the melting points of Metoprolol and Fludrocortisone acetate, and Hansen parameters
recomputed for the salt forms of Imatinib mesylate and Sorafenib tosylate.</li>
</ol>"""

    N["findings"] = N["findings"].replace("%%GROUPED%%", (
        f"With hyper-parameters tuned on compound-grouped folds, {e(bG)} does better still: RMSE {exG.loc[bG, 'RMSE_log']:.2f}, "
        f"AARD {exG.loc[bG, 'AARD_%']:.0f}%, {exG.loc[bG, 'Within_2x_%']:.0f}% of points within a factor of 2 (see "
        f'<a href="#tuning">Tuning strategies</a>).') if bG else "")
    N["files"] = """
<ul>
<li><code>ML_analysis/results/ML_results.xlsx</code>: every table (cleaned data, corrections, statistics, hyper-parameters, metrics for
all four validation views, per-compound LOCO errors, external predictions with ARD per point and 90% intervals, all feature-importance
tables, SHAP values, applicability domain, row-level predictions).</li>
<li><code>results_10mey_dataset_revised.xlsx</code> (next to the original file): the corrected dataset used for every model. Edited
cells are yellow with the original value in a comment, added rows are green, and the <code>Change_log</code> sheet lists every change.
The original <code>results_10mey_dataset.xls</code> is unchanged.</li>
<li><code>ML_analysis/results/figures/</code> and <code>results/figures_paper/</code>: all figures as 300-dpi PNG.</li>
<li><code>ML_analysis/results/semi_empirical_correlations.xlsx</code>: the six density-based correlations fitted to every compound
(parameters, AARD, external-compound predictions).</li>
<li><code>ML_analysis/results_group_tuned/</code>: the complete second run with compound-grouped tuning.</li>
<li>Scripts in <code>ML_analysis/</code>: <code>make_revised_excel.py</code> builds the revised workbook; <code>run.sh</code> /
<code>run_ml.py</code> run the pipeline (<code>--tuning group</code> for the second run); <code>paper_figures.py</code> draws the
figures that follow Sodeifian et al. (2026); <code>make_report.py</code> rebuilds this report. <code>requirements.txt</code> lists the packages.</li>
</ul>"""
    return N

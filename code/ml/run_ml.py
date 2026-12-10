#!/usr/bin/env python
"""
Machine-learning prediction of drug solubility in supercritical CO2.

Training data : sheet "Sheet1"  of ../../S1_solubility_data/results_10mey_dataset_revised.xlsx  (cleaned dataset)
External data : sheet "predict" of the same workbook (a compound that is NOT in Sheet1)

Inputs  (8): T (K), P (bar), CO2 density (kg/m3), molecular weight, melting point (K),
             Hansen solubility parameters dD, dP, dH (MPa^0.5)
Target     : log10(solubility, mole fraction)  -> converted back to mole fraction for reporting

Pipeline
  1. Load + data-quality checks (+ fix of one copy/fill-down error, reported in Data_flags)
  2. EDA: distributions, isotherms, correlations, mutual information, VIF, applicability domain
  3. Hyper-parameter tuning (Optuna/TPE) for 13 models, objective = compound-grouped 5-fold CV RMSE
  4. Validation: (A) random 80/20 hold-out, (B) repeated 5x3 random K-fold, (C) leave-one-compound-out
  5. External validation on the 'predict' sheet (models refit on all of Sheet1)
  6. Feature importance: native, permutation, SHAP (+interactions), PDP/ICE, drop-column, group ablation
  7. Diagnostics: parity, residuals, learning curves, Williams plot, conformal prediction intervals
  8. Everything written to results/ML_results.xlsx and results/figures/*.png
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import joblib
import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.feature_selection import mutual_info_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, RationalQuadratic, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, RepeatedKFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

# --------------------------------------------------------------------------------------------
# Paths & constants
# --------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "S1_solubility_data" / "results_10mey_dataset_revised.xlsx"  # revised by make_revised_excel.py
OUT = HERE / "results"
FIG = OUT / "figures"
CACHE = OUT / "cache"
SEED = 42
N_JOBS = max(1, (os.cpu_count() or 4))

FEATURES = ["T", "P", "rho", "MW", "Tm", "dD", "dP", "dH"]
STATE = ["T", "P", "rho"]
SOLUTE = ["MW", "Tm", "dD", "dP", "dH"]
FLABEL = {"T": "T (K)", "P": "P (bar)", "rho": "ρ CO₂ (kg/m³)", "MW": "MW (g/mol)", "Tm": "Tm (K)",
          "dD": "δD (MPa½)", "dP": "δP (MPa½)", "dH": "δH (MPa½)"}
FSHORT = {"T": "T", "P": "P", "rho": "ρ", "MW": "MW", "Tm": "Tm", "dD": "δD", "dP": "δP", "dH": "δH"}
FEXCEL = {"T": "T (K)", "P": "P (bar)", "rho": "CO2 density (kg/m3)", "MW": "Molecular weight",
          "Tm": "Melting point (K)", "dD": "Hansen dD", "dP": "Hansen dP", "dH": "Hansen dH"}

MODELS = ["CatBoost", "AdaBoost", "Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost",
          "LightGBM", "Decision Tree", "SVR", "KNN", "Gaussian Process", "MLP (ANN)", "Linear (MLR)"]
USER_MODELS = ["CatBoost", "AdaBoost", "Random Forest"]
TREE_SHAP = ["CatBoost", "Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost", "LightGBM",
             "Decision Tree"]
NATIVE_FI = ["CatBoost", "AdaBoost", "Random Forest", "Extra Trees", "Gradient Boosting", "XGBoost",
             "LightGBM", "Decision Tree"]
ENSEMBLE = "Ensemble (top-3 mean)"
N_TRIALS = {"CatBoost": 40, "AdaBoost": 50, "Random Forest": 40, "Extra Trees": 40, "Gradient Boosting": 50,
            "XGBoost": 50, "LightGBM": 50, "Decision Tree": 40, "SVR": 60, "KNN": 40, "Gaussian Process": 6,
            "MLP (ANN)": 40, "Linear (MLR)": 1}
MLP_LAYERS = {"32": (32,), "64": (64,), "128": (128,), "32-32": (32, 32), "64-32": (64, 32),
              "64-64": (64, 64), "128-64": (128, 64)}
LOG2 = np.log10(2.0)
FIX_DATA = True  # set False with --keep-raw to model Sheet1 exactly as provided
TUNING = "random"  # tuning objective, set from --tuning

# --------------------------------------------------------------------------------------------
# Visual style (validated reference palette; see dataviz skill)
# --------------------------------------------------------------------------------------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
RED, GRAYBAR, LIGHTBLUE = "#e34948", "#cfcdc6", "#b7d3f6"
T_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]  # 308 -> 348 K (ordinal, validated)
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#f0efec", "#ef9d9c", "#b83232"])
SHAPCMAP = LinearSegmentedColormap.from_list("shapc", [BLUE, "#a9a7a0", RED])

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


def t_color(T):
    return T_RAMP[int(np.clip(round((float(T) - 308.0) / 10.0), 0, 4))]


def savefig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"   figure: {name}.png")


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def metrics(lt, lp):
    """lt/lp are log10(mole fraction). Report on both the log scale and the original scale."""
    lt, lp = np.asarray(lt, float), np.asarray(lp, float)
    yt, yp = 10 ** lt, 10 ** lp
    ard = np.abs(yp - yt) / yt * 100
    out = {"R2_log": r2_score(lt, lp) if len(lt) > 1 else np.nan, "RMSE_log": rmse(lt, lp),
           "MAE_log": float(mean_absolute_error(lt, lp)), "Bias_log": float(np.mean(lp - lt)),
           "R2": r2_score(yt, yp) if len(lt) > 1 else np.nan, "RMSE": rmse(yt, yp),
           "MAE": float(mean_absolute_error(yt, yp)), "AARD_%": float(ard.mean()),
           "MedARD_%": float(np.median(ard)), "MaxARD_%": float(ard.max()),
           "Within_2x_%": float(100 * np.mean(np.abs(lp - lt) <= LOG2 + 1e-12))}
    return {k: float(v) for k, v in out.items()}


# --------------------------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------------------------
COLS = ["T", "P", "y", "MW", "Tm", "rho", "dD", "dP", "dH"]  # column order in Sheet1 / predict
EXT_NAME = "Everolimus"  # compound of the predict sheet (confirmed by Bu Ratna, 30 Nov 2026)


def load_data():
    raw = pd.read_excel(DATA, sheet_name="Sheet1")
    df = raw.iloc[:, :9].copy()
    df.columns = COLS
    df.insert(0, "excel_row", np.arange(len(df)) + 2)
    df = df.dropna(subset=["T", "P", "y"]).reset_index(drop=True)

    ref = pd.read_excel(DATA, sheet_name="results1")
    ref = ref.dropna(subset=["molweight"])[["Compound", "molweight", "D", "P", "H"]].reset_index(drop=True)

    flags, notes = [], []
    df["cid"] = df.groupby(["MW", "Tm"], sort=False).ngroup()
    for cid, g in df.groupby("cid"):
        H = g[["dD", "dP", "dH"]].values
        med = np.median(H, axis=0)
        bad = g.index[np.abs(H - med).max(1) > 1e-3]
        good_row = g.index[np.abs(H - med).max(1) <= 1e-3][0]
        for i in bad:
            old = tuple(float(v) for v in np.round(df.loc[i, ["dD", "dP", "dH"]].astype(float).values, 4))
            new = tuple(float(v) for v in np.round(df.loc[good_row, ["dD", "dP", "dH"]].astype(float).values, 4))
            flags.append({"Excel row (Sheet1)": int(df.at[i, "excel_row"]),
                          "Issue": (f"Hansen (dD, dP, dH) = {old} differs from the other {len(g) - 1} rows of the "
                                    f"same compound (MW = {g.MW.iloc[0]}, Tm = {g.Tm.iloc[0]}), which all have {new}. "
                                    f"The values belong to the next compound in the sheet (fill-down error)."),
                          "Action": f"Corrected to {new} before modelling" if FIX_DATA else "Kept as is (--keep-raw)"})
            if FIX_DATA:
                df.loc[i, ["dD", "dP", "dH"]] = df.loc[good_row, ["dD", "dP", "dH"]].values

    # ---- CO2 density consistency check against the Span-Wagner EOS (CoolProp) ----
    dens_check = None
    try:
        from CoolProp.CoolProp import PropsSI
        eos = lambda T, P: PropsSI("D", "T", float(T), "P", float(P) * 1e5, "CO2")
        df["rho_eos"] = [eos(t, p) for t, p in zip(df["T"], df["P"])]
        df["rho_dev_%"] = (df.rho - df.rho_eos) / df.rho_eos * 100
        for i in df.index[df["rho_dev_%"].abs() > 3]:
            g = df[df.cid == df.at[i, "cid"]]
            Ts = sorted(set(g["T"]))
            Ps = sorted(set(g["P"]) | set(np.arange(120, 361, 30.0)))
            cand = [(abs(eos(t, pp) - df.at[i, "rho"]) / df.at[i, "rho"], t, pp) for t in Ts for pp in Ps]
            err, t_new, p_new = min(cand)
            t_old, p_old = df.at[i, "T"], df.at[i, "P"]
            ok = err < 0.005
            flags.append({"Excel row (Sheet1)": int(df.at[i, "excel_row"]),
                          "Issue": (f"CO2 density {df.at[i, 'rho']:.2f} kg/m3 is inconsistent with the stated "
                                    f"T = {t_old} K, P = {p_old} bar (EOS gives {df.at[i, 'rho_eos']:.2f}; "
                                    f"deviation {df.at[i, 'rho_dev_%']:+.1f}%). "
                                    + (f"The density matches T = {t_new} K, P = {p_new:g} bar exactly "
                                       f"(within {err * 100:.2f}%), i.e. the T/P labels of this block are shifted."
                                       if ok else "No matching (T, P) found.")),
                          "Action": (f"T, P corrected to {t_new} K, {p_new:g} bar" if (ok and FIX_DATA)
                                     else "Kept as is" + (" (--keep-raw)" if ok else ""))})
            if ok and FIX_DATA:
                df.at[i, "T"], df.at[i, "P"] = t_new, p_new
        df["rho_eos_after"] = [eos(t, p) for t, p in zip(df["T"], df["P"])]
        dens_check = df[["excel_row", "T", "P", "rho", "rho_eos", "rho_dev_%"]].copy()
        dens_check["rho_dev_after_fix_%"] = (df.rho - df.rho_eos_after) / df.rho_eos_after * 100
        df = df.drop(columns=["rho_eos", "rho_dev_%", "rho_eos_after"])
    except ImportError:
        print("    CoolProp not installed - density consistency check skipped")

    names = {}
    for cid, g in df.groupby("cid"):
        h = g[["dD", "dP", "dH"]].iloc[0].astype(float).values
        d = np.abs(ref[["D", "P", "H"]].values - h).sum(1)
        j = int(d.argmin())
        nm = ref.Compound.iloc[j] if d[j] < 1e-3 else f"Compound {cid + 1}"
        nm = nm[0].upper() + nm[1:]
        names[cid] = nm
        mw, mw_ref = float(g.MW.iloc[0]), float(ref.molweight.iloc[j])
        if abs(mw - mw_ref) / mw_ref > 0.02:
            notes.append({"Compound": nm, "MW in Sheet1": mw, "MW in results1": round(mw_ref, 2),
                          "Comment": ("salt form used in Sheet1 (free base in results1) - consistent"
                                      if mw > 1.15 * mw_ref else
                                      "possible typo in Sheet1 (please check); value kept as is")})
    df["compound"] = df.cid.map(names)
    df["ly"] = np.log10(df.y.astype(float))

    ext = pd.read_excel(DATA, sheet_name="predict").iloc[:, :9].copy()
    ext.columns = COLS
    ext.insert(0, "excel_row", np.arange(len(ext)) + 2)
    ext = ext.dropna(subset=["T", "P", "y"]).reset_index(drop=True)
    ext["compound"] = EXT_NAME
    ext["ly"] = np.log10(ext.y.astype(float))
    for c in FEATURES:
        df[c] = df[c].astype(float)
        ext[c] = ext[c].astype(float)
    df = df.sort_values(["cid", "T", "P"], kind="stable").reset_index(drop=True)
    return df, ext, pd.DataFrame(flags), pd.DataFrame(notes), dens_check


# --------------------------------------------------------------------------------------------
# 2. Models & search spaces
# --------------------------------------------------------------------------------------------
def build(name, p):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    if name == "CatBoost":
        return CatBoostRegressor(iterations=p["iterations"], depth=p["depth"], learning_rate=p["learning_rate"],
                                 l2_leaf_reg=p["l2_leaf_reg"], random_strength=p["random_strength"],
                                 bagging_temperature=p["bagging_temperature"], loss_function="RMSE",
                                 random_seed=SEED, verbose=0, thread_count=1, allow_writing_files=False)
    if name == "AdaBoost":
        return AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                            random_state=SEED),
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], loss=p["loss"], random_state=SEED)
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                     min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                     random_state=SEED, n_jobs=1)
    if name == "Extra Trees":
        return ExtraTreesRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                   min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                   random_state=SEED, n_jobs=1)
    if name == "Gradient Boosting":
        return GradientBoostingRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                         max_depth=p["max_depth"], subsample=p["subsample"],
                                         min_samples_leaf=p["min_samples_leaf"], random_state=SEED)
    if name == "XGBoost":
        return XGBRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                            max_depth=p["max_depth"], subsample=p["subsample"],
                            colsample_bytree=p["colsample_bytree"], min_child_weight=p["min_child_weight"],
                            reg_lambda=p["reg_lambda"], reg_alpha=p["reg_alpha"], random_state=SEED, n_jobs=1,
                            verbosity=0)
    if name == "LightGBM":
        return LGBMRegressor(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                             num_leaves=p["num_leaves"], max_depth=p["max_depth"],
                             min_child_samples=p["min_child_samples"], subsample=p["subsample"], subsample_freq=1,
                             colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"],
                             importance_type="gain", random_state=SEED, n_jobs=1, verbose=-1)
    if name == "Decision Tree":
        return DecisionTreeRegressor(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                     random_state=SEED)
    if name == "SVR":
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), SVR(C=p["C"], gamma=p["gamma"], epsilon=p["epsilon"])),
            transformer=StandardScaler())
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=p["n_neighbors"],
                                                                   weights=p["weights"], p=p["p"]))
    if name == "Gaussian Process":
        n = len(FEATURES)
        base = {"Matern-1.5": Matern(np.ones(n), (1e-2, 1e3), nu=1.5),
                "Matern-2.5": Matern(np.ones(n), (1e-2, 1e3), nu=2.5),
                "RBF": RBF(np.ones(n), (1e-2, 1e3)),
                "RationalQuadratic": RationalQuadratic()}[p["kernel"]]
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(1e-2, (1e-6, 1.0))
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                                                        n_restarts_optimizer=2,
                                                                        random_state=SEED))
    if name == "MLP (ANN)":
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=MLP_LAYERS[p["hidden"]], activation=p["activation"], alpha=p["alpha"],
                learning_rate_init=p["learning_rate_init"], solver=p["solver"], max_iter=2000,
                random_state=SEED)),
            transformer=StandardScaler())
    if name == "Linear (MLR)":
        return make_pipeline(StandardScaler(), LinearRegression())
    raise ValueError(name)


def suggest(name, t):
    if name == "CatBoost":
        return {"iterations": t.suggest_int("iterations", 200, 1200, step=100),
                "depth": t.suggest_int("depth", 3, 8),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 0.5, 30, log=True),
                "random_strength": t.suggest_float("random_strength", 0.0, 5.0),
                "bagging_temperature": t.suggest_float("bagging_temperature", 0.0, 2.0)}
    if name == "AdaBoost":
        return {"n_estimators": t.suggest_int("n_estimators", 50, 600, step=50),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 2.0, log=True),
                "loss": t.suggest_categorical("loss", ["linear", "square", "exponential"]),
                "max_depth": t.suggest_int("max_depth", 2, 10),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10)}
    if name in ("Random Forest", "Extra Trees"):
        return {"n_estimators": t.suggest_int("n_estimators", 100, 800, step=100),
                "max_depth": t.suggest_categorical("max_depth", [None, 4, 6, 8, 10, 15, 20]),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
                "max_features": t.suggest_float("max_features", 0.3, 1.0)}
    if name == "Gradient Boosting":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 1000, step=100),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": t.suggest_int("max_depth", 2, 8),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10)}
    if name == "XGBoost":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 1000, step=100),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": t.suggest_int("max_depth", 2, 8),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": t.suggest_float("min_child_weight", 1.0, 10.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "reg_alpha": t.suggest_float("reg_alpha", 1e-4, 1.0, log=True)}
    if name == "LightGBM":
        return {"n_estimators": t.suggest_int("n_estimators", 100, 1000, step=100),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": t.suggest_int("num_leaves", 4, 64),
                "max_depth": t.suggest_categorical("max_depth", [-1, 3, 4, 6, 8]),
                "min_child_samples": t.suggest_int("min_child_samples", 3, 40),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10.0, log=True)}
    if name == "Decision Tree":
        return {"max_depth": t.suggest_int("max_depth", 2, 20),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 15)}
    if name == "SVR":
        return {"C": t.suggest_float("C", 0.1, 1000, log=True),
                "gamma": t.suggest_float("gamma", 1e-3, 10, log=True),
                "epsilon": t.suggest_float("epsilon", 0.005, 0.5, log=True)}
    if name == "KNN":
        return {"n_neighbors": t.suggest_int("n_neighbors", 1, 30),
                "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
                "p": t.suggest_categorical("p", [1, 2])}
    if name == "Gaussian Process":
        return {"kernel": t.suggest_categorical("kernel", ["Matern-1.5", "Matern-2.5", "RBF", "RationalQuadratic"])}
    if name == "MLP (ANN)":
        return {"hidden": t.suggest_categorical("hidden", list(MLP_LAYERS)),
                "activation": t.suggest_categorical("activation", ["relu", "tanh"]),
                "alpha": t.suggest_float("alpha", 1e-5, 1.0, log=True),
                "learning_rate_init": t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
                "solver": t.suggest_categorical("solver", ["lbfgs", "adam"])}
    return {}


DEFAULT_START = {
    "CatBoost": {"iterations": 1000, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "random_strength": 1.0,
                 "bagging_temperature": 1.0},
    "AdaBoost": {"n_estimators": 300, "learning_rate": 0.1, "loss": "linear", "max_depth": 6, "min_samples_leaf": 1},
    "Random Forest": {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "Extra Trees": {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
    "Gradient Boosting": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8,
                          "min_samples_leaf": 1},
    "XGBoost": {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8,
                "colsample_bytree": 0.8, "min_child_weight": 1.0, "reg_lambda": 1.0, "reg_alpha": 1e-3},
    "LightGBM": {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 15, "max_depth": -1,
                 "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    "Decision Tree": {"max_depth": 8, "min_samples_leaf": 2},
    "SVR": {"C": 10.0, "gamma": 0.1, "epsilon": 0.05},
    "KNN": {"n_neighbors": 5, "weights": "distance", "p": 2},
    "Gaussian Process": {"kernel": "Matern-2.5"},
    "MLP (ANN)": {"hidden": "64-32", "activation": "tanh", "alpha": 1e-3, "learning_rate_init": 1e-3,
                  "solver": "lbfgs"},
}


def cv_rmse(name, p, X, y, splits):
    errs = []
    for a, b in splits:
        m = build(name, p).fit(X.iloc[a], y[a])
        errs.append(rmse(y[b], m.predict(X.iloc[b])))
    return float(np.mean(errs))


def tune_one(name, X, y, groups, n_trials, scheme="random"):
    import optuna
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if scheme == "group":
        splits = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups))
    else:
        splits = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y))
    t0 = time.time()
    if name == "Linear (MLR)":
        s = cv_rmse(name, {}, X, y, splits)
        return name, {}, s, [s], time.time() - t0
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=min(10, n_trials)))
    if name in DEFAULT_START:
        study.enqueue_trial(DEFAULT_START[name])
    study.optimize(lambda t: cv_rmse(name, suggest(name, t), X, y, splits), n_trials=n_trials,
                   catch=(Exception,))
    hist = [t.value for t in study.trials if t.value is not None]
    return name, dict(study.best_params), float(study.best_value), hist, time.time() - t0


# --------------------------------------------------------------------------------------------
# 3. Evaluation of one model (runs in a worker process)
# --------------------------------------------------------------------------------------------
def evaluate_one(name, p, X, y, groups, idx_tr, idx_te, Xext):
    warnings.filterwarnings("ignore")
    r = {"name": name}
    # (A) hold-out
    m = build(name, p).fit(X.iloc[idx_tr], y[idx_tr])
    r["pred_train"], r["pred_test"] = m.predict(X.iloc[idx_tr]), m.predict(X.iloc[idx_te])
    r["perm_mean"], r["perm_std"] = perm_importance(m, X.iloc[idx_te], y[idx_te])
    r["holdout_model"] = m
    # (B) repeated random K-fold
    folds = []
    for k, (a, b) in enumerate(RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(X)):
        mm = build(name, p).fit(X.iloc[a], y[a])
        folds.append({"fold": k, **metrics(y[b], mm.predict(X.iloc[b]))})
    r["rcv"] = folds
    # (C) leave-one-compound-out
    oof, times = np.zeros(len(y)), []
    for a, b in LeaveOneGroupOut().split(X, y, groups):
        t0 = time.time()
        mm = build(name, p).fit(X.iloc[a], y[a])
        times.append(time.time() - t0)
        oof[b] = mm.predict(X.iloc[b])
    r["loco"], r["fit_time_s"] = oof, float(np.mean(times))
    # (D) final model on all data -> external prediction
    t0 = time.time()
    final = build(name, p).fit(X, y)
    r["final_fit_time_s"] = time.time() - t0
    r["final_model"], r["pred_ext"], r["pred_insample"] = final, final.predict(Xext), final.predict(X)
    t0 = time.time()
    final.predict(X)
    r["predict_time_ms"] = (time.time() - t0) * 1000
    return r


def native_importance(name, model):
    if name == "CatBoost":
        v = np.asarray(model.get_feature_importance(), float)
    elif hasattr(model, "feature_importances_"):
        v = np.asarray(model.feature_importances_, float)
    else:
        return None
    v = np.clip(v, 0, None)
    return v / v.sum() if v.sum() > 0 else v


def perm_importance(model, X, y, n_repeats=30):
    """Permutation importance = increase in RMSE(log10) when one column is shuffled."""
    rs = np.random.default_rng(SEED)
    base = rmse(y, model.predict(X))
    imp = np.zeros((X.shape[1], n_repeats))
    for j, c in enumerate(X.columns):
        for k in range(n_repeats):
            Xp = X.copy()
            Xp[c] = rs.permutation(Xp[c].values)
            imp[j, k] = rmse(y, model.predict(Xp)) - base
    return imp.mean(1), imp.std(1)


def my_learning_curve(name, p, X, y, groups, cv, sizes):
    splits = list(cv.split(X, y, groups))
    tr, te, ns = np.zeros((len(sizes), len(splits))), np.zeros((len(sizes), len(splits))), np.zeros(len(sizes))
    rs = np.random.default_rng(SEED)
    for k, (a, b) in enumerate(splits):
        perm = rs.permutation(a)
        for i, s in enumerate(sizes):
            n = max(10, int(round(s * len(a))))
            sub = perm[:n]
            m = build(name, p).fit(X.iloc[sub], y[sub])
            tr[i, k], te[i, k] = rmse(y[sub], m.predict(X.iloc[sub])), rmse(y[b], m.predict(X.iloc[b]))
            ns[i] += n / len(splits)
    return ns, tr, te


def pd_ice(model, X, f, grid):
    ice = np.empty((len(X), len(grid)))
    for k, v in enumerate(grid):
        Xm = X.copy()
        Xm[f] = v
        ice[:, k] = model.predict(Xm)
    return ice


def pd_2d(model, X, f1, f2, g1, g2):
    Zp = np.empty((len(g1), len(g2)))
    for i, a in enumerate(g1):
        for j, b in enumerate(g2):
            Xm = X.copy()
            Xm[f1], Xm[f2] = a, b
            Zp[i, j] = model.predict(Xm).mean()
    return Zp


def loco_rmse(name, p, X, y, groups, cols, Xext=None, yext=None):
    """LOCO metrics with a feature subset; also refit on all rows and score the external compound."""
    oof = np.zeros(len(y))
    for a, b in LeaveOneGroupOut().split(X, y, groups):
        oof[b] = build(name, p).fit(X.iloc[a][cols], y[a]).predict(X.iloc[b][cols])
    out = metrics(y, oof)
    if Xext is not None:
        pe = build(name, p).fit(X[cols], y).predict(Xext[cols])
        out.update({f"ext_{k}": v for k, v in metrics(yext, pe).items()})
        out["ext_pred"] = pe.tolist()
    return out


def shap_one(name, model, X, Xext):
    import shap
    warnings.filterwarnings("ignore")
    if name in TREE_SHAP:
        try:
            ex = shap.TreeExplainer(model)
            sv, sve = np.asarray(ex.shap_values(X)), np.asarray(ex.shap_values(Xext))
            return name, sv, sve, float(np.ravel(ex.expected_value)[0]), "TreeExplainer (exact)"
        except Exception as e:  # pragma: no cover
            print("   TreeExplainer failed for", name, e)
    f = lambda A: model.predict(pd.DataFrame(np.asarray(A), columns=FEATURES))
    bg = shap.sample(X, 60, random_state=SEED)
    ex = shap.PermutationExplainer(f, shap.maskers.Independent(bg, max_samples=60), seed=SEED)
    e1 = ex(X, max_evals=2 * len(FEATURES) * 8 + 1, silent=True)
    e2 = ex(Xext, max_evals=2 * len(FEATURES) * 8 + 1, silent=True)
    return name, e1.values, e2.values, float(np.mean(e1.base_values)), "PermutationExplainer (60 bg samples)"


# --------------------------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------------------------
def ranked_bars(ax, labels, values, fmt="{:.3f}", highlight=None, lower_better=True, xlabel="", title=""):
    order = np.argsort(values) if lower_better else np.argsort(values)[::-1]
    labels = [labels[i] for i in order][::-1]
    values = np.asarray(values)[order][::-1]
    hi = highlight if highlight is not None else labels[-1]
    colors = [BLUE if l == hi else GRAYBAR for l in labels]
    ax.barh(range(len(values)), values, color=colors, height=0.72, edgecolor="white", linewidth=1.5)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(labels)
    ax.grid(axis="y", visible=False)
    span = (np.nanmax(values) - min(0, np.nanmin(values))) or 1
    for i, v in enumerate(values):
        ax.text(v + 0.01 * span if v >= 0 else 0.01 * span, i, fmt.format(v), va="center", fontsize=7, color=INK2)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(min(0, np.nanmin(values) * 1.1), np.nanmax(values) * 1.15 if np.nanmax(values) > 0 else 0.1)


def parity_axes(ax, lo=-7.6, hi=-2.4):
    xx = np.array([lo, hi])
    ax.fill_between(xx, xx - LOG2, xx + LOG2, color="#f0efec", lw=0, zorder=0)
    ax.plot(xx, xx, color=MUTED, lw=1, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")


def heatmap(ax, M, rows, cols, cmap=SEQ, norm=None, fmt="{:.2f}", vmin=None, vmax=None, fontsize=7):
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto", vmin=None if norm else vmin, vmax=None if norm else vmax)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            rgba = im.cmap(im.norm(v))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fontsize,
                    color="white" if lum < 0.5 else INK)
    return im


def t_legend_handles(temps):
    return [Line2D([0], [0], color=t_color(T), marker="o", lw=2, ms=5, label=f"{int(round(T))} K") for T in temps]


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="few tuning trials (smoke test)")
    ap.add_argument("--retune", action="store_true", help="ignore cached hyper-parameters")
    ap.add_argument("--reeval", action="store_true", help="ignore cached evaluation results")
    ap.add_argument("--keep-raw", action="store_true", help="do not correct the flagged Sheet1 rows")
    ap.add_argument("--data", default=None, help="workbook to use (default: the revised workbook)")
    ap.add_argument("--tuning", choices=["random", "group"], default="random",
                    help="tuning objective: random 5-fold CV (standard) or compound-grouped 5-fold CV")
    args = ap.parse_args()
    global FIX_DATA, OUT, FIG, CACHE, TUNING, DATA
    if args.data:
        DATA = Path(args.data).resolve()
    name = "results" + ("_group_tuned" if args.tuning == "group" else "") + ("_raw_sheet1" if args.keep_raw else "")
    FIX_DATA = not args.keep_raw
    TUNING = args.tuning
    OUT = HERE / name
    FIG, CACHE = OUT / "figures", OUT / "cache"

    for d in (OUT, FIG, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    tag = "_fast" if args.fast else ""

    # ---------------------------------------------------------------- 1. data
    print("[1] Loading data")
    df, ext, flags, mw_notes, dens_check = load_data()
    X, y, groups = df[FEATURES].copy(), df.ly.values, df.compound.values
    Xext, yext = ext[FEATURES].copy(), ext.ly.values
    compounds = list(dict.fromkeys(df.compound))
    print(f"    training rows = {len(df)}, compounds = {len(compounds)}, external rows = {len(ext)}")
    print(flags.to_string() if len(flags) else "    no data flags")

    strat = pd.qcut(y, 10, labels=False)
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=strat)
    idx_tr, idx_te = np.sort(idx_tr), np.sort(idx_te)

    # ---------------------------------------------------------------- 2. EDA tables
    print("[2] EDA")
    desc_cols = FEATURES + ["y", "ly"]
    desc = df[desc_cols].describe().T
    desc["skewness"] = df[desc_cols].skew()
    desc["kurtosis"] = df[desc_cols].kurt()
    desc.insert(0, "variable", [FEXCEL.get(c, {"y": "Solubility (mole fraction)",
                                               "ly": "log10(solubility)"}.get(c)) for c in desc_cols])
    ext_desc = ext[FEATURES + ["y", "ly"]].describe().T
    corr_p = df[FEATURES + ["ly"]].corr("pearson")
    corr_s = df[FEATURES + ["ly"]].corr("spearman")
    mi = mutual_info_regression(X.values, y, random_state=SEED, n_neighbors=5)
    Z = StandardScaler().fit_transform(X.values)
    vif = []
    for j in range(Z.shape[1]):
        o = [k for k in range(Z.shape[1]) if k != j]
        r2 = LinearRegression().fit(Z[:, o], Z[:, j]).score(Z[:, o], Z[:, j])
        vif.append(1 / (1 - r2) if r2 < 1 else np.inf)
    mi_vif = pd.DataFrame({"feature": [FEXCEL[f] for f in FEATURES], "mutual_information": mi,
                           "pearson_r_with_log10y": corr_p.loc[FEATURES, "ly"].values,
                           "spearman_rho_with_log10y": corr_s.loc[FEATURES, "ly"].values, "VIF": vif})

    # applicability domain tables
    rng = []
    for f in FEATURES:
        lo, hi, ev = X[f].min(), X[f].max(), Xext[f]
        span = hi - lo
        above = max(0.0, (ev.max() - hi) / span * 100)
        below = max(0.0, (lo - ev.min()) / span * 100)
        status = "inside training range"
        if above > 0:
            status = f"ABOVE training max by {ev.max() - hi:.3g} ({(ev.max() - hi) / hi * 100:.1f}% of max)"
        if below > 0:
            status = f"BELOW training min by {lo - ev.min():.3g}"
        rng.append({"feature": FEXCEL[f], "train_min": lo, "train_max": hi, "external_min": ev.min(),
                    "external_max": ev.max(), "status": status})
    rng = pd.DataFrame(rng)
    comp = df.groupby("compound", sort=False)[SOLUTE].first()
    mu, sd = comp.mean(), comp.std(ddof=0)
    ext_c = Xext[SOLUTE].iloc[0]
    dist = np.sqrt((((comp - ext_c) / sd) ** 2).sum(1)).sort_values()
    nearest = comp.loc[dist.index].reset_index()
    nearest.insert(1, "distance_to_external (std. units)", dist.values)
    nearest.columns = ["compound", "distance_to_external (std. units)"] + [FEXCEL[c] for c in SOLUTE]
    # leverage (Williams plot)
    sc = StandardScaler().fit(X.values)
    Zc = np.c_[np.ones(len(X)), sc.transform(X.values)]
    Zce = np.c_[np.ones(len(Xext)), sc.transform(Xext.values)]
    G = np.linalg.pinv(Zc.T @ Zc)
    lev = np.einsum("ij,jk,ik->i", Zc, G, Zc)
    lev_ext = np.einsum("ij,jk,ik->i", Zce, G, Zce)
    h_star = 3 * (len(FEATURES) + 1) / len(X)

    # ---------------------------------------------------------------- 3. tuning
    ptune = CACHE / f"tuning{tag}.json"
    if ptune.exists() and not args.retune:
        print("[3] Using cached hyper-parameters", ptune.name)
        tuning = json.loads(ptune.read_text())
    else:
        print(f"[3] Tuning {len(MODELS)} models with Optuna (objective: {args.tuning} 5-fold CV RMSE on the "
              f"training split) ...")
        n_tr = {m: (3 if args.fast else N_TRIALS[m]) for m in MODELS}
        n_tr["Linear (MLR)"] = 1
        order = sorted(MODELS, key=lambda m: -n_tr[m] * (3 if m in ("CatBoost", "MLP (ANN)", "Gaussian Process") else 1))
        res = Parallel(n_jobs=N_JOBS, verbose=0)(
            delayed(tune_one)(m, X.iloc[idx_tr].reset_index(drop=True), y[idx_tr], groups[idx_tr], n_tr[m],
                              args.tuning)
            for m in order)
        tuning = {n: {"params": p, "cv_rmse": s, "history": h, "time_s": t, "n_trials": n_tr[n]}
                  for n, p, s, h, t in res}
        ptune.write_text(json.dumps(tuning, indent=1))
    for m in MODELS:
        print(f"    {m:18s} inner CV RMSE(log10) = {tuning[m]['cv_rmse']:.4f}  ({tuning[m]['n_trials']} "
              f"trials, {tuning[m]['time_s']:.0f}s)")
    params = {m: tuning[m]["params"] for m in MODELS}

    # ---------------------------------------------------------------- 4. evaluation
    peval = CACHE / f"evaluation{tag}.joblib"
    if peval.exists() and not (args.retune or args.reeval):
        print("[4] Using cached evaluation", peval.name)
        ev = joblib.load(peval)
    else:
        print("[4] Hold-out, repeated K-fold, leave-one-compound-out and external prediction ...")
        order = sorted(MODELS, key=lambda m: m not in ("Gaussian Process", "CatBoost", "MLP (ANN)", "AdaBoost"))
        res = Parallel(n_jobs=N_JOBS)(delayed(evaluate_one)(m, params[m], X, y, groups, idx_tr, idx_te, Xext)
                                      for m in order)
        ev = {r["name"]: r for r in res}
        joblib.dump(ev, peval)

    # metrics tables
    rows_ho, rows_loco, rows_ext, rows_rcv, rcv_long = [], [], [], [], []
    for m in MODELS:
        r = ev[m]
        rows_ho.append({"model": m, "set": "train", **metrics(y[idx_tr], r["pred_train"])})
        rows_ho.append({"model": m, "set": "test", **metrics(y[idx_te], r["pred_test"])})
        rows_loco.append({"model": m, **metrics(y, r["loco"])})
        rows_ext.append({"model": m, **metrics(yext, r["pred_ext"])})
        f = pd.DataFrame(r["rcv"])
        rcv_long.append(f.assign(model=m))
        rows_rcv.append({"model": m, **{f"{k}_mean": f[k].mean() for k in ("R2_log", "RMSE_log", "AARD_%", "R2")},
                         **{f"{k}_std": f[k].std() for k in ("R2_log", "RMSE_log", "AARD_%", "R2")}})
    loco_tbl = pd.DataFrame(rows_loco).sort_values("RMSE_log")
    best = loco_tbl.model.iloc[0]
    top3 = list(loco_tbl.model.iloc[:3])
    print(f"    best model by LOCO RMSE(log10): {best};  ensemble members: {top3}")
    ens = {"pred_train": np.mean([ev[m]["pred_train"] for m in top3], 0),
           "pred_test": np.mean([ev[m]["pred_test"] for m in top3], 0),
           "loco": np.mean([ev[m]["loco"] for m in top3], 0),
           "pred_ext": np.mean([ev[m]["pred_ext"] for m in top3], 0)}
    rows_ho += [{"model": ENSEMBLE, "set": "train", **metrics(y[idx_tr], ens["pred_train"])},
                {"model": ENSEMBLE, "set": "test", **metrics(y[idx_te], ens["pred_test"])}]
    rows_loco.append({"model": ENSEMBLE, **metrics(y, ens["loco"])})
    rows_ext.append({"model": ENSEMBLE, **metrics(yext, ens["pred_ext"])})
    ALL = MODELS + [ENSEMBLE]
    P = {m: ev[m] for m in MODELS}
    P[ENSEMBLE] = ens
    ho = pd.DataFrame(rows_ho)
    ho_test = ho[ho.set == "test"].set_index("model")
    ho_train = ho[ho.set == "train"].set_index("model")
    loco = pd.DataFrame(rows_loco).set_index("model")
    exm = pd.DataFrame(rows_ext).set_index("model")
    rcv = pd.DataFrame(rows_rcv).set_index("model")
    rcv_long = pd.concat(rcv_long)

    # conformal 90 % prediction intervals from LOCO residuals (split-conformal on compound level)
    pi_rows = []
    for m in ALL:
        res_abs = np.abs(P[m]["loco"] - y)
        q90 = float(np.quantile(res_abs, 0.9, method="higher"))
        q95 = float(np.quantile(res_abs, 0.95, method="higher"))
        cov90 = float(np.mean(np.abs(P[m]["pred_ext"] - yext) <= q90) * 100)
        cov95 = float(np.mean(np.abs(P[m]["pred_ext"] - yext) <= q95) * 100)
        pi_rows.append({"model": m, "PI90_halfwidth_log10": q90, "PI90_factor": 10 ** q90,
                        "external_coverage_PI90_%": cov90, "PI95_halfwidth_log10": q95,
                        "PI95_factor": 10 ** q95, "external_coverage_PI95_%": cov95})
    pis = pd.DataFrame(pi_rows).set_index("model")

    # statistical comparison (repeated CV)
    piv = rcv_long.pivot(index="fold", columns="model", values="RMSE_log")[MODELS]
    fr_stat, fr_p = stats.friedmanchisquare(*[piv[c].values for c in MODELS])
    avg_rank = piv.rank(axis=1).mean().sort_values()
    rcv_best = avg_rank.index[0]
    wil = []
    for m in MODELS:
        if m == rcv_best:
            continue
        try:
            p = stats.wilcoxon(piv[rcv_best], piv[m]).pvalue
        except ValueError:
            p = 1.0
        wil.append({"comparison": f"{rcv_best} vs {m}", "p_raw": p})
    wil = pd.DataFrame(wil).sort_values("p_raw").reset_index(drop=True)
    k = len(wil)
    wil["p_holm"] = np.minimum(1, np.maximum.accumulate([(k - i) * p for i, p in enumerate(wil.p_raw)]))
    wil["significant_(alpha=0.05)"] = wil.p_holm < 0.05
    stat_tbl = pd.concat([pd.DataFrame({"model": avg_rank.index, "average_rank (1 = best)": avg_rank.values}),
                          pd.DataFrame([{"model": "Friedman chi2", "average_rank (1 = best)": fr_stat},
                                        {"model": "Friedman p-value", "average_rank (1 = best)": fr_p}])])

    # per-compound LOCO
    pc_rows = []
    for m in ALL:
        for c in compounds:
            msk = groups == c
            pc_rows.append({"compound": c, "model": m, "n": int(msk.sum()), **metrics(y[msk], P[m]["loco"][msk])})
    per_comp = pd.DataFrame(pc_rows)

    # ---------------------------------------------------------------- 5. importance
    print("[5] Feature importance")
    fi_native = pd.DataFrame({m: native_importance(m, ev[m]["final_model"]) for m in NATIVE_FI}, index=FEATURES)
    fi_perm = pd.DataFrame({m: ev[m]["perm_mean"] for m in MODELS}, index=FEATURES)
    fi_perm_sd = pd.DataFrame({m: ev[m]["perm_std"] for m in MODELS}, index=FEATURES)

    pshap = CACHE / f"shap{tag}.joblib"
    if pshap.exists() and not (args.retune or args.reeval):
        sh = joblib.load(pshap)
    else:
        print("    SHAP values for all models ...")
        res = Parallel(n_jobs=N_JOBS)(delayed(shap_one)(m, ev[m]["final_model"], X, Xext) for m in MODELS)
        sh = {n: {"sv": a, "sve": b, "base": c, "method": d} for n, a, b, c, d in res}
        joblib.dump(sh, pshap)
    fi_shap = pd.DataFrame({m: np.abs(sh[m]["sv"]).mean(0) for m in MODELS}, index=FEATURES)

    focus = list(dict.fromkeys(USER_MODELS + [best]))
    pextra = CACHE / f"extra{tag}.joblib"
    if pextra.exists() and not (args.retune or args.reeval) and joblib.load(pextra).get("focus") == focus \
            and joblib.load(pextra).get("v") == 2:
        extra = joblib.load(pextra)
    else:
        print(f"    drop-column / feature-group ablation / learning curves for {focus} ...")
        tasks, keys = [], []
        for m in focus:
            tasks.append(delayed(loco_rmse)(m, params[m], X, y, groups, FEATURES, Xext, yext))
            keys.append(("drop", m, "none"))
            for f in FEATURES:
                tasks.append(delayed(loco_rmse)(m, params[m], X, y, groups, [c for c in FEATURES if c != f], Xext, yext))
                keys.append(("drop", m, f))
            for gname, cols in {"State only (T, P, ρ)": STATE, "State + MW + Tm": STATE + ["MW", "Tm"],
                                "State + Hansen (δD, δP, δH)": STATE + ["dD", "dP", "dH"],
                                "Solute only (MW, Tm, δD, δP, δH)": SOLUTE}.items():
                tasks.append(delayed(loco_rmse)(m, params[m], X, y, groups, cols, Xext, yext))
                keys.append(("group", m, gname))
        out = Parallel(n_jobs=N_JOBS)(tasks)
        extra = {"focus": focus, "drop": {}, "group": {}, "v": 2}
        for kk, o in zip(keys, out):
            extra[kk[0]][(kk[1], kk[2])] = o
        # learning curves
        lc_tasks, lc_keys = [], []
        sizes = np.linspace(0.15, 1.0, 8)
        for m in focus:
            for scheme in ("Random 5-fold", "Compound-grouped 5-fold"):
                cv = (KFold(5, shuffle=True, random_state=SEED) if scheme.startswith("Random")
                      else GroupKFold(5, shuffle=True, random_state=SEED))
                lc_tasks.append(delayed(my_learning_curve)(m, params[m], X, y, groups, cv, sizes))
                lc_keys.append((m, scheme))
        lc_out = Parallel(n_jobs=N_JOBS)(lc_tasks)
        extra["lc"] = {k: v for k, v in zip(lc_keys, lc_out)}
        joblib.dump(extra, pextra)

    drop_rows = []
    for m in focus:
        base_r = extra["drop"][(m, "none")]["RMSE_log"]
        for f in FEATURES:
            d = extra["drop"][(m, f)]
            b0 = extra["drop"][(m, "none")]
            drop_rows.append({"model": m, "dropped_feature": FEXCEL[f], "key": f, "LOCO_RMSE_log_all": base_r,
                              "LOCO_RMSE_log_without": d["RMSE_log"], "delta_RMSE_log": d["RMSE_log"] - base_r,
                              "LOCO_AARD_%_without": d["AARD_%"], "External_RMSE_log_all": b0["ext_RMSE_log"],
                              "External_RMSE_log_without": d["ext_RMSE_log"],
                              "External_delta_RMSE_log": d["ext_RMSE_log"] - b0["ext_RMSE_log"],
                              "External_AARD_%_all": b0["ext_AARD_%"], "External_AARD_%_without": d["ext_AARD_%"]})
    drop = pd.DataFrame(drop_rows)
    fi_drop = drop.pivot(index="key", columns="model", values="delta_RMSE_log").loc[FEATURES, focus]
    grp_rows = []
    for m in focus:
        for gname in ["State only (T, P, ρ)", "Solute only (MW, Tm, δD, δP, δH)", "State + MW + Tm",
                      "State + Hansen (δD, δP, δH)"]:
            grp_rows.append({"model": m, "feature_set": gname,
                             **{k_: v_ for k_, v_ in extra["group"][(m, gname)].items() if k_ != "ext_pred"}})
        grp_rows.append({"model": m, "feature_set": "All 8 features",
                         **{k_: v_ for k_, v_ in extra["drop"][(m, "none")].items() if k_ != "ext_pred"}})
    grp = pd.DataFrame(grp_rows)

    # consensus
    def norm(df_):
        d = df_.clip(lower=0)
        return d / d.sum()
    methods = {"Native (impurity/gain)": norm(fi_native), "Permutation (hold-out test)": norm(fi_perm),
               "SHAP mean |value|": norm(fi_shap), "Drop-column (LOCO)": norm(fi_drop)}
    cons = pd.DataFrame({k: v.mean(1) for k, v in methods.items()})
    ranks = pd.DataFrame({k: v.rank(ascending=False).mean(1) for k, v in methods.items()})
    cons["overall_mean_normalised_importance"] = cons.mean(1)
    cons["overall_mean_rank"] = ranks.mean(1)
    cons = cons.sort_values("overall_mean_normalised_importance", ascending=False)

    # SHAP interaction for the best tree model
    iv, inter_model = None, None
    for cand in [m for m in loco_tbl.model if m in TREE_SHAP]:
        pint = CACHE / f"inter{tag}_{cand.replace(' ', '_')}.npy"
        if pint.exists() and not (args.retune or args.reeval):
            iv, inter_model = np.load(pint), cand
            break
        try:
            import shap
            iv = np.asarray(shap.TreeExplainer(ev[cand]["final_model"]).shap_interaction_values(X))
            if iv.ndim != 3:
                raise ValueError("unexpected shape")
            np.save(pint, iv)
            inter_model = cand
            break
        except Exception as e:
            print(f"    SHAP interaction values not available for {cand}: {e}")
    inter_mat = np.abs(iv).mean(0)

    # ---------------------------------------------------------------- 6. figures
    print("[6] Figures")
    make_figures(**locals())

    # ---------------------------------------------------------------- 7. Excel
    print("[7] Excel workbook")
    write_workbook(**locals())

    # ---------------------------------------------------------------- 8. summary for the report
    summary = {"fixed": FIX_DATA, "tuning_cv": args.tuning, "data_file": DATA.name,
        "n_train": int(len(df)), "n_compounds": len(compounds), "n_ext": int(len(ext)), "compounds": compounds,
        "n_holdout_train": int(len(idx_tr)), "n_holdout_test": int(len(idx_te)),
        "best": best, "top3": top3, "inter_model": inter_model, "focus": focus, "rcv_best": rcv_best,
        "friedman": {"chi2": float(fr_stat), "p": float(fr_p)},
        "h_star": float(h_star), "lev_ext_min": float(lev_ext.min()), "lev_ext_max": float(lev_ext.max()),
        "lev_train_max": float(lev.max()),
        "flags": flags.to_dict("records"), "mw_notes": mw_notes.to_dict("records"),
        "range": rng.to_dict("records"), "nearest": nearest.head(5).to_dict("records"),
        "tuning": {m: {"params": tuning[m]["params"], "cv_rmse": tuning[m]["cv_rmse"],
                       "n_trials": tuning[m]["n_trials"]} for m in MODELS},
        "holdout_test": ho_test.reset_index().to_dict("records"),
        "holdout_train": ho_train.reset_index().to_dict("records"),
        "rcv": rcv.reset_index().to_dict("records"), "loco": loco.reset_index().to_dict("records"),
        "external": exm.reset_index().to_dict("records"), "pi": pis.reset_index().to_dict("records"),
        "consensus": cons.reset_index().rename(columns={"index": "feature"}).to_dict("records"),
        "group": grp.to_dict("records"), "drop": drop.to_dict("records"),
        "fi_shap": fi_shap.to_dict(), "fi_perm": fi_perm.to_dict(), "fi_native": fi_native.to_dict(),
        "per_comp_best": per_comp[per_comp.model == best].to_dict("records"),
        "shap_methods": {m: sh[m]["method"] for m in MODELS},
        "ext_shap_best": {m: dict(zip(FEATURES, np.asarray(sh[m]["sve"]).mean(0).tolist())) for m in focus},
        "ext_base": {m: sh[m]["base"] for m in focus},
        "ext_y_range": [float(ext.y.min()), float(ext.y.max())],
        "train_y_range": [float(df.y.min()), float(df.y.max())],
        "runtime_min": (time.time() - T0) / 60,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"Done in {(time.time() - T0) / 60:.1f} min. Results in {OUT}")


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------
def make_figures(df, ext, X, y, groups, Xext, yext, compounds, idx_tr, idx_te, corr_p, corr_s, mi_vif, rng,
                 nearest, lev, lev_ext, h_star, tuning, ev, P, ALL, best, top3, ho_test, ho_train, loco, exm,
                 rcv_long, per_comp, pis, fi_native, fi_perm, fi_perm_sd, fi_shap, sh, focus, drop, fi_drop, grp,
                 extra, methods, cons, inter_model, inter_mat, params, avg_rank, **_):
    temps_all = sorted({int(round(t / 10) * 10 - 2) for t in df["T"]})  # 308..348
    # 01 target distribution
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0))
    axs[0].hist(df.y * 1e5, bins=40, color=BLUE, edgecolor="white", linewidth=0.8)
    axs[0].set_xlabel(r"Solubility y $\times 10^{5}$ (mole fraction)")
    axs[0].set_ylabel("Count")
    axs[0].set_title(f"Raw target: skewness = {df.y.skew():.2f}", loc="left")
    axs[1].hist(df.ly, bins=30, color=BLUE, edgecolor="white", linewidth=0.8, label="Training (Sheet1)")
    axs[1].hist(ext.ly, bins=10, color=ORANGE, edgecolor="white", linewidth=0.8, alpha=0.9,
                label="External (predict sheet)")
    axs[1].set_xlabel("log₁₀ y")
    axs[1].set_title(f"Modelled target: skewness = {df.ly.skew():.2f}", loc="left")
    axs[1].legend(loc="upper left")
    savefig(fig, "01_target_distribution")

    # 02 isotherms for each compound (training + external)
    names = compounds + [EXT_NAME]
    ncol = 6
    nrow = int(np.ceil(len(names) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(13, 2.15 * nrow), sharex=True, sharey=True)
    for ax, c in zip(axs.flat, names):
        d = df[df.compound == c] if c != EXT_NAME else ext
        for T, g in d.groupby(d["T"].round(-1)):
            g = g.sort_values("P")
            ax.plot(g.P, g.y, color=t_color(T), lw=1.4, marker="o", ms=3.2, mec="white", mew=0.6)
        ax.set_yscale("log")
        ax.set_title(c if len(c) < 24 else c[:22] + "…", loc="left", fontsize=8.5,
                     color=ORANGE if c == EXT_NAME else INK)
    for ax in axs.flat[len(names):]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("y (mole fraction)")
    for ax in axs[-1, :]:
        ax.set_xlabel("P (bar)")
    fig.legend(handles=t_legend_handles([308, 318, 328, 338, 348]), loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Experimental solubility isotherms (shared log scale)", y=1.06)
    fig.tight_layout()
    savefig(fig, "02_isotherms_all_compounds")

    # 03 log y vs density
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for T, g in df.groupby(df["T"].round(-1)):
        axs[0].scatter(g.rho, g.ly, s=12, color=t_color(T), edgecolor="white", linewidth=0.4, label=f"{int(T - 2)} K")
    axs[0].set_xlabel(FLABEL["rho"])
    axs[0].set_ylabel("log₁₀ y")
    axs[0].set_title("Training data: solubility rises with CO₂ density", loc="left")
    axs[0].legend(loc="lower right", ncol=2)
    for T, g in ext.groupby(ext["T"].round(-1)):
        axs[1].scatter(g.rho, g.ly, s=16, color=t_color(T), edgecolor="white", linewidth=0.4)
    axs[1].set_xlabel(FLABEL["rho"])
    axs[1].set_title(f"{EXT_NAME} (external)", loc="left")
    savefig(fig, "03_logy_vs_density")

    # 04 correlation heatmaps
    lab = [FSHORT[f] for f in FEATURES] + ["log₁₀y"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, C, t in zip(axs, (corr_p, corr_s), ("Pearson r", "Spearman ρ")):
        im = heatmap(ax, C.values, lab, lab, cmap=DIV, norm=TwoSlopeNorm(0, -1, 1), fmt="{:.2f}", fontsize=6.5)
        ax.set_title(t, loc="left")
    fig.colorbar(im, ax=axs, shrink=0.8, label="correlation")
    savefig(fig, "04_correlation_heatmaps")

    # 05 MI and VIF
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.0))
    labs = [FSHORT[f] for f in FEATURES]
    ranked_bars(axs[0], labs, mi_vif.mutual_information.values, lower_better=False, xlabel="mutual information (nats)",
                title="Mutual information with log₁₀y")
    ranked_bars(axs[1], labs, np.abs(mi_vif.spearman_rho_with_log10y.values), lower_better=False,
                xlabel="|Spearman ρ|", title="Monotonic association with log₁₀y")
    ranked_bars(axs[2], labs, np.minimum(mi_vif.VIF.values, 999), lower_better=False, fmt="{:.1f}",
                xlabel="variance inflation factor", title="Multicollinearity (VIF)")
    axs[2].axvline(10, color=RED, lw=1)
    axs[2].text(10, -0.9, " VIF = 10", color=RED, fontsize=7, va="bottom")
    fig.tight_layout()
    savefig(fig, "05_mutual_information_vif")

    # 06 applicability domain: feature ranges
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    rs = np.random.default_rng(SEED)
    for i, f in enumerate(FEATURES):
        lo, hi = X[f].min(), X[f].max()
        z = (X[f] - lo) / (hi - lo)
        ax.scatter(z, np.full(len(z), i) + rs.uniform(-0.18, 0.18, len(z)), s=6, color=LIGHTBLUE, lw=0)
        ze = (Xext[f] - lo) / (hi - lo)
        ax.scatter(ze, np.full(len(ze), i), s=40, color=ORANGE, edgecolor="white", linewidth=1, zorder=3)
        if ze.max() > 1.0:
            ax.text(ze.max() + 0.04, i, f"{Xext[f].max():.4g} vs max {hi:.4g}", va="center", fontsize=7, color=INK2)
    ax.axvspan(0, 1, color="#f4f8fd", zorder=0)
    ax.axvline(0, color=AXIS, lw=1)
    ax.axvline(1, color=AXIS, lw=1)
    ax.set_yticks(range(len(FEATURES)))
    ax.set_yticklabels([FLABEL[f] for f in FEATURES])
    ax.invert_yaxis()
    ax.set_xlabel("position within the training range (0 = min, 1 = max)")
    ax.set_xlim(-0.1, max(2.4, (Xext.max() - X.min()).div(X.max() - X.min()).max() + 0.9))
    ax.legend(handles=[Line2D([0], [0], marker="o", color=LIGHTBLUE, lw=0, label="Training rows"),
                       Line2D([0], [0], marker="o", color=ORANGE, lw=0, ms=7, label=f"{EXT_NAME} (external)")],
              loc="upper right")
    outside = [FSHORT[f] for f in FEATURES if Xext[f].max() > X[f].max() or Xext[f].min() < X[f].min()]
    ax.set_title("Applicability domain: external compound outside the training range in " + ", ".join(outside),
                 loc="left")
    ax.grid(axis="y", visible=False)
    savefig(fig, "06_applicability_domain_ranges")

    # 07 hold-out comparison
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    ranked_bars(axs[0], ALL, ho_test.loc[ALL, "R2_log"].values, lower_better=False, highlight=None,
                xlabel="R² (log₁₀ y)", title="Hold-out test R² (log scale)")
    ranked_bars(axs[1], ALL, ho_test.loc[ALL, "RMSE_log"].values, xlabel="RMSE (log₁₀ y)",
                title="Hold-out test RMSE (log scale)")
    ranked_bars(axs[2], ALL, ho_test.loc[ALL, "AARD_%"].values, fmt="{:.1f}", xlabel="AARD (%)",
                title="Hold-out test AARD (%)")
    axs[0].set_xlim(min(0, ho_test.loc[ALL, "R2_log"].min()), 1.12)
    fig.suptitle(f"(A) Random 80/20 hold-out — {len(idx_te)} test rows from the same {len(compounds)} compounds", x=0.01,
                 ha="left")
    fig.tight_layout()
    savefig(fig, "07_holdout_model_comparison")

    # 08 parity hold-out (grid)
    def parity_grid(fname, title, getter, label_fn, two=True):
        n = len(ALL)
        nc = 5
        nr = int(np.ceil(n / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(2.75 * nc, 2.85 * nr))
        for ax, m in zip(axs.flat, ALL):
            parity_axes(ax)
            n_off = 0
            for (xx, yy, col, lab, s) in getter(m):
                ax.scatter(xx, yy, s=s, color=col, edgecolor="white", linewidth=0.4, label=lab, zorder=2)
                yy = np.asarray(yy)
                n_off += int(np.sum((yy < -7.6) | (yy > -2.4)))
            ax.set_title(m, loc="left", color=BLUE if m == best else INK)
            ax.text(0.04, 0.96, label_fn(m), transform=ax.transAxes, va="top", fontsize=7, color=INK2)
            if n_off:
                ax.text(0.96, 0.04, f"{n_off} points off-scale", transform=ax.transAxes, ha="right", fontsize=6.5,
                        color=RED)
            ax.set_xticks([-7, -6, -5, -4, -3])
            ax.set_yticks([-7, -6, -5, -4, -3])
        for ax in axs.flat[n:]:
            ax.set_visible(False)
        for ax in axs[:, 0]:
            ax.set_ylabel("predicted log₁₀ y")
        for ax in axs[-1, :]:
            ax.set_xlabel("experimental log₁₀ y")
        if two:
            h, l = axs.flat[0].get_legend_handles_labels()
            fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
        fig.suptitle(title, y=1.03)
        fig.tight_layout()
        savefig(fig, fname)

    parity_grid("08_parity_holdout_all_models",
                "(A) Hold-out parity plots — grey band = within a factor of 2",
                lambda m: [(y[idx_tr], P[m]["pred_train"], LIGHTBLUE, "train (80%)", 7),
                           (y[idx_te], P[m]["pred_test"], ORANGE, "test (20%)", 12)],
                lambda m: f"test R² = {ho_test.loc[m, 'R2_log']:.3f}\ntest AARD = {ho_test.loc[m, 'AARD_%']:.1f}%")

    # 09 repeated CV boxplot
    order = avg_rank.index.tolist()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, key, lab in zip(axs, ("RMSE_log", "AARD_%"), ("RMSE (log₁₀ y)", "AARD (%)")):
        data = [rcv_long[rcv_long.model == m][key].values for m in order]
        bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=True,
                        medianprops={"color": INK, "lw": 1.2}, whiskerprops={"color": MUTED},
                        capprops={"color": MUTED}, flierprops={"marker": "o", "ms": 3, "mfc": MUTED, "mec": "none"})
        for patch, m in zip(bp["boxes"], order):
            patch.set_facecolor(BLUE if m == order[0] else GRAYBAR)
            patch.set_edgecolor("white")
        ax.set_yticks(range(1, len(order) + 1))
        ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_title("(B) Repeated random 5-fold CV (3 repeats = 15 folds), sorted by Friedman average rank",
                     loc="left")
    fig.tight_layout()
    savefig(fig, "09_repeated_cv_boxplots")

    # 10 LOCO comparison
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    ranked_bars(axs[0], ALL, loco.loc[ALL, "R2_log"].values, lower_better=False, highlight=best,
                xlabel="R² (log₁₀ y)", title="LOCO R² (log scale)")
    ranked_bars(axs[1], ALL, loco.loc[ALL, "RMSE_log"].values, highlight=best, xlabel="RMSE (log₁₀ y)",
                title="LOCO RMSE (log scale)")
    ranked_bars(axs[2], ALL, loco.loc[ALL, "AARD_%"].values, fmt="{:.0f}", highlight=best, xlabel="AARD (%)",
                title="LOCO AARD (%)")
    fig.suptitle("(C) Leave-one-compound-out: each compound predicted by a model that never saw it", x=0.01,
                 ha="left")
    fig.tight_layout()
    savefig(fig, "10_loco_model_comparison")

    parity_grid("11_parity_loco_all_models",
                "(C) Leave-one-compound-out parity plots — grey band = within a factor of 2",
                lambda m: [(y, P[m]["loco"], BLUE, "LOCO prediction", 8)],
                lambda m: f"R² = {loco.loc[m, 'R2_log']:.3f}\nAARD = {loco.loc[m, 'AARD_%']:.0f}%", two=False)

    # 12 per-compound LOCO heatmap
    pv = per_comp.pivot(index="compound", columns="model", values="AARD_%").loc[compounds, ALL]
    fig, ax = plt.subplots(figsize=(12, 6.2))
    im = heatmap(ax, pv.values, compounds, ALL, cmap=SEQ, norm=LogNorm(max(1, np.nanmin(pv.values)),
                                                                       np.nanmax(pv.values)), fmt="{:.0f}",
                 fontsize=6.5)
    fig.colorbar(im, ax=ax, label="AARD (%) — log colour scale", shrink=0.8)
    ax.set_title("(C) LOCO AARD (%) for each held-out compound and model", loc="left")
    savefig(fig, "12_loco_per_compound_heatmap")

    # 13 LOCO isotherms for the best model
    for m in dict.fromkeys([best] + focus):
        nc = 6
        nr = int(np.ceil(len(compounds) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(13, 2.15 * nr), sharex=True, sharey=True)
        for ax, c in zip(axs.flat, compounds):
            msk = groups == c
            d = df[msk].assign(pred=10 ** P[m]["loco"][msk])
            for T, g in d.groupby(d["T"].round(-1)):
                g = g.sort_values("P")
                ax.scatter(g.P, g.y, s=12, color=t_color(T), edgecolor="white", linewidth=0.5, zorder=3)
                ax.plot(g.P, g.pred, color=t_color(T), lw=1.3)
            ax.set_yscale("log")
            aard = per_comp[(per_comp.model == m) & (per_comp.compound == c)]["AARD_%"].iloc[0]
            ax.set_title(f"{c[:20]}  ({aard:.0f}%)", loc="left", fontsize=8)
        for ax in axs.flat[len(compounds):]:
            ax.set_visible(False)
        for ax in axs[:, 0]:
            ax.set_ylabel("y")
        for ax in axs[-1, :]:
            ax.set_xlabel("P (bar)")
        h = t_legend_handles([308, 318, 328, 338, 348]) + [
            Line2D([0], [0], color=INK2, marker="o", lw=0, ms=4, label="experimental"),
            Line2D([0], [0], color=INK2, lw=1.4, label="LOCO prediction")]
        fig.legend(handles=h, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.02))
        fig.suptitle(f"{m}: each compound predicted without its own data (AARD in brackets)", y=1.06)
        fig.tight_layout()
        savefig(fig, f"13_loco_isotherms_{m.replace(' ', '_').replace('(', '').replace(')', '')}")

    # 14 residual diagnostics (best + user models): hold-out test & LOCO residuals
    for m in focus:
        fig, axs = plt.subplots(1, 4, figsize=(14, 3.1))
        r_te = P[m]["pred_test"] - y[idx_te]
        r_tr = P[m]["pred_train"] - y[idx_tr]
        r_lo = P[m]["loco"] - y
        axs[0].scatter(P[m]["pred_train"], r_tr, s=7, color=LIGHTBLUE, label="train", lw=0)
        axs[0].scatter(P[m]["pred_test"], r_te, s=12, color=ORANGE, label="test", edgecolor="white", lw=0.4)
        axs[0].axhline(0, color=MUTED, lw=1)
        axs[0].set_xlabel("predicted log₁₀ y")
        axs[0].set_ylabel("residual (pred − exp, log₁₀)")
        axs[0].set_title("Hold-out residuals", loc="left")
        axs[0].legend()
        axs[1].hist(r_te, bins=20, color=ORANGE, edgecolor="white", density=True, label="hold-out test")
        axs[1].hist(r_lo, bins=30, color=BLUE, edgecolor="white", density=True, alpha=0.55, label="LOCO")
        axs[1].set_xlabel("residual (log₁₀)")
        axs[1].set_title("Residual distributions", loc="left")
        axs[1].legend()
        (osm, osr), (sl, ic, _) = stats.probplot(r_te, dist="norm")
        axs[2].scatter(osm, osr, s=10, color=ORANGE, lw=0)
        axs[2].plot(osm, sl * osm + ic, color=MUTED, lw=1)
        sw = stats.shapiro(r_te)
        axs[2].set_title(f"Normal Q-Q (test), Shapiro p = {sw.pvalue:.3f}", loc="left")
        axs[2].set_xlabel("theoretical quantile")
        axs[2].set_ylabel("ordered residual")
        data = [r_lo[groups == c] for c in compounds]
        bp = axs[3].boxplot(data, vert=False, patch_artist=True, widths=0.6, showfliers=False,
                            medianprops={"color": INK, "lw": 1}, whiskerprops={"color": MUTED},
                            capprops={"color": MUTED})
        for b in bp["boxes"]:
            b.set_facecolor(LIGHTBLUE)
            b.set_edgecolor("white")
        axs[3].axvline(0, color=MUTED, lw=1)
        axs[3].set_yticks(range(1, len(compounds) + 1))
        axs[3].set_yticklabels([c[:18] for c in compounds], fontsize=6.5)
        axs[3].invert_yaxis()
        axs[3].set_xlabel("LOCO residual (log₁₀)")
        axs[3].set_title("LOCO residual per compound", loc="left")
        axs[3].grid(axis="y", visible=False)
        fig.suptitle(f"Residual diagnostics — {m}", x=0.01, ha="left")
        fig.tight_layout()
        savefig(fig, f"14_residuals_{m.replace(' ', '_').replace('(', '').replace(')', '')}")

    # 15 learning curves
    fig, axs = plt.subplots(2, len(focus), figsize=(3.4 * len(focus), 5.6), sharey="row")
    axs = np.atleast_2d(axs)
    for j, m in enumerate(focus):
        for i, scheme in enumerate(("Random 5-fold", "Compound-grouped 5-fold")):
            ax = axs[i, j]
            sz, tr, te = extra["lc"][(m, scheme)][:3]
            for arr, col, lab in ((tr, BLUE, "training"), (te, ORANGE, "validation")):
                mu_, sd_ = arr.mean(1), arr.std(1)
                ax.plot(sz, mu_, color=col, marker="o", ms=3.5, label=lab)
                ax.fill_between(sz, mu_ - sd_, mu_ + sd_, color=col, alpha=0.15, lw=0)
            ax.set_title(f"{m}\n{scheme}", loc="left", fontsize=8.5)
            if j == 0:
                ax.set_ylabel("RMSE (log₁₀ y)")
            if i == 1:
                ax.set_xlabel("training rows")
    axs[0, 0].legend()
    fig.suptitle("Learning curves: random folds (interpolation) vs compound-grouped folds (new compounds)", x=0.01,
                 ha="left")
    fig.tight_layout()
    savefig(fig, "15_learning_curves")

    # 16 Williams plot
    m = best
    s_res = np.std(P[m]["loco"] - y)
    r_std = (P[m]["loco"] - y) / s_res
    r_ext = (P[m]["pred_ext"] - yext) / s_res
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.scatter(lev, r_std, s=10, color=BLUE, lw=0, alpha=0.7, label="Training rows (LOCO residual)")
    ax.scatter(lev_ext, r_ext, s=30, color=ORANGE, edgecolor="white", lw=0.8, label=f"{EXT_NAME} (external)")
    ax.axvline(h_star, color=RED, lw=1)
    ax.text(h_star, ax.get_ylim()[1], f" h* = {h_star:.3f}", color=RED, fontsize=7, va="top")
    for v in (-3, 3):
        ax.axhline(v, color=MUTED, lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("leverage h (log scale)")
    ax.set_ylabel(f"standardised residual ({m})")
    ax.set_title("Williams plot: the external rows have leverage far above h* (extrapolation)", loc="left")
    ax.legend(loc="upper right")
    savefig(fig, "16_williams_plot")

    # 17-19 importance heatmaps across models
    for fname, M, title, cols in (
            ("17_fi_native_heatmap", methods["Native (impurity/gain)"], "Native importance (normalised to 1)",
             NATIVE_FI),
            ("18_fi_permutation_heatmap", methods["Permutation (hold-out test)"],
             "Permutation importance on hold-out test (ΔRMSE, normalised to 1)", MODELS),
            ("19_fi_shap_heatmap", methods["SHAP mean |value|"], "Mean |SHAP| (normalised to 1)", MODELS)):
        fig, ax = plt.subplots(figsize=(1.0 + 0.68 * len(cols), 3.6))
        im = heatmap(ax, M[cols].values, [FLABEL[f] for f in FEATURES], cols, cmap=SEQ, vmin=0,
                     vmax=max(0.5, float(np.nanmax(M[cols].values))), fmt="{:.2f}")
        fig.colorbar(im, ax=ax, shrink=0.8, label="share of total importance")
        ax.set_title(title, loc="left")
        savefig(fig, fname)

    # permutation importance with error bars (user models + best)
    fig, axs = plt.subplots(1, len(focus), figsize=(3.3 * len(focus), 3.0), sharey=True)
    for ax, m in zip(np.atleast_1d(axs), focus):
        v, e = fi_perm[m].values, fi_perm_sd[m].values
        o = np.argsort(v)
        ax.barh(range(len(v)), v[o], xerr=e[o], color=BLUE, height=0.7, edgecolor="white",
                error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
        ax.set_yticks(range(len(v)))
        ax.set_yticklabels([FLABEL[FEATURES[i]] for i in o])
        ax.set_title(m, loc="left")
        ax.set_xlabel("ΔRMSE when permuted")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Permutation importance on the hold-out test set (mean ± sd of 30 repeats)", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "18b_permutation_importance_bars")

    # 20 SHAP beeswarm for focus models
    import shap
    for m in focus:
        fig = plt.figure(figsize=(6.4, 3.8))
        shap.summary_plot(sh[m]["sv"], X.rename(columns=FLABEL), show=False, cmap=SHAPCMAP, plot_size=None,
                          color_bar_label="feature value", max_display=8)
        ax = plt.gca()
        ax.set_title(f"SHAP summary — {m} ({sh[m]['method'].split(' ')[0]})", loc="left", fontsize=9.5)
        ax.set_xlabel("SHAP value (impact on log₁₀ y)")
        savefig(plt.gcf(), f"20_shap_beeswarm_{m.replace(' ', '_').replace('(', '').replace(')', '')}")

    # 21 SHAP dependence plots (best model), coloured by T
    m = best
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.6))
    sv = sh[m]["sv"]
    for ax, j in zip(axs.flat, range(len(FEATURES))):
        f = FEATURES[j]
        sc_ = ax.scatter(X[f], sv[:, j], c=X["T"], cmap=LinearSegmentedColormap.from_list("t", T_RAMP), s=9,
                         lw=0, alpha=0.85)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xlabel(FLABEL[f])
        if j % 4 == 0:
            ax.set_ylabel("SHAP value")
        ax.set_title(f"{FSHORT[f]}  (mean |SHAP| = {np.abs(sv[:, j]).mean():.3f})", loc="left", fontsize=8.5)
        xe = Xext[f].values
        ax.scatter(xe, np.asarray(sh[m]["sve"])[:, j], s=16, color=ORANGE, edgecolor="white", lw=0.6, zorder=3)
    fig.colorbar(sc_, ax=axs, shrink=0.7, label="T (K)")
    fig.suptitle(f"SHAP dependence plots — {m}; colour = temperature, orange = external compound", x=0.01,
                 ha="left")
    savefig(fig, "21_shap_dependence_best")

    # 22 SHAP interaction heatmap
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    M = inter_mat.copy()
    lab = [FSHORT[f] for f in FEATURES]
    im = heatmap(ax, M, lab, lab, cmap=SEQ, fmt="{:.3f}", vmin=0, vmax=float(M.max()), fontsize=6.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label="mean |SHAP interaction value|")
    ax.set_title(f"SHAP interaction values — {inter_model}\n(diagonal = main effect)", loc="left")
    savefig(fig, "22_shap_interaction_heatmap")

    # 23 PDP + ICE (best model)
    model = ev[best]["final_model"]
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.4), sharey=True)
    pdp_store = {}
    for ax, f in zip(axs.flat, FEATURES):
        grid = np.linspace(X[f].min(), max(X[f].max(), Xext[f].max()), 30)
        ice = pd_ice(model, X, f, grid)
        pdp_store[f] = (grid, ice.mean(0))
        sel = np.random.default_rng(SEED).choice(ice.shape[0], 60, replace=False)
        for k in sel:
            ax.plot(grid, ice[k], color=LIGHTBLUE, lw=0.5, alpha=0.6)
        ax.plot(grid, ice.mean(0), color=BLUE, lw=2.2)
        ax.set_xlabel(FLABEL[f])
        lo, hi = X[f].min(), X[f].max()
        if Xext[f].max() > hi:
            ax.axvline(hi, color=ORANGE, lw=1)
            ax.text(hi, ax.get_ylim()[0], " train max", color=ORANGE, fontsize=6.5, rotation=90, va="bottom",
                    ha="right")
    for ax in axs[:, 0]:
        ax.set_ylabel("predicted log₁₀ y")
    fig.legend(handles=[Line2D([0], [0], color=BLUE, lw=2.2, label="partial dependence (average)"),
                        Line2D([0], [0], color=LIGHTBLUE, lw=1, label="ICE (60 individual rows)")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Partial dependence + ICE — {best}", y=1.06)
    fig.tight_layout()
    savefig(fig, "23_pdp_ice_best")

    # 24 2-D PDP
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, pair in zip(axs, (("rho", "T"), ("MW", "dH"))):
        g0 = np.linspace(X[pair[0]].min(), max(X[pair[0]].max(), Xext[pair[0]].max()), 25)
        g1 = np.linspace(X[pair[1]].min(), max(X[pair[1]].max(), Xext[pair[1]].max()), 25)
        Zp = pd_2d(model, X, pair[0], pair[1], g0, g1)
        cs = ax.contourf(g0, g1, Zp.T, levels=14, cmap=SEQ)
        ax.contour(g0, g1, Zp.T, levels=14, colors="white", linewidths=0.4)
        ax.set_xlabel(FLABEL[pair[0]])
        ax.set_ylabel(FLABEL[pair[1]])
        ax.grid(False)
        fig.colorbar(cs, ax=ax, label="predicted log₁₀ y")
        if pair == ("MW", "dH"):
            ax.scatter(df.groupby("compound").MW.first(), df.groupby("compound").dH.first(), s=14, color=INK,
                       label="training compounds")
            ax.scatter(Xext.MW.iloc[:1], Xext.dH.iloc[:1], s=50, color=ORANGE, edgecolor="white", lw=1,
                       label="external compound")
            ax.set_title("2-D PDP: MW × δH (dots = training compounds)", loc="left")
            ax.legend(loc="upper right")
        else:
            ax.set_title("2-D PDP: CO₂ density × temperature", loc="left")
    fig.suptitle(f"Two-way partial dependence — {best}", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "24_pdp_2d_best")

    # 25 drop-column importance
    fig, axs = plt.subplots(1, len(focus), figsize=(3.3 * len(focus), 3.0), sharey=True)
    for ax, m in zip(np.atleast_1d(axs), focus):
        v = fi_drop[m].values
        o = np.argsort(v)
        ax.barh(range(len(v)), v[o], color=[BLUE if x > 0 else GRAYBAR for x in v[o]], height=0.7,
                edgecolor="white")
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(range(len(v)))
        ax.set_yticklabels([FLABEL[FEATURES[i]] for i in o])
        ax.set_title(m, loc="left")
        ax.set_xlabel("Δ LOCO RMSE when dropped")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Drop-column importance (retrain without the feature, leave-one-compound-out). "
                 "Negative = model improves without it", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "25_drop_column_importance")

    # 26 feature-group ablation
    sets = ["State only (T, P, ρ)", "Solute only (MW, Tm, δD, δP, δH)", "State + MW + Tm",
            "State + Hansen (δD, δP, δH)", "All 8 features"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
    w = 0.8 / len(focus)
    cols4 = [BLUE, ORANGE, AQUA, YELLOW]
    for ax, key, lab in zip(axs, ("RMSE_log", "AARD_%", "ext_RMSE_log"),
                            ("LOCO RMSE (log₁₀ y)", "LOCO AARD (%)", f"{EXT_NAME} (external) RMSE (log₁₀ y)")):
        for i, m in enumerate(focus):
            vals = [grp[(grp.model == m) & (grp.feature_set == s)][key].iloc[0] for s in sets]
            ax.barh(np.arange(len(sets)) + (i - (len(focus) - 1) / 2) * w, vals, height=w, color=cols4[i],
                    edgecolor="white", linewidth=1, label=m)
        ax.set_yticks(range(len(sets)))
        ax.set_yticklabels(sets)
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=len(focus), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Feature-group ablation: which descriptors help predict a NEW compound (LOCO) and the external compound?",
                 x=0.01, ha="left", y=1.08)
    fig.tight_layout()
    savefig(fig, "26_feature_group_ablation")

    # 27 consensus importance
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    mcols = list(methods)
    feats = list(cons.index)
    w = 0.8 / len(mcols)
    for i, mc in enumerate(mcols):
        ax.barh(np.arange(len(feats)) + (i - (len(mcols) - 1) / 2) * w, cons.loc[feats, mc].values, height=w,
                color=cols4[i], edgecolor="white", linewidth=1, label=mc)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([FLABEL[f] for f in feats])
    ax.invert_yaxis()
    ax.set_xlabel("mean normalised importance (averaged over models)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Consensus feature importance across four methods", loc="left")
    savefig(fig, "27_consensus_feature_importance")

    # 28 external isotherms all models
    n = len(ALL)
    nc = 5
    nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.8 * nc, 2.5 * nr), sharex=True, sharey=True)
    for ax, m in zip(axs.flat, ALL):
        d = ext.assign(pred=10 ** P[m]["pred_ext"])
        for T, g in d.groupby(d["T"].round(-1)):
            g = g.sort_values("P")
            ax.scatter(g.P, g.y, s=14, color=t_color(T), edgecolor="white", linewidth=0.5, zorder=3)
            ax.plot(g.P, g.pred, color=t_color(T), lw=1.5)
        ax.set_yscale("log")
        ax.set_ylim(1e-8, 1e-2)
        pe = np.asarray(P[m]["pred_ext"])
        if pe.max() > -2 or pe.min() < -8:
            ax.text(0.04, 0.06 if pe.max() > -2 else 0.94,
                    f"predictions off-scale: 10^{pe.min():.0f} to 10^{pe.max():.0f}", transform=ax.transAxes,
                    fontsize=6.5, color=RED, va="bottom" if pe.max() > -2 else "top")
        ax.set_title(f"{m}\nAARD = {exm.loc[m, 'AARD_%']:.0f}%   RMSE = {exm.loc[m, 'RMSE_log']:.2f}", loc="left",
                     fontsize=8.5, color=BLUE if m == best else INK)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("y (mole fraction)")
    for ax in axs[-1, :]:
        ax.set_xlabel("P (bar)")
    h = t_legend_handles([308, 318, 328, 338]) + [
        Line2D([0], [0], color=INK2, marker="o", lw=0, ms=4, label="experimental"),
        Line2D([0], [0], color=INK2, lw=1.5, label="model prediction")]
    fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("(D) External validation — predicted vs experimental isotherms for the 'predict' sheet compound",
                 y=1.06)
    fig.tight_layout()
    savefig(fig, "28_external_isotherms_all_models")

    # 29 external parity grid
    lo_, hi_ = yext.min() - 1.2, yext.max() + 1.2
    fig, axs = plt.subplots(nr, nc, figsize=(2.75 * nc, 2.85 * nr))
    for ax, m in zip(axs.flat, ALL):
        parity_axes(ax, lo_, hi_)
        for T, g in ext.assign(p=P[m]["pred_ext"]).groupby(ext["T"].round(-1)):
            ax.scatter(g.ly, g.p, s=14, color=t_color(T), edgecolor="white", lw=0.5, zorder=3)
        ax.set_title(m, loc="left", color=BLUE if m == best else INK)
        ax.text(0.04, 0.96, f"AARD = {exm.loc[m, 'AARD_%']:.0f}%\nRMSE = {exm.loc[m, 'RMSE_log']:.2f}",
                transform=ax.transAxes, va="top", fontsize=7, color=INK2)
        n_off = int(np.sum((P[m]["pred_ext"] < lo_) | (P[m]["pred_ext"] > hi_)))
        if n_off:
            ax.text(0.96, 0.04, f"{n_off} points off-scale", transform=ax.transAxes, ha="right", fontsize=6.5,
                    color=RED)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("predicted log₁₀ y")
    for ax in axs[-1, :]:
        ax.set_xlabel("experimental log₁₀ y")
    fig.legend(handles=t_legend_handles([308, 318, 328, 338]), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("(D) External parity plots — grey band = within a factor of 2", y=1.03)
    fig.tight_layout()
    savefig(fig, "29_external_parity_all_models")

    # 30 external metrics bars
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.0))
    ranked_bars(axs[0], ALL, exm.loc[ALL, "AARD_%"].values, fmt="{:.0f}", xlabel="AARD (%)",
                title="External AARD (%)")
    ranked_bars(axs[1], ALL, exm.loc[ALL, "RMSE_log"].values, xlabel="RMSE (log₁₀ y)", title="External RMSE (log)")
    ranked_bars(axs[2], ALL, exm.loc[ALL, "Within_2x_%"].values, fmt="{:.0f}", lower_better=False,
                xlabel="% of points within a factor of 2", title="External points within ×2")
    fig.suptitle("(D) External validation metrics (24 points, compound never seen in training)", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "30_external_metrics")

    # 31 external with conformal PI (focus models)
    temps = sorted(ext["T"].round(-1).unique())
    fig, axs = plt.subplots(len(focus), len(temps), figsize=(3.0 * len(temps), 2.4 * len(focus)), sharex=True,
                            sharey=True)
    axs = np.atleast_2d(axs)
    for i, m in enumerate(focus):
        q = pis.loc[m, "PI90_halfwidth_log10"]
        for j, T in enumerate(temps):
            ax = axs[i, j]
            g = ext.assign(p=P[m]["pred_ext"])[ext["T"].round(-1) == T].sort_values("P")
            ax.fill_between(g.P, 10 ** (g.p - q), 10 ** (g.p + q), color=LIGHTBLUE, alpha=0.6, lw=0,
                            label="90% conformal interval")
            ax.plot(g.P, 10 ** g.p, color=BLUE, lw=1.6, label="prediction")
            ax.scatter(g.P, g.y, s=16, color=INK, edgecolor="white", lw=0.6, zorder=3, label="experimental")
            ax.set_yscale("log")
            if i == 0:
                ax.set_title(f"{int(T - 2)} K", loc="left")
            if j == 0:
                ax.set_ylabel(f"{m}\ny", fontsize=8.5)
            if i == len(focus) - 1:
                ax.set_xlabel("P (bar)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{EXT_NAME} (external) with 90% prediction intervals (split-conformal from LOCO residuals)", y=1.05)
    fig.tight_layout()
    savefig(fig, "31_external_prediction_intervals")

    # 32 SHAP contributions for the external compound
    fig, axs = plt.subplots(1, len(focus), figsize=(3.3 * len(focus), 3.0), sharey=True)
    for ax, m in zip(np.atleast_1d(axs), focus):
        v = np.asarray(sh[m]["sve"]).mean(0)
        o = list(range(len(FEATURES)))[::-1]
        ax.barh(range(len(o)), v[o], color=[RED if x > 0 else BLUE for x in v[o]], height=0.7, edgecolor="white")
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(range(len(o)))
        ax.set_yticklabels([FLABEL[FEATURES[i]] for i in o])
        ax.set_title(f"{m}\nbase {sh[m]['base']:.2f}, mean prediction {np.mean(P[m]['pred_ext']):.2f}", loc="left",
                     fontsize=8.5)
        ax.set_xlabel("mean SHAP (log₁₀ y)")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Why the models predict what they do for the external compound "
                 f"(experimental mean log₁₀y = {yext.mean():.2f}); red raises, blue lowers", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "32_external_shap_contributions")

    # 33 nearest training compounds
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    d = nearest["distance_to_external (std. units)"].values
    ax.barh(range(len(d)), d, color=[BLUE if i < 3 else GRAYBAR for i in range(len(d))], height=0.72,
            edgecolor="white")
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(nearest.compound)
    ax.invert_yaxis()
    ax.set_xlabel("Euclidean distance in standardised (MW, Tm, δD, δP, δH) space")
    ax.set_title("Training compounds most similar to the external compound", loc="left")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    savefig(fig, "33_nearest_training_compounds")

    # 34 tuning history
    fig, axs = plt.subplots(3, 5, figsize=(14, 7), sharex=False)
    for ax, m in zip(axs.flat, MODELS):
        h_ = np.asarray(tuning[m]["history"])
        ax.plot(np.arange(1, len(h_) + 1), h_, color=GRAYBAR, lw=0, marker="o", ms=3)
        ax.plot(np.arange(1, len(h_) + 1), np.minimum.accumulate(h_), color=BLUE, lw=1.8)
        ax.set_title(m, loc="left", fontsize=8.5)
        ax.set_ylim(min(h_) * 0.95, min(max(h_), np.median(h_) * 2.0) * 1.05)
    for ax in axs.flat[len(MODELS):]:
        ax.set_visible(False)
    for ax in axs[:, 0]:
        ax.set_ylabel("inner CV RMSE")
    for ax in axs[-1, :]:
        ax.set_xlabel("trial")
    fig.suptitle(f"Optuna optimisation history, objective = {'compound-grouped' if TUNING == 'group' else 'random'} "
                 f"5-fold CV (dots = trials, line = best so far)", x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "34_optuna_history")

    # 35 overview: three validation views per model
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    xx = np.arange(len(ALL))
    w = 0.26
    for i, (lab, vals, col) in enumerate((("Hold-out test (random 20%)", ho_test.loc[ALL, "RMSE_log"], BLUE),
                                          ("Leave-one-compound-out", loco.loc[ALL, "RMSE_log"], ORANGE),
                                          (f"{EXT_NAME} (external)", exm.loc[ALL, "RMSE_log"], AQUA))):
        v = vals.values
        ax.bar(xx + (i - 1) * w, np.minimum(v, 2.0), width=w, color=col, edgecolor="white", linewidth=1, label=lab)
        for j, vv in enumerate(v):
            if vv > 2.0:
                ax.text(xx[j] + (i - 1) * w, 2.02, f"{vv:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_ylim(0, 2.25)
    ax.set_xticks(xx)
    ax.set_xticklabels(ALL, rotation=40, ha="right")
    ax.set_ylabel("RMSE (log₁₀ y), axis capped at 2")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3)
    ax.set_title("Same models, three questions: interpolation vs new-compound vs external error", loc="left")
    savefig(fig, "35_validation_overview")


# --------------------------------------------------------------------------------------------
# Excel workbook
# --------------------------------------------------------------------------------------------
def write_workbook(df, ext, flags, mw_notes, dens_check, desc, ext_desc, corr_p, corr_s, mi_vif, rng, nearest, lev, lev_ext,
                   h_star, tuning, ev, P, ALL, best, top3, ho, loco, exm, rcv, stat_tbl, wil, per_comp, pis,
                   fi_native, fi_perm, fi_perm_sd, fi_shap, sh, focus, drop, grp, cons, y, yext, idx_tr, idx_te,
                   groups, inter_model, inter_mat, X, **_):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    ren = {**FEXCEL, "y": "Solubility (mole fraction)", "ly": "log10 solubility", "excel_row": "Excel row",
           "compound": "Compound"}
    readme = [
        ("Purpose", "Predict drug solubility in supercritical CO2 (mole fraction) with 13 ML models + an ensemble, "
                    "trained on Sheet1 and validated externally on the 'predict' sheet (Everolimus)."),
        ("Target", "log10(solubility) is modelled (solubility spans ~4 orders of magnitude). All metrics are "
                   "reported on the log10 scale (R2_log, RMSE_log, MAE_log, Bias_log) and on the original "
                   "mole-fraction scale (R2, RMSE, MAE, AARD_% = mean |y_pred - y_exp| / y_exp x 100)."),
        ("Inputs", "T (K), P (bar), CO2 density (kg/m3), molecular weight, melting point (K), Hansen dD, dP, dH."),
        ("Tuning", "Optuna TPE, objective = mean RMSE(log10) over " +
                   ("compound-grouped 5-fold CV on the 80% training split (hyper-parameters favour generalisation "
                    "to new compounds)." if TUNING == "group" else
                    "random 5-fold CV on the 80% training split (standard practice).")),
        ("(A) Hold-out", "Random 80/20 split stratified on log10 y (deciles), seed 42. Test rows come from the same "
                         "compounds as training rows -> measures interpolation."),
        ("(B) Repeated CV", "Random 5-fold x 3 repeats on all data (15 folds). Friedman test + Wilcoxon/Holm."),
        ("(C) LOCO", "Leave-one-compound-out: 16 folds, each compound predicted by a model that never saw it. "
                     "This mirrors the external-prediction task."),
        ("(D) External", "Models refit on all 403 rows of Sheet1, then predict the 24 rows of the 'predict' sheet."),
        ("Best model", f"{best} (lowest LOCO RMSE). Ensemble = mean of log10 predictions of {', '.join(top3)}."),
        ("Prediction intervals", "Split-conformal: half-width = 90th / 95th percentile of |LOCO residual| (log10)."),

        ("Figures", "results/figures/*.png (300 dpi)."),
    ]
    sheets = {"README": pd.DataFrame(readme, columns=["Item", "Description"])}
    d = df[["excel_row", "compound"] + FEATURES + ["y", "ly"]].copy()
    d["holdout_set"] = np.where(np.isin(np.arange(len(d)), idx_te), "test", "train")
    sheets["Data_clean"] = d.rename(columns=ren)
    sheets["External_data"] = ext[["excel_row"] + FEATURES + ["y", "ly"]].rename(columns=ren)
    sheets["Data_flags"] = flags if len(flags) else pd.DataFrame({"Issue": ["none"]})
    sheets["MW_notes"] = mw_notes if len(mw_notes) else pd.DataFrame({"Comment": ["none"]})
    if dens_check is not None:
        sheets["Density_EOS_check"] = dens_check.rename(columns={
            "excel_row": "Excel row", "T": "T (K) as given", "P": "P (bar) as given", "rho": "density in sheet",
            "rho_eos": "CO2 density, Span-Wagner EOS at given T,P", "rho_dev_%": "deviation %",
            "rho_dev_after_fix_%": "deviation % after correction"}).sort_values("Excel row")
    sheets["Descriptive_stats"] = desc.reset_index(drop=True)
    cp = corr_p.rename(index=ren, columns=ren).reset_index().rename(columns={"index": "Pearson"})
    cs = corr_s.rename(index=ren, columns=ren).reset_index().rename(columns={"index": "Spearman"})
    sheets["Correlation_Pearson"] = cp
    sheets["Correlation_Spearman"] = cs
    sheets["MI_VIF"] = mi_vif
    hp = []
    for m in MODELS:
        hp.append({"model": m, "inner_CV_RMSE_log": tuning[m]["cv_rmse"], "n_trials": tuning[m]["n_trials"],
                   "tuning_time_s": tuning[m]["time_s"], "best_hyperparameters": json.dumps(tuning[m]["params"]),
                   "mean_fit_time_s": ev[m]["fit_time_s"], "predict_403_rows_ms": ev[m]["predict_time_ms"]})
    sheets["Hyperparameters"] = pd.DataFrame(hp)
    sheets["Metrics_holdout"] = ho
    sheets["Metrics_repeatedCV"] = rcv.reset_index()
    sheets["Stats_tests"] = pd.concat([stat_tbl.reset_index(drop=True), pd.DataFrame([{}]), wil], ignore_index=True)
    sheets["Metrics_LOCO"] = loco.reset_index().sort_values("RMSE_log")
    sheets["LOCO_per_compound"] = per_comp
    sheets["LOCO_AARD_pivot"] = per_comp.pivot(index="compound", columns="model", values="AARD_%")[ALL].reset_index()
    sheets["External_metrics"] = exm.join(pis).reset_index().sort_values("RMSE_log")
    e = ext[["T", "P", "rho", "y"]].rename(columns=ren).copy()
    for m in ALL:
        e[f"{m} | y_pred"] = 10 ** P[m]["pred_ext"]
        e[f"{m} | ARD_%"] = np.abs(10 ** P[m]["pred_ext"] - ext.y.values) / ext.y.values * 100
    sheets["External_predictions"] = e
    e2 = ext[["T", "P", "rho", "y"]].rename(columns=ren).copy()
    for m in focus + [ENSEMBLE]:
        q = pis.loc[m, "PI90_halfwidth_log10"]
        e2[f"{m} | y_pred"] = 10 ** P[m]["pred_ext"]
        e2[f"{m} | PI90_low"] = 10 ** (P[m]["pred_ext"] - q)
        e2[f"{m} | PI90_high"] = 10 ** (P[m]["pred_ext"] + q)
        e2[f"{m} | inside_PI90"] = np.abs(P[m]["pred_ext"] - yext) <= q
    sheets["External_PI90"] = e2
    fn = lambda t: t.rename(index=FEXCEL).reset_index().rename(columns={"index": "feature"})
    sheets["FI_native"] = fn(fi_native)
    sheets["FI_permutation"] = fn(fi_perm)
    sheets["FI_permutation_sd"] = fn(fi_perm_sd)
    sheets["FI_SHAP_mean_abs"] = fn(fi_shap)
    sheets["FI_dropcolumn_LOCO"] = drop.drop(columns="key")
    sheets["FI_consensus"] = fn(cons)
    sheets["SHAP_interaction"] = pd.DataFrame(inter_mat, index=[FEXCEL[f] for f in FEATURES],
                                              columns=[FEXCEL[f] for f in FEATURES]).reset_index().rename(
        columns={"index": f"mean |interaction| ({inter_model})"})
    sheets["Feature_group_ablation"] = grp
    ad = rng.copy()
    sheets["AD_ranges"] = ad
    sheets["AD_nearest_compounds"] = nearest
    sheets["AD_leverage_external"] = pd.DataFrame({"T (K)": ext["T"], "P (bar)": ext["P"], "leverage": lev_ext,
                                                   "h_star": h_star, "max_training_leverage": lev.max()})
    ph = pd.DataFrame({"Excel row": df.excel_row, "Compound": df.compound, "set": np.where(
        np.isin(np.arange(len(df)), idx_te), "test", "train"), "y_exp": df.y})
    for m in ALL:
        pr = np.empty(len(df))
        pr[idx_tr], pr[idx_te] = P[m]["pred_train"], P[m]["pred_test"]
        ph[f"{m} | y_pred"] = 10 ** pr
    sheets["Predictions_holdout"] = ph
    pl = pd.DataFrame({"Excel row": df.excel_row, "Compound": df.compound, "T (K)": df["T"], "P (bar)": df["P"],
                       "y_exp": df.y})
    for m in ALL:
        pl[f"{m} | y_pred"] = 10 ** P[m]["loco"]
    sheets["Predictions_LOCO"] = pl
    for m in focus:
        sv = pd.DataFrame(sh[m]["sv"], columns=[f"SHAP {FEXCEL[f]}" for f in FEATURES])
        sheets[f"SHAP_{m[:20]}"] = pd.concat([df[["excel_row", "compound"]].rename(columns=ren), sv], axis=1)

    path = OUT / "ML_results.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, t in sheets.items():
            t.to_excel(xw, sheet_name=name[:31], index=False)
    wb = load_workbook(path)
    hfill = PatternFill("solid", fgColor="F0EFEC")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = hfill
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for j, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 200)), start=1):
            head = str(col[0].value or "")
            width = max([len(head) * 0.9] + [len(f"{c.value:.4g}") if isinstance(c.value, float) else
                                            len(str(c.value or "")) for c in col[1:]])
            ws.column_dimensions[get_column_letter(j)].width = min(max(10, width + 2), 60 if ws.title == "README"
                                                                   or "Issue" in head else 28)
            sci = any(k in head for k in ("y_pred", "y_exp", "Solubility", "PI90_low", "PI90_high")) or \
                head in ("RMSE", "MAE", "y")
            for c in col[1:]:
                if isinstance(c.value, float):
                    c.number_format = "0.000E+00" if sci else "0.0000"
        if ws.title == "README":
            ws.column_dimensions["B"].width = 120
            for row in ws.iter_rows(min_row=2):
                row[1].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)
    print(f"   workbook: {path}")


if __name__ == "__main__":
    main()

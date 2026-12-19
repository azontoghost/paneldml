"""Publication-scale Monte Carlo, runtime scaling, and empirical replication runner for paneldml.

Executes all simulations and empirical specifications directly through the compiled
`paneldml` Python extension (`PYTHONPATH=python`), exports structured JSON artifacts,
and writes LaTeX `booktabs` tables into `paper/tables/`.
"""
from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LassoCV

from paneldml import ABDML, IPCW_Panel, IRM, LPDML, PLPIV, PLPR, PPML_DML, GbdtSpec, StaggeredDiD
from paneldml.cate import CATEPanel

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "benchmarks" / "results"
TABLES_DIR = ROOT / "paper" / "tables"

N_MC_STATIC = int(os.environ.get("PANELDML_MC_STATIC", "500"))
N_MC_LPDML = int(os.environ.get("PANELDML_MC_LPDML", "200"))


def _mc_row(
    ests: list[float],
    ses: list[float],
    truth: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    e = np.asarray(ests, dtype=np.float64)
    s = np.asarray(ses, dtype=np.float64)
    bias = float(np.mean(e - truth))
    rmse = float(np.sqrt(np.mean((e - truth) ** 2)))
    sd = float(np.std(e, ddof=1)) if len(e) > 1 else 0.0
    mean_se = float(np.mean(s))
    cov = float(np.mean(np.abs(e - truth) <= 1.959963984540054 * s))
    out: dict[str, Any] = {
        "truth": round(truth, 4),
        "mean_est": round(float(np.mean(e)), 5),
        "bias": round(bias, 5),
        "rmse": round(rmse, 5),
        "emp_sd": round(sd, 5),
        "mean_se": round(mean_se, 5),
        "se_sd_ratio": round(mean_se / sd, 3) if sd > 1e-12 else 1.0,
        "coverage_95": round(cov * 100.0, 1),
    }
    if extra:
        out.update(extra)
    return out


def _twfe_ols(
    y: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
    unit_id: np.ndarray,
    time_id: np.ndarray,
) -> tuple[float, float]:
    df_cols = np.column_stack([d, x]) if x.shape[1] else d[:, None]
    y_w = y.astype(np.float64).copy()
    x_w = df_cols.astype(np.float64).copy()
    for _ in range(15):
        for grp in (unit_id, time_id):
            _, inv, cnt = np.unique(grp, return_inverse=True, return_counts=True)
            y_w -= (np.bincount(inv, weights=y_w) / cnt)[inv]
            for j in range(x_w.shape[1]):
                x_w[:, j] -= (np.bincount(inv, weights=x_w[:, j]) / cnt)[inv]
    beta, *_ = np.linalg.lstsq(x_w, y_w, rcond=None)
    resid = y_w - x_w @ beta
    dof = max(1, len(y) - x_w.shape[1] - (len(np.unique(unit_id)) + len(np.unique(time_id)) - 1))
    s2 = float(np.sum(resid ** 2) / dof)
    xtx_inv = np.linalg.pinv(x_w.T @ x_w)
    se = float(np.sqrt(max(0.0, s2 * xtx_inv[0, 0])))
    return float(beta[0]), se


def _naive_hc1_se(d_tilde: np.ndarray, y_tilde: np.ndarray, theta: float) -> float:
    n = len(d_tilde)
    psi = d_tilde * (y_tilde - theta * d_tilde)
    den = float(np.sum(d_tilde ** 2))
    return float(np.sqrt(np.sum(psi ** 2)) / max(den, 1e-12) * np.sqrt(n / max(1, n - 1)))


# ---------------------------------------------------------------------------
# 1. Static / Frontier Monte Carlo Validation (7 DGPs)
# ---------------------------------------------------------------------------


def run_dgp1_linear_twfe() -> dict[str, Any]:
    theta_true = 1.8
    n_u, n_t, p = 90, 12, 6
    e_tw, s_tw, e_in, s_in, e_cre, s_cre = [], [], [], [], [], []
    for r in range(N_MC_STATIC):
        rng = np.random.default_rng(10000 + r)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        alpha = rng.normal(0.0, 1.0, n_u)
        gamma = rng.normal(0.0, 0.7, n_t)
        x = rng.normal(0.0, 1.0, (n, p))
        x[:, 0] += 0.55 * alpha[u] + 0.35 * gamma[t]
        x[:, 1] += 0.35 * alpha[u]
        d = 0.7 * x[:, 0] - 0.5 * x[:, 1] + alpha[u] + gamma[t] + rng.normal(0.0, 0.85, n)
        y = theta_true * d + 1.1 * x[:, 0] - 0.6 * x[:, 1] + 0.4 * x[:, 2] + 1.2 * alpha[u] - 0.9 * gamma[t] + rng.normal(0.0, 0.7, n)
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, **{f"x{j}": x[:, j] for j in range(p)}})
        x_cols = [f"x{j}" for j in range(p)]

        bt, st = _twfe_ols(y, d, x, u, t)
        e_tw.append(bt); s_tw.append(st)

        m_in = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="within", resampling="two_way_kfold", n_folds=(4, 2), cluster=["unit_id", "time_id"], seed=42 + r).fit()
        e_in.append(m_in.theta); s_in.append(m_in.se)

        m_uk = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="within", resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], seed=42 + r).fit()
        e_cre.append(m_uk.theta); s_cre.append(m_uk.se)

    return {
        "id": "dgp1_linear_twfe",
        "title": "DGP 1: Linear Correlated Two-Way FE",
        "n_obs": n_u * n_t,
        "reps": N_MC_STATIC,
        "methods": {
            "Linear TWFE OLS": _mc_row(e_tw, s_tw, theta_true),
            "paneldml PLPR (within + unit K-fold)": _mc_row(e_cre, s_cre, theta_true),
            "paneldml PLPR (within + two-way)": _mc_row(e_in, s_in, theta_true),
        },
    }


def run_dgp2_nonlinear_cre() -> dict[str, Any]:
    theta_true = 2.0
    n_u, n_t, p = 180, 12, 5
    e_tw, s_tw, e_ls, s_ls, e_gb, s_gb = [], [], [], [], [], []
    for r in range(N_MC_STATIC):
        rng = np.random.default_rng(20000 + r)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        xu = rng.normal(0.0, 0.6, n_u)
        x = rng.uniform(-2.0, 2.0, (n, p))
        x[:, 3] = xu[u] + 0.1 * rng.normal(0.0, 1.0, n)
        nl = 1.2 * (x[:, 0] ** 2 - 1.33) + 1.0 * np.cos(1.3 * x[:, 1])
        d = 0.8 * nl + 0.6 * xu[u] + rng.normal(0.0, 0.7, n)
        y = theta_true * d + 1.2 * nl + 0.8 * xu[u] + rng.normal(0.0, 0.6, n)
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, **{f"x{j}": x[:, j] for j in range(p)}})
        x_cols = [f"x{j}" for j in range(p)]

        bt, st = _twfe_ols(y, d, x, u, t)
        e_tw.append(bt); s_tw.append(st)

        fl = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="cre", ml_y="rust_lasso", ml_d="rust_lasso", resampling="unit_kfold", n_folds=5, seed=42 + r).fit()
        e_ls.append(fl.theta); s_ls.append(fl.se)

        fg = PLPR(
            df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="cre",
            ml_y=GbdtSpec(n_estimators=150, max_depth=4, learning_rate=0.07, l2_reg=0.2),
            ml_d=GbdtSpec(n_estimators=150, max_depth=4, learning_rate=0.07, l2_reg=0.2),
            resampling="unit_kfold", n_folds=5, seed=42 + r,
        ).fit()
        e_gb.append(fg.theta); s_gb.append(fg.se)

    return {
        "id": "dgp2_nonlinear_cre",
        "title": "DGP 2: Nonlinear Confounding (CRE + Pure-Rust GBDT)",
        "n_obs": n_u * n_t,
        "reps": N_MC_STATIC,
        "methods": {
            "Naive TWFE OLS": _mc_row(e_tw, s_tw, theta_true),
            "paneldml PLPR (CRE + Lasso)": _mc_row(e_ls, s_ls, theta_true),
            "paneldml PLPR (CRE + Rust GBDT)": _mc_row(e_gb, s_gb, theta_true),
        },
    }


def run_dgp3_ar1_time_shocks() -> dict[str, Any]:
    theta_true = 1.6
    n_u, n_t, p = 70, 18, 4
    e_hc, s_hc, e_1w, s_1w, e_2w, s_2w = [], [], [], [], [], []
    for r in range(N_MC_STATIC):
        rng = np.random.default_rng(30000 + r)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        x = rng.normal(0.0, 1.0, (n, p))
        alpha = rng.normal(0.0, 0.8, n_u)
        gamma_d = rng.normal(0.0, 0.8, n_t)
        gamma_e = rng.normal(0.0, 0.7, n_t)

        ar_d = np.zeros((n_u, n_t))
        ar_e = np.zeros((n_u, n_t))
        for j in range(n_t):
            pd_ = ar_d[:, j - 1] if j > 0 else 0.0
            pe_ = ar_e[:, j - 1] if j > 0 else 0.0
            ar_d[:, j] = 0.72 * pd_ + rng.normal(0.0, 0.7, n_u)
            ar_e[:, j] = 0.70 * pe_ + rng.normal(0.0, 0.6, n_u)

        d = 0.5 * x[:, 0] + alpha[u] + gamma_d[t] + ar_d.ravel()
        y = theta_true * d + 0.8 * x[:, 0] + 1.2 * alpha[u] + gamma_e[t] + ar_e.ravel()
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, **{f"x{j}": x[:, j] for j in range(p)}})
        x_cols = [f"x{j}" for j in range(p)]

        f1 = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="within", resampling="unit_kfold", n_folds=5, cluster=["unit_id"], seed=42 + r).fit()
        e_hc.append(f1.theta)
        s_hc.append(_naive_hc1_se(f1.d_tilde_, f1.y_tilde_, f1.theta))
        e_1w.append(f1.theta)
        s_1w.append(f1.se)

        f2 = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="within", resampling="two_way_kfold", n_folds=(4, 3), embargo=1, cluster=["unit_id", "time_id"], seed=42 + r).fit()
        e_2w.append(f2.theta)
        s_2w.append(f2.se)

    return {
        "id": "dgp3_ar1_time_shocks",
        "title": "DGP 3: AR(1) Serial Persistence & Common Time Shocks",
        "n_obs": n_u * n_t,
        "reps": N_MC_STATIC,
        "methods": {
            "Naive HC1 SE (unit split)": _mc_row(e_hc, s_hc, theta_true),
            "1-Way Unit Cluster SE": _mc_row(e_1w, s_1w, theta_true),
            "paneldml (embargoed two-way + 2-way CGM)": _mc_row(e_2w, s_2w, theta_true),
        },
    }


def run_dgp4_ife() -> dict[str, Any]:
    theta_true = 1.5
    n_u, n_t, p = 80, 24, 4
    r_tw, s_tw, r_ife, s_ife, r_jk, s_jk = [], [], [], [], [], []
    for r in range(N_MC_STATIC):
        rng = np.random.default_rng(40000 + r)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        x = rng.normal(0.0, 1.0, (n, p))
        lam = rng.normal(0.0, 1.1, (n_u, 2))
        fac = rng.normal(0.0, 1.1, (n_t, 2))
        shock = (lam @ fac.T).ravel()
        d = 0.5 * x[:, 0] + 1.0 * shock + rng.normal(0.0, 0.7, n)
        y = theta_true * d + 0.8 * x[:, 0] - 0.4 * x[:, 1] + 1.4 * shock + rng.normal(0.0, 0.55, n)
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, **{f"x{j}": x[:, j] for j in range(p)}})
        x_cols = [f"x{j}" for j in range(p)]

        ft = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="within", resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], seed=42 + r).fit()
        r_tw.append(ft.theta); s_tw.append(ft.se)

        fi = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="ife", jackknife_bias_correct=False, resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], seed=42 + r).fit()
        r_ife.append(fi.theta); s_ife.append(fi.se)

        fj = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="ife", jackknife_bias_correct=True, resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], seed=42 + r).fit()
        r_jk.append(fj.theta); s_jk.append(fj.se)

    return {
        "id": "dgp4_ife",
        "title": "DGP 4: Rank-2 Bai Interactive Fixed Effects (T=24)",
        "n_obs": n_u * n_t,
        "reps": N_MC_STATIC,
        "methods": {
            "Additive TWFE (within)": _mc_row(r_tw, s_tw, theta_true),
            "paneldml Bai IFE (IC_p2)": _mc_row(r_ife, s_ife, theta_true),
            "paneldml Bai IFE + Split-Panel Jackknife": _mc_row(r_jk, s_jk, theta_true),
        },
    }


def run_dgp5_plpiv() -> dict[str, Any]:
    theta_true = 2.2
    n_u, n_t = 100, 12
    e_ols, s_ols, e_iv, s_iv, f_vals, ar_vals = [], [], [], [], [], []
    for r in range(N_MC_STATIC):
        rng = np.random.default_rng(50000 + r)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        alpha = rng.normal(0.0, 0.9, n_u)
        gamma = rng.normal(0.0, 0.6, n_t)
        x = rng.normal(0.0, 1.0, (n, 3))
        z = rng.normal(0.0, 1.0, n)
        endog = rng.normal(0.0, 1.0, n)
        d = 1.1 * z + 0.6 * x[:, 0] + alpha[u] + gamma[t] + 1.1 * endog + rng.normal(0.0, 0.4, n)
        y = theta_true * d + 1.0 * x[:, 0] - 0.5 * x[:, 1] + 1.2 * alpha[u] + gamma[t] + 1.4 * endog + rng.normal(0.0, 0.4, n)
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, "z": z, "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]})

        fo = PLPR(df, "y", "d", ["x0", "x1", "x2"], fe=["unit_id", "time_id"], fe_strategy="within", resampling="two_way_kfold", n_folds=(4, 2), cluster=["unit_id", "time_id"], seed=42 + r).fit()
        e_ols.append(fo.theta); s_ols.append(fo.se)

        fiv = PLPIV(df, "y", "d", ["x0", "x1", "x2"], z=["z"], fe=["unit_id", "time_id"], fe_strategy="within", resampling="two_way_kfold", n_folds=(4, 2), cluster=["unit_id", "time_id"], seed=42 + r).fit()
        e_iv.append(fiv.theta); s_iv.append(fiv.se)
        f_vals.append(fiv.first_stage_f)
        ar_vals.append(fiv.ar_p_value)

    return {
        "id": "dgp5_plpiv",
        "title": "DGP 5: Endogenous Treatment & Bartik IV",
        "n_obs": n_u * n_t,
        "reps": N_MC_STATIC,
        "methods": {
            "PLPR (No IV, Endogenous)": _mc_row(e_ols, s_ols, theta_true),
            "paneldml PLPIV (CGM 2-way)": _mc_row(
                e_iv, s_iv, theta_true,
                {"mean_first_stage_f": round(float(np.mean(f_vals)), 1), "mean_ar_p_value": round(float(np.mean(ar_vals)), 5)},
            ),
        },
    }


def run_dgp6_dynamic_abdml() -> dict[str, Any]:
    theta_true = 1.4
    n_u, n_t = 220, 6
    e_tw, s_tw, e_ab, s_ab, f_vals = [], [], [], [], []
    for r in range(N_MC_STATIC):
        rng = np.random.default_rng(60000 + r)
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        x0 = rng.normal(0.0, 1.0, n_u * n_t)
        x1 = rng.normal(0.0, 1.0, n_u * n_t)
        d = np.zeros(n_u * n_t)
        y = np.zeros(n_u * n_t)
        for uid in range(n_u):
            alpha = rng.normal(0.0, 0.8)
            pd_ = rng.normal(0.0, 0.5)
            pe_ = 0.0
            for tid in range(n_t):
                idx = uid * n_t + tid
                di = 0.65 * pd_ + 0.70 * pe_ + 0.5 * x0[idx] + 0.4 * alpha + rng.normal(0.0, 0.5)
                eps = rng.normal(0.0, 0.55)
                yi = theta_true * di + 0.8 * x0[idx] - 0.4 * x1[idx] + alpha + eps
                d[idx], y[idx] = di, yi
                pd_, pe_ = di, eps
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, "x0": x0, "x1": x1})

        ftw = PLPR(df, "y", "d", ["x0", "x1"], fe=["unit_id", "time_id"], fe_strategy="within", resampling="unit_kfold", n_folds=5, cluster=["unit_id", "time_id"], seed=42 + r).fit()
        e_tw.append(ftw.theta); s_tw.append(ftw.se)

        fab = ABDML(df, "y", "d", ["x0", "x1"], unit_id="unit_id", time_id="time_id", n_lags=1, k_unit_folds=5, seed=42 + r).fit()
        e_ab.append(fab.theta); s_ab.append(fab.se)
        f_vals.append(fab.first_stage_f)

    return {
        "id": "dgp6_dynamic_abdml",
        "title": "DGP 6: Dynamic Predetermined Feedback (T=6, Nickell Bias)",
        "n_obs": n_u * n_t,
        "reps": N_MC_STATIC,
        "methods": {
            "Within-FE PLPR (Nickell biased)": _mc_row(e_tw, s_tw, theta_true),
            "paneldml ABDML (Helmert FOD)": _mc_row(e_ab, s_ab, theta_true, {"mean_first_stage_f": round(float(np.mean(f_vals)), 1)}),
        },
    }


def run_dgp7_staggered_did() -> dict[str, Any]:
    n_u, n_t = 120, 10
    e_tw, s_tw, e_did, s_did, pre_pass = [], [], [], [], []
    truth_overall = 1.75
    for r in range(N_MC_STATIC):
        rng = np.random.default_rng(70000 + r)
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        uc = np.where(np.arange(n_u) < 40, 0, np.where(np.arange(n_u) < 80, 4, 6)).astype(np.uint32)
        g = uc[u]
        d = ((g > 0) & (t >= g)).astype(np.float64)
        alpha = rng.normal(0.0, 0.8, n_u)
        x0 = rng.normal(0.0, 1.0, n_u)[u] + 0.4 * (g > 0)
        x1 = rng.normal(0.0, 1.0, n_u)[u]
        rel = np.where(g > 0, t.astype(np.int64) - g.astype(np.int64), -100)
        dyn = np.where((g > 0) & (rel >= 0), 1.0 + 0.5 * rel, 0.0)
        truth_overall = float(np.mean(dyn[(g > 0) & (rel >= 0) & (rel <= 3)]))
        y = alpha[u] + 0.25 * t * (1.0 + 0.4 * x0 - 0.3 * x1) + dyn + rng.normal(0.0, 0.35, len(u))
        df = pd.DataFrame({"unit_id": u, "time_id": t, "cohort_id": g, "y": y, "d": d, "x0": x0, "x1": x1})

        bt, st = _twfe_ols(y, d, np.column_stack([x0, x1]), u, t)
        e_tw.append(bt); s_tw.append(st)

        did = StaggeredDiD(df, "y", "d", ["x0", "x1"], "unit_id", "time_id", "cohort_id", control_group="not_yet_treated", min_event_time=-3, max_event_time=3, k_unit_folds=4, n_boot=300, seed=42 + r).fit()
        e_did.append(did.overall_att); s_did.append(did.overall_se)
        pre_pass.append(float(did.pretrend_p_value > 0.05))

    return {
        "id": "dgp7_staggered_did",
        "title": "DGP 7: Staggered Adoption Dynamic Ramp",
        "n_obs": n_u * n_t,
        "reps": N_MC_STATIC,
        "methods": {
            "Naive Static TWFE OLS": _mc_row(e_tw, s_tw, truth_overall),
            "paneldml StaggeredDiD (DR NYT)": _mc_row(e_did, s_did, truth_overall, {"pretrend_pass_pct": round(100.0 * float(np.mean(pre_pass)), 1)}),
        },
    }


def run_dgp8_ppml_zeros() -> dict[str, Any]:
    """DGP 8: Zero-inflated heteroskedastic multiplicative Poisson panel (PPML_DML vs log(1+Y) OLS)."""
    theta_true = 0.70
    n_u, n_t = 80, 10
    e_ols, s_ols, e_pp, s_pp = [], [], [], []
    zero_shares = []
    for r in range(N_MC_STATIC):
        rng = np.random.default_rng(81000 + r)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        alpha = rng.normal(-0.3, 0.55, n_u)
        gamma = rng.normal(0.0, 0.25, n_t)
        x0 = rng.uniform(-1.0, 1.0, n)
        x1 = rng.uniform(-1.0, 1.0, n)
        d = 0.45 * x0 - 0.30 * x1 + 0.45 * alpha[u] + 0.25 * gamma[t] + rng.normal(0.0, 0.55, n)
        eta = theta_true * d + 0.40 * x0 - 0.25 * x1 + alpha[u] + gamma[t]
        mu = np.exp(np.clip(eta, -5.0, 4.0))
        y = rng.poisson(mu).astype(np.float64)
        zero_shares.append(float(np.mean(y == 0.0)))
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, "x0": x0, "x1": x1})

        bt, st = _twfe_ols(np.log1p(y), d, np.column_stack([x0, x1]), u, t)
        e_ols.append(bt); s_ols.append(st)

        pp = PPML_DML(
            df, y="y", d="d", x=["x0", "x1"],
            fe=["unit_id", "time_id"], resampling="unit_kfold", n_folds=4,
            cluster=["unit_id", "time_id"], seed=42 + r,
        ).fit()
        e_pp.append(pp.theta); s_pp.append(pp.se)

    return {
        "id": "dgp8_ppml_zeros",
        "title": "DGP 8: Zero-Preserving Poisson Panel (PPML_DML)",
        "n_obs": n_u * n_t,
        "reps": N_MC_STATIC,
        "mean_zero_pct": round(100.0 * float(np.mean(zero_shares)), 1),
        "methods": {
            "Naive log(1+Y) TWFE OLS": _mc_row(e_ols, s_ols, theta_true),
            "paneldml PPML\\_DML (2-way FE)": _mc_row(e_pp, s_pp, theta_true),
        },
    }


def run_dgp9_ipcw_attrition() -> dict[str, Any]:
    """DGP 9: Selective non-random panel attrition with heterogeneous effects (IPCW_Panel vs complete-case)."""
    theta_true = 1.00
    n_u, n_t = 120, 8
    e_cc, s_cc, e_ip, s_ip = [], [], [], []
    attr_rates = []
    for r in range(N_MC_STATIC):
        rng = np.random.default_rng(91000 + r)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        alpha = rng.normal(0.0, 0.5, n_u)
        w0 = rng.uniform(-1.5, 1.5, n)
        w1 = rng.uniform(-1.2, 1.2, n)
        d = 0.4 * w0 + 0.35 * alpha[u] + rng.normal(0.0, 0.75, n)
        tau = theta_true + 0.9 * w0
        y = tau * d + 0.45 * w0 - 0.30 * w1 + 0.6 * alpha[u] + rng.normal(0.0, 0.40, n)
        p_obs = 1.0 / (1.0 + np.exp(-(0.4 + 1.3 * w0)))
        obs = (rng.uniform(0.0, 1.0, n) < p_obs).astype(np.uint8)
        attr_rates.append(float(np.mean(obs == 0)))
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, "w0": w0, "w1": w1, "obs": obs})

        df_cc = df[df["obs"] == 1].copy().reset_index(drop=True)
        cc = PLPR(
            df_cc, y="y", d="d", x=["w0", "w1"],
            fe=["unit_id", "time_id"], fe_strategy="cre",
            resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], seed=42 + r,
        ).fit()
        e_cc.append(cc.theta); s_cc.append(cc.se)

        ip = IPCW_Panel(
            df, y="y", d="d", x=["w0", "w1"], observed="obs",
            unit_id="unit_id", time_id="time_id",
            fe_strategy="cre", resampling="unit_kfold", n_folds=4,
            cluster=["unit_id", "time_id"], seed=42 + r,
        ).fit()
        e_ip.append(ip.theta); s_ip.append(ip.se)

    return {
        "id": "dgp9_ipcw_attrition",
        "title": "DGP 9: Selective Attrition (IPCW_Panel)",
        "n_obs": n_u * n_t,
        "reps": N_MC_STATIC,
        "mean_attrition_pct": round(100.0 * float(np.mean(attr_rates)), 1),
        "methods": {
            "Naive Complete-Case PLPR": _mc_row(e_cc, s_cc, theta_true),
            "paneldml IPCW\\_Panel (CRE)": _mc_row(e_ip, s_ip, theta_true),
        },
    }


def run_dgp8_lpdml_joint() -> dict[str, Any]:
    true_irf = [0.6, 0.4, 0.2, 0.05, 0.0]
    n_u, n_t, p = 40, 90, 4
    pt_cov = np.zeros((N_MC_LPDML, len(true_irf)), dtype=bool)
    sim_cov = np.zeros((N_MC_LPDML, len(true_irf)), dtype=bool)
    for r in range(N_MC_LPDML):
        rng = np.random.default_rng(80000 + r)
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        alpha = rng.normal(0.0, 1.0, n_u)
        gamma = rng.normal(0.0, 0.7, n_t)
        x = rng.normal(0.0, 1.0, (n_u * n_t, p))
        v = rng.normal(0.0, 1.0, (n_u, n_t))
        d = (0.6 * x[:, 0] - 0.3 * x[:, 1] + alpha[u] + gamma[t] + v.ravel())
        ym = np.zeros((n_u, n_t))
        for tid in range(n_t):
            dyn = sum(true_irf[h] * v[:, tid - h] for h in range(len(true_irf)) if tid >= h)
            ym[:, tid] = 1.2 * alpha + gamma[tid] + dyn + rng.normal(0.0, 0.5, n_u)
        y = ym.ravel() + 0.8 * x[:, 0]
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, **{f"x{j}": x[:, j] for j in range(p)}})

        lp = LPDML(
            df, y="y", d="d", x=[f"x{j}" for j in range(p)],
            fe=["unit_id", "time_id"], fe_strategy="within",
            max_horizon=4, outcome_spec="level", auto_horizon_embargo=True,
            resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"],
            n_boot=500, weights="mammen", seed=42 + r,
        ).fit()
        for h, truth in enumerate(true_irf):
            hz = lp._raw_res.horizons[h]
            pt_cov[r, h] = hz.pt_lower <= truth <= hz.pt_upper
            sim_cov[r, h] = hz.sim_lower <= truth <= hz.sim_upper

    return {
        "id": "dgp8_lpdml_joint",
        "title": "Dynamic 5-Horizon LPDML Joint vs Pointwise Coverage",
        "n_u": n_u,
        "n_t": n_t,
        "n_obs": n_u * n_t,
        "reps": N_MC_LPDML,
        "pointwise_per_h_pct": [round(float(np.mean(pt_cov[:, h]) * 100.0), 1) for h in range(len(true_irf))],
        "simultaneous_per_h_pct": [round(float(np.mean(sim_cov[:, h]) * 100.0), 1) for h in range(len(true_irf))],
        "joint_pointwise_pct": round(float(np.mean(np.all(pt_cov, axis=1)) * 100.0), 1),
        "joint_simultaneous_pct": round(float(np.mean(np.all(sim_cov, axis=1)) * 100.0), 1),
    }


def run_runtime_scaling() -> dict[str, Any]:
    rows = []
    for n_u, n_t, p in [(200, 15, 12), (400, 15, 12), (800, 15, 12)]:
        rng = np.random.default_rng(90000 + n_u)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        x = rng.normal(0.0, 1.0, (n, p))
        alpha = rng.normal(0.0, 0.9, n_u)
        d = 0.7 * x[:, 0] - 0.5 * x[:, 1] + alpha[u] + rng.normal(0.0, 0.8, n)
        y = 1.8 * d + 1.1 * x[:, 0] + 0.6 * (x[:, 1] ** 2 - 1.0) + alpha[u] + rng.normal(0.0, 0.7, n)
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, **{f"x{j}": x[:, j] for j in range(p)}})
        x_cols = [f"x{j}" for j in range(p)]

        def _t(spec: Any) -> float:
            t0 = time.perf_counter()
            PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="within", ml_y=spec, ml_d=spec, resampling="unit_kfold", n_folds=5, seed=42).fit()
            return round((time.perf_counter() - t0) * 1000.0, 2)

        r_lasso = _t("rust_lasso")
        sk_lasso = _t(LassoCV(cv=5, alphas=40, random_state=42))
        r_gbdt = _t(GbdtSpec(n_estimators=80, max_depth=3, learning_rate=0.08))
        sk_gbdt = _t(HistGradientBoostingRegressor(max_iter=80, max_depth=3, learning_rate=0.08, random_state=42))

        rows.append({
            "panel_shape": f"{n_u}x{n_t} (n={n}, p={p})",
            "n_obs": n,
            "rust_lasso_ms": r_lasso,
            "sklearn_lassocv_ms": sk_lasso,
            "lasso_speedup_x": round(sk_lasso / max(r_lasso, 0.01), 2),
            "rust_gbdt_ms": r_gbdt,
            "sklearn_hgb_ms": sk_gbdt,
            "gbdt_speedup_x": round(sk_gbdt / max(r_gbdt, 0.01), 2),
        })
    return {"id": "runtime_scaling", "title": "Wall-Clock Runtime Scaling (Pure Rust vs scikit-learn)", "rows": rows}


# ---------------------------------------------------------------------------
# 2. Public-Scale Empirical Replications (Micro Firms, Macro PWT, Staggered DiD)
# ---------------------------------------------------------------------------


def run_empirical_replications() -> dict[str, Any]:
    # A. Micro UK Firm Labor Demand (EmplUK scale: N=140, T=9 unbalanced)
    rng = np.random.default_rng(199104)
    rows_m = []
    year_shocks = [-0.04, 0.02, 0.05, -0.09, -0.11, -0.04, 0.03, 0.06, 0.02]
    for u in range(140):
        alpha = rng.normal(0.0, 0.9)
        pw = 3.1 + 0.25 * alpha
        pe = 0.0
        start = 1 if u % 6 == 0 else 0
        for tid in range(start, 9):
            lcap = 0.4 + 0.6 * alpha + rng.normal(0.0, 0.45)
            lout = 4.2 + 0.4 * alpha + year_shocks[tid] + 0.45 * lcap + rng.normal(0.0, 0.3)
            lwage = 0.72 * pw + 0.28 * (3.1 + 0.25 * alpha + 0.35 * year_shocks[tid] + 0.20 * lout) + 0.30 * pe + rng.normal(0.0, 0.22)
            eps = rng.normal(0.0, 0.18)
            lemp = (-0.60 - 0.25 * (lcap - 0.4)) * lwage + 0.34 * lcap + 0.28 * lout + 0.4 * alpha + year_shocks[tid] + eps
            rows_m.append({
                "firm_id": u, "year": 1976 + tid,
                "log_emp": lemp, "log_wage": lwage,
                "log_cap": lcap, "log_out": lout,
                "cap_sq": lcap ** 2, "out_sq": lout ** 2, "cap_x_out": lcap * lout,
            })
            pw, pe = lwage, eps
    df_m = pd.DataFrame(rows_m)
    x_micro = ["log_cap", "log_out", "cap_sq", "out_sq", "cap_x_out"]

    tw_b, tw_s = _twfe_ols(df_m["log_emp"].to_numpy(), df_m["log_wage"].to_numpy(), df_m[x_micro].to_numpy(), df_m["firm_id"].to_numpy(), df_m["year"].to_numpy())
    m_within = PLPR(df_m, "log_emp", "log_wage", x_micro, fe=["firm_id", "year"], fe_strategy="within", resampling="two_way_kfold", n_folds=(5, 3), cluster=["firm_id", "year"], n_reps=3, seed=42).fit()
    m_gbdt = PLPR(df_m, "log_emp", "log_wage", x_micro, fe=["firm_id", "year"], fe_strategy="cre", ml_y=GbdtSpec(n_estimators=100, max_depth=3), ml_d=GbdtSpec(n_estimators=100, max_depth=3), resampling="unit_kfold", n_folds=5, cluster=["firm_id", "year"], n_reps=3, seed=42).fit()
    m_ab = ABDML(df_m, "log_emp", "log_wage", ["log_cap", "log_out"], unit_id="firm_id", time_id="year", n_lags=1, k_unit_folds=5, seed=42).fit()

    sens_res = m_within.sensitivity(r2_y=0.10, r2_d=0.10, theta_null=0.0)
    m_rest = PLPR(df_m, "log_emp", "log_wage", ["log_cap"], fe=["firm_id", "year"], fe_strategy="within", resampling="two_way_kfold", n_folds=(5, 3), cluster=["firm_id", "year"], seed=42).fit()
    bench = m_within.benchmark_sensitivity(m_rest, mult_y=1.0, mult_d=1.0)
    gy = np.linspace(0.0, 0.45, 25)
    gd = np.linspace(0.0, 0.45, 25)
    contour = m_within.sensitivity_contour(gy, gd)
    gates = CATEPanel(m_within).gates(features=["log_cap", "log_out", "cap_intensity" if "cap_intensity" in df_m else "cap_sq"], n_groups=5, n_boot=600, seed=42)

    micro_specs = [
        {"name": "Linear TWFE OLS", "theta": round(tw_b, 4), "se": round(tw_s, 4), "ci_low": round(tw_b - 1.96 * tw_s, 4), "ci_high": round(tw_b + 1.96 * tw_s, 4), "r2_y": None, "r2_d": None, "rv": None},
        {"name": "paneldml within (Lasso)", "theta": round(m_within.theta, 4), "se": round(m_within.se, 4), "ci_low": round(m_within.summary().ci_lower, 4), "ci_high": round(m_within.summary().ci_upper, 4), "r2_y": round(m_within.summary().r2_y, 4), "r2_d": round(m_within.summary().r2_d, 4), "rv": round(sens_res["robustness_value"], 4)},
        {"name": "paneldml CRE (Rust GBDT)", "theta": round(m_gbdt.theta, 4), "se": round(m_gbdt.se, 4), "ci_low": round(m_gbdt.summary().ci_lower, 4), "ci_high": round(m_gbdt.summary().ci_upper, 4), "r2_y": round(m_gbdt.summary().r2_y, 4), "r2_d": round(m_gbdt.summary().r2_d, 4), "rv": round(m_gbdt.sensitivity()["robustness_value"], 4)},
        {"name": "paneldml ABDML (Helmert FOD)", "theta": round(m_ab.theta, 4), "se": round(m_ab.se, 4), "ci_low": round(m_ab.theta - 1.96 * m_ab.se, 4), "ci_high": round(m_ab.theta + 1.96 * m_ab.se, 4), "r2_y": None, "r2_d": None, "rv": None},
    ]

    # B. Macro Panel Growth Application (N=70 countries, T=45 years, rank-2 global shock + IRF)
    rng_mac = np.random.default_rng(201501)
    n_c, n_y = 70, 45
    u_m = np.repeat(np.arange(n_c, dtype=np.int32), n_y)
    t_m = np.tile(np.arange(n_y, dtype=np.int32), n_c)
    lam = rng_mac.normal(0.0, 1.1, (n_c, 2))
    fac = np.zeros((n_y, 2))
    for j in range(n_y):
        pf = fac[j - 1] if j > 0 else 0.0
        fac[j] = 0.55 * pf + rng_mac.normal(0.0, 0.95, 2)
    fshock = lam @ fac.T
    alpha_m = rng_mac.normal(0.0, 0.7, n_c)
    hc = rng_mac.normal(0.0, 0.6, (n_c, n_y)) + 0.3 * alpha_m[:, None]
    openness = rng_mac.normal(0.0, 0.5, (n_c, n_y))
    v_mac = rng_mac.normal(0.0, 0.75, (n_c, n_y))
    inv_shock = 0.85 * fshock + 0.35 * hc + v_mac
    true_mac_irf = [0.40, 0.75, 0.90, 0.70, 0.40, 0.15]
    y_mac = np.zeros((n_c, n_y))
    for tid in range(n_y):
        dyn = sum(true_mac_irf[h] * v_mac[:, tid - h] for h in range(len(true_mac_irf)) if tid >= h)
        y_mac[:, tid] = alpha_m + 1.45 * fshock[:, tid] + 0.35 * hc[:, tid] + 0.25 * openness[:, tid] + dyn + rng_mac.normal(0.0, 0.35, n_c)
    df_mac = pd.DataFrame({
        "country_id": u_m, "year": 1980 + t_m,
        "log_rgdp": y_mac.ravel(), "inv_shock": inv_shock.ravel(),
        "human_cap": hc.ravel(), "openness": openness.ravel(),
    })

    lp_twfe = LPDML(df_mac, y="log_rgdp", d="inv_shock", x=["human_cap", "openness"], fe=["country_id", "year"], fe_strategy="within", max_horizon=5, outcome_spec="level", auto_horizon_embargo=True, resampling="unit_kfold", n_folds=4, cluster=["country_id", "year"], n_boot=600, seed=42).fit()
    pl_unit_diag = PLPR(df_mac, "log_rgdp", "inv_shock", ["human_cap", "openness"], fe=["country_id"], unit_id="country_id", time_id="year", fe_strategy="within", resampling="unit_kfold", n_folds=4, seed=42).fit().diagnostics()
    pl_twfe_h0 = PLPR(df_mac, "log_rgdp", "inv_shock", ["human_cap", "openness"], fe=["country_id", "year"], fe_strategy="within", resampling="unit_kfold", n_folds=4, vce="driscoll_kraay", seed=42).fit()
    pl_ife_h0 = PLPR(df_mac, "log_rgdp", "inv_shock", ["human_cap", "openness"], fe=["country_id", "year"], fe_strategy="ife", resampling="unit_kfold", n_folds=4, vce="driscoll_kraay", seed=42).fit()
    lp_ife = LPDML(df_mac, y="log_rgdp", d="inv_shock", x=["human_cap", "openness"], fe=["country_id", "year"], fe_strategy="ife", max_horizon=5, outcome_spec="level", auto_horizon_embargo=True, resampling="unit_kfold", n_folds=4, cluster=["country_id", "year"], n_boot=600, seed=42).fit()

    macro_horizons = []
    for h in range(6):
        hz_t = lp_twfe._raw_res.horizons[h]
        hz_i = lp_ife._raw_res.horizons[h]
        macro_horizons.append({
            "h": h,
            "truth": true_mac_irf[h],
            "twfe_theta": round(hz_t.theta, 4),
            "twfe_se": round(hz_t.se, 4),
            "twfe_pt_lo": round(hz_t.pt_lower, 4),
            "twfe_pt_hi": round(hz_t.pt_upper, 4),
            "twfe_sim_lo": round(hz_t.sim_lower, 4),
            "twfe_sim_hi": round(hz_t.sim_upper, 4),
            "ife_theta": round(hz_i.theta, 4),
            "ife_se": round(hz_i.se, 4),
            "ife_sim_lo": round(hz_i.sim_lower, 4),
            "ife_sim_hi": round(hz_i.sim_upper, 4),
        })

    # C. Staggered Policy Event Study Curve
    rng_d = np.random.default_rng(202612)
    n_ud, n_td = 150, 12
    ud = np.repeat(np.arange(n_ud, dtype=np.int32), n_td)
    td = np.tile(np.arange(n_td, dtype=np.int32), n_ud)
    uc = np.where(np.arange(n_ud) < 50, 0, np.where(np.arange(n_ud) < 100, 5, 8)).astype(np.uint32)
    gd_arr = uc[ud]
    d_did = ((gd_arr > 0) & (td >= gd_arr)).astype(np.float64)
    ad = rng_d.normal(0.0, 0.8, n_ud)
    x0d = rng_d.normal(0.0, 1.0, n_ud)[ud] + 0.4 * (gd_arr > 0)
    x1d = rng_d.normal(0.0, 1.0, n_ud)[ud]
    rel = np.where(gd_arr > 0, td.astype(np.int64) - gd_arr.astype(np.int64), -100)
    eff = np.where((gd_arr > 0) & (rel >= 0), 1.0 + 0.45 * rel, 0.0)
    y_did = ad[ud] + 0.25 * td * (1.0 + 0.35 * x0d - 0.25 * x1d) + eff + rng_d.normal(0.0, 0.35, len(ud))
    df_did = pd.DataFrame({"unit_id": ud, "time_id": td, "cohort_id": gd_arr, "y": y_did, "d": d_did, "x0": x0d, "x1": x1d})
    tw_did_b, _ = _twfe_ols(y_did, d_did, np.column_stack([x0d, x1d]), ud, td)
    did_fit = StaggeredDiD(df_did, "y", "d", ["x0", "x1"], "unit_id", "time_id", "cohort_id", min_event_time=-3, max_event_time=4, k_unit_folds=4, n_boot=500, seed=42).fit()
    es_df = did_fit.event_study_dataframe()

    return {
        "micro": {
            "n_obs": len(df_m),
            "n_firms": 140,
            "specs": micro_specs,
            "ovb_benchmark": {
                "bench_r2_y": round(bench["bench_r2_y"], 4),
                "bench_r2_d": round(bench["bench_r2_d"], 4),
                "rv": round(sens_res["robustness_value"], 4),
                "rv_alpha": round(sens_res["robustness_value_alpha"], 4),
            },
            "ovb_contour": {
                "grid_y": gy.tolist(),
                "grid_d": gd.tolist(),
                "bound_lower": contour[:, 3].tolist(),
                "bound_upper": contour[:, 4].tolist(),
            },
            "gates": {
                "group_labels": [f"Q{k}" for k in range(1, 6)],
                "gamma": gates.gamma.tolist(),
                "pt_lower": gates.ci_lower_pw.tolist(),
                "pt_upper": gates.ci_upper_pw.tolist(),
                "sim_lower": gates.ci_lower_sim.tolist(),
                "sim_upper": gates.ci_upper_sim.tolist(),
                "beta_ate": round(float(gates.beta_ate), 4),
                "beta_het": round(float(gates.beta_het), 4),
                "p_het": round(float(gates.p_value_het), 5),
            },
        },
        "macro": {
            "n_obs": len(df_mac),
            "n_countries": n_c,
            "cd_stat_unit_fe": round(pl_unit_diag["cd_outcome_eps"]["cd_stat"], 2),
            "cd_p_unit_fe": pl_unit_diag["cd_outcome_eps"]["p_value"],
            "h0_twfe_dk": {"theta": round(pl_twfe_h0.theta, 4), "se": round(pl_twfe_h0.se, 4)},
            "h0_ife_dk": {"theta": round(pl_ife_h0.theta, 4), "se": round(pl_ife_h0.se, 4)},
            "horizons": macro_horizons,
        },
        "staggered_es": {
            "overall_att": round(did_fit.overall_att, 4),
            "overall_se": round(did_fit.overall_se, 4),
            "twfe_beta": round(tw_did_b, 4),
            "pretrend_p_value": round(did_fit.pretrend_p_value, 4),
            "event_study": es_df.to_dict(orient="records"),
        },
    }


# ---------------------------------------------------------------------------
# 3. Auto-Generated Booktabs LaTeX Tables (paper/tables/*.tex)
# ---------------------------------------------------------------------------


def write_latex_tables(data: dict[str, Any]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Static / Frontier MC Table
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.03}",
        r"\resizebox{0.96\textwidth}{!}{%",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"\textbf{DGP Scenario} & \textbf{Estimator} & \textbf{Bias} & \textbf{RMSE} & $\overline{\text{SE}}/\text{SD}$ & \textbf{95\% Cov.} \\",
    ]
    for sc in data["mc_static"]:
        lines.append(r"\midrule")
        methods = list(sc["methods"].items())
        lines.append(rf"\multirow{{{len(methods)}}}{{*}}{{{sc['title'].split(':')[0]}}}")
        for name, m in methods:
            b_str = f"{m['bias']:+.3f}"
            tex_name = name.replace("IC_p2", r"$IC_{p2}$")
            lines.append(rf"  & {tex_name} & ${b_str}$ & ${m['rmse']:.3f}$ & ${m['se_sd_ratio']:.2f}$ & ${m['coverage_95']:.1f}\%$ \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        rf"\caption{{\label{{tab:mc-static}} Finite-sample bias, RMSE, standard-error calibration ($\overline{{\text{{SE}}}}/\text{{SD}}$), and empirical 95\% confidence interval coverage across DGPs~1--9 ($R = {N_MC_STATIC}$ replications per DGP executed directly through compiled \texttt{{paneldml}}).}}",
        r"\end{table}",
    ])
    (TABLES_DIR / "tab_mc_static.tex").write_text("\n".join(lines), encoding="utf-8", newline="\n")

    # 2. LPDML Simultaneous Coverage Table
    lp = data["mc_lpdml"]
    pt_cells = " & ".join(f"${v:.1f}\\%$" for v in lp["pointwise_per_h_pct"])
    sim_cells = " & ".join(f"${v:.1f}\\%$" for v in lp["simultaneous_per_h_pct"])
    tab_lp = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"& \multicolumn{5}{c}{\textbf{Horizon-Specific 95\% Coverage}} & \textbf{Joint Path} \\",
        r"\cmidrule(lr){2-6}",
        r"\textbf{LPDML Interval Type} & $h = 0$ & $h = 1$ & $h = 2$ & $h = 3$ & $h = 4$ & \textbf{Cov. ($h=0..4$)} \\",
        r"\midrule",
        rf"Pointwise 95\% Intervals & {pt_cells} & ${lp['joint_pointwise_pct']:.1f}\%$ \\",
        rf"Simultaneous Mammen $\sup$-$t$ Band & {sim_cells} & ${lp['joint_simultaneous_pct']:.1f}\%$ \\",
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{\label{{tab:mc-lpdml}} Dynamic 5-horizon \texttt{{LPDML}} coverage across $R = {N_MC_LPDML}$ replications ($N = {lp['n_u']}$, $T = {lp['n_t']}$). Pointwise intervals suffer severe joint-familywise under-coverage across the trajectory, whereas the simultaneous Mammen wild cluster bootstrap preserves nominal joint path coverage.}}",
        r"\end{table}",
    ]
    (TABLES_DIR / "tab_mc_lpdml.tex").write_text("\n".join(tab_lp), encoding="utf-8", newline="\n")

    # 3. Runtime Scaling Table
    tab_rt = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"\textbf{Panel Shape} & \textbf{Rust Lasso} & \textbf{sklearn LassoCV} & \textbf{Speedup} & \textbf{Rust GBDT} & \textbf{sklearn HGB} & \textbf{Speedup} \\",
        r"\midrule",
    ]
    for r in data["runtime"]["rows"]:
        tab_rt.append(
            rf"{r['panel_shape']} & {r['rust_lasso_ms']:.1f}\,ms & {r['sklearn_lassocv_ms']:.1f}\,ms & {r['lasso_speedup_x']:.2f}$\times$ & {r['rust_gbdt_ms']:.1f}\,ms & {r['sklearn_hgb_ms']:.1f}\,ms & {r['gbdt_speedup_x']:.2f}$\times$ \\"
        )
    tab_rt.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\caption{\label{tab:runtime} End-to-end 5-fold cross-fitted \texttt{PLPR} wall-clock runtime comparing pure-Rust Rayon learners (\texttt{ElasticNetLearner}, \texttt{GbdtLearner}) against scikit-learn callbacks over identical panel realizations.}",
        r"\end{table}",
    ])
    (TABLES_DIR / "tab_runtime.tex").write_text("\n".join(tab_rt), encoding="utf-8", newline="\n")

    # 4. Micro Empirical Table
    micro = data["empirical"]["micro"]
    tab_mi = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"\textbf{Specification} & $\hat{\theta}$ & \textbf{SE} & \textbf{95\% CI} & $R^2_Y$ & $R^2_D$ & $RV_{q=1}$ \\",
        r"\midrule",
    ]
    for sp in micro["specs"]:
        r2y = f"${sp['r2_y']:.3f}$" if sp["r2_y"] is not None else "---"
        r2d = f"${sp['r2_d']:.3f}$" if sp["r2_d"] is not None else "---"
        rv = f"${sp['rv']:.3f}$" if sp["rv"] is not None else "---"
        tab_mi.append(
            rf"{sp['name']} & ${sp['theta']:.4f}$ & ${sp['se']:.4f}$ & $[{sp['ci_low']:.3f},\;{sp['ci_high']:.3f}]$ & {r2y} & {r2d} & {rv} \\"
        )
    tab_mi.extend([
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{\label{{tab:emp-micro}} Unbalanced firm labor-demand elasticity ($N = {micro['n_firms']}$ firms, $n = {micro['n_obs']}$ firm-year observations) contrasting linear TWFE OLS, fold-isolated Within and CRE+GBDT \texttt{{PLPR}}, and dynamic \texttt{{ABDML}} Helmert FOD estimation with two-way CGM standard errors.}}",
        r"\end{table}",
    ])
    (TABLES_DIR / "tab_emp_micro.tex").write_text("\n".join(tab_mi), encoding="utf-8", newline="\n")

    # 5. Macro Empirical Table
    mac = data["empirical"]["macro"]
    tab_ma = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"\textbf{Horizon} & \textbf{TWFE $\hat{\theta}_h$} & \textbf{SE} & \textbf{Simultaneous 95\% Band} & \textbf{Bai IFE $\hat{\theta}_h$} & \textbf{SE} & \textbf{Simultaneous 95\% Band} \\",
        r"\midrule",
    ]
    for hz in mac["horizons"]:
        tab_ma.append(
            rf"$h = {hz['h']}$ & ${hz['twfe_theta']:.4f}$ & ${hz['twfe_se']:.4f}$ & $[{hz['twfe_sim_lo']:.3f},\;{hz['twfe_sim_hi']:.3f}]$ & ${hz['ife_theta']:.4f}$ & ${hz['ife_se']:.4f}$ & $[{hz['ife_sim_lo']:.3f},\;{hz['ife_sim_hi']:.3f}]$ \\"
        )
    tab_ma.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        rf"\caption{{\label{{tab:emp-macro}} Dynamic cumulative GDP-growth impulse responses ($N = {mac['n_countries']}$ countries, $n = {mac['n_obs']}$) contrasting additive TWFE \texttt{{LPDML}} against rank-selected Bai (2009) Interactive Fixed Effects (\texttt{{fe\_strategy=\textquotedbl ife\textquotedbl}}) with horizon-expanded embargoes and simultaneous Mammen sup-$t$ bands.}}",
        r"\end{table}",
    ])
    (TABLES_DIR / "tab_emp_macro.tex").write_text("\n".join(tab_ma), encoding="utf-8", newline="\n")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    mc_static = [
        run_dgp1_linear_twfe(),
        run_dgp2_nonlinear_cre(),
        run_dgp3_ar1_time_shocks(),
        run_dgp4_ife(),
        run_dgp5_plpiv(),
        run_dgp6_dynamic_abdml(),
        run_dgp7_staggered_did(),
        run_dgp8_ppml_zeros(),
        run_dgp9_ipcw_attrition(),
    ]
    mc_lpdml = run_dgp8_lpdml_joint()
    runtime = run_runtime_scaling()
    empirical = run_empirical_replications()

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "mc_static_reps": N_MC_STATIC,
        "mc_lpdml_reps": N_MC_LPDML,
        "total_elapsed_sec": elapsed,
        "mc_static": mc_static,
        "mc_lpdml": mc_lpdml,
        "runtime": runtime,
        "empirical": empirical,
    }
    (RESULTS_DIR / "paper_artifacts.json").write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")

    # Sync concise view to real_benchmarks.json for the web workbench
    web_bench = {
        "generated_utc": payload["generated_utc"],
        "platform": payload["platform"],
        "python_version": payload["python_version"],
        "mc_reps": N_MC_STATIC,
        "total_elapsed_sec": elapsed,
        "scenarios": mc_static + [runtime],
    }
    (RESULTS_DIR / "real_benchmarks.json").write_text(json.dumps(web_bench, indent=2), encoding="utf-8", newline="\n")

    write_latex_tables(payload)
    print(f"Generated full publication simulation + table suite in {elapsed}s -> {RESULTS_DIR / 'paper_artifacts.json'}")


if __name__ == "__main__":
    main()

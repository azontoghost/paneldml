"""Reproducible native Rust+Python Monte Carlo and runtime benchmarks for paneldml.

Executes six empirical scenarios directly through the compiled `paneldml` extension module
and saves structured JSON + Markdown summary artifacts under `benchmarks/results/`.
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

from paneldml import IRM, PLPIV, PLPR, GbdtSpec, StaggeredDiD
from paneldml.cate import CATEPanel

N_MC_REPS = 15
OUT_DIR = Path(__file__).resolve().parent / "results"


def _mc_summary(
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
        "truth": truth,
        "mean_est": float(np.mean(e)),
        "bias": round(bias, 5),
        "rmse": round(rmse, 5),
        "emp_sd": round(sd, 5),
        "mean_se": round(mean_se, 5),
        "se_sd_ratio": round(mean_se / sd, 4) if sd > 1e-12 else 1.0,
        "coverage_95": round(cov * 100.0, 2),
    }
    if extra:
        out.update(extra)
    return out


def _twfe_ols(y: np.ndarray, d: np.ndarray, x: np.ndarray, unit_id: np.ndarray, time_id: np.ndarray) -> tuple[float, float]:
    """Fast balanced/unbalanced two-way within OLS baseline via alternating projections."""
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
    s2 = float(np.sum(resid ** 2) / max(1, len(y) - x_w.shape[1] - int(unit_id.max() + time_id.max() + 2)))
    xtx_inv = np.linalg.pinv(x_w.T @ x_w)
    se = float(np.sqrt(max(0.0, s2 * xtx_inv[0, 0])))
    return float(beta[0]), se


def run_s1_nonlinear_cre() -> dict[str, Any]:
    theta_true = 2.0
    n_u, n_t, p = 180, 12, 5
    res_twfe, res_lasso, res_gbdt = [], [], []
    se_twfe, se_lasso, se_gbdt = [], [], []

    for r in range(N_MC_REPS):
        rng = np.random.default_rng(1000 + r)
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

        b_tw, s_tw = _twfe_ols(y, d, x, u, t)
        res_twfe.append(b_tw)
        se_twfe.append(s_tw)

        f_l = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="cre", ml_y="rust_lasso", ml_d="rust_lasso", resampling="unit_kfold", n_folds=5, seed=42 + r).fit()
        res_lasso.append(f_l.theta)
        se_lasso.append(f_l.se)

        f_g = PLPR(
            df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="cre",
            ml_y=GbdtSpec(n_estimators=160, max_depth=4, learning_rate=0.07, l2_reg=0.2),
            ml_d=GbdtSpec(n_estimators=160, max_depth=4, learning_rate=0.07, l2_reg=0.2),
            resampling="unit_kfold", n_folds=5, seed=42 + r,
        ).fit()
        res_gbdt.append(f_g.theta)
        se_gbdt.append(f_g.se)

    return {
        "id": "s1_nonlinear_cre",
        "title": "S1: Nonlinear TWFE Confounding (Rust GBDT vs Lasso vs TWFE)",
        "n_obs": n_u * n_t,
        "reps": N_MC_REPS,
        "methods": {
            "Naive TWFE": _mc_summary(res_twfe, se_twfe, theta_true),
            "PLPR (CRE + Lasso)": _mc_summary(res_lasso, se_lasso, theta_true),
            "PLPR (CRE + Rust GBDT)": _mc_summary(res_gbdt, se_gbdt, theta_true),
        },
    }


def run_s2_ife_small_t() -> dict[str, Any]:
    theta_true = 1.5
    n_u, n_t, p = 80, 16, 4
    r_tw, s_tw, r_ife, s_ife, r_jk, s_jk = [], [], [], [], [], []

    for r in range(N_MC_REPS):
        rng = np.random.default_rng(2000 + r)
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

        f_tw = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="within", resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], seed=42 + r).fit()
        r_tw.append(f_tw.theta); s_tw.append(f_tw.se)

        f_i = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="ife", jackknife_bias_correct=False, resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], seed=42 + r).fit()
        r_ife.append(f_i.theta); s_ife.append(f_i.se)

        f_j = PLPR(df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="ife", jackknife_bias_correct=True, resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], seed=42 + r).fit()
        r_jk.append(f_j.theta); s_jk.append(f_j.se)

    return {
        "id": "s2_ife_small_t",
        "title": "S2: Rank-2 Interactive Fixed Effects at T=16 (Within vs IFE vs IFE+Jackknife)",
        "n_obs": n_u * n_t,
        "reps": N_MC_REPS,
        "methods": {
            "PLPR (Additive TWFE)": _mc_summary(r_tw, s_tw, theta_true),
            "PLPR (Bai IFE)": _mc_summary(r_ife, s_ife, theta_true),
            "PLPR (Bai IFE + Split-Panel Jackknife)": _mc_summary(r_jk, s_jk, theta_true),
        },
    }


def run_s3_endogenous_iv() -> dict[str, Any]:
    theta_true = 2.2
    n_u, n_t = 100, 12
    r_plpr, s_plpr, r_iv, s_iv, f_stats, ar_pvals = [], [], [], [], [], []

    for r in range(N_MC_REPS):
        rng = np.random.default_rng(3000 + r)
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

        f_ols = PLPR(df, "y", "d", ["x0", "x1", "x2"], fe=["unit_id", "time_id"], fe_strategy="within", resampling="two_way_kfold", n_folds=(4, 2), cluster=["unit_id", "time_id"], seed=42 + r).fit()
        r_plpr.append(f_ols.theta); s_plpr.append(f_ols.se)

        f_iv = PLPIV(df, "y", "d", ["x0", "x1", "x2"], z=["z"], fe=["unit_id", "time_id"], fe_strategy="within", resampling="two_way_kfold", n_folds=(4, 2), cluster=["unit_id", "time_id"], seed=42 + r).fit()
        r_iv.append(f_iv.theta); s_iv.append(f_iv.se)
        f_stats.append(f_iv.first_stage_f)
        ar_pvals.append(f_iv.ar_p_value)

    return {
        "id": "s3_endogenous_iv",
        "title": "S3: Endogenous Treatment & Bartik IV (PLPR vs PLPIV)",
        "n_obs": n_u * n_t,
        "reps": N_MC_REPS,
        "methods": {
            "PLPR (No IV)": _mc_summary(r_plpr, s_plpr, theta_true),
            "PLPIV (Robust IV)": _mc_summary(
                r_iv,
                s_iv,
                theta_true,
                {"mean_first_stage_f": round(float(np.mean(f_stats)), 2), "mean_ar_p_value": round(float(np.mean(ar_pvals)), 6)},
            ),
        },
    }


def run_s4_binary_irm_cate() -> dict[str, Any]:
    ate_true = 1.5
    n_u, n_t = 120, 10
    r_naive, s_naive, r_ate, s_ate, r_att, s_att, gates_sig = [], [], [], [], [], [], []

    for r in range(N_MC_REPS):
        rng = np.random.default_rng(4000 + r)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        x0 = rng.normal(0.0, 1.0, n)
        x1 = rng.normal(0.0, 1.0, n)
        x2 = rng.normal(0.0, 1.0, n)
        logits = 1.0 * x0 - 0.5 * x1
        d = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
        tau = 1.5 + 1.0 * x0
        g0 = 0.8 * np.sin(x0) + 0.6 * (x1 ** 2) + 0.9 * x0
        y = g0 + d * tau + rng.normal(0.0, 0.5, n)
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, "x0": x0, "x1": x1, "x2": x2})

        y1, y0 = y[d == 1], y[d == 0]
        r_naive.append(float(np.mean(y1) - np.mean(y0)))
        s_naive.append(float(np.sqrt(np.var(y1) / len(y1) + np.var(y0) / len(y0))))

        m_ate = IRM(df, "y", "d", ["x0", "x1", "x2"], "unit_id", "time_id", fe_strategy="cre", estimand="ate", ml_g0="rust_gbdt", ml_g1="rust_gbdt", ml_m="rust_lasso", n_folds=4, cluster=["unit_id"], seed=42 + r).fit()
        r_ate.append(m_ate.theta); s_ate.append(m_ate.se)

        m_att = IRM(df, "y", "d", ["x0", "x1", "x2"], "unit_id", "time_id", fe_strategy="cre", estimand="att", ml_g0="rust_gbdt", ml_g1="rust_gbdt", ml_m="rust_lasso", n_folds=4, cluster=["unit_id"], seed=42 + r).fit()
        r_att.append(m_att.theta); s_att.append(m_att.se)

        gates = CATEPanel(m_ate).gates(features=["x0", "x1", "x2"], n_groups=3, n_boot=200, seed=42 + r)
        gates_sig.append(float(gates.joint_heterogeneity_p_value < 0.05))

    return {
        "id": "s4_binary_irm_cate",
        "title": "S4: Binary Nonlinear Treatment IRM (ATE / ATT) & CATE GATES",
        "n_obs": n_u * n_t,
        "reps": N_MC_REPS,
        "methods": {
            "Naive Diff-in-Means": _mc_summary(r_naive, s_naive, ate_true),
            "IRM (ATE + Rust GBDT)": _mc_summary(
                r_ate, s_ate, ate_true,
                {"gates_power_pct": round(100.0 * float(np.mean(gates_sig)), 1)},
            ),
            "IRM (ATT + Rust GBDT)": _mc_summary(r_att, s_att, ate_true),
        },
    }


def run_s5_staggered_did() -> dict[str, Any]:
    # Post-event e in {0, 1, 2, 3} with ramp 1.0 + 0.5*e across treated cohorts
    n_u, n_t = 120, 10
    r_tw, s_tw, r_did, s_did, pre_pass = [], [], [], [], []
    truth_overall = 1.75  # average over cohort-relative post periods e=0..3

    for r in range(N_MC_REPS):
        rng = np.random.default_rng(5000 + r)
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
        truth_post = float(np.mean(dyn[(g > 0) & (rel >= 0) & (rel <= 3)]))
        truth_overall = truth_post

        y = alpha[u] + 0.25 * t * (1.0 + 0.4 * x0 - 0.3 * x1) + dyn + rng.normal(0.0, 0.35, len(u))
        df = pd.DataFrame({"unit_id": u, "time_id": t, "cohort_id": g, "y": y, "d": d, "x0": x0, "x1": x1})

        b_tw, se_t = _twfe_ols(y, d, np.column_stack([x0, x1]), u, t)
        r_tw.append(b_tw); s_tw.append(se_t)

        did = StaggeredDiD(
            df, "y", "d", ["x0", "x1"], "unit_id", "time_id", "cohort_id",
            control_group="not_yet_treated", min_event_time=-3, max_event_time=3,
            k_unit_folds=4, n_boot=300, seed=42 + r,
        ).fit()
        r_did.append(did.overall_att)
        s_did.append(did.overall_se)
        pre_pass.append(float(did.pretrend_p_value > 0.05))

    return {
        "id": "s5_staggered_did",
        "title": "S5: Staggered Adoption Dynamic Ramp (Naive TWFE vs StaggeredDiD)",
        "n_obs": n_u * n_t,
        "reps": N_MC_REPS,
        "methods": {
            "Naive Static TWFE": _mc_summary(r_tw, s_tw, truth_overall),
            "StaggeredDiD (DR Not-Yet-Treated)": _mc_summary(
                r_did, s_did, truth_overall,
                {"pretrend_pass_pct": round(100.0 * float(np.mean(pre_pass)), 1)},
            ),
        },
    }


def run_s6_runtime_speedup() -> dict[str, Any]:
    rows = []
    for n_u, n_t, p in [(200, 15, 12), (400, 15, 12)]:
        rng = np.random.default_rng(6000 + n_u)
        n = n_u * n_t
        u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
        t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
        x = rng.normal(0.0, 1.0, (n, p))
        alpha = rng.normal(0.0, 0.9, n_u)
        d = 0.7 * x[:, 0] - 0.5 * x[:, 1] + alpha[u] + rng.normal(0.0, 0.8, n)
        y = 1.8 * d + 1.1 * x[:, 0] + 0.6 * (x[:, 1] ** 2 - 1.0) + alpha[u] + rng.normal(0.0, 0.7, n)
        df = pd.DataFrame({"unit_id": u, "time_id": t, "y": y, "d": d, **{f"x{j}": x[:, j] for j in range(p)}})
        x_cols = [f"x{j}" for j in range(p)]

        def _time_fit(ml_spec: Any) -> float:
            t0 = time.perf_counter()
            PLPR(
                df, "y", "d", x_cols, fe=["unit_id", "time_id"], fe_strategy="within",
                ml_y=ml_spec, ml_d=ml_spec, resampling="unit_kfold", n_folds=5, seed=42,
            ).fit()
            return round((time.perf_counter() - t0) * 1000.0, 2)

        ms_rust_lasso = _time_fit("rust_lasso")
        ms_sk_lasso = _time_fit(LassoCV(cv=5, n_alphas=40, random_state=42))
        ms_rust_gbdt = _time_fit(GbdtSpec(n_estimators=80, max_depth=3, learning_rate=0.08))
        ms_sk_gbdt = _time_fit(HistGradientBoostingRegressor(max_iter=80, max_depth=3, learning_rate=0.08, random_state=42))

        rows.append({
            "panel_shape": f"{n_u}x{n_t} (n={n}, p={p})",
            "n_obs": n,
            "rust_lasso_ms": ms_rust_lasso,
            "sklearn_lassocv_ms": ms_sk_lasso,
            "lasso_speedup_x": round(ms_sk_lasso / max(ms_rust_lasso, 0.01), 2),
            "rust_gbdt_ms": ms_rust_gbdt,
            "sklearn_hgb_ms": ms_sk_gbdt,
            "gbdt_speedup_x": round(ms_sk_gbdt / max(ms_rust_gbdt, 0.01), 2),
        })

    return {
        "id": "s6_runtime_speedup",
        "title": "S6: Native Rust Rayon vs scikit-learn PLPR Wall-Clock Runtime",
        "rows": rows,
    }


def write_markdown_summary(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Measured Native Rust + Python Benchmarks (`paneldml`)",
        "",
        f"- **Generated (UTC):** {payload['generated_utc']}",
        f"- **Platform:** {payload['platform']} / Python {payload['python_version']}",
        f"- **Monte Carlo Replications per Scenario:** {payload['mc_reps']}",
        "",
    ]
    for sc in payload["scenarios"]:
        lines.append(f"## {sc['title']}")
        lines.append("")
        if "methods" in sc:
            lines.append("| Method | Truth | Mean Est | Bias | RMSE | Mean SE | 95% Cov |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for name, m in sc["methods"].items():
                lines.append(
                    f"| {name} | {m['truth']:.3f} | {m['mean_est']:.4f} | {m['bias']:+.4f} | {m['rmse']:.4f} | {m['mean_se']:.4f} | {m['coverage_95']:.1f}% |"
                )
            lines.append("")
        elif "rows" in sc:
            lines.append("| Panel | Rust Lasso (ms) | sklearn LassoCV (ms) | Speedup | Rust GBDT (ms) | sklearn HGB (ms) | Speedup |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for r in sc["rows"]:
                lines.append(
                    f"| {r['panel_shape']} | {r['rust_lasso_ms']:.1f} | {r['sklearn_lassocv_ms']:.1f} | {r['lasso_speedup_x']:.2f}x | {r['rust_gbdt_ms']:.1f} | {r['sklearn_hgb_ms']:.1f} | {r['gbdt_speedup_x']:.2f}x |"
                )
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    scenarios = [
        run_s1_nonlinear_cre(),
        run_s2_ife_small_t(),
        run_s3_endogenous_iv(),
        run_s4_binary_irm_cate(),
        run_s5_staggered_did(),
        run_s6_runtime_speedup(),
    ]
    elapsed = round(time.perf_counter() - t_start, 2)
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "mc_reps": N_MC_REPS,
        "total_elapsed_sec": elapsed,
        "scenarios": scenarios,
    }
    json_path = OUT_DIR / "real_benchmarks.json"
    md_path = OUT_DIR / "SUMMARY.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
    write_markdown_summary(payload, md_path)
    print(f"Completed all 6 benchmark suites in {elapsed}s -> {json_path}")


if __name__ == "__main__":
    main()

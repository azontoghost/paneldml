"""Public empirical dataset replication using compiled paneldml estimators.

Dataset: Grunfeld (1958) US corporate investment panel (`statsmodels.datasets.grunfeld`),
consisting of n = 220 firm-year observations (11 manufacturing firms, 1935-1954).
Estimates the elasticity of gross corporate investment (`invest`) with respect to
firm market value (`value`) controlling flexibly for physical capital stock (`capital`)
and two-way fixed effects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
PY_DIR = ROOT / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import paneldml as pdml  # noqa: E402
from paneldml.cate import CATEPanel  # noqa: E402

RESULTS_DIR = ROOT / "benchmarks" / "results"
TABLES_DIR = ROOT / "paper" / "tables"


def twfe_ols_baseline(df: pd.DataFrame) -> dict[str, float]:
    """Exact two-way FE OLS on log_invest ~ log_value + log_capital with firm-clustered SE."""
    fe_firm = pd.get_dummies(df["unit_id"], prefix="u", drop_first=True, dtype=float)
    fe_year = pd.get_dummies(df["time_id"], prefix="t", drop_first=True, dtype=float)
    X = pd.concat([df[["log_value", "log_capital"]], fe_firm, fe_year], axis=1)
    X = sm.add_constant(X)
    model = sm.OLS(df["log_invest"], X).fit(
        cov_type="cluster",
        cov_kwds={"groups": df["unit_id"].to_numpy()},
    )
    return {
        "theta": float(model.params["log_value"]),
        "se": float(model.bse["log_value"]),
        "r2": float(model.rsquared),
        "n_obs": int(model.nobs),
    }


def _build_grunfeld_df() -> pd.DataFrame:
    raw = sm.datasets.grunfeld.load_pandas().data.copy()
    raw["firm_str"] = raw["firm"].astype(str)
    firms = sorted(raw["firm_str"].unique())
    firm_map = {name: idx for idx, name in enumerate(firms)}
    raw["unit_id"] = raw["firm_str"].map(firm_map).astype(np.int32)
    raw["time_id"] = (raw["year"].astype(int) - int(raw["year"].min())).astype(np.int32)
    raw = raw.sort_values(["unit_id", "time_id"]).reset_index(drop=True)

    raw["log_invest"] = np.log(raw["invest"].astype(float))
    raw["log_value"] = np.log(raw["value"].astype(float))
    raw["log_capital"] = np.log(raw["capital"].astype(float))
    raw["log_capital_sq"] = raw["log_capital"] ** 2
    yr = raw["year"].astype(float)
    raw["year_z"] = (yr - yr.mean()) / yr.std(ddof=0)
    return raw


def format_grunfeld_latex(res: dict[str, Any]) -> str:
    rows = res["models"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Public Empirical Replication: Grunfeld Corporate Investment Elasticity ($N=11$ firms, $T=20$ years, $n=220$).}",
        r"\label{tab:emp_grunfeld}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"Method & Specification & $\hat{\theta}$ (Val.\ Elast.) & SE & $t$-stat & Sample $n$ & Key Diagnostic / Metric \\",
        r"\midrule",
    ]
    for m in rows:
        t_stat = m["theta"] / m["se"] if m["se"] > 0 else float("nan")
        lines.append(
            f"{m['method']} & {m['spec']} & {m['theta']:.4f} & {m['se']:.4f} & {t_stat:.2f} & {m['n_obs']} & {m['diag']} \\\\"
        )
    pt = res["policy_tree"]
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\par\vspace{0.35em}",
        r"\begin{minipage}{\textwidth}\footnotesize",
        rf"\textit{{Notes:}} Dependent variable is $\log(\text{{invest}})$ (or level $\text{{invest}}$ for \code{{PPML\_DML}}); treatment is $\log(\text{{value}})$; nonlinear controls include $\log(\text{{capital}})$ and $\log(\text{{capital}})^2$. Depth-2 \code{{PolicyTree}} on \code{{PLPR}} scores yields optimal value {pt['policy_value']:.4f} (SE {pt['policy_se']:.4f}, treated share {pt['treated_share'] * 100:.1f}\%, root split on \code{{{pt['root_feature_tex']}}}).",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    df = _build_grunfeld_df()
    x_cols = ["log_capital", "log_capital_sq", "year_z"]

    # 1. Linear TWFE OLS
    ols = twfe_ols_baseline(df)

    # 2. PLPR (Within + Rust ElasticNet + two-way CGM + OVB Sensitivity)
    plpr_w = pdml.PLPR(
        df,
        y="log_invest",
        d="log_value",
        x=x_cols,
        fe=["unit_id", "time_id"],
        fe_strategy="within",
        ml_y="rust_lasso",
        ml_d="rust_lasso",
        resampling="unit_kfold",
        n_folds=5,
        cluster=["unit_id", "time_id"],
        n_reps=3,
        seed=42,
    ).fit()
    sens = plpr_w.sensitivity(r2_y=0.05, r2_d=0.05, theta_null=0.0)
    rv_val = float(sens.get("robustness_value", sens.get("rv", 0.0)))
    rv_alpha_val = float(sens.get("robustness_value_alpha", sens.get("rv_alpha", 0.0)))

    # 3. PLPR (CRE + Rust GBDT + two-way CGM)
    plpr_cre = pdml.PLPR(
        df,
        y="log_invest",
        d="log_value",
        x=["log_capital", "log_capital_sq"],
        fe=["unit_id", "time_id"],
        fe_strategy="cre",
        ml_y="rust_gbdt",
        ml_d="rust_gbdt",
        resampling="unit_kfold",
        n_folds=5,
        cluster=["unit_id", "time_id"],
        n_reps=3,
        seed=42,
    ).fit()

    # 4. ABDML (Helmert FOD dynamic panel)
    ab = pdml.ABDML(
        df,
        y="log_invest",
        d="log_value",
        x=["log_capital", "log_capital_sq"],
        unit_id="unit_id",
        time_id="time_id",
        n_lags=2,
        include_lagged_y=True,
        absorb_time_fe=True,
        k_unit_folds=5,
        cluster=["unit_id", "time_id"],
        n_reps=3,
        seed=42,
    ).fit()

    # 5. PPML_DML on level investment
    ppml = pdml.PPML_DML(
        df,
        y="invest",
        d="log_value",
        x=["log_capital", "log_capital_sq"],
        fe=["unit_id", "time_id"],
        ml_y="rust_lasso",
        ml_d="rust_lasso",
        resampling="unit_kfold",
        n_folds=5,
        cluster=["unit_id", "time_id"],
        n_reps=3,
        seed=42,
    ).fit()

    # 6. PolicyTree on PLPR within scores
    cate = CATEPanel(plpr_w)
    tree = cate.fit_policy_tree(
        moderators=["log_capital", "year_z"],
        depth=2,
        unit_cost=0.5,
        min_leaf_share=0.15,
    )

    payload: dict[str, Any] = {
        "dataset": "statsmodels.datasets.grunfeld",
        "n_obs": int(len(df)),
        "n_firms": int(df["unit_id"].nunique()),
        "n_years": int(df["time_id"].nunique()),
        "models": [
            {
                "method": "TWFE OLS",
                "spec": "Unit + Year FE (Firm cl.)",
                "theta": ols["theta"],
                "se": ols["se"],
                "n_obs": ols["n_obs"],
                "diag": f"$R^2 = {ols['r2']:.3f}$",
            },
            {
                "method": r"\code{PLPR} (Within)",
                "spec": r"\code{rust\_lasso}, 2-way CGM",
                "theta": float(plpr_w.theta),
                "se": float(plpr_w.se),
                "n_obs": int(len(df)),
                "diag": f"$RV_{{q=1}} = {rv_val:.3f}$",
            },
            {
                "method": r"\code{PLPR} (CRE)",
                "spec": r"\code{rust\_gbdt}, 2-way CGM",
                "theta": float(plpr_cre.theta),
                "se": float(plpr_cre.se),
                "n_obs": int(len(df)),
                "diag": "Mundlak Nonlinear",
            },
            {
                "method": r"\code{ABDML} (FOD)",
                "spec": "Helmert, $L=2$ lags",
                "theta": float(ab.theta),
                "se": float(ab.se),
                "n_obs": int(ab.n_obs),
                "diag": f"1st-stage $F = {float(ab.first_stage_f):.1f}$",
            },
            {
                "method": r"\code{PPML\_DML}",
                "spec": r"Level \code{invest}, 2-way FE",
                "theta": float(ppml.theta),
                "se": float(ppml.se),
                "n_obs": int(ppml._raw_res.n_obs),
                "diag": f"IRLS iters $= {int(ppml._raw_res.iterations)}$",
            },
        ],
        "sensitivity": {
            "rv": rv_val,
            "rv_alpha": rv_alpha_val,
            "bound_lower": float(sens.get("bound_lower", 0.0)),
            "bound_upper": float(sens.get("bound_upper", 0.0)),
        },
        "policy_tree": {
            "depth": int(tree.depth),
            "unit_cost": 0.5,
            "policy_value": float(tree.policy_value),
            "policy_se": float(tree.policy_se),
            "always_treat_value": float(tree.always_treat_value),
            "gain_over_always_treat": float(tree.gain_over_always_treat),
            "treated_share": float(tree.treated_share),
            "root_feature": str(tree.root_feature),
            "root_feature_tex": str(tree.root_feature).replace("_", r"\_"),
            "root_threshold": float(tree.root_threshold),
            "rules": list(tree.rules),
        },
    }

    json_path = RESULTS_DIR / "public_grunfeld.json"
    tex_path = TABLES_DIR / "tab_emp_grunfeld.tex"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tex_path.write_text(format_grunfeld_latex(payload), encoding="utf-8")
    print(f"Wrote {json_path} and {tex_path}")
    for m in payload["models"]:
        print(f"  {m['method']}: theta={m['theta']:.4f}, se={m['se']:.4f}, n={m['n_obs']}, {m['diag']}")
    print(
        f"  PolicyTree: value={payload['policy_tree']['policy_value']:.4f}, "
        f"se={payload['policy_tree']['policy_se']:.4f}, "
        f"treated={payload['policy_tree']['treated_share']:.1%}"
    )


if __name__ == "__main__":
    main()

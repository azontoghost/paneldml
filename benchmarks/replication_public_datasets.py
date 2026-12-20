"""Public archival empirical dataset replications using compiled paneldml estimators.

Replicates three classic, publicly distributed longitudinal panels:
1. Grunfeld (1958) US Corporate Investment Panel (`statsmodels.datasets.grunfeld`):
   N = 11 firms, T = 20 years, n = 220.
2. Vella & Verbeek (1998) NLSY Union Wage Micro-Panel (`plm::Males`):
   N = 545 young men, T = 8 years, n = 4,360.
3. Cincera (1997) International Firm R&D & Patent Count Panel (`Ecdat::PatentsRD`):
   N = 181 firms, T = 9 years, n = 1,629 (216 structural zeros).

Downloaded Rdatasets tables are cached under `benchmarks/cache/` for offline reruns.
Outputs:
- `benchmarks/results/public_grunfeld.json`
- `benchmarks/results/public_replications.json`
- `paper/tables/tab_emp_grunfeld.tex`
- `paper/tables/tab_emp_archival.tex`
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
try:
    import paneldml as pdml  # noqa: E402
    from paneldml.cate import CATEPanel  # noqa: E402
except ImportError:
    if str(PY_DIR) not in sys.path:
        sys.path.insert(0, str(PY_DIR))
    import paneldml as pdml  # noqa: E402
    from paneldml.cate import CATEPanel  # noqa: E402

RESULTS_DIR = ROOT / "benchmarks" / "results"
CACHE_DIR = ROOT / "benchmarks" / "cache"
TABLES_DIR = ROOT / "paper" / "tables"


def _load_rdataset_cached(item: str, package: str) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{package}_{item}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path)
    df = sm.datasets.get_rdataset(item, package).data.copy()
    df.to_csv(cache_path, index=False)
    return df


def _twfe_ols(
    df: pd.DataFrame,
    y_col: str,
    d_col: str,
    x_cols: list[str],
    unit_col: str = "unit_id",
    time_col: str = "time_id",
) -> dict[str, Any]:
    """Exact two-way FE OLS with unit-clustered standard errors."""
    fe_u = pd.get_dummies(df[unit_col], prefix="u", drop_first=True, dtype=float)
    fe_t = pd.get_dummies(df[time_col], prefix="t", drop_first=True, dtype=float)
    X = pd.concat([df[[d_col] + x_cols], fe_u, fe_t], axis=1)
    X = sm.add_constant(X)
    model = sm.OLS(df[y_col], X).fit(
        cov_type="cluster",
        cov_kwds={"groups": df[unit_col].to_numpy()},
    )
    return {
        "theta": float(model.params[d_col]),
        "se": float(model.bse[d_col]),
        "r2": float(model.rsquared),
        "n_obs": int(model.nobs),
    }


def _build_grunfeld_df() -> pd.DataFrame:
    raw = sm.datasets.grunfeld.load_pandas().data.copy()
    firms = sorted(raw["firm"].astype(str).unique())
    raw["unit_id"] = raw["firm"].astype(str).map({k: i for i, k in enumerate(firms)}).astype(np.int32)
    raw["time_id"] = (raw["year"].astype(int) - int(raw["year"].min())).astype(np.int32)
    raw = raw.sort_values(["unit_id", "time_id"]).reset_index(drop=True)
    raw["log_invest"] = np.log(raw["invest"].astype(float))
    raw["log_value"] = np.log(raw["value"].astype(float))
    raw["log_capital"] = np.log(raw["capital"].astype(float))
    raw["log_capital_sq"] = raw["log_capital"] ** 2
    yr = raw["year"].astype(float)
    raw["year_z"] = (yr - yr.mean()) / yr.std(ddof=0)
    return raw


def run_grunfeld() -> dict[str, Any]:
    df = _build_grunfeld_df()
    x_cols = ["log_capital", "log_capital_sq", "year_z"]
    ols = _twfe_ols(df, "log_invest", "log_value", ["log_capital"])

    plpr_w = pdml.PLPR(
        df, y="log_invest", d="log_value", x=x_cols,
        fe=["unit_id", "time_id"], fe_strategy="within",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=5,
        cluster=["unit_id", "time_id"], n_reps=3, seed=42,
    ).fit()
    sens = plpr_w.sensitivity(r2_y=0.05, r2_d=0.05, theta_null=0.0)
    rv_val = float(sens.get("robustness_value", sens.get("rv", 0.0)))
    rv_alpha_val = float(sens.get("robustness_value_alpha", sens.get("rv_alpha", 0.0)))

    plpr_cre = pdml.PLPR(
        df, y="log_invest", d="log_value", x=["log_capital", "log_capital_sq"],
        fe=["unit_id", "time_id"], fe_strategy="cre",
        ml_y="rust_gbdt", ml_d="rust_gbdt",
        resampling="unit_kfold", n_folds=5,
        cluster=["unit_id", "time_id"], n_reps=3, seed=42,
    ).fit()

    ab = pdml.ABDML(
        df, y="log_invest", d="log_value", x=["log_capital", "log_capital_sq"],
        unit_id="unit_id", time_id="time_id",
        n_lags=2, include_lagged_y=True, absorb_time_fe=True,
        k_unit_folds=5, cluster=["unit_id", "time_id"], n_reps=3, seed=42,
    ).fit()

    ppml = pdml.PPML_DML(
        df, y="invest", d="log_value", x=["log_capital", "log_capital_sq"],
        fe=["unit_id", "time_id"],
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=5,
        cluster=["unit_id", "time_id"], n_reps=3, seed=42,
    ).fit()

    cate = CATEPanel(plpr_w)
    tree = cate.fit_policy_tree(
        moderators=["log_capital", "year_z"], depth=2, unit_cost=0.5, min_leaf_share=0.15,
    )

    return {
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


def run_nlsy_males() -> dict[str, Any]:
    raw = _load_rdataset_cached("Males", "plm")
    workers = sorted(raw["nr"].unique())
    raw["unit_id"] = raw["nr"].map({k: i for i, k in enumerate(workers)}).astype(np.int32)
    raw["time_id"] = (raw["year"].astype(int) - int(raw["year"].min())).astype(np.int32)
    raw["union_d"] = (raw["union"].astype(str) == "yes").astype(np.float64)
    raw["married_d"] = (raw["married"].astype(str) == "yes").astype(np.float64)
    raw["health_d"] = (raw["health"].astype(str) == "yes").astype(np.float64)
    raw["exper"] = raw["exper"].astype(np.float64)
    raw["exper_sq"] = raw["exper"] ** 2
    raw["school"] = raw["school"].astype(np.float64)
    raw["wage"] = raw["wage"].astype(np.float64)
    ind_yr_vals = (raw["industry"].astype(str) + "_" + raw["year"].astype(str))
    ind_yr_map = {k: i for i, k in enumerate(sorted(ind_yr_vals.unique()))}
    raw["ind_year"] = ind_yr_vals.map(ind_yr_map).astype(np.int32)
    df = raw.sort_values(["unit_id", "time_id"]).reset_index(drop=True)

    # 1. Linear TWFE OLS (omit time-invariant school inside pure within OLS)
    ols = _twfe_ols(df, "wage", "union_d", ["exper", "exper_sq", "married_d", "health_d"])

    # 2. PLPR (Within, worker + industry#year FE, two-way CGM)
    plpr_w = pdml.PLPR(
        df, y="wage", d="union_d", x=["exper", "exper_sq", "married_d", "health_d"],
        fe=["unit_id", "ind_year"], fe_strategy="within",
        ml_y="rust_gbdt", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=5,
        cluster=["unit_id", "time_id"], n_reps=3, seed=42,
    ).fit()
    sens = plpr_w.sensitivity(r2_y=0.05, r2_d=0.05, theta_null=0.0)
    rv_val = float(sens.get("robustness_value", sens.get("rv", 0.0)))

    # 3. Binary IRM (CRE + Hájek AIPW) ATE & ATT
    x_cre = ["school", "exper", "exper_sq", "married_d", "health_d"]
    irm_ate = pdml.IRM(
        df, y="wage", d="union_d", x=x_cre,
        unit_id="unit_id", time_id="time_id",
        fe_strategy="cre", estimand="ate",
        ml_g0="rust_gbdt", ml_g1="rust_gbdt", ml_m="rust_lasso",
        resampling="unit_kfold", n_folds=5,
        cluster=["unit_id", "time_id"], trimming_threshold=0.02,
        n_reps=3, seed=42,
    ).fit()

    irm_att = pdml.IRM(
        df, y="wage", d="union_d", x=x_cre,
        unit_id="unit_id", time_id="time_id",
        fe_strategy="cre", estimand="att",
        ml_g0="rust_gbdt", ml_g1="rust_gbdt", ml_m="rust_lasso",
        resampling="unit_kfold", n_folds=5,
        cluster=["unit_id", "time_id"], trimming_threshold=0.02,
        n_reps=3, seed=42,
    ).fit()

    # 4. CATE quintile GATES + depth-2 PolicyTree on IRM ATE doubly robust scores
    cate = CATEPanel(irm_ate)
    gates = cate.gates(features=["school", "exper", "married_d"], n_groups=5, n_boot=400, seed=42)
    tree = cate.fit_policy_tree(
        moderators=["school", "exper"], depth=2, unit_cost=0.05, min_leaf_share=0.10,
    )

    return {
        "dataset": "plm::Males (Vella & Verbeek 1998)",
        "n_obs": int(len(df)),
        "n_workers": int(df["unit_id"].nunique()),
        "n_years": int(df["time_id"].nunique()),
        "union_share": float(df["union_d"].mean()),
        "models": [
            {
                "method": "TWFE OLS",
                "spec": "Worker + Year FE (Worker cl.)",
                "theta": ols["theta"],
                "se": ols["se"],
                "n_obs": ols["n_obs"],
                "diag": f"$R^2 = {ols['r2']:.3f}$",
            },
            {
                "method": r"\code{PLPR} (Within)",
                "spec": r"Worker + Ind$\times$Yr, GBDT",
                "theta": float(plpr_w.theta),
                "se": float(plpr_w.se),
                "n_obs": int(len(df)),
                "diag": f"$RV_{{q=1}} = {rv_val:.3f}$",
            },
            {
                "method": r"\code{IRM} (ATE)",
                "spec": r"CRE, H\'ajek AIPW, 2-way CGM",
                "theta": float(irm_ate.theta),
                "se": float(irm_ate.se),
                "n_obs": int(len(df)),
                "diag": f"GATES $p = {float(gates.p_value_het):.4f}$",
            },
            {
                "method": r"\code{IRM} (ATT)",
                "spec": r"CRE, H\'ajek AIPW, 2-way CGM",
                "theta": float(irm_att.theta),
                "se": float(irm_att.se),
                "n_obs": int(len(df)),
                "diag": f"Treated $= {df['union_d'].mean() * 100:.1f}\\%$",
            },
        ],
        "gates": {
            "beta_ate": float(gates.beta_ate),
            "beta_het": float(gates.beta_het),
            "p_value_het": float(gates.p_value_het),
            "gamma": [float(v) for v in gates.gamma],
        },
        "policy_tree": {
            "depth": int(tree.depth),
            "unit_cost": 0.05,
            "policy_value": float(tree.policy_value),
            "policy_se": float(tree.policy_se),
            "always_treat_value": float(tree.always_treat_value),
            "gain_over_always_treat": float(tree.gain_over_always_treat),
            "treated_share": float(tree.treated_share),
            "root_feature": str(tree.root_feature),
            "root_threshold": float(tree.root_threshold),
            "rules": list(tree.rules),
        },
        "sensitivity": {"rv": rv_val},
    }


def run_patents_rd() -> dict[str, Any]:
    raw = _load_rdataset_cached("PatentsRD", "Ecdat")
    firms = sorted(raw["fi"].unique())
    raw["unit_id"] = raw["fi"].map({k: i for i, k in enumerate(firms)}).astype(np.int32)
    raw["time_id"] = (raw["year"].astype(int) - int(raw["year"].min())).astype(np.int32)
    raw["patent"] = raw["patent"].astype(np.float64)
    raw["log1p_patent"] = np.log1p(raw["patent"])
    raw["rdexp"] = raw["rdexp"].astype(np.float64)
    raw["spil"] = raw["spil"].astype(np.float64)
    raw["spil_sq"] = raw["spil"] ** 2
    df = raw.sort_values(["unit_id", "time_id"]).reset_index(drop=True)
    n_zeros = int((df["patent"] == 0).sum())

    # 1. Log(1 + patent) TWFE OLS on full sample
    ols_log1p = _twfe_ols(df, "log1p_patent", "rdexp", ["spil", "spil_sq"])

    # 2. Truncated positive-only log(patent) PLPR (drops all structural zeros)
    df_pos = df[df["patent"] > 0].copy().reset_index(drop=True)
    df_pos["log_patent"] = np.log(df_pos["patent"])
    plpr_pos = pdml.PLPR(
        df_pos, y="log_patent", d="rdexp", x=["spil", "spil_sq"],
        fe=["unit_id", "time_id"], fe_strategy="within",
        ml_y="rust_gbdt", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=5,
        cluster=["unit_id", "time_id"], n_reps=3, seed=42,
    ).fit()

    # 3. Zero-preserving PPML_DML on full level patent counts
    ppml = pdml.PPML_DML(
        df, y="patent", d="rdexp", x=["spil", "spil_sq"],
        fe=["unit_id", "time_id"],
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=5,
        cluster=["unit_id", "time_id"], n_reps=3, seed=42,
    ).fit()

    return {
        "dataset": "Ecdat::PatentsRD (Cincera 1997)",
        "n_obs": int(len(df)),
        "n_firms": int(df["unit_id"].nunique()),
        "n_years": int(df["time_id"].nunique()),
        "n_zeros": n_zeros,
        "models": [
            {
                "method": r"$\log(1{+}Y)$ TWFE OLS",
                "spec": "Firm + Year FE (Firm cl.)",
                "theta": ols_log1p["theta"],
                "se": ols_log1p["se"],
                "n_obs": ols_log1p["n_obs"],
                "diag": f"Kept {n_zeros} zeros ($R^2={ols_log1p['r2']:.3f}$)",
            },
            {
                "method": r"$\log(Y)$ \code{PLPR} (Pos.)",
                "spec": "Within HDFE, GBDT, 2-way CGM",
                "theta": float(plpr_pos.theta),
                "se": float(plpr_pos.se),
                "n_obs": int(len(df_pos)),
                "diag": f"Dropped {n_zeros} zeros",
            },
            {
                "method": r"\code{PPML\_DML}",
                "spec": "Level counts, 2-way FE, CGM",
                "theta": float(ppml.theta),
                "se": float(ppml.se),
                "n_obs": int(ppml._raw_res.n_obs),
                "diag": f"Kept {int(ppml.n_zeros)} zeros (IRLS {int(ppml._raw_res.iterations)})",
            },
        ],
    }


def format_grunfeld_latex(res: dict[str, Any]) -> str:
    pt = res["policy_tree"]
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
    for m in res["models"]:
        t_stat = m["theta"] / m["se"] if m["se"] > 0 else float("nan")
        lines.append(
            f"{m['method']} & {m['spec']} & {m['theta']:.4f} & {m['se']:.4f} & {t_stat:.2f} & {m['n_obs']} & {m['diag']} \\\\"
        )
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


def format_archival_latex(males: dict[str, Any], patents: dict[str, Any]) -> str:
    pt = males["policy_tree"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Large-$N$ Public Archival Panel Replications: NLSY Union Wage Premium and Firm Patent Counts.}",
        r"\label{tab:emp_archival}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        r"Method & Specification & $\hat{\theta}$ & SE & $t$-stat & Sample $n$ & Diagnostic / Note \\",
        r"\midrule",
        rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{Panel A: Vella \& Verbeek (1998) NLSY Union Wage Panel (\pkg{{plm}}::\code{{Males}}, $N={males['n_workers']}$, $T={males['n_years']}$, $n={males['n_obs']:,}$)}}}} \\",
        r"\midrule",
    ]
    for m in males["models"]:
        t_stat = m["theta"] / m["se"] if m["se"] > 0 else float("nan")
        lines.append(
            f"{m['method']} & {m['spec']} & {m['theta']:.4f} & {m['se']:.4f} & {t_stat:.2f} & {m['n_obs']:,} & {m['diag']} \\\\"
        )
    lines.extend([
        r"\midrule",
        rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{Panel B: Cincera (1997) Firm R\&D Patent Counts (\pkg{{Ecdat}}::\code{{PatentsRD}}, $N={patents['n_firms']}$, $T={patents['n_years']}$, $n={patents['n_obs']:,}$, {patents['n_zeros']} zeros)}}}} \\",
        r"\midrule",
    ])
    for m in patents["models"]:
        t_stat = m["theta"] / m["se"] if m["se"] > 0 else float("nan")
        lines.append(
            f"{m['method']} & {m['spec']} & {m['theta']:.4f} & {m['se']:.4f} & {t_stat:.2f} & {m['n_obs']:,} & {m['diag']} \\\\"
        )
    root_tex = pt["root_feature"].replace("_", r"\_")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\par\vspace{0.35em}",
        r"\begin{minipage}{\textwidth}\footnotesize",
        rf"\textit{{Notes:}} Panel A estimates the log hourly wage premium of union membership controlling for experience, experience squared, marriage, health, and (under CRE/\code{{IRM}}) schooling; depth-2 \code{{PolicyTree}} on \code{{IRM}} (ATE) scores at cost $c=0.05$ yields value {pt['policy_value']:.4f} (SE {pt['policy_se']:.4f}, treated share {pt['treated_share']*100:.1f}\%, root split on \code{{{root_tex}}}). Panel B estimates the patent--R\&D elasticity controlling nonlinearly for technological spillovers (\code{{spil}}, \code{{spil}}\textsuperscript{{2}}). All DML models execute through compiled \pkg{{paneldml}} with 5-fold unit cross-fitting and 3 repeated splits.",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    grunfeld = run_grunfeld()
    males = run_nlsy_males()
    patents = run_patents_rd()

    (RESULTS_DIR / "public_grunfeld.json").write_text(json.dumps(grunfeld, indent=2), encoding="utf-8")
    (TABLES_DIR / "tab_emp_grunfeld.tex").write_text(format_grunfeld_latex(grunfeld), encoding="utf-8")

    combined = {"grunfeld": grunfeld, "nlsy_males": males, "patents_rd": patents}
    (RESULTS_DIR / "public_replications.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    (TABLES_DIR / "tab_emp_archival.tex").write_text(format_archival_latex(males, patents), encoding="utf-8")

    print("=== PUBLIC ARCHIVAL REPLICATIONS ===")
    for name, block in [("Grunfeld", grunfeld), ("NLSY Males", males), ("PatentsRD", patents)]:
        print(f"[{name}] n={block['n_obs']}")
        for m in block["models"]:
            print(f"  {m['method']}: theta={m['theta']:.4f}, se={m['se']:.4f}, n={m['n_obs']}, {m['diag']}")
    print(
        f"  [Males PolicyTree] val={males['policy_tree']['policy_value']:.4f}, "
        f"se={males['policy_tree']['policy_se']:.4f}, treated={males['policy_tree']['treated_share']*100:.1f}%, "
        f"root={males['policy_tree']['root_feature']}"
    )


if __name__ == "__main__":
    main()

"""Master end-to-end replication driver for the paneldml JSS manuscript.

Usage:
    PYTHONPATH=python python benchmarks/reproduce_jss_all.py             # Full R=500 / R=200 suite
    PYTHONPATH=python python benchmarks/reproduce_jss_all.py --quick     # Fast smoke run (R=10 / R=10)
    PYTHONPATH=python python benchmarks/reproduce_jss_all.py --check-only # Execute listing + verify outputs
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY_DIR = ROOT / "python"
try:
    import paneldml as _paneldml_probe  # noqa: F401
    USE_LOCAL_PY_DIR = False
except ImportError:
    USE_LOCAL_PY_DIR = True
    if str(PY_DIR) not in sys.path:
        sys.path.insert(0, str(PY_DIR))


def run_minimal_listing() -> None:
    """Executes the minimal Python workflow shown in Section 3 of the manuscript."""
    import paneldml as pdml
    from paneldml.cate import CATEPanel

    rng = np.random.default_rng(42)
    n_u, n_t = 60, 8
    u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
    t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
    alpha = rng.normal(0.0, 0.7, n_u)
    log_cap = rng.normal(0.0, 1.0, n_u * n_t)
    log_out = rng.normal(0.0, 1.0, n_u * n_t)
    log_wage = 0.4 * log_cap + 0.5 * alpha[u] + rng.normal(0.0, 0.6, n_u * n_t)
    log_emp = -0.6 * log_wage + 0.7 * log_cap + 0.3 * log_out + alpha[u] + rng.normal(0.0, 0.4, n_u * n_t)
    df = pd.DataFrame({
        "firm_id": u, "year": t,
        "log_emp": log_emp, "log_wage": log_wage,
        "log_cap": log_cap, "log_out": log_out,
    })

    fit = pdml.PLPR(
        df, y="log_emp", d="log_wage", x=["log_cap", "log_out"],
        fe=["firm_id", "year"], fe_strategy="cre",
        ml_y=pdml.GbdtSpec(n_estimators=120), ml_d="rust_gbdt",
        resampling="unit_kfold", n_folds=5, cluster=["firm_id", "year"], seed=42,
    ).fit()
    ovb = fit.sensitivity(r2_y=0.10, r2_d=0.10)
    gates = CATEPanel(fit).gates(features=["log_cap", "log_out"], n_groups=5, n_boot=300)
    print(f"Section 3 listing verified: theta={fit.theta:.4f}, SE={fit.se:.4f}, RV={ovb['robustness_value']:.3f}, GATES p={gates.p_value_het:.4f}")


def verify_artifacts() -> None:
    expected = [
        ROOT / "benchmarks" / "results" / "paper_artifacts.json",
        ROOT / "benchmarks" / "results" / "public_grunfeld.json",
        ROOT / "benchmarks" / "results" / "public_replications.json",
        ROOT / "paper" / "tables" / "tab_mc_static.tex",
        ROOT / "paper" / "tables" / "tab_mc_lpdml.tex",
        ROOT / "paper" / "tables" / "tab_runtime.tex",
        ROOT / "paper" / "tables" / "tab_emp_micro.tex",
        ROOT / "paper" / "tables" / "tab_emp_macro.tex",
        ROOT / "paper" / "tables" / "tab_emp_grunfeld.tex",
        ROOT / "paper" / "tables" / "tab_emp_archival.tex",
        ROOT / "paper" / "figures" / "fig1_mc_bias_coverage.pdf",
        ROOT / "paper" / "figures" / "fig2_micro_ovb_gates.pdf",
        ROOT / "paper" / "figures" / "fig3_macro_lpdml_ife.pdf",
        ROOT / "paper" / "figures" / "fig4_staggered_and_speedup.pdf",
    ]
    missing = [str(p) for p in expected if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing expected replication artifacts:\n  " + "\n  ".join(missing))
    print(f"Verified all {len(expected)} expected JSON, table, and figure artifacts exist.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run smoke Monte Carlo counts (R=10).")
    parser.add_argument("--check-only", action="store_true", help="Only execute listing and verify outputs.")
    args = parser.parse_args()

    run_minimal_listing()
    if args.check_only:
        verify_artifacts()
        return

    env = os.environ.copy()
    if USE_LOCAL_PY_DIR:
        env["PYTHONPATH"] = str(PY_DIR)
    if args.quick:
        env["PANELDML_MC_STATIC"] = "10"
        env["PANELDML_MC_LPDML"] = "10"

    scripts = [
        [sys.executable, str(ROOT / "benchmarks" / "replication_public_datasets.py")],
        [sys.executable, str(ROOT / "benchmarks" / "run_paper_artifacts.py")],
        [sys.executable, str(ROOT / "benchmarks" / "generate_paper_figures.py")],
        [sys.executable, str(ROOT / "scripts" / "sync_web_artifacts.py")],
    ]
    for cmd in scripts:
        print(f"Running: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    verify_artifacts()


if __name__ == "__main__":
    main()

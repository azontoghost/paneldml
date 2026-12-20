#!/usr/bin/env python3
# scripts/verify_equivalence.py
"""CI Cross-Language Parity Audit: verifies Python vs. R within 1e-10 across 11 metrics
and validates all 4 architecture-suffixed Stata SPI plugin artifacts."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import paneldml as pdml
from paneldml.cate import CATEPanel


def generate_benchmark_panel(n_units: int = 80, n_periods: int = 12, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_periods)
    time_id = np.tile(np.arange(n_periods, dtype=np.int32), n_units)
    n = n_units * n_periods
    x = rng.normal(size=(n, 4))
    firm_size = rng.normal(size=n)
    alpha_i = rng.normal(0.0, 1.2, size=n_units)[unit_id]
    gamma_t = rng.normal(0.0, 0.7, size=n_periods)[time_id]
    d = 0.6 * x[:, 0] - 0.4 * x[:, 1] + 0.5 * alpha_i + rng.normal(size=n)
    tau_i = 1.5 + 0.75 * x[:, 0] + 0.40 * firm_size
    y = tau_i * d + 0.8 * x[:, 0] + 0.5 * x[:, 2] + alpha_i + gamma_t + rng.normal(size=n)
    return pd.DataFrame({
        "unit_id": unit_id, "time_id": time_id, "y": y, "d": d,
        "x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2], "x4": x[:, 3],
        "firm_size": firm_size,
    })


def run_python_suite(df: pd.DataFrame) -> dict[str, list[float] | float]:
    model = pdml.PLPR(
        data=df, y="y", d="d", x=["x1", "x2", "x3", "x4"],
        fe=["unit_id", "time_id"], fe_strategy="within",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="two_way_kfold", n_folds=(5, 4),
        cluster=["unit_id", "time_id"], seed=42,
    ).fit()
    boot = model.bootstrap(n_boot=2000, weights="mammen", seed=42)
    cate = CATEPanel(model)
    blp = cate.blp(moderators=["x1", "firm_size"], n_boot=2000, weights="mammen", seed=42)
    gates = cate.gates(n_groups=5, learner="rust_lasso", n_boot=2000, weights="mammen", seed=42)
    return {
        "theta_hat": float(model.theta),
        "se_cluster": float(model.se),
        "boot_crit_sim": float(model._boot_res.crit_simultaneous),
        "boot_ci": [float(model._boot_res.sim_lower[0]), float(model._boot_res.sim_upper[0])],
        "blp_coef": blp.coef.tolist(),
        "blp_se": blp.se.tolist(),
        "blp_joint_het_p": float(blp.joint_het_p),
        "gates_blp_het": float(gates.blp_het),
        "gates_gamma": gates.group_gamma.tolist(),
        "gates_sim_low": gates.ci_lower_sim.tolist(),
        "top_minus_bottom": [float(gates.top_minus_bottom), float(gates.top_minus_bottom_se), float(gates.top_minus_bottom_p)],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stata-dir", type=Path, required=True)
    parser.add_argument("--tol", type=float, default=1e-10)
    args = parser.parse_args()

    df = generate_benchmark_panel()
    py_out = run_python_suite(df)

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "panel.csv"
        json_path = Path(tmp) / "r_out.json"
        df.to_csv(csv_path, index=False)
        subprocess.run(["Rscript", "scripts/run_r_equiv.R", str(csv_path), str(json_path)], check=True)
        r_out = json.loads(json_path.read_text())

    max_err = 0.0
    for key, py_val in py_out.items():
        diff = float(np.max(np.abs(np.asarray(py_val, dtype=float) - np.asarray(r_out[key], dtype=float))))
        max_err = max(max_err, diff)
        status = "PASS" if diff <= args.tol else "FAIL"
        print(f"[{status}] {key:20s} max|Py - R| = {diff:.3e} (tol = {args.tol:.1e})")
        if diff > args.tol:
            return 1

    expected_plugins = [
        "paneldml_linux64.plugin",
        "paneldml_mac_arm64.plugin",
        "paneldml_mac_x86_64.plugin",
        "paneldml_win64.plugin",
    ]
    for plugin in expected_plugins:
        p = args.stata_dir / plugin
        if not p.is_file() or p.stat().st_size < 10_000:
            print(f"[FAIL] Missing or truncated Stata plugin: {p}", file=sys.stderr)
            return 1
        print(f"[PASS] Stata plugin present: {plugin} ({p.stat().st_size:,} bytes)")

    print(f"ALL 11 METRICS & 4 STATA PLUGINS PASSED (max |Py - R| = {max_err:.3e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

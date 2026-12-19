"""Generate all four 300-DPI publication figures (PDF + PNG) from benchmarks/results/paper_artifacts.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from plotting_style import (
    BG_WHITE,
    CARD_IVORY,
    COLORS,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    add_editorial_footer,
    add_editorial_header,
    apply_editorial_rcparams,
    build_risk_cmap,
    style_editorial_axes,
    style_editorial_legend,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "benchmarks" / "results" / "paper_artifacts.json"
FIG_DIR = ROOT / "paper" / "figures"


def _save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, facecolor=BG_WHITE)
    fig.savefig(FIG_DIR / f"{stem}.pdf", facecolor=BG_WHITE)
    plt.close(fig)


def make_fig1_mc_bias_coverage(data: dict[str, Any]) -> None:
    apply_editorial_rcparams()
    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(12.2, 5.8))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.77, bottom=0.15, wspace=0.28)

    add_editorial_header(
        fig,
        kicker="MONTE CARLO VALIDATION  ·  COMPILED RUST + PYTHON ENGINE",
        title="Panel-Native DML Eliminates Bias and Restores Nominal Coverage",
        subtitle=(
            f"R = {data['mc_static_reps']} independent replications per DGP contrasting naive baselines against paneldml estimators"
        ),
    )

    labels = [
        "DGP 1\nTWFE",
        "DGP 2\nCRE",
        "DGP 3\nAR(1)",
        "DGP 4\nIFE",
        "DGP 5\nIV",
        "DGP 6\nABDML",
        "DGP 7\nDiD",
        "DGP 8\nPPML",
        "DGP 9\nIPCW",
    ]
    naive_bias, dml_bias = [], []
    naive_cov, dml_cov = [], []

    for sc in data["mc_static"]:
        items = list(sc["methods"].items())
        # First entry is baseline / naive; best paneldml entry is the final entry (or IFE for DGP4)
        base_m = items[0][1]
        best_m = items[1][1] if sc["id"] == "dgp4_ife" else items[-1][1]
        naive_bias.append(abs(base_m["bias"]))
        dml_bias.append(abs(best_m["bias"]))
        naive_cov.append(base_m["coverage_95"])
        dml_cov.append(best_m["coverage_95"])

    x = np.arange(len(labels))
    w = 0.36

    # Panel A: Absolute Bias
    style_editorial_axes(ax_b, "y")
    b1 = ax_b.bar(x - w / 2, naive_bias, width=w, color=COLORS["claret"], alpha=0.88, label="Baseline / Naive Estimator")
    b2 = ax_b.bar(x + w / 2, dml_bias, width=w, color=COLORS["prussian"], alpha=0.95, label="paneldml Frontier Estimator")
    ax_b.set_title(r"A. Absolute Finite-Sample Bias $|\mathrm{Mean}(\hat{\theta} - \theta_0)|$", loc="left", fontfamily="Georgia", fontsize=11.0, fontweight="bold", pad=10, color=INK_PRIMARY)
    ax_b.set_ylabel("Absolute Bias", fontsize=9.8, fontweight="semibold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=7.3)
    ax_b.set_ylim(0, max(naive_bias) * 1.26)
    for rect in b1:
        h = rect.get_height()
        if h > 0.08:
            ax_b.text(rect.get_x() + rect.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, color=COLORS["claret"], fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        ax_b.text(rect.get_x() + rect.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, color=COLORS["prussian"], fontweight="bold")
    style_editorial_legend(ax_b, loc="upper right")

    # Panel B: Empirical 95% Coverage
    style_editorial_axes(ax_c, "y")
    ax_c.axhspan(91.0, 99.0, color="#cce7e4", alpha=0.35, zorder=0)
    ax_c.axhline(95.0, color=COLORS["truth"], linestyle="--", linewidth=1.1, zorder=1)
    ax_c.text(len(labels) - 0.58, 96.0, "95% Nominal", ha="right", va="bottom", fontsize=8.0, color=INK_PRIMARY, bbox=dict(facecolor=BG_WHITE, edgecolor="none", pad=0.12))
    ax_c.bar(x - w / 2, naive_cov, width=w, color=COLORS["terracotta"], alpha=0.85, label="Baseline / Naive Inference", zorder=2)
    ax_c.bar(x + w / 2, dml_cov, width=w, color=COLORS["emerald"], alpha=0.95, label="paneldml Inference", zorder=2)
    ax_c.set_title("B. Empirical 95% Confidence Interval Coverage (%)", loc="left", fontfamily="Georgia", fontsize=11.0, fontweight="bold", pad=10, color=INK_PRIMARY)
    ax_c.set_ylabel("Empirical Coverage (%)", fontsize=9.8, fontweight="semibold")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels, fontsize=7.3)
    ax_c.set_ylim(0, 122)
    style_editorial_legend(ax_c, loc="upper left", ncol=2)

    add_editorial_footer(
        fig,
        "Source: Real execution through compiled paneldml Rust+Python engine (benchmarks/run_paper_artifacts.py).",
        "Two-way CGM & unit-cluster SEs",
    )
    _save_both(fig, "fig1_mc_bias_coverage")


def make_fig2_micro_ovb_gates(data: dict[str, Any]) -> None:
    apply_editorial_rcparams()
    micro = data["empirical"]["micro"]
    ovb = micro["ovb_contour"]
    gates = micro["gates"]
    bench = micro["ovb_benchmark"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 5.7))
    fig.subplots_adjust(left=0.075, right=0.96, top=0.77, bottom=0.15, wspace=0.28)

    add_editorial_header(
        fig,
        kicker="MICRO-PANEL EMPIRICAL WORKFLOW  ·  UK FIRM LABOR DEMAND",
        title="Omitted Variable Sensitivity Bounds and Heterogeneous Wage Elasticities",
        subtitle=(
            f"Unbalanced panel (N = {micro['n_firms']} firms, n = {micro['n_obs']}): 2D clustered OVB contour & quintile GATES"
        ),
    )

    # Panel A: 2D OVB Contour Plot (upper bound theta_+ <= 0 is null boundary since theta < 0)
    style_editorial_axes(ax_a, "none")
    gy = np.array(ovb["grid_y"])
    gd = np.array(ovb["grid_d"])
    up_mat = np.array(ovb["bound_upper"]).reshape(len(gy), len(gd))
    cmap = build_risk_cmap()

    cf = ax_a.contourf(gd, gy, up_mat, levels=16, cmap=cmap, alpha=0.90)
    cs_zero = ax_a.contour(gd, gy, up_mat, levels=[0.0], colors=[COLORS["claret"]], linewidths=1.8, linestyles="--")
    ax_a.clabel(cs_zero, fmt={0.0: r"Null $\theta_+ = 0$"}, inline=True, fontsize=8.2)
    cbar = fig.colorbar(cf, ax=ax_a, fraction=0.046, pad=0.04)
    cbar.set_label(r"Worst-Case Upper Bound $\theta_+$", fontsize=8.6, color=INK_SECONDARY)
    cbar.ax.tick_params(labelsize=8.0, colors=INK_SECONDARY)

    bx = min(max(bench["bench_r2_d"], 0.015), 0.41)
    by = min(max(bench["bench_r2_y"], 0.015), 0.41)
    ax_a.scatter([0.0], [0.0], s=60, facecolor=BG_WHITE, edgecolor=COLORS["prussian"], linewidth=1.8, zorder=5, label="Baseline Fit (0, 0)")
    ax_a.scatter([bx], [by], s=70, marker="D", facecolor=COLORS["gold"], edgecolor=INK_PRIMARY, linewidth=1.2, zorder=6, label="1× Lagged Controls Benchmark")

    ax_a.set_title("A. 2D Panel OVB Sensitivity Contour (RV = {:.2f})".format(bench["rv"]), loc="left", fontfamily="Georgia", fontsize=11.0, fontweight="bold", pad=10, color=INK_PRIMARY)
    ax_a.set_xlabel(r"Partial $R^2$ of Confounder with Treatment ($\tilde{D}$)", fontsize=9.5, fontweight="semibold")
    ax_a.set_ylabel(r"Partial $R^2$ of Confounder with Outcome ($\tilde{Y}$)", fontsize=9.5, fontweight="semibold")
    style_editorial_legend(ax_a, loc="upper left")

    # Panel B: Quintile GATES Forest Plot
    style_editorial_axes(ax_b, "y")
    q_idx = np.arange(len(gates["group_labels"]))
    gam = np.array(gates["gamma"])
    pt_lo = np.array(gates["pt_lower"])
    pt_hi = np.array(gates["pt_upper"])
    sim_lo = np.array(gates["sim_lower"])
    sim_hi = np.array(gates["sim_upper"])

    ax_b.axhline(gates["beta_ate"], color=INK_MUTED, linestyle="--", linewidth=1.1, label=f"ATE Baseline ({gates['beta_ate']:.3f})")
    ax_b.fill_between(q_idx, sim_lo, sim_hi, color="#c5d7ea", alpha=0.45, label="95% Simultaneous Mammen Band")
    ax_b.vlines(q_idx, pt_lo, pt_hi, color=COLORS["emerald"], linewidth=3.2, label="95% Pointwise CI", zorder=3)
    ax_b.plot(q_idx, gam, "-o", color=COLORS["prussian"], linewidth=1.9, markersize=7.0, markerfacecolor=BG_WHITE, markeredgewidth=1.8, zorder=4, label=r"Quintile GATES ($\gamma_k$)")

    ax_b.set_title(rf"B. Sorted Quintile GATES Heterogeneity ($p_{{\mathrm{{het}}}} = {gates['p_het']:.4f}$)", loc="left", fontfamily="Georgia", fontsize=11.0, fontweight="bold", pad=10, color=INK_PRIMARY)
    ax_b.set_xlabel("ML-Predicted CATE Quintile Group", fontsize=9.5, fontweight="semibold")
    ax_b.set_ylabel("Conditional Wage Elasticity", fontsize=9.5, fontweight="semibold")
    ax_b.set_xticks(q_idx)
    ax_b.set_xticklabels(gates["group_labels"], fontsize=9.2)
    style_editorial_legend(ax_b, loc="lower right")

    add_editorial_footer(
        fig,
        "Source: Empirical illustration executed via paneldml (within + 2-way K-fold + 2-way CGM VCE + Mammen bootstrap).",
        "B = 600 multiplier draws",
    )
    _save_both(fig, "fig2_micro_ovb_gates")


def make_fig3_macro_lpdml_ife(data: dict[str, Any]) -> None:
    apply_editorial_rcparams()
    mac = data["empirical"]["macro"]
    hzs = mac["horizons"]
    h = np.array([z["h"] for z in hzs])
    truth = np.array([z["truth"] for z in hzs])
    tw = np.array([z["twfe_theta"] for z in hzs])
    tw_pt_lo = np.array([z["twfe_pt_lo"] for z in hzs])
    tw_pt_hi = np.array([z["twfe_pt_hi"] for z in hzs])
    tw_sim_lo = np.array([z["twfe_sim_lo"] for z in hzs])
    tw_sim_hi = np.array([z["twfe_sim_hi"] for z in hzs])
    ife = np.array([z["ife_theta"] for z in hzs])
    ife_sim_lo = np.array([z["ife_sim_lo"] for z in hzs])
    ife_sim_hi = np.array([z["ife_sim_hi"] for z in hzs])

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 5.6))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.77, bottom=0.15, wspace=0.26)

    add_editorial_header(
        fig,
        kicker="MACRO-PANEL LOCAL PROJECTIONS  ·  CROSS-COUNTRY GROWTH",
        title="Simultaneous Impulse-Response Bands and Interactive Fixed Effects",
        subtitle=(
            f"Macro panel (N = {mac['n_countries']}, n = {mac['n_obs']}): Horizon-expanded embargoes & rank-2 global factor shocks"
        ),
    )

    # Panel A: Pointwise vs Simultaneous Sup-t Band (TWFE LPDML)
    style_editorial_axes(ax_a, "y")
    ax_a.fill_between(h, tw_sim_lo, tw_sim_hi, color="#c5d7ea", alpha=0.45, label="95% Simultaneous Sup-t Band")
    ax_a.fill_between(h, tw_pt_lo, tw_pt_hi, color="#cce7e4", alpha=0.65, label="95% Pointwise CI")
    ax_a.plot(h, tw, "-s", color=COLORS["claret"], linewidth=1.9, markersize=6.0, markerfacecolor=BG_WHITE, markeredgewidth=1.6, label="Additive TWFE LPDML")
    ax_a.plot(h, truth, "--o", color=COLORS["truth"], linewidth=1.6, markersize=5.5, markerfacecolor=BG_WHITE, markeredgewidth=1.5, label="True Dynamic IRF")
    ax_a.axhline(0.0, color=INK_MUTED, linewidth=0.9, linestyle=":")
    ax_a.set_title("A. Pointwise vs. Simultaneous Bands (TWFE LPDML)", loc="left", fontfamily="Georgia", fontsize=11.0, fontweight="bold", pad=10, color=INK_PRIMARY)
    ax_a.set_xlabel("Forecast Horizon h (Years)", fontsize=9.5, fontweight="semibold")
    ax_a.set_ylabel("Cumulative GDP Growth Response", fontsize=9.5, fontweight="semibold")
    ax_a.set_xticks(h)
    ax_a.set_ylim(-0.65, 1.72)
    style_editorial_legend(ax_a, loc="upper right")

    # Panel B: TWFE vs Bai IFE LPDML
    style_editorial_axes(ax_b, "y")
    ax_b.fill_between(h, ife_sim_lo, ife_sim_hi, color="#cce7e4", alpha=0.50, label="Bai IFE 95% Simultaneous Band")
    ax_b.plot(h, tw, "-s", color=COLORS["claret"], linewidth=1.7, markersize=5.5, markerfacecolor=BG_WHITE, markeredgewidth=1.5, label="Additive TWFE (Biased)")
    ax_b.plot(h, ife, "-o", color=COLORS["prussian"], linewidth=2.1, markersize=6.5, markerfacecolor=BG_WHITE, markeredgewidth=1.8, label="paneldml Bai IFE (ER)")
    ax_b.plot(h, truth, "--", color=COLORS["truth"], linewidth=1.7, label="True Dynamic IRF")
    ax_b.axhline(0.0, color=INK_MUTED, linewidth=0.9, linestyle=":")
    ax_b.set_title("B. Bai Interactive Fixed Effects Removes Factor Bias", loc="left", fontfamily="Georgia", fontsize=11.0, fontweight="bold", pad=10, color=INK_PRIMARY)
    ax_b.set_xlabel("Forecast Horizon h (Years)", fontsize=9.5, fontweight="semibold")
    ax_b.set_ylabel("Cumulative GDP Growth Response", fontsize=9.5, fontweight="semibold")
    ax_b.set_xticks(h)
    ax_b.set_ylim(-0.32, 1.62)
    style_editorial_legend(ax_b, loc="upper right")

    add_editorial_footer(
        fig,
        "Source: Empirical macro panel executed with auto_horizon_embargo = True & dual-aspect Bai IFE.",
        "H = 0..5 simultaneous bands",
    )
    _save_both(fig, "fig3_macro_lpdml_ife")


def make_fig4_staggered_and_speedup(data: dict[str, Any]) -> None:
    apply_editorial_rcparams()
    es = data["empirical"]["staggered_es"]
    ev_rows = es["event_study"]
    rt_rows = data["runtime"]["rows"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 5.6))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.77, bottom=0.15, wspace=0.28)

    add_editorial_header(
        fig,
        kicker="STAGGERED EVENT STUDIES & SYSTEMS PERFORMANCE",
        title="Doubly Robust Event-Study Dynamics and Pure-Rust Multi-Core Scaling",
        subtitle=(
            f"Panel A: Clean-control StaggeredDiD (pretrend p = {es['pretrend_p_value']:.3f}); Panel B: End-to-end 5-fold PLPR runtime"
        ),
    )

    # Panel A: Event Study Plot
    style_editorial_axes(ax_a, "y")
    ev_t = np.array([r["event_time"] for r in ev_rows])
    att = np.array([r["att"] for r in ev_rows])
    sim_lo = np.array([r["sim_lower"] for r in ev_rows])
    sim_hi = np.array([r["sim_upper"] for r in ev_rows])
    pt_lo = np.array([r["pt_lower"] for r in ev_rows])
    pt_hi = np.array([r["pt_upper"] for r in ev_rows])
    truth_es = np.array([1.0 + 0.45 * e if e >= 0 else 0.0 for e in ev_t])

    ax_a.axvline(-0.5, color=INK_MUTED, linestyle="--", linewidth=1.0)
    ax_a.axhline(0.0, color=INK_MUTED, linestyle=":", linewidth=0.9)
    ax_a.fill_between(ev_t, sim_lo, sim_hi, color="#c5d7ea", alpha=0.45, label="95% Simultaneous Sup-t Band")
    ax_a.vlines(ev_t, pt_lo, pt_hi, color=COLORS["emerald"], linewidth=3.0, label="95% Pointwise CI", zorder=3)
    ax_a.plot(ev_t, att, "-o", color=COLORS["prussian"], linewidth=2.0, markersize=6.5, markerfacecolor=BG_WHITE, markeredgewidth=1.7, zorder=4, label="StaggeredDiD ATT(e)")
    ax_a.plot(ev_t, truth_es, "--s", color=COLORS["truth"], linewidth=1.4, markersize=4.8, markerfacecolor=BG_WHITE, markeredgewidth=1.4, label="True Dynamic Ramp")
    ax_a.set_title(f"A. Staggered Event-Study ATT(e) vs. Static TWFE ({es['twfe_beta']:.2f})", loc="left", fontfamily="Georgia", fontsize=10.8, fontweight="bold", pad=10, color=INK_PRIMARY)
    ax_a.set_xlabel(r"Event Time $e = t - g$ (Periods Relative to Adoption)", fontsize=9.5, fontweight="semibold")
    ax_a.set_ylabel("Treatment Effect ATT(e)", fontsize=9.5, fontweight="semibold")
    ax_a.set_xticks(ev_t)
    style_editorial_legend(ax_a, loc="upper left")

    # Panel B: Pure-Rust vs sklearn Runtime Scaling
    style_editorial_axes(ax_b, "y")
    n_obs = np.array([r["n_obs"] for r in rt_rows])
    r_lasso = np.array([r["rust_lasso_ms"] for r in rt_rows])
    sk_lasso = np.array([r["sklearn_lassocv_ms"] for r in rt_rows])
    r_gbdt = np.array([r["rust_gbdt_ms"] for r in rt_rows])
    sk_gbdt = np.array([r["sklearn_hgb_ms"] for r in rt_rows])

    ax_b.plot(n_obs, sk_gbdt, "--s", color=COLORS["claret"], linewidth=1.8, markersize=6.0, markerfacecolor=BG_WHITE, markeredgewidth=1.6, label="sklearn HGB (Host Callback)")
    ax_b.plot(n_obs, sk_lasso, "--^", color=COLORS["terracotta"], linewidth=1.8, markersize=6.0, markerfacecolor=BG_WHITE, markeredgewidth=1.6, label="sklearn LassoCV (Host Callback)")
    ax_b.plot(n_obs, r_lasso, "-o", color=COLORS["emerald"], linewidth=2.1, markersize=6.5, markerfacecolor=BG_WHITE, markeredgewidth=1.7, label="paneldml Pure-Rust Lasso")
    ax_b.plot(n_obs, r_gbdt, "-o", color=COLORS["prussian"], linewidth=2.1, markersize=6.5, markerfacecolor=BG_WHITE, markeredgewidth=1.7, label="paneldml Pure-Rust GBDT")

    ax_b.set_title("B. 5-Fold Cross-Fitted PLPR Wall-Clock Runtime (ms)", loc="left", fontfamily="Georgia", fontsize=10.8, fontweight="bold", pad=10, color=INK_PRIMARY)
    ax_b.set_xlabel("Panel Sample Size (n = N × 15, p = 12)", fontsize=9.5, fontweight="semibold")
    ax_b.set_ylabel("Wall-Clock Time (ms)", fontsize=9.5, fontweight="semibold")
    ax_b.set_xticks(n_obs)
    ax_b.set_xticklabels([f"{n:,}" for n in n_obs])
    ax_b.set_ylim(0, float(np.max(sk_gbdt)) * 1.12)
    style_editorial_legend(ax_b, loc="center left", bbox_to_anchor=(0.02, 0.62))

    add_editorial_footer(
        fig,
        "Source: Compiled Rust Rayon engine vs. scikit-learn callbacks over identical panel realizations.",
        "300 DPI publication figure",
    )
    _save_both(fig, "fig4_staggered_and_speedup")


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    make_fig1_mc_bias_coverage(data)
    make_fig2_micro_ovb_gates(data)
    make_fig3_macro_lpdml_ife(data)
    make_fig4_staggered_and_speedup(data)
    print(f"Generated 4 PNG+PDF figures under {FIG_DIR}")


if __name__ == "__main__":
    main()

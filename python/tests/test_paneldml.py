# python/tests/test_paneldml.py
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

import paneldml as pdml
from paneldml import ABDML, IRM, LPDML, PLPIV, PLPR, ElasticNetSpec, GbdtSpec, StaggeredDiD
from paneldml.cate import CATEPanel


# ---------------------------------------------------------------------------
# Deterministic Synthetic Panel Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def panel_twfe_df() -> pd.DataFrame:
    """Balanced firm-year panel with correlated two-way FE and industry#year shocks."""
    rng = np.random.default_rng(202601)
    n_units, n_times, p = 100, 10, 8
    n = n_units * n_times
    theta_true = 1.8

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    industry = (unit_id % 5).astype(np.int32)

    alpha = rng.normal(0.0, 1.2, n_units)
    gamma = rng.normal(0.0, 0.8, n_times)
    ind_yr = rng.normal(0.0, 0.5, (5, n_times))

    x = rng.normal(0.0, 1.0, (n, p))
    x[:, 0] += 0.55 * alpha[unit_id] + 0.35 * gamma[time_id]
    x[:, 1] += 0.30 * alpha[unit_id]

    fe_term = alpha[unit_id] + gamma[time_id] + ind_yr[industry, time_id]
    d = 0.7 * x[:, 0] - 0.5 * x[:, 1] + fe_term + rng.normal(0.0, 0.9, n)
    y = theta_true * d + 1.2 * x[:, 0] - 0.6 * x[:, 1] + 0.4 * x[:, 2] + 1.3 * fe_term + rng.normal(0.0, 0.8, n)

    data = {"firm_id": unit_id, "year": time_id, "industry": industry, "y": y, "d": d}
    for j in range(p):
        data[f"x{j}"] = x[:, j]
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def panel_ife_ar1_df() -> pd.DataFrame:
    """Macro-panel with rank-2 interactive fixed effects and AR(1) serial correlation."""
    rng = np.random.default_rng(202602)
    n_units, n_times, p = 70, 20, 4
    n = n_units * n_times
    theta_true = 1.5

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    x = rng.normal(0.0, 1.0, (n, p))

    lam = rng.normal(0.0, 1.0, (n_units, 2))
    lam[:, 0] = rng.normal(1.0, 0.7, n_units)
    fac = np.zeros((n_times, 2))
    for t in range(n_times):
        prev_f = fac[t - 1] if t > 0 else 0.0
        fac[t] = 0.70 * prev_f + rng.normal(0.0, 0.75, 2)
    shock = (lam @ fac.T).ravel()

    ar_d = np.zeros((n_units, n_times))
    ar_e = np.zeros((n_units, n_times))
    for t in range(n_times):
        prev_d = ar_d[:, t - 1] if t > 0 else 0.0
        prev_e = ar_e[:, t - 1] if t > 0 else 0.0
        ar_d[:, t] = 0.78 * prev_d + rng.normal(0.0, 1.0, n_units)
        ar_e[:, t] = 0.70 * prev_e + rng.normal(0.0, 0.4, n_units)

    d = 0.5 * x[:, 0] + 1.0 * shock + ar_d.ravel()
    y = theta_true * d + 0.8 * x[:, 0] - 0.4 * x[:, 1] + 1.8 * shock + ar_e.ravel()

    data = {"unit_id": unit_id, "time_id": time_id, "y": y, "d": d}
    for j in range(p):
        data[f"x{j}"] = x[:, j]
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def panel_cre_df() -> pd.DataFrame:
    """Balanced panel satisfying Mundlak CRE (alpha/gamma enter through observable time/unit means)."""
    rng = np.random.default_rng(202606)
    n_units, n_times, p = 80, 10, 6
    n = n_units * n_times
    theta_true = 1.8

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    alpha_mu = rng.uniform(-1.5, 1.5, n_units)
    gamma_mu = rng.uniform(-1.2, 1.2, n_times)

    x = rng.uniform(-0.35, 0.35, (n, p))
    x[:, 0] += alpha_mu[unit_id]
    x[:, 1] += gamma_mu[time_id]

    d = 0.7 * x[:, 0] - 0.5 * x[:, 1] + alpha_mu[unit_id] + gamma_mu[time_id] + rng.uniform(-0.9, 0.9, n)
    y = theta_true * d + 1.1 * x[:, 0] - 0.6 * x[:, 1] + 0.4 * x[:, 2] + 1.3 * alpha_mu[unit_id] - 0.9 * gamma_mu[time_id] + rng.uniform(-0.7, 0.7, n)

    data = {"firm_id": unit_id, "year": time_id, "y": y, "d": d}
    for j in range(p):
        data[f"x{j}"] = x[:, j]
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def panel_lpdml_df() -> pd.DataFrame:
    """Dynamic panel with known impulse response path theta_{0:3} = [1.5, 1.0, 0.4, 0.0]."""
    rng = np.random.default_rng(202603)
    n_units, n_times, p = 100, 16, 4
    n = n_units * n_times
    true_irf = [1.5, 1.0, 0.4, 0.0]

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    alpha = rng.normal(0.0, 1.0, n_units)
    gamma = rng.normal(0.0, 0.7, n_times)
    x = rng.normal(0.0, 1.0, (n, p))

    v = rng.normal(0.0, 1.0, (n_units, n_times))
    d = 0.6 * x[:, 0] - 0.3 * x[:, 1] + alpha[unit_id] + gamma[time_id] + v.ravel()

    y_mat = np.zeros((n_units, n_times))
    for t in range(n_times):
        dyn = sum(true_irf[h] * v[:, t - h] for h in range(len(true_irf)) if t >= h)
        y_mat[:, t] = 1.2 * alpha + gamma[t] + dyn + rng.normal(0.0, 0.5, n_units)
    y = y_mat.ravel() + 0.8 * x[:, 0]

    data = {"unit_id": unit_id, "time_id": time_id, "y": y, "d": d}
    for j in range(p):
        data[f"x{j}"] = x[:, j]
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def panel_cate_df() -> pd.DataFrame:
    """Panel with heterogeneous treatment effect tau(Z) = 1.5 + 1.2 * z0 - 0.8 * z1."""
    rng = np.random.default_rng(202604)
    n_units, n_times, p = 120, 10, 6
    n = n_units * n_times

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    alpha = rng.normal(0.0, 0.8, n_units)

    x = rng.normal(0.0, 1.0, (n, p))
    z0 = rng.normal(0.0, 1.0, n)
    z1 = rng.normal(0.0, 1.0, n)

    tau = 1.5 + 1.2 * z0 - 0.8 * z1
    d = 0.5 * x[:, 0] + alpha[unit_id] + rng.normal(0.0, 1.0, n)
    y = tau * d + 0.9 * x[:, 0] - 0.5 * x[:, 1] + 1.1 * alpha[unit_id] + rng.normal(0.0, 0.6, n)

    data = {"unit_id": unit_id, "time_id": time_id, "y": y, "d": d, "z0": z0, "z1": z1}
    for j in range(p):
        data[f"x{j}"] = x[:, j]
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def panel_ovb_df() -> pd.DataFrame:
    """Panel omitting a strong unobserved confounder A (known partial R^2_D ~ 0.39, R^2_Y ~ 0.69)."""
    rng = np.random.default_rng(202605)
    n_units, n_times = 120, 10
    n = n_units * n_times
    theta_true = 1.0

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    x0 = rng.normal(0.0, 1.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    confounder = rng.normal(0.0, 1.0, n)

    d = 0.4 * x0 + 0.8 * confounder + rng.normal(0.0, 1.0, n)
    y = theta_true * d + 0.7 * x0 - 0.5 * x1 + 1.5 * confounder + rng.normal(0.0, 1.0, n)

    return pd.DataFrame({
        "unit_id": unit_id,
        "time_id": time_id,
        "y": y,
        "d": d,
        "x0": x0,
        "x1": x1,
    })


# ---------------------------------------------------------------------------
# 1. PLPR Core Estimation, Fixed Effects, VCE & Determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fe_strategy", ["within", "cre_twoway"])
def test_plpr_within_and_cre_recover_theta_with_interaction_fe(
    panel_twfe_df: pd.DataFrame,
    panel_cre_df: pd.DataFrame,
    fe_strategy: str,
):
    is_within = fe_strategy == "within"
    df = panel_twfe_df if is_within else panel_cre_df
    x_cols = [f"x{j}" for j in range(8 if is_within else 6)]
    fe_cols = ["firm_id", "industry#year"] if is_within else ["firm_id", "year"]
    resampling = "two_way_kfold" if is_within else "unit_kfold"
    n_folds = (4, 2) if is_within else 4
    model = PLPR(
        data=df,
        y="y",
        d="d",
        x=x_cols,
        fe=fe_cols,
        unit_id="firm_id",
        time_id="year",
        fe_strategy=fe_strategy,
        ml_y=ElasticNetSpec(alpha=1.0, n_lambda=40, cv_folds=4),
        ml_d=ElasticNetSpec(alpha=1.0, n_lambda=40, cv_folds=4),
        resampling=resampling,
        n_folds=n_folds,
        vce="cluster",
        cluster=["firm_id", "year"],
        n_reps=2,
        seed=42,
    ).fit().bootstrap(n_boot=500, weights="mammen")

    summ = model.summary()
    assert abs(summ.theta - 1.8) < 0.15
    assert summ.se > 0.0
    assert summ.ci_lower <= 1.8 <= summ.ci_upper
    assert summ.boot_ci_lower is not None and summ.boot_ci_upper is not None
    assert summ.boot_ci_lower <= summ.theta <= summ.boot_ci_upper
    assert summ.min_clusters == 10
    assert "PanelDML: PLPR" in str(summ)


def test_plpr_seed_determinism_and_polars_equivalence(panel_twfe_df: pd.DataFrame):
    x_cols = [f"x{j}" for j in range(6)]
    kwargs = dict(
        y="y", d="d", x=x_cols,
        fe=["firm_id", "year"], fe_strategy="within",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="two_way_kfold", n_folds=(4, 2),
        vce="cluster", cluster=["firm_id", "year"],
        n_reps=2, seed=123,
    )

    m1 = PLPR(data=panel_twfe_df, **kwargs).fit().bootstrap(n_boot=400, weights="rademacher")
    m2 = PLPR(data=panel_twfe_df, **kwargs).fit().bootstrap(n_boot=400, weights="rademacher")

    assert m1.theta == pytest.approx(m2.theta, rel=0.0, abs=1e-12)
    assert m1.se == pytest.approx(m2.se, rel=0.0, abs=1e-12)
    assert m1.summary().boot_ci_lower == pytest.approx(m2.summary().boot_ci_lower, rel=0.0, abs=1e-12)

    pl = pytest.importorskip("polars")
    pl_df = pl.from_pandas(panel_twfe_df)
    m_pl = PLPR(data=pl_df, **kwargs).fit()
    assert m_pl.theta == pytest.approx(m1.theta, rel=0.0, abs=1e-10)
    assert m_pl.se == pytest.approx(m1.se, rel=0.0, abs=1e-10)


@pytest.mark.parametrize("vce_type", ["driscoll_kraay", "newey_west"])
def test_plpr_hac_variance_estimators(panel_twfe_df: pd.DataFrame, vce_type: str):
    x_cols = [f"x{j}" for j in range(5)]
    model = PLPR(
        data=panel_twfe_df,
        y="y",
        d="d",
        x=x_cols,
        fe=["firm_id", "industry#year"],
        unit_id="firm_id",
        time_id="year",
        fe_strategy="within",
        ml_y="rust_lasso",
        ml_d="rust_lasso",
        resampling="unit_kfold",
        n_folds=4,
        vce=vce_type,
        kernel="parzen",
        bandwidth="nw94",
        seed=42,
    ).fit()

    assert math.isfinite(model.theta)
    assert model.se > 0.0
    assert abs(model.theta - 1.8) < 0.18


def test_plpr_sklearn_tier2_and_superlearner_stacking(panel_twfe_df: pd.DataFrame):
    skl_linear = pytest.importorskip("sklearn.linear_model")
    skl_ensemble = pytest.importorskip("sklearn.ensemble")

    stack = [
        skl_linear.Ridge(alpha=1.0),
        skl_ensemble.RandomForestRegressor(n_estimators=25, max_depth=5, random_state=42),
    ]
    model = PLPR(
        data=panel_twfe_df,
        y="y",
        d="d",
        x=["x0", "x1", "x2", "x3"],
        fe=["firm_id", "industry#year"],
        unit_id="firm_id",
        time_id="year",
        fe_strategy="within",
        ml_y=stack,
        ml_d=skl_linear.Ridge(alpha=1.0),
        resampling="unit_kfold",
        n_folds=4,
        vce="cluster",
        cluster=["firm_id", "year"],
        seed=42,
    ).fit()

    assert abs(model.theta - 1.8) < 0.22
    assert model.se > 0.0


def test_plpr_drops_missing_rows_and_validates_errors(panel_twfe_df: pd.DataFrame):
    df_na = panel_twfe_df.copy()
    df_na.loc[[0, 5, 17], "y"] = np.nan
    df_na.loc[[12], "x0"] = np.inf

    m = PLPR(
        data=df_na, y="y", d="d", x=["x0", "x1", "x2"],
        fe=["firm_id", "year"], fe_strategy="within",
        resampling="unit_kfold", n_folds=4, seed=42,
    ).fit()
    assert m.summary().n_obs == len(df_na) - 4

    with pytest.raises(ValueError, match="unit_id"):
        PLPR(data=panel_twfe_df, y="y", d="d", x=["x0"], fe=["firm_id"])

    unfitted = PLPR(data=panel_twfe_df, y="y", d="d", x=["x0"], fe=["firm_id", "year"])
    with pytest.raises(RuntimeError, match="fit"):
        _ = unfitted.theta


# ---------------------------------------------------------------------------
# 2. Diagnostics (AR(1) + Pesaran CD) & Interactive Fixed Effects (IFE)
# ---------------------------------------------------------------------------

def test_diagnostics_detects_ar1_and_pesaran_cd_and_ife_removes_bias(panel_ife_ar1_df: pd.DataFrame):
    x_cols = [f"x{j}" for j in range(4)]

    # Unit-FE baseline leaves interactive time shocks and AR(1) persistence in residuals
    twfe_fit = PLPR(
        data=panel_ife_ar1_df, y="y", d="d", x=x_cols,
        fe=["unit_id"], unit_id="unit_id", time_id="time_id",
        fe_strategy="within",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=4,
        vce="cluster", cluster=["unit_id", "time_id"], seed=42,
    ).fit()

    diag = twfe_fit.diagnostics()
    assert diag["ar1_treatment"]["ar1_coef"] > 0.45
    assert abs(diag["ar1_treatment"]["t_stat"]) > 4.0
    assert abs(diag["cd_outcome_eps"]["cd_stat"]) > 5.0
    assert diag["cd_outcome_eps"]["p_value"] < 1e-4
    assert len(diag["recommendations"]) >= 2

    # Switching to Bai IFE absorbs rank-2 heterogeneous shocks and recovers theta = 1.5
    ife_fit = PLPR(
        data=panel_ife_ar1_df, y="y", d="d", x=x_cols,
        fe=["unit_id", "time_id"], fe_strategy="ife",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=4,
        vce="cluster", cluster=["unit_id", "time_id"], seed=42,
    ).fit()

    assert abs(twfe_fit.theta - 1.5) > 0.35, "Additive TWFE should be severely biased under IFE DGP"
    assert abs(ife_fit.theta - 1.5) < 0.15, f"IFE failed to recover theta=1.5 (got {ife_fit.theta})"


# ---------------------------------------------------------------------------
# 3. Panel Omitted Variable Bias (OVB) Sensitivity Bounds
# ---------------------------------------------------------------------------

def test_ovb_sensitivity_bounds_and_robustness_values(panel_ovb_df: pd.DataFrame):
    fit = PLPR(
        data=panel_ovb_df, y="y", d="d", x=["x0", "x1"],
        fe=["unit_id", "time_id"], fe_strategy="none",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=4,
        vce="cluster", cluster=["unit_id"], seed=42,
    ).fit()

    # Positive OVB from omitting confounder pushes theta_short well above true theta = 1.0
    assert fit.theta > 1.50

    sens = fit.sensitivity(r2_y=0.70, r2_d=0.40, theta_null=0.0, alpha=0.05)
    assert sens["ci_lower"] < sens["bound_lower"] < sens["theta_short"] < sens["bound_upper"] < sens["ci_upper"]
    assert sens["bound_lower"] <= 1.0 <= sens["bound_upper"]
    assert sens["robustness_value"] > sens["robustness_value_alpha"] > 0.25


# ---------------------------------------------------------------------------
# 4. Dynamic Local Projection DML (LPDML) with Simultaneous Bands
# ---------------------------------------------------------------------------

def test_lpdml_recovers_dynamic_irf_with_simultaneous_bands(panel_lpdml_df: pd.DataFrame):
    true_irf = [1.5, 1.0, 0.4, 0.0]
    lp = LPDML(
        data=panel_lpdml_df,
        y="y",
        d="d",
        x=["x0", "x1", "x2", "x3"],
        fe=["unit_id", "time_id"],
        fe_strategy="within",
        ml_y="rust_lasso",
        ml_d="rust_lasso",
        max_horizon=3,
        outcome_spec="long_difference",
        resampling="unit_kfold",
        n_folds=4,
        vce="cluster",
        cluster=["unit_id", "time_id"],
        seed=42,
    ).fit()

    horizons = lp._raw_res.horizons
    assert len(horizons) == 4
    assert lp._raw_res.joint_p_value < 0.01

    for h, truth in enumerate(true_irf):
        hz = horizons[h]
        assert abs(hz.theta - truth) < 0.22, f"horizon {h}: est={hz.theta}, truth={truth}"
        assert hz.sim_lower <= hz.pt_lower <= hz.theta <= hz.pt_upper <= hz.sim_upper
        assert hz.sim_lower <= truth <= hz.sim_upper


# ---------------------------------------------------------------------------
# 5. CATE_Panel: Moderator BLP, GATES, BLP Calibration, CLAN & Plots
# ---------------------------------------------------------------------------

def test_cate_blp_gates_clan_and_plotting(panel_cate_df: pd.DataFrame):
    fit = PLPR(
        data=panel_cate_df,
        y="y",
        d="d",
        x=["x0", "x1", "x2", "x3"],
        fe=["unit_id", "time_id"],
        fe_strategy="within",
        ml_y="rust_lasso",
        ml_d="rust_lasso",
        resampling="unit_kfold",
        n_folds=4,
        vce="cluster",
        cluster=["unit_id", "time_id"],
        seed=42,
    ).fit()

    cate = CATEPanel(fit)

    # 1. Moderator BLP: tau(Z) = 1.5 + 1.2 * z0 - 0.8 * z1
    blp = cate.blp(moderators=["z0", "z1"], n_boot=600, weights="mammen", alpha=0.05, seed=42)
    assert blp.names == ["intercept", "z0", "z1"]
    assert abs(blp.coef[0] - 1.5) < 0.15
    assert abs(blp.coef[1] - 1.2) < 0.18
    assert abs(blp.coef[2] - (-0.8)) < 0.18
    assert blp.joint_heterogeneity_p_value < 0.01
    assert np.all(blp.sim_lower <= blp.pt_lower)
    assert np.all(blp.sim_upper >= blp.pt_upper)

    blp_df = blp.to_dataframe("pandas")
    assert list(blp_df["term"]) == ["intercept", "z0", "z1"]
    assert "PanelDML CATE Moderator" in str(blp)

    # 2. Sorted GATES + BLP Calibration + CLAN
    gates = cate.gates(
        features=["z0", "z1", "x0", "x1"],
        n_groups=4,
        n_boot=600,
        weights="mammen",
        alpha=0.05,
        seed=42,
    )
    assert gates.n_groups == 4
    assert abs(gates.beta_ate - 1.5) < 0.18
    assert gates.beta_het > 0.65
    assert gates.p_value_het < 0.01
    assert gates.joint_heterogeneity_p_value < 0.01
    assert gates.tb_diff > 2.2
    assert gates.tb_p_value < 0.01
    assert np.all(np.diff(gates.gamma) > 0.0)
    assert set(gates.group_assignments.tolist()) == {1, 2, 3, 4}

    clan_df = gates.clan(["z0", "z1"])
    z0_row = clan_df.loc[clan_df["variable"] == "z0"].iloc[0]
    z1_row = clan_df.loc[clan_df["variable"] == "z1"].iloc[0]
    assert z0_row["diff_top_minus_bottom"] > 1.2
    assert z1_row["diff_top_minus_bottom"] < -0.7

    # 3. Headless matplotlib plotting smoke test
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_blp, ax_blp = blp.plot()
    fig_gates, ax_gates = gates.plot()
    assert ax_blp.get_xlabel() != ""
    assert ax_gates.get_ylabel() != ""
    plt.close(fig_blp)
    plt.close(fig_gates)


# ---------------------------------------------------------------------------
# 6. Extended Frontier Estimators: GBDT, IFE Jackknife, PLPIV, IRM, StaggeredDiD & OVB
# ---------------------------------------------------------------------------


def test_plpr_rust_gbdt_handles_nonlinear_confounding():
    rng = np.random.default_rng(202607)
    n_units, n_times, p = 200, 12, 5
    n = n_units * n_times
    theta_true = 2.0

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    x_u = rng.normal(0.0, 0.6, n_units)
    x = rng.uniform(-2.0, 2.0, (n, p))
    x[:, 3] = x_u[unit_id] + 0.1 * rng.normal(0.0, 1.0, n)

    nl = 1.2 * (x[:, 0] ** 2 - 1.33) + 1.0 * np.cos(1.3 * x[:, 1])
    d = 0.8 * nl + 0.6 * x_u[unit_id] + rng.normal(0.0, 0.7, n)
    y = theta_true * d + 1.2 * nl + 0.8 * x_u[unit_id] + rng.normal(0.0, 0.6, n)
    df = pd.DataFrame({"unit_id": unit_id, "time_id": time_id, "y": y, "d": d, **{f"x{j}": x[:, j] for j in range(p)}})

    fit_lasso = PLPR(
        data=df, y="y", d="d", x=[f"x{j}" for j in range(p)],
        fe=["unit_id", "time_id"], fe_strategy="cre",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=5, cluster=["unit_id", "time_id"], seed=42,
    ).fit()

    fit_gbdt = PLPR(
        data=df, y="y", d="d", x=[f"x{j}" for j in range(p)],
        fe=["unit_id", "time_id"], fe_strategy="cre",
        ml_y=GbdtSpec(n_estimators=160, max_depth=4, learning_rate=0.07, l2_reg=0.2),
        ml_d="rust_gbdt",
        resampling="unit_kfold", n_folds=5, cluster=["unit_id", "time_id"], seed=42,
    ).fit()

    assert abs(fit_gbdt.theta - theta_true) < 0.20
    assert abs(fit_gbdt.theta - theta_true) < 0.25 * abs(fit_lasso.theta - theta_true)


def test_plpr_ife_jackknife_bias_correction(panel_ife_ar1_df: pd.DataFrame):
    ife_jk = PLPR(
        data=panel_ife_ar1_df,
        y="y",
        d="d",
        x=[f"x{j}" for j in range(4)],
        fe=["unit_id", "time_id"],
        fe_strategy="ife",
        jackknife_bias_correct=True,
        ml_y="rust_lasso",
        ml_d="rust_lasso",
        resampling="unit_kfold",
        n_folds=4,
        cluster=["unit_id", "time_id"],
        seed=42,
    ).fit()

    assert math.isfinite(ife_jk.theta)
    assert ife_jk.se > 0.0
    assert abs(ife_jk.theta - 1.5) < 0.18


def test_plpiv_strong_and_weak_instruments():
    rng = np.random.default_rng(202608)
    n_units, n_times = 100, 12
    n = n_units * n_times
    theta_true = 2.2

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    alpha = rng.normal(0.0, 0.9, n_units)
    gamma = rng.normal(0.0, 0.6, n_times)
    x = rng.normal(0.0, 1.0, (n, 3))
    z_strong = rng.normal(0.0, 1.0, n)
    z_weak = rng.normal(0.0, 1.0, n)
    u_endog = rng.normal(0.0, 1.0, n)

    d = 1.2 * z_strong + 0.6 * x[:, 0] + alpha[unit_id] + gamma[time_id] + 1.1 * u_endog + rng.normal(0.0, 0.4, n)
    y = theta_true * d + 1.0 * x[:, 0] - 0.5 * x[:, 1] + 1.2 * alpha[unit_id] + gamma[time_id] + 1.4 * u_endog + rng.normal(0.0, 0.4, n)

    df = pd.DataFrame({
        "unit_id": unit_id, "time_id": time_id, "y": y, "d": d,
        "z_strong": z_strong, "z_weak": z_weak,
        "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2],
    })

    ols_fit = PLPR(
        data=df, y="y", d="d", x=["x0", "x1", "x2"],
        fe=["unit_id", "time_id"], fe_strategy="within",
        resampling="two_way_kfold", n_folds=(4, 2), cluster=["unit_id", "time_id"], seed=42,
    ).fit()
    assert abs(ols_fit.theta - theta_true) > 0.35

    iv_fit = PLPIV(
        data=df, y="y", d="d", x=["x0", "x1", "x2"], z=["z_strong"],
        fe=["unit_id", "time_id"], fe_strategy="within",
        resampling="two_way_kfold", n_folds=(4, 2), cluster=["unit_id", "time_id"], null_theta=0.0, seed=42,
    ).fit()
    assert abs(iv_fit.theta - theta_true) < 0.12
    assert iv_fit.first_stage_f > 50.0
    assert iv_fit.ar_p_value < 1e-4

    weak_iv = PLPIV(
        data=df, y="y", d="d", x=["x0", "x1", "x2"], z=["z_weak"],
        fe=["unit_id", "time_id"], fe_strategy="within",
        resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], seed=42,
    ).fit()
    assert weak_iv.first_stage_f < 10.0


def test_irm_ate_att_and_cate_gates():
    rng = np.random.default_rng(202609)
    n_units, n_times = 120, 10
    n = n_units * n_times

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    x0 = rng.normal(0.0, 1.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)

    logits = 1.2 * x0 - 0.4 * x1
    prop = 1.0 / (1.0 + np.exp(-logits))
    d = rng.binomial(1, prop).astype(np.float64)

    tau_x = 1.5 + 1.0 * x0
    g0 = 0.8 * np.sin(x0) + 0.6 * x1 ** 2
    y = g0 + d * tau_x + rng.normal(0.0, 0.5, n)

    df = pd.DataFrame({"unit_id": unit_id, "time_id": time_id, "y": y, "d": d, "x0": x0, "x1": x1, "x2": x2})

    ate_fit = IRM(
        data=df, y="y", d="d", x=["x0", "x1", "x2"],
        unit_id="unit_id", time_id="time_id",
        fe_strategy="cre", estimand="ate",
        ml_g0="rust_gbdt", ml_g1="rust_gbdt", ml_m="rust_lasso",
        n_folds=4, cluster=["unit_id"], seed=42,
    ).fit()
    att_fit = IRM(
        data=df, y="y", d="d", x=["x0", "x1", "x2"],
        unit_id="unit_id", time_id="time_id",
        fe_strategy="cre", estimand="att",
        ml_g0="rust_gbdt", ml_g1="rust_gbdt", ml_m="rust_lasso",
        n_folds=4, cluster=["unit_id"], seed=42,
    ).fit()

    assert abs(ate_fit.theta - 1.5) < 0.18
    # Since E[x0 | D=1] > 0, ATT exceeds ATE (= 1.5)
    assert att_fit.theta > ate_fit.theta + 0.15

    gates_irm = CATEPanel(ate_fit).gates(features=["x0", "x1", "x2"], n_groups=3, n_boot=300, seed=42)
    assert gates_irm.tb_diff > 1.0
    assert gates_irm.joint_heterogeneity_p_value < 0.01


def test_staggered_did_pretrends_and_dynamic_ramp():
    rng = np.random.default_rng(202610)
    n_units, n_times = 120, 10
    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)

    # Cohorts: never treated (0), cohort 4, cohort 6
    unit_cohort = np.where(np.arange(n_units) < 40, 0, np.where(np.arange(n_units) < 80, 4, 6)).astype(np.uint32)
    cohort_id = unit_cohort[unit_id]
    treated_now = ((cohort_id > 0) & (time_id >= cohort_id)).astype(np.float64)

    alpha = rng.normal(0.0, 0.8, n_units)
    x0_u = rng.normal(0.0, 1.0, n_units) + 0.4 * (unit_cohort > 0)
    x1_u = rng.normal(0.0, 1.0, n_units)
    x0 = x0_u[unit_id]
    x1 = x1_u[unit_id]

    rel_time = np.where(cohort_id > 0, time_id.astype(np.int64) - cohort_id.astype(np.int64), -100)
    dyn_effect = np.where((cohort_id > 0) & (rel_time >= 0), 1.0 + 0.5 * rel_time, 0.0)
    y = alpha[unit_id] + 0.25 * time_id * (1.0 + 0.4 * x0 - 0.3 * x1) + dyn_effect + rng.normal(0.0, 0.35, len(x0))

    df = pd.DataFrame({"unit_id": unit_id, "time_id": time_id, "cohort_id": cohort_id, "y": y, "d": treated_now, "x0": x0, "x1": x1})

    did = StaggeredDiD(
        data=df, y="y", d="d", x=["x0", "x1"],
        unit_id="unit_id", time_id="time_id", cohort_id="cohort_id",
        control_group="not_yet_treated", min_event_time=-3, max_event_time=3,
        k_unit_folds=4, n_boot=400, seed=42,
    ).fit()

    es = did.event_study_dataframe()
    assert did.pretrend_p_value > 0.05
    e0 = es.loc[es["event_time"] == 0, "att"].iloc[0]
    e2 = es.loc[es["event_time"] == 2, "att"].iloc[0]
    assert abs(e0 - 1.0) < 0.25
    assert abs(e2 - 2.0) < 0.30
    assert did.overall_se > 0.0


def test_ovb_benchmark_and_sensitivity_contour(panel_ovb_df: pd.DataFrame):
    full_fit = PLPR(
        data=panel_ovb_df, y="y", d="d", x=["x0", "x1"],
        fe=["unit_id", "time_id"], fe_strategy="none",
        resampling="unit_kfold", n_folds=4, cluster=["unit_id"], seed=42,
    ).fit()
    rest_fit = PLPR(
        data=panel_ovb_df, y="y", d="d", x=["x1"],
        fe=["unit_id", "time_id"], fe_strategy="none",
        resampling="unit_kfold", n_folds=4, cluster=["unit_id"], seed=42,
    ).fit()

    bench = full_fit.benchmark_sensitivity(rest_fit, mult_y=1.0, mult_d=1.0)
    assert bench["bench_r2_y"] > 0.0 and bench["bench_r2_d"] > 0.0
    assert bench["bound_lower"] < bench["theta_short"] < bench["bound_upper"]

    contour = full_fit.sensitivity_contour(grid_y=[0.05, 0.10, 0.25], grid_d=[0.05, 0.15])
    assert contour.shape == (6, 7)
    assert np.all(np.isfinite(contour))


def test_abdml_fod_and_conley_dyadic_vce():
    # 1. Dynamic predetermined feedback at T=6: AB_DML FOD avoids Nickell bias
    rng = np.random.default_rng(202611)
    n_u, n_t = 220, 6
    u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
    t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
    x0 = rng.normal(0.0, 1.0, n_u * n_t)
    x1 = rng.normal(0.0, 1.0, n_u * n_t)

    d = np.zeros(n_u * n_t)
    y = np.zeros(n_u * n_t)
    theta_true = 1.4
    for uid in range(n_u):
        alpha = rng.normal(0.0, 0.8)
        prev_d = rng.normal(0.0, 0.5)
        prev_e = 0.0
        for tid in range(n_t):
            idx = uid * n_t + tid
            di = 0.65 * prev_d + 0.70 * prev_e + 0.5 * x0[idx] + 0.4 * alpha + rng.normal(0.0, 0.5)
            eps = rng.normal(0.0, 0.55)
            yi = theta_true * di + 0.8 * x0[idx] - 0.4 * x1[idx] + alpha + eps
            d[idx], y[idx] = di, yi
            prev_d, prev_e = di, eps

    df = pd.DataFrame({
        "unit_id": u, "time_id": t, "y": y, "d": d, "x0": x0, "x1": x1,
        "lat": 40.0 + (u // 15) * 0.4,
        "lon": -95.0 + (u % 15) * 0.4,
        "origin_id": u // 15,
        "dest_id": u % 15,
    })

    twfe = PLPR(df, y="y", d="d", x=["x0", "x1"], fe=["unit_id", "time_id"], fe_strategy="within", resampling="unit_kfold", n_folds=4, seed=42).fit()
    ab = ABDML(df, y="y", d="d", x=["x0", "x1"], unit_id="unit_id", time_id="time_id", n_lags=1, k_unit_folds=5, seed=42).fit()

    assert abs(twfe.theta - theta_true) > 0.12
    assert abs(ab.theta - theta_true) < 0.15
    assert ab.first_stage_f > 10.0
    assert "ABDML" in ab.summary()

    # 2. Spatial Conley & Dyadic VCE
    con0 = twfe.conley_vce(lat="lat", lon="lon", cutoff_km=0.0)
    con250 = twfe.conley_vce(lat="lat", lon="lon", cutoff_km=250.0)
    dyad = twfe.dyadic_vce(origin_id="origin_id", dest_id="dest_id")
    assert con250["active_pairs"] > 0
    assert con250["se"] > 0.0 and con0["se"] > 0.0 and dyad["se"] > 0.0


def test_lpdml_ife_removes_interactive_factor_bias():
    rng = np.random.default_rng(202612)
    n_u, n_t = 70, 20
    u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
    t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
    lam = rng.normal(0.0, 1.0, (n_u, 2))
    fac = np.zeros((n_t, 2))
    for j in range(n_t):
        pf = fac[j - 1] if j > 0 else 0.0
        fac[j] = 0.50 * pf + rng.normal(0.0, 0.85, 2)
    fshock = lam @ fac.T
    x0 = rng.normal(0.0, 0.7, (n_u, n_t))
    v = rng.normal(0.0, 0.7, (n_u, n_t))
    d = 0.90 * fshock + 0.40 * x0 + v
    true_irf = [0.50, 0.85, 0.70]
    y = np.zeros((n_u, n_t))
    for tid in range(n_t):
        dyn = sum(true_irf[h] * v[:, tid - h] for h in range(len(true_irf)) if tid >= h)
        y[:, tid] = 1.40 * fshock[:, tid] + 0.50 * x0[:, tid] + dyn + rng.normal(0.0, 0.35, n_u)

    df = pd.DataFrame({
        "unit_id": u,
        "time_id": t,
        "y": y.ravel(),
        "d": d.ravel(),
        "x0": x0.ravel(),
    })

    lp_twfe = LPDML(
        df, y="y", d="d", x=["x0"], fe=["unit_id", "time_id"], fe_strategy="within",
        max_horizon=2, outcome_spec="level", auto_horizon_embargo=True,
        resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], n_boot=300, seed=42,
    ).fit()
    lp_ife = LPDML(
        df, y="y", d="d", x=["x0"], fe=["unit_id", "time_id"], fe_strategy="ife",
        max_horizon=2, outcome_spec="level", auto_horizon_embargo=True,
        resampling="unit_kfold", n_folds=4, cluster=["unit_id", "time_id"], n_boot=300, seed=42,
    ).fit()

    twfe_h0 = lp_twfe._raw_res.horizons[0].theta
    ife_h0 = lp_ife._raw_res.horizons[0].theta
    ife_h1 = lp_ife._raw_res.horizons[1].theta
    assert abs(ife_h0 - true_irf[0]) < 0.15
    assert abs(ife_h1 - true_irf[1]) < 0.20
    assert abs(ife_h0 - true_irf[0]) < 0.35 * abs(twfe_h0 - true_irf[0])


def test_ppml_ipcw_and_policy_tree():
    from paneldml import IPCW_Panel, PPML_DML
    from paneldml.cate import CATEPanel

    rng = np.random.default_rng(202617)
    n_u, n_t = 90, 10
    u = np.repeat(np.arange(n_u, dtype=np.int32), n_t)
    t = np.tile(np.arange(n_t, dtype=np.int32), n_u)
    alpha = rng.normal(0.0, 0.5, n_u)
    gamma = rng.normal(0.0, 0.3, n_t)
    x0 = rng.uniform(-1.0, 1.0, n_u * n_t)
    x1 = rng.uniform(-1.0, 1.0, n_u * n_t)
    d = 0.5 * x0 - 0.3 * x1 + 0.5 * alpha[u] + 0.3 * gamma[t] + rng.normal(0.0, 0.5, n_u * n_t)
    eta = 0.70 * d + 0.4 * x0 - 0.2 * x1 + alpha[u] + gamma[t]
    y_cnt = rng.poisson(np.exp(np.clip(eta, -5.0, 4.0))).astype(np.float64)

    df_p = pd.DataFrame({"unit_id": u, "time_id": t, "y": y_cnt, "d": d, "x0": x0, "x1": x1})
    pp = PPML_DML(df_p, y="y", d="d", x=["x0", "x1"], fe=["unit_id", "time_id"], seed=42).fit()
    assert abs(pp.theta - 0.70) < 0.15
    assert pp.n_zeros > 50 and pp.se > 0.0

    # IPCW & PolicyTree
    n_u2, n_t2 = 160, 8
    u2 = np.repeat(np.arange(n_u2, dtype=np.int32), n_t2)
    t2 = np.tile(np.arange(n_t2, dtype=np.int32), n_u2)
    a2 = rng.normal(0.0, 0.5, n_u2)
    w0 = rng.uniform(-1.4, 1.4, n_u2 * n_t2)
    w1 = rng.uniform(-1.4, 1.4, n_u2 * n_t2)
    d2 = 0.4 * w0 + 0.35 * a2[u2] + rng.normal(0.0, 0.8, n_u2 * n_t2)
    tau2 = 1.0 + 0.8 * w0
    y2 = tau2 * d2 + 0.5 * w0 - 0.3 * w1 + 0.6 * a2[u2] + rng.normal(0.0, 0.4, n_u2 * n_t2)
    p_obs = 1.0 / (1.0 + np.exp(-1.2 * w0))
    obs = (rng.uniform(0.0, 1.0, n_u2 * n_t2) < p_obs).astype(np.uint8)
    df_i = pd.DataFrame({"unit_id": u2, "time_id": t2, "y": y2, "d": d2, "w0": w0, "w1": w1, "obs": obs})
    ip = IPCW_Panel(df_i, y="y", d="d", x=["w0", "w1"], observed="obs", unit_id="unit_id", time_id="time_id", seed=42).fit()
    assert abs(ip.theta - 1.0) < 0.25 and ip.se > 0.0

    fit_irm_src = PLPR(df_p, y="y", d="d", x=["x0", "x1"], fe=["unit_id", "time_id"], seed=42).fit()
    cate = CATEPanel(fit_irm_src)
    tree = cate.fit_policy_tree(moderators=["x0", "x1"], depth=2, unit_cost=0.1)
    assert tree.policy_se > 0.0 and len(tree.rules) >= 2
    pv = cate.policy_value(actions=tree.actions, unit_cost=0.1)
    assert abs(pv.value - tree.policy_value) < 1e-12


def test_public_api_exports():
    import paneldml as pdml
    import paneldml.cate as pdml_cate

    for sym in pdml.__all__:
        assert hasattr(pdml, sym), f"Missing export paneldml.{sym}"
    for sym in pdml_cate.__all__:
        assert hasattr(pdml_cate, sym), f"Missing export paneldml.cate.{sym}"
    assert pdml.IRM_Panel is pdml.IRM
    assert pdml.CSDML is pdml.StaggeredDiD





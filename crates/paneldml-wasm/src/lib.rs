//! WebAssembly / JSON FFI bridge for `paneldml-core`.
//!
//! All eight entry points expose deterministic pure-Rust estimation routines
//! serialized cleanly via JSON, delegating through pure-Rust `*_impl` functions
//! so native `cargo test -p paneldml-wasm` runs without `wasm32` hosts.

use faer::Mat;
use paneldml_core::prelude::*;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

// ---------------------------------------------------------------------------
// Shared Configuration & Serialization Helpers
// ---------------------------------------------------------------------------

enum WasmLearner {
    Enet(ElasticNetLearner),
    Gbdt(GbdtLearner),
}

impl NuisanceLearner for WasmLearner {
    fn is_thread_safe(&self) -> bool {
        true
    }

    fn fit_predict(
        &self,
        x_train: faer::MatRef<'_, f64>,
        y_train: &[f64],
        x_test: faer::MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        match self {
            Self::Enet(l) => l.fit_predict(x_train, y_train, x_test, out_pred),
            Self::Gbdt(g) => g.fit_predict(x_train, y_train, x_test, out_pred),
        }
    }
}

fn build_learner(kind: Option<&str>, seed: u64) -> Result<WasmLearner, String> {
    match kind.unwrap_or("rust_lasso") {
        "rust_lasso" | "rust_elasticnet" | "lasso" => ElasticNetLearner::new(ElasticNetConfig {
            alpha: if kind == Some("rust_elasticnet") {
                0.5
            } else {
                1.0
            },
            n_lambda: 35,
            cv_folds: 4,
            seed,
            ..Default::default()
        })
        .map(WasmLearner::Enet)
        .map_err(|e| e.to_string()),
        "rust_ridge" | "ridge" => ElasticNetLearner::new(ElasticNetConfig {
            alpha: 0.0,
            n_lambda: 35,
            cv_folds: 4,
            seed,
            ..Default::default()
        })
        .map(WasmLearner::Enet)
        .map_err(|e| e.to_string()),
        "rust_gbdt" | "gbdt" => GbdtLearner::new(GbdtConfig {
            seed,
            ..Default::default()
        })
        .map(WasmLearner::Gbdt)
        .map_err(|e| e.to_string()),
        other => Err(format!("Unsupported WASM learner kind '{other}'.")),
    }
}

fn vecs_to_mat(rows: usize, cols: usize, flat_row_major: &[f64]) -> Result<Mat<f64>, String> {
    if flat_row_major.len() != rows.saturating_mul(cols) {
        return Err(format!(
            "Matrix buffer length {} does not match {rows}x{cols}.",
            flat_row_major.len()
        ));
    }
    Ok(Mat::from_fn(rows, cols, |r, c| {
        flat_row_major[r * cols + c]
    }))
}

fn parse_fe_strategy(raw: Option<&str>) -> Result<FeStrategy, String> {
    match raw.unwrap_or("within") {
        "none" | "ife" => Ok(FeStrategy::None),
        "within" => Ok(FeStrategy::Within),
        "cre" => Ok(FeStrategy::Cre {
            include_time_means: false,
        }),
        "cre_twoway" => Ok(FeStrategy::Cre {
            include_time_means: true,
        }),
        "fd" => Ok(FeStrategy::FirstDifference),
        other => Err(format!("Unsupported fe_strategy '{other}'.")),
    }
}

fn parse_resampling(
    raw: Option<&str>,
    k_unit: usize,
    k_time: usize,
    embargo: usize,
) -> Result<ResamplingStrategy, String> {
    match raw.unwrap_or("unit_kfold") {
        "unit_kfold" => Ok(ResamplingStrategy::UnitKFold {
            k_unit: k_unit.max(2),
        }),
        "block_time_kfold" => Ok(ResamplingStrategy::BlockTimeKFold {
            k_time: k_time.max(2),
            embargo,
        }),
        "two_way_kfold" => Ok(ResamplingStrategy::TwoWayKFold {
            k_unit: k_unit.max(2),
            k_time: k_time.max(2),
            embargo,
        }),
        other => Err(format!("Unsupported resampling strategy '{other}'.")),
    }
}

// ---------------------------------------------------------------------------
// 1. PLPR
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct PlprInput {
    y: Vec<f64>,
    d: Vec<f64>,
    x: Vec<f64>,
    n_features: usize,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    fe_strategy: Option<String>,
    resampling: Option<String>,
    k_unit: Option<usize>,
    k_time: Option<usize>,
    embargo: Option<usize>,
    ml_y: Option<String>,
    ml_d: Option<String>,
    n_reps: Option<usize>,
    seed: Option<u64>,
}

#[derive(Serialize)]
struct PlprOutput {
    theta: f64,
    se: f64,
    t_stat: f64,
    n_obs: usize,
    min_clusters: usize,
    r2_y: f64,
    r2_d: f64,
    y_tilde: Vec<f64>,
    d_tilde: Vec<f64>,
}

pub fn fit_plpr_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: PlprInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.y.len();
    let x_mat = vecs_to_mat(n, inp.n_features, &inp.x)?;
    let fe_groups: Vec<&[u32]> = vec![&inp.unit_id, &inp.time_id];
    let clusters: Vec<&[u32]> = vec![&inp.unit_id, &inp.time_id];
    let panel = PanelView {
        y: &inp.y,
        d: &inp.d,
        x: x_mat.as_ref(),
        z: None,
        unit_id: &inp.unit_id,
        time_id: &inp.time_id,
        fe_groups,
        clusters,
    };

    let seed = inp.seed.unwrap_or(42);
    let cfg = PlprConfig {
        fe_strategy: parse_fe_strategy(inp.fe_strategy.as_deref())?,
        resampling: parse_resampling(
            inp.resampling.as_deref(),
            inp.k_unit.unwrap_or(4),
            inp.k_time.unwrap_or(2),
            inp.embargo.unwrap_or(0),
        )?,
        n_reps: inp.n_reps.unwrap_or(1).max(1),
        seed,
        ..Default::default()
    };

    let ly = build_learner(inp.ml_y.as_deref(), seed.wrapping_add(11))?;
    let ld = build_learner(inp.ml_d.as_deref(), seed.wrapping_add(29))?;
    let res = fit_plpr_sequential(&panel, &ly, &ld, &cfg).map_err(|e| e.to_string())?;
    let rep = &res.reps[0];

    let out = PlprOutput {
        theta: res.theta,
        se: res.se,
        t_stat: if res.se > 0.0 {
            res.theta / res.se
        } else {
            0.0
        },
        n_obs: res.n_obs,
        min_clusters: res.min_clusters,
        r2_y: res.r2_y,
        r2_d: res.r2_d,
        y_tilde: rep.y_tilde.clone(),
        d_tilde: rep.d_tilde.clone(),
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 2. PLPIV
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct PlpivInput {
    y: Vec<f64>,
    d: Vec<f64>,
    x: Vec<f64>,
    n_features: usize,
    z: Vec<f64>,
    n_instruments: usize,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    fe_strategy: Option<String>,
    k_unit: Option<usize>,
    seed: Option<u64>,
}

#[derive(Serialize)]
struct PlpivOutput {
    theta: f64,
    se: f64,
    first_stage_f: f64,
    ar_chi2: f64,
    ar_p_value: f64,
    n_obs: usize,
    min_clusters: usize,
}

pub fn fit_plpiv_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: PlpivInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.y.len();
    let x_mat = vecs_to_mat(n, inp.n_features, &inp.x)?;
    let z_mat = vecs_to_mat(n, inp.n_instruments, &inp.z)?;
    let clusters: Vec<&[u32]> = vec![&inp.unit_id, &inp.time_id];
    let panel = PanelView {
        y: &inp.y,
        d: &inp.d,
        x: x_mat.as_ref(),
        z: Some(z_mat.as_ref()),
        unit_id: &inp.unit_id,
        time_id: &inp.time_id,
        fe_groups: vec![&inp.unit_id, &inp.time_id],
        clusters: clusters.clone(),
    };
    let seed = inp.seed.unwrap_or(42);
    let cfg = PlpivConfig {
        fe_strategy: parse_fe_strategy(inp.fe_strategy.as_deref())?,
        resampling: ResamplingStrategy::UnitKFold {
            k_unit: inp.k_unit.unwrap_or(4).max(2),
        },
        seed,
        ..Default::default()
    };
    let ly = build_learner(Some("rust_lasso"), seed.wrapping_add(11))?;
    let ld = build_learner(Some("rust_lasso"), seed.wrapping_add(29))?;
    let lz = build_learner(Some("rust_lasso"), seed.wrapping_add(47))?;
    let res = fit_plpiv_sequential(&panel, z_mat.as_ref(), &ly, &ld, &lz, &clusters, &cfg)
        .map_err(|e| e.to_string())?;

    let out = PlpivOutput {
        theta: res.theta,
        se: res.se,
        first_stage_f: res.first_stage_f,
        ar_chi2: res.anderson_rubin.chi2_stat,
        ar_p_value: res.anderson_rubin.p_value,
        n_obs: res.n_obs,
        min_clusters: res.min_clusters,
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 3. IRM
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct IrmInput {
    y: Vec<f64>,
    d: Vec<f64>,
    x: Vec<f64>,
    n_features: usize,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    estimand: Option<String>,
    fe_strategy: Option<String>,
    k_unit: Option<usize>,
    seed: Option<u64>,
}

#[derive(Serialize)]
struct IrmOutput {
    theta: f64,
    se: f64,
    t_stat: f64,
    p_value: f64,
    n_obs: usize,
    min_propensity: f64,
    max_propensity: f64,
    brier_score: f64,
}

pub fn fit_irm_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: IrmInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.y.len();
    let x_mat = vecs_to_mat(n, inp.n_features, &inp.x)?;
    let panel = PanelView {
        y: &inp.y,
        d: &inp.d,
        x: x_mat.as_ref(),
        z: None,
        unit_id: &inp.unit_id,
        time_id: &inp.time_id,
        fe_groups: vec![],
        clusters: vec![&inp.unit_id],
    };
    let seed = inp.seed.unwrap_or(42);
    let estimand = match inp.estimand.as_deref().unwrap_or("ate") {
        "att" => IrmEstimand::Att,
        _ => IrmEstimand::Ate,
    };
    let fe_strategy = match inp.fe_strategy.as_deref().unwrap_or("cre") {
        "none" => IrmFeStrategy::None,
        _ => IrmFeStrategy::Cre,
    };
    let cfg = IrmConfig {
        fe_strategy,
        estimand,
        resampling: ResamplingStrategy::UnitKFold {
            k_unit: inp.k_unit.unwrap_or(4).max(2),
        },
        seed,
        ..Default::default()
    };
    let g0 = build_learner(Some("rust_gbdt"), seed.wrapping_add(11))?;
    let g1 = build_learner(Some("rust_gbdt"), seed.wrapping_add(23))?;
    let m = build_learner(Some("rust_lasso"), seed.wrapping_add(37))?;
    let res = fit_irm_sequential(&panel, &g0, &g1, &m, &cfg).map_err(|e| e.to_string())?;

    let out = IrmOutput {
        theta: res.theta,
        se: res.se,
        t_stat: res.t_stat,
        p_value: res.p_value,
        n_obs: res.n_obs,
        min_propensity: res.propensity_audit.min_propensity,
        max_propensity: res.propensity_audit.max_propensity,
        brier_score: res.propensity_audit.brier_score,
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 4. LPDML
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct LpDmlInput {
    y: Vec<f64>,
    d: Vec<f64>,
    x: Vec<f64>,
    n_features: usize,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    max_horizon: Option<usize>,
    seed: Option<u64>,
}

#[derive(Serialize)]
struct LpHorizonOut {
    horizon: usize,
    theta: f64,
    se: f64,
    pt_lower: f64,
    pt_upper: f64,
    sim_lower: f64,
    sim_upper: f64,
}

#[derive(Serialize)]
struct LpDmlOutput {
    horizons: Vec<LpHorizonOut>,
    joint_p_value: f64,
    crit_simultaneous: f64,
}

pub fn fit_lpdml_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: LpDmlInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.y.len();
    let x_mat = vecs_to_mat(n, inp.n_features, &inp.x)?;
    let panel = PanelView {
        y: &inp.y,
        d: &inp.d,
        x: x_mat.as_ref(),
        z: None,
        unit_id: &inp.unit_id,
        time_id: &inp.time_id,
        fe_groups: vec![&inp.unit_id, &inp.time_id],
        clusters: vec![&inp.unit_id, &inp.time_id],
    };
    let seed = inp.seed.unwrap_or(42);
    let cfg = LpDmlConfig {
        max_horizon: inp.max_horizon.unwrap_or(2),
        outcome_spec: LpOutcomeSpec::LongDifference,
        auto_horizon_embargo: true,
        plpr: PlprConfig {
            fe_strategy: FeStrategy::Within,
            resampling: ResamplingStrategy::UnitKFold { k_unit: 4 },
            seed,
            ..Default::default()
        },
        bootstrap: WildBootstrapConfig {
            n_boot: 300,
            weight: WildWeight::Mammen,
            alpha: 0.05,
            finite_sample_scale: true,
            seed: seed.wrapping_add(101),
        },
    };
    let ly = build_learner(Some("rust_lasso"), seed.wrapping_add(11))?;
    let ld = build_learner(Some("rust_lasso"), seed.wrapping_add(29))?;
    let res = fit_lpdml_sequential(&panel, &ly, &ld, &cfg).map_err(|e| e.to_string())?;

    let horizons = res
        .horizons
        .iter()
        .enumerate()
        .map(|(h, hz)| LpHorizonOut {
            horizon: h,
            theta: hz.theta,
            se: hz.se,
            pt_lower: hz.pt_lower,
            pt_upper: hz.pt_upper,
            sim_lower: hz.sim_lower,
            sim_upper: hz.sim_upper,
        })
        .collect();

    let out = LpDmlOutput {
        horizons,
        joint_p_value: res.bootstrap.joint_p_value,
        crit_simultaneous: res.bootstrap.crit_simultaneous,
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 5. StaggeredDiD
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct StaggeredDidInput {
    y: Vec<f64>,
    d: Vec<f64>,
    x: Vec<f64>,
    n_features: usize,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    cohort_id: Vec<u32>,
    control_group: Option<String>,
    min_event_time: Option<isize>,
    max_event_time: Option<isize>,
    seed: Option<u64>,
}

#[derive(Serialize)]
struct EventPointOut {
    event_time: isize,
    att: f64,
    se: f64,
    pt_lower: f64,
    pt_upper: f64,
}

#[derive(Serialize)]
struct StaggeredDidOutput {
    overall_att: f64,
    overall_se: f64,
    pretrend_p_value: f64,
    event_study: Vec<EventPointOut>,
}

pub fn fit_staggered_did_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: StaggeredDidInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.y.len();
    let x_mat = vecs_to_mat(n, inp.n_features, &inp.x)?;
    let panel = PanelView {
        y: &inp.y,
        d: &inp.d,
        x: x_mat.as_ref(),
        z: None,
        unit_id: &inp.unit_id,
        time_id: &inp.time_id,
        fe_groups: vec![],
        clusters: vec![&inp.unit_id],
    };
    let seed = inp.seed.unwrap_or(42);
    let control_group = match inp.control_group.as_deref().unwrap_or("not_yet_treated") {
        "never_treated" => ControlGroup::NeverTreated,
        _ => ControlGroup::NotYetTreated,
    };
    let cfg = StaggeredDidConfig {
        control_group,
        min_event_time: inp.min_event_time.unwrap_or(-2),
        max_event_time: inp.max_event_time.unwrap_or(2),
        bootstrap: WildBootstrapConfig {
            n_boot: 250,
            weight: WildWeight::Mammen,
            alpha: 0.05,
            finite_sample_scale: true,
            seed: seed.wrapping_add(101),
        },
        seed,
        ..Default::default()
    };
    let lm = build_learner(Some("rust_lasso"), seed.wrapping_add(11))?;
    let lp = build_learner(Some("rust_lasso"), seed.wrapping_add(29))?;
    let res = fit_staggered_did_sequential(&panel, &inp.cohort_id, &lm, &lp, &cfg)
        .map_err(|e| e.to_string())?;

    let event_study = res
        .event_study
        .into_iter()
        .map(|e| EventPointOut {
            event_time: e.event_time,
            att: e.att,
            se: e.se,
            pt_lower: e.pt_lower,
            pt_upper: e.pt_upper,
        })
        .collect();
    let out = StaggeredDidOutput {
        overall_att: res.overall_att,
        overall_se: res.overall_se,
        pretrend_p_value: res.pretrend_p_value,
        event_study,
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 6. Bai (2009) IFE Slope Estimation
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct BaiIfeInput {
    y: Vec<f64>,
    d: Vec<f64>,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    max_rank: Option<usize>,
    jackknife_bias_correct: Option<bool>,
}

#[derive(Serialize)]
struct BaiIfeOutput {
    theta: f64,
    theta_uncorrected: f64,
    jackknife_bias: f64,
    se: f64,
    rank: usize,
    converged: bool,
}

pub fn estimate_bai_ife_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: BaiIfeInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let cfg = IfeConfig {
        rank: RankSelection::BaiNgIcp2 {
            max_rank: inp.max_rank.unwrap_or(5),
        },
        absorb_additive_twfe: true,
        jackknife_bias_correct: inp.jackknife_bias_correct.unwrap_or(false),
        ..Default::default()
    };
    let clusters: Vec<&[u32]> = vec![&inp.unit_id, &inp.time_id];
    let res = estimate_bai_ife_slope(
        &inp.y,
        &inp.d,
        &inp.unit_id,
        &inp.time_id,
        &clusters,
        &cfg,
        &CgmConfig::default(),
        80,
        1e-7,
    )
    .map_err(|e| e.to_string())?;
    let out = BaiIfeOutput {
        theta: res.theta,
        theta_uncorrected: res.theta_uncorrected,
        jackknife_bias: res.jackknife_bias,
        se: res.se,
        rank: res.rank,
        converged: res.converged,
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 7. Panel OVB Sensitivity
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct SensitivityInput {
    y_tilde: Vec<f64>,
    d_tilde: Vec<f64>,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    r2_y: f64,
    r2_d: f64,
    theta_null: Option<f64>,
    alpha: Option<f64>,
}

#[derive(Serialize)]
struct SensitivityOutput {
    theta_short: f64,
    se_short: f64,
    bound_lower: f64,
    bound_upper: f64,
    robustness_value: f64,
    robustness_value_alpha: f64,
}

pub fn compute_ovb_sensitivity_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: SensitivityInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let clusters: Vec<&[u32]> = vec![&inp.unit_id, &inp.time_id];
    let cfg = SensitivityConfig {
        r2_y: inp.r2_y,
        r2_d: inp.r2_d,
        theta_null: inp.theta_null.unwrap_or(0.0),
        alpha: inp.alpha.unwrap_or(0.05),
        vce: CgmConfig::default(),
    };
    let s = compute_ovb_sensitivity(&inp.y_tilde, &inp.d_tilde, &clusters, &cfg)
        .map_err(|e| e.to_string())?;
    let out = SensitivityOutput {
        theta_short: s.theta_short,
        se_short: s.se_short,
        bound_lower: s.bound_lower,
        bound_upper: s.bound_upper,
        robustness_value: s.robustness_value,
        robustness_value_alpha: s.robustness_value_alpha,
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 8. Panel Diagnostics (AR(1) + Pesaran CD)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct DiagnosticsInput {
    y: Vec<f64>,
    d: Vec<f64>,
    y_hat: Vec<f64>,
    d_hat: Vec<f64>,
    theta: f64,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
}

#[derive(Serialize)]
struct DiagnosticsOutput {
    r2_y: f64,
    r2_d: f64,
    ar1_treatment: f64,
    ar1_outcome_eps: f64,
    cd_outcome_eps: f64,
    cd_p_value: f64,
    recommendations: Vec<String>,
}

pub fn run_diagnostics_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: DiagnosticsInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let res = run_panel_diagnostics(
        &inp.y,
        &inp.d,
        &inp.y_hat,
        &inp.d_hat,
        inp.theta,
        &inp.unit_id,
        &inp.time_id,
        &DiagnosticsConfig::default(),
    )
    .map_err(|e| e.to_string())?;

    let out = DiagnosticsOutput {
        r2_y: res.fit.r2_y,
        r2_d: res.fit.r2_d,
        ar1_treatment: res.ar1_treatment.ar1_coef,
        ar1_outcome_eps: res.ar1_outcome_eps.ar1_coef,
        cd_outcome_eps: res.cd_outcome_eps.cd_stat,
        cd_p_value: res.cd_outcome_eps.p_value,
        recommendations: res.recommendations,
    };
    serde_json::to_string(&out).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 9. Dynamic Panel DML (Arellano-Bover Helmert FOD)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct AbDmlInput {
    y: Vec<f64>,
    d: Vec<f64>,
    x: Vec<f64>,
    n_features: usize,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    n_lags: Option<usize>,
    seed: Option<u64>,
}

#[derive(Serialize)]
struct AbDmlOutput {
    theta: f64,
    se: f64,
    first_stage_f: f64,
    ar_p_value: f64,
    n_obs: usize,
}

pub fn fit_abdml_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: AbDmlInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.y.len();
    let x_mat = vecs_to_mat(n, inp.n_features, &inp.x)?;
    let panel = PanelView {
        y: &inp.y,
        d: &inp.d,
        x: x_mat.as_ref(),
        z: None,
        unit_id: &inp.unit_id,
        time_id: &inp.time_id,
        fe_groups: vec![],
        clusters: vec![&inp.unit_id, &inp.time_id],
    };
    let seed = inp.seed.unwrap_or(42);
    let cfg = AbDmlConfig {
        n_lags: inp.n_lags.unwrap_or(1),
        seed,
        ..Default::default()
    };
    let ly = build_learner(Some("rust_lasso"), seed.wrapping_add(11))?;
    let ld = build_learner(Some("rust_lasso"), seed.wrapping_add(29))?;
    let lz = build_learner(Some("rust_lasso"), seed.wrapping_add(47))?;
    let res = fit_abdml_sequential(&panel, &ly, &ld, &lz, &cfg).map_err(|e| e.to_string())?;
    serde_json::to_string(&AbDmlOutput {
        theta: res.theta,
        se: res.se,
        first_stage_f: res.first_stage_f,
        ar_p_value: res.ar_p_value,
        n_obs: res.n_obs,
    })
    .map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// 10. Spatial Conley (1999) VCE
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ConleyInput {
    scores: Vec<f64>,
    jacobian: f64,
    lat: Vec<f64>,
    lon: Vec<f64>,
    time_id: Option<Vec<u32>>,
    cutoff_km: Option<f64>,
}

#[derive(Serialize)]
struct ConleyOutput {
    se: f64,
    active_pairs: usize,
    psd_adjusted: bool,
}

pub fn compute_conley_vce_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: ConleyInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.scores.len();
    let mut s_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        s_mat[(i, 0)] = inp.scores[i];
    }
    let mut j_mat = Mat::<f64>::zeros(1, 1);
    j_mat[(0, 0)] = inp.jacobian;
    let cfg = ConleyConfig {
        cutoff_km: inp.cutoff_km.unwrap_or(250.0),
        ..Default::default()
    };
    let res = compute_conley_vce(
        s_mat.as_ref(),
        j_mat.as_ref(),
        &inp.lat,
        &inp.lon,
        inp.time_id.as_deref(),
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    serde_json::to_string(&ConleyOutput {
        se: res.se[0],
        active_pairs: res.active_pairs,
        psd_adjusted: res.psd_adjusted,
    })
    .map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------
// wasm-bindgen Public JavaScript Exports
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct PpmlInput {
    y: Vec<f64>,
    d: Vec<f64>,
    x: Vec<f64>,
    n_features: usize,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    k_unit: Option<usize>,
    seed: Option<u64>,
}

#[derive(Serialize)]
struct PpmlOutput {
    theta: f64,
    se: f64,
    n_obs: usize,
    n_zeros: usize,
    converged: bool,
}

pub fn fit_ppml_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: PpmlInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.y.len();
    let x_mat = vecs_to_mat(n, inp.n_features, &inp.x)?;
    let panel = PanelView {
        y: &inp.y,
        d: &inp.d,
        x: x_mat.as_ref(),
        z: None,
        unit_id: &inp.unit_id,
        time_id: &inp.time_id,
        fe_groups: vec![&inp.unit_id, &inp.time_id],
        clusters: vec![&inp.unit_id, &inp.time_id],
    };
    let seed = inp.seed.unwrap_or(42);
    let cfg = PpmlConfig {
        resampling: ResamplingStrategy::UnitKFold {
            k_unit: inp.k_unit.unwrap_or(5).max(2),
        },
        seed,
        ..Default::default()
    };
    let ly = build_learner(Some("rust_lasso"), seed.wrapping_add(11))?;
    let ld = build_learner(Some("rust_lasso"), seed.wrapping_add(29))?;
    let res = fit_ppml_sequential(&panel, &ly, &ld, &cfg).map_err(|e| e.to_string())?;
    serde_json::to_string(&PpmlOutput {
        theta: res.theta,
        se: res.se,
        n_obs: res.n_obs,
        n_zeros: res.n_zeros,
        converged: res.converged,
    })
    .map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct IpcwInput {
    y: Vec<f64>,
    d: Vec<f64>,
    x: Vec<f64>,
    n_features: usize,
    observed: Vec<u8>,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    k_unit: Option<usize>,
    seed: Option<u64>,
}

#[derive(Serialize)]
struct IpcwOutput {
    theta: f64,
    se: f64,
    n_total: usize,
    n_observed: usize,
    attrition_rate: f64,
}

pub fn fit_ipcw_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: IpcwInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.y.len();
    let x_mat = vecs_to_mat(n, inp.n_features, &inp.x)?;
    let panel = PanelView {
        y: &inp.y,
        d: &inp.d,
        x: x_mat.as_ref(),
        z: None,
        unit_id: &inp.unit_id,
        time_id: &inp.time_id,
        fe_groups: vec![&inp.unit_id, &inp.time_id],
        clusters: vec![&inp.unit_id, &inp.time_id],
    };
    let seed = inp.seed.unwrap_or(42);
    let cfg = IpcwConfig {
        resampling: ResamplingStrategy::UnitKFold {
            k_unit: inp.k_unit.unwrap_or(5).max(2),
        },
        seed,
        ..Default::default()
    };
    let ly = build_learner(Some("rust_lasso"), seed.wrapping_add(11))?;
    let ld = build_learner(Some("rust_lasso"), seed.wrapping_add(29))?;
    let ls = build_learner(Some("rust_gbdt"), seed.wrapping_add(43))?;
    let res = fit_ipcw_sequential(&panel, &inp.observed, &ly, &ld, &ls, &cfg)
        .map_err(|e| e.to_string())?;
    serde_json::to_string(&IpcwOutput {
        theta: res.theta,
        se: res.se,
        n_total: res.n_total,
        n_observed: res.n_observed,
        attrition_rate: res.attrition_rate,
    })
    .map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct PolicyTreeInput {
    gamma: Vec<f64>,
    moderators: Vec<f64>,
    n_moderators: usize,
    moderator_names: Option<Vec<String>>,
    cluster_id: Vec<u32>,
    depth: Option<usize>,
    unit_cost: Option<f64>,
    min_leaf_share: Option<f64>,
}

#[derive(Serialize)]
struct PolicyTreeOutput {
    depth: usize,
    policy_value: f64,
    policy_se: f64,
    gain_over_always_treat: f64,
    treated_share: f64,
    rules: Vec<String>,
}

pub fn fit_policy_tree_json_impl(payload_json: &str) -> Result<String, String> {
    let inp: PolicyTreeInput = serde_json::from_str(payload_json).map_err(|e| e.to_string())?;
    let n = inp.gamma.len();
    let mod_mat = vecs_to_mat(n, inp.n_moderators, &inp.moderators)?;
    let names = inp
        .moderator_names
        .unwrap_or_else(|| (0..inp.n_moderators).map(|j| format!("w{j}")).collect());
    let cfg = PolicyTreeConfig {
        depth: inp.depth.unwrap_or(2),
        unit_cost: inp.unit_cost.unwrap_or(0.0),
        min_leaf_share: inp.min_leaf_share.unwrap_or(0.10),
        ..Default::default()
    };
    let res = fit_policy_tree(
        &inp.gamma,
        mod_mat.as_ref(),
        &names,
        &[&inp.cluster_id],
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    serde_json::to_string(&PolicyTreeOutput {
        depth: res.depth,
        policy_value: res.policy_value,
        policy_se: res.policy_se,
        gain_over_always_treat: res.gain_over_always_treat,
        treated_share: res.treated_share,
        rules: res.rules,
    })
    .map_err(|e| e.to_string())
}

#[wasm_bindgen]
pub fn fit_plpr_json(payload_json: &str) -> Result<String, JsValue> {
    fit_plpr_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn fit_plpiv_json(payload_json: &str) -> Result<String, JsValue> {
    fit_plpiv_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn fit_irm_json(payload_json: &str) -> Result<String, JsValue> {
    fit_irm_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn fit_lpdml_json(payload_json: &str) -> Result<String, JsValue> {
    fit_lpdml_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn fit_staggered_did_json(payload_json: &str) -> Result<String, JsValue> {
    fit_staggered_did_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn estimate_bai_ife_json(payload_json: &str) -> Result<String, JsValue> {
    estimate_bai_ife_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn compute_ovb_sensitivity_json(payload_json: &str) -> Result<String, JsValue> {
    compute_ovb_sensitivity_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn run_diagnostics_json(payload_json: &str) -> Result<String, JsValue> {
    run_diagnostics_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn fit_abdml_json(payload_json: &str) -> Result<String, JsValue> {
    fit_abdml_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn compute_conley_vce_json(payload_json: &str) -> Result<String, JsValue> {
    compute_conley_vce_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn fit_ppml_json(payload_json: &str) -> Result<String, JsValue> {
    fit_ppml_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn fit_ipcw_json(payload_json: &str) -> Result<String, JsValue> {
    fit_ipcw_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn fit_policy_tree_json(payload_json: &str) -> Result<String, JsValue> {
    fit_policy_tree_json_impl(payload_json).map_err(|e| JsValue::from_str(&e))
}

// ---------------------------------------------------------------------------
// Native Unit Tests (exercise every JSON endpoint cleanly on host x64)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn wasm_json_entrypoints_roundtrip_all_eight_endpoints() {
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let (n_u, n_t, p) = (32usize, 8usize, 2usize);
        let n = n_u * n_t;

        let mut unit_id = Vec::with_capacity(n);
        let mut time_id = Vec::with_capacity(n);
        let mut cohort_id = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n * p);
        let mut z = Vec::with_capacity(n);
        let mut d = Vec::with_capacity(n);
        let mut d_bin = Vec::with_capacity(n);
        let mut d_did = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut y_did = Vec::with_capacity(n);

        for u in 0..n_u {
            let alpha = rng.gen_range(-1.0..1.0);
            let coh = if u < 12 {
                0u32
            } else if u < 22 {
                4u32
            } else {
                6u32
            };
            for t in 0..n_t {
                unit_id.push(u as u32);
                time_id.push(t as u32);
                cohort_id.push(coh);

                let x0 = rng.gen_range(-1.5..1.5);
                let x1 = rng.gen_range(-1.5..1.5);
                x.push(x0);
                x.push(x1);

                let zi = rng.gen_range(-1.2..1.2);
                let endog = rng.gen_range(-0.6..0.6);
                let di = 1.2 * zi + 0.5 * x0 + alpha + endog + rng.gen_range(-0.4..0.4);
                let yi =
                    2.0 * di + 0.8 * x0 - 0.4 * x1 + alpha + 0.8 * endog + rng.gen_range(-0.3..0.3);
                z.push(zi);
                d.push(di);
                y.push(yi);

                let bin_d = if x0 + rng.gen_range(-0.8..0.8) > 0.0 {
                    1.0
                } else {
                    0.0
                };
                d_bin.push(bin_d);

                let treated = if coh > 0 && (t as u32) >= coh {
                    1.0
                } else {
                    0.0
                };
                d_did.push(treated);
                y_did.push(alpha + 0.2 * (t as f64) + 1.5 * treated + rng.gen_range(-0.2..0.2));
            }
        }

        // 1. PLPR
        let plpr_in = serde_json::json!({
            "y": y, "d": d, "x": x, "n_features": p,
            "unit_id": unit_id, "time_id": time_id,
            "fe_strategy": "within", "resampling": "unit_kfold"
        })
        .to_string();
        let plpr_out: serde_json::Value =
            serde_json::from_str(&fit_plpr_json_impl(&plpr_in).unwrap()).unwrap();
        assert!(plpr_out["theta"].as_f64().unwrap() > 1.8);

        // 2. PLPIV
        let plpiv_in = serde_json::json!({
            "y": y, "d": d, "x": x, "n_features": p,
            "z": z, "n_instruments": 1,
            "unit_id": unit_id, "time_id": time_id
        })
        .to_string();
        let plpiv_out: serde_json::Value =
            serde_json::from_str(&fit_plpiv_json_impl(&plpiv_in).unwrap()).unwrap();
        assert!((plpiv_out["theta"].as_f64().unwrap() - 2.0).abs() < 0.25);

        // 3. IRM
        let irm_in = serde_json::json!({
            "y": y, "d": d_bin, "x": x, "n_features": p,
            "unit_id": unit_id, "time_id": time_id
        })
        .to_string();
        let irm_out: serde_json::Value =
            serde_json::from_str(&fit_irm_json_impl(&irm_in).unwrap()).unwrap();
        assert!(irm_out["se"].as_f64().unwrap() > 0.0);

        // 4. LPDML
        let lpdml_in = serde_json::json!({
            "y": y, "d": d, "x": x, "n_features": p,
            "unit_id": unit_id, "time_id": time_id, "max_horizon": 2
        })
        .to_string();
        let lpdml_out: serde_json::Value =
            serde_json::from_str(&fit_lpdml_json_impl(&lpdml_in).unwrap()).unwrap();
        assert_eq!(lpdml_out["horizons"].as_array().unwrap().len(), 3);

        // 5. StaggeredDiD
        let did_in = serde_json::json!({
            "y": y_did, "d": d_did, "x": x, "n_features": p,
            "unit_id": unit_id, "time_id": time_id, "cohort_id": cohort_id
        })
        .to_string();
        let did_out: serde_json::Value =
            serde_json::from_str(&fit_staggered_did_json_impl(&did_in).unwrap()).unwrap();
        assert!((did_out["overall_att"].as_f64().unwrap() - 1.5).abs() < 0.35);

        // 6. Bai IFE
        let ife_in = serde_json::json!({
            "y": y, "d": d, "unit_id": unit_id, "time_id": time_id, "max_rank": 3
        })
        .to_string();
        let ife_out: serde_json::Value =
            serde_json::from_str(&estimate_bai_ife_json_impl(&ife_in).unwrap()).unwrap();
        assert!(ife_out["se"].as_f64().unwrap() > 0.0);

        // 7. Sensitivity
        let sens_in = serde_json::json!({
            "y_tilde": plpr_out["y_tilde"],
            "d_tilde": plpr_out["d_tilde"],
            "unit_id": unit_id,
            "time_id": time_id,
            "r2_y": 0.05,
            "r2_d": 0.05
        })
        .to_string();
        let sens_out: serde_json::Value =
            serde_json::from_str(&compute_ovb_sensitivity_json_impl(&sens_in).unwrap()).unwrap();
        assert!(sens_out["robustness_value"].as_f64().unwrap() > 0.3);

        // 8. Diagnostics
        let y_hat: Vec<f64> = y
            .iter()
            .zip(plpr_out["y_tilde"].as_array().unwrap())
            .map(|(yi, yt)| yi - yt.as_f64().unwrap())
            .collect();
        let d_hat: Vec<f64> = d
            .iter()
            .zip(plpr_out["d_tilde"].as_array().unwrap())
            .map(|(di, dt)| di - dt.as_f64().unwrap())
            .collect();
        let diag_in = serde_json::json!({
            "y": y, "d": d, "y_hat": y_hat, "d_hat": d_hat,
            "theta": plpr_out["theta"], "unit_id": unit_id, "time_id": time_id
        })
        .to_string();
        let diag_out: serde_json::Value =
            serde_json::from_str(&run_diagnostics_json_impl(&diag_in).unwrap()).unwrap();
        assert!(diag_out["r2_y"].as_f64().unwrap().is_finite());

        // 9. AB_DML FOD
        let ab_in = serde_json::json!({
            "y": y, "d": d, "x": x, "n_features": p,
            "unit_id": unit_id, "time_id": time_id, "n_lags": 1
        })
        .to_string();
        let ab_out: serde_json::Value =
            serde_json::from_str(&fit_abdml_json_impl(&ab_in).unwrap()).unwrap();
        assert!(ab_out["se"].as_f64().unwrap() > 0.0);

        // 10. Conley Spatial VCE
        let lat: Vec<f64> = (0..n).map(|i| 40.0 + ((i / 8) as f64) * 0.25).collect();
        let lon: Vec<f64> = (0..n).map(|i| -95.0 + ((i % 8) as f64) * 0.25).collect();
        let conley_in = serde_json::json!({
            "scores": d_hat, "jacobian": -1.0,
            "lat": lat, "lon": lon, "time_id": time_id, "cutoff_km": 200.0
        })
        .to_string();
        let conley_out: serde_json::Value =
            serde_json::from_str(&compute_conley_vce_json_impl(&conley_in).unwrap()).unwrap();
        assert!(conley_out["se"].as_f64().unwrap() > 0.0);

        // 11. PPML_DML
        let y_pos: Vec<f64> = y
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if i % 4 == 0 {
                    0.0
                } else {
                    (v.abs() + 1.0).round()
                }
            })
            .collect();
        let ppml_in = serde_json::json!({
            "y": y_pos, "d": d, "x": x, "n_features": p,
            "unit_id": unit_id, "time_id": time_id, "k_unit": 4
        })
        .to_string();
        let ppml_out: serde_json::Value =
            serde_json::from_str(&fit_ppml_json_impl(&ppml_in).unwrap()).unwrap();
        assert!(
            ppml_out["se"].as_f64().unwrap() > 0.0 && ppml_out["n_zeros"].as_u64().unwrap() > 0
        );

        // 12. IPCW_Panel
        let obs_u8: Vec<u8> = (0..n).map(|i| u8::from(i % 5 != 0)).collect();
        let ipcw_in = serde_json::json!({
            "y": y, "d": d, "x": x, "n_features": p, "observed": obs_u8,
            "unit_id": unit_id, "time_id": time_id, "k_unit": 4
        })
        .to_string();
        let ipcw_out: serde_json::Value =
            serde_json::from_str(&fit_ipcw_json_impl(&ipcw_in).unwrap()).unwrap();
        assert!(
            ipcw_out["se"].as_f64().unwrap() > 0.0
                && ipcw_out["attrition_rate"].as_f64().unwrap() > 0.1
        );

        // 13. PolicyTree
        let pt_in = serde_json::json!({
            "gamma": y_did, "moderators": x, "n_moderators": p,
            "cluster_id": unit_id, "depth": 2, "unit_cost": 0.2
        })
        .to_string();
        let pt_out: serde_json::Value =
            serde_json::from_str(&fit_policy_tree_json_impl(&pt_in).unwrap()).unwrap();
        assert!(
            pt_out["policy_se"].as_f64().unwrap() > 0.0
                && !pt_out["rules"].as_array().unwrap().is_empty()
        );
    }
}

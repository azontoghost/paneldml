// crates/paneldml-r/src/lib.rs
mod cate;

use extendr_api::prelude::*;
use extendr_api::Result;
use faer::mat::from_raw_parts;
use faer::{Mat, MatRef};
use paneldml_core::data::PanelView;
use paneldml_core::diagnostics::{run_panel_diagnostics, DiagnosticsConfig};
use paneldml_core::estimators::ab_dml::{fit_abdml_parallel, fit_abdml_sequential, AbDmlConfig};
use paneldml_core::estimators::ipcw::{fit_ipcw_parallel, fit_ipcw_sequential, IpcwConfig};
use paneldml_core::estimators::irm::{
    fit_irm_parallel, fit_irm_sequential, IrmConfig, IrmEstimand, IrmFeStrategy,
};
use paneldml_core::estimators::lpdml::{
    fit_lpdml_parallel, fit_lpdml_sequential, LpDmlConfig, LpOutcomeSpec,
};
use paneldml_core::estimators::plpiv::{fit_plpiv_parallel, fit_plpiv_sequential, PlpivConfig};
use paneldml_core::estimators::plpr::{
    fit_plpr_parallel, fit_plpr_sequential, FeStrategy, PlprConfig,
};
use paneldml_core::estimators::policy_tree::{fit_policy_tree, PolicyTreeConfig};
use paneldml_core::estimators::ppml::{fit_ppml_parallel, fit_ppml_sequential, PpmlConfig};
use paneldml_core::estimators::staggered_did::{
    fit_staggered_did_parallel, fit_staggered_did_sequential, ControlGroup, StaggeredDidConfig,
};
use paneldml_core::fe::ife::{estimate_bai_ife_slope, IfeConfig, RankSelection};
use paneldml_core::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner, LambdaRule};
use paneldml_core::learners::gbdt::{GbdtConfig, GbdtLearner};
use paneldml_core::learners::super_learner::solve_simplex_weights;
use paneldml_core::learners::{CoreError, NuisanceLearner};
use paneldml_core::resampling::ResamplingStrategy;
use paneldml_core::sensitivity::{
    benchmark_from_restricted_residuals, compute_ovb_sensitivity, sensitivity_contour_grid,
    SensitivityConfig, SensitivityResult,
};
use paneldml_core::vce::bootstrap::{wild_cluster_bootstrap, WildBootstrapConfig, WildWeight};
use paneldml_core::vce::cluster::CgmConfig;
use paneldml_core::vce::hac::{
    compute_driscoll_kraay_vce, compute_panel_newey_west_vce, BandwidthSelection, HacConfig,
    KernelType,
};
use paneldml_core::vce::spatial::{compute_conley_vce, compute_dyadic_vce, ConleyConfig};

// ---------------------------------------------------------------------------
// Tier 2 R Callback Bridge & Hybrid Learner Dispatch (Main-Thread Safe)
// ---------------------------------------------------------------------------

struct RLearnerBridge {
    fit_predict_fn: Function,
}

impl NuisanceLearner for RLearnerBridge {
    fn is_thread_safe(&self) -> bool {
        false
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> std::result::Result<(), CoreError> {
        let x_tr_r = matref_to_rmatrix(x_train);
        let y_tr_r = Doubles::from_values(y_train.iter().copied());
        let x_te_r = matref_to_rmatrix(x_test);

        let pred_robj = self
            .fit_predict_fn
            .call(pairlist!(x_tr = x_tr_r, y_tr = y_tr_r, x_te = x_te_r))
            .map_err(|e| CoreError::HostCallback(e.to_string()))?;

        let preds = pred_robj.as_real_slice().ok_or_else(|| {
            CoreError::HostCallback(
                "R learner callback did not return a numeric double vector.".into(),
            )
        })?;
        if preds.len() != out_pred.len() {
            return Err(CoreError::HostCallback(format!(
                "R learner returned {} predictions, expected {}.",
                preds.len(),
                out_pred.len()
            )));
        }
        out_pred.copy_from_slice(preds);
        Ok(())
    }
}

/// Native Rust nuisance learner wrapper supporting both ElasticNet and GBDT in parallel.
enum NativeRLearner {
    ElasticNet(ElasticNetLearner),
    Gbdt(GbdtLearner),
}

impl NuisanceLearner for NativeRLearner {
    fn is_thread_safe(&self) -> bool {
        true
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> std::result::Result<(), CoreError> {
        match self {
            NativeRLearner::ElasticNet(l) => l.fit_predict(x_train, y_train, x_test, out_pred),
            NativeRLearner::Gbdt(g) => g.fit_predict(x_train, y_train, x_test, out_pred),
        }
    }
}

/// Allows mixing a native Rust learner for one nuisance equation with an mlr3 R callback
/// for the other without spawning R calls on Rayon worker threads.
enum HybridRLearner {
    Rust(NativeRLearner),
    Host(RLearnerBridge),
}

impl NuisanceLearner for HybridRLearner {
    fn is_thread_safe(&self) -> bool {
        matches!(self, HybridRLearner::Rust(_))
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> std::result::Result<(), CoreError> {
        match self {
            HybridRLearner::Rust(l) => l.fit_predict(x_train, y_train, x_test, out_pred),
            HybridRLearner::Host(b) => b.fit_predict(x_train, y_train, x_test, out_pred),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. PLPR & SuperLearner Weight Solver (supporting r/R/plpr.R)
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn fit_plpr_r(
    y: &[f64],
    d: &[f64],
    x_mat: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    fe_list: List,
    cluster_list: List,
    r_callback_y: Nullable<Function>,
    r_callback_d: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_view = rmatrix_as_matref(&x_mat);
    let unit_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let time_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let fe_slices = extract_u32_id_list(&fe_list)?;
    let cluster_slices = extract_u32_id_list(&cluster_list)?;

    let panel = PanelView {
        y,
        d,
        x: x_view,
        z: None,
        unit_id: unit_u32,
        time_id: time_u32,
        fe_groups: fe_slices,
        clusters: cluster_slices.clone(),
    };

    let fe_strategy_raw = get_list_str(&config_list, "fe_strategy")?;
    let resampling_raw = get_list_str(&config_list, "resampling")?;
    let k_unit = get_list_i32(&config_list, "k_unit")? as usize;
    let k_time = get_list_i32(&config_list, "k_time")? as usize;
    let embargo = get_list_i32(&config_list, "embargo")?.max(0) as usize;
    let vce_type = get_list_str(&config_list, "vce")?;
    let n_reps = get_list_i32(&config_list, "n_reps")?.max(1) as usize;
    let seed = get_list_i32(&config_list, "seed")?.max(0) as u64;
    let ml_y_spec = get_list_str(&config_list, "ml_y_spec")?;
    let ml_d_spec = get_list_str(&config_list, "ml_d_spec")?;

    let plpr_cfg = PlprConfig {
        fe_strategy: parse_fe_strategy_r(&fe_strategy_raw)?,
        resampling: parse_resampling_r(&resampling_raw, k_unit, k_time, embargo)?,
        n_reps,
        seed,
        ..Default::default()
    };

    let res = match (r_callback_y, r_callback_d) {
        (Nullable::Null, Nullable::Null) => {
            let ml_y = build_rust_learner_r(&ml_y_spec, seed.wrapping_add(11))?;
            let ml_d = build_rust_learner_r(&ml_d_spec, seed.wrapping_add(29))?;
            fit_plpr_parallel(&panel, &ml_y, &ml_d, &plpr_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
        (cb_y, cb_d) => {
            let ml_y = resolve_hybrid_learner(cb_y, &ml_y_spec, seed.wrapping_add(11))?;
            let ml_d = resolve_hybrid_learner(cb_d, &ml_d_spec, seed.wrapping_add(29))?;
            fit_plpr_sequential(&panel, &ml_y, &ml_d, &plpr_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
    };

    let best_idx = closest_rep_index(
        &res.reps.iter().map(|r| r.theta).collect::<Vec<_>>(),
        res.theta,
    );
    let rep = &res.reps[best_idx];

    let (theta_final, mut se_final, mut min_clusters, scores_final, jac_final) =
        if fe_strategy_raw == "ife" {
            let ife_cfg = IfeConfig {
                rank: RankSelection::BaiNgIcp2 { max_rank: 6 },
                absorb_additive_twfe: true,
                ..Default::default()
            };
            let ife_res = estimate_bai_ife_slope(
                &rep.y_tilde,
                &rep.d_tilde,
                unit_u32,
                time_u32,
                &cluster_slices,
                &ife_cfg,
                &CgmConfig::default(),
                100,
                1e-8,
            )
            .map_err(|e| Error::Other(e.to_string()))?;

            (
                ife_res.theta,
                ife_res.se,
                ife_res.vce_meta.min_clusters,
                ife_res.scores,
                ife_res.jacobian,
            )
        } else {
            (
                res.theta,
                res.se,
                res.min_clusters,
                rep.scores.clone(),
                rep.jacobian,
            )
        };

    if vce_type != "cluster" {
        let (hac_se, hac_groups) =
            recompute_scalar_hac_se_r(&scores_final, jac_final, unit_u32, time_u32, &vce_type)?;
        se_final = hac_se;
        min_clusters = hac_groups;
    }

    let t_stat = if se_final > 0.0 {
        theta_final / se_final
    } else {
        f64::NAN
    };
    let y_hat: Vec<f64> = y
        .iter()
        .zip(&rep.y_tilde)
        .map(|(&yi, &yt)| yi - yt)
        .collect();
    let d_hat: Vec<f64> = d
        .iter()
        .zip(&rep.d_tilde)
        .map(|(&di, &dt)| di - dt)
        .collect();

    Ok(list!(
        theta = theta_final,
        se = se_final,
        t_stat = t_stat,
        min_clusters = min_clusters as i32,
        r2_y = res.r2_y,
        r2_d = res.r2_d,
        rmse_y = res.rmse_y,
        rmse_d = res.rmse_d,
        y_tilde = rep.y_tilde.clone(),
        d_tilde = rep.d_tilde.clone(),
        y_hat = y_hat,
        d_hat = d_hat,
        scores = scores_final,
        jacobian = jac_final
    ))
}

#[extendr]
pub fn solve_superlearner_weights_r(
    meta_z: RMatrix<f64>,
    y: &[f64],
    simplex: bool,
) -> Result<Vec<f64>> {
    let z_view = rmatrix_as_matref(&meta_z);
    solve_simplex_weights(z_view, y, simplex).map_err(|e| Error::Other(e.to_string()))
}

// ---------------------------------------------------------------------------
// 2. Dynamic Local Projection DML (backing r/R/lpdml.R)
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn fit_lpdml_r(
    y: &[f64],
    d: &[f64],
    x_mat: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    fe_list: List,
    cluster_list: List,
    r_callback_y: Nullable<Function>,
    r_callback_d: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_view = rmatrix_as_matref(&x_mat);
    let unit_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let time_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let fe_slices = extract_u32_id_list(&fe_list)?;
    let cluster_slices = extract_u32_id_list(&cluster_list)?;

    let panel = PanelView {
        y,
        d,
        x: x_view,
        z: None,
        unit_id: unit_u32,
        time_id: time_u32,
        fe_groups: fe_slices,
        clusters: cluster_slices.clone(),
    };

    let fe_strategy_raw = get_list_str(&config_list, "fe_strategy")?;
    let max_horizon = get_list_i32(&config_list, "max_horizon")?.max(0) as usize;
    let outcome_spec_raw = get_list_str(&config_list, "outcome_spec")?;
    let auto_horizon_embargo = get_list_bool(&config_list, "auto_horizon_embargo")?;
    let resampling_raw = get_list_str(&config_list, "resampling")?;
    let k_unit = get_list_i32(&config_list, "k_unit")? as usize;
    let k_time = get_list_i32(&config_list, "k_time")? as usize;
    let embargo = get_list_i32(&config_list, "embargo")?.max(0) as usize;
    let n_reps = get_list_i32(&config_list, "n_reps")?.max(1) as usize;
    let n_boot = get_list_i32(&config_list, "n_boot")?.max(10) as usize;
    let weights_raw = get_list_str(&config_list, "weights")?;
    let alpha = get_list_f64(&config_list, "alpha")?;
    let seed = get_list_i32(&config_list, "seed")?.max(0) as u64;
    let ml_y_spec = get_list_str(&config_list, "ml_y_spec")?;
    let ml_d_spec = get_list_str(&config_list, "ml_d_spec")?;

    let outcome_spec = match outcome_spec_raw.as_str() {
        "long_difference" => LpOutcomeSpec::LongDifference,
        "level" => LpOutcomeSpec::Level,
        other => {
            return Err(Error::Other(format!(
                "Unknown outcome_spec '{other}'; expected 'long_difference' or 'level'."
            )));
        }
    };

    let plpr_cfg = PlprConfig {
        fe_strategy: parse_fe_strategy_r(&fe_strategy_raw)?,
        resampling: parse_resampling_r(&resampling_raw, k_unit, k_time, embargo)?,
        n_reps,
        seed,
        ..Default::default()
    };

    let lp_cfg = LpDmlConfig {
        max_horizon,
        outcome_spec,
        plpr: plpr_cfg,
        auto_horizon_embargo,
        bootstrap: WildBootstrapConfig {
            n_boot,
            weight: parse_wild_weight_r(&weights_raw)?,
            alpha,
            finite_sample_scale: true,
            seed: seed.wrapping_add(101),
        },
    };

    let res = match (r_callback_y, r_callback_d) {
        (Nullable::Null, Nullable::Null) => {
            let ml_y = build_rust_learner_r(&ml_y_spec, seed.wrapping_add(11))?;
            let ml_d = build_rust_learner_r(&ml_d_spec, seed.wrapping_add(29))?;
            fit_lpdml_parallel(&panel, &ml_y, &ml_d, &lp_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
        (cb_y, cb_d) => {
            let ml_y = resolve_hybrid_learner(cb_y, &ml_y_spec, seed.wrapping_add(11))?;
            let ml_d = resolve_hybrid_learner(cb_d, &ml_d_spec, seed.wrapping_add(29))?;
            fit_lpdml_sequential(&panel, &ml_y, &ml_d, &lp_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
    };

    let n_h = res.horizons.len();
    let mut theta_vec = Vec::with_capacity(n_h);
    let mut se_vec = Vec::with_capacity(n_h);
    let mut n_obs_vec = Vec::with_capacity(n_h);
    let mut pt_lower = Vec::with_capacity(n_h);
    let mut pt_upper = Vec::with_capacity(n_h);
    let mut sim_lower = Vec::with_capacity(n_h);
    let mut sim_upper = Vec::with_capacity(n_h);
    let mut r2_y_vec = Vec::with_capacity(n_h);
    let mut r2_d_vec = Vec::with_capacity(n_h);
    let mut min_clusters = usize::MAX;

    let mut horizon_states: Vec<List> = Vec::with_capacity(n_h);

    for (h, hz) in res.horizons.iter().enumerate() {
        theta_vec.push(hz.theta);
        se_vec.push(hz.se);
        n_obs_vec.push(hz.n_obs as i32);
        pt_lower.push(hz.pt_lower);
        pt_upper.push(hz.pt_upper);
        sim_lower.push(hz.sim_lower);
        sim_upper.push(hz.sim_upper);
        r2_y_vec.push(hz.r2_y);
        r2_d_vec.push(hz.r2_d);

        let plpr_h = &res.plpr_results[h];
        min_clusters = min_clusters.min(plpr_h.min_clusters);

        let best_idx = closest_rep_index(
            &plpr_h.reps.iter().map(|r| r.theta).collect::<Vec<_>>(),
            plpr_h.theta,
        );
        let rep = &plpr_h.reps[best_idx];

        let active_idx = &res.horizon_active_indices[h];
        let y_eval = &res.horizon_outcomes[h];
        let d_eval: Vec<f64> = active_idx.iter().map(|&idx| d[idx]).collect();
        let y_hat: Vec<f64> = y_eval
            .iter()
            .zip(&rep.y_tilde)
            .map(|(&yv, &yt)| yv - yt)
            .collect();
        let d_hat: Vec<f64> = d_eval
            .iter()
            .zip(&rep.d_tilde)
            .map(|(&dv, &dt)| dv - dt)
            .collect();
        let u_sub: Vec<i32> = active_idx.iter().map(|&idx| unit_id[idx]).collect();
        let t_sub: Vec<i32> = active_idx.iter().map(|&idx| time_id[idx]).collect();
        let cl_sub: Vec<Vec<i32>> = cluster_slices
            .iter()
            .map(|cl| active_idx.iter().map(|&idx| cl[idx] as i32).collect())
            .collect();
        let active_i32: Vec<i32> = active_idx.iter().map(|&idx| idx as i32).collect();

        horizon_states.push(list!(
            active_idx = active_i32,
            y_eval = y_eval.clone(),
            d_eval = d_eval,
            y_hat = y_hat,
            d_hat = d_hat,
            y_tilde = rep.y_tilde.clone(),
            d_tilde = rep.d_tilde.clone(),
            scores = rep.scores.clone(),
            jacobian = rep.jacobian,
            unit_id = u_sub,
            time_id = t_sub,
            clusters = List::from_values(cl_sub)
        ));
    }

    Ok(list!(
        theta = theta_vec,
        se = se_vec,
        n_obs = n_obs_vec,
        pt_lower = pt_lower,
        pt_upper = pt_upper,
        sim_lower = sim_lower,
        sim_upper = sim_upper,
        r2_y = r2_y_vec,
        r2_d = r2_d_vec,
        vcov = mat_to_rmatrix(&res.vcov),
        influence = mat_to_rmatrix(&res.influence),
        crit_simultaneous = res.bootstrap.crit_simultaneous,
        joint_p_value = res.bootstrap.joint_p_value,
        min_clusters = (if min_clusters == usize::MAX {
            0
        } else {
            min_clusters
        }) as i32,
        horizons = List::from_values(horizon_states)
    ))
}

// ---------------------------------------------------------------------------
// 3. Multi-Way Wild Cluster Multiplier Bootstrap (backing wild_bootstrap())
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn wild_bootstrap_r(
    influence: RMatrix<f64>,
    theta: &[f64],
    se: &[f64],
    cluster_list: List,
    n_boot: i32,
    weights: &str,
    alpha: f64,
    finite_sample_scale: bool,
    seed: i32,
) -> Result<List> {
    if n_boot < 10 {
        return Err(Error::Other(format!(
            "n_boot must be at least 10, got {n_boot}."
        )));
    }
    let inf_view = rmatrix_as_matref(&influence);
    let cluster_slices = extract_u32_id_list(&cluster_list)?;

    let cfg = WildBootstrapConfig {
        n_boot: n_boot as usize,
        weight: parse_wild_weight_r(weights)?,
        alpha,
        finite_sample_scale,
        seed: seed.max(0) as u64,
    };

    let res = wild_cluster_bootstrap(inf_view, theta, se, &cluster_slices, &cfg)
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        pt_lower = res.pointwise_band.lower,
        pt_upper = res.pointwise_band.upper,
        sim_lower = res.simultaneous_band.lower,
        sim_upper = res.simultaneous_band.upper,
        crit_pointwise = res.crit_pointwise,
        crit_simultaneous = res.crit_simultaneous,
        joint_p_value = res.joint_p_value
    ))
}

// ---------------------------------------------------------------------------
// 4. Panel OVB Sensitivity: Direct, Benchmarked & 2D Contour Grid
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn ovb_sensitivity_r(
    y_tilde: &[f64],
    d_tilde: &[f64],
    cluster_list: List,
    r2_y: f64,
    r2_d: f64,
    theta_null: f64,
    alpha: f64,
) -> Result<List> {
    let cluster_slices = extract_u32_id_list(&cluster_list)?;
    let cfg = SensitivityConfig {
        r2_y,
        r2_d,
        theta_null,
        alpha,
        vce: CgmConfig::default(),
    };

    let res = compute_ovb_sensitivity(y_tilde, d_tilde, &cluster_slices, &cfg)
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(sensitivity_result_to_rlist(&res))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn ovb_sensitivity_benchmark_r(
    y_tilde_full: &[f64],
    d_tilde_full: &[f64],
    y_tilde_rest: &[f64],
    d_tilde_rest: &[f64],
    cluster_list: List,
    mult_y: f64,
    mult_d: f64,
    theta_null: f64,
    alpha: f64,
) -> Result<List> {
    let cluster_slices = extract_u32_id_list(&cluster_list)?;
    let base_cfg = SensitivityConfig {
        theta_null,
        alpha,
        vce: CgmConfig::default(),
        ..Default::default()
    };

    let cal = benchmark_from_restricted_residuals(
        y_tilde_full,
        d_tilde_full,
        y_tilde_rest,
        d_tilde_rest,
        &cluster_slices,
        mult_y,
        mult_d,
        &base_cfg,
    )
    .map_err(|e| Error::Other(e.to_string()))?;

    let s = &cal.sensitivity;
    Ok(list!(
        theta_short = s.theta_short,
        se_short = s.se_short,
        sensitivity_scale = s.sensitivity_scale,
        max_bias = s.max_bias,
        bound_lower = s.bound_lower,
        bound_upper = s.bound_upper,
        se_lower = s.se_lower,
        se_upper = s.se_upper,
        ci_lower = s.ci_lower,
        ci_upper = s.ci_upper,
        robustness_value = s.robustness_value,
        robustness_value_alpha = s.robustness_value_alpha,
        bench_r2_y = cal.bench_r2_y,
        bench_r2_d = cal.bench_r2_d,
        calibrated_r2_y = cal.calibrated_r2_y,
        calibrated_r2_d = cal.calibrated_r2_d
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn ovb_sensitivity_contour_r(
    y_tilde: &[f64],
    d_tilde: &[f64],
    cluster_list: List,
    grid_y: &[f64],
    grid_d: &[f64],
    theta_null: f64,
    alpha: f64,
) -> Result<RMatrix<f64>> {
    let cluster_slices = extract_u32_id_list(&cluster_list)?;
    let base_cfg = SensitivityConfig {
        theta_null,
        alpha,
        vce: CgmConfig::default(),
        ..Default::default()
    };

    let pts =
        sensitivity_contour_grid(y_tilde, d_tilde, &cluster_slices, grid_y, grid_d, &base_cfg)
            .map_err(|e| Error::Other(e.to_string()))?;

    let nrows = pts.len();
    let mat = RMatrix::new_matrix(nrows, 7, |r, c| match c {
        0 => pts[r].r2_y,
        1 => pts[r].r2_d,
        2 => pts[r].max_bias,
        3 => pts[r].bound_lower,
        4 => pts[r].bound_upper,
        5 => pts[r].ci_lower,
        _ => pts[r].ci_upper,
    });
    Ok(mat)
}

// ---------------------------------------------------------------------------
// 5. Panel Diagnostics: Fit, Orthogonality, AR(1) & Parallel Pesaran CD
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn panel_diagnostics_r(
    y: &[f64],
    d: &[f64],
    y_hat: &[f64],
    d_hat: &[f64],
    theta: f64,
    unit_id: &[i32],
    time_id: &[i32],
    max_cd_units: i32,
    min_overlap: i32,
    z_threshold: f64,
    seed: i32,
) -> Result<List> {
    let unit_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let time_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;

    let cfg = DiagnosticsConfig {
        max_cd_units: max_cd_units.max(2) as usize,
        min_overlap_periods: min_overlap.max(2) as usize,
        alert_z_threshold: z_threshold,
        seed: seed.max(0) as u64,
    };

    let res = run_panel_diagnostics(y, d, y_hat, d_hat, theta, unit_u32, time_u32, &cfg)
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        fit = list!(
            r2_y = res.fit.r2_y,
            rmse_y = res.fit.rmse_y,
            r2_d = res.fit.r2_d,
            rmse_d = res.fit.rmse_d,
            remaining_d_variance_share = res.fit.remaining_d_variance_share,
            max_treatment_leverage = res.fit.max_treatment_leverage
        ),
        orthogonality = list!(
            corr_d_tilde_m_hat = res.orthogonality.corr_d_tilde_m_hat,
            t_stat_d_m_hat = res.orthogonality.t_stat_d_m_hat,
            corr_d_tilde_l_hat = res.orthogonality.corr_d_tilde_l_hat,
            t_stat_d_l_hat = res.orthogonality.t_stat_d_l_hat
        ),
        ar1_treatment = list!(
            ar1_coef = res.ar1_treatment.ar1_coef,
            t_stat = res.ar1_treatment.t_stat,
            n_pairs = res.ar1_treatment.n_pairs as i32
        ),
        ar1_outcome_eps = list!(
            ar1_coef = res.ar1_outcome_eps.ar1_coef,
            t_stat = res.ar1_outcome_eps.t_stat,
            n_pairs = res.ar1_outcome_eps.n_pairs as i32
        ),
        cd_treatment = list!(
            mean_pair_corr = res.cd_treatment.mean_pair_corr,
            cd_stat = res.cd_treatment.cd_stat,
            p_value = res.cd_treatment.p_value,
            n_pairs = res.cd_treatment.n_pairs as i32
        ),
        cd_outcome_eps = list!(
            mean_pair_corr = res.cd_outcome_eps.mean_pair_corr,
            cd_stat = res.cd_outcome_eps.cd_stat,
            p_value = res.cd_outcome_eps.p_value,
            n_pairs = res.cd_outcome_eps.n_pairs as i32
        ),
        recommendations = res.recommendations
    ))
}

// ---------------------------------------------------------------------------
// 5b. PLPIV, IRM & Staggered DiD Estimators
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn fit_plpiv_r(
    y: &[f64],
    d: &[f64],
    x: RMatrix<f64>,
    z: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    fe_list: List,
    cluster_list: List,
    ml_y_cb: Nullable<Function>,
    ml_d_cb: Nullable<Function>,
    ml_z_cb: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_ref = rmatrix_as_matref(&x);
    let z_ref = rmatrix_as_matref(&z);
    let u_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let t_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let fe_slices = extract_u32_id_list(&fe_list)?;
    let cl_slices = extract_u32_id_list(&cluster_list)?;

    let panel = PanelView {
        y,
        d,
        x: x_ref,
        z: Some(z_ref),
        unit_id: u_u32,
        time_id: t_u32,
        fe_groups: fe_slices,
        clusters: cl_slices.clone(),
    };

    let fe_raw = get_list_str(&config_list, "fe_strategy")?;
    let resamp_raw = get_list_str(&config_list, "resampling")?;
    let k_unit = get_list_i32(&config_list, "k_unit")?.max(2) as usize;
    let k_time = get_list_i32(&config_list, "k_time")?.max(2) as usize;
    let embargo = get_list_i32(&config_list, "embargo")?.max(0) as usize;
    let n_reps = get_list_i32(&config_list, "n_reps")?.max(1) as usize;
    let null_theta = get_list_f64(&config_list, "null_theta").unwrap_or(0.0);
    let seed = get_list_i32(&config_list, "seed")?.max(0) as u64;
    let ly_spec = get_list_str(&config_list, "learner_y").unwrap_or_else(|_| "rust_lasso".into());
    let ld_spec = get_list_str(&config_list, "learner_d").unwrap_or_else(|_| "rust_lasso".into());
    let lz_spec = get_list_str(&config_list, "learner_z").unwrap_or_else(|_| "rust_lasso".into());

    let l_y = resolve_hybrid_learner(ml_y_cb, &ly_spec, seed.wrapping_add(11))?;
    let l_d = resolve_hybrid_learner(ml_d_cb, &ld_spec, seed.wrapping_add(29))?;
    let l_z = resolve_hybrid_learner(ml_z_cb, &lz_spec, seed.wrapping_add(47))?;

    let cfg = PlpivConfig {
        fe_strategy: parse_fe_strategy_r(&fe_raw)?,
        resampling: parse_resampling_r(&resamp_raw, k_unit, k_time, embargo)?,
        n_reps,
        null_theta,
        seed,
        ..Default::default()
    };

    let res =
        if let (HybridRLearner::Rust(ry), HybridRLearner::Rust(rd), HybridRLearner::Rust(rz)) =
            (&l_y, &l_d, &l_z)
        {
            fit_plpiv_parallel(&panel, z_ref, ry, rd, rz, &cl_slices, &cfg)
        } else {
            fit_plpiv_sequential(&panel, z_ref, &l_y, &l_d, &l_z, &cl_slices, &cfg)
        }
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        theta = res.theta,
        se = res.se,
        t_stat = res.t_stat,
        p_value = res.p_value,
        first_stage_f = res.first_stage_f,
        ar_chi2 = res.anderson_rubin.chi2_stat,
        ar_df = res.anderson_rubin.df as i32,
        ar_p_value = res.anderson_rubin.p_value,
        n_instruments = res.n_instruments as i32,
        n_obs = res.n_obs as i32,
        min_clusters = res.min_clusters as i32,
        y_tilde = res.y_tilde,
        d_tilde = res.d_tilde,
        scores = res.scores,
        jacobian = res.jacobian
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn fit_irm_r(
    y: &[f64],
    d: &[f64],
    x: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    cluster_list: List,
    ml_g0_cb: Nullable<Function>,
    ml_g1_cb: Nullable<Function>,
    ml_m_cb: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_ref = rmatrix_as_matref(&x);
    let u_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let t_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let cl_slices = extract_u32_id_list(&cluster_list)?;

    let panel = PanelView {
        y,
        d,
        x: x_ref,
        z: None,
        unit_id: u_u32,
        time_id: t_u32,
        fe_groups: vec![],
        clusters: cl_slices,
    };

    let fe_raw = get_list_str(&config_list, "fe_strategy").unwrap_or_else(|_| "cre".into());
    let est_raw = get_list_str(&config_list, "estimand").unwrap_or_else(|_| "ate".into());
    let resamp_raw =
        get_list_str(&config_list, "resampling").unwrap_or_else(|_| "unit_kfold".into());
    let k_unit = get_list_i32(&config_list, "k_unit").unwrap_or(5).max(2) as usize;
    let k_time = get_list_i32(&config_list, "k_time").unwrap_or(5).max(2) as usize;
    let embargo = get_list_i32(&config_list, "embargo").unwrap_or(0).max(0) as usize;
    let n_reps = get_list_i32(&config_list, "n_reps").unwrap_or(1).max(1) as usize;
    let trim = get_list_f64(&config_list, "trimming_threshold").unwrap_or(0.01);
    let norm_ipw = get_list_bool(&config_list, "normalize_ipw").unwrap_or(true);
    let seed = get_list_i32(&config_list, "seed").unwrap_or(42).max(0) as u64;

    let lg0_spec = get_list_str(&config_list, "learner_g0").unwrap_or_else(|_| "rust_gbdt".into());
    let lg1_spec = get_list_str(&config_list, "learner_g1").unwrap_or_else(|_| "rust_gbdt".into());
    let lm_spec = get_list_str(&config_list, "learner_m").unwrap_or_else(|_| "rust_lasso".into());

    let l_g0 = resolve_hybrid_learner(ml_g0_cb, &lg0_spec, seed.wrapping_add(11))?;
    let l_g1 = resolve_hybrid_learner(ml_g1_cb, &lg1_spec, seed.wrapping_add(23))?;
    let l_m = resolve_hybrid_learner(ml_m_cb, &lm_spec, seed.wrapping_add(37))?;

    let fe_strategy = match fe_raw.as_str() {
        "none" => IrmFeStrategy::None,
        "cre" | "cre_twoway" => IrmFeStrategy::Cre,
        other => {
            return Err(Error::Other(format!(
                "Unsupported IRM fe_strategy '{other}'."
            )))
        }
    };
    let estimand = match est_raw.as_str() {
        "ate" => IrmEstimand::Ate,
        "att" => IrmEstimand::Att,
        other => return Err(Error::Other(format!("Unsupported IRM estimand '{other}'."))),
    };

    let cfg = IrmConfig {
        fe_strategy,
        estimand,
        resampling: parse_resampling_r(&resamp_raw, k_unit, k_time, embargo)?,
        n_reps,
        trimming_threshold: trim,
        normalize_ipw: norm_ipw,
        seed,
        ..Default::default()
    };

    let res =
        if let (HybridRLearner::Rust(rg0), HybridRLearner::Rust(rg1), HybridRLearner::Rust(rm)) =
            (&l_g0, &l_g1, &l_m)
        {
            fit_irm_parallel(&panel, rg0, rg1, rm, &cfg)
        } else {
            fit_irm_sequential(&panel, &l_g0, &l_g1, &l_m, &cfg)
        }
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        theta = res.theta,
        se = res.se,
        t_stat = res.t_stat,
        p_value = res.p_value,
        n_obs = res.n_obs as i32,
        min_clusters = res.min_clusters as i32,
        pseudo_outcomes = res.pseudo_outcomes,
        scores = res.scores,
        jacobian = res.jacobian,
        brier_score = res.propensity_audit.brier_score
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn fit_staggered_did_r(
    y: &[f64],
    d: &[f64],
    x: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    cohort_id: &[i32],
    ml_m_cb: Nullable<Function>,
    ml_p_cb: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_ref = rmatrix_as_matref(&x);
    let u_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let t_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let g_u32 = checked_i32_to_u32_slice(cohort_id, "cohort_id")?;

    let panel = PanelView {
        y,
        d,
        x: x_ref,
        z: None,
        unit_id: u_u32,
        time_id: t_u32,
        fe_groups: vec![],
        clusters: vec![u_u32],
    };

    let ctrl_raw =
        get_list_str(&config_list, "control_group").unwrap_or_else(|_| "not_yet_treated".into());
    let min_e = get_list_i32(&config_list, "min_event_time").unwrap_or(-4) as isize;
    let max_e = get_list_i32(&config_list, "max_event_time").unwrap_or(6) as isize;
    let k_folds = get_list_i32(&config_list, "k_unit_folds")
        .unwrap_or(4)
        .max(2) as usize;
    let n_boot = get_list_i32(&config_list, "n_boot").unwrap_or(1000).max(10) as usize;
    let weights_raw = get_list_str(&config_list, "weights").unwrap_or_else(|_| "mammen".into());
    let alpha = get_list_f64(&config_list, "alpha").unwrap_or(0.05);
    let seed = get_list_i32(&config_list, "seed").unwrap_or(42).max(0) as u64;

    let lm_spec = get_list_str(&config_list, "learner_m").unwrap_or_else(|_| "rust_lasso".into());
    let lp_spec = get_list_str(&config_list, "learner_p").unwrap_or_else(|_| "rust_lasso".into());
    let l_m = resolve_hybrid_learner(ml_m_cb, &lm_spec, seed.wrapping_add(11))?;
    let l_p = resolve_hybrid_learner(ml_p_cb, &lp_spec, seed.wrapping_add(29))?;

    let control_group = match ctrl_raw.as_str() {
        "never_treated" => ControlGroup::NeverTreated,
        "not_yet_treated" => ControlGroup::NotYetTreated,
        other => return Err(Error::Other(format!("Unknown control_group '{other}'."))),
    };

    let cfg = StaggeredDidConfig {
        control_group,
        min_event_time: min_e,
        max_event_time: max_e,
        k_unit_folds: k_folds,
        bootstrap: WildBootstrapConfig {
            n_boot,
            weight: parse_wild_weight_r(&weights_raw)?,
            alpha,
            finite_sample_scale: true,
            seed: seed.wrapping_add(101),
        },
        seed,
        ..Default::default()
    };

    let res = if let (HybridRLearner::Rust(rm), HybridRLearner::Rust(rp)) = (&l_m, &l_p) {
        fit_staggered_did_parallel(&panel, g_u32, rm, rp, &cfg)
    } else {
        fit_staggered_did_sequential(&panel, g_u32, &l_m, &l_p, &cfg)
    }
    .map_err(|e| Error::Other(e.to_string()))?;

    let event_times: Vec<i32> = res
        .event_study
        .iter()
        .map(|e| e.event_time as i32)
        .collect();
    let event_att: Vec<f64> = res.event_study.iter().map(|e| e.att).collect();
    let event_se: Vec<f64> = res.event_study.iter().map(|e| e.se).collect();
    let pt_lower: Vec<f64> = res.event_study.iter().map(|e| e.pt_lower).collect();
    let pt_upper: Vec<f64> = res.event_study.iter().map(|e| e.pt_upper).collect();
    let sim_lower: Vec<f64> = res.event_study.iter().map(|e| e.sim_lower).collect();
    let sim_upper: Vec<f64> = res.event_study.iter().map(|e| e.sim_upper).collect();

    Ok(list!(
        overall_att = res.overall_att,
        overall_se = res.overall_se,
        pretrend_p_value = res.pretrend_p_value,
        event_times = event_times,
        event_att = event_att,
        event_se = event_se,
        pt_lower = pt_lower,
        pt_upper = pt_upper,
        sim_lower = sim_lower,
        sim_upper = sim_upper,
        sim_crit = res.bootstrap.crit_simultaneous,
        n_obs = res.n_obs as i32,
        n_units = res.n_units as i32
    ))
}

// ---------------------------------------------------------------------------
// Shared Zero-Copy Marshaling, Parsing & Learner Helpers
// ---------------------------------------------------------------------------

fn sensitivity_result_to_rlist(s: &SensitivityResult) -> List {
    list!(
        theta_short = s.theta_short,
        se_short = s.se_short,
        sensitivity_scale = s.sensitivity_scale,
        max_bias = s.max_bias,
        bound_lower = s.bound_lower,
        bound_upper = s.bound_upper,
        se_lower = s.se_lower,
        se_upper = s.se_upper,
        ci_lower = s.ci_lower,
        ci_upper = s.ci_upper,
        robustness_value = s.robustness_value,
        robustness_value_alpha = s.robustness_value_alpha
    )
}

fn recompute_scalar_hac_se_r(
    scores: &[f64],
    jacobian: f64,
    unit_id: &[u32],
    time_id: &[u32],
    vce_type: &str,
) -> Result<(f64, usize)> {
    let n = scores.len();
    let mut s_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        s_mat[(i, 0)] = scores[i];
    }
    let mut j_mat = Mat::<f64>::zeros(1, 1);
    j_mat[(0, 0)] = jacobian;

    let hac_cfg = HacConfig {
        kernel: KernelType::Bartlett,
        bandwidth: BandwidthSelection::NeweyWest94,
        ..Default::default()
    };

    let res = match vce_type {
        "driscoll_kraay" => {
            compute_driscoll_kraay_vce(s_mat.as_ref(), j_mat.as_ref(), time_id, &hac_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
        "newey_west" => {
            compute_panel_newey_west_vce(s_mat.as_ref(), j_mat.as_ref(), unit_id, time_id, &hac_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
        other => {
            return Err(Error::Other(format!("Unsupported HAC vce '{other}'.")));
        }
    };
    Ok((res.se[0], res.n_groups))
}

fn build_rust_learner_r(spec: &str, seed: u64) -> Result<ElasticNetLearner> {
    let alpha = match spec {
        "rust_lasso" => 1.0,
        "rust_elasticnet" => 0.5,
        other => {
            return Err(Error::Other(format!(
                "Unknown built-in Rust learner '{other}'; expected 'rust_lasso' or 'rust_elasticnet'."
            )));
        }
    };
    ElasticNetLearner::new(ElasticNetConfig {
        alpha,
        n_lambda: 100,
        cv_folds: 5,
        rule: LambdaRule::Min,
        seed,
        ..Default::default()
    })
    .map_err(|e| Error::Other(e.to_string()))
}

fn resolve_hybrid_learner(cb: Nullable<Function>, spec: &str, seed: u64) -> Result<HybridRLearner> {
    match cb {
        Nullable::Null => {
            if spec == "rust_gbdt" {
                let g = GbdtLearner::new(GbdtConfig {
                    seed,
                    ..Default::default()
                })
                .map_err(|e| Error::Other(e.to_string()))?;
                Ok(HybridRLearner::Rust(NativeRLearner::Gbdt(g)))
            } else {
                Ok(HybridRLearner::Rust(NativeRLearner::ElasticNet(
                    build_rust_learner_r(spec, seed)?,
                )))
            }
        }
        Nullable::NotNull(func) => Ok(HybridRLearner::Host(RLearnerBridge {
            fit_predict_fn: func,
        })),
    }
}

fn closest_rep_index(thetas: &[f64], target: f64) -> usize {
    thetas
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs()))
        .map_or(0, |(idx, _)| idx)
}

pub(crate) fn rmatrix_as_matref<'a>(m: &'a RMatrix<f64>) -> MatRef<'a, f64> {
    let (nrows, ncols) = (m.nrows(), m.ncols());
    let data = m.data();
    unsafe { from_raw_parts::<f64, usize, usize>(data.as_ptr(), nrows, ncols, 1, nrows as isize) }
}

pub(crate) fn matref_to_rmatrix(m: MatRef<'_, f64>) -> RMatrix<f64> {
    let (nrows, ncols) = (m.nrows(), m.ncols());
    RMatrix::new_matrix(nrows, ncols, |r, c| m[(r, c)])
}

pub(crate) fn mat_to_rmatrix(m: &Mat<f64>) -> RMatrix<f64> {
    matref_to_rmatrix(m.as_ref())
}

pub(crate) fn checked_i32_to_u32_slice<'a>(slice: &'a [i32], name: &str) -> Result<&'a [u32]> {
    if slice.iter().any(|&v| v < 0) {
        return Err(Error::Other(format!(
            "Factor vector '{name}' contains negative values or NA_integer_."
        )));
    }
    Ok(bytemuck::cast_slice::<i32, u32>(slice))
}

pub(crate) fn extract_u32_id_list<'a>(list: &'a List) -> Result<Vec<&'a [u32]>> {
    let mut out = Vec::with_capacity(list.len());
    for (idx, (_, robj)) in list.iter().enumerate() {
        let s = robj.as_integer_slice().ok_or_else(|| {
            Error::Other(format!(
                "ID list element {} must be an integer vector.",
                idx + 1
            ))
        })?;
        out.push(checked_i32_to_u32_slice(s, "group_id")?);
    }
    Ok(out)
}

pub(crate) fn get_list_i32(list: &List, key: &str) -> Result<i32> {
    list.dollar(key)?
        .as_integer()
        .ok_or_else(|| Error::Other(format!("config_list${key} must be a scalar integer.")))
}

pub(crate) fn get_list_f64(list: &List, key: &str) -> Result<f64> {
    list.dollar(key)?
        .as_real()
        .ok_or_else(|| Error::Other(format!("config_list${key} must be a scalar numeric.")))
}

pub(crate) fn get_list_bool(list: &List, key: &str) -> Result<bool> {
    list.dollar(key)?
        .as_bool()
        .ok_or_else(|| Error::Other(format!("config_list${key} must be a scalar logical.")))
}

pub(crate) fn get_list_str(list: &List, key: &str) -> Result<String> {
    list.dollar(key)?
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| Error::Other(format!("config_list${key} must be a scalar character.")))
}

pub(crate) fn parse_fe_strategy_r(raw: &str) -> Result<FeStrategy> {
    match raw {
        "none" => Ok(FeStrategy::None),
        "within" => Ok(FeStrategy::Within),
        "cre" => Ok(FeStrategy::Cre {
            include_time_means: false,
        }),
        "cre_twoway" => Ok(FeStrategy::Cre {
            include_time_means: true,
        }),
        "ife" => Ok(FeStrategy::None),
        other => Err(Error::Other(format!("Unknown fe_strategy '{other}'."))),
    }
}

pub(crate) fn parse_wild_weight_r(raw: &str) -> Result<WildWeight> {
    match raw {
        "mammen" => Ok(WildWeight::Mammen),
        "rademacher" => Ok(WildWeight::Rademacher),
        other => Err(Error::Other(format!(
            "Unknown weights '{other}'; expected 'mammen' or 'rademacher'."
        ))),
    }
}

pub(crate) fn parse_resampling_r(
    raw: &str,
    k_unit: usize,
    k_time: usize,
    embargo: usize,
) -> Result<ResamplingStrategy> {
    match raw {
        "unit_kfold" => Ok(ResamplingStrategy::UnitKFold { k_unit }),
        "block_time_kfold" => Ok(ResamplingStrategy::BlockTimeKFold { k_time, embargo }),
        "two_way_kfold" => Ok(ResamplingStrategy::TwoWayKFold {
            k_unit,
            k_time,
            embargo,
        }),
        other => Err(Error::Other(format!(
            "Unknown resampling scheme '{other}'."
        ))),
    }
}

// ---------------------------------------------------------------------------
// 7. Frontier R Entrypoints: ABDML, PPML_DML, IPCW_Panel, Conley/Dyadic VCE, PolicyTree
// ---------------------------------------------------------------------------

#[extendr]
pub fn fit_abdml_r(
    y: &[f64],
    d: &[f64],
    x: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    cluster_list: List,
    ml_y_cb: Nullable<Function>,
    ml_d_cb: Nullable<Function>,
    ml_z_cb: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_view = rmatrix_as_matref(&x);
    let u_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let t_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let cl_vecs = extract_u32_id_list(&cluster_list)?;
    let panel = PanelView {
        y,
        d,
        x: x_view,
        z: None,
        unit_id: u_u32,
        time_id: t_u32,
        fe_groups: vec![],
        clusters: cl_vecs,
    };
    let n_lags = get_list_i32(&config_list, "n_lags")? as usize;
    let include_lagged_y = get_list_bool(&config_list, "include_lagged_y")?;
    let absorb_time_fe = get_list_bool(&config_list, "absorb_time_fe")?;
    let k_unit_folds = get_list_i32(&config_list, "k_unit_folds")? as usize;
    let n_reps = (get_list_i32(&config_list, "n_reps")? as usize).max(1);
    let null_theta = get_list_f64(&config_list, "null_theta")?;
    let seed = get_list_i32(&config_list, "seed")? as u64;
    let ly_str = get_list_str(&config_list, "learner_y")?;
    let ld_str = get_list_str(&config_list, "learner_d")?;
    let lz_str = get_list_str(&config_list, "learner_z")?;

    let ly = resolve_hybrid_learner(ml_y_cb, &ly_str, seed.wrapping_add(11))?;
    let ld = resolve_hybrid_learner(ml_d_cb, &ld_str, seed.wrapping_add(29))?;
    let lz = resolve_hybrid_learner(ml_z_cb, &lz_str, seed.wrapping_add(47))?;

    let cfg = AbDmlConfig {
        n_lags,
        include_lagged_y,
        absorb_time_fe,
        k_unit_folds,
        n_reps,
        null_theta,
        seed,
        ..Default::default()
    };

    let res =
        if let (HybridRLearner::Rust(ry), HybridRLearner::Rust(rd), HybridRLearner::Rust(rz)) =
            (&ly, &ld, &lz)
        {
            fit_abdml_parallel(&panel, ry, rd, rz, &cfg)
        } else {
            fit_abdml_sequential(&panel, &ly, &ld, &lz, &cfg)
        }
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        theta = res.theta,
        se = res.se,
        t_stat = res.t_stat,
        p_value = res.p_value,
        first_stage_f = res.first_stage_f,
        ar_chi2 = res.ar_chi2,
        ar_p_value = res.ar_p_value,
        n_obs = res.n_obs as i32,
        n_instruments = res.n_instruments as i32,
        min_clusters = res.min_clusters as i32,
        y_fod_tilde = res.y_fod_tilde,
        d_fod_tilde = res.d_fod_tilde,
        scores = res.scores,
        jacobian = res.jacobian
    ))
}

#[extendr]
pub fn fit_ppml_r(
    y: &[f64],
    d: &[f64],
    x: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    fe_list: List,
    cluster_list: List,
    ml_y_cb: Nullable<Function>,
    ml_d_cb: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_view = rmatrix_as_matref(&x);
    let u_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let t_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let fe_vecs = extract_u32_id_list(&fe_list)?;
    let cl_vecs = extract_u32_id_list(&cluster_list)?;
    let panel = PanelView {
        y,
        d,
        x: x_view,
        z: None,
        unit_id: u_u32,
        time_id: t_u32,
        fe_groups: fe_vecs,
        clusters: cl_vecs,
    };

    let resamp_str = get_list_str(&config_list, "resampling")?;
    let k_unit = get_list_i32(&config_list, "k_unit")? as usize;
    let k_time = get_list_i32(&config_list, "k_time")? as usize;
    let embargo = get_list_i32(&config_list, "embargo")? as usize;
    let n_reps = (get_list_i32(&config_list, "n_reps")? as usize).max(1);
    let seed = get_list_i32(&config_list, "seed")? as u64;
    let ly_str = get_list_str(&config_list, "learner_y")?;
    let ld_str = get_list_str(&config_list, "learner_d")?;
    let ly = resolve_hybrid_learner(ml_y_cb, &ly_str, seed.wrapping_add(11))?;
    let ld = resolve_hybrid_learner(ml_d_cb, &ld_str, seed.wrapping_add(29))?;

    let cfg = PpmlConfig {
        resampling: parse_resampling_r(&resamp_str, k_unit, k_time, embargo)?,
        n_reps,
        seed,
        ..Default::default()
    };
    let res = if let (HybridRLearner::Rust(ry), HybridRLearner::Rust(rd)) = (&ly, &ld) {
        fit_ppml_parallel(&panel, ry, rd, &cfg)
    } else {
        fit_ppml_sequential(&panel, &ly, &ld, &cfg)
    }
    .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        theta = res.theta,
        se = res.se,
        n_obs = res.n_obs as i32,
        n_zeros = res.n_zeros as i32,
        iterations = res.iterations as i32,
        converged = res.converged,
        min_clusters = res.min_clusters as i32,
        mu_hat = res.mu_hat,
        d_tilde = res.d_tilde,
        scores = res.scores,
        jacobian = res.jacobian
    ))
}

#[extendr]
pub fn fit_ipcw_r(
    y: &[f64],
    d: &[f64],
    x: RMatrix<f64>,
    observed: &[i32],
    unit_id: &[i32],
    time_id: &[i32],
    fe_list: List,
    cluster_list: List,
    ml_y_cb: Nullable<Function>,
    ml_d_cb: Nullable<Function>,
    ml_s_cb: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_view = rmatrix_as_matref(&x);
    let u_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let t_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let fe_vecs = extract_u32_id_list(&fe_list)?;
    let cl_vecs = extract_u32_id_list(&cluster_list)?;
    let obs_u8: Vec<u8> = observed.iter().map(|&v| u8::from(v != 0)).collect();
    let panel = PanelView {
        y,
        d,
        x: x_view,
        z: None,
        unit_id: u_u32,
        time_id: t_u32,
        fe_groups: fe_vecs,
        clusters: cl_vecs,
    };

    let fe_str = get_list_str(&config_list, "fe_strategy")?;
    let resamp_str = get_list_str(&config_list, "resampling")?;
    let k_unit = get_list_i32(&config_list, "k_unit")? as usize;
    let k_time = get_list_i32(&config_list, "k_time")? as usize;
    let embargo = get_list_i32(&config_list, "embargo")? as usize;
    let trimming = get_list_f64(&config_list, "trimming_threshold")?;
    let n_reps = (get_list_i32(&config_list, "n_reps")? as usize).max(1);
    let seed = get_list_i32(&config_list, "seed")? as u64;
    let ly_str = get_list_str(&config_list, "learner_y")?;
    let ld_str = get_list_str(&config_list, "learner_d")?;
    let ls_str = get_list_str(&config_list, "learner_s")?;
    let ly = resolve_hybrid_learner(ml_y_cb, &ly_str, seed.wrapping_add(11))?;
    let ld = resolve_hybrid_learner(ml_d_cb, &ld_str, seed.wrapping_add(29))?;
    let ls = resolve_hybrid_learner(ml_s_cb, &ls_str, seed.wrapping_add(43))?;

    let cfg = IpcwConfig {
        fe_strategy: parse_fe_strategy_r(&fe_str)?,
        resampling: parse_resampling_r(&resamp_str, k_unit, k_time, embargo)?,
        trimming_threshold: trimming,
        n_reps,
        seed,
        ..Default::default()
    };
    let res =
        if let (HybridRLearner::Rust(ry), HybridRLearner::Rust(rd), HybridRLearner::Rust(rs_)) =
            (&ly, &ld, &ls)
        {
            fit_ipcw_parallel(&panel, &obs_u8, ry, rd, rs_, &cfg)
        } else {
            fit_ipcw_sequential(&panel, &obs_u8, &ly, &ld, &ls, &cfg)
        }
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        theta = res.theta,
        se = res.se,
        n_total = res.n_total as i32,
        n_observed = res.n_observed as i32,
        attrition_rate = res.attrition_rate,
        effective_sample_size = res.effective_sample_size,
        min_propensity = res.min_propensity,
        min_clusters = res.min_clusters as i32,
        weights = res.weights,
        scores = res.scores,
        jacobian = res.jacobian
    ))
}

#[extendr]
pub fn conley_vce_r(
    scores: &[f64],
    jacobian: f64,
    lat: &[f64],
    lon: &[f64],
    time_id: Nullable<&[i32]>,
    cutoff_km: f64,
) -> Result<List> {
    let n = scores.len();
    let mut s_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        s_mat[(i, 0)] = scores[i];
    }
    let mut j_mat = Mat::<f64>::zeros(1, 1);
    j_mat[(0, 0)] = jacobian;
    let time_owned: Option<Vec<u32>> = match time_id {
        Nullable::NotNull(t) => Some(checked_i32_to_u32_slice(t, "time_id")?.to_vec()),
        Nullable::Null => None,
    };
    let cfg = ConleyConfig {
        cutoff_km,
        ..Default::default()
    };
    let res = compute_conley_vce(
        s_mat.as_ref(),
        j_mat.as_ref(),
        lat,
        lon,
        time_owned.as_deref(),
        &cfg,
    )
    .map_err(|e| Error::Other(e.to_string()))?;
    Ok(list!(
        se = res.se[0],
        active_pairs = res.active_pairs as i32,
        psd_adjusted = res.psd_adjusted
    ))
}

#[extendr]
pub fn dyadic_vce_r(
    scores: &[f64],
    jacobian: f64,
    origin_id: &[i32],
    dest_id: &[i32],
) -> Result<List> {
    let n = scores.len();
    let mut s_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        s_mat[(i, 0)] = scores[i];
    }
    let mut j_mat = Mat::<f64>::zeros(1, 1);
    j_mat[(0, 0)] = jacobian;
    let o_u32 = checked_i32_to_u32_slice(origin_id, "origin_id")?;
    let d_u32 = checked_i32_to_u32_slice(dest_id, "dest_id")?;
    let res = compute_dyadic_vce(s_mat.as_ref(), j_mat.as_ref(), o_u32, d_u32, 1, true)
        .map_err(|e| Error::Other(e.to_string()))?;
    Ok(list!(
        se = res.se[0],
        active_pairs = res.active_pairs as i32,
        psd_adjusted = res.psd_adjusted
    ))
}

#[extendr]
pub fn fit_policy_tree_r(
    gamma: &[f64],
    moderators: RMatrix<f64>,
    moderator_names: Vec<String>,
    cluster_list: List,
    depth: i32,
    unit_cost: f64,
    min_leaf_share: f64,
) -> Result<List> {
    let mod_ref = rmatrix_as_matref(&moderators);
    let cl_vecs = extract_u32_id_list(&cluster_list)?;
    let cfg = PolicyTreeConfig {
        depth: depth.max(1) as usize,
        unit_cost,
        min_leaf_share,
        n_thresholds: 12,
        vce: CgmConfig::default(),
    };
    let res = fit_policy_tree(gamma, mod_ref, &moderator_names, &cl_vecs, &cfg)
        .map_err(|e| Error::Other(e.to_string()))?;
    let acts_i32: Vec<i32> = res.actions.into_iter().map(i32::from).collect();
    Ok(list!(
        depth = res.depth as i32,
        policy_value = res.policy_value,
        policy_se = res.policy_se,
        always_treat_value = res.always_treat_value,
        gain_over_always_treat = res.gain_over_always_treat,
        treated_share = res.treated_share,
        root_feature = res.root_feature,
        root_threshold = res.root_threshold,
        actions = acts_i32,
        rules = res.rules,
        n_obs = res.n_obs as i32
    ))
}

// ---------------------------------------------------------------------------
// Module Registration (exposes R_init_paneldml_extendr to r/src/entrypoint.c)
// ---------------------------------------------------------------------------

extendr_module! {
    mod paneldml;
    fn fit_plpr_r;
    fn fit_plpiv_r;
    fn fit_irm_r;
    fn fit_lpdml_r;
    fn fit_staggered_did_r;
    fn fit_abdml_r;
    fn fit_ppml_r;
    fn fit_ipcw_r;
    fn conley_vce_r;
    fn dyadic_vce_r;
    fn fit_policy_tree_r;
    fn solve_superlearner_weights_r;
    fn wild_bootstrap_r;
    fn ovb_sensitivity_r;
    fn ovb_sensitivity_benchmark_r;
    fn ovb_sensitivity_contour_r;
    fn panel_diagnostics_r;
    use cate;
}

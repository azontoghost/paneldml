// crates/paneldml-py/src/lib.rs
mod cate;

use faer::mat::from_raw_parts;
use faer::{Mat, MatRef};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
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
use paneldml_core::estimators::policy_tree::{
    evaluate_policy_value, fit_policy_tree, PolicyTreeConfig,
};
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
    SensitivityConfig,
};
use paneldml_core::vce::bootstrap::{wild_cluster_bootstrap, WildBootstrapConfig, WildWeight};
use paneldml_core::vce::cluster::{compute_cgm_vce, CgmConfig};
use paneldml_core::vce::hac::{
    compute_driscoll_kraay_vce, compute_panel_newey_west_vce, BandwidthSelection, HacConfig,
    KernelType,
};
use paneldml_core::vce::spatial::{compute_conley_vce, compute_dyadic_vce, ConleyConfig};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

// ---------------------------------------------------------------------------
// Python Result Classes (matched to python/paneldml/__init__.py & cate.py)
// ---------------------------------------------------------------------------

#[pyclass]
pub struct PyPlprResult {
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub min_clusters: usize,
    #[pyo3(get)]
    pub r2_y: f64,
    #[pyo3(get)]
    pub r2_d: f64,
    #[pyo3(get)]
    pub rmse_y: f64,
    #[pyo3(get)]
    pub rmse_d: f64,
    #[pyo3(get)]
    pub y_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub d_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub scores: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub jacobian: f64,
    // Pure-Rust copies allow post-estimation functions to release the GIL cleanly.
    y_tilde_vec: Vec<f64>,
    d_tilde_vec: Vec<f64>,
    scores_vec: Vec<f64>,
}

#[pyclass]
pub struct PyWildBootstrapResult {
    #[pyo3(get)]
    pub pt_lower: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub pt_upper: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub sim_lower: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub sim_upper: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub crit_pointwise: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub crit_simultaneous: f64,
    #[pyo3(get)]
    pub joint_p_value: f64,
}

#[pyclass]
#[derive(Clone)]
pub struct PyLpHorizonSummary {
    #[pyo3(get)]
    pub horizon: usize,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub pt_lower: f64,
    #[pyo3(get)]
    pub pt_upper: f64,
    #[pyo3(get)]
    pub sim_lower: f64,
    #[pyo3(get)]
    pub sim_upper: f64,
    #[pyo3(get)]
    pub r2_y: f64,
    #[pyo3(get)]
    pub r2_d: f64,
}

#[pyclass]
pub struct PyLpHorizonState {
    #[pyo3(get)]
    pub y_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub d_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub unit_id: Py<PyArray1<u32>>,
    #[pyo3(get)]
    pub time_id: Py<PyArray1<u32>>,
    #[pyo3(get)]
    pub clusters: Vec<Py<PyArray1<u32>>>,
    #[pyo3(get)]
    pub source_indices: Py<PyArray1<i64>>,
}

struct StoredLpHorizonState {
    y_tilde: Vec<f64>,
    d_tilde: Vec<f64>,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    clusters: Vec<Vec<u32>>,
    source_indices: Vec<i64>,
}

#[pyclass]
pub struct PyLpDmlResult {
    #[pyo3(get)]
    pub horizons: Vec<Py<PyLpHorizonSummary>>,
    #[pyo3(get)]
    pub vcov: Py<PyArray2<f64>>,
    #[pyo3(get)]
    pub crit_simultaneous: f64,
    #[pyo3(get)]
    pub joint_p_value: f64,
    #[pyo3(get)]
    pub min_clusters: usize,
    horizon_states: Vec<StoredLpHorizonState>,
}

#[pymethods]
impl PyLpDmlResult {
    /// Returns aligned out-of-fold residuals and panel IDs for a target horizon (used by CATEPanel).
    pub fn horizon_state(&self, py: Python<'_>, horizon: usize) -> PyResult<PyLpHorizonState> {
        let st = self.horizon_states.get(horizon).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "horizon {horizon} out of range (0..={}).",
                self.horizon_states.len().saturating_sub(1)
            ))
        })?;
        let clusters = st
            .clusters
            .iter()
            .map(|c| PyArray1::from_slice(py, c).unbind())
            .collect();
        Ok(PyLpHorizonState {
            y_tilde: PyArray1::from_slice(py, &st.y_tilde).unbind(),
            d_tilde: PyArray1::from_slice(py, &st.d_tilde).unbind(),
            unit_id: PyArray1::from_slice(py, &st.unit_id).unbind(),
            time_id: PyArray1::from_slice(py, &st.time_id).unbind(),
            clusters,
            source_indices: PyArray1::from_slice(py, &st.source_indices).unbind(),
        })
    }
}

// ---------------------------------------------------------------------------
// Tier 2 Python Host Callback Bridge & Hybrid Learner Wrapper
// ---------------------------------------------------------------------------

pub(crate) struct PyEstimatorBridge {
    pub(crate) estimator: Py<PyAny>,
}

impl NuisanceLearner for PyEstimatorBridge {
    fn is_thread_safe(&self) -> bool {
        false
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        Python::with_gil(|py| {
            let x_tr_py = matref_to_pyarray2(py, x_train);
            let y_tr_py = PyArray1::from_slice(py, y_train);
            let x_te_py = matref_to_pyarray2(py, x_test);

            let est = self.estimator.bind(py);
            est.call_method1("fit", (x_tr_py, y_tr_py))?;
            let preds_obj = est.call_method1("predict", (x_te_py,))?;
            let preds_arr: PyReadonlyArray1<f64> = preds_obj.extract()?;
            let slice = preds_arr.as_slice().map_err(|_| {
                PyValueError::new_err(
                    "Python learner predict() must return a contiguous 1D float64 NumPy array.",
                )
            })?;
            if slice.len() != out_pred.len() {
                return Err(PyValueError::new_err(format!(
                    "Python learner returned {} predictions, expected {}.",
                    slice.len(),
                    out_pred.len()
                )));
            }
            out_pred.copy_from_slice(slice);
            Ok(())
        })
        .map_err(|e: PyErr| CoreError::HostCallback(e.to_string()))
    }
}

/// Allows pairing a native Rust ElasticNet on one nuisance equation with a Python
/// sklearn/LightGBM estimator on the other under sequential outer-fold dispatch.
enum HybridPyLearner {
    Native(ElasticNetLearner),
    Gbdt(GbdtLearner),
    Host(PyEstimatorBridge),
}

impl NuisanceLearner for HybridPyLearner {
    fn is_thread_safe(&self) -> bool {
        matches!(self, HybridPyLearner::Native(_) | HybridPyLearner::Gbdt(_))
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        match self {
            HybridPyLearner::Native(l) => l.fit_predict(x_train, y_train, x_test, out_pred),
            HybridPyLearner::Gbdt(g) => g.fit_predict(x_train, y_train, x_test, out_pred),
            HybridPyLearner::Host(b) => b.fit_predict(x_train, y_train, x_test, out_pred),
        }
    }
}

#[pyclass]
pub struct PyPlpivResult {
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub t_stat: f64,
    #[pyo3(get)]
    pub p_value: f64,
    #[pyo3(get)]
    pub first_stage_f: f64,
    #[pyo3(get)]
    pub ar_chi2: f64,
    #[pyo3(get)]
    pub ar_df: usize,
    #[pyo3(get)]
    pub ar_p_value: f64,
    #[pyo3(get)]
    pub n_instruments: usize,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub min_clusters: usize,
    #[pyo3(get)]
    pub y_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub d_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub scores: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub jacobian: f64,
}

#[pyclass]
pub struct PyIrmResult {
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub t_stat: f64,
    #[pyo3(get)]
    pub p_value: f64,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub min_clusters: usize,
    #[pyo3(get)]
    pub pseudo_outcomes: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub scores: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub jacobian: f64,
    #[pyo3(get)]
    pub min_propensity: f64,
    #[pyo3(get)]
    pub max_propensity: f64,
    #[pyo3(get)]
    pub trimmed_low: usize,
    #[pyo3(get)]
    pub trimmed_high: usize,
    #[pyo3(get)]
    pub brier_score: f64,
}

#[pyclass]
pub struct PyAbDmlResult {
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub t_stat: f64,
    #[pyo3(get)]
    pub p_value: f64,
    #[pyo3(get)]
    pub first_stage_f: f64,
    #[pyo3(get)]
    pub ar_chi2: f64,
    #[pyo3(get)]
    pub ar_p_value: f64,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub n_instruments: usize,
    #[pyo3(get)]
    pub min_clusters: usize,
    #[pyo3(get)]
    pub y_fod_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub d_fod_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub scores: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub jacobian: f64,
}

#[pyclass]
pub struct PyPpmlResult {
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub n_zeros: usize,
    #[pyo3(get)]
    pub iterations: usize,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub min_clusters: usize,
    #[pyo3(get)]
    pub jacobian: f64,
    #[pyo3(get)]
    pub mu_hat: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub d_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub scores: Py<PyArray1<f64>>,
}

#[pyclass]
pub struct PyIpcwResult {
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub n_total: usize,
    #[pyo3(get)]
    pub n_observed: usize,
    #[pyo3(get)]
    pub attrition_rate: f64,
    #[pyo3(get)]
    pub effective_sample_size: f64,
    #[pyo3(get)]
    pub min_propensity: f64,
    #[pyo3(get)]
    pub min_clusters: usize,
    #[pyo3(get)]
    pub jacobian: f64,
    #[pyo3(get)]
    pub weights: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub scores: Py<PyArray1<f64>>,
}

#[pyclass]
pub struct PyPolicyValueResult {
    #[pyo3(get)]
    pub value: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub ci_lower: f64,
    #[pyo3(get)]
    pub ci_upper: f64,
    #[pyo3(get)]
    pub treated_share: f64,
    #[pyo3(get)]
    pub always_treat_value: f64,
    #[pyo3(get)]
    pub gain_over_always_treat: f64,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub min_clusters: usize,
    #[pyo3(get)]
    pub qini_shares: Vec<f64>,
    #[pyo3(get)]
    pub qini_gains: Vec<f64>,
}

#[pyclass]
pub struct PyPolicyTreeResult {
    #[pyo3(get)]
    pub depth: usize,
    #[pyo3(get)]
    pub policy_value: f64,
    #[pyo3(get)]
    pub policy_se: f64,
    #[pyo3(get)]
    pub always_treat_value: f64,
    #[pyo3(get)]
    pub gain_over_always_treat: f64,
    #[pyo3(get)]
    pub treated_share: f64,
    #[pyo3(get)]
    pub root_feature: String,
    #[pyo3(get)]
    pub root_threshold: f64,
    #[pyo3(get)]
    pub left_feature: Option<String>,
    #[pyo3(get)]
    pub left_threshold: Option<f64>,
    #[pyo3(get)]
    pub right_feature: Option<String>,
    #[pyo3(get)]
    pub right_threshold: Option<f64>,
    #[pyo3(get)]
    pub leaf_actions: Vec<u8>,
    #[pyo3(get)]
    pub leaf_counts: Vec<usize>,
    #[pyo3(get)]
    pub leaf_means: Vec<f64>,
    #[pyo3(get)]
    pub actions: Vec<u8>,
    #[pyo3(get)]
    pub rules: Vec<String>,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub min_clusters: usize,
}

#[pyclass]
pub struct PyStaggeredDidResult {
    #[pyo3(get)]
    pub overall_att: f64,
    #[pyo3(get)]
    pub overall_se: f64,
    #[pyo3(get)]
    pub pretrend_p_value: f64,
    #[pyo3(get)]
    pub event_times: Vec<isize>,
    #[pyo3(get)]
    pub event_att: Vec<f64>,
    #[pyo3(get)]
    pub event_se: Vec<f64>,
    #[pyo3(get)]
    pub pt_lower: Vec<f64>,
    #[pyo3(get)]
    pub pt_upper: Vec<f64>,
    #[pyo3(get)]
    pub sim_lower: Vec<f64>,
    #[pyo3(get)]
    pub sim_upper: Vec<f64>,
    #[pyo3(get)]
    pub sim_crit: f64,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub n_units: usize,
}

// ---------------------------------------------------------------------------
// 1. PLPR Estimation (with optional Bai IFE & Calendar-Aware HAC VCE)
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (y, d, x, unit_id, time_id, fe_groups, clusters, ml_y, ml_d, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_plpr_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    fe_groups: Vec<PyReadonlyArray1<'py, u32>>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_y: Option<Py<PyAny>>,
    ml_d: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyPlprResult> {
    let y_slice = contiguous_f64(&y, "y")?;
    let d_slice = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let unit_slice = contiguous_u32(&unit_id, "unit_id")?;
    let time_slice = contiguous_u32(&time_id, "time_id")?;
    let fe_slices = collect_u32_slices(&fe_groups, "fe_groups")?;
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_slice,
        d: d_slice,
        x: x_view,
        z: None,
        unit_id: unit_slice,
        time_id: time_slice,
        fe_groups: fe_slices,
        clusters: cluster_slices.clone(),
    };

    let fe_strategy_raw: String = get_req(config, "fe_strategy")?;
    let resampling_raw: String = get_req(config, "resampling")?;
    let k_unit: usize = get_req(config, "k_unit")?;
    let k_time: usize = get_req(config, "k_time")?;
    let embargo: usize = get_opt(config, "embargo", 0)?;
    let vce_type: String = get_opt(config, "vce", "cluster".to_string())?;
    let kernel_raw: String = get_opt(config, "kernel", "bartlett".to_string())?;
    let bandwidth_sel = parse_hac_bandwidth_py(config)?;
    let n_reps: usize = get_opt(config, "n_reps", 1usize)?.max(1);
    let seed: u64 = get_opt(config, "seed", 42u64)?;
    let learner_y_kind: String = get_req(config, "learner_y_kind")?;
    let learner_d_kind: String = get_req(config, "learner_d_kind")?;

    let jackknife_bias_correct: bool = get_opt(config, "jackknife_bias_correct", false)?;
    let enet_y_dict = get_opt_dict(config, "enet_y")?;
    let enet_d_dict = get_opt_dict(config, "enet_d")?;

    let plpr_cfg = PlprConfig {
        fe_strategy: parse_fe_strategy_py(&fe_strategy_raw)?,
        resampling: parse_resampling_py(&resampling_raw, k_unit, k_time, embargo)?,
        n_reps,
        seed,
        ..Default::default()
    };

    let l_y = resolve_hybrid_py_learner(
        &learner_y_kind,
        enet_y_dict.as_ref(),
        ml_y,
        seed.wrapping_add(11),
        "ml_y",
    )?;
    let l_d = resolve_hybrid_py_learner(
        &learner_d_kind,
        enet_d_dict.as_ref(),
        ml_d,
        seed.wrapping_add(29),
        "ml_d",
    )?;

    let res = if l_y.is_thread_safe() && l_d.is_thread_safe() {
        py.allow_threads(|| fit_plpr_parallel(&panel, &l_y, &l_d, &plpr_cfg))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    } else {
        fit_plpr_sequential(&panel, &l_y, &l_d, &plpr_cfg)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    };

    let best_idx = closest_rep_index(
        &res.reps.iter().map(|r| r.theta).collect::<Vec<_>>(),
        res.theta,
    );
    let rep = &res.reps[best_idx];
    let y_tilde_vec = rep.y_tilde.clone();
    let d_tilde_vec = rep.d_tilde.clone();

    // Execute optional Bai IFE slope absorption and HAC VCE re-evaluation outside the GIL.
    let kernel = parse_kernel_py(&kernel_raw)?;
    let (theta_final, se_final, min_clusters, scores_vec, jacobian) = py
        .allow_threads(|| -> Result<(f64, f64, usize, Vec<f64>, f64), String> {
            let (theta, mut se, mut min_cl, scores, jac) = if fe_strategy_raw == "ife" {
                let ife_cfg = IfeConfig {
                    rank: RankSelection::BaiNgIcp2 { max_rank: 6 },
                    absorb_additive_twfe: true,
                    jackknife_bias_correct,
                    ..Default::default()
                };
                let ife_res = estimate_bai_ife_slope(
                    &y_tilde_vec,
                    &d_tilde_vec,
                    unit_slice,
                    time_slice,
                    &cluster_slices,
                    &ife_cfg,
                    &CgmConfig::default(),
                    100,
                    1e-8,
                )
                .map_err(|e| e.to_string())?;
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
                let (hac_se, hac_groups) = recompute_scalar_hac_se_py(
                    &scores,
                    jac,
                    unit_slice,
                    time_slice,
                    &vce_type,
                    kernel,
                    bandwidth_sel,
                )?;
                se = hac_se;
                min_cl = hac_groups;
            }
            Ok((theta, se, min_cl, scores, jac))
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok(PyPlprResult {
        theta: theta_final,
        se: se_final,
        min_clusters,
        r2_y: res.r2_y,
        r2_d: res.r2_d,
        rmse_y: res.rmse_y,
        rmse_d: res.rmse_d,
        y_tilde: PyArray1::from_slice(py, &y_tilde_vec).unbind(),
        d_tilde: PyArray1::from_slice(py, &d_tilde_vec).unbind(),
        scores: PyArray1::from_slice(py, &scores_vec).unbind(),
        jacobian,
        y_tilde_vec,
        d_tilde_vec,
        scores_vec,
    })
}

// ---------------------------------------------------------------------------
// 2. Dynamic Local Projection DML (LPDML)
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (y, d, x, unit_id, time_id, fe_groups, clusters, ml_y, ml_d, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_lpdml_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    fe_groups: Vec<PyReadonlyArray1<'py, u32>>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_y: Option<Py<PyAny>>,
    ml_d: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyLpDmlResult> {
    let y_slice = contiguous_f64(&y, "y")?;
    let d_slice = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let unit_slice = contiguous_u32(&unit_id, "unit_id")?;
    let time_slice = contiguous_u32(&time_id, "time_id")?;
    let fe_slices = collect_u32_slices(&fe_groups, "fe_groups")?;
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_slice,
        d: d_slice,
        x: x_view,
        z: None,
        unit_id: unit_slice,
        time_id: time_slice,
        fe_groups: fe_slices,
        clusters: cluster_slices.clone(),
    };

    let max_horizon: usize = get_opt(config, "max_horizon", 4usize)?;
    let outcome_spec_raw: String = get_opt(config, "outcome_spec", "long_difference".to_string())?;
    let auto_horizon_embargo: bool = get_opt(config, "auto_horizon_embargo", true)?;
    let fe_strategy_raw: String = get_req(config, "fe_strategy")?;
    let resampling_raw: String = get_req(config, "resampling")?;
    let k_unit: usize = get_req(config, "k_unit")?;
    let k_time: usize = get_req(config, "k_time")?;
    let embargo: usize = get_opt(config, "embargo", 0usize)?;
    let n_reps: usize = get_opt(config, "n_reps", 1usize)?.max(1);
    let n_boot: usize = get_opt(config, "n_boot", 2000usize)?.max(10);
    let weights_raw: String = get_opt(config, "weights", "mammen".to_string())?;
    let alpha: f64 = get_opt(config, "alpha", 0.05f64)?;
    let seed: u64 = get_opt(config, "seed", 42u64)?;
    let learner_y_kind: String = get_req(config, "learner_y_kind")?;
    let learner_d_kind: String = get_req(config, "learner_d_kind")?;

    let enet_y_dict = get_opt_dict(config, "enet_y")?;
    let enet_d_dict = get_opt_dict(config, "enet_d")?;

    let outcome_spec = match outcome_spec_raw.as_str() {
        "long_difference" => LpOutcomeSpec::LongDifference,
        "level" => LpOutcomeSpec::Level,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown outcome_spec '{other}'; expected 'long_difference' or 'level'."
            )));
        }
    };

    let plpr_cfg = PlprConfig {
        fe_strategy: parse_fe_strategy_py(&fe_strategy_raw)?,
        resampling: parse_resampling_py(&resampling_raw, k_unit, k_time, embargo)?,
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
            weight: parse_wild_weight_py(&weights_raw)?,
            alpha,
            finite_sample_scale: true,
            seed: seed.wrapping_add(101),
        },
    };

    let l_y = resolve_hybrid_py_learner(
        &learner_y_kind,
        enet_y_dict.as_ref(),
        ml_y,
        seed.wrapping_add(11),
        "ml_y",
    )?;
    let l_d = resolve_hybrid_py_learner(
        &learner_d_kind,
        enet_d_dict.as_ref(),
        ml_d,
        seed.wrapping_add(29),
        "ml_d",
    )?;

    let res = if l_y.is_thread_safe() && l_d.is_thread_safe() {
        py.allow_threads(|| fit_lpdml_parallel(&panel, &l_y, &l_d, &lp_cfg))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    } else {
        fit_lpdml_sequential(&panel, &l_y, &l_d, &lp_cfg)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    };

    struct HorizonSummaryRaw {
        n_obs: usize,
        theta: f64,
        se: f64,
        pt_lower: f64,
        pt_upper: f64,
        sim_lower: f64,
        sim_upper: f64,
        r2_y: f64,
        r2_d: f64,
    }

    let (raw_summaries, final_vcov, crit_simultaneous, joint_p_value, min_clusters) =
        if fe_strategy_raw == "ife" {
            py.allow_threads(
                || -> Result<(Vec<HorizonSummaryRaw>, Mat<f64>, f64, f64, usize), String> {
                    let n_obs = y_slice.len();
                    let n_h = res.horizons.len();
                    let mut influence = Mat::<f64>::zeros(n_obs, n_h);
                    let mut scaled_scores = Mat::<f64>::zeros(n_obs, n_h);
                    let mut theta_vec = Vec::with_capacity(n_h);
                    let mut se_vec = Vec::with_capacity(n_h);
                    let mut min_cl = usize::MAX;

                    let ife_cfg = IfeConfig {
                        rank: RankSelection::EigenvalueRatio { max_rank: 6 },
                        absorb_additive_twfe: true,
                        ..Default::default()
                    };

                    for (h, plpr_h) in res.plpr_results.iter().enumerate() {
                        let best_idx = closest_rep_index(
                            &plpr_h.reps.iter().map(|r| r.theta).collect::<Vec<_>>(),
                            plpr_h.theta,
                        );
                        let rep = &plpr_h.reps[best_idx];
                        let active_idx = &res.horizon_active_indices[h];

                        let u_h: Vec<u32> = active_idx.iter().map(|&i| unit_slice[i]).collect();
                        let t_h: Vec<u32> = active_idx.iter().map(|&i| time_slice[i]).collect();
                        let cl_h_owned: Vec<Vec<u32>> = cluster_slices
                            .iter()
                            .map(|c| active_idx.iter().map(|&i| c[i]).collect())
                            .collect();
                        let cl_h_refs: Vec<&[u32]> =
                            cl_h_owned.iter().map(|v| v.as_slice()).collect();

                        let ife_res = estimate_bai_ife_slope(
                            &rep.y_tilde,
                            &rep.d_tilde,
                            &u_h,
                            &t_h,
                            &cl_h_refs,
                            &ife_cfg,
                            &CgmConfig::default(),
                            100,
                            1e-8,
                        )
                        .map_err(|e| e.to_string())?;

                        min_cl = min_cl.min(ife_res.vce_meta.min_clusters);
                        let n_h_obs = ife_res.scores.len();
                        let denom = -(n_h_obs as f64) * ife_res.jacobian;
                        if !denom.is_finite() || denom.abs() <= 1e-15 {
                            return Err(format!("Degenerate IFE Jacobian at horizon {h}"));
                        }
                        let n_f64 = n_obs as f64;
                        for (pos, &orig_row) in active_idx.iter().enumerate() {
                            let xi = ife_res.scores[pos] / denom;
                            influence[(orig_row, h)] = xi;
                            scaled_scores[(orig_row, h)] = n_f64 * xi;
                        }
                        theta_vec.push(ife_res.theta);
                        se_vec.push(ife_res.se);
                    }

                    let mut neg_eye = Mat::<f64>::zeros(n_h, n_h);
                    for h in 0..n_h {
                        neg_eye[(h, h)] = -1.0;
                    }
                    let eff_clusters = if cluster_slices.is_empty() {
                        vec![unit_slice]
                    } else {
                        cluster_slices.clone()
                    };
                    let joint_vce = compute_cgm_vce(
                        scaled_scores.as_ref(),
                        neg_eye.as_ref(),
                        &eff_clusters,
                        &CgmConfig::default(),
                    )
                    .map_err(|e| e.to_string())?;

                    let mut vcov = joint_vce.vcov;
                    let mut scale_ratio = vec![1.0_f64; n_h];
                    for h in 0..n_h {
                        if joint_vce.se[h] > 1e-15 && se_vec[h] > 0.0 {
                            scale_ratio[h] = se_vec[h] / joint_vce.se[h];
                        }
                    }
                    for r in 0..n_h {
                        for c in 0..n_h {
                            vcov[(r, c)] *= scale_ratio[r] * scale_ratio[c];
                        }
                    }

                    let boot = wild_cluster_bootstrap(
                        influence.as_ref(),
                        &theta_vec,
                        &se_vec,
                        &eff_clusters,
                        &lp_cfg.bootstrap,
                    )
                    .map_err(|e| e.to_string())?;

                    let mut summaries = Vec::with_capacity(n_h);
                    for h in 0..n_h {
                        summaries.push(HorizonSummaryRaw {
                            n_obs: res.horizon_active_indices[h].len(),
                            theta: theta_vec[h],
                            se: se_vec[h],
                            pt_lower: boot.pointwise_band.lower[h],
                            pt_upper: boot.pointwise_band.upper[h],
                            sim_lower: boot.simultaneous_band.lower[h],
                            sim_upper: boot.simultaneous_band.upper[h],
                            r2_y: res.plpr_results[h].r2_y,
                            r2_d: res.plpr_results[h].r2_d,
                        });
                    }

                    Ok((
                        summaries,
                        vcov,
                        boot.crit_simultaneous,
                        boot.joint_p_value,
                        if min_cl == usize::MAX { 0 } else { min_cl },
                    ))
                },
            )
            .map_err(PyRuntimeError::new_err)?
        } else {
            let mut min_cl = usize::MAX;
            let summaries: Vec<HorizonSummaryRaw> = res
                .horizons
                .iter()
                .enumerate()
                .map(|(h, hz)| {
                    min_cl = min_cl.min(res.plpr_results[h].min_clusters);
                    HorizonSummaryRaw {
                        n_obs: hz.n_obs,
                        theta: hz.theta,
                        se: hz.se,
                        pt_lower: hz.pt_lower,
                        pt_upper: hz.pt_upper,
                        sim_lower: hz.sim_lower,
                        sim_upper: hz.sim_upper,
                        r2_y: hz.r2_y,
                        r2_d: hz.r2_d,
                    }
                })
                .collect();
            (
                summaries,
                res.vcov.clone(),
                res.bootstrap.crit_simultaneous,
                res.bootstrap.joint_p_value,
                if min_cl == usize::MAX { 0 } else { min_cl },
            )
        };

    let mut horizons = Vec::with_capacity(raw_summaries.len());
    let mut horizon_states = Vec::with_capacity(raw_summaries.len());

    for (h, hz) in raw_summaries.iter().enumerate() {
        let plpr_h = &res.plpr_results[h];

        let summary = PyLpHorizonSummary {
            horizon: h,
            n_obs: hz.n_obs,
            theta: hz.theta,
            se: hz.se,
            pt_lower: hz.pt_lower,
            pt_upper: hz.pt_upper,
            sim_lower: hz.sim_lower,
            sim_upper: hz.sim_upper,
            r2_y: hz.r2_y,
            r2_d: hz.r2_d,
        };
        horizons.push(Py::new(py, summary)?);

        let best_idx = closest_rep_index(
            &plpr_h.reps.iter().map(|r| r.theta).collect::<Vec<_>>(),
            plpr_h.theta,
        );
        let rep = &plpr_h.reps[best_idx];
        let active_idx = &res.horizon_active_indices[h];

        horizon_states.push(StoredLpHorizonState {
            y_tilde: rep.y_tilde.clone(),
            d_tilde: rep.d_tilde.clone(),
            unit_id: active_idx.iter().map(|&i| unit_slice[i]).collect(),
            time_id: active_idx.iter().map(|&i| time_slice[i]).collect(),
            clusters: cluster_slices
                .iter()
                .map(|c| active_idx.iter().map(|&i| c[i]).collect())
                .collect(),
            source_indices: active_idx.iter().map(|&i| i as i64).collect(),
        });
    }

    Ok(PyLpDmlResult {
        horizons,
        vcov: mat_to_pyarray2(py, &final_vcov).unbind(),
        crit_simultaneous,
        joint_p_value,
        min_clusters,
        horizon_states,
    })
}

// ---------------------------------------------------------------------------
// 3. SuperLearner Simplex / NNLS Weight Solver
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (meta_z, y, simplex = true))]
pub fn solve_superlearner_weights_py<'py>(
    py: Python<'py>,
    meta_z: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    simplex: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let z_view = pyarray2_as_matref(&meta_z)?;
    let y_slice = contiguous_f64(&y, "y")?;
    let weights = py
        .allow_threads(|| solve_simplex_weights(z_view, y_slice, simplex))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray1::from_vec(py, weights))
}

// ---------------------------------------------------------------------------
// 4. Multi-Way Wild Cluster Multiplier Bootstrap for PLPR
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (plpr_result, clusters, n_boot, weights, alpha, seed))]
pub fn wild_bootstrap_plpr_py<'py>(
    py: Python<'py>,
    plpr_result: &PyPlprResult,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    n_boot: usize,
    weights: &str,
    alpha: f64,
    seed: u64,
) -> PyResult<PyWildBootstrapResult> {
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;
    let weight = parse_wild_weight_py(weights)?;

    let scores = &plpr_result.scores_vec;
    let n = scores.len();
    let denom = -(n as f64) * plpr_result.jacobian;
    if denom.abs() <= 1e-15 {
        return Err(PyRuntimeError::new_err(
            "Degenerate Jacobian in PLPR result; cannot construct wild bootstrap influence matrix.",
        ));
    }

    let theta = plpr_result.theta;
    let se = plpr_result.se;
    let boot_cfg = WildBootstrapConfig {
        n_boot,
        weight,
        alpha,
        finite_sample_scale: true,
        seed,
    };

    let bres = py
        .allow_threads(|| {
            let mut inf = Mat::<f64>::zeros(n, 1);
            for i in 0..n {
                inf[(i, 0)] = scores[i] / denom;
            }
            wild_cluster_bootstrap(inf.as_ref(), &[theta], &[se], &cluster_slices, &boot_cfg)
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    Ok(PyWildBootstrapResult {
        pt_lower: PyArray1::from_vec(py, bres.pointwise_band.lower).unbind(),
        pt_upper: PyArray1::from_vec(py, bres.pointwise_band.upper).unbind(),
        sim_lower: PyArray1::from_vec(py, bres.simultaneous_band.lower).unbind(),
        sim_upper: PyArray1::from_vec(py, bres.simultaneous_band.upper).unbind(),
        crit_pointwise: PyArray1::from_vec(py, bres.crit_pointwise).unbind(),
        crit_simultaneous: bres.crit_simultaneous,
        joint_p_value: bres.joint_p_value,
    })
}

// ---------------------------------------------------------------------------
// 5. Panel Omitted Variable Bias (OVB) Sensitivity Bounds
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (plpr_result, clusters, r2_y, r2_d, theta_null, alpha))]
pub fn ovb_sensitivity_plpr_py<'py>(
    py: Python<'py>,
    plpr_result: &PyPlprResult,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    r2_y: f64,
    r2_d: f64,
    theta_null: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;
    let y_tilde = &plpr_result.y_tilde_vec;
    let d_tilde = &plpr_result.d_tilde_vec;

    let cfg = SensitivityConfig {
        r2_y,
        r2_d,
        theta_null,
        alpha,
        vce: CgmConfig::default(),
    };

    let sens = py
        .allow_threads(|| compute_ovb_sensitivity(y_tilde, d_tilde, &cluster_slices, &cfg))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("theta_short", sens.theta_short)?;
    out.set_item("se_short", sens.se_short)?;
    out.set_item("sensitivity_scale", sens.sensitivity_scale)?;
    out.set_item("max_bias", sens.max_bias)?;
    out.set_item("bound_lower", sens.bound_lower)?;
    out.set_item("bound_upper", sens.bound_upper)?;
    out.set_item("se_lower", sens.se_lower)?;
    out.set_item("se_upper", sens.se_upper)?;
    out.set_item("ci_lower", sens.ci_lower)?;
    out.set_item("ci_upper", sens.ci_upper)?;
    out.set_item("robustness_value", sens.robustness_value)?;
    out.set_item("robustness_value_alpha", sens.robustness_value_alpha)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (full_res, rest_res, clusters, mult_y = 1.0, mult_d = 1.0, theta_null = 0.0, alpha = 0.05))]
#[allow(clippy::too_many_arguments)]
pub fn ovb_sensitivity_benchmark_py<'py>(
    py: Python<'py>,
    full_res: &PyPlprResult,
    rest_res: &PyPlprResult,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    mult_y: f64,
    mult_d: f64,
    theta_null: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;
    let base_cfg = SensitivityConfig {
        theta_null,
        alpha,
        vce: CgmConfig::default(),
        ..Default::default()
    };
    let cal = py
        .allow_threads(|| {
            benchmark_from_restricted_residuals(
                &full_res.y_tilde_vec,
                &full_res.d_tilde_vec,
                &rest_res.y_tilde_vec,
                &rest_res.d_tilde_vec,
                &cluster_slices,
                mult_y,
                mult_d,
                &base_cfg,
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let s = &cal.sensitivity;
    let out = PyDict::new(py);
    out.set_item("theta_short", s.theta_short)?;
    out.set_item("se_short", s.se_short)?;
    out.set_item("sensitivity_scale", s.sensitivity_scale)?;
    out.set_item("max_bias", s.max_bias)?;
    out.set_item("bound_lower", s.bound_lower)?;
    out.set_item("bound_upper", s.bound_upper)?;
    out.set_item("se_lower", s.se_lower)?;
    out.set_item("se_upper", s.se_upper)?;
    out.set_item("ci_lower", s.ci_lower)?;
    out.set_item("ci_upper", s.ci_upper)?;
    out.set_item("robustness_value", s.robustness_value)?;
    out.set_item("robustness_value_alpha", s.robustness_value_alpha)?;
    out.set_item("bench_r2_y", cal.bench_r2_y)?;
    out.set_item("bench_r2_d", cal.bench_r2_d)?;
    out.set_item("calibrated_r2_y", cal.calibrated_r2_y)?;
    out.set_item("calibrated_r2_d", cal.calibrated_r2_d)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (plpr_result, clusters, grid_y, grid_d, theta_null = 0.0, alpha = 0.05))]
pub fn ovb_sensitivity_contour_py<'py>(
    py: Python<'py>,
    plpr_result: &PyPlprResult,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    grid_y: PyReadonlyArray1<'py, f64>,
    grid_d: PyReadonlyArray1<'py, f64>,
    theta_null: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;
    let gy = contiguous_f64(&grid_y, "grid_y")?;
    let gd = contiguous_f64(&grid_d, "grid_d")?;
    let base_cfg = SensitivityConfig {
        theta_null,
        alpha,
        vce: CgmConfig::default(),
        ..Default::default()
    };
    let pts = py
        .allow_threads(|| {
            sensitivity_contour_grid(
                &plpr_result.y_tilde_vec,
                &plpr_result.d_tilde_vec,
                &cluster_slices,
                gy,
                gd,
                &base_cfg,
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let mut mat = Mat::<f64>::zeros(pts.len(), 7);
    for (r, p) in pts.iter().enumerate() {
        mat[(r, 0)] = p.r2_y;
        mat[(r, 1)] = p.r2_d;
        mat[(r, 2)] = p.max_bias;
        mat[(r, 3)] = p.bound_lower;
        mat[(r, 4)] = p.bound_upper;
        mat[(r, 5)] = p.ci_lower;
        mat[(r, 6)] = p.ci_upper;
    }
    Ok(mat_to_pyarray2(py, &mat))
}

// ---------------------------------------------------------------------------
// 5b. PLPIV, IRM & Staggered DiD Estimators
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (y, d, x, z, unit_id, time_id, fe_groups, clusters, ml_y, ml_d, ml_z, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_plpiv_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    z: PyReadonlyArray2<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    fe_groups: Vec<PyReadonlyArray1<'py, u32>>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_y: Option<Py<PyAny>>,
    ml_d: Option<Py<PyAny>>,
    ml_z: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyPlpivResult> {
    let y_sl = contiguous_f64(&y, "y")?;
    let d_sl = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let z_view = pyarray2_as_matref(&z)?;
    let u_sl = contiguous_u32(&unit_id, "unit_id")?;
    let t_sl = contiguous_u32(&time_id, "time_id")?;
    let fe_sl = collect_u32_slices(&fe_groups, "fe_groups")?;
    let cl_sl = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_sl,
        d: d_sl,
        x: x_view,
        z: Some(z_view),
        unit_id: u_sl,
        time_id: t_sl,
        fe_groups: fe_sl,
        clusters: cl_sl.clone(),
    };

    let fe_raw: String = get_opt(config, "fe_strategy", "within".to_string())?;
    let resamp_raw: String = get_opt(config, "resampling", "two_way_kfold".to_string())?;
    let k_unit: usize = get_opt(config, "k_unit", 5usize)?;
    let k_time: usize = get_opt(config, "k_time", 5usize)?;
    let embargo: usize = get_opt(config, "embargo", 0usize)?;
    let n_reps: usize = get_opt(config, "n_reps", 1usize)?.max(1);
    let null_theta: f64 = get_opt(config, "null_theta", 0.0f64)?;
    let seed: u64 = get_opt(config, "seed", 42u64)?;

    let ly_kind: String = get_opt(config, "learner_y_kind", "rust_elasticnet".to_string())?;
    let ld_kind: String = get_opt(config, "learner_d_kind", "rust_elasticnet".to_string())?;
    let lz_kind: String = get_opt(config, "learner_z_kind", "rust_elasticnet".to_string())?;
    let enet_y = get_opt_dict(config, "enet_y")?;
    let enet_d = get_opt_dict(config, "enet_d")?;
    let enet_z = get_opt_dict(config, "enet_z")?;

    let l_y = resolve_hybrid_py_learner(
        &ly_kind,
        enet_y.as_ref(),
        ml_y,
        seed.wrapping_add(11),
        "ml_y",
    )?;
    let l_d = resolve_hybrid_py_learner(
        &ld_kind,
        enet_d.as_ref(),
        ml_d,
        seed.wrapping_add(29),
        "ml_d",
    )?;
    let l_z = resolve_hybrid_py_learner(
        &lz_kind,
        enet_z.as_ref(),
        ml_z,
        seed.wrapping_add(47),
        "ml_z",
    )?;

    let cfg = PlpivConfig {
        fe_strategy: parse_fe_strategy_py(&fe_raw)?,
        resampling: parse_resampling_py(&resamp_raw, k_unit, k_time, embargo)?,
        n_reps,
        null_theta,
        seed,
        ..Default::default()
    };

    let res = if l_y.is_thread_safe() && l_d.is_thread_safe() && l_z.is_thread_safe() {
        py.allow_threads(|| fit_plpiv_parallel(&panel, z_view, &l_y, &l_d, &l_z, &cl_sl, &cfg))
    } else {
        fit_plpiv_sequential(&panel, z_view, &l_y, &l_d, &l_z, &cl_sl, &cfg)
    }
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    Ok(PyPlpivResult {
        theta: res.theta,
        se: res.se,
        t_stat: res.t_stat,
        p_value: res.p_value,
        first_stage_f: res.first_stage_f,
        ar_chi2: res.anderson_rubin.chi2_stat,
        ar_df: res.anderson_rubin.df,
        ar_p_value: res.anderson_rubin.p_value,
        n_instruments: res.n_instruments,
        n_obs: res.n_obs,
        min_clusters: res.min_clusters,
        y_tilde: PyArray1::from_vec(py, res.y_tilde).unbind(),
        d_tilde: PyArray1::from_vec(py, res.d_tilde).unbind(),
        scores: PyArray1::from_vec(py, res.scores).unbind(),
        jacobian: res.jacobian,
    })
}

#[pyfunction]
#[pyo3(signature = (y, d, x, unit_id, time_id, clusters, ml_g0, ml_g1, ml_m, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_irm_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_g0: Option<Py<PyAny>>,
    ml_g1: Option<Py<PyAny>>,
    ml_m: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyIrmResult> {
    let y_sl = contiguous_f64(&y, "y")?;
    let d_sl = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let u_sl = contiguous_u32(&unit_id, "unit_id")?;
    let t_sl = contiguous_u32(&time_id, "time_id")?;
    let cl_sl = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_sl,
        d: d_sl,
        x: x_view,
        z: None,
        unit_id: u_sl,
        time_id: t_sl,
        fe_groups: vec![],
        clusters: cl_sl,
    };

    let fe_raw: String = get_opt(config, "fe_strategy", "cre".to_string())?;
    let estimand_raw: String = get_opt(config, "estimand", "ate".to_string())?;
    let resamp_raw: String = get_opt(config, "resampling", "unit_kfold".to_string())?;
    let k_unit: usize = get_opt(config, "k_unit", 5usize)?;
    let k_time: usize = get_opt(config, "k_time", 5usize)?;
    let embargo: usize = get_opt(config, "embargo", 0usize)?;
    let n_reps: usize = get_opt(config, "n_reps", 1usize)?.max(1);
    let trimming: f64 = get_opt(config, "trimming_threshold", 0.01f64)?;
    let normalize_ipw: bool = get_opt(config, "normalize_ipw", true)?;
    let seed: u64 = get_opt(config, "seed", 42u64)?;

    let lg0_kind: String = get_opt(config, "learner_g0_kind", "rust_gbdt".to_string())?;
    let lg1_kind: String = get_opt(config, "learner_g1_kind", "rust_gbdt".to_string())?;
    let lm_kind: String = get_opt(config, "learner_m_kind", "rust_elasticnet".to_string())?;
    let enet_g0 = get_opt_dict(config, "enet_g0")?;
    let enet_g1 = get_opt_dict(config, "enet_g1")?;
    let enet_m = get_opt_dict(config, "enet_m")?;

    let l_g0 = resolve_hybrid_py_learner(
        &lg0_kind,
        enet_g0.as_ref(),
        ml_g0,
        seed.wrapping_add(11),
        "ml_g0",
    )?;
    let l_g1 = resolve_hybrid_py_learner(
        &lg1_kind,
        enet_g1.as_ref(),
        ml_g1,
        seed.wrapping_add(23),
        "ml_g1",
    )?;
    let l_m = resolve_hybrid_py_learner(
        &lm_kind,
        enet_m.as_ref(),
        ml_m,
        seed.wrapping_add(37),
        "ml_m",
    )?;

    let fe_strategy = match fe_raw.as_str() {
        "none" => IrmFeStrategy::None,
        "cre" | "cre_twoway" => IrmFeStrategy::Cre,
        other => {
            return Err(PyValueError::new_err(format!(
                "IRM only supports 'cre' or 'none', got '{other}'."
            )))
        }
    };
    let estimand = match estimand_raw.as_str() {
        "ate" => IrmEstimand::Ate,
        "att" => IrmEstimand::Att,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown IRM estimand '{other}'; expected 'ate' or 'att'."
            )))
        }
    };

    let cfg = IrmConfig {
        fe_strategy,
        estimand,
        resampling: parse_resampling_py(&resamp_raw, k_unit, k_time, embargo)?,
        n_reps,
        trimming_threshold: trimming,
        normalize_ipw,
        seed,
        ..Default::default()
    };

    let res = if l_g0.is_thread_safe() && l_g1.is_thread_safe() && l_m.is_thread_safe() {
        py.allow_threads(|| fit_irm_parallel(&panel, &l_g0, &l_g1, &l_m, &cfg))
    } else {
        fit_irm_sequential(&panel, &l_g0, &l_g1, &l_m, &cfg)
    }
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    Ok(PyIrmResult {
        theta: res.theta,
        se: res.se,
        t_stat: res.t_stat,
        p_value: res.p_value,
        n_obs: res.n_obs,
        min_clusters: res.min_clusters,
        pseudo_outcomes: PyArray1::from_vec(py, res.pseudo_outcomes).unbind(),
        scores: PyArray1::from_vec(py, res.scores).unbind(),
        jacobian: res.jacobian,
        min_propensity: res.propensity_audit.min_propensity,
        max_propensity: res.propensity_audit.max_propensity,
        trimmed_low: res.propensity_audit.trimmed_low,
        trimmed_high: res.propensity_audit.trimmed_high,
        brier_score: res.propensity_audit.brier_score,
    })
}

#[pyfunction]
#[pyo3(signature = (y, d, x, unit_id, time_id, cohort_id, clusters, ml_m, ml_p, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_staggered_did_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    cohort_id: PyReadonlyArray1<'py, u32>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_m: Option<Py<PyAny>>,
    ml_p: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyStaggeredDidResult> {
    let y_sl = contiguous_f64(&y, "y")?;
    let d_sl = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let u_sl = contiguous_u32(&unit_id, "unit_id")?;
    let t_sl = contiguous_u32(&time_id, "time_id")?;
    let g_sl = contiguous_u32(&cohort_id, "cohort_id")?;
    let cl_sl = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_sl,
        d: d_sl,
        x: x_view,
        z: None,
        unit_id: u_sl,
        time_id: t_sl,
        fe_groups: vec![],
        clusters: cl_sl,
    };

    let ctrl_raw: String = get_opt(config, "control_group", "not_yet_treated".to_string())?;
    let min_e: isize = get_opt(config, "min_event_time", -4isize)?;
    let max_e: isize = get_opt(config, "max_event_time", 6isize)?;
    let base_lag: usize = get_opt(config, "base_period_lag", 1usize)?;
    let trimming: f64 = get_opt(config, "trimming_threshold", 0.01f64)?;
    let k_folds: usize = get_opt(config, "k_unit_folds", 4usize)?;
    let n_boot: usize = get_opt(config, "n_boot", 1000usize)?.max(10);
    let weights_raw: String = get_opt(config, "weights", "mammen".to_string())?;
    let alpha: f64 = get_opt(config, "alpha", 0.05f64)?;
    let seed: u64 = get_opt(config, "seed", 42u64)?;

    let lm_kind: String = get_opt(config, "learner_m_kind", "rust_elasticnet".to_string())?;
    let lp_kind: String = get_opt(config, "learner_p_kind", "rust_elasticnet".to_string())?;
    let enet_m = get_opt_dict(config, "enet_m")?;
    let enet_p = get_opt_dict(config, "enet_p")?;
    let l_m = resolve_hybrid_py_learner(
        &lm_kind,
        enet_m.as_ref(),
        ml_m,
        seed.wrapping_add(11),
        "ml_m",
    )?;
    let l_p = resolve_hybrid_py_learner(
        &lp_kind,
        enet_p.as_ref(),
        ml_p,
        seed.wrapping_add(29),
        "ml_p",
    )?;

    let control_group = match ctrl_raw.as_str() {
        "never_treated" => ControlGroup::NeverTreated,
        "not_yet_treated" => ControlGroup::NotYetTreated,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown control_group '{other}'."
            )))
        }
    };

    let cfg = StaggeredDidConfig {
        control_group,
        min_event_time: min_e,
        max_event_time: max_e,
        base_period_lag: base_lag,
        trimming_threshold: trimming,
        k_unit_folds: k_folds,
        bootstrap: WildBootstrapConfig {
            n_boot,
            weight: parse_wild_weight_py(&weights_raw)?,
            alpha,
            finite_sample_scale: true,
            seed: seed.wrapping_add(101),
        },
        seed,
        ..Default::default()
    };

    let res = if l_m.is_thread_safe() && l_p.is_thread_safe() {
        py.allow_threads(|| fit_staggered_did_parallel(&panel, g_sl, &l_m, &l_p, &cfg))
    } else {
        fit_staggered_did_sequential(&panel, g_sl, &l_m, &l_p, &cfg)
    }
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    Ok(PyStaggeredDidResult {
        overall_att: res.overall_att,
        overall_se: res.overall_se,
        pretrend_p_value: res.pretrend_p_value,
        event_times: res.event_study.iter().map(|e| e.event_time).collect(),
        event_att: res.event_study.iter().map(|e| e.att).collect(),
        event_se: res.event_study.iter().map(|e| e.se).collect(),
        pt_lower: res.event_study.iter().map(|e| e.pt_lower).collect(),
        pt_upper: res.event_study.iter().map(|e| e.pt_upper).collect(),
        sim_lower: res.event_study.iter().map(|e| e.sim_lower).collect(),
        sim_upper: res.event_study.iter().map(|e| e.sim_upper).collect(),
        sim_crit: res.bootstrap.crit_simultaneous,
        n_obs: res.n_obs,
        n_units: res.n_units,
    })
}

#[pyfunction]
#[pyo3(signature = (y, d, x, unit_id, time_id, clusters, ml_y, ml_d, ml_z, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_abdml_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_y: Option<Py<PyAny>>,
    ml_d: Option<Py<PyAny>>,
    ml_z: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyAbDmlResult> {
    let y_sl = contiguous_f64(&y, "y")?;
    let d_sl = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let u_sl = contiguous_u32(&unit_id, "unit_id")?;
    let t_sl = contiguous_u32(&time_id, "time_id")?;
    let cl_sl = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_sl,
        d: d_sl,
        x: x_view,
        z: None,
        unit_id: u_sl,
        time_id: t_sl,
        fe_groups: vec![],
        clusters: cl_sl,
    };

    let n_lags: usize = get_opt(config, "n_lags", 1usize)?;
    let include_lagged_y: bool = get_opt(config, "include_lagged_y", false)?;
    let absorb_time_fe: bool = get_opt(config, "absorb_time_fe", true)?;
    let k_unit_folds: usize = get_opt(config, "k_unit_folds", 5usize)?;
    let n_reps: usize = get_opt(config, "n_reps", 1usize)?.max(1);
    let null_theta: f64 = get_opt(config, "null_theta", 0.0f64)?;
    let seed: u64 = get_opt(config, "seed", 42u64)?;

    let ly_kind: String = get_opt(config, "learner_y_kind", "rust_elasticnet".to_string())?;
    let ld_kind: String = get_opt(config, "learner_d_kind", "rust_elasticnet".to_string())?;
    let lz_kind: String = get_opt(config, "learner_z_kind", "rust_elasticnet".to_string())?;
    let enet_y = get_opt_dict(config, "enet_y")?;
    let enet_d = get_opt_dict(config, "enet_d")?;
    let enet_z = get_opt_dict(config, "enet_z")?;

    let l_y = resolve_hybrid_py_learner(
        &ly_kind,
        enet_y.as_ref(),
        ml_y,
        seed.wrapping_add(11),
        "ml_y",
    )?;
    let l_d = resolve_hybrid_py_learner(
        &ld_kind,
        enet_d.as_ref(),
        ml_d,
        seed.wrapping_add(29),
        "ml_d",
    )?;
    let l_z = resolve_hybrid_py_learner(
        &lz_kind,
        enet_z.as_ref(),
        ml_z,
        seed.wrapping_add(47),
        "ml_z",
    )?;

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

    let res = if l_y.is_thread_safe() && l_d.is_thread_safe() && l_z.is_thread_safe() {
        py.allow_threads(|| fit_abdml_parallel(&panel, &l_y, &l_d, &l_z, &cfg))
    } else {
        fit_abdml_sequential(&panel, &l_y, &l_d, &l_z, &cfg)
    }
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    Ok(PyAbDmlResult {
        theta: res.theta,
        se: res.se,
        t_stat: res.t_stat,
        p_value: res.p_value,
        first_stage_f: res.first_stage_f,
        ar_chi2: res.ar_chi2,
        ar_p_value: res.ar_p_value,
        n_obs: res.n_obs,
        n_instruments: res.n_instruments,
        min_clusters: res.min_clusters,
        y_fod_tilde: PyArray1::from_vec(py, res.y_fod_tilde).unbind(),
        d_fod_tilde: PyArray1::from_vec(py, res.d_fod_tilde).unbind(),
        scores: PyArray1::from_vec(py, res.scores).unbind(),
        jacobian: res.jacobian,
    })
}

#[pyfunction]
#[pyo3(signature = (y, d, x, unit_id, time_id, fe_groups, clusters, ml_y, ml_d, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_ppml_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    fe_groups: Vec<PyReadonlyArray1<'py, u32>>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_y: Option<Py<PyAny>>,
    ml_d: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyPpmlResult> {
    let y_sl = contiguous_f64(&y, "y")?;
    let d_sl = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let u_sl = contiguous_u32(&unit_id, "unit_id")?;
    let t_sl = contiguous_u32(&time_id, "time_id")?;
    let fe_sl = collect_u32_slices(&fe_groups, "fe_groups")?;
    let cl_sl = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_sl,
        d: d_sl,
        x: x_view,
        z: None,
        unit_id: u_sl,
        time_id: t_sl,
        fe_groups: fe_sl,
        clusters: cl_sl,
    };

    let resamp_raw: String = get_opt(config, "resampling", "unit_kfold".to_string())?;
    let k_unit: usize = get_opt(config, "k_unit", 5usize)?;
    let k_time: usize = get_opt(config, "k_time", 5usize)?;
    let embargo: usize = get_opt(config, "embargo", 0usize)?;
    let n_reps: usize = get_opt(config, "n_reps", 1usize)?.max(1);
    let seed: u64 = get_opt(config, "seed", 42u64)?;
    let ly_kind: String = get_opt(config, "learner_y_kind", "rust_elasticnet".to_string())?;
    let ld_kind: String = get_opt(config, "learner_d_kind", "rust_elasticnet".to_string())?;
    let enet_y = get_opt_dict(config, "enet_y")?;
    let enet_d = get_opt_dict(config, "enet_d")?;
    let l_y = resolve_hybrid_py_learner(
        &ly_kind,
        enet_y.as_ref(),
        ml_y,
        seed.wrapping_add(11),
        "ml_y",
    )?;
    let l_d = resolve_hybrid_py_learner(
        &ld_kind,
        enet_d.as_ref(),
        ml_d,
        seed.wrapping_add(29),
        "ml_d",
    )?;

    let cfg = PpmlConfig {
        resampling: parse_resampling_py(&resamp_raw, k_unit, k_time, embargo)?,
        n_reps,
        seed,
        ..Default::default()
    };

    let res = if l_y.is_thread_safe() && l_d.is_thread_safe() {
        py.allow_threads(|| fit_ppml_parallel(&panel, &l_y, &l_d, &cfg))
    } else {
        fit_ppml_sequential(&panel, &l_y, &l_d, &cfg)
    }
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    Ok(PyPpmlResult {
        theta: res.theta,
        se: res.se,
        n_obs: res.n_obs,
        n_zeros: res.n_zeros,
        iterations: res.iterations,
        converged: res.converged,
        min_clusters: res.min_clusters,
        jacobian: res.jacobian,
        mu_hat: PyArray1::from_vec(py, res.mu_hat).unbind(),
        d_tilde: PyArray1::from_vec(py, res.d_tilde).unbind(),
        scores: PyArray1::from_vec(py, res.scores).unbind(),
    })
}

#[pyfunction]
#[pyo3(signature = (y, d, x, observed, unit_id, time_id, fe_groups, clusters, ml_y, ml_d, ml_s, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_ipcw_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    observed: PyReadonlyArray1<'py, u8>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    fe_groups: Vec<PyReadonlyArray1<'py, u32>>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_y: Option<Py<PyAny>>,
    ml_d: Option<Py<PyAny>>,
    ml_s: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyIpcwResult> {
    let y_sl = contiguous_f64(&y, "y")?;
    let d_sl = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let obs_sl = observed
        .as_slice()
        .map_err(|_| PyValueError::new_err("'observed' must be contiguous u8."))?;
    let u_sl = contiguous_u32(&unit_id, "unit_id")?;
    let t_sl = contiguous_u32(&time_id, "time_id")?;
    let fe_sl = collect_u32_slices(&fe_groups, "fe_groups")?;
    let cl_sl = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_sl,
        d: d_sl,
        x: x_view,
        z: None,
        unit_id: u_sl,
        time_id: t_sl,
        fe_groups: fe_sl,
        clusters: cl_sl,
    };

    let fe_raw: String = get_opt(config, "fe_strategy", "cre".to_string())?;
    let resamp_raw: String = get_opt(config, "resampling", "unit_kfold".to_string())?;
    let k_unit: usize = get_opt(config, "k_unit", 5usize)?;
    let k_time: usize = get_opt(config, "k_time", 5usize)?;
    let embargo: usize = get_opt(config, "embargo", 0usize)?;
    let trimming: f64 = get_opt(config, "trimming_threshold", 0.05f64)?;
    let n_reps: usize = get_opt(config, "n_reps", 1usize)?.max(1);
    let seed: u64 = get_opt(config, "seed", 42u64)?;
    let ly_kind: String = get_opt(config, "learner_y_kind", "rust_elasticnet".to_string())?;
    let ld_kind: String = get_opt(config, "learner_d_kind", "rust_elasticnet".to_string())?;
    let ls_kind: String = get_opt(config, "learner_s_kind", "rust_gbdt".to_string())?;
    let enet_y = get_opt_dict(config, "enet_y")?;
    let enet_d = get_opt_dict(config, "enet_d")?;
    let enet_s = get_opt_dict(config, "enet_s")?;
    let l_y = resolve_hybrid_py_learner(
        &ly_kind,
        enet_y.as_ref(),
        ml_y,
        seed.wrapping_add(11),
        "ml_y",
    )?;
    let l_d = resolve_hybrid_py_learner(
        &ld_kind,
        enet_d.as_ref(),
        ml_d,
        seed.wrapping_add(29),
        "ml_d",
    )?;
    let l_s = resolve_hybrid_py_learner(
        &ls_kind,
        enet_s.as_ref(),
        ml_s,
        seed.wrapping_add(43),
        "ml_s",
    )?;

    let cfg = IpcwConfig {
        fe_strategy: parse_fe_strategy_py(&fe_raw)?,
        resampling: parse_resampling_py(&resamp_raw, k_unit, k_time, embargo)?,
        trimming_threshold: trimming,
        n_reps,
        seed,
        ..Default::default()
    };

    let res = if l_y.is_thread_safe() && l_d.is_thread_safe() && l_s.is_thread_safe() {
        py.allow_threads(|| fit_ipcw_parallel(&panel, obs_sl, &l_y, &l_d, &l_s, &cfg))
    } else {
        fit_ipcw_sequential(&panel, obs_sl, &l_y, &l_d, &l_s, &cfg)
    }
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    Ok(PyIpcwResult {
        theta: res.theta,
        se: res.se,
        n_total: res.n_total,
        n_observed: res.n_observed,
        attrition_rate: res.attrition_rate,
        effective_sample_size: res.effective_sample_size,
        min_propensity: res.min_propensity,
        min_clusters: res.min_clusters,
        jacobian: res.jacobian,
        weights: PyArray1::from_vec(py, res.weights).unbind(),
        scores: PyArray1::from_vec(py, res.scores).unbind(),
    })
}

#[pyfunction]
#[pyo3(signature = (gamma, actions, unit_cost, clusters))]
pub fn evaluate_policy_value_py<'py>(
    py: Python<'py>,
    gamma: PyReadonlyArray1<'py, f64>,
    actions: PyReadonlyArray1<'py, u8>,
    unit_cost: f64,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
) -> PyResult<PyPolicyValueResult> {
    let g_sl = contiguous_f64(&gamma, "gamma")?;
    let a_sl = actions
        .as_slice()
        .map_err(|_| PyValueError::new_err("'actions' must be contiguous u8."))?;
    let cl_sl = collect_u32_slices(&clusters, "clusters")?;
    let res = py
        .allow_threads(|| {
            evaluate_policy_value(g_sl, a_sl, unit_cost, &cl_sl, &CgmConfig::default())
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyPolicyValueResult {
        value: res.value,
        se: res.se,
        ci_lower: res.ci_lower,
        ci_upper: res.ci_upper,
        treated_share: res.treated_share,
        always_treat_value: res.always_treat_value,
        gain_over_always_treat: res.gain_over_always_treat,
        n_obs: res.n_obs,
        min_clusters: res.min_clusters,
        qini_shares: res.qini_shares,
        qini_gains: res.qini_gains,
    })
}

#[pyfunction]
#[pyo3(signature = (gamma, moderators, moderator_names, clusters, depth = 2, unit_cost = 0.0, min_leaf_share = 0.10, n_thresholds = 12))]
#[allow(clippy::too_many_arguments)]
pub fn fit_policy_tree_py<'py>(
    py: Python<'py>,
    gamma: PyReadonlyArray1<'py, f64>,
    moderators: PyReadonlyArray2<'py, f64>,
    moderator_names: Vec<String>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    depth: usize,
    unit_cost: f64,
    min_leaf_share: f64,
    n_thresholds: usize,
) -> PyResult<PyPolicyTreeResult> {
    let g_sl = contiguous_f64(&gamma, "gamma")?;
    let mod_ref = pyarray2_as_matref(&moderators)?;
    let cl_sl = collect_u32_slices(&clusters, "clusters")?;
    let cfg = PolicyTreeConfig {
        depth,
        unit_cost,
        min_leaf_share,
        n_thresholds,
        vce: CgmConfig::default(),
    };
    let res = py
        .allow_threads(|| fit_policy_tree(g_sl, mod_ref, &moderator_names, &cl_sl, &cfg))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyPolicyTreeResult {
        depth: res.depth,
        policy_value: res.policy_value,
        policy_se: res.policy_se,
        always_treat_value: res.always_treat_value,
        gain_over_always_treat: res.gain_over_always_treat,
        treated_share: res.treated_share,
        root_feature: res.root_feature,
        root_threshold: res.root_threshold,
        left_feature: res.left_feature,
        left_threshold: res.left_threshold,
        right_feature: res.right_feature,
        right_threshold: res.right_threshold,
        leaf_actions: res.leaf_actions,
        leaf_counts: res.leaf_counts,
        leaf_means: res.leaf_means,
        actions: res.actions,
        rules: res.rules,
        n_obs: res.n_obs,
        min_clusters: res.min_clusters,
    })
}

#[pyfunction]
#[pyo3(signature = (plpr_result, lat, lon, time_id = None, cutoff_km = 250.0, df_absorbed = 1))]
pub fn conley_vce_plpr_py<'py>(
    py: Python<'py>,
    plpr_result: &PyPlprResult,
    lat: PyReadonlyArray1<'py, f64>,
    lon: PyReadonlyArray1<'py, f64>,
    time_id: Option<PyReadonlyArray1<'py, u32>>,
    cutoff_km: f64,
    df_absorbed: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let lat_sl = contiguous_f64(&lat, "lat")?;
    let lon_sl = contiguous_f64(&lon, "lon")?;
    let time_sl = match &time_id {
        Some(t) => Some(contiguous_u32(t, "time_id")?),
        None => None,
    };
    let scores = &plpr_result.scores_vec;
    let n = scores.len();
    let jac = plpr_result.jacobian;
    let cfg = ConleyConfig {
        cutoff_km,
        df_absorbed,
        enforce_psd: true,
    };

    let res = py
        .allow_threads(|| {
            let mut s_mat = Mat::<f64>::zeros(n, 1);
            for i in 0..n {
                s_mat[(i, 0)] = scores[i];
            }
            let mut j_mat = Mat::<f64>::zeros(1, 1);
            j_mat[(0, 0)] = jac;
            compute_conley_vce(
                s_mat.as_ref(),
                j_mat.as_ref(),
                lat_sl,
                lon_sl,
                time_sl,
                &cfg,
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("se", res.se[0])?;
    out.set_item("active_pairs", res.active_pairs)?;
    out.set_item("psd_adjusted", res.psd_adjusted)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (plpr_result, origin_id, dest_id, df_absorbed = 1))]
pub fn dyadic_vce_plpr_py<'py>(
    py: Python<'py>,
    plpr_result: &PyPlprResult,
    origin_id: PyReadonlyArray1<'py, u32>,
    dest_id: PyReadonlyArray1<'py, u32>,
    df_absorbed: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let orig_sl = contiguous_u32(&origin_id, "origin_id")?;
    let dest_sl = contiguous_u32(&dest_id, "dest_id")?;
    let scores = &plpr_result.scores_vec;
    let n = scores.len();
    let jac = plpr_result.jacobian;

    let res = py
        .allow_threads(|| {
            let mut s_mat = Mat::<f64>::zeros(n, 1);
            for i in 0..n {
                s_mat[(i, 0)] = scores[i];
            }
            let mut j_mat = Mat::<f64>::zeros(1, 1);
            j_mat[(0, 0)] = jac;
            compute_dyadic_vce(
                s_mat.as_ref(),
                j_mat.as_ref(),
                orig_sl,
                dest_sl,
                df_absorbed,
                true,
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("se", res.se[0])?;
    out.set_item("active_pairs", res.active_pairs)?;
    out.set_item("psd_adjusted", res.psd_adjusted)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 6. Panel Orthogonalization, AR(1) & Parallel Pesaran CD Diagnostics
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (plpr_result, y, d, unit_id, time_id, seed = 42, max_cd_units = 1500, min_overlap = 4, z_threshold = 2.58))]
#[allow(clippy::too_many_arguments)]
pub fn diagnostics_plpr_py<'py>(
    py: Python<'py>,
    plpr_result: &PyPlprResult,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    seed: u64,
    max_cd_units: usize,
    min_overlap: usize,
    z_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let y_slice = contiguous_f64(&y, "y")?;
    let d_slice = contiguous_f64(&d, "d")?;
    let unit_slice = contiguous_u32(&unit_id, "unit_id")?;
    let time_slice = contiguous_u32(&time_id, "time_id")?;

    let y_tilde = &plpr_result.y_tilde_vec;
    let d_tilde = &plpr_result.d_tilde_vec;
    let theta = plpr_result.theta;

    let cfg = DiagnosticsConfig {
        max_cd_units: max_cd_units.max(2),
        min_overlap_periods: min_overlap.max(2),
        alert_z_threshold: z_threshold,
        seed,
    };

    let diag = py
        .allow_threads(|| {
            let y_hat: Vec<f64> = y_slice
                .iter()
                .zip(y_tilde)
                .map(|(&yv, &yt)| yv - yt)
                .collect();
            let d_hat: Vec<f64> = d_slice
                .iter()
                .zip(d_tilde)
                .map(|(&dv, &dt)| dv - dt)
                .collect();
            run_panel_diagnostics(
                y_slice, d_slice, &y_hat, &d_hat, theta, unit_slice, time_slice, &cfg,
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let fit_d = PyDict::new(py);
    fit_d.set_item("r2_y", diag.fit.r2_y)?;
    fit_d.set_item("rmse_y", diag.fit.rmse_y)?;
    fit_d.set_item("r2_d", diag.fit.r2_d)?;
    fit_d.set_item("rmse_d", diag.fit.rmse_d)?;
    fit_d.set_item(
        "remaining_d_variance_share",
        diag.fit.remaining_d_variance_share,
    )?;
    fit_d.set_item("max_treatment_leverage", diag.fit.max_treatment_leverage)?;

    let orth_d = PyDict::new(py);
    orth_d.set_item("corr_d_tilde_m_hat", diag.orthogonality.corr_d_tilde_m_hat)?;
    orth_d.set_item("t_stat_d_m_hat", diag.orthogonality.t_stat_d_m_hat)?;
    orth_d.set_item("corr_d_tilde_l_hat", diag.orthogonality.corr_d_tilde_l_hat)?;
    orth_d.set_item("t_stat_d_l_hat", diag.orthogonality.t_stat_d_l_hat)?;

    let ar1_d = PyDict::new(py);
    ar1_d.set_item("ar1_coef", diag.ar1_treatment.ar1_coef)?;
    ar1_d.set_item("t_stat", diag.ar1_treatment.t_stat)?;
    ar1_d.set_item("n_pairs", diag.ar1_treatment.n_pairs)?;

    let ar1_e = PyDict::new(py);
    ar1_e.set_item("ar1_coef", diag.ar1_outcome_eps.ar1_coef)?;
    ar1_e.set_item("t_stat", diag.ar1_outcome_eps.t_stat)?;
    ar1_e.set_item("n_pairs", diag.ar1_outcome_eps.n_pairs)?;

    let cd_d = PyDict::new(py);
    cd_d.set_item("mean_pair_corr", diag.cd_treatment.mean_pair_corr)?;
    cd_d.set_item("cd_stat", diag.cd_treatment.cd_stat)?;
    cd_d.set_item("p_value", diag.cd_treatment.p_value)?;
    cd_d.set_item("n_pairs", diag.cd_treatment.n_pairs)?;

    let cd_e = PyDict::new(py);
    cd_e.set_item("mean_pair_corr", diag.cd_outcome_eps.mean_pair_corr)?;
    cd_e.set_item("cd_stat", diag.cd_outcome_eps.cd_stat)?;
    cd_e.set_item("p_value", diag.cd_outcome_eps.p_value)?;
    cd_e.set_item("n_pairs", diag.cd_outcome_eps.n_pairs)?;

    let out = PyDict::new(py);
    out.set_item("fit", fit_d)?;
    out.set_item("orthogonality", orth_d)?;
    out.set_item("ar1_treatment", ar1_d)?;
    out.set_item("ar1_outcome_eps", ar1_e)?;
    out.set_item("cd_treatment", cd_d)?;
    out.set_item("cd_outcome_eps", cd_e)?;
    out.set_item("recommendations", diag.recommendations)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Shared Marshaling, Parsing & HAC Helpers (reused by crate::cate)
// ---------------------------------------------------------------------------

fn contiguous_f64<'a, 'py>(arr: &'a PyReadonlyArray1<'py, f64>, name: &str) -> PyResult<&'a [f64]> {
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!("'{name}' must be a contiguous 1D float64 array."))
    })
}

fn contiguous_u32<'a, 'py>(arr: &'a PyReadonlyArray1<'py, u32>, name: &str) -> PyResult<&'a [u32]> {
    arr.as_slice().map_err(|_| {
        PyValueError::new_err(format!("'{name}' must be a contiguous 1D uint32 array."))
    })
}

fn collect_u32_slices<'a, 'py>(
    list: &'a [PyReadonlyArray1<'py, u32>],
    name: &str,
) -> PyResult<Vec<&'a [u32]>> {
    list.iter().map(|a| contiguous_u32(a, name)).collect()
}

/// Zero-copy strided MatRef view over a 2D NumPy float64 array (C- or Fortran-contiguous).
pub(crate) fn pyarray2_as_matref<'a, 'py>(
    arr: &'a PyReadonlyArray2<'py, f64>,
) -> PyResult<MatRef<'a, f64>> {
    let shape = arr.shape();
    let strides = arr.strides();
    let elem = std::mem::size_of::<f64>() as isize;
    if strides[0] % elem != 0 || strides[1] % elem != 0 {
        return Err(PyValueError::new_err(
            "2D float64 NumPy array strides must be element-aligned.",
        ));
    }
    Ok(unsafe {
        from_raw_parts::<f64, usize, usize>(
            arr.as_array().as_ptr(),
            shape[0],
            shape[1],
            strides[0] / elem,
            strides[1] / elem,
        )
    })
}

pub(crate) fn matref_to_pyarray2<'py>(
    py: Python<'py>,
    m: MatRef<'_, f64>,
) -> Bound<'py, PyArray2<f64>> {
    let (nrows, ncols) = (m.nrows(), m.ncols());
    let mut flat = Vec::with_capacity(nrows * ncols);
    for i in 0..nrows {
        for j in 0..ncols {
            flat.push(m[(i, j)]);
        }
    }
    PyArray1::from_vec(py, flat)
        .reshape((nrows, ncols))
        .expect("flat length matches (nrows, ncols)")
}

pub(crate) fn mat_to_pyarray2<'py>(py: Python<'py>, m: &Mat<f64>) -> Bound<'py, PyArray2<f64>> {
    matref_to_pyarray2(py, m.as_ref())
}

fn get_req<'py, T: FromPyObject<'py>>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("Missing required config key '{key}'.")))?
        .extract()
}

fn get_opt<'py, T: FromPyObject<'py>>(
    dict: &Bound<'py, PyDict>,
    key: &str,
    default: T,
) -> PyResult<T> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => v.extract(),
        _ => Ok(default),
    }
}

fn get_opt_dict<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.downcast_into::<PyDict>()?)),
        _ => Ok(None),
    }
}

pub(crate) fn build_enet_from_pydict(
    dict: Option<&Bound<'_, PyDict>>,
    seed: u64,
) -> PyResult<ElasticNetLearner> {
    let mut cfg = ElasticNetConfig {
        seed,
        ..Default::default()
    };
    if let Some(d) = dict {
        if let Some(v) = d.get_item("alpha")? {
            cfg.alpha = v.extract()?;
        }
        if let Some(v) = d.get_item("n_lambda")? {
            cfg.n_lambda = v.extract()?;
        }
        if let Some(v) = d.get_item("cv_folds")? {
            cfg.cv_folds = v.extract()?;
        }
        if let Some(v) = d.get_item("tol")? {
            cfg.tol = v.extract()?;
        }
        if let Some(v) = d.get_item("rule")? {
            let r: String = v.extract()?;
            cfg.rule = match r.as_str() {
                "min" => LambdaRule::Min,
                "1se" => LambdaRule::OneSe,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown ElasticNet rule '{other}'; expected 'min' or '1se'."
                    )));
                }
            };
        }
    }
    ElasticNetLearner::new(cfg).map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(crate) fn build_gbdt_from_pydict(
    dict: Option<&Bound<'_, PyDict>>,
    seed: u64,
) -> PyResult<GbdtLearner> {
    let mut cfg = GbdtConfig {
        seed,
        ..Default::default()
    };
    if let Some(d) = dict {
        if let Some(v) = d.get_item("n_estimators")? {
            cfg.n_estimators = v.extract()?;
        }
        if let Some(v) = d.get_item("max_depth")? {
            cfg.max_depth = v.extract()?;
        }
        if let Some(v) = d.get_item("learning_rate")? {
            cfg.learning_rate = v.extract()?;
        }
        if let Some(v) = d.get_item("min_samples_leaf")? {
            cfg.min_samples_leaf = v.extract()?;
        }
        if let Some(v) = d.get_item("l2_reg")? {
            cfg.l2_reg = v.extract()?;
        }
        if let Some(v) = d.get_item("n_bins")? {
            cfg.n_bins = v.extract()?;
        }
        if let Some(v) = d.get_item("subsample")? {
            cfg.subsample = v.extract()?;
        }
    }
    GbdtLearner::new(cfg).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn resolve_hybrid_py_learner(
    kind: &str,
    enet_dict: Option<&Bound<'_, PyDict>>,
    host_obj: Option<Py<PyAny>>,
    seed: u64,
    label: &str,
) -> PyResult<HybridPyLearner> {
    match kind {
        "rust_elasticnet" => Ok(HybridPyLearner::Native(build_enet_from_pydict(
            enet_dict, seed,
        )?)),
        "rust_gbdt" => Ok(HybridPyLearner::Gbdt(build_gbdt_from_pydict(
            enet_dict, seed,
        )?)),
        "host" => {
            let estimator = host_obj.ok_or_else(|| {
                PyValueError::new_err(format!(
                    "learner kind 'host' requires a non-None '{label}'."
                ))
            })?;
            Ok(HybridPyLearner::Host(PyEstimatorBridge { estimator }))
        }
        other => Err(PyValueError::new_err(format!(
            "Unknown learner kind '{other}' for '{label}'."
        ))),
    }
}

fn parse_fe_strategy_py(raw: &str) -> PyResult<FeStrategy> {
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
        other => Err(PyValueError::new_err(format!(
            "Unknown fe_strategy '{other}'."
        ))),
    }
}

pub(crate) fn parse_resampling_py(
    raw: &str,
    k_unit: usize,
    k_time: usize,
    embargo: usize,
) -> PyResult<ResamplingStrategy> {
    match raw {
        "unit_kfold" => Ok(ResamplingStrategy::UnitKFold { k_unit }),
        "block_time_kfold" => Ok(ResamplingStrategy::BlockTimeKFold { k_time, embargo }),
        "two_way_kfold" => Ok(ResamplingStrategy::TwoWayKFold {
            k_unit,
            k_time,
            embargo,
        }),
        other => Err(PyValueError::new_err(format!(
            "Unknown resampling scheme '{other}'."
        ))),
    }
}

pub(crate) fn parse_wild_weight_py(raw: &str) -> PyResult<WildWeight> {
    match raw {
        "mammen" => Ok(WildWeight::Mammen),
        "rademacher" => Ok(WildWeight::Rademacher),
        other => Err(PyValueError::new_err(format!(
            "Unknown weights '{other}'; expected 'mammen' or 'rademacher'."
        ))),
    }
}

fn parse_kernel_py(raw: &str) -> PyResult<KernelType> {
    match raw {
        "bartlett" => Ok(KernelType::Bartlett),
        "parzen" => Ok(KernelType::Parzen),
        other => Err(PyValueError::new_err(format!(
            "Unknown HAC kernel '{other}'; expected 'bartlett' or 'parzen'."
        ))),
    }
}

fn parse_hac_bandwidth_py(config: &Bound<'_, PyDict>) -> PyResult<BandwidthSelection> {
    let Some(val) = config.get_item("bandwidth")? else {
        return Ok(BandwidthSelection::NeweyWest94);
    };
    if val.is_none() {
        return Ok(BandwidthSelection::NeweyWest94);
    }
    if let Ok(fixed_lag) = val.extract::<usize>() {
        return Ok(BandwidthSelection::Fixed(fixed_lag));
    }
    let s: String = val.extract()?;
    match s.as_str() {
        "nw94" => Ok(BandwidthSelection::NeweyWest94),
        "andrews" => Ok(BandwidthSelection::AndrewsAr1),
        "auto" | "rule_of_thumb" => Ok(BandwidthSelection::RuleOfThumb),
        other => Err(PyValueError::new_err(format!(
            "Unknown HAC bandwidth '{other}'; pass an integer lag or 'nw94', 'andrews', 'auto'."
        ))),
    }
}

fn recompute_scalar_hac_se_py(
    scores: &[f64],
    jacobian: f64,
    unit_id: &[u32],
    time_id: &[u32],
    vce_type: &str,
    kernel: KernelType,
    bandwidth: BandwidthSelection,
) -> Result<(f64, usize), String> {
    let n = scores.len();
    let mut s_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        s_mat[(i, 0)] = scores[i];
    }
    let mut j_mat = Mat::<f64>::zeros(1, 1);
    j_mat[(0, 0)] = jacobian;

    let hac_cfg = HacConfig {
        kernel,
        bandwidth,
        ..Default::default()
    };

    let res = match vce_type {
        "driscoll_kraay" => {
            compute_driscoll_kraay_vce(s_mat.as_ref(), j_mat.as_ref(), time_id, &hac_cfg)
                .map_err(|e| e.to_string())?
        }
        "newey_west" => {
            compute_panel_newey_west_vce(s_mat.as_ref(), j_mat.as_ref(), unit_id, time_id, &hac_cfg)
                .map_err(|e| e.to_string())?
        }
        other => return Err(format!("Unsupported HAC vce '{other}'.")),
    };
    Ok((res.se[0], res.n_groups))
}

fn closest_rep_index(thetas: &[f64], target: f64) -> usize {
    thetas
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs()))
        .map_or(0, |(idx, _)| idx)
}

// ---------------------------------------------------------------------------
// Python Module Registration (paneldml._paneldml_rs)
// ---------------------------------------------------------------------------

#[pymodule]
fn _paneldml_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Result container classes
    m.add_class::<PyPlprResult>()?;
    m.add_class::<PyPlpivResult>()?;
    m.add_class::<PyIrmResult>()?;
    m.add_class::<PyStaggeredDidResult>()?;
    m.add_class::<PyAbDmlResult>()?;
    m.add_class::<PyPpmlResult>()?;
    m.add_class::<PyIpcwResult>()?;
    m.add_class::<PyPolicyValueResult>()?;
    m.add_class::<PyPolicyTreeResult>()?;
    m.add_class::<PyWildBootstrapResult>()?;
    m.add_class::<PyLpHorizonSummary>()?;
    m.add_class::<PyLpHorizonState>()?;
    m.add_class::<PyLpDmlResult>()?;
    m.add_class::<cate::PyModeratorBlpResult>()?;
    m.add_class::<cate::PyGatesResult>()?;

    // Core estimation, stacking, inference & diagnostic functions
    m.add_function(wrap_pyfunction!(fit_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_plpiv_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_irm_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_lpdml_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_staggered_did_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_abdml_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_ppml_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_ipcw_py, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_policy_value_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_policy_tree_py, m)?)?;
    m.add_function(wrap_pyfunction!(conley_vce_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(dyadic_vce_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(solve_superlearner_weights_py, m)?)?;
    m.add_function(wrap_pyfunction!(wild_bootstrap_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(ovb_sensitivity_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(ovb_sensitivity_benchmark_py, m)?)?;
    m.add_function(wrap_pyfunction!(ovb_sensitivity_contour_py, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(cate::estimate_moderator_blp_py, m)?)?;
    m.add_function(wrap_pyfunction!(cate::estimate_gates_py, m)?)?;
    Ok(())
}

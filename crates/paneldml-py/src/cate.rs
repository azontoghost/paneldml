// crates/paneldml-py/src/cate.rs
use crate::{
    build_enet_from_pydict, build_gbdt_from_pydict, mat_to_pyarray2, parse_resampling_py,
    parse_wild_weight_py, pyarray2_as_matref, PyEstimatorBridge,
};
use faer::Mat;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use paneldml_core::estimators::cate::{
    estimate_gates_parallel, estimate_gates_sequential, estimate_moderator_blp, CateBlpConfig,
    CateGatesConfig, CateSignal, GatesResult, ModeratorBlpResult,
};
use paneldml_core::vce::bootstrap::WildBootstrapConfig;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyclass(name = "ModeratorBlpResult")]
pub struct PyModeratorBlpResult {
    #[pyo3(get)] pub coef: Vec<f64>,
    #[pyo3(get)] pub se: Vec<f64>,
    #[pyo3(get)] pub t_stat: Vec<f64>,
    #[pyo3(get)] pub p_value: Vec<f64>,
    #[pyo3(get)] pub ci_lower_pw: Vec<f64>,
    #[pyo3(get)] pub ci_upper_pw: Vec<f64>,
    #[pyo3(get)] pub ci_lower_sim: Vec<f64>,
    #[pyo3(get)] pub ci_upper_sim: Vec<f64>,
    #[pyo3(get)] pub sim_crit: f64,
    #[pyo3(get)] pub joint_het_p: f64,
    #[pyo3(get)] pub n_obs: usize,
    #[pyo3(get)] pub min_clusters: usize,
    vcov_mat: Mat<f64>,
}

#[pymethods]
impl PyModeratorBlpResult {
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat_to_pyarray2(py, &self.vcov_mat)
    }
}

#[pyclass(name = "GatesResult")]
pub struct PyGatesResult {
    #[pyo3(get)] pub group_gamma: Vec<f64>,
    #[pyo3(get)] pub group_se: Vec<f64>,
    #[pyo3(get)] pub group_mean_proxy: Vec<f64>,
    #[pyo3(get)] pub group_n: Vec<usize>,
    #[pyo3(get)] pub ci_lower_pw: Vec<f64>,
    #[pyo3(get)] pub ci_upper_pw: Vec<f64>,
    #[pyo3(get)] pub ci_lower_sim: Vec<f64>,
    #[pyo3(get)] pub ci_upper_sim: Vec<f64>,
    #[pyo3(get)] pub blp_ate: f64,
    #[pyo3(get)] pub blp_ate_se: f64,
    #[pyo3(get)] pub blp_het: f64,
    #[pyo3(get)] pub blp_het_se: f64,
    #[pyo3(get)] pub blp_het_p: f64,
    #[pyo3(get)] pub top_minus_bottom: f64,
    #[pyo3(get)] pub top_minus_bottom_se: f64,
    #[pyo3(get)] pub top_minus_bottom_p: f64,
    #[pyo3(get)] pub sim_crit: f64,
    #[pyo3(get)] pub joint_het_p: f64,
    proxy_scores: Vec<f64>,
    group_assignments: Vec<u32>,
}

#[pymethods]
impl PyGatesResult {
    #[getter]
    fn proxy_scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.proxy_scores)
    }
    #[getter]
    fn group_assignments<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.group_assignments)
    }
}

/// Releases the Python GIL via py.allow_threads for full Rayon parallelism across CGM + Wild Bootstrap.
#[pyfunction]
#[pyo3(signature = (signal_kind, primary, secondary, moderators, clusters, center_moderators, n_boot, weights, alpha, seed))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_moderator_blp_py(
    py: Python<'_>,
    signal_kind: &str,
    primary: PyReadonlyArray1<'_, f64>,
    secondary: Option<PyReadonlyArray1<'_, f64>>,
    moderators: PyReadonlyArray2<'_, f64>,
    clusters: Vec<PyReadonlyArray1<'_, u32>>,
    center_moderators: bool,
    n_boot: usize,
    weights: &str,
    alpha: f64,
    seed: u64,
) -> PyResult<PyModeratorBlpResult> {
    let mod_ref = pyarray2_as_matref(&moderators)?;
    let primary_sl = primary.as_slice()?;
    let sec_sl = secondary.as_ref().map(|s| s.as_slice()).transpose()?;
    let signal = build_cate_signal(signal_kind, primary_sl, sec_sl)?;
    let cl_slices: Vec<&[u32]> = clusters.iter().map(|c| c.as_slice()).collect::<Result<_, _>>()?;
    let cfg = CateBlpConfig {
        center_moderators,
        bootstrap: WildBootstrapConfig {
            n_boot,
            weight: parse_wild_weight_py(weights)?,
            alpha,
            seed,
            finite_sample_scale: true,
        },
        ..Default::default()
    };

    let res = py
        .allow_threads(|| estimate_moderator_blp(signal, mod_ref, &cl_slices, &cfg))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyModeratorBlpResult::from_core(res))
}

#[pyfunction]
#[pyo3(signature = (signal_kind, primary, secondary, x_features, unit_id, time_id, clusters, n_groups, k_unit, k_time, embargo, resampling, learner_kind, enet_cfg, host_estimator, n_boot, weights, alpha, seed))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_gates_py(
    py: Python<'_>,
    signal_kind: &str,
    primary: PyReadonlyArray1<'_, f64>,
    secondary: Option<PyReadonlyArray1<'_, f64>>,
    x_features: PyReadonlyArray2<'_, f64>,
    unit_id: PyReadonlyArray1<'_, u32>,
    time_id: PyReadonlyArray1<'_, u32>,
    clusters: Vec<PyReadonlyArray1<'_, u32>>,
    n_groups: usize,
    k_unit: usize,
    k_time: usize,
    embargo: usize,
    resampling: &str,
    learner_kind: &str,
    enet_cfg: Option<&Bound<'_, PyDict>>,
    host_estimator: Option<Py<PyAny>>,
    n_boot: usize,
    weights: &str,
    alpha: f64,
    seed: u64,
) -> PyResult<PyGatesResult> {
    let x_ref = pyarray2_as_matref(&x_features)?;
    let signal = build_cate_signal(
        signal_kind,
        primary.as_slice()?,
        secondary.as_ref().map(|s| s.as_slice()).transpose()?,
    )?;
    let cl_slices: Vec<&[u32]> = clusters.iter().map(|c| c.as_slice()).collect::<Result<_, _>>()?;
    let cfg = CateGatesConfig {
        n_groups,
        resampling: parse_resampling_py(resampling, k_unit, k_time, embargo)?,
        bootstrap: WildBootstrapConfig {
            n_boot,
            weight: parse_wild_weight_py(weights)?,
            alpha,
            seed,
            finite_sample_scale: true,
        },
        ..Default::default()
    };

    let u_sl = unit_id.as_slice()?;
    let t_sl = time_id.as_slice()?;
    let res = match (learner_kind, host_estimator) {
        ("host", Some(estimator)) => {
            let bridge = PyEstimatorBridge { estimator };
            estimate_gates_sequential(
                signal,
                x_ref,
                u_sl,
                t_sl,
                &cl_slices,
                &bridge,
                &cfg,
            )
        }
        ("rust_gbdt", _) => {
            let learner = build_gbdt_from_pydict(enet_cfg, seed)?;
            py.allow_threads(|| {
                estimate_gates_parallel(
                    signal,
                    x_ref,
                    u_sl,
                    t_sl,
                    &cl_slices,
                    &learner,
                    &cfg,
                )
            })
        }
        _ => {
            let learner = build_enet_from_pydict(enet_cfg, seed)?;
            py.allow_threads(|| {
                estimate_gates_parallel(
                    signal,
                    x_ref,
                    u_sl,
                    t_sl,
                    &cl_slices,
                    &learner,
                    &cfg,
                )
            })
        }
    }
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyGatesResult::from_core(res))
}

impl PyModeratorBlpResult {
    fn from_core(res: ModeratorBlpResult) -> Self {
        Self {
            coef: res.coef,
            se: res.se,
            t_stat: res.t_stat,
            p_value: res.p_value,
            ci_lower_pw: res.ci_lower_pw,
            ci_upper_pw: res.ci_upper_pw,
            ci_lower_sim: res.ci_lower_sim,
            ci_upper_sim: res.ci_upper_sim,
            sim_crit: res.sim_crit,
            joint_het_p: res.joint_het_p,
            n_obs: res.n_obs,
            min_clusters: res.min_clusters,
            vcov_mat: res.vcov,
        }
    }
}

impl PyGatesResult {
    fn from_core(res: GatesResult) -> Self {
        Self {
            group_gamma: res.group_gamma,
            group_se: res.group_se,
            group_mean_proxy: res.group_mean_proxy,
            group_n: res.group_n,
            ci_lower_pw: res.ci_lower_pw,
            ci_upper_pw: res.ci_upper_pw,
            ci_lower_sim: res.ci_lower_sim,
            ci_upper_sim: res.ci_upper_sim,
            blp_ate: res.blp_ate,
            blp_ate_se: res.blp_ate_se,
            blp_het: res.blp_het,
            blp_het_se: res.blp_het_se,
            blp_het_p: res.blp_het_p,
            top_minus_bottom: res.top_minus_bottom,
            top_minus_bottom_se: res.top_minus_bottom_se,
            top_minus_bottom_p: res.top_minus_bottom_p,
            sim_crit: res.sim_crit,
            joint_het_p: res.joint_het_p,
            proxy_scores: res.proxy_scores,
            group_assignments: res.group_assignments,
        }
    }
}

fn build_cate_signal<'a>(
    signal_kind: &str,
    primary: &'a [f64],
    secondary: Option<&'a [f64]>,
) -> PyResult<CateSignal<'a>> {
    match signal_kind {
        "doubly_robust" => Ok(CateSignal::DoublyRobust(primary)),
        "robinson" => {
            let d_tilde = secondary.ok_or_else(|| {
                PyValueError::new_err("Robinson CATE signal requires 'secondary' (d_tilde) array.")
            })?;
            Ok(CateSignal::RobinsonResiduals { y_tilde: primary, d_tilde })
        }
        other => Err(PyValueError::new_err(format!(
            "Unknown CATE signal_kind '{other}'; expected 'doubly_robust' or 'robinson'."
        ))),
    }
}

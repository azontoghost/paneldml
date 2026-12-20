// crates/paneldml-r/src/cate.rs
use crate::{
    checked_i32_to_u32_slice, extract_u32_id_list, matref_to_rmatrix, parse_resampling_r,
    parse_wild_weight_r, rmatrix_as_matref,
};
use extendr_api::prelude::*;
use extendr_api::Result;
use faer::MatRef;
use paneldml_core::estimators::cate::{
    estimate_gates_parallel, estimate_gates_sequential, estimate_moderator_blp, CateGatesConfig,
    CateSignal, GatesResult, ModeratorBlpConfig, ModeratorBlpResult,
};
use paneldml_core::learners::{CoreError, ElasticNetConfig, ElasticNetLearner, NuisanceLearner};
use paneldml_core::vce::bootstrap::WildBootstrapConfig;

/// Main-thread R callback bridge for mlr3 LearnerRegr or stacked R learners during GATES.
struct RCateLearnerBridge {
    r_fn: Function,
}

impl NuisanceLearner for RCateLearnerBridge {
    fn is_thread_safe(&self) -> bool {
        false
    } // R interpreter is strictly single-threaded

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> std::result::Result<(), CoreError> {
        let x_tr = matref_to_rmatrix(x_train);
        let x_te = matref_to_rmatrix(x_test);
        let y_tr = Doubles::from_values(y_train.iter().copied());
        let robj = self
            .r_fn
            .call(pairlist!(x_tr, y_tr, x_te))
            .map_err(|e| CoreError::HostCallback(e.to_string()))?;
        let preds = robj.as_real_slice().ok_or_else(|| {
            CoreError::HostCallback("R CATE learner must return numeric double vector".into())
        })?;
        if preds.len() != out_pred.len() {
            return Err(CoreError::HostCallback(
                "R CATE learner prediction length mismatch".into(),
            ));
        }
        out_pred.copy_from_slice(preds);
        Ok(())
    }
}

#[extendr]
pub fn estimate_moderator_blp_r(
    signal_kind: &str,
    primary: &[f64],
    secondary: Nullable<&[f64]>,
    moderators: RMatrix<f64>,
    clusters: List,
    center_moderators: bool,
    n_boot: i32,
    weights: &str,
    alpha: f64,
    seed: f64,
) -> Result<List> {
    let mod_ref = rmatrix_as_matref(&moderators);
    let sec_opt = match secondary {
        NotNull(s) => Some(s),
        Null => None,
    };
    let signal = build_cate_signal(signal_kind, primary, sec_opt)?;
    let cl_refs = extract_u32_id_list(&clusters)?;

    let cfg = ModeratorBlpConfig {
        center_moderators,
        bootstrap: WildBootstrapConfig {
            n_boot: n_boot as usize,
            weight: parse_wild_weight_r(weights)?,
            alpha,
            seed: seed as u64,
            finite_sample_scale: true,
        },
        ..Default::default()
    };

    let res = estimate_moderator_blp(signal, mod_ref, &cl_refs, &cfg)
        .map_err(|e| Error::Other(e.to_string()))?;
    Ok(blp_result_to_r_list(res))
}

#[extendr]
pub fn estimate_gates_r(
    signal_kind: &str,
    primary: &[f64],
    secondary: Nullable<&[f64]>,
    x_features: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    clusters: List,
    n_groups: i32,
    n_folds: i32,
    resampling: &str,
    learner_kind: &str,
    host_callback: Nullable<Function>,
    n_boot: i32,
    weights: &str,
    alpha: f64,
    seed: f64,
) -> Result<List> {
    let x_ref = rmatrix_as_matref(&x_features);
    let u_ids = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let t_ids = checked_i32_to_u32_slice(time_id, "time_id")?;
    let cl_refs = extract_u32_id_list(&clusters)?;
    let sec_opt = match secondary {
        NotNull(s) => Some(s),
        Null => None,
    };
    let signal = build_cate_signal(signal_kind, primary, sec_opt)?;
    let resamp = parse_resampling_r(resampling, n_folds as usize, n_folds as usize, 0)?;
    let cfg = CateGatesConfig {
        n_groups: n_groups as usize,
        resampling: resamp,
        bootstrap: WildBootstrapConfig {
            n_boot: n_boot as usize,
            weight: parse_wild_weight_r(weights)?,
            alpha,
            seed: seed as u64,
            finite_sample_scale: true,
        },
        ..Default::default()
    };

    let res = match (learner_kind, host_callback) {
        ("host", NotNull(r_fn)) => {
            let bridge = RCateLearnerBridge { r_fn };
            estimate_gates_sequential(signal, x_ref, u_ids, t_ids, &cl_refs, &bridge, &cfg)
        }
        _ => {
            let learner =
                ElasticNetLearner::new(ElasticNetConfig::from_kind(learner_kind, seed as u64))
                    .map_err(|e| Error::Other(e.to_string()))?;
            estimate_gates_parallel(signal, x_ref, u_ids, t_ids, &cl_refs, &learner, &cfg)
        }
    }
    .map_err(|e| Error::Other(e.to_string()))?;
    Ok(gates_result_to_r_list(res))
}

fn build_cate_signal<'a>(
    signal_kind: &str,
    primary: &'a [f64],
    secondary: Option<&'a [f64]>,
) -> Result<CateSignal<'a>> {
    match signal_kind {
        "doubly_robust" => Ok(CateSignal::DoublyRobust(primary)),
        "robinson" => {
            let d_tilde = secondary.ok_or_else(|| {
                Error::Other("Robinson CATE signal requires secondary (d_tilde) vector.".into())
            })?;
            Ok(CateSignal::RobinsonResiduals {
                y_tilde: primary,
                d_tilde,
            })
        }
        other => Err(Error::Other(format!(
            "Unknown CATE signal_kind '{other}'; expected 'doubly_robust' or 'robinson'."
        ))),
    }
}

fn blp_result_to_r_list(res: ModeratorBlpResult) -> List {
    list!(
        coef = res.coef,
        se = res.se,
        t_stat = res.t_stat,
        p_value = res.p_value,
        ci_lower_pw = res.ci_lower_pw,
        ci_upper_pw = res.ci_upper_pw,
        ci_lower_sim = res.ci_lower_sim,
        ci_upper_sim = res.ci_upper_sim,
        sim_crit = res.sim_crit,
        joint_het_p = res.joint_het_p,
        n_obs = res.n_obs as i32,
        min_clusters = res.min_clusters as i32,
        vcov = crate::mat_to_rmatrix(&res.vcov)
    )
}

fn gates_result_to_r_list(res: GatesResult) -> List {
    let group_n_i32: Vec<i32> = res.group_n.into_iter().map(|v| v as i32).collect();
    let group_assign_i32: Vec<i32> = res
        .group_assignments
        .into_iter()
        .map(|v| v as i32)
        .collect();
    list!(
        group_gamma = res.group_gamma,
        group_se = res.group_se,
        group_mean_proxy = res.group_mean_proxy,
        group_n = group_n_i32,
        ci_lower_pw = res.ci_lower_pw,
        ci_upper_pw = res.ci_upper_pw,
        ci_lower_sim = res.ci_lower_sim,
        ci_upper_sim = res.ci_upper_sim,
        blp_ate = res.blp_ate,
        blp_ate_se = res.blp_ate_se,
        blp_het = res.blp_het,
        blp_het_se = res.blp_het_se,
        blp_het_p = res.blp_het_p,
        top_minus_bottom = res.top_minus_bottom,
        top_minus_bottom_se = res.top_minus_bottom_se,
        top_minus_bottom_p = res.top_minus_bottom_p,
        sim_crit = res.sim_crit,
        joint_het_p = res.joint_het_p,
        proxy_scores = res.proxy_scores,
        group_assignments = group_assign_i32
    )
}

extendr_module! {
    mod cate;
    fn estimate_moderator_blp_r;
    fn estimate_gates_r;
}

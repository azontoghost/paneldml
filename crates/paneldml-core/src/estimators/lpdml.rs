// crates/paneldml-core/src/estimators/lpdml.rs
use crate::data::{DataError, OwnedPanel, PanelView};
use crate::estimators::plpr::{
    fit_plpr_parallel, fit_plpr_sequential, PlprConfig, PlprError, PlprResult,
};
use crate::learners::NuisanceLearner;
use crate::resampling::ResamplingStrategy;
use crate::vce::bootstrap::{
    wild_cluster_bootstrap, BootstrapError, WildBootstrapConfig, WildBootstrapResult,
};
use crate::vce::cluster::{compute_cgm_vce, VceError};
use faer::Mat;
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LpDmlError {
    #[error("panel data validation failed: {0}")]
    Data(#[from] DataError),
    #[error("PLPR estimation failed at horizon {horizon}: {source}")]
    HorizonPlpr {
        horizon: usize,
        #[source]
        source: PlprError,
    },
    #[error("horizon {horizon} has only {actual} aligned panel observations; need at least 4")]
    InsufficientHorizonObs { horizon: usize, actual: usize },
    #[error("joint multi-horizon CGM VCE failed: {0}")]
    JointVce(#[from] VceError),
    #[error("simultaneous wild cluster bootstrap failed: {0}")]
    Bootstrap(#[from] BootstrapError),
    #[error("degenerate Jacobian at horizon {horizon}; cannot construct influence column")]
    DegenerateJacobian { horizon: usize },
}

/// Horizon outcome definition for Dynamic Local Projection DML.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LpOutcomeSpec {
    /// Cumulative long-difference: Delta_h Y_{it} = Y_{i,t+h} - Y_{i,t-1}.
    #[default]
    LongDifference,
    /// Future level response: Y_{i,t+h}.
    Level,
}

#[derive(Debug, Clone)]
pub struct LpDmlConfig {
    /// Maximum lead horizon H (estimates H + 1 horizons: h = 0, 1, ..., H).
    pub max_horizon: usize,
    pub outcome_spec: LpOutcomeSpec,
    /// Base PLPR specification executed at each horizon.
    pub plpr: PlprConfig,
    /// Automatically widen temporal block embargoes to max(base_embargo, h + 1) at horizon h.
    pub auto_horizon_embargo: bool,
    /// Simultaneous multi-way wild cluster bootstrap configuration over the joint IRF path.
    pub bootstrap: WildBootstrapConfig,
}

impl Default for LpDmlConfig {
    fn default() -> Self {
        Self {
            max_horizon: 4,
            outcome_spec: LpOutcomeSpec::LongDifference,
            plpr: PlprConfig::default(),
            auto_horizon_embargo: true,
            bootstrap: WildBootstrapConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LpHorizonResult {
    pub horizon: usize,
    pub n_obs: usize,
    pub theta: f64,
    pub se: f64,
    pub pt_lower: f64,
    pub pt_upper: f64,
    pub sim_lower: f64,
    pub sim_upper: f64,
    pub r2_y: f64,
    pub r2_d: f64,
}

#[derive(Debug, Clone)]
pub struct LpDmlResult {
    /// Horizon-by-horizon IRF estimates with pointwise and simultaneous uniform bands.
    pub horizons: Vec<LpHorizonResult>,
    /// Underlying PLPR outputs for each horizon (retains fold residuals for diagnostics/CATE).
    pub plpr_results: Vec<PlprResult>,
    /// 0-based indices into the original panel active at each horizon h.
    pub horizon_active_indices: Vec<Vec<usize>>,
    /// Realized horizon outcomes (Delta_h Y_{it} or Y_{i,t+h}) aligned with `horizon_active_indices[h]`.
    pub horizon_outcomes: Vec<Vec<f64>>,
    /// Joint (H + 1) x (H + 1) multi-way clustered covariance matrix across horizons.
    pub vcov: Mat<f64>,
    /// Full n x (H + 1) panel-aligned influence matrix Xi_{it,h}.
    pub influence: Mat<f64>,
    /// Joint simultaneous sup-t wild cluster bootstrap result across all H + 1 horizons.
    pub bootstrap: WildBootstrapResult,
}

struct HorizonSubpanel {
    horizon: usize,
    owned: OwnedPanel,
    active_indices: Vec<usize>,
    outcomes: Vec<f64>,
}

/// Fits Dynamic Local Projection DML in parallel across horizons and folds (Tier 1 Rust learners).
pub fn fit_lpdml_parallel<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &LpDmlConfig,
) -> Result<LpDmlResult, LpDmlError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    panel.validate_strict()?;
    let subpanels = build_all_horizon_subpanels(panel, cfg.max_horizon, cfg.outcome_spec)?;

    let plpr_results: Result<Vec<PlprResult>, LpDmlError> = subpanels
        .par_iter()
        .map(|sub| {
            let h_cfg = horizon_plpr_config(cfg, sub.horizon);
            let view = sub.owned.as_view();
            fit_plpr_parallel(&view, ml_y, ml_d, &h_cfg).map_err(|source| LpDmlError::HorizonPlpr {
                horizon: sub.horizon,
                source,
            })
        })
        .collect();

    assemble_lpdml_result(panel, subpanels, plpr_results?, cfg)
}

/// Fits Dynamic Local Projection DML sequentially on the host main thread (Tier 2 callbacks).
pub fn fit_lpdml_sequential<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &LpDmlConfig,
) -> Result<LpDmlResult, LpDmlError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    panel.validate_strict()?;
    let subpanels = build_all_horizon_subpanels(panel, cfg.max_horizon, cfg.outcome_spec)?;

    let mut plpr_results = Vec::with_capacity(subpanels.len());
    for sub in &subpanels {
        let h_cfg = horizon_plpr_config(cfg, sub.horizon);
        let view = sub.owned.as_view();
        let res = fit_plpr_sequential(&view, ml_y, ml_d, &h_cfg).map_err(|source| {
            LpDmlError::HorizonPlpr {
                horizon: sub.horizon,
                source,
            }
        })?;
        plpr_results.push(res);
    }

    assemble_lpdml_result(panel, subpanels, plpr_results, cfg)
}

/// Widens temporal block embargoes to at least `h + 1` periods at horizon `h` to eliminate
/// lead-outcome overlap across adjacent time blocks while deriving deterministic per-horizon seeds.
fn horizon_plpr_config(cfg: &LpDmlConfig, horizon: usize) -> PlprConfig {
    let mut h_cfg = cfg.plpr.clone();
    h_cfg.seed = cfg
        .plpr
        .seed
        .wrapping_add((horizon as u64).wrapping_mul(1_009));

    if cfg.auto_horizon_embargo {
        let min_emb = horizon + 1;
        h_cfg.resampling = match h_cfg.resampling {
            ResamplingStrategy::UnitKFold { k_unit } => ResamplingStrategy::UnitKFold { k_unit },
            ResamplingStrategy::BlockTimeKFold { k_time, embargo } => {
                ResamplingStrategy::BlockTimeKFold {
                    k_time,
                    embargo: embargo.max(min_emb),
                }
            }
            ResamplingStrategy::TwoWayKFold {
                k_unit,
                k_time,
                embargo,
            } => ResamplingStrategy::TwoWayKFold {
                k_unit,
                k_time,
                embargo: embargo.max(min_emb),
            },
        };
    }

    h_cfg
}

/// Constructs calendar-aligned subpanels for every horizon h in 0..=max_horizon.
fn build_all_horizon_subpanels(
    panel: &PanelView<'_>,
    max_horizon: usize,
    outcome_spec: LpOutcomeSpec,
) -> Result<Vec<HorizonSubpanel>, LpDmlError> {
    let n = panel.n_obs();
    let mut lookup: HashMap<(u32, u32), usize> = HashMap::with_capacity(n);
    for i in 0..n {
        lookup.insert((panel.unit_id[i], panel.time_id[i]), i);
    }

    let mut subpanels = Vec::with_capacity(max_horizon + 1);
    for h in 0..=max_horizon {
        let h_u32 = h as u32;
        let mut active_indices = Vec::with_capacity(n);
        let mut outcomes = Vec::with_capacity(n);

        for i in 0..n {
            let u = panel.unit_id[i];
            let t = panel.time_id[i];
            let Some(t_lead) = t.checked_add(h_u32) else {
                continue;
            };
            let Some(&lead_idx) = lookup.get(&(u, t_lead)) else {
                continue;
            };

            match outcome_spec {
                LpOutcomeSpec::Level => {
                    active_indices.push(i);
                    outcomes.push(panel.y[lead_idx]);
                }
                LpOutcomeSpec::LongDifference => {
                    if t == 0 {
                        continue;
                    }
                    if let Some(&lag_idx) = lookup.get(&(u, t - 1)) {
                        active_indices.push(i);
                        outcomes.push(panel.y[lead_idx] - panel.y[lag_idx]);
                    }
                }
            }
        }

        if active_indices.len() < 4 {
            return Err(LpDmlError::InsufficientHorizonObs {
                horizon: h,
                actual: active_indices.len(),
            });
        }

        let owned = panel.subset_rows(&active_indices, Some(&outcomes))?;
        subpanels.push(HorizonSubpanel {
            horizon: h,
            owned,
            active_indices,
            outcomes,
        });
    }

    Ok(subpanels)
}

/// Aligns horizon-specific orthogonal scores onto the shared n x (H + 1) influence matrix,
/// computes the joint multi-way CGM covariance matrix, and runs the simultaneous wild bootstrap.
fn assemble_lpdml_result(
    panel: &PanelView<'_>,
    subpanels: Vec<HorizonSubpanel>,
    plpr_results: Vec<PlprResult>,
    cfg: &LpDmlConfig,
) -> Result<LpDmlResult, LpDmlError> {
    let n = panel.n_obs();
    let n_h = subpanels.len();

    let mut influence = Mat::<f64>::zeros(n, n_h);
    let mut scaled_scores = Mat::<f64>::zeros(n, n_h);
    let mut theta_vec = Vec::with_capacity(n_h);
    let mut se_vec = Vec::with_capacity(n_h);

    let mut horizon_active_indices = Vec::with_capacity(n_h);
    let mut horizon_outcomes = Vec::with_capacity(n_h);

    for (h, (sub, plpr_h)) in subpanels.into_iter().zip(plpr_results.iter()).enumerate() {
        let rep_idx = closest_rep_index(&plpr_h.reps, plpr_h.theta);
        let rep = &plpr_h.reps[rep_idx];

        // Resolve original panel row indices even if PLPR ran FirstDifference internally.
        let orig_rows: Vec<usize> = match &plpr_h.active_indices {
            Some(fd_rows) => fd_rows.iter().map(|&r| sub.active_indices[r]).collect(),
            None => sub.active_indices.clone(),
        };

        let n_h_obs = rep.scores.len();
        let denom = -(n_h_obs as f64) * rep.jacobian;
        if !denom.is_finite() || denom.abs() <= 1e-15 {
            return Err(LpDmlError::DegenerateJacobian { horizon: h });
        }

        let n_f64 = n as f64;
        for (pos, &orig_row) in orig_rows.iter().enumerate() {
            let xi = rep.scores[pos] / denom;
            influence[(orig_row, h)] = xi;
            scaled_scores[(orig_row, h)] = n_f64 * xi;
        }

        theta_vec.push(plpr_h.theta);
        se_vec.push(plpr_h.se);
        horizon_active_indices.push(orig_rows);
        horizon_outcomes.push(sub.outcomes);
    }

    // Assemble joint (H + 1) x (H + 1) multi-way clustered covariance via J = -I_{H+1}.
    let mut neg_eye = Mat::<f64>::zeros(n_h, n_h);
    for h in 0..n_h {
        neg_eye[(h, h)] = -1.0;
    }
    let eff_clusters = panel.effective_clusters();
    let joint_vce = compute_cgm_vce(
        scaled_scores.as_ref(),
        neg_eye.as_ref(),
        &eff_clusters,
        &cfg.plpr.vce,
    )?;

    // Rescale covariance rows/cols to match horizon-specific SEs (preserving split-uncertainty
    // variance adjustment under n_reps > 1 and exact horizon DOF while keeping cross-horizon correlations).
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

    // Simultaneous multi-way wild cluster multiplier bootstrap across all H + 1 horizons.
    let bootstrap = wild_cluster_bootstrap(
        influence.as_ref(),
        &theta_vec,
        &se_vec,
        &eff_clusters,
        &cfg.bootstrap,
    )?;

    let mut horizons = Vec::with_capacity(n_h);
    for h in 0..n_h {
        horizons.push(LpHorizonResult {
            horizon: h,
            n_obs: horizon_active_indices[h].len(),
            theta: theta_vec[h],
            se: se_vec[h],
            pt_lower: bootstrap.pointwise_band.lower[h],
            pt_upper: bootstrap.pointwise_band.upper[h],
            sim_lower: bootstrap.simultaneous_band.lower[h],
            sim_upper: bootstrap.simultaneous_band.upper[h],
            r2_y: plpr_results[h].r2_y,
            r2_d: plpr_results[h].r2_d,
        });
    }

    Ok(LpDmlResult {
        horizons,
        plpr_results,
        horizon_active_indices,
        horizon_outcomes,
        vcov,
        influence,
        bootstrap,
    })
}

fn closest_rep_index(reps: &[crate::estimators::plpr::RepResult], target: f64) -> usize {
    reps.iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a.theta - target)
                .abs()
                .total_cmp(&(b.theta - target).abs())
        })
        .map_or(0, |(idx, _)| idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimators::plpr::FeStrategy;
    use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner};
    use crate::vce::bootstrap::WildWeight;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn make_dynamic_lp_panel(n_u: usize, n_t: usize, true_irf: &[f64], seed: u64) -> OwnedPanel {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = n_u * n_t;
        let p = 4usize;

        let alpha: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let gamma: Vec<f64> = (0..n_t).map(|_| rng.gen_range(-0.7..0.7)).collect();

        let mut v_mat = vec![vec![0.0_f64; n_t]; n_u];
        for u in 0..n_u {
            for t in 0..n_t {
                v_mat[u][t] = rng.gen_range(-1.5..1.5);
            }
        }

        let mut unit_id = Vec::with_capacity(n);
        let mut time_id = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, p);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for u in 0..n_u {
            for t in 0..n_t {
                let row = u * n_t + t;
                unit_id.push(u as u32);
                time_id.push(t as u32);
                for j in 0..p {
                    x[(row, j)] = rng.gen_range(-1.0..1.0);
                }

                let di = 0.6 * x[(row, 0)] - 0.3 * x[(row, 1)] + alpha[u] + gamma[t] + v_mat[u][t];
                let mut dyn_effect = 0.0;
                for (h, &irf_h) in true_irf.iter().enumerate() {
                    if t >= h {
                        dyn_effect += irf_h * v_mat[u][t - h];
                    }
                }
                let yi = 1.2 * alpha[u]
                    + gamma[t]
                    + 0.8 * x[(row, 0)]
                    + dyn_effect
                    + rng.gen_range(-0.4..0.4);
                d.push(di);
                y.push(yi);
            }
        }

        let fe_groups = vec![unit_id.clone(), time_id.clone()];
        let clusters = vec![unit_id.clone(), time_id.clone()];
        OwnedPanel {
            y,
            d,
            x,
            z: None,
            unit_id,
            time_id,
            fe_groups,
            clusters,
        }
    }

    #[test]
    fn lpdml_long_difference_recovers_dynamic_irf_with_auto_embargo_and_simultaneous_bands() {
        let true_irf = [1.5, 1.0, 0.4, 0.0];
        let owned = make_dynamic_lp_panel(16, 160, &true_irf, 2026);
        let view = owned.as_view();

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 35,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let cfg = LpDmlConfig {
            max_horizon: 3,
            outcome_spec: LpOutcomeSpec::LongDifference,
            plpr: PlprConfig {
                fe_strategy: FeStrategy::Within,
                resampling: ResamplingStrategy::TwoWayKFold {
                    k_unit: 4,
                    k_time: 2,
                    embargo: 0,
                },
                n_reps: 1,
                seed: 42,
                ..Default::default()
            },
            auto_horizon_embargo: true,
            bootstrap: WildBootstrapConfig {
                n_boot: 800,
                weight: WildWeight::Mammen,
                alpha: 0.05,
                finite_sample_scale: true,
                seed: 143,
            },
        };

        let res = fit_lpdml_parallel(&view, &learner, &learner, &cfg).unwrap();
        assert_eq!(res.horizons.len(), 4);
        assert_eq!(res.vcov.nrows(), 4);
        assert_eq!(res.influence.nrows(), view.n_obs());
        assert_eq!(res.influence.ncols(), 4);
        assert!(res.bootstrap.joint_p_value < 0.01);

        for (h, &truth) in true_irf.iter().enumerate() {
            let hz = &res.horizons[h];
            assert!(
                (hz.theta - truth).abs() < 0.18,
                "h={h}: est={}, truth={truth}",
                hz.theta
            );
            assert!(hz.sim_lower <= hz.pt_lower && hz.pt_upper <= hz.sim_upper);
            assert!(
                hz.sim_lower <= truth && truth <= hz.sim_upper,
                "h={h}: true {truth} outside simultaneous band [{}, {}]",
                hz.sim_lower,
                hz.sim_upper
            );
        }
    }

    #[test]
    fn lpdml_level_spec_parallel_and_sequential_match_bit_identically() {
        let true_irf = [1.2, 0.7, 0.2];
        let owned = make_dynamic_lp_panel(50, 14, &true_irf, 303);
        let view = owned.as_view();

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            n_lambda: 25,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let cfg = LpDmlConfig {
            max_horizon: 2,
            outcome_spec: LpOutcomeSpec::Level,
            plpr: PlprConfig {
                fe_strategy: FeStrategy::Within,
                resampling: ResamplingStrategy::UnitKFold { k_unit: 4 },
                n_reps: 1,
                seed: 42,
                ..Default::default()
            },
            auto_horizon_embargo: true,
            bootstrap: WildBootstrapConfig {
                n_boot: 300,
                seed: 99,
                ..Default::default()
            },
        };

        let r_par = fit_lpdml_parallel(&view, &learner, &learner, &cfg).unwrap();
        let r_seq = fit_lpdml_sequential(&view, &learner, &learner, &cfg).unwrap();

        assert_eq!(
            r_par.bootstrap.crit_simultaneous.to_bits(),
            r_seq.bootstrap.crit_simultaneous.to_bits()
        );
        for h in 0..=2 {
            assert_eq!(
                r_par.horizons[h].theta.to_bits(),
                r_seq.horizons[h].theta.to_bits()
            );
            assert_eq!(
                r_par.horizons[h].se.to_bits(),
                r_seq.horizons[h].se.to_bits()
            );
            assert!((r_par.horizons[h].theta - true_irf[h]).abs() < 0.20);
        }
    }
}

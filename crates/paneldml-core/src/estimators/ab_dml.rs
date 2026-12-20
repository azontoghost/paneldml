// crates/paneldml-core/src/estimators/ab_dml.rs
use crate::data::{DataError, OwnedPanel, PanelView};
use crate::estimators::plpiv::{fit_plpiv_parallel, fit_plpiv_sequential, PlpivConfig, PlpivError};
use crate::estimators::plpr::FeStrategy;
use crate::learners::NuisanceLearner;
use crate::resampling::ResamplingStrategy;
use crate::vce::cluster::CgmConfig;
use faer::Mat;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AbDmlError {
    #[error("panel validation failed: {0}")]
    Data(#[from] DataError),
    #[error("n_lags must be at least 1, got {0}")]
    InvalidLags(usize),
    #[error("insufficient observations after Helmert Forward Orthogonal Deviations ({actual}); need T >= n_lags + 2 per unit")]
    InsufficientFodObservations { actual: usize },
    #[error("PLPIV estimation over Helmert FOD panel failed: {0}")]
    Plpiv(#[from] PlpivError),
}

#[derive(Debug, Clone)]
pub struct AbDmlConfig {
    /// Number of predetermined treatment lags D_{i,t-1}, ..., D_{i,t-n_lags} used as IVs.
    pub n_lags: usize,
    /// Optionally include predetermined lagged outcome Y_{i,t-1} among instruments.
    pub include_lagged_y: bool,
    /// Absorb calendar time fixed effects (via fold-isolated Within on FOD residuals).
    pub absorb_time_fe: bool,
    pub k_unit_folds: usize,
    pub vce: CgmConfig,
    pub n_reps: usize,
    pub null_theta: f64,
    pub seed: u64,
}

impl Default for AbDmlConfig {
    fn default() -> Self {
        Self {
            n_lags: 1,
            include_lagged_y: false,
            absorb_time_fe: true,
            k_unit_folds: 5,
            vce: CgmConfig::default(),
            n_reps: 1,
            null_theta: 0.0,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AbDmlResult {
    pub theta: f64,
    pub se: f64,
    pub t_stat: f64,
    pub p_value: f64,
    pub first_stage_f: f64,
    pub ar_chi2: f64,
    pub ar_p_value: f64,
    pub n_obs: usize,
    pub n_instruments: usize,
    pub min_clusters: usize,
    pub y_fod_tilde: Vec<f64>,
    pub d_fod_tilde: Vec<f64>,
    pub scores: Vec<f64>,
    pub jacobian: f64,
    /// Source row indices from the input panel retained after lag & FOD construction.
    pub active_indices: Vec<usize>,
}

/// Estimates Dynamic Panel DML using Arellano & Bover (1995) Helmert Forward Orthogonal
/// Deviations (FOD) inside cross-fitted unit folds with predetermined lag instruments,
/// eliminating finite-T Nickell (1981) bias under sequential exogeneity.
/// Sequential counterpart to `fit_abdml_parallel` for non-Sync host callbacks.
pub fn fit_abdml_sequential<LY, LD, LZ>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    ml_z: &LZ,
    cfg: &AbDmlConfig,
) -> Result<AbDmlResult, AbDmlError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
    LZ: NuisanceLearner,
{
    panel.validate_strict()?;
    if cfg.n_lags == 0 {
        return Err(AbDmlError::InvalidLags(cfg.n_lags));
    }
    let (owned_fod, z_fod, active_indices) = build_fod_panel(panel, cfg)?;
    let fod_view = owned_fod.as_view();
    let plpiv_cfg = make_abdml_plpiv_cfg(cfg);
    let cluster_refs: Vec<&[u32]> = owned_fod.clusters.iter().map(|c| c.as_slice()).collect();
    let res = fit_plpiv_sequential(
        &fod_view,
        z_fod.as_ref(),
        ml_y,
        ml_d,
        ml_z,
        &cluster_refs,
        &plpiv_cfg,
    )?;
    Ok(assemble_abdml_result(res, active_indices))
}

/// Parallel implementation using Rayon across cross-fitting folds.
pub fn fit_abdml_parallel<LY, LD, LZ>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    ml_z: &LZ,
    cfg: &AbDmlConfig,
) -> Result<AbDmlResult, AbDmlError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
    LZ: NuisanceLearner + Sync,
{
    panel.validate_strict()?;
    if cfg.n_lags == 0 {
        return Err(AbDmlError::InvalidLags(cfg.n_lags));
    }
    let (owned_fod, z_fod, active_indices) = build_fod_panel(panel, cfg)?;
    let fod_view = owned_fod.as_view();
    let plpiv_cfg = make_abdml_plpiv_cfg(cfg);
    let cluster_refs: Vec<&[u32]> = owned_fod.clusters.iter().map(|c| c.as_slice()).collect();
    let res = fit_plpiv_parallel(
        &fod_view,
        z_fod.as_ref(),
        ml_y,
        ml_d,
        ml_z,
        &cluster_refs,
        &plpiv_cfg,
    )?;
    Ok(assemble_abdml_result(res, active_indices))
}

fn make_abdml_plpiv_cfg(cfg: &AbDmlConfig) -> PlpivConfig {
    PlpivConfig {
        fe_strategy: if cfg.absorb_time_fe {
            FeStrategy::Within
        } else {
            FeStrategy::None
        },
        resampling: ResamplingStrategy::UnitKFold {
            k_unit: cfg.k_unit_folds.max(2),
        },
        vce: cfg.vce.clone(),
        n_reps: cfg.n_reps.max(1),
        null_theta: cfg.null_theta,
        seed: cfg.seed,
        ..Default::default()
    }
}

fn assemble_abdml_result(
    res: crate::estimators::plpiv::PlpivResult,
    active_indices: Vec<usize>,
) -> AbDmlResult {
    AbDmlResult {
        theta: res.theta,
        se: res.se,
        t_stat: res.t_stat,
        p_value: res.p_value,
        first_stage_f: res.first_stage_f,
        ar_chi2: res.anderson_rubin.chi2_stat,
        ar_p_value: res.anderson_rubin.p_value,
        n_obs: res.n_obs,
        n_instruments: res.n_instruments,
        min_clusters: res.min_clusters,
        y_fod_tilde: res.y_tilde,
        d_fod_tilde: res.d_tilde,
        scores: res.scores,
        jacobian: res.jacobian,
        active_indices,
    }
}

/// Computes exact per-unit Helmert Forward Orthogonal Deviations (FOD) for Y, D, X and
/// pairs each valid row `(i, t_k)` with untransformed predetermined instruments `[D_{i,t-1}, ...]`.
fn build_fod_panel(
    panel: &PanelView<'_>,
    cfg: &AbDmlConfig,
) -> Result<(OwnedPanel, Mat<f64>, Vec<usize>), AbDmlError> {
    let n = panel.n_obs();
    let p = panel.x.ncols();
    let n_inst = cfg.n_lags + usize::from(cfg.include_lagged_y);

    let mut by_unit: HashMap<u32, Vec<(u32, usize)>> = HashMap::new();
    for i in 0..n {
        by_unit
            .entry(panel.unit_id[i])
            .or_default()
            .push((panel.time_id[i], i));
    }

    let mut unit_keys: Vec<u32> = by_unit.keys().copied().collect();
    unit_keys.sort_unstable();

    let mut y_fod = Vec::new();
    let mut d_fod = Vec::new();
    let mut x_rows: Vec<Vec<f64>> = Vec::new();
    let mut z_rows: Vec<Vec<f64>> = Vec::new();
    let mut u_out = Vec::new();
    let mut t_out = Vec::new();
    let mut cl_out: Vec<Vec<u32>> = vec![Vec::new(); panel.clusters.len().max(1)];
    let mut active_indices = Vec::new();

    for uid in unit_keys {
        let obs = by_unit.get_mut(&uid).unwrap();
        obs.sort_unstable_by_key(|&(t, _)| t);
        let m = obs.len();
        if m < cfg.n_lags + 2 {
            continue;
        }

        // Precompute suffix sums along the sorted unit series for O(M * p) FOD construction.
        let mut suf_y = vec![0.0_f64; m + 1];
        let mut suf_d = vec![0.0_f64; m + 1];
        let mut suf_x = vec![vec![0.0_f64; p]; m + 1];
        for k in (0..m).rev() {
            let r = obs[k].1;
            suf_y[k] = suf_y[k + 1] + panel.y[r];
            suf_d[k] = suf_d[k + 1] + panel.d[r];
            for j in 0..p {
                suf_x[k][j] = suf_x[k + 1][j] + panel.x[(r, j)];
            }
        }

        // Retain indices k in [cfg.n_lags .. m - 1): both future periods and lags exist.
        for k in cfg.n_lags..(m - 1) {
            let (t_val, row_idx) = obs[k];
            let t_fut = (m - 1 - k) as f64;
            let scale = (t_fut / (t_fut + 1.0)).sqrt();

            let fut_mean_y = suf_y[k + 1] / t_fut;
            let fut_mean_d = suf_d[k + 1] / t_fut;
            y_fod.push(scale * (panel.y[row_idx] - fut_mean_y));
            d_fod.push(scale * (panel.d[row_idx] - fut_mean_d));

            let mut xr = Vec::with_capacity(p);
            for j in 0..p {
                let fut_mean_xj = suf_x[k + 1][j] / t_fut;
                xr.push(scale * (panel.x[(row_idx, j)] - fut_mean_xj));
            }
            x_rows.push(xr);

            let mut zr = Vec::with_capacity(n_inst);
            for lag in 1..=cfg.n_lags {
                let lag_row = obs[k - lag].1;
                zr.push(panel.d[lag_row]);
            }
            if cfg.include_lagged_y {
                zr.push(panel.y[obs[k - 1].1]);
            }
            z_rows.push(zr);

            u_out.push(uid);
            t_out.push(t_val);
            active_indices.push(row_idx);

            if panel.clusters.is_empty() {
                cl_out[0].push(uid);
            } else {
                for (c_idx, cl) in panel.clusters.iter().enumerate() {
                    cl_out[c_idx].push(cl[row_idx]);
                }
            }
        }
    }

    let m_obs = y_fod.len();
    if m_obs < 8 {
        return Err(AbDmlError::InsufficientFodObservations { actual: m_obs });
    }

    let mut x_mat = Mat::<f64>::zeros(m_obs, p);
    let mut z_mat = Mat::<f64>::zeros(m_obs, n_inst);
    for i in 0..m_obs {
        for j in 0..p {
            x_mat[(i, j)] = x_rows[i][j];
        }
        for q in 0..n_inst {
            z_mat[(i, q)] = z_rows[i][q];
        }
    }

    let fe_groups = if cfg.absorb_time_fe {
        vec![t_out.clone()]
    } else {
        Vec::new()
    };
    let owned = OwnedPanel {
        y: y_fod,
        d: d_fod,
        x: x_mat,
        z: Some(z_mat.clone()),
        unit_id: u_out,
        time_id: t_out,
        fe_groups,
        clusters: cl_out,
    };

    Ok((owned, z_mat, active_indices))
}

#[allow(dead_code)]
fn _assert_parallel_bound<
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
    LZ: NuisanceLearner + Sync,
>(
    view: &PanelView<'_>,
    z: faer::MatRef<'_, f64>,
    ly: &LY,
    ld: &LD,
    lz: &LZ,
    clusters: &[&[u32]],
    cfg: &PlpivConfig,
) -> Result<crate::estimators::plpiv::PlpivResult, PlpivError> {
    fit_plpiv_parallel(view, z, ly, ld, lz, clusters, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimators::plpr::{fit_plpr_parallel, PlprConfig};
    use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn abdml_fod_eliminates_nickell_bias_on_short_dynamic_panel() {
        // Short T = 6 sequential-exogeneity dynamic panel with predetermined feedback:
        // D_{it} depends on past shock eps_{i,t-1} and D_{i,t-1} -> Within-FE suffers severe negative Nickell bias.
        let (n_u, n_t, p) = (220usize, 6usize, 3usize);
        let n = n_u * n_t;
        let theta_true = 1.4;
        let mut rng = ChaCha8Rng::seed_from_u64(1995);

        let mut u = Vec::with_capacity(n);
        let mut t = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, p);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for uid in 0..n_u {
            let alpha = rng.gen_range(-1.2..1.2);
            let mut prev_d = rng.gen_range(-0.8..0.8);
            let mut prev_eps = 0.0_f64;

            for tid in 0..n_t {
                let row = uid * n_t + tid;
                u.push(uid as u32);
                t.push(tid as u32);
                for j in 0..p {
                    x[(row, j)] = rng.gen_range(-1.0..1.0);
                }

                // Predetermined treatment feedback from eps_{i,t-1} and persistence in D
                let di = 0.65 * prev_d
                    + 0.70 * prev_eps
                    + 0.5 * x[(row, 0)]
                    + 0.4 * alpha
                    + rng.gen_range(-0.6..0.6);
                let eps = rng.gen_range(-0.7..0.7);
                let yi = theta_true * di + 0.8 * x[(row, 0)] - 0.4 * x[(row, 1)] + alpha + eps;

                d.push(di);
                y.push(yi);
                prev_d = di;
                prev_eps = eps;
            }
        }

        let owned = OwnedPanel {
            y,
            d,
            x,
            z: None,
            unit_id: u.clone(),
            time_id: t.clone(),
            fe_groups: vec![u.clone(), t.clone()],
            clusters: vec![u, t],
        };
        let view = owned.as_view();
        let learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 30,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let twfe = fit_plpr_parallel(
            &view,
            &learner,
            &learner,
            &PlprConfig {
                fe_strategy: FeStrategy::Within,
                resampling: ResamplingStrategy::UnitKFold { k_unit: 5 },
                seed: 42,
                ..Default::default()
            },
        )
        .unwrap();

        let cfg = AbDmlConfig {
            n_lags: 1,
            include_lagged_y: false,
            absorb_time_fe: true,
            k_unit_folds: 5,
            seed: 42,
            ..Default::default()
        };
        let ab_par = fit_abdml_parallel(&view, &learner, &learner, &learner, &cfg).unwrap();
        let ab_seq = fit_abdml_sequential(&view, &learner, &learner, &learner, &cfg).unwrap();

        assert_eq!(ab_par.theta.to_bits(), ab_seq.theta.to_bits());
        assert_eq!(ab_par.se.to_bits(), ab_seq.se.to_bits());
        assert!(
            (twfe.theta - theta_true).abs() > 0.12,
            "TWFE should show Nickell/feedback bias, got {}",
            twfe.theta
        );
        assert!(
            (ab_par.theta - theta_true).abs() < 0.12,
            "AB_DML FOD failed to recover theta_true={theta_true}: got {}",
            ab_par.theta
        );
        assert!(ab_par.first_stage_f > 20.0);
        assert!(ab_par.se > 0.0);
    }
}

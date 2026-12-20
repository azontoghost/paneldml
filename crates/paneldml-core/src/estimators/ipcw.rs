// crates/paneldml-core/src/estimators/ipcw.rs
use crate::data::{DataError, PanelView};
use crate::estimators::plpr::FeStrategy;
use crate::fe::hdfe::{HdfeConfig, HdfeError, HdfeSolver};
use crate::learners::{CoreError, NuisanceLearner};
use crate::resampling::{generate_folds, PanelFold, ResamplingError, ResamplingStrategy};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, CgmVceResult, VceError};
use faer::{Mat, MatRef};
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IpcwError {
    #[error("panel data validation failed: {0}")]
    Data(#[from] DataError),
    #[error("observed length ({actual}) does not match panel size ({expected})")]
    ObservedLengthMismatch { actual: usize, expected: usize },
    #[error("observed indicator must contain only 0 or 1; got {value} at row {row}")]
    InvalidObservedValue { row: usize, value: u8 },
    #[error("insufficient observed rows ({actual}) in panel or fold")]
    InsufficientObservedRows { actual: usize },
    #[error("trimming_threshold must lie strictly in (0, 0.5), got {0}")]
    InvalidTrimming(f64),
    #[error("panel cross-fitting failed: {0}")]
    Resampling(#[from] ResamplingError),
    #[error("HDFE absorption failed: {0}")]
    Hdfe(#[from] HdfeError),
    #[error("nuisance learner failed: {0}")]
    Learner(#[from] CoreError),
    #[error("clustered VCE estimation failed: {0}")]
    Vce(#[from] VceError),
    #[error("n_reps must be at least 1")]
    InvalidReps,
    #[error("degenerate weighted treatment variance (sum(w * d_tilde^2) = {ss:.3e})")]
    DegenerateTreatmentVariance { ss: f64 },
}

#[derive(Debug, Clone)]
pub struct IpcwConfig {
    pub fe_strategy: FeStrategy,
    pub resampling: ResamplingStrategy,
    pub hdfe: HdfeConfig,
    pub vce: CgmConfig,
    pub trimming_threshold: f64,
    pub n_reps: usize,
    pub seed: u64,
}

impl Default for IpcwConfig {
    fn default() -> Self {
        Self {
            fe_strategy: FeStrategy::Cre {
                include_time_means: false,
            },
            resampling: ResamplingStrategy::UnitKFold { k_unit: 5 },
            hdfe: HdfeConfig::default(),
            vce: CgmConfig::default(),
            trimming_threshold: 0.05,
            n_reps: 1,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct IpcwResult {
    pub theta: f64,
    pub se: f64,
    pub n_total: usize,
    pub n_observed: usize,
    pub attrition_rate: f64,
    pub effective_sample_size: f64,
    pub min_propensity: f64,
    pub min_clusters: usize,
    /// Hajek-normalized inverse probability of censoring weights aligned to observed rows.
    pub weights: Vec<f64>,
    pub scores: Vec<f64>,
    pub jacobian: f64,
    pub observed_indices: Vec<usize>,
    pub vce_meta: CgmVceResult,
}

/// Estimates Attrition-Robust Inverse Probability of Censoring Weighting Panel DML (`IPCW_Panel`)
/// in parallel across folds/repetitions using Hajek-stabilized cross-fitted survival weights.
pub fn fit_ipcw_parallel<LY, LD, LS>(
    panel: &PanelView<'_>,
    observed: &[u8],
    ml_y: &LY,
    ml_d: &LD,
    ml_s: &LS,
    cfg: &IpcwConfig,
) -> Result<IpcwResult, IpcwError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
    LS: NuisanceLearner + Sync,
{
    let (n, n_observed) = validate_ipcw_inputs(panel, observed, cfg)?;
    let mut rep_outs = Vec::with_capacity(cfg.n_reps);
    for r in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((r as u64).wrapping_mul(10_007));
        let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
        let fold_outs: Vec<FoldIpcwOut> = folds
            .into_par_iter()
            .map(|fold| {
                let prep = prepare_ipcw_fold(panel, observed, fold, ml_s, cfg)?;
                fit_ipcw_fold_par(prep, ml_y, ml_d)
            })
            .collect::<Result<Vec<_>, _>>()?;
        rep_outs.push(assemble_ipcw_rep(panel, fold_outs, n, n_observed, cfg)?);
    }
    aggregate_ipcw_reps(rep_outs)
}

/// Sequential counterpart to `fit_ipcw_parallel` for non-Sync host callbacks.
pub fn fit_ipcw_sequential<LY, LD, LS>(
    panel: &PanelView<'_>,
    observed: &[u8],
    ml_y: &LY,
    ml_d: &LD,
    ml_s: &LS,
    cfg: &IpcwConfig,
) -> Result<IpcwResult, IpcwError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
    LS: NuisanceLearner,
{
    let (n, n_observed) = validate_ipcw_inputs(panel, observed, cfg)?;
    let mut rep_outs = Vec::with_capacity(cfg.n_reps);
    for r in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((r as u64).wrapping_mul(10_007));
        let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
        let mut fold_outs = Vec::with_capacity(folds.len());
        for fold in folds {
            let prep = prepare_ipcw_fold(panel, observed, fold, ml_s, cfg)?;
            fold_outs.push(fit_ipcw_fold_seq(prep, ml_y, ml_d)?);
        }
        rep_outs.push(assemble_ipcw_rep(panel, fold_outs, n, n_observed, cfg)?);
    }
    aggregate_ipcw_reps(rep_outs)
}

struct FoldIpcwOut {
    obs_idx: Vec<usize>,
    pi_hat: Vec<f64>,
    y_tilde: Vec<f64>,
    d_tilde: Vec<f64>,
}

struct RepIpcwOut {
    theta: f64,
    variance: f64,
    res: IpcwResult,
}

fn validate_ipcw_inputs(
    panel: &PanelView<'_>,
    observed: &[u8],
    cfg: &IpcwConfig,
) -> Result<(usize, usize), IpcwError> {
    panel.validate_strict()?;
    let n = panel.n_obs();
    if observed.len() != n {
        return Err(IpcwError::ObservedLengthMismatch {
            actual: observed.len(),
            expected: n,
        });
    }
    if !(0.0 < cfg.trimming_threshold && cfg.trimming_threshold < 0.5) {
        return Err(IpcwError::InvalidTrimming(cfg.trimming_threshold));
    }
    if cfg.n_reps == 0 {
        return Err(IpcwError::InvalidReps);
    }

    let mut n_observed = 0usize;
    for (row, &ov) in observed.iter().enumerate() {
        if ov > 1 {
            return Err(IpcwError::InvalidObservedValue { row, value: ov });
        }
        if ov == 1 {
            n_observed += 1;
        }
    }
    if n_observed < 4 {
        return Err(IpcwError::InsufficientObservedRows { actual: n_observed });
    }
    Ok((n, n_observed))
}

fn assemble_ipcw_rep(
    panel: &PanelView<'_>,
    fold_outs: Vec<FoldIpcwOut>,
    n: usize,
    n_observed: usize,
    cfg: &IpcwConfig,
) -> Result<RepIpcwOut, IpcwError> {
    // Gather observed predictions sorted cleanly by source panel index.
    let mut combined: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(n_observed);
    for fo in fold_outs {
        for k in 0..fo.obs_idx.len() {
            combined.push((fo.obs_idx[k], fo.pi_hat[k], fo.y_tilde[k], fo.d_tilde[k]));
        }
    }
    combined.sort_unstable_by_key(|t| t.0);
    if combined.len() < 4 {
        return Err(IpcwError::InsufficientObservedRows {
            actual: combined.len(),
        });
    }

    let obs_indices: Vec<usize> = combined.iter().map(|t| t.0).collect();
    let raw_inv_p: Vec<f64> = combined.iter().map(|t| 1.0 / t.1).collect();
    let mean_inv_p = raw_inv_p.iter().sum::<f64>() / (obs_indices.len() as f64);
    let weights: Vec<f64> = raw_inv_p.iter().map(|&v| v / mean_inv_p).collect();
    let min_propensity = combined.iter().map(|t| t.1).fold(f64::INFINITY, f64::min);

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    let mut sum_w = 0.0_f64;
    let mut sum_w2 = 0.0_f64;
    for (k, &(_, _, yt, dt)) in combined.iter().enumerate() {
        let w = weights[k];
        num += w * dt * yt;
        den += w * dt * dt;
        sum_w += w;
        sum_w2 += w * w;
    }
    if !den.is_finite() || den <= 1e-12 {
        return Err(IpcwError::DegenerateTreatmentVariance { ss: den });
    }
    let theta = num / den;
    let n_obs_f = obs_indices.len() as f64;
    let jacobian = -den / n_obs_f;

    let mut scores = Vec::with_capacity(obs_indices.len());
    let mut score_mat = Mat::<f64>::zeros(obs_indices.len(), 1);
    for (k, &(_, _, yt, dt)) in combined.iter().enumerate() {
        let psi = weights[k] * dt * (yt - theta * dt);
        scores.push(psi);
        score_mat[(k, 0)] = psi;
    }
    let mut jac_mat = Mat::<f64>::zeros(1, 1);
    jac_mat[(0, 0)] = jacobian;

    let eff_cl = panel.effective_clusters();
    let cl_obs_owned: Vec<Vec<u32>> = eff_cl
        .iter()
        .map(|c| obs_indices.iter().map(|&idx| c[idx]).collect())
        .collect();
    let cl_obs_refs: Vec<&[u32]> = cl_obs_owned.iter().map(|v| v.as_slice()).collect();

    let vce_meta = compute_cgm_vce(score_mat.as_ref(), jac_mat.as_ref(), &cl_obs_refs, &cfg.vce)?;
    let se = vce_meta.se[0];
    let ess = if sum_w2 > 1e-15 {
        (sum_w * sum_w) / sum_w2
    } else {
        n_obs_f
    };

    let res = IpcwResult {
        theta,
        se,
        n_total: n,
        n_observed: obs_indices.len(),
        attrition_rate: 1.0 - (obs_indices.len() as f64) / (n as f64),
        effective_sample_size: ess,
        min_propensity,
        min_clusters: vce_meta.min_clusters,
        weights,
        scores,
        jacobian,
        observed_indices: obs_indices,
        vce_meta,
    };
    Ok(RepIpcwOut {
        theta,
        variance: se * se,
        res,
    })
}

fn aggregate_ipcw_reps(mut rep_outs: Vec<RepIpcwOut>) -> Result<IpcwResult, IpcwError> {
    if rep_outs.len() == 1 {
        return Ok(rep_outs.into_iter().next().expect("single rep").res);
    }

    let mut thetas: Vec<f64> = rep_outs.iter().map(|r| r.theta).collect();
    thetas.sort_by(|a, b| a.total_cmp(b));
    let mid = thetas.len() / 2;
    let theta_med = if thetas.len() % 2 == 1 {
        thetas[mid]
    } else {
        0.5 * (thetas[mid - 1] + thetas[mid])
    };
    let mut adj_vars: Vec<f64> = rep_outs
        .iter()
        .map(|r| {
            let d = r.theta - theta_med;
            r.variance + d * d
        })
        .collect();
    adj_vars.sort_by(|a, b| a.total_cmp(b));
    let var_med = if adj_vars.len() % 2 == 1 {
        adj_vars[mid]
    } else {
        0.5 * (adj_vars[mid - 1] + adj_vars[mid])
    };
    let mut best_idx = 0usize;
    let mut best_dist = f64::INFINITY;
    for (idx, r) in rep_outs.iter().enumerate() {
        let d = (r.theta - theta_med).abs();
        if d < best_dist {
            best_dist = d;
            best_idx = idx;
        }
    }
    let mut chosen = rep_outs.swap_remove(best_idx).res;
    chosen.theta = theta_med;
    chosen.se = var_med.max(0.0).sqrt();
    Ok(chosen)
}

struct PreparedIpcwFold {
    test_obs_idx: Vec<usize>,
    test_pi_hat: Vec<f64>,
    train_w: Vec<f64>,
    x_tr: Mat<f64>,
    y_tr: Vec<f64>,
    d_tr: Vec<f64>,
    x_te: Mat<f64>,
    y_te: Vec<f64>,
    d_te: Vec<f64>,
}

fn prepare_ipcw_fold<LS>(
    panel: &PanelView<'_>,
    observed: &[u8],
    fold: PanelFold,
    ml_s: &LS,
    cfg: &IpcwConfig,
) -> Result<Option<PreparedIpcwFold>, IpcwError>
where
    LS: NuisanceLearner,
{
    let tr = &fold.train_idx;
    let te = &fold.test_idx;

    // 1. Cross-fit retention / survival propensity s = P(observed = 1 | X) on full fold rows.
    let x_s_tr = build_survival_features(panel, tr, cfg.fe_strategy);
    let x_s_te = build_survival_features(panel, te, cfg.fe_strategy);
    let s_tr: Vec<f64> = tr.iter().map(|&i| observed[i] as f64).collect();
    let mut pi_te_all = vec![0.0_f64; te.len()];
    ml_s.fit_predict(x_s_tr.as_ref(), &s_tr, x_s_te.as_ref(), &mut pi_te_all)?;

    let mut pi_tr_all = vec![0.0_f64; tr.len()];
    ml_s.fit_predict(x_s_tr.as_ref(), &s_tr, x_s_tr.as_ref(), &mut pi_tr_all)?;

    let train_obs: Vec<usize> = tr.iter().copied().filter(|&i| observed[i] == 1).collect();
    let mut test_obs_idx = Vec::new();
    let mut test_pi_hat = Vec::new();
    for (pos, &row) in te.iter().enumerate() {
        if observed[row] == 1 {
            test_obs_idx.push(row);
            test_pi_hat.push(pi_te_all[pos].clamp(cfg.trimming_threshold, 1.0));
        }
    }
    if test_obs_idx.is_empty() {
        return Ok(None);
    }
    if train_obs.len() < 4 {
        return Err(IpcwError::InsufficientObservedRows {
            actual: train_obs.len(),
        });
    }

    let mut train_w = Vec::with_capacity(train_obs.len());
    for (pos, &row) in tr.iter().enumerate() {
        if observed[row] == 1 {
            let p = pi_tr_all[pos].clamp(cfg.trimming_threshold, 1.0);
            train_w.push(1.0 / p);
        }
    }
    let w_tr_mean = train_w.iter().sum::<f64>() / (train_w.len() as f64);
    for w in &mut train_w {
        *w /= w_tr_mean;
    }

    let test_inv_p: Vec<f64> = test_pi_hat.iter().map(|&p| 1.0 / p).collect();
    let w_te_mean = test_inv_p.iter().sum::<f64>() / (test_inv_p.len() as f64);
    let test_w: Vec<f64> = test_inv_p.iter().map(|&v| v / w_te_mean).collect();

    let (x_tr, y_tr, d_tr) = prepare_obs_subset(panel, &train_obs, Some(&train_w), cfg)?;
    let (x_te, y_te, d_te) = prepare_obs_subset(panel, &test_obs_idx, Some(&test_w), cfg)?;

    Ok(Some(PreparedIpcwFold {
        test_obs_idx,
        test_pi_hat,
        train_w,
        x_tr,
        y_tr,
        d_tr,
        x_te,
        y_te,
        d_te,
    }))
}

fn fit_ipcw_fold_par<LY, LD>(
    prep_opt: Option<PreparedIpcwFold>,
    ml_y: &LY,
    ml_d: &LD,
) -> Result<FoldIpcwOut, IpcwError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    let Some(prep) = prep_opt else {
        return Ok(FoldIpcwOut {
            obs_idx: Vec::new(),
            pi_hat: Vec::new(),
            y_tilde: Vec::new(),
            d_tilde: Vec::new(),
        });
    };
    let n_te_obs = prep.test_obs_idx.len();
    let mut y_hat = vec![0.0_f64; n_te_obs];
    let mut d_hat = vec![0.0_f64; n_te_obs];

    if prep.x_tr.ncols() == 0 {
        let denom = prep.train_w.len() as f64;
        y_hat.fill(
            prep.y_tr
                .iter()
                .zip(&prep.train_w)
                .map(|(&y, &w)| y * w)
                .sum::<f64>()
                / denom,
        );
        d_hat.fill(
            prep.d_tr
                .iter()
                .zip(&prep.train_w)
                .map(|(&d, &w)| d * w)
                .sum::<f64>()
                / denom,
        );
    } else {
        let (ry, rd) = rayon::join(
            || {
                ml_y.fit_predict(
                    prep.x_tr.as_ref(),
                    &prep.y_tr,
                    prep.x_te.as_ref(),
                    &mut y_hat,
                )
            },
            || {
                ml_d.fit_predict(
                    prep.x_tr.as_ref(),
                    &prep.d_tr,
                    prep.x_te.as_ref(),
                    &mut d_hat,
                )
            },
        );
        ry?;
        rd?;
    }

    let y_tilde = prep.y_te.iter().zip(&y_hat).map(|(&a, &b)| a - b).collect();
    let d_tilde = prep.d_te.iter().zip(&d_hat).map(|(&a, &b)| a - b).collect();
    Ok(FoldIpcwOut {
        obs_idx: prep.test_obs_idx,
        pi_hat: prep.test_pi_hat,
        y_tilde,
        d_tilde,
    })
}

fn fit_ipcw_fold_seq<LY, LD>(
    prep_opt: Option<PreparedIpcwFold>,
    ml_y: &LY,
    ml_d: &LD,
) -> Result<FoldIpcwOut, IpcwError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    let Some(prep) = prep_opt else {
        return Ok(FoldIpcwOut {
            obs_idx: Vec::new(),
            pi_hat: Vec::new(),
            y_tilde: Vec::new(),
            d_tilde: Vec::new(),
        });
    };
    let n_te_obs = prep.test_obs_idx.len();
    let mut y_hat = vec![0.0_f64; n_te_obs];
    let mut d_hat = vec![0.0_f64; n_te_obs];

    if prep.x_tr.ncols() == 0 {
        let denom = prep.train_w.len() as f64;
        y_hat.fill(
            prep.y_tr
                .iter()
                .zip(&prep.train_w)
                .map(|(&y, &w)| y * w)
                .sum::<f64>()
                / denom,
        );
        d_hat.fill(
            prep.d_tr
                .iter()
                .zip(&prep.train_w)
                .map(|(&d, &w)| d * w)
                .sum::<f64>()
                / denom,
        );
    } else {
        ml_y.fit_predict(
            prep.x_tr.as_ref(),
            &prep.y_tr,
            prep.x_te.as_ref(),
            &mut y_hat,
        )?;
        ml_d.fit_predict(
            prep.x_tr.as_ref(),
            &prep.d_tr,
            prep.x_te.as_ref(),
            &mut d_hat,
        )?;
    }

    let y_tilde = prep.y_te.iter().zip(&y_hat).map(|(&a, &b)| a - b).collect();
    let d_tilde = prep.d_te.iter().zip(&d_hat).map(|(&a, &b)| a - b).collect();
    Ok(FoldIpcwOut {
        obs_idx: prep.test_obs_idx,
        pi_hat: prep.test_pi_hat,
        y_tilde,
        d_tilde,
    })
}

fn build_survival_features(
    panel: &PanelView<'_>,
    rows: &[usize],
    strategy: FeStrategy,
) -> Mat<f64> {
    let n = rows.len();
    let p = panel.x.ncols();
    let include_cre = matches!(strategy, FeStrategy::Cre { .. });
    let out_cols = if include_cre { p * 2 } else { p.max(1) };
    let mut mat = Mat::<f64>::zeros(n, out_cols);
    if p == 0 {
        for r in 0..n {
            mat[(r, 0)] = 1.0;
        }
        return mat;
    }
    for (r, &row) in rows.iter().enumerate() {
        for c in 0..p {
            mat[(r, c)] = panel.x[(row, c)];
        }
    }
    if include_cre {
        append_unit_means(mat.as_mut(), panel.unit_id, rows, p);
    }
    mat
}

fn prepare_obs_subset(
    panel: &PanelView<'_>,
    rows: &[usize],
    weights: Option<&[f64]>,
    cfg: &IpcwConfig,
) -> Result<(Mat<f64>, Vec<f64>, Vec<f64>), IpcwError> {
    let n = rows.len();
    let p = panel.x.ncols();
    let mut y: Vec<f64> = rows.iter().map(|&i| panel.y[i]).collect();
    let mut d: Vec<f64> = rows.iter().map(|&i| panel.d[i]).collect();

    match cfg.fe_strategy {
        FeStrategy::None => {
            let mut x = Mat::<f64>::zeros(n, p);
            copy_rows(&mut x, panel.x, rows, p);
            Ok((x, y, d))
        }
        FeStrategy::Cre { include_time_means } => {
            let cols = p * if include_time_means { 3 } else { 2 };
            let mut x = Mat::<f64>::zeros(n, cols);
            copy_rows(&mut x, panel.x, rows, p);
            append_unit_means(x.as_mut(), panel.unit_id, rows, p);
            if include_time_means {
                append_unit_means(x.as_mut(), panel.time_id, rows, 2 * p);
            }
            Ok((x, y, d))
        }
        FeStrategy::Within | FeStrategy::FirstDifference => {
            let mut x = Mat::<f64>::zeros(n, p);
            copy_rows(&mut x, panel.x, rows, p);
            let eff_fe: Vec<&[u32]> = if panel.fe_groups.is_empty() {
                vec![panel.unit_id, panel.time_id]
            } else {
                panel.fe_groups.clone()
            };
            let fe_sub: Vec<Vec<u32>> = eff_fe
                .iter()
                .map(|g| rows.iter().map(|&i| g[i]).collect())
                .collect();
            let fe_refs: Vec<&[u32]> = fe_sub.iter().map(|v| v.as_slice()).collect();
            let solver = HdfeSolver::new(&fe_refs, n, weights)?;
            solver.demean_col_in_place(&mut y, &cfg.hdfe)?;
            solver.demean_col_in_place(&mut d, &cfg.hdfe)?;
            if p > 0 {
                x = solver.demean_matrix(x.as_ref(), &cfg.hdfe)?;
            }
            Ok((x, y, d))
        }
    }
}

fn copy_rows(dst: &mut Mat<f64>, src: MatRef<'_, f64>, rows: &[usize], p: usize) {
    for (r, &row) in rows.iter().enumerate() {
        for c in 0..p {
            dst[(r, c)] = src[(row, c)];
        }
    }
}

fn append_unit_means(mut mat: faer::MatMut<'_, f64>, grp: &[u32], rows: &[usize], offset: usize) {
    let p = offset.min(mat.ncols() - offset);
    let mut sums: HashMap<u32, (Vec<f64>, usize)> = HashMap::new();
    for (r, &row) in rows.iter().enumerate() {
        let g = grp[row];
        let entry = sums.entry(g).or_insert_with(|| (vec![0.0_f64; p], 0));
        for c in 0..p {
            entry.0[c] += mat[(r, c)];
        }
        entry.1 += 1;
    }
    for (r, &row) in rows.iter().enumerate() {
        let (ref s, cnt) = sums[&grp[row]];
        let inv = 1.0 / (cnt as f64);
        for c in 0..p {
            mat[(r, offset + c)] = s[c] * inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::OwnedPanel;
    use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner};
    use crate::learners::gbdt::{GbdtConfig, GbdtLearner};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn ipcw_reduces_selective_attrition_bias_and_matches_sequential() {
        let mut rng = ChaCha8Rng::seed_from_u64(202615);
        let (n_u, n_t, p) = (180usize, 8usize, 3usize);
        let n = n_u * n_t;

        let mut unit_id = Vec::with_capacity(n);
        let mut time_id = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, p);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut obs = Vec::with_capacity(n);

        // True population average causal slope across x0 in [-1.5, 1.5] is E[1.0 + 0.8 * x0] = 1.0.
        // Selective attrition keeps observations with high x0 at rate ~0.88 and low x0 at rate ~0.22,
        // biasing naive complete-case estimation strongly upward unless IPCW reweights surviving units.
        for i in 0..n_u {
            let alpha_i = rng.gen_range(-0.6..0.6);
            for t in 0..n_t {
                let row = i * n_t + t;
                unit_id.push(i as u32);
                time_id.push(t as u32);
                let x0 = rng.gen_range(-1.5..1.5);
                let x1 = rng.gen_range(-1.0..1.0);
                let x2 = rng.gen_range(-1.0..1.0);
                x[(row, 0)] = x0;
                x[(row, 1)] = x1;
                x[(row, 2)] = x2;

                let di = 0.5 * x0 + 0.4 * alpha_i + rng.gen_range(-0.8..0.8);
                let theta_i = 1.0 + 0.8 * x0;
                let yi = theta_i * di + 0.6 * x0 - 0.4 * x1 + alpha_i + rng.gen_range(-0.4..0.4);
                let p_obs = 1.0 / (1.0 + (-1.3 * x0).exp());
                let keep = u8::from(rng.gen::<f64>() < p_obs);
                d.push(di);
                y.push(yi);
                obs.push(keep);
            }
        }

        let owned = OwnedPanel {
            y,
            d,
            x,
            z: None,
            unit_id: unit_id.clone(),
            time_id: time_id.clone(),
            fe_groups: vec![unit_id.clone(), time_id.clone()],
            clusters: vec![unit_id, time_id],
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

        let learner_s = GbdtLearner::new(GbdtConfig {
            n_estimators: 60,
            max_depth: 3,
            learning_rate: 0.08,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let ipcw_cfg = IpcwConfig::default();
        let rp = fit_ipcw_parallel(&view, &obs, &learner, &learner, &learner_s, &ipcw_cfg).unwrap();
        let rs =
            fit_ipcw_sequential(&view, &obs, &learner, &learner, &learner_s, &ipcw_cfg).unwrap();

        // Compare against naive unweighted complete-case PLPR slope over observed rows.
        let cc_idx: Vec<usize> = obs
            .iter()
            .enumerate()
            .filter(|&(_, &o)| o == 1)
            .map(|(i, _)| i)
            .collect();
        let cc_n = cc_idx.len();
        let mut cc_x = Mat::<f64>::zeros(cc_n, p);
        for (r, &idx) in cc_idx.iter().enumerate() {
            for c in 0..p {
                cc_x[(r, c)] = owned.x[(idx, c)];
            }
        }
        let cc_panel = OwnedPanel {
            y: cc_idx.iter().map(|&i| owned.y[i]).collect(),
            d: cc_idx.iter().map(|&i| owned.d[i]).collect(),
            x: cc_x,
            z: None,
            unit_id: cc_idx.iter().map(|&i| owned.unit_id[i]).collect(),
            time_id: cc_idx.iter().map(|&i| owned.time_id[i]).collect(),
            fe_groups: vec![
                cc_idx.iter().map(|&i| owned.unit_id[i]).collect(),
                cc_idx.iter().map(|&i| owned.time_id[i]).collect(),
            ],
            clusters: vec![
                cc_idx.iter().map(|&i| owned.unit_id[i]).collect(),
                cc_idx.iter().map(|&i| owned.time_id[i]).collect(),
            ],
        };
        let naive_plpr = crate::estimators::plpr::fit_plpr_parallel(
            &cc_panel.as_view(),
            &learner,
            &learner,
            &crate::estimators::plpr::PlprConfig {
                fe_strategy: FeStrategy::Cre {
                    include_time_means: false,
                },
                resampling: ResamplingStrategy::UnitKFold { k_unit: 5 },
                ..Default::default()
            },
        )
        .unwrap();

        assert!(rp.attrition_rate > 0.25);
        assert!(rp.min_propensity >= ipcw_cfg.trimming_threshold);
        assert!(
            (naive_plpr.theta - 1.0).abs() > 0.20,
            "expected selective bias in naive complete-case, got {}",
            naive_plpr.theta
        );
        assert!((rp.theta - 1.0).abs() < 0.16, "IPCW theta = {}", rp.theta);
        assert!((rp.theta - 1.0).abs() < 0.65 * (naive_plpr.theta - 1.0).abs());
        assert!((rp.theta - rs.theta).abs() < 1e-12);
        assert!((rp.se - rs.se).abs() < 1e-12);
    }
}

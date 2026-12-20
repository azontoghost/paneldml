// crates/paneldml-core/src/estimators/irm.rs
use crate::data::{DataError, PanelView};
use crate::learners::{CoreError, NuisanceLearner};
use crate::resampling::{generate_folds, PanelFold, ResamplingError, ResamplingStrategy};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, CgmVceResult, VceError};
use faer::{Mat, MatRef};
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum IrmError {
    #[error("panel data validation failed: {0}")]
    Data(#[from] DataError),
    #[error("panel cross-fitting failed: {0}")]
    Resampling(#[from] ResamplingError),
    #[error("nuisance learner failed: {0}")]
    Learner(#[from] CoreError),
    #[error("clustered VCE estimation failed: {0}")]
    Vce(#[from] VceError),
    #[error("IRM requires binary treatment D in {{0, 1}}; got {value} at row {row}")]
    NonBinaryTreatment { row: usize, value: f64 },
    #[error("fold {fold_id} lacks both treated (D=1) and control (D=0) training units")]
    NoTreatedOrControlInFold { fold_id: usize },
    #[error("trimming_threshold must lie strictly in (0, 0.5), got {0}")]
    InvalidTrimming(f64),
    #[error("n_reps must be at least 1")]
    InvalidReps,
    #[error("zero treated observations in sample; cannot estimate ATT")]
    ZeroTreatedShare,
}

/// Compile-time enforcement: nonlinear binary-treatment IRM forbids linear Within demeaning
/// (which breaks binary support D in {0, 1}). Only Mundlak/CRE augmentation or None is valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IrmFeStrategy {
    None,
    #[default]
    Cre,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IrmEstimand {
    /// Full AIPW score: requires g0_hat, g1_hat, and m_hat.
    #[default]
    Ate,
    /// ATT score: skips g1_hat completely (halves outcome-learner runtime).
    Att,
}

pub type IrmTarget = IrmEstimand;

#[derive(Debug, Clone)]
pub struct IrmConfig {
    pub fe_strategy: IrmFeStrategy,
    pub estimand: IrmEstimand,
    pub resampling: ResamplingStrategy,
    pub vce: CgmConfig,
    pub n_reps: usize,
    pub trimming_threshold: f64,
    pub normalize_ipw: bool,
    pub seed: u64,
}

impl Default for IrmConfig {
    fn default() -> Self {
        Self {
            fe_strategy: IrmFeStrategy::Cre,
            estimand: IrmEstimand::Ate,
            resampling: ResamplingStrategy::TwoWayKFold {
                k_unit: 5,
                k_time: 5,
                embargo: 0,
            },
            vce: CgmConfig::default(),
            n_reps: 1,
            trimming_threshold: 0.01,
            normalize_ipw: true,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PropensityAudit {
    pub min_propensity: f64,
    pub max_propensity: f64,
    pub trimmed_low: usize,
    pub trimmed_high: usize,
    pub brier_score: f64,
}

#[derive(Debug, Clone)]
pub struct IrmRepResult {
    pub theta: f64,
    pub se: f64,
    pub variance: f64,
    pub pseudo_outcomes: Vec<f64>,
    pub scores: Vec<f64>,
    pub jacobian: f64,
    pub propensity_audit: PropensityAudit,
    pub vce_meta: CgmVceResult,
}

#[derive(Debug, Clone)]
pub struct IrmResult {
    pub theta: f64,
    pub se: f64,
    pub t_stat: f64,
    pub p_value: f64,
    pub n_obs: usize,
    pub min_clusters: usize,
    pub pseudo_outcomes: Vec<f64>,
    pub scores: Vec<f64>,
    pub jacobian: f64,
    pub propensity_audit: PropensityAudit,
    pub vce_meta: CgmVceResult,
    pub reps: Vec<IrmRepResult>,
}

struct IrmFoldPreds {
    test_idx: Vec<usize>,
    g0_hat: Vec<f64>,
    g1_hat: Option<Vec<f64>>,
    m_raw: Vec<f64>,
}

/// Fits Panel Interactive Regression Model (IRM) for ATE or ATT using parallel Rayon cross-fitting,
/// optional fold-isolated CRE augmentation, Hájek IPW stabilization, and multi-way CGM VCE.
pub fn fit_irm_parallel<LG0, LG1, LM>(
    panel: &PanelView<'_>,
    ml_g0: &LG0,
    ml_g1: &LG1,
    ml_m: &LM,
    cfg: &IrmConfig,
) -> Result<IrmResult, IrmError>
where
    LG0: NuisanceLearner + Sync,
    LG1: NuisanceLearner + Sync,
    LM: NuisanceLearner + Sync,
{
    validate_irm_inputs(panel, cfg)?;
    let clusters = panel.effective_clusters();
    let mut reps = Vec::with_capacity(cfg.n_reps);

    for s in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
        let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
        let fold_preds: Vec<IrmFoldPreds> = folds
            .into_par_iter()
            .map(|fold| eval_irm_fold_parallel(panel, fold, ml_g0, ml_g1, ml_m, cfg))
            .collect::<Result<_, _>>()?;
        reps.push(assemble_irm_rep(panel, fold_preds, &clusters, cfg)?);
    }

    Ok(aggregate_irm_reps(reps, panel.n_obs()))
}

/// Sequential variant of `fit_irm_parallel` for main-thread host learner callbacks.
pub fn fit_irm_sequential<LG0, LG1, LM>(
    panel: &PanelView<'_>,
    ml_g0: &LG0,
    ml_g1: &LG1,
    ml_m: &LM,
    cfg: &IrmConfig,
) -> Result<IrmResult, IrmError>
where
    LG0: NuisanceLearner,
    LG1: NuisanceLearner,
    LM: NuisanceLearner,
{
    validate_irm_inputs(panel, cfg)?;
    let clusters = panel.effective_clusters();
    let mut reps = Vec::with_capacity(cfg.n_reps);

    for s in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
        let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
        let mut fold_preds = Vec::with_capacity(folds.len());
        for fold in folds {
            fold_preds.push(eval_irm_fold_sequential(
                panel, fold, ml_g0, ml_g1, ml_m, cfg,
            )?);
        }
        reps.push(assemble_irm_rep(panel, fold_preds, &clusters, cfg)?);
    }

    Ok(aggregate_irm_reps(reps, panel.n_obs()))
}

fn validate_irm_inputs(panel: &PanelView<'_>, cfg: &IrmConfig) -> Result<(), IrmError> {
    panel.validate_strict()?;
    for (i, &di) in panel.d.iter().enumerate() {
        if (di - 0.0).abs() > 1e-12 && (di - 1.0).abs() > 1e-12 {
            return Err(IrmError::NonBinaryTreatment { row: i, value: di });
        }
    }
    if !cfg.trimming_threshold.is_finite()
        || cfg.trimming_threshold <= 0.0
        || cfg.trimming_threshold >= 0.5
    {
        return Err(IrmError::InvalidTrimming(cfg.trimming_threshold));
    }
    if cfg.n_reps == 0 {
        return Err(IrmError::InvalidReps);
    }
    Ok(())
}

fn eval_irm_fold_parallel<LG0, LG1, LM>(
    panel: &PanelView<'_>,
    fold: PanelFold,
    ml_g0: &LG0,
    ml_g1: &LG1,
    ml_m: &LM,
    cfg: &IrmConfig,
) -> Result<IrmFoldPreds, IrmError>
where
    LG0: NuisanceLearner + Sync,
    LG1: NuisanceLearner + Sync,
    LM: NuisanceLearner + Sync,
{
    let x_tr = build_irm_features(panel, &fold.train_idx, cfg.fe_strategy);
    let x_te = build_irm_features(panel, &fold.test_idx, cfg.fe_strategy);
    let (x0, y0, x1, y1, d_tr) =
        split_treated_control(panel, &fold.train_idx, x_tr.as_ref(), fold.fold_id)?;
    let n_te = fold.test_idx.len();

    let mut m_raw = vec![0.0_f64; n_te];
    let mut g0_hat = vec![0.0_f64; n_te];

    match cfg.estimand {
        IrmEstimand::Ate => {
            let mut g1_hat = vec![0.0_f64; n_te];
            let (rm, (rg0, rg1)) = rayon::join(
                || ml_m.fit_predict(x_tr.as_ref(), &d_tr, x_te.as_ref(), &mut m_raw),
                || {
                    rayon::join(
                        || ml_g0.fit_predict(x0.as_ref(), &y0, x_te.as_ref(), &mut g0_hat),
                        || ml_g1.fit_predict(x1.as_ref(), &y1, x_te.as_ref(), &mut g1_hat),
                    )
                },
            );
            rm?;
            rg0?;
            rg1?;
            Ok(IrmFoldPreds {
                test_idx: fold.test_idx,
                g0_hat,
                g1_hat: Some(g1_hat),
                m_raw,
            })
        }
        IrmEstimand::Att => {
            let (rm, rg0) = rayon::join(
                || ml_m.fit_predict(x_tr.as_ref(), &d_tr, x_te.as_ref(), &mut m_raw),
                || ml_g0.fit_predict(x0.as_ref(), &y0, x_te.as_ref(), &mut g0_hat),
            );
            rm?;
            rg0?;
            Ok(IrmFoldPreds {
                test_idx: fold.test_idx,
                g0_hat,
                g1_hat: None,
                m_raw,
            })
        }
    }
}

fn eval_irm_fold_sequential<LG0, LG1, LM>(
    panel: &PanelView<'_>,
    fold: PanelFold,
    ml_g0: &LG0,
    ml_g1: &LG1,
    ml_m: &LM,
    cfg: &IrmConfig,
) -> Result<IrmFoldPreds, IrmError>
where
    LG0: NuisanceLearner,
    LG1: NuisanceLearner,
    LM: NuisanceLearner,
{
    let x_tr = build_irm_features(panel, &fold.train_idx, cfg.fe_strategy);
    let x_te = build_irm_features(panel, &fold.test_idx, cfg.fe_strategy);
    let (x0, y0, x1, y1, d_tr) =
        split_treated_control(panel, &fold.train_idx, x_tr.as_ref(), fold.fold_id)?;
    let n_te = fold.test_idx.len();

    let mut m_raw = vec![0.0_f64; n_te];
    let mut g0_hat = vec![0.0_f64; n_te];
    ml_m.fit_predict(x_tr.as_ref(), &d_tr, x_te.as_ref(), &mut m_raw)?;
    ml_g0.fit_predict(x0.as_ref(), &y0, x_te.as_ref(), &mut g0_hat)?;

    let g1_hat = if cfg.estimand == IrmEstimand::Ate {
        let mut g1 = vec![0.0_f64; n_te];
        ml_g1.fit_predict(x1.as_ref(), &y1, x_te.as_ref(), &mut g1)?;
        Some(g1)
    } else {
        None
    };

    Ok(IrmFoldPreds {
        test_idx: fold.test_idx,
        g0_hat,
        g1_hat,
        m_raw,
    })
}

fn split_treated_control(
    panel: &PanelView<'_>,
    train_idx: &[usize],
    x_tr: MatRef<'_, f64>,
    fold_id: usize,
) -> Result<(Mat<f64>, Vec<f64>, Mat<f64>, Vec<f64>, Vec<f64>), IrmError> {
    let p = x_tr.ncols();
    let mut idx0 = Vec::new();
    let mut idx1 = Vec::new();
    let mut d_tr = Vec::with_capacity(train_idx.len());

    for (pos, &r) in train_idx.iter().enumerate() {
        let d_val = if panel.d[r] > 0.5 { 1.0 } else { 0.0 };
        d_tr.push(d_val);
        if d_val > 0.5 {
            idx1.push((pos, r));
        } else {
            idx0.push((pos, r));
        }
    }
    if idx0.len() < 2 || idx1.len() < 2 {
        return Err(IrmError::NoTreatedOrControlInFold { fold_id });
    }

    let mut x0 = Mat::<f64>::zeros(idx0.len(), p);
    let mut y0 = Vec::with_capacity(idx0.len());
    for (k, &(pos, r)) in idx0.iter().enumerate() {
        y0.push(panel.y[r]);
        for j in 0..p {
            x0[(k, j)] = x_tr[(pos, j)];
        }
    }

    let mut x1 = Mat::<f64>::zeros(idx1.len(), p);
    let mut y1 = Vec::with_capacity(idx1.len());
    for (k, &(pos, r)) in idx1.iter().enumerate() {
        y1.push(panel.y[r]);
        for j in 0..p {
            x1[(k, j)] = x_tr[(pos, j)];
        }
    }

    Ok((x0, y0, x1, y1, d_tr))
}

fn build_irm_features(panel: &PanelView<'_>, rows: &[usize], strategy: IrmFeStrategy) -> Mat<f64> {
    let m = rows.len();
    let p = panel.x.ncols();
    let mut x_sub = Mat::<f64>::zeros(m, p);
    for (pos, &r) in rows.iter().enumerate() {
        for j in 0..p {
            x_sub[(pos, j)] = panel.x[(r, j)];
        }
    }
    if strategy == IrmFeStrategy::None || p == 0 {
        return x_sub;
    }

    let mut acc: HashMap<u32, (Vec<f64>, usize)> = HashMap::new();
    for (pos, &r) in rows.iter().enumerate() {
        let uid = panel.unit_id[r];
        let entry = acc.entry(uid).or_insert_with(|| (vec![0.0_f64; p], 0));
        for j in 0..p {
            entry.0[j] += x_sub[(pos, j)];
        }
        entry.1 += 1;
    }
    let means: HashMap<u32, Vec<f64>> = acc
        .into_iter()
        .map(|(uid, (mut sums, cnt))| {
            let inv = 1.0 / (cnt as f64);
            for v in &mut sums {
                *v *= inv;
            }
            (uid, sums)
        })
        .collect();

    let mut out = Mat::<f64>::zeros(m, 2 * p);
    for (pos, &r) in rows.iter().enumerate() {
        let mrow = &means[&panel.unit_id[r]];
        for j in 0..p {
            out[(pos, j)] = x_sub[(pos, j)];
            out[(pos, p + j)] = mrow[j];
        }
    }
    out
}

fn assemble_irm_rep(
    panel: &PanelView<'_>,
    fold_preds: Vec<IrmFoldPreds>,
    clusters: &[&[u32]],
    cfg: &IrmConfig,
) -> Result<IrmRepResult, IrmError> {
    let n = panel.n_obs();
    let mut g0_hat = vec![0.0_f64; n];
    let mut g1_hat = if cfg.estimand == IrmEstimand::Ate {
        Some(vec![0.0_f64; n])
    } else {
        None
    };
    let mut m_raw = vec![0.0_f64; n];

    for fp in fold_preds {
        for (pos, &row) in fp.test_idx.iter().enumerate() {
            g0_hat[row] = fp.g0_hat[pos];
            m_raw[row] = fp.m_raw[pos];
            if let (Some(ref mut dst), Some(src)) = (g1_hat.as_mut(), fp.g1_hat.as_ref()) {
                dst[row] = src[pos];
            }
        }
    }

    let eps = cfg.trimming_threshold;
    let mut trimmed_low = 0usize;
    let mut trimmed_high = 0usize;
    let mut brier_sum = 0.0_f64;
    let mut min_prop = f64::INFINITY;
    let mut max_prop = f64::NEG_INFINITY;

    let mut m_clip = Vec::with_capacity(n);
    for i in 0..n {
        let p = m_raw[i];
        min_prop = min_prop.min(p);
        max_prop = max_prop.max(p);
        let d_val = if panel.d[i] > 0.5 { 1.0 } else { 0.0 };
        brier_sum += (d_val - p).powi(2);
        if p < eps {
            trimmed_low += 1;
            m_clip.push(eps);
        } else if p > 1.0 - eps {
            trimmed_high += 1;
            m_clip.push(1.0 - eps);
        } else {
            m_clip.push(p);
        }
    }

    let mut pseudo_outcomes = vec![0.0_f64; n];
    match cfg.estimand {
        IrmEstimand::Ate => {
            let g1 = g1_hat.as_ref().expect("ATE requires g1_hat");
            let w1_norm = if cfg.normalize_ipw {
                (0..n).map(|i| panel.d[i] / m_clip[i]).sum::<f64>() / (n as f64)
            } else {
                1.0
            }
            .max(1e-12);
            let w0_norm = if cfg.normalize_ipw {
                (0..n)
                    .map(|i| (1.0 - panel.d[i]) / (1.0 - m_clip[i]))
                    .sum::<f64>()
                    / (n as f64)
            } else {
                1.0
            }
            .max(1e-12);

            for i in 0..n {
                let di = panel.d[i];
                let yi = panel.y[i];
                pseudo_outcomes[i] = (g1[i] - g0_hat[i])
                    + (di * (yi - g1[i])) / (m_clip[i] * w1_norm)
                    - ((1.0 - di) * (yi - g0_hat[i])) / ((1.0 - m_clip[i]) * w0_norm);
            }
        }
        IrmEstimand::Att => {
            let p_hat = panel.d.iter().sum::<f64>() / (n as f64);
            if p_hat <= 1e-12 {
                return Err(IrmError::ZeroTreatedShare);
            }
            let odds_norm = if cfg.normalize_ipw {
                (0..n)
                    .map(|i| ((1.0 - panel.d[i]) * m_clip[i]) / (1.0 - m_clip[i]))
                    .sum::<f64>()
                    / ((n as f64) * p_hat)
            } else {
                1.0
            }
            .max(1e-12);

            for i in 0..n {
                let di = panel.d[i];
                let yi = panel.y[i];
                pseudo_outcomes[i] = (di * (yi - g0_hat[i])) / p_hat
                    - (((1.0 - di) * m_clip[i] * (yi - g0_hat[i]))
                        / ((1.0 - m_clip[i]) * p_hat * odds_norm));
            }
        }
    }

    let theta = pseudo_outcomes.iter().sum::<f64>() / (n as f64);
    let mut scores = Vec::with_capacity(n);
    let mut score_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        let psi = pseudo_outcomes[i] - theta;
        scores.push(psi);
        score_mat[(i, 0)] = psi;
    }

    let jacobian = -1.0_f64;
    let mut jac_mat = Mat::<f64>::zeros(1, 1);
    jac_mat[(0, 0)] = jacobian;

    let vce_meta = compute_cgm_vce(score_mat.as_ref(), jac_mat.as_ref(), clusters, &cfg.vce)?;
    let se = vce_meta.se[0];
    let audit = PropensityAudit {
        min_propensity: min_prop,
        max_propensity: max_prop,
        trimmed_low,
        trimmed_high,
        brier_score: brier_sum / (n as f64),
    };

    Ok(IrmRepResult {
        theta,
        se,
        variance: se * se,
        pseudo_outcomes,
        scores,
        jacobian,
        propensity_audit: audit,
        vce_meta,
    })
}

fn aggregate_irm_reps(mut reps: Vec<IrmRepResult>, n_obs: usize) -> IrmResult {
    if reps.len() == 1 {
        let r = reps.pop().unwrap();
        let t_stat = if r.se > 0.0 { r.theta / r.se } else { 0.0 };
        let p_value = two_sided_normal_p(t_stat);
        let min_clusters = r.vce_meta.min_clusters;
        return IrmResult {
            theta: r.theta,
            se: r.se,
            t_stat,
            p_value,
            n_obs,
            min_clusters,
            pseudo_outcomes: r.pseudo_outcomes.clone(),
            scores: r.scores.clone(),
            jacobian: r.jacobian,
            propensity_audit: r.propensity_audit.clone(),
            vce_meta: r.vce_meta.clone(),
            reps: vec![r],
        };
    }

    let mut thetas: Vec<f64> = reps.iter().map(|r| r.theta).collect();
    thetas.sort_by(|a, b| a.total_cmp(b));
    let m = thetas.len();
    let theta_med = if m % 2 == 1 {
        thetas[m / 2]
    } else {
        0.5 * (thetas[m / 2 - 1] + thetas[m / 2])
    };

    let mut adj_vars: Vec<f64> = reps
        .iter()
        .map(|r| r.variance + (r.theta - theta_med).powi(2))
        .collect();
    adj_vars.sort_by(|a, b| a.total_cmp(b));
    let var_med = if m % 2 == 1 {
        adj_vars[m / 2]
    } else {
        0.5 * (adj_vars[m / 2 - 1] + adj_vars[m / 2])
    };
    let se = var_med.max(0.0).sqrt();

    let best_idx = reps
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a.theta - theta_med)
                .abs()
                .total_cmp(&(b.theta - theta_med).abs())
        })
        .map_or(0, |(idx, _)| idx);

    let rep = &reps[best_idx];
    let t_stat = if se > 0.0 { theta_med / se } else { 0.0 };
    let p_value = two_sided_normal_p(t_stat);

    IrmResult {
        theta: theta_med,
        se,
        t_stat,
        p_value,
        n_obs,
        min_clusters: rep.vce_meta.min_clusters,
        pseudo_outcomes: rep.pseudo_outcomes.clone(),
        scores: rep.scores.clone(),
        jacobian: rep.jacobian,
        propensity_audit: rep.propensity_audit.clone(),
        vce_meta: rep.vce_meta.clone(),
        reps,
    }
}

fn two_sided_normal_p(z: f64) -> f64 {
    let x = z.abs() / std::f64::consts::SQRT_2;
    if x <= 0.0 {
        return 1.0;
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (poly * (-x * x).exp()).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learners::RidgeLearner;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    struct ClippedLinearPropensity {
        inner: RidgeLearner,
    }

    impl NuisanceLearner for ClippedLinearPropensity {
        fn is_thread_safe(&self) -> bool {
            true
        }
        fn fit_predict(
            &self,
            x_train: MatRef<'_, f64>,
            y_train: &[f64],
            x_test: MatRef<'_, f64>,
            out_pred: &mut [f64],
        ) -> Result<(), CoreError> {
            self.inner.fit_predict(x_train, y_train, x_test, out_pred)?;
            for v in out_pred.iter_mut() {
                *v = v.clamp(0.02, 0.98);
            }
            Ok(())
        }
    }

    #[test]
    fn irm_recovers_ate_and_att_and_matches_sequential() {
        let mut rng = ChaCha8Rng::seed_from_u64(606);
        let (n_u, n_t) = (80usize, 8usize);
        let n = n_u * n_t;

        let mut u = Vec::with_capacity(n);
        let mut t = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, 2);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        let unit_x: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-0.8..0.8)).collect();
        let mut ate_true_sum = 0.0_f64;
        let mut att_true_sum = 0.0_f64;
        let mut att_cnt = 0usize;

        for i in 0..n_u {
            for j in 0..n_t {
                let row = i * n_t + j;
                u.push(i as u32);
                t.push(j as u32);
                let x1 = unit_x[i] + rng.gen_range(-0.6..0.6);
                let x2 = rng.gen_range(-0.8..0.8);
                x[(row, 0)] = x1;
                x[(row, 1)] = x2;

                let p = (0.5 + 0.25 * x1 - 0.15 * x2).clamp(0.15, 0.85);
                let di = if rng.gen::<f64>() < p { 1.0 } else { 0.0 };
                let cate = 1.6 + 0.6 * x1;
                ate_true_sum += cate;
                if di > 0.5 {
                    att_true_sum += cate;
                    att_cnt += 1;
                }
                let yi =
                    0.8 * x1 + 0.5 * x2 + 0.5 * unit_x[i] + di * cate + rng.gen_range(-0.4..0.4);
                d.push(di);
                y.push(yi);
            }
        }
        let ate_true = ate_true_sum / (n as f64);
        let att_true = att_true_sum / (att_cnt as f64);

        let panel = PanelView {
            y: &y,
            d: &d,
            x: x.as_ref(),
            z: None,
            unit_id: &u,
            time_id: &t,
            fe_groups: vec![&u, &t],
            clusters: vec![&u],
        };
        let ml_g = RidgeLearner::new(1e-2).unwrap();
        let ml_m = ClippedLinearPropensity {
            inner: RidgeLearner::new(1e-2).unwrap(),
        };

        let cfg_ate = IrmConfig {
            fe_strategy: IrmFeStrategy::Cre,
            estimand: IrmEstimand::Ate,
            resampling: ResamplingStrategy::UnitKFold { k_unit: 4 },
            n_reps: 2,
            ..Default::default()
        };
        let par_ate = fit_irm_parallel(&panel, &ml_g, &ml_g, &ml_m, &cfg_ate).unwrap();
        let seq_ate = fit_irm_sequential(&panel, &ml_g, &ml_g, &ml_m, &cfg_ate).unwrap();
        assert!((par_ate.theta - seq_ate.theta).abs() < 1e-12);
        assert!(
            (par_ate.theta - ate_true).abs() < 0.15,
            "ate={} true={ate_true}",
            par_ate.theta
        );

        let cfg_att = IrmConfig {
            estimand: IrmEstimand::Att,
            ..cfg_ate
        };
        let par_att = fit_irm_parallel(&panel, &ml_g, &ml_g, &ml_m, &cfg_att).unwrap();
        assert!(
            (par_att.theta - att_true).abs() < 0.18,
            "att={} true={att_true}",
            par_att.theta
        );
    }
}

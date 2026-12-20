// crates/paneldml-core/src/estimators/plpr.rs
use crate::data::{DataError, OwnedPanel, PanelView};
use crate::fe::hdfe::{HdfeConfig, HdfeError, HdfeSolver};
use crate::learners::{CoreError, NuisanceLearner};
use crate::resampling::{generate_folds, PanelFold, ResamplingError, ResamplingStrategy};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, VceError};
use faer::{Mat, MatRef};
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PlprError {
    #[error("panel data validation failed: {0}")]
    Data(#[from] DataError),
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
    #[error("first-difference transformation yielded only {actual} consecutive-period rows; need at least 4")]
    InsufficientFirstDifferences { actual: usize },
    #[error("degenerate orthogonalized treatment variance (sum(d_tilde^2) = {ss:.3e}); check collinearity with FEs or controls")]
    DegenerateTreatmentVariance { ss: f64 },
}

/// Fold-isolated fixed-effects handling strategy for PLPR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FeStrategy {
    /// No fixed-effects transformation; learners fit directly on (X, Y) and (X, D).
    None,
    /// Multi-way HDFE absorption executed strictly inside each train fold and each test fold.
    #[default]
    Within,
    /// Mundlak-Chamberlain Correlated Random Effects: augments X inside each fold with
    /// fold-local unit means (and optionally time means) while leaving Y and D untransformed.
    Cre { include_time_means: bool },
    /// First-difference transformation over consecutive calendar periods:
    /// (Delta Y_{it}, Delta D_{it}) with stacked controls [X_{it}, X_{i,t-1}].
    FirstDifference,
}

#[derive(Debug, Clone)]
pub struct PlprConfig {
    pub fe_strategy: FeStrategy,
    pub resampling: ResamplingStrategy,
    pub hdfe: HdfeConfig,
    pub vce: CgmConfig,
    /// Number of independent repeated cross-fitting splits aggregated via the median rule.
    pub n_reps: usize,
    /// Base ChaCha8Rng seed; split s uses `seed.wrapping_add((s as u64).wrapping_mul(10_007))`.
    pub seed: u64,
}

impl Default for PlprConfig {
    fn default() -> Self {
        Self {
            fe_strategy: FeStrategy::Within,
            resampling: ResamplingStrategy::TwoWayKFold {
                k_unit: 5,
                k_time: 5,
                embargo: 0,
            },
            hdfe: HdfeConfig::default(),
            vce: CgmConfig::default(),
            n_reps: 1,
            seed: 42,
        }
    }
}

/// Complete out-of-fold output for a single cross-fitting split repetition.
#[derive(Debug, Clone)]
pub struct RepResult {
    pub theta: f64,
    pub se: f64,
    pub variance: f64,
    pub min_clusters: usize,
    pub r2_y: f64,
    pub r2_d: f64,
    pub rmse_y: f64,
    pub rmse_d: f64,
    pub y_tilde: Vec<f64>,
    pub d_tilde: Vec<f64>,
    pub scores: Vec<f64>,
    pub jacobian: f64,
    pub n_obs: usize,
}

/// Aggregated PLPR estimate across `n_reps` repeated panel splits.
#[derive(Debug, Clone)]
pub struct PlprResult {
    /// Median point estimate across repeated splits.
    pub theta: f64,
    /// Split-uncertainty-adjusted standard error: sqrt(median_s(Var_s + (theta_s - theta_med)^2)).
    pub se: f64,
    pub min_clusters: usize,
    pub r2_y: f64,
    pub r2_d: f64,
    pub rmse_y: f64,
    pub rmse_d: f64,
    pub n_obs: usize,
    pub reps: Vec<RepResult>,
    /// Original 0-based row indices retained under `FeStrategy::FirstDifference` (`None` otherwise).
    pub active_indices: Option<Vec<usize>>,
}

struct FoldOutputs {
    test_idx: Vec<usize>,
    y_eff_te: Vec<f64>,
    d_eff_te: Vec<f64>,
    y_tilde_te: Vec<f64>,
    d_tilde_te: Vec<f64>,
}

/// Fits PLPR using parallel Rayon dispatch across cross-fitting folds and nuisance equations
/// (requires Tier 1 thread-safe learners implementing `NuisanceLearner + Sync`).
pub fn fit_plpr_parallel<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<PlprResult, PlprError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    fit_plpr_dispatch(panel, ml_y, ml_d, cfg, true)
}

/// Fits PLPR sequentially on the host main thread (required for Tier 2 Python/R callbacks
/// while keeping HDFE absorption and multi-way CGM VCE parallelized in Rust).
pub fn fit_plpr_sequential<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<PlprResult, PlprError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    fit_plpr_dispatch_seq(panel, ml_y, ml_d, cfg)
}

fn fit_plpr_dispatch<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
    parallel: bool,
) -> Result<PlprResult, PlprError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    validate_plpr_inputs(panel, cfg)?;

    if cfg.fe_strategy == FeStrategy::FirstDifference {
        let (fd_panel, active_rows, has_extra_fe) = build_first_difference_panel(panel)?;
        let fd_view = fd_panel.as_view();
        let mut inner_cfg = cfg.clone();
        // Unit FE is algebraically removed by first-differencing; absorb remaining time/group FEs if any.
        inner_cfg.fe_strategy = if has_extra_fe {
            FeStrategy::Within
        } else {
            FeStrategy::None
        };

        let mut reps = Vec::with_capacity(cfg.n_reps);
        for s in 0..cfg.n_reps {
            let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
            let rep = run_rep_parallel(&fd_view, ml_y, ml_d, &inner_cfg, rep_seed, parallel)?;
            reps.push(rep);
        }
        return Ok(aggregate_reps(reps, Some(active_rows)));
    }

    let mut reps = Vec::with_capacity(cfg.n_reps);
    for s in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
        let rep = run_rep_parallel(panel, ml_y, ml_d, cfg, rep_seed, parallel)?;
        reps.push(rep);
    }
    Ok(aggregate_reps(reps, None))
}

fn fit_plpr_dispatch_seq<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<PlprResult, PlprError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    validate_plpr_inputs(panel, cfg)?;

    if cfg.fe_strategy == FeStrategy::FirstDifference {
        let (fd_panel, active_rows, has_extra_fe) = build_first_difference_panel(panel)?;
        let fd_view = fd_panel.as_view();
        let mut inner_cfg = cfg.clone();
        inner_cfg.fe_strategy = if has_extra_fe {
            FeStrategy::Within
        } else {
            FeStrategy::None
        };

        let mut reps = Vec::with_capacity(cfg.n_reps);
        for s in 0..cfg.n_reps {
            let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
            let rep = run_rep_sequential(&fd_view, ml_y, ml_d, &inner_cfg, rep_seed)?;
            reps.push(rep);
        }
        return Ok(aggregate_reps(reps, Some(active_rows)));
    }

    let mut reps = Vec::with_capacity(cfg.n_reps);
    for s in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
        let rep = run_rep_sequential(panel, ml_y, ml_d, cfg, rep_seed)?;
        reps.push(rep);
    }
    Ok(aggregate_reps(reps, None))
}

fn validate_plpr_inputs(panel: &PanelView<'_>, cfg: &PlprConfig) -> Result<(), PlprError> {
    panel.validate_strict()?;
    if cfg.n_reps == 0 {
        return Err(PlprError::InvalidReps);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Single-Split Execution (Parallel & Sequential)
// ---------------------------------------------------------------------------

fn run_rep_parallel<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
    rep_seed: u64,
    parallel: bool,
) -> Result<RepResult, PlprError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
    let fold_outputs: Result<Vec<FoldOutputs>, PlprError> = if parallel {
        folds
            .into_par_iter()
            .map(|fold| eval_fold_parallel(panel, fold, ml_y, ml_d, cfg))
            .collect()
    } else {
        folds
            .into_iter()
            .map(|fold| eval_fold_sequential(panel, fold, ml_y, ml_d, cfg))
            .collect()
    };
    assemble_rep_result(panel, fold_outputs?, cfg)
}

fn run_rep_sequential<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
    rep_seed: u64,
) -> Result<RepResult, PlprError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
    let mut fold_outputs = Vec::with_capacity(folds.len());
    for fold in folds {
        fold_outputs.push(eval_fold_sequential(panel, fold, ml_y, ml_d, cfg)?);
    }
    assemble_rep_result(panel, fold_outputs, cfg)
}

fn eval_fold_parallel<LY, LD>(
    panel: &PanelView<'_>,
    fold: PanelFold,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<FoldOutputs, PlprError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    let (x_tr, y_tr, d_tr) = prepare_fold_subset(panel, &fold.train_idx, cfg)?;
    let (x_te, y_te, d_te) = prepare_fold_subset(panel, &fold.test_idx, cfg)?;
    let n_te = fold.test_idx.len();

    let mut y_hat = vec![0.0_f64; n_te];
    let mut d_hat = vec![0.0_f64; n_te];

    let (res_y, res_d) = rayon::join(
        || ml_y.fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut y_hat),
        || ml_d.fit_predict(x_tr.as_ref(), &d_tr, x_te.as_ref(), &mut d_hat),
    );
    res_y?;
    res_d?;

    let y_tilde_te: Vec<f64> = y_te.iter().zip(&y_hat).map(|(&yt, &yh)| yt - yh).collect();
    let d_tilde_te: Vec<f64> = d_te.iter().zip(&d_hat).map(|(&dt, &dh)| dt - dh).collect();

    Ok(FoldOutputs {
        test_idx: fold.test_idx,
        y_eff_te: y_te,
        d_eff_te: d_te,
        y_tilde_te,
        d_tilde_te,
    })
}

fn eval_fold_sequential<LY, LD>(
    panel: &PanelView<'_>,
    fold: PanelFold,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<FoldOutputs, PlprError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    let (x_tr, y_tr, d_tr) = prepare_fold_subset(panel, &fold.train_idx, cfg)?;
    let (x_te, y_te, d_te) = prepare_fold_subset(panel, &fold.test_idx, cfg)?;
    let n_te = fold.test_idx.len();

    let mut y_hat = vec![0.0_f64; n_te];
    let mut d_hat = vec![0.0_f64; n_te];

    ml_y.fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut y_hat)?;
    ml_d.fit_predict(x_tr.as_ref(), &d_tr, x_te.as_ref(), &mut d_hat)?;

    let y_tilde_te: Vec<f64> = y_te.iter().zip(&y_hat).map(|(&yt, &yh)| yt - yh).collect();
    let d_tilde_te: Vec<f64> = d_te.iter().zip(&d_hat).map(|(&dt, &dh)| dt - dh).collect();

    Ok(FoldOutputs {
        test_idx: fold.test_idx,
        y_eff_te: y_te,
        d_eff_te: d_te,
        y_tilde_te,
        d_tilde_te,
    })
}

/// Applies strictly fold-isolated fixed-effect transformations (`None`, `Within`, `Cre`)
/// to a single train or test subset `rows`.
fn prepare_fold_subset(
    panel: &PanelView<'_>,
    rows: &[usize],
    cfg: &PlprConfig,
) -> Result<(Mat<f64>, Vec<f64>, Vec<f64>), PlprError> {
    let m = rows.len();
    let p = panel.x.ncols();

    let mut y_sub = Vec::with_capacity(m);
    let mut d_sub = Vec::with_capacity(m);
    let mut x_sub = Mat::<f64>::zeros(m, p);

    for (pos, &r) in rows.iter().enumerate() {
        y_sub.push(panel.y[r]);
        d_sub.push(panel.d[r]);
        for j in 0..p {
            x_sub[(pos, j)] = panel.x[(r, j)];
        }
    }

    match cfg.fe_strategy {
        FeStrategy::None | FeStrategy::FirstDifference => Ok((x_sub, y_sub, d_sub)),
        FeStrategy::Within => {
            if panel.fe_groups.is_empty() {
                return Ok((x_sub, y_sub, d_sub));
            }
            let fe_owned: Vec<Vec<u32>> = panel
                .fe_groups
                .iter()
                .map(|fe| rows.iter().map(|&r| fe[r]).collect())
                .collect();
            let fe_refs: Vec<&[u32]> = fe_owned.iter().map(|v| v.as_slice()).collect();

            let solver = HdfeSolver::new(&fe_refs, m, None)?;
            solver.demean_col_in_place(&mut y_sub, &cfg.hdfe)?;
            solver.demean_col_in_place(&mut d_sub, &cfg.hdfe)?;
            let x_dem = solver.demean_matrix(x_sub.as_ref(), &cfg.hdfe)?;
            Ok((x_dem, y_sub, d_sub))
        }
        FeStrategy::Cre { include_time_means } => {
            let u_sub: Vec<u32> = rows.iter().map(|&r| panel.unit_id[r]).collect();
            let t_sub: Option<Vec<u32>> = if include_time_means {
                Some(rows.iter().map(|&r| panel.time_id[r]).collect())
            } else {
                None
            };
            let x_aug = augment_cre_features(x_sub.as_ref(), &u_sub, t_sub.as_deref());
            Ok((x_aug, y_sub, d_sub))
        }
    }
}

/// Augments fold-local controls X with fold-local unit means (and optionally time means)
/// following Mundlak (1978), without touching Y or D.
fn augment_cre_features(x: MatRef<'_, f64>, unit_id: &[u32], time_id: Option<&[u32]>) -> Mat<f64> {
    let (m, p) = (x.nrows(), x.ncols());
    if p == 0 {
        return Mat::zeros(m, 0);
    }

    let extra_blocks = if time_id.is_some() { 2 } else { 1 };
    let mut out = Mat::<f64>::zeros(m, p * (1 + extra_blocks));

    // Copy original features.
    for i in 0..m {
        for j in 0..p {
            out[(i, j)] = x[(i, j)];
        }
    }

    // Block 1: Fold-local unit means bar{X}_i.
    let unit_means = compute_group_column_means(x, unit_id);
    for i in 0..m {
        let mean_row = &unit_means[&unit_id[i]];
        for j in 0..p {
            out[(i, p + j)] = mean_row[j];
        }
    }

    // Block 2 (optional): Fold-local time means bar{X}_t.
    if let Some(tid) = time_id {
        let time_means = compute_group_column_means(x, tid);
        for i in 0..m {
            let mean_row = &time_means[&tid[i]];
            for j in 0..p {
                out[(i, 2 * p + j)] = mean_row[j];
            }
        }
    }

    out
}

fn compute_group_column_means(x: MatRef<'_, f64>, group_id: &[u32]) -> HashMap<u32, Vec<f64>> {
    let (m, p) = (x.nrows(), x.ncols());
    let mut acc: HashMap<u32, (Vec<f64>, usize)> = HashMap::new();
    for i in 0..m {
        let entry = acc
            .entry(group_id[i])
            .or_insert_with(|| (vec![0.0_f64; p], 0));
        for j in 0..p {
            entry.0[j] += x[(i, j)];
        }
        entry.1 += 1;
    }
    acc.into_iter()
        .map(|(gid, (mut sums, cnt))| {
            let inv = 1.0 / (cnt as f64);
            for v in &mut sums {
                *v *= inv;
            }
            (gid, sums)
        })
        .collect()
}

/// Builds a first-differenced subpanel over consecutive calendar periods (t, t - 1) per unit,
/// stacking [X_{it}, X_{i,t-1}] as controls and retaining any non-unit fixed-effect factors.
fn build_first_difference_panel(
    panel: &PanelView<'_>,
) -> Result<(OwnedPanel, Vec<usize>, bool), PlprError> {
    let n = panel.n_obs();
    let p = panel.x.ncols();

    let mut index_map: HashMap<(u32, u32), usize> = HashMap::with_capacity(n);
    for i in 0..n {
        index_map.insert((panel.unit_id[i], panel.time_id[i]), i);
    }

    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let t = panel.time_id[i];
        if t == 0 {
            continue;
        }
        if let Some(&prev) = index_map.get(&(panel.unit_id[i], t - 1)) {
            pairs.push((i, prev));
        }
    }

    let m = pairs.len();
    if m < 4 {
        return Err(PlprError::InsufficientFirstDifferences { actual: m });
    }

    // Retain any FE factor that is not identical to unit_id (e.g., time_id or industry#year).
    let extra_fe_indices: Vec<usize> = panel
        .fe_groups
        .iter()
        .enumerate()
        .filter(|(_, fe)| *fe != &panel.unit_id)
        .map(|(k, _)| k)
        .collect();

    let mut y = Vec::with_capacity(m);
    let mut d = Vec::with_capacity(m);
    let mut x = Mat::<f64>::zeros(m, 2 * p);
    let mut unit_id = Vec::with_capacity(m);
    let mut time_id = Vec::with_capacity(m);
    let mut fe_groups: Vec<Vec<u32>> = extra_fe_indices
        .iter()
        .map(|_| Vec::with_capacity(m))
        .collect();
    let mut clusters: Vec<Vec<u32>> = panel
        .clusters
        .iter()
        .map(|_| Vec::with_capacity(m))
        .collect();
    let mut active_rows = Vec::with_capacity(m);

    for (pos, &(cur, prev)) in pairs.iter().enumerate() {
        active_rows.push(cur);
        y.push(panel.y[cur] - panel.y[prev]);
        d.push(panel.d[cur] - panel.d[prev]);
        for j in 0..p {
            x[(pos, j)] = panel.x[(cur, j)];
            x[(pos, p + j)] = panel.x[(prev, j)];
        }
        unit_id.push(panel.unit_id[cur]);
        time_id.push(panel.time_id[cur]);
        for (dst, &fe_k) in extra_fe_indices.iter().enumerate() {
            fe_groups[dst].push(panel.fe_groups[fe_k][cur]);
        }
        for (k, cl) in panel.clusters.iter().enumerate() {
            clusters[k].push(cl[cur]);
        }
    }

    let has_extra_fe = !fe_groups.is_empty();
    let owned = OwnedPanel {
        y,
        d,
        x,
        z: None,
        unit_id,
        time_id,
        fe_groups,
        clusters,
    };
    Ok((owned, active_rows, has_extra_fe))
}

// ---------------------------------------------------------------------------
// Orthogonal Score Assembly, CGM VCE & Median Split Aggregation
// ---------------------------------------------------------------------------

fn assemble_rep_result(
    panel: &PanelView<'_>,
    fold_outputs: Vec<FoldOutputs>,
    cfg: &PlprConfig,
) -> Result<RepResult, PlprError> {
    let n = panel.n_obs();
    let mut y_eff = vec![0.0_f64; n];
    let mut d_eff = vec![0.0_f64; n];
    let mut y_tilde = vec![0.0_f64; n];
    let mut d_tilde = vec![0.0_f64; n];

    for fo in fold_outputs {
        for (pos, &row) in fo.test_idx.iter().enumerate() {
            y_eff[row] = fo.y_eff_te[pos];
            d_eff[row] = fo.d_eff_te[pos];
            y_tilde[row] = fo.y_tilde_te[pos];
            d_tilde[row] = fo.d_tilde_te[pos];
        }
    }

    let mut num = 0.0_f64;
    let mut denom = 0.0_f64;
    for i in 0..n {
        num += d_tilde[i] * y_tilde[i];
        denom += d_tilde[i] * d_tilde[i];
    }
    if !denom.is_finite() || denom <= 1e-12 {
        return Err(PlprError::DegenerateTreatmentVariance { ss: denom });
    }

    let theta = num / denom;
    let jacobian = -denom / (n as f64);

    let mut scores = Vec::with_capacity(n);
    let mut score_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        let psi = d_tilde[i] * (y_tilde[i] - theta * d_tilde[i]);
        scores.push(psi);
        score_mat[(i, 0)] = psi;
    }

    let mut jac_mat = Mat::<f64>::zeros(1, 1);
    jac_mat[(0, 0)] = jacobian;

    let eff_clusters = panel.effective_clusters();
    let vce = compute_cgm_vce(
        score_mat.as_ref(),
        jac_mat.as_ref(),
        &eff_clusters,
        &cfg.vce,
    )?;
    let variance = vce.vcov[(0, 0)].max(0.0);
    let se = vce.se[0];

    let (r2_y, rmse_y) = compute_oof_fit(&y_eff, &y_tilde);
    let (r2_d, rmse_d) = compute_oof_fit(&d_eff, &d_tilde);

    Ok(RepResult {
        theta,
        se,
        variance,
        min_clusters: vce.min_clusters,
        r2_y,
        r2_d,
        rmse_y,
        rmse_d,
        y_tilde,
        d_tilde,
        scores,
        jacobian,
        n_obs: n,
    })
}

fn compute_oof_fit(target: &[f64], resid: &[f64]) -> (f64, f64) {
    let n = target.len() as f64;
    let mean = target.iter().sum::<f64>() / n;
    let tss: f64 = target.iter().map(|&v| (v - mean) * (v - mean)).sum();
    let rss: f64 = resid.iter().map(|&r| r * r).sum();
    let rmse = (rss / n).sqrt();
    let r2 = if tss > 1e-15 { 1.0 - rss / tss } else { 0.0 };
    (r2, rmse)
}

/// Aggregates R splits via Chernozhukov et al. (2018) median rule:
///   theta_tilde = median_s(theta_s)
///   Var_tilde   = median_s(Var_s + (theta_s - theta_tilde)^2).
fn aggregate_reps(reps: Vec<RepResult>, active_indices: Option<Vec<usize>>) -> PlprResult {
    let n_obs = reps[0].n_obs;
    let min_clusters = reps.iter().map(|r| r.min_clusters).min().unwrap_or(0);

    let theta = median_slice(&reps.iter().map(|r| r.theta).collect::<Vec<_>>());
    let adj_vars: Vec<f64> = reps
        .iter()
        .map(|r| r.variance + (r.theta - theta) * (r.theta - theta))
        .collect();
    let se = median_slice(&adj_vars).max(0.0).sqrt();

    let r2_y = median_slice(&reps.iter().map(|r| r.r2_y).collect::<Vec<_>>());
    let r2_d = median_slice(&reps.iter().map(|r| r.r2_d).collect::<Vec<_>>());
    let rmse_y = median_slice(&reps.iter().map(|r| r.rmse_y).collect::<Vec<_>>());
    let rmse_d = median_slice(&reps.iter().map(|r| r.rmse_d).collect::<Vec<_>>());

    PlprResult {
        theta,
        se,
        min_clusters,
        r2_y,
        r2_d,
        rmse_y,
        rmse_d,
        n_obs,
        reps,
        active_indices,
    }
}

fn median_slice(vals: &[f64]) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn make_twfe_panel(n_u: usize, n_t: usize, p: usize, theta_true: f64, seed: u64) -> OwnedPanel {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = n_u * n_t;

        let alpha: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let gamma: Vec<f64> = (0..n_t).map(|_| rng.gen_range(-1.0..1.0)).collect();

        let mut unit_id = Vec::with_capacity(n);
        let mut time_id = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, p);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for i in 0..n {
            let u = i / n_t;
            let t = i % n_t;
            unit_id.push(u as u32);
            time_id.push(t as u32);

            for j in 0..p {
                x[(i, j)] = rng.gen_range(-1.2..1.2);
            }
            x[(i, 0)] += 0.6 * alpha[u] + 0.4 * gamma[t];
            x[(i, 1)] += 0.35 * alpha[u];

            let di =
                0.7 * x[(i, 0)] - 0.5 * x[(i, 1)] + alpha[u] + gamma[t] + rng.gen_range(-1.0..1.0);
            let yi = theta_true * di + 1.1 * x[(i, 0)] - 0.6 * x[(i, 1)]
                + 0.4 * x[(i, 2)]
                + 1.3 * alpha[u]
                - 0.9 * gamma[t]
                + rng.gen_range(-0.8..0.8);
            d.push(di);
            y.push(yi);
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

    fn make_mundlak_cre_panel(
        n_u: usize,
        n_t: usize,
        p: usize,
        theta_true: f64,
        seed: u64,
    ) -> OwnedPanel {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = n_u * n_t;

        let alpha_mu: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let gamma_mu: Vec<f64> = (0..n_t).map(|_| rng.gen_range(-1.2..1.2)).collect();

        let mut unit_id = Vec::with_capacity(n);
        let mut time_id = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, p);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for i in 0..n {
            let u = i / n_t;
            let t = i % n_t;
            unit_id.push(u as u32);
            time_id.push(t as u32);

            for j in 0..p {
                x[(i, j)] = rng.gen_range(-0.35..0.35);
            }
            x[(i, 0)] += alpha_mu[u];
            x[(i, 1)] += gamma_mu[t];

            let di = 0.7 * x[(i, 0)] - 0.5 * x[(i, 1)]
                + 1.0 * alpha_mu[u]
                + 1.0 * gamma_mu[t]
                + rng.gen_range(-0.9..0.9);
            let yi = theta_true * di + 1.1 * x[(i, 0)] - 0.6 * x[(i, 1)]
                + 0.4 * x[(i, 2)]
                + 1.3 * alpha_mu[u]
                - 0.9 * gamma_mu[t]
                + rng.gen_range(-0.7..0.7);
            d.push(di);
            y.push(yi);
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
    fn plpr_within_and_cre_recover_true_theta_under_correlated_twfe() {
        let theta_true = 1.8;
        let owned_within = make_twfe_panel(80, 10, 8, theta_true, 2026);
        let owned_cre = make_mundlak_cre_panel(80, 10, 8, theta_true, 2026);

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 40,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        for (strategy, owned) in [
            (FeStrategy::Within, &owned_within),
            (
                FeStrategy::Cre {
                    include_time_means: true,
                },
                &owned_cre,
            ),
        ] {
            let view = owned.as_view();
            let cfg = PlprConfig {
                fe_strategy: strategy,
                resampling: ResamplingStrategy::TwoWayKFold {
                    k_unit: 4,
                    k_time: 2,
                    embargo: 0,
                },
                n_reps: 2,
                seed: 42,
                ..Default::default()
            };
            let res = fit_plpr_parallel(&view, &learner, &learner, &cfg).unwrap();
            assert!(
                (res.theta - theta_true).abs() < 0.12,
                "{strategy:?}: theta = {}, expected {theta_true}",
                res.theta
            );
            assert!(res.se > 0.0 && res.se < 0.15);
            assert_eq!(res.min_clusters, 10);
            assert_eq!(res.reps.len(), 2);
        }
    }

    #[test]
    fn plpr_first_difference_recovers_theta_and_tracks_active_rows() {
        let theta_true = 1.6;
        let owned = make_twfe_panel(70, 10, 5, theta_true, 909);
        let view = owned.as_view();

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 35,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let cfg = PlprConfig {
            fe_strategy: FeStrategy::FirstDifference,
            resampling: ResamplingStrategy::UnitKFold { k_unit: 5 },
            n_reps: 1,
            seed: 42,
            ..Default::default()
        };
        let res = fit_plpr_parallel(&view, &learner, &learner, &cfg).unwrap();
        assert_eq!(res.n_obs, 70 * 9);
        assert_eq!(res.active_indices.as_ref().unwrap().len(), 70 * 9);
        assert!(
            (res.theta - theta_true).abs() < 0.15,
            "FD theta = {}",
            res.theta
        );
    }

    #[test]
    fn parallel_and_sequential_plpr_are_bit_identical() {
        let owned = make_twfe_panel(40, 8, 5, 1.5, 77);
        let view = owned.as_view();
        let learner = ElasticNetLearner::new(ElasticNetConfig {
            n_lambda: 25,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();
        let cfg = PlprConfig {
            fe_strategy: FeStrategy::Within,
            resampling: ResamplingStrategy::TwoWayKFold {
                k_unit: 4,
                k_time: 2,
                embargo: 0,
            },
            n_reps: 3,
            seed: 42,
            ..Default::default()
        };

        let r_par = fit_plpr_parallel(&view, &learner, &learner, &cfg).unwrap();
        let r_seq = fit_plpr_sequential(&view, &learner, &learner, &cfg).unwrap();

        assert_eq!(r_par.theta.to_bits(), r_seq.theta.to_bits());
        assert_eq!(r_par.se.to_bits(), r_seq.se.to_bits());
        assert_eq!(r_par.reps[0].scores, r_seq.reps[0].scores);
    }
}

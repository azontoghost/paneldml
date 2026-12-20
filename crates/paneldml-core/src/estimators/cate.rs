// crates/paneldml-core/src/estimators/cate.rs
use crate::learners::{CoreError, NuisanceLearner};
use crate::resampling::{generate_folds, PanelFold, ResamplingError, ResamplingStrategy};
use crate::vce::bootstrap::{wild_cluster_bootstrap, BootstrapError, WildBootstrapConfig};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, CgmVceResult, VceError};
use faer::{linalg::solvers::SpSolver, Mat, MatRef};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CateError {
    #[error("CATE requires at least 4 observations, got {actual}")]
    TooFewObservations { actual: usize },
    #[error("input length mismatch ({field}): expected {expected}, got {actual}")]
    LengthMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("non-finite value encountered in '{field}'")]
    NonFiniteInput { field: &'static str },
    #[error("n_groups must be at least 2 and at most {n_obs}, got {requested}")]
    InvalidGroupCount { requested: usize, n_obs: usize },
    #[error("design matrix is singular or rank-deficient during CATE projection")]
    SingularDesign,
    #[error("panel cross-fitting failed: {0}")]
    Resampling(#[from] ResamplingError),
    #[error("nuisance learner failed during CATE proxy fitting: {0}")]
    Learner(#[from] CoreError),
    #[error("clustered VCE failed during CATE estimation: {0}")]
    Vce(#[from] VceError),
    #[error("wild cluster bootstrap failed during CATE estimation: {0}")]
    Bootstrap(#[from] BootstrapError),
}

/// Unified causal signal supporting both binary IRM_Panel and continuous PLPR/LPDML without dividing by d_tilde.
#[derive(Debug, Clone, Copy)]
pub enum CateSignal<'a> {
    DoublyRobust(&'a [f64]),
    RobinsonResiduals {
        y_tilde: &'a [f64],
        d_tilde: &'a [f64],
    },
}

impl<'a> CateSignal<'a> {
    pub fn len(&self) -> usize {
        match self {
            CateSignal::DoublyRobust(g) => g.len(),
            CateSignal::RobinsonResiduals { y_tilde, .. } => y_tilde.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn validate(&self) -> Result<usize, CateError> {
        let n = self.len();
        if n < 4 {
            return Err(CateError::TooFewObservations { actual: n });
        }
        match self {
            CateSignal::DoublyRobust(g) => {
                if g.iter().any(|v| !v.is_finite()) {
                    return Err(CateError::NonFiniteInput { field: "gamma" });
                }
            }
            CateSignal::RobinsonResiduals { y_tilde, d_tilde } => {
                if d_tilde.len() != n {
                    return Err(CateError::LengthMismatch {
                        field: "d_tilde",
                        expected: n,
                        actual: d_tilde.len(),
                    });
                }
                if y_tilde.iter().any(|v| !v.is_finite()) {
                    return Err(CateError::NonFiniteInput { field: "y_tilde" });
                }
                if d_tilde.iter().any(|v| !v.is_finite()) {
                    return Err(CateError::NonFiniteInput { field: "d_tilde" });
                }
            }
        }
        Ok(n)
    }
}

#[derive(Debug, Clone)]
pub struct CateBlpConfig {
    pub center_moderators: bool,
    pub vce: CgmConfig,
    pub bootstrap: WildBootstrapConfig,
}

impl Default for CateBlpConfig {
    fn default() -> Self {
        Self {
            center_moderators: true,
            vce: CgmConfig::default(),
            bootstrap: WildBootstrapConfig::default(),
        }
    }
}

pub type ModeratorBlpConfig = CateBlpConfig;

#[derive(Debug, Clone)]
pub struct CateGatesConfig {
    pub n_groups: usize,
    pub resampling: ResamplingStrategy,
    pub vce: CgmConfig,
    pub bootstrap: WildBootstrapConfig,
    pub seed: u64,
}

impl Default for CateGatesConfig {
    fn default() -> Self {
        Self {
            n_groups: 5,
            resampling: ResamplingStrategy::UnitKFold { k_unit: 5 },
            vce: CgmConfig::default(),
            bootstrap: WildBootstrapConfig::default(),
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModeratorBlpResult {
    pub coef: Vec<f64>,
    pub se: Vec<f64>,
    pub t_stat: Vec<f64>,
    pub p_value: Vec<f64>,
    pub ci_lower_pw: Vec<f64>,
    pub ci_upper_pw: Vec<f64>,
    pub ci_lower_sim: Vec<f64>,
    pub ci_upper_sim: Vec<f64>,
    pub sim_crit: f64,
    pub joint_het_p: f64,
    pub n_obs: usize,
    pub min_clusters: usize,
    pub vcov: Mat<f64>,
}

#[derive(Debug, Clone)]
pub struct GatesResult {
    pub group_gamma: Vec<f64>,
    pub group_se: Vec<f64>,
    pub group_mean_proxy: Vec<f64>,
    pub group_n: Vec<usize>,
    pub ci_lower_pw: Vec<f64>,
    pub ci_upper_pw: Vec<f64>,
    pub ci_lower_sim: Vec<f64>,
    pub ci_upper_sim: Vec<f64>,
    pub blp_ate: f64,
    pub blp_ate_se: f64,
    pub blp_het: f64,
    pub blp_het_se: f64,
    pub blp_het_p: f64,
    pub top_minus_bottom: f64,
    pub top_minus_bottom_se: f64,
    pub top_minus_bottom_p: f64,
    pub sim_crit: f64,
    pub joint_het_p: f64,
    pub proxy_scores: Vec<f64>,
    pub group_assignments: Vec<u32>,
}

struct LinearProjectionFit {
    coef: Vec<f64>,
    se: Vec<f64>,
    vcov: Mat<f64>,
    influence: Mat<f64>,
    vce_meta: CgmVceResult,
}

/// Estimates Best Linear Predictor (BLP) of CATE on user-supplied moderators `[1, M]`
/// with multi-way CGM VCE and simultaneous wild-cluster multiplier sup-t bands.
pub fn estimate_moderator_blp(
    signal: CateSignal<'_>,
    moderators: MatRef<'_, f64>,
    clusters: &[&[u32]],
    cfg: &CateBlpConfig,
) -> Result<ModeratorBlpResult, CateError> {
    let n = signal.validate()?;
    if moderators.nrows() != n {
        return Err(CateError::LengthMismatch {
            field: "moderators",
            expected: n,
            actual: moderators.nrows(),
        });
    }
    let p_mod = moderators.ncols();
    for j in 0..p_mod {
        for i in 0..n {
            if !moderators[(i, j)].is_finite() {
                return Err(CateError::NonFiniteInput {
                    field: "moderators",
                });
            }
        }
    }

    let d = 1 + p_mod;
    let mut design = Mat::<f64>::zeros(n, d);
    for i in 0..n {
        design[(i, 0)] = 1.0;
    }
    for j in 0..p_mod {
        let mean_j = if cfg.center_moderators {
            (0..n).map(|i| moderators[(i, j)]).sum::<f64>() / (n as f64)
        } else {
            0.0
        };
        for i in 0..n {
            design[(i, 1 + j)] = moderators[(i, j)] - mean_j;
        }
    }

    let fit = fit_linear_score_projection(signal, design.as_ref(), clusters, &cfg.vce)?;
    let boot = wild_cluster_bootstrap(
        fit.influence.as_ref(),
        &fit.coef,
        &fit.se,
        clusters,
        &cfg.bootstrap,
    )?;

    let joint_het_p = if p_mod >= 1 {
        let mut inf_het = Mat::<f64>::zeros(n, p_mod);
        for i in 0..n {
            for j in 0..p_mod {
                inf_het[(i, j)] = fit.influence[(i, 1 + j)];
            }
        }
        let het_boot = wild_cluster_bootstrap(
            inf_het.as_ref(),
            &fit.coef[1..],
            &fit.se[1..],
            clusters,
            &cfg.bootstrap,
        )?;
        het_boot.joint_p_value
    } else {
        1.0
    };

    let t_stat: Vec<f64> = fit
        .coef
        .iter()
        .zip(&fit.se)
        .map(|(&c, &s)| if s > 0.0 { c / s } else { 0.0 })
        .collect();
    let p_value: Vec<f64> = t_stat.iter().map(|&t| two_sided_normal_p(t)).collect();

    Ok(ModeratorBlpResult {
        coef: fit.coef,
        se: fit.se,
        t_stat,
        p_value,
        ci_lower_pw: boot.pointwise_band.lower,
        ci_upper_pw: boot.pointwise_band.upper,
        ci_lower_sim: boot.simultaneous_band.lower,
        ci_upper_sim: boot.simultaneous_band.upper,
        sim_crit: boot.crit_simultaneous,
        joint_het_p,
        n_obs: n,
        min_clusters: fit.vce_meta.min_clusters,
        vcov: fit.vcov,
    })
}

/// Computes Sorted Group Average Treatment Effects (GATES) and Chernozhukov et al. (2018)
/// BLP calibration from pre-computed out-of-fold CATE proxy scores `proxy_scores`.
pub fn estimate_gates_from_proxy(
    signal: CateSignal<'_>,
    proxy_scores: &[f64],
    clusters: &[&[u32]],
    cfg: &CateGatesConfig,
) -> Result<GatesResult, CateError> {
    let n = signal.validate()?;
    if proxy_scores.len() != n {
        return Err(CateError::LengthMismatch {
            field: "proxy_scores",
            expected: n,
            actual: proxy_scores.len(),
        });
    }
    if proxy_scores.iter().any(|v| !v.is_finite()) {
        return Err(CateError::NonFiniteInput {
            field: "proxy_scores",
        });
    }
    let g_count = cfg.n_groups;
    if g_count < 2 || g_count > n {
        return Err(CateError::InvalidGroupCount {
            requested: g_count,
            n_obs: n,
        });
    }

    // Sort observations by proxy score with neutral deterministic ChaCha8 tie-breaking.
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let mut order: Vec<(f64, u64, usize)> = (0..n)
        .map(|i| (proxy_scores[i], rng.gen::<u64>(), i))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut group_assignments = vec![0u32; n];
    let mut group_n = vec![0usize; g_count];
    let mut group_proxy_sum = vec![0.0_f64; g_count];
    let mut w_groups = Mat::<f64>::zeros(n, g_count);

    for (rank, &(_, _, obs_idx)) in order.iter().enumerate() {
        let g = (rank * g_count) / n;
        group_assignments[obs_idx] = g as u32;
        group_n[g] += 1;
        group_proxy_sum[g] += proxy_scores[obs_idx];
        w_groups[(obs_idx, g)] = 1.0;
    }
    let group_mean_proxy: Vec<f64> = (0..g_count)
        .map(|g| group_proxy_sum[g] / (group_n[g].max(1) as f64))
        .collect();

    // 1. GATES group means + simultaneous wild-cluster bootstrap bands.
    let g_fit = fit_linear_score_projection(signal, w_groups.as_ref(), clusters, &cfg.vce)?;
    let g_boot = wild_cluster_bootstrap(
        g_fit.influence.as_ref(),
        &g_fit.coef,
        &g_fit.se,
        clusters,
        &cfg.bootstrap,
    )?;

    // Top-minus-bottom contrast G_max - G_1.
    let top_idx = g_count - 1;
    let top_minus_bottom = g_fit.coef[top_idx] - g_fit.coef[0];
    let var_diff = (g_fit.vcov[(top_idx, top_idx)] + g_fit.vcov[(0, 0)]
        - 2.0 * g_fit.vcov[(0, top_idx)])
        .max(0.0);
    let top_minus_bottom_se = var_diff.sqrt();
    let top_minus_bottom_p = if top_minus_bottom_se > 0.0 {
        two_sided_normal_p(top_minus_bottom / top_minus_bottom_se)
    } else {
        1.0
    };

    // Joint heterogeneity across groups: H0: gamma_g - gamma_0 = 0 for g = 1..G-1.
    let m_diff = g_count - 1;
    let mut inf_diff = Mat::<f64>::zeros(n, m_diff);
    let mut est_diff = Vec::with_capacity(m_diff);
    let mut se_diff = Vec::with_capacity(m_diff);
    for g in 1..g_count {
        est_diff.push(g_fit.coef[g] - g_fit.coef[0]);
        let v_g0 = (g_fit.vcov[(g, g)] + g_fit.vcov[(0, 0)] - 2.0 * g_fit.vcov[(0, g)]).max(0.0);
        se_diff.push(v_g0.sqrt());
        for i in 0..n {
            inf_diff[(i, g - 1)] = g_fit.influence[(i, g)] - g_fit.influence[(i, 0)];
        }
    }
    let joint_het_p = if se_diff.iter().any(|&s| s > 0.0) {
        wild_cluster_bootstrap(
            inf_diff.as_ref(),
            &est_diff,
            &se_diff,
            clusters,
            &cfg.bootstrap,
        )?
        .joint_p_value
    } else {
        1.0
    };

    // 2. Chernozhukov et al. (2018) BLP Calibration: signal ~ [1, S_i - S_bar].
    let s_bar = proxy_scores.iter().sum::<f64>() / (n as f64);
    let mut w_blp = Mat::<f64>::zeros(n, 2);
    for i in 0..n {
        w_blp[(i, 0)] = 1.0;
        w_blp[(i, 1)] = proxy_scores[i] - s_bar;
    }
    let (blp_ate, blp_ate_se, blp_het, blp_het_se, blp_het_p) =
        match fit_linear_score_projection(signal, w_blp.as_ref(), clusters, &cfg.vce) {
            Ok(blp_fit) => {
                let het_p = if blp_fit.se[1] > 0.0 {
                    two_sided_normal_p(blp_fit.coef[1] / blp_fit.se[1])
                } else {
                    1.0
                };
                (
                    blp_fit.coef[0],
                    blp_fit.se[0],
                    blp_fit.coef[1],
                    blp_fit.se[1],
                    het_p,
                )
            }
            Err(_) => (
                g_fit.coef.iter().sum::<f64>() / (g_count as f64),
                0.0,
                0.0,
                0.0,
                1.0,
            ),
        };

    Ok(GatesResult {
        group_gamma: g_fit.coef,
        group_se: g_fit.se,
        group_mean_proxy,
        group_n,
        ci_lower_pw: g_boot.pointwise_band.lower,
        ci_upper_pw: g_boot.pointwise_band.upper,
        ci_lower_sim: g_boot.simultaneous_band.lower,
        ci_upper_sim: g_boot.simultaneous_band.upper,
        blp_ate,
        blp_ate_se,
        blp_het,
        blp_het_se,
        blp_het_p,
        top_minus_bottom,
        top_minus_bottom_se,
        top_minus_bottom_p,
        sim_crit: g_boot.crit_simultaneous,
        joint_het_p,
        proxy_scores: proxy_scores.to_vec(),
        group_assignments,
    })
}

/// Estimates out-of-fold CATE proxy scores in parallel via Rayon and computes GATES + BLP calibration.
pub fn estimate_gates_parallel<L: NuisanceLearner + Sync>(
    signal: CateSignal<'_>,
    x_features: MatRef<'_, f64>,
    unit_id: &[u32],
    time_id: &[u32],
    clusters: &[&[u32]],
    learner: &L,
    cfg: &CateGatesConfig,
) -> Result<GatesResult, CateError> {
    let n = validate_gates_feature_inputs(signal, x_features, unit_id, time_id)?;
    let folds = generate_folds(unit_id, time_id, cfg.resampling, cfg.seed)?;
    let fold_preds: Vec<(Vec<usize>, Vec<f64>)> = folds
        .into_par_iter()
        .map(|fold| eval_proxy_fold_parallel(signal, x_features, fold, learner))
        .collect::<Result<_, _>>()?;

    let mut proxy_scores = vec![0.0_f64; n];
    for (idx, vals) in fold_preds {
        for (pos, &row) in idx.iter().enumerate() {
            proxy_scores[row] = vals[pos];
        }
    }
    estimate_gates_from_proxy(signal, &proxy_scores, clusters, cfg)
}

/// Sequential variant of `estimate_gates_parallel` for main-thread host learner callbacks.
pub fn estimate_gates_sequential<L: NuisanceLearner>(
    signal: CateSignal<'_>,
    x_features: MatRef<'_, f64>,
    unit_id: &[u32],
    time_id: &[u32],
    clusters: &[&[u32]],
    learner: &L,
    cfg: &CateGatesConfig,
) -> Result<GatesResult, CateError> {
    let n = validate_gates_feature_inputs(signal, x_features, unit_id, time_id)?;
    let folds = generate_folds(unit_id, time_id, cfg.resampling, cfg.seed)?;
    let mut proxy_scores = vec![0.0_f64; n];
    for fold in folds {
        let (idx, vals) = eval_proxy_fold_sequential(signal, x_features, fold, learner)?;
        for (pos, &row) in idx.iter().enumerate() {
            proxy_scores[row] = vals[pos];
        }
    }
    estimate_gates_from_proxy(signal, &proxy_scores, clusters, cfg)
}

fn validate_gates_feature_inputs(
    signal: CateSignal<'_>,
    x_features: MatRef<'_, f64>,
    unit_id: &[u32],
    time_id: &[u32],
) -> Result<usize, CateError> {
    let n = signal.validate()?;
    if x_features.nrows() != n {
        return Err(CateError::LengthMismatch {
            field: "x_features",
            expected: n,
            actual: x_features.nrows(),
        });
    }
    if unit_id.len() != n {
        return Err(CateError::LengthMismatch {
            field: "unit_id",
            expected: n,
            actual: unit_id.len(),
        });
    }
    if time_id.len() != n {
        return Err(CateError::LengthMismatch {
            field: "time_id",
            expected: n,
            actual: time_id.len(),
        });
    }
    for j in 0..x_features.ncols() {
        for i in 0..n {
            if !x_features[(i, j)].is_finite() {
                return Err(CateError::NonFiniteInput {
                    field: "x_features",
                });
            }
        }
    }
    Ok(n)
}

fn build_fold_feature_matrices(
    x_features: MatRef<'_, f64>,
    fold: &PanelFold,
) -> (Mat<f64>, Mat<f64>) {
    let p = x_features.ncols();
    let n_tr = fold.train_idx.len();
    let n_te = fold.test_idx.len();

    let mut x_tr = Mat::<f64>::zeros(n_tr, p);
    for (pos, &r) in fold.train_idx.iter().enumerate() {
        for j in 0..p {
            x_tr[(pos, j)] = x_features[(r, j)];
        }
    }
    let mut x_te = Mat::<f64>::zeros(n_te, p);
    for (pos, &r) in fold.test_idx.iter().enumerate() {
        for j in 0..p {
            x_te[(pos, j)] = x_features[(r, j)];
        }
    }
    (x_tr, x_te)
}

fn prepare_robinson_proxy_targets(
    y_tilde: &[f64],
    d_tilde: &[f64],
    train_idx: &[usize],
) -> (Vec<f64>, Vec<f64>, f64) {
    let n_tr = train_idx.len();
    let mut num_tr = Vec::with_capacity(n_tr);
    let mut den_tr = Vec::with_capacity(n_tr);
    let mut den_sum = 0.0_f64;
    for &r in train_idx {
        num_tr.push(y_tilde[r] * d_tilde[r]);
        let d2 = d_tilde[r] * d_tilde[r];
        den_tr.push(d2);
        den_sum += d2;
    }
    let den_floor = (0.05 * den_sum / (n_tr.max(1) as f64)).max(1e-12);
    (num_tr, den_tr, den_floor)
}

fn eval_proxy_fold_parallel<L: NuisanceLearner + Sync>(
    signal: CateSignal<'_>,
    x_features: MatRef<'_, f64>,
    fold: PanelFold,
    learner: &L,
) -> Result<(Vec<usize>, Vec<f64>), CateError> {
    let (x_tr, x_te) = build_fold_feature_matrices(x_features, &fold);
    let n_te = fold.test_idx.len();
    let mut preds = vec![0.0_f64; n_te];

    match signal {
        CateSignal::DoublyRobust(gamma) => {
            let y_tr: Vec<f64> = fold.train_idx.iter().map(|&r| gamma[r]).collect();
            learner.fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut preds)?;
        }
        CateSignal::RobinsonResiduals { y_tilde, d_tilde } => {
            let (num_tr, den_tr, den_floor) =
                prepare_robinson_proxy_targets(y_tilde, d_tilde, &fold.train_idx);
            let mut num_hat = vec![0.0_f64; n_te];
            let mut den_hat = vec![0.0_f64; n_te];
            let (r1, r2) = rayon::join(
                || learner.fit_predict(x_tr.as_ref(), &num_tr, x_te.as_ref(), &mut num_hat),
                || learner.fit_predict(x_tr.as_ref(), &den_tr, x_te.as_ref(), &mut den_hat),
            );
            r1?;
            r2?;
            for i in 0..n_te {
                preds[i] = num_hat[i] / den_hat[i].max(den_floor);
            }
        }
    }

    Ok((fold.test_idx, preds))
}

fn eval_proxy_fold_sequential<L: NuisanceLearner>(
    signal: CateSignal<'_>,
    x_features: MatRef<'_, f64>,
    fold: PanelFold,
    learner: &L,
) -> Result<(Vec<usize>, Vec<f64>), CateError> {
    let (x_tr, x_te) = build_fold_feature_matrices(x_features, &fold);
    let n_te = fold.test_idx.len();
    let mut preds = vec![0.0_f64; n_te];

    match signal {
        CateSignal::DoublyRobust(gamma) => {
            let y_tr: Vec<f64> = fold.train_idx.iter().map(|&r| gamma[r]).collect();
            learner.fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut preds)?;
        }
        CateSignal::RobinsonResiduals { y_tilde, d_tilde } => {
            let (num_tr, den_tr, den_floor) =
                prepare_robinson_proxy_targets(y_tilde, d_tilde, &fold.train_idx);
            let mut num_hat = vec![0.0_f64; n_te];
            let mut den_hat = vec![0.0_f64; n_te];
            learner.fit_predict(x_tr.as_ref(), &num_tr, x_te.as_ref(), &mut num_hat)?;
            learner.fit_predict(x_tr.as_ref(), &den_tr, x_te.as_ref(), &mut den_hat)?;
            for i in 0..n_te {
                preds[i] = num_hat[i] / den_hat[i].max(den_floor);
            }
        }
    }

    Ok((fold.test_idx, preds))
}

/// Fits orthogonal linear projection for any design W (moderators, BLP [1, S - S_bar],
/// or G sorted group indicators), returning CGM VCE + n x d influence Z_i = (W_eff^T W_eff)^-1 psi_i.
fn fit_linear_score_projection(
    signal: CateSignal<'_>,
    design: MatRef<'_, f64>,
    clusters: &[&[u32]],
    vce_cfg: &CgmConfig,
) -> Result<LinearProjectionFit, CateError> {
    let (n, d) = (design.nrows(), design.ncols());
    let mut gram = Mat::<f64>::zeros(d, d);
    let mut rhs = Mat::<f64>::zeros(d, 1);

    match signal {
        CateSignal::DoublyRobust(gamma) => {
            for i in 0..n {
                let gi = gamma[i];
                for r in 0..d {
                    let wr = design[(i, r)];
                    rhs[(r, 0)] += wr * gi;
                    for c in r..d {
                        gram[(r, c)] += wr * design[(i, c)];
                    }
                }
            }
        }
        CateSignal::RobinsonResiduals { y_tilde, d_tilde } => {
            for i in 0..n {
                let di = d_tilde[i];
                let yi = y_tilde[i];
                for r in 0..d {
                    let wr = di * design[(i, r)];
                    rhs[(r, 0)] += wr * yi;
                    for c in r..d {
                        gram[(r, c)] += wr * (di * design[(i, c)]);
                    }
                }
            }
        }
    }
    for r in 0..d {
        for c in (r + 1)..d {
            gram[(c, r)] = gram[(r, c)];
        }
    }

    // Verify invertibility and compute gram_inv cleanly.
    let lu_gram = gram.partial_piv_lu();
    let coef_mat = lu_gram.solve(rhs.as_ref());
    let eye = Mat::<f64>::identity(d, d);
    let gram_inv = lu_gram.solve(eye.as_ref());

    for r in 0..d {
        for c in 0..d {
            if !gram_inv[(r, c)].is_finite() {
                return Err(CateError::SingularDesign);
            }
        }
        if !coef_mat[(r, 0)].is_finite() {
            return Err(CateError::SingularDesign);
        }
    }

    let coef: Vec<f64> = (0..d).map(|j| coef_mat[(j, 0)]).collect();
    let mut scores = Mat::<f64>::zeros(n, d);

    match signal {
        CateSignal::DoublyRobust(gamma) => {
            for i in 0..n {
                let mut fit = 0.0_f64;
                for j in 0..d {
                    fit += design[(i, j)] * coef[j];
                }
                let err = gamma[i] - fit;
                for j in 0..d {
                    scores[(i, j)] = design[(i, j)] * err;
                }
            }
        }
        CateSignal::RobinsonResiduals { y_tilde, d_tilde } => {
            for i in 0..n {
                let di = d_tilde[i];
                let mut fit = 0.0_f64;
                for j in 0..d {
                    fit += design[(i, j)] * coef[j];
                }
                let err = y_tilde[i] - di * fit;
                for j in 0..d {
                    scores[(i, j)] = (di * design[(i, j)]) * err;
                }
            }
        }
    }

    let influence = scores.as_ref() * gram_inv.as_ref();
    let mut jac = Mat::<f64>::zeros(d, d);
    let inv_n = -1.0 / (n as f64);
    for r in 0..d {
        for c in 0..d {
            jac[(r, c)] = gram[(r, c)] * inv_n;
        }
    }

    let vce_meta = compute_cgm_vce(scores.as_ref(), jac.as_ref(), clusters, vce_cfg)?;
    Ok(LinearProjectionFit {
        coef,
        se: vce_meta.se.clone(),
        vcov: vce_meta.vcov.clone(),
        influence,
        vce_meta,
    })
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

    #[test]
    fn moderator_blp_and_gates_recover_heterogeneity_for_both_signals() {
        let mut rng = ChaCha8Rng::seed_from_u64(2027);
        let (n_u, n_t) = (80usize, 10usize);
        let n = n_u * n_t;

        let mut u = Vec::with_capacity(n);
        let mut t = Vec::with_capacity(n);
        let mut mods = Mat::<f64>::zeros(n, 2);
        let mut gamma = Vec::with_capacity(n);
        let mut d_tilde = Vec::with_capacity(n);
        let mut y_tilde = Vec::with_capacity(n);

        for i in 0..n_u {
            for j in 0..n_t {
                let row = i * n_t + j;
                u.push(i as u32);
                t.push(j as u32);
                let m1 = rng.gen_range(-1.5..1.5);
                let m2 = rng.gen_range(-1.5..1.5);
                mods[(row, 0)] = m1;
                mods[(row, 1)] = m2;

                let tau = 1.2 + 0.9 * m1 - 0.5 * m2;
                gamma.push(tau + rng.gen_range(-0.4..0.4));

                let dt = rng.gen_range(-1.2..1.2);
                let yt = tau * dt + rng.gen_range(-0.3..0.3);
                d_tilde.push(dt);
                y_tilde.push(yt);
            }
        }

        let blp_cfg = CateBlpConfig {
            bootstrap: WildBootstrapConfig {
                n_boot: 300,
                ..Default::default()
            },
            ..Default::default()
        };

        let dr_blp = estimate_moderator_blp(
            CateSignal::DoublyRobust(&gamma),
            mods.as_ref(),
            &[&u],
            &blp_cfg,
        )
        .unwrap();
        assert!((dr_blp.coef[0] - 1.2).abs() < 0.12);
        assert!((dr_blp.coef[1] - 0.9).abs() < 0.12);
        assert!((dr_blp.coef[2] - (-0.5)).abs() < 0.12);
        assert!(dr_blp.joint_het_p < 0.01);

        let rob_blp = estimate_moderator_blp(
            CateSignal::RobinsonResiduals {
                y_tilde: &y_tilde,
                d_tilde: &d_tilde,
            },
            mods.as_ref(),
            &[&u],
            &blp_cfg,
        )
        .unwrap();
        assert!((rob_blp.coef[0] - 1.2).abs() < 0.12);
        assert!((rob_blp.coef[1] - 0.9).abs() < 0.12);
        assert!((rob_blp.coef[2] - (-0.5)).abs() < 0.12);
        assert!(rob_blp.joint_het_p < 0.01);

        let gates_cfg = CateGatesConfig {
            n_groups: 4,
            resampling: ResamplingStrategy::UnitKFold { k_unit: 4 },
            bootstrap: WildBootstrapConfig {
                n_boot: 300,
                ..Default::default()
            },
            ..Default::default()
        };
        let learner = RidgeLearner::new(1e-2).unwrap();
        let par_gates = estimate_gates_parallel(
            CateSignal::RobinsonResiduals {
                y_tilde: &y_tilde,
                d_tilde: &d_tilde,
            },
            mods.as_ref(),
            &u,
            &t,
            &[&u],
            &learner,
            &gates_cfg,
        )
        .unwrap();
        let seq_gates = estimate_gates_sequential(
            CateSignal::RobinsonResiduals {
                y_tilde: &y_tilde,
                d_tilde: &d_tilde,
            },
            mods.as_ref(),
            &u,
            &t,
            &[&u],
            &learner,
            &gates_cfg,
        )
        .unwrap();

        assert!((par_gates.top_minus_bottom - seq_gates.top_minus_bottom).abs() < 1e-12);
        assert!(par_gates.group_gamma[3] > par_gates.group_gamma[0]);
        assert!(par_gates.top_minus_bottom > 1.0);
        assert!(par_gates.joint_het_p < 0.01);
    }
}

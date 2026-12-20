// crates/paneldml-core/src/learners/elastic_net.rs
use crate::learners::{CoreError, NuisanceLearner};
use faer::MatRef;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Minimum effective alpha used strictly for constructing the lambda_max grid under pure Ridge (alpha = 0).
const RIDGE_GRID_ALPHA: f64 = 1e-3;

/// Cross-validation penalty selection rule along the regularization path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LambdaRule {
    /// Penalty achieving the lowest out-of-fold inner CV mean squared error.
    Min,
    /// Largest penalty (sparsest model) within one standard error of the minimum CV MSE.
    OneSe,
}

/// Configuration for `ElasticNetLearner`.
#[derive(Debug, Clone)]
pub struct ElasticNetConfig {
    /// ElasticNet mixing parameter in [0, 1]: 1.0 = Lasso, 0.0 = Ridge, (0, 1) = ElasticNet.
    pub alpha: f64,
    /// Number of log-spaced penalties along the regularization path.
    pub n_lambda: usize,
    /// Optional lambda_min / lambda_max ratio; defaults to 1e-4 when n >= p and 1e-2 when n < p.
    pub lambda_min_ratio: Option<f64>,
    /// Number of inner cross-validation folds for penalty selection.
    pub cv_folds: usize,
    /// Selection rule (`Min` or `OneSe`).
    pub rule: LambdaRule,
    /// Relative coordinate-descent convergence tolerance on max_j v_j * (delta_beta_j)^2 / var(y).
    pub tol: f64,
    /// Maximum coordinate-descent sweeps per lambda value.
    pub max_iter: usize,
    /// Standardize predictors strictly inside every inner training fold (recommended).
    pub standardize: bool,
    /// Deterministic ChaCha8Rng seed for inner CV fold partitioning.
    pub seed: u64,
}

impl Default for ElasticNetConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            n_lambda: 100,
            lambda_min_ratio: None,
            cv_folds: 5,
            rule: LambdaRule::Min,
            tol: 1e-7,
            max_iter: 1_000,
            standardize: true,
            seed: 42,
        }
    }
}

impl ElasticNetConfig {
    /// Builds an `ElasticNetConfig` from a named host preset (`"rust_lasso"`,
    /// `"rust_elasticnet"`, or `"rust_ridge"`).
    pub fn from_kind(kind: &str, seed: u64) -> Self {
        let alpha = match kind {
            "rust_elasticnet" => 0.5,
            "rust_ridge" => 0.0,
            _ => 1.0,
        };
        Self {
            alpha,
            seed,
            ..Default::default()
        }
    }
}

/// Fitted cross-validated ElasticNet model in original (unstandardized) feature coordinates.
#[derive(Debug, Clone)]
pub struct ElasticNetFit {
    /// Intercept in original feature scale.
    pub intercept: f64,
    /// Selected coefficient vector in original feature scale (length p).
    pub coef: Vec<f64>,
    /// Selected regularization penalty lambda*.
    pub selected_lambda: f64,
    /// Index of selected_lambda inside `lambda_path`.
    pub selected_index: usize,
    /// Index of minimum CV MSE inside `lambda_path`.
    pub min_index: usize,
    /// Full descending regularization grid evaluated during CV.
    pub lambda_path: Vec<f64>,
    /// Out-of-fold inner CV mean squared error for each lambda.
    pub cv_mse: Vec<f64>,
    /// Across-fold standard error of inner CV MSE for each lambda.
    pub cv_se: Vec<f64>,
}

impl ElasticNetFit {
    /// Evaluates predictions on `x_test` in original feature scale.
    pub fn predict(&self, x_test: MatRef<'_, f64>, out_pred: &mut [f64]) -> Result<(), CoreError> {
        let (n_te, p) = (x_test.nrows(), x_test.ncols());
        if p != self.coef.len() {
            return Err(CoreError::DimensionMismatch {
                context: "x_test.ncols",
                expected: self.coef.len(),
                actual: p,
            });
        }
        if out_pred.len() != n_te {
            return Err(CoreError::DimensionMismatch {
                context: "out_pred",
                expected: n_te,
                actual: out_pred.len(),
            });
        }

        // Gather nonzero coefficients so sparse high-dimensional prediction skips zero columns.
        let active: Vec<(usize, f64)> = self
            .coef
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, b)| b != 0.0)
            .collect();

        for i in 0..n_te {
            let mut pred = self.intercept;
            for &(j, bj) in &active {
                pred += x_test[(i, j)] * bj;
            }
            out_pred[i] = pred;
        }
        Ok(())
    }
}

/// Pure-Rust, thread-safe Lasso / ElasticNet / Ridge nuisance learner with zero-leakage inner CV.
#[derive(Debug, Clone)]
pub struct ElasticNetLearner {
    config: ElasticNetConfig,
}

impl ElasticNetLearner {
    pub fn new(config: ElasticNetConfig) -> Result<Self, CoreError> {
        if !config.alpha.is_finite() || config.alpha < 0.0 || config.alpha > 1.0 {
            return Err(CoreError::InvalidParameter {
                param: "alpha",
                reason: format!("must lie in [0, 1], got {}", config.alpha),
            });
        }
        if config.n_lambda == 0 {
            return Err(CoreError::InvalidParameter {
                param: "n_lambda",
                reason: "must be at least 1".into(),
            });
        }
        if let Some(r) = config.lambda_min_ratio {
            if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                return Err(CoreError::InvalidParameter {
                    param: "lambda_min_ratio",
                    reason: format!("must lie strictly in (0, 1), got {r}"),
                });
            }
        }
        if config.cv_folds < 2 {
            return Err(CoreError::InvalidParameter {
                param: "cv_folds",
                reason: format!("must be at least 2, got {}", config.cv_folds),
            });
        }
        if !config.tol.is_finite() || config.tol <= 0.0 {
            return Err(CoreError::InvalidParameter {
                param: "tol",
                reason: format!("must be finite and positive, got {}", config.tol),
            });
        }
        if config.max_iter == 0 {
            return Err(CoreError::InvalidParameter {
                param: "max_iter",
                reason: "must be at least 1".into(),
            });
        }
        Ok(Self { config })
    }

    pub fn config(&self) -> &ElasticNetConfig {
        &self.config
    }

    /// Fits the full regularization path and selects lambda via zero-leakage inner CV.
    pub fn fit_cv(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
    ) -> Result<ElasticNetFit, CoreError> {
        let (n, p) = (x_train.nrows(), x_train.ncols());
        if n < 2 {
            return Err(CoreError::InsufficientSamples {
                actual: n,
                min_required: 2,
            });
        }
        if y_train.len() != n {
            return Err(CoreError::DimensionMismatch {
                context: "y_train",
                expected: n,
                actual: y_train.len(),
            });
        }

        let inv_n = 1.0 / (n as f64);
        let y_mean = y_train.iter().sum::<f64>() * inv_n;

        // Degenerate fast path: zero predictors or constant response.
        let y_var: f64 = y_train
            .iter()
            .map(|&yi| {
                let d = yi - y_mean;
                d * d
            })
            .sum::<f64>()
            * inv_n;
        if p == 0 || y_var <= 1e-30 {
            return Ok(ElasticNetFit {
                intercept: y_mean,
                coef: vec![0.0; p],
                selected_lambda: 0.0,
                selected_index: 0,
                min_index: 0,
                lambda_path: vec![0.0],
                cv_mse: vec![y_var],
                cv_se: vec![0.0],
            });
        }

        // 1. Standardize full training design and construct canonical log-spaced lambda grid.
        let all_rows: Vec<usize> = (0..n).collect();
        let full_std =
            StandardizedDesign::from_rows(x_train, y_train, &all_rows, self.config.standardize);
        let lambda_path = build_lambda_path(&full_std, &self.config);
        let n_lam = lambda_path.len();

        // If all features are constant or orthogonal to y, lambda_max is 0 -> intercept-only model.
        if lambda_path[0] <= 1e-15 {
            return Ok(ElasticNetFit {
                intercept: full_std.y_mean,
                coef: vec![0.0; p],
                selected_lambda: 0.0,
                selected_index: 0,
                min_index: 0,
                lambda_path,
                cv_mse: vec![full_std.y_var; n_lam],
                cv_se: vec![0.0; n_lam],
            });
        }

        // 2. Solve full-training regularization path once (warm starts + KKT active sets).
        let full_path = solve_regularization_path(&full_std, &lambda_path, &self.config);

        if n_lam == 1 || n < 4 {
            let (intercept, coef) = full_std.unstandardize(&full_path[0]);
            return Ok(ElasticNetFit {
                intercept,
                coef,
                selected_lambda: lambda_path[0],
                selected_index: 0,
                min_index: 0,
                lambda_path,
                cv_mse: vec![full_std.y_var],
                cv_se: vec![0.0],
            });
        }

        // 3. Zero-leakage inner K-fold CV: each fold standardizes strictly on its own tr_idx.
        let v_folds = self.config.cv_folds.min(n);
        let splits = build_inner_cv_splits(n, v_folds, self.config.seed);

        let fold_mses: Vec<(usize, Vec<f64>)> = splits
            .into_par_iter()
            .map(|(tr_idx, va_idx)| {
                let fold_std = StandardizedDesign::from_rows(
                    x_train,
                    y_train,
                    &tr_idx,
                    self.config.standardize,
                );
                let fold_path = solve_regularization_path(&fold_std, &lambda_path, &self.config);

                let mut mses = vec![0.0_f64; n_lam];
                let inv_va = 1.0 / (va_idx.len() as f64);

                for (k, beta_std) in fold_path.iter().enumerate() {
                    let (b0, beta_raw) = fold_std.unstandardize(beta_std);
                    let active: Vec<(usize, f64)> = beta_raw
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(_, b)| b != 0.0)
                        .collect();

                    let mut sse = 0.0_f64;
                    for &row in &va_idx {
                        let mut pred = b0;
                        for &(j, bj) in &active {
                            pred += x_train[(row, j)] * bj;
                        }
                        let err = y_train[row] - pred;
                        sse += err * err;
                    }
                    mses[k] = sse * inv_va;
                }
                (va_idx.len(), mses)
            })
            .collect();

        // 4. Aggregate weighted CV MSE and across-fold SE, then apply Min or OneSe rule.
        let mut cv_mse = vec![0.0_f64; n_lam];
        let mut cv_se = vec![0.0_f64; n_lam];
        let v_f64 = fold_mses.len() as f64;

        for k in 0..n_lam {
            let mut weighted_sum = 0.0_f64;
            let mut mean_unweighted = 0.0_f64;
            for (n_va, mses) in &fold_mses {
                weighted_sum += (*n_va as f64) * mses[k];
                mean_unweighted += mses[k];
            }
            cv_mse[k] = weighted_sum * inv_n;
            mean_unweighted /= v_f64;

            if fold_mses.len() >= 2 {
                let ss: f64 = fold_mses
                    .iter()
                    .map(|(_, mses)| {
                        let d = mses[k] - mean_unweighted;
                        d * d
                    })
                    .sum();
                cv_se[k] = (ss / (v_f64 * (v_f64 - 1.0))).sqrt();
            }
        }

        let mut min_index = 0usize;
        let mut min_mse = f64::INFINITY;
        for (k, &m) in cv_mse.iter().enumerate() {
            if m < min_mse {
                min_mse = m;
                min_index = k;
            }
        }

        let selected_index = match self.config.rule {
            LambdaRule::Min => min_index,
            LambdaRule::OneSe => {
                let threshold = cv_mse[min_index] + cv_se[min_index];
                // Lambda grid is strictly descending: smallest index gives largest lambda (sparsest).
                (0..=min_index)
                    .find(|&k| cv_mse[k] <= threshold)
                    .unwrap_or(min_index)
            }
        };

        let (intercept, coef) = full_std.unstandardize(&full_path[selected_index]);

        Ok(ElasticNetFit {
            intercept,
            coef,
            selected_lambda: lambda_path[selected_index],
            selected_index,
            min_index,
            lambda_path,
            cv_mse,
            cv_se,
        })
    }
}

impl NuisanceLearner for ElasticNetLearner {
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
        let fit = self.fit_cv(x_train, y_train)?;
        fit.predict(x_test, out_pred)
    }
}

// ---------------------------------------------------------------------------
// Contiguous Column-Major Standardized Design & Path Solver
// ---------------------------------------------------------------------------

struct StandardizedDesign {
    n: usize,
    p: usize,
    /// Column-major storage: column j occupies z_cols[j * n .. (j + 1) * n].
    z_cols: Vec<f64>,
    /// Centered response y_c = y - y_mean.
    y_centered: Vec<f64>,
    y_mean: f64,
    y_var: f64,
    x_mean: Vec<f64>,
    /// 1 / sd_j when standardized and non-constant; 1.0 when unstandardized; 0.0 when constant.
    x_inv_sd: Vec<f64>,
    /// v_j = (1 / n) * || z_j ||_2^2 (1.0 for standardized non-constant columns, 0.0 for constant).
    col_var: Vec<f64>,
    /// False for zero-variance columns so they never enter the active set.
    non_constant: Vec<bool>,
}

impl StandardizedDesign {
    fn from_rows(x: MatRef<'_, f64>, y: &[f64], rows: &[usize], standardize: bool) -> Self {
        let n = rows.len();
        let p = x.ncols();
        let inv_n = 1.0 / (n as f64);

        let y_mean = rows.iter().map(|&r| y[r]).sum::<f64>() * inv_n;
        let mut y_centered = Vec::with_capacity(n);
        let mut y_ss = 0.0_f64;
        for &r in rows {
            let yc = y[r] - y_mean;
            y_ss += yc * yc;
            y_centered.push(yc);
        }
        let y_var = y_ss * inv_n;

        let mut z_cols = vec![0.0_f64; n * p];
        let mut x_mean = vec![0.0_f64; p];
        let mut x_inv_sd = vec![0.0_f64; p];
        let mut col_var = vec![0.0_f64; p];
        let mut non_constant = vec![false; p];

        for j in 0..p {
            let mut sum = 0.0_f64;
            for &r in rows {
                sum += x[(r, j)];
            }
            let mu = sum * inv_n;
            x_mean[j] = mu;

            let col = &mut z_cols[j * n..(j + 1) * n];
            let mut ss = 0.0_f64;
            for (pos, &r) in rows.iter().enumerate() {
                let xc = x[(r, j)] - mu;
                col[pos] = xc;
                ss += xc * xc;
            }

            let var = ss * inv_n;
            let sd = var.sqrt();
            if sd <= 1e-12 {
                col.fill(0.0);
                continue;
            }

            non_constant[j] = true;
            if standardize {
                let inv_sd = 1.0 / sd;
                for val in col.iter_mut() {
                    *val *= inv_sd;
                }
                x_inv_sd[j] = inv_sd;
                col_var[j] = 1.0;
            } else {
                x_inv_sd[j] = 1.0;
                col_var[j] = var;
            }
        }

        Self {
            n,
            p,
            z_cols,
            y_centered,
            y_mean,
            y_var,
            x_mean,
            x_inv_sd,
            col_var,
            non_constant,
        }
    }

    #[inline]
    fn col(&self, j: usize) -> &[f64] {
        &self.z_cols[j * self.n..(j + 1) * self.n]
    }

    /// Maps standardized coefficients back to raw-scale `(intercept, coef)`.
    fn unstandardize(&self, beta_std: &[f64]) -> (f64, Vec<f64>) {
        let mut coef = vec![0.0_f64; self.p];
        let mut intercept = self.y_mean;
        for j in 0..self.p {
            let b_raw = beta_std[j] * self.x_inv_sd[j];
            coef[j] = b_raw;
            intercept -= self.x_mean[j] * b_raw;
        }
        (intercept, coef)
    }
}

/// Computes exact lambda_max = max_j |z_j^T y_c / n| / alpha_eff and returns a descending log-spaced grid.
fn build_lambda_path(design: &StandardizedDesign, cfg: &ElasticNetConfig) -> Vec<f64> {
    let inv_n = 1.0 / (design.n as f64);
    let mut max_corr = 0.0_f64;
    for j in 0..design.p {
        if !design.non_constant[j] {
            continue;
        }
        let corr = dot(design.col(j), &design.y_centered).abs() * inv_n;
        if corr > max_corr {
            max_corr = corr;
        }
    }

    let alpha_eff = if cfg.alpha > 0.0 {
        cfg.alpha
    } else {
        RIDGE_GRID_ALPHA
    };
    let lambda_max = max_corr / alpha_eff;
    if cfg.n_lambda == 1 || lambda_max <= 1e-15 {
        return vec![lambda_max];
    }

    let min_ratio = cfg
        .lambda_min_ratio
        .unwrap_or(if design.n >= design.p { 1e-4 } else { 1e-2 });

    let log_max = lambda_max.ln();
    let log_min = (lambda_max * min_ratio).ln();
    let step = (log_min - log_max) / ((cfg.n_lambda - 1) as f64);

    (0..cfg.n_lambda)
        .map(|k| {
            if k == 0 {
                lambda_max
            } else {
                (log_max + (k as f64) * step).exp()
            }
        })
        .collect()
}

/// Solves the entire descending regularization path using pathwise warm starts and KKT active-set cycling.
fn solve_regularization_path(
    design: &StandardizedDesign,
    lambda_path: &[f64],
    cfg: &ElasticNetConfig,
) -> Vec<Vec<f64>> {
    let n = design.n;
    let p = design.p;
    let inv_n = 1.0 / (n as f64);
    let alpha = cfg.alpha;
    let thresh_scale = cfg.tol * design.y_var.max(1e-12);

    let mut beta = vec![0.0_f64; p];
    let mut resid = design.y_centered.clone();
    let mut in_active = vec![false; p];
    let mut active_list: Vec<usize> = Vec::with_capacity(p.min(64));

    // For pure Ridge (alpha == 0), every non-constant feature is active throughout the path.
    if alpha == 0.0 {
        for j in 0..p {
            if design.non_constant[j] {
                in_active[j] = true;
                active_list.push(j);
            }
        }
    }

    let mut path_coefs = Vec::with_capacity(lambda_path.len());

    for &lambda in lambda_path {
        let l1 = lambda * alpha;
        let l2 = lambda * (1.0 - alpha);
        let mut total_sweeps = 0usize;

        // Outer loop: converge on active set, then verify KKT conditions across all inactive features.
        loop {
            // 1. Inner active-set coordinate descent sweeps.
            while total_sweeps < cfg.max_iter && !active_list.is_empty() {
                total_sweeps += 1;
                let mut max_delta_sq = 0.0_f64;

                for &j in &active_list {
                    let old_b = beta[j];
                    let vj = design.col_var[j];
                    let zj = design.col(j);
                    let u = dot(zj, &resid) * inv_n + vj * old_b;
                    let new_b = soft_threshold(u, l1) / (vj + l2);
                    let delta = new_b - old_b;
                    if delta != 0.0 {
                        beta[j] = new_b;
                        axpy_sub(&mut resid, delta, zj);
                        let d_sq = vj * delta * delta;
                        if d_sq > max_delta_sq {
                            max_delta_sq = d_sq;
                        }
                    }
                }

                if max_delta_sq <= thresh_scale {
                    break;
                }
            }

            // Recompute exact residual from active weights to prevent cumulative floating-point drift.
            recompute_residual(design, &active_list, &beta, &mut resid);

            if alpha == 0.0 || total_sweeps >= cfg.max_iter {
                break;
            }

            // 2. Full KKT stationarity check on all inactive non-constant features: |z_j^T r / n| <= l1.
            let mut kkt_violated = false;
            let kkt_tol = l1 + 1e-12 * (1.0 + l1);

            for j in 0..p {
                if !design.non_constant[j] || in_active[j] {
                    continue;
                }
                let zj = design.col(j);
                let g_j = dot(zj, &resid) * inv_n;
                if g_j.abs() > kkt_tol {
                    let vj = design.col_var[j];
                    let new_b = soft_threshold(g_j, l1) / (vj + l2);
                    if new_b != 0.0 {
                        beta[j] = new_b;
                        axpy_sub(&mut resid, new_b, zj);
                        in_active[j] = true;
                        active_list.push(j);
                        kkt_violated = true;
                    }
                }
            }

            if !kkt_violated {
                break;
            }
        }

        path_coefs.push(beta.clone());
    }

    path_coefs
}

#[inline]
fn soft_threshold(u: f64, gamma: f64) -> f64 {
    if u > gamma {
        u - gamma
    } else if u < -gamma {
        u + gamma
    } else {
        0.0
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        acc += ai * bi;
    }
    acc
}

#[inline]
fn axpy_sub(r: &mut [f64], delta: f64, z: &[f64]) {
    debug_assert_eq!(r.len(), z.len());
    for (ri, &zi) in r.iter_mut().zip(z.iter()) {
        *ri -= delta * zi;
    }
}

fn recompute_residual(
    design: &StandardizedDesign,
    active_list: &[usize],
    beta: &[f64],
    resid: &mut [f64],
) {
    resid.copy_from_slice(&design.y_centered);
    for &j in active_list {
        let bj = beta[j];
        if bj != 0.0 {
            axpy_sub(resid, bj, design.col(j));
        }
    }
}

fn build_inner_cv_splits(n: usize, v_folds: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for i in (1..n).rev() {
        let j = rng.gen_range(0..=i);
        perm.swap(i, j);
    }

    let mut fold_of = vec![0usize; n];
    for (pos, &row) in perm.iter().enumerate() {
        fold_of[row] = pos % v_folds;
    }

    (0..v_folds)
        .map(|v| {
            let mut tr = Vec::with_capacity(n);
            let mut va = Vec::with_capacity(n / v_folds + 1);
            for i in 0..n {
                if fold_of[i] == v {
                    va.push(i);
                } else {
                    tr.push(i);
                }
            }
            (tr, va)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{linalg::solvers::SpSolver, Mat};

    fn make_sparse_problem(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut x = Mat::<f64>::zeros(n, p);
        for i in 0..n {
            // Induce moderate correlation across adjacent predictors to stress active-set cycling.
            let common = rng.gen_range(-1.0..1.0);
            for j in 0..p {
                x[(i, j)] = 0.35 * common + rng.gen_range(-1.5..1.5);
            }
        }
        let mut true_beta = vec![0.0_f64; p];
        true_beta[0] = 2.5;
        true_beta[1] = -1.8;
        true_beta[2] = 1.2;
        true_beta[3] = -0.9;

        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let mut signal = 1.25;
            for j in 0..4 {
                signal += x[(i, j)] * true_beta[j];
            }
            y.push(signal + rng.gen_range(-0.35..0.35));
        }
        (x, y, true_beta)
    }

    #[test]
    fn kkt_optimality_holds_across_entire_lasso_and_elasticnet_paths() {
        let (x, y, _) = make_sparse_problem(140, 35, 2026);
        let all_rows: Vec<usize> = (0..140).collect();

        for alpha in [1.0_f64, 0.5] {
            let cfg = ElasticNetConfig {
                alpha,
                n_lambda: 30,
                tol: 1e-11,
                max_iter: 4_000,
                ..Default::default()
            };
            let design = StandardizedDesign::from_rows(x.as_ref(), &y, &all_rows, true);
            let lambdas = build_lambda_path(&design, &cfg);
            let path = solve_regularization_path(&design, &lambdas, &cfg);

            // At lambda_max (k = 0), every coefficient must be exactly zero.
            assert!(path[0].iter().all(|&b| b == 0.0));

            let inv_n = 1.0 / (design.n as f64);
            for (k, (&lam, beta)) in lambdas.iter().zip(&path).enumerate() {
                let l1 = lam * alpha;
                let l2 = lam * (1.0 - alpha);

                // Exact residual r = y_c - Z beta.
                let mut resid = design.y_centered.clone();
                for j in 0..design.p {
                    if beta[j] != 0.0 {
                        axpy_sub(&mut resid, beta[j], design.col(j));
                    }
                }

                for j in 0..design.p {
                    let g_j = dot(design.col(j), &resid) * inv_n;
                    let subgrad_lhs = g_j - l2 * beta[j];
                    if beta[j] == 0.0 {
                        assert!(
                            subgrad_lhs.abs() <= l1 + 1e-5,
                            "KKT violation (zero coord) at alpha={alpha}, k={k}, j={j}: |{subgrad_lhs}| > {l1}"
                        );
                    } else {
                        let expected = l1 * beta[j].signum();
                        assert!(
                            (subgrad_lhs - expected).abs() <= 1e-5,
                            "KKT violation (active coord) at alpha={alpha}, k={k}, j={j}: got {subgrad_lhs}, expected {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pure_ridge_path_matches_closed_form_normal_equations() {
        let (x, y, _) = make_sparse_problem(100, 12, 707);
        let all_rows: Vec<usize> = (0..100).collect();
        let cfg = ElasticNetConfig {
            alpha: 0.0,
            n_lambda: 10,
            tol: 1e-12,
            max_iter: 5_000,
            ..Default::default()
        };
        let design = StandardizedDesign::from_rows(x.as_ref(), &y, &all_rows, true);
        let lambdas = build_lambda_path(&design, &cfg);
        let path = solve_regularization_path(&design, &lambdas, &cfg);

        // Check closed-form ((1/n) Z^T Z + lambda I) beta = (1/n) Z^T y_c at midpoint lambda.
        let idx = 5usize;
        let lam = lambdas[idx];
        let p = design.p;
        let inv_n = 1.0 / (design.n as f64);

        let mut gram = Mat::<f64>::zeros(p, p);
        let mut rhs = Mat::<f64>::zeros(p, 1);
        for r in 0..p {
            rhs[(r, 0)] = dot(design.col(r), &design.y_centered) * inv_n;
            for c in r..p {
                let v = dot(design.col(r), design.col(c)) * inv_n;
                gram[(r, c)] = v;
                gram[(c, r)] = v;
            }
            gram[(r, r)] += lam;
        }
        let exact = gram.partial_piv_lu().solve(rhs.as_ref());
        for j in 0..p {
            assert!(
                (path[idx][j] - exact[(j, 0)]).abs() < 1e-6,
                "ridge mismatch at j={j}: cd={} exact={}",
                path[idx][j],
                exact[(j, 0)]
            );
        }
    }

    #[test]
    fn cv_recovers_sparse_signal_and_onese_is_at_least_as_sparse_as_min() {
        let (x_tr, y_tr, true_beta) = make_sparse_problem(240, 50, 101);
        let (x_te, y_te, _) = make_sparse_problem(80, 50, 202);

        let min_learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 60,
            cv_folds: 5,
            rule: LambdaRule::Min,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let onese_learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 60,
            cv_folds: 5,
            rule: LambdaRule::OneSe,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let fit_min = min_learner.fit_cv(x_tr.as_ref(), &y_tr).unwrap();
        let fit_1se = onese_learner.fit_cv(x_tr.as_ref(), &y_tr).unwrap();

        assert!(fit_1se.selected_lambda >= fit_min.selected_lambda);
        let nnz_min = fit_min.coef.iter().filter(|&&b| b != 0.0).count();
        let nnz_1se = fit_1se.coef.iter().filter(|&&b| b != 0.0).count();
        assert!(nnz_1se <= nnz_min);

        // True support recovered cleanly with low out-of-sample RMSE.
        for j in 0..4 {
            assert!(
                (fit_min.coef[j] - true_beta[j]).abs() < 0.15,
                "coef[{j}] = {}, expected {}",
                fit_min.coef[j],
                true_beta[j]
            );
        }

        let mut preds = vec![0.0_f64; 80];
        min_learner
            .fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut preds)
            .unwrap();
        let mse: f64 = preds
            .iter()
            .zip(&y_te)
            .map(|(p, y)| (p - y).powi(2))
            .sum::<f64>()
            / 80.0;
        assert!(
            mse.sqrt() < 0.30,
            "out-of-sample RMSE too high: {}",
            mse.sqrt()
        );
    }

    #[test]
    fn handles_constant_columns_zero_covariates_and_thread_determinism() {
        let (mut x, y, _) = make_sparse_problem(100, 10, 555);
        // Make columns 4 and 9 constant.
        for i in 0..100 {
            x[(i, 4)] = 7.0;
            x[(i, 9)] = -3.0;
        }

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 0.7,
            n_lambda: 35,
            cv_folds: 5,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        let f1 = pool1.install(|| learner.fit_cv(x.as_ref(), &y)).unwrap();
        let f4 = pool4.install(|| learner.fit_cv(x.as_ref(), &y)).unwrap();

        assert_eq!(f1.coef[4], 0.0);
        assert_eq!(f1.coef[9], 0.0);
        assert_eq!(f1.intercept.to_bits(), f4.intercept.to_bits());
        assert_eq!(f1.coef, f4.coef);
        assert_eq!(f1.selected_index, f4.selected_index);

        // Zero-covariate edge case predicts exact training sample mean.
        let empty_x = Mat::<f64>::zeros(100, 0);
        let mut pred = vec![0.0_f64; 5];
        let empty_te = Mat::<f64>::zeros(5, 0);
        learner
            .fit_predict(empty_x.as_ref(), &y, empty_te.as_ref(), &mut pred)
            .unwrap();
        let y_mean = y.iter().sum::<f64>() / 100.0;
        for &p_val in &pred {
            assert!((p_val - y_mean).abs() < 1e-12);
        }
    }
}

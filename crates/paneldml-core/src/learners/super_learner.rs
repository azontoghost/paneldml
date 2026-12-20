// crates/paneldml-core/src/learners/super_learner.rs
use crate::learners::{CoreError, NuisanceLearner};
use faer::{linalg::solvers::SpSolver, Mat, MatRef, Side};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const DEFAULT_FISTA_MAX_ITER: usize = 2_000;
const DEFAULT_FISTA_TOL: f64 = 1e-10;

#[derive(Debug, Clone)]
pub struct SuperLearnerConfig {
    /// Number of inner cross-validation folds V used to build out-of-fold meta-features.
    pub cv_folds: usize,
    /// When true, restrict weights to the probability simplex (w >= 0, sum w = 1).
    /// When false, solve unconstrained NNLS (w >= 0) via Lawson-Hanson.
    pub simplex: bool,
    /// Candidate learners with weights below `weight_tol` are pruned before final refit.
    pub weight_tol: f64,
    pub fista_max_iter: usize,
    pub fista_tol: f64,
    pub seed: u64,
}

impl Default for SuperLearnerConfig {
    fn default() -> Self {
        Self {
            cv_folds: 5,
            simplex: true,
            weight_tol: 1e-8,
            fista_max_iter: DEFAULT_FISTA_MAX_ITER,
            fista_tol: DEFAULT_FISTA_TOL,
            seed: 42,
        }
    }
}

/// Solves for optimal non-negative ensemble weights minimizing (1 / 2n) || Z w - y ||_2^2.
///
/// - `simplex == true`: FISTA with O'Donoghue-Candes (2015) gradient-based adaptive restart
///   and exact O(M log M) Duchi et al. (2008) Euclidean projection onto the probability simplex.
/// - `simplex == false`: Lawson & Hanson (1974) active-set NNLS over the precomputed M x M Gram system.
pub fn solve_simplex_weights(
    meta_z: MatRef<'_, f64>,
    y: &[f64],
    simplex: bool,
) -> Result<Vec<f64>, CoreError> {
    solve_weights_with_opts(
        meta_z,
        y,
        simplex,
        DEFAULT_FISTA_MAX_ITER,
        DEFAULT_FISTA_TOL,
    )
}

fn solve_weights_with_opts(
    meta_z: MatRef<'_, f64>,
    y: &[f64],
    simplex: bool,
    fista_max_iter: usize,
    fista_tol: f64,
) -> Result<Vec<f64>, CoreError> {
    let (n, m) = (meta_z.nrows(), meta_z.ncols());
    if n == 0 {
        return Err(CoreError::InsufficientSamples {
            actual: 0,
            min_required: 1,
        });
    }
    if m == 0 {
        return Err(CoreError::InvalidParameter {
            param: "meta_z",
            reason: "requires at least 1 candidate learner column".into(),
        });
    }
    if y.len() != n {
        return Err(CoreError::DimensionMismatch {
            context: "y",
            expected: n,
            actual: y.len(),
        });
    }

    // Precompute scaled Gram G = (1/n) Z^T Z (M x M), c = (1/n) Z^T y (M), and per-learner MSE.
    let inv_n = 1.0 / (n as f64);
    let mut gram = Mat::<f64>::zeros(m, m);
    let mut rhs = vec![0.0_f64; m];
    let mut learner_mse = vec![0.0_f64; m];

    for i in 0..n {
        let yi = y[i];
        for a in 0..m {
            let za = meta_z[(i, a)];
            let diff = za - yi;
            learner_mse[a] += diff * diff;
            rhs[a] += za * yi;
            for b in a..m {
                gram[(a, b)] += za * meta_z[(i, b)];
            }
        }
    }
    for a in 0..m {
        rhs[a] *= inv_n;
        learner_mse[a] *= inv_n;
        gram[(a, a)] *= inv_n;
        for b in (a + 1)..m {
            let v = gram[(a, b)] * inv_n;
            gram[(a, b)] = v;
            gram[(b, a)] = v;
        }
    }

    if m == 1 {
        if simplex {
            return Ok(vec![1.0]);
        }
        let w0 = if gram[(0, 0)] > 1e-15 {
            (rhs[0] / gram[(0, 0)]).max(0.0)
        } else {
            0.0
        };
        return Ok(vec![w0]);
    }

    if simplex {
        solve_simplex_fista(gram.as_ref(), &rhs, &learner_mse, fista_max_iter, fista_tol)
    } else {
        solve_lawson_hanson_nnls(gram.as_ref(), &rhs)
    }
}

/// Exact O(M log M) Euclidean projection onto the probability simplex { w >= 0 : sum w = 1 }
/// (Duchi, Shalev-Shwartz, Singer, & Chandra, 2008).
pub fn project_onto_simplex(v: &[f64]) -> Vec<f64> {
    let m = v.len();
    if m == 0 {
        return Vec::new();
    }
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));

    let mut cum_sum = 0.0_f64;
    let mut rho = 0usize;
    let mut rho_sum = 0.0_f64;

    for (j, &uj) in u.iter().enumerate() {
        cum_sum += uj;
        let k = (j + 1) as f64;
        if uj - (cum_sum - 1.0) / k > 0.0 {
            rho = j + 1;
            rho_sum = cum_sum;
        }
    }

    let theta = (rho_sum - 1.0) / (rho.max(1) as f64);
    v.iter().map(|&vi| (vi - theta).max(0.0)).collect()
}

/// FISTA with O'Donoghue & Candes (2015) gradient-based adaptive momentum restart.
fn solve_simplex_fista(
    gram: MatRef<'_, f64>,
    rhs: &[f64],
    learner_mse: &[f64],
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, CoreError> {
    let m = rhs.len();

    // Compute exact Lipschitz constant L = lambda_max(G) via symmetric eigendecomposition.
    let evd = gram.selfadjoint_eigendecomposition(Side::Lower);
    let eigvals = evd.s().column_vector();
    let mut lip = 0.0_f64;
    for j in 0..m {
        if eigvals[j] > lip {
            lip = eigvals[j];
        }
    }

    // Warm-start at the discrete SuperLearner winner (minimum CV MSE).
    let best_idx = learner_mse
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx);

    let mut w = vec![0.0_f64; m];
    w[best_idx] = 1.0;

    if lip <= 1e-15 {
        return Ok(w);
    }

    let step = 1.0 / lip;
    let mut y_acc = w.clone();
    let mut t = 1.0_f64;
    let mut grad = vec![0.0_f64; m];
    let mut candidate = vec![0.0_f64; m];

    for _iter in 0..max_iter {
        // grad = G * y_acc - rhs
        for r in 0..m {
            let mut acc = -rhs[r];
            for c in 0..m {
                acc += gram[(r, c)] * y_acc[c];
            }
            grad[r] = acc;
            candidate[r] = y_acc[r] - step * acc;
        }

        let w_next = project_onto_simplex(&candidate);

        // O'Donoghue-Candes gradient restart criterion: (y_acc - w_next)^T (w_next - w) > 0.
        let mut restart_dot = 0.0_f64;
        let mut step_norm_sq = 0.0_f64;
        let mut map_norm_sq = 0.0_f64;
        for j in 0..m {
            let dw = w_next[j] - w[j];
            let dy = y_acc[j] - w_next[j];
            restart_dot += dy * dw;
            step_norm_sq += dw * dw;
            map_norm_sq += dy * dy;
        }

        if restart_dot > 0.0 {
            t = 1.0;
            y_acc.copy_from_slice(&w_next);
            w = w_next;
            continue;
        }

        // Check both step size and projected gradient mapping norm.
        if step_norm_sq.sqrt() <= tol && (lip * map_norm_sq.sqrt()) <= tol * (lip + 1.0) {
            w = w_next;
            break;
        }

        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let beta = (t - 1.0) / t_next;
        for j in 0..m {
            y_acc[j] = w_next[j] + beta * (w_next[j] - w[j]);
        }
        t = t_next;
        w = w_next;
    }

    // Re-normalize tiny floating-point rounding drift to exact unit sum.
    let total: f64 = w.iter().sum();
    if total > 0.0 {
        for v in &mut w {
            *v /= total;
        }
    } else {
        w[best_idx] = 1.0;
    }
    Ok(w)
}

/// Active-set Lawson & Hanson (1974) Non-Negative Least Squares (w >= 0).
fn solve_lawson_hanson_nnls(gram: MatRef<'_, f64>, rhs: &[f64]) -> Result<Vec<f64>, CoreError> {
    let m = rhs.len();
    let mut w = vec![0.0_f64; m];
    let mut passive = vec![false; m];

    let max_diag = (0..m).map(|j| gram[(j, j)]).fold(0.0_f64, f64::max);
    let rhs_scale = rhs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let kkt_tol = 1e-11 * rhs_scale;
    let ridge_guard = 1e-13 * max_diag.max(1.0);
    let max_outer = 10 * m;

    for _outer in 0..max_outer {
        // Compute negative gradient r = rhs - G * w.
        let mut best_j: Option<usize> = None;
        let mut best_grad = kkt_tol;

        for j in 0..m {
            if passive[j] {
                continue;
            }
            let mut gw = 0.0_f64;
            for c in 0..m {
                gw += gram[(j, c)] * w[c];
            }
            let rj = rhs[j] - gw;
            if rj > best_grad {
                best_grad = rj;
                best_j = Some(j);
            }
        }

        let Some(enter_j) = best_j else {
            break; // All active coordinates satisfy KKT dual feasibility.
        };
        passive[enter_j] = true;

        // Inner loop: solve unconstrained LS on passive set and retract to boundary if negative.
        for _inner in 0..max_outer {
            let p_idx: Vec<usize> = (0..m).filter(|&j| passive[j]).collect();
            let k = p_idx.len();
            if k == 0 {
                break;
            }

            let mut sub_g = Mat::<f64>::zeros(k, k);
            let mut sub_rhs = Mat::<f64>::zeros(k, 1);
            for a in 0..k {
                let ia = p_idx[a];
                sub_rhs[(a, 0)] = rhs[ia];
                for b in 0..k {
                    let ib = p_idx[b];
                    sub_g[(a, b)] = gram[(ia, ib)];
                }
                sub_g[(a, a)] += ridge_guard;
            }

            let sol = sub_g.partial_piv_lu().solve(sub_rhs.as_ref());
            let mut s = vec![0.0_f64; m];
            let mut all_pos = true;
            for (pos, &idx) in p_idx.iter().enumerate() {
                let val = sol[(pos, 0)];
                if !val.is_finite() {
                    return Err(CoreError::Numerical(
                        "NNLS passive-set solve produced non-finite value".into(),
                    ));
                }
                s[idx] = val;
                if val <= 0.0 {
                    all_pos = false;
                }
            }

            if all_pos {
                w = s;
                break;
            }

            // Compute largest feasible step alpha in [0, 1] keeping w + alpha * (s - w) >= 0.
            let mut alpha = f64::INFINITY;
            for &idx in &p_idx {
                if s[idx] <= 0.0 {
                    let denom = w[idx] - s[idx];
                    if denom > 0.0 {
                        alpha = alpha.min(w[idx] / denom);
                    }
                }
            }
            if !alpha.is_finite() {
                alpha = 0.0;
            }

            for j in 0..m {
                w[j] += alpha * (s[j] - w[j]);
                if passive[j] && w[j] <= 1e-13 {
                    w[j] = 0.0;
                    passive[j] = false;
                }
            }
        }
    }

    Ok(w)
}

// ---------------------------------------------------------------------------
// Tier 1 Parallel SuperLearner (NuisanceLearner + Send + Sync)
// ---------------------------------------------------------------------------

/// Multi-threaded out-of-fold SuperLearner over thread-safe Tier 1 Rust learners.
pub struct SuperLearner {
    learners: Vec<Box<dyn NuisanceLearner + Send + Sync>>,
    config: SuperLearnerConfig,
}

impl SuperLearner {
    pub fn new(
        learners: Vec<Box<dyn NuisanceLearner + Send + Sync>>,
        config: SuperLearnerConfig,
    ) -> Result<Self, CoreError> {
        validate_ensemble_config(learners.len(), &config)?;
        Ok(Self { learners, config })
    }

    /// Fits the SuperLearner and writes test predictions into `out_pred`, also returning
    /// the pruned final ensemble weight vector for diagnostics.
    pub fn fit_predict_with_weights(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<Vec<f64>, CoreError> {
        validate_fit_predict_dims(x_train, y_train, x_test, out_pred)?;
        let m = self.learners.len();
        if m == 1 {
            self.learners[0].fit_predict(x_train, y_train, x_test, out_pred)?;
            return Ok(vec![1.0]);
        }

        let n_tr = x_train.nrows();
        let v_folds = self.config.cv_folds.min(n_tr);
        let fold_splits = build_inner_cv_splits(n_tr, v_folds, self.config.seed);

        // Flatten all V x M inner tasks into a single Rayon iterator for optimal load balancing.
        let tasks: Vec<(usize, usize)> = (0..v_folds)
            .flat_map(|v| (0..m).map(move |j| (v, j)))
            .collect();

        let task_outputs: Result<Vec<(usize, usize, Vec<f64>)>, CoreError> = tasks
            .into_par_iter()
            .map(|(v, j)| {
                let (tr_idx, va_idx) = &fold_splits[v];
                let x_sub_tr = subset_rows(x_train, tr_idx);
                let y_sub_tr: Vec<f64> = tr_idx.iter().map(|&i| y_train[i]).collect();
                let x_sub_va = subset_rows(x_train, va_idx);
                let mut preds = vec![0.0_f64; va_idx.len()];
                self.learners[j].fit_predict(
                    x_sub_tr.as_ref(),
                    &y_sub_tr,
                    x_sub_va.as_ref(),
                    &mut preds,
                )?;
                Ok((v, j, preds))
            })
            .collect();

        let mut meta_z = Mat::<f64>::zeros(n_tr, m);
        for (v, j, preds) in task_outputs? {
            let va_idx = &fold_splits[v].1;
            for (pos, &row) in va_idx.iter().enumerate() {
                meta_z[(row, j)] = preds[pos];
            }
        }

        let weights = prune_weights(
            solve_weights_with_opts(
                meta_z.as_ref(),
                y_train,
                self.config.simplex,
                self.config.fista_max_iter,
                self.config.fista_tol,
            )?,
            self.config.weight_tol,
            self.config.simplex,
        );

        // Refit only active learners with positive weight in parallel on full (x_train, y_train).
        let active: Vec<(usize, f64)> = weights
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, w)| w > 0.0)
            .collect();

        let n_te = x_test.nrows();
        let active_preds: Result<Vec<(f64, Vec<f64>)>, CoreError> = active
            .into_par_iter()
            .map(|(j, w)| {
                let mut p = vec![0.0_f64; n_te];
                self.learners[j].fit_predict(x_train, y_train, x_test, &mut p)?;
                Ok((w, p))
            })
            .collect();

        out_pred.fill(0.0);
        for (w, preds) in active_preds? {
            for i in 0..n_te {
                out_pred[i] += w * preds[i];
            }
        }

        Ok(weights)
    }
}

impl NuisanceLearner for SuperLearner {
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
        self.fit_predict_with_weights(x_train, y_train, x_test, out_pred)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tier 2 Sequential SuperLearner (Main-Thread Safe for Python / R Callbacks)
// ---------------------------------------------------------------------------

/// Main-thread out-of-fold SuperLearner for Tier 2 host callbacks (`PyEstimatorBridge`, `RLearnerBridge`).
pub struct SequentialSuperLearner {
    learners: Vec<Box<dyn NuisanceLearner>>,
    config: SuperLearnerConfig,
}

impl SequentialSuperLearner {
    pub fn new(
        learners: Vec<Box<dyn NuisanceLearner>>,
        config: SuperLearnerConfig,
    ) -> Result<Self, CoreError> {
        validate_ensemble_config(learners.len(), &config)?;
        Ok(Self { learners, config })
    }

    pub fn fit_predict_with_weights(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<Vec<f64>, CoreError> {
        validate_fit_predict_dims(x_train, y_train, x_test, out_pred)?;
        let m = self.learners.len();
        if m == 1 {
            self.learners[0].fit_predict(x_train, y_train, x_test, out_pred)?;
            return Ok(vec![1.0]);
        }

        let n_tr = x_train.nrows();
        let v_folds = self.config.cv_folds.min(n_tr);
        let fold_splits = build_inner_cv_splits(n_tr, v_folds, self.config.seed);

        let mut meta_z = Mat::<f64>::zeros(n_tr, m);
        for (tr_idx, va_idx) in &fold_splits {
            let x_sub_tr = subset_rows(x_train, tr_idx);
            let y_sub_tr: Vec<f64> = tr_idx.iter().map(|&i| y_train[i]).collect();
            let x_sub_va = subset_rows(x_train, va_idx);
            let mut preds = vec![0.0_f64; va_idx.len()];

            for j in 0..m {
                self.learners[j].fit_predict(
                    x_sub_tr.as_ref(),
                    &y_sub_tr,
                    x_sub_va.as_ref(),
                    &mut preds,
                )?;
                for (pos, &row) in va_idx.iter().enumerate() {
                    meta_z[(row, j)] = preds[pos];
                }
            }
        }

        let weights = prune_weights(
            solve_weights_with_opts(
                meta_z.as_ref(),
                y_train,
                self.config.simplex,
                self.config.fista_max_iter,
                self.config.fista_tol,
            )?,
            self.config.weight_tol,
            self.config.simplex,
        );

        let n_te = x_test.nrows();
        let mut pred_buf = vec![0.0_f64; n_te];
        out_pred.fill(0.0);

        for (j, &w) in weights.iter().enumerate() {
            if w > 0.0 {
                self.learners[j].fit_predict(x_train, y_train, x_test, &mut pred_buf)?;
                for i in 0..n_te {
                    out_pred[i] += w * pred_buf[i];
                }
            }
        }

        Ok(weights)
    }
}

impl NuisanceLearner for SequentialSuperLearner {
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
        self.fit_predict_with_weights(x_train, y_train, x_test, out_pred)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn validate_ensemble_config(n_learners: usize, cfg: &SuperLearnerConfig) -> Result<(), CoreError> {
    if n_learners == 0 {
        return Err(CoreError::InvalidParameter {
            param: "learners",
            reason: "SuperLearner requires at least 1 candidate learner".into(),
        });
    }
    if cfg.cv_folds < 2 {
        return Err(CoreError::InvalidParameter {
            param: "cv_folds",
            reason: format!("must be at least 2, got {}", cfg.cv_folds),
        });
    }
    Ok(())
}

fn validate_fit_predict_dims(
    x_train: MatRef<'_, f64>,
    y_train: &[f64],
    x_test: MatRef<'_, f64>,
    out_pred: &[f64],
) -> Result<(), CoreError> {
    let n_tr = x_train.nrows();
    if n_tr < 2 {
        return Err(CoreError::InsufficientSamples {
            actual: n_tr,
            min_required: 2,
        });
    }
    if y_train.len() != n_tr {
        return Err(CoreError::DimensionMismatch {
            context: "y_train",
            expected: n_tr,
            actual: y_train.len(),
        });
    }
    if x_test.ncols() != x_train.ncols() {
        return Err(CoreError::DimensionMismatch {
            context: "x_test.ncols",
            expected: x_train.ncols(),
            actual: x_test.ncols(),
        });
    }
    if out_pred.len() != x_test.nrows() {
        return Err(CoreError::DimensionMismatch {
            context: "out_pred",
            expected: x_test.nrows(),
            actual: out_pred.len(),
        });
    }
    Ok(())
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

fn subset_rows(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    let (m, p) = (rows.len(), x.ncols());
    let mut out = Mat::<f64>::zeros(m, p);
    for (pos, &r) in rows.iter().enumerate() {
        for j in 0..p {
            out[(pos, j)] = x[(r, j)];
        }
    }
    out
}

fn prune_weights(mut w: Vec<f64>, weight_tol: f64, simplex: bool) -> Vec<f64> {
    let mut max_idx = 0usize;
    let mut max_val = f64::NEG_INFINITY;
    for (j, &v) in w.iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_idx = j;
        }
    }
    for v in &mut w {
        if *v < weight_tol {
            *v = 0.0;
        }
    }
    if simplex {
        let sum: f64 = w.iter().sum();
        if sum > 0.0 {
            for v in &mut w {
                *v /= sum;
            }
        } else {
            w[max_idx] = 1.0;
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learners::RidgeLearner;

    /// Deterministic dummy learner predicting a constant or a noisy permutation of y_train.
    struct ConstantZeroLearner;
    impl NuisanceLearner for ConstantZeroLearner {
        fn is_thread_safe(&self) -> bool {
            true
        }
        fn fit_predict(
            &self,
            _x_train: MatRef<'_, f64>,
            _y_train: &[f64],
            x_test: MatRef<'_, f64>,
            out_pred: &mut [f64],
        ) -> Result<(), CoreError> {
            out_pred.fill(0.0);
            let _ = x_test.nrows();
            Ok(())
        }
    }

    #[test]
    fn simplex_projection_is_exact_and_satisfies_kkt() {
        let v = [1.5, -0.4, 0.9, 0.2];
        let p = project_onto_simplex(&v);
        let sum: f64 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(p.iter().all(|&x| x >= 0.0));
        // v = [1.5, -0.4, 0.9, 0.2] -> top two active {1.5, 0.9}, theta = (2.4 - 1)/2 = 0.7 -> [0.8, 0.0, 0.2, 0.0]
        assert!((p[0] - 0.8).abs() < 1e-12);
        assert_eq!(p[1], 0.0);
        assert!((p[2] - 0.2).abs() < 1e-12);
        assert_eq!(p[3], 0.0);
    }

    #[test]
    fn fista_simplex_recovers_convex_weights_precisely() {
        let n = 400usize;
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let mut z = Mat::<f64>::zeros(n, 4);
        let mut y = Vec::with_capacity(n);
        let true_w = [0.65_f64, 0.35, 0.0, 0.0];

        for i in 0..n {
            for j in 0..4 {
                z[(i, j)] = rng.gen_range(-2.0..2.0);
            }
            y.push(true_w[0] * z[(i, 0)] + true_w[1] * z[(i, 1)]);
        }

        let w = solve_simplex_weights(z.as_ref(), &y, true).unwrap();
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        for j in 0..4 {
            assert!(
                (w[j] - true_w[j]).abs() < 1e-6,
                "weight[{j}] = {}, expected {}",
                w[j],
                true_w[j]
            );
        }
    }

    #[test]
    fn lawson_hanson_nnls_recovers_positive_weights_and_zeros_negative_signal() {
        let n = 300usize;
        let mut rng = ChaCha8Rng::seed_from_u64(707);
        let mut z = Mat::<f64>::zeros(n, 3);
        let mut y = Vec::with_capacity(n);

        // True unconstrained coefficients are [1.4, -0.8, 0.6]; NNLS must clamp col 1 to exact 0.
        for i in 0..n {
            let z0 = rng.gen_range(-2.0..2.0);
            let z1 = rng.gen_range(-2.0..2.0);
            let z2 = rng.gen_range(-2.0..2.0);
            z[(i, 0)] = z0;
            z[(i, 1)] = z1;
            z[(i, 2)] = z2;
            y.push(1.4 * z0 - 0.8 * z1 + 0.6 * z2);
        }

        let w = solve_simplex_weights(z.as_ref(), &y, false).unwrap();
        assert!(w[0] > 1.25 && w[0] < 1.55, "w[0] = {}", w[0]);
        assert_eq!(w[1], 0.0, "negative coordinate must be clamped to exact 0");
        assert!(w[2] > 0.45 && w[2] < 0.75, "w[2] = {}", w[2]);

        // Verify KKT optimality: g = (1/n) Z^T (y - Z w) has g_j <= 1e-8 and |g_j| <= 1e-8 for w_j > 0.
        for j in 0..3 {
            let mut gj = 0.0_f64;
            for i in 0..n {
                let pred = w[0] * z[(i, 0)] + w[1] * z[(i, 1)] + w[2] * z[(i, 2)];
                gj += z[(i, j)] * (y[i] - pred);
            }
            gj /= n as f64;
            assert!(gj <= 1e-7, "KKT dual violation at j={j}: g={gj}");
            if w[j] > 0.0 {
                assert!(
                    gj.abs() <= 1e-7,
                    "KKT complementarity violation at j={j}: g={gj}"
                );
            }
        }
    }

    #[test]
    fn parallel_and_sequential_super_learners_prune_dominated_model_identically() {
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let (n_tr, n_te, p) = (120usize, 40usize, 4usize);
        let mut x_tr = Mat::<f64>::zeros(n_tr, p);
        let mut x_te = Mat::<f64>::zeros(n_te, p);
        let mut y_tr = Vec::with_capacity(n_tr);
        let mut y_te = Vec::with_capacity(n_te);

        for i in 0..n_tr {
            for j in 0..p {
                x_tr[(i, j)] = rng.gen_range(-2.0..2.0);
            }
            y_tr.push(2.0 * x_tr[(i, 0)] - 1.5 * x_tr[(i, 1)] + rng.gen_range(-0.1..0.1));
        }
        for i in 0..n_te {
            for j in 0..p {
                x_te[(i, j)] = rng.gen_range(-2.0..2.0);
            }
            y_te.push(2.0 * x_te[(i, 0)] - 1.5 * x_te[(i, 1)]);
        }

        let cfg = SuperLearnerConfig {
            cv_folds: 5,
            simplex: true,
            seed: 42,
            ..Default::default()
        };

        let sl_par = SuperLearner::new(
            vec![
                Box::new(ConstantZeroLearner),
                Box::new(RidgeLearner::new(1e-4).unwrap()),
                Box::new(RidgeLearner::new(50.0).unwrap()),
            ],
            cfg.clone(),
        )
        .unwrap();

        let sl_seq = SequentialSuperLearner::new(
            vec![
                Box::new(ConstantZeroLearner),
                Box::new(RidgeLearner::new(1e-4).unwrap()),
                Box::new(RidgeLearner::new(50.0).unwrap()),
            ],
            cfg,
        )
        .unwrap();

        let mut pred_par = vec![0.0_f64; n_te];
        let mut pred_seq = vec![0.0_f64; n_te];

        let w_par = sl_par
            .fit_predict_with_weights(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut pred_par)
            .unwrap();
        let w_seq = sl_seq
            .fit_predict_with_weights(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut pred_seq)
            .unwrap();

        // Constant-zero learner receives zero weight; low-penalty Ridge dominates.
        assert_eq!(w_par[0], 0.0);
        assert!(w_par[1] > 0.95);
        assert_eq!(w_par, w_seq);
        for i in 0..n_te {
            assert!((pred_par[i] - pred_seq[i]).abs() < 1e-12);
            assert!((pred_par[i] - y_te[i]).abs() < 0.15);
        }
    }
}

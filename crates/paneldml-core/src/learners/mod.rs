// crates/paneldml-core/src/learners/mod.rs
pub mod elastic_net;
pub mod gbdt;
pub mod super_learner;

pub use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner, LambdaRule};
pub use crate::learners::gbdt::{GbdtConfig, GbdtLearner};

use faer::{linalg::solvers::SpSolver, Mat, MatRef};
use std::sync::Arc;
use thiserror::Error;

/// Unified error type returned by Tier 1 Rust learners and Tier 2 host-language callbacks.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("dimension mismatch in learner ({context}): expected {expected}, got {actual}")]
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("insufficient training samples ({actual}); need at least {min_required}")]
    InsufficientSamples { actual: usize, min_required: usize },
    #[error("invalid learner hyperparameter '{param}': {reason}")]
    InvalidParameter { param: &'static str, reason: String },
    #[error("numerical failure inside learner: {0}")]
    Numerical(String),
    #[error("host-language learner callback failed: {0}")]
    HostCallback(String),
}

/// Core nuisance learner contract implemented by both pure-Rust learners (`Sync`)
/// and host-language bridges (`PyEstimatorBridge`, `RLearnerBridge`).
pub trait NuisanceLearner {
    /// Returns `true` when `fit_predict` is safe to call concurrently from Rayon threads.
    fn is_thread_safe(&self) -> bool;

    /// Fits the learner on `(x_train, y_train)` and writes predictions for `x_test` into `out_pred`.
    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError>;
}

impl<T: NuisanceLearner + ?Sized> NuisanceLearner for &T {
    fn is_thread_safe(&self) -> bool {
        (**self).is_thread_safe()
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        (**self).fit_predict(x_train, y_train, x_test, out_pred)
    }
}

impl<T: NuisanceLearner + ?Sized> NuisanceLearner for Box<T> {
    fn is_thread_safe(&self) -> bool {
        (**self).is_thread_safe()
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        (**self).fit_predict(x_train, y_train, x_test, out_pred)
    }
}

impl<T: NuisanceLearner + ?Sized> NuisanceLearner for Arc<T> {
    fn is_thread_safe(&self) -> bool {
        (**self).is_thread_safe()
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        (**self).fit_predict(x_train, y_train, x_test, out_pred)
    }
}

/// Fast, thread-safe L2-regularized linear nuisance learner with fold-isolated standardization.
#[derive(Debug, Clone)]
pub struct RidgeLearner {
    pub lambda: f64,
    pub standardize: bool,
}

impl Default for RidgeLearner {
    fn default() -> Self {
        Self {
            lambda: 1e-2,
            standardize: true,
        }
    }
}

impl RidgeLearner {
    pub fn new(lambda: f64) -> Result<Self, CoreError> {
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(CoreError::InvalidParameter {
                param: "lambda",
                reason: format!("must be finite and non-negative, got {lambda}"),
            });
        }
        Ok(Self {
            lambda,
            standardize: true,
        })
    }
}

impl NuisanceLearner for RidgeLearner {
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
        let (n_tr, p) = (x_train.nrows(), x_train.ncols());
        let n_te = x_test.nrows();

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
        if x_test.ncols() != p {
            return Err(CoreError::DimensionMismatch {
                context: "x_test.ncols",
                expected: p,
                actual: x_test.ncols(),
            });
        }
        if out_pred.len() != n_te {
            return Err(CoreError::DimensionMismatch {
                context: "out_pred",
                expected: n_te,
                actual: out_pred.len(),
            });
        }

        let inv_n = 1.0 / (n_tr as f64);
        let y_mean = y_train.iter().sum::<f64>() * inv_n;

        // Zero-covariate fast path: predict training sample mean.
        if p == 0 {
            out_pred.fill(y_mean);
            return Ok(());
        }

        // Compute fold-local column means and scales strictly on x_train.
        let mut x_mean = vec![0.0_f64; p];
        let mut x_inv_sd = vec![1.0_f64; p];
        for j in 0..p {
            let mut s = 0.0_f64;
            for i in 0..n_tr {
                s += x_train[(i, j)];
            }
            let mu = s * inv_n;
            x_mean[j] = mu;

            if self.standardize {
                let mut ss = 0.0_f64;
                for i in 0..n_tr {
                    let diff = x_train[(i, j)] - mu;
                    ss += diff * diff;
                }
                let sd = (ss * inv_n).sqrt();
                x_inv_sd[j] = if sd > 1e-12 { 1.0 / sd } else { 0.0 };
            }
        }

        // Solve (Z^T Z + n * lambda * I) beta = Z^T (y - y_mean).
        let mut gram = Mat::<f64>::zeros(p, p);
        let mut rhs = Mat::<f64>::zeros(p, 1);
        let mut z_row = vec![0.0_f64; p];

        for i in 0..n_tr {
            let yc = y_train[i] - y_mean;
            for j in 0..p {
                z_row[j] = (x_train[(i, j)] - x_mean[j]) * x_inv_sd[j];
            }
            for r in 0..p {
                let zr = z_row[r];
                rhs[(r, 0)] += zr * yc;
                for c in r..p {
                    gram[(r, c)] += zr * z_row[c];
                }
            }
        }
        let pen = (n_tr as f64) * self.lambda.max(1e-10);
        for r in 0..p {
            gram[(r, r)] += pen;
            for c in (r + 1)..p {
                gram[(c, r)] = gram[(r, c)];
            }
        }

        let beta = gram.partial_piv_lu().solve(rhs.as_ref());

        for i in 0..n_te {
            let mut pred = y_mean;
            for j in 0..p {
                pred += ((x_test[(i, j)] - x_mean[j]) * x_inv_sd[j]) * beta[(j, 0)];
            }
            out_pred[i] = pred;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ridge_learner_recovers_linear_signal_exactly() {
        let n = 40usize;
        let mut x = Mat::<f64>::zeros(n, 2);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let a = (i as f64) * 0.25 - 5.0;
            let b = ((i % 7) as f64) - 3.0;
            x[(i, 0)] = a;
            x[(i, 1)] = b;
            y.push(2.0 + 3.0 * a - 1.5 * b);
        }

        let learner = RidgeLearner::new(1e-8).unwrap();
        let mut preds = vec![0.0_f64; n];
        learner
            .fit_predict(x.as_ref(), &y, x.as_ref(), &mut preds)
            .unwrap();
        for i in 0..n {
            assert!((preds[i] - y[i]).abs() < 1e-6);
        }
    }
}

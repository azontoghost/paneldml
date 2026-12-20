// crates/paneldml-core/src/learners/gbdt.rs
use crate::learners::{CoreError, NuisanceLearner};
use faer::MatRef;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[derive(Debug, Clone)]
pub struct GbdtConfig {
    pub n_estimators: usize,
    pub max_depth: usize,
    pub learning_rate: f64,
    pub min_samples_leaf: usize,
    pub l2_reg: f64,
    pub n_bins: usize,
    pub subsample: f64,
    pub seed: u64,
}

impl Default for GbdtConfig {
    fn default() -> Self {
        Self {
            n_estimators: 80,
            max_depth: 3,
            learning_rate: 0.08,
            min_samples_leaf: 8,
            l2_reg: 1.0,
            n_bins: 64,
            subsample: 0.85,
            seed: 42,
        }
    }
}

/// Pure-Rust, thread-safe Histogram Gradient Boosted Decision Trees nuisance learner.
#[derive(Debug, Clone, Default)]
pub struct GbdtLearner {
    pub cfg: GbdtConfig,
}

impl GbdtLearner {
    pub fn new(cfg: GbdtConfig) -> Result<Self, CoreError> {
        if cfg.n_estimators == 0 {
            return Err(CoreError::InvalidParameter {
                param: "n_estimators",
                reason: "must be >= 1".into(),
            });
        }
        if cfg.max_depth == 0 || cfg.max_depth > 12 {
            return Err(CoreError::InvalidParameter {
                param: "max_depth",
                reason: format!("must be in 1..=12, got {}", cfg.max_depth),
            });
        }
        if !cfg.learning_rate.is_finite() || cfg.learning_rate <= 0.0 {
            return Err(CoreError::InvalidParameter {
                param: "learning_rate",
                reason: format!("must be finite and > 0, got {}", cfg.learning_rate),
            });
        }
        if cfg.min_samples_leaf == 0 {
            return Err(CoreError::InvalidParameter {
                param: "min_samples_leaf",
                reason: "must be >= 1".into(),
            });
        }
        if !cfg.l2_reg.is_finite() || cfg.l2_reg < 0.0 {
            return Err(CoreError::InvalidParameter {
                param: "l2_reg",
                reason: format!("must be finite and >= 0, got {}", cfg.l2_reg),
            });
        }
        if cfg.n_bins < 2 || cfg.n_bins > 255 {
            return Err(CoreError::InvalidParameter {
                param: "n_bins",
                reason: format!("must be in 2..=255, got {}", cfg.n_bins),
            });
        }
        if !cfg.subsample.is_finite() || cfg.subsample <= 0.0 || cfg.subsample > 1.0 {
            return Err(CoreError::InvalidParameter {
                param: "subsample",
                reason: format!("must lie in (0, 1], got {}", cfg.subsample),
            });
        }
        Ok(Self { cfg })
    }
}

enum TreeNode {
    Leaf(f64),
    Split {
        feature: usize,
        bin_thresh: u8,
        val_thresh: f64,
        left: Box<TreeNode>,
        right: Box<TreeNode>,
    },
}

impl TreeNode {
    fn predict_bin(&self, bins_col_major: &[u8], row: usize, n_rows: usize) -> f64 {
        let mut node = self;
        loop {
            match node {
                TreeNode::Leaf(v) => return *v,
                TreeNode::Split {
                    feature,
                    bin_thresh,
                    left,
                    right,
                    ..
                } => {
                    let b = bins_col_major[*feature * n_rows + row];
                    node = if b <= *bin_thresh { left } else { right };
                }
            }
        }
    }

    fn predict_row(&self, x: MatRef<'_, f64>, row: usize) -> f64 {
        let mut node = self;
        loop {
            match node {
                TreeNode::Leaf(v) => return *v,
                TreeNode::Split {
                    feature,
                    val_thresh,
                    left,
                    right,
                    ..
                } => {
                    node = if x[(row, *feature)] <= *val_thresh {
                        left
                    } else {
                        right
                    };
                }
            }
        }
    }
}

impl NuisanceLearner for GbdtLearner {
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

        let base_pred = y_train.iter().sum::<f64>() / (n_tr as f64);
        if p == 0 {
            out_pred.fill(base_pred);
            return Ok(());
        }

        // Compute quantile bin edges strictly on x_train and quantize training columns to u8.
        let mut edges_per_feat: Vec<Vec<f64>> = Vec::with_capacity(p);
        let mut bins_tr = vec![0u8; p * n_tr];
        let mut col_buf = Vec::with_capacity(n_tr);

        for j in 0..p {
            col_buf.clear();
            for i in 0..n_tr {
                col_buf.push(x_train[(i, j)]);
            }
            col_buf.sort_by(|a, b| a.total_cmp(b));

            let mut edges = Vec::new();
            let max_edges = self.cfg.n_bins - 1;
            if max_edges > 0 && n_tr > 1 {
                for b in 1..=max_edges {
                    let q_idx = ((b * n_tr) / self.cfg.n_bins).min(n_tr - 1);
                    let val = col_buf[q_idx];
                    if edges.last().map_or(true, |&prev: &f64| val > prev + 1e-15)
                        && val < col_buf[n_tr - 1]
                    {
                        edges.push(val);
                    }
                }
            }
            for i in 0..n_tr {
                let v = x_train[(i, j)];
                let bin = edges.partition_point(|&e| e < v) as u8;
                bins_tr[j * n_tr + i] = bin;
            }
            edges_per_feat.push(edges);
        }

        let mut train_preds = vec![base_pred; n_tr];
        let mut residuals = vec![0.0_f64; n_tr];
        let mut trees = Vec::with_capacity(self.cfg.n_estimators);

        let all_idx: Vec<usize> = (0..n_tr).collect();
        let sub_n = ((n_tr as f64) * self.cfg.subsample).round() as usize;
        let sub_n = sub_n.clamp(2.min(n_tr), n_tr);

        for t in 0..self.cfg.n_estimators {
            for i in 0..n_tr {
                residuals[i] = y_train[i] - train_preds[i];
            }

            let mut node_indices = if sub_n < n_tr {
                let mut rng = ChaCha8Rng::seed_from_u64(
                    self.cfg.seed ^ (t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                );
                let mut pool = all_idx.clone();
                for k in 0..sub_n {
                    let swap_idx = rng.gen_range(k..n_tr);
                    pool.swap(k, swap_idx);
                }
                pool.truncate(sub_n);
                pool
            } else {
                all_idx.clone()
            };

            let tree = build_tree_node(
                &bins_tr,
                &edges_per_feat,
                &residuals,
                &mut node_indices,
                n_tr,
                p,
                0,
                &self.cfg,
            );

            let lr = self.cfg.learning_rate;
            for i in 0..n_tr {
                train_preds[i] += lr * tree.predict_bin(&bins_tr, i, n_tr);
            }
            trees.push(tree);
        }

        let lr = self.cfg.learning_rate;
        for i in 0..n_te {
            let mut acc = base_pred;
            for tree in &trees {
                acc += lr * tree.predict_row(x_test, i);
            }
            out_pred[i] = acc;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn build_tree_node(
    bins_col_major: &[u8],
    edges_per_feat: &[Vec<f64>],
    residuals: &[f64],
    indices: &mut [usize],
    n_rows: usize,
    p: usize,
    depth: usize,
    cfg: &GbdtConfig,
) -> TreeNode {
    let cnt = indices.len();
    let sum_g: f64 = indices.iter().map(|&i| residuals[i]).sum();
    let leaf_val = sum_g / ((cnt as f64) + cfg.l2_reg.max(1e-12));

    if depth >= cfg.max_depth || cnt < 2 * cfg.min_samples_leaf {
        return TreeNode::Leaf(leaf_val);
    }

    let parent_score = (sum_g * sum_g) / ((cnt as f64) + cfg.l2_reg.max(1e-12));
    let mut best_gain = 1e-12_f64;
    let mut best_feat = 0usize;
    let mut best_bin = 0u8;
    let mut best_val = 0.0_f64;

    let mut hist_sum = vec![0.0_f64; cfg.n_bins];
    let mut hist_cnt = vec![0usize; cfg.n_bins];

    for j in 0..p {
        let edges = &edges_per_feat[j];
        if edges.is_empty() {
            continue;
        }
        let n_used_bins = edges.len() + 1;
        hist_sum[..n_used_bins].fill(0.0);
        hist_cnt[..n_used_bins].fill(0);

        let col_offset = j * n_rows;
        for &idx in indices.iter() {
            let b = bins_col_major[col_offset + idx] as usize;
            hist_sum[b] += residuals[idx];
            hist_cnt[b] += 1;
        }

        let mut left_sum = 0.0_f64;
        let mut left_cnt = 0usize;
        for b in 0..edges.len() {
            left_sum += hist_sum[b];
            left_cnt += hist_cnt[b];
            if left_cnt < cfg.min_samples_leaf {
                continue;
            }
            let right_cnt = cnt - left_cnt;
            if right_cnt < cfg.min_samples_leaf {
                break;
            }
            let right_sum = sum_g - left_sum;
            let score = (left_sum * left_sum) / ((left_cnt as f64) + cfg.l2_reg.max(1e-12))
                + (right_sum * right_sum) / ((right_cnt as f64) + cfg.l2_reg.max(1e-12));
            let gain = score - parent_score;
            if gain > best_gain {
                best_gain = gain;
                best_feat = j;
                best_bin = b as u8;
                best_val = edges[b];
            }
        }
    }

    if best_gain <= 1e-12 {
        return TreeNode::Leaf(leaf_val);
    }

    // In-place partition of `indices` around `(best_feat, best_bin)`.
    let col_offset = best_feat * n_rows;
    let mut split_pos = 0usize;
    for k in 0..cnt {
        let idx = indices[k];
        if bins_col_major[col_offset + idx] <= best_bin {
            indices.swap(split_pos, k);
            split_pos += 1;
        }
    }

    if split_pos == 0 || split_pos == cnt {
        return TreeNode::Leaf(leaf_val);
    }

    let (left_idx, right_idx) = indices.split_at_mut(split_pos);
    let left = Box::new(build_tree_node(
        bins_col_major,
        edges_per_feat,
        residuals,
        left_idx,
        n_rows,
        p,
        depth + 1,
        cfg,
    ));
    let right = Box::new(build_tree_node(
        bins_col_major,
        edges_per_feat,
        residuals,
        right_idx,
        n_rows,
        p,
        depth + 1,
        cfg,
    ));

    TreeNode::Split {
        feature: best_feat,
        bin_thresh: best_bin,
        val_thresh: best_val,
        left,
        right,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Mat;

    #[test]
    fn gbdt_recovers_nonlinear_interaction_surface_and_is_deterministic() {
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let n_tr = 400usize;
        let n_te = 150usize;
        let p = 3usize;

        let make_data = |n: usize, r: &mut ChaCha8Rng| -> (Mat<f64>, Vec<f64>) {
            let mut x = Mat::<f64>::zeros(n, p);
            let mut y = Vec::with_capacity(n);
            for i in 0..n {
                let x0 = r.gen_range(-2.5..2.5);
                let x1 = r.gen_range(-2.0..2.0);
                let x2 = r.gen_range(-2.0..2.0);
                x[(i, 0)] = x0;
                x[(i, 1)] = x1;
                x[(i, 2)] = x2;
                y.push((2.0 * x0).sin() + x1 * x2);
            }
            (x, y)
        };

        let (x_tr, y_tr) = make_data(n_tr, &mut rng);
        let (x_te, y_te) = make_data(n_te, &mut rng);

        let learner = GbdtLearner::new(GbdtConfig {
            n_estimators: 120,
            max_depth: 4,
            learning_rate: 0.08,
            min_samples_leaf: 6,
            ..Default::default()
        })
        .unwrap();

        let mut p1 = vec![0.0_f64; n_te];
        let mut p2 = vec![0.0_f64; n_te];
        learner
            .fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut p1)
            .unwrap();
        learner
            .fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut p2)
            .unwrap();

        for i in 0..n_te {
            assert_eq!(p1[i].to_bits(), p2[i].to_bits());
        }

        let y_mean = y_te.iter().sum::<f64>() / (n_te as f64);
        let tss: f64 = y_te.iter().map(|&v| (v - y_mean).powi(2)).sum();
        let rss: f64 = y_te.iter().zip(&p1).map(|(&y, &yh)| (y - yh).powi(2)).sum();
        let r2 = 1.0 - rss / tss;
        assert!(r2 > 0.78, "GBDT out-of-sample R2 = {r2}");
    }
}

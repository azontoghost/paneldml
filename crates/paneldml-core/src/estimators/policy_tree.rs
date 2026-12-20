// crates/paneldml-core/src/estimators/policy_tree.rs
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, VceError};
use faer::{Mat, MatRef};
use rayon::prelude::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PolicyError {
    #[error("gamma vector cannot be empty")]
    EmptyInput,
    #[error("{field} length ({actual}) does not match n ({expected})")]
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error("moderators matrix must have at least 1 feature column")]
    NoModerators,
    #[error("tree depth must be 1 or 2, got {0}")]
    UnsupportedDepth(usize),
    #[error("min_leaf_share must lie in (0, 0.5), got {0}")]
    InvalidMinLeafShare(f64),
    #[error("VCE failed during policy value inference: {0}")]
    Vce(#[from] VceError),
}

#[derive(Debug, Clone)]
pub struct PolicyValueResult {
    pub value: f64,
    pub se: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub treated_share: f64,
    pub always_treat_value: f64,
    pub gain_over_always_treat: f64,
    pub n_obs: usize,
    pub min_clusters: usize,
    pub qini_shares: Vec<f64>,
    pub qini_gains: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct PolicyTreeConfig {
    pub depth: usize,
    pub unit_cost: f64,
    pub min_leaf_share: f64,
    pub n_thresholds: usize,
    pub vce: CgmConfig,
}

impl Default for PolicyTreeConfig {
    fn default() -> Self {
        Self {
            depth: 2,
            unit_cost: 0.0,
            min_leaf_share: 0.10,
            n_thresholds: 12,
            vce: CgmConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PolicyTreeResult {
    pub depth: usize,
    pub policy_value: f64,
    pub policy_se: f64,
    pub always_treat_value: f64,
    pub gain_over_always_treat: f64,
    pub treated_share: f64,
    pub root_feature: String,
    pub root_threshold: f64,
    pub left_feature: Option<String>,
    pub left_threshold: Option<f64>,
    pub right_feature: Option<String>,
    pub right_threshold: Option<f64>,
    pub leaf_actions: Vec<u8>,
    pub leaf_counts: Vec<usize>,
    pub leaf_means: Vec<f64>,
    pub actions: Vec<u8>,
    pub rules: Vec<String>,
    pub n_obs: usize,
    pub min_clusters: usize,
}

/// Evaluates doubly robust welfare V(pi) = mean(pi_i * (gamma_i - unit_cost)) with multi-way
/// CGM clustered standard errors and a 10-decile Qini welfare gain curve.
pub fn evaluate_policy_value(
    gamma: &[f64],
    actions: &[u8],
    unit_cost: f64,
    clusters: &[&[u32]],
    vce_cfg: &CgmConfig,
) -> Result<PolicyValueResult, PolicyError> {
    let n = gamma.len();
    if n == 0 {
        return Err(PolicyError::EmptyInput);
    }
    if actions.len() != n {
        return Err(PolicyError::LengthMismatch {
            field: "actions",
            actual: actions.len(),
            expected: n,
        });
    }

    let mut rewards = Vec::with_capacity(n);
    let mut val_sum = 0.0_f64;
    let mut always_sum = 0.0_f64;
    let mut n_treat = 0usize;

    for i in 0..n {
        let net = gamma[i] - unit_cost;
        let a = if actions[i] > 0 { 1.0_f64 } else { 0.0_f64 };
        let r = a * net;
        rewards.push(r);
        val_sum += r;
        always_sum += net;
        if actions[i] > 0 {
            n_treat += 1;
        }
    }

    let nf = n as f64;
    let value = val_sum / nf;
    let always_treat_value = always_sum / nf;

    let mut score_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        score_mat[(i, 0)] = rewards[i] - value;
    }
    let mut jac_mat = Mat::<f64>::zeros(1, 1);
    jac_mat[(0, 0)] = -1.0;

    let default_cl: Vec<u32>;
    let eff_cl: Vec<&[u32]> = if clusters.is_empty() {
        default_cl = (0..n as u32).collect();
        vec![&default_cl]
    } else {
        clusters.to_vec()
    };

    let mut clean_vce_cfg = vce_cfg.clone();
    clean_vce_cfg.df_absorbed = clean_vce_cfg.df_absorbed.min(n.saturating_sub(1));
    let vce = compute_cgm_vce(
        score_mat.as_ref(),
        jac_mat.as_ref(),
        &eff_cl,
        &clean_vce_cfg,
    )?;
    let se = vce.se[0];

    // Qini curve: sort observations descending by gamma_i and trace cumulative net benefit relative to zero.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| gamma[b].total_cmp(&gamma[a]));
    let mut cum_net = Vec::with_capacity(n);
    let mut acc = 0.0_f64;
    for &idx in &order {
        acc += gamma[idx] - unit_cost;
        cum_net.push(acc / nf);
    }

    let mut qini_shares = Vec::with_capacity(11);
    let mut qini_gains = Vec::with_capacity(11);
    qini_shares.push(0.0);
    qini_gains.push(0.0);
    for dec in 1..=10 {
        let share = (dec as f64) / 10.0;
        let k = (dec * n).div_ceil(10).saturating_sub(1).min(n - 1);
        qini_shares.push(share);
        qini_gains.push(cum_net[k] - share * always_treat_value);
    }

    Ok(PolicyValueResult {
        value,
        se,
        ci_lower: value - 1.959963984540054 * se,
        ci_upper: value + 1.959963984540054 * se,
        treated_share: (n_treat as f64) / nf,
        always_treat_value,
        gain_over_always_treat: value - always_treat_value,
        n_obs: n,
        min_clusters: vce.min_clusters,
        qini_shares,
        qini_gains,
    })
}

#[derive(Clone)]
struct BestChild {
    j: Option<usize>,
    thresh: f64,
    sum_welfare: f64,
    actions: Vec<u8>, // 2 leaf actions
    counts: [usize; 2],
    means: [f64; 2],
}

/// Fits an exact auditable shallow depth-1 or depth-2 binary policy tree over `moderators`
/// maximizing doubly robust welfare sum(pi(W_i) * (gamma_i - unit_cost)) subject to minimum leaf share.
pub fn fit_policy_tree(
    gamma: &[f64],
    moderators: MatRef<'_, f64>,
    moderator_names: &[String],
    clusters: &[&[u32]],
    cfg: &PolicyTreeConfig,
) -> Result<PolicyTreeResult, PolicyError> {
    let n = gamma.len();
    if n == 0 {
        return Err(PolicyError::EmptyInput);
    }
    if moderators.nrows() != n {
        return Err(PolicyError::LengthMismatch {
            field: "moderators",
            actual: moderators.nrows(),
            expected: n,
        });
    }
    let p = moderators.ncols();
    if p == 0 {
        return Err(PolicyError::NoModerators);
    }
    if cfg.depth != 1 && cfg.depth != 2 {
        return Err(PolicyError::UnsupportedDepth(cfg.depth));
    }
    if !(0.0 < cfg.min_leaf_share && cfg.min_leaf_share < 0.5) {
        return Err(PolicyError::InvalidMinLeafShare(cfg.min_leaf_share));
    }

    let names: Vec<String> = if moderator_names.len() == p {
        moderator_names.to_vec()
    } else {
        (0..p).map(|j| format!("w{j}")).collect()
    };

    let min_leaf_n = ((n as f64) * cfg.min_leaf_share).ceil().max(1.0) as usize;
    let net: Vec<f64> = gamma.iter().map(|&g| g - cfg.unit_cost).collect();

    // Precompute interior candidate thresholds per feature via sorted quantiles.
    let n_q = cfg.n_thresholds.max(2);
    let mut cand_thresholds: Vec<Vec<f64>> = Vec::with_capacity(p);
    for j in 0..p {
        let mut col: Vec<f64> = (0..n).map(|i| moderators[(i, j)]).collect();
        col.sort_by(|a, b| a.total_cmp(b));
        let mut ths = Vec::with_capacity(n_q);
        for q in 1..=n_q {
            let pos = ((q * (n - 1)) / (n_q + 1)).min(n - 1);
            let v = col[pos];
            if ths
                .last()
                .map_or(true, |&prev: &f64| (v - prev).abs() > 1e-12)
            {
                ths.push(v);
            }
        }
        if ths.is_empty() {
            ths.push(col[n / 2]);
        }
        cand_thresholds.push(ths);
    }

    // Build flat list of candidate root splits.
    let mut root_cands: Vec<(usize, f64)> = Vec::new();
    for (j, ths) in cand_thresholds.iter().enumerate() {
        for &t in ths {
            root_cands.push((j, t));
        }
    }

    if cfg.depth == 1 {
        let best = root_cands
            .par_iter()
            .filter_map(|&(j0, t0)| {
                let mut cnt_l = 0usize;
                let mut sum_l = 0.0_f64;
                let mut cnt_r = 0usize;
                let mut sum_r = 0.0_f64;
                for i in 0..n {
                    if moderators[(i, j0)] <= t0 {
                        cnt_l += 1;
                        sum_l += net[i];
                    } else {
                        cnt_r += 1;
                        sum_r += net[i];
                    }
                }
                if cnt_l < min_leaf_n || cnt_r < min_leaf_n {
                    return None;
                }
                let act_l = u8::from(sum_l > 0.0);
                let act_r = u8::from(sum_r > 0.0);
                let total_w = sum_l.max(0.0) + sum_r.max(0.0);
                Some((j0, t0, total_w, act_l, act_r, cnt_l, cnt_r, sum_l, sum_r))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2));

        let (j0, t0, _, act_l, act_r, cnt_l, cnt_r, sum_l, sum_r) = best.unwrap_or_else(|| {
            let sum_all: f64 = net.iter().sum();
            let a = u8::from(sum_all > 0.0);
            (
                0,
                cand_thresholds[0][0],
                sum_all.max(0.0),
                a,
                a,
                n,
                0,
                sum_all,
                0.0,
            )
        });

        let actions: Vec<u8> = (0..n)
            .map(|i| {
                if moderators[(i, j0)] <= t0 {
                    act_l
                } else {
                    act_r
                }
            })
            .collect();
        let pv = evaluate_policy_value(gamma, &actions, cfg.unit_cost, clusters, &cfg.vce)?;
        let m_l = if cnt_l > 0 {
            sum_l / (cnt_l as f64)
        } else {
            0.0
        };
        let m_r = if cnt_r > 0 {
            sum_r / (cnt_r as f64)
        } else {
            0.0
        };
        let rules = vec![
            format!(
                "IF {} <= {:.4} -> TREAT={} (n={}, mean_net={:.4})",
                names[j0], t0, act_l, cnt_l, m_l
            ),
            format!(
                "IF {} >  {:.4} -> TREAT={} (n={}, mean_net={:.4})",
                names[j0], t0, act_r, cnt_r, m_r
            ),
        ];

        return Ok(PolicyTreeResult {
            depth: 1,
            policy_value: pv.value,
            policy_se: pv.se,
            always_treat_value: pv.always_treat_value,
            gain_over_always_treat: pv.gain_over_always_treat,
            treated_share: pv.treated_share,
            root_feature: names[j0].clone(),
            root_threshold: t0,
            left_feature: None,
            left_threshold: None,
            right_feature: None,
            right_threshold: None,
            leaf_actions: vec![act_l, act_r],
            leaf_counts: vec![cnt_l, cnt_r],
            leaf_means: vec![m_l, m_r],
            actions,
            rules,
            n_obs: n,
            min_clusters: pv.min_clusters,
        });
    }

    // Exact depth-2 parallel search over root splits.
    let best_d2 = root_cands
        .par_iter()
        .filter_map(|&(j0, t0)| {
            let mut left_idx = Vec::new();
            let mut right_idx = Vec::new();
            for i in 0..n {
                if moderators[(i, j0)] <= t0 {
                    left_idx.push(i);
                } else {
                    right_idx.push(i);
                }
            }
            if left_idx.len() < min_leaf_n || right_idx.len() < min_leaf_n {
                return None;
            }
            let lc = best_child_split(&left_idx, moderators, &net, &cand_thresholds, min_leaf_n);
            let rc = best_child_split(&right_idx, moderators, &net, &cand_thresholds, min_leaf_n);
            Some((j0, t0, lc.sum_welfare + rc.sum_welfare, lc, rc))
        })
        .max_by(|a, b| a.2.total_cmp(&b.2));

    if let Some((j0, t0, _, lc, rc)) = best_d2 {
        let mut actions = vec![0u8; n];
        for i in 0..n {
            if moderators[(i, j0)] <= t0 {
                actions[i] = match lc.j {
                    Some(jl) if moderators[(i, jl)] > lc.thresh => lc.actions[1],
                    _ => lc.actions[0],
                };
            } else {
                actions[i] = match rc.j {
                    Some(jr) if moderators[(i, jr)] > rc.thresh => rc.actions[1],
                    _ => rc.actions[0],
                };
            }
        }
        let pv = evaluate_policy_value(gamma, &actions, cfg.unit_cost, clusters, &cfg.vce)?;
        let mut rules = Vec::with_capacity(4);
        match lc.j {
            Some(jl) => {
                rules.push(format!(
                    "IF {} <= {:.4} AND {} <= {:.4} -> TREAT={} (n={}, mean_net={:.4})",
                    names[j0], t0, names[jl], lc.thresh, lc.actions[0], lc.counts[0], lc.means[0]
                ));
                rules.push(format!(
                    "IF {} <= {:.4} AND {} >  {:.4} -> TREAT={} (n={}, mean_net={:.4})",
                    names[j0], t0, names[jl], lc.thresh, lc.actions[1], lc.counts[1], lc.means[1]
                ));
            }
            None => {
                rules.push(format!(
                    "IF {} <= {:.4} -> TREAT={} (n={}, mean_net={:.4})",
                    names[j0], t0, lc.actions[0], lc.counts[0], lc.means[0]
                ));
            }
        }
        match rc.j {
            Some(jr) => {
                rules.push(format!(
                    "IF {} >  {:.4} AND {} <= {:.4} -> TREAT={} (n={}, mean_net={:.4})",
                    names[j0], t0, names[jr], rc.thresh, rc.actions[0], rc.counts[0], rc.means[0]
                ));
                rules.push(format!(
                    "IF {} >  {:.4} AND {} >  {:.4} -> TREAT={} (n={}, mean_net={:.4})",
                    names[j0], t0, names[jr], rc.thresh, rc.actions[1], rc.counts[1], rc.means[1]
                ));
            }
            None => {
                rules.push(format!(
                    "IF {} >  {:.4} -> TREAT={} (n={}, mean_net={:.4})",
                    names[j0], t0, rc.actions[0], rc.counts[0], rc.means[0]
                ));
            }
        }

        let leaf_actions = vec![lc.actions[0], lc.actions[1], rc.actions[0], rc.actions[1]];
        let leaf_counts = vec![lc.counts[0], lc.counts[1], rc.counts[0], rc.counts[1]];
        let leaf_means = vec![lc.means[0], lc.means[1], rc.means[0], rc.means[1]];

        Ok(PolicyTreeResult {
            depth: 2,
            policy_value: pv.value,
            policy_se: pv.se,
            always_treat_value: pv.always_treat_value,
            gain_over_always_treat: pv.gain_over_always_treat,
            treated_share: pv.treated_share,
            root_feature: names[j0].clone(),
            root_threshold: t0,
            left_feature: lc.j.map(|idx| names[idx].clone()),
            left_threshold: lc.j.map(|_| lc.thresh),
            right_feature: rc.j.map(|idx| names[idx].clone()),
            right_threshold: rc.j.map(|_| rc.thresh),
            leaf_actions,
            leaf_counts,
            leaf_means,
            actions,
            rules,
            n_obs: n,
            min_clusters: pv.min_clusters,
        })
    } else {
        // Fallback single constant action if sample size prevents splitting with min_leaf_n.
        let sum_all: f64 = net.iter().sum();
        let a = u8::from(sum_all > 0.0);
        let actions = vec![a; n];
        let pv = evaluate_policy_value(gamma, &actions, cfg.unit_cost, clusters, &cfg.vce)?;
        Ok(PolicyTreeResult {
            depth: 1,
            policy_value: pv.value,
            policy_se: pv.se,
            always_treat_value: pv.always_treat_value,
            gain_over_always_treat: pv.gain_over_always_treat,
            treated_share: pv.treated_share,
            root_feature: names[0].clone(),
            root_threshold: cand_thresholds[0][0],
            left_feature: None,
            left_threshold: None,
            right_feature: None,
            right_threshold: None,
            leaf_actions: vec![a],
            leaf_counts: vec![n],
            leaf_means: vec![sum_all / (n as f64)],
            actions,
            rules: vec![format!(
                "ALL -> TREAT={a} (n={n}, mean_net={:.4})",
                sum_all / (n as f64)
            )],
            n_obs: n,
            min_clusters: pv.min_clusters,
        })
    }
}

fn best_child_split(
    indices: &[usize],
    moderators: MatRef<'_, f64>,
    net: &[f64],
    cand_thresholds: &[Vec<f64>],
    min_leaf_n: usize,
) -> BestChild {
    let m = indices.len();
    let sum_all: f64 = indices.iter().map(|&i| net[i]).sum();
    let single_act = u8::from(sum_all > 0.0);
    let mut best = BestChild {
        j: None,
        thresh: 0.0,
        sum_welfare: sum_all.max(0.0),
        actions: vec![single_act, single_act],
        counts: [m, 0],
        means: [if m > 0 { sum_all / (m as f64) } else { 0.0 }, 0.0],
    };

    if m < 2 * min_leaf_n {
        return best;
    }

    for (j, ths) in cand_thresholds.iter().enumerate() {
        for &t in ths {
            let mut cnt_l = 0usize;
            let mut sum_l = 0.0_f64;
            let mut cnt_r = 0usize;
            let mut sum_r = 0.0_f64;
            for &i in indices {
                if moderators[(i, j)] <= t {
                    cnt_l += 1;
                    sum_l += net[i];
                } else {
                    cnt_r += 1;
                    sum_r += net[i];
                }
            }
            if cnt_l < min_leaf_n || cnt_r < min_leaf_n {
                continue;
            }
            let w = sum_l.max(0.0) + sum_r.max(0.0);
            if w > best.sum_welfare + 1e-12 {
                best = BestChild {
                    j: Some(j),
                    thresh: t,
                    sum_welfare: w,
                    actions: vec![u8::from(sum_l > 0.0), u8::from(sum_r > 0.0)],
                    counts: [cnt_l, cnt_r],
                    means: [sum_l / (cnt_l as f64), sum_r / (cnt_r as f64)],
                };
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn depth2_policy_tree_recovers_quadrant_rule_and_beats_always_treat() {
        let mut rng = ChaCha8Rng::seed_from_u64(202616);
        let n = 400usize;
        let mut mod_mat = Mat::<f64>::zeros(n, 2);
        let mut gamma = Vec::with_capacity(n);
        let mut cl = Vec::with_capacity(n);

        for i in 0..n {
            let w0 = rng.gen_range(-1.5..1.5);
            let w1 = rng.gen_range(-1.5..1.5);
            mod_mat[(i, 0)] = w0;
            mod_mat[(i, 1)] = w1;
            // Only the top-right quadrant (w0 > 0 && w1 > 0) has positive reward over cost.
            let tau = if w0 > 0.0 && w1 > 0.0 { 2.0 } else { -0.8 };
            gamma.push(tau + rng.gen_range(-0.3..0.3));
            cl.push((i / 4) as u32);
        }

        let cfg = PolicyTreeConfig {
            depth: 2,
            unit_cost: 0.25,
            min_leaf_share: 0.10,
            n_thresholds: 15,
            vce: CgmConfig::default(),
        };
        let names = vec!["w0".to_string(), "w1".to_string()];
        let tree = fit_policy_tree(&gamma, mod_mat.as_ref(), &names, &[&cl], &cfg).unwrap();

        assert_eq!(tree.depth, 2);
        assert!(
            tree.policy_value > 0.25,
            "policy_value = {}",
            tree.policy_value
        );
        assert!(tree.gain_over_always_treat > 0.35);
        assert!(tree.policy_se > 0.0);
        assert!(!tree.rules.is_empty());

        let pv =
            evaluate_policy_value(&gamma, &tree.actions, cfg.unit_cost, &[&cl], &cfg.vce).unwrap();
        assert!((pv.value - tree.policy_value).abs() < 1e-12);
        assert_eq!(pv.qini_shares.len(), 11);
    }
}

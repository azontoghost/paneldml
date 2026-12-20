// crates/paneldml-core/src/estimators/ppml.rs
use crate::data::{DataError, PanelView};
use crate::fe::hdfe::{HdfeConfig, HdfeError, HdfeSolver};
use crate::learners::{CoreError, NuisanceLearner};
use crate::resampling::{generate_folds, PanelFold, ResamplingError, ResamplingStrategy};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, CgmVceResult, VceError};
use faer::{Mat, MatRef};
use rayon::prelude::*;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PpmlError {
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
    #[error("PPML requires non-negative outcomes y >= 0; got {value} at row {row}")]
    NegativeOutcome { row: usize, value: f64 },
    #[error("n_reps must be at least 1")]
    InvalidReps,
    #[error("all outcomes are zero; Poisson fixed-effects likelihood is unidentified")]
    AllZeroOutcome,
    #[error(
        "degenerate weighted orthogonalized treatment variance (sum(mu * d_perp^2) = {ss:.3e})"
    )]
    DegenerateInformation { ss: f64 },
}

#[derive(Debug, Clone)]
pub struct PpmlConfig {
    pub resampling: ResamplingStrategy,
    pub hdfe: HdfeConfig,
    pub vce: CgmConfig,
    pub max_irls_iter: usize,
    pub ipf_max_iter: usize,
    pub tol: f64,
    pub n_reps: usize,
    pub seed: u64,
}

impl Default for PpmlConfig {
    fn default() -> Self {
        Self {
            resampling: ResamplingStrategy::UnitKFold { k_unit: 5 },
            hdfe: HdfeConfig::default(),
            vce: CgmConfig::default(),
            max_irls_iter: 40,
            ipf_max_iter: 80,
            tol: 1e-8,
            n_reps: 1,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PpmlResult {
    pub theta: f64,
    pub se: f64,
    pub n_obs: usize,
    pub n_zeros: usize,
    pub iterations: usize,
    pub converged: bool,
    pub min_clusters: usize,
    pub scores: Vec<f64>,
    pub jacobian: f64,
    pub mu_hat: Vec<f64>,
    pub d_tilde: Vec<f64>,
    pub vce_meta: CgmVceResult,
}

/// Estimates zero-preserving High-Dimensional Fixed Effects Poisson Pseudo-Maximum Likelihood DML (`PPML_DML`)
/// in parallel across folds/repetitions using multiplicative Iterative Proportional Fitting (IPF) and
/// conditional-mean-weighted (`mu_{it}`) HDFE treatment orthogonalization.
pub fn fit_ppml_parallel<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PpmlConfig,
) -> Result<PpmlResult, PpmlError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    panel.validate_strict()?;
    if cfg.n_reps == 0 {
        return Err(PpmlError::InvalidReps);
    }
    let (n, n_zeros, delta) = validate_ppml_outcomes(panel)?;

    let mut rep_outs = Vec::with_capacity(cfg.n_reps);
    for r in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((r as u64).wrapping_mul(10_007));
        let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
        let fold_preds: Vec<FoldPpmlPred> = folds
            .into_par_iter()
            .map(|fold| {
                let prep = prepare_ppml_fold(panel, fold, delta, &cfg.hdfe)?;
                fit_ppml_fold_par(prep, ml_y, ml_d)
            })
            .collect::<Result<Vec<_>, _>>()?;
        rep_outs.push(assemble_ppml_rep(panel, fold_preds, n, n_zeros, cfg)?);
    }
    aggregate_ppml_reps(rep_outs)
}

/// Sequential counterpart to `fit_ppml_parallel` for non-Sync host callbacks.
pub fn fit_ppml_sequential<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PpmlConfig,
) -> Result<PpmlResult, PpmlError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    panel.validate_strict()?;
    if cfg.n_reps == 0 {
        return Err(PpmlError::InvalidReps);
    }
    let (n, n_zeros, delta) = validate_ppml_outcomes(panel)?;

    let mut rep_outs = Vec::with_capacity(cfg.n_reps);
    for r in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((r as u64).wrapping_mul(10_007));
        let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
        let mut fold_preds = Vec::with_capacity(folds.len());
        for fold in folds {
            let prep = prepare_ppml_fold(panel, fold, delta, &cfg.hdfe)?;
            fold_preds.push(fit_ppml_fold_seq(prep, ml_y, ml_d)?);
        }
        rep_outs.push(assemble_ppml_rep(panel, fold_preds, n, n_zeros, cfg)?);
    }
    aggregate_ppml_reps(rep_outs)
}

struct FoldPpmlPred {
    test_idx: Vec<usize>,
    g_hat: Vec<f64>,
    d_tilde_raw: Vec<f64>,
}

struct RepPpmlOut {
    theta: f64,
    variance: f64,
    res: PpmlResult,
}

fn validate_ppml_outcomes(panel: &PanelView<'_>) -> Result<(usize, usize, f64), PpmlError> {
    let n = panel.n_obs();
    let mut n_zeros = 0usize;
    let mut sum_pos = 0.0_f64;
    let mut n_pos = 0usize;
    for (row, &yv) in panel.y.iter().enumerate() {
        if yv < 0.0 {
            return Err(PpmlError::NegativeOutcome { row, value: yv });
        }
        if yv == 0.0 {
            n_zeros += 1;
        } else {
            sum_pos += yv;
            n_pos += 1;
        }
    }
    if n_pos == 0 {
        return Err(PpmlError::AllZeroOutcome);
    }
    let delta = 0.05 * (sum_pos / (n_pos as f64)).max(1.0);
    Ok((n, n_zeros, delta))
}

fn assemble_ppml_rep(
    panel: &PanelView<'_>,
    fold_preds: Vec<FoldPpmlPred>,
    n: usize,
    n_zeros: usize,
    cfg: &PpmlConfig,
) -> Result<RepPpmlOut, PpmlError> {
    let mut g_hat = vec![0.0_f64; n];
    let mut d_raw_tilde = vec![0.0_f64; n];
    for fp in fold_preds {
        for (pos, &row) in fp.test_idx.iter().enumerate() {
            g_hat[row] = fp.g_hat[pos];
            d_raw_tilde[row] = fp.d_tilde_raw[pos];
        }
    }
    let res = solve_ppml_irls(panel, &g_hat, &d_raw_tilde, n_zeros, cfg)?;
    Ok(RepPpmlOut {
        theta: res.theta,
        variance: res.se * res.se,
        res,
    })
}

fn aggregate_ppml_reps(mut rep_outs: Vec<RepPpmlOut>) -> Result<PpmlResult, PpmlError> {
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
            let diff = r.theta - theta_med;
            r.variance + diff * diff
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
    for (idx, rep) in rep_outs.iter().enumerate() {
        let d = (rep.theta - theta_med).abs();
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

struct PreparedPpmlFold {
    test_idx: Vec<usize>,
    x_tr: Mat<f64>,
    x_te: Mat<f64>,
    logy_tr: Vec<f64>,
    d_tr: Vec<f64>,
    d_te_w: Vec<f64>,
}

fn prepare_ppml_fold(
    panel: &PanelView<'_>,
    fold: PanelFold,
    delta: f64,
    hdfe_cfg: &HdfeConfig,
) -> Result<PreparedPpmlFold, PpmlError> {
    let tr = &fold.train_idx;
    let te = &fold.test_idx;
    let n_tr = tr.len();
    let n_te = te.len();
    let p = panel.x.ncols();

    let mut x_tr = subset_mat(panel.x, tr);
    let mut x_te = subset_mat(panel.x, te);
    let mut d_tr: Vec<f64> = tr.iter().map(|&i| panel.d[i]).collect();
    let mut d_te_w: Vec<f64> = te.iter().map(|&i| panel.d[i]).collect();
    let mut logy_tr: Vec<f64> = tr.iter().map(|&i| (panel.y[i] + delta).ln()).collect();

    let eff_fe: Vec<&[u32]> = if panel.fe_groups.is_empty() {
        vec![panel.unit_id, panel.time_id]
    } else {
        panel.fe_groups.clone()
    };

    if p > 0 {
        let fe_tr = subset_groups(&eff_fe, tr);
        let fe_tr_refs: Vec<&[u32]> = fe_tr.iter().map(|v| v.as_slice()).collect();
        let solver_tr = HdfeSolver::new(&fe_tr_refs, n_tr, None)?;
        x_tr = solver_tr.demean_matrix(x_tr.as_ref(), hdfe_cfg)?;
        solver_tr.demean_col_in_place(&mut logy_tr, hdfe_cfg)?;
        solver_tr.demean_col_in_place(&mut d_tr, hdfe_cfg)?;

        let fe_te = subset_groups(&eff_fe, te);
        let fe_te_refs: Vec<&[u32]> = fe_te.iter().map(|v| v.as_slice()).collect();
        let solver_te = HdfeSolver::new(&fe_te_refs, n_te, None)?;
        x_te = solver_te.demean_matrix(x_te.as_ref(), hdfe_cfg)?;
        solver_te.demean_col_in_place(&mut d_te_w, hdfe_cfg)?;
    }

    Ok(PreparedPpmlFold {
        test_idx: fold.test_idx,
        x_tr,
        x_te,
        logy_tr,
        d_tr,
        d_te_w,
    })
}

fn fit_ppml_fold_par<LY, LD>(
    prep: PreparedPpmlFold,
    ml_y: &LY,
    ml_d: &LD,
) -> Result<FoldPpmlPred, PpmlError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    let n_te = prep.test_idx.len();
    let p = prep.x_tr.ncols();
    let mut g_hat = vec![0.0_f64; n_te];
    let mut d_hat = vec![0.0_f64; n_te];
    if p > 0 {
        let (ry, rd) = rayon::join(
            || {
                ml_y.fit_predict(
                    prep.x_tr.as_ref(),
                    &prep.logy_tr,
                    prep.x_te.as_ref(),
                    &mut g_hat,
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
    let d_tilde_raw = prep
        .d_te_w
        .iter()
        .zip(&d_hat)
        .map(|(&dt, &dh)| dt - dh)
        .collect();
    Ok(FoldPpmlPred {
        test_idx: prep.test_idx,
        g_hat,
        d_tilde_raw,
    })
}

fn fit_ppml_fold_seq<LY, LD>(
    prep: PreparedPpmlFold,
    ml_y: &LY,
    ml_d: &LD,
) -> Result<FoldPpmlPred, PpmlError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    let n_te = prep.test_idx.len();
    let p = prep.x_tr.ncols();
    let mut g_hat = vec![0.0_f64; n_te];
    let mut d_hat = vec![0.0_f64; n_te];
    if p > 0 {
        ml_y.fit_predict(
            prep.x_tr.as_ref(),
            &prep.logy_tr,
            prep.x_te.as_ref(),
            &mut g_hat,
        )?;
        ml_d.fit_predict(
            prep.x_tr.as_ref(),
            &prep.d_tr,
            prep.x_te.as_ref(),
            &mut d_hat,
        )?;
    }
    let d_tilde_raw = prep
        .d_te_w
        .iter()
        .zip(&d_hat)
        .map(|(&dt, &dh)| dt - dh)
        .collect();
    Ok(FoldPpmlPred {
        test_idx: prep.test_idx,
        g_hat,
        d_tilde_raw,
    })
}

fn solve_ppml_irls(
    panel: &PanelView<'_>,
    g_hat: &[f64],
    d_raw_tilde: &[f64],
    n_zeros: usize,
    cfg: &PpmlConfig,
) -> Result<PpmlResult, PpmlError> {
    let n = panel.n_obs();
    let eff_fe: Vec<&[u32]> = if panel.fe_groups.is_empty() {
        vec![panel.unit_id, panel.time_id]
    } else {
        panel.fe_groups.clone()
    };

    // Precompute compact FE group maps and fixed y group sums for fast IPF.
    let ipf_factors: Vec<IpfFactor> = eff_fe
        .iter()
        .map(|&g| build_ipf_factor(g, panel.y))
        .collect();

    let mut theta = 0.0_f64;
    let mut mu = vec![1.0_f64; n];
    let mut d_perp = d_raw_tilde.to_vec();
    let mut iters = 0usize;
    let mut converged = false;

    for iter in 1..=cfg.max_irls_iter.max(1) {
        iters = iter;
        for i in 0..n {
            let eta = (theta * panel.d[i] + g_hat[i]).clamp(-18.0, 18.0);
            mu[i] = eta.exp();
        }
        run_ipf(&mut mu, &ipf_factors, cfg.ipf_max_iter, 1e-10);

        d_perp.copy_from_slice(d_raw_tilde);
        let w_solver = HdfeSolver::new(&eff_fe, n, Some(&mu))?;
        w_solver.demean_col_in_place(&mut d_perp, &cfg.hdfe)?;

        let mut grad = 0.0_f64;
        let mut hess = 0.0_f64;
        for i in 0..n {
            let dp = d_perp[i];
            grad += dp * (panel.y[i] - mu[i]);
            hess += mu[i] * dp * dp;
        }
        if !hess.is_finite() || hess <= 1e-12 {
            return Err(PpmlError::DegenerateInformation { ss: hess });
        }
        let step = (grad / hess).clamp(-2.0, 2.0);
        theta += step;
        if step.abs() <= cfg.tol * (1.0 + theta.abs()) {
            converged = true;
            break;
        }
    }

    // Final mu and weighted d_perp at converged theta.
    for i in 0..n {
        let eta = (theta * panel.d[i] + g_hat[i]).clamp(-18.0, 18.0);
        mu[i] = eta.exp();
    }
    run_ipf(&mut mu, &ipf_factors, cfg.ipf_max_iter, 1e-11);
    d_perp.copy_from_slice(d_raw_tilde);
    let w_solver = HdfeSolver::new(&eff_fe, n, Some(&mu))?;
    w_solver.demean_col_in_place(&mut d_perp, &cfg.hdfe)?;

    let mut hess = 0.0_f64;
    let mut scores = Vec::with_capacity(n);
    let mut score_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        let dp = d_perp[i];
        let psi = dp * (panel.y[i] - mu[i]);
        hess += mu[i] * dp * dp;
        scores.push(psi);
        score_mat[(i, 0)] = psi;
    }
    if !hess.is_finite() || hess <= 1e-12 {
        return Err(PpmlError::DegenerateInformation { ss: hess });
    }
    let jacobian = -hess / (n as f64);
    let mut jac_mat = Mat::<f64>::zeros(1, 1);
    jac_mat[(0, 0)] = jacobian;

    let mut eff_vce_cfg = cfg.vce.clone();
    eff_vce_cfg.df_absorbed = eff_vce_cfg
        .df_absorbed
        .max(w_solver.absorbed_dof())
        .min(n.saturating_sub(1));
    let eff_clusters = panel.effective_clusters();
    let vce_meta = compute_cgm_vce(
        score_mat.as_ref(),
        jac_mat.as_ref(),
        &eff_clusters,
        &eff_vce_cfg,
    )?;
    let se = vce_meta.se[0];

    Ok(PpmlResult {
        theta,
        se,
        n_obs: n,
        n_zeros,
        iterations: iters,
        converged,
        min_clusters: vce_meta.min_clusters,
        scores,
        jacobian,
        mu_hat: mu,
        d_tilde: d_perp,
        vce_meta,
    })
}

struct IpfFactor {
    obs_g: Vec<usize>,
    y_sums: Vec<f64>,
}

fn build_ipf_factor(group_ids: &[u32], y: &[f64]) -> IpfFactor {
    let mut map = std::collections::HashMap::<u32, usize>::new();
    let mut obs_g = Vec::with_capacity(group_ids.len());
    let mut y_sums = Vec::new();
    for (i, &gid) in group_ids.iter().enumerate() {
        let idx = *map.entry(gid).or_insert_with(|| {
            let k = y_sums.len();
            y_sums.push(0.0);
            k
        });
        obs_g.push(idx);
        y_sums[idx] += y[i];
    }
    IpfFactor { obs_g, y_sums }
}

fn run_ipf(mu: &mut [f64], factors: &[IpfFactor], max_iter: usize, tol: f64) {
    let n = mu.len();
    for _ in 0..max_iter {
        let mut max_rel = 0.0_f64;
        for fac in factors {
            let mut m_sums = vec![0.0_f64; fac.y_sums.len()];
            for i in 0..n {
                m_sums[fac.obs_g[i]] += mu[i];
            }
            let mut mult = vec![0.0_f64; fac.y_sums.len()];
            for (g, (&ys, &ms)) in fac.y_sums.iter().zip(&m_sums).enumerate() {
                if ys <= 0.0 {
                    mult[g] = 0.0;
                } else if ms > 1e-30 {
                    let ratio = ys / ms;
                    let rel = (ratio - 1.0).abs();
                    if rel > max_rel {
                        max_rel = rel;
                    }
                    mult[g] = ratio;
                } else {
                    mult[g] = 1.0;
                }
            }
            for i in 0..n {
                mu[i] *= mult[fac.obs_g[i]];
            }
        }
        if max_rel <= tol {
            break;
        }
    }
}

fn subset_mat(m: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    let p = m.ncols();
    let mut out = Mat::<f64>::zeros(rows.len(), p);
    for (r, &idx) in rows.iter().enumerate() {
        for c in 0..p {
            out[(r, c)] = m[(idx, c)];
        }
    }
    out
}

fn subset_groups(groups: &[&[u32]], rows: &[usize]) -> Vec<Vec<u32>> {
    groups
        .iter()
        .map(|g| rows.iter().map(|&idx| g[idx]).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::OwnedPanel;
    use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn ppml_dml_preserves_zeros_recovers_slope_and_matches_sequential() {
        let mut rng = ChaCha8Rng::seed_from_u64(202614);
        let (n_u, n_t, p) = (90usize, 10usize, 3usize);
        let n = n_u * n_t;
        let theta_true = 0.75_f64;

        let alpha: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-0.9..0.9)).collect();
        let gamma: Vec<f64> = (0..n_t).map(|_| rng.gen_range(-0.6..0.6)).collect();

        let mut unit_id = Vec::with_capacity(n);
        let mut time_id = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, p);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for i in 0..n_u {
            for t in 0..n_t {
                let row = i * n_t + t;
                unit_id.push(i as u32);
                time_id.push(t as u32);
                for j in 0..p {
                    x[(row, j)] = rng.gen_range(-1.0..1.0);
                }
                let di = 0.55 * x[(row, 0)] - 0.35 * x[(row, 1)]
                    + 0.6 * alpha[i]
                    + 0.4 * gamma[t]
                    + rng.gen_range(-0.6..0.6);
                let eta =
                    theta_true * di + 0.5 * x[(row, 0)] - 0.3 * x[(row, 2)] + alpha[i] + gamma[t];
                let lam = eta.exp();
                // Sample integer Poisson count manually via Knuth's algorithm (naturally creates ~30%+ zeros)
                let l_bound = (-lam).exp();
                let mut k = 0u32;
                let mut prod = 1.0_f64;
                loop {
                    k += 1;
                    prod *= rng.gen_range(1e-12..1.0);
                    if prod <= l_bound {
                        break;
                    }
                }
                d.push(di);
                y.push((k - 1) as f64);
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
        let cfg = PpmlConfig::default();

        let rp = fit_ppml_parallel(&view, &learner, &learner, &cfg).unwrap();
        let rs = fit_ppml_sequential(&view, &learner, &learner, &cfg).unwrap();

        assert!(rp.converged);
        assert!(rp.n_zeros > 100);
        assert!(
            (rp.theta - theta_true).abs() < 0.10,
            "ppml theta = {}",
            rp.theta
        );
        assert!(rp.se > 0.0 && rp.se < 0.12);
        assert!((rp.theta - rs.theta).abs() < 1e-12);
        assert!((rp.se - rs.se).abs() < 1e-12);

        // Reject negative outcome cleanly.
        let mut neg_y = owned.y.clone();
        neg_y[0] = -0.1;
        let bad_panel = OwnedPanel { y: neg_y, ..owned };
        assert!(matches!(
            fit_ppml_sequential(&bad_panel.as_view(), &learner, &learner, &cfg),
            Err(PpmlError::NegativeOutcome { row: 0, .. })
        ));
    }
}

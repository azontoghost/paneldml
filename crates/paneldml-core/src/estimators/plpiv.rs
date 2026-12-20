// crates/paneldml-core/src/estimators/plpiv.rs
use crate::data::{DataError, PanelView};
use crate::estimators::plpr::FeStrategy;
use crate::fe::hdfe::{HdfeConfig, HdfeError, HdfeSolver};
use crate::learners::{CoreError, NuisanceLearner};
use crate::resampling::{generate_folds, PanelFold, ResamplingError, ResamplingStrategy};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, CgmVceResult, VceError};
use faer::{linalg::solvers::SpSolver, mat::from_column_major_slice, Mat, MatRef, Side};
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PlpivError {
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
    #[error(
        "instrument matrix z_mat must have at least 1 column and match panel rows ({expected})"
    )]
    InvalidInstrumentMatrix {
        expected: usize,
        rows: usize,
        cols: usize,
    },
    #[error("non-finite value encountered in instrument matrix at row {row}, col {col}")]
    NonFiniteInstrument { row: usize, col: usize },
    #[error("n_reps must be at least 1")]
    InvalidReps,
    #[error("FeStrategy::FirstDifference is not supported directly by PLPIV; pass differenced panel with Within or None")]
    UnsupportedFeStrategy,
    #[error("singular or collinear orthogonalized instrument matrix Z_tilde")]
    SingularInstruments,
    #[error("degenerate first-stage correlation (v_tilde' d_tilde = {denom:.3e})")]
    WeakOrDegenerateFirstStage { denom: f64 },
}

#[derive(Debug, Clone)]
pub struct PlpivConfig {
    pub fe_strategy: FeStrategy,
    pub resampling: ResamplingStrategy,
    pub hdfe: HdfeConfig,
    pub vce: CgmConfig,
    pub n_reps: usize,
    pub null_theta: f64,
    pub seed: u64,
}

impl Default for PlpivConfig {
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
            null_theta: 0.0,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AndersonRubinTest {
    pub chi2_stat: f64,
    pub df: usize,
    pub p_value: f64,
}

#[derive(Debug, Clone)]
pub struct PlpivRepResult {
    pub theta: f64,
    pub se: f64,
    pub variance: f64,
    pub first_stage_f: f64,
    pub anderson_rubin: AndersonRubinTest,
    pub y_tilde: Vec<f64>,
    pub d_tilde: Vec<f64>,
    pub z_tilde: Mat<f64>,
    pub scores: Vec<f64>,
    pub jacobian: f64,
    pub vce_meta: CgmVceResult,
}

#[derive(Debug, Clone)]
pub struct PlpivResult {
    pub theta: f64,
    pub se: f64,
    pub t_stat: f64,
    pub p_value: f64,
    pub first_stage_f: f64,
    pub anderson_rubin: AndersonRubinTest,
    pub n_instruments: usize,
    pub n_obs: usize,
    pub min_clusters: usize,
    pub y_tilde: Vec<f64>,
    pub d_tilde: Vec<f64>,
    pub z_tilde: Mat<f64>,
    pub scores: Vec<f64>,
    pub jacobian: f64,
    pub vce_meta: CgmVceResult,
    pub reps: Vec<PlpivRepResult>,
}

struct IvFoldOutput {
    test_idx: Vec<usize>,
    y_tilde_te: Vec<f64>,
    d_tilde_te: Vec<f64>,
    z_tilde_te: Mat<f64>,
}

/// Multi-instrument PLPIV (q >= 1) with parallel Rayon cross-fitting:
/// 1) Cross-fits E[Y|X], E[D|X], and E[Z_k|X] for k = 1..q inside fold-isolated FE transforms.
/// 2) Computes optimal first-stage projection pi_hat = (Z_tilde' Z_tilde)^-1 Z_tilde' D_tilde.
/// 3) Forms effective scalar instrument v = Z_tilde pi_hat yielding theta = (v' Y_tilde)/(v' D_tilde),
///    multi-way CGM inference, cluster Wald first-stage F, and cluster Anderson-Rubin chi2(q).
#[allow(clippy::too_many_arguments)]
pub fn fit_plpiv_parallel<LY, LD, LZ>(
    panel: &PanelView<'_>,
    z_mat: MatRef<'_, f64>,
    learner_y: &LY,
    learner_d: &LD,
    learner_z: &LZ,
    clusters: &[&[u32]],
    cfg: &PlpivConfig,
) -> Result<PlpivResult, PlpivError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
    LZ: NuisanceLearner + Sync,
{
    validate_plpiv_inputs(panel, z_mat, cfg)?;
    let eff_clusters = if clusters.is_empty() {
        panel.effective_clusters()
    } else {
        clusters.to_vec()
    };
    let mut reps = Vec::with_capacity(cfg.n_reps);
    for s in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
        let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
        let fold_outs: Vec<IvFoldOutput> = folds
            .into_par_iter()
            .map(|fold| {
                eval_iv_fold_parallel(panel, z_mat, fold, learner_y, learner_d, learner_z, cfg)
            })
            .collect::<Result<_, _>>()?;
        reps.push(assemble_plpiv_rep(
            panel.n_obs(),
            z_mat.ncols(),
            fold_outs,
            &eff_clusters,
            cfg,
        )?);
    }
    Ok(aggregate_plpiv_reps(reps, panel.n_obs(), z_mat.ncols()))
}

/// Sequential variant of `fit_plpiv_parallel` for main-thread host learner callbacks.
#[allow(clippy::too_many_arguments)]
pub fn fit_plpiv_sequential<LY, LD, LZ>(
    panel: &PanelView<'_>,
    z_mat: MatRef<'_, f64>,
    learner_y: &LY,
    learner_d: &LD,
    learner_z: &LZ,
    clusters: &[&[u32]],
    cfg: &PlpivConfig,
) -> Result<PlpivResult, PlpivError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
    LZ: NuisanceLearner,
{
    validate_plpiv_inputs(panel, z_mat, cfg)?;
    let eff_clusters = if clusters.is_empty() {
        panel.effective_clusters()
    } else {
        clusters.to_vec()
    };
    let mut reps = Vec::with_capacity(cfg.n_reps);
    for s in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
        let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
        let mut fold_outs = Vec::with_capacity(folds.len());
        for fold in folds {
            fold_outs.push(eval_iv_fold_sequential(
                panel, z_mat, fold, learner_y, learner_d, learner_z, cfg,
            )?);
        }
        reps.push(assemble_plpiv_rep(
            panel.n_obs(),
            z_mat.ncols(),
            fold_outs,
            &eff_clusters,
            cfg,
        )?);
    }
    Ok(aggregate_plpiv_reps(reps, panel.n_obs(), z_mat.ncols()))
}

/// Weak-IV-robust multi-way cluster Anderson-Rubin test:
/// Under H0: theta = theta_0, g_i = Z_tilde_i * (Y_tilde_i - theta_0 * D_tilde_i) has E[g_i] = 0.
/// AR = n * g_bar' * Omega_CGM(g)^-1 * g_bar ~ chi^2_q regardless of instrument strength.
pub fn compute_cluster_anderson_rubin(
    z_tilde: MatRef<'_, f64>,
    y_tilde: &[f64],
    d_tilde: &[f64],
    theta_0: f64,
    clusters: &[&[u32]],
) -> Result<AndersonRubinTest, PlpivError> {
    let (n, q) = (z_tilde.nrows(), z_tilde.ncols());
    let mut g_scores = Mat::<f64>::zeros(n, q);
    let mut g_bar = vec![0.0_f64; q];
    for i in 0..n {
        let u0 = y_tilde[i] - theta_0 * d_tilde[i];
        for k in 0..q {
            let val = z_tilde[(i, k)] * u0;
            g_scores[(i, k)] = val;
            g_bar[k] += val / (n as f64);
        }
    }
    for i in 0..n {
        for k in 0..q {
            g_scores[(i, k)] -= g_bar[k];
        }
    }
    let eye = Mat::<f64>::identity(q, q);
    let omega = compute_cgm_vce(
        g_scores.as_ref(),
        eye.as_ref(),
        clusters,
        &CgmConfig::default(),
    )?;
    let stat = quadratic_form_inv(&g_bar, omega.vcov.as_ref())?;
    Ok(AndersonRubinTest {
        chi2_stat: stat,
        df: q,
        p_value: chi2_sf(stat, q),
    })
}

fn validate_plpiv_inputs(
    panel: &PanelView<'_>,
    z_mat: MatRef<'_, f64>,
    cfg: &PlpivConfig,
) -> Result<(), PlpivError> {
    panel.validate_strict()?;
    let n = panel.n_obs();
    if z_mat.nrows() != n || z_mat.ncols() == 0 {
        return Err(PlpivError::InvalidInstrumentMatrix {
            expected: n,
            rows: z_mat.nrows(),
            cols: z_mat.ncols(),
        });
    }
    for j in 0..z_mat.ncols() {
        for i in 0..n {
            if !z_mat[(i, j)].is_finite() {
                return Err(PlpivError::NonFiniteInstrument { row: i, col: j });
            }
        }
    }
    if cfg.n_reps == 0 {
        return Err(PlpivError::InvalidReps);
    }
    if cfg.fe_strategy == FeStrategy::FirstDifference {
        return Err(PlpivError::UnsupportedFeStrategy);
    }
    Ok(())
}

fn eval_iv_fold_parallel<LY, LD, LZ>(
    panel: &PanelView<'_>,
    z_mat: MatRef<'_, f64>,
    fold: PanelFold,
    learner_y: &LY,
    learner_d: &LD,
    learner_z: &LZ,
    cfg: &PlpivConfig,
) -> Result<IvFoldOutput, PlpivError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
    LZ: NuisanceLearner + Sync,
{
    let (x_tr, y_tr, d_tr, z_tr) = prepare_iv_fold_subset(panel, z_mat, &fold.train_idx, cfg)?;
    let (x_te, y_te, d_te, z_te) = prepare_iv_fold_subset(panel, z_mat, &fold.test_idx, cfg)?;
    let n_te = fold.test_idx.len();
    let q = z_mat.ncols();

    let mut y_hat = vec![0.0_f64; n_te];
    let mut d_hat = vec![0.0_f64; n_te];

    let ((ry, rd), rz_cols) = rayon::join(
        || {
            rayon::join(
                || learner_y.fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut y_hat),
                || learner_d.fit_predict(x_tr.as_ref(), &d_tr, x_te.as_ref(), &mut d_hat),
            )
        },
        || {
            (0..q)
                .into_par_iter()
                .map(|k| {
                    let z_col_tr: Vec<f64> = (0..z_tr.nrows()).map(|i| z_tr[(i, k)]).collect();
                    let mut z_hat_k = vec![0.0_f64; n_te];
                    learner_z.fit_predict(x_tr.as_ref(), &z_col_tr, x_te.as_ref(), &mut z_hat_k)?;
                    Ok(z_hat_k)
                })
                .collect::<Result<Vec<Vec<f64>>, CoreError>>()
        },
    );
    ry?;
    rd?;
    let z_hat_cols = rz_cols?;

    let y_tilde_te: Vec<f64> = y_te.iter().zip(&y_hat).map(|(&y, &yh)| y - yh).collect();
    let d_tilde_te: Vec<f64> = d_te.iter().zip(&d_hat).map(|(&d, &dh)| d - dh).collect();
    let mut z_tilde_te = Mat::<f64>::zeros(n_te, q);
    for k in 0..q {
        for i in 0..n_te {
            z_tilde_te[(i, k)] = z_te[(i, k)] - z_hat_cols[k][i];
        }
    }

    Ok(IvFoldOutput {
        test_idx: fold.test_idx,
        y_tilde_te,
        d_tilde_te,
        z_tilde_te,
    })
}

fn eval_iv_fold_sequential<LY, LD, LZ>(
    panel: &PanelView<'_>,
    z_mat: MatRef<'_, f64>,
    fold: PanelFold,
    learner_y: &LY,
    learner_d: &LD,
    learner_z: &LZ,
    cfg: &PlpivConfig,
) -> Result<IvFoldOutput, PlpivError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
    LZ: NuisanceLearner,
{
    let (x_tr, y_tr, d_tr, z_tr) = prepare_iv_fold_subset(panel, z_mat, &fold.train_idx, cfg)?;
    let (x_te, y_te, d_te, z_te) = prepare_iv_fold_subset(panel, z_mat, &fold.test_idx, cfg)?;
    let n_te = fold.test_idx.len();
    let q = z_mat.ncols();

    let mut y_hat = vec![0.0_f64; n_te];
    let mut d_hat = vec![0.0_f64; n_te];
    learner_y.fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut y_hat)?;
    learner_d.fit_predict(x_tr.as_ref(), &d_tr, x_te.as_ref(), &mut d_hat)?;

    let mut z_tilde_te = Mat::<f64>::zeros(n_te, q);
    let mut z_hat_k = vec![0.0_f64; n_te];
    for k in 0..q {
        let z_col_tr: Vec<f64> = (0..z_tr.nrows()).map(|i| z_tr[(i, k)]).collect();
        learner_z.fit_predict(x_tr.as_ref(), &z_col_tr, x_te.as_ref(), &mut z_hat_k)?;
        for i in 0..n_te {
            z_tilde_te[(i, k)] = z_te[(i, k)] - z_hat_k[i];
        }
    }

    let y_tilde_te: Vec<f64> = y_te.iter().zip(&y_hat).map(|(&y, &yh)| y - yh).collect();
    let d_tilde_te: Vec<f64> = d_te.iter().zip(&d_hat).map(|(&d, &dh)| d - dh).collect();
    Ok(IvFoldOutput {
        test_idx: fold.test_idx,
        y_tilde_te,
        d_tilde_te,
        z_tilde_te,
    })
}

fn prepare_iv_fold_subset(
    panel: &PanelView<'_>,
    z_mat: MatRef<'_, f64>,
    rows: &[usize],
    cfg: &PlpivConfig,
) -> Result<(Mat<f64>, Vec<f64>, Vec<f64>, Mat<f64>), PlpivError> {
    let m = rows.len();
    let p = panel.x.ncols();
    let q = z_mat.ncols();

    let mut y_sub = Vec::with_capacity(m);
    let mut d_sub = Vec::with_capacity(m);
    let mut x_sub = Mat::<f64>::zeros(m, p);
    let mut z_sub = Mat::<f64>::zeros(m, q);

    for (pos, &r) in rows.iter().enumerate() {
        y_sub.push(panel.y[r]);
        d_sub.push(panel.d[r]);
        for j in 0..p {
            x_sub[(pos, j)] = panel.x[(r, j)];
        }
        for k in 0..q {
            z_sub[(pos, k)] = z_mat[(r, k)];
        }
    }

    match cfg.fe_strategy {
        FeStrategy::None | FeStrategy::FirstDifference => Ok((x_sub, y_sub, d_sub, z_sub)),
        FeStrategy::Within => {
            if panel.fe_groups.is_empty() {
                return Ok((x_sub, y_sub, d_sub, z_sub));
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
            let z_dem = solver.demean_matrix(z_sub.as_ref(), &cfg.hdfe)?;
            Ok((x_dem, y_sub, d_sub, z_dem))
        }
        FeStrategy::Cre { include_time_means } => {
            let u_sub: Vec<u32> = rows.iter().map(|&r| panel.unit_id[r]).collect();
            let t_sub: Option<Vec<u32>> = if include_time_means {
                Some(rows.iter().map(|&r| panel.time_id[r]).collect())
            } else {
                None
            };
            let x_aug = augment_cre_iv(x_sub.as_ref(), &u_sub, t_sub.as_deref());
            Ok((x_aug, y_sub, d_sub, z_sub))
        }
    }
}

fn augment_cre_iv(x: MatRef<'_, f64>, unit_id: &[u32], time_id: Option<&[u32]>) -> Mat<f64> {
    let (m, p) = (x.nrows(), x.ncols());
    if p == 0 {
        return Mat::zeros(m, 0);
    }
    let extra_blocks = if time_id.is_some() { 2 } else { 1 };
    let mut out = Mat::<f64>::zeros(m, p * (1 + extra_blocks));
    for i in 0..m {
        for j in 0..p {
            out[(i, j)] = x[(i, j)];
        }
    }
    let u_means = group_means_map(x, unit_id);
    for i in 0..m {
        let row = &u_means[&unit_id[i]];
        for j in 0..p {
            out[(i, p + j)] = row[j];
        }
    }
    if let Some(tid) = time_id {
        let t_means = group_means_map(x, tid);
        for i in 0..m {
            let row = &t_means[&tid[i]];
            for j in 0..p {
                out[(i, 2 * p + j)] = row[j];
            }
        }
    }
    out
}

fn group_means_map(x: MatRef<'_, f64>, group_id: &[u32]) -> HashMap<u32, Vec<f64>> {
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
        .map(|(k, (mut sums, cnt))| {
            let inv = 1.0 / (cnt as f64);
            for v in &mut sums {
                *v *= inv;
            }
            (k, sums)
        })
        .collect()
}

fn assemble_plpiv_rep(
    n: usize,
    q: usize,
    fold_outputs: Vec<IvFoldOutput>,
    clusters: &[&[u32]],
    cfg: &PlpivConfig,
) -> Result<PlpivRepResult, PlpivError> {
    let mut y_tilde = vec![0.0_f64; n];
    let mut d_tilde = vec![0.0_f64; n];
    let mut z_tilde = Mat::<f64>::zeros(n, q);

    for fo in fold_outputs {
        for (pos, &row) in fo.test_idx.iter().enumerate() {
            y_tilde[row] = fo.y_tilde_te[pos];
            d_tilde[row] = fo.d_tilde_te[pos];
            for k in 0..q {
                z_tilde[(row, k)] = fo.z_tilde_te[(pos, k)];
            }
        }
    }

    // Optimal first-stage projection: pi_hat = (Z'Z)^-1 (Z'D)
    let ztz = z_tilde.transpose() * z_tilde.as_ref();
    let d_col = from_column_major_slice(&d_tilde, n, 1);
    let ztd = z_tilde.transpose() * d_col;
    let chol = ztz
        .cholesky(Side::Lower)
        .map_err(|_| PlpivError::SingularInstruments)?;
    let pi_hat = chol.solve(&ztd);

    let v_tilde = z_tilde.as_ref() * pi_hat.as_ref();
    let mut denom = 0.0_f64;
    let mut numer = 0.0_f64;
    for i in 0..n {
        denom += v_tilde[(i, 0)] * d_tilde[i];
        numer += v_tilde[(i, 0)] * y_tilde[i];
    }
    if !denom.is_finite() || denom.abs() <= 1e-12 {
        return Err(PlpivError::WeakOrDegenerateFirstStage { denom });
    }
    let theta = numer / denom;

    let mut scores = Vec::with_capacity(n);
    let mut score_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        let psi = v_tilde[(i, 0)] * (y_tilde[i] - theta * d_tilde[i]);
        scores.push(psi);
        score_mat[(i, 0)] = psi;
    }
    let jacobian = -denom / (n as f64);
    let mut jac_mat = Mat::<f64>::zeros(1, 1);
    jac_mat[(0, 0)] = jacobian;

    let vce_meta = compute_cgm_vce(score_mat.as_ref(), jac_mat.as_ref(), clusters, &cfg.vce)?;
    let se = vce_meta.se[0];

    let first_stage_f = compute_cluster_first_stage_f(
        z_tilde.as_ref(),
        &ztz,
        &d_tilde,
        pi_hat.as_ref(),
        clusters,
        &cfg.vce,
    )?;
    let anderson_rubin = compute_cluster_anderson_rubin(
        z_tilde.as_ref(),
        &y_tilde,
        &d_tilde,
        cfg.null_theta,
        clusters,
    )?;

    Ok(PlpivRepResult {
        theta,
        se,
        variance: se * se,
        first_stage_f,
        anderson_rubin,
        y_tilde,
        d_tilde,
        z_tilde,
        scores,
        jacobian,
        vce_meta,
    })
}

fn compute_cluster_first_stage_f(
    z_tilde: MatRef<'_, f64>,
    ztz: &Mat<f64>,
    d_tilde: &[f64],
    pi_hat: MatRef<'_, f64>,
    clusters: &[&[u32]],
    vce_cfg: &CgmConfig,
) -> Result<f64, PlpivError> {
    let (n, q) = (z_tilde.nrows(), z_tilde.ncols());
    let pred = z_tilde * pi_hat;
    let mut s_fs = Mat::<f64>::zeros(n, q);
    for i in 0..n {
        let u_fs = d_tilde[i] - pred[(i, 0)];
        for k in 0..q {
            s_fs[(i, k)] = z_tilde[(i, k)] * u_fs;
        }
    }
    let mut j_fs = Mat::<f64>::zeros(q, q);
    let inv_n = 1.0 / (n as f64);
    for r in 0..q {
        for c in 0..q {
            j_fs[(r, c)] = -ztz[(r, c)] * inv_n;
        }
    }
    let vce = compute_cgm_vce(s_fs.as_ref(), j_fs.as_ref(), clusters, vce_cfg)?;
    let pi_vec: Vec<f64> = (0..q).map(|k| pi_hat[(k, 0)]).collect();
    let wald = quadratic_form_inv(&pi_vec, vce.vcov.as_ref())?;
    Ok(wald / (q as f64))
}

fn quadratic_form_inv(v: &[f64], mat: MatRef<'_, f64>) -> Result<f64, PlpivError> {
    let q = v.len();
    let mut reg = mat.to_owned();
    for k in 0..q {
        if reg[(k, k)] <= 0.0 {
            reg[(k, k)] += 1e-12;
        }
    }
    let rhs = from_column_major_slice(v, q, 1);
    let sol = reg.partial_piv_lu().solve(rhs);
    let mut acc = 0.0_f64;
    for k in 0..q {
        let val = v[k] * sol[(k, 0)];
        if !val.is_finite() {
            return Err(PlpivError::SingularInstruments);
        }
        acc += val;
    }
    Ok(acc.max(0.0))
}

fn aggregate_plpiv_reps(mut reps: Vec<PlpivRepResult>, n_obs: usize, q: usize) -> PlpivResult {
    if reps.len() == 1 {
        let r = reps.pop().unwrap();
        let t_stat = if r.se > 0.0 { r.theta / r.se } else { 0.0 };
        let p_value = chi2_sf(t_stat * t_stat, 1);
        let min_clusters = r.vce_meta.min_clusters;
        return PlpivResult {
            theta: r.theta,
            se: r.se,
            t_stat,
            p_value,
            first_stage_f: r.first_stage_f,
            anderson_rubin: r.anderson_rubin.clone(),
            n_instruments: q,
            n_obs,
            min_clusters,
            y_tilde: r.y_tilde.clone(),
            d_tilde: r.d_tilde.clone(),
            z_tilde: r.z_tilde.clone(),
            scores: r.scores.clone(),
            jacobian: r.jacobian,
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
    let p_value = chi2_sf(t_stat * t_stat, 1);

    PlpivResult {
        theta: theta_med,
        se,
        t_stat,
        p_value,
        first_stage_f: rep.first_stage_f,
        anderson_rubin: rep.anderson_rubin.clone(),
        n_instruments: q,
        n_obs,
        min_clusters: rep.vce_meta.min_clusters,
        y_tilde: rep.y_tilde.clone(),
        d_tilde: rep.d_tilde.clone(),
        z_tilde: rep.z_tilde.clone(),
        scores: rep.scores.clone(),
        jacobian: rep.jacobian,
        vce_meta: rep.vce_meta.clone(),
        reps,
    }
}

/// Upper-tail survival function P(chi^2_df >= x) via regularized incomplete gamma Q(df/2, x/2).
fn chi2_sf(x: f64, df: usize) -> f64 {
    if !x.is_finite() || x <= 0.0 || df == 0 {
        return 1.0;
    }
    let a = 0.5 * (df as f64);
    let z = 0.5 * x;
    gamma_q(a, z).clamp(0.0, 1.0)
}

fn gamma_q(a: f64, x: f64) -> f64 {
    if x < a + 1.0 {
        // Series representation for P(a, x), then 1 - P.
        let gln = ln_gamma(a);
        let mut ap = a;
        let mut del = 1.0 / a;
        let mut sum = del;
        for _ in 0..200 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - gln).exp();
        (1.0 - p).clamp(0.0, 1.0)
    } else {
        // Continued fraction (Lentz) for Q(a, x).
        let gln = ln_gamma(a);
        let tiny = 1e-30;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=200 {
            let an = -(i as f64) * ((i as f64) - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-14 {
                break;
            }
        }
        (h * (-x + a * x.ln() - gln).exp()).clamp(0.0, 1.0)
    }
}

fn ln_gamma(z: f64) -> f64 {
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = z - 1.0;
    let mut sum = COEF[0];
    for (i, &c) in COEF.iter().enumerate().skip(1) {
        sum += c / (x + (i as f64));
    }
    let t = x + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learners::RidgeLearner;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn plpiv_recovers_structural_slope_under_endogeneity_and_matches_sequential() {
        let mut rng = ChaCha8Rng::seed_from_u64(909);
        let (n_u, n_t) = (60usize, 12usize);
        let n = n_u * n_t;
        let theta_true = 2.0;

        let mut u = Vec::with_capacity(n);
        let mut t = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, 2);
        let mut z = Mat::<f64>::zeros(n, 2);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        let unit_fe_y: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let unit_fe_d: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.0..1.0)).collect();

        for i in 0..n_u {
            for j in 0..n_t {
                let row = i * n_t + j;
                u.push(i as u32);
                t.push(j as u32);
                let x1 = rng.gen_range(-1.5..1.5);
                let x2 = rng.gen_range(-1.5..1.5);
                x[(row, 0)] = x1;
                x[(row, 1)] = x2;

                let z1 = 0.4 * x1 + rng.gen_range(-1.2..1.2);
                let z2 = -0.3 * x2 + rng.gen_range(-1.2..1.2);
                z[(row, 0)] = z1;
                z[(row, 1)] = z2;

                // Confounder induces endogeneity between D and Y
                let conf = rng.gen_range(-1.0..1.0);
                let di = unit_fe_d[i]
                    + 0.5 * x1
                    + 0.9 * z1
                    + 0.7 * z2
                    + 1.2 * conf
                    + rng.gen_range(-0.4..0.4);
                let yi = unit_fe_y[i] + theta_true * di + 0.8 * x1 - 0.6 * x2
                    + 1.4 * conf
                    + rng.gen_range(-0.4..0.4);
                d.push(di);
                y.push(yi);
            }
        }

        let panel = PanelView {
            y: &y,
            d: &d,
            x: x.as_ref(),
            z: Some(z.as_ref()),
            unit_id: &u,
            time_id: &t,
            fe_groups: vec![&u, &t],
            clusters: vec![&u, &t],
        };
        let cfg = PlpivConfig {
            fe_strategy: FeStrategy::Within,
            resampling: ResamplingStrategy::TwoWayKFold {
                k_unit: 4,
                k_time: 3,
                embargo: 0,
            },
            n_reps: 2,
            ..Default::default()
        };
        let learner = RidgeLearner::new(1e-2).unwrap();

        let par = fit_plpiv_parallel(
            &panel,
            z.as_ref(),
            &learner,
            &learner,
            &learner,
            &[&u, &t],
            &cfg,
        )
        .unwrap();
        let seq = fit_plpiv_sequential(
            &panel,
            z.as_ref(),
            &learner,
            &learner,
            &learner,
            &[&u, &t],
            &cfg,
        )
        .unwrap();

        assert!((par.theta - seq.theta).abs() < 1e-12);
        assert!((par.se - seq.se).abs() < 1e-12);
        assert!(
            (par.theta - theta_true).abs() < 0.12,
            "theta = {}",
            par.theta
        );
        assert!(
            par.first_stage_f > 20.0,
            "first_stage_f = {}",
            par.first_stage_f
        );
        assert!(par.anderson_rubin.p_value < 0.01);
    }
}

// crates/paneldml-core/src/fe/ife.rs
use crate::fe::hdfe::{HdfeConfig, HdfeError, HdfeSolver};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, CgmVceResult, VceError};
use faer::{linalg::solvers::SpSolver, Mat, MatRef, Side};
use std::collections::{BTreeSet, HashMap};
use thiserror::Error;

/// Default dense N x T matrix cell cap (~800 MB for an f64 matrix) guarding against OOM.
const DEFAULT_MAX_MATRIX_CELLS: usize = 100_000_000;

#[derive(Debug, Error)]
pub enum IfeError {
    #[error("input length mismatch ({field}): expected {expected}, got {actual}")]
    LengthMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error(
        "panel requires at least 2 units and 2 time periods for IFE (got N={n_units}, T={n_times})"
    )]
    InsufficientPanelDimensions { n_units: usize, n_times: usize },
    #[error("duplicate (unit_id={unit}, time_id={time}) observation encountered in IFE panel")]
    DuplicatePanelCell { unit: u32, time: u32 },
    #[error("dense N x T working matrix ({cells} cells) exceeds max_matrix_cells ({limit})")]
    MatrixTooLarge { cells: usize, limit: usize },
    #[error(
        "requested factor rank {requested} exceeds maximum identifiable rank {max_identifiable}"
    )]
    InvalidRank {
        requested: usize,
        max_identifiable: usize,
    },
    #[error("HDFE additive pre-absorption failed: {0}")]
    Hdfe(#[from] HdfeError),
    #[error("clustered VCE estimation failed: {0}")]
    Vce(#[from] VceError),
    #[error("symmetric eigendecomposition failed on Gram matrix")]
    EigenFailed,
    #[error("degenerate tangent-space treatment variance (sum(d_perp^2) = {ss:.3e})")]
    DegenerateTreatmentVariance { ss: f64 },
}

/// Factor rank selection rule for `IfeAbsorber` and `estimate_bai_ife_slope`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankSelection {
    /// Fixed number of interactive factors r >= 0.
    Fixed(usize),
    /// Bai & Ng (2002) IC_{p1}(k) over k in 0..=max_rank.
    BaiNgIcp1 { max_rank: usize },
    /// Bai & Ng (2002) IC_{p2}(k) over k in 0..=max_rank (recommended default).
    BaiNgIcp2 { max_rank: usize },
    /// Ahn & Horenstein (2013) Eigenvalue Ratio (ER) with mock-eigenvalue r = 0 test.
    EigenvalueRatio { max_rank: usize },
}

impl Default for RankSelection {
    fn default() -> Self {
        Self::BaiNgIcp2 { max_rank: 6 }
    }
}

#[derive(Debug, Clone)]
pub struct IfeConfig {
    pub rank: RankSelection,
    /// Pre-absorb additive two-way fixed effects (unit + time) before extracting factors.
    pub absorb_additive_twfe: bool,
    pub hdfe: HdfeConfig,
    /// Maximum EM-SVD iterations for completing missing cells in unbalanced panels.
    pub em_max_iter: usize,
    /// Relative Frobenius convergence tolerance for EM-SVD matrix completion.
    pub em_tol: f64,
    /// Safety cap on dense N x T matrix size.
    pub max_matrix_cells: usize,
    /// Apply Dhaene & Jochmans (2015) / Chen et al. (2021) half-panel split jackknife bias correction.
    pub jackknife_bias_correct: bool,
}

impl Default for IfeConfig {
    fn default() -> Self {
        Self {
            rank: RankSelection::BaiNgIcp2 { max_rank: 6 },
            absorb_additive_twfe: true,
            hdfe: HdfeConfig::default(),
            em_max_iter: 200,
            em_tol: 1e-7,
            max_matrix_cells: DEFAULT_MAX_MATRIX_CELLS,
            jackknife_bias_correct: false,
        }
    }
}

/// Low-rank factor decomposition L = Lambda * F^T normalized with F^T F / T = I_r.
#[derive(Debug, Clone)]
pub struct IfeDecomposition {
    pub n_units: usize,
    pub n_times: usize,
    pub rank: usize,
    /// Unit factor loadings Lambda (N x r).
    pub loadings: Mat<f64>,
    /// Time factors F (T x r) satisfying F^T F / T = I_r.
    pub factors: Mat<f64>,
    /// Top singular values of the (completed) N x T matrix.
    pub singular_values: Vec<f64>,
    /// Fitted low-rank component lambda_i^T f_t aligned to input observations (length n).
    pub fitted: Vec<f64>,
    /// Residuals w_{it} - lambda_i^T f_t aligned to input observations (length n).
    pub residuals: Vec<f64>,
    /// Number of EM-SVD iterations executed (0 on balanced panels).
    pub em_iterations: usize,
}

/// Result of alternating Bai (2009) IFE slope estimation with tangent-space Neyman scores.
#[derive(Debug, Clone)]
pub struct BaiIfeResult {
    pub theta: f64,
    /// Uncorrected full-sample IFE slope before split-panel jackknife adjustment.
    pub theta_uncorrected: f64,
    /// Estimated O(1/T) incidental-parameter bias removed (`theta_uncorrected - theta`).
    pub jackknife_bias: f64,
    pub se: f64,
    pub rank: usize,
    pub iterations: usize,
    pub converged: bool,
    /// Tangent-space orthogonalized treatment D_perp = M_Lambda D M_F (aligned to observations).
    pub d_perp: Vec<f64>,
    /// Final structural residuals eps_hat = y_work - theta * d_work - lambda_i^T f_t.
    pub residuals: Vec<f64>,
    /// Neyman-orthogonal scores psi_{it} = D_{perp,it} * eps_hat_{it}.
    pub scores: Vec<f64>,
    /// Sample Jacobian J = -(1/n) sum D_{perp,it}^2.
    pub jacobian: f64,
    pub vce_meta: CgmVceResult,
    pub decomposition: IfeDecomposition,
}

/// Reusable panel index grid mapping arbitrary `(unit_id, time_id)` pairs onto an N x T matrix.
#[derive(Debug, Clone)]
pub struct IfeAbsorber {
    n_obs: usize,
    n_units: usize,
    n_times: usize,
    is_balanced: bool,
    /// Dense 0..N row index per observation.
    obs_u: Vec<usize>,
    /// Dense 0..T column index per observation.
    obs_t: Vec<usize>,
    /// Flat row-major observed mask (length N * T).
    observed_mask: Vec<bool>,
    /// Deterministic sorted lookup tables for out-of-fold projection.
    unit_to_idx: HashMap<u32, usize>,
    time_to_idx: HashMap<u32, usize>,
}

impl IfeAbsorber {
    /// Builds a validated panel grid for IFE decompositions and tangent-space projections.
    pub fn new(
        unit_id: &[u32],
        time_id: &[u32],
        max_matrix_cells: usize,
    ) -> Result<Self, IfeError> {
        let n = unit_id.len();
        if time_id.len() != n {
            return Err(IfeError::LengthMismatch {
                field: "time_id",
                expected: n,
                actual: time_id.len(),
            });
        }

        let unique_u: Vec<u32> = unit_id
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let unique_t: Vec<u32> = time_id
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let n_units = unique_u.len();
        let n_times = unique_t.len();
        if n_units < 2 || n_times < 2 {
            return Err(IfeError::InsufficientPanelDimensions { n_units, n_times });
        }

        let cells = n_units.saturating_mul(n_times);
        if cells > max_matrix_cells {
            return Err(IfeError::MatrixTooLarge {
                cells,
                limit: max_matrix_cells,
            });
        }

        let unit_to_idx: HashMap<u32, usize> = unique_u
            .into_iter()
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect();
        let time_to_idx: HashMap<u32, usize> = unique_t
            .into_iter()
            .enumerate()
            .map(|(t, id)| (id, t))
            .collect();

        let mut obs_u = Vec::with_capacity(n);
        let mut obs_t = Vec::with_capacity(n);
        let mut observed_mask = vec![false; cells];

        for i in 0..n {
            let ui = unit_to_idx[&unit_id[i]];
            let ti = time_to_idx[&time_id[i]];
            let pos = ui * n_times + ti;
            if observed_mask[pos] {
                return Err(IfeError::DuplicatePanelCell {
                    unit: unit_id[i],
                    time: time_id[i],
                });
            }
            observed_mask[pos] = true;
            obs_u.push(ui);
            obs_t.push(ti);
        }

        let is_balanced = n == cells;
        Ok(Self {
            n_obs: n,
            n_units,
            n_times,
            is_balanced,
            obs_u,
            obs_t,
            observed_mask,
            unit_to_idx,
            time_to_idx,
        })
    }

    #[inline]
    pub fn n_units(&self) -> usize {
        self.n_units
    }

    #[inline]
    pub fn n_times(&self) -> usize {
        self.n_times
    }

    #[inline]
    pub fn is_balanced(&self) -> bool {
        self.is_balanced
    }

    /// Selects optimal factor rank r using `selection` on panel residual vector `w` (length n_obs).
    pub fn select_rank(&self, w: &[f64], cfg: &IfeConfig) -> Result<usize, IfeError> {
        if w.len() != self.n_obs {
            return Err(IfeError::LengthMismatch {
                field: "w",
                expected: self.n_obs,
                actual: w.len(),
            });
        }
        let max_ident = self.n_units.min(self.n_times).saturating_sub(1);
        match cfg.rank {
            RankSelection::Fixed(r) => {
                if r > max_ident {
                    return Err(IfeError::InvalidRank {
                        requested: r,
                        max_identifiable: max_ident,
                    });
                }
                Ok(r)
            }
            RankSelection::BaiNgIcp1 { max_rank }
            | RankSelection::BaiNgIcp2 { max_rank }
            | RankSelection::EigenvalueRatio { max_rank } => {
                let r_cap = (self.n_units.min(self.n_times) / 4).max(1);
                let r_max = max_rank.min(max_ident).min(r_cap);
                if r_max == 0 {
                    return Ok(0);
                }

                if self.is_balanced || matches!(cfg.rank, RankSelection::EigenvalueRatio { .. }) {
                    // Complete missing entries once at r_max if unbalanced, then inspect full Gram spectrum.
                    let mat = if self.is_balanced {
                        self.scatter_zero_filled(w)
                    } else {
                        self.complete_matrix_em(
                            w,
                            r_max,
                            cfg.em_max_iter.min(40),
                            cfg.em_tol.max(1e-5),
                        )?
                        .0
                    };

                    let eigvals = dual_gram_eigenvalues(mat.as_ref())?;
                    Ok(choose_rank_from_spectrum(
                        &eigvals,
                        self.n_units,
                        self.n_times,
                        r_max,
                        cfg.rank,
                    ))
                } else {
                    // Unbalanced Bai-Ng IC_p1 / IC_p2: evaluate residual variance strictly on observed
                    // cells Omega for each candidate k in 0..=r_max so imputed cells do not bias rank upward.
                    let nt = (self.n_units as f64) * (self.n_times as f64);
                    let n_plus_t = (self.n_units + self.n_times) as f64;
                    let min_nt = (self.n_units.min(self.n_times)) as f64;
                    let penalty_scale = match cfg.rank {
                        RankSelection::BaiNgIcp1 { .. } => (n_plus_t / nt) * (nt / n_plus_t).ln(),
                        RankSelection::BaiNgIcp2 { .. } => (n_plus_t / nt) * min_nt.ln(),
                        _ => unreachable!(),
                    };

                    let mut best_k = 0usize;
                    let mut best_ic = f64::INFINITY;
                    let em_iters = cfg.em_max_iter.min(40);
                    let em_tol = cfg.em_tol.max(1e-5);

                    for k in 0..=r_max {
                        let decomp = self.decompose_fixed_rank(w, k, em_iters, em_tol)?;
                        let vk = (decomp.residuals.iter().map(|r| r * r).sum::<f64>()
                            / (self.n_obs as f64))
                            .max(1e-30);
                        let ic = vk.ln() + (k as f64) * penalty_scale;
                        if ic < best_ic {
                            best_ic = ic;
                            best_k = k;
                        }
                    }
                    Ok(best_k)
                }
            }
        }
    }

    /// Extracts a fixed-rank `r` interactive factor decomposition via dual-aspect Gram SVD
    /// (with EM-SVD matrix completion when the panel is unbalanced).
    pub fn decompose_fixed_rank(
        &self,
        w: &[f64],
        rank: usize,
        em_max_iter: usize,
        em_tol: f64,
    ) -> Result<IfeDecomposition, IfeError> {
        if w.len() != self.n_obs {
            return Err(IfeError::LengthMismatch {
                field: "w",
                expected: self.n_obs,
                actual: w.len(),
            });
        }
        let max_ident = self.n_units.min(self.n_times).saturating_sub(1);
        if rank > max_ident {
            return Err(IfeError::InvalidRank {
                requested: rank,
                max_identifiable: max_ident,
            });
        }

        if rank == 0 {
            return Ok(IfeDecomposition {
                n_units: self.n_units,
                n_times: self.n_times,
                rank: 0,
                loadings: Mat::zeros(self.n_units, 0),
                factors: Mat::zeros(self.n_times, 0),
                singular_values: Vec::new(),
                fitted: vec![0.0; self.n_obs],
                residuals: w.to_vec(),
                em_iterations: 0,
            });
        }

        let (completed, em_iterations) = if self.is_balanced {
            (self.scatter_zero_filled(w), 0)
        } else {
            self.complete_matrix_em(w, rank, em_max_iter, em_tol)?
        };

        let (loadings, factors, singular_values) =
            dual_aspect_truncated_svd(completed.as_ref(), rank)?;

        let mut fitted = Vec::with_capacity(self.n_obs);
        let mut residuals = Vec::with_capacity(self.n_obs);
        for i in 0..self.n_obs {
            let ui = self.obs_u[i];
            let ti = self.obs_t[i];
            let mut fit = 0.0_f64;
            for k in 0..rank {
                fit += loadings[(ui, k)] * factors[(ti, k)];
            }
            fitted.push(fit);
            residuals.push(w[i] - fit);
        }

        Ok(IfeDecomposition {
            n_units: self.n_units,
            n_times: self.n_times,
            rank,
            loadings,
            factors,
            singular_values,
            fitted,
            residuals,
            em_iterations,
        })
    }

    /// Projects vector `v` onto the orthogonal complement of the rank-r factor tangent space
    /// T_{(Lambda, F)} = { Lambda A^T + B F^T }:
    /// - Exact O(N T r) closed form M_Lambda V M_F on balanced panels.
    /// - Exact alternating projection on observed cells Omega for unbalanced panels.
    pub fn project_tangent_perp(
        &self,
        v: &[f64],
        loadings: MatRef<'_, f64>,
        factors: MatRef<'_, f64>,
    ) -> Result<Vec<f64>, IfeError> {
        if v.len() != self.n_obs {
            return Err(IfeError::LengthMismatch {
                field: "v",
                expected: self.n_obs,
                actual: v.len(),
            });
        }
        let r = loadings.ncols();
        if r == 0 {
            return Ok(v.to_vec());
        }

        if self.is_balanced {
            let v_mat = self.scatter_zero_filled(v);
            let proj = balanced_tangent_perp(v_mat.as_ref(), loadings, factors);
            let mut out = Vec::with_capacity(self.n_obs);
            for i in 0..self.n_obs {
                out.push(proj[(self.obs_u[i], self.obs_t[i])]);
            }
            return Ok(out);
        }

        // Unbalanced panels: alternating OLS projection onto span{f_t} per unit and span{lambda_i} per period.
        let mut unit_obs: Vec<Vec<usize>> = vec![Vec::new(); self.n_units];
        let mut time_obs: Vec<Vec<usize>> = vec![Vec::new(); self.n_times];
        for i in 0..self.n_obs {
            unit_obs[self.obs_u[i]].push(i);
            time_obs[self.obs_t[i]].push(i);
        }

        let mut cur = v.to_vec();
        let v_norm = cur.iter().map(|x| x * x).sum::<f64>().sqrt().max(1.0);
        let mut prev = vec![0.0_f64; self.n_obs];

        for _ in 0..200 {
            prev.copy_from_slice(&cur);

            // 1. Project out unit-specific linear combinations of factors f_t (M_F^Omega).
            for obs_list in &unit_obs {
                if obs_list.is_empty() {
                    continue;
                }
                project_group_onto_basis_perp(
                    &mut cur,
                    obs_list,
                    |obs_idx| self.obs_t[obs_idx],
                    factors,
                );
            }

            // 2. Project out time-specific linear combinations of loadings lambda_i (M_Lambda^Omega).
            for obs_list in &time_obs {
                if obs_list.is_empty() {
                    continue;
                }
                project_group_onto_basis_perp(
                    &mut cur,
                    obs_list,
                    |obs_idx| self.obs_u[obs_idx],
                    loadings,
                );
            }

            let diff_norm = cur
                .iter()
                .zip(&prev)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            if diff_norm <= 1e-10 * v_norm {
                break;
            }
        }

        Ok(cur)
    }

    /// Projects held-out test observations onto fitted training `(loadings, factors)` for
    /// out-of-fold nuisance prediction: returns `lambda_i^T f_t` where both IDs exist in training,
    /// or `0.0` for unseen units/periods.
    pub fn predict_out_of_fold(
        &self,
        decomp: &IfeDecomposition,
        test_unit_id: &[u32],
        test_time_id: &[u32],
    ) -> Vec<f64> {
        let m = test_unit_id.len();
        let r = decomp.rank;
        let mut out = vec![0.0_f64; m];
        if r == 0 {
            return out;
        }
        for i in 0..m {
            if let (Some(&ui), Some(&ti)) = (
                self.unit_to_idx.get(&test_unit_id[i]),
                self.time_to_idx.get(&test_time_id[i]),
            ) {
                let mut val = 0.0_f64;
                for k in 0..r {
                    val += decomp.loadings[(ui, k)] * decomp.factors[(ti, k)];
                }
                out[i] = val;
            }
        }
        out
    }

    fn scatter_zero_filled(&self, w: &[f64]) -> Mat<f64> {
        let mut m = Mat::<f64>::zeros(self.n_units, self.n_times);
        for i in 0..self.n_obs {
            m[(self.obs_u[i], self.obs_t[i])] = w[i];
        }
        m
    }

    /// EM-SVD matrix completion for unbalanced panels: iteratively replaces missing entries
    /// with their current rank-r approximation while pinning observed cells to `w`.
    fn complete_matrix_em(
        &self,
        w: &[f64],
        rank: usize,
        max_iter: usize,
        tol: f64,
    ) -> Result<(Mat<f64>, usize), IfeError> {
        let mut mat = self.scatter_zero_filled(w);

        // Initialize missing cells with unit mean (fallback to global mean) for faster EM convergence.
        let global_mean = w.iter().sum::<f64>() / (self.n_obs.max(1) as f64);
        let mut u_sum = vec![0.0_f64; self.n_units];
        let mut u_cnt = vec![0usize; self.n_units];
        for i in 0..self.n_obs {
            u_sum[self.obs_u[i]] += w[i];
            u_cnt[self.obs_u[i]] += 1;
        }
        for ui in 0..self.n_units {
            let fill = if u_cnt[ui] > 0 {
                u_sum[ui] / (u_cnt[ui] as f64)
            } else {
                global_mean
            };
            for ti in 0..self.n_times {
                if !self.observed_mask[ui * self.n_times + ti] {
                    mat[(ui, ti)] = fill;
                }
            }
        }

        let obs_norm = w.iter().map(|x| x * x).sum::<f64>().sqrt().max(1.0);
        let mut iters = 0usize;

        for iter in 1..=max_iter {
            iters = iter;
            let (lam, fac, _) = dual_aspect_truncated_svd(mat.as_ref(), rank)?;

            let mut diff_sq = 0.0_f64;
            for ui in 0..self.n_units {
                for ti in 0..self.n_times {
                    if !self.observed_mask[ui * self.n_times + ti] {
                        let mut pred = 0.0_f64;
                        for k in 0..rank {
                            pred += lam[(ui, k)] * fac[(ti, k)];
                        }
                        let d = pred - mat[(ui, ti)];
                        diff_sq += d * d;
                        mat[(ui, ti)] = pred;
                    }
                }
            }

            if diff_sq.sqrt() <= tol * obs_norm {
                break;
            }
        }

        Ok((mat, iters))
    }
}

/// Estimates the structural slope `theta` under Bai (2009) Interactive Fixed Effects using
/// alternating factor extraction, automatic rank selection, tangent-space Neyman orthogonalization
/// (`D_perp = M_Lambda D M_F`), and multi-way CGM clustered inference (Proposition A.2).
#[allow(clippy::too_many_arguments)]
pub fn estimate_bai_ife_slope(
    y: &[f64],
    d: &[f64],
    unit_id: &[u32],
    time_id: &[u32],
    clusters: &[&[u32]],
    ife_cfg: &IfeConfig,
    vce_cfg: &CgmConfig,
    max_iter: usize,
    tol: f64,
) -> Result<BaiIfeResult, IfeError> {
    let n = y.len();
    if d.len() != n {
        return Err(IfeError::LengthMismatch {
            field: "d",
            expected: n,
            actual: d.len(),
        });
    }
    if unit_id.len() != n {
        return Err(IfeError::LengthMismatch {
            field: "unit_id",
            expected: n,
            actual: unit_id.len(),
        });
    }
    if time_id.len() != n {
        return Err(IfeError::LengthMismatch {
            field: "time_id",
            expected: n,
            actual: time_id.len(),
        });
    }

    // Step 1: Optionally pre-absorb additive two-way fixed effects.
    let mut y_work = y.to_vec();
    let mut d_work = d.to_vec();
    if ife_cfg.absorb_additive_twfe {
        let solver = HdfeSolver::new(&[unit_id, time_id], n, None)?;
        solver.demean_col_in_place(&mut y_work, &ife_cfg.hdfe)?;
        solver.demean_col_in_place(&mut d_work, &ife_cfg.hdfe)?;
    }

    let absorber = IfeAbsorber::new(unit_id, time_id, ife_cfg.max_matrix_cells)?;
    let max_ident = absorber.n_units().min(absorber.n_times()).saturating_sub(1);

    // Step 2: Determine factor rank r.
    // Following Bai (2009, Sec. 6), when rank is data-driven we first obtain a consistent
    // preliminary slope using conservative r_max so treatment correlation with factors does
    // not inflate the estimated rank by +1.
    let rank = match ife_cfg.rank {
        RankSelection::Fixed(r) => {
            if r > max_ident {
                return Err(IfeError::InvalidRank {
                    requested: r,
                    max_identifiable: max_ident,
                });
            }
            r
        }
        RankSelection::BaiNgIcp1 { max_rank }
        | RankSelection::BaiNgIcp2 { max_rank }
        | RankSelection::EigenvalueRatio { max_rank } => {
            let r_cap = (absorber.n_units().min(absorber.n_times()) / 4).max(1);
            let r_prelim = max_rank.min(max_ident).min(r_cap);
            let (theta_prelim, _, _, _) = run_alternating_fixed_rank(
                &absorber,
                &y_work,
                &d_work,
                r_prelim,
                ife_cfg.em_max_iter,
                ife_cfg.em_tol,
                max_iter.min(40),
                tol.max(1e-6),
            )?;
            let w_prelim: Vec<f64> = y_work
                .iter()
                .zip(&d_work)
                .map(|(&yi, &di)| yi - theta_prelim * di)
                .collect();
            absorber.select_rank(&w_prelim, ife_cfg)?
        }
    };

    // Step 3: Run final alternating Bai (2009) estimation at selected rank.
    let (theta, iterations, converged, decomp) = run_alternating_fixed_rank(
        &absorber,
        &y_work,
        &d_work,
        rank,
        ife_cfg.em_max_iter,
        ife_cfg.em_tol,
        max_iter.max(1),
        tol,
    )?;

    // Step 4: Construct tangent-space orthogonalized treatment D_perp = M_Lambda D M_F
    // and Neyman-orthogonal scores psi_{it} = D_{perp,it} * eps_hat_{it}.
    let d_perp = absorber.project_tangent_perp(
        &d_work,
        decomp.loadings.as_ref(),
        decomp.factors.as_ref(),
    )?;
    let residuals = decomp.residuals.clone();

    let ss_d_perp: f64 = d_perp.iter().map(|&v| v * v).sum();
    if !ss_d_perp.is_finite() || ss_d_perp <= 1e-12 {
        return Err(IfeError::DegenerateTreatmentVariance { ss: ss_d_perp });
    }
    let jacobian = -ss_d_perp / (n as f64);

    let mut scores = Vec::with_capacity(n);
    let mut score_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        let psi = d_perp[i] * residuals[i];
        scores.push(psi);
        score_mat[(i, 0)] = psi;
    }

    let mut jac_mat = Mat::<f64>::zeros(1, 1);
    jac_mat[(0, 0)] = jacobian;

    let eff_clusters: Vec<&[u32]> = if clusters.is_empty() {
        vec![unit_id]
    } else {
        clusters.to_vec()
    };
    let vce_meta = compute_cgm_vce(score_mat.as_ref(), jac_mat.as_ref(), &eff_clusters, vce_cfg)?;
    let se = vce_meta.se[0];

    let theta_uncorrected = theta;
    let (theta_final, jackknife_bias) = if ife_cfg.jackknife_bias_correct {
        let unique_t: Vec<u32> = time_id
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if unique_t.len() >= 4 {
            let t_cut = unique_t[unique_t.len() / 2];
            let idx_h1: Vec<usize> = (0..n).filter(|&i| time_id[i] < t_cut).collect();
            let idx_h2: Vec<usize> = (0..n).filter(|&i| time_id[i] >= t_cut).collect();
            if let (Ok(t1), Ok(t2)) = (
                estimate_half_panel_slope(
                    y, d, unit_id, time_id, &idx_h1, rank, ife_cfg, max_iter, tol,
                ),
                estimate_half_panel_slope(
                    y, d, unit_id, time_id, &idx_h2, rank, ife_cfg, max_iter, tol,
                ),
            ) {
                let theta_jk = 2.0 * theta_uncorrected - 0.5 * (t1 + t2);
                (theta_jk, theta_uncorrected - theta_jk)
            } else {
                (theta_uncorrected, 0.0)
            }
        } else {
            (theta_uncorrected, 0.0)
        }
    } else {
        (theta_uncorrected, 0.0)
    };

    Ok(BaiIfeResult {
        theta: theta_final,
        theta_uncorrected,
        jackknife_bias,
        se,
        rank,
        iterations,
        converged,
        d_perp,
        residuals,
        scores,
        jacobian,
        vce_meta,
        decomposition: decomp,
    })
}

#[allow(clippy::too_many_arguments)]
fn estimate_half_panel_slope(
    y: &[f64],
    d: &[f64],
    unit_id: &[u32],
    time_id: &[u32],
    idx: &[usize],
    rank: usize,
    ife_cfg: &IfeConfig,
    max_iter: usize,
    tol: f64,
) -> Result<f64, IfeError> {
    let m = idx.len();
    let mut yh: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
    let mut dh: Vec<f64> = idx.iter().map(|&i| d[i]).collect();
    let uh: Vec<u32> = idx.iter().map(|&i| unit_id[i]).collect();
    let th: Vec<u32> = idx.iter().map(|&i| time_id[i]).collect();

    if ife_cfg.absorb_additive_twfe {
        let solver = HdfeSolver::new(&[&uh, &th], m, None)?;
        solver.demean_col_in_place(&mut yh, &ife_cfg.hdfe)?;
        solver.demean_col_in_place(&mut dh, &ife_cfg.hdfe)?;
    }

    let abs_h = IfeAbsorber::new(&uh, &th, ife_cfg.max_matrix_cells)?;
    let max_ident_h = abs_h.n_units().min(abs_h.n_times()).saturating_sub(1);
    let rank_h = rank.min(max_ident_h);
    let (theta_h, _, _, _) = run_alternating_fixed_rank(
        &abs_h,
        &yh,
        &dh,
        rank_h,
        ife_cfg.em_max_iter,
        ife_cfg.em_tol,
        max_iter.max(1),
        tol,
    )?;
    Ok(theta_h)
}

#[allow(clippy::too_many_arguments)]
fn run_alternating_fixed_rank(
    absorber: &IfeAbsorber,
    y_work: &[f64],
    d_work: &[f64],
    rank: usize,
    em_max_iter: usize,
    em_tol: f64,
    max_iter: usize,
    tol: f64,
) -> Result<(f64, usize, bool, IfeDecomposition), IfeError> {
    let n = y_work.len();

    // OLS warm start.
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n {
        num += d_work[i] * y_work[i];
        den += d_work[i] * d_work[i];
    }
    if !den.is_finite() || den <= 1e-12 {
        return Err(IfeError::DegenerateTreatmentVariance { ss: den });
    }
    let mut theta = num / den;

    if rank == 0 {
        let w: Vec<f64> = y_work
            .iter()
            .zip(d_work)
            .map(|(&yi, &di)| yi - theta * di)
            .collect();
        let decomp = absorber.decompose_fixed_rank(&w, 0, em_max_iter, em_tol)?;
        return Ok((theta, 1, true, decomp));
    }

    let mut w = vec![0.0_f64; n];
    let mut converged = false;
    let mut iters = 0usize;

    for iter in 1..=max_iter {
        iters = iter;
        for i in 0..n {
            w[i] = y_work[i] - theta * d_work[i];
        }

        let decomp =
            absorber.decompose_fixed_rank(&w, rank, em_max_iter.min(15), em_tol.max(1e-5))?;

        // Bai (2009) concentrated slope update via tangent-space projection M_Lambda D M_F.
        let d_perp = absorber.project_tangent_perp(
            d_work,
            decomp.loadings.as_ref(),
            decomp.factors.as_ref(),
        )?;
        let mut s_num = 0.0_f64;
        let mut s_den = 0.0_f64;
        for i in 0..n {
            s_num += d_perp[i] * y_work[i];
            s_den += d_perp[i] * d_perp[i];
        }
        if !s_den.is_finite() || s_den <= 1e-12 {
            return Err(IfeError::DegenerateTreatmentVariance { ss: s_den });
        }
        let theta_next = s_num / s_den;
        let step = (theta_next - theta).abs();
        theta = theta_next;

        if step <= tol * (1.0 + theta.abs()) {
            converged = true;
            break;
        }
    }

    // Recompute final factor decomposition at converged theta so residuals match theta exactly.
    for i in 0..n {
        w[i] = y_work[i] - theta * d_work[i];
    }
    let final_decomp = absorber.decompose_fixed_rank(&w, rank, em_max_iter, em_tol)?;
    Ok((theta, iters, converged, final_decomp))
}

// ---------------------------------------------------------------------------
// Dual-Aspect Gram SVD, Spectrum Rank Selection & Tangent-Space Projections
// ---------------------------------------------------------------------------

/// Computes descending eigenvalues of the smaller Gram matrix (W^T W when N >= T, W W^T when T > N).
fn dual_gram_eigenvalues(w: MatRef<'_, f64>) -> Result<Vec<f64>, IfeError> {
    let (n_u, n_t) = (w.nrows(), w.ncols());
    let gram = if n_u >= n_t {
        gram_wt_w(w)
    } else {
        gram_w_wt(w)
    };
    let evd = gram.selfadjoint_eigendecomposition(Side::Lower);
    let s = evd.s().column_vector();
    let mut eigvals: Vec<f64> = (0..s.nrows()).map(|i| s[i].max(0.0)).collect();
    eigvals.sort_by(|a, b| b.total_cmp(a));
    Ok(eigvals)
}

/// Computes rank-r truncated SVD via dual-aspect Gram eigendecomposition:
/// diagonalizes T x T matrix W^T W when N >= T, or N x N matrix W W^T when T > N.
/// Returns `(Lambda: N x r, F: T x r, singular_values: Vec<f64>)` with F^T F / T = I_r.
fn dual_aspect_truncated_svd(
    w: MatRef<'_, f64>,
    rank: usize,
) -> Result<(Mat<f64>, Mat<f64>, Vec<f64>), IfeError> {
    let (n_u, n_t) = (w.nrows(), w.ncols());
    let sqrt_t = (n_t as f64).sqrt();
    let inv_t = 1.0 / (n_t as f64);

    if n_u >= n_t {
        // Tall panel (N >= T): eigendecompose T x T Gram G = W^T W.
        let gram = gram_wt_w(w);
        let evd = gram.selfadjoint_eigendecomposition(Side::Lower);
        let s = evd.s().column_vector();
        let v_mat = evd.u();

        let mut order: Vec<usize> = (0..n_t).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));

        let mut factors = Mat::<f64>::zeros(n_t, rank);
        let mut loadings = Mat::<f64>::zeros(n_u, rank);
        let mut sing_vals = Vec::with_capacity(rank);

        for (k, &eig_idx) in order.iter().take(rank).enumerate() {
            let mu = s[eig_idx].max(0.0);
            sing_vals.push(mu.sqrt());

            // Canonical sign convention: largest-magnitude entry of eigenvector is positive.
            let sign = canonical_col_sign(v_mat.as_ref(), eig_idx);
            for t in 0..n_t {
                factors[(t, k)] = sign * sqrt_t * v_mat[(t, eig_idx)];
            }
            // Lambda = (1 / T) * W * F
            for i in 0..n_u {
                let mut acc = 0.0_f64;
                for t in 0..n_t {
                    acc += w[(i, t)] * factors[(t, k)];
                }
                loadings[(i, k)] = acc * inv_t;
            }
        }
        Ok((loadings, factors, sing_vals))
    } else {
        // Wide panel (T > N): eigendecompose N x N Gram G = W W^T.
        let gram = gram_w_wt(w);
        let evd = gram.selfadjoint_eigendecomposition(Side::Lower);
        let s = evd.s().column_vector();
        let u_mat = evd.u();

        let mut order: Vec<usize> = (0..n_u).collect();
        order.sort_by(|&a, &b| s[b].total_cmp(&s[a]));

        let mut factors = Mat::<f64>::zeros(n_t, rank);
        let mut loadings = Mat::<f64>::zeros(n_u, rank);
        let mut sing_vals = Vec::with_capacity(rank);

        for (k, &eig_idx) in order.iter().take(rank).enumerate() {
            let sigma = s[eig_idx].max(0.0).sqrt();
            sing_vals.push(sigma);

            let sign = canonical_col_sign(u_mat.as_ref(), eig_idx);
            if sigma > 1e-14 {
                // v_k = W^T u_k / sigma, then F_k = sqrt(T) * v_k and Lambda_k = (sigma / sqrt(T)) * u_k.
                let lam_scale = sign * (sigma / sqrt_t);
                let fac_scale = sign * (sqrt_t / sigma);
                for i in 0..n_u {
                    loadings[(i, k)] = lam_scale * u_mat[(i, eig_idx)];
                }
                for t in 0..n_t {
                    let mut acc = 0.0_f64;
                    for i in 0..n_u {
                        acc += w[(i, t)] * u_mat[(i, eig_idx)];
                    }
                    factors[(t, k)] = fac_scale * acc;
                }
            }
        }
        Ok((loadings, factors, sing_vals))
    }
}

fn gram_wt_w(w: MatRef<'_, f64>) -> Mat<f64> {
    let (n_u, n_t) = (w.nrows(), w.ncols());
    let mut g = Mat::<f64>::zeros(n_t, n_t);
    for i in 0..n_u {
        for r in 0..n_t {
            let wir = w[(i, r)];
            for c in r..n_t {
                g[(r, c)] += wir * w[(i, c)];
            }
        }
    }
    for r in 0..n_t {
        for c in (r + 1)..n_t {
            g[(c, r)] = g[(r, c)];
        }
    }
    g
}

fn gram_w_wt(w: MatRef<'_, f64>) -> Mat<f64> {
    let (n_u, n_t) = (w.nrows(), w.ncols());
    let mut g = Mat::<f64>::zeros(n_u, n_u);
    for t in 0..n_t {
        for r in 0..n_u {
            let wrt = w[(r, t)];
            for c in r..n_u {
                g[(r, c)] += wrt * w[(c, t)];
            }
        }
    }
    for r in 0..n_u {
        for c in (r + 1)..n_u {
            g[(c, r)] = g[(r, c)];
        }
    }
    g
}

fn canonical_col_sign(u: MatRef<'_, f64>, col: usize) -> f64 {
    let mut max_abs = 0.0_f64;
    let mut sign = 1.0_f64;
    for i in 0..u.nrows() {
        let v = u[(i, col)];
        if v.abs() > max_abs {
            max_abs = v.abs();
            sign = if v >= 0.0 { 1.0 } else { -1.0 };
        }
    }
    sign
}

fn choose_rank_from_spectrum(
    eigvals: &[f64],
    n_u: usize,
    n_t: usize,
    r_max: usize,
    rule: RankSelection,
) -> usize {
    let m = eigvals.len();
    let nt = (n_u as f64) * (n_t as f64);
    let n_plus_t = (n_u + n_t) as f64;
    let min_nt = (n_u.min(n_t)) as f64;

    match rule {
        RankSelection::Fixed(r) => r.min(r_max),
        RankSelection::BaiNgIcp1 { .. } | RankSelection::BaiNgIcp2 { .. } => {
            let penalty_scale = match rule {
                RankSelection::BaiNgIcp1 { .. } => (n_plus_t / nt) * (nt / n_plus_t).ln(),
                RankSelection::BaiNgIcp2 { .. } => (n_plus_t / nt) * min_nt.ln(),
                _ => unreachable!(),
            };
            let total_ss: f64 = eigvals.iter().sum();
            let mut explained = 0.0_f64;
            let mut best_k = 0usize;
            let mut best_ic = f64::INFINITY;

            for k in 0..=r_max {
                if k > 0 {
                    explained += eigvals[k - 1];
                }
                let vk = ((total_ss - explained) / nt).max(1e-30);
                let ic = vk.ln() + (k as f64) * penalty_scale;
                if ic < best_ic {
                    best_ic = ic;
                    best_k = k;
                }
            }
            best_k
        }
        RankSelection::EigenvalueRatio { .. } => {
            // Ahn & Horenstein (2013): mock eigenvalue mu_0 = sum(mu) / ln(min(N, T)) permits r = 0.
            let total_ss: f64 = eigvals.iter().sum();
            if total_ss <= 1e-30 || m < 2 {
                return 0;
            }
            let mu_0 = total_ss / min_nt.ln().max(1.0);
            let mut best_k = 0usize;
            let mut best_er = if eigvals[0] > 1e-30 {
                mu_0 / eigvals[0]
            } else {
                f64::INFINITY
            };

            let k_lim = r_max.min(m.saturating_sub(1));
            for k in 1..=k_lim {
                let denom = eigvals[k];
                if denom <= 1e-30 {
                    continue;
                }
                let er = eigvals[k - 1] / denom;
                if er > best_er {
                    best_er = er;
                    best_k = k;
                }
            }
            best_k
        }
    }
}

/// Computes exact M_Lambda V M_F on balanced panels in O(N T r) without forming N x N or T x T projectors.
fn balanced_tangent_perp(
    v: MatRef<'_, f64>,
    loadings: MatRef<'_, f64>,
    factors: MatRef<'_, f64>,
) -> Mat<f64> {
    let (n_u, n_t) = (v.nrows(), v.ncols());
    let r = loadings.ncols();

    // 1. Right projection: W = V M_F = V - (V F) (F^T F)^{-1} F^T.
    // Since F^T F = T * I_r (robustly solve the small r x r Gram in case of near-degenerate factors):
    let ft_f = gram_wt_w(factors);
    let mut vf = Mat::<f64>::zeros(n_u, r);
    for i in 0..n_u {
        for k in 0..r {
            let mut acc = 0.0_f64;
            for t in 0..n_t {
                acc += v[(i, t)] * factors[(t, k)];
            }
            vf[(i, k)] = acc;
        }
    }
    let mut ftf_reg = ft_f;
    for k in 0..r {
        ftf_reg[(k, k)] += 1e-12;
    }
    let coef_f = ftf_reg
        .partial_piv_lu()
        .solve(vf.transpose())
        .transpose()
        .to_owned();

    let mut w = Mat::<f64>::zeros(n_u, n_t);
    for i in 0..n_u {
        for t in 0..n_t {
            let mut fit = 0.0_f64;
            for k in 0..r {
                fit += coef_f[(i, k)] * factors[(t, k)];
            }
            w[(i, t)] = v[(i, t)] - fit;
        }
    }

    // 2. Left projection: Out = M_Lambda W = W - Lambda (Lambda^T Lambda)^{-1} (Lambda^T W).
    let mut lt_l = gram_wt_w(loadings);
    for k in 0..r {
        lt_l[(k, k)] += 1e-12;
    }
    let mut lt_w = Mat::<f64>::zeros(r, n_t);
    for k in 0..r {
        for t in 0..n_t {
            let mut acc = 0.0_f64;
            for i in 0..n_u {
                acc += loadings[(i, k)] * w[(i, t)];
            }
            lt_w[(k, t)] = acc;
        }
    }
    let coef_l = lt_l.partial_piv_lu().solve(lt_w.as_ref());

    for i in 0..n_u {
        for t in 0..n_t {
            let mut fit = 0.0_f64;
            for k in 0..r {
                fit += loadings[(i, k)] * coef_l[(k, t)];
            }
            w[(i, t)] -= fit;
        }
    }
    w
}

/// Projects a single unit's or period's observed residuals orthogonally to the r-column `basis`.
fn project_group_onto_basis_perp<F>(
    cur: &mut [f64],
    obs_list: &[usize],
    basis_row_fn: F,
    basis: MatRef<'_, f64>,
) where
    F: Fn(usize) -> usize,
{
    let r = basis.ncols();
    let mut gram = Mat::<f64>::zeros(r, r);
    let mut rhs = Mat::<f64>::zeros(r, 1);

    for &obs_idx in obs_list {
        let br = basis_row_fn(obs_idx);
        let yv = cur[obs_idx];
        for a in 0..r {
            let ba = basis[(br, a)];
            rhs[(a, 0)] += ba * yv;
            for b in a..r {
                gram[(a, b)] += ba * basis[(br, b)];
            }
        }
    }
    for a in 0..r {
        gram[(a, a)] += 1e-12;
        for b in (a + 1)..r {
            gram[(b, a)] = gram[(a, b)];
        }
    }
    let coef = gram.partial_piv_lu().solve(rhs.as_ref());
    for &obs_idx in obs_list {
        let br = basis_row_fn(obs_idx);
        let mut fit = 0.0_f64;
        for a in 0..r {
            fit += basis[(br, a)] * coef[(a, 0)];
        }
        cur[obs_idx] -= fit;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn dual_aspect_svd_recovers_rank2_factors_for_both_tall_and_wide_panels() {
        for (n_u, n_t) in [(60usize, 18usize), (18usize, 60usize)] {
            let mut rng = ChaCha8Rng::seed_from_u64(2026);
            let mut lam = Mat::<f64>::zeros(n_u, 2);
            let mut fac = Mat::<f64>::zeros(n_t, 2);
            for i in 0..n_u {
                lam[(i, 0)] = rng.gen_range(-1.5..1.5);
                lam[(i, 1)] = rng.gen_range(-1.5..1.5);
            }
            for t in 0..n_t {
                fac[(t, 0)] = rng.gen_range(-1.5..1.5);
                fac[(t, 1)] = rng.gen_range(-1.5..1.5);
            }

            let n = n_u * n_t;
            let mut u = Vec::with_capacity(n);
            let mut t = Vec::with_capacity(n);
            let mut w = Vec::with_capacity(n);
            for i in 0..n_u {
                for j in 0..n_t {
                    u.push(i as u32);
                    t.push(j as u32);
                    w.push(lam[(i, 0)] * fac[(j, 0)] + lam[(i, 1)] * fac[(j, 1)]);
                }
            }

            let abs = IfeAbsorber::new(&u, &t, DEFAULT_MAX_MATRIX_CELLS).unwrap();
            let dec = abs.decompose_fixed_rank(&w, 2, 100, 1e-8).unwrap();

            // Exact low-rank reconstruction on noiseless matrix.
            let max_err = dec
                .residuals
                .iter()
                .map(|r| r.abs())
                .fold(0.0_f64, f64::max);
            assert!(max_err < 1e-10, "N={n_u}, T={n_t}: max_err = {max_err}");

            // Verify canonical normalization F^T F / T = I_2.
            let ftf = gram_wt_w(dec.factors.as_ref());
            let inv_t = 1.0 / (n_t as f64);
            assert!((ftf[(0, 0)] * inv_t - 1.0).abs() < 1e-10);
            assert!((ftf[(1, 1)] * inv_t - 1.0).abs() < 1e-10);
            assert!((ftf[(0, 1)] * inv_t).abs() < 1e-10);
        }
    }

    #[test]
    fn estimate_bai_ife_slope_selects_true_rank2_and_eliminates_factor_bias() {
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let (n_u, n_t) = (70usize, 24usize);
        let n = n_u * n_t;
        let theta_true = 1.5;

        let mut lam = vec![[0.0_f64; 2]; n_u];
        let mut fac = vec![[0.0_f64; 2]; n_t];
        for i in 0..n_u {
            lam[i] = [rng.gen_range(-1.6..1.6), rng.gen_range(-1.6..1.6)];
        }
        for t in 0..n_t {
            fac[t] = [rng.gen_range(-1.6..1.6), rng.gen_range(-1.6..1.6)];
        }

        let mut u = Vec::with_capacity(n);
        let mut t = Vec::with_capacity(n);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for i in 0..n_u {
            for j in 0..n_t {
                u.push(i as u32);
                t.push(j as u32);
                let lf = lam[i][0] * fac[j][0] + lam[i][1] * fac[j][1];
                let di = 1.2 * lf + rng.gen_range(-1.0..1.0);
                let yi = theta_true * di + 1.5 * lf + rng.gen_range(-0.6..0.6);
                d.push(di);
                y.push(yi);
            }
        }

        for rule in [
            RankSelection::BaiNgIcp1 { max_rank: 5 },
            RankSelection::BaiNgIcp2 { max_rank: 5 },
            RankSelection::EigenvalueRatio { max_rank: 5 },
        ] {
            let cfg = IfeConfig {
                rank: rule,
                absorb_additive_twfe: true,
                ..Default::default()
            };
            let res = estimate_bai_ife_slope(
                &y,
                &d,
                &u,
                &t,
                &[&u, &t],
                &cfg,
                &CgmConfig::default(),
                80,
                1e-8,
            )
            .unwrap();

            assert_eq!(res.rank, 2, "{rule:?} selected wrong rank {}", res.rank);
            assert!(
                (res.theta - theta_true).abs() < 0.08,
                "{rule:?}: theta = {}, expected {theta_true}",
                res.theta
            );
            assert!(res.se > 0.0 && res.se < 0.08);
            assert!(res.converged);
        }
    }

    #[test]
    fn unbalanced_em_svd_recovers_slope_under_missing_panel_cells() {
        let mut rng = ChaCha8Rng::seed_from_u64(808);
        let (n_u, n_t) = (55usize, 20usize);
        let theta_true = 1.4;

        let lam: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let fac: Vec<f64> = (0..n_t).map(|_| rng.gen_range(-1.5..1.5)).collect();

        let mut u = Vec::new();
        let mut t = Vec::new();
        let mut d = Vec::new();
        let mut y = Vec::new();

        for i in 0..n_u {
            for j in 0..n_t {
                if rng.gen::<f64>() < 0.15 {
                    continue; // 15% randomly missing cells -> unbalanced panel
                }
                u.push(i as u32);
                t.push(j as u32);
                let lf = lam[i] * fac[j];
                let di = 1.1 * lf + rng.gen_range(-1.0..1.0);
                let yi = theta_true * di + 1.4 * lf + rng.gen_range(-0.5..0.5);
                d.push(di);
                y.push(yi);
            }
        }

        let cfg = IfeConfig {
            rank: RankSelection::BaiNgIcp2 { max_rank: 4 },
            absorb_additive_twfe: true,
            ..Default::default()
        };
        let res = estimate_bai_ife_slope(
            &y,
            &d,
            &u,
            &t,
            &[&u, &t],
            &cfg,
            &CgmConfig::default(),
            60,
            1e-6,
        )
        .unwrap();

        assert_eq!(res.rank, 1);
        assert!(res.decomposition.em_iterations > 0);
        assert!(
            (res.theta - theta_true).abs() < 0.10,
            "unbalanced IFE theta = {}",
            res.theta
        );
    }

    #[test]
    fn split_panel_jackknife_computes_bias_correction_cleanly() {
        let mut rng = ChaCha8Rng::seed_from_u64(313);
        let (n_u, n_t) = (60usize, 16usize);
        let theta_true = 1.5;

        let lam: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.3..1.3)).collect();
        let fac: Vec<f64> = (0..n_t).map(|_| rng.gen_range(-1.3..1.3)).collect();

        let mut u = Vec::with_capacity(n_u * n_t);
        let mut t = Vec::with_capacity(n_u * n_t);
        let mut d = Vec::with_capacity(n_u * n_t);
        let mut y = Vec::with_capacity(n_u * n_t);

        for i in 0..n_u {
            let mut prev_e = 0.0_f64;
            for j in 0..n_t {
                u.push(i as u32);
                t.push(j as u32);
                let lf = lam[i] * fac[j];
                let e_it = 0.5 * prev_e + rng.gen_range(-0.5..0.5);
                let di = 0.9 * lf + 0.3 * prev_e + rng.gen_range(-0.9..0.9);
                let yi = theta_true * di + 1.2 * lf + e_it;
                d.push(di);
                y.push(yi);
                prev_e = e_it;
            }
        }

        let cfg = IfeConfig {
            rank: RankSelection::Fixed(1),
            absorb_additive_twfe: true,
            jackknife_bias_correct: true,
            ..Default::default()
        };
        let res = estimate_bai_ife_slope(
            &y,
            &d,
            &u,
            &t,
            &[&u, &t],
            &cfg,
            &CgmConfig::default(),
            60,
            1e-7,
        )
        .unwrap();

        assert!((res.theta_uncorrected - res.theta - res.jackknife_bias).abs() < 1e-12);
        assert!(res.jackknife_bias.is_finite() && res.jackknife_bias.abs() > 0.0);
        assert!(
            (res.theta - theta_true).abs() < 0.15,
            "jk theta = {}",
            res.theta
        );
    }
}

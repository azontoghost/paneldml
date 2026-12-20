// crates/paneldml-core/src/vce/cluster.rs
use faer::{linalg::solvers::SpSolver, Mat, MatRef, Side};
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

/// Safety cap preventing exponential 2^C blow-up on invalid cluster lists.
const MAX_CLUSTER_DIMS: usize = 8;

#[derive(Debug, Error)]
pub enum VceError {
    #[error("scores matrix must have at least 1 row and 1 column")]
    EmptyScores,
    #[error("at least one cluster dimension must be supplied")]
    NoClusters,
    #[error("too many cluster dimensions ({actual}); maximum supported is {max}")]
    TooManyClusterDims { actual: usize, max: usize },
    #[error("cluster dimension {dim} has length {actual}, expected {expected}")]
    ClusterLengthMismatch {
        dim: usize,
        actual: usize,
        expected: usize,
    },
    #[error("jacobian must be {d}x{d}, got {rows}x{cols}")]
    InvalidJacobianShape { d: usize, rows: usize, cols: usize },
    #[error("absorbed degrees of freedom ({df_absorbed}) must be less than sample size ({n_obs})")]
    InvalidDof { df_absorbed: usize, n_obs: usize },
    #[error(
        "insufficient clusters ({n_clusters}) in inclusion-exclusion mask {mask}; need at least 2"
    )]
    InsufficientClusters { mask: usize, n_clusters: usize },
    #[error("jacobian matrix is singular or produced non-finite covariance entries")]
    SingularJacobian,
    #[error("eigendecomposition failed during CGM PSD clamping")]
    EigenFailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmallSampleCorrection {
    /// Asymptotic variance with no finite-sample scaling (c = 1).
    None,
    /// Standard fixest / reghdfe per-term scaling:
    /// c_S = (G_S / (G_S - 1)) * ((n - 1) / (n - df_absorbed)) for every subset S.
    PerTerm,
    /// Single common scaling using the minimum primary cluster count:
    /// c = (G_min / (G_min - 1)) * ((n - 1) / (n - df_absorbed)).
    MinCluster,
}

#[derive(Debug, Clone)]
pub struct CgmConfig {
    pub correction: SmallSampleCorrection,
    pub df_absorbed: usize,
    /// Clamp negative finite-sample eigenvalues of the multi-way meat matrix to 0.
    pub enforce_psd: bool,
}

impl Default for CgmConfig {
    fn default() -> Self {
        Self {
            correction: SmallSampleCorrection::PerTerm,
            df_absorbed: 1,
            enforce_psd: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CgmVceResult {
    /// d x d multi-way clustered covariance matrix for theta_hat.
    pub vcov: Mat<f64>,
    /// Length-d vector of standard errors sqrt(diag(vcov)).
    pub se: Vec<f64>,
    /// Minimum cluster count across the C primary one-way clustering dimensions.
    pub min_clusters: usize,
    /// Unique cluster count for each primary one-way clustering dimension.
    pub cluster_counts: Vec<usize>,
    /// True if any negative finite-sample eigenvalue of B_CGM was clamped to zero.
    pub psd_adjusted: bool,
    /// Minimum raw eigenvalue of B_CGM prior to PSD clamping.
    pub min_raw_eigenvalue: f64,
}

/// Computes Cameron-Gelbach-Miller (2011) multi-way clustered covariance from orthogonal
/// scores (n x d) and sample Jacobian (d x d): V = (1 / n^2) * J^{-1} * B_CGM * J^{-T}.
pub fn compute_cgm_vce(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    clusters: &[&[u32]],
    cfg: &CgmConfig,
) -> Result<CgmVceResult, VceError> {
    let (n, d) = (scores.nrows(), scores.ncols());
    if n == 0 || d == 0 {
        return Err(VceError::EmptyScores);
    }
    let c_dims = clusters.len();
    if c_dims == 0 {
        return Err(VceError::NoClusters);
    }
    if c_dims > MAX_CLUSTER_DIMS {
        return Err(VceError::TooManyClusterDims {
            actual: c_dims,
            max: MAX_CLUSTER_DIMS,
        });
    }
    for (dim, cl) in clusters.iter().enumerate() {
        if cl.len() != n {
            return Err(VceError::ClusterLengthMismatch {
                dim,
                actual: cl.len(),
                expected: n,
            });
        }
    }
    if jacobian.nrows() != d || jacobian.ncols() != d {
        return Err(VceError::InvalidJacobianShape {
            d,
            rows: jacobian.nrows(),
            cols: jacobian.ncols(),
        });
    }
    if cfg.df_absorbed >= n {
        return Err(VceError::InvalidDof {
            df_absorbed: cfg.df_absorbed,
            n_obs: n,
        });
    }

    let dof_factor = ((n - 1) as f64) / ((n - cfg.df_absorbed) as f64);
    let n_subsets = (1usize << c_dims) - 1;

    // Evaluate all 2^C - 1 non-empty inclusion-exclusion subsets in parallel.
    let subset_results: Result<Vec<(usize, usize, f64, Vec<f64>)>, VceError> = (1..=n_subsets)
        .into_par_iter()
        .map(|mask| {
            let dims: Vec<usize> = (0..c_dims)
                .filter(|&b| (mask & (1usize << b)) != 0)
                .collect();
            let sign = if dims.len() % 2 == 1 {
                1.0_f64
            } else {
                -1.0_f64
            };
            let (n_groups, upper_meat) = accumulate_subset_meat(scores, clusters, &dims);

            let scale = match cfg.correction {
                SmallSampleCorrection::None | SmallSampleCorrection::MinCluster => 1.0,
                SmallSampleCorrection::PerTerm => {
                    if n_groups < 2 {
                        return Err(VceError::InsufficientClusters {
                            mask,
                            n_clusters: n_groups,
                        });
                    }
                    ((n_groups as f64) / ((n_groups - 1) as f64)) * dof_factor
                }
            };

            Ok((mask, n_groups, sign * scale, upper_meat))
        })
        .collect();

    let subset_results = subset_results?;

    let mut cluster_counts = vec![0usize; c_dims];
    let mut meat = Mat::<f64>::zeros(d, d);

    for (mask, n_groups, weight, upper_meat) in subset_results {
        if mask.is_power_of_two() {
            let dim_idx = mask.trailing_zeros() as usize;
            cluster_counts[dim_idx] = n_groups;
        }
        for r in 0..d {
            for c in r..d {
                let val = weight * upper_meat[r * d + c];
                meat[(r, c)] += val;
                if c != r {
                    meat[(c, r)] += val;
                }
            }
        }
    }

    let min_clusters = cluster_counts.iter().copied().min().unwrap_or(0);

    if cfg.correction == SmallSampleCorrection::MinCluster {
        if min_clusters < 2 {
            return Err(VceError::InsufficientClusters {
                mask: 1,
                n_clusters: min_clusters,
            });
        }
        let scale = ((min_clusters as f64) / ((min_clusters - 1) as f64)) * dof_factor;
        for r in 0..d {
            for c in 0..d {
                meat[(r, c)] *= scale;
            }
        }
    }

    // Clamp negative finite-sample eigenvalues caused by inclusion-exclusion subtraction.
    let (meat_clean, psd_adjusted, min_raw_eigenvalue) = enforce_psd_meat(meat, cfg.enforce_psd)?;

    // Sandwich assembly: V = (1 / n^2) * J^{-1} * B * J^{-T}.
    let lu = jacobian.partial_piv_lu();
    let x = lu.solve(meat_clean.as_ref());
    let x_t = x.transpose().to_owned();
    let y = lu.solve(x_t.as_ref());

    let inv_n2 = 1.0 / ((n as f64) * (n as f64));
    let mut vcov = Mat::<f64>::zeros(d, d);
    for r in 0..d {
        for c in 0..d {
            let val = 0.5 * inv_n2 * (y[(r, c)] + y[(c, r)]);
            if !val.is_finite() {
                return Err(VceError::SingularJacobian);
            }
            vcov[(r, c)] = val;
        }
    }

    let se = (0..d).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect();

    Ok(CgmVceResult {
        vcov,
        se,
        min_clusters,
        cluster_counts,
        psd_adjusted,
        min_raw_eigenvalue,
    })
}

/// Aggregates observation scores by the intersection of cluster dimensions `dims` and returns
/// `(n_unique_clusters, upper_triangle_flat_d_by_d)` using allocation-free keys.
fn accumulate_subset_meat(
    scores: MatRef<'_, f64>,
    clusters: &[&[u32]],
    dims: &[usize],
) -> (usize, Vec<f64>) {
    let (n, d) = (scores.nrows(), scores.ncols());

    // Flat cluster sum storage: cluster_sums[gid * d + j]
    let (n_groups, cluster_sums) = match dims.len() {
        1 => {
            let cl = clusters[dims[0]];
            let mut map: HashMap<u32, usize> = HashMap::new();
            let mut sums: Vec<f64> = Vec::new();
            for i in 0..n {
                let key = cl[i];
                let gid = match map.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = map.len();
                        map.insert(key, id);
                        sums.resize((id + 1) * d, 0.0);
                        id
                    }
                };
                let off = gid * d;
                for j in 0..d {
                    sums[off + j] += scores[(i, j)];
                }
            }
            (map.len(), sums)
        }
        2 => {
            let cl0 = clusters[dims[0]];
            let cl1 = clusters[dims[1]];
            let mut map: HashMap<u64, usize> = HashMap::new();
            let mut sums: Vec<f64> = Vec::new();
            for i in 0..n {
                let key = ((cl0[i] as u64) << 32) | (cl1[i] as u64);
                let gid = match map.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = map.len();
                        map.insert(key, id);
                        sums.resize((id + 1) * d, 0.0);
                        id
                    }
                };
                let off = gid * d;
                for j in 0..d {
                    sums[off + j] += scores[(i, j)];
                }
            }
            (map.len(), sums)
        }
        _ => {
            let mut map: HashMap<[u32; MAX_CLUSTER_DIMS], usize> = HashMap::new();
            let mut sums: Vec<f64> = Vec::new();
            for i in 0..n {
                let mut key = [0u32; MAX_CLUSTER_DIMS];
                for (pos, &dim_idx) in dims.iter().enumerate() {
                    key[pos] = clusters[dim_idx][i];
                }
                let gid = match map.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = map.len();
                        map.insert(key, id);
                        sums.resize((id + 1) * d, 0.0);
                        id
                    }
                };
                let off = gid * d;
                for j in 0..d {
                    sums[off + j] += scores[(i, j)];
                }
            }
            (map.len(), sums)
        }
    };

    // Accumulate sum_{g=0..n_groups} s_g s_g^T (upper triangle in row-major d x d buffer).
    let mut upper = vec![0.0_f64; d * d];
    for g in 0..n_groups {
        let sg = &cluster_sums[g * d..(g + 1) * d];
        for r in 0..d {
            let sr = sg[r];
            for c in r..d {
                upper[r * d + c] += sr * sg[c];
            }
        }
    }

    (n_groups, upper)
}

fn enforce_psd_meat(meat: Mat<f64>, enforce_psd: bool) -> Result<(Mat<f64>, bool, f64), VceError> {
    let d = meat.nrows();
    if d == 1 {
        let val = meat[(0, 0)];
        if enforce_psd && val < 0.0 {
            return Ok((Mat::zeros(1, 1), true, val));
        }
        return Ok((meat, false, val));
    }

    let evd = meat.selfadjoint_eigendecomposition(Side::Lower);
    let eigvals = evd.s().column_vector();
    let u = evd.u();

    let mut min_eig = f64::INFINITY;
    for j in 0..d {
        min_eig = min_eig.min(eigvals[j]);
    }
    if !enforce_psd || min_eig >= 0.0 {
        return Ok((meat, false, min_eig));
    }

    let mut out = Mat::<f64>::zeros(d, d);
    for k in 0..d {
        let lam = eigvals[k].max(0.0);
        if lam == 0.0 {
            continue;
        }
        for r in 0..d {
            let urk = lam * u[(r, k)];
            for c in r..d {
                out[(r, c)] += urk * u[(c, k)];
            }
        }
    }
    for r in 0..d {
        for c in (r + 1)..d {
            out[(c, r)] = out[(r, c)];
        }
    }
    Ok((out, true, min_eig))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn two_way_cgm_satisfies_exact_inclusion_exclusion_identity() {
        let (n_u, n_t, d) = (25usize, 12usize, 2usize);
        let n = n_u * n_t;
        let mut rng = ChaCha8Rng::seed_from_u64(31415);

        let u: Vec<u32> = (0..n).map(|i| (i / n_t) as u32).collect();
        let t: Vec<u32> = (0..n).map(|i| (i % n_t) as u32).collect();
        let inter: Vec<u32> = (0..n).map(|i| i as u32).collect(); // unique (u, t) cells

        let mut scores = Mat::<f64>::zeros(n, d);
        for i in 0..n {
            scores[(i, 0)] = rng.gen_range(-1.5..1.5);
            scores[(i, 1)] = rng.gen_range(-1.5..1.5);
        }
        let mut jac = Mat::<f64>::zeros(d, d);
        jac[(0, 0)] = -1.4;
        jac[(1, 1)] = -0.9;
        jac[(0, 1)] = 0.25;
        jac[(1, 0)] = 0.1;

        for corr in [SmallSampleCorrection::None, SmallSampleCorrection::PerTerm] {
            let cfg = CgmConfig {
                correction: corr,
                df_absorbed: 2,
                enforce_psd: false,
            };
            let v_u = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&u], &cfg).unwrap();
            let v_t = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&t], &cfg).unwrap();
            let v_ut = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&inter], &cfg).unwrap();
            let v_2w = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&u, &t], &cfg).unwrap();

            assert_eq!(v_2w.cluster_counts, vec![n_u, n_t]);
            assert_eq!(v_2w.min_clusters, n_t);

            for r in 0..d {
                for c in 0..d {
                    let expected = v_u.vcov[(r, c)] + v_t.vcov[(r, c)] - v_ut.vcov[(r, c)];
                    assert!(
                        (v_2w.vcov[(r, c)] - expected).abs() < 1e-12,
                        "mismatch at ({r},{c}): got {}, expected {expected}",
                        v_2w.vcov[(r, c)]
                    );
                }
            }
        }
    }

    #[test]
    fn psd_clamping_repairs_negative_finite_sample_cgm_eigenvalues() {
        // Checkerboard (+1, -1) on a 2x2 grid: every row sum = 0 and every column sum = 0,
        // so B_u = 0, B_t = 0, and B_inter > 0 -> raw B_CGM = -B_inter is strictly negative!
        let u = [0u32, 0, 1, 1];
        let t = [0u32, 1, 0, 1];
        let mut scores = Mat::<f64>::zeros(4, 2);
        let vals = [1.0, -1.0, -1.0, 1.0];
        for i in 0..4 {
            scores[(i, 0)] = vals[i];
            scores[(i, 1)] = 0.5 * vals[i];
        }
        let mut jac = Mat::<f64>::zeros(2, 2);
        jac[(0, 0)] = -1.0;
        jac[(1, 1)] = -1.0;

        let cfg = CgmConfig {
            correction: SmallSampleCorrection::None,
            df_absorbed: 0,
            enforce_psd: true,
        };
        let res = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&u, &t], &cfg).unwrap();
        assert!(res.psd_adjusted);
        assert!(res.min_raw_eigenvalue < -1.0);
        for r in 0..2 {
            assert!(res.vcov[(r, r)] >= 0.0);
            assert!(res.se[r].is_finite() && res.se[r] >= 0.0);
        }
    }

    #[test]
    fn three_way_cgm_matches_manual_seven_term_inclusion_exclusion() {
        let mut rng = ChaCha8Rng::seed_from_u64(8080);
        let n = 120usize;
        let c0: Vec<u32> = (0..n).map(|i| (i % 10) as u32).collect();
        let c1: Vec<u32> = (0..n).map(|i| (i % 6) as u32).collect();
        let c2: Vec<u32> = (0..n).map(|i| (i / 15) as u32).collect();

        // Explicit pair & triple keys for independent verification
        let c01: Vec<u32> = (0..n).map(|i| c0[i] * 100 + c1[i]).collect();
        let c02: Vec<u32> = (0..n).map(|i| c0[i] * 100 + c2[i]).collect();
        let c12: Vec<u32> = (0..n).map(|i| c1[i] * 100 + c2[i]).collect();
        let c012: Vec<u32> = (0..n)
            .map(|i| c0[i] * 10_000 + c1[i] * 100 + c2[i])
            .collect();

        let mut scores = Mat::<f64>::zeros(n, 1);
        for i in 0..n {
            scores[(i, 0)] = rng.gen_range(-2.0..2.0);
        }
        let mut jac = Mat::<f64>::zeros(1, 1);
        jac[(0, 0)] = -1.2;

        let cfg = CgmConfig {
            correction: SmallSampleCorrection::PerTerm,
            df_absorbed: 1,
            enforce_psd: false,
        };

        let one = |cl: &[u32]| {
            compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[cl], &cfg)
                .unwrap()
                .vcov[(0, 0)]
        };
        let manual =
            one(&c0) + one(&c1) + one(&c2) - one(&c01) - one(&c02) - one(&c12) + one(&c012);
        let v3 = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&c0, &c1, &c2], &cfg).unwrap();

        assert_eq!(v3.cluster_counts, vec![10, 6, 8]);
        assert_eq!(v3.min_clusters, 6);
        assert!((v3.vcov[(0, 0)] - manual).abs() < 1e-12);
    }
}

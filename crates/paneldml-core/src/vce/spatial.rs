// crates/paneldml-core/src/vce/spatial.rs
use crate::vce::cluster::VceError;
use faer::{linalg::solvers::SpSolver, Mat, MatRef, Side};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

const EARTH_RADIUS_KM: f64 = 6_371.008_8;

#[derive(Debug, Error)]
pub enum SpatialVceError {
    #[error("scores matrix must have at least 1 row and 1 column")]
    EmptyScores,
    #[error("{field} length ({actual}) does not match scores rows ({expected})")]
    LengthMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error("jacobian must be {d}x{d}, got {rows}x{cols}")]
    InvalidJacobianShape { d: usize, rows: usize, cols: usize },
    #[error("cutoff_km must be finite and non-negative, got {0}")]
    InvalidCutoff(f64),
    #[error("non-finite coordinate at row {row}")]
    NonFiniteCoordinate { row: usize },
    #[error("absorbed degrees of freedom ({df_absorbed}) must be less than sample size ({n_obs})")]
    InvalidDof { df_absorbed: usize, n_obs: usize },
    #[error("jacobian matrix is singular or produced non-finite spatial covariance entries")]
    SingularJacobian,
    #[error("eigendecomposition failed during spatial PSD clamping")]
    EigenFailed,
}

#[derive(Debug, Clone)]
pub struct ConleyConfig {
    /// Bartlett spatial kernel cutoff radius in kilometers (>= 0).
    pub cutoff_km: f64,
    /// Absorbed degrees of freedom for finite-sample scaling `(n - 1) / (n - df_absorbed)`.
    pub df_absorbed: usize,
    /// Clamp negative eigenvalues of the spatial/dyadic meat matrix to zero.
    pub enforce_psd: bool,
}

impl Default for ConleyConfig {
    fn default() -> Self {
        Self {
            cutoff_km: 250.0,
            df_absorbed: 1,
            enforce_psd: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SpatialVceResult {
    pub vcov: Mat<f64>,
    pub se: Vec<f64>,
    pub active_pairs: usize,
    pub psd_adjusted: bool,
    pub min_raw_eigenvalue: f64,
}

#[inline]
fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let rlat1 = lat1.to_radians();
    let rlat2 = lat2.to_radians();
    let a = (dlat * 0.5).sin().powi(2) + rlat1.cos() * rlat2.cos() * (dlon * 0.5).sin().powi(2);
    2.0 * EARTH_RADIUS_KM * a.sqrt().min(1.0).asin()
}

/// Computes Conley (1999) spatial Haversine Bartlett-kernel covariance:
///   B = sum_{(i, j): dist(i, j) <= cutoff_km [and t_i == t_j]} (1 - d_{ij}/L) psi_i psi_j^T
/// with parallel Rayon evaluation and spectral PSD clamping.
pub fn compute_conley_vce(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    lat: &[f64],
    lon: &[f64],
    time_id: Option<&[u32]>,
    cfg: &ConleyConfig,
) -> Result<SpatialVceResult, SpatialVceError> {
    let (n, d) = validate_spatial_inputs(scores, jacobian, cfg.df_absorbed)?;
    if lat.len() != n {
        return Err(SpatialVceError::LengthMismatch {
            field: "lat",
            actual: lat.len(),
            expected: n,
        });
    }
    if lon.len() != n {
        return Err(SpatialVceError::LengthMismatch {
            field: "lon",
            actual: lon.len(),
            expected: n,
        });
    }
    if !cfg.cutoff_km.is_finite() || cfg.cutoff_km < 0.0 {
        return Err(SpatialVceError::InvalidCutoff(cfg.cutoff_km));
    }
    for i in 0..n {
        if !lat[i].is_finite() || !lon[i].is_finite() {
            return Err(SpatialVceError::NonFiniteCoordinate { row: i });
        }
    }
    if let Some(t_sl) = time_id {
        if t_sl.len() != n {
            return Err(SpatialVceError::LengthMismatch {
                field: "time_id",
                actual: t_sl.len(),
                expected: n,
            });
        }
    }

    // Group row indices by calendar period if supplied, or a single pooled slice otherwise.
    let groups: Vec<Vec<usize>> = if let Some(t_sl) = time_id {
        let mut by_t: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (i, &t) in t_sl.iter().enumerate() {
            by_t.entry(t).or_default().push(i);
        }
        by_t.into_values().collect()
    } else {
        vec![(0..n).collect()]
    };

    let dd = d * d;
    let cutoff = cfg.cutoff_km;

    // Accumulate cross-products across rows inside each period in parallel.
    let (meat_flat, active_pairs) = groups
        .par_iter()
        .map(|grp| {
            let mut local = vec![0.0_f64; dd];
            let mut pairs = 0usize;
            for (pos_a, &i) in grp.iter().enumerate() {
                for r in 0..d {
                    for c in r..d {
                        local[r * d + c] += scores[(i, r)] * scores[(i, c)];
                    }
                }
                if cutoff <= 0.0 {
                    continue;
                }
                let lat_i = lat[i];
                let lon_i = lon[i];
                for &j in &grp[(pos_a + 1)..] {
                    let dist = haversine_km(lat_i, lon_i, lat[j], lon[j]);
                    if dist <= cutoff {
                        pairs += 1;
                        let w = 1.0 - dist / cutoff;
                        for r in 0..d {
                            for c in r..d {
                                local[r * d + c] += w
                                    * (scores[(i, r)] * scores[(j, c)]
                                        + scores[(j, r)] * scores[(i, c)]);
                            }
                        }
                    }
                }
            }
            (local, pairs)
        })
        .reduce(
            || (vec![0.0_f64; dd], 0usize),
            |(mut acc, ap), (loc, lp)| {
                for k in 0..dd {
                    acc[k] += loc[k];
                }
                (acc, ap + lp)
            },
        );

    let scale = ((n - 1) as f64) / ((n - cfg.df_absorbed) as f64);
    let mut meat = Mat::<f64>::zeros(d, d);
    for r in 0..d {
        for c in r..d {
            meat[(r, c)] = meat_flat[r * d + c] * scale;
        }
    }
    symmetrize_upper(&mut meat);

    finalize_spatial_sandwich(meat, jacobian, n, active_pairs, cfg.enforce_psd)
}

/// Computes Cameron & Miller (2014) undirected dyadic / network clustered covariance where two
/// observations `i, j` correlate whenever `{origin_i, dest_i} ∩ {origin_j, dest_j} != empty`.
pub fn compute_dyadic_vce(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    origin_id: &[u32],
    dest_id: &[u32],
    df_absorbed: usize,
    enforce_psd: bool,
) -> Result<SpatialVceResult, SpatialVceError> {
    let (n, d) = validate_spatial_inputs(scores, jacobian, df_absorbed)?;
    if origin_id.len() != n {
        return Err(SpatialVceError::LengthMismatch {
            field: "origin_id",
            actual: origin_id.len(),
            expected: n,
        });
    }
    if dest_id.len() != n {
        return Err(SpatialVceError::LengthMismatch {
            field: "dest_id",
            actual: dest_id.len(),
            expected: n,
        });
    }

    // Build node -> incident observation adjacency lists.
    let mut node_obs: HashMap<u32, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let o = origin_id[i];
        let dest = dest_id[i];
        node_obs.entry(o).or_default().push(i);
        if dest != o {
            node_obs.entry(dest).or_default().push(i);
        }
    }

    let dd = d * d;
    let (meat_flat, active_pairs) = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut local = vec![0.0_f64; dd];
            let mut neigh: Vec<usize> = Vec::new();
            if let Some(list) = node_obs.get(&origin_id[i]) {
                neigh.extend(list.iter().copied().filter(|&j| j >= i));
            }
            if dest_id[i] != origin_id[i] {
                if let Some(list) = node_obs.get(&dest_id[i]) {
                    neigh.extend(list.iter().copied().filter(|&j| j >= i));
                }
            }
            neigh.sort_unstable();
            neigh.dedup();

            let mut pairs = 0usize;
            for j in neigh {
                if i == j {
                    for r in 0..d {
                        for c in r..d {
                            local[r * d + c] += scores[(i, r)] * scores[(i, c)];
                        }
                    }
                } else {
                    pairs += 1;
                    for r in 0..d {
                        for c in r..d {
                            local[r * d + c] +=
                                scores[(i, r)] * scores[(j, c)] + scores[(j, r)] * scores[(i, c)];
                        }
                    }
                }
            }
            (local, pairs)
        })
        .reduce(
            || (vec![0.0_f64; dd], 0usize),
            |(mut acc, ap), (loc, lp)| {
                for k in 0..dd {
                    acc[k] += loc[k];
                }
                (acc, ap + lp)
            },
        );

    let scale = ((n - 1) as f64) / ((n - df_absorbed) as f64);
    let mut meat = Mat::<f64>::zeros(d, d);
    for r in 0..d {
        for c in r..d {
            meat[(r, c)] = meat_flat[r * d + c] * scale;
        }
    }
    symmetrize_upper(&mut meat);

    finalize_spatial_sandwich(meat, jacobian, n, active_pairs, enforce_psd)
}

fn validate_spatial_inputs(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    df_absorbed: usize,
) -> Result<(usize, usize), SpatialVceError> {
    let (n, d) = (scores.nrows(), scores.ncols());
    if n == 0 || d == 0 {
        return Err(SpatialVceError::EmptyScores);
    }
    if jacobian.nrows() != d || jacobian.ncols() != d {
        return Err(SpatialVceError::InvalidJacobianShape {
            d,
            rows: jacobian.nrows(),
            cols: jacobian.ncols(),
        });
    }
    if df_absorbed >= n {
        return Err(SpatialVceError::InvalidDof {
            df_absorbed,
            n_obs: n,
        });
    }
    Ok((n, d))
}

#[inline]
fn symmetrize_upper(m: &mut Mat<f64>) {
    let d = m.nrows();
    for r in 0..d {
        for c in (r + 1)..d {
            m[(c, r)] = m[(r, c)];
        }
    }
}

fn finalize_spatial_sandwich(
    meat: Mat<f64>,
    jacobian: MatRef<'_, f64>,
    n: usize,
    active_pairs: usize,
    enforce_psd: bool,
) -> Result<SpatialVceResult, SpatialVceError> {
    let d = meat.nrows();
    let (meat_clean, psd_adjusted, min_raw_eigenvalue) = enforce_psd_spatial(meat, enforce_psd)?;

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
                return Err(SpatialVceError::SingularJacobian);
            }
            vcov[(r, c)] = val;
        }
    }
    let se = (0..d).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect();
    Ok(SpatialVceResult {
        vcov,
        se,
        active_pairs,
        psd_adjusted,
        min_raw_eigenvalue,
    })
}

fn enforce_psd_spatial(
    meat: Mat<f64>,
    enforce_psd: bool,
) -> Result<(Mat<f64>, bool, f64), SpatialVceError> {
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
    symmetrize_upper(&mut out);
    Ok((out, true, min_eig))
}

impl From<SpatialVceError> for VceError {
    fn from(_: SpatialVceError) -> Self {
        VceError::SingularJacobian
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn conley_vce_zero_cutoff_matches_hc1_and_expands_under_spatial_shocks() {
        let n_grid = 8usize;
        let n = n_grid * n_grid;
        let mut rng = ChaCha8Rng::seed_from_u64(1999);

        let mut lat = Vec::with_capacity(n);
        let mut lon = Vec::with_capacity(n);
        let raw_noise: Vec<f64> = (0..n).map(|_| rng.gen_range(-1.2..1.2)).collect();
        for i in 0..n {
            lat.push(40.0 + ((i / n_grid) as f64) * 0.5);
            lon.push(-95.0 + ((i % n_grid) as f64) * 0.5);
        }

        let mut scores = Mat::<f64>::zeros(n, 1);
        for i in 0..n {
            let mut s = raw_noise[i];
            for j in 0..n {
                if i != j {
                    let dist = haversine_km(lat[i], lon[i], lat[j], lon[j]);
                    if dist <= 180.0 {
                        s += 0.45 * raw_noise[j];
                    }
                }
            }
            scores[(i, 0)] = s;
        }
        let mut jac = Mat::<f64>::zeros(1, 1);
        jac[(0, 0)] = -1.0;

        let hc1 = compute_conley_vce(
            scores.as_ref(),
            jac.as_ref(),
            &lat,
            &lon,
            None,
            &ConleyConfig {
                cutoff_km: 0.0,
                df_absorbed: 1,
                enforce_psd: true,
            },
        )
        .unwrap();
        let expected_hc1_var = {
            let ss: f64 = (0..n).map(|i| scores[(i, 0)].powi(2)).sum();
            (ss / ((n * n) as f64)) * ((n - 1) as f64) / ((n - 1) as f64)
        };
        assert_eq!(hc1.active_pairs, 0);
        assert!((hc1.vcov[(0, 0)] - expected_hc1_var).abs() < 1e-13);

        let conley = compute_conley_vce(
            scores.as_ref(),
            jac.as_ref(),
            &lat,
            &lon,
            None,
            &ConleyConfig {
                cutoff_km: 250.0,
                df_absorbed: 1,
                enforce_psd: true,
            },
        )
        .unwrap();
        assert!(conley.active_pairs > 50);
        assert!(
            conley.se[0] > 1.4 * hc1.se[0],
            "conley={}, hc1={}",
            conley.se[0],
            hc1.se[0]
        );
    }

    #[test]
    fn dyadic_vce_captures_shared_node_shocks_and_stays_psd() {
        let nodes = 8usize;
        let mut rng = ChaCha8Rng::seed_from_u64(2014);
        let node_shock: Vec<f64> = (0..nodes).map(|_| rng.gen_range(-1.4..1.4)).collect();

        let mut origin = Vec::new();
        let mut dest = Vec::new();
        let mut s_vals = Vec::new();
        for o in 0..nodes {
            for d_idx in 0..nodes {
                if o == d_idx {
                    continue;
                }
                origin.push(o as u32);
                dest.push(d_idx as u32);
                s_vals.push(node_shock[o] + node_shock[d_idx] + rng.gen_range(-0.3..0.3));
            }
        }
        let m = s_vals.len();
        let mut scores = Mat::<f64>::zeros(m, 1);
        for i in 0..m {
            scores[(i, 0)] = s_vals[i];
        }
        let mut jac = Mat::<f64>::zeros(1, 1);
        jac[(0, 0)] = -1.0;

        let dy =
            compute_dyadic_vce(scores.as_ref(), jac.as_ref(), &origin, &dest, 1, true).unwrap();
        let hc1_se = (s_vals.iter().map(|v| v * v).sum::<f64>()).sqrt() / (m as f64);
        assert!(dy.active_pairs > m);
        assert!(dy.se[0] > 2.0 * hc1_se);
    }
}

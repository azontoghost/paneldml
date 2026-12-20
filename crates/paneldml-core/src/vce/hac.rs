// crates/paneldml-core/src/vce/hac.rs
use faer::{linalg::solvers::SpSolver, Mat, MatRef, Side};
use rayon::prelude::*;
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HacError {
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
    #[error("absorbed degrees of freedom ({df_absorbed}) must be less than sample size ({n_obs})")]
    InvalidDof { df_absorbed: usize, n_obs: usize },
    #[error(
        "insufficient {axis} groups ({actual}); finite-sample HAC scaling requires at least 2"
    )]
    InsufficientGroups { axis: &'static str, actual: usize },
    #[error("jacobian matrix is singular or produced non-finite HAC covariance entries")]
    SingularJacobian,
    #[error("eigendecomposition failed during HAC PSD clamping")]
    EigenFailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelType {
    /// Bartlett (Newey-West) triangular kernel (q = 1): w(l, L) = 1 - l / (L + 1).
    Bartlett,
    /// Parzen kernel (q = 2): guaranteed positive semidefinite weights.
    Parzen,
}

impl KernelType {
    #[inline]
    pub fn weight(self, lag: usize, max_lag: usize) -> f64 {
        if lag == 0 {
            return 1.0;
        }
        if lag > max_lag {
            return 0.0;
        }
        let x = (lag as f64) / ((max_lag + 1) as f64);
        match self {
            KernelType::Bartlett => (1.0 - x).max(0.0),
            KernelType::Parzen => {
                if x <= 0.5 {
                    1.0 - 6.0 * x * x + 6.0 * x * x * x
                } else if x <= 1.0 {
                    let t = 1.0 - x;
                    2.0 * t * t * t
                } else {
                    0.0
                }
            }
        }
    }

    #[inline]
    fn order_q(self) -> usize {
        match self {
            KernelType::Bartlett => 1,
            KernelType::Parzen => 2,
        }
    }

    /// Exact Andrews (1991) / Newey-West (1994) optimal bandwidth constant c_k.
    #[inline]
    fn optimal_const(self) -> f64 {
        match self {
            KernelType::Bartlett => 1.144_714_242_553_331_9, // (3/2)^(1/3)
            KernelType::Parzen => 2.661_400_981_484_115,     // (72 / (151/280))^(1/5)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandwidthSelection {
    /// User-specified integer maximum lag truncation L >= 0.
    Fixed(usize),
    /// Standard Driscoll-Kraay / Hoechle rule of thumb: floor(4 * (T / 100)^(2/9)).
    RuleOfThumb,
    /// Andrews (1991) parametric AR(1) plug-in automatic bandwidth.
    AndrewsAr1,
    /// Newey & West (1994) nonparametric automatic bandwidth.
    NeweyWest94,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HacSmallSampleCorrection {
    /// Asymptotic variance (scaling = 1.0).
    None,
    /// Group-DOF scaling: (G / (G - 1)) * ((n - 1) / (n - df_absorbed)), matching `fixest` / `xtscc`
    /// and reducing identically to 1-way CGM time clustering for Driscoll-Kraay at lag 0.
    GroupDof,
}

#[derive(Debug, Clone)]
pub struct HacConfig {
    pub kernel: KernelType,
    pub bandwidth: BandwidthSelection,
    pub correction: HacSmallSampleCorrection,
    pub df_absorbed: usize,
    /// Clamp any negative finite-sample eigenvalues of the HAC meat matrix to zero.
    pub enforce_psd: bool,
}

impl Default for HacConfig {
    fn default() -> Self {
        Self {
            kernel: KernelType::Bartlett,
            bandwidth: BandwidthSelection::NeweyWest94,
            correction: HacSmallSampleCorrection::GroupDof,
            df_absorbed: 1,
            enforce_psd: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HacVceResult {
    pub vcov: Mat<f64>,
    pub se: Vec<f64>,
    /// Selected maximum calendar lag L.
    pub bandwidth: usize,
    /// Number of unique time periods (Driscoll-Kraay) or unique units (Panel Newey-West).
    pub n_groups: usize,
    pub psd_adjusted: bool,
    pub min_raw_eigenvalue: f64,
}

/// Computes calendar-aware Driscoll & Kraay (1998) Spatial Correlation Consistent (SCC)
/// covariance from orthogonal scores (n x d) and sample Jacobian (d x d).
///
/// Aggregates scores cross-sectionally within each calendar period `t`:
///   h_t = sum_{i: (i, t) in Omega} psi_{it}
/// and accumulates kernel-weighted autocovariances over exact calendar lags `t_b - t_a <= L`.
pub fn compute_driscoll_kraay_vce(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    time_id: &[u32],
    cfg: &HacConfig,
) -> Result<HacVceResult, HacError> {
    let (n, d) = validate_common_hac_inputs(scores, jacobian, cfg)?;
    if time_id.len() != n {
        return Err(HacError::LengthMismatch {
            field: "time_id",
            actual: time_id.len(),
            expected: n,
        });
    }

    // Cross-sectional score sums ordered strictly by calendar time via BTreeMap.
    let mut by_time: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for i in 0..n {
        let entry = by_time
            .entry(time_id[i])
            .or_insert_with(|| vec![0.0_f64; d]);
        for j in 0..d {
            entry[j] += scores[(i, j)];
        }
    }
    let series: Vec<(u32, Vec<f64>)> = by_time.into_iter().collect();
    let n_times = series.len();
    if cfg.correction == HacSmallSampleCorrection::GroupDof && n_times < 2 {
        return Err(HacError::InsufficientGroups {
            axis: "time",
            actual: n_times,
        });
    }

    let max_lag = select_bandwidth_single_series(&series, d, cfg.kernel, cfg.bandwidth);

    // Accumulate Gamma_0 + sum_{l=1..=L} w(l, L) * (Gamma_l + Gamma_l^T) using exact calendar lags.
    let mut meat = Mat::<f64>::zeros(d, d);
    for a in 0..n_times {
        let (ta, ref ha) = series[a];
        // Lag 0
        for r in 0..d {
            for c in r..d {
                meat[(r, c)] += ha[r] * ha[c];
            }
        }
        // Positive calendar lags 1 <= t_b - t_a <= max_lag
        if max_lag > 0 {
            for b in (a + 1)..n_times {
                let lag = (series[b].0 - ta) as usize;
                if lag > max_lag {
                    break; // series is sorted by calendar time
                }
                let w = cfg.kernel.weight(lag, max_lag);
                if w == 0.0 {
                    continue;
                }
                let hb = &series[b].1;
                for r in 0..d {
                    for c in r..d {
                        meat[(r, c)] += w * (ha[r] * hb[c] + hb[r] * ha[c]);
                    }
                }
            }
        }
    }
    symmetrize_from_upper(&mut meat);

    let scale = hac_scale_factor(n, n_times, cfg);
    finalize_hac_sandwich(meat, jacobian, n, scale, max_lag, n_times, cfg.enforce_psd)
}

/// Computes calendar-aware Panel Newey & West (1987) HAC covariance from orthogonal scores (n x d)
/// and sample Jacobian (d x d), summing within-unit kernel-weighted autocovariances across units.
pub fn compute_panel_newey_west_vce(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    unit_id: &[u32],
    time_id: &[u32],
    cfg: &HacConfig,
) -> Result<HacVceResult, HacError> {
    let (n, d) = validate_common_hac_inputs(scores, jacobian, cfg)?;
    if unit_id.len() != n {
        return Err(HacError::LengthMismatch {
            field: "unit_id",
            actual: unit_id.len(),
            expected: n,
        });
    }
    if time_id.len() != n {
        return Err(HacError::LengthMismatch {
            field: "time_id",
            actual: time_id.len(),
            expected: n,
        });
    }

    // Group observations by unit, ordered internally by calendar time (merging any duplicate (u, t)).
    let mut by_unit: BTreeMap<u32, BTreeMap<u32, Vec<f64>>> = BTreeMap::new();
    for i in 0..n {
        let unit_map = by_unit.entry(unit_id[i]).or_default();
        let entry = unit_map
            .entry(time_id[i])
            .or_insert_with(|| vec![0.0_f64; d]);
        for j in 0..d {
            entry[j] += scores[(i, j)];
        }
    }

    let unit_series: Vec<Vec<(u32, Vec<f64>)>> = by_unit
        .into_values()
        .map(|tm| tm.into_iter().collect())
        .collect();
    let n_units = unit_series.len();
    if cfg.correction == HacSmallSampleCorrection::GroupDof && n_units < 2 {
        return Err(HacError::InsufficientGroups {
            axis: "unit",
            actual: n_units,
        });
    }

    let max_lag = select_bandwidth_panel_series(&unit_series, d, cfg.kernel, cfg.bandwidth);

    // Parallelize within-unit HAC meat accumulation across units.
    let meat_upper: Vec<f64> = unit_series
        .par_iter()
        .map(|series| {
            let mut local = vec![0.0_f64; d * d];
            let t_len = series.len();
            for a in 0..t_len {
                let (ta, ref sa) = series[a];
                for r in 0..d {
                    for c in r..d {
                        local[r * d + c] += sa[r] * sa[c];
                    }
                }
                if max_lag > 0 {
                    for b in (a + 1)..t_len {
                        let lag = (series[b].0 - ta) as usize;
                        if lag > max_lag {
                            break;
                        }
                        let w = cfg.kernel.weight(lag, max_lag);
                        if w == 0.0 {
                            continue;
                        }
                        let sb = &series[b].1;
                        for r in 0..d {
                            for c in r..d {
                                local[r * d + c] += w * (sa[r] * sb[c] + sb[r] * sa[c]);
                            }
                        }
                    }
                }
            }
            local
        })
        .reduce(
            || vec![0.0_f64; d * d],
            |mut acc, item| {
                for k in 0..acc.len() {
                    acc[k] += item[k];
                }
                acc
            },
        );

    let mut meat = Mat::<f64>::zeros(d, d);
    for r in 0..d {
        for c in r..d {
            meat[(r, c)] = meat_upper[r * d + c];
        }
    }
    symmetrize_from_upper(&mut meat);

    let scale = hac_scale_factor(n, n_units, cfg);
    finalize_hac_sandwich(meat, jacobian, n, scale, max_lag, n_units, cfg.enforce_psd)
}

// ---------------------------------------------------------------------------
// Automatic Calendar-Aware Bandwidth Selectors (Andrews 1991 & Newey-West 1994)
// ---------------------------------------------------------------------------

fn select_bandwidth_single_series(
    series: &[(u32, Vec<f64>)],
    d: usize,
    kernel: KernelType,
    sel: BandwidthSelection,
) -> usize {
    let t_len = series.len();
    if t_len <= 1 {
        return 0;
    }
    let max_possible = calendar_span(series).min(t_len - 1);

    match sel {
        BandwidthSelection::Fixed(l) => l.min(max_possible),
        BandwidthSelection::RuleOfThumb => rule_of_thumb_lag(t_len).min(max_possible),
        BandwidthSelection::AndrewsAr1 => {
            andrews_ar1_bandwidth(std::slice::from_ref(&series.to_vec()), d, t_len, kernel)
                .min(max_possible)
        }
        BandwidthSelection::NeweyWest94 => {
            newey_west_94_bandwidth(std::slice::from_ref(&series.to_vec()), t_len, kernel)
                .min(max_possible)
        }
    }
}

fn select_bandwidth_panel_series(
    unit_series: &[Vec<(u32, Vec<f64>)>],
    d: usize,
    kernel: KernelType,
    sel: BandwidthSelection,
) -> usize {
    let max_span = unit_series
        .iter()
        .map(|s| calendar_span(s))
        .max()
        .unwrap_or(0);
    let avg_t = ((unit_series.iter().map(|s| s.len()).sum::<usize>() as f64)
        / (unit_series.len().max(1) as f64))
        .round() as usize;
    if max_span == 0 || avg_t <= 1 {
        return 0;
    }
    let max_possible = max_span.min(avg_t.saturating_sub(1).max(1));

    match sel {
        BandwidthSelection::Fixed(l) => l.min(max_span),
        BandwidthSelection::RuleOfThumb => rule_of_thumb_lag(avg_t).min(max_possible),
        BandwidthSelection::AndrewsAr1 => {
            andrews_ar1_bandwidth(unit_series, d, avg_t, kernel).min(max_possible)
        }
        BandwidthSelection::NeweyWest94 => {
            newey_west_94_bandwidth(unit_series, avg_t, kernel).min(max_possible)
        }
    }
}

#[inline]
fn calendar_span(series: &[(u32, Vec<f64>)]) -> usize {
    match (series.first(), series.last()) {
        (Some(a), Some(b)) => (b.0 - a.0) as usize,
        _ => 0,
    }
}

#[inline]
fn rule_of_thumb_lag(t_eff: usize) -> usize {
    (4.0 * ((t_eff as f64) / 100.0).powf(2.0 / 9.0)).floor() as usize
}

/// Andrews (1991) parametric AR(1) automatic plug-in bandwidth across exact consecutive calendar pairs.
fn andrews_ar1_bandwidth(
    groups: &[Vec<(u32, Vec<f64>)>],
    d: usize,
    t_eff: usize,
    kernel: KernelType,
) -> usize {
    let mut num_alpha = 0.0_f64;
    let mut den_alpha = 0.0_f64;

    for j in 0..d {
        let mut s_xy = 0.0_f64;
        let mut s_xx = 0.0_f64;
        let mut pairs = 0usize;

        for series in groups {
            for idx in 1..series.len() {
                if series[idx].0 == series[idx - 1].0 + 1 {
                    let prev = series[idx - 1].1[j];
                    let curr = series[idx].1[j];
                    s_xy += prev * curr;
                    s_xx += prev * prev;
                    pairs += 1;
                }
            }
        }
        if pairs < 2 || s_xx <= 1e-15 {
            continue;
        }
        let rho = (s_xy / s_xx).clamp(-0.97, 0.97);

        let mut sse = 0.0_f64;
        for series in groups {
            for idx in 1..series.len() {
                if series[idx].0 == series[idx - 1].0 + 1 {
                    let err = series[idx].1[j] - rho * series[idx - 1].1[j];
                    sse += err * err;
                }
            }
        }
        let sigma2 = sse / (pairs as f64);
        let sigma4 = sigma2 * sigma2;
        let one_m = 1.0 - rho;
        let one_p = 1.0 + rho;

        match kernel {
            KernelType::Bartlett => {
                num_alpha += (4.0 * rho * rho * sigma4) / (one_m.powi(6) * one_p * one_p);
                den_alpha += sigma4 / one_m.powi(4);
            }
            KernelType::Parzen => {
                num_alpha += (4.0 * rho * rho * sigma4) / one_m.powi(8);
                den_alpha += sigma4 / one_m.powi(4);
            }
        }
    }

    if den_alpha <= 1e-30 || num_alpha <= 0.0 {
        return 0;
    }
    let alpha_hat = num_alpha / den_alpha;
    let q = kernel.order_q();
    let exp = 1.0 / ((2 * q + 1) as f64);
    let bw = kernel.optimal_const() * (alpha_hat * (t_eff as f64)).powf(exp);
    if bw.is_finite() && bw > 0.0 {
        bw.floor() as usize
    } else {
        0
    }
}

/// Newey & West (1994) nonparametric automatic bandwidth using equal-weight linear score sums.
fn newey_west_94_bandwidth(
    groups: &[Vec<(u32, Vec<f64>)>],
    t_eff: usize,
    kernel: KernelType,
) -> usize {
    let q = kernel.order_q();
    let m_rate = match kernel {
        KernelType::Bartlett => 2.0 / 9.0,
        KernelType::Parzen => 4.0 / 25.0,
    };
    let m_lag = ((4.0 * ((t_eff as f64) / 100.0).powf(m_rate)).floor() as usize).max(1);

    let mut gamma = vec![0.0_f64; m_lag + 1];
    let mut total_obs = 0usize;

    for series in groups {
        let len = series.len();
        total_obs += len;
        let scalar: Vec<f64> = series.iter().map(|(_, v)| v.iter().sum::<f64>()).collect();
        for a in 0..len {
            let ta = series[a].0;
            gamma[0] += scalar[a] * scalar[a];
            for b in (a + 1)..len {
                let lag = (series[b].0 - ta) as usize;
                if lag > m_lag {
                    break;
                }
                gamma[lag] += scalar[a] * scalar[b];
            }
        }
    }
    if total_obs == 0 {
        return 0;
    }
    let inv_n = 1.0 / (total_obs as f64);
    for g in &mut gamma {
        *g *= inv_n;
    }

    let mut s0 = gamma[0];
    let mut sq = 0.0_f64;
    for l in 1..=m_lag {
        s0 += 2.0 * gamma[l];
        sq += 2.0 * (l as f64).powi(q as i32) * gamma[l];
    }

    if s0.abs() <= 1e-15 {
        return 0;
    }
    let alpha_hat = (sq / s0).powi(2);
    let exp = 1.0 / ((2 * q + 1) as f64);
    let bw = kernel.optimal_const() * (alpha_hat * (t_eff as f64)).powf(exp);
    if bw.is_finite() && bw > 0.0 {
        bw.floor() as usize
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// Validation, Spectral PSD Clamping & Sandwich Assembly
// ---------------------------------------------------------------------------

fn validate_common_hac_inputs(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    cfg: &HacConfig,
) -> Result<(usize, usize), HacError> {
    let (n, d) = (scores.nrows(), scores.ncols());
    if n == 0 || d == 0 {
        return Err(HacError::EmptyScores);
    }
    if jacobian.nrows() != d || jacobian.ncols() != d {
        return Err(HacError::InvalidJacobianShape {
            d,
            rows: jacobian.nrows(),
            cols: jacobian.ncols(),
        });
    }
    if cfg.df_absorbed >= n {
        return Err(HacError::InvalidDof {
            df_absorbed: cfg.df_absorbed,
            n_obs: n,
        });
    }
    Ok((n, d))
}

#[inline]
fn hac_scale_factor(n: usize, n_groups: usize, cfg: &HacConfig) -> f64 {
    match cfg.correction {
        HacSmallSampleCorrection::None => 1.0,
        HacSmallSampleCorrection::GroupDof => {
            let g_f = (n_groups as f64) / ((n_groups - 1) as f64);
            let dof_f = ((n - 1) as f64) / ((n - cfg.df_absorbed) as f64);
            g_f * dof_f
        }
    }
}

#[inline]
fn symmetrize_from_upper(m: &mut Mat<f64>) {
    let d = m.nrows();
    for r in 0..d {
        for c in (r + 1)..d {
            m[(c, r)] = m[(r, c)];
        }
    }
}

fn finalize_hac_sandwich(
    mut meat: Mat<f64>,
    jacobian: MatRef<'_, f64>,
    n: usize,
    scale: f64,
    bandwidth: usize,
    n_groups: usize,
    enforce_psd: bool,
) -> Result<HacVceResult, HacError> {
    let d = meat.nrows();
    for r in 0..d {
        for c in 0..d {
            meat[(r, c)] *= scale;
        }
    }

    let (meat_clean, psd_adjusted, min_raw_eigenvalue) = enforce_psd_hac(meat, enforce_psd)?;

    // V = (1 / n^2) * J^{-1} * B * J^{-T}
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
                return Err(HacError::SingularJacobian);
            }
            vcov[(r, c)] = val;
        }
    }
    let se = (0..d).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect();

    Ok(HacVceResult {
        vcov,
        se,
        bandwidth,
        n_groups,
        psd_adjusted,
        min_raw_eigenvalue,
    })
}

fn enforce_psd_hac(meat: Mat<f64>, enforce_psd: bool) -> Result<(Mat<f64>, bool, f64), HacError> {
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
    symmetrize_from_upper(&mut out);
    Ok((out, true, min_eig))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vce::cluster::{compute_cgm_vce, CgmConfig, SmallSampleCorrection};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn driscoll_kraay_lag0_matches_one_way_time_cgm_to_machine_precision() {
        let (n_u, n_t, d) = (25usize, 14usize, 2usize);
        let n = n_u * n_t;
        let mut rng = ChaCha8Rng::seed_from_u64(2026);

        let t: Vec<u32> = (0..n).map(|i| (2000 + (i % n_t)) as u32).collect();
        let mut scores = Mat::<f64>::zeros(n, d);
        for i in 0..n {
            scores[(i, 0)] = rng.gen_range(-1.5..1.5);
            scores[(i, 1)] = rng.gen_range(-1.5..1.5);
        }
        let mut jac = Mat::<f64>::zeros(d, d);
        jac[(0, 0)] = -1.3;
        jac[(1, 1)] = -0.8;
        jac[(0, 1)] = 0.2;

        let dk_cfg = HacConfig {
            kernel: KernelType::Bartlett,
            bandwidth: BandwidthSelection::Fixed(0),
            correction: HacSmallSampleCorrection::GroupDof,
            df_absorbed: 2,
            enforce_psd: true,
        };
        let cgm_cfg = CgmConfig {
            correction: SmallSampleCorrection::PerTerm,
            df_absorbed: 2,
            enforce_psd: true,
        };

        let dk = compute_driscoll_kraay_vce(scores.as_ref(), jac.as_ref(), &t, &dk_cfg).unwrap();
        let cgm = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&t], &cgm_cfg).unwrap();

        assert_eq!(dk.bandwidth, 0);
        assert_eq!(dk.n_groups, n_t);
        for r in 0..d {
            for c in 0..d {
                assert!(
                    (dk.vcov[(r, c)] - cgm.vcov[(r, c)]).abs() < 1e-12,
                    "DK lag-0 vs time CGM mismatch at ({r},{c})"
                );
            }
        }
    }

    #[test]
    fn calendar_gap_awareness_distinguishes_calendar_lag_from_row_adjacency() {
        // Two periods separated by a 5-year calendar gap (2000 and 2005).
        // With max_lag = 2, the cross-covariance must receive weight 0 (unlike naive index lag 1).
        let t = [2000u32, 2005u32, 2000u32, 2005u32];
        let u = [0u32, 0u32, 1u32, 1u32];
        let mut scores = Mat::<f64>::zeros(4, 1);
        for i in 0..4 {
            scores[(i, 0)] = 1.0;
        }
        let mut jac = Mat::<f64>::zeros(1, 1);
        jac[(0, 0)] = -1.0;

        let cfg_gap = HacConfig {
            kernel: KernelType::Bartlett,
            bandwidth: BandwidthSelection::Fixed(2),
            correction: HacSmallSampleCorrection::None,
            df_absorbed: 0,
            enforce_psd: true,
        };
        let cfg_lag0 = HacConfig {
            bandwidth: BandwidthSelection::Fixed(0),
            ..cfg_gap.clone()
        };

        let dk_gap =
            compute_driscoll_kraay_vce(scores.as_ref(), jac.as_ref(), &t, &cfg_gap).unwrap();
        let dk_0 =
            compute_driscoll_kraay_vce(scores.as_ref(), jac.as_ref(), &t, &cfg_lag0).unwrap();
        assert!((dk_gap.vcov[(0, 0)] - dk_0.vcov[(0, 0)]).abs() < 1e-14);

        let nw_gap =
            compute_panel_newey_west_vce(scores.as_ref(), jac.as_ref(), &u, &t, &cfg_gap).unwrap();
        let nw_0 =
            compute_panel_newey_west_vce(scores.as_ref(), jac.as_ref(), &u, &t, &cfg_lag0).unwrap();
        assert!((nw_gap.vcov[(0, 0)] - nw_0.vcov[(0, 0)]).abs() < 1e-14);
    }

    #[test]
    fn auto_bandwidth_selectors_expand_under_ar1_serial_correlation() {
        let (n_u, n_t) = (30usize, 50usize);
        let n = n_u * n_t;
        let mut rng = ChaCha8Rng::seed_from_u64(777);

        let u: Vec<u32> = (0..n).map(|i| (i / n_t) as u32).collect();
        let t: Vec<u32> = (0..n).map(|i| (i % n_t) as u32).collect();

        // Persistent AR(1) common shock (rho = 0.85) induces strong positive autocovariance.
        let mut common = vec![0.0_f64; n_t];
        for k in 0..n_t {
            let prev = if k > 0 { common[k - 1] } else { 0.0 };
            common[k] = 0.85 * prev + rng.gen_range(-1.0..1.0);
        }

        let mut scores = Mat::<f64>::zeros(n, 1);
        for i in 0..n {
            scores[(i, 0)] = common[t[i] as usize] + rng.gen_range(-0.2..0.2);
        }
        let mut jac = Mat::<f64>::zeros(1, 1);
        jac[(0, 0)] = -1.0;

        let dk_lag0 = compute_driscoll_kraay_vce(
            scores.as_ref(),
            jac.as_ref(),
            &t,
            &HacConfig {
                bandwidth: BandwidthSelection::Fixed(0),
                ..Default::default()
            },
        )
        .unwrap();

        for (kernel, sel) in [
            (KernelType::Bartlett, BandwidthSelection::AndrewsAr1),
            (KernelType::Parzen, BandwidthSelection::AndrewsAr1),
            (KernelType::Bartlett, BandwidthSelection::NeweyWest94),
            (KernelType::Parzen, BandwidthSelection::NeweyWest94),
        ] {
            let dk = compute_driscoll_kraay_vce(
                scores.as_ref(),
                jac.as_ref(),
                &t,
                &HacConfig {
                    kernel,
                    bandwidth: sel,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(
                dk.bandwidth >= 3,
                "{kernel:?}/{sel:?} chose too small lag {}",
                dk.bandwidth
            );
            assert!(
                dk.se[0] > 1.5 * dk_lag0.se[0],
                "HAC SE ({}) should substantially exceed lag-0 SE ({}) under rho=0.85",
                dk.se[0],
                dk_lag0.se[0]
            );

            let nw = compute_panel_newey_west_vce(
                scores.as_ref(),
                jac.as_ref(),
                &u,
                &t,
                &HacConfig {
                    kernel,
                    bandwidth: sel,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(nw.bandwidth >= 3);
            assert!(nw.se[0] > 0.0 && nw.se[0].is_finite());
        }
    }
}

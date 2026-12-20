// crates/paneldml-core/src/sensitivity.rs
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, VceError};
use faer::Mat;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SensitivityError {
    #[error("input length mismatch ({field}): expected {expected}, got {actual}")]
    LengthMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("OVB sensitivity requires at least 4 observations, got {actual}")]
    TooFewObservations { actual: usize },
    #[error("non-finite value encountered in '{field}' at row {row}")]
    NonFiniteValue { field: &'static str, row: usize },
    #[error("sensitivity parameter '{param}' must lie in [0, 1), got {value}")]
    InvalidR2 { param: &'static str, value: f64 },
    #[error("significance level alpha must lie strictly in (0, 1), got {0}")]
    InvalidAlpha(f64),
    #[error("benchmark multiplier '{param}' must be finite and non-negative, got {value}")]
    InvalidMultiplier { param: &'static str, value: f64 },
    #[error("degenerate orthogonalized treatment variance (mean(d_tilde^2) = {d2:.3e})")]
    DegenerateTreatmentVariance { d2: f64 },
    #[error("clustered VCE failed during sensitivity estimation: {0}")]
    Vce(#[from] VceError),
}

#[derive(Debug, Clone)]
pub struct SensitivityConfig {
    pub r2_y: f64,
    pub r2_d: f64,
    pub theta_null: f64,
    pub alpha: f64,
    pub vce: CgmConfig,
}

impl Default for SensitivityConfig {
    fn default() -> Self {
        Self {
            r2_y: 0.05,
            r2_d: 0.05,
            theta_null: 0.0,
            alpha: 0.05,
            vce: CgmConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SensitivityResult {
    pub theta_short: f64,
    pub se_short: f64,
    pub sensitivity_scale: f64,
    pub max_bias: f64,
    pub bound_lower: f64,
    pub bound_upper: f64,
    pub se_lower: f64,
    pub se_upper: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub robustness_value: f64,
    pub robustness_value_alpha: f64,
}

#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    pub sensitivity: SensitivityResult,
    pub bench_r2_y: f64,
    pub bench_r2_d: f64,
    pub calibrated_r2_y: f64,
    pub calibrated_r2_d: f64,
}

#[derive(Debug, Clone)]
pub struct ContourPoint {
    pub r2_y: f64,
    pub r2_d: f64,
    pub max_bias: f64,
    pub bound_lower: f64,
    pub bound_upper: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

/// Closed-form Robustness Value RV solving `S * r / sqrt(1 - r) = |theta_s - null_value|`.
pub fn robustness_value(theta_s: f64, sensitivity_scale: f64, null_value: f64) -> f64 {
    let gap = (theta_s - null_value).abs();
    if gap <= 0.0 || sensitivity_scale <= 0.0 {
        return 0.0;
    }
    let a = (gap / sensitivity_scale).powi(2);
    0.5 * (-a + (a * a + 4.0 * a).sqrt())
}

/// Computes Chernozhukov et al. (2022) Theorem 3 OVB bounds with multi-way CGM clustered SEs.
pub fn compute_ovb_sensitivity(
    y_tilde: &[f64],
    d_tilde: &[f64],
    clusters: &[&[u32]],
    cfg: &SensitivityConfig,
) -> Result<SensitivityResult, SensitivityError> {
    let (theta_short, d2_mean, sigma2, s_hat, eps) = validate_and_fit_short(y_tilde, d_tilde, cfg)?;
    let n = y_tilde.len();
    let z = normal_inv_cdf(1.0 - cfg.alpha / 2.0);

    let (phi_theta, psi_s2) = build_influence_components(d_tilde, &eps, d2_mean, sigma2);
    let eval = evaluate_bounds_at_r2(
        theta_short,
        s_hat,
        &phi_theta,
        &psi_s2,
        clusters,
        &cfg.vce,
        cfg.r2_y,
        cfg.r2_d,
        z,
        n,
    )?;

    let rv = robustness_value(theta_short, s_hat, cfg.theta_null);
    let rv_alpha =
        solve_rv_alpha_bisection(theta_short, s_hat, &phi_theta, &psi_s2, clusters, cfg, z, n)?;

    Ok(SensitivityResult {
        theta_short,
        se_short: eval.se_short,
        sensitivity_scale: s_hat,
        max_bias: eval.max_bias,
        bound_lower: eval.bound_lower,
        bound_upper: eval.bound_upper,
        se_lower: eval.se_lower,
        se_upper: eval.se_upper,
        ci_lower: eval.ci_lower,
        ci_upper: eval.ci_upper,
        robustness_value: rv,
        robustness_value_alpha: rv_alpha,
    })
}

/// Benchmarks unobserved confounding from restricted-model residuals (`mult_y`, `mult_d`)
/// using partial R^2 increases relative to the full specification.
#[allow(clippy::too_many_arguments)]
pub fn benchmark_from_restricted_residuals(
    y_tilde_full: &[f64],
    d_tilde_full: &[f64],
    y_tilde_rest: &[f64],
    d_tilde_rest: &[f64],
    clusters: &[&[u32]],
    mult_y: f64,
    mult_d: f64,
    base_cfg: &SensitivityConfig,
) -> Result<BenchmarkResult, SensitivityError> {
    let n = y_tilde_full.len();
    if d_tilde_full.len() != n {
        return Err(SensitivityError::LengthMismatch {
            field: "d_tilde_full",
            expected: n,
            actual: d_tilde_full.len(),
        });
    }
    if y_tilde_rest.len() != n {
        return Err(SensitivityError::LengthMismatch {
            field: "y_tilde_rest",
            expected: n,
            actual: y_tilde_rest.len(),
        });
    }
    if d_tilde_rest.len() != n {
        return Err(SensitivityError::LengthMismatch {
            field: "d_tilde_rest",
            expected: n,
            actual: d_tilde_rest.len(),
        });
    }
    if !mult_y.is_finite() || mult_y < 0.0 {
        return Err(SensitivityError::InvalidMultiplier {
            param: "mult_y",
            value: mult_y,
        });
    }
    if !mult_d.is_finite() || mult_d < 0.0 {
        return Err(SensitivityError::InvalidMultiplier {
            param: "mult_d",
            value: mult_d,
        });
    }

    let (_, _, sigma2_full, _, _) = validate_and_fit_short(y_tilde_full, d_tilde_full, base_cfg)?;
    let (_, d2_rest, sigma2_rest, _, _) =
        validate_and_fit_short(y_tilde_rest, d_tilde_rest, base_cfg)?;
    let d2_full = d_tilde_full.iter().map(|&d| d * d).sum::<f64>() / (n as f64);

    let bench_r2_y = (1.0 - sigma2_full / sigma2_rest.max(1e-12)).clamp(0.0, 0.99);
    let bench_r2_d = (1.0 - d2_full / d2_rest.max(1e-12)).clamp(0.0, 0.99);
    let calibrated_r2_y = (mult_y * bench_r2_y).clamp(0.0, 0.99);
    let calibrated_r2_d = (mult_d * bench_r2_d).clamp(0.0, 0.99);

    let cal_cfg = SensitivityConfig {
        r2_y: calibrated_r2_y,
        r2_d: calibrated_r2_d,
        ..base_cfg.clone()
    };
    let sensitivity = compute_ovb_sensitivity(y_tilde_full, d_tilde_full, clusters, &cal_cfg)?;

    Ok(BenchmarkResult {
        sensitivity,
        bench_r2_y,
        bench_r2_d,
        calibrated_r2_y,
        calibrated_r2_d,
    })
}

/// Evaluates OVB bounds and confidence limits over the Cartesian product `grid_y x grid_d`.
pub fn sensitivity_contour_grid(
    y_tilde: &[f64],
    d_tilde: &[f64],
    clusters: &[&[u32]],
    grid_y: &[f64],
    grid_d: &[f64],
    base_cfg: &SensitivityConfig,
) -> Result<Vec<ContourPoint>, SensitivityError> {
    let (theta_short, d2_mean, sigma2, s_hat, eps) =
        validate_and_fit_short(y_tilde, d_tilde, base_cfg)?;
    let n = y_tilde.len();
    let z = normal_inv_cdf(1.0 - base_cfg.alpha / 2.0);
    let (phi_theta, psi_s2) = build_influence_components(d_tilde, &eps, d2_mean, sigma2);

    let mut out = Vec::with_capacity(grid_y.len() * grid_d.len());
    for &ry in grid_y {
        if !ry.is_finite() || !(0.0..1.0).contains(&ry) {
            return Err(SensitivityError::InvalidR2 {
                param: "grid_y",
                value: ry,
            });
        }
        for &rd in grid_d {
            if !rd.is_finite() || !(0.0..1.0).contains(&rd) {
                return Err(SensitivityError::InvalidR2 {
                    param: "grid_d",
                    value: rd,
                });
            }
            let eval = evaluate_bounds_at_r2(
                theta_short,
                s_hat,
                &phi_theta,
                &psi_s2,
                clusters,
                &base_cfg.vce,
                ry,
                rd,
                z,
                n,
            )?;
            out.push(ContourPoint {
                r2_y: ry,
                r2_d: rd,
                max_bias: eval.max_bias,
                bound_lower: eval.bound_lower,
                bound_upper: eval.bound_upper,
                ci_lower: eval.ci_lower,
                ci_upper: eval.ci_upper,
            });
        }
    }
    Ok(out)
}

struct BoundEval {
    se_short: f64,
    max_bias: f64,
    bound_lower: f64,
    bound_upper: f64,
    se_lower: f64,
    se_upper: f64,
    ci_lower: f64,
    ci_upper: f64,
}

fn validate_and_fit_short(
    y_tilde: &[f64],
    d_tilde: &[f64],
    cfg: &SensitivityConfig,
) -> Result<(f64, f64, f64, f64, Vec<f64>), SensitivityError> {
    let n = y_tilde.len();
    if d_tilde.len() != n {
        return Err(SensitivityError::LengthMismatch {
            field: "d_tilde",
            expected: n,
            actual: d_tilde.len(),
        });
    }
    if n < 4 {
        return Err(SensitivityError::TooFewObservations { actual: n });
    }
    if !cfg.r2_y.is_finite() || cfg.r2_y < 0.0 || cfg.r2_y >= 1.0 {
        return Err(SensitivityError::InvalidR2 {
            param: "r2_y",
            value: cfg.r2_y,
        });
    }
    if !cfg.r2_d.is_finite() || cfg.r2_d < 0.0 || cfg.r2_d >= 1.0 {
        return Err(SensitivityError::InvalidR2 {
            param: "r2_d",
            value: cfg.r2_d,
        });
    }
    if !cfg.alpha.is_finite() || cfg.alpha <= 0.0 || cfg.alpha >= 1.0 {
        return Err(SensitivityError::InvalidAlpha(cfg.alpha));
    }

    let mut d2_sum = 0.0_f64;
    let mut yd_sum = 0.0_f64;
    for i in 0..n {
        let yi = y_tilde[i];
        let di = d_tilde[i];
        if !yi.is_finite() {
            return Err(SensitivityError::NonFiniteValue {
                field: "y_tilde",
                row: i,
            });
        }
        if !di.is_finite() {
            return Err(SensitivityError::NonFiniteValue {
                field: "d_tilde",
                row: i,
            });
        }
        d2_sum += di * di;
        yd_sum += yi * di;
    }

    let d2_mean = d2_sum / (n as f64);
    if !d2_mean.is_finite() || d2_mean <= 1e-15 {
        return Err(SensitivityError::DegenerateTreatmentVariance { d2: d2_mean });
    }

    let theta_short = yd_sum / d2_sum;
    let mut eps = Vec::with_capacity(n);
    let mut eps2_sum = 0.0_f64;
    for i in 0..n {
        let e = y_tilde[i] - theta_short * d_tilde[i];
        eps2_sum += e * e;
        eps.push(e);
    }
    let sigma2 = eps2_sum / (n as f64);
    let s_hat = (sigma2 / d2_mean).sqrt();
    Ok((theta_short, d2_mean, sigma2, s_hat, eps))
}

fn build_influence_components(
    d_tilde: &[f64],
    eps: &[f64],
    d2_mean: f64,
    sigma2: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = d_tilde.len();
    let mut phi_theta = Vec::with_capacity(n);
    let mut psi_s2 = Vec::with_capacity(n);
    for i in 0..n {
        phi_theta.push((d_tilde[i] * eps[i]) / d2_mean);
        let s2_term = (eps[i] * eps[i] - sigma2) / d2_mean
            - (sigma2 / (d2_mean * d2_mean)) * (d_tilde[i] * d_tilde[i] - d2_mean);
        psi_s2.push(s2_term);
    }
    (phi_theta, psi_s2)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_bounds_at_r2(
    theta_short: f64,
    s_hat: f64,
    phi_theta: &[f64],
    psi_s2: &[f64],
    clusters: &[&[u32]],
    vce_cfg: &CgmConfig,
    r2_y: f64,
    r2_d: f64,
    z: f64,
    n: usize,
) -> Result<BoundEval, SensitivityError> {
    let rho = ((r2_y * r2_d) / (1.0 - r2_d)).sqrt();
    let max_bias = rho * s_hat;
    let bound_lower = theta_short - max_bias;
    let bound_upper = theta_short + max_bias;

    let scale_adj = if s_hat > 1e-12 {
        0.5 * (rho / s_hat)
    } else {
        0.0
    };
    let mut scores = Mat::<f64>::zeros(n, 3);
    for i in 0..n {
        let adj = scale_adj * psi_s2[i];
        scores[(i, 0)] = phi_theta[i];
        scores[(i, 1)] = phi_theta[i] - adj;
        scores[(i, 2)] = phi_theta[i] + adj;
    }

    let eye = Mat::<f64>::identity(3, 3);
    let vce = compute_cgm_vce(scores.as_ref(), eye.as_ref(), clusters, vce_cfg)?;
    let se_short = vce.se[0];
    let se_lower = vce.se[1];
    let se_upper = vce.se[2];

    Ok(BoundEval {
        se_short,
        max_bias,
        bound_lower,
        bound_upper,
        se_lower,
        se_upper,
        ci_lower: bound_lower - z * se_lower,
        ci_upper: bound_upper + z * se_upper,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_rv_alpha_bisection(
    theta_short: f64,
    s_hat: f64,
    phi_theta: &[f64],
    psi_s2: &[f64],
    clusters: &[&[u32]],
    cfg: &SensitivityConfig,
    z: f64,
    n: usize,
) -> Result<f64, SensitivityError> {
    let base = evaluate_bounds_at_r2(
        theta_short,
        s_hat,
        phi_theta,
        psi_s2,
        clusters,
        &cfg.vce,
        0.0,
        0.0,
        z,
        n,
    )?;
    if cfg.theta_null >= base.ci_lower && cfg.theta_null <= base.ci_upper {
        return Ok(0.0);
    }

    let mut lo = 0.0_f64;
    let mut hi = 0.9999_f64;
    let hi_eval = evaluate_bounds_at_r2(
        theta_short,
        s_hat,
        phi_theta,
        psi_s2,
        clusters,
        &cfg.vce,
        hi,
        hi,
        z,
        n,
    )?;
    if !(cfg.theta_null >= hi_eval.ci_lower && cfg.theta_null <= hi_eval.ci_upper) {
        return Ok(1.0);
    }

    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let ev = evaluate_bounds_at_r2(
            theta_short,
            s_hat,
            phi_theta,
            psi_s2,
            clusters,
            &cfg.vce,
            mid,
            mid,
            z,
            n,
        )?;
        let covers_null = cfg.theta_null >= ev.ci_lower && cfg.theta_null <= ev.ci_upper;
        if covers_null {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Acklam's inverse normal CDF approximation (maximum relative error < 1.15e-9).
fn normal_inv_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn zero_confounding_collapses_bounds_and_rv_satisfies_closed_form_identity() {
        let mut rng = ChaCha8Rng::seed_from_u64(101);
        let n = 400usize;
        let mut y_tilde = Vec::with_capacity(n);
        let mut d_tilde = Vec::with_capacity(n);
        let mut unit = Vec::with_capacity(n);
        for i in 0..n {
            let d = rng.gen_range(-1.5..1.5);
            let y = 1.8 * d + rng.gen_range(-0.6..0.6);
            d_tilde.push(d);
            y_tilde.push(y);
            unit.push((i / 10) as u32);
        }

        let cfg0 = SensitivityConfig {
            r2_y: 0.0,
            r2_d: 0.0,
            ..Default::default()
        };
        let res0 = compute_ovb_sensitivity(&y_tilde, &d_tilde, &[&unit], &cfg0).unwrap();
        assert!(res0.max_bias.abs() < 1e-15);
        assert!((res0.bound_lower - res0.theta_short).abs() < 1e-14);
        assert!((res0.bound_upper - res0.theta_short).abs() < 1e-14);
        assert!((res0.se_lower - res0.se_short).abs() < 1e-12);
        assert!((res0.se_upper - res0.se_short).abs() < 1e-12);

        let rv = res0.robustness_value;
        let lhs = res0.sensitivity_scale * rv / (1.0 - rv).sqrt();
        assert!((lhs - res0.theta_short.abs()).abs() < 1e-10);
        assert!(res0.robustness_value_alpha > 0.0 && res0.robustness_value_alpha < rv);
    }

    #[test]
    fn benchmarking_and_contour_grid_behave_monotonically() {
        let mut rng = ChaCha8Rng::seed_from_u64(303);
        let n = 300usize;
        let mut y_full = Vec::with_capacity(n);
        let mut d_full = Vec::with_capacity(n);
        let mut y_rest = Vec::with_capacity(n);
        let mut d_rest = Vec::with_capacity(n);
        let mut unit = Vec::with_capacity(n);

        for i in 0..n {
            let z = rng.gen_range(-1.0..1.0);
            let df = rng.gen_range(-1.0..1.0);
            let yf = 1.2 * df + rng.gen_range(-0.5..0.5);
            d_full.push(df);
            y_full.push(yf);
            d_rest.push(df + 0.8 * z);
            y_rest.push(yf + 1.0 * z);
            unit.push((i / 10) as u32);
        }

        let base = SensitivityConfig::default();
        let bm = benchmark_from_restricted_residuals(
            &y_full,
            &d_full,
            &y_rest,
            &d_rest,
            &[&unit],
            2.0,
            2.0,
            &base,
        )
        .unwrap();
        assert!(bm.bench_r2_y > 0.0 && bm.bench_r2_d > 0.0);
        assert!((bm.calibrated_r2_y - (2.0 * bm.bench_r2_y).min(0.99)).abs() < 1e-12);

        let pts = sensitivity_contour_grid(
            &y_full,
            &d_full,
            &[&unit],
            &[0.01, 0.05, 0.15],
            &[0.02, 0.08],
            &base,
        )
        .unwrap();
        assert_eq!(pts.len(), 6);
        assert!(pts[4].max_bias > pts[0].max_bias);
    }
}

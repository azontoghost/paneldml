// crates/paneldml-core/src/diagnostics.rs
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DiagnosticsError {
    #[error("input length mismatch ({field}): expected {expected}, got {actual}")]
    LengthMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("panel diagnostics require at least 4 observations, got {actual}")]
    TooFewObservations { actual: usize },
    #[error("non-finite value encountered in '{field}' at row {row}")]
    NonFiniteValue { field: &'static str, row: usize },
    #[error("non-finite theta passed to panel diagnostics")]
    NonFiniteTheta,
}

#[derive(Debug, Clone)]
pub struct DiagnosticsConfig {
    pub max_cd_units: usize,
    pub min_overlap_periods: usize,
    pub alert_z_threshold: f64,
    pub seed: u64,
}

impl Default for DiagnosticsConfig {
    fn default() -> Self {
        Self {
            max_cd_units: 1_500,
            min_overlap_periods: 4,
            alert_z_threshold: 2.58,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NuisanceFitAudit {
    pub r2_y: f64,
    pub rmse_y: f64,
    pub r2_d: f64,
    pub rmse_d: f64,
    pub remaining_d_variance_share: f64,
    pub max_treatment_leverage: f64,
}

#[derive(Debug, Clone)]
pub struct OrthogonalityAudit {
    pub corr_d_tilde_m_hat: f64,
    pub t_stat_d_m_hat: f64,
    pub corr_d_tilde_l_hat: f64,
    pub t_stat_d_l_hat: f64,
}

#[derive(Debug, Clone)]
pub struct Ar1Test {
    pub ar1_coef: f64,
    pub t_stat: f64,
    pub n_pairs: usize,
}

#[derive(Debug, Clone)]
pub struct PesaranCdTest {
    pub mean_pair_corr: f64,
    pub cd_stat: f64,
    pub p_value: f64,
    pub n_pairs: usize,
}

#[derive(Debug, Clone)]
pub struct PanelDiagnostics {
    pub fit: NuisanceFitAudit,
    pub orthogonality: OrthogonalityAudit,
    pub ar1_treatment: Ar1Test,
    pub ar1_outcome_eps: Ar1Test,
    pub cd_treatment: PesaranCdTest,
    pub cd_outcome_eps: PesaranCdTest,
    pub recommendations: Vec<String>,
}

/// Runs post-estimation panel orthogonalization, serial persistence (AR(1)),
/// and parallel Rayon Pesaran (2004, 2021) cross-sectional dependence diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn run_panel_diagnostics(
    y: &[f64],
    d: &[f64],
    y_hat: &[f64],
    d_hat: &[f64],
    theta: f64,
    unit_ids: &[u32],
    time_ids: &[u32],
    cfg: &DiagnosticsConfig,
) -> Result<PanelDiagnostics, DiagnosticsError> {
    let n = y.len();
    if n < 4 {
        return Err(DiagnosticsError::TooFewObservations { actual: n });
    }
    if d.len() != n {
        return Err(DiagnosticsError::LengthMismatch {
            field: "d",
            expected: n,
            actual: d.len(),
        });
    }
    if y_hat.len() != n {
        return Err(DiagnosticsError::LengthMismatch {
            field: "y_hat",
            expected: n,
            actual: y_hat.len(),
        });
    }
    if d_hat.len() != n {
        return Err(DiagnosticsError::LengthMismatch {
            field: "d_hat",
            expected: n,
            actual: d_hat.len(),
        });
    }
    if unit_ids.len() != n {
        return Err(DiagnosticsError::LengthMismatch {
            field: "unit_ids",
            expected: n,
            actual: unit_ids.len(),
        });
    }
    if time_ids.len() != n {
        return Err(DiagnosticsError::LengthMismatch {
            field: "time_ids",
            expected: n,
            actual: time_ids.len(),
        });
    }
    if !theta.is_finite() {
        return Err(DiagnosticsError::NonFiniteTheta);
    }

    let mut y_tilde = Vec::with_capacity(n);
    let mut d_tilde = Vec::with_capacity(n);
    let mut eps = Vec::with_capacity(n);
    for i in 0..n {
        if !y[i].is_finite() {
            return Err(DiagnosticsError::NonFiniteValue { field: "y", row: i });
        }
        if !d[i].is_finite() {
            return Err(DiagnosticsError::NonFiniteValue { field: "d", row: i });
        }
        if !y_hat[i].is_finite() {
            return Err(DiagnosticsError::NonFiniteValue {
                field: "y_hat",
                row: i,
            });
        }
        if !d_hat[i].is_finite() {
            return Err(DiagnosticsError::NonFiniteValue {
                field: "d_hat",
                row: i,
            });
        }
        let yt = y[i] - y_hat[i];
        let dt = d[i] - d_hat[i];
        y_tilde.push(yt);
        d_tilde.push(dt);
        eps.push(yt - theta * dt);
    }

    let fit = audit_nuisance_fit(y, d, &y_tilde, &d_tilde);
    let orthogonality = audit_orthogonality(&d_tilde, d_hat, y_hat);
    let ar1_treatment = test_within_unit_ar1(&d_tilde, unit_ids, time_ids);
    let ar1_outcome_eps = test_within_unit_ar1(&eps, unit_ids, time_ids);
    let cd_treatment = test_pesaran_cd(
        &d_tilde,
        unit_ids,
        time_ids,
        cfg.max_cd_units.max(2),
        cfg.min_overlap_periods.max(2),
        cfg.seed,
    );
    let cd_outcome_eps = test_pesaran_cd(
        &eps,
        unit_ids,
        time_ids,
        cfg.max_cd_units.max(2),
        cfg.min_overlap_periods.max(2),
        cfg.seed,
    );

    let z_thr = cfg.alert_z_threshold.abs();
    let mut recommendations = Vec::new();
    if cd_outcome_eps.cd_stat.abs() > z_thr || cd_treatment.cd_stat.abs() > z_thr {
        recommendations.push(format!(
            "Strong cross-sectional dependence detected (Pesaran CD_eps = {:.2}, p = {:.4}; CD_d = {:.2}). \
             Consider fe_strategy = \"ife\" or vce = \"driscoll_kraay\".",
            cd_outcome_eps.cd_stat, cd_outcome_eps.p_value, cd_treatment.cd_stat
        ));
    }
    if ar1_outcome_eps.t_stat.abs() > z_thr || ar1_treatment.t_stat.abs() > z_thr {
        recommendations.push(format!(
            "Significant within-unit AR(1) persistence (rho_eps = {:.3}, rho_d = {:.3}). \
             Ensure resampling uses unit_kfold or two_way_kfold with unit clustering or HAC VCE.",
            ar1_outcome_eps.ar1_coef, ar1_treatment.ar1_coef
        ));
    }
    if orthogonality.t_stat_d_m_hat.abs() > z_thr || orthogonality.t_stat_d_l_hat.abs() > z_thr {
        recommendations.push(format!(
            "Residual treatment correlation with nuisance predictions detected (t_m = {:.2}, t_l = {:.2}). \
             Inspect learner capacity or increase cross-fitting folds.",
            orthogonality.t_stat_d_m_hat, orthogonality.t_stat_d_l_hat
        ));
    }
    if fit.remaining_d_variance_share < 0.05 {
        recommendations.push(
            "Low residual treatment variation (< 5%): inspect collinearity with fixed effects or controls."
                .into(),
        );
    }

    Ok(PanelDiagnostics {
        fit,
        orthogonality,
        ar1_treatment,
        ar1_outcome_eps,
        cd_treatment,
        cd_outcome_eps,
        recommendations,
    })
}

fn audit_nuisance_fit(y: &[f64], d: &[f64], y_tilde: &[f64], d_tilde: &[f64]) -> NuisanceFitAudit {
    let n_f = y.len() as f64;
    let y_mean = y.iter().sum::<f64>() / n_f;
    let d_mean = d.iter().sum::<f64>() / n_f;

    let tss_y: f64 = y.iter().map(|&v| (v - y_mean).powi(2)).sum();
    let tss_d: f64 = d.iter().map(|&v| (v - d_mean).powi(2)).sum();
    let rss_y: f64 = y_tilde.iter().map(|&v| v * v).sum();
    let rss_d: f64 = d_tilde.iter().map(|&v| v * v).sum();

    let r2_y = if tss_y > 1e-15 {
        1.0 - rss_y / tss_y
    } else {
        0.0
    };
    let r2_d = if tss_d > 1e-15 {
        1.0 - rss_d / tss_d
    } else {
        0.0
    };
    let rmse_y = (rss_y / n_f).sqrt();
    let rmse_d = (rss_d / n_f).sqrt();
    let remaining_d_variance_share = if tss_d > 1e-15 { rss_d / tss_d } else { 0.0 };
    let max_treatment_leverage = if rss_d > 1e-15 {
        d_tilde
            .iter()
            .map(|&v| (v * v) / rss_d)
            .fold(0.0_f64, f64::max)
    } else {
        0.0
    };

    NuisanceFitAudit {
        r2_y,
        rmse_y,
        r2_d,
        rmse_d,
        remaining_d_variance_share,
        max_treatment_leverage,
    }
}

fn audit_orthogonality(d_tilde: &[f64], m_hat: &[f64], l_hat: &[f64]) -> OrthogonalityAudit {
    let (corr_d_tilde_m_hat, t_stat_d_m_hat) = pearson_and_t(d_tilde, m_hat);
    let (corr_d_tilde_l_hat, t_stat_d_l_hat) = pearson_and_t(d_tilde, l_hat);
    OrthogonalityAudit {
        corr_d_tilde_m_hat,
        t_stat_d_m_hat,
        corr_d_tilde_l_hat,
        t_stat_d_l_hat,
    }
}

fn pearson_and_t(a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = a.len();
    if n < 3 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let ma = a.iter().sum::<f64>() / nf;
    let mb = b.iter().sum::<f64>() / nf;
    let mut s_ab = 0.0_f64;
    let mut s_aa = 0.0_f64;
    let mut s_bb = 0.0_f64;
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        s_ab += da * db;
        s_aa += da * da;
        s_bb += db * db;
    }
    let denom = (s_aa * s_bb).sqrt();
    if denom <= 1e-15 {
        return (0.0, 0.0);
    }
    let r = (s_ab / denom).clamp(-1.0, 1.0);
    let one_m_r2 = (1.0 - r * r).max(1e-15);
    let t_stat = r * ((nf - 2.0) / one_m_r2).sqrt();
    (r, t_stat)
}

/// Pooled OLS within-unit AR(1) test over exact consecutive calendar periods `t_{k} == t_{k-1} + 1`.
pub fn test_within_unit_ar1(values: &[f64], unit_ids: &[u32], time_ids: &[u32]) -> Ar1Test {
    let mut by_unit: HashMap<u32, Vec<(u32, f64)>> = HashMap::new();
    for i in 0..values.len() {
        by_unit
            .entry(unit_ids[i])
            .or_default()
            .push((time_ids[i], values[i]));
    }

    let mut pairs_prev = Vec::new();
    let mut pairs_curr = Vec::new();
    for series in by_unit.values_mut() {
        series.sort_unstable_by_key(|&(t, _)| t);
        for k in 1..series.len() {
            if series[k].0 == series[k - 1].0 + 1 {
                pairs_prev.push(series[k - 1].1);
                pairs_curr.push(series[k].1);
            }
        }
    }

    let n_pairs = pairs_prev.len();
    if n_pairs < 3 {
        return Ar1Test {
            ar1_coef: 0.0,
            t_stat: 0.0,
            n_pairs,
        };
    }

    let s_xx: f64 = pairs_prev.iter().map(|&x| x * x).sum();
    if s_xx <= 1e-15 {
        return Ar1Test {
            ar1_coef: 0.0,
            t_stat: 0.0,
            n_pairs,
        };
    }
    let s_xy: f64 = pairs_prev
        .iter()
        .zip(&pairs_curr)
        .map(|(&x, &y)| x * y)
        .sum();
    let rho = s_xy / s_xx;

    let sse: f64 = pairs_prev
        .iter()
        .zip(&pairs_curr)
        .map(|(&x, &y)| {
            let e = y - rho * x;
            e * e
        })
        .sum();
    let s2 = sse / ((n_pairs - 1) as f64);
    let se = (s2 / s_xx).sqrt();
    let t_stat = if se > 1e-15 { rho / se } else { 0.0 };

    Ar1Test {
        ar1_coef: rho,
        t_stat,
        n_pairs,
    }
}

/// Parallel Rayon Pesaran (2004, 2021) Cross-Sectional Dependence test:
/// `CD = sqrt(1 / n_pairs) * sum_{i < j} sqrt(T_ij) * rho_ij` (with exact pair count denominator).
pub fn test_pesaran_cd(
    residuals: &[f64],
    unit_ids: &[u32],
    time_ids: &[u32],
    max_cd_units: usize,
    min_overlap: usize,
    seed: u64,
) -> PesaranCdTest {
    let unit_series =
        group_sorted_series_by_unit(residuals, unit_ids, time_ids, max_cd_units, seed);
    let m = unit_series.len();
    if m < 2 {
        return PesaranCdTest {
            mean_pair_corr: 0.0,
            cd_stat: 0.0,
            p_value: 1.0,
            n_pairs: 0,
        };
    }

    let (sum_sqrt_t_rho, sum_rho, n_pairs) = (0..m)
        .into_par_iter()
        .map(|i| {
            let mut local = (0.0_f64, 0.0_f64, 0usize);
            for j in (i + 1)..m {
                if let Some((t_ij, rho_ij)) = overlap_pearson(&unit_series[i], &unit_series[j]) {
                    if t_ij >= min_overlap {
                        local.0 += (t_ij as f64).sqrt() * rho_ij;
                        local.1 += rho_ij;
                        local.2 += 1;
                    }
                }
            }
            local
        })
        .reduce(|| (0.0, 0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

    if n_pairs == 0 {
        return PesaranCdTest {
            mean_pair_corr: 0.0,
            cd_stat: 0.0,
            p_value: 1.0,
            n_pairs: 0,
        };
    }

    let cd_stat = (1.0 / (n_pairs as f64).sqrt()) * sum_sqrt_t_rho;
    let p_value = two_sided_normal_p(cd_stat);
    let mean_pair_corr = sum_rho / (n_pairs as f64);
    PesaranCdTest {
        mean_pair_corr,
        cd_stat,
        p_value,
        n_pairs,
    }
}

fn group_sorted_series_by_unit(
    residuals: &[f64],
    unit_ids: &[u32],
    time_ids: &[u32],
    max_cd_units: usize,
    seed: u64,
) -> Vec<Vec<(u32, f64)>> {
    let mut by_unit: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
    for i in 0..residuals.len() {
        by_unit
            .entry(unit_ids[i])
            .or_default()
            .push((time_ids[i], residuals[i]));
    }

    let mut all_units: Vec<(u32, Vec<(u32, f64)>)> = by_unit.into_iter().collect();
    if all_units.len() > max_cd_units {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for i in (1..all_units.len()).rev() {
            let j = rng.gen_range(0..=i);
            all_units.swap(i, j);
        }
        all_units.truncate(max_cd_units);
    }

    all_units
        .into_iter()
        .map(|(_, mut s)| {
            s.sort_unstable_by_key(|&(t, _)| t);
            s
        })
        .collect()
}

fn overlap_pearson(a: &[(u32, f64)], b: &[(u32, f64)]) -> Option<(usize, f64)> {
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    while ia < a.len() && ib < b.len() {
        match a[ia].0.cmp(&b[ib].0) {
            std::cmp::Ordering::Less => ia += 1,
            std::cmp::Ordering::Greater => ib += 1,
            std::cmp::Ordering::Equal => {
                pairs.push((a[ia].1, b[ib].1));
                ia += 1;
                ib += 1;
            }
        }
    }
    let k = pairs.len();
    if k < 2 {
        return None;
    }
    let kf = k as f64;
    let ma = pairs.iter().map(|&(x, _)| x).sum::<f64>() / kf;
    let mb = pairs.iter().map(|&(_, y)| y).sum::<f64>() / kf;
    let mut s_xy = 0.0_f64;
    let mut s_xx = 0.0_f64;
    let mut s_yy = 0.0_f64;
    for (x, y) in pairs {
        let dx = x - ma;
        let dy = y - mb;
        s_xy += dx * dy;
        s_xx += dx * dx;
        s_yy += dy * dy;
    }
    let denom = (s_xx * s_yy).sqrt();
    if denom <= 1e-15 {
        return None;
    }
    Some((k, (s_xy / denom).clamp(-1.0, 1.0)))
}

fn two_sided_normal_p(z: f64) -> f64 {
    let x = z.abs() / std::f64::consts::SQRT_2;
    erfc_approx(x).clamp(0.0, 1.0)
}

/// Abramowitz & Stegun 7.1.26 complementary error function approximation (max error ~ 1.5e-7).
fn erfc_approx(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (poly * (-x * x).exp()).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn pesaran_cd_and_ar1_detect_common_shock_and_persistence() {
        let mut rng = ChaCha8Rng::seed_from_u64(515);
        let (n_u, n_t) = (30usize, 20usize);
        let n = n_u * n_t;

        let mut common = vec![0.0_f64; n_t];
        for t in 0..n_t {
            let prev = if t > 0 { common[t - 1] } else { 0.0 };
            common[t] = 0.75 * prev + rng.gen_range(-1.0..1.0);
        }

        let mut u = Vec::with_capacity(n);
        let mut t = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut d = Vec::with_capacity(n);
        let mut y_hat = Vec::with_capacity(n);
        let mut d_hat = Vec::with_capacity(n);

        for i in 0..n_u {
            let mut ar_err = 0.0_f64;
            for j in 0..n_t {
                u.push(i as u32);
                t.push(j as u32);
                ar_err = 0.7 * ar_err + rng.gen_range(-0.4..0.4);
                let dt = common[j] + rng.gen_range(-0.3..0.3);
                let yt = 1.5 * dt + 1.2 * common[j] + ar_err;
                d.push(dt);
                y.push(yt);
                d_hat.push(0.0);
                y_hat.push(0.0);
            }
        }

        let diag = run_panel_diagnostics(
            &y,
            &d,
            &y_hat,
            &d_hat,
            1.5,
            &u,
            &t,
            &DiagnosticsConfig::default(),
        )
        .unwrap();

        assert!(diag.cd_outcome_eps.cd_stat.abs() > 5.0);
        assert!(diag.cd_outcome_eps.p_value < 1e-4);
        assert!(diag.ar1_outcome_eps.ar1_coef > 0.4);
        assert!(diag.ar1_outcome_eps.t_stat > 3.0);
        assert!(!diag.recommendations.is_empty());
    }
}

// crates/paneldml-core/src/vce/bootstrap.rs
use faer::MatRef;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::BTreeMap;
use thiserror::Error;

/// Exact Mammen (1993) two-point wild multiplier constants matching E[v]=0, E[v^2]=1, E[v^3]=1:
///   v_lo = -(sqrt(5) - 1) / 2   with probability p_lo = (sqrt(5) + 1) / (2 * sqrt(5))
///   v_hi = +(sqrt(5) + 1) / 2   with probability 1 - p_lo
const MAMMEN_LO: f64 = -0.618_033_988_749_894_9;
const MAMMEN_HI: f64 = 1.618_033_988_749_895;
const MAMMEN_P_LO: f64 = 0.723_606_797_749_978_9;

#[derive(Debug, Error)]
pub enum BootstrapError {
    #[error("influence matrix must have at least 1 row and 1 column")]
    EmptyInfluence,
    #[error("{field} length ({actual}) does not match parameter dimension ({expected})")]
    DimensionMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
    #[error("at least one clustering dimension must be provided")]
    NoClusters,
    #[error(
        "cluster dimension {dim} length ({actual}) does not match influence rows ({expected})"
    )]
    ClusterLengthMismatch {
        dim: usize,
        actual: usize,
        expected: usize,
    },
    #[error("n_boot must be at least 10 (got {0})")]
    InvalidBootCount(usize),
    #[error("significance level alpha must lie strictly in (0, 1) (got {0})")]
    InvalidAlpha(f64),
    #[error("standard error at parameter {index} must be finite and non-negative (got {value})")]
    InvalidStandardError { index: usize, value: f64 },
    #[error("cluster dimension {dim} has only {n_clusters} unique cluster(s); finite-sample scaling requires at least 2")]
    InsufficientClusters { dim: usize, n_clusters: usize },
    #[error("degenerate influence matrix: all coordinates have zero additive bootstrap variance")]
    ZeroBootstrapVariance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WildWeight {
    /// Mammen (1993) asymmetric two-point weights (matches skewness E[v^3] = 1).
    Mammen,
    /// Rademacher symmetric two-point weights ({-1, +1} with probability 0.5).
    Rademacher,
}

impl WildWeight {
    #[inline]
    fn sample(self, rng: &mut ChaCha8Rng) -> f64 {
        match self {
            WildWeight::Rademacher => {
                if rng.gen_bool(0.5) {
                    1.0
                } else {
                    -1.0
                }
            }
            WildWeight::Mammen => {
                if rng.gen::<f64>() < MAMMEN_P_LO {
                    MAMMEN_LO
                } else {
                    MAMMEN_HI
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct WildBootstrapConfig {
    /// Number of wild cluster multiplier bootstrap replications B.
    pub n_boot: usize,
    /// Multiplier distribution (Mammen recommended default for skewed panel residuals).
    pub weight: WildWeight,
    /// Two-sided significance level alpha in (0, 1) (e.g., 0.05 for 95% bands).
    pub alpha: f64,
    /// Apply per-dimension finite-sample cluster scaling kappa_c = G_c / (G_c - 1).
    pub finite_sample_scale: bool,
    /// Base ChaCha8Rng seed; replication b uses independent substream `set_stream(b as u64)`.
    pub seed: u64,
}

impl Default for WildBootstrapConfig {
    fn default() -> Self {
        Self {
            n_boot: 2_000,
            weight: WildWeight::Mammen,
            alpha: 0.05,
            finite_sample_scale: true,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConfidenceBand {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct WildBootstrapResult {
    /// Pointwise (1 - alpha) confidence intervals using per-coordinate critical values.
    pub pointwise_band: ConfidenceBand,
    /// Simultaneous uniform (1 - alpha) confidence band using the sup-t critical value.
    pub simultaneous_band: ConfidenceBand,
    /// Per-parameter (1 - alpha) wild-bootstrap critical values (length d).
    pub crit_pointwise: Vec<f64>,
    /// Simultaneous sup-t critical value c_{1-alpha} >= max_j crit_pointwise[j].
    pub crit_simultaneous: f64,
    /// Joint sup-t p-value testing H0: theta_1 = ... = theta_d = 0.
    pub joint_p_value: f64,
    /// Per-parameter two-sided wild-bootstrap p-values testing H0: theta_j = 0.
    pub pointwise_p_values: Vec<f64>,
    /// Exact conditional additive bootstrap standard deviation per coordinate.
    pub se_additive: Vec<f64>,
    /// Unique cluster count G_c per supplied clustering dimension.
    pub cluster_counts: Vec<usize>,
    /// Number of bootstrap replications executed.
    pub n_boot: usize,
}

/// Runs the additive multi-way wild cluster multiplier bootstrap over observation-level
/// influence matrix `influence` (n x d), point estimates `theta` (d), and CGM clustered SEs `se` (d).
pub fn wild_cluster_bootstrap(
    influence: MatRef<'_, f64>,
    theta: &[f64],
    se: &[f64],
    clusters: &[&[u32]],
    cfg: &WildBootstrapConfig,
) -> Result<WildBootstrapResult, BootstrapError> {
    let (n, d) = (influence.nrows(), influence.ncols());
    if n == 0 || d == 0 {
        return Err(BootstrapError::EmptyInfluence);
    }
    if theta.len() != d {
        return Err(BootstrapError::DimensionMismatch {
            field: "theta",
            actual: theta.len(),
            expected: d,
        });
    }
    if se.len() != d {
        return Err(BootstrapError::DimensionMismatch {
            field: "se",
            actual: se.len(),
            expected: d,
        });
    }
    if clusters.is_empty() {
        return Err(BootstrapError::NoClusters);
    }
    for (dim, cl) in clusters.iter().enumerate() {
        if cl.len() != n {
            return Err(BootstrapError::ClusterLengthMismatch {
                dim,
                actual: cl.len(),
                expected: n,
            });
        }
    }
    if cfg.n_boot < 10 {
        return Err(BootstrapError::InvalidBootCount(cfg.n_boot));
    }
    if !cfg.alpha.is_finite() || cfg.alpha <= 0.0 || cfg.alpha >= 1.0 {
        return Err(BootstrapError::InvalidAlpha(cfg.alpha));
    }
    for (j, &s) in se.iter().enumerate() {
        if !s.is_finite() || s < 0.0 {
            return Err(BootstrapError::InvalidStandardError { index: j, value: s });
        }
    }

    // Step 1: Pre-aggregate observation influence rows by sorted unique cluster IDs per dimension.
    // BTreeMap guarantees row-order and HashMap-seed independence across platforms and languages.
    let mut cluster_counts = Vec::with_capacity(clusters.len());
    let mut flat_scaled_sums: Vec<f64> = Vec::new();
    let mut var_additive = vec![0.0_f64; d];

    for (dim, cl) in clusters.iter().enumerate() {
        let mut by_cluster: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for i in 0..n {
            let entry = by_cluster.entry(cl[i]).or_insert_with(|| vec![0.0_f64; d]);
            for j in 0..d {
                entry[j] += influence[(i, j)];
            }
        }

        let g_c = by_cluster.len();
        if cfg.finite_sample_scale && g_c < 2 {
            return Err(BootstrapError::InsufficientClusters {
                dim,
                n_clusters: g_c,
            });
        }
        cluster_counts.push(g_c);

        let sqrt_kappa = if cfg.finite_sample_scale {
            ((g_c as f64) / ((g_c - 1) as f64)).sqrt()
        } else {
            1.0_f64
        };

        flat_scaled_sums.reserve(g_c * d);
        for (_, sum_vec) in by_cluster {
            for j in 0..d {
                let scaled = sqrt_kappa * sum_vec[j];
                var_additive[j] += scaled * scaled;
                flat_scaled_sums.push(scaled);
            }
        }
    }

    let total_clusters = flat_scaled_sums.len() / d;
    let se_additive: Vec<f64> = var_additive.iter().map(|&v| v.sqrt()).collect();
    let inv_se_add: Vec<f64> = se_additive
        .iter()
        .map(|&s| if s > 1e-15 { 1.0 / s } else { 0.0 })
        .collect();

    if inv_se_add.iter().all(|&inv| inv == 0.0) {
        return Err(BootstrapError::ZeroBootstrapVariance);
    }

    // Step 2: Stream-deterministic parallel wild bootstrap over b = 0..n_boot.
    let n_boot = cfg.n_boot;
    let weight_kind = cfg.weight;
    let base_seed = cfg.seed;

    let draws: Vec<(f64, Vec<f64>)> = (0..n_boot)
        .into_par_iter()
        .map(|b| {
            let mut rng = ChaCha8Rng::seed_from_u64(base_seed);
            rng.set_stream(b as u64);

            let mut delta = vec![0.0_f64; d];
            for g in 0..total_clusters {
                let v = weight_kind.sample(&mut rng);
                let row = &flat_scaled_sums[g * d..(g + 1) * d];
                for j in 0..d {
                    delta[j] += v * row[j];
                }
            }

            let mut abs_t = Vec::with_capacity(d);
            let mut sup_t = 0.0_f64;
            for j in 0..d {
                let tj = if inv_se_add[j] > 0.0 {
                    delta[j].abs() * inv_se_add[j]
                } else {
                    0.0
                };
                if tj > sup_t {
                    sup_t = tj;
                }
                abs_t.push(tj);
            }

            (sup_t, abs_t)
        })
        .collect();

    // Step 3: Compute observed Wald t-statistics against H0: theta = 0.
    let obs_abs_t: Vec<f64> = theta
        .iter()
        .zip(se.iter())
        .map(|(&th, &s)| {
            if s > 1e-15 {
                th.abs() / s
            } else if th.abs() > 1e-15 {
                f64::INFINITY
            } else {
                0.0
            }
        })
        .collect();
    let obs_sup_t = obs_abs_t.iter().copied().fold(0.0_f64, f64::max);

    // Step 4: Extract empirical (1 - alpha) critical values and finite-sample p-values.
    let mut sup_stats = Vec::with_capacity(n_boot);
    let mut coord_stats: Vec<Vec<f64>> = (0..d).map(|_| Vec::with_capacity(n_boot)).collect();
    let mut joint_exceed = 0usize;
    let mut coord_exceed = vec![0usize; d];

    for (sup_t, abs_t) in draws {
        if sup_t >= obs_sup_t {
            joint_exceed += 1;
        }
        sup_stats.push(sup_t);
        for j in 0..d {
            let tj = abs_t[j];
            if tj >= obs_abs_t[j] {
                coord_exceed[j] += 1;
            }
            coord_stats[j].push(tj);
        }
    }

    let crit_simultaneous = upper_empirical_quantile(&mut sup_stats, 1.0 - cfg.alpha);
    let joint_p_value = ((joint_exceed + 1) as f64) / ((n_boot + 1) as f64);

    let mut crit_pointwise = Vec::with_capacity(d);
    let mut pointwise_p_values = Vec::with_capacity(d);
    let mut pt_lower = Vec::with_capacity(d);
    let mut pt_upper = Vec::with_capacity(d);
    let mut sim_lower = Vec::with_capacity(d);
    let mut sim_upper = Vec::with_capacity(d);

    for j in 0..d {
        let c_pt = upper_empirical_quantile(&mut coord_stats[j], 1.0 - cfg.alpha);
        crit_pointwise.push(c_pt);
        pointwise_p_values.push(((coord_exceed[j] + 1) as f64) / ((n_boot + 1) as f64));

        pt_lower.push(theta[j] - c_pt * se[j]);
        pt_upper.push(theta[j] + c_pt * se[j]);
        sim_lower.push(theta[j] - crit_simultaneous * se[j]);
        sim_upper.push(theta[j] + crit_simultaneous * se[j]);
    }

    Ok(WildBootstrapResult {
        pointwise_band: ConfidenceBand {
            lower: pt_lower,
            upper: pt_upper,
        },
        simultaneous_band: ConfidenceBand {
            lower: sim_lower,
            upper: sim_upper,
        },
        crit_pointwise,
        crit_simultaneous,
        joint_p_value,
        pointwise_p_values,
        se_additive,
        cluster_counts,
        n_boot,
    })
}

/// Conservative finite-sample upper quantile: order statistic ceil(q * (B + 1)) clamped to 1..=B.
#[inline]
fn upper_empirical_quantile(values: &mut [f64], q: f64) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    let rank_1based = (q * ((n + 1) as f64)).ceil() as usize;
    let idx = rank_1based.clamp(1, n) - 1;
    values[idx]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vce::cluster::{compute_cgm_vce, CgmConfig};
    use faer::Mat;

    #[test]
    fn mammen_and_rademacher_match_theoretical_first_three_moments() {
        let n_draws = 200_000usize;
        for (kind, exp_m3) in [
            (WildWeight::Mammen, 1.0_f64),
            (WildWeight::Rademacher, 0.0_f64),
        ] {
            let mut rng = ChaCha8Rng::seed_from_u64(12345);
            let (mut m1, mut m2, mut m3) = (0.0_f64, 0.0_f64, 0.0_f64);
            for _ in 0..n_draws {
                let v = kind.sample(&mut rng);
                m1 += v;
                m2 += v * v;
                m3 += v * v * v;
            }
            let inv = 1.0 / (n_draws as f64);
            assert!((m1 * inv).abs() < 0.01, "{kind:?} mean = {}", m1 * inv);
            assert!(
                (m2 * inv - 1.0).abs() < 0.015,
                "{kind:?} var = {}",
                m2 * inv
            );
            assert!(
                (m3 * inv - exp_m3).abs() < 0.03,
                "{kind:?} m3 = {}",
                m3 * inv
            );
        }
    }

    #[test]
    fn stream_determinism_is_bit_identical_across_thread_counts_and_row_permutations() {
        let (n_u, n_t, d) = (40usize, 15usize, 4usize);
        let n = n_u * n_t;
        let mut rng = ChaCha8Rng::seed_from_u64(2026);

        let u: Vec<u32> = (0..n).map(|i| (i / n_t) as u32).collect();
        let t: Vec<u32> = (0..n).map(|i| (i % n_t) as u32).collect();
        let mut inf = Mat::<f64>::zeros(n, d);
        for i in 0..n {
            for j in 0..d {
                inf[(i, j)] = rng.gen_range(-0.02..0.02);
            }
        }
        let theta = [0.1, -0.05, 0.0, 0.08];
        let se = [0.05, 0.05, 0.05, 0.05];
        let cfg = WildBootstrapConfig {
            n_boot: 500,
            weight: WildWeight::Mammen,
            alpha: 0.05,
            finite_sample_scale: true,
            seed: 99,
        };

        // Run inside 1-thread pool vs 4-thread pool.
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        let res1 = pool1
            .install(|| wild_cluster_bootstrap(inf.as_ref(), &theta, &se, &[&u, &t], &cfg))
            .unwrap();
        let res4 = pool4
            .install(|| wild_cluster_bootstrap(inf.as_ref(), &theta, &se, &[&u, &t], &cfg))
            .unwrap();

        assert_eq!(
            res1.crit_simultaneous.to_bits(),
            res4.crit_simultaneous.to_bits()
        );
        assert_eq!(res1.joint_p_value.to_bits(), res4.joint_p_value.to_bits());
        assert_eq!(res1.crit_pointwise, res4.crit_pointwise);
        assert_eq!(res1.simultaneous_band.lower, res4.simultaneous_band.lower);
        assert_eq!(res1.simultaneous_band.upper, res4.simultaneous_band.upper);

        // Reverse observation order and verify sorted cluster aggregation matches within float rounding.
        let u_rev: Vec<u32> = u.iter().rev().copied().collect();
        let t_rev: Vec<u32> = t.iter().rev().copied().collect();
        let mut inf_rev = Mat::<f64>::zeros(n, d);
        for i in 0..n {
            for j in 0..d {
                inf_rev[(i, j)] = inf[(n - 1 - i, j)];
            }
        }
        let res_rev =
            wild_cluster_bootstrap(inf_rev.as_ref(), &theta, &se, &[&u_rev, &t_rev], &cfg).unwrap();
        assert!((res1.crit_simultaneous - res_rev.crit_simultaneous).abs() < 1e-12);
    }

    #[test]
    fn multiway_wild_bootstrap_enforces_simultaneous_width_and_power() {
        // Panel with 60 units x 20 periods and d = 5 parameters (like LPDML horizons 0..4).
        let (n_u, n_t, d) = (60usize, 20usize, 5usize);
        let n = n_u * n_t;
        let mut rng = ChaCha8Rng::seed_from_u64(777);

        let u: Vec<u32> = (0..n).map(|i| (i / n_t) as u32).collect();
        let t: Vec<u32> = (0..n).map(|i| (i % n_t) as u32).collect();

        // Generate two-way correlated orthogonal scores.
        let mut unit_shocks = vec![vec![0.0_f64; d]; n_u];
        let mut time_shocks = vec![vec![0.0_f64; d]; n_t];
        for ui in 0..n_u {
            for j in 0..d {
                unit_shocks[ui][j] = rng.gen_range(-1.0..1.0);
            }
        }
        for ti in 0..n_t {
            for j in 0..d {
                time_shocks[ti][j] = rng.gen_range(-0.8..0.8);
            }
        }

        let mut scores = Mat::<f64>::zeros(n, d);
        let mut inf = Mat::<f64>::zeros(n, d);
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            let ui = u[i] as usize;
            let ti = t[i] as usize;
            for j in 0..d {
                let s = unit_shocks[ui][j] + time_shocks[ti][j] + rng.gen_range(-0.5..0.5);
                scores[(i, j)] = s;
                inf[(i, j)] = s * inv_n; // Jacobian = -I
            }
        }
        let mut jac = Mat::<f64>::zeros(d, d);
        for j in 0..d {
            jac[(j, j)] = -1.0;
        }
        let vce = compute_cgm_vce(
            scores.as_ref(),
            jac.as_ref(),
            &[&u, &t],
            &CgmConfig::default(),
        )
        .unwrap();

        let cfg = WildBootstrapConfig {
            n_boot: 2_000,
            weight: WildWeight::Mammen,
            alpha: 0.05,
            finite_sample_scale: true,
            seed: 42,
        };

        // 1. Under the null (theta_hat = 0): non-rejection and strict simultaneous > pointwise width.
        let zero_theta = vec![0.0_f64; d];
        let null_res =
            wild_cluster_bootstrap(inf.as_ref(), &zero_theta, &vce.se, &[&u, &t], &cfg).unwrap();

        assert_eq!(null_res.cluster_counts, vec![n_u, n_t]);
        assert!(null_res.joint_p_value > 0.99);
        assert!(
            null_res.crit_simultaneous > 2.2,
            "expected multi-horizon sup-t crit > 2.2, got {}",
            null_res.crit_simultaneous
        );
        for j in 0..d {
            assert!(null_res.crit_simultaneous >= null_res.crit_pointwise[j]);
            assert!(null_res.simultaneous_band.lower[j] <= null_res.pointwise_band.lower[j]);
            assert!(null_res.simultaneous_band.upper[j] >= null_res.pointwise_band.upper[j]);
        }

        // 2. Under a strong alternative on coordinate 0: joint test rejects at p < 0.01.
        let mut alt_theta = vec![0.0_f64; d];
        alt_theta[0] = 6.0 * vce.se[0];
        let alt_res =
            wild_cluster_bootstrap(inf.as_ref(), &alt_theta, &vce.se, &[&u, &t], &cfg).unwrap();
        assert!(alt_res.joint_p_value < 0.01);
        assert!(alt_res.pointwise_p_values[0] < 0.01);
        assert!(alt_res.simultaneous_band.lower[0] > 0.0);
    }
}

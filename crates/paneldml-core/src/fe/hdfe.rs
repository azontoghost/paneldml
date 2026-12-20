// crates/paneldml-core/src/fe/hdfe.rs
use faer::{Mat, MatRef};
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HdfeError {
    #[error("fixed-effect factor {factor} has length {actual}, expected {expected}")]
    LengthMismatch {
        factor: usize,
        actual: usize,
        expected: usize,
    },
    #[error("input vector has length {actual}, expected {expected}")]
    VectorLengthMismatch { actual: usize, expected: usize },
    #[error("weight vector has length {actual}, expected {expected}")]
    WeightLengthMismatch { actual: usize, expected: usize },
    #[error(
        "invalid weight {value} at observation {row}: weights must be finite and non-negative"
    )]
    InvalidWeight { row: usize, value: f64 },
    #[error("HDFE solver did not converge in {max_iter} iterations (residual={residual:.3e})")]
    DidNotConverge { max_iter: usize, residual: f64 },
}

#[derive(Debug, Clone)]
pub struct HdfeConfig {
    /// Relative weighted L2 convergence tolerance on the Kaczmarz residual.
    pub tol: f64,
    /// Maximum Conjugate Gradient (or MAP) iterations.
    pub max_iter: usize,
    /// Iteratively prune singleton observations whose FE residual is identically zero.
    pub prune_singletons: bool,
    /// Use Conjugate Gradient acceleration over symmetric Kaczmarz (recommended default).
    pub use_cg: bool,
    /// Recompute exact residual r_k = x_k - T x_k every `reorth_interval` CG steps to prevent drift.
    pub reorth_interval: usize,
}

impl Default for HdfeConfig {
    fn default() -> Self {
        Self {
            tol: 1e-10,
            max_iter: 1_000,
            prune_singletons: true,
            use_cg: true,
            reorth_interval: 50,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HdfeSolveInfo {
    pub iterations: usize,
    pub rel_residual: f64,
    pub converged: bool,
}

/// Compact representation of a single fixed-effect factor.
#[derive(Debug, Clone)]
struct FactorLevelMap {
    n_groups: usize,
    /// Dense 0..n_groups index for each observation.
    obs_group: Vec<usize>,
    /// Precomputed 1 / sum_{i in g, active} w_i (0.0 for empty/pruned groups).
    inv_group_weight: Vec<f64>,
    /// Number of groups retaining at least one active observation after singleton pruning.
    n_active_groups: usize,
}

/// Reusable multi-way High-Dimensional Fixed Effects (HDFE) absorber.
#[derive(Debug, Clone)]
pub struct HdfeSolver {
    n_obs: usize,
    factors: Vec<FactorLevelMap>,
    /// Optional non-negative observation weights (None implies uniform unit weights).
    weights: Option<Vec<f64>>,
    /// True for non-singleton observations with strictly positive weight.
    active_mask: Vec<bool>,
    n_singletons: usize,
    /// Exact absorbed DOF for M <= 2 (via connected components); tight upper bound for M >= 3.
    absorbed_dof: usize,
}

impl HdfeSolver {
    /// Builds a reusable multi-way HDFE solver for `fe_groups` over `n_obs` observations.
    ///
    /// Iteratively detects and flags cascading singleton observations (Correia, 2015) and
    /// precomputes compact group indices and inverse group weights for fast multi-column absorption.
    pub fn new(
        fe_groups: &[&[u32]],
        n_obs: usize,
        weights: Option<&[f64]>,
    ) -> Result<Self, HdfeError> {
        for (m, fe) in fe_groups.iter().enumerate() {
            if fe.len() != n_obs {
                return Err(HdfeError::LengthMismatch {
                    factor: m,
                    actual: fe.len(),
                    expected: n_obs,
                });
            }
        }

        let owned_weights = if let Some(w) = weights {
            if w.len() != n_obs {
                return Err(HdfeError::WeightLengthMismatch {
                    actual: w.len(),
                    expected: n_obs,
                });
            }
            for (i, &wi) in w.iter().enumerate() {
                if !wi.is_finite() || wi < 0.0 {
                    return Err(HdfeError::InvalidWeight { row: i, value: wi });
                }
            }
            Some(w.to_vec())
        } else {
            None
        };

        // Deterministically map each factor's raw u32 IDs to dense 0..G_m indices in scan order.
        let mut factors = Vec::with_capacity(fe_groups.len());
        for fe in fe_groups {
            let mut lookup: HashMap<u32, usize> = HashMap::new();
            let mut obs_group = Vec::with_capacity(n_obs);
            for &raw_id in *fe {
                let next_id = lookup.len();
                let gid = *lookup.entry(raw_id).or_insert(next_id);
                obs_group.push(gid);
            }
            let n_groups = lookup.len();
            factors.push(FactorLevelMap {
                n_groups,
                obs_group,
                inv_group_weight: vec![0.0_f64; n_groups],
                n_active_groups: 0,
            });
        }

        // Initialize active mask (exclude zero-weight rows).
        let mut active_mask = vec![true; n_obs];
        if let Some(ref w) = owned_weights {
            for i in 0..n_obs {
                if w[i] == 0.0 {
                    active_mask[i] = false;
                }
            }
        }

        // Iteratively prune cascading singletons across all FE dimensions.
        let mut n_singletons = 0usize;
        if !factors.is_empty() && n_obs > 0 {
            let mut counts: Vec<Vec<usize>> =
                factors.iter().map(|f| vec![0usize; f.n_groups]).collect();

            loop {
                for c in &mut counts {
                    c.fill(0);
                }
                for (m, fac) in factors.iter().enumerate() {
                    for i in 0..n_obs {
                        if active_mask[i] {
                            counts[m][fac.obs_group[i]] += 1;
                        }
                    }
                }

                let mut pruned_this_round = 0usize;
                for i in 0..n_obs {
                    if !active_mask[i] {
                        continue;
                    }
                    let is_singleton = factors
                        .iter()
                        .enumerate()
                        .any(|(m, fac)| counts[m][fac.obs_group[i]] <= 1);
                    if is_singleton {
                        active_mask[i] = false;
                        pruned_this_round += 1;
                    }
                }
                n_singletons += pruned_this_round;
                if pruned_this_round == 0 {
                    break;
                }
            }
        }

        // Precompute inverse active group weights for every factor.
        for fac in &mut factors {
            let mut w_sums = vec![0.0_f64; fac.n_groups];
            for i in 0..n_obs {
                if active_mask[i] {
                    let wi = owned_weights.as_ref().map_or(1.0, |w| w[i]);
                    w_sums[fac.obs_group[i]] += wi;
                }
            }
            let mut active_groups = 0usize;
            for g in 0..fac.n_groups {
                if w_sums[g] > 0.0 {
                    fac.inv_group_weight[g] = 1.0 / w_sums[g];
                    active_groups += 1;
                }
            }
            fac.n_active_groups = active_groups;
        }

        let absorbed_dof = compute_absorbed_dof(&factors, &active_mask);

        Ok(Self {
            n_obs,
            factors,
            weights: owned_weights,
            active_mask,
            n_singletons,
            absorbed_dof,
        })
    }

    #[inline]
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    #[inline]
    pub fn n_factors(&self) -> usize {
        self.factors.len()
    }

    #[inline]
    pub fn active_mask(&self) -> &[bool] {
        &self.active_mask
    }

    #[inline]
    pub fn n_singletons(&self) -> usize {
        self.n_singletons
    }

    #[inline]
    pub fn absorbed_dof(&self) -> usize {
        self.absorbed_dof
    }

    /// Absorbs all fixed effects from a single vector in place.
    pub fn demean_col_in_place(
        &self,
        y: &mut [f64],
        cfg: &HdfeConfig,
    ) -> Result<HdfeSolveInfo, HdfeError> {
        if y.len() != self.n_obs {
            return Err(HdfeError::VectorLengthMismatch {
                actual: y.len(),
                expected: self.n_obs,
            });
        }
        let m = self.factors.len();
        if m == 0 || self.n_obs == 0 {
            return Ok(HdfeSolveInfo {
                iterations: 0,
                rel_residual: 0.0,
                converged: true,
            });
        }

        // Singletons have exact zero residual under their own FE indicator.
        if cfg.prune_singletons {
            for i in 0..self.n_obs {
                if !self.active_mask[i] {
                    y[i] = 0.0;
                }
            }
        }

        let mut group_buf = vec![0.0_f64; self.max_group_count()];

        // Fast path for 1-way fixed effects: exact in one weighted group-mean pass.
        if m == 1 {
            self.project_single_factor_in_place(y, 0, cfg.prune_singletons, &mut group_buf);
            return Ok(HdfeSolveInfo {
                iterations: 1,
                rel_residual: 0.0,
                converged: true,
            });
        }

        let y_norm = self.weighted_norm(y, cfg.prune_singletons);
        if y_norm <= 1e-15 {
            y.fill(0.0);
            return Ok(HdfeSolveInfo {
                iterations: 0,
                rel_residual: 0.0,
                converged: true,
            });
        }
        let scale = y_norm.max(1.0);

        if !cfg.use_cg {
            return self.solve_map_in_place(y, cfg, scale, &mut group_buf);
        }

        // CG-accelerated symmetric Kaczmarz:
        // Initialize x_0 = T y, then solve (I - T) u = (I - T) x_0 with x_k = x_0 - u_k.
        self.apply_symmetric_kaczmarz_in_place(y, cfg.prune_singletons, &mut group_buf);

        let mut t_work = y.to_vec();
        self.apply_symmetric_kaczmarz_in_place(&mut t_work, cfg.prune_singletons, &mut group_buf);

        // r_0 = x_0 - T x_0
        let mut r = vec![0.0_f64; self.n_obs];
        for i in 0..self.n_obs {
            r[i] = y[i] - t_work[i];
        }

        let mut rho = self.weighted_dot(&r, &r, cfg.prune_singletons);
        let init_rel = rho.sqrt() / scale;
        if init_rel <= cfg.tol {
            return Ok(HdfeSolveInfo {
                iterations: 0,
                rel_residual: init_rel,
                converged: true,
            });
        }

        let mut p = r.clone();
        let mut q = vec![0.0_f64; self.n_obs];
        let mut last_rel = init_rel;

        for iter in 1..=cfg.max_iter {
            // q = (I - T) p = p - T p
            t_work.copy_from_slice(&p);
            self.apply_symmetric_kaczmarz_in_place(
                &mut t_work,
                cfg.prune_singletons,
                &mut group_buf,
            );
            for i in 0..self.n_obs {
                q[i] = p[i] - t_work[i];
            }

            let pq = self.weighted_dot(&p, &q, cfg.prune_singletons);
            if pq <= 1e-30 {
                // Krylov direction lies in ker(I - T): exact projection reached.
                self.apply_symmetric_kaczmarz_in_place(y, cfg.prune_singletons, &mut group_buf);
                return Ok(HdfeSolveInfo {
                    iterations: iter,
                    rel_residual: last_rel,
                    converged: true,
                });
            }

            let alpha = rho / pq;
            for i in 0..self.n_obs {
                y[i] -= alpha * p[i];
            }

            // Periodically recompute exact residual r = y - T y to eliminate floating-point drift.
            if cfg.reorth_interval > 0 && iter % cfg.reorth_interval == 0 {
                t_work.copy_from_slice(y);
                self.apply_symmetric_kaczmarz_in_place(
                    &mut t_work,
                    cfg.prune_singletons,
                    &mut group_buf,
                );
                for i in 0..self.n_obs {
                    r[i] = y[i] - t_work[i];
                }
            } else {
                for i in 0..self.n_obs {
                    r[i] -= alpha * q[i];
                }
            }

            let rho_next = self.weighted_dot(&r, &r, cfg.prune_singletons);
            last_rel = rho_next.sqrt() / scale;

            if last_rel <= cfg.tol {
                // One final Kaczmarz polish confirms true orthogonality across all factors.
                t_work.copy_from_slice(y);
                self.apply_symmetric_kaczmarz_in_place(
                    &mut t_work,
                    cfg.prune_singletons,
                    &mut group_buf,
                );
                let mut diff_sq = 0.0_f64;
                for i in 0..self.n_obs {
                    let d = y[i] - t_work[i];
                    let wi = self.eff_weight(i, cfg.prune_singletons);
                    diff_sq += wi * d * d;
                    y[i] = t_work[i];
                }
                let true_rel = diff_sq.sqrt() / scale;
                if true_rel <= cfg.tol * 10.0 {
                    return Ok(HdfeSolveInfo {
                        iterations: iter,
                        rel_residual: true_rel,
                        converged: true,
                    });
                }
                // Residual drifted; restart CG cleanly from true residual.
                for i in 0..self.n_obs {
                    r[i] = y[i] - t_work[i];
                }
                t_work.copy_from_slice(y);
                self.apply_symmetric_kaczmarz_in_place(
                    &mut t_work,
                    cfg.prune_singletons,
                    &mut group_buf,
                );
                for i in 0..self.n_obs {
                    r[i] = y[i] - t_work[i];
                }
                rho = self.weighted_dot(&r, &r, cfg.prune_singletons);
                p.copy_from_slice(&r);
                continue;
            }

            let beta = rho_next / rho;
            for i in 0..self.n_obs {
                p[i] = r[i] + beta * p[i];
            }
            rho = rho_next;
        }

        Err(HdfeError::DidNotConverge {
            max_iter: cfg.max_iter,
            residual: last_rel,
        })
    }

    /// Returns a newly allocated demeaned copy of `y`.
    pub fn demean_vec(&self, y: &[f64], cfg: &HdfeConfig) -> Result<Vec<f64>, HdfeError> {
        let mut out = y.to_vec();
        self.demean_col_in_place(&mut out, cfg)?;
        Ok(out)
    }

    /// Absorbs fixed effects from every column of an n x p matrix in parallel via Rayon.
    pub fn demean_matrix(
        &self,
        x: MatRef<'_, f64>,
        cfg: &HdfeConfig,
    ) -> Result<Mat<f64>, HdfeError> {
        let (n, p) = (x.nrows(), x.ncols());
        if n != self.n_obs {
            return Err(HdfeError::VectorLengthMismatch {
                actual: n,
                expected: self.n_obs,
            });
        }
        if p == 0 {
            return Ok(Mat::zeros(n, 0));
        }

        let cols: Result<Vec<Vec<f64>>, HdfeError> = (0..p)
            .into_par_iter()
            .map(|j| {
                let mut col = Vec::with_capacity(n);
                for i in 0..n {
                    col.push(x[(i, j)]);
                }
                self.demean_col_in_place(&mut col, cfg)?;
                Ok(col)
            })
            .collect();

        let cols = cols?;
        let mut out = Mat::<f64>::zeros(n, p);
        for (j, col) in cols.into_iter().enumerate() {
            for i in 0..n {
                out[(i, j)] = col[i];
            }
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Internal Kaczmarz Operators & Weighted Inner Products
    // -----------------------------------------------------------------------

    fn solve_map_in_place(
        &self,
        y: &mut [f64],
        cfg: &HdfeConfig,
        scale: f64,
        group_buf: &mut [f64],
    ) -> Result<HdfeSolveInfo, HdfeError> {
        let mut prev = vec![0.0_f64; self.n_obs];
        let mut last_rel = f64::INFINITY;

        for iter in 1..=cfg.max_iter {
            prev.copy_from_slice(y);
            self.apply_symmetric_kaczmarz_in_place(y, cfg.prune_singletons, group_buf);

            let mut diff_sq = 0.0_f64;
            for i in 0..self.n_obs {
                let d = y[i] - prev[i];
                let wi = self.eff_weight(i, cfg.prune_singletons);
                diff_sq += wi * d * d;
            }
            last_rel = diff_sq.sqrt() / scale;
            if last_rel <= cfg.tol {
                return Ok(HdfeSolveInfo {
                    iterations: iter,
                    rel_residual: last_rel,
                    converged: true,
                });
            }
        }
        Err(HdfeError::DidNotConverge {
            max_iter: cfg.max_iter,
            residual: last_rel,
        })
    }

    /// Applies the W-symmetric sweep T = Q_0 Q_1 ... Q_{M-1} ... Q_1 Q_0 in place.
    fn apply_symmetric_kaczmarz_in_place(
        &self,
        v: &mut [f64],
        prune_singletons: bool,
        group_buf: &mut [f64],
    ) {
        let m = self.factors.len();
        for f in 0..m {
            self.project_single_factor_in_place(v, f, prune_singletons, group_buf);
        }
        for f in (0..m.saturating_sub(1)).rev() {
            self.project_single_factor_in_place(v, f, prune_singletons, group_buf);
        }
    }

    /// Applies Q_m = I - P_m in place using the caller's scratch buffer.
    fn project_single_factor_in_place(
        &self,
        v: &mut [f64],
        factor_idx: usize,
        prune_singletons: bool,
        group_buf: &mut [f64],
    ) {
        let fac = &self.factors[factor_idx];
        let sums = &mut group_buf[..fac.n_groups];
        sums.fill(0.0);

        match (&self.weights, prune_singletons) {
            (None, true) => {
                for i in 0..self.n_obs {
                    if self.active_mask[i] {
                        sums[fac.obs_group[i]] += v[i];
                    }
                }
                for g in 0..fac.n_groups {
                    sums[g] *= fac.inv_group_weight[g];
                }
                for i in 0..self.n_obs {
                    if self.active_mask[i] {
                        v[i] -= sums[fac.obs_group[i]];
                    } else {
                        v[i] = 0.0;
                    }
                }
            }
            (Some(w), true) => {
                for i in 0..self.n_obs {
                    if self.active_mask[i] {
                        sums[fac.obs_group[i]] += w[i] * v[i];
                    }
                }
                for g in 0..fac.n_groups {
                    sums[g] *= fac.inv_group_weight[g];
                }
                for i in 0..self.n_obs {
                    if self.active_mask[i] {
                        v[i] -= sums[fac.obs_group[i]];
                    } else {
                        v[i] = 0.0;
                    }
                }
            }
            (w_opt, false) => {
                // Unpruned fallback: compute full group weight sums on the fly.
                let mut w_sums = vec![0.0_f64; fac.n_groups];
                for i in 0..self.n_obs {
                    let wi = w_opt.as_ref().map_or(1.0, |w| w[i]);
                    let g = fac.obs_group[i];
                    sums[g] += wi * v[i];
                    w_sums[g] += wi;
                }
                for g in 0..fac.n_groups {
                    if w_sums[g] > 0.0 {
                        sums[g] /= w_sums[g];
                    }
                }
                for i in 0..self.n_obs {
                    v[i] -= sums[fac.obs_group[i]];
                }
            }
        }
    }

    #[inline]
    fn eff_weight(&self, i: usize, prune_singletons: bool) -> f64 {
        if prune_singletons && !self.active_mask[i] {
            return 0.0;
        }
        self.weights.as_ref().map_or(1.0, |w| w[i])
    }

    fn weighted_dot(&self, a: &[f64], b: &[f64], prune_singletons: bool) -> f64 {
        let mut acc = 0.0_f64;
        for i in 0..self.n_obs {
            let wi = self.eff_weight(i, prune_singletons);
            acc += wi * a[i] * b[i];
        }
        acc
    }

    fn weighted_norm(&self, a: &[f64], prune_singletons: bool) -> f64 {
        self.weighted_dot(a, a, prune_singletons).sqrt()
    }

    fn max_group_count(&self) -> usize {
        self.factors.iter().map(|f| f.n_groups).max().unwrap_or(0)
    }
}

/// Computes exact rank of absorbed FEs for M = 0, 1, 2 (via bipartite connected components)
/// and a tight upper bound for M >= 3.
fn compute_absorbed_dof(factors: &[FactorLevelMap], active_mask: &[bool]) -> usize {
    let m = factors.len();
    if m == 0 {
        return 0;
    }
    if m == 1 {
        return factors[0].n_active_groups;
    }

    // Exact connected components across the first two FE dimensions via Union-Find.
    let g0 = factors[0].n_groups;
    let g1 = factors[1].n_groups;
    let total_nodes = g0 + g1;
    let mut parent: Vec<usize> = (0..total_nodes).collect();
    let mut touched = vec![false; total_nodes];

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for (i, &is_active) in active_mask.iter().enumerate() {
        if !is_active {
            continue;
        }
        let u = factors[0].obs_group[i];
        let v = g0 + factors[1].obs_group[i];
        touched[u] = true;
        touched[v] = true;
        let ru = find(&mut parent, u);
        let rv = find(&mut parent, v);
        if ru != rv {
            parent[ru] = rv;
        }
    }

    let mut components = 0usize;
    for node in 0..total_nodes {
        if touched[node] && find(&mut parent, node) == node {
            components += 1;
        }
    }

    let mut dof =
        (factors[0].n_active_groups + factors[1].n_active_groups).saturating_sub(components);
    for fac in factors.iter().skip(2) {
        dof += fac.n_active_groups.saturating_sub(1);
    }
    dof
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::SpSolver;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn cg_kaczmarz_matches_exact_dummy_wls_on_unbalanced_three_way_panel() {
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let (n_f0, n_f1, n_f2) = (12usize, 6usize, 4usize);

        let mut f0 = Vec::new();
        let mut f1 = Vec::new();
        let mut f2 = Vec::new();
        let mut y = Vec::new();
        let mut w = Vec::new();

        for i in 0..n_f0 {
            for t in 0..n_f1 {
                if rng.gen::<f64>() < 0.25 {
                    continue; // Unbalanced missing cells
                }
                f0.push(i as u32);
                f1.push(t as u32);
                f2.push(((i + 2 * t) % n_f2) as u32);
                y.push(rng.gen_range(-5.0..5.0));
                w.push(rng.gen_range(0.5..3.0));
            }
        }
        let n = y.len();

        // Exact weighted dummy projection via normal equations (D^T W D + eps I) delta = D^T W y.
        // Drop reference column from f1 and f2 so D has full column rank on this connected graph.
        let p_d = n_f0 + (n_f1 - 1) + (n_f2 - 1);
        let mut d_mat = Mat::<f64>::zeros(n, p_d);
        for row in 0..n {
            d_mat[(row, f0[row] as usize)] = 1.0;
            if f1[row] > 0 {
                d_mat[(row, n_f0 + (f1[row] as usize - 1))] = 1.0;
            }
            if f2[row] > 0 {
                d_mat[(row, n_f0 + (n_f1 - 1) + (f2[row] as usize - 1))] = 1.0;
            }
        }
        let mut dtwd = Mat::<f64>::zeros(p_d, p_d);
        let mut dtwy = Mat::<f64>::zeros(p_d, 1);
        for row in 0..n {
            let wi = w[row];
            for r in 0..p_d {
                let dr = d_mat[(row, r)];
                if dr == 0.0 {
                    continue;
                }
                dtwy[(r, 0)] += wi * dr * y[row];
                for c in r..p_d {
                    dtwd[(r, c)] += wi * dr * d_mat[(row, c)];
                }
            }
        }
        for r in 0..p_d {
            for c in (r + 1)..p_d {
                dtwd[(c, r)] = dtwd[(r, c)];
            }
        }
        let delta = dtwd.partial_piv_lu().solve(dtwy.as_ref());
        let mut exact_resid = vec![0.0_f64; n];
        for row in 0..n {
            let mut fit = 0.0;
            for j in 0..p_d {
                fit += d_mat[(row, j)] * delta[(j, 0)];
            }
            exact_resid[row] = y[row] - fit;
        }

        let solver = HdfeSolver::new(&[&f0, &f1, &f2], n, Some(&w)).unwrap();
        assert_eq!(solver.n_singletons(), 0);

        let mut y_cg = y.clone();
        let info_cg = solver
            .demean_col_in_place(&mut y_cg, &HdfeConfig::default())
            .unwrap();

        let mut y_map = y.clone();
        let map_cfg = HdfeConfig {
            use_cg: false,
            ..Default::default()
        };
        let info_map = solver.demean_col_in_place(&mut y_map, &map_cfg).unwrap();

        assert!(info_cg.converged && info_map.converged);
        assert!(
            info_cg.iterations <= info_map.iterations,
            "CG ({}) should not take more iterations than MAP ({})",
            info_cg.iterations,
            info_map.iterations
        );

        for row in 0..n {
            assert!(
                (y_cg[row] - exact_resid[row]).abs() < 1e-8,
                "row {row}: cg={} exact={}",
                y_cg[row],
                exact_resid[row]
            );
            assert!((y_cg[row] - y_map[row]).abs() < 1e-8);
        }
    }

    #[test]
    fn iterative_singleton_pruning_eliminates_cascading_singletons_and_computes_exact_dof() {
        // Core 2x2 connected block: units {0, 1} x times {0, 1} (4 obs, 1 component -> DOF = 2+2-1 = 3).
        // Row 4: unit 2 at time 2 -> direct singleton in unit 2.
        // Row 5: unit 3 at time 2 -> also direct singleton in unit 3 (cascading removes time 2).
        // Row 6: unit 4 at time 0 -> direct singleton in unit 4.
        let units = [0u32, 0, 1, 1, 2, 3, 4];
        let times = [0u32, 1, 0, 1, 2, 2, 0];
        let mut y = [1.0, 2.0, 4.0, 7.0, 99.0, -50.0, 12.0];

        let solver = HdfeSolver::new(&[&units, &times], y.len(), None).unwrap();
        assert_eq!(solver.n_singletons(), 3);
        assert_eq!(
            solver.active_mask(),
            &[true, true, true, true, false, false, false]
        );
        assert_eq!(solver.absorbed_dof(), 3);

        solver
            .demean_col_in_place(&mut y, &HdfeConfig::default())
            .unwrap();
        // Pruned singletons become exact 0; core 2x2 residuals sum to 0 along every row and column.
        assert_eq!(y[4], 0.0);
        assert_eq!(y[5], 0.0);
        assert_eq!(y[6], 0.0);
        assert!((y[0] + y[1]).abs() < 1e-12);
        assert!((y[2] + y[3]).abs() < 1e-12);
        assert!((y[0] + y[2]).abs() < 1e-12);
        assert!((y[1] + y[3]).abs() < 1e-12);
    }

    #[test]
    fn demean_matrix_orthogonalizes_all_columns_in_parallel() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let (nu, nt, p) = (30usize, 10usize, 6usize);
        let n = nu * nt;
        let u: Vec<u32> = (0..n).map(|i| (i / nt) as u32).collect();
        let t: Vec<u32> = (0..n).map(|i| (i % nt) as u32).collect();
        let mut x = Mat::<f64>::zeros(n, p);
        for i in 0..n {
            for j in 0..p {
                x[(i, j)] = (u[i] as f64) * 0.5 - (t[i] as f64) + rng.gen_range(-1.0..1.0);
            }
        }

        let solver = HdfeSolver::new(&[&u, &t], n, None).unwrap();
        let xd = solver
            .demean_matrix(x.as_ref(), &HdfeConfig::default())
            .unwrap();

        for j in 0..p {
            for ui in 0..nu {
                let sum_u: f64 = (0..nt).map(|ti| xd[(ui * nt + ti, j)]).sum();
                assert!(sum_u.abs() < 1e-10);
            }
            for ti in 0..nt {
                let sum_t: f64 = (0..nu).map(|ui| xd[(ui * nt + ti, j)]).sum();
                assert!(sum_t.abs() < 1e-10);
            }
        }
    }
}

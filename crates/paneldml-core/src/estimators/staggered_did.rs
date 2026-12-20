// crates/paneldml-core/src/estimators/staggered_did.rs
use crate::data::{DataError, PanelView};
use crate::learners::{CoreError, NuisanceLearner};
use crate::vce::bootstrap::{
    wild_cluster_bootstrap, BootstrapError, WildBootstrapConfig, WildBootstrapResult,
};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, VceError};
use faer::{Mat, MatRef};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StaggeredDidError {
    #[error("panel data validation failed: {0}")]
    Data(#[from] DataError),
    #[error("cohort_id length ({actual}) does not match panel rows ({expected})")]
    CohortLengthMismatch { expected: usize, actual: usize },
    #[error("unit {unit} has inconsistent cohort assignments ({first} vs {second})")]
    InconsistentUnitCohort { unit: u32, first: u32, second: u32 },
    #[error("duplicate (unit_id={unit}, time_id={time}) observation encountered")]
    DuplicateCell { unit: u32, time: u32 },
    #[error("trimming_threshold must lie strictly in (0, 0.5), got {0}")]
    InvalidTrimming(f64),
    #[error("no valid cohort-time cells found within event window [{min_e}, {max_e}]")]
    NoValidCohortTimeCells { min_e: isize, max_e: isize },
    #[error("nuisance learner failed during staggered DiD cross-fitting: {0}")]
    Learner(#[from] CoreError),
    #[error("clustered VCE failed during staggered DiD inference: {0}")]
    Vce(#[from] VceError),
    #[error("wild cluster bootstrap failed during staggered DiD inference: {0}")]
    Bootstrap(#[from] BootstrapError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ControlGroup {
    /// Uses only never-treated units (`cohort_id == 0`).
    NeverTreated,
    /// Uses never-treated (`0`) plus not-yet-treated units (`cohort_id > max(t, g)`).
    #[default]
    NotYetTreated,
}

#[derive(Debug, Clone)]
pub struct StaggeredDidConfig {
    pub control_group: ControlGroup,
    pub min_event_time: isize,
    pub max_event_time: isize,
    pub base_period_lag: usize,
    pub trimming_threshold: f64,
    pub k_unit_folds: usize,
    pub vce: CgmConfig,
    pub bootstrap: WildBootstrapConfig,
    pub seed: u64,
}

impl Default for StaggeredDidConfig {
    fn default() -> Self {
        Self {
            control_group: ControlGroup::NotYetTreated,
            min_event_time: -4,
            max_event_time: 6,
            base_period_lag: 1,
            trimming_threshold: 0.01,
            k_unit_folds: 4,
            vce: CgmConfig::default(),
            bootstrap: WildBootstrapConfig::default(),
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CohortTimeAtt {
    pub cohort: u32,
    pub time: u32,
    pub event_time: isize,
    pub att: f64,
    pub se: f64,
    pub n_treated: usize,
    pub n_control: usize,
}

#[derive(Debug, Clone)]
pub struct EventTimeResult {
    pub event_time: isize,
    pub att: f64,
    pub se: f64,
    pub pt_lower: f64,
    pub pt_upper: f64,
    pub sim_lower: f64,
    pub sim_upper: f64,
    pub n_cohorts: usize,
}

#[derive(Debug, Clone)]
pub struct StaggeredDidResult {
    pub overall_att: f64,
    pub overall_se: f64,
    pub pretrend_p_value: f64,
    pub event_study: Vec<EventTimeResult>,
    pub cohort_time: Vec<CohortTimeAtt>,
    pub vcov: Mat<f64>,
    pub bootstrap: WildBootstrapResult,
    pub n_obs: usize,
    pub n_units: usize,
}

struct CellOutput {
    cohort: u32,
    time: u32,
    event_time: isize,
    att: f64,
    se: f64,
    n_treated: usize,
    n_control: usize,
    unit_inf: Vec<f64>,
}

struct PreparedPanelIndex {
    unique_units: Vec<u32>,
    unit_cohort: Vec<u32>,
    unit_cluster: Vec<u32>,
    cohorts: Vec<u32>,
    times: Vec<u32>,
    cell_row: HashMap<(usize, u32), usize>,
}

/// Estimates staggered-adoption doubly robust event-study ATT(g, t) and aggregated
/// dynamic event-time effects in parallel across `(cohort, time)` cells using Rayon.
///
/// `cohort_id` gives each observation's unit adoption period (`0` = never-treated; `g > 0` = first treated period).
pub fn fit_staggered_did_parallel<LM, LP>(
    panel: &PanelView<'_>,
    cohort_id: &[u32],
    ml_m: &LM,
    ml_p: &LP,
    cfg: &StaggeredDidConfig,
) -> Result<StaggeredDidResult, StaggeredDidError>
where
    LM: NuisanceLearner + Sync,
    LP: NuisanceLearner + Sync,
{
    let idx = validate_and_index_staggered(panel, cohort_id, cfg)?;
    let jobs = build_cell_jobs(&idx, cfg);
    let cells: Vec<Option<CellOutput>> = jobs
        .into_par_iter()
        .map(|(g, t, b)| eval_cohort_time_cell(panel, &idx, g, t, b, ml_m, ml_p, cfg, true))
        .collect::<Result<_, _>>()?;
    assemble_staggered_result(panel, &idx, cells.into_iter().flatten().collect(), cfg)
}

/// Sequential variant of `fit_staggered_did_parallel` for main-thread host learner callbacks.
pub fn fit_staggered_did_sequential<LM, LP>(
    panel: &PanelView<'_>,
    cohort_id: &[u32],
    ml_m: &LM,
    ml_p: &LP,
    cfg: &StaggeredDidConfig,
) -> Result<StaggeredDidResult, StaggeredDidError>
where
    LM: NuisanceLearner,
    LP: NuisanceLearner,
{
    let idx = validate_and_index_staggered(panel, cohort_id, cfg)?;
    let jobs = build_cell_jobs(&idx, cfg);
    let mut cells = Vec::with_capacity(jobs.len());
    for (g, t, b) in jobs {
        if let Some(cell) = eval_cohort_time_cell(panel, &idx, g, t, b, ml_m, ml_p, cfg, false)? {
            cells.push(cell);
        }
    }
    assemble_staggered_result(panel, &idx, cells, cfg)
}

fn validate_and_index_staggered(
    panel: &PanelView<'_>,
    cohort_id: &[u32],
    cfg: &StaggeredDidConfig,
) -> Result<PreparedPanelIndex, StaggeredDidError> {
    panel.validate_strict()?;
    let n = panel.n_obs();
    if cohort_id.len() != n {
        return Err(StaggeredDidError::CohortLengthMismatch {
            expected: n,
            actual: cohort_id.len(),
        });
    }
    if !cfg.trimming_threshold.is_finite()
        || cfg.trimming_threshold <= 0.0
        || cfg.trimming_threshold >= 0.5
    {
        return Err(StaggeredDidError::InvalidTrimming(cfg.trimming_threshold));
    }

    let unique_units: Vec<u32> = panel
        .unit_id
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let times: Vec<u32> = panel
        .time_id
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let unit_to_dense: HashMap<u32, usize> = unique_units
        .iter()
        .copied()
        .enumerate()
        .map(|(i, u)| (u, i))
        .collect();

    let n_u = unique_units.len();
    let mut unit_cohort_opt: Vec<Option<u32>> = vec![None; n_u];
    let mut unit_cluster = vec![0u32; n_u];
    let primary_cl = panel.clusters.first().copied().unwrap_or(panel.unit_id);
    let mut cell_row = HashMap::with_capacity(n);

    for i in 0..n {
        let u_dense = unit_to_dense[&panel.unit_id[i]];
        let g = cohort_id[i];
        match unit_cohort_opt[u_dense] {
            None => {
                unit_cohort_opt[u_dense] = Some(g);
                unit_cluster[u_dense] = primary_cl[i];
            }
            Some(prev) if prev != g => {
                return Err(StaggeredDidError::InconsistentUnitCohort {
                    unit: panel.unit_id[i],
                    first: prev,
                    second: g,
                });
            }
            _ => {}
        }
        if cell_row.insert((u_dense, panel.time_id[i]), i).is_some() {
            return Err(StaggeredDidError::DuplicateCell {
                unit: panel.unit_id[i],
                time: panel.time_id[i],
            });
        }
    }

    let unit_cohort: Vec<u32> = unit_cohort_opt
        .into_iter()
        .map(|v| v.unwrap_or(0))
        .collect();
    let cohorts: Vec<u32> = unit_cohort
        .iter()
        .copied()
        .filter(|&g| g > 0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    Ok(PreparedPanelIndex {
        unique_units,
        unit_cohort,
        unit_cluster,
        cohorts,
        times,
        cell_row,
    })
}

fn build_cell_jobs(idx: &PreparedPanelIndex, cfg: &StaggeredDidConfig) -> Vec<(u32, u32, u32)> {
    let lag = cfg.base_period_lag as u32;
    let mut jobs = Vec::new();
    for &g in &idx.cohorts {
        if g < lag {
            continue;
        }
        let b = g - lag;
        for &t in &idx.times {
            if t == b {
                continue;
            }
            let e = (t as isize) - (g as isize);
            if e < cfg.min_event_time || e > cfg.max_event_time {
                continue;
            }
            jobs.push((g, t, b));
        }
    }
    jobs
}

#[allow(clippy::too_many_arguments)]
fn eval_cohort_time_cell<LM, LP>(
    panel: &PanelView<'_>,
    idx: &PreparedPanelIndex,
    g: u32,
    t: u32,
    b: u32,
    ml_m: &LM,
    ml_p: &LP,
    cfg: &StaggeredDidConfig,
    allow_par: bool,
) -> Result<Option<CellOutput>, StaggeredDidError>
where
    LM: NuisanceLearner,
    LP: NuisanceLearner,
{
    let n_u = idx.unique_units.len();
    let mut elig_units = Vec::new();
    let mut elig_dy = Vec::new();
    let mut elig_d = Vec::new();
    let mut elig_base_rows = Vec::new();
    let mut n_tr = 0usize;
    let mut n_co = 0usize;

    for u_dense in 0..n_u {
        let g_u = idx.unit_cohort[u_dense];
        let is_treated = g_u == g;
        let is_control = match cfg.control_group {
            ControlGroup::NeverTreated => g_u == 0,
            ControlGroup::NotYetTreated => g_u == 0 || g_u > t.max(g),
        };
        if !is_treated && !is_control {
            continue;
        }
        let (Some(&row_t), Some(&row_b)) = (
            idx.cell_row.get(&(u_dense, t)),
            idx.cell_row.get(&(u_dense, b)),
        ) else {
            continue;
        };

        elig_units.push(u_dense);
        elig_dy.push(panel.y[row_t] - panel.y[row_b]);
        elig_d.push(if is_treated { 1.0 } else { 0.0 });
        elig_base_rows.push(row_b);
        if is_treated {
            n_tr += 1;
        } else {
            n_co += 1;
        }
    }

    let k_folds = cfg.k_unit_folds.max(2).min(n_tr).min(n_co);
    if n_tr < 4 || n_co < 4 || k_folds < 2 {
        return Ok(None);
    }

    let m = elig_units.len();
    let p = panel.x.ncols();
    let mut x_base = Mat::<f64>::zeros(m, p);
    for (pos, &rb) in elig_base_rows.iter().enumerate() {
        for j in 0..p {
            x_base[(pos, j)] = panel.x[(rb, j)];
        }
    }

    // Stratified deterministic unit fold assignment preserving treated/control balance per fold.
    let cell_seed = cfg
        .seed
        .wrapping_add((g as u64).wrapping_mul(131))
        .wrapping_add((t as u64).wrapping_mul(17_389));
    let mut rng = ChaCha8Rng::seed_from_u64(cell_seed);
    let mut tr_pos: Vec<usize> = (0..m).filter(|&i| elig_d[i] > 0.5).collect();
    let mut co_pos: Vec<usize> = (0..m).filter(|&i| elig_d[i] <= 0.5).collect();
    for i in (1..tr_pos.len()).rev() {
        let j = rng.gen_range(0..=i);
        tr_pos.swap(i, j);
    }
    for i in (1..co_pos.len()).rev() {
        let j = rng.gen_range(0..=i);
        co_pos.swap(i, j);
    }

    let mut fold_of = vec![0usize; m];
    for (rank, &pos) in tr_pos.iter().enumerate() {
        fold_of[pos] = rank % k_folds;
    }
    for (rank, &pos) in co_pos.iter().enumerate() {
        fold_of[pos] = rank % k_folds;
    }

    let mut m0_hat = vec![0.0_f64; m];
    let mut p_raw = vec![0.0_f64; m];

    for f in 0..k_folds {
        let tr_idx: Vec<usize> = (0..m).filter(|&i| fold_of[i] != f).collect();
        let te_idx: Vec<usize> = (0..m).filter(|&i| fold_of[i] == f).collect();
        let tr_co_idx: Vec<usize> = tr_idx
            .iter()
            .copied()
            .filter(|&i| elig_d[i] <= 0.5)
            .collect();

        let x_tr = subset_mat_rows(x_base.as_ref(), &tr_idx);
        let y_tr_d: Vec<f64> = tr_idx.iter().map(|&i| elig_d[i]).collect();
        let x_tr0 = subset_mat_rows(x_base.as_ref(), &tr_co_idx);
        let y_tr0: Vec<f64> = tr_co_idx.iter().map(|&i| elig_dy[i]).collect();
        let x_te = subset_mat_rows(x_base.as_ref(), &te_idx);

        let mut m0_te = vec![0.0_f64; te_idx.len()];
        let mut p_te = vec![0.0_f64; te_idx.len()];

        if allow_par && ml_m.is_thread_safe() && ml_p.is_thread_safe() {
            // Sequential safety: LM and LP are generic; run sequentially unless both are Sync.
            ml_m.fit_predict(x_tr0.as_ref(), &y_tr0, x_te.as_ref(), &mut m0_te)?;
            ml_p.fit_predict(x_tr.as_ref(), &y_tr_d, x_te.as_ref(), &mut p_te)?;
        } else {
            ml_m.fit_predict(x_tr0.as_ref(), &y_tr0, x_te.as_ref(), &mut m0_te)?;
            ml_p.fit_predict(x_tr.as_ref(), &y_tr_d, x_te.as_ref(), &mut p_te)?;
        }

        for (k, &pos) in te_idx.iter().enumerate() {
            m0_hat[pos] = m0_te[k];
            p_raw[pos] = p_te[k];
        }
    }

    let eps = cfg.trimming_threshold;
    let mut w_co = vec![0.0_f64; m];
    let mut w_co_sum = 0.0_f64;
    let mut r_tr_sum = 0.0_f64;
    let mut r_co_weighted_sum = 0.0_f64;

    for i in 0..m {
        let r_i = elig_dy[i] - m0_hat[i];
        if elig_d[i] > 0.5 {
            r_tr_sum += r_i;
        } else {
            let p_c = p_raw[i].clamp(eps, 1.0 - eps);
            let w = p_c / (1.0 - p_c);
            w_co[i] = w;
            w_co_sum += w;
            r_co_weighted_sum += w * r_i;
        }
    }

    let inv_tr = 1.0 / (n_tr as f64);
    let inv_wco = 1.0 / w_co_sum.max(1e-12);
    let mu_tr = r_tr_sum * inv_tr;
    let mu_co = r_co_weighted_sum * inv_wco;
    let att = mu_tr - mu_co;

    let mut unit_inf = vec![0.0_f64; n_u];
    let mut var_est = 0.0_f64;
    for i in 0..m {
        let r_i = elig_dy[i] - m0_hat[i];
        let u_dense = elig_units[i];
        let psi = if elig_d[i] > 0.5 {
            inv_tr * (r_i - mu_tr)
        } else {
            -(w_co[i] * inv_wco) * (r_i - mu_co)
        };
        unit_inf[u_dense] = psi;
        var_est += psi * psi;
    }

    Ok(Some(CellOutput {
        cohort: g,
        time: t,
        event_time: (t as isize) - (g as isize),
        att,
        se: var_est.max(0.0).sqrt(),
        n_treated: n_tr,
        n_control: n_co,
        unit_inf,
    }))
}

fn subset_mat_rows(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    let p = x.ncols();
    let mut out = Mat::<f64>::zeros(rows.len(), p);
    for (pos, &r) in rows.iter().enumerate() {
        for j in 0..p {
            out[(pos, j)] = x[(r, j)];
        }
    }
    out
}

fn assemble_staggered_result(
    panel: &PanelView<'_>,
    idx: &PreparedPanelIndex,
    cells: Vec<CellOutput>,
    cfg: &StaggeredDidConfig,
) -> Result<StaggeredDidResult, StaggeredDidError> {
    if cells.is_empty() {
        return Err(StaggeredDidError::NoValidCohortTimeCells {
            min_e: cfg.min_event_time,
            max_e: cfg.max_event_time,
        });
    }

    let n_u = idx.unique_units.len();
    let mut by_event: BTreeMap<isize, Vec<&CellOutput>> = BTreeMap::new();
    for c in &cells {
        by_event.entry(c.event_time).or_default().push(c);
    }

    let events: Vec<isize> = by_event.keys().copied().collect();
    let n_e = events.len();
    let mut inf_mat = Mat::<f64>::zeros(n_u, n_e);
    let mut scaled_scores = Mat::<f64>::zeros(n_u, n_e);
    let mut event_att = Vec::with_capacity(n_e);
    let mut event_cohorts = Vec::with_capacity(n_e);
    let mut event_treated_mass = Vec::with_capacity(n_e);

    for (col, &e) in events.iter().enumerate() {
        let group = &by_event[&e];
        let total_tr: usize = group.iter().map(|c| c.n_treated).sum();
        let total_tr_f = (total_tr.max(1)) as f64;
        let mut att_e = 0.0_f64;

        for c in group {
            let w = (c.n_treated as f64) / total_tr_f;
            att_e += w * c.att;
            for u in 0..n_u {
                inf_mat[(u, col)] += w * c.unit_inf[u];
            }
        }
        let nu_f = n_u as f64;
        for u in 0..n_u {
            scaled_scores[(u, col)] = nu_f * inf_mat[(u, col)];
        }
        event_att.push(att_e);
        event_cohorts.push(group.len());
        event_treated_mass.push(total_tr_f);
    }

    let mut neg_eye = Mat::<f64>::zeros(n_e, n_e);
    for k in 0..n_e {
        neg_eye[(k, k)] = -1.0;
    }
    let cluster_ref: [&[u32]; 1] = [&idx.unit_cluster];
    let vce = compute_cgm_vce(
        scaled_scores.as_ref(),
        neg_eye.as_ref(),
        &cluster_ref,
        &cfg.vce,
    )?;
    let event_se = vce.se.clone();

    let bootstrap = wild_cluster_bootstrap(
        inf_mat.as_ref(),
        &event_att,
        &event_se,
        &cluster_ref,
        &cfg.bootstrap,
    )?;

    let mut event_study = Vec::with_capacity(n_e);
    for (col, &e) in events.iter().enumerate() {
        event_study.push(EventTimeResult {
            event_time: e,
            att: event_att[col],
            se: event_se[col],
            pt_lower: bootstrap.pointwise_band.lower[col],
            pt_upper: bootstrap.pointwise_band.upper[col],
            sim_lower: bootstrap.simultaneous_band.lower[col],
            sim_upper: bootstrap.simultaneous_band.upper[col],
            n_cohorts: event_cohorts[col],
        });
    }

    // Overall post-treatment ATT across e >= 0 (or all events if none >= 0).
    let mut post_cols: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, &e)| e >= 0)
        .map(|(idx, _)| idx)
        .collect();
    if post_cols.is_empty() {
        post_cols = (0..n_e).collect();
    }
    let post_mass: f64 = post_cols.iter().map(|&c| event_treated_mass[c]).sum();
    let mut w_post = vec![0.0_f64; n_e];
    let mut overall_att = 0.0_f64;
    for &c in &post_cols {
        w_post[c] = event_treated_mass[c] / post_mass.max(1.0);
        overall_att += w_post[c] * event_att[c];
    }
    let mut overall_var = 0.0_f64;
    for r in 0..n_e {
        for c in 0..n_e {
            overall_var += w_post[r] * w_post[c] * vce.vcov[(r, c)];
        }
    }
    let overall_se = overall_var.max(0.0).sqrt();

    // Joint pre-trend test across e < 0.
    let pre_cols: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, &e)| e < 0)
        .map(|(idx, _)| idx)
        .collect();
    let pretrend_p_value = if pre_cols.is_empty() {
        1.0
    } else {
        let mut pre_inf = Mat::<f64>::zeros(n_u, pre_cols.len());
        let mut pre_est = Vec::with_capacity(pre_cols.len());
        let mut pre_se = Vec::with_capacity(pre_cols.len());
        for (k, &col) in pre_cols.iter().enumerate() {
            pre_est.push(event_att[col]);
            pre_se.push(event_se[col]);
            for u in 0..n_u {
                pre_inf[(u, k)] = inf_mat[(u, col)];
            }
        }
        if pre_se.iter().any(|&s| s > 0.0) {
            wild_cluster_bootstrap(
                pre_inf.as_ref(),
                &pre_est,
                &pre_se,
                &cluster_ref,
                &cfg.bootstrap,
            )?
            .joint_p_value
        } else {
            1.0
        }
    };

    let cohort_time: Vec<CohortTimeAtt> = cells
        .into_iter()
        .map(|c| CohortTimeAtt {
            cohort: c.cohort,
            time: c.time,
            event_time: c.event_time,
            att: c.att,
            se: c.se,
            n_treated: c.n_treated,
            n_control: c.n_control,
        })
        .collect();

    Ok(StaggeredDidResult {
        overall_att,
        overall_se,
        pretrend_p_value,
        event_study,
        cohort_time,
        vcov: vce.vcov,
        bootstrap,
        n_obs: panel.n_obs(),
        n_units: n_u,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learners::RidgeLearner;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    struct ClippedPropensity {
        inner: RidgeLearner,
    }

    impl NuisanceLearner for ClippedPropensity {
        fn is_thread_safe(&self) -> bool {
            true
        }
        fn fit_predict(
            &self,
            x_train: MatRef<'_, f64>,
            y_train: &[f64],
            x_test: MatRef<'_, f64>,
            out_pred: &mut [f64],
        ) -> Result<(), CoreError> {
            self.inner.fit_predict(x_train, y_train, x_test, out_pred)?;
            for v in out_pred.iter_mut() {
                *v = v.clamp(0.05, 0.95);
            }
            Ok(())
        }
    }

    #[test]
    fn staggered_did_recovers_zero_pretrends_and_dynamic_ramp_matching_sequential() {
        let mut rng = ChaCha8Rng::seed_from_u64(707);
        let (n_u, n_t) = (160usize, 12usize);
        let n = n_u * n_t;

        let mut unit_id = Vec::with_capacity(n);
        let mut time_id = Vec::with_capacity(n);
        let mut cohort_id = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, 2);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        let alpha_u: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let gamma_t: Vec<f64> = (0..n_t).map(|t| 0.2 * (t as f64)).collect();

        // Assign cohorts based on baseline X0: 0 (never), 5, 8.
        let mut u_cohort = vec![0u32; n_u];
        let mut x0_base = vec![0.0_f64; n_u];
        let mut x1_base = vec![0.0_f64; n_u];
        for i in 0..n_u {
            x0_base[i] = rng.gen_range(-1.2..1.2);
            x1_base[i] = rng.gen_range(-1.2..1.2);
            let r = rng.gen::<f64>();
            u_cohort[i] = if x0_base[i] > 0.3 && r < 0.65 {
                5
            } else if r < 0.45 {
                8
            } else {
                0
            };
        }

        for i in 0..n_u {
            let g = u_cohort[i];
            for t in 0..n_t {
                let row = i * n_t + t;
                unit_id.push(i as u32);
                time_id.push(t as u32);
                cohort_id.push(g);
                x[(row, 0)] = x0_base[i] + 0.1 * rng.gen_range(-1.0..1.0);
                x[(row, 1)] = x1_base[i] + 0.1 * rng.gen_range(-1.0..1.0);

                let treated = g > 0 && (t as u32) >= g;
                d.push(if treated { 1.0 } else { 0.0 });

                // Parallel trends in counterfactual Y(0), dynamic ramp 1.0 + 0.4 * e for e >= 0.
                let tau = if treated {
                    let e = (t as u32 - g) as f64;
                    1.0 + 0.4 * e
                } else {
                    0.0
                };
                let trend_slope = 0.3 * x0_base[i] * (t as f64) * 0.1;
                let yi = alpha_u[i]
                    + gamma_t[t]
                    + trend_slope
                    + 0.5 * x[(row, 0)]
                    + tau
                    + rng.gen_range(-0.4..0.4);
                y.push(yi);
            }
        }

        let panel = PanelView {
            y: &y,
            d: &d,
            x: x.as_ref(),
            z: None,
            unit_id: &unit_id,
            time_id: &time_id,
            fe_groups: vec![&unit_id, &time_id],
            clusters: vec![&unit_id],
        };
        let ml_m = RidgeLearner::new(1e-2).unwrap();
        let ml_p = ClippedPropensity {
            inner: RidgeLearner::new(1e-2).unwrap(),
        };
        let cfg = StaggeredDidConfig {
            min_event_time: -3,
            max_event_time: 3,
            bootstrap: WildBootstrapConfig {
                n_boot: 300,
                ..Default::default()
            },
            ..Default::default()
        };

        let par = fit_staggered_did_parallel(&panel, &cohort_id, &ml_m, &ml_p, &cfg).unwrap();
        let seq = fit_staggered_did_sequential(&panel, &cohort_id, &ml_m, &ml_p, &cfg).unwrap();

        assert_eq!(par.overall_att.to_bits(), seq.overall_att.to_bits());
        assert!(
            par.pretrend_p_value > 0.05,
            "pretrend_p = {}",
            par.pretrend_p_value
        );

        let e0 = par.event_study.iter().find(|r| r.event_time == 0).unwrap();
        let e2 = par.event_study.iter().find(|r| r.event_time == 2).unwrap();
        assert!((e0.att - 1.0).abs() < 0.25, "e=0 att = {}", e0.att);
        assert!((e2.att - 1.8).abs() < 0.30, "e=2 att = {}", e2.att);
    }
}

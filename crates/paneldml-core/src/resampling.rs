// crates/paneldml-core/src/resampling.rs
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::{BTreeSet, HashMap};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ResamplingError {
    #[error("cannot generate folds for an empty panel")]
    EmptyPanel,
    #[error("unit_id length ({units}) does not match time_id length ({times})")]
    LengthMismatch { units: usize, times: usize },
    #[error("invalid {axis} fold count {requested}: must be at least 2 and at most {available} unique {axis}s")]
    InvalidFoldCount {
        axis: &'static str,
        requested: usize,
        available: usize,
    },
    #[error("fold {fold_id} has zero training observations after applying embargo={embargo}; reduce k_time or embargo")]
    EmptyTrainFold { fold_id: usize, embargo: usize },
}

/// Leakage-free panel cross-fitting strategies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResamplingStrategy {
    /// Partition strictly by entity ID (eliminates within-unit serial-correlation leakage).
    UnitKFold { k_unit: usize },
    /// Partition sorted calendar periods into contiguous blocks with symmetric purging buffer.
    BlockTimeKFold { k_time: usize, embargo: usize },
    /// Checkerboard partition over both units and embargoed contiguous time blocks (Chiang et al., 2022).
    TwoWayKFold {
        k_unit: usize,
        k_time: usize,
        embargo: usize,
    },
}

/// Single cross-fitting split containing disjoint 0-based observation indices.
#[derive(Debug, Clone)]
pub struct PanelFold {
    pub fold_id: usize,
    pub unit_fold: Option<usize>,
    pub time_fold: Option<usize>,
    pub train_idx: Vec<usize>,
    pub test_idx: Vec<usize>,
}

/// Generates deterministic, panel-valid cross-fitting folds covering every observation in
/// `0..unit_id.len()` exactly once across all `test_idx` slices.
pub fn generate_folds(
    unit_id: &[u32],
    time_id: &[u32],
    strategy: ResamplingStrategy,
    seed: u64,
) -> Result<Vec<PanelFold>, ResamplingError> {
    let n = unit_id.len();
    if n == 0 {
        return Err(ResamplingError::EmptyPanel);
    }
    if time_id.len() != n {
        return Err(ResamplingError::LengthMismatch {
            units: n,
            times: time_id.len(),
        });
    }

    match strategy {
        ResamplingStrategy::UnitKFold { k_unit } => generate_unit_kfold(unit_id, k_unit, seed),
        ResamplingStrategy::BlockTimeKFold { k_time, embargo } => {
            generate_block_time_kfold(time_id, k_time, embargo)
        }
        ResamplingStrategy::TwoWayKFold {
            k_unit,
            k_time,
            embargo,
        } => generate_two_way_kfold(unit_id, time_id, k_unit, k_time, embargo, seed),
    }
}

/// Assigns unique units (sorted via BTreeSet, then deterministically shuffled) to `0..k_unit`.
fn assign_unit_folds(
    unit_id: &[u32],
    k_unit: usize,
    seed: u64,
) -> Result<Vec<usize>, ResamplingError> {
    let mut unique_units: Vec<u32> = unit_id
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let n_units = unique_units.len();

    if k_unit < 2 || k_unit > n_units {
        return Err(ResamplingError::InvalidFoldCount {
            axis: "unit",
            requested: k_unit,
            available: n_units,
        });
    }

    // Portable Fisher-Yates shuffle over ChaCha8Rng (identical across Rust/rand versions).
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for i in (1..n_units).rev() {
        let j = rng.gen_range(0..=i);
        unique_units.swap(i, j);
    }

    let unit_to_fold: HashMap<u32, usize> = unique_units
        .into_iter()
        .enumerate()
        .map(|(pos, uid)| (uid, pos % k_unit))
        .collect();

    Ok(unit_id.iter().map(|uid| unit_to_fold[uid]).collect())
}

/// Partitions sorted unique calendar periods into `k_time` contiguous blocks, returning
/// `(obs_time_fold, block_bounds)` where `block_bounds[l] = (t_min, t_max)`.
fn assign_contiguous_time_blocks(
    time_id: &[u32],
    k_time: usize,
) -> Result<(Vec<usize>, Vec<(u32, u32)>), ResamplingError> {
    let unique_times: Vec<u32> = time_id
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let n_times = unique_times.len();

    if k_time < 2 || k_time > n_times {
        return Err(ResamplingError::InvalidFoldCount {
            axis: "time",
            requested: k_time,
            available: n_times,
        });
    }

    let mut time_to_block: HashMap<u32, usize> = HashMap::with_capacity(n_times);
    let mut block_bounds = Vec::with_capacity(k_time);

    for l in 0..k_time {
        let start = (l * n_times) / k_time;
        let end = ((l + 1) * n_times) / k_time;
        let t_min = unique_times[start];
        let t_max = unique_times[end - 1];
        block_bounds.push((t_min, t_max));
        for &t_val in &unique_times[start..end] {
            time_to_block.insert(t_val, l);
        }
    }

    let obs_block = time_id.iter().map(|tid| time_to_block[tid]).collect();
    Ok((obs_block, block_bounds))
}

#[inline]
fn within_embargo_window(t_val: u32, t_min: u32, t_max: u32, embargo: usize) -> bool {
    let emb = embargo.min(u32::MAX as usize) as u32;
    let lo = t_min.saturating_sub(emb);
    let hi = t_max.saturating_add(emb);
    t_val >= lo && t_val <= hi
}

fn generate_unit_kfold(
    unit_id: &[u32],
    k_unit: usize,
    seed: u64,
) -> Result<Vec<PanelFold>, ResamplingError> {
    let n = unit_id.len();
    let obs_ufold = assign_unit_folds(unit_id, k_unit, seed)?;

    let mut folds = Vec::with_capacity(k_unit);
    for k in 0..k_unit {
        let mut train_idx = Vec::with_capacity(n);
        let mut test_idx = Vec::with_capacity(n / k_unit + 1);
        for (i, &uf) in obs_ufold.iter().enumerate() {
            if uf == k {
                test_idx.push(i);
            } else {
                train_idx.push(i);
            }
        }
        if test_idx.is_empty() {
            continue;
        }
        if train_idx.is_empty() {
            return Err(ResamplingError::EmptyTrainFold {
                fold_id: k,
                embargo: 0,
            });
        }
        folds.push(PanelFold {
            fold_id: folds.len(),
            unit_fold: Some(k),
            time_fold: None,
            train_idx,
            test_idx,
        });
    }
    Ok(folds)
}

fn generate_block_time_kfold(
    time_id: &[u32],
    k_time: usize,
    embargo: usize,
) -> Result<Vec<PanelFold>, ResamplingError> {
    let n = time_id.len();
    let (obs_tfold, bounds) = assign_contiguous_time_blocks(time_id, k_time)?;

    let mut folds = Vec::with_capacity(k_time);
    for l in 0..k_time {
        let (t_min, t_max) = bounds[l];
        let mut train_idx = Vec::with_capacity(n);
        let mut test_idx = Vec::with_capacity(n / k_time + 1);

        for i in 0..n {
            if obs_tfold[i] == l {
                test_idx.push(i);
            } else if !within_embargo_window(time_id[i], t_min, t_max, embargo) {
                train_idx.push(i);
            }
        }
        if test_idx.is_empty() {
            continue;
        }
        if train_idx.is_empty() {
            return Err(ResamplingError::EmptyTrainFold {
                fold_id: l,
                embargo,
            });
        }
        folds.push(PanelFold {
            fold_id: folds.len(),
            unit_fold: None,
            time_fold: Some(l),
            train_idx,
            test_idx,
        });
    }
    Ok(folds)
}

fn generate_two_way_kfold(
    unit_id: &[u32],
    time_id: &[u32],
    k_unit: usize,
    k_time: usize,
    embargo: usize,
    seed: u64,
) -> Result<Vec<PanelFold>, ResamplingError> {
    let n = unit_id.len();
    let obs_ufold = assign_unit_folds(unit_id, k_unit, seed)?;
    let (obs_tfold, bounds) = assign_contiguous_time_blocks(time_id, k_time)?;

    let mut folds = Vec::with_capacity(k_unit * k_time);
    for k in 0..k_unit {
        for l in 0..k_time {
            let (t_min, t_max) = bounds[l];
            let mut test_idx = Vec::new();
            let mut train_idx = Vec::new();

            for i in 0..n {
                if obs_ufold[i] == k && obs_tfold[i] == l {
                    test_idx.push(i);
                } else if obs_ufold[i] != k
                    && !within_embargo_window(time_id[i], t_min, t_max, embargo)
                {
                    train_idx.push(i);
                }
            }

            // On severely unbalanced panels, an empty checkerboard cell has no test rows to predict.
            if test_idx.is_empty() {
                continue;
            }
            let fid = folds.len();
            if train_idx.is_empty() {
                return Err(ResamplingError::EmptyTrainFold {
                    fold_id: fid,
                    embargo,
                });
            }

            folds.push(PanelFold {
                fold_id: fid,
                unit_fold: Some(k),
                time_fold: Some(l),
                train_idx,
                test_idx,
            });
        }
    }
    Ok(folds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn assert_complete_disjoint_test_partition(n: usize, folds: &[PanelFold]) {
        let mut seen = vec![0usize; n];
        for f in folds {
            for &idx in &f.test_idx {
                seen[idx] += 1;
            }
        }
        assert!(
            seen.iter().all(|&c| c == 1),
            "every observation must appear in exactly one test fold"
        );
    }

    #[test]
    fn unit_kfold_isolates_units_completely_and_is_deterministic() {
        let (nu, nt) = (25usize, 8usize);
        let n = nu * nt;
        let u: Vec<u32> = (0..n).map(|i| (i / nt) as u32).collect();
        let t: Vec<u32> = (0..n).map(|i| (i % nt) as u32).collect();

        let f1 = generate_folds(&u, &t, ResamplingStrategy::UnitKFold { k_unit: 5 }, 42).unwrap();
        let f2 = generate_folds(&u, &t, ResamplingStrategy::UnitKFold { k_unit: 5 }, 42).unwrap();

        assert_eq!(f1.len(), 5);
        assert_complete_disjoint_test_partition(n, &f1);

        for (a, b) in f1.iter().zip(&f2) {
            assert_eq!(a.test_idx, b.test_idx);
            assert_eq!(a.train_idx, b.train_idx);

            let test_units: HashSet<u32> = a.test_idx.iter().map(|&i| u[i]).collect();
            let train_units: HashSet<u32> = a.train_idx.iter().map(|&i| u[i]).collect();
            assert!(test_units.is_disjoint(&train_units));
        }
    }

    #[test]
    fn block_time_kfold_enforces_contiguous_blocks_and_calendar_embargo() {
        let (nu, nt) = (10usize, 12usize);
        let n = nu * nt;
        let u: Vec<u32> = (0..n).map(|i| (i / nt) as u32).collect();
        let t: Vec<u32> = (0..n).map(|i| (2000 + (i % nt)) as u32).collect();

        let embargo = 2usize;
        let folds = generate_folds(
            &u,
            &t,
            ResamplingStrategy::BlockTimeKFold { k_time: 4, embargo },
            42,
        )
        .unwrap();

        assert_eq!(folds.len(), 4);
        assert_complete_disjoint_test_partition(n, &folds);

        for f in &folds {
            let t_min = f.test_idx.iter().map(|&i| t[i]).min().unwrap();
            let t_max = f.test_idx.iter().map(|&i| t[i]).max().unwrap();
            // Verify contiguous 3-year blocks and strict calendar embargo separation.
            assert_eq!(t_max - t_min, 2);
            for &tr in &f.train_idx {
                let dist = if t[tr] < t_min {
                    t_min - t[tr]
                } else if t[tr] > t_max {
                    t[tr] - t_max
                } else {
                    0
                };
                assert!(
                    dist > embargo as u32,
                    "training period {} violated embargo={} against test block [{}..={}]",
                    t[tr],
                    embargo,
                    t_min,
                    t_max
                );
            }
        }
    }

    #[test]
    fn two_way_kfold_eliminates_both_unit_and_embargoed_time_leakage() {
        let (nu, nt) = (20usize, 10usize);
        let n = nu * nt;
        let u: Vec<u32> = (0..n).map(|i| (i / nt) as u32).collect();
        let t: Vec<u32> = (0..n).map(|i| (i % nt) as u32).collect();

        let embargo = 1usize;
        let folds = generate_folds(
            &u,
            &t,
            ResamplingStrategy::TwoWayKFold {
                k_unit: 4,
                k_time: 5,
                embargo,
            },
            99,
        )
        .unwrap();

        assert_eq!(folds.len(), 20);
        assert_complete_disjoint_test_partition(n, &folds);

        for f in &folds {
            let test_units: HashSet<u32> = f.test_idx.iter().map(|&i| u[i]).collect();
            let t_min = f.test_idx.iter().map(|&i| t[i]).min().unwrap();
            let t_max = f.test_idx.iter().map(|&i| t[i]).max().unwrap();

            for &tr in &f.train_idx {
                assert!(
                    !test_units.contains(&u[tr]),
                    "unit {} leaked into training fold",
                    u[tr]
                );
                assert!(
                    !within_embargo_window(t[tr], t_min, t_max, embargo),
                    "time {} within embargo window of [{}..={}] leaked into training fold",
                    t[tr],
                    t_min,
                    t_max
                );
            }
        }
    }

    #[test]
    fn excessive_embargo_returns_empty_train_fold_error() {
        let u = [0u32, 0, 0, 1, 1, 1];
        let t = [0u32, 1, 2, 0, 1, 2];
        let err = generate_folds(
            &u,
            &t,
            ResamplingStrategy::BlockTimeKFold {
                k_time: 3,
                embargo: 5,
            },
            42,
        )
        .unwrap_err();
        assert!(matches!(err, ResamplingError::EmptyTrainFold { .. }));
    }
}

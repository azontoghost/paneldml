// crates/paneldml-core/tests/plpr_leakage.rs
use faer::Mat;
use paneldml_core::data::{OwnedPanel, PanelView};
use paneldml_core::estimators::plpr::{
    fit_plpr_parallel, fit_plpr_sequential, FeStrategy, PlprConfig,
};
use paneldml_core::learners::RidgeLearner;
use paneldml_core::resampling::{generate_folds, ResamplingStrategy};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;

fn build_correlated_twoway_panel(
    n_units: usize,
    n_times: usize,
    theta_true: f64,
    seed: u64,
) -> OwnedPanel {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = n_units * n_times;
    let mut unit_id = Vec::with_capacity(n);
    let mut time_id = Vec::with_capacity(n);
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut d = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);

    let alpha_i: Vec<f64> = (0..n_units).map(|_| rng.gen_range(-1.5..1.5)).collect();
    let gamma_t: Vec<f64> = (0..n_times).map(|_| rng.gen_range(-1.0..1.0)).collect();

    for i in 0..n_units {
        for t in 0..n_times {
            let row = i * n_times + t;
            unit_id.push(i as u32);
            time_id.push(t as u32);
            let x1 = rng.gen_range(-1.5..1.5);
            let x2 = rng.gen_range(-1.5..1.5);
            x[(row, 0)] = x1;
            x[(row, 1)] = x2;

            let di = 0.6 * alpha_i[i] + 0.5 * gamma_t[t] + 0.8 * x1 - 0.5 * x2
                + rng.gen_range(-0.8..0.8);
            let yi = theta_true * di
                + alpha_i[i]
                + gamma_t[t]
                + 1.1 * x1
                + 0.7 * x2
                + rng.gen_range(-0.5..0.5);
            d.push(di);
            y.push(yi);
        }
    }

    let fe_groups = vec![unit_id.clone(), time_id.clone()];
    let clusters = vec![unit_id.clone(), time_id.clone()];
    OwnedPanel {
        y,
        d,
        x,
        z: None,
        unit_id,
        time_id,
        fe_groups,
        clusters,
    }
}

#[test]
fn two_way_kfold_has_zero_unit_and_time_embargo_leakage() {
    let (n_units, n_times) = (30usize, 20usize);
    let mut unit_id = Vec::with_capacity(n_units * n_times);
    let mut time_id = Vec::with_capacity(n_units * n_times);
    for u in 0..n_units {
        for t in 0..n_times {
            unit_id.push(u as u32);
            time_id.push(t as u32);
        }
    }

    let embargo = 2usize;
    let folds = generate_folds(
        &unit_id,
        &time_id,
        ResamplingStrategy::TwoWayKFold {
            k_unit: 5,
            k_time: 4,
            embargo,
        },
        123,
    )
    .unwrap();

    let mut seen_test = HashSet::new();
    for f in &folds {
        let train_units: HashSet<u32> = f.train_idx.iter().map(|&i| unit_id[i]).collect();
        let train_times: HashSet<u32> = f.train_idx.iter().map(|&i| time_id[i]).collect();
        for &row in &f.test_idx {
            assert!(
                seen_test.insert(row),
                "duplicate test assignment at row {row}"
            );
            assert!(
                !train_units.contains(&unit_id[row]),
                "unit leakage in fold {}",
                f.fold_id
            );
            let t_te = time_id[row];
            for dt in 0..=(embargo as u32) {
                assert!(!train_times.contains(&t_te.saturating_sub(dt)));
                assert!(!train_times.contains(&(t_te + dt)));
            }
        }
    }
    assert_eq!(seen_test.len(), unit_id.len());
}

#[test]
fn parallel_and_sequential_plpr_are_bit_identical() {
    let owned = build_correlated_twoway_panel(120, 10, 2.5, 999);
    let panel: PanelView<'_> = owned.as_view();
    let cfg = PlprConfig {
        fe_strategy: FeStrategy::Within,
        resampling: ResamplingStrategy::TwoWayKFold {
            k_unit: 4,
            k_time: 2,
            embargo: 0,
        },
        n_reps: 3,
        seed: 42,
        ..Default::default()
    };
    let learner = RidgeLearner::new(1e-2).unwrap();
    let par_res = fit_plpr_parallel(&panel, &learner, &learner, &cfg).unwrap();
    let seq_res = fit_plpr_sequential(&panel, &learner, &learner, &cfg).unwrap();

    assert!((par_res.theta - seq_res.theta).abs() < 1e-14);
    assert!((par_res.se - seq_res.se).abs() < 1e-14);
    assert!((par_res.theta - 2.5).abs() < 0.08);
    assert!((par_res.theta - 2.5).abs() / par_res.se < 2.5);
}

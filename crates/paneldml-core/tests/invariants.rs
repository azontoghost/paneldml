// crates/paneldml-core/tests/invariants.rs
use faer::Mat;
use paneldml_core::fe::hdfe::{HdfeConfig, HdfeSolver};
use paneldml_core::vce::cluster::{compute_cgm_vce, CgmConfig, SmallSampleCorrection};
use std::collections::HashMap;

#[test]
fn hdfe_three_way_unbalanced_orthogonality() {
    let firm: Vec<u32> = vec![0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 1, 2];
    let worker: Vec<u32> = vec![0, 1, 2, 1, 2, 0, 2, 3, 3, 0, 3, 1];
    let year: Vec<u32> = vec![0, 1, 2, 0, 1, 1, 2, 0, 1, 2, 2, 0];

    let mut y: Vec<f64> = (0..firm.len())
        .map(|i| (i as f64).sin() * 3.0 + (firm[i] as f64) * 5.0 - (year[i] as f64) * 2.0)
        .collect();

    let solver = HdfeSolver::new(&[&firm, &worker, &year], y.len(), None).unwrap();
    let info = solver
        .demean_col_in_place(&mut y, &HdfeConfig::default())
        .unwrap();
    assert!(info.converged && info.iterations < 50);

    for factor in [&firm, &worker, &year] {
        let mut sums = HashMap::new();
        for (i, &g) in factor.iter().enumerate() {
            *sums.entry(g).or_insert(0.0) += y[i];
        }
        for (_, s) in sums {
            assert!(s.abs() < 1e-9, "residual group sum = {s}");
        }
    }
}

#[test]
fn cgm_two_way_exact_inclusion_exclusion() {
    let firm: Vec<u32> = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    let year: Vec<u32> = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
    let obs: Vec<u32> = (0..12).collect();
    let vals = [
        1.2, -0.5, 0.8, -1.1, 0.3, 0.9, 0.4, -0.7, 1.5, -0.6, 0.2, -1.0,
    ];

    let mut scores = Mat::<f64>::zeros(12, 1);
    for (i, &v) in vals.iter().enumerate() {
        scores[(i, 0)] = v;
    }
    let mut jac = Mat::<f64>::zeros(1, 1);
    jac[(0, 0)] = -1.0;

    let cfg = CgmConfig {
        correction: SmallSampleCorrection::None,
        df_absorbed: 0,
        enforce_psd: false,
    };
    let res_f = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&firm], &cfg).unwrap();
    let res_t = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&year], &cfg).unwrap();
    let res_ft = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&firm, &year], &cfg).unwrap();
    let hc0_var = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&obs], &cfg)
        .unwrap()
        .vcov[(0, 0)];

    // V_CGM(firm, year) == V(firm) + V(year) - V_HC0 within 1e-12
    assert!(
        (res_ft.vcov[(0, 0)] - (res_f.vcov[(0, 0)] + res_t.vcov[(0, 0)] - hc0_var)).abs() < 1e-12
    );
}

#[test]
fn cgm_clamps_negative_eigenvalue() {
    let firm = [0u32, 0, 1, 1];
    let year = [0u32, 1, 0, 1];
    let vals = [1.0, -1.0, -1.0, 1.0];
    let mut scores = Mat::<f64>::zeros(4, 2);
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
    let res = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&firm, &year], &cfg).unwrap();
    assert!(res.psd_adjusted);
    assert!(res.min_raw_eigenvalue < -1.0);
    assert!(res.vcov[(0, 0)] >= 0.0 && res.vcov[(1, 1)] >= 0.0);
}

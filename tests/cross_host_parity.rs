// tests/cross_host_parity.rs
//! Cross-language numerical parity integration suite.
//! Verifies Python, R, and Stata front-ends produce identical point estimates,
//! multi-way CGM standard errors, and wild-bootstrap simultaneous critical values
//! within 1e-10 relative tolerance across all 5 Panel DML estimators.

use serde::Deserialize;
use std::process::Command;

const REL_TOL: f64 = 1e-10;
const ESTIMATORS: [&str; 5] = ["PLPR", "PLPIV", "IRM_Panel", "LPDML", "CATE_Panel"];

#[derive(Debug, Deserialize)]
struct HostEstimate {
    estimator: String,
    theta: Vec<f64>,       // length 1 (PLPR/PLPIV/IRM), H+1 (LPDML), or Q (CATE GATES)
    se: Vec<f64>,
    sim_crit_95: f64,      // Wild multiplier bootstrap uniform critical value
    r2_y: f64,
    r2_d: f64,
}

fn assert_rel_close(label: &str, a: f64, b: f64, tol: f64) {
    let denom = a.abs().max(b.abs()).max(1e-12);
    let rel = (a - b).abs() / denom;
    assert!(rel <= tol, "parity mismatch [{label}]: {a:.15e} vs {b:.15e} (rel={rel:.3e})");
}

fn run_host_harness(cmd: &str, args: &[&str], est: &str) -> HostEstimate {
    let out = Command::new(cmd).args(args).arg(est).output()
        .unwrap_or_else(|e| panic!("failed invoking {cmd} for {est}: {e}"));
    assert!(out.status.success(), "{cmd} failed: {}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).expect("valid HostEstimate JSON")
}

#[test]
fn verify_machine_precision_parity_across_python_r_and_stata() {
    for est in ESTIMATORS {
        // Shared fixture generated with fixed rand_chacha(seed=42)
        let py = run_host_harness("python3", &["tests/harnesses/run_py.py"], est);
        let r  = run_host_harness("Rscript", &["tests/harnesses/run_r.R"], est);
        let st = run_host_harness("stata-mp", &["-b", "do", "tests/harnesses/run_stata.do"], est);

        assert_eq!(py.theta.len(), r.theta.len());
        assert_eq!(py.theta.len(), st.theta.len());

        for k in 0..py.theta.len() {
            assert_rel_close(&format!("{est}.theta[{k}] py-vs-r"), py.theta[k], r.theta[k], REL_TOL);
            assert_rel_close(&format!("{est}.theta[{k}] py-vs-stata"), py.theta[k], st.theta[k], REL_TOL);
            assert_rel_close(&format!("{est}.se[{k}] py-vs-r"), py.se[k], r.se[k], REL_TOL);
            assert_rel_close(&format!("{est}.se[{k}] py-vs-stata"), py.se[k], st.se[k], REL_TOL);
        }

        assert_rel_close(&format!("{est}.sim_crit py-vs-r"), py.sim_crit_95, r.sim_crit_95, REL_TOL);
        assert_rel_close(&format!("{est}.sim_crit py-vs-stata"), py.sim_crit_95, st.sim_crit_95, REL_TOL);
        assert_rel_close(&format!("{est}.r2_y py-vs-r"), py.r2_y, r.r2_y, REL_TOL);
        assert_rel_close(&format!("{est}.r2_d py-vs-stata"), py.r2_d, st.r2_d, REL_TOL);
    }
}

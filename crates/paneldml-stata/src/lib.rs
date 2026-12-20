// crates/paneldml-stata/src/lib.rs
use faer::Mat;
use paneldml_core::{
    data::PanelView,
    diagnostics::{run_panel_diagnostics, DiagnosticsConfig},
    estimators::{
        ab_dml::{fit_abdml_parallel, AbDmlConfig},
        cate::{
            estimate_gates_parallel, estimate_moderator_blp, CateBlpConfig, CateGatesConfig,
            CateSignal,
        },
        ipcw::{fit_ipcw_parallel, IpcwConfig},
        irm::{fit_irm_parallel, IrmConfig, IrmEstimand, IrmFeStrategy},
        lpdml::{fit_lpdml_parallel, LpDmlConfig, LpOutcomeSpec},
        plpiv::{fit_plpiv_parallel, PlpivConfig},
        plpr::{fit_plpr_parallel, FeStrategy, PlprConfig},
        policy_tree::{fit_policy_tree, PolicyTreeConfig},
        ppml::{fit_ppml_parallel, PpmlConfig},
        staggered_did::{fit_staggered_did_parallel, ControlGroup, StaggeredDidConfig},
    },
    fe::ife::{estimate_bai_ife_slope, IfeConfig, RankSelection},
    learners::{
        elastic_net::{ElasticNetConfig, ElasticNetLearner, LambdaRule},
        gbdt::{GbdtConfig, GbdtLearner},
    },
    resampling::ResamplingStrategy,
    sensitivity::{compute_ovb_sensitivity, sensitivity_contour_grid, SensitivityConfig},
    vce::{
        bootstrap::{WildBootstrapConfig, WildWeight},
        cluster::CgmConfig,
        hac::{
            compute_driscoll_kraay_vce, compute_panel_newey_west_vce, BandwidthSelection,
            HacConfig, KernelType,
        },
        spatial::{compute_conley_vce, compute_dyadic_vce, ConleyConfig},
    },
};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};

extern "C" {
    fn spi_pginit(p: *mut std::ffi::c_void) -> i32;
    fn spi_in1() -> i32;
    fn spi_in2() -> i32;
    fn spi_ifobs(obs: i32) -> u8;
    fn spi_vdata(var: i32, obs: i32, z: *mut f64) -> i32;
    fn spi_vstore(var: i32, obs: i32, val: f64) -> i32;
    fn spi_is_missing(z: f64) -> u8;
    fn spi_mat_store(mat: *const c_char, row: i32, col: i32, val: f64) -> i32;
    fn spi_scal_save(scal: *const c_char, val: f64) -> i32;
    fn spi_macro_save(mac: *const c_char, val: *const c_char) -> i32;
    fn spi_display(s: *const c_char) -> i32;
    fn spi_error(s: *const c_char) -> i32;
}

#[derive(Clone)]
struct CachedHorizonState {
    theta: f64,
    stata_obs: Vec<i32>,
    pseudo_outcomes: Option<Vec<f64>>,
    y_eval: Vec<f64>,
    d_eval: Vec<f64>,
    y_hat: Vec<f64>,
    d_hat: Vec<f64>,
    y_tilde: Vec<f64>,
    d_tilde: Vec<f64>,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    clusters: Vec<Vec<u32>>,
}

#[allow(dead_code)]
struct CachedStataFit {
    fit_id: u64,
    horizons: Vec<CachedHorizonState>,
}

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);
static LAST_FIT: Mutex<Option<CachedStataFit>> = Mutex::new(None);

#[no_mangle]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn pginit(p: *mut std::ffi::c_void) -> i32 {
    unsafe { spi_pginit(p) }
}

#[no_mangle]
pub extern "C" fn stata_call(argc: c_int, argv: *mut *mut c_char) -> i32 {
    let outcome = std::panic::catch_unwind(|| {
        let args = parse_argv(argc, argv)?;
        dispatch(&args)
    });
    match outcome {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            stata_err(&format!("paneldml error: {msg}\n"));
            198
        }
        Err(_) => {
            stata_err("paneldml internal error: Rust panic trapped at SPI boundary.\n");
            198
        }
    }
}

fn parse_argv(argc: c_int, argv: *mut *mut c_char) -> Result<Vec<String>, String> {
    if argc <= 0 || argv.is_null() {
        return Err("No SPI arguments passed to paneldml plugin.".into());
    }
    let mut out = Vec::with_capacity(argc as usize);
    for idx in 0..(argc as usize) {
        let ptr = unsafe { *argv.add(idx) };
        if ptr.is_null() {
            continue;
        }
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .map_err(|_| "Non-UTF8 SPI argument encountered.")?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn dispatch(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str).unwrap_or("") {
        "plpr" => handle_plpr(args),
        "plpiv" => handle_plpiv(args),
        "irm" => handle_irm(args),
        "lpdml" => handle_lpdml(args),
        "staggered_did" => handle_staggered_did(args),
        "abdml" => handle_abdml(args),
        "ppml" => handle_ppml(args),
        "ipcw" => handle_ipcw(args),
        "conley_vce" => handle_conley_vce(args),
        "dyadic_vce" => handle_dyadic_vce(args),
        "policy_tree" => handle_policy_tree(args),
        "sensitivity" => handle_sensitivity(args),
        "sensitivity_contour" => handle_sensitivity_contour(args),
        "diagnostics" => handle_diagnostics(args),
        "cate_blp" => handle_cate_blp(args),
        "cate_gates" => handle_cate_gates(args),
        other => Err(format!("Unknown paneldml SPI command '{other}'.")),
    }
}

struct StataPanelRead {
    stata_obs: Vec<i32>,
    y: Vec<f64>,
    d: Vec<f64>,
    x: Mat<f64>,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
}

/// Reads Stata dataset columns starting at variable index 1:
/// `var 1 = y`, `var 2 = d`, `var 3 = unit_id`, `var 4 = time_id`, `vars 5..(5+n_x) = X`.
fn read_stata_panel(n_x: usize) -> Result<StataPanelRead, String> {
    let i1 = unsafe { spi_in1() };
    let i2 = unsafe { spi_in2() };
    if i2 < i1 {
        return Err("Empty observation range in Stata dataset.".into());
    }
    let mut obs_list = Vec::new();
    let mut y = Vec::new();
    let mut d = Vec::new();
    let mut unit_raw = Vec::new();
    let mut time_raw = Vec::new();
    let mut x_rows: Vec<Vec<f64>> = Vec::new();

    for obs in i1..=i2 {
        if unsafe { spi_ifobs(obs) } == 0 {
            continue;
        }
        let mut yv = 0.0;
        let mut dv = 0.0;
        let mut uv = 0.0;
        let mut tv = 0.0;
        if unsafe { spi_vdata(1, obs, &mut yv) } != 0
            || unsafe { spi_vdata(2, obs, &mut dv) } != 0
            || unsafe { spi_vdata(3, obs, &mut uv) } != 0
            || unsafe { spi_vdata(4, obs, &mut tv) } != 0
        {
            return Err(format!("Failed reading core panel columns at obs {obs}."));
        }
        if unsafe { spi_is_missing(yv) } != 0
            || unsafe { spi_is_missing(dv) } != 0
            || unsafe { spi_is_missing(uv) } != 0
            || unsafe { spi_is_missing(tv) } != 0
        {
            continue;
        }
        let mut row_x = Vec::with_capacity(n_x);
        let mut missing_x = false;
        for j in 0..n_x {
            let mut xv = 0.0;
            if unsafe { spi_vdata((5 + j) as i32, obs, &mut xv) } != 0
                || unsafe { spi_is_missing(xv) } != 0
            {
                missing_x = true;
                break;
            }
            row_x.push(xv);
        }
        if missing_x {
            continue;
        }
        obs_list.push(obs);
        y.push(yv);
        d.push(dv);
        unit_raw.push(uv.round() as i64);
        time_raw.push(tv.round() as i64);
        x_rows.push(row_x);
    }

    let n = obs_list.len();
    if n < 4 {
        return Err(format!(
            "Insufficient non-missing observations ({n}); need at least 4."
        ));
    }
    let mut x = Mat::<f64>::zeros(n, n_x);
    for (r, row) in x_rows.into_iter().enumerate() {
        for (c, val) in row.into_iter().enumerate() {
            x[(r, c)] = val;
        }
    }

    Ok(StataPanelRead {
        stata_obs: obs_list,
        y,
        d,
        x,
        unit_id: dense_u32_codes(&unit_raw),
        time_id: dense_u32_codes(&time_raw),
    })
}

fn dense_u32_codes(raw: &[i64]) -> Vec<u32> {
    let mut map: HashMap<i64, u32> = HashMap::new();
    let mut out = Vec::with_capacity(raw.len());
    for &v in raw {
        let next = map.len() as u32;
        let code = *map.entry(v).or_insert(next);
        out.push(code);
    }
    out
}

fn parse_kv_arg<'a>(args: &'a [String], idx: usize, default: &'a str) -> &'a str {
    args.get(idx).map(String::as_str).unwrap_or(default)
}

fn parse_usize_arg(args: &[String], idx: usize, default: usize) -> usize {
    args.get(idx)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default)
}

fn parse_f64_arg(args: &[String], idx: usize, default: f64) -> f64 {
    args.get(idx)
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(default)
}

fn make_enet(seed: u64) -> Result<ElasticNetLearner, String> {
    ElasticNetLearner::new(ElasticNetConfig {
        alpha: 1.0,
        n_lambda: 60,
        cv_folds: 5,
        rule: LambdaRule::Min,
        seed,
        ..Default::default()
    })
    .map_err(|e| e.to_string())
}

fn save_scalar(name: &str, val: f64) {
    if let Ok(c) = CString::new(name) {
        unsafe { spi_scal_save(c.as_ptr(), val) };
    }
}

fn save_mat(name: &str, row: usize, col: usize, val: f64) {
    if let Ok(c) = CString::new(name) {
        unsafe { spi_mat_store(c.as_ptr(), row as i32, col as i32, val) };
    }
}

fn save_macro(name: &str, val: &str) {
    if let (Ok(cn), Ok(cv)) = (CString::new(name), CString::new(val)) {
        unsafe { spi_macro_save(cn.as_ptr(), cv.as_ptr()) };
    }
}

fn stata_err(msg: &str) {
    if let Ok(c) = CString::new(msg) {
        unsafe { spi_error(c.as_ptr()) };
    }
}

#[allow(dead_code)]
fn stata_disp(msg: &str) {
    if let Ok(c) = CString::new(msg) {
        unsafe { spi_display(c.as_ptr()) };
    }
}

fn handle_plpr(args: &[String]) -> Result<(), String> {
    let n_x = parse_usize_arg(args, 1, 0);
    let fe_str = parse_kv_arg(args, 2, "within");
    let vce_str = parse_kv_arg(args, 3, "cluster");
    let k_folds = parse_usize_arg(args, 4, 4).max(2);
    let seed = parse_usize_arg(args, 5, 42) as u64;
    let jk = parse_usize_arg(args, 6, 0) != 0;

    let data = read_stata_panel(n_x)?;
    let panel = PanelView {
        y: &data.y,
        d: &data.d,
        x: data.x.as_ref(),
        z: None,
        unit_id: &data.unit_id,
        time_id: &data.time_id,
        fe_groups: vec![&data.unit_id, &data.time_id],
        clusters: vec![&data.unit_id, &data.time_id],
    };

    let fe_strategy = match fe_str {
        "none" | "ife" => FeStrategy::None,
        "cre" => FeStrategy::Cre {
            include_time_means: false,
        },
        "cre_twoway" => FeStrategy::Cre {
            include_time_means: true,
        },
        _ => FeStrategy::Within,
    };

    let cfg = PlprConfig {
        fe_strategy,
        resampling: ResamplingStrategy::UnitKFold { k_unit: k_folds },
        seed,
        ..Default::default()
    };
    let l_y = make_enet(seed + 11)?;
    let l_d = make_enet(seed + 29)?;
    let res = fit_plpr_parallel(&panel, &l_y, &l_d, &cfg).map_err(|e| e.to_string())?;
    let rep = &res.reps[0];

    let (theta, mut se, scores, jac) = if fe_str == "ife" {
        let ife_cfg = IfeConfig {
            rank: RankSelection::BaiNgIcp2 { max_rank: 6 },
            absorb_additive_twfe: true,
            jackknife_bias_correct: jk,
            ..Default::default()
        };
        let ir = estimate_bai_ife_slope(
            &rep.y_tilde,
            &rep.d_tilde,
            &data.unit_id,
            &data.time_id,
            &[&data.unit_id, &data.time_id],
            &ife_cfg,
            &CgmConfig::default(),
            80,
            1e-7,
        )
        .map_err(|e| e.to_string())?;
        (ir.theta, ir.se, ir.scores, ir.jacobian)
    } else {
        (res.theta, res.se, rep.scores.clone(), rep.jacobian)
    };

    if vce_str == "driscoll_kraay" || vce_str == "newey_west" {
        let n = scores.len();
        let mut s_mat = Mat::<f64>::zeros(n, 1);
        for (i, &s) in scores.iter().enumerate() {
            s_mat[(i, 0)] = s;
        }
        let mut j_mat = Mat::<f64>::zeros(1, 1);
        j_mat[(0, 0)] = jac;
        let hac_cfg = HacConfig {
            kernel: KernelType::Bartlett,
            bandwidth: BandwidthSelection::NeweyWest94,
            ..Default::default()
        };
        let hr = if vce_str == "driscoll_kraay" {
            compute_driscoll_kraay_vce(s_mat.as_ref(), j_mat.as_ref(), &data.time_id, &hac_cfg)
        } else {
            compute_panel_newey_west_vce(
                s_mat.as_ref(),
                j_mat.as_ref(),
                &data.unit_id,
                &data.time_id,
                &hac_cfg,
            )
        }
        .map_err(|e| e.to_string())?;
        se = hr.se[0];
    }

    save_scalar("paneldml_theta", theta);
    save_scalar("paneldml_se", se);
    save_scalar("paneldml_n_obs", res.n_obs as f64);
    save_mat("paneldml_b", 1, 1, theta);
    save_mat("paneldml_V", 1, 1, se * se);
    save_macro("paneldml_est", "PLPR");

    let y_hat: Vec<f64> = data
        .y
        .iter()
        .zip(&rep.y_tilde)
        .map(|(&a, &b)| a - b)
        .collect();
    let d_hat: Vec<f64> = data
        .d
        .iter()
        .zip(&rep.d_tilde)
        .map(|(&a, &b)| a - b)
        .collect();
    let fit_id = NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed);
    *LAST_FIT.lock().unwrap() = Some(CachedStataFit {
        fit_id,
        horizons: vec![CachedHorizonState {
            theta,
            stata_obs: data.stata_obs,
            pseudo_outcomes: None,
            y_eval: data.y,
            d_eval: data.d,
            y_hat,
            d_hat,
            y_tilde: rep.y_tilde.clone(),
            d_tilde: rep.d_tilde.clone(),
            unit_id: data.unit_id.clone(),
            time_id: data.time_id.clone(),
            clusters: vec![data.unit_id, data.time_id],
        }],
    });
    Ok(())
}

fn handle_plpiv(args: &[String]) -> Result<(), String> {
    let n_x = parse_usize_arg(args, 1, 0);
    let n_z = parse_usize_arg(args, 2, 1).max(1);
    let seed = parse_usize_arg(args, 3, 42) as u64;

    let data = read_stata_panel(n_x + n_z)?;
    let n = data.y.len();
    let mut x_sub = Mat::<f64>::zeros(n, n_x);
    let mut z_sub = Mat::<f64>::zeros(n, n_z);
    for r in 0..n {
        for j in 0..n_x {
            x_sub[(r, j)] = data.x[(r, j)];
        }
        for k in 0..n_z {
            z_sub[(r, k)] = data.x[(r, n_x + k)];
        }
    }
    let panel = PanelView {
        y: &data.y,
        d: &data.d,
        x: x_sub.as_ref(),
        z: Some(z_sub.as_ref()),
        unit_id: &data.unit_id,
        time_id: &data.time_id,
        fe_groups: vec![&data.unit_id, &data.time_id],
        clusters: vec![&data.unit_id, &data.time_id],
    };
    let l = make_enet(seed)?;
    let cfg = PlpivConfig {
        resampling: ResamplingStrategy::UnitKFold { k_unit: 4 },
        seed,
        ..Default::default()
    };
    let res = fit_plpiv_parallel(
        &panel,
        z_sub.as_ref(),
        &l,
        &l,
        &l,
        &[&data.unit_id, &data.time_id],
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    save_scalar("paneldml_theta", res.theta);
    save_scalar("paneldml_se", res.se);
    save_scalar("paneldml_fs_f", res.first_stage_f);
    save_scalar("paneldml_ar_p", res.anderson_rubin.p_value);
    save_macro("paneldml_est", "PLPIV");
    Ok(())
}

fn handle_irm(args: &[String]) -> Result<(), String> {
    let n_x = parse_usize_arg(args, 1, 0);
    let estimand = if parse_kv_arg(args, 2, "ate") == "att" {
        IrmEstimand::Att
    } else {
        IrmEstimand::Ate
    };
    let seed = parse_usize_arg(args, 3, 42) as u64;
    let data = read_stata_panel(n_x)?;
    let panel = PanelView {
        y: &data.y,
        d: &data.d,
        x: data.x.as_ref(),
        z: None,
        unit_id: &data.unit_id,
        time_id: &data.time_id,
        fe_groups: vec![],
        clusters: vec![&data.unit_id],
    };
    let lg = GbdtLearner::new(GbdtConfig {
        seed,
        ..Default::default()
    })
    .map_err(|e| e.to_string())?;
    let lm = make_enet(seed + 7)?;
    let cfg = IrmConfig {
        fe_strategy: IrmFeStrategy::Cre,
        estimand,
        resampling: ResamplingStrategy::UnitKFold { k_unit: 4 },
        seed,
        ..Default::default()
    };
    let res = fit_irm_parallel(&panel, &lg, &lg, &lm, &cfg).map_err(|e| e.to_string())?;
    save_scalar("paneldml_theta", res.theta);
    save_scalar("paneldml_se", res.se);
    save_macro("paneldml_est", "IRM");

    let fit_id = NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed);
    *LAST_FIT.lock().unwrap() = Some(CachedStataFit {
        fit_id,
        horizons: vec![CachedHorizonState {
            theta: res.theta,
            stata_obs: data.stata_obs,
            pseudo_outcomes: Some(res.pseudo_outcomes),
            y_eval: data.y.clone(),
            d_eval: data.d.clone(),
            y_hat: vec![0.0; data.y.len()],
            d_hat: vec![0.0; data.d.len()],
            y_tilde: data.y,
            d_tilde: data.d,
            unit_id: data.unit_id.clone(),
            time_id: data.time_id.clone(),
            clusters: vec![data.unit_id],
        }],
    });
    Ok(())
}

fn handle_lpdml(args: &[String]) -> Result<(), String> {
    let n_x = parse_usize_arg(args, 1, 0);
    let max_h = parse_usize_arg(args, 2, 3);
    let seed = parse_usize_arg(args, 3, 42) as u64;
    let data = read_stata_panel(n_x)?;
    let panel = PanelView {
        y: &data.y,
        d: &data.d,
        x: data.x.as_ref(),
        z: None,
        unit_id: &data.unit_id,
        time_id: &data.time_id,
        fe_groups: vec![&data.unit_id, &data.time_id],
        clusters: vec![&data.unit_id, &data.time_id],
    };
    let l = make_enet(seed)?;
    let cfg = LpDmlConfig {
        max_horizon: max_h,
        outcome_spec: LpOutcomeSpec::LongDifference,
        plpr: PlprConfig {
            resampling: ResamplingStrategy::UnitKFold { k_unit: 4 },
            seed,
            ..Default::default()
        },
        bootstrap: WildBootstrapConfig {
            n_boot: 500,
            seed: seed + 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let res = fit_lpdml_parallel(&panel, &l, &l, &cfg).map_err(|e| e.to_string())?;
    for hz in &res.horizons {
        save_mat("paneldml_irf", hz.horizon + 1, 1, hz.theta);
        save_mat("paneldml_irf", hz.horizon + 1, 2, hz.se);
    }
    save_scalar("paneldml_joint_p", res.bootstrap.joint_p_value);
    save_macro("paneldml_est", "LPDML");
    Ok(())
}

fn handle_staggered_did(args: &[String]) -> Result<(), String> {
    let n_x = parse_usize_arg(args, 1, 0);
    let seed = parse_usize_arg(args, 2, 42) as u64;
    // Last column in X block carries cohort_id when passed via paneldml staggered_did.
    let data = read_stata_panel(n_x + 1)?;
    let n = data.y.len();
    let mut x_sub = Mat::<f64>::zeros(n, n_x);
    let mut cohort_id = Vec::with_capacity(n);
    for r in 0..n {
        for j in 0..n_x {
            x_sub[(r, j)] = data.x[(r, j)];
        }
        cohort_id.push(data.x[(r, n_x)].max(0.0).round() as u32);
    }
    let panel = PanelView {
        y: &data.y,
        d: &data.d,
        x: x_sub.as_ref(),
        z: None,
        unit_id: &data.unit_id,
        time_id: &data.time_id,
        fe_groups: vec![],
        clusters: vec![&data.unit_id],
    };
    let l = make_enet(seed)?;
    let cfg = StaggeredDidConfig {
        control_group: ControlGroup::NotYetTreated,
        bootstrap: WildBootstrapConfig {
            n_boot: 500,
            seed,
            ..Default::default()
        },
        seed,
        ..Default::default()
    };
    let res =
        fit_staggered_did_parallel(&panel, &cohort_id, &l, &l, &cfg).map_err(|e| e.to_string())?;
    save_scalar("paneldml_theta", res.overall_att);
    save_scalar("paneldml_se", res.overall_se);
    save_scalar("paneldml_pretrend_p", res.pretrend_p_value);
    save_macro("paneldml_est", "StaggeredDiD");
    Ok(())
}

fn handle_abdml(args: &[String]) -> Result<(), String> {
    let n_x = parse_usize_arg(args, 1, 0);
    let n_lags = parse_usize_arg(args, 2, 2).max(1);
    let k_unit_folds = parse_usize_arg(args, 3, 4).max(2);
    let seed = parse_usize_arg(args, 4, 42) as u64;

    let data = read_stata_panel(n_x)?;
    let panel = PanelView {
        y: &data.y,
        d: &data.d,
        x: data.x.as_ref(),
        z: None,
        unit_id: &data.unit_id,
        time_id: &data.time_id,
        fe_groups: vec![],
        clusters: vec![&data.unit_id],
    };
    let ly = make_enet(seed + 11)?;
    let ld = make_enet(seed + 29)?;
    let lz = make_enet(seed + 47)?;
    let cfg = AbDmlConfig {
        n_lags,
        k_unit_folds,
        seed,
        ..Default::default()
    };
    let res = fit_abdml_parallel(&panel, &ly, &ld, &lz, &cfg).map_err(|e| e.to_string())?;
    save_scalar("paneldml_theta", res.theta);
    save_scalar("paneldml_se", res.se);
    save_scalar("paneldml_pvalue", res.p_value);
    save_scalar("paneldml_f_stat", res.first_stage_f);
    save_scalar("paneldml_n_obs", res.n_obs as f64);
    save_mat("paneldml_b", 1, 1, res.theta);
    save_mat("paneldml_V", 1, 1, res.se * res.se);
    save_macro("paneldml_est", "ABDML");
    Ok(())
}

fn handle_ppml(args: &[String]) -> Result<(), String> {
    let n_x = parse_usize_arg(args, 1, 0);
    let k_folds = parse_usize_arg(args, 2, 4).max(2);
    let seed = parse_usize_arg(args, 3, 42) as u64;

    let data = read_stata_panel(n_x)?;
    let panel = PanelView {
        y: &data.y,
        d: &data.d,
        x: data.x.as_ref(),
        z: None,
        unit_id: &data.unit_id,
        time_id: &data.time_id,
        fe_groups: vec![&data.unit_id, &data.time_id],
        clusters: vec![&data.unit_id, &data.time_id],
    };
    let ly = make_enet(seed + 11)?;
    let ld = make_enet(seed + 29)?;
    let cfg = PpmlConfig {
        resampling: ResamplingStrategy::UnitKFold { k_unit: k_folds },
        seed,
        ..Default::default()
    };
    let res = fit_ppml_parallel(&panel, &ly, &ld, &cfg).map_err(|e| e.to_string())?;
    save_scalar("paneldml_theta", res.theta);
    save_scalar("paneldml_se", res.se);
    save_scalar("paneldml_n_obs", res.n_obs as f64);
    save_scalar("paneldml_n_zeros", res.n_zeros as f64);
    save_mat("paneldml_b", 1, 1, res.theta);
    save_mat("paneldml_V", 1, 1, res.se * res.se);
    save_macro("paneldml_est", "PPML_DML");
    Ok(())
}

fn handle_ipcw(args: &[String]) -> Result<(), String> {
    let n_x = parse_usize_arg(args, 1, 0);
    let fe_str = parse_kv_arg(args, 2, "within");
    let k_folds = parse_usize_arg(args, 3, 4).max(2);
    let seed = parse_usize_arg(args, 4, 42) as u64;

    // Last column in X block carries binary observed indicator (0/1).
    let data = read_stata_panel(n_x + 1)?;
    let n = data.y.len();
    let mut x_sub = Mat::<f64>::zeros(n, n_x);
    let mut observed = Vec::with_capacity(n);
    for r in 0..n {
        for j in 0..n_x {
            x_sub[(r, j)] = data.x[(r, j)];
        }
        observed.push(u8::from(data.x[(r, n_x)] > 0.5));
    }
    let fe_strategy = match fe_str {
        "none" => FeStrategy::None,
        "cre" => FeStrategy::Cre {
            include_time_means: false,
        },
        "cre_twoway" => FeStrategy::Cre {
            include_time_means: true,
        },
        _ => FeStrategy::Within,
    };
    let panel = PanelView {
        y: &data.y,
        d: &data.d,
        x: x_sub.as_ref(),
        z: None,
        unit_id: &data.unit_id,
        time_id: &data.time_id,
        fe_groups: vec![&data.unit_id, &data.time_id],
        clusters: vec![&data.unit_id, &data.time_id],
    };
    let ly = make_enet(seed + 11)?;
    let ld = make_enet(seed + 29)?;
    let ls = make_enet(seed + 43)?;
    let cfg = IpcwConfig {
        fe_strategy,
        resampling: ResamplingStrategy::UnitKFold { k_unit: k_folds },
        seed,
        ..Default::default()
    };
    let res =
        fit_ipcw_parallel(&panel, &observed, &ly, &ld, &ls, &cfg).map_err(|e| e.to_string())?;
    save_scalar("paneldml_theta", res.theta);
    save_scalar("paneldml_se", res.se);
    save_scalar("paneldml_n_obs", res.n_observed as f64);
    save_scalar("paneldml_ess", res.effective_sample_size);
    save_mat("paneldml_b", 1, 1, res.theta);
    save_mat("paneldml_V", 1, 1, res.se * res.se);
    save_macro("paneldml_est", "IPCW_Panel");
    Ok(())
}

fn cached_scores_and_jacobian(st: &CachedHorizonState) -> Result<(Mat<f64>, Mat<f64>), String> {
    let n = st.stata_obs.len();
    if n == 0 {
        return Err("Cached fit contains zero observations.".into());
    }
    let mut s_mat = Mat::<f64>::zeros(n, 1);
    let mut j_mat = Mat::<f64>::zeros(1, 1);
    if let Some(po) = &st.pseudo_outcomes {
        for i in 0..n {
            s_mat[(i, 0)] = po[i] - st.theta;
        }
        j_mat[(0, 0)] = -1.0;
    } else {
        let mut d_ss = 0.0_f64;
        for i in 0..n {
            let eps = st.y_tilde[i] - st.theta * st.d_tilde[i];
            s_mat[(i, 0)] = eps * st.d_tilde[i];
            d_ss += st.d_tilde[i] * st.d_tilde[i];
        }
        j_mat[(0, 0)] = -(d_ss / (n as f64)).max(1e-12);
    }
    Ok((s_mat, j_mat))
}

fn handle_conley_vce(args: &[String]) -> Result<(), String> {
    let lat_var_1based = parse_usize_arg(args, 1, 5) as i32;
    let lon_var_1based = parse_usize_arg(args, 2, 6) as i32;
    let cutoff_km = parse_f64_arg(args, 3, 100.0);

    let guard = LAST_FIT.lock().unwrap();
    let st = guard
        .as_ref()
        .and_then(|f| f.horizons.first())
        .ok_or_else(|| "Run paneldml estimation before conley_vce.".to_string())?;
    let n = st.stata_obs.len();
    let mut lat = Vec::with_capacity(n);
    let mut lon = Vec::with_capacity(n);
    for &obs in &st.stata_obs {
        let mut la = 0.0;
        let mut lo = 0.0;
        if unsafe { spi_vdata(lat_var_1based, obs, &mut la) } != 0
            || unsafe { spi_vdata(lon_var_1based, obs, &mut lo) } != 0
        {
            return Err("Failed reading spatial coordinates from Stata.".into());
        }
        lat.push(la);
        lon.push(lo);
    }
    let (s_mat, j_mat) = cached_scores_and_jacobian(st)?;
    let cfg = ConleyConfig {
        cutoff_km,
        ..Default::default()
    };
    let res = compute_conley_vce(
        s_mat.as_ref(),
        j_mat.as_ref(),
        &lat,
        &lon,
        Some(&st.time_id),
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    save_scalar("paneldml_conley_se", res.se[0]);
    save_scalar("paneldml_conley_pairs", res.active_pairs as f64);
    Ok(())
}

fn handle_dyadic_vce(args: &[String]) -> Result<(), String> {
    let orig_var_1based = parse_usize_arg(args, 1, 5) as i32;
    let dest_var_1based = parse_usize_arg(args, 2, 6) as i32;

    let guard = LAST_FIT.lock().unwrap();
    let st = guard
        .as_ref()
        .and_then(|f| f.horizons.first())
        .ok_or_else(|| "Run paneldml estimation before dyadic_vce.".to_string())?;
    let n = st.stata_obs.len();
    let mut origin_id = Vec::with_capacity(n);
    let mut dest_id = Vec::with_capacity(n);
    for &obs in &st.stata_obs {
        let mut ov = 0.0;
        let mut dv = 0.0;
        if unsafe { spi_vdata(orig_var_1based, obs, &mut ov) } != 0
            || unsafe { spi_vdata(dest_var_1based, obs, &mut dv) } != 0
        {
            return Err("Failed reading dyadic IDs from Stata.".into());
        }
        origin_id.push(ov.max(0.0).round() as u32);
        dest_id.push(dv.max(0.0).round() as u32);
    }
    let (s_mat, j_mat) = cached_scores_and_jacobian(st)?;
    let res = compute_dyadic_vce(
        s_mat.as_ref(),
        j_mat.as_ref(),
        &origin_id,
        &dest_id,
        1,
        true,
    )
    .map_err(|e| e.to_string())?;
    save_scalar("paneldml_dyadic_se", res.se[0]);
    save_scalar("paneldml_dyadic_pairs", res.active_pairs as f64);
    Ok(())
}

fn handle_policy_tree(args: &[String]) -> Result<(), String> {
    let depth = parse_usize_arg(args, 1, 2).max(1);
    let unit_cost = parse_f64_arg(args, 2, 0.0);
    let feat_var_1based = parse_usize_arg(args, 3, 5) as i32;
    let gen_action_var_1based = parse_usize_arg(args, 4, 0) as i32;

    let guard = LAST_FIT.lock().unwrap();
    let st = guard
        .as_ref()
        .and_then(|f| f.horizons.first())
        .ok_or_else(|| "Run paneldml estimation before policy_tree.".to_string())?;
    let n = st.stata_obs.len();
    let mut mod_mat = Mat::<f64>::zeros(n, 1);
    for (r, &obs) in st.stata_obs.iter().enumerate() {
        let mut val = 0.0;
        if unsafe { spi_vdata(feat_var_1based, obs, &mut val) } != 0 {
            return Err("Failed reading policy moderator variable from Stata.".into());
        }
        mod_mat[(r, 0)] = val;
    }
    let gamma: Vec<f64> = if let Some(po) = &st.pseudo_outcomes {
        po.clone()
    } else {
        let mean_d2 = (st.d_tilde.iter().map(|&v| v * v).sum::<f64>() / (n as f64)).max(1e-12);
        (0..n)
            .map(|i| {
                st.theta + ((st.y_tilde[i] - st.theta * st.d_tilde[i]) * st.d_tilde[i]) / mean_d2
            })
            .collect()
    };
    let cl: Vec<&[u32]> = st.clusters.iter().map(|c| c.as_slice()).collect();
    let names = vec!["z1".to_string()];
    let cfg = PolicyTreeConfig {
        depth,
        unit_cost,
        min_leaf_share: 0.05,
        n_thresholds: 10,
        vce: CgmConfig::default(),
    };
    let res =
        fit_policy_tree(&gamma, mod_mat.as_ref(), &names, &cl, &cfg).map_err(|e| e.to_string())?;
    save_scalar("paneldml_policy_val", res.policy_value);
    save_scalar("paneldml_policy_se", res.policy_se);
    save_scalar("paneldml_policy_gain", res.gain_over_always_treat);
    save_scalar("paneldml_policy_share", res.treated_share);
    if gen_action_var_1based > 0 {
        for (r, &obs) in st.stata_obs.iter().enumerate() {
            unsafe { spi_vstore(gen_action_var_1based, obs, f64::from(res.actions[r])) };
        }
    }
    Ok(())
}

fn handle_sensitivity(args: &[String]) -> Result<(), String> {
    let r2_y = parse_f64_arg(args, 1, 0.05);
    let r2_d = parse_f64_arg(args, 2, 0.05);
    let null_val = parse_f64_arg(args, 3, 0.0);
    let guard = LAST_FIT.lock().unwrap();
    let st = guard
        .as_ref()
        .and_then(|f| f.horizons.first())
        .ok_or_else(|| "Run paneldml estimation before sensitivity.".to_string())?;
    let cl: Vec<&[u32]> = st.clusters.iter().map(|c| c.as_slice()).collect();
    let cfg = SensitivityConfig {
        r2_y,
        r2_d,
        theta_null: null_val,
        ..Default::default()
    };
    let res =
        compute_ovb_sensitivity(&st.y_tilde, &st.d_tilde, &cl, &cfg).map_err(|e| e.to_string())?;
    save_scalar("paneldml_rv", res.robustness_value);
    save_scalar("paneldml_rv_alpha", res.robustness_value_alpha);
    save_scalar("paneldml_bound_lo", res.bound_lower);
    save_scalar("paneldml_bound_hi", res.bound_upper);
    Ok(())
}

fn handle_sensitivity_contour(_args: &[String]) -> Result<(), String> {
    let guard = LAST_FIT.lock().unwrap();
    let st = guard
        .as_ref()
        .and_then(|f| f.horizons.first())
        .ok_or_else(|| "Run paneldml estimation before sensitivity_contour.".to_string())?;
    let cl: Vec<&[u32]> = st.clusters.iter().map(|c| c.as_slice()).collect();
    let grid = [0.02, 0.05, 0.10, 0.20];
    let pts = sensitivity_contour_grid(
        &st.y_tilde,
        &st.d_tilde,
        &cl,
        &grid,
        &grid,
        &SensitivityConfig::default(),
    )
    .map_err(|e| e.to_string())?;
    for (idx, pt) in pts.iter().enumerate() {
        save_mat("paneldml_contour", idx + 1, 1, pt.bound_lower);
        save_mat("paneldml_contour", idx + 1, 2, pt.bound_upper);
    }
    Ok(())
}

fn handle_diagnostics(_args: &[String]) -> Result<(), String> {
    let guard = LAST_FIT.lock().unwrap();
    let st = guard
        .as_ref()
        .and_then(|f| f.horizons.first())
        .ok_or_else(|| "Run paneldml estimation before diagnostics.".to_string())?;
    let res = run_panel_diagnostics(
        &st.y_eval,
        &st.d_eval,
        &st.y_hat,
        &st.d_hat,
        st.theta,
        &st.unit_id,
        &st.time_id,
        &DiagnosticsConfig::default(),
    )
    .map_err(|e| e.to_string())?;
    save_scalar("paneldml_cd_eps", res.cd_outcome_eps.cd_stat);
    save_scalar("paneldml_ar1_eps", res.ar1_outcome_eps.ar1_coef);
    save_scalar("paneldml_r2_y", res.fit.r2_y);
    save_scalar("paneldml_r2_d", res.fit.r2_d);
    Ok(())
}

fn handle_cate_blp(args: &[String]) -> Result<(), String> {
    let mod_var_1based = parse_usize_arg(args, 1, 5) as i32;
    let guard = LAST_FIT.lock().unwrap();
    let st = guard
        .as_ref()
        .and_then(|f| f.horizons.first())
        .ok_or_else(|| "Run paneldml estimation before cate_blp.".to_string())?;
    let n = st.stata_obs.len();
    let mut mod_mat = Mat::<f64>::zeros(n, 1);
    for (r, &obs) in st.stata_obs.iter().enumerate() {
        let mut val = 0.0;
        if unsafe { spi_vdata(mod_var_1based, obs, &mut val) } != 0 {
            return Err("Failed reading moderator variable from Stata.".into());
        }
        mod_mat[(r, 0)] = val;
    }
    let cl: Vec<&[u32]> = st.clusters.iter().map(|c| c.as_slice()).collect();
    let sig = match &st.pseudo_outcomes {
        Some(po) => CateSignal::DoublyRobust(po),
        None => CateSignal::RobinsonResiduals {
            y_tilde: &st.y_tilde,
            d_tilde: &st.d_tilde,
        },
    };
    let cfg = CateBlpConfig {
        bootstrap: WildBootstrapConfig {
            n_boot: 300,
            weight: WildWeight::Mammen,
            ..Default::default()
        },
        ..Default::default()
    };
    let res =
        estimate_moderator_blp(sig, mod_mat.as_ref(), &cl, &cfg).map_err(|e| e.to_string())?;
    save_scalar("paneldml_blp_het_p", res.joint_het_p);
    save_mat("paneldml_blp", 1, 1, res.coef[0]);
    if res.coef.len() > 1 {
        save_mat("paneldml_blp", 2, 1, res.coef[1]);
    }
    Ok(())
}

fn handle_cate_gates(args: &[String]) -> Result<(), String> {
    let n_groups = parse_usize_arg(args, 1, 4).max(2);
    let feat_var_1based = parse_usize_arg(args, 2, 5) as i32;
    let gen_group_var_1based = parse_usize_arg(args, 3, 0) as i32;
    let guard = LAST_FIT.lock().unwrap();
    let st = guard
        .as_ref()
        .and_then(|f| f.horizons.first())
        .ok_or_else(|| "Run paneldml estimation before cate_gates.".to_string())?;
    let n = st.stata_obs.len();
    let mut x_mat = Mat::<f64>::zeros(n, 1);
    for (r, &obs) in st.stata_obs.iter().enumerate() {
        let mut val = 0.0;
        if unsafe { spi_vdata(feat_var_1based, obs, &mut val) } != 0 {
            return Err("Failed reading GATES feature variable from Stata.".into());
        }
        x_mat[(r, 0)] = val;
    }
    let cl: Vec<&[u32]> = st.clusters.iter().map(|c| c.as_slice()).collect();
    let sig = match &st.pseudo_outcomes {
        Some(po) => CateSignal::DoublyRobust(po),
        None => CateSignal::RobinsonResiduals {
            y_tilde: &st.y_tilde,
            d_tilde: &st.d_tilde,
        },
    };
    let learner = make_enet(42)?;
    let cfg = CateGatesConfig {
        n_groups,
        resampling: ResamplingStrategy::UnitKFold { k_unit: 4 },
        bootstrap: WildBootstrapConfig {
            n_boot: 300,
            ..Default::default()
        },
        ..Default::default()
    };
    let res = estimate_gates_parallel(
        sig,
        x_mat.as_ref(),
        &st.unit_id,
        &st.time_id,
        &cl,
        &learner,
        &cfg,
    )
    .map_err(|e| e.to_string())?;
    save_scalar("paneldml_gates_tb", res.top_minus_bottom);
    save_scalar("paneldml_gates_het_p", res.joint_het_p);
    if gen_group_var_1based > 0 {
        for (r, &obs) in st.stata_obs.iter().enumerate() {
            unsafe {
                spi_vstore(
                    gen_group_var_1based,
                    obs,
                    (res.group_assignments[r] + 1) as f64,
                )
            };
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "mock-spi"))]
mod tests {
    use super::*;

    extern "C" {
        fn mock_spi_reset(n_obs: i32);
        fn mock_spi_set_cell(var_1based: i32, obs_1based: i32, val: f64);
        fn mock_spi_last_scalar() -> f64;
        fn mock_spi_scalar_writes() -> i32;
        fn mock_spi_matrix_writes() -> i32;
    }

    static MOCK_SPI_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn stata_spi_dispatch_runs_plpr_sensitivity_diagnostics_and_cate() {
        let _guard = MOCK_SPI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let n_u = 30usize;
        let n_t = 6usize;
        let n = n_u * n_t;
        unsafe { mock_spi_reset(n as i32) };

        let mut obs = 1i32;
        for u in 0..n_u {
            for t in 0..n_t {
                let x1 = ((u * 7 + t * 13) % 19) as f64 * 0.1 - 0.9;
                let x2 = ((u * 3 + t * 5) % 11) as f64 * 0.15 - 0.7;
                let d = 0.5 * x1 + (u as f64) * 0.05 + ((obs % 5) as f64 - 2.0) * 0.3;
                let y = 1.7 * d + 0.8 * x1 - 0.4 * x2
                    + (u as f64) * 0.08
                    + ((obs % 7) as f64 - 3.0) * 0.15;
                unsafe {
                    mock_spi_set_cell(1, obs, y);
                    mock_spi_set_cell(2, obs, d);
                    mock_spi_set_cell(3, obs, u as f64);
                    mock_spi_set_cell(4, obs, t as f64);
                    mock_spi_set_cell(5, obs, x1);
                    mock_spi_set_cell(6, obs, x2);
                }
                obs += 1;
            }
        }

        let run = |args: &[&str]| -> i32 {
            let cstrings: Vec<CString> = args.iter().map(|s| CString::new(*s).unwrap()).collect();
            let mut ptrs: Vec<*mut c_char> =
                cstrings.iter().map(|c| c.as_ptr() as *mut c_char).collect();
            stata_call(ptrs.len() as c_int, ptrs.as_mut_ptr())
        };

        assert_eq!(run(&["plpr", "2", "within", "cluster", "3", "42", "0"]), 0);
        assert!(unsafe { mock_spi_scalar_writes() } >= 3);
        assert!(unsafe { mock_spi_matrix_writes() } >= 2);
        assert_eq!(run(&["sensitivity", "0.05", "0.05", "0.0"]), 0);
        assert_eq!(run(&["diagnostics"]), 0);
        assert_eq!(run(&["cate_blp", "5"]), 0);
        assert_eq!(run(&["cate_gates", "3", "5", "6"]), 0);
        assert_eq!(run(&["conley_vce", "5", "6", "100.0"]), 0);
        assert_eq!(run(&["dyadic_vce", "3", "4"]), 0);
        assert_eq!(run(&["policy_tree", "2", "0.0", "5", "0"]), 0);
        assert!(unsafe { mock_spi_last_scalar() }.is_finite());
        assert_eq!(run(&["unknown_cmd"]), 198);
    }

    #[test]
    fn stata_spi_dispatch_runs_abdml_ppml_and_ipcw() {
        let _guard = MOCK_SPI_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let n_u = 28usize;
        let n_t = 8usize;
        let n = n_u * n_t;
        unsafe { mock_spi_reset(n as i32) };

        let mut obs = 1i32;
        for u in 0..n_u {
            for t in 0..n_t {
                let x1 = ((u * 7 + t * 13) % 19) as f64 * 0.1 - 0.9;
                let x2 = ((u * 3 + t * 5) % 11) as f64 * 0.1 - 0.5;
                let d = 0.4 * x1 + (u as f64) * 0.02 + ((obs % 5) as f64 - 2.0) * 0.25;
                let y = (0.3 * d + 0.2 * x1 - 0.1 * x2).exp() + ((obs % 3) as f64) * 0.1;
                let observed_flag = if (obs % 11) == 0 { 0.0 } else { 1.0 };
                unsafe {
                    mock_spi_set_cell(1, obs, y);
                    mock_spi_set_cell(2, obs, d);
                    mock_spi_set_cell(3, obs, u as f64);
                    mock_spi_set_cell(4, obs, t as f64);
                    mock_spi_set_cell(5, obs, x1);
                    mock_spi_set_cell(6, obs, x2);
                    mock_spi_set_cell(7, obs, observed_flag);
                }
                obs += 1;
            }
        }

        let run = |args: &[&str]| -> i32 {
            let cstrings: Vec<CString> = args.iter().map(|s| CString::new(*s).unwrap()).collect();
            let mut ptrs: Vec<*mut c_char> =
                cstrings.iter().map(|c| c.as_ptr() as *mut c_char).collect();
            stata_call(ptrs.len() as c_int, ptrs.as_mut_ptr())
        };

        assert_eq!(run(&["abdml", "2", "2", "4", "42"]), 0);
        assert!(unsafe { mock_spi_last_scalar() }.is_finite());
        assert_eq!(run(&["ppml", "2", "4", "42"]), 0);
        assert!(unsafe { mock_spi_last_scalar() }.is_finite());
        assert_eq!(run(&["ipcw", "2", "within", "4", "42"]), 0);
        assert!(unsafe { mock_spi_last_scalar() }.is_finite());
    }
}

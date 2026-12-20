// crates/paneldml-core/src/lib.rs
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::too_many_arguments
)]

//! Pure-Rust econometric engine for Panel-Native Double/Debiased Machine Learning.
//!
//! Exposes host-independent implementations of:
//! - Strided zero-copy panel views (`data`)
//! - Fold-isolated HDFE and Bai (2009) Interactive Fixed Effects (`fe`)
//! - Tier 1 parallel Rust learners (`ElasticNetLearner`, `RidgeLearner`, `SuperLearner`)
//!   and Tier 2 host-callback traits (`learners`)
//! - Leakage-free panel cross-fitting (`resampling`)
//! - Structural estimators: `PLPR`, `PLPIV`, `IRM_Panel`, `LPDML`, `CATE_Panel` (`estimators`)
//! - Multi-way CGM clustering, Driscoll-Kraay / Panel Newey-West HAC, and simultaneous
//!   wild cluster multiplier bootstraps (`vce`)
//! - Nonparametric OVB sensitivity bounds (`sensitivity`) and panel dependence diagnostics (`diagnostics`)

pub mod data;
pub mod diagnostics;
pub mod estimators;
pub mod fe;
pub mod learners;
pub mod resampling;
pub mod sensitivity;
pub mod vce;

/// Convenience re-exports for downstream FFI crates and integration tests.
pub mod prelude {
    pub use crate::data::{DataError, OwnedPanel, PanelView};
    pub use crate::diagnostics::{run_panel_diagnostics, DiagnosticsConfig, PanelDiagnostics};
    pub use crate::estimators::ab_dml::{
        fit_abdml_parallel, fit_abdml_sequential, AbDmlConfig, AbDmlError, AbDmlResult,
    };
    pub use crate::estimators::cate::{
        estimate_gates_from_proxy, estimate_gates_parallel, estimate_gates_sequential,
        estimate_moderator_blp, CateBlpConfig, CateError, CateGatesConfig, CateSignal, GatesResult,
        ModeratorBlpResult,
    };
    pub use crate::estimators::ipcw::{
        fit_ipcw_parallel, fit_ipcw_sequential, IpcwConfig, IpcwError, IpcwResult,
    };
    pub use crate::estimators::irm::{
        fit_irm_parallel, fit_irm_sequential, IrmConfig, IrmEstimand, IrmFeStrategy,
    };
    pub use crate::estimators::lpdml::{
        fit_lpdml_parallel, fit_lpdml_sequential, LpDmlConfig, LpOutcomeSpec,
    };
    pub use crate::estimators::plpiv::{fit_plpiv_parallel, fit_plpiv_sequential, PlpivConfig};
    pub use crate::estimators::plpr::{
        fit_plpr_parallel, fit_plpr_sequential, FeStrategy, PlprConfig,
    };
    pub use crate::estimators::policy_tree::{
        evaluate_policy_value, fit_policy_tree, PolicyError, PolicyTreeConfig, PolicyTreeResult,
        PolicyValueResult,
    };
    pub use crate::estimators::ppml::{
        fit_ppml_parallel, fit_ppml_sequential, PpmlConfig, PpmlError, PpmlResult,
    };
    pub use crate::estimators::staggered_did::{
        fit_staggered_did_parallel, fit_staggered_did_sequential, ControlGroup, StaggeredDidConfig,
        StaggeredDidError, StaggeredDidResult,
    };
    pub use crate::fe::hdfe::{HdfeConfig, HdfeError, HdfeSolver};
    pub use crate::fe::ife::{
        estimate_bai_ife_slope, BaiIfeResult, IfeAbsorber, IfeConfig, IfeDecomposition, IfeError,
        RankSelection,
    };
    pub use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner, LambdaRule};
    pub use crate::learners::gbdt::{GbdtConfig, GbdtLearner};
    pub use crate::learners::super_learner::{
        solve_simplex_weights, SequentialSuperLearner, SuperLearner,
    };
    pub use crate::learners::{CoreError, NuisanceLearner, RidgeLearner};
    pub use crate::resampling::{generate_folds, PanelFold, ResamplingError, ResamplingStrategy};
    pub use crate::sensitivity::{
        benchmark_from_restricted_residuals, compute_ovb_sensitivity, sensitivity_contour_grid,
        SensitivityConfig, SensitivityResult,
    };
    pub use crate::vce::bootstrap::{
        wild_cluster_bootstrap, BootstrapError, WildBootstrapConfig, WildBootstrapResult,
        WildWeight,
    };
    pub use crate::vce::cluster::{
        compute_cgm_vce, CgmConfig, CgmVceResult, SmallSampleCorrection, VceError,
    };
    pub use crate::vce::hac::{
        compute_driscoll_kraay_vce, compute_panel_newey_west_vce, BandwidthSelection, HacConfig,
        HacError, HacSmallSampleCorrection, HacVceResult, KernelType,
    };
    pub use crate::vce::spatial::{
        compute_conley_vce, compute_dyadic_vce, ConleyConfig, SpatialVceError, SpatialVceResult,
    };
    pub use crate::vce::VceSpec;
}

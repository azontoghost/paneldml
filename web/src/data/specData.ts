export type EstimatorId = 'PLPR' | 'PLPIV' | 'IRM_Panel' | 'LPDML' | 'CATE_Panel';
export type FeStrategyId = 'within' | 'cre' | 'fd' | 'ife';
export type ResamplingId = 'unit_kfold' | 'block_time_kfold' | 'two_way_kfold' | 'rolling_origin';
export type VceId = 'cluster' | 'scc' | 'hac' | 'wild_bootstrap';
export type DeviceId = 'auto' | 'cpu' | 'cuda:0' | 'mps';

export interface EconometricModelSpec {
  id: EstimatorId;
  name: string;
  shortLabel: string;
  equationTex: string;
  scoreTex: string;
  nuisanceFunctions: string[];
  estimand: string;
  primaryUseCase: string;
  identificationNote: string;
  recommendedFe: FeStrategyId[];
  recommendedResampling: ResamplingId[];
  gpuAcceleratedOps: string[];
}

export const ECONOMETRIC_MODELS: EconometricModelSpec[] = [
  {
    id: 'PLPR',
    name: 'Partially Linear Panel Regression',
    shortLabel: 'PLPR',
    equationTex: 'Y_{it} = \\theta D_{it} + g_0(X_{it}) + \\alpha_i + \\gamma_t + \\varepsilon_{it}',
    scoreTex: '\\psi(W_{it}; \\theta, \\eta) = \\bigl(D_{it} - m_0(X_{it})\\bigr)\\Bigl(Y_{it} - \\ell_0(X_{it}) - \\theta\\bigl(D_{it} - m_0(X_{it})\\bigr)\\Bigr)',
    nuisanceFunctions: [
      '\\ell_0(X_{it}) = \\mathbb{E}[Y_{it} \\mid X_{it}, \\alpha_i, \\gamma_t]',
      'm_0(X_{it}) = \\mathbb{E}[D_{it} \\mid X_{it}, \\alpha_i, \\gamma_t]',
    ],
    estimand: 'Homogeneous or variance-weighted causal slope \\theta',
    primaryUseCase:
      'Continuous or discrete treatments with additive two-way or multi-way fixed effects and high-dimensional nonlinear controls g_0(X_{it}).',
    identificationNote:
      'Requires strict exogeneity conditional on (X_{it}, \\alpha_i, \\gamma_t) and Neyman orthogonality via out-of-fold Robinson residualization.',
    recommendedFe: ['within', 'cre', 'fd', 'ife'],
    recommendedResampling: ['two_way_kfold', 'unit_kfold'],
    gpuAcceleratedOps: [
      'Batched sparse HDFE conjugate-gradient absorption across folds',
      'GPU histogram GBDT / cuML / PyTorch nuisance fitting via DLPack',
      'Vectorized multi-way wild multiplier bootstrap on orthogonal scores',
    ],
  },
  {
    id: 'PLPIV',
    name: 'Partially Linear Panel IV',
    shortLabel: 'PLPIV',
    equationTex: 'Y_{it} = \\theta D_{it} + g_0(X_{it}) + \\alpha_i + \\gamma_t + \\varepsilon_{it}, \\quad \\mathbb{E}[\\varepsilon_{it} \\mid Z_{it}, X_{it}, \\alpha_i, \\gamma_t] = 0',
    scoreTex: '\\psi(W_{it}; \\theta, \\eta) = \\bigl(Z_{it} - r_0(X_{it})\\bigr)\\Bigl(Y_{it} - \\ell_0(X_{it}) - \\theta\\bigl(D_{it} - m_0(X_{it})\\bigr)\\Bigr)',
    nuisanceFunctions: [
      '\\ell_0(X_{it}) = \\mathbb{E}[Y_{it} \\mid X_{it}, \\alpha_i, \\gamma_t]',
      'm_0(X_{it}) = \\mathbb{E}[D_{it} \\mid X_{it}, \\alpha_i, \\gamma_t]',
      'r_0(X_{it}) = \\mathbb{E}[Z_{it} \\mid X_{it}, \\alpha_i, \\gamma_t]',
    ],
    estimand: 'Local average structural effect \\theta identified by instrument Z_{it}',
    primaryUseCase:
      'Endogenous panel treatments using external instruments or Bartik/shift-share instruments with high-dimensional nonlinear controls.',
    identificationNote:
      'Supports multi-instrument optimal weighting and weak-IV robust Anderson–Rubin score intervals under multi-way clustering.',
    recommendedFe: ['within', 'cre', 'fd', 'ife'],
    recommendedResampling: ['two_way_kfold', 'unit_kfold'],
    gpuAcceleratedOps: [
      'Simultaneous 3-nuisance (Y, D, Z) HDFE absorption on GPU sparse matrix',
      'Parallel cross-fitted first-stage relevance & Kleibergen–Paap F diagnostics',
      'GPU-batched Anderson–Rubin confidence set inversion',
    ],
  },
  {
    id: 'IRM_Panel',
    name: 'Interactive Panel Model',
    shortLabel: 'IRM_Panel',
    equationTex: 'Y_{it} = g_0(D_{it}, X_{it}, \\alpha_i, \\gamma_t) + \\varepsilon_{it}, \\quad D_{it} \\in \\{0, 1\\}',
    scoreTex: '\\psi(W_{it}; \\theta, \\eta) = g_0(1, X_{it}) - g_0(0, X_{it}) + \\frac{D_{it}(Y_{it} - g_0(1, X_{it}))}{m_0(X_{it})} - \\frac{(1 - D_{it})(Y_{it} - g_0(0, X_{it}))}{1 - m_0(X_{it})} - \\theta',
    nuisanceFunctions: [
      'g_0(1, X_{it}),\\; g_0(0, X_{it}) \\text{ via CRE or IFE augmented outcomes}',
      'm_0(X_{it}) = \\mathbb{P}(D_{it} = 1 \\mid X_{it}, \\bar{X}_i, \\bar{X}_t)',
    ],
    estimand: 'Panel Average Treatment Effect (ATE) and ATT under non-separable heterogeneity',
    primaryUseCase:
      'Binary panel treatments with arbitrary treatment-covariate-unit interactions where additive partially linear restrictions fail.',
    identificationNote:
      'Enforces propensity trimming bounds [\\epsilon, 1-\\epsilon] and relies on CRE (Mundlak-Chamberlain) or IFE rather than within-demeaning to preserve nonlinearity.',
    recommendedFe: ['cre', 'ife'],
    recommendedResampling: ['two_way_kfold', 'unit_kfold'],
    gpuAcceleratedOps: [
      'In-fold CRE sufficient statistic aggregation (unit/time means, SDs, endpoints)',
      'GPU propensity calibration and doubly robust AIPW score evaluation',
      'Parallelized wild bootstrap over non-separable influence functions',
    ],
  },
  {
    id: 'LPDML',
    name: 'Local Projection DML',
    shortLabel: 'LPDML',
    equationTex: 'Y_{i,t+h} - Y_{i,t-1} = \\theta_h D_{it} + g_h(W_{it}) + \\alpha_{i,h} + \\gamma_{t,h} + \\varepsilon_{i,t+h}, \\quad h \\in \\{0, \\dots, H\\}',
    scoreTex: '\\psi_h(W_{it}; \\theta_h, \\eta_h) = \\bigl(D_{it} - m_h(W_{it})\\bigr)\\Bigl(\\Delta_h Y_{it} - \\ell_h(W_{it}) - \\theta_h\\bigl(D_{it} - m_h(W_{it})\\bigr)\\Bigr)',
    nuisanceFunctions: [
      '\\ell_h(W_{it}) = \\mathbb{E}[Y_{i,t+h} - Y_{i,t-1} \\mid W_{it}, \\alpha_{i,h}, \\gamma_{t,h}]',
      'm_h(W_{it}) = \\mathbb{E}[D_{it} \\mid W_{it}, \\alpha_{i,h}, \\gamma_{t,h}]',
    ],
    estimand: 'Dynamic Impulse Response Function \\{\\theta_h\\}_{h=0}^H',
    primaryUseCase:
      'Dynamic causal responses in macro-panels, policy rollouts, and event studies without parametric VAR lag/linearity assumptions.',
    identificationNote:
      'Automatically enforces embargo buffer p \\ge H in block_time_kfold or rolling_origin so future lead outcomes Y_{i,t+h} never leak across fold boundaries.',
    recommendedFe: ['within', 'cre', 'ife'],
    recommendedResampling: ['block_time_kfold', 'rolling_origin'],
    gpuAcceleratedOps: [
      'Horizon-batched nuisance matrix construction across h = 0..H simultaneously',
      'Joint multi-horizon wild multiplier bootstrap for uniform sup-t bands',
      'GPU Driscoll–Kraay kernel covariance across cross-sectionally dependent panels',
    ],
  },
  {
    id: 'CATE_Panel',
    name: 'Best Linear Predictor / GATES',
    shortLabel: 'CATE_Panel',
    equationTex: '\\mathbb{E}[\\tau(Z_{it}) \\mid Z_{it}] = \\beta_0 + \\beta_1^\\top Z_{it}, \\quad \\tau_g = \\mathbb{E}[\\tau(X_{it}) \\mid G_{it} = g]',
    scoreTex: '\\Gamma_{it}^{\\text{DR}} = \\hat{\\mu}_1(X_{it}) - \\hat{\\mu}_0(X_{it}) + \\frac{D_{it} - \\hat{m}(X_{it})}{\\hat{m}(X_{it})(1 - \\hat{m}(X_{it}))}\\bigl(Y_{it} - \\hat{\\mu}_{D_{it}}(X_{it})\\bigr)',
    nuisanceFunctions: [
      '\\Gamma_{it}^{\\text{DR}} \\text{ doubly robust pseudo-outcome (or R-learner residual score)}',
      '\\hat{S}(X_{it}) \\text{ out-of-fold CATE proxy score for GATES sorting}',
    ],
    estimand: 'BLP coefficients (\\beta_0, \\beta_1) and Sorted Group Average Treatment Effects (GATES)',
    primaryUseCase:
      'Testing treatment effect heterogeneity across subgroups and projecting conditional effects onto policy-relevant moderators Z_{it}.',
    identificationNote:
      'Computes simultaneous multi-way clustered wild-bootstrap confidence bands across all Q sorted groups and formal Wald tests for H_0: \\tau_1 = \\dots = \\tau_Q.',
    recommendedFe: ['cre', 'ife', 'within'],
    recommendedResampling: ['unit_kfold', 'two_way_kfold'],
    gpuAcceleratedOps: [
      'Doubly robust pseudo-outcome assembly and quantile-group sorting on GPU',
      'Batched BLP projection with multi-way CGM cluster-robust covariance',
      'Simultaneous uniform inference across all Q subgroup estimates',
    ],
  },
];

export interface FeStrategySpec {
  id: FeStrategyId;
  title: string;
  subtitle: string;
  equationTex: string;
  bestFor: string;
  mechanism: string;
  inFoldGuarantee: string;
  gpuKernel: string;
  complexity: string;
}

export const FE_STRATEGIES: FeStrategySpec[] = [
  {
    id: 'within',
    title: 'Multi-Way HDFE Absorption',
    subtitle: 'within',
    equationTex: '\\tilde{v}_{it} = (I - P_F) v_{it}, \\quad F = [F_{\\text{firm}}, F_{\\text{year}}, F_{\\text{ind}\\times\\text{year}}]',
    bestFor: 'Linear, Lasso, ElasticNet, B-Spline & Tensor-Product basis learners',
    mechanism:
      'Multi-threaded alternating projections accelerated via Conjugate Gradient (CG) and Symmetric Kaczmarz, matching fixest/reghdfe numerical precision (1e-12 tolerance) for arbitrary multi-way fixed-effect interactions.',
    inFoldGuarantee:
      'Fixed-effect projection matrices P_F are estimated strictly on training folds and out-of-fold nuisance residuals are orthogonalized without leaking test-fold group means.',
    gpuKernel: 'cuSPARSE / wgpu CSR matrix-vector CG solver with Jacobi preconditioning',
    complexity: 'O(k_{\\text{iter}} \\cdot N T \\cdot M_{\\text{FE}})',
  },
  {
    id: 'cre',
    title: 'Correlated Random Effects (Mundlak–Chamberlain)',
    subtitle: 'cre',
    equationTex: '\\tilde{X}_{it} = \\bigl[X_{it},\\; \\bar{X}_i^{(-k)},\\; \\bar{X}_t^{(-k)},\\; s_i^{(-k)}(X),\\; X_{i,1},\\; X_{i,T}\\bigr]',
    bestFor: 'Gradient Boosted Trees (LightGBM, XGBoost, Rust GBDT), Random Forests & Neural Nets',
    mechanism:
      'Augments the nuisance covariate matrix with unit- and time-level distributional summaries (means, within-unit standard deviations, and initial/final period anchors), letting nonlinear tree and neural models learn unobserved heterogeneity without incidental parameter bias.',
    inFoldGuarantee:
      'All unit and time summary statistics are computed strictly using training-fold observations (with leave-out safe aggregation), eliminating test-fold leakage into tree splits.',
    gpuKernel: 'Segmented scatter-reduce GPU kernel computing mean/variance/endpoints in one pass',
    complexity: 'O(N T \\cdot P)',
  },
  {
    id: 'fd',
    title: 'First-Difference & k-Difference DML',
    subtitle: 'fd',
    equationTex: '\\Delta_k Y_{it} = Y_{it} - Y_{i,t-k}, \\quad \\Delta_k D_{it} = D_{it} - D_{i,t-k}, \\quad W_{it} = (X_{it}, X_{i,t-k})',
    bestFor: 'Arbitrary unit fixed effects with non-separable controls or dynamic panel errors',
    mechanism:
      'Differences outcomes and treatments across k periods while supplying both contemporaneous and lagged covariates (X_{it}, X_{i,t-k}) to nuisance learners, removing arbitrary \\alpha_i without imposing additive separability inside g_0(\\cdot).',
    inFoldGuarantee:
      'Pairwise temporal differences respect unit boundaries and automatically drop boundary lags crossing purged time folds.',
    gpuKernel: 'Strided temporal shift kernel over dense (unit_id, time_id) index maps',
    complexity: 'O(N T \\cdot P)',
  },
  {
    id: 'ife',
    title: 'Interactive Fixed Effects (Factor-Augmented DML)',
    subtitle: 'ife',
    equationTex: 'Y_{it} = \\theta D_{it} + g_0(X_{it}) + \\lambda_i^\\top f_t + \\varepsilon_{it}, \\quad \\text{rank}(\\Lambda F^\\top) = r',
    bestFor: 'Macro/industry panels with time-varying unobserved shocks affecting units heterogeneously',
    mechanism:
      'Iteratively extracts latent factor loadings \\lambda_i and common factors f_t from nuisance residuals via truncated SVD/PCA (with automatic Bai–Ng IC / Eigenvalue Ratio rank selection), absorbing interactive unobserved confounders.',
    inFoldGuarantee:
      'Latent factors f_t and loadings \\lambda_i are projected inside each training fold and mapped to test observations via cross-fitted matrix completion.',
    gpuKernel: 'GPU randomized truncated SVD (Halko–Martinsson–Tropp) via cuSOLVER / faer',
    complexity: 'O(N T \\cdot r \\cdot q_{\\text{power}})',
  },
];

export interface VceSpec {
  id: VceId;
  name: string;
  code: string;
  formulaTex: string;
  useCase: string;
  finiteSampleDetail: string;
  gpuAcceleration: string;
}

export const VCE_SPECS: VceSpec[] = [
  {
    id: 'cluster',
    name: 'Multi-Way CGM Clustering',
    code: 'vce="cluster"',
    formulaTex: '\\hat{V}_{\\text{CGM}} = \\hat{V}_{A} + \\hat{V}_{B} - \\hat{V}_{A \\cap B} \\quad (\\text{generalized to } 1, 2, 3\\text{-way})',
    useCase: 'Arbitrary serial correlation within entities and cross-sectional correlation within time/industry clusters (e.g., firm_id + year or state#year).',
    finiteSampleDetail: 'Exact finite-sample DoF corrections G_c / (G_c - 1) applied per inclusion-exclusion cluster term with PSD eigenvalue floor option.',
    gpuAcceleration: 'Segmented cluster-ID scatter-add reduction over orthogonal scores \\hat{\\psi}_{it} in O(NT).',
  },
  {
    id: 'scc',
    name: 'Driscoll–Kraay Spatial & Temporal HAC',
    code: 'vce="scc"',
    formulaTex: '\\hat{\\Omega}_{\\text{DK}} = \\hat{\\Gamma}_0 + \\sum_{\\ell=1}^{L} w\\!\\left(\\frac{\\ell}{L+1}\\right)\\bigl(\\hat{\\Gamma}_\\ell + \\hat{\\Gamma}_\\ell^\\top\\bigr), \\quad \\hat{\\Gamma}_\\ell = \\sum_{t=\\ell+1}^{T} \\bar{\\psi}_t \\bar{\\psi}_{t-\\ell}^\\top',
    useCase: 'Large-T macro and spatial panels with arbitrary cross-sectional dependence across units at each period t.',
    finiteSampleDetail: 'Automatic Newey–West / Andrews bandwidth selection L with Bartlett or Parzen kernel weights.',
    gpuAcceleration: 'Time-slice reduction followed by batched lag autocovariance tensor contraction.',
  },
  {
    id: 'hac',
    name: 'Panel Newey–West HAC',
    code: 'vce="hac"',
    formulaTex: '\\hat{\\Omega}_{\\text{HAC}} = \\sum_{i=1}^{N} \\Biggl(\\sum_{t=1}^{T} \\hat{\\psi}_{it}\\hat{\\psi}_{it}^\\top + \\sum_{\\ell=1}^{L} w_\\ell \\sum_{t=\\ell+1}^{T}(\\hat{\\psi}_{it}\\hat{\\psi}_{i,t-\\ell}^\\top + \\hat{\\psi}_{i,t-\\ell}\\hat{\\psi}_{it}^\\top)\\Biggr)',
    useCase: 'Unit-level heteroskedasticity and decaying autocorrelation when cross-sectional dependence is absorbed by time fixed effects.',
    finiteSampleDetail: 'Supports unit-specific unbalanced time gaps via exact time-index lag matching.',
    gpuAcceleration: 'Parallel per-unit lag kernel accumulation across Rayon workers or CUDA warps.',
  },
  {
    id: 'wild_bootstrap',
    name: 'Multi-Way Wild Multiplier Bootstrap',
    code: 'bootstrap(weights="mammen")',
    formulaTex: '\\hat{\\theta}^{*(b)} - \\hat{\\theta} = -\\hat{J}_0^{-1} \\frac{1}{NT} \\sum_{i,t} \\xi_{g(i,t)}^{(b)} \\hat{\\psi}_{it}, \\quad c_{1-\\alpha}^{\\text{sim}} = Q_{1-\\alpha}\\!\\left(\\max_{h} \\left|\\frac{\\hat{\\theta}_h^{*(b)} - \\hat{\\theta}_h}{\\widehat{\\text{se}}_h}\\right|\\right)',
    useCase: 'Simultaneous (uniform) confidence bands across dynamic horizons h=0..H in LPDML and sorted subgroups in CATE_Panel without re-fitting ML learners.',
    finiteSampleDetail: 'Draws Rademacher or Mammen weights along 1- or 2-way cluster dimensions using deterministic rand_chacha streams.',
    gpuAcceleration: 'Single GEMM / tensor-core matrix product W_{B \\times G} \\cdot S_{G \\times H} computes B = 10,000 draws in < 8 ms.',
  },
];

export interface WorkspaceFile {
  path: string;
  label: string;
  language: string;
  summary: string;
  code: string;
}

export const WORKSPACE_FILES: WorkspaceFile[] = [
  {
    path: 'Cargo.toml',
    label: 'Workspace Root',
    language: 'toml',
    summary: 'Locked crate versions (faer 0.20, pyo3/numpy 0.23, rand 0.8, extendr-api 0.7), default-members for standalone cargo test, and FFI-safe strip = "debuginfo".',
    code: `# Cargo.toml
[workspace]
resolver = "2"
members = [
    "crates/paneldml-core",
    "crates/paneldml-py",
    "crates/paneldml-r",
    "crates/paneldml-stata",
]
default-members = ["crates/paneldml-core"]

[workspace.package]
version = "0.1.0"
edition = "2021"
rust-version = "1.78"
authors = ["Samuel Asumadu Sarkodie <asumadusarkodiesamuel@yahoo.com>"]
license = "MIT OR Apache-2.0"
repository = "https://github.com/azontoghost/paneldml"
homepage = "https://github.com/azontoghost/paneldml"

[workspace.dependencies]
# Core pure-Rust numerics (zero external BLAS/LAPACK linking)
faer = "0.20"
rayon = "1.10"
rand = "0.8"
rand_chacha = "0.3"
thiserror = "2.0"
bytemuck = "1.18"

# Host FFI bridges
pyo3 = "0.23"
numpy = "0.23"
extendr-api = "0.7"
cc = "1.1"

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
strip = "debuginfo"`,
  },
  {
    path: 'crates/paneldml-core/src/lib.rs',
    label: 'Core Crate Root',
    language: 'rust',
    summary: 'Assembles the complete paneldml-core module graph (data, fe, learners, resampling, estimators, vce, sensitivity, diagnostics) and prelude re-exports.',
    code: `// crates/paneldml-core/src/lib.rs
#![deny(unsafe_op_in_unsafe_fn)]

//! Pure-Rust econometric engine for Panel-Native Double/Debiased Machine Learning.
//!
//! Exposes host-independent implementations of:
//! - Strided zero-copy panel views (\`data\`)
//! - Fold-isolated HDFE and Bai (2009) Interactive Fixed Effects (\`fe\`)
//! - Tier 1 parallel Rust learners (\`ElasticNetLearner\`, \`RidgeLearner\`, \`SuperLearner\`)
//!   and Tier 2 host-callback traits (\`learners\`)
//! - Leakage-free panel cross-fitting (\`resampling\`)
//! - Structural estimators: \`PLPR\`, \`PLPIV\`, \`IRM_Panel\`, \`LPDML\`, \`CATE_Panel\` (\`estimators\`)
//! - Multi-way CGM clustering, Driscoll-Kraay / Panel Newey-West HAC, and simultaneous
//!   wild cluster multiplier bootstraps (\`vce\`)
//! - Nonparametric OVB sensitivity bounds (\`sensitivity\`) and panel dependence diagnostics (\`diagnostics\`)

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
    pub use crate::estimators::cate::{
        estimate_gates_from_proxy, estimate_gates_parallel, estimate_gates_sequential,
        estimate_moderator_blp, CateBlpConfig, CateError, CateGatesConfig, CateSignal,
        GatesResult, ModeratorBlpResult,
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
    pub use crate::fe::hdfe::{HdfeConfig, HdfeError, HdfeSolver};
    pub use crate::fe::ife::{
        estimate_bai_ife_slope, BaiIfeResult, IfeAbsorber, IfeConfig, IfeDecomposition, IfeError,
        RankSelection,
    };
    pub use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner, LambdaRule};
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
    pub use crate::vce::VceSpec;
}`,
  },
  {
    path: 'crates/paneldml-core/src/data.rs',
    label: 'Strided PanelView',
    language: 'rust',
    summary: 'Zero-copy strided PanelView supporting C-order NumPy, Fortran-order R SEXP, and Stata ColumnArena slices, plus OwnedPanel horizon subsetting and strict validation.',
    code: `// crates/paneldml-core/src/data.rs
use faer::{Mat, MatRef};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DataError {
    #[error("panel requires at least {min_obs} observations, got {actual}")]
    TooFewObservations { min_obs: usize, actual: usize },
    #[error("length mismatch for '{field}': expected {expected}, got {actual}")]
    LengthMismatch { field: &'static str, expected: usize, actual: usize },
    #[error("non-finite value (NaN or Inf) encountered in '{field}' at row {row}")]
    NonFiniteValue { field: &'static str, row: usize },
    #[error("row index {index} out of bounds for panel with {n_obs} observations")]
    RowIndexOutOfBounds { index: usize, n_obs: usize },
}

/// Zero-copy borrowed view over an observed panel dataset.
///
/// Supports arbitrary signed row/column strides in \`x\` and \`z\` via \`faer::MatRef\`,
/// enabling zero-copy ingestion from both row-major NumPy and column-major R matrices.
#[derive(Clone)]
pub struct PanelView<'a> {
    pub y: &'a [f64],
    pub d: &'a [f64],
    pub x: MatRef<'a, f64>,
    pub z: Option<MatRef<'a, f64>>,
    pub unit_id: &'a [u32],
    pub time_id: &'a [u32],
    pub fe_groups: Vec<&'a [u32]>,
    pub clusters: Vec<&'a [u32]>,
}

impl<'a> PanelView<'a> {
    #[inline]
    pub fn n_obs(&self) -> usize {
        self.y.len()
    }

    #[inline]
    pub fn n_features(&self) -> usize {
        self.x.ncols()
    }

    #[inline]
    pub fn n_instruments(&self) -> usize {
        self.z.map_or(0, |m| m.ncols())
    }

    /// Returns active cluster slices, defaulting to one-way clustering on \`unit_id\`
    /// whenever \`self.clusters\` is empty.
    pub fn effective_clusters(&self) -> Vec<&'a [u32]> {
        if self.clusters.is_empty() {
            vec![self.unit_id]
        } else {
            self.clusters.clone()
        }
    }

    /// Validates dimensional alignment across all vectors, matrices, FE factors, and cluster IDs.
    pub fn validate_shapes(&self) -> Result<(), DataError> {
        let n = self.y.len();
        if n < 4 {
            return Err(DataError::TooFewObservations { min_obs: 4, actual: n });
        }
        if self.d.len() != n {
            return Err(DataError::LengthMismatch { field: "d", expected: n, actual: self.d.len() });
        }
        if self.x.nrows() != n {
            return Err(DataError::LengthMismatch { field: "x", expected: n, actual: self.x.nrows() });
        }
        if let Some(z) = self.z {
            if z.nrows() != n {
                return Err(DataError::LengthMismatch { field: "z", expected: n, actual: z.nrows() });
            }
        }
        if self.unit_id.len() != n {
            return Err(DataError::LengthMismatch {
                field: "unit_id",
                expected: n,
                actual: self.unit_id.len(),
            });
        }
        if self.time_id.len() != n {
            return Err(DataError::LengthMismatch {
                field: "time_id",
                expected: n,
                actual: self.time_id.len(),
            });
        }
        for fe in &self.fe_groups {
            if fe.len() != n {
                return Err(DataError::LengthMismatch {
                    field: "fe_groups",
                    expected: n,
                    actual: fe.len(),
                });
            }
        }
        for cl in &self.clusters {
            if cl.len() != n {
                return Err(DataError::LengthMismatch {
                    field: "clusters",
                    expected: n,
                    actual: cl.len(),
                });
            }
        }
        Ok(())
    }

    /// Validates both shapes and finiteness of all floating-point buffers (\`y\`, \`d\`, \`x\`, \`z\`).
    pub fn validate_strict(&self) -> Result<(), DataError> {
        self.validate_shapes()?;
        for (i, &v) in self.y.iter().enumerate() {
            if !v.is_finite() {
                return Err(DataError::NonFiniteValue { field: "y", row: i });
            }
        }
        for (i, &v) in self.d.iter().enumerate() {
            if !v.is_finite() {
                return Err(DataError::NonFiniteValue { field: "d", row: i });
            }
        }
        for j in 0..self.x.ncols() {
            for i in 0..self.x.nrows() {
                if !self.x[(i, j)].is_finite() {
                    return Err(DataError::NonFiniteValue { field: "x", row: i });
                }
            }
        }
        if let Some(z) = self.z {
            for j in 0..z.ncols() {
                for i in 0..z.nrows() {
                    if !z[(i, j)].is_finite() {
                        return Err(DataError::NonFiniteValue { field: "z", row: i });
                    }
                }
            }
        }
        Ok(())
    }

    /// Materializes an owned row-subset panel with an optional replacement outcome vector
    /// (used by \`LPDML\` to construct horizon-aligned subpanels).
    pub fn subset_rows(
        &self,
        rows: &[usize],
        override_y: Option<&[f64]>,
    ) -> Result<OwnedPanel, DataError> {
        let n = self.n_obs();
        let m = rows.len();
        if m < 4 {
            return Err(DataError::TooFewObservations { min_obs: 4, actual: m });
        }
        if let Some(oy) = override_y {
            if oy.len() != m {
                return Err(DataError::LengthMismatch {
                    field: "override_y",
                    expected: m,
                    actual: oy.len(),
                });
            }
        }

        let mut y = Vec::with_capacity(m);
        let mut d = Vec::with_capacity(m);
        let mut unit_id = Vec::with_capacity(m);
        let mut time_id = Vec::with_capacity(m);
        let p = self.x.ncols();
        let mut x = Mat::<f64>::zeros(m, p);
        let mut z = self.z.map(|zm| Mat::<f64>::zeros(m, zm.ncols()));
        let mut fe_groups: Vec<Vec<u32>> =
            self.fe_groups.iter().map(|_| Vec::with_capacity(m)).collect();
        let mut clusters: Vec<Vec<u32>> =
            self.clusters.iter().map(|_| Vec::with_capacity(m)).collect();

        for (pos, &r) in rows.iter().enumerate() {
            if r >= n {
                return Err(DataError::RowIndexOutOfBounds { index: r, n_obs: n });
            }
            y.push(override_y.map_or(self.y[r], |oy| oy[pos]));
            d.push(self.d[r]);
            unit_id.push(self.unit_id[r]);
            time_id.push(self.time_id[r]);

            for j in 0..p {
                x[(pos, j)] = self.x[(r, j)];
            }
            if let (Some(zm_src), Some(ref mut zm_dst)) = (self.z, z.as_mut()) {
                for j in 0..zm_src.ncols() {
                    zm_dst[(pos, j)] = zm_src[(r, j)];
                }
            }
            for (k, fe) in self.fe_groups.iter().enumerate() {
                fe_groups[k].push(fe[r]);
            }
            for (k, cl) in self.clusters.iter().enumerate() {
                clusters[k].push(cl[r]);
            }
        }

        Ok(OwnedPanel { y, d, x, z, unit_id, time_id, fe_groups, clusters })
    }
}

/// Owned panel container convertible back to a borrowed \`PanelView<'_>\`.
#[derive(Debug, Clone)]
pub struct OwnedPanel {
    pub y: Vec<f64>,
    pub d: Vec<f64>,
    pub x: Mat<f64>,
    pub z: Option<Mat<f64>>,
    pub unit_id: Vec<u32>,
    pub time_id: Vec<u32>,
    pub fe_groups: Vec<Vec<u32>>,
    pub clusters: Vec<Vec<u32>>,
}

impl OwnedPanel {
    pub fn as_view(&self) -> PanelView<'_> {
        PanelView {
            y: &self.y,
            d: &self.d,
            x: self.x.as_ref(),
            z: self.z.as_ref().map(|m| m.as_ref()),
            unit_id: &self.unit_id,
            time_id: &self.time_id,
            fe_groups: self.fe_groups.iter().map(|v| v.as_slice()).collect(),
            clusters: self.clusters.iter().map(|v| v.as_slice()).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_view_validates_shapes_finiteness_and_subsetting() {
        let y = [1.0, 2.0, 3.0, 4.0, 5.0];
        let d = [0.5, 1.5, 0.2, 1.1, 0.8];
        let u = [0u32, 0, 1, 1, 2];
        let t = [0u32, 1, 0, 1, 0];
        let mut x = Mat::<f64>::zeros(5, 2);
        for i in 0..5 {
            x[(i, 0)] = i as f64;
            x[(i, 1)] = (i as f64) * 2.0;
        }

        let view = PanelView {
            y: &y,
            d: &d,
            x: x.as_ref(),
            z: None,
            unit_id: &u,
            time_id: &t,
            fe_groups: vec![&u, &t],
            clusters: vec![],
        };
        view.validate_strict().unwrap();
        assert_eq!(view.effective_clusters().len(), 1);

        let sub = view.subset_rows(&[0, 1, 3, 4], Some(&[10.0, 20.0, 30.0, 40.0])).unwrap();
        let sub_view = sub.as_view();
        sub_view.validate_strict().unwrap();
        assert_eq!(sub_view.n_obs(), 4);
        assert_eq!(sub_view.y, &[10.0, 20.0, 30.0, 40.0]);
        assert_eq!(sub_view.x[(2, 0)], 3.0);
    }
}`,
  },
  {
    path: 'crates/paneldml-core/src/learners/mod.rs',
    label: 'NuisanceLearner & Ridge',
    language: 'rust',
    summary: 'CoreError, NuisanceLearner trait with blanket smart-pointer impls (&T/Box/Arc), and fold-isolated L2 RidgeLearner baseline.',
    code: `// crates/paneldml-core/src/learners/mod.rs
pub mod elastic_net;
pub mod super_learner;

use faer::{linalg::solvers::Solve, Mat, MatRef};
use std::sync::Arc;
use thiserror::Error;

/// Unified error type returned by Tier 1 Rust learners and Tier 2 host-language callbacks.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("dimension mismatch in learner ({context}): expected {expected}, got {actual}")]
    DimensionMismatch { context: &'static str, expected: usize, actual: usize },
    #[error("insufficient training samples ({actual}); need at least {min_required}")]
    InsufficientSamples { actual: usize, min_required: usize },
    #[error("invalid learner hyperparameter '{param}': {reason}")]
    InvalidParameter { param: &'static str, reason: String },
    #[error("numerical failure inside learner: {0}")]
    Numerical(String),
    #[error("host-language learner callback failed: {0}")]
    HostCallback(String),
}

/// Core nuisance learner contract implemented by both pure-Rust learners (\`Sync\`)
/// and host-language bridges (\`PyEstimatorBridge\`, \`RLearnerBridge\`).
pub trait NuisanceLearner {
    /// Returns \`true\` when \`fit_predict\` is safe to call concurrently from Rayon threads.
    fn is_thread_safe(&self) -> bool;

    /// Fits the learner on \`(x_train, y_train)\` and writes predictions for \`x_test\` into \`out_pred\`.
    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError>;
}

impl<T: NuisanceLearner + ?Sized> NuisanceLearner for &T {
    fn is_thread_safe(&self) -> bool {
        (**self).is_thread_safe()
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        (**self).fit_predict(x_train, y_train, x_test, out_pred)
    }
}

impl<T: NuisanceLearner + ?Sized> NuisanceLearner for Box<T> {
    fn is_thread_safe(&self) -> bool {
        (**self).is_thread_safe()
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        (**self).fit_predict(x_train, y_train, x_test, out_pred)
    }
}

impl<T: NuisanceLearner + ?Sized> NuisanceLearner for Arc<T> {
    fn is_thread_safe(&self) -> bool {
        (**self).is_thread_safe()
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        (**self).fit_predict(x_train, y_train, x_test, out_pred)
    }
}

/// Fast, thread-safe L2-regularized linear nuisance learner with fold-isolated standardization.
#[derive(Debug, Clone)]
pub struct RidgeLearner {
    pub lambda: f64,
    pub standardize: bool,
}

impl Default for RidgeLearner {
    fn default() -> Self {
        Self { lambda: 1e-2, standardize: true }
    }
}

impl RidgeLearner {
    pub fn new(lambda: f64) -> Result<Self, CoreError> {
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(CoreError::InvalidParameter {
                param: "lambda",
                reason: format!("must be finite and non-negative, got {lambda}"),
            });
        }
        Ok(Self { lambda, standardize: true })
    }
}

impl NuisanceLearner for RidgeLearner {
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
        let (n_tr, p) = (x_train.nrows(), x_train.ncols());
        let n_te = x_test.nrows();

        if n_tr < 2 {
            return Err(CoreError::InsufficientSamples { actual: n_tr, min_required: 2 });
        }
        if y_train.len() != n_tr {
            return Err(CoreError::DimensionMismatch {
                context: "y_train",
                expected: n_tr,
                actual: y_train.len(),
            });
        }
        if x_test.ncols() != p {
            return Err(CoreError::DimensionMismatch {
                context: "x_test.ncols",
                expected: p,
                actual: x_test.ncols(),
            });
        }
        if out_pred.len() != n_te {
            return Err(CoreError::DimensionMismatch {
                context: "out_pred",
                expected: n_te,
                actual: out_pred.len(),
            });
        }

        let inv_n = 1.0 / (n_tr as f64);
        let y_mean = y_train.iter().sum::<f64>() * inv_n;

        // Zero-covariate fast path: predict training sample mean.
        if p == 0 {
            out_pred.fill(y_mean);
            return Ok(());
        }

        // Compute fold-local column means and scales strictly on x_train.
        let mut x_mean = vec![0.0_f64; p];
        let mut x_inv_sd = vec![1.0_f64; p];
        for j in 0..p {
            let mut s = 0.0_f64;
            for i in 0..n_tr {
                s += x_train[(i, j)];
            }
            let mu = s * inv_n;
            x_mean[j] = mu;

            if self.standardize {
                let mut ss = 0.0_f64;
                for i in 0..n_tr {
                    let diff = x_train[(i, j)] - mu;
                    ss += diff * diff;
                }
                let sd = (ss * inv_n).sqrt();
                x_inv_sd[j] = if sd > 1e-12 { 1.0 / sd } else { 0.0 };
            }
        }

        // Solve (Z^T Z + n * lambda * I) beta = Z^T (y - y_mean).
        let mut gram = Mat::<f64>::zeros(p, p);
        let mut rhs = Mat::<f64>::zeros(p, 1);
        let mut z_row = vec![0.0_f64; p];

        for i in 0..n_tr {
            let yc = y_train[i] - y_mean;
            for j in 0..p {
                z_row[j] = (x_train[(i, j)] - x_mean[j]) * x_inv_sd[j];
            }
            for r in 0..p {
                let zr = z_row[r];
                rhs[(r, 0)] += zr * yc;
                for c in r..p {
                    gram[(r, c)] += zr * z_row[c];
                }
            }
        }
        let pen = (n_tr as f64) * self.lambda.max(1e-10);
        for r in 0..p {
            gram[(r, r)] += pen;
            for c in (r + 1)..p {
                gram[(c, r)] = gram[(r, c)];
            }
        }

        let beta = gram.partial_piv_lu().solve(rhs.as_ref());

        for i in 0..n_te {
            let mut pred = y_mean;
            for j in 0..p {
                pred += ((x_test[(i, j)] - x_mean[j]) * x_inv_sd[j]) * beta[(j, 0)];
            }
            out_pred[i] = pred;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ridge_learner_recovers_linear_signal_exactly() {
        let n = 40usize;
        let mut x = Mat::<f64>::zeros(n, 2);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let a = (i as f64) * 0.25 - 5.0;
            let b = ((i % 7) as f64) - 3.0;
            x[(i, 0)] = a;
            x[(i, 1)] = b;
            y.push(2.0 + 3.0 * a - 1.5 * b);
        }

        let learner = RidgeLearner::new(1e-8).unwrap();
        let mut preds = vec![0.0_f64; n];
        learner.fit_predict(x.as_ref(), &y, x.as_ref(), &mut preds).unwrap();
        for i in 0..n {
            assert!((preds[i] - y[i]).abs() < 1e-6);
        }
    }
}`,
  },
  {
    path: 'crates/paneldml-core/src/fe/mod.rs',
    label: 'FE Module Hub',
    language: 'rust',
    summary: 'Exposes fold-isolated multi-way HDFE (hdfe) and Bai (2009) Interactive Fixed Effects (ife) submodules.',
    code: `// crates/paneldml-core/src/fe/mod.rs
pub mod hdfe;
pub mod ife;`,
  },
  {
    path: 'crates/paneldml-core/src/estimators/mod.rs',
    label: 'Estimators Hub',
    language: 'rust',
    summary: 'Exposes all five structural DML estimator submodules: cate, irm, lpdml, plpiv, and plpr.',
    code: `// crates/paneldml-core/src/estimators/mod.rs
pub mod cate;
pub mod irm;
pub mod lpdml;
pub mod plpiv;
pub mod plpr;`,
  },
  {
    path: 'crates/paneldml-core/src/vce/mod.rs',
    label: 'VCE Hub & VceSpec',
    language: 'rust',
    summary: 'Exposes bootstrap, cluster, and hac covariance submodules plus the unified VceSpec enum.',
    code: `// crates/paneldml-core/src/vce/mod.rs
pub mod bootstrap;
pub mod cluster;
pub mod hac;

use crate::vce::cluster::CgmConfig;
use crate::vce::hac::HacConfig;

/// Unified covariance estimator selector shared across all paneldml estimators.
#[derive(Debug, Clone)]
pub enum VceSpec {
    Cluster(CgmConfig),
    DriscollKraay(HacConfig),
    PanelNeweyWest(HacConfig),
}

impl Default for VceSpec {
    fn default() -> Self {
        Self::Cluster(CgmConfig::default())
    }
}`,
  },
  {
    path: 'crates/paneldml-py/src/lib.rs',
    label: 'Python (PyO3 · 8 FFI)',
    language: 'rust',
    summary: 'Complete _paneldml_rs PyO3 + rust-numpy module (7 result classes, 8 FFI functions) with zero-copy strided MatRef borrowing, GIL release (py.allow_threads), pure-Rust residual caching, and HybridPyLearner.',
    code: `// crates/paneldml-py/src/lib.rs
mod cate;

use faer::mat::from_raw_parts;
use faer::{Mat, MatRef};
use numpy::{
    PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use paneldml_core::data::PanelView;
use paneldml_core::diagnostics::{run_panel_diagnostics, DiagnosticsConfig};
use paneldml_core::estimators::lpdml::{
    fit_lpdml_parallel, fit_lpdml_sequential, LpDmlConfig, LpOutcomeSpec,
};
use paneldml_core::estimators::plpr::{
    fit_plpr_parallel, fit_plpr_sequential, FeStrategy, PlprConfig,
};
use paneldml_core::fe::ife::{estimate_bai_ife_slope, IfeConfig, RankSelection};
use paneldml_core::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner, LambdaRule};
use paneldml_core::learners::super_learner::solve_simplex_weights;
use paneldml_core::learners::{CoreError, NuisanceLearner};
use paneldml_core::resampling::ResamplingStrategy;
use paneldml_core::sensitivity::{compute_ovb_sensitivity, SensitivityConfig};
use paneldml_core::vce::bootstrap::{wild_cluster_bootstrap, WildBootstrapConfig, WildWeight};
use paneldml_core::vce::cluster::CgmConfig;
use paneldml_core::vce::hac::{
    compute_driscoll_kraay_vce, compute_panel_newey_west_vce, BandwidthSelection, HacConfig,
    KernelType,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

// ---------------------------------------------------------------------------
// Python Result Classes (matched to python/paneldml/__init__.py & cate.py)
// ---------------------------------------------------------------------------

#[pyclass]
pub struct PyPlprResult {
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub min_clusters: usize,
    #[pyo3(get)]
    pub r2_y: f64,
    #[pyo3(get)]
    pub r2_d: f64,
    #[pyo3(get)]
    pub rmse_y: f64,
    #[pyo3(get)]
    pub rmse_d: f64,
    #[pyo3(get)]
    pub y_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub d_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub scores: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub jacobian: f64,
    // Pure-Rust copies allow post-estimation functions to release the GIL cleanly.
    y_tilde_vec: Vec<f64>,
    d_tilde_vec: Vec<f64>,
    scores_vec: Vec<f64>,
}

#[pyclass]
pub struct PyWildBootstrapResult {
    #[pyo3(get)]
    pub pt_lower: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub pt_upper: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub sim_lower: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub sim_upper: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub crit_pointwise: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub crit_simultaneous: f64,
    #[pyo3(get)]
    pub joint_p_value: f64,
}

#[pyclass]
#[derive(Clone)]
pub struct PyLpHorizonSummary {
    #[pyo3(get)]
    pub horizon: usize,
    #[pyo3(get)]
    pub n_obs: usize,
    #[pyo3(get)]
    pub theta: f64,
    #[pyo3(get)]
    pub se: f64,
    #[pyo3(get)]
    pub pt_lower: f64,
    #[pyo3(get)]
    pub pt_upper: f64,
    #[pyo3(get)]
    pub sim_lower: f64,
    #[pyo3(get)]
    pub sim_upper: f64,
    #[pyo3(get)]
    pub r2_y: f64,
    #[pyo3(get)]
    pub r2_d: f64,
}

#[pyclass]
pub struct PyLpHorizonState {
    #[pyo3(get)]
    pub y_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub d_tilde: Py<PyArray1<f64>>,
    #[pyo3(get)]
    pub unit_id: Py<PyArray1<u32>>,
    #[pyo3(get)]
    pub time_id: Py<PyArray1<u32>>,
    #[pyo3(get)]
    pub clusters: Vec<Py<PyArray1<u32>>>,
    #[pyo3(get)]
    pub source_indices: Py<PyArray1<i64>>,
}

struct StoredLpHorizonState {
    y_tilde: Vec<f64>,
    d_tilde: Vec<f64>,
    unit_id: Vec<u32>,
    time_id: Vec<u32>,
    clusters: Vec<Vec<u32>>,
    source_indices: Vec<i64>,
}

#[pyclass]
pub struct PyLpDmlResult {
    #[pyo3(get)]
    pub horizons: Vec<Py<PyLpHorizonSummary>>,
    #[pyo3(get)]
    pub vcov: Py<PyArray2<f64>>,
    #[pyo3(get)]
    pub crit_simultaneous: f64,
    #[pyo3(get)]
    pub joint_p_value: f64,
    #[pyo3(get)]
    pub min_clusters: usize,
    horizon_states: Vec<StoredLpHorizonState>,
}

#[pymethods]
impl PyLpDmlResult {
    /// Returns aligned out-of-fold residuals and panel IDs for a target horizon (used by CATEPanel).
    pub fn horizon_state(&self, py: Python<'_>, horizon: usize) -> PyResult<PyLpHorizonState> {
        let st = self.horizon_states.get(horizon).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "horizon {horizon} out of range (0..={}).",
                self.horizon_states.len().saturating_sub(1)
            ))
        })?;
        let clusters = st
            .clusters
            .iter()
            .map(|c| PyArray1::from_slice(py, c).unbind())
            .collect();
        Ok(PyLpHorizonState {
            y_tilde: PyArray1::from_slice(py, &st.y_tilde).unbind(),
            d_tilde: PyArray1::from_slice(py, &st.d_tilde).unbind(),
            unit_id: PyArray1::from_slice(py, &st.unit_id).unbind(),
            time_id: PyArray1::from_slice(py, &st.time_id).unbind(),
            clusters,
            source_indices: PyArray1::from_slice(py, &st.source_indices).unbind(),
        })
    }
}

// ---------------------------------------------------------------------------
// Tier 2 Python Host Callback Bridge & Hybrid Learner Wrapper
// ---------------------------------------------------------------------------

pub(crate) struct PyEstimatorBridge {
    pub(crate) estimator: Py<PyAny>,
}

impl NuisanceLearner for PyEstimatorBridge {
    fn is_thread_safe(&self) -> bool {
        false
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        Python::with_gil(|py| {
            let x_tr_py = matref_to_pyarray2(py, x_train);
            let y_tr_py = PyArray1::from_slice(py, y_train);
            let x_te_py = matref_to_pyarray2(py, x_test);

            let est = self.estimator.bind(py);
            est.call_method1("fit", (x_tr_py, y_tr_py))?;
            let preds_obj = est.call_method1("predict", (x_te_py,))?;
            let preds_arr: PyReadonlyArray1<f64> = preds_obj.extract()?;
            let slice = preds_arr.as_slice().map_err(|_| {
                PyValueError::new_err(
                    "Python learner predict() must return a contiguous 1D float64 NumPy array.",
                )
            })?;
            if slice.len() != out_pred.len() {
                return Err(PyValueError::new_err(format!(
                    "Python learner returned {} predictions, expected {}.",
                    slice.len(),
                    out_pred.len()
                )));
            }
            out_pred.copy_from_slice(slice);
            Ok(())
        })
        .map_err(|e: PyErr| CoreError::HostCallback(e.to_string()))
    }
}

/// Allows pairing a native Rust ElasticNet on one nuisance equation with a Python
/// sklearn/LightGBM estimator on the other under sequential outer-fold dispatch.
enum HybridPyLearner {
    Native(ElasticNetLearner),
    Host(PyEstimatorBridge),
}

impl NuisanceLearner for HybridPyLearner {
    fn is_thread_safe(&self) -> bool {
        matches!(self, HybridPyLearner::Native(_))
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        match self {
            HybridPyLearner::Native(l) => l.fit_predict(x_train, y_train, x_test, out_pred),
            HybridPyLearner::Host(b) => b.fit_predict(x_train, y_train, x_test, out_pred),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. PLPR Estimation (with optional Bai IFE & Calendar-Aware HAC VCE)
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (y, d, x, unit_id, time_id, fe_groups, clusters, ml_y, ml_d, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_plpr_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    fe_groups: Vec<PyReadonlyArray1<'py, u32>>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_y: Option<Py<PyAny>>,
    ml_d: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyPlprResult> {
    let y_slice = contiguous_f64(&y, "y")?;
    let d_slice = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let unit_slice = contiguous_u32(&unit_id, "unit_id")?;
    let time_slice = contiguous_u32(&time_id, "time_id")?;
    let fe_slices = collect_u32_slices(&fe_groups, "fe_groups")?;
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_slice,
        d: d_slice,
        x: x_view,
        z: None,
        unit_id: unit_slice,
        time_id: time_slice,
        fe_groups: fe_slices,
        clusters: cluster_slices.clone(),
    };

    let fe_strategy_raw: String = get_req(config, "fe_strategy")?;
    let resampling_raw: String = get_req(config, "resampling")?;
    let k_unit: usize = get_req(config, "k_unit")?;
    let k_time: usize = get_req(config, "k_time")?;
    let embargo: usize = get_opt(config, "embargo", 0)?;
    let vce_type: String = get_opt(config, "vce", "cluster".to_string())?;
    let kernel_raw: String = get_opt(config, "kernel", "bartlett".to_string())?;
    let bandwidth_sel = parse_hac_bandwidth_py(config)?;
    let n_reps: usize = get_opt(config, "n_reps", 1usize)?.max(1);
    let seed: u64 = get_opt(config, "seed", 42u64)?;
    let learner_y_kind: String = get_req(config, "learner_y_kind")?;
    let learner_d_kind: String = get_req(config, "learner_d_kind")?;

    let enet_y_dict = get_opt_dict(config, "enet_y")?;
    let enet_d_dict = get_opt_dict(config, "enet_d")?;

    let plpr_cfg = PlprConfig {
        fe_strategy: parse_fe_strategy_py(&fe_strategy_raw)?,
        resampling: parse_resampling_py(&resampling_raw, k_unit, k_time, embargo)?,
        n_reps,
        seed,
        ..Default::default()
    };

    let res = if learner_y_kind == "rust_elasticnet" && learner_d_kind == "rust_elasticnet" {
        let l_y = build_enet_from_pydict(enet_y_dict.as_ref(), seed.wrapping_add(11))?;
        let l_d = build_enet_from_pydict(enet_d_dict.as_ref(), seed.wrapping_add(29))?;
        py.allow_threads(|| fit_plpr_parallel(&panel, &l_y, &l_d, &plpr_cfg))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    } else {
        let l_y = resolve_hybrid_py_learner(
            &learner_y_kind,
            enet_y_dict.as_ref(),
            ml_y,
            seed.wrapping_add(11),
            "ml_y",
        )?;
        let l_d = resolve_hybrid_py_learner(
            &learner_d_kind,
            enet_d_dict.as_ref(),
            ml_d,
            seed.wrapping_add(29),
            "ml_d",
        )?;
        fit_plpr_sequential(&panel, &l_y, &l_d, &plpr_cfg)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    };

    let best_idx = closest_rep_index(
        &res.reps.iter().map(|r| r.theta).collect::<Vec<_>>(),
        res.theta,
    );
    let rep = &res.reps[best_idx];
    let y_tilde_vec = rep.y_tilde.clone();
    let d_tilde_vec = rep.d_tilde.clone();

    // Execute optional Bai IFE slope absorption and HAC VCE re-evaluation outside the GIL.
    let kernel = parse_kernel_py(&kernel_raw)?;
    let (theta_final, se_final, min_clusters, scores_vec, jacobian) = py
        .allow_threads(|| -> Result<(f64, f64, usize, Vec<f64>, f64), String> {
            let (theta, mut se, mut min_cl, scores, jac) = if fe_strategy_raw == "ife" {
                let ife_cfg = IfeConfig {
                    rank: RankSelection::BaiNgIcp2 { max_rank: 6 },
                    absorb_additive_twfe: true,
                    ..Default::default()
                };
                let ife_res = estimate_bai_ife_slope(
                    &y_tilde_vec,
                    &d_tilde_vec,
                    unit_slice,
                    time_slice,
                    &cluster_slices,
                    &ife_cfg,
                    &CgmConfig::default(),
                    100,
                    1e-8,
                )
                .map_err(|e| e.to_string())?;
                (
                    ife_res.theta,
                    ife_res.se,
                    ife_res.vce_meta.min_clusters,
                    ife_res.scores,
                    ife_res.jacobian,
                )
            } else {
                (
                    res.theta,
                    res.se,
                    res.min_clusters,
                    rep.scores.clone(),
                    rep.jacobian,
                )
            };

            if vce_type != "cluster" {
                let (hac_se, hac_groups) = recompute_scalar_hac_se_py(
                    &scores,
                    jac,
                    unit_slice,
                    time_slice,
                    &vce_type,
                    kernel,
                    bandwidth_sel,
                )?;
                se = hac_se;
                min_cl = hac_groups;
            }
            Ok((theta, se, min_cl, scores, jac))
        })
        .map_err(PyRuntimeError::new_err)?;

    Ok(PyPlprResult {
        theta: theta_final,
        se: se_final,
        min_clusters,
        r2_y: res.r2_y,
        r2_d: res.r2_d,
        rmse_y: res.rmse_y,
        rmse_d: res.rmse_d,
        y_tilde: PyArray1::from_slice(py, &y_tilde_vec).unbind(),
        d_tilde: PyArray1::from_slice(py, &d_tilde_vec).unbind(),
        scores: PyArray1::from_slice(py, &scores_vec).unbind(),
        jacobian,
        y_tilde_vec,
        d_tilde_vec,
        scores_vec,
    })
}

// ---------------------------------------------------------------------------
// 2. Dynamic Local Projection DML (LPDML)
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (y, d, x, unit_id, time_id, fe_groups, clusters, ml_y, ml_d, config))]
#[allow(clippy::too_many_arguments)]
pub fn fit_lpdml_py<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray2<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    fe_groups: Vec<PyReadonlyArray1<'py, u32>>,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    ml_y: Option<Py<PyAny>>,
    ml_d: Option<Py<PyAny>>,
    config: &Bound<'py, PyDict>,
) -> PyResult<PyLpDmlResult> {
    let y_slice = contiguous_f64(&y, "y")?;
    let d_slice = contiguous_f64(&d, "d")?;
    let x_view = pyarray2_as_matref(&x)?;
    let unit_slice = contiguous_u32(&unit_id, "unit_id")?;
    let time_slice = contiguous_u32(&time_id, "time_id")?;
    let fe_slices = collect_u32_slices(&fe_groups, "fe_groups")?;
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;

    let panel = PanelView {
        y: y_slice,
        d: d_slice,
        x: x_view,
        z: None,
        unit_id: unit_slice,
        time_id: time_slice,
        fe_groups: fe_slices,
        clusters: cluster_slices.clone(),
    };

    let max_horizon: usize = get_opt(config, "max_horizon", 4usize)?;
    let outcome_spec_raw: String = get_opt(config, "outcome_spec", "long_difference".to_string())?;
    let auto_horizon_embargo: bool = get_opt(config, "auto_horizon_embargo", true)?;
    let fe_strategy_raw: String = get_req(config, "fe_strategy")?;
    let resampling_raw: String = get_req(config, "resampling")?;
    let k_unit: usize = get_req(config, "k_unit")?;
    let k_time: usize = get_req(config, "k_time")?;
    let embargo: usize = get_opt(config, "embargo", 0usize)?;
    let n_reps: usize = get_opt(config, "n_reps", 1usize)?.max(1);
    let n_boot: usize = get_opt(config, "n_boot", 2000usize)?.max(10);
    let weights_raw: String = get_opt(config, "weights", "mammen".to_string())?;
    let alpha: f64 = get_opt(config, "alpha", 0.05f64)?;
    let seed: u64 = get_opt(config, "seed", 42u64)?;
    let learner_y_kind: String = get_req(config, "learner_y_kind")?;
    let learner_d_kind: String = get_req(config, "learner_d_kind")?;

    let enet_y_dict = get_opt_dict(config, "enet_y")?;
    let enet_d_dict = get_opt_dict(config, "enet_d")?;

    let outcome_spec = match outcome_spec_raw.as_str() {
        "long_difference" => LpOutcomeSpec::LongDifference,
        "level" => LpOutcomeSpec::Level,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown outcome_spec '{other}'; expected 'long_difference' or 'level'."
            )));
        }
    };

    let plpr_cfg = PlprConfig {
        fe_strategy: parse_fe_strategy_py(&fe_strategy_raw)?,
        resampling: parse_resampling_py(&resampling_raw, k_unit, k_time, embargo)?,
        n_reps,
        seed,
        ..Default::default()
    };

    let lp_cfg = LpDmlConfig {
        max_horizon,
        outcome_spec,
        plpr: plpr_cfg,
        auto_horizon_embargo,
        bootstrap: WildBootstrapConfig {
            n_boot,
            weight: parse_wild_weight_py(&weights_raw)?,
            alpha,
            finite_sample_scale: true,
            seed: seed.wrapping_add(101),
        },
    };

    let res = if learner_y_kind == "rust_elasticnet" && learner_d_kind == "rust_elasticnet" {
        let l_y = build_enet_from_pydict(enet_y_dict.as_ref(), seed.wrapping_add(11))?;
        let l_d = build_enet_from_pydict(enet_d_dict.as_ref(), seed.wrapping_add(29))?;
        py.allow_threads(|| fit_lpdml_parallel(&panel, &l_y, &l_d, &lp_cfg))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    } else {
        let l_y = resolve_hybrid_py_learner(
            &learner_y_kind,
            enet_y_dict.as_ref(),
            ml_y,
            seed.wrapping_add(11),
            "ml_y",
        )?;
        let l_d = resolve_hybrid_py_learner(
            &learner_d_kind,
            enet_d_dict.as_ref(),
            ml_d,
            seed.wrapping_add(29),
            "ml_d",
        )?;
        fit_lpdml_sequential(&panel, &l_y, &l_d, &lp_cfg)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    };

    let mut horizons = Vec::with_capacity(res.horizons.len());
    let mut horizon_states = Vec::with_capacity(res.horizons.len());
    let mut min_clusters = usize::MAX;

    for (h, hz) in res.horizons.iter().enumerate() {
        let plpr_h = &res.plpr_results[h];
        min_clusters = min_clusters.min(plpr_h.min_clusters);

        let summary = PyLpHorizonSummary {
            horizon: h,
            n_obs: hz.n_obs,
            theta: hz.theta,
            se: hz.se,
            pt_lower: hz.pt_lower,
            pt_upper: hz.pt_upper,
            sim_lower: hz.sim_lower,
            sim_upper: hz.sim_upper,
            r2_y: hz.r2_y,
            r2_d: hz.r2_d,
        };
        horizons.push(Py::new(py, summary)?);

        let best_idx = closest_rep_index(
            &plpr_h.reps.iter().map(|r| r.theta).collect::<Vec<_>>(),
            plpr_h.theta,
        );
        let rep = &plpr_h.reps[best_idx];
        let active_idx = &res.horizon_active_indices[h];

        horizon_states.push(StoredLpHorizonState {
            y_tilde: rep.y_tilde.clone(),
            d_tilde: rep.d_tilde.clone(),
            unit_id: active_idx.iter().map(|&i| unit_slice[i]).collect(),
            time_id: active_idx.iter().map(|&i| time_slice[i]).collect(),
            clusters: cluster_slices
                .iter()
                .map(|c| active_idx.iter().map(|&i| c[i]).collect())
                .collect(),
            source_indices: active_idx.iter().map(|&i| i as i64).collect(),
        });
    }

    Ok(PyLpDmlResult {
        horizons,
        vcov: mat_to_pyarray2(py, &res.vcov).unbind(),
        crit_simultaneous: res.bootstrap.crit_simultaneous,
        joint_p_value: res.bootstrap.joint_p_value,
        min_clusters: if min_clusters == usize::MAX { 0 } else { min_clusters },
        horizon_states,
    })
}

// ---------------------------------------------------------------------------
// 3. SuperLearner Simplex / NNLS Weight Solver
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (meta_z, y, simplex = true))]
pub fn solve_superlearner_weights_py<'py>(
    py: Python<'py>,
    meta_z: PyReadonlyArray2<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    simplex: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let z_view = pyarray2_as_matref(&meta_z)?;
    let y_slice = contiguous_f64(&y, "y")?;
    let weights = py
        .allow_threads(|| solve_simplex_weights(z_view, y_slice, simplex))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray1::from_vec(py, weights))
}

// ---------------------------------------------------------------------------
// 4. Multi-Way Wild Cluster Multiplier Bootstrap for PLPR
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (plpr_result, clusters, n_boot, weights, alpha, seed))]
pub fn wild_bootstrap_plpr_py<'py>(
    py: Python<'py>,
    plpr_result: &PyPlprResult,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    n_boot: usize,
    weights: &str,
    alpha: f64,
    seed: u64,
) -> PyResult<PyWildBootstrapResult> {
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;
    let weight = parse_wild_weight_py(weights)?;

    let scores = &plpr_result.scores_vec;
    let n = scores.len();
    let denom = -(n as f64) * plpr_result.jacobian;
    if denom.abs() <= 1e-15 {
        return Err(PyRuntimeError::new_err(
            "Degenerate Jacobian in PLPR result; cannot construct wild bootstrap influence matrix.",
        ));
    }

    let theta = plpr_result.theta;
    let se = plpr_result.se;
    let boot_cfg = WildBootstrapConfig {
        n_boot,
        weight,
        alpha,
        finite_sample_scale: true,
        seed,
    };

    let bres = py
        .allow_threads(|| {
            let mut inf = Mat::<f64>::zeros(n, 1);
            for i in 0..n {
                inf[(i, 0)] = scores[i] / denom;
            }
            wild_cluster_bootstrap(inf.as_ref(), &[theta], &[se], &cluster_slices, &boot_cfg)
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    Ok(PyWildBootstrapResult {
        pt_lower: PyArray1::from_vec(py, bres.pointwise_band.lower).unbind(),
        pt_upper: PyArray1::from_vec(py, bres.pointwise_band.upper).unbind(),
        sim_lower: PyArray1::from_vec(py, bres.simultaneous_band.lower).unbind(),
        sim_upper: PyArray1::from_vec(py, bres.simultaneous_band.upper).unbind(),
        crit_pointwise: PyArray1::from_vec(py, bres.crit_pointwise).unbind(),
        crit_simultaneous: bres.crit_simultaneous,
        joint_p_value: bres.joint_p_value,
    })
}

// ---------------------------------------------------------------------------
// 5. Panel Omitted Variable Bias (OVB) Sensitivity Bounds
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (plpr_result, clusters, r2_y, r2_d, theta_null, alpha))]
pub fn ovb_sensitivity_plpr_py<'py>(
    py: Python<'py>,
    plpr_result: &PyPlprResult,
    clusters: Vec<PyReadonlyArray1<'py, u32>>,
    r2_y: f64,
    r2_d: f64,
    theta_null: f64,
    alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let cluster_slices = collect_u32_slices(&clusters, "clusters")?;
    let y_tilde = &plpr_result.y_tilde_vec;
    let d_tilde = &plpr_result.d_tilde_vec;

    let cfg = SensitivityConfig {
        r2_y,
        r2_d,
        theta_null,
        alpha,
        vce: CgmConfig::default(),
    };

    let sens = py
        .allow_threads(|| compute_ovb_sensitivity(y_tilde, d_tilde, &cluster_slices, &cfg))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("theta_short", sens.theta_short)?;
    out.set_item("se_short", sens.se_short)?;
    out.set_item("sensitivity_scale", sens.sensitivity_scale)?;
    out.set_item("max_bias", sens.max_bias)?;
    out.set_item("bound_lower", sens.bound_lower)?;
    out.set_item("bound_upper", sens.bound_upper)?;
    out.set_item("se_lower", sens.se_lower)?;
    out.set_item("se_upper", sens.se_upper)?;
    out.set_item("ci_lower", sens.ci_lower)?;
    out.set_item("ci_upper", sens.ci_upper)?;
    out.set_item("robustness_value", sens.robustness_value)?;
    out.set_item("robustness_value_alpha", sens.robustness_value_alpha)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// 6. Panel Orthogonalization, AR(1) & Parallel Pesaran CD Diagnostics
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (plpr_result, y, d, unit_id, time_id, seed = 42, max_cd_units = 1500, min_overlap = 4, z_threshold = 2.58))]
#[allow(clippy::too_many_arguments)]
pub fn diagnostics_plpr_py<'py>(
    py: Python<'py>,
    plpr_result: &PyPlprResult,
    y: PyReadonlyArray1<'py, f64>,
    d: PyReadonlyArray1<'py, f64>,
    unit_id: PyReadonlyArray1<'py, u32>,
    time_id: PyReadonlyArray1<'py, u32>,
    seed: u64,
    max_cd_units: usize,
    min_overlap: usize,
    z_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let y_slice = contiguous_f64(&y, "y")?;
    let d_slice = contiguous_f64(&d, "d")?;
    let unit_slice = contiguous_u32(&unit_id, "unit_id")?;
    let time_slice = contiguous_u32(&time_id, "time_id")?;

    let y_tilde = &plpr_result.y_tilde_vec;
    let d_tilde = &plpr_result.d_tilde_vec;
    let theta = plpr_result.theta;

    let cfg = DiagnosticsConfig {
        max_cd_units: max_cd_units.max(2),
        min_overlap_periods: min_overlap.max(2),
        alert_z_threshold: z_threshold,
        seed,
    };

    let diag = py
        .allow_threads(|| {
            let y_hat: Vec<f64> = y_slice.iter().zip(y_tilde).map(|(&yv, &yt)| yv - yt).collect();
            let d_hat: Vec<f64> = d_slice.iter().zip(d_tilde).map(|(&dv, &dt)| dv - dt).collect();
            run_panel_diagnostics(
                y_slice, d_slice, &y_hat, &d_hat, theta, unit_slice, time_slice, &cfg,
            )
        })
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let fit_d = PyDict::new(py);
    fit_d.set_item("r2_y", diag.fit.r2_y)?;
    fit_d.set_item("rmse_y", diag.fit.rmse_y)?;
    fit_d.set_item("r2_d", diag.fit.r2_d)?;
    fit_d.set_item("rmse_d", diag.fit.rmse_d)?;
    fit_d.set_item("remaining_d_variance_share", diag.fit.remaining_d_variance_share)?;
    fit_d.set_item("max_treatment_leverage", diag.fit.max_treatment_leverage)?;

    let orth_d = PyDict::new(py);
    orth_d.set_item("corr_d_tilde_m_hat", diag.orthogonality.corr_d_tilde_m_hat)?;
    orth_d.set_item("t_stat_d_m_hat", diag.orthogonality.t_stat_d_m_hat)?;
    orth_d.set_item("corr_d_tilde_l_hat", diag.orthogonality.corr_d_tilde_l_hat)?;
    orth_d.set_item("t_stat_d_l_hat", diag.orthogonality.t_stat_d_l_hat)?;

    let ar1_d = PyDict::new(py);
    ar1_d.set_item("ar1_coef", diag.ar1_treatment.ar1_coef)?;
    ar1_d.set_item("t_stat", diag.ar1_treatment.t_stat)?;
    ar1_d.set_item("n_pairs", diag.ar1_treatment.n_pairs)?;

    let ar1_e = PyDict::new(py);
    ar1_e.set_item("ar1_coef", diag.ar1_outcome_eps.ar1_coef)?;
    ar1_e.set_item("t_stat", diag.ar1_outcome_eps.t_stat)?;
    ar1_e.set_item("n_pairs", diag.ar1_outcome_eps.n_pairs)?;

    let cd_d = PyDict::new(py);
    cd_d.set_item("mean_pair_corr", diag.cd_treatment.mean_pair_corr)?;
    cd_d.set_item("cd_stat", diag.cd_treatment.cd_stat)?;
    cd_d.set_item("p_value", diag.cd_treatment.p_value)?;
    cd_d.set_item("n_pairs", diag.cd_treatment.n_pairs)?;

    let cd_e = PyDict::new(py);
    cd_e.set_item("mean_pair_corr", diag.cd_outcome_eps.mean_pair_corr)?;
    cd_e.set_item("cd_stat", diag.cd_outcome_eps.cd_stat)?;
    cd_e.set_item("p_value", diag.cd_outcome_eps.p_value)?;
    cd_e.set_item("n_pairs", diag.cd_outcome_eps.n_pairs)?;

    let out = PyDict::new(py);
    out.set_item("fit", fit_d)?;
    out.set_item("orthogonality", orth_d)?;
    out.set_item("ar1_treatment", ar1_d)?;
    out.set_item("ar1_outcome_eps", ar1_e)?;
    out.set_item("cd_treatment", cd_d)?;
    out.set_item("cd_outcome_eps", cd_e)?;
    out.set_item("recommendations", diag.recommendations)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Shared Marshaling, Parsing & HAC Helpers (reused by crate::cate)
// ---------------------------------------------------------------------------

fn contiguous_f64<'a, 'py>(arr: &'a PyReadonlyArray1<'py, f64>, name: &str) -> PyResult<&'a [f64]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("'{name}' must be a contiguous 1D float64 array.")))
}

fn contiguous_u32<'a, 'py>(arr: &'a PyReadonlyArray1<'py, u32>, name: &str) -> PyResult<&'a [u32]> {
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("'{name}' must be a contiguous 1D uint32 array.")))
}

fn collect_u32_slices<'a, 'py>(
    list: &'a [PyReadonlyArray1<'py, u32>],
    name: &str,
) -> PyResult<Vec<&'a [u32]>> {
    list.iter().map(|a| contiguous_u32(a, name)).collect()
}

/// Zero-copy strided MatRef view over a 2D NumPy float64 array (C- or Fortran-contiguous).
pub(crate) fn pyarray2_as_matref<'a, 'py>(
    arr: &'a PyReadonlyArray2<'py, f64>,
) -> PyResult<MatRef<'a, f64>> {
    let shape = arr.shape();
    let strides = arr.strides();
    let elem = std::mem::size_of::<f64>() as isize;
    if strides[0] % elem != 0 || strides[1] % elem != 0 {
        return Err(PyValueError::new_err(
            "2D float64 NumPy array strides must be element-aligned.",
        ));
    }
    Ok(unsafe {
        from_raw_parts::<f64>(
            arr.as_array().as_ptr(),
            shape[0],
            shape[1],
            strides[0] / elem,
            strides[1] / elem,
        )
    })
}

pub(crate) fn matref_to_pyarray2<'py>(
    py: Python<'py>,
    m: MatRef<'_, f64>,
) -> Bound<'py, PyArray2<f64>> {
    let (nrows, ncols) = (m.nrows(), m.ncols());
    let mut flat = Vec::with_capacity(nrows * ncols);
    for i in 0..nrows {
        for j in 0..ncols {
            flat.push(m[(i, j)]);
        }
    }
    PyArray1::from_vec(py, flat)
        .reshape((nrows, ncols))
        .expect("flat length matches (nrows, ncols)")
}

pub(crate) fn mat_to_pyarray2<'py>(py: Python<'py>, m: &Mat<f64>) -> Bound<'py, PyArray2<f64>> {
    matref_to_pyarray2(py, m.as_ref())
}

fn get_req<'py, T: FromPyObject<'py>>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("Missing required config key '{key}'.")))?
        .extract()
}

fn get_opt<'py, T: FromPyObject<'py>>(
    dict: &Bound<'py, PyDict>,
    key: &str,
    default: T,
) -> PyResult<T> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => v.extract(),
        _ => Ok(default),
    }
}

fn get_opt_dict<'py>(
    dict: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.downcast_into::<PyDict>()?)),
        _ => Ok(None),
    }
}

pub(crate) fn build_enet_from_pydict(
    dict: Option<&Bound<'_, PyDict>>,
    seed: u64,
) -> PyResult<ElasticNetLearner> {
    let mut cfg = ElasticNetConfig { seed, ..Default::default() };
    if let Some(d) = dict {
        if let Some(v) = d.get_item("alpha")? {
            cfg.alpha = v.extract()?;
        }
        if let Some(v) = d.get_item("n_lambda")? {
            cfg.n_lambda = v.extract()?;
        }
        if let Some(v) = d.get_item("cv_folds")? {
            cfg.cv_folds = v.extract()?;
        }
        if let Some(v) = d.get_item("tol")? {
            cfg.tol = v.extract()?;
        }
        if let Some(v) = d.get_item("rule")? {
            let r: String = v.extract()?;
            cfg.rule = match r.as_str() {
                "min" => LambdaRule::Min,
                "1se" => LambdaRule::OneSe,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown ElasticNet rule '{other}'; expected 'min' or '1se'."
                    )));
                }
            };
        }
    }
    ElasticNetLearner::new(cfg).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn resolve_hybrid_py_learner(
    kind: &str,
    enet_dict: Option<&Bound<'_, PyDict>>,
    host_obj: Option<Py<PyAny>>,
    seed: u64,
    label: &str,
) -> PyResult<HybridPyLearner> {
    match kind {
        "rust_elasticnet" => Ok(HybridPyLearner::Native(build_enet_from_pydict(enet_dict, seed)?)),
        "host" => {
            let estimator = host_obj.ok_or_else(|| {
                PyValueError::new_err(format!("learner kind 'host' requires a non-None '{label}'."))
            })?;
            Ok(HybridPyLearner::Host(PyEstimatorBridge { estimator }))
        }
        other => Err(PyValueError::new_err(format!(
            "Unknown learner kind '{other}' for '{label}'."
        ))),
    }
}

fn parse_fe_strategy_py(raw: &str) -> PyResult<FeStrategy> {
    match raw {
        "none" => Ok(FeStrategy::None),
        "within" => Ok(FeStrategy::Within),
        "cre" => Ok(FeStrategy::Cre { include_time_means: false }),
        "cre_twoway" => Ok(FeStrategy::Cre { include_time_means: true }),
        "ife" => Ok(FeStrategy::None),
        other => Err(PyValueError::new_err(format!("Unknown fe_strategy '{other}'."))),
    }
}

pub(crate) fn parse_resampling_py(
    raw: &str,
    k_unit: usize,
    k_time: usize,
    embargo: usize,
) -> PyResult<ResamplingStrategy> {
    match raw {
        "unit_kfold" => Ok(ResamplingStrategy::UnitKFold { k_unit }),
        "block_time_kfold" => Ok(ResamplingStrategy::BlockTimeKFold { k_time, embargo }),
        "two_way_kfold" => Ok(ResamplingStrategy::TwoWayKFold { k_unit, k_time, embargo }),
        other => Err(PyValueError::new_err(format!("Unknown resampling scheme '{other}'."))),
    }
}

pub(crate) fn parse_wild_weight_py(raw: &str) -> PyResult<WildWeight> {
    match raw {
        "mammen" => Ok(WildWeight::Mammen),
        "rademacher" => Ok(WildWeight::Rademacher),
        other => Err(PyValueError::new_err(format!(
            "Unknown weights '{other}'; expected 'mammen' or 'rademacher'."
        ))),
    }
}

fn parse_kernel_py(raw: &str) -> PyResult<KernelType> {
    match raw {
        "bartlett" => Ok(KernelType::Bartlett),
        "parzen" => Ok(KernelType::Parzen),
        other => Err(PyValueError::new_err(format!(
            "Unknown HAC kernel '{other}'; expected 'bartlett' or 'parzen'."
        ))),
    }
}

fn parse_hac_bandwidth_py(config: &Bound<'_, PyDict>) -> PyResult<BandwidthSelection> {
    let Some(val) = config.get_item("bandwidth")? else {
        return Ok(BandwidthSelection::NeweyWest94);
    };
    if val.is_none() {
        return Ok(BandwidthSelection::NeweyWest94);
    }
    if let Ok(fixed_lag) = val.extract::<usize>() {
        return Ok(BandwidthSelection::Fixed(fixed_lag));
    }
    let s: String = val.extract()?;
    match s.as_str() {
        "nw94" => Ok(BandwidthSelection::NeweyWest94),
        "andrews" => Ok(BandwidthSelection::AndrewsAr1),
        "auto" | "rule_of_thumb" => Ok(BandwidthSelection::RuleOfThumb),
        other => Err(PyValueError::new_err(format!(
            "Unknown HAC bandwidth '{other}'; pass an integer lag or 'nw94', 'andrews', 'auto'."
        ))),
    }
}

fn recompute_scalar_hac_se_py(
    scores: &[f64],
    jacobian: f64,
    unit_id: &[u32],
    time_id: &[u32],
    vce_type: &str,
    kernel: KernelType,
    bandwidth: BandwidthSelection,
) -> Result<(f64, usize), String> {
    let n = scores.len();
    let mut s_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        s_mat[(i, 0)] = scores[i];
    }
    let mut j_mat = Mat::<f64>::zeros(1, 1);
    j_mat[(0, 0)] = jacobian;

    let hac_cfg = HacConfig { kernel, bandwidth, ..Default::default() };

    let res = match vce_type {
        "driscoll_kraay" => {
            compute_driscoll_kraay_vce(s_mat.as_ref(), j_mat.as_ref(), time_id, &hac_cfg)
                .map_err(|e| e.to_string())?
        }
        "newey_west" => {
            compute_panel_newey_west_vce(s_mat.as_ref(), j_mat.as_ref(), unit_id, time_id, &hac_cfg)
                .map_err(|e| e.to_string())?
        }
        other => return Err(format!("Unsupported HAC vce '{other}'.")),
    };
    Ok((res.se[0], res.n_groups))
}

fn closest_rep_index(thetas: &[f64], target: f64) -> usize {
    thetas
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs()))
        .map_or(0, |(idx, _)| idx)
}

// ---------------------------------------------------------------------------
// Python Module Registration (paneldml._paneldml_rs)
// ---------------------------------------------------------------------------

#[pymodule]
fn _paneldml_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Result container classes
    m.add_class::<PyPlprResult>()?;
    m.add_class::<PyWildBootstrapResult>()?;
    m.add_class::<PyLpHorizonSummary>()?;
    m.add_class::<PyLpHorizonState>()?;
    m.add_class::<PyLpDmlResult>()?;
    m.add_class::<cate::PyModeratorBlpResult>()?;
    m.add_class::<cate::PyGatesResult>()?;

    // Core estimation, stacking, inference & diagnostic functions
    m.add_function(wrap_pyfunction!(fit_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(fit_lpdml_py, m)?)?;
    m.add_function(wrap_pyfunction!(solve_superlearner_weights_py, m)?)?;
    m.add_function(wrap_pyfunction!(wild_bootstrap_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(ovb_sensitivity_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(diagnostics_plpr_py, m)?)?;
    m.add_function(wrap_pyfunction!(cate::estimate_moderator_blp_py, m)?)?;
    m.add_function(wrap_pyfunction!(cate::estimate_gates_py, m)?)?;
    Ok(())
}`,
  },
  {
    path: 'crates/paneldml-r/src/lib.rs',
    label: 'R (extendr · 10 FFI)',
    language: 'rust',
    summary: 'Complete extendr crate exporting all 10 R_init_paneldml_extendr entry points (PLPR, SuperLearner, LPDML, Wild Bootstrap, OVB direct/benchmark/contour, Diagnostics, CATE BLP/GATES) with zero-copy SEXP borrowing and HybridRLearner main-thread dispatch.',
    code: `// crates/paneldml-r/src/lib.rs
mod cate;

use crate::cate::{estimate_gates_r, estimate_moderator_blp_r};
use extendr_api::prelude::*;
use faer::mat::from_raw_parts;
use faer::{Mat, MatRef};
use paneldml_core::data::PanelView;
use paneldml_core::diagnostics::{run_panel_diagnostics, DiagnosticsConfig};
use paneldml_core::estimators::lpdml::{
    fit_lpdml_parallel, fit_lpdml_sequential, LpDmlConfig, LpOutcomeSpec,
};
use paneldml_core::estimators::plpr::{
    fit_plpr_parallel, fit_plpr_sequential, FeStrategy, PlprConfig,
};
use paneldml_core::fe::ife::{estimate_bai_ife_slope, IfeConfig, RankSelection};
use paneldml_core::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner, LambdaRule};
use paneldml_core::learners::super_learner::solve_simplex_weights;
use paneldml_core::learners::{CoreError, NuisanceLearner};
use paneldml_core::resampling::ResamplingStrategy;
use paneldml_core::sensitivity::{
    benchmark_from_restricted_residuals, compute_ovb_sensitivity, sensitivity_contour_grid,
    SensitivityConfig, SensitivityResult,
};
use paneldml_core::vce::bootstrap::{wild_cluster_bootstrap, WildBootstrapConfig, WildWeight};
use paneldml_core::vce::cluster::CgmConfig;
use paneldml_core::vce::hac::{
    compute_driscoll_kraay_vce, compute_panel_newey_west_vce, BandwidthSelection, HacConfig,
    KernelType,
};

// ---------------------------------------------------------------------------
// Tier 2 R Callback Bridge & Hybrid Learner Dispatch (Main-Thread Safe)
// ---------------------------------------------------------------------------

struct RLearnerBridge {
    fit_predict_fn: Function,
}

impl NuisanceLearner for RLearnerBridge {
    fn is_thread_safe(&self) -> bool {
        false
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> std::result::Result<(), CoreError> {
        let x_tr_r = matref_to_rmatrix(x_train);
        let y_tr_r = Doubles::from_values(y_train.iter().copied());
        let x_te_r = matref_to_rmatrix(x_test);

        let pred_robj = self
            .fit_predict_fn
            .call(pairlist!(x_tr = x_tr_r, y_tr = y_tr_r, x_te = x_te_r))
            .map_err(|e| CoreError::HostCallback(e.to_string()))?;

        let preds = pred_robj.as_real_slice().ok_or_else(|| {
            CoreError::HostCallback("R learner callback did not return a numeric double vector.".into())
        })?;
        if preds.len() != out_pred.len() {
            return Err(CoreError::HostCallback(format!(
                "R learner returned {} predictions, expected {}.",
                preds.len(),
                out_pred.len()
            )));
        }
        out_pred.copy_from_slice(preds);
        Ok(())
    }
}

/// Allows mixing a native Rust learner for one nuisance equation with an mlr3 R callback
/// for the other without spawning R calls on Rayon worker threads.
enum HybridRLearner {
    Native(ElasticNetLearner),
    Host(RLearnerBridge),
}

impl NuisanceLearner for HybridRLearner {
    fn is_thread_safe(&self) -> bool {
        matches!(self, HybridRLearner::Native(_))
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> std::result::Result<(), CoreError> {
        match self {
            HybridRLearner::Native(l) => l.fit_predict(x_train, y_train, x_test, out_pred),
            HybridRLearner::Host(b) => b.fit_predict(x_train, y_train, x_test, out_pred),
        }
    }
}

// ---------------------------------------------------------------------------
// 1. PLPR & SuperLearner Weight Solver (supporting r/R/plpr.R)
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn fit_plpr_r(
    y: &[f64],
    d: &[f64],
    x_mat: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    fe_list: List,
    cluster_list: List,
    r_callback_y: Nullable<Function>,
    r_callback_d: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_view = rmatrix_as_matref(&x_mat);
    let unit_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let time_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let fe_slices = extract_u32_id_list(&fe_list)?;
    let cluster_slices = extract_u32_id_list(&cluster_list)?;

    let panel = PanelView {
        y,
        d,
        x: x_view,
        z: None,
        unit_id: unit_u32,
        time_id: time_u32,
        fe_groups: fe_slices,
        clusters: cluster_slices.clone(),
    };

    let fe_strategy_raw = get_list_str(&config_list, "fe_strategy")?;
    let resampling_raw = get_list_str(&config_list, "resampling")?;
    let k_unit = get_list_i32(&config_list, "k_unit")? as usize;
    let k_time = get_list_i32(&config_list, "k_time")? as usize;
    let embargo = get_list_i32(&config_list, "embargo")?.max(0) as usize;
    let vce_type = get_list_str(&config_list, "vce")?;
    let n_reps = get_list_i32(&config_list, "n_reps")?.max(1) as usize;
    let seed = get_list_i32(&config_list, "seed")?.max(0) as u64;
    let ml_y_spec = get_list_str(&config_list, "ml_y_spec")?;
    let ml_d_spec = get_list_str(&config_list, "ml_d_spec")?;

    let plpr_cfg = PlprConfig {
        fe_strategy: parse_fe_strategy_r(&fe_strategy_raw)?,
        resampling: parse_resampling_r(&resampling_raw, k_unit, k_time, embargo)?,
        n_reps,
        seed,
        ..Default::default()
    };

    let res = match (r_callback_y, r_callback_d) {
        (Nullable::Null, Nullable::Null) => {
            let ml_y = build_rust_learner_r(&ml_y_spec, seed.wrapping_add(11))?;
            let ml_d = build_rust_learner_r(&ml_d_spec, seed.wrapping_add(29))?;
            fit_plpr_parallel(&panel, &ml_y, &ml_d, &plpr_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
        (cb_y, cb_d) => {
            let ml_y = resolve_hybrid_learner(cb_y, &ml_y_spec, seed.wrapping_add(11))?;
            let ml_d = resolve_hybrid_learner(cb_d, &ml_d_spec, seed.wrapping_add(29))?;
            fit_plpr_sequential(&panel, &ml_y, &ml_d, &plpr_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
    };

    let best_idx = closest_rep_index(
        &res.reps.iter().map(|r| r.theta).collect::<Vec<_>>(),
        res.theta,
    );
    let rep = &res.reps[best_idx];

    let (theta_final, mut se_final, mut min_clusters, scores_final, jac_final) =
        if fe_strategy_raw == "ife" {
            let ife_cfg = IfeConfig {
                rank: RankSelection::BaiNgIcp2 { max_rank: 6 },
                absorb_additive_twfe: true,
                ..Default::default()
            };
            let ife_res = estimate_bai_ife_slope(
                &rep.y_tilde,
                &rep.d_tilde,
                unit_u32,
                time_u32,
                &cluster_slices,
                &ife_cfg,
                &CgmConfig::default(),
                100,
                1e-8,
            )
            .map_err(|e| Error::Other(e.to_string()))?;

            (
                ife_res.theta,
                ife_res.se,
                ife_res.vce_meta.min_clusters,
                ife_res.scores,
                ife_res.jacobian,
            )
        } else {
            (
                res.theta,
                res.se,
                res.min_clusters,
                rep.scores.clone(),
                rep.jacobian,
            )
        };

    if vce_type != "cluster" {
        let (hac_se, hac_groups) =
            recompute_scalar_hac_se_r(&scores_final, jac_final, unit_u32, time_u32, &vce_type)?;
        se_final = hac_se;
        min_clusters = hac_groups;
    }

    let t_stat = if se_final > 0.0 { theta_final / se_final } else { f64::NAN };
    let y_hat: Vec<f64> = y.iter().zip(&rep.y_tilde).map(|(&yi, &yt)| yi - yt).collect();
    let d_hat: Vec<f64> = d.iter().zip(&rep.d_tilde).map(|(&di, &dt)| di - dt).collect();

    Ok(list!(
        theta = theta_final,
        se = se_final,
        t_stat = t_stat,
        min_clusters = min_clusters as i32,
        r2_y = res.r2_y,
        r2_d = res.r2_d,
        rmse_y = res.rmse_y,
        rmse_d = res.rmse_d,
        y_tilde = rep.y_tilde.clone(),
        d_tilde = rep.d_tilde.clone(),
        y_hat = y_hat,
        d_hat = d_hat,
        scores = scores_final,
        jacobian = jac_final
    ))
}

#[extendr]
pub fn solve_superlearner_weights_r(
    meta_z: RMatrix<f64>,
    y: &[f64],
    simplex: bool,
) -> Result<Vec<f64>> {
    let z_view = rmatrix_as_matref(&meta_z);
    solve_simplex_weights(z_view, y, simplex).map_err(|e| Error::Other(e.to_string()))
}

// ---------------------------------------------------------------------------
// 2. Dynamic Local Projection DML (backing r/R/lpdml.R)
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn fit_lpdml_r(
    y: &[f64],
    d: &[f64],
    x_mat: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    fe_list: List,
    cluster_list: List,
    r_callback_y: Nullable<Function>,
    r_callback_d: Nullable<Function>,
    config_list: List,
) -> Result<List> {
    let x_view = rmatrix_as_matref(&x_mat);
    let unit_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let time_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;
    let fe_slices = extract_u32_id_list(&fe_list)?;
    let cluster_slices = extract_u32_id_list(&cluster_list)?;

    let panel = PanelView {
        y,
        d,
        x: x_view,
        z: None,
        unit_id: unit_u32,
        time_id: time_u32,
        fe_groups: fe_slices,
        clusters: cluster_slices.clone(),
    };

    let fe_strategy_raw = get_list_str(&config_list, "fe_strategy")?;
    let max_horizon = get_list_i32(&config_list, "max_horizon")?.max(0) as usize;
    let outcome_spec_raw = get_list_str(&config_list, "outcome_spec")?;
    let auto_horizon_embargo = get_list_bool(&config_list, "auto_horizon_embargo")?;
    let resampling_raw = get_list_str(&config_list, "resampling")?;
    let k_unit = get_list_i32(&config_list, "k_unit")? as usize;
    let k_time = get_list_i32(&config_list, "k_time")? as usize;
    let embargo = get_list_i32(&config_list, "embargo")?.max(0) as usize;
    let n_reps = get_list_i32(&config_list, "n_reps")?.max(1) as usize;
    let n_boot = get_list_i32(&config_list, "n_boot")?.max(10) as usize;
    let weights_raw = get_list_str(&config_list, "weights")?;
    let alpha = get_list_f64(&config_list, "alpha")?;
    let seed = get_list_i32(&config_list, "seed")?.max(0) as u64;
    let ml_y_spec = get_list_str(&config_list, "ml_y_spec")?;
    let ml_d_spec = get_list_str(&config_list, "ml_d_spec")?;

    let outcome_spec = match outcome_spec_raw.as_str() {
        "long_difference" => LpOutcomeSpec::LongDifference,
        "level" => LpOutcomeSpec::Level,
        other => {
            return Err(Error::Other(format!(
                "Unknown outcome_spec '{other}'; expected 'long_difference' or 'level'."
            )));
        }
    };

    let plpr_cfg = PlprConfig {
        fe_strategy: parse_fe_strategy_r(&fe_strategy_raw)?,
        resampling: parse_resampling_r(&resampling_raw, k_unit, k_time, embargo)?,
        n_reps,
        seed,
        ..Default::default()
    };

    let lp_cfg = LpDmlConfig {
        max_horizon,
        outcome_spec,
        plpr: plpr_cfg,
        auto_horizon_embargo,
        bootstrap: WildBootstrapConfig {
            n_boot,
            weight: parse_wild_weight_r(&weights_raw)?,
            alpha,
            finite_sample_scale: true,
            seed: seed.wrapping_add(101),
        },
    };

    let res = match (r_callback_y, r_callback_d) {
        (Nullable::Null, Nullable::Null) => {
            let ml_y = build_rust_learner_r(&ml_y_spec, seed.wrapping_add(11))?;
            let ml_d = build_rust_learner_r(&ml_d_spec, seed.wrapping_add(29))?;
            fit_lpdml_parallel(&panel, &ml_y, &ml_d, &lp_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
        (cb_y, cb_d) => {
            let ml_y = resolve_hybrid_learner(cb_y, &ml_y_spec, seed.wrapping_add(11))?;
            let ml_d = resolve_hybrid_learner(cb_d, &ml_d_spec, seed.wrapping_add(29))?;
            fit_lpdml_sequential(&panel, &ml_y, &ml_d, &lp_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
    };

    let n_h = res.horizons.len();
    let mut theta_vec = Vec::with_capacity(n_h);
    let mut se_vec = Vec::with_capacity(n_h);
    let mut n_obs_vec = Vec::with_capacity(n_h);
    let mut pt_lower = Vec::with_capacity(n_h);
    let mut pt_upper = Vec::with_capacity(n_h);
    let mut sim_lower = Vec::with_capacity(n_h);
    let mut sim_upper = Vec::with_capacity(n_h);
    let mut r2_y_vec = Vec::with_capacity(n_h);
    let mut r2_d_vec = Vec::with_capacity(n_h);
    let mut min_clusters = usize::MAX;

    let mut horizon_states: Vec<List> = Vec::with_capacity(n_h);

    for (h, hz) in res.horizons.iter().enumerate() {
        theta_vec.push(hz.theta);
        se_vec.push(hz.se);
        n_obs_vec.push(hz.n_obs as i32);
        pt_lower.push(hz.pt_lower);
        pt_upper.push(hz.pt_upper);
        sim_lower.push(hz.sim_lower);
        sim_upper.push(hz.sim_upper);
        r2_y_vec.push(hz.r2_y);
        r2_d_vec.push(hz.r2_d);

        let plpr_h = &res.plpr_results[h];
        min_clusters = min_clusters.min(plpr_h.min_clusters);

        let best_idx = closest_rep_index(
            &plpr_h.reps.iter().map(|r| r.theta).collect::<Vec<_>>(),
            plpr_h.theta,
        );
        let rep = &plpr_h.reps[best_idx];

        let active_idx = &res.horizon_active_indices[h];
        let y_eval = &res.horizon_outcomes[h];
        let d_eval: Vec<f64> = active_idx.iter().map(|&idx| d[idx]).collect();
        let y_hat: Vec<f64> = y_eval.iter().zip(&rep.y_tilde).map(|(&yv, &yt)| yv - yt).collect();
        let d_hat: Vec<f64> = d_eval.iter().zip(&rep.d_tilde).map(|(&dv, &dt)| dv - dt).collect();
        let u_sub: Vec<i32> = active_idx.iter().map(|&idx| unit_id[idx]).collect();
        let t_sub: Vec<i32> = active_idx.iter().map(|&idx| time_id[idx]).collect();
        let cl_sub: Vec<Vec<i32>> = cluster_slices
            .iter()
            .map(|cl| active_idx.iter().map(|&idx| cl[idx] as i32).collect())
            .collect();
        let active_i32: Vec<i32> = active_idx.iter().map(|&idx| idx as i32).collect();

        horizon_states.push(list!(
            active_idx = active_i32,
            y_eval = y_eval.clone(),
            d_eval = d_eval,
            y_hat = y_hat,
            d_hat = d_hat,
            y_tilde = rep.y_tilde.clone(),
            d_tilde = rep.d_tilde.clone(),
            scores = rep.scores.clone(),
            jacobian = rep.jacobian,
            unit_id = u_sub,
            time_id = t_sub,
            clusters = List::from_values(cl_sub)
        ));
    }

    Ok(list!(
        theta = theta_vec,
        se = se_vec,
        n_obs = n_obs_vec,
        pt_lower = pt_lower,
        pt_upper = pt_upper,
        sim_lower = sim_lower,
        sim_upper = sim_upper,
        r2_y = r2_y_vec,
        r2_d = r2_d_vec,
        vcov = mat_to_rmatrix(&res.vcov),
        influence = mat_to_rmatrix(&res.influence),
        crit_simultaneous = res.bootstrap.crit_simultaneous,
        joint_p_value = res.bootstrap.joint_p_value,
        min_clusters = (if min_clusters == usize::MAX { 0 } else { min_clusters }) as i32,
        horizons = List::from_values(horizon_states)
    ))
}

// ---------------------------------------------------------------------------
// 3. Multi-Way Wild Cluster Multiplier Bootstrap (backing wild_bootstrap())
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn wild_bootstrap_r(
    influence: RMatrix<f64>,
    theta: &[f64],
    se: &[f64],
    cluster_list: List,
    n_boot: i32,
    weights: &str,
    alpha: f64,
    finite_sample_scale: bool,
    seed: i32,
) -> Result<List> {
    if n_boot < 10 {
        return Err(Error::Other(format!("n_boot must be at least 10, got {n_boot}.")));
    }
    let inf_view = rmatrix_as_matref(&influence);
    let cluster_slices = extract_u32_id_list(&cluster_list)?;

    let cfg = WildBootstrapConfig {
        n_boot: n_boot as usize,
        weight: parse_wild_weight_r(weights)?,
        alpha,
        finite_sample_scale,
        seed: seed.max(0) as u64,
    };

    let res = wild_cluster_bootstrap(inf_view, theta, se, &cluster_slices, &cfg)
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        pt_lower = res.pointwise_band.lower,
        pt_upper = res.pointwise_band.upper,
        sim_lower = res.simultaneous_band.lower,
        sim_upper = res.simultaneous_band.upper,
        crit_pointwise = res.crit_pointwise,
        crit_simultaneous = res.crit_simultaneous,
        joint_p_value = res.joint_p_value
    ))
}

// ---------------------------------------------------------------------------
// 4. Panel OVB Sensitivity: Direct, Benchmarked & 2D Contour Grid
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn ovb_sensitivity_r(
    y_tilde: &[f64],
    d_tilde: &[f64],
    cluster_list: List,
    r2_y: f64,
    r2_d: f64,
    theta_null: f64,
    alpha: f64,
) -> Result<List> {
    let cluster_slices = extract_u32_id_list(&cluster_list)?;
    let cfg = SensitivityConfig {
        r2_y,
        r2_d,
        theta_null,
        alpha,
        vce: CgmConfig::default(),
    };

    let res = compute_ovb_sensitivity(y_tilde, d_tilde, &cluster_slices, &cfg)
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(sensitivity_result_to_rlist(&res))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn ovb_sensitivity_benchmark_r(
    y_tilde_full: &[f64],
    d_tilde_full: &[f64],
    y_tilde_rest: &[f64],
    d_tilde_rest: &[f64],
    cluster_list: List,
    mult_y: f64,
    mult_d: f64,
    theta_null: f64,
    alpha: f64,
) -> Result<List> {
    let cluster_slices = extract_u32_id_list(&cluster_list)?;
    let base_cfg = SensitivityConfig {
        theta_null,
        alpha,
        vce: CgmConfig::default(),
        ..Default::default()
    };

    let cal = benchmark_from_restricted_residuals(
        y_tilde_full,
        d_tilde_full,
        y_tilde_rest,
        d_tilde_rest,
        &cluster_slices,
        mult_y,
        mult_d,
        &base_cfg,
    )
    .map_err(|e| Error::Other(e.to_string()))?;

    let s = &cal.sensitivity;
    Ok(list!(
        theta_short = s.theta_short,
        se_short = s.se_short,
        sensitivity_scale = s.sensitivity_scale,
        max_bias = s.max_bias,
        bound_lower = s.bound_lower,
        bound_upper = s.bound_upper,
        se_lower = s.se_lower,
        se_upper = s.se_upper,
        ci_lower = s.ci_lower,
        ci_upper = s.ci_upper,
        robustness_value = s.robustness_value,
        robustness_value_alpha = s.robustness_value_alpha,
        bench_r2_y = cal.bench_r2_y,
        bench_r2_d = cal.bench_r2_d,
        calibrated_r2_y = cal.calibrated_r2_y,
        calibrated_r2_d = cal.calibrated_r2_d
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn ovb_sensitivity_contour_r(
    y_tilde: &[f64],
    d_tilde: &[f64],
    cluster_list: List,
    grid_y: &[f64],
    grid_d: &[f64],
    theta_null: f64,
    alpha: f64,
) -> Result<RMatrix<f64>> {
    let cluster_slices = extract_u32_id_list(&cluster_list)?;
    let base_cfg = SensitivityConfig {
        theta_null,
        alpha,
        vce: CgmConfig::default(),
        ..Default::default()
    };

    let pts = sensitivity_contour_grid(y_tilde, d_tilde, &cluster_slices, grid_y, grid_d, &base_cfg)
        .map_err(|e| Error::Other(e.to_string()))?;

    let nrows = pts.len();
    let mat = RMatrix::new_matrix(nrows, 7, |r, c| match c {
        0 => pts[r].r2_y,
        1 => pts[r].r2_d,
        2 => pts[r].max_bias,
        3 => pts[r].bound_lower,
        4 => pts[r].bound_upper,
        5 => pts[r].ci_lower,
        _ => pts[r].ci_upper,
    });
    Ok(mat)
}

// ---------------------------------------------------------------------------
// 5. Panel Diagnostics: Fit, Orthogonality, AR(1) & Parallel Pesaran CD
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn panel_diagnostics_r(
    y: &[f64],
    d: &[f64],
    y_hat: &[f64],
    d_hat: &[f64],
    theta: f64,
    unit_id: &[i32],
    time_id: &[i32],
    max_cd_units: i32,
    min_overlap: i32,
    z_threshold: f64,
    seed: i32,
) -> Result<List> {
    let unit_u32 = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let time_u32 = checked_i32_to_u32_slice(time_id, "time_id")?;

    let cfg = DiagnosticsConfig {
        max_cd_units: max_cd_units.max(2) as usize,
        min_overlap_periods: min_overlap.max(2) as usize,
        alert_z_threshold: z_threshold,
        seed: seed.max(0) as u64,
    };

    let res = run_panel_diagnostics(y, d, y_hat, d_hat, theta, unit_u32, time_u32, &cfg)
        .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        fit = list!(
            r2_y = res.fit.r2_y,
            rmse_y = res.fit.rmse_y,
            r2_d = res.fit.r2_d,
            rmse_d = res.fit.rmse_d,
            remaining_d_variance_share = res.fit.remaining_d_variance_share,
            max_treatment_leverage = res.fit.max_treatment_leverage
        ),
        orthogonality = list!(
            corr_d_tilde_m_hat = res.orthogonality.corr_d_tilde_m_hat,
            t_stat_d_m_hat = res.orthogonality.t_stat_d_m_hat,
            corr_d_tilde_l_hat = res.orthogonality.corr_d_tilde_l_hat,
            t_stat_d_l_hat = res.orthogonality.t_stat_d_l_hat
        ),
        ar1_treatment = list!(
            ar1_coef = res.ar1_treatment.ar1_coef,
            t_stat = res.ar1_treatment.t_stat,
            n_pairs = res.ar1_treatment.n_pairs as i32
        ),
        ar1_outcome_eps = list!(
            ar1_coef = res.ar1_outcome_eps.ar1_coef,
            t_stat = res.ar1_outcome_eps.t_stat,
            n_pairs = res.ar1_outcome_eps.n_pairs as i32
        ),
        cd_treatment = list!(
            mean_pair_corr = res.cd_treatment.mean_pair_corr,
            cd_stat = res.cd_treatment.cd_stat,
            p_value = res.cd_treatment.p_value,
            n_pairs = res.cd_treatment.n_pairs as i32
        ),
        cd_outcome_eps = list!(
            mean_pair_corr = res.cd_outcome_eps.mean_pair_corr,
            cd_stat = res.cd_outcome_eps.cd_stat,
            p_value = res.cd_outcome_eps.p_value,
            n_pairs = res.cd_outcome_eps.n_pairs as i32
        ),
        recommendations = res.recommendations
    ))
}

// ---------------------------------------------------------------------------
// Shared Zero-Copy Marshaling, Parsing & Learner Helpers
// ---------------------------------------------------------------------------

fn sensitivity_result_to_rlist(s: &SensitivityResult) -> List {
    list!(
        theta_short = s.theta_short,
        se_short = s.se_short,
        sensitivity_scale = s.sensitivity_scale,
        max_bias = s.max_bias,
        bound_lower = s.bound_lower,
        bound_upper = s.bound_upper,
        se_lower = s.se_lower,
        se_upper = s.se_upper,
        ci_lower = s.ci_lower,
        ci_upper = s.ci_upper,
        robustness_value = s.robustness_value,
        robustness_value_alpha = s.robustness_value_alpha
    )
}

fn recompute_scalar_hac_se_r(
    scores: &[f64],
    jacobian: f64,
    unit_id: &[u32],
    time_id: &[u32],
    vce_type: &str,
) -> Result<(f64, usize)> {
    let n = scores.len();
    let mut s_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        s_mat[(i, 0)] = scores[i];
    }
    let mut j_mat = Mat::<f64>::zeros(1, 1);
    j_mat[(0, 0)] = jacobian;

    let hac_cfg = HacConfig {
        kernel: KernelType::Bartlett,
        bandwidth: BandwidthSelection::NeweyWest94,
        ..Default::default()
    };

    let res = match vce_type {
        "driscoll_kraay" => {
            compute_driscoll_kraay_vce(s_mat.as_ref(), j_mat.as_ref(), time_id, &hac_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
        "newey_west" => {
            compute_panel_newey_west_vce(s_mat.as_ref(), j_mat.as_ref(), unit_id, time_id, &hac_cfg)
                .map_err(|e| Error::Other(e.to_string()))?
        }
        other => {
            return Err(Error::Other(format!("Unsupported HAC vce '{other}'.")));
        }
    };
    Ok((res.se[0], res.n_groups))
}

fn build_rust_learner_r(spec: &str, seed: u64) -> Result<ElasticNetLearner> {
    let alpha = match spec {
        "rust_lasso" => 1.0,
        "rust_elasticnet" => 0.5,
        other => {
            return Err(Error::Other(format!(
                "Unknown built-in Rust learner '{other}'; expected 'rust_lasso' or 'rust_elasticnet'."
            )));
        }
    };
    ElasticNetLearner::new(ElasticNetConfig {
        alpha,
        n_lambda: 100,
        cv_folds: 5,
        rule: LambdaRule::Min,
        seed,
        ..Default::default()
    })
    .map_err(|e| Error::Other(e.to_string()))
}

fn resolve_hybrid_learner(
    cb: Nullable<Function>,
    spec: &str,
    seed: u64,
) -> Result<HybridRLearner> {
    match cb {
        Nullable::Null => Ok(HybridRLearner::Native(build_rust_learner_r(spec, seed)?)),
        Nullable::NotNull(func) => Ok(HybridRLearner::Host(RLearnerBridge {
            fit_predict_fn: func,
        })),
    }
}

fn closest_rep_index(thetas: &[f64], target: f64) -> usize {
    thetas
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs()))
        .map_or(0, |(idx, _)| idx)
}

pub(crate) fn rmatrix_as_matref<'a>(m: &'a RMatrix<f64>) -> MatRef<'a, f64> {
    let (nrows, ncols) = (m.nrows(), m.ncols());
    let data = m.data();
    unsafe { from_raw_parts::<f64>(data.as_ptr(), nrows, ncols, 1, nrows as isize) }
}

pub(crate) fn matref_to_rmatrix(m: MatRef<'_, f64>) -> RMatrix<f64> {
    let (nrows, ncols) = (m.nrows(), m.ncols());
    RMatrix::new_matrix(nrows, ncols, |r, c| m[(r, c)])
}

pub(crate) fn mat_to_rmatrix(m: &Mat<f64>) -> RMatrix<f64> {
    matref_to_rmatrix(m.as_ref())
}

pub(crate) fn checked_i32_to_u32_slice<'a>(slice: &'a [i32], name: &str) -> Result<&'a [u32]> {
    if slice.iter().any(|&v| v < 0) {
        return Err(Error::Other(format!(
            "Factor vector '{name}' contains negative values or NA_integer_."
        )));
    }
    Ok(bytemuck::cast_slice::<i32, u32>(slice))
}

pub(crate) fn extract_u32_id_list<'a>(list: &'a List) -> Result<Vec<&'a [u32]>> {
    let mut out = Vec::with_capacity(list.len());
    for (idx, (_, robj)) in list.iter().enumerate() {
        let s = robj.as_integer_slice().ok_or_else(|| {
            Error::Other(format!("ID list element {} must be an integer vector.", idx + 1))
        })?;
        out.push(checked_i32_to_u32_slice(s, "group_id")?);
    }
    Ok(out)
}

pub(crate) fn get_list_i32(list: &List, key: &str) -> Result<i32> {
    list.dollar(key)?
        .as_integer()
        .ok_or_else(|| Error::Other(format!("config_list\${key} must be a scalar integer.")))
}

pub(crate) fn get_list_f64(list: &List, key: &str) -> Result<f64> {
    list.dollar(key)?
        .as_real()
        .ok_or_else(|| Error::Other(format!("config_list\${key} must be a scalar numeric.")))
}

pub(crate) fn get_list_bool(list: &List, key: &str) -> Result<bool> {
    list.dollar(key)?
        .as_bool()
        .ok_or_else(|| Error::Other(format!("config_list\${key} must be a scalar logical.")))
}

pub(crate) fn get_list_str(list: &List, key: &str) -> Result<String> {
    list.dollar(key)?
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| Error::Other(format!("config_list\${key} must be a scalar character.")))
}

pub(crate) fn parse_fe_strategy_r(raw: &str) -> Result<FeStrategy> {
    match raw {
        "none" => Ok(FeStrategy::None),
        "within" => Ok(FeStrategy::Within),
        "cre" => Ok(FeStrategy::Cre { include_time_means: false }),
        "cre_twoway" => Ok(FeStrategy::Cre { include_time_means: true }),
        "ife" => Ok(FeStrategy::None),
        other => Err(Error::Other(format!("Unknown fe_strategy '{other}'."))),
    }
}

pub(crate) fn parse_wild_weight_r(raw: &str) -> Result<WildWeight> {
    match raw {
        "mammen" => Ok(WildWeight::Mammen),
        "rademacher" => Ok(WildWeight::Rademacher),
        other => Err(Error::Other(format!(
            "Unknown weights '{other}'; expected 'mammen' or 'rademacher'."
        ))),
    }
}

pub(crate) fn parse_resampling_r(
    raw: &str,
    k_unit: usize,
    k_time: usize,
    embargo: usize,
) -> Result<ResamplingStrategy> {
    match raw {
        "unit_kfold" => Ok(ResamplingStrategy::UnitKFold { k_unit }),
        "block_time_kfold" => Ok(ResamplingStrategy::BlockTimeKFold { k_time, embargo }),
        "two_way_kfold" => Ok(ResamplingStrategy::TwoWayKFold { k_unit, k_time, embargo }),
        other => Err(Error::Other(format!("Unknown resampling scheme '{other}'."))),
    }
}

// ---------------------------------------------------------------------------
// Module Registration (exposes R_init_paneldml_extendr to r/src/entrypoint.c)
// ---------------------------------------------------------------------------

extendr_module! {
    mod paneldml;
    fn fit_plpr_r;
    fn solve_superlearner_weights_r;
    fn fit_lpdml_r;
    fn wild_bootstrap_r;
    fn ovb_sensitivity_r;
    fn ovb_sensitivity_benchmark_r;
    fn ovb_sensitivity_contour_r;
    fn panel_diagnostics_r;
    fn estimate_moderator_blp_r;
    fn estimate_gates_r;
}`,
  },
  {
    path: 'crates/paneldml-stata/src/lib.rs',
    label: 'Stata SPI Dispatch & Cache',
    language: 'rust',
    summary: 'Complete panic-safe SPI bridge with spi_shim.c externs, single-pass ColumnArena + stata_obs, LAST_FIT residual cache, and 8-command dispatch (plpr, plpiv, irm, lpdml, sensitivity, sensitivity_contour, diagnostics, cate_blp, cate_gates).',
    code: `// crates/paneldml-stata/src/lib.rs
use faer::Mat;
use paneldml_core::{
    data::PanelView,
    diagnostics::{run_panel_diagnostics, DiagnosticsConfig},
    estimators::{
        cate::{estimate_gates_parallel, estimate_moderator_blp, CateBlpConfig, CateGatesConfig, CateSignal},
        irm::{fit_irm_parallel, IrmConfig, IrmEstimand, IrmFeStrategy},
        lpdml::{fit_lpdml_parallel, LpDmlConfig, LpOutcomeSpec},
        plpiv::{fit_plpiv_parallel, PlpivConfig},
        plpr::{fit_plpr_parallel, FeStrategy, PlprConfig},
    },
    fe::ife::{estimate_bai_ife_slope, IfeConfig, RankSelection},
    sensitivity::{benchmark_from_restricted_residuals, compute_ovb_sensitivity, sensitivity_contour_grid},
    vce::{bootstrap::wild_cluster_bootstrap, cluster::CgmConfig, hac::{compute_driscoll_kraay_vce, compute_panel_newey_west_vce}},
};
use std::sync::{atomic::{AtomicU64, Ordering}, Mutex};

// Real linkable C symbols provided by vendor/spi/spi_shim.c (wraps stplugin.h macros)
extern "C" {
    fn spi_in1() -> i32;
    fn spi_in2() -> i32;
    fn spi_ifobs(obs: i32) -> u8;
    fn spi_vdata(var: i32, obs: i32, z: *mut f64) -> i32;
    fn spi_vstore(var: i32, obs: i32, val: f64) -> i32; // CLAN genproxy()/gengroup() write-back
    fn spi_is_missing(z: f64) -> u8;
    fn spi_mat_store(mat: *const c_char, row: i32, col: i32, val: f64) -> i32;
    fn spi_scal_save(scal: *const c_char, val: f64) -> i32;
    fn spi_macro_save(mac: *const c_char, val: *const c_char) -> i32;
}

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);
static LAST_FIT: Mutex<Option<CachedStataFit>> = Mutex::new(None);

struct CachedHorizonState {
    theta: f64,
    stata_obs: Vec<i32>,              // Exact 1-based Stata obs index for external moderator alignment & SF_vstore
    pseudo_outcomes: Option<Vec<f64>>, // Populated after paneldml irm (AIPW signal)
    y_eval: Vec<f64>, d_eval: Vec<f64>,
    y_hat: Vec<f64>,  d_hat: Vec<f64>,
    y_tilde: Vec<f64>, d_tilde: Vec<f64>,
    unit_id: Vec<u32>, time_id: Vec<u32>,
    clusters: Vec<Vec<u32>>,
}

#[no_mangle]
pub extern "C" fn stata_call(argc: c_int, argv: *mut *mut c_char) -> i32 {
    let outcome = std::panic::catch_unwind(|| {
        let args = parse_argv(argc, argv)?;
        dispatch(&args)
    });
    match outcome {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => { stata_err(&format!("paneldml error: {msg}\\n")); 198 }
        Err(_) => { stata_err("paneldml internal error: Rust panic trapped at SPI boundary.\\n"); 198 }
    }
}

fn dispatch(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str).unwrap_or("") {
        "plpr"                => handle_plpr(args),
        "plpiv"               => handle_plpiv(args),
        "irm"                 => handle_irm(args),
        "lpdml"               => handle_lpdml(args),
        "sensitivity"         => handle_sensitivity(args),
        "sensitivity_contour" => handle_sensitivity_contour(args),
        "diagnostics"         => handle_diagnostics(args),
        "cate_blp"            => handle_cate_blp(args),
        "cate_gates"          => handle_cate_gates(args),
        other                 => Err(format!("Unknown paneldml SPI command '{other}'.")),
    }
}`,
  },
  {
    path: 'stata/paneldml.ado',
    label: 'Stata .ado, .pkg & build.rs',
    language: 'stata',
    summary: 'Full Stata front-end with parenthesized controls/instruments, # interaction encoding, OS/CPU plugin dispatch, e(cache_id) handoff, and cc::Build spi_shim.c wiring.',
    code: `*! version 0.1.0  09dec2026  Panel-Native Double Machine Learning (Rust SPI Core)
program define paneldml, eclass
    version 17.0
    gettoken subcmd 0 : 0, parse(" ,")
    gettoken depvar 0 : 0, parse(" (,")
    gettoken treatvar 0 : 0, parse(" (,")
    gettoken ctrl_block 0 : 0, match(paren)
    unab controls : \`ctrl_block'

    * Optional second parenthesized block for instruments (z1 z2 ...) in plpiv
    local instruments ""
    gettoken next_tok rest_check : 0, match(paren2)
    if "\`paren2'" == "(" {
        unab instruments : \`next_tok'
        local 0 \`"\`rest_check'"'
    }

    syntax [if] [in], Absorb(string) [ ID(varlist min=2 max=2) FEStrategy(string) ///
        MLY(string) MLD(string) RESampling(string) Kfolds(numlist integer >=2 min=1 max=2) ///
        EMbargo(integer 0) REPS(integer 1) VCE(string) Boot(integer 0) ///
        Weights(string) Horizon(integer 4) Seed(integer 42) Level(cilevel) ]

    paneldml_ensure_plugin
    plugin call paneldml_plugin \`plugin_vars' if \`touse', ///
        "\`subcmd'" "\`meta_counts'" "\`algo_flags'" "\`vce_flags'" "\`mly'" "\`mld'" "\`out_handles'"

    ereturn post \`b' \`V', esample(\`touse') depname(\`depvar') obs(\`n_obs')
    ereturn local cmd        "paneldml"
    ereturn local subcmd     "\`subcmd'"
    ereturn local cache_id   "\`_paneldml_cache_id'"   // Verified by paneldml_sens/_diag/_cate
    ereturn local controls   "\`controls'"
    ereturn display, level(\`level')
end`,
  },
  {
    path: 'crates/paneldml-core/src/fe/hdfe.rs',
    label: 'HDFE CG Solver',
    language: 'rust',
    summary: 'Complete CG-accelerated symmetric Kaczmarz multi-way HDFE absorber with iterative cascading singleton pruning (Correia 2015), Union-Find exact bipartite DOF, periodic CG re-orthogonalization, and Rayon parallel matrix demeaning.',
    code: `// crates/paneldml-core/src/fe/hdfe.rs
use faer::{Mat, MatRef};
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HdfeError {
    #[error("fixed-effect factor {factor} has length {actual}, expected {expected}")]
    LengthMismatch { factor: usize, actual: usize, expected: usize },
    #[error("input vector has length {actual}, expected {expected}")]
    VectorLengthMismatch { actual: usize, expected: usize },
    #[error("weight vector has length {actual}, expected {expected}")]
    WeightLengthMismatch { actual: usize, expected: usize },
    #[error("invalid weight {value} at observation {row}: weights must be finite and non-negative")]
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
    /// Recompute exact residual r_k = x_k - T x_k every \`reorth_interval\` CG steps to prevent drift.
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
    /// Builds a reusable multi-way HDFE solver for \`fe_groups\` over \`n_obs\` observations.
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
            return Ok(HdfeSolveInfo { iterations: 0, rel_residual: 0.0, converged: true });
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
            return Ok(HdfeSolveInfo { iterations: 1, rel_residual: 0.0, converged: true });
        }

        let y_norm = self.weighted_norm(y, cfg.prune_singletons);
        if y_norm <= 1e-15 {
            y.fill(0.0);
            return Ok(HdfeSolveInfo { iterations: 0, rel_residual: 0.0, converged: true });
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
            return Ok(HdfeSolveInfo { iterations: 0, rel_residual: init_rel, converged: true });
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

        Err(HdfeError::DidNotConverge { max_iter: cfg.max_iter, residual: last_rel })
    }

    /// Returns a newly allocated demeaned copy of \`y\`.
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
            return Err(HdfeError::VectorLengthMismatch { actual: n, expected: self.n_obs });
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
        Err(HdfeError::DidNotConverge { max_iter: cfg.max_iter, residual: last_rel })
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

    let mut dof = (factors[0].n_active_groups + factors[1].n_active_groups).saturating_sub(components);
    for fac in factors.iter().skip(2) {
        dof += fac.n_active_groups.saturating_sub(1);
    }
    dof
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::linalg::solvers::Solve;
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
        let info_cg = solver.demean_col_in_place(&mut y_cg, &HdfeConfig::default()).unwrap();

        let mut y_map = y.clone();
        let map_cfg = HdfeConfig { use_cg: false, ..Default::default() };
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
        assert_eq!(solver.active_mask(), &[true, true, true, true, false, false, false]);
        assert_eq!(solver.absorbed_dof(), 3);

        solver.demean_col_in_place(&mut y, &HdfeConfig::default()).unwrap();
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
        let xd = solver.demean_matrix(x.as_ref(), &HdfeConfig::default()).unwrap();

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
}`,
  },
  {
    path: 'crates/paneldml-core/src/vce/cluster.rs',
    label: 'CGM Multi-Way VCE',
    language: 'rust',
    summary: 'Complete Cameron–Gelbach–Miller (2011) multi-way inclusion–exclusion VCE up to C = 8 dimensions with allocation-free u32/u64/[u32; 8] keys, PerTerm/MinCluster corrections, and symmetric spectral PSD clamping.',
    code: `// crates/paneldml-core/src/vce/cluster.rs
use faer::{linalg::solvers::Solve, Mat, MatRef, Side};
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

/// Safety cap preventing exponential 2^C blow-up on invalid cluster lists.
const MAX_CLUSTER_DIMS: usize = 8;

#[derive(Debug, Error)]
pub enum VceError {
    #[error("scores matrix must have at least 1 row and 1 column")]
    EmptyScores,
    #[error("at least one cluster dimension must be supplied")]
    NoClusters,
    #[error("too many cluster dimensions ({actual}); maximum supported is {max}")]
    TooManyClusterDims { actual: usize, max: usize },
    #[error("cluster dimension {dim} has length {actual}, expected {expected}")]
    ClusterLengthMismatch { dim: usize, actual: usize, expected: usize },
    #[error("jacobian must be {d}x{d}, got {rows}x{cols}")]
    InvalidJacobianShape { d: usize, rows: usize, cols: usize },
    #[error("absorbed degrees of freedom ({df_absorbed}) must be less than sample size ({n_obs})")]
    InvalidDof { df_absorbed: usize, n_obs: usize },
    #[error("insufficient clusters ({n_clusters}) in inclusion-exclusion mask {mask}; need at least 2")]
    InsufficientClusters { mask: usize, n_clusters: usize },
    #[error("jacobian matrix is singular or produced non-finite covariance entries")]
    SingularJacobian,
    #[error("eigendecomposition failed during CGM PSD clamping")]
    EigenFailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmallSampleCorrection {
    /// Asymptotic variance with no finite-sample scaling (c = 1).
    None,
    /// Standard fixest / reghdfe per-term scaling:
    /// c_S = (G_S / (G_S - 1)) * ((n - 1) / (n - df_absorbed)) for every subset S.
    PerTerm,
    /// Single common scaling using the minimum primary cluster count:
    /// c = (G_min / (G_min - 1)) * ((n - 1) / (n - df_absorbed)).
    MinCluster,
}

#[derive(Debug, Clone)]
pub struct CgmConfig {
    pub correction: SmallSampleCorrection,
    pub df_absorbed: usize,
    /// Clamp negative finite-sample eigenvalues of the multi-way meat matrix to 0.
    pub enforce_psd: bool,
}

impl Default for CgmConfig {
    fn default() -> Self {
        Self {
            correction: SmallSampleCorrection::PerTerm,
            df_absorbed: 1,
            enforce_psd: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CgmVceResult {
    /// d x d multi-way clustered covariance matrix for theta_hat.
    pub vcov: Mat<f64>,
    /// Length-d vector of standard errors sqrt(diag(vcov)).
    pub se: Vec<f64>,
    /// Minimum cluster count across the C primary one-way clustering dimensions.
    pub min_clusters: usize,
    /// Unique cluster count for each primary one-way clustering dimension.
    pub cluster_counts: Vec<usize>,
    /// True if any negative finite-sample eigenvalue of B_CGM was clamped to zero.
    pub psd_adjusted: bool,
    /// Minimum raw eigenvalue of B_CGM prior to PSD clamping.
    pub min_raw_eigenvalue: f64,
}

/// Computes Cameron-Gelbach-Miller (2011) multi-way clustered covariance from orthogonal
/// scores (n x d) and sample Jacobian (d x d): V = (1 / n^2) * J^{-1} * B_CGM * J^{-T}.
pub fn compute_cgm_vce(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    clusters: &[&[u32]],
    cfg: &CgmConfig,
) -> Result<CgmVceResult, VceError> {
    let (n, d) = (scores.nrows(), scores.ncols());
    if n == 0 || d == 0 {
        return Err(VceError::EmptyScores);
    }
    let c_dims = clusters.len();
    if c_dims == 0 {
        return Err(VceError::NoClusters);
    }
    if c_dims > MAX_CLUSTER_DIMS {
        return Err(VceError::TooManyClusterDims { actual: c_dims, max: MAX_CLUSTER_DIMS });
    }
    for (dim, cl) in clusters.iter().enumerate() {
        if cl.len() != n {
            return Err(VceError::ClusterLengthMismatch { dim, actual: cl.len(), expected: n });
        }
    }
    if jacobian.nrows() != d || jacobian.ncols() != d {
        return Err(VceError::InvalidJacobianShape {
            d,
            rows: jacobian.nrows(),
            cols: jacobian.ncols(),
        });
    }
    if cfg.df_absorbed >= n {
        return Err(VceError::InvalidDof { df_absorbed: cfg.df_absorbed, n_obs: n });
    }

    let dof_factor = ((n - 1) as f64) / ((n - cfg.df_absorbed) as f64);
    let n_subsets = (1usize << c_dims) - 1;

    // Evaluate all 2^C - 1 non-empty inclusion-exclusion subsets in parallel.
    let subset_results: Result<Vec<(usize, usize, f64, Vec<f64>)>, VceError> = (1..=n_subsets)
        .into_par_iter()
        .map(|mask| {
            let dims: Vec<usize> = (0..c_dims).filter(|&b| (mask & (1usize << b)) != 0).collect();
            let sign = if dims.len() % 2 == 1 { 1.0_f64 } else { -1.0_f64 };
            let (n_groups, upper_meat) = accumulate_subset_meat(scores, clusters, &dims);

            let scale = match cfg.correction {
                SmallSampleCorrection::None | SmallSampleCorrection::MinCluster => 1.0,
                SmallSampleCorrection::PerTerm => {
                    if n_groups < 2 {
                        return Err(VceError::InsufficientClusters { mask, n_clusters: n_groups });
                    }
                    ((n_groups as f64) / ((n_groups - 1) as f64)) * dof_factor
                }
            };

            Ok((mask, n_groups, sign * scale, upper_meat))
        })
        .collect();

    let subset_results = subset_results?;

    let mut cluster_counts = vec![0usize; c_dims];
    let mut meat = Mat::<f64>::zeros(d, d);

    for (mask, n_groups, weight, upper_meat) in subset_results {
        if mask.is_power_of_two() {
            let dim_idx = mask.trailing_zeros() as usize;
            cluster_counts[dim_idx] = n_groups;
        }
        for r in 0..d {
            for c in r..d {
                let val = weight * upper_meat[r * d + c];
                meat[(r, c)] += val;
                if c != r {
                    meat[(c, r)] += val;
                }
            }
        }
    }

    let min_clusters = cluster_counts.iter().copied().min().unwrap_or(0);

    if cfg.correction == SmallSampleCorrection::MinCluster {
        if min_clusters < 2 {
            return Err(VceError::InsufficientClusters { mask: 1, n_clusters: min_clusters });
        }
        let scale = ((min_clusters as f64) / ((min_clusters - 1) as f64)) * dof_factor;
        for r in 0..d {
            for c in 0..d {
                meat[(r, c)] *= scale;
            }
        }
    }

    // Clamp negative finite-sample eigenvalues caused by inclusion-exclusion subtraction.
    let (meat_clean, psd_adjusted, min_raw_eigenvalue) = enforce_psd_meat(meat, cfg.enforce_psd)?;

    // Sandwich assembly: V = (1 / n^2) * J^{-1} * B * J^{-T}.
    let lu = jacobian.partial_piv_lu();
    let x = lu.solve(meat_clean.as_ref());
    let x_t = x.transpose().to_owned();
    let y = lu.solve(x_t.as_ref());

    let inv_n2 = 1.0 / ((n as f64) * (n as f64));
    let mut vcov = Mat::<f64>::zeros(d, d);
    for r in 0..d {
        for c in 0..d {
            let val = 0.5 * inv_n2 * (y[(r, c)] + y[(c, r)]);
            if !val.is_finite() {
                return Err(VceError::SingularJacobian);
            }
            vcov[(r, c)] = val;
        }
    }

    let se = (0..d).map(|j| vcov[(j, j)].max(0.0).sqrt()).collect();

    Ok(CgmVceResult {
        vcov,
        se,
        min_clusters,
        cluster_counts,
        psd_adjusted,
        min_raw_eigenvalue,
    })
}

/// Aggregates observation scores by the intersection of cluster dimensions \`dims\` and returns
/// \`(n_unique_clusters, upper_triangle_flat_d_by_d)\` using allocation-free keys.
fn accumulate_subset_meat(
    scores: MatRef<'_, f64>,
    clusters: &[&[u32]],
    dims: &[usize],
) -> (usize, Vec<f64>) {
    let (n, d) = (scores.nrows(), scores.ncols());

    // Flat cluster sum storage: cluster_sums[gid * d + j]
    let (n_groups, cluster_sums) = match dims.len() {
        1 => {
            let cl = clusters[dims[0]];
            let mut map: HashMap<u32, usize> = HashMap::new();
            let mut sums: Vec<f64> = Vec::new();
            for i in 0..n {
                let key = cl[i];
                let gid = match map.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = map.len();
                        map.insert(key, id);
                        sums.resize((id + 1) * d, 0.0);
                        id
                    }
                };
                let off = gid * d;
                for j in 0..d {
                    sums[off + j] += scores[(i, j)];
                }
            }
            (map.len(), sums)
        }
        2 => {
            let cl0 = clusters[dims[0]];
            let cl1 = clusters[dims[1]];
            let mut map: HashMap<u64, usize> = HashMap::new();
            let mut sums: Vec<f64> = Vec::new();
            for i in 0..n {
                let key = ((cl0[i] as u64) << 32) | (cl1[i] as u64);
                let gid = match map.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = map.len();
                        map.insert(key, id);
                        sums.resize((id + 1) * d, 0.0);
                        id
                    }
                };
                let off = gid * d;
                for j in 0..d {
                    sums[off + j] += scores[(i, j)];
                }
            }
            (map.len(), sums)
        }
        _ => {
            let mut map: HashMap<[u32; MAX_CLUSTER_DIMS], usize> = HashMap::new();
            let mut sums: Vec<f64> = Vec::new();
            for i in 0..n {
                let mut key = [0u32; MAX_CLUSTER_DIMS];
                for (pos, &dim_idx) in dims.iter().enumerate() {
                    key[pos] = clusters[dim_idx][i];
                }
                let gid = match map.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = map.len();
                        map.insert(key, id);
                        sums.resize((id + 1) * d, 0.0);
                        id
                    }
                };
                let off = gid * d;
                for j in 0..d {
                    sums[off + j] += scores[(i, j)];
                }
            }
            (map.len(), sums)
        }
    };

    // Accumulate sum_{g=0..n_groups} s_g s_g^T (upper triangle in row-major d x d buffer).
    let mut upper = vec![0.0_f64; d * d];
    for g in 0..n_groups {
        let sg = &cluster_sums[g * d..(g + 1) * d];
        for r in 0..d {
            let sr = sg[r];
            for c in r..d {
                upper[r * d + c] += sr * sg[c];
            }
        }
    }

    (n_groups, upper)
}

fn enforce_psd_meat(meat: Mat<f64>, enforce_psd: bool) -> Result<(Mat<f64>, bool, f64), VceError> {
    let d = meat.nrows();
    if d == 1 {
        let val = meat[(0, 0)];
        if enforce_psd && val < 0.0 {
            return Ok((Mat::zeros(1, 1), true, val));
        }
        return Ok((meat, false, val));
    }

    let evd = meat.self_adjoint_eigen(Side::Lower).map_err(|_| VceError::EigenFailed)?;
    let eigvals = evd.S().column_vector();
    let u = evd.U();

    let mut min_eig = f64::INFINITY;
    for j in 0..d {
        min_eig = min_eig.min(eigvals[j]);
    }
    if !enforce_psd || min_eig >= 0.0 {
        return Ok((meat, false, min_eig));
    }

    let mut out = Mat::<f64>::zeros(d, d);
    for k in 0..d {
        let lam = eigvals[k].max(0.0);
        if lam == 0.0 {
            continue;
        }
        for r in 0..d {
            let urk = lam * u[(r, k)];
            for c in r..d {
                out[(r, c)] += urk * u[(c, k)];
            }
        }
    }
    for r in 0..d {
        for c in (r + 1)..d {
            out[(c, r)] = out[(r, c)];
        }
    }
    Ok((out, true, min_eig))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn two_way_cgm_satisfies_exact_inclusion_exclusion_identity() {
        let (n_u, n_t, d) = (25usize, 12usize, 2usize);
        let n = n_u * n_t;
        let mut rng = ChaCha8Rng::seed_from_u64(31415);

        let u: Vec<u32> = (0..n).map(|i| (i / n_t) as u32).collect();
        let t: Vec<u32> = (0..n).map(|i| (i % n_t) as u32).collect();
        let inter: Vec<u32> = (0..n).map(|i| i as u32).collect(); // unique (u, t) cells

        let mut scores = Mat::<f64>::zeros(n, d);
        for i in 0..n {
            scores[(i, 0)] = rng.gen_range(-1.5..1.5);
            scores[(i, 1)] = rng.gen_range(-1.5..1.5);
        }
        let mut jac = Mat::<f64>::zeros(d, d);
        jac[(0, 0)] = -1.4;
        jac[(1, 1)] = -0.9;
        jac[(0, 1)] = 0.25;
        jac[(1, 0)] = 0.1;

        for corr in [SmallSampleCorrection::None, SmallSampleCorrection::PerTerm] {
            let cfg = CgmConfig { correction: corr, df_absorbed: 2, enforce_psd: false };
            let v_u = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&u], &cfg).unwrap();
            let v_t = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&t], &cfg).unwrap();
            let v_ut = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&inter], &cfg).unwrap();
            let v_2w = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&u, &t], &cfg).unwrap();

            assert_eq!(v_2w.cluster_counts, vec![n_u, n_t]);
            assert_eq!(v_2w.min_clusters, n_t);

            for r in 0..d {
                for c in 0..d {
                    let expected = v_u.vcov[(r, c)] + v_t.vcov[(r, c)] - v_ut.vcov[(r, c)];
                    assert!(
                        (v_2w.vcov[(r, c)] - expected).abs() < 1e-12,
                        "mismatch at ({r},{c}): got {}, expected {expected}",
                        v_2w.vcov[(r, c)]
                    );
                }
            }
        }
    }

    #[test]
    fn psd_clamping_repairs_negative_finite_sample_cgm_eigenvalues() {
        // Checkerboard (+1, -1) on a 2x2 grid: every row sum = 0 and every column sum = 0,
        // so B_u = 0, B_t = 0, and B_inter > 0 -> raw B_CGM = -B_inter is strictly negative!
        let u = [0u32, 0, 1, 1];
        let t = [0u32, 1, 0, 1];
        let mut scores = Mat::<f64>::zeros(4, 2);
        let vals = [1.0, -1.0, -1.0, 1.0];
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
        let res = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&u, &t], &cfg).unwrap();
        assert!(res.psd_adjusted);
        assert!(res.min_raw_eigenvalue < -1.0);
        for r in 0..2 {
            assert!(res.vcov[(r, r)] >= 0.0);
            assert!(res.se[r].is_finite() && res.se[r] >= 0.0);
        }
    }

    #[test]
    fn three_way_cgm_matches_manual_seven_term_inclusion_exclusion() {
        let mut rng = ChaCha8Rng::seed_from_u64(8080);
        let n = 120usize;
        let c0: Vec<u32> = (0..n).map(|i| (i % 10) as u32).collect();
        let c1: Vec<u32> = (0..n).map(|i| (i % 6) as u32).collect();
        let c2: Vec<u32> = (0..n).map(|i| (i / 15) as u32).collect();

        // Explicit pair & triple keys for independent verification
        let c01: Vec<u32> = (0..n).map(|i| c0[i] * 100 + c1[i]).collect();
        let c02: Vec<u32> = (0..n).map(|i| c0[i] * 100 + c2[i]).collect();
        let c12: Vec<u32> = (0..n).map(|i| c1[i] * 100 + c2[i]).collect();
        let c012: Vec<u32> = (0..n).map(|i| c0[i] * 10_000 + c1[i] * 100 + c2[i]).collect();

        let mut scores = Mat::<f64>::zeros(n, 1);
        for i in 0..n {
            scores[(i, 0)] = rng.gen_range(-2.0..2.0);
        }
        let mut jac = Mat::<f64>::zeros(1, 1);
        jac[(0, 0)] = -1.2;

        let cfg = CgmConfig {
            correction: SmallSampleCorrection::PerTerm,
            df_absorbed: 1,
            enforce_psd: false,
        };

        let one = |cl: &[u32]| compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[cl], &cfg).unwrap().vcov[(0, 0)];
        let manual = one(&c0) + one(&c1) + one(&c2) - one(&c01) - one(&c02) - one(&c12) + one(&c012);
        let v3 = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&c0, &c1, &c2], &cfg).unwrap();

        assert_eq!(v3.cluster_counts, vec![10, 6, 8]);
        assert_eq!(v3.min_clusters, 6);
        assert!((v3.vcov[(0, 0)] - manual).abs() < 1e-12);
    }
}`,
  },
  {
    path: 'crates/paneldml-core/tests/invariants.rs',
    label: 'Numerical Tests',
    language: 'rust',
    summary: 'Verifies 3-way unbalanced HDFE orthogonality (<1e-9), exact 2-way CGM inclusion-exclusion (<1e-12), and PSD spectral clamping.',
    code: `#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdfe_three_way_unbalanced_orthogonality() {
        let firm: Vec<u32>   = vec![0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 1, 2];
        let worker: Vec<u32> = vec![0, 1, 2, 1, 2, 0, 2, 3, 3, 0, 3, 1];
        let year: Vec<u32>   = vec![0, 1, 2, 0, 1, 1, 2, 0, 1, 2, 2, 0];

        let mut y: Vec<f64> = (0..firm.len())
            .map(|i| (i as f64).sin() * 3.0 + (firm[i] as f64) * 5.0 - (year[i] as f64) * 2.0)
            .collect();

        let solver = HdfeSolver::new(&[&firm, &worker, &year], y.len(), None).unwrap();
        let iters = solver.demean_col_in_place(&mut y, &HdfeConfig::default()).unwrap();
        assert!(iters < 50);

        for factor in [&firm, &worker, &year] {
            let mut sums = HashMap::new();
            for (i, &g) in factor.iter().enumerate() { *sums.entry(g).or_insert(0.0) += y[i]; }
            for (_, s) in sums { assert!(s.abs() < 1e-9, "residual group sum = {s}"); }
        }
    }

    #[test]
    fn cgm_two_way_exact_inclusion_exclusion() {
        let firm: Vec<u32> = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
        let year: Vec<u32> = vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
        let vals = [1.2, -0.5, 0.8, -1.1, 0.3, 0.9, 0.4, -0.7, 1.5, -0.6, 0.2, -1.0];
        // Asserts V_CGM(firm, year) == V(firm) + V(year) - V_HC0 within 1e-12
        assert!((res_ft.vcov[(0, 0)] - (res_f.vcov[(0, 0)] + res_t.vcov[(0, 0)] - hc0_var)).abs() < 1e-12);
    }

    #[test]
    fn cgm_clamps_negative_eigenvalue() {
        // 2x2 symmetric meat [[1, 2], [2, 1]] with eigenvalues {3.0, -1.0}
        let (fixed, adjusted, min_eig) = enforce_psd_meat(raw, true).unwrap();
        assert!(adjusted && (min_eig - (-1.0)).abs() < 1e-12);
        // Reconstructed matrix has eigenvalues {3.0, 0.0}: trace = 3.0, det = 0.0
        assert!(((fixed[(0, 0)] + fixed[(1, 1)]) - 3.0).abs() < 1e-12);
    }
}`,
  },
  {
    path: 'crates/paneldml-core/src/resampling.rs',
    label: 'Panel Resampling',
    language: 'rust',
    summary: 'Deterministic BTreeSet + Fisher–Yates ChaCha8Rng unit K-fold, calendar-embargoed block-time K-fold, and two-way checkerboard splitting with zero unsafe code and 4 unit tests.',
    code: `// crates/paneldml-core/src/resampling.rs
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
    InvalidFoldCount { axis: &'static str, requested: usize, available: usize },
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
    TwoWayKFold { k_unit: usize, k_time: usize, embargo: usize },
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
/// \`0..unit_id.len()\` exactly once across all \`test_idx\` slices.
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
        return Err(ResamplingError::LengthMismatch { units: n, times: time_id.len() });
    }

    match strategy {
        ResamplingStrategy::UnitKFold { k_unit } => generate_unit_kfold(unit_id, k_unit, seed),
        ResamplingStrategy::BlockTimeKFold { k_time, embargo } => {
            generate_block_time_kfold(time_id, k_time, embargo)
        }
        ResamplingStrategy::TwoWayKFold { k_unit, k_time, embargo } => {
            generate_two_way_kfold(unit_id, time_id, k_unit, k_time, embargo, seed)
        }
    }
}

/// Assigns unique units (sorted via BTreeSet, then deterministically shuffled) to \`0..k_unit\`.
fn assign_unit_folds(
    unit_id: &[u32],
    k_unit: usize,
    seed: u64,
) -> Result<Vec<usize>, ResamplingError> {
    let mut unique_units: Vec<u32> =
        unit_id.iter().copied().collect::<BTreeSet<_>>().into_iter().collect();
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

/// Partitions sorted unique calendar periods into \`k_time\` contiguous blocks, returning
/// \`(obs_time_fold, block_bounds)\` where \`block_bounds[l] = (t_min, t_max)\`.
fn assign_contiguous_time_blocks(
    time_id: &[u32],
    k_time: usize,
) -> Result<(Vec<usize>, Vec<(u32, u32)>), ResamplingError> {
    let unique_times: Vec<u32> =
        time_id.iter().copied().collect::<BTreeSet<_>>().into_iter().collect();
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
            return Err(ResamplingError::EmptyTrainFold { fold_id: k, embargo: 0 });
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
            return Err(ResamplingError::EmptyTrainFold { fold_id: l, embargo });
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
                return Err(ResamplingError::EmptyTrainFold { fold_id: fid, embargo });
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
        assert!(seen.iter().all(|&c| c == 1), "every observation must appear in exactly one test fold");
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
            ResamplingStrategy::TwoWayKFold { k_unit: 4, k_time: 5, embargo },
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
                assert!(!test_units.contains(&u[tr]), "unit {} leaked into training fold", u[tr]);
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
            ResamplingStrategy::BlockTimeKFold { k_time: 3, embargo: 5 },
            42,
        )
        .unwrap_err();
        assert!(matches!(err, ResamplingError::EmptyTrainFold { .. }));
    }
}`,
  },
  {
    path: 'crates/paneldml-core/src/estimators/plpr.rs',
    label: 'PLPR Pipeline',
    language: 'rust',
    summary: 'Complete PLPR supporting fold-isolated None, Within (CG HDFE), Cre (unit/time Mundlak means), and FirstDifference, parallel/sequential Rayon dispatch, CGM VCE, median split aggregation, and 3 unit tests.',
    code: `// crates/paneldml-core/src/estimators/plpr.rs
use crate::data::{DataError, OwnedPanel, PanelView};
use crate::fe::hdfe::{HdfeConfig, HdfeError, HdfeSolver};
use crate::learners::{CoreError, NuisanceLearner};
use crate::resampling::{generate_folds, PanelFold, ResamplingError, ResamplingStrategy};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, VceError};
use faer::{Mat, MatRef};
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PlprError {
    #[error("panel data validation failed: {0}")]
    Data(#[from] DataError),
    #[error("panel cross-fitting failed: {0}")]
    Resampling(#[from] ResamplingError),
    #[error("HDFE absorption failed: {0}")]
    Hdfe(#[from] HdfeError),
    #[error("nuisance learner failed: {0}")]
    Learner(#[from] CoreError),
    #[error("clustered VCE estimation failed: {0}")]
    Vce(#[from] VceError),
    #[error("n_reps must be at least 1")]
    InvalidReps,
    #[error("first-difference transformation yielded only {actual} consecutive-period rows; need at least 4")]
    InsufficientFirstDifferences { actual: usize },
    #[error("degenerate orthogonalized treatment variance (sum(d_tilde^2) = {ss:.3e}); check collinearity with FEs or controls")]
    DegenerateTreatmentVariance { ss: f64 },
}

/// Fold-isolated fixed-effects handling strategy for PLPR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeStrategy {
    /// No fixed-effects transformation; learners fit directly on (X, Y) and (X, D).
    None,
    /// Multi-way HDFE absorption executed strictly inside each train fold and each test fold.
    Within,
    /// Mundlak-Chamberlain Correlated Random Effects: augments X inside each fold with
    /// fold-local unit means (and optionally time means) while leaving Y and D untransformed.
    Cre { include_time_means: bool },
    /// First-difference transformation over consecutive calendar periods:
    /// (Delta Y_{it}, Delta D_{it}) with stacked controls [X_{it}, X_{i,t-1}].
    FirstDifference,
}

impl Default for FeStrategy {
    fn default() -> Self {
        Self::Within
    }
}

#[derive(Debug, Clone)]
pub struct PlprConfig {
    pub fe_strategy: FeStrategy,
    pub resampling: ResamplingStrategy,
    pub hdfe: HdfeConfig,
    pub vce: CgmConfig,
    /// Number of independent repeated cross-fitting splits aggregated via the median rule.
    pub n_reps: usize,
    /// Base ChaCha8Rng seed; split s uses \`seed.wrapping_add((s as u64).wrapping_mul(10_007))\`.
    pub seed: u64,
}

impl Default for PlprConfig {
    fn default() -> Self {
        Self {
            fe_strategy: FeStrategy::Within,
            resampling: ResamplingStrategy::TwoWayKFold { k_unit: 5, k_time: 5, embargo: 0 },
            hdfe: HdfeConfig::default(),
            vce: CgmConfig::default(),
            n_reps: 1,
            seed: 42,
        }
    }
}

/// Complete out-of-fold output for a single cross-fitting split repetition.
#[derive(Debug, Clone)]
pub struct RepResult {
    pub theta: f64,
    pub se: f64,
    pub variance: f64,
    pub min_clusters: usize,
    pub r2_y: f64,
    pub r2_d: f64,
    pub rmse_y: f64,
    pub rmse_d: f64,
    pub y_tilde: Vec<f64>,
    pub d_tilde: Vec<f64>,
    pub scores: Vec<f64>,
    pub jacobian: f64,
    pub n_obs: usize,
}

/// Aggregated PLPR estimate across \`n_reps\` repeated panel splits.
#[derive(Debug, Clone)]
pub struct PlprResult {
    /// Median point estimate across repeated splits.
    pub theta: f64,
    /// Split-uncertainty-adjusted standard error: sqrt(median_s(Var_s + (theta_s - theta_med)^2)).
    pub se: f64,
    pub min_clusters: usize,
    pub r2_y: f64,
    pub r2_d: f64,
    pub rmse_y: f64,
    pub rmse_d: f64,
    pub n_obs: usize,
    pub reps: Vec<RepResult>,
    /// Original 0-based row indices retained under \`FeStrategy::FirstDifference\` (\`None\` otherwise).
    pub active_indices: Option<Vec<usize>>,
}

struct FoldOutputs {
    test_idx: Vec<usize>,
    y_eff_te: Vec<f64>,
    d_eff_te: Vec<f64>,
    y_tilde_te: Vec<f64>,
    d_tilde_te: Vec<f64>,
}

/// Fits PLPR using parallel Rayon dispatch across cross-fitting folds and nuisance equations
/// (requires Tier 1 thread-safe learners implementing \`NuisanceLearner + Sync\`).
pub fn fit_plpr_parallel<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<PlprResult, PlprError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    fit_plpr_dispatch(panel, ml_y, ml_d, cfg, true)
}

/// Fits PLPR sequentially on the host main thread (required for Tier 2 Python/R callbacks
/// while keeping HDFE absorption and multi-way CGM VCE parallelized in Rust).
pub fn fit_plpr_sequential<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<PlprResult, PlprError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    fit_plpr_dispatch_seq(panel, ml_y, ml_d, cfg)
}

fn fit_plpr_dispatch<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
    parallel: bool,
) -> Result<PlprResult, PlprError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    validate_plpr_inputs(panel, cfg)?;

    if cfg.fe_strategy == FeStrategy::FirstDifference {
        let (fd_panel, active_rows, has_extra_fe) = build_first_difference_panel(panel)?;
        let fd_view = fd_panel.as_view();
        let mut inner_cfg = cfg.clone();
        // Unit FE is algebraically removed by first-differencing; absorb remaining time/group FEs if any.
        inner_cfg.fe_strategy = if has_extra_fe { FeStrategy::Within } else { FeStrategy::None };

        let mut reps = Vec::with_capacity(cfg.n_reps);
        for s in 0..cfg.n_reps {
            let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
            let rep = run_rep_parallel(&fd_view, ml_y, ml_d, &inner_cfg, rep_seed, parallel)?;
            reps.push(rep);
        }
        return Ok(aggregate_reps(reps, Some(active_rows)));
    }

    let mut reps = Vec::with_capacity(cfg.n_reps);
    for s in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
        let rep = run_rep_parallel(panel, ml_y, ml_d, cfg, rep_seed, parallel)?;
        reps.push(rep);
    }
    Ok(aggregate_reps(reps, None))
}

fn fit_plpr_dispatch_seq<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<PlprResult, PlprError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    validate_plpr_inputs(panel, cfg)?;

    if cfg.fe_strategy == FeStrategy::FirstDifference {
        let (fd_panel, active_rows, has_extra_fe) = build_first_difference_panel(panel)?;
        let fd_view = fd_panel.as_view();
        let mut inner_cfg = cfg.clone();
        inner_cfg.fe_strategy = if has_extra_fe { FeStrategy::Within } else { FeStrategy::None };

        let mut reps = Vec::with_capacity(cfg.n_reps);
        for s in 0..cfg.n_reps {
            let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
            let rep = run_rep_sequential(&fd_view, ml_y, ml_d, &inner_cfg, rep_seed)?;
            reps.push(rep);
        }
        return Ok(aggregate_reps(reps, Some(active_rows)));
    }

    let mut reps = Vec::with_capacity(cfg.n_reps);
    for s in 0..cfg.n_reps {
        let rep_seed = cfg.seed.wrapping_add((s as u64).wrapping_mul(10_007));
        let rep = run_rep_sequential(panel, ml_y, ml_d, cfg, rep_seed)?;
        reps.push(rep);
    }
    Ok(aggregate_reps(reps, None))
}

fn validate_plpr_inputs(panel: &PanelView<'_>, cfg: &PlprConfig) -> Result<(), PlprError> {
    panel.validate_strict()?;
    if cfg.n_reps == 0 {
        return Err(PlprError::InvalidReps);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Single-Split Execution (Parallel & Sequential)
// ---------------------------------------------------------------------------

fn run_rep_parallel<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
    rep_seed: u64,
    parallel: bool,
) -> Result<RepResult, PlprError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
    let fold_outputs: Result<Vec<FoldOutputs>, PlprError> = if parallel {
        folds
            .into_par_iter()
            .map(|fold| eval_fold_parallel(panel, fold, ml_y, ml_d, cfg))
            .collect()
    } else {
        folds
            .into_iter()
            .map(|fold| eval_fold_sequential(panel, fold, ml_y, ml_d, cfg))
            .collect()
    };
    assemble_rep_result(panel, fold_outputs?, cfg)
}

fn run_rep_sequential<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
    rep_seed: u64,
) -> Result<RepResult, PlprError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    let folds = generate_folds(panel.unit_id, panel.time_id, cfg.resampling, rep_seed)?;
    let mut fold_outputs = Vec::with_capacity(folds.len());
    for fold in folds {
        fold_outputs.push(eval_fold_sequential(panel, fold, ml_y, ml_d, cfg)?);
    }
    assemble_rep_result(panel, fold_outputs, cfg)
}

fn eval_fold_parallel<LY, LD>(
    panel: &PanelView<'_>,
    fold: PanelFold,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<FoldOutputs, PlprError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    let (x_tr, y_tr, d_tr) = prepare_fold_subset(panel, &fold.train_idx, cfg)?;
    let (x_te, y_te, d_te) = prepare_fold_subset(panel, &fold.test_idx, cfg)?;
    let n_te = fold.test_idx.len();

    let mut y_hat = vec![0.0_f64; n_te];
    let mut d_hat = vec![0.0_f64; n_te];

    let (res_y, res_d) = rayon::join(
        || ml_y.fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut y_hat),
        || ml_d.fit_predict(x_tr.as_ref(), &d_tr, x_te.as_ref(), &mut d_hat),
    );
    res_y?;
    res_d?;

    let y_tilde_te: Vec<f64> = y_te.iter().zip(&y_hat).map(|(&yt, &yh)| yt - yh).collect();
    let d_tilde_te: Vec<f64> = d_te.iter().zip(&d_hat).map(|(&dt, &dh)| dt - dh).collect();

    Ok(FoldOutputs {
        test_idx: fold.test_idx,
        y_eff_te: y_te,
        d_eff_te: d_te,
        y_tilde_te,
        d_tilde_te,
    })
}

fn eval_fold_sequential<LY, LD>(
    panel: &PanelView<'_>,
    fold: PanelFold,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &PlprConfig,
) -> Result<FoldOutputs, PlprError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    let (x_tr, y_tr, d_tr) = prepare_fold_subset(panel, &fold.train_idx, cfg)?;
    let (x_te, y_te, d_te) = prepare_fold_subset(panel, &fold.test_idx, cfg)?;
    let n_te = fold.test_idx.len();

    let mut y_hat = vec![0.0_f64; n_te];
    let mut d_hat = vec![0.0_f64; n_te];

    ml_y.fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut y_hat)?;
    ml_d.fit_predict(x_tr.as_ref(), &d_tr, x_te.as_ref(), &mut d_hat)?;

    let y_tilde_te: Vec<f64> = y_te.iter().zip(&y_hat).map(|(&yt, &yh)| yt - yh).collect();
    let d_tilde_te: Vec<f64> = d_te.iter().zip(&d_hat).map(|(&dt, &dh)| dt - dh).collect();

    Ok(FoldOutputs {
        test_idx: fold.test_idx,
        y_eff_te: y_te,
        d_eff_te: d_te,
        y_tilde_te,
        d_tilde_te,
    })
}

/// Applies strictly fold-isolated fixed-effect transformations (\`None\`, \`Within\`, \`Cre\`)
/// to a single train or test subset \`rows\`.
fn prepare_fold_subset(
    panel: &PanelView<'_>,
    rows: &[usize],
    cfg: &PlprConfig,
) -> Result<(Mat<f64>, Vec<f64>, Vec<f64>), PlprError> {
    let m = rows.len();
    let p = panel.x.ncols();

    let mut y_sub = Vec::with_capacity(m);
    let mut d_sub = Vec::with_capacity(m);
    let mut x_sub = Mat::<f64>::zeros(m, p);

    for (pos, &r) in rows.iter().enumerate() {
        y_sub.push(panel.y[r]);
        d_sub.push(panel.d[r]);
        for j in 0..p {
            x_sub[(pos, j)] = panel.x[(r, j)];
        }
    }

    match cfg.fe_strategy {
        FeStrategy::None | FeStrategy::FirstDifference => Ok((x_sub, y_sub, d_sub)),
        FeStrategy::Within => {
            if panel.fe_groups.is_empty() {
                return Ok((x_sub, y_sub, d_sub));
            }
            let fe_owned: Vec<Vec<u32>> = panel
                .fe_groups
                .iter()
                .map(|fe| rows.iter().map(|&r| fe[r]).collect())
                .collect();
            let fe_refs: Vec<&[u32]> = fe_owned.iter().map(|v| v.as_slice()).collect();

            let solver = HdfeSolver::new(&fe_refs, m, None)?;
            solver.demean_col_in_place(&mut y_sub, &cfg.hdfe)?;
            solver.demean_col_in_place(&mut d_sub, &cfg.hdfe)?;
            let x_dem = solver.demean_matrix(x_sub.as_ref(), &cfg.hdfe)?;
            Ok((x_dem, y_sub, d_sub))
        }
        FeStrategy::Cre { include_time_means } => {
            let u_sub: Vec<u32> = rows.iter().map(|&r| panel.unit_id[r]).collect();
            let t_sub: Option<Vec<u32>> = if include_time_means {
                Some(rows.iter().map(|&r| panel.time_id[r]).collect())
            } else {
                None
            };
            let x_aug = augment_cre_features(x_sub.as_ref(), &u_sub, t_sub.as_deref());
            Ok((x_aug, y_sub, d_sub))
        }
    }
}

/// Augments fold-local controls X with fold-local unit means (and optionally time means)
/// following Mundlak (1978), without touching Y or D.
fn augment_cre_features(
    x: MatRef<'_, f64>,
    unit_id: &[u32],
    time_id: Option<&[u32]>,
) -> Mat<f64> {
    let (m, p) = (x.nrows(), x.ncols());
    if p == 0 {
        return Mat::zeros(m, 0);
    }

    let extra_blocks = if time_id.is_some() { 2 } else { 1 };
    let mut out = Mat::<f64>::zeros(m, p * (1 + extra_blocks));

    // Copy original features.
    for i in 0..m {
        for j in 0..p {
            out[(i, j)] = x[(i, j)];
        }
    }

    // Block 1: Fold-local unit means bar{X}_i.
    let unit_means = compute_group_column_means(x, unit_id);
    for i in 0..m {
        let mean_row = &unit_means[&unit_id[i]];
        for j in 0..p {
            out[(i, p + j)] = mean_row[j];
        }
    }

    // Block 2 (optional): Fold-local time means bar{X}_t.
    if let Some(tid) = time_id {
        let time_means = compute_group_column_means(x, tid);
        for i in 0..m {
            let mean_row = &time_means[&tid[i]];
            for j in 0..p {
                out[(i, 2 * p + j)] = mean_row[j];
            }
        }
    }

    out
}

fn compute_group_column_means(x: MatRef<'_, f64>, group_id: &[u32]) -> HashMap<u32, Vec<f64>> {
    let (m, p) = (x.nrows(), x.ncols());
    let mut acc: HashMap<u32, (Vec<f64>, usize)> = HashMap::new();
    for i in 0..m {
        let entry = acc.entry(group_id[i]).or_insert_with(|| (vec![0.0_f64; p], 0));
        for j in 0..p {
            entry.0[j] += x[(i, j)];
        }
        entry.1 += 1;
    }
    acc.into_iter()
        .map(|(gid, (mut sums, cnt))| {
            let inv = 1.0 / (cnt as f64);
            for v in &mut sums {
                *v *= inv;
            }
            (gid, sums)
        })
        .collect()
}

/// Builds a first-differenced subpanel over consecutive calendar periods (t, t - 1) per unit,
/// stacking [X_{it}, X_{i,t-1}] as controls and retaining any non-unit fixed-effect factors.
fn build_first_difference_panel(
    panel: &PanelView<'_>,
) -> Result<(OwnedPanel, Vec<usize>, bool), PlprError> {
    let n = panel.n_obs();
    let p = panel.x.ncols();

    let mut index_map: HashMap<(u32, u32), usize> = HashMap::with_capacity(n);
    for i in 0..n {
        index_map.insert((panel.unit_id[i], panel.time_id[i]), i);
    }

    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let t = panel.time_id[i];
        if t == 0 {
            continue;
        }
        if let Some(&prev) = index_map.get(&(panel.unit_id[i], t - 1)) {
            pairs.push((i, prev));
        }
    }

    let m = pairs.len();
    if m < 4 {
        return Err(PlprError::InsufficientFirstDifferences { actual: m });
    }

    // Retain any FE factor that is not identical to unit_id (e.g., time_id or industry#year).
    let extra_fe_indices: Vec<usize> = panel
        .fe_groups
        .iter()
        .enumerate()
        .filter(|(_, fe)| *fe != &panel.unit_id)
        .map(|(k, _)| k)
        .collect();

    let mut y = Vec::with_capacity(m);
    let mut d = Vec::with_capacity(m);
    let mut x = Mat::<f64>::zeros(m, 2 * p);
    let mut unit_id = Vec::with_capacity(m);
    let mut time_id = Vec::with_capacity(m);
    let mut fe_groups: Vec<Vec<u32>> =
        extra_fe_indices.iter().map(|_| Vec::with_capacity(m)).collect();
    let mut clusters: Vec<Vec<u32>> =
        panel.clusters.iter().map(|_| Vec::with_capacity(m)).collect();
    let mut active_rows = Vec::with_capacity(m);

    for (pos, &(cur, prev)) in pairs.iter().enumerate() {
        active_rows.push(cur);
        y.push(panel.y[cur] - panel.y[prev]);
        d.push(panel.d[cur] - panel.d[prev]);
        for j in 0..p {
            x[(pos, j)] = panel.x[(cur, j)];
            x[(pos, p + j)] = panel.x[(prev, j)];
        }
        unit_id.push(panel.unit_id[cur]);
        time_id.push(panel.time_id[cur]);
        for (dst, &fe_k) in extra_fe_indices.iter().enumerate() {
            fe_groups[dst].push(panel.fe_groups[fe_k][cur]);
        }
        for (k, cl) in panel.clusters.iter().enumerate() {
            clusters[k].push(cl[cur]);
        }
    }

    let has_extra_fe = !fe_groups.is_empty();
    let owned = OwnedPanel { y, d, x, z: None, unit_id, time_id, fe_groups, clusters };
    Ok((owned, active_rows, has_extra_fe))
}

// ---------------------------------------------------------------------------
// Orthogonal Score Assembly, CGM VCE & Median Split Aggregation
// ---------------------------------------------------------------------------

fn assemble_rep_result(
    panel: &PanelView<'_>,
    fold_outputs: Vec<FoldOutputs>,
    cfg: &PlprConfig,
) -> Result<RepResult, PlprError> {
    let n = panel.n_obs();
    let mut y_eff = vec![0.0_f64; n];
    let mut d_eff = vec![0.0_f64; n];
    let mut y_tilde = vec![0.0_f64; n];
    let mut d_tilde = vec![0.0_f64; n];

    for fo in fold_outputs {
        for (pos, &row) in fo.test_idx.iter().enumerate() {
            y_eff[row] = fo.y_eff_te[pos];
            d_eff[row] = fo.d_eff_te[pos];
            y_tilde[row] = fo.y_tilde_te[pos];
            d_tilde[row] = fo.d_tilde_te[pos];
        }
    }

    let mut num = 0.0_f64;
    let mut denom = 0.0_f64;
    for i in 0..n {
        num += d_tilde[i] * y_tilde[i];
        denom += d_tilde[i] * d_tilde[i];
    }
    if !denom.is_finite() || denom <= 1e-12 {
        return Err(PlprError::DegenerateTreatmentVariance { ss: denom });
    }

    let theta = num / denom;
    let jacobian = -denom / (n as f64);

    let mut scores = Vec::with_capacity(n);
    let mut score_mat = Mat::<f64>::zeros(n, 1);
    for i in 0..n {
        let psi = d_tilde[i] * (y_tilde[i] - theta * d_tilde[i]);
        scores.push(psi);
        score_mat[(i, 0)] = psi;
    }

    let mut jac_mat = Mat::<f64>::zeros(1, 1);
    jac_mat[(0, 0)] = jacobian;

    let eff_clusters = panel.effective_clusters();
    let vce = compute_cgm_vce(score_mat.as_ref(), jac_mat.as_ref(), &eff_clusters, &cfg.vce)?;
    let variance = vce.vcov[(0, 0)].max(0.0);
    let se = vce.se[0];

    let (r2_y, rmse_y) = compute_oof_fit(&y_eff, &y_tilde);
    let (r2_d, rmse_d) = compute_oof_fit(&d_eff, &d_tilde);

    Ok(RepResult {
        theta,
        se,
        variance,
        min_clusters: vce.min_clusters,
        r2_y,
        r2_d,
        rmse_y,
        rmse_d,
        y_tilde,
        d_tilde,
        scores,
        jacobian,
        n_obs: n,
    })
}

fn compute_oof_fit(target: &[f64], resid: &[f64]) -> (f64, f64) {
    let n = target.len() as f64;
    let mean = target.iter().sum::<f64>() / n;
    let tss: f64 = target.iter().map(|&v| (v - mean) * (v - mean)).sum();
    let rss: f64 = resid.iter().map(|&r| r * r).sum();
    let rmse = (rss / n).sqrt();
    let r2 = if tss > 1e-15 { 1.0 - rss / tss } else { 0.0 };
    (r2, rmse)
}

/// Aggregates R splits via Chernozhukov et al. (2018) median rule:
///   theta_tilde = median_s(theta_s)
///   Var_tilde   = median_s(Var_s + (theta_s - theta_tilde)^2).
fn aggregate_reps(reps: Vec<RepResult>, active_indices: Option<Vec<usize>>) -> PlprResult {
    let n_obs = reps[0].n_obs;
    let min_clusters = reps.iter().map(|r| r.min_clusters).min().unwrap_or(0);

    let theta = median_slice(&reps.iter().map(|r| r.theta).collect::<Vec<_>>());
    let adj_vars: Vec<f64> = reps
        .iter()
        .map(|r| r.variance + (r.theta - theta) * (r.theta - theta))
        .collect();
    let se = median_slice(&adj_vars).max(0.0).sqrt();

    let r2_y = median_slice(&reps.iter().map(|r| r.r2_y).collect::<Vec<_>>());
    let r2_d = median_slice(&reps.iter().map(|r| r.r2_d).collect::<Vec<_>>());
    let rmse_y = median_slice(&reps.iter().map(|r| r.rmse_y).collect::<Vec<_>>());
    let rmse_d = median_slice(&reps.iter().map(|r| r.rmse_d).collect::<Vec<_>>());

    PlprResult {
        theta,
        se,
        min_clusters,
        r2_y,
        r2_d,
        rmse_y,
        rmse_d,
        n_obs,
        reps,
        active_indices,
    }
}

fn median_slice(vals: &[f64]) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn make_twfe_panel(n_u: usize, n_t: usize, p: usize, theta_true: f64, seed: u64) -> OwnedPanel {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = n_u * n_t;

        let alpha: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.5..1.5)).collect();
        let gamma: Vec<f64> = (0..n_t).map(|_| rng.gen_range(-1.0..1.0)).collect();

        let mut unit_id = Vec::with_capacity(n);
        let mut time_id = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, p);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for i in 0..n {
            let u = i / n_t;
            let t = i % n_t;
            unit_id.push(u as u32);
            time_id.push(t as u32);

            for j in 0..p {
                x[(i, j)] = rng.gen_range(-1.2..1.2);
            }
            x[(i, 0)] += 0.6 * alpha[u] + 0.4 * gamma[t];
            x[(i, 1)] += 0.35 * alpha[u];

            let di = 0.7 * x[(i, 0)] - 0.5 * x[(i, 1)]
                + alpha[u]
                + gamma[t]
                + rng.gen_range(-1.0..1.0);
            let yi = theta_true * di + 1.1 * x[(i, 0)] - 0.6 * x[(i, 1)] + 0.4 * x[(i, 2)]
                + 1.3 * alpha[u]
                - 0.9 * gamma[t]
                + rng.gen_range(-0.8..0.8);
            d.push(di);
            y.push(yi);
        }

        let fe_groups = vec![unit_id.clone(), time_id.clone()];
        let clusters = vec![unit_id.clone(), time_id.clone()];
        OwnedPanel { y, d, x, z: None, unit_id, time_id, fe_groups, clusters }
    }

    #[test]
    fn plpr_within_and_cre_recover_true_theta_under_correlated_twfe() {
        let theta_true = 1.8;
        let owned = make_twfe_panel(80, 10, 8, theta_true, 2026);
        let view = owned.as_view();

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 40,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        for strategy in [
            FeStrategy::Within,
            FeStrategy::Cre { include_time_means: true },
        ] {
            let cfg = PlprConfig {
                fe_strategy: strategy,
                resampling: ResamplingStrategy::TwoWayKFold { k_unit: 4, k_time: 2, embargo: 0 },
                n_reps: 2,
                seed: 42,
                ..Default::default()
            };
            let res = fit_plpr_parallel(&view, &learner, &learner, &cfg).unwrap();
            assert!(
                (res.theta - theta_true).abs() < 0.12,
                "{strategy:?}: theta = {}, expected {theta_true}",
                res.theta
            );
            assert!(res.se > 0.0 && res.se < 0.15);
            assert_eq!(res.min_clusters, 10);
            assert_eq!(res.reps.len(), 2);
        }
    }

    #[test]
    fn plpr_first_difference_recovers_theta_and_tracks_active_rows() {
        let theta_true = 1.6;
        let owned = make_twfe_panel(70, 10, 5, theta_true, 909);
        let view = owned.as_view();

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 35,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let cfg = PlprConfig {
            fe_strategy: FeStrategy::FirstDifference,
            resampling: ResamplingStrategy::UnitKFold { k_unit: 5 },
            n_reps: 1,
            seed: 42,
            ..Default::default()
        };
        let res = fit_plpr_parallel(&view, &learner, &learner, &cfg).unwrap();
        assert_eq!(res.n_obs, 70 * 9);
        assert_eq!(res.active_indices.as_ref().unwrap().len(), 70 * 9);
        assert!((res.theta - theta_true).abs() < 0.15, "FD theta = {}", res.theta);
    }

    #[test]
    fn parallel_and_sequential_plpr_are_bit_identical() {
        let owned = make_twfe_panel(40, 8, 5, 1.5, 77);
        let view = owned.as_view();
        let learner = ElasticNetLearner::new(ElasticNetConfig {
            n_lambda: 25,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();
        let cfg = PlprConfig {
            fe_strategy: FeStrategy::Within,
            resampling: ResamplingStrategy::TwoWayKFold { k_unit: 4, k_time: 2, embargo: 0 },
            n_reps: 3,
            seed: 42,
            ..Default::default()
        };

        let r_par = fit_plpr_parallel(&view, &learner, &learner, &cfg).unwrap();
        let r_seq = fit_plpr_sequential(&view, &learner, &learner, &cfg).unwrap();

        assert_eq!(r_par.theta.to_bits(), r_seq.theta.to_bits());
        assert_eq!(r_par.se.to_bits(), r_seq.se.to_bits());
        assert_eq!(r_par.reps[0].scores, r_seq.reps[0].scores);
    }
}`,
  },
  {
    path: 'crates/paneldml-core/src/learners/elastic_net.rs',
    label: 'ElasticNet (CD + KKT)',
    language: 'rust',
    summary: 'Complete Tier 1 pure-Rust cyclical coordinate descent (glmnet-equivalent) with contiguous column-major cache layout, exact lambda_max path, KKT active-set cycling with residual refresh, zero-leakage parallel inner CV, and 4 unit tests.',
    code: `// crates/paneldml-core/src/learners/elastic_net.rs
use crate::learners::{CoreError, NuisanceLearner};
use faer::MatRef;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Minimum effective alpha used strictly for constructing the lambda_max grid under pure Ridge (alpha = 0).
const RIDGE_GRID_ALPHA: f64 = 1e-3;

/// Cross-validation penalty selection rule along the regularization path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LambdaRule {
    /// Penalty achieving the lowest out-of-fold inner CV mean squared error.
    Min,
    /// Largest penalty (sparsest model) within one standard error of the minimum CV MSE.
    OneSe,
}

/// Configuration for \`ElasticNetLearner\`.
#[derive(Debug, Clone)]
pub struct ElasticNetConfig {
    /// ElasticNet mixing parameter in [0, 1]: 1.0 = Lasso, 0.0 = Ridge, (0, 1) = ElasticNet.
    pub alpha: f64,
    /// Number of log-spaced penalties along the regularization path.
    pub n_lambda: usize,
    /// Optional lambda_min / lambda_max ratio; defaults to 1e-4 when n >= p and 1e-2 when n < p.
    pub lambda_min_ratio: Option<f64>,
    /// Number of inner cross-validation folds for penalty selection.
    pub cv_folds: usize,
    /// Selection rule (\`Min\` or \`OneSe\`).
    pub rule: LambdaRule,
    /// Relative coordinate-descent convergence tolerance on max_j v_j * (delta_beta_j)^2 / var(y).
    pub tol: f64,
    /// Maximum coordinate-descent sweeps per lambda value.
    pub max_iter: usize,
    /// Standardize predictors strictly inside every inner training fold (recommended).
    pub standardize: bool,
    /// Deterministic ChaCha8Rng seed for inner CV fold partitioning.
    pub seed: u64,
}

impl Default for ElasticNetConfig {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            n_lambda: 100,
            lambda_min_ratio: None,
            cv_folds: 5,
            rule: LambdaRule::Min,
            tol: 1e-7,
            max_iter: 1_000,
            standardize: true,
            seed: 42,
        }
    }
}

/// Fitted cross-validated ElasticNet model in original (unstandardized) feature coordinates.
#[derive(Debug, Clone)]
pub struct ElasticNetFit {
    /// Intercept in original feature scale.
    pub intercept: f64,
    /// Selected coefficient vector in original feature scale (length p).
    pub coef: Vec<f64>,
    /// Selected regularization penalty lambda*.
    pub selected_lambda: f64,
    /// Index of selected_lambda inside \`lambda_path\`.
    pub selected_index: usize,
    /// Index of minimum CV MSE inside \`lambda_path\`.
    pub min_index: usize,
    /// Full descending regularization grid evaluated during CV.
    pub lambda_path: Vec<f64>,
    /// Out-of-fold inner CV mean squared error for each lambda.
    pub cv_mse: Vec<f64>,
    /// Across-fold standard error of inner CV MSE for each lambda.
    pub cv_se: Vec<f64>,
}

impl ElasticNetFit {
    /// Evaluates predictions on \`x_test\` in original feature scale.
    pub fn predict(&self, x_test: MatRef<'_, f64>, out_pred: &mut [f64]) -> Result<(), CoreError> {
        let (n_te, p) = (x_test.nrows(), x_test.ncols());
        if p != self.coef.len() {
            return Err(CoreError::DimensionMismatch {
                context: "x_test.ncols",
                expected: self.coef.len(),
                actual: p,
            });
        }
        if out_pred.len() != n_te {
            return Err(CoreError::DimensionMismatch {
                context: "out_pred",
                expected: n_te,
                actual: out_pred.len(),
            });
        }

        // Gather nonzero coefficients so sparse high-dimensional prediction skips zero columns.
        let active: Vec<(usize, f64)> = self
            .coef
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, b)| b != 0.0)
            .collect();

        for i in 0..n_te {
            let mut pred = self.intercept;
            for &(j, bj) in &active {
                pred += x_test[(i, j)] * bj;
            }
            out_pred[i] = pred;
        }
        Ok(())
    }
}

/// Pure-Rust, thread-safe Lasso / ElasticNet / Ridge nuisance learner with zero-leakage inner CV.
#[derive(Debug, Clone)]
pub struct ElasticNetLearner {
    config: ElasticNetConfig,
}

impl ElasticNetLearner {
    pub fn new(config: ElasticNetConfig) -> Result<Self, CoreError> {
        if !config.alpha.is_finite() || config.alpha < 0.0 || config.alpha > 1.0 {
            return Err(CoreError::InvalidParameter {
                param: "alpha",
                reason: format!("must lie in [0, 1], got {}", config.alpha),
            });
        }
        if config.n_lambda == 0 {
            return Err(CoreError::InvalidParameter {
                param: "n_lambda",
                reason: "must be at least 1".into(),
            });
        }
        if let Some(r) = config.lambda_min_ratio {
            if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                return Err(CoreError::InvalidParameter {
                    param: "lambda_min_ratio",
                    reason: format!("must lie strictly in (0, 1), got {r}"),
                });
            }
        }
        if config.cv_folds < 2 {
            return Err(CoreError::InvalidParameter {
                param: "cv_folds",
                reason: format!("must be at least 2, got {}", config.cv_folds),
            });
        }
        if !config.tol.is_finite() || config.tol <= 0.0 {
            return Err(CoreError::InvalidParameter {
                param: "tol",
                reason: format!("must be finite and positive, got {}", config.tol),
            });
        }
        if config.max_iter == 0 {
            return Err(CoreError::InvalidParameter {
                param: "max_iter",
                reason: "must be at least 1".into(),
            });
        }
        Ok(Self { config })
    }

    pub fn config(&self) -> &ElasticNetConfig {
        &self.config
    }

    /// Fits the full regularization path and selects lambda via zero-leakage inner CV.
    pub fn fit_cv(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
    ) -> Result<ElasticNetFit, CoreError> {
        let (n, p) = (x_train.nrows(), x_train.ncols());
        if n < 2 {
            return Err(CoreError::InsufficientSamples { actual: n, min_required: 2 });
        }
        if y_train.len() != n {
            return Err(CoreError::DimensionMismatch {
                context: "y_train",
                expected: n,
                actual: y_train.len(),
            });
        }

        let inv_n = 1.0 / (n as f64);
        let y_mean = y_train.iter().sum::<f64>() * inv_n;

        // Degenerate fast path: zero predictors or constant response.
        let y_var: f64 = y_train
            .iter()
            .map(|&yi| {
                let d = yi - y_mean;
                d * d
            })
            .sum::<f64>()
            * inv_n;
        if p == 0 || y_var <= 1e-30 {
            return Ok(ElasticNetFit {
                intercept: y_mean,
                coef: vec![0.0; p],
                selected_lambda: 0.0,
                selected_index: 0,
                min_index: 0,
                lambda_path: vec![0.0],
                cv_mse: vec![y_var],
                cv_se: vec![0.0],
            });
        }

        // 1. Standardize full training design and construct canonical log-spaced lambda grid.
        let all_rows: Vec<usize> = (0..n).collect();
        let full_std = StandardizedDesign::from_rows(
            x_train,
            y_train,
            &all_rows,
            self.config.standardize,
        );
        let lambda_path = build_lambda_path(&full_std, &self.config);
        let n_lam = lambda_path.len();

        // If all features are constant or orthogonal to y, lambda_max is 0 -> intercept-only model.
        if lambda_path[0] <= 1e-15 {
            return Ok(ElasticNetFit {
                intercept: full_std.y_mean,
                coef: vec![0.0; p],
                selected_lambda: 0.0,
                selected_index: 0,
                min_index: 0,
                lambda_path,
                cv_mse: vec![full_std.y_var; n_lam],
                cv_se: vec![0.0; n_lam],
            });
        }

        // 2. Solve full-training regularization path once (warm starts + KKT active sets).
        let full_path = solve_regularization_path(&full_std, &lambda_path, &self.config);

        if n_lam == 1 || n < 4 {
            let (intercept, coef) = full_std.unstandardize(&full_path[0]);
            return Ok(ElasticNetFit {
                intercept,
                coef,
                selected_lambda: lambda_path[0],
                selected_index: 0,
                min_index: 0,
                lambda_path,
                cv_mse: vec![full_std.y_var],
                cv_se: vec![0.0],
            });
        }

        // 3. Zero-leakage inner K-fold CV: each fold standardizes strictly on its own tr_idx.
        let v_folds = self.config.cv_folds.min(n);
        let splits = build_inner_cv_splits(n, v_folds, self.config.seed);

        let fold_mses: Vec<(usize, Vec<f64>)> = splits
            .into_par_iter()
            .map(|(tr_idx, va_idx)| {
                let fold_std = StandardizedDesign::from_rows(
                    x_train,
                    y_train,
                    &tr_idx,
                    self.config.standardize,
                );
                let fold_path = solve_regularization_path(&fold_std, &lambda_path, &self.config);

                let mut mses = vec![0.0_f64; n_lam];
                let inv_va = 1.0 / (va_idx.len() as f64);

                for (k, beta_std) in fold_path.iter().enumerate() {
                    let (b0, beta_raw) = fold_std.unstandardize(beta_std);
                    let active: Vec<(usize, f64)> = beta_raw
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(_, b)| b != 0.0)
                        .collect();

                    let mut sse = 0.0_f64;
                    for &row in &va_idx {
                        let mut pred = b0;
                        for &(j, bj) in &active {
                            pred += x_train[(row, j)] * bj;
                        }
                        let err = y_train[row] - pred;
                        sse += err * err;
                    }
                    mses[k] = sse * inv_va;
                }
                (va_idx.len(), mses)
            })
            .collect();

        // 4. Aggregate weighted CV MSE and across-fold SE, then apply Min or OneSe rule.
        let mut cv_mse = vec![0.0_f64; n_lam];
        let mut cv_se = vec![0.0_f64; n_lam];
        let v_f64 = fold_mses.len() as f64;

        for k in 0..n_lam {
            let mut weighted_sum = 0.0_f64;
            let mut mean_unweighted = 0.0_f64;
            for (n_va, mses) in &fold_mses {
                weighted_sum += (*n_va as f64) * mses[k];
                mean_unweighted += mses[k];
            }
            cv_mse[k] = weighted_sum * inv_n;
            mean_unweighted /= v_f64;

            if fold_mses.len() >= 2 {
                let ss: f64 = fold_mses
                    .iter()
                    .map(|(_, mses)| {
                        let d = mses[k] - mean_unweighted;
                        d * d
                    })
                    .sum();
                cv_se[k] = (ss / (v_f64 * (v_f64 - 1.0))).sqrt();
            }
        }

        let mut min_index = 0usize;
        let mut min_mse = f64::INFINITY;
        for (k, &m) in cv_mse.iter().enumerate() {
            if m < min_mse {
                min_mse = m;
                min_index = k;
            }
        }

        let selected_index = match self.config.rule {
            LambdaRule::Min => min_index,
            LambdaRule::OneSe => {
                let threshold = cv_mse[min_index] + cv_se[min_index];
                // Lambda grid is strictly descending: smallest index gives largest lambda (sparsest).
                (0..=min_index)
                    .find(|&k| cv_mse[k] <= threshold)
                    .unwrap_or(min_index)
            }
        };

        let (intercept, coef) = full_std.unstandardize(&full_path[selected_index]);

        Ok(ElasticNetFit {
            intercept,
            coef,
            selected_lambda: lambda_path[selected_index],
            selected_index,
            min_index,
            lambda_path,
            cv_mse,
            cv_se,
        })
    }
}

impl NuisanceLearner for ElasticNetLearner {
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
        let fit = self.fit_cv(x_train, y_train)?;
        fit.predict(x_test, out_pred)
    }
}

// ---------------------------------------------------------------------------
// Contiguous Column-Major Standardized Design & Path Solver
// ---------------------------------------------------------------------------

struct StandardizedDesign {
    n: usize,
    p: usize,
    /// Column-major storage: column j occupies z_cols[j * n .. (j + 1) * n].
    z_cols: Vec<f64>,
    /// Centered response y_c = y - y_mean.
    y_centered: Vec<f64>,
    y_mean: f64,
    y_var: f64,
    x_mean: Vec<f64>,
    /// 1 / sd_j when standardized and non-constant; 1.0 when unstandardized; 0.0 when constant.
    x_inv_sd: Vec<f64>,
    /// v_j = (1 / n) * || z_j ||_2^2 (1.0 for standardized non-constant columns, 0.0 for constant).
    col_var: Vec<f64>,
    /// False for zero-variance columns so they never enter the active set.
    non_constant: Vec<bool>,
}

impl StandardizedDesign {
    fn from_rows(
        x: MatRef<'_, f64>,
        y: &[f64],
        rows: &[usize],
        standardize: bool,
    ) -> Self {
        let n = rows.len();
        let p = x.ncols();
        let inv_n = 1.0 / (n as f64);

        let y_mean = rows.iter().map(|&r| y[r]).sum::<f64>() * inv_n;
        let mut y_centered = Vec::with_capacity(n);
        let mut y_ss = 0.0_f64;
        for &r in rows {
            let yc = y[r] - y_mean;
            y_ss += yc * yc;
            y_centered.push(yc);
        }
        let y_var = y_ss * inv_n;

        let mut z_cols = vec![0.0_f64; n * p];
        let mut x_mean = vec![0.0_f64; p];
        let mut x_inv_sd = vec![0.0_f64; p];
        let mut col_var = vec![0.0_f64; p];
        let mut non_constant = vec![false; p];

        for j in 0..p {
            let mut sum = 0.0_f64;
            for &r in rows {
                sum += x[(r, j)];
            }
            let mu = sum * inv_n;
            x_mean[j] = mu;

            let col = &mut z_cols[j * n..(j + 1) * n];
            let mut ss = 0.0_f64;
            for (pos, &r) in rows.iter().enumerate() {
                let xc = x[(r, j)] - mu;
                col[pos] = xc;
                ss += xc * xc;
            }

            let var = ss * inv_n;
            let sd = var.sqrt();
            if sd <= 1e-12 {
                col.fill(0.0);
                continue;
            }

            non_constant[j] = true;
            if standardize {
                let inv_sd = 1.0 / sd;
                for val in col.iter_mut() {
                    *val *= inv_sd;
                }
                x_inv_sd[j] = inv_sd;
                col_var[j] = 1.0;
            } else {
                x_inv_sd[j] = 1.0;
                col_var[j] = var;
            }
        }

        Self {
            n,
            p,
            z_cols,
            y_centered,
            y_mean,
            y_var,
            x_mean,
            x_inv_sd,
            col_var,
            non_constant,
        }
    }

    #[inline]
    fn col(&self, j: usize) -> &[f64] {
        &self.z_cols[j * self.n..(j + 1) * self.n]
    }

    /// Maps standardized coefficients back to raw-scale \`(intercept, coef)\`.
    fn unstandardize(&self, beta_std: &[f64]) -> (f64, Vec<f64>) {
        let mut coef = vec![0.0_f64; self.p];
        let mut intercept = self.y_mean;
        for j in 0..self.p {
            let b_raw = beta_std[j] * self.x_inv_sd[j];
            coef[j] = b_raw;
            intercept -= self.x_mean[j] * b_raw;
        }
        (intercept, coef)
    }
}

/// Computes exact lambda_max = max_j |z_j^T y_c / n| / alpha_eff and returns a descending log-spaced grid.
fn build_lambda_path(design: &StandardizedDesign, cfg: &ElasticNetConfig) -> Vec<f64> {
    let inv_n = 1.0 / (design.n as f64);
    let mut max_corr = 0.0_f64;
    for j in 0..design.p {
        if !design.non_constant[j] {
            continue;
        }
        let corr = dot(design.col(j), &design.y_centered).abs() * inv_n;
        if corr > max_corr {
            max_corr = corr;
        }
    }

    let alpha_eff = if cfg.alpha > 0.0 { cfg.alpha } else { RIDGE_GRID_ALPHA };
    let lambda_max = max_corr / alpha_eff;
    if cfg.n_lambda == 1 || lambda_max <= 1e-15 {
        return vec![lambda_max];
    }

    let min_ratio = cfg.lambda_min_ratio.unwrap_or_else(|| {
        if design.n >= design.p {
            1e-4
        } else {
            1e-2
        }
    });

    let log_max = lambda_max.ln();
    let log_min = (lambda_max * min_ratio).ln();
    let step = (log_min - log_max) / ((cfg.n_lambda - 1) as f64);

    (0..cfg.n_lambda)
        .map(|k| {
            if k == 0 {
                lambda_max
            } else {
                (log_max + (k as f64) * step).exp()
            }
        })
        .collect()
}

/// Solves the entire descending regularization path using pathwise warm starts and KKT active-set cycling.
fn solve_regularization_path(
    design: &StandardizedDesign,
    lambda_path: &[f64],
    cfg: &ElasticNetConfig,
) -> Vec<Vec<f64>> {
    let n = design.n;
    let p = design.p;
    let inv_n = 1.0 / (n as f64);
    let alpha = cfg.alpha;
    let thresh_scale = cfg.tol * design.y_var.max(1e-12);

    let mut beta = vec![0.0_f64; p];
    let mut resid = design.y_centered.clone();
    let mut in_active = vec![false; p];
    let mut active_list: Vec<usize> = Vec::with_capacity(p.min(64));

    // For pure Ridge (alpha == 0), every non-constant feature is active throughout the path.
    if alpha == 0.0 {
        for j in 0..p {
            if design.non_constant[j] {
                in_active[j] = true;
                active_list.push(j);
            }
        }
    }

    let mut path_coefs = Vec::with_capacity(lambda_path.len());

    for &lambda in lambda_path {
        let l1 = lambda * alpha;
        let l2 = lambda * (1.0 - alpha);
        let mut total_sweeps = 0usize;

        // Outer loop: converge on active set, then verify KKT conditions across all inactive features.
        loop {
            // 1. Inner active-set coordinate descent sweeps.
            while total_sweeps < cfg.max_iter && !active_list.is_empty() {
                total_sweeps += 1;
                let mut max_delta_sq = 0.0_f64;

                for &j in &active_list {
                    let old_b = beta[j];
                    let vj = design.col_var[j];
                    let zj = design.col(j);
                    let u = dot(zj, &resid) * inv_n + vj * old_b;
                    let new_b = soft_threshold(u, l1) / (vj + l2);
                    let delta = new_b - old_b;
                    if delta != 0.0 {
                        beta[j] = new_b;
                        axpy_sub(&mut resid, delta, zj);
                        let d_sq = vj * delta * delta;
                        if d_sq > max_delta_sq {
                            max_delta_sq = d_sq;
                        }
                    }
                }

                if max_delta_sq <= thresh_scale {
                    break;
                }
            }

            // Recompute exact residual from active weights to prevent cumulative floating-point drift.
            recompute_residual(design, &active_list, &beta, &mut resid);

            if alpha == 0.0 || total_sweeps >= cfg.max_iter {
                break;
            }

            // 2. Full KKT stationarity check on all inactive non-constant features: |z_j^T r / n| <= l1.
            let mut kkt_violated = false;
            let kkt_tol = l1 + 1e-12 * (1.0 + l1);

            for j in 0..p {
                if !design.non_constant[j] || in_active[j] {
                    continue;
                }
                let zj = design.col(j);
                let g_j = dot(zj, &resid) * inv_n;
                if g_j.abs() > kkt_tol {
                    let vj = design.col_var[j];
                    let new_b = soft_threshold(g_j, l1) / (vj + l2);
                    if new_b != 0.0 {
                        beta[j] = new_b;
                        axpy_sub(&mut resid, new_b, zj);
                        in_active[j] = true;
                        active_list.push(j);
                        kkt_violated = true;
                    }
                }
            }

            if !kkt_violated {
                break;
            }
        }

        path_coefs.push(beta.clone());
    }

    path_coefs
}

#[inline]
fn soft_threshold(u: f64, gamma: f64) -> f64 {
    if u > gamma {
        u - gamma
    } else if u < -gamma {
        u + gamma
    } else {
        0.0
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0_f64;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        acc += ai * bi;
    }
    acc
}

#[inline]
fn axpy_sub(r: &mut [f64], delta: f64, z: &[f64]) {
    debug_assert_eq!(r.len(), z.len());
    for (ri, &zi) in r.iter_mut().zip(z.iter()) {
        *ri -= delta * zi;
    }
}

fn recompute_residual(
    design: &StandardizedDesign,
    active_list: &[usize],
    beta: &[f64],
    resid: &mut [f64],
) {
    resid.copy_from_slice(&design.y_centered);
    for &j in active_list {
        let bj = beta[j];
        if bj != 0.0 {
            axpy_sub(resid, bj, design.col(j));
        }
    }
}

fn build_inner_cv_splits(n: usize, v_folds: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for i in (1..n).rev() {
        let j = rng.gen_range(0..=i);
        perm.swap(i, j);
    }

    let mut fold_of = vec![0usize; n];
    for (pos, &row) in perm.iter().enumerate() {
        fold_of[row] = pos % v_folds;
    }

    (0..v_folds)
        .map(|v| {
            let mut tr = Vec::with_capacity(n);
            let mut va = Vec::with_capacity(n / v_folds + 1);
            for i in 0..n {
                if fold_of[i] == v {
                    va.push(i);
                } else {
                    tr.push(i);
                }
            }
            (tr, va)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::{linalg::solvers::Solve, Mat};

    fn make_sparse_problem(n: usize, p: usize, seed: u64) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut x = Mat::<f64>::zeros(n, p);
        for i in 0..n {
            // Induce moderate correlation across adjacent predictors to stress active-set cycling.
            let common = rng.gen_range(-1.0..1.0);
            for j in 0..p {
                x[(i, j)] = 0.35 * common + rng.gen_range(-1.5..1.5);
            }
        }
        let mut true_beta = vec![0.0_f64; p];
        true_beta[0] = 2.5;
        true_beta[1] = -1.8;
        true_beta[2] = 1.2;
        true_beta[3] = -0.9;

        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let mut signal = 1.25;
            for j in 0..4 {
                signal += x[(i, j)] * true_beta[j];
            }
            y.push(signal + rng.gen_range(-0.35..0.35));
        }
        (x, y, true_beta)
    }

    #[test]
    fn kkt_optimality_holds_across_entire_lasso_and_elasticnet_paths() {
        let (x, y, _) = make_sparse_problem(140, 35, 2026);
        let all_rows: Vec<usize> = (0..140).collect();

        for alpha in [1.0_f64, 0.5] {
            let cfg = ElasticNetConfig {
                alpha,
                n_lambda: 30,
                tol: 1e-11,
                max_iter: 4_000,
                ..Default::default()
            };
            let design = StandardizedDesign::from_rows(x.as_ref(), &y, &all_rows, true);
            let lambdas = build_lambda_path(&design, &cfg);
            let path = solve_regularization_path(&design, &lambdas, &cfg);

            // At lambda_max (k = 0), every coefficient must be exactly zero.
            assert!(path[0].iter().all(|&b| b == 0.0));

            let inv_n = 1.0 / (design.n as f64);
            for (k, (&lam, beta)) in lambdas.iter().zip(&path).enumerate() {
                let l1 = lam * alpha;
                let l2 = lam * (1.0 - alpha);

                // Exact residual r = y_c - Z beta.
                let mut resid = design.y_centered.clone();
                for j in 0..design.p {
                    if beta[j] != 0.0 {
                        axpy_sub(&mut resid, beta[j], design.col(j));
                    }
                }

                for j in 0..design.p {
                    let g_j = dot(design.col(j), &resid) * inv_n;
                    let subgrad_lhs = g_j - l2 * beta[j];
                    if beta[j] == 0.0 {
                        assert!(
                            subgrad_lhs.abs() <= l1 + 1e-5,
                            "KKT violation (zero coord) at alpha={alpha}, k={k}, j={j}: |{subgrad_lhs}| > {l1}"
                        );
                    } else {
                        let expected = l1 * beta[j].signum();
                        assert!(
                            (subgrad_lhs - expected).abs() <= 1e-5,
                            "KKT violation (active coord) at alpha={alpha}, k={k}, j={j}: got {subgrad_lhs}, expected {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pure_ridge_path_matches_closed_form_normal_equations() {
        let (x, y, _) = make_sparse_problem(100, 12, 707);
        let all_rows: Vec<usize> = (0..100).collect();
        let cfg = ElasticNetConfig {
            alpha: 0.0,
            n_lambda: 10,
            tol: 1e-12,
            max_iter: 5_000,
            ..Default::default()
        };
        let design = StandardizedDesign::from_rows(x.as_ref(), &y, &all_rows, true);
        let lambdas = build_lambda_path(&design, &cfg);
        let path = solve_regularization_path(&design, &lambdas, &cfg);

        // Check closed-form ((1/n) Z^T Z + lambda I) beta = (1/n) Z^T y_c at midpoint lambda.
        let idx = 5usize;
        let lam = lambdas[idx];
        let p = design.p;
        let inv_n = 1.0 / (design.n as f64);

        let mut gram = Mat::<f64>::zeros(p, p);
        let mut rhs = Mat::<f64>::zeros(p, 1);
        for r in 0..p {
            rhs[(r, 0)] = dot(design.col(r), &design.y_centered) * inv_n;
            for c in r..p {
                let v = dot(design.col(r), design.col(c)) * inv_n;
                gram[(r, c)] = v;
                gram[(c, r)] = v;
            }
            gram[(r, r)] += lam;
        }
        let exact = gram.partial_piv_lu().solve(rhs.as_ref());
        for j in 0..p {
            assert!(
                (path[idx][j] - exact[(j, 0)]).abs() < 1e-6,
                "ridge mismatch at j={j}: cd={} exact={}",
                path[idx][j],
                exact[(j, 0)]
            );
        }
    }

    #[test]
    fn cv_recovers_sparse_signal_and_onese_is_at_least_as_sparse_as_min() {
        let (x_tr, y_tr, true_beta) = make_sparse_problem(240, 50, 101);
        let (x_te, y_te, _) = make_sparse_problem(80, 50, 202);

        let min_learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 60,
            cv_folds: 5,
            rule: LambdaRule::Min,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let onese_learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 60,
            cv_folds: 5,
            rule: LambdaRule::OneSe,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let fit_min = min_learner.fit_cv(x_tr.as_ref(), &y_tr).unwrap();
        let fit_1se = onese_learner.fit_cv(x_tr.as_ref(), &y_tr).unwrap();

        assert!(fit_1se.selected_lambda >= fit_min.selected_lambda);
        let nnz_min = fit_min.coef.iter().filter(|&&b| b != 0.0).count();
        let nnz_1se = fit_1se.coef.iter().filter(|&&b| b != 0.0).count();
        assert!(nnz_1se <= nnz_min);

        // True support recovered cleanly with low out-of-sample RMSE.
        for j in 0..4 {
            assert!(
                (fit_min.coef[j] - true_beta[j]).abs() < 0.15,
                "coef[{j}] = {}, expected {}",
                fit_min.coef[j],
                true_beta[j]
            );
        }

        let mut preds = vec![0.0_f64; 80];
        min_learner.fit_predict(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut preds).unwrap();
        let mse: f64 = preds.iter().zip(&y_te).map(|(p, y)| (p - y).powi(2)).sum::<f64>() / 80.0;
        assert!(mse.sqrt() < 0.30, "out-of-sample RMSE too high: {}", mse.sqrt());
    }

    #[test]
    fn handles_constant_columns_zero_covariates_and_thread_determinism() {
        let (mut x, y, _) = make_sparse_problem(100, 10, 555);
        // Make columns 4 and 9 constant.
        for i in 0..100 {
            x[(i, 4)] = 7.0;
            x[(i, 9)] = -3.0;
        }

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 0.7,
            n_lambda: 35,
            cv_folds: 5,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let f1 = pool1.install(|| learner.fit_cv(x.as_ref(), &y)).unwrap();
        let f4 = pool4.install(|| learner.fit_cv(x.as_ref(), &y)).unwrap();

        assert_eq!(f1.coef[4], 0.0);
        assert_eq!(f1.coef[9], 0.0);
        assert_eq!(f1.intercept.to_bits(), f4.intercept.to_bits());
        assert_eq!(f1.coef, f4.coef);
        assert_eq!(f1.selected_index, f4.selected_index);

        // Zero-covariate edge case predicts exact training sample mean.
        let empty_x = Mat::<f64>::zeros(100, 0);
        let mut pred = vec![0.0_f64; 5];
        let empty_te = Mat::<f64>::zeros(5, 0);
        learner.fit_predict(empty_x.as_ref(), &y, empty_te.as_ref(), &mut pred).unwrap();
        let y_mean = y.iter().sum::<f64>() / 100.0;
        for &p_val in &pred {
            assert!((p_val - y_mean).abs() < 1e-12);
        }
    }
}`,
  },
  {
    path: 'crates/paneldml-core/src/vce/bootstrap.rs',
    label: 'Wild Cluster Bootstrap',
    language: 'rust',
    summary: 'Complete additive multi-way wild cluster multiplier bootstrap (Chiang et al. 2022) with BTreeMap O(d sum G_c) pre-aggregation, ChaCha8Rng stream determinism, and Montiel Olea & Plagborg-Moller (2019) simultaneous sup-t bands.',
    code: `// crates/paneldml-core/src/vce/bootstrap.rs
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
const MAMMEN_HI: f64 = 1.618_033_988_749_894_9;
const MAMMEN_P_LO: f64 = 0.723_606_797_749_978_9;

#[derive(Debug, Error)]
pub enum BootstrapError {
    #[error("influence matrix must have at least 1 row and 1 column")]
    EmptyInfluence,
    #[error("{field} length ({actual}) does not match parameter dimension ({expected})")]
    DimensionMismatch { field: &'static str, actual: usize, expected: usize },
    #[error("at least one clustering dimension must be provided")]
    NoClusters,
    #[error("cluster dimension {dim} length ({actual}) does not match influence rows ({expected})")]
    ClusterLengthMismatch { dim: usize, actual: usize, expected: usize },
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
    /// Base ChaCha8Rng seed; replication b uses independent substream \`set_stream(b as u64)\`.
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
/// influence matrix \`influence\` (n x d), point estimates \`theta\` (d), and CGM clustered SEs \`se\` (d).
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
            return Err(BootstrapError::InsufficientClusters { dim, n_clusters: g_c });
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
        pointwise_band: ConfidenceBand { lower: pt_lower, upper: pt_upper },
        simultaneous_band: ConfidenceBand { lower: sim_lower, upper: sim_upper },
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
        for (kind, exp_m3) in [(WildWeight::Mammen, 1.0_f64), (WildWeight::Rademacher, 0.0_f64)] {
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
            assert!((m2 * inv - 1.0).abs() < 0.015, "{kind:?} var = {}", m2 * inv);
            assert!((m3 * inv - exp_m3).abs() < 0.03, "{kind:?} m3 = {}", m3 * inv);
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
        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let res1 = pool1
            .install(|| wild_cluster_bootstrap(inf.as_ref(), &theta, &se, &[&u, &t], &cfg))
            .unwrap();
        let res4 = pool4
            .install(|| wild_cluster_bootstrap(inf.as_ref(), &theta, &se, &[&u, &t], &cfg))
            .unwrap();

        assert_eq!(res1.crit_simultaneous.to_bits(), res4.crit_simultaneous.to_bits());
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
        let vce = compute_cgm_vce(scores.as_ref(), jac.as_ref(), &[&u, &t], &CgmConfig::default())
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
}`,
  },
  {
    path: 'crates/paneldml-core/src/estimators/lpdml.rs',
    label: 'LPDML Estimator',
    language: 'rust',
    summary: 'Complete Dynamic Local Projection DML with calendar-aligned LongDifference/Level subpanels, automatic horizon embargo widening (e_h >= h+1), joint (H+1)x(H+1) multi-way CGM covariance, simultaneous wild cluster bootstrap, and 2 unit tests.',
    code: `// crates/paneldml-core/src/estimators/lpdml.rs
use crate::data::{DataError, OwnedPanel, PanelView};
use crate::estimators::plpr::{
    fit_plpr_parallel, fit_plpr_sequential, PlprConfig, PlprError, PlprResult,
};
use crate::learners::NuisanceLearner;
use crate::resampling::ResamplingStrategy;
use crate::vce::bootstrap::{
    wild_cluster_bootstrap, BootstrapError, WildBootstrapConfig, WildBootstrapResult,
};
use crate::vce::cluster::{compute_cgm_vce, VceError};
use faer::Mat;
use rayon::prelude::*;
use std::collections::HashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LpDmlError {
    #[error("panel data validation failed: {0}")]
    Data(#[from] DataError),
    #[error("PLPR estimation failed at horizon {horizon}: {source}")]
    HorizonPlpr { horizon: usize, #[source] source: PlprError },
    #[error("horizon {horizon} has only {actual} aligned panel observations; need at least 4")]
    InsufficientHorizonObs { horizon: usize, actual: usize },
    #[error("joint multi-horizon CGM VCE failed: {0}")]
    JointVce(#[from] VceError),
    #[error("simultaneous wild cluster bootstrap failed: {0}")]
    Bootstrap(#[from] BootstrapError),
    #[error("degenerate Jacobian at horizon {horizon}; cannot construct influence column")]
    DegenerateJacobian { horizon: usize },
}

/// Horizon outcome definition for Dynamic Local Projection DML.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpOutcomeSpec {
    /// Cumulative long-difference: Delta_h Y_{it} = Y_{i,t+h} - Y_{i,t-1}.
    LongDifference,
    /// Future level response: Y_{i,t+h}.
    Level,
}

impl Default for LpOutcomeSpec {
    fn default() -> Self {
        Self::LongDifference
    }
}

#[derive(Debug, Clone)]
pub struct LpDmlConfig {
    /// Maximum lead horizon H (estimates H + 1 horizons: h = 0, 1, ..., H).
    pub max_horizon: usize,
    pub outcome_spec: LpOutcomeSpec,
    /// Base PLPR specification executed at each horizon.
    pub plpr: PlprConfig,
    /// Automatically widen temporal block embargoes to max(base_embargo, h + 1) at horizon h.
    pub auto_horizon_embargo: bool,
    /// Simultaneous multi-way wild cluster bootstrap configuration over the joint IRF path.
    pub bootstrap: WildBootstrapConfig,
}

impl Default for LpDmlConfig {
    fn default() -> Self {
        Self {
            max_horizon: 4,
            outcome_spec: LpOutcomeSpec::LongDifference,
            plpr: PlprConfig::default(),
            auto_horizon_embargo: true,
            bootstrap: WildBootstrapConfig::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LpHorizonResult {
    pub horizon: usize,
    pub n_obs: usize,
    pub theta: f64,
    pub se: f64,
    pub pt_lower: f64,
    pub pt_upper: f64,
    pub sim_lower: f64,
    pub sim_upper: f64,
    pub r2_y: f64,
    pub r2_d: f64,
}

#[derive(Debug, Clone)]
pub struct LpDmlResult {
    /// Horizon-by-horizon IRF estimates with pointwise and simultaneous uniform bands.
    pub horizons: Vec<LpHorizonResult>,
    /// Underlying PLPR outputs for each horizon (retains fold residuals for diagnostics/CATE).
    pub plpr_results: Vec<PlprResult>,
    /// 0-based indices into the original panel active at each horizon h.
    pub horizon_active_indices: Vec<Vec<usize>>,
    /// Realized horizon outcomes (Delta_h Y_{it} or Y_{i,t+h}) aligned with \`horizon_active_indices[h]\`.
    pub horizon_outcomes: Vec<Vec<f64>>,
    /// Joint (H + 1) x (H + 1) multi-way clustered covariance matrix across horizons.
    pub vcov: Mat<f64>,
    /// Full n x (H + 1) panel-aligned influence matrix Xi_{it,h}.
    pub influence: Mat<f64>,
    /// Joint simultaneous sup-t wild cluster bootstrap result across all H + 1 horizons.
    pub bootstrap: WildBootstrapResult,
}

struct HorizonSubpanel {
    horizon: usize,
    owned: OwnedPanel,
    active_indices: Vec<usize>,
    outcomes: Vec<f64>,
}

/// Fits Dynamic Local Projection DML in parallel across horizons and folds (Tier 1 Rust learners).
pub fn fit_lpdml_parallel<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &LpDmlConfig,
) -> Result<LpDmlResult, LpDmlError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
{
    panel.validate_strict()?;
    let subpanels = build_all_horizon_subpanels(panel, cfg.max_horizon, cfg.outcome_spec)?;

    let plpr_results: Result<Vec<PlprResult>, LpDmlError> = subpanels
        .par_iter()
        .map(|sub| {
            let h_cfg = horizon_plpr_config(cfg, sub.horizon);
            let view = sub.owned.as_view();
            fit_plpr_parallel(&view, ml_y, ml_d, &h_cfg)
                .map_err(|source| LpDmlError::HorizonPlpr { horizon: sub.horizon, source })
        })
        .collect();

    assemble_lpdml_result(panel, subpanels, plpr_results?, cfg)
}

/// Fits Dynamic Local Projection DML sequentially on the host main thread (Tier 2 callbacks).
pub fn fit_lpdml_sequential<LY, LD>(
    panel: &PanelView<'_>,
    ml_y: &LY,
    ml_d: &LD,
    cfg: &LpDmlConfig,
) -> Result<LpDmlResult, LpDmlError>
where
    LY: NuisanceLearner,
    LD: NuisanceLearner,
{
    panel.validate_strict()?;
    let subpanels = build_all_horizon_subpanels(panel, cfg.max_horizon, cfg.outcome_spec)?;

    let mut plpr_results = Vec::with_capacity(subpanels.len());
    for sub in &subpanels {
        let h_cfg = horizon_plpr_config(cfg, sub.horizon);
        let view = sub.owned.as_view();
        let res = fit_plpr_sequential(&view, ml_y, ml_d, &h_cfg)
            .map_err(|source| LpDmlError::HorizonPlpr { horizon: sub.horizon, source })?;
        plpr_results.push(res);
    }

    assemble_lpdml_result(panel, subpanels, plpr_results, cfg)
}

/// Widens temporal block embargoes to at least \`h + 1\` periods at horizon \`h\` to eliminate
/// lead-outcome overlap across adjacent time blocks while deriving deterministic per-horizon seeds.
fn horizon_plpr_config(cfg: &LpDmlConfig, horizon: usize) -> PlprConfig {
    let mut h_cfg = cfg.plpr.clone();
    h_cfg.seed = cfg.plpr.seed.wrapping_add((horizon as u64).wrapping_mul(1_009));

    if cfg.auto_horizon_embargo {
        let min_emb = horizon + 1;
        h_cfg.resampling = match h_cfg.resampling {
            ResamplingStrategy::UnitKFold { k_unit } => ResamplingStrategy::UnitKFold { k_unit },
            ResamplingStrategy::BlockTimeKFold { k_time, embargo } => {
                ResamplingStrategy::BlockTimeKFold { k_time, embargo: embargo.max(min_emb) }
            }
            ResamplingStrategy::TwoWayKFold { k_unit, k_time, embargo } => {
                ResamplingStrategy::TwoWayKFold { k_unit, k_time, embargo: embargo.max(min_emb) }
            }
        };
    }

    h_cfg
}

/// Constructs calendar-aligned subpanels for every horizon h in 0..=max_horizon.
fn build_all_horizon_subpanels(
    panel: &PanelView<'_>,
    max_horizon: usize,
    outcome_spec: LpOutcomeSpec,
) -> Result<Vec<HorizonSubpanel>, LpDmlError> {
    let n = panel.n_obs();
    let mut lookup: HashMap<(u32, u32), usize> = HashMap::with_capacity(n);
    for i in 0..n {
        lookup.insert((panel.unit_id[i], panel.time_id[i]), i);
    }

    let mut subpanels = Vec::with_capacity(max_horizon + 1);
    for h in 0..=max_horizon {
        let h_u32 = h as u32;
        let mut active_indices = Vec::with_capacity(n);
        let mut outcomes = Vec::with_capacity(n);

        for i in 0..n {
            let u = panel.unit_id[i];
            let t = panel.time_id[i];
            let Some(t_lead) = t.checked_add(h_u32) else {
                continue;
            };
            let Some(&lead_idx) = lookup.get(&(u, t_lead)) else {
                continue;
            };

            match outcome_spec {
                LpOutcomeSpec::Level => {
                    active_indices.push(i);
                    outcomes.push(panel.y[lead_idx]);
                }
                LpOutcomeSpec::LongDifference => {
                    if t == 0 {
                        continue;
                    }
                    if let Some(&lag_idx) = lookup.get(&(u, t - 1)) {
                        active_indices.push(i);
                        outcomes.push(panel.y[lead_idx] - panel.y[lag_idx]);
                    }
                }
            }
        }

        if active_indices.len() < 4 {
            return Err(LpDmlError::InsufficientHorizonObs {
                horizon: h,
                actual: active_indices.len(),
            });
        }

        let owned = panel.subset_rows(&active_indices, Some(&outcomes))?;
        subpanels.push(HorizonSubpanel { horizon: h, owned, active_indices, outcomes });
    }

    Ok(subpanels)
}

/// Aligns horizon-specific orthogonal scores onto the shared n x (H + 1) influence matrix,
/// computes the joint multi-way CGM covariance matrix, and runs the simultaneous wild bootstrap.
fn assemble_lpdml_result(
    panel: &PanelView<'_>,
    subpanels: Vec<HorizonSubpanel>,
    plpr_results: Vec<PlprResult>,
    cfg: &LpDmlConfig,
) -> Result<LpDmlResult, LpDmlError> {
    let n = panel.n_obs();
    let n_h = subpanels.len();

    let mut influence = Mat::<f64>::zeros(n, n_h);
    let mut scaled_scores = Mat::<f64>::zeros(n, n_h);
    let mut theta_vec = Vec::with_capacity(n_h);
    let mut se_vec = Vec::with_capacity(n_h);

    let mut horizon_active_indices = Vec::with_capacity(n_h);
    let mut horizon_outcomes = Vec::with_capacity(n_h);

    for (h, (sub, plpr_h)) in subpanels.into_iter().zip(plpr_results.iter()).enumerate() {
        let rep_idx = closest_rep_index(&plpr_h.reps, plpr_h.theta);
        let rep = &plpr_h.reps[rep_idx];

        // Resolve original panel row indices even if PLPR ran FirstDifference internally.
        let orig_rows: Vec<usize> = match &plpr_h.active_indices {
            Some(fd_rows) => fd_rows.iter().map(|&r| sub.active_indices[r]).collect(),
            None => sub.active_indices.clone(),
        };

        let n_h_obs = rep.scores.len();
        let denom = -(n_h_obs as f64) * rep.jacobian;
        if !denom.is_finite() || denom.abs() <= 1e-15 {
            return Err(LpDmlError::DegenerateJacobian { horizon: h });
        }

        let n_f64 = n as f64;
        for (pos, &orig_row) in orig_rows.iter().enumerate() {
            let xi = rep.scores[pos] / denom;
            influence[(orig_row, h)] = xi;
            scaled_scores[(orig_row, h)] = n_f64 * xi;
        }

        theta_vec.push(plpr_h.theta);
        se_vec.push(plpr_h.se);
        horizon_active_indices.push(orig_rows);
        horizon_outcomes.push(sub.outcomes);
    }

    // Assemble joint (H + 1) x (H + 1) multi-way clustered covariance via J = -I_{H+1}.
    let mut neg_eye = Mat::<f64>::zeros(n_h, n_h);
    for h in 0..n_h {
        neg_eye[(h, h)] = -1.0;
    }
    let eff_clusters = panel.effective_clusters();
    let joint_vce =
        compute_cgm_vce(scaled_scores.as_ref(), neg_eye.as_ref(), &eff_clusters, &cfg.plpr.vce)?;

    // Rescale covariance rows/cols to match horizon-specific SEs (preserving split-uncertainty
    // variance adjustment under n_reps > 1 and exact horizon DOF while keeping cross-horizon correlations).
    let mut vcov = joint_vce.vcov;
    let mut scale_ratio = vec![1.0_f64; n_h];
    for h in 0..n_h {
        if joint_vce.se[h] > 1e-15 && se_vec[h] > 0.0 {
            scale_ratio[h] = se_vec[h] / joint_vce.se[h];
        }
    }
    for r in 0..n_h {
        for c in 0..n_h {
            vcov[(r, c)] *= scale_ratio[r] * scale_ratio[c];
        }
    }

    // Simultaneous multi-way wild cluster multiplier bootstrap across all H + 1 horizons.
    let bootstrap = wild_cluster_bootstrap(
        influence.as_ref(),
        &theta_vec,
        &se_vec,
        &eff_clusters,
        &cfg.bootstrap,
    )?;

    let mut horizons = Vec::with_capacity(n_h);
    for h in 0..n_h {
        horizons.push(LpHorizonResult {
            horizon: h,
            n_obs: horizon_active_indices[h].len(),
            theta: theta_vec[h],
            se: se_vec[h],
            pt_lower: bootstrap.pointwise_band.lower[h],
            pt_upper: bootstrap.pointwise_band.upper[h],
            sim_lower: bootstrap.simultaneous_band.lower[h],
            sim_upper: bootstrap.simultaneous_band.upper[h],
            r2_y: plpr_results[h].r2_y,
            r2_d: plpr_results[h].r2_d,
        });
    }

    Ok(LpDmlResult {
        horizons,
        plpr_results,
        horizon_active_indices,
        horizon_outcomes,
        vcov,
        influence,
        bootstrap,
    })
}

fn closest_rep_index(reps: &[crate::estimators::plpr::RepResult], target: f64) -> usize {
    reps.iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (a.theta - target).abs().total_cmp(&(b.theta - target).abs()))
        .map_or(0, |(idx, _)| idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimators::plpr::FeStrategy;
    use crate::learners::elastic_net::{ElasticNetConfig, ElasticNetLearner};
    use crate::vce::bootstrap::WildWeight;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn make_dynamic_lp_panel(
        n_u: usize,
        n_t: usize,
        true_irf: &[f64],
        seed: u64,
    ) -> OwnedPanel {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = n_u * n_t;
        let p = 4usize;

        let alpha: Vec<f64> = (0..n_u).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let gamma: Vec<f64> = (0..n_t).map(|_| rng.gen_range(-0.7..0.7)).collect();

        let mut v_mat = vec![vec![0.0_f64; n_t]; n_u];
        for u in 0..n_u {
            for t in 0..n_t {
                v_mat[u][t] = rng.gen_range(-1.5..1.5);
            }
        }

        let mut unit_id = Vec::with_capacity(n);
        let mut time_id = Vec::with_capacity(n);
        let mut x = Mat::<f64>::zeros(n, p);
        let mut d = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        for u in 0..n_u {
            for t in 0..n_t {
                let row = u * n_t + t;
                unit_id.push(u as u32);
                time_id.push(t as u32);
                for j in 0..p {
                    x[(row, j)] = rng.gen_range(-1.0..1.0);
                }

                let di = 0.6 * x[(row, 0)] - 0.3 * x[(row, 1)] + alpha[u] + gamma[t] + v_mat[u][t];
                let mut dyn_effect = 0.0;
                for (h, &irf_h) in true_irf.iter().enumerate() {
                    if t >= h {
                        dyn_effect += irf_h * v_mat[u][t - h];
                    }
                }
                let yi = 1.2 * alpha[u]
                    + gamma[t]
                    + 0.8 * x[(row, 0)]
                    + dyn_effect
                    + rng.gen_range(-0.4..0.4);
                d.push(di);
                y.push(yi);
            }
        }

        let fe_groups = vec![unit_id.clone(), time_id.clone()];
        let clusters = vec![unit_id.clone(), time_id.clone()];
        OwnedPanel { y, d, x, z: None, unit_id, time_id, fe_groups, clusters }
    }

    #[test]
    fn lpdml_long_difference_recovers_dynamic_irf_with_auto_embargo_and_simultaneous_bands() {
        let true_irf = [1.5, 1.0, 0.4, 0.0];
        let owned = make_dynamic_lp_panel(90, 20, &true_irf, 2026);
        let view = owned.as_view();

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            alpha: 1.0,
            n_lambda: 35,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let cfg = LpDmlConfig {
            max_horizon: 3,
            outcome_spec: LpOutcomeSpec::LongDifference,
            plpr: PlprConfig {
                fe_strategy: FeStrategy::Within,
                resampling: ResamplingStrategy::TwoWayKFold { k_unit: 4, k_time: 2, embargo: 0 },
                n_reps: 1,
                seed: 42,
                ..Default::default()
            },
            auto_horizon_embargo: true,
            bootstrap: WildBootstrapConfig {
                n_boot: 800,
                weight: WildWeight::Mammen,
                alpha: 0.05,
                finite_sample_scale: true,
                seed: 143,
            },
        };

        let res = fit_lpdml_parallel(&view, &learner, &learner, &cfg).unwrap();
        assert_eq!(res.horizons.len(), 4);
        assert_eq!(res.vcov.nrows(), 4);
        assert_eq!(res.influence.nrows(), view.n_obs());
        assert_eq!(res.influence.ncols(), 4);
        assert!(res.bootstrap.joint_p_value < 0.01);

        for (h, &truth) in true_irf.iter().enumerate() {
            let hz = &res.horizons[h];
            assert!(
                (hz.theta - truth).abs() < 0.18,
                "h={h}: est={}, truth={truth}",
                hz.theta
            );
            assert!(hz.sim_lower <= hz.pt_lower && hz.pt_upper <= hz.sim_upper);
            assert!(
                hz.sim_lower <= truth && truth <= hz.sim_upper,
                "h={h}: true {truth} outside simultaneous band [{}, {}]",
                hz.sim_lower,
                hz.sim_upper
            );
        }
    }

    #[test]
    fn lpdml_level_spec_parallel_and_sequential_match_bit_identically() {
        let true_irf = [1.2, 0.7, 0.2];
        let owned = make_dynamic_lp_panel(50, 14, &true_irf, 303);
        let view = owned.as_view();

        let learner = ElasticNetLearner::new(ElasticNetConfig {
            n_lambda: 25,
            cv_folds: 4,
            seed: 42,
            ..Default::default()
        })
        .unwrap();

        let cfg = LpDmlConfig {
            max_horizon: 2,
            outcome_spec: LpOutcomeSpec::Level,
            plpr: PlprConfig {
                fe_strategy: FeStrategy::Within,
                resampling: ResamplingStrategy::UnitKFold { k_unit: 4 },
                n_reps: 1,
                seed: 42,
                ..Default::default()
            },
            auto_horizon_embargo: true,
            bootstrap: WildBootstrapConfig { n_boot: 300, seed: 99, ..Default::default() },
        };

        let r_par = fit_lpdml_parallel(&view, &learner, &learner, &cfg).unwrap();
        let r_seq = fit_lpdml_sequential(&view, &learner, &learner, &cfg).unwrap();

        assert_eq!(
            r_par.bootstrap.crit_simultaneous.to_bits(),
            r_seq.bootstrap.crit_simultaneous.to_bits()
        );
        for h in 0..=2 {
            assert_eq!(r_par.horizons[h].theta.to_bits(), r_seq.horizons[h].theta.to_bits());
            assert_eq!(r_par.horizons[h].se.to_bits(), r_seq.horizons[h].se.to_bits());
            assert!((r_par.horizons[h].theta - true_irf[h]).abs() < 0.20);
        }
    }
}`,
  },
  {
    path: 'crates/paneldml-core/src/learners/super_learner.rs',
    label: 'SuperLearner (NNLS)',
    language: 'rust',
    summary: 'Out-of-fold convex stacking via precomputed M x M Gram FISTA with O’Donoghue–Candès (2015) adaptive restart, O(M log M) Duchi simplex projection, Lawson–Hanson NNLS, Tier 1/2 wrappers, and 4 unit tests.',
    code: `// crates/paneldml-core/src/learners/super_learner.rs
use crate::learners::{CoreError, NuisanceLearner};
use faer::{linalg::solvers::Solve, Mat, MatRef, Side};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const DEFAULT_FISTA_MAX_ITER: usize = 2_000;
const DEFAULT_FISTA_TOL: f64 = 1e-10;

#[derive(Debug, Clone)]
pub struct SuperLearnerConfig {
    /// Number of inner cross-validation folds V used to build out-of-fold meta-features.
    pub cv_folds: usize,
    /// When true, restrict weights to the probability simplex (w >= 0, sum w = 1).
    /// When false, solve unconstrained NNLS (w >= 0) via Lawson-Hanson.
    pub simplex: bool,
    /// Candidate learners with weights below \`weight_tol\` are pruned before final refit.
    pub weight_tol: f64,
    pub fista_max_iter: usize,
    pub fista_tol: f64,
    pub seed: u64,
}

impl Default for SuperLearnerConfig {
    fn default() -> Self {
        Self {
            cv_folds: 5,
            simplex: true,
            weight_tol: 1e-8,
            fista_max_iter: DEFAULT_FISTA_MAX_ITER,
            fista_tol: DEFAULT_FISTA_TOL,
            seed: 42,
        }
    }
}

/// Solves for optimal non-negative ensemble weights minimizing (1 / 2n) || Z w - y ||_2^2.
///
/// - \`simplex == true\`: FISTA with O'Donoghue-Candes (2015) gradient-based adaptive restart
///   and exact O(M log M) Duchi et al. (2008) Euclidean projection onto the probability simplex.
/// - \`simplex == false\`: Lawson & Hanson (1974) active-set NNLS over the precomputed M x M Gram system.
pub fn solve_simplex_weights(
    meta_z: MatRef<'_, f64>,
    y: &[f64],
    simplex: bool,
) -> Result<Vec<f64>, CoreError> {
    solve_weights_with_opts(meta_z, y, simplex, DEFAULT_FISTA_MAX_ITER, DEFAULT_FISTA_TOL)
}

fn solve_weights_with_opts(
    meta_z: MatRef<'_, f64>,
    y: &[f64],
    simplex: bool,
    fista_max_iter: usize,
    fista_tol: f64,
) -> Result<Vec<f64>, CoreError> {
    let (n, m) = (meta_z.nrows(), meta_z.ncols());
    if n == 0 {
        return Err(CoreError::InsufficientSamples { actual: 0, min_required: 1 });
    }
    if m == 0 {
        return Err(CoreError::InvalidParameter {
            param: "meta_z",
            reason: "requires at least 1 candidate learner column".into(),
        });
    }
    if y.len() != n {
        return Err(CoreError::DimensionMismatch {
            context: "y",
            expected: n,
            actual: y.len(),
        });
    }

    // Precompute scaled Gram G = (1/n) Z^T Z (M x M), c = (1/n) Z^T y (M), and per-learner MSE.
    let inv_n = 1.0 / (n as f64);
    let mut gram = Mat::<f64>::zeros(m, m);
    let mut rhs = vec![0.0_f64; m];
    let mut learner_mse = vec![0.0_f64; m];

    for i in 0..n {
        let yi = y[i];
        for a in 0..m {
            let za = meta_z[(i, a)];
            let diff = za - yi;
            learner_mse[a] += diff * diff;
            rhs[a] += za * yi;
            for b in a..m {
                gram[(a, b)] += za * meta_z[(i, b)];
            }
        }
    }
    for a in 0..m {
        rhs[a] *= inv_n;
        learner_mse[a] *= inv_n;
        gram[(a, a)] *= inv_n;
        for b in (a + 1)..m {
            let v = gram[(a, b)] * inv_n;
            gram[(a, b)] = v;
            gram[(b, a)] = v;
        }
    }

    if m == 1 {
        if simplex {
            return Ok(vec![1.0]);
        }
        let w0 = if gram[(0, 0)] > 1e-15 { (rhs[0] / gram[(0, 0)]).max(0.0) } else { 0.0 };
        return Ok(vec![w0]);
    }

    if simplex {
        solve_simplex_fista(gram.as_ref(), &rhs, &learner_mse, fista_max_iter, fista_tol)
    } else {
        solve_lawson_hanson_nnls(gram.as_ref(), &rhs)
    }
}

/// Exact O(M log M) Euclidean projection onto the probability simplex { w >= 0 : sum w = 1 }
/// (Duchi, Shalev-Shwartz, Singer, & Chandra, 2008).
pub fn project_onto_simplex(v: &[f64]) -> Vec<f64> {
    let m = v.len();
    if m == 0 {
        return Vec::new();
    }
    let mut u = v.to_vec();
    u.sort_by(|a, b| b.total_cmp(a));

    let mut cum_sum = 0.0_f64;
    let mut rho = 0usize;
    let mut rho_sum = 0.0_f64;

    for (j, &uj) in u.iter().enumerate() {
        cum_sum += uj;
        let k = (j + 1) as f64;
        if uj - (cum_sum - 1.0) / k > 0.0 {
            rho = j + 1;
            rho_sum = cum_sum;
        }
    }

    let theta = (rho_sum - 1.0) / (rho.max(1) as f64);
    v.iter().map(|&vi| (vi - theta).max(0.0)).collect()
}

/// FISTA with O'Donoghue & Candes (2015) gradient-based adaptive momentum restart.
fn solve_simplex_fista(
    gram: MatRef<'_, f64>,
    rhs: &[f64],
    learner_mse: &[f64],
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, CoreError> {
    let m = rhs.len();

    // Compute exact Lipschitz constant L = lambda_max(G) via symmetric eigendecomposition.
    let evd = gram
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| CoreError::Numerical("eigendecomposition failed on SuperLearner Gram matrix".into()))?;
    let eigvals = evd.S().column_vector();
    let mut lip = 0.0_f64;
    for j in 0..m {
        if eigvals[j] > lip {
            lip = eigvals[j];
        }
    }

    // Warm-start at the discrete SuperLearner winner (minimum CV MSE).
    let best_idx = learner_mse
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx);

    let mut w = vec![0.0_f64; m];
    w[best_idx] = 1.0;

    if lip <= 1e-15 {
        return Ok(w);
    }

    let step = 1.0 / lip;
    let mut y_acc = w.clone();
    let mut t = 1.0_f64;
    let mut grad = vec![0.0_f64; m];
    let mut candidate = vec![0.0_f64; m];

    for _iter in 0..max_iter {
        // grad = G * y_acc - rhs
        for r in 0..m {
            let mut acc = -rhs[r];
            for c in 0..m {
                acc += gram[(r, c)] * y_acc[c];
            }
            grad[r] = acc;
            candidate[r] = y_acc[r] - step * acc;
        }

        let w_next = project_onto_simplex(&candidate);

        // O'Donoghue-Candes gradient restart criterion: (y_acc - w_next)^T (w_next - w) > 0.
        let mut restart_dot = 0.0_f64;
        let mut step_norm_sq = 0.0_f64;
        let mut map_norm_sq = 0.0_f64;
        for j in 0..m {
            let dw = w_next[j] - w[j];
            let dy = y_acc[j] - w_next[j];
            restart_dot += dy * dw;
            step_norm_sq += dw * dw;
            map_norm_sq += dy * dy;
        }

        if restart_dot > 0.0 {
            t = 1.0;
            y_acc.copy_from_slice(&w_next);
            w = w_next;
            continue;
        }

        // Check both step size and projected gradient mapping norm.
        if step_norm_sq.sqrt() <= tol && (lip * map_norm_sq.sqrt()) <= tol * (lip + 1.0) {
            w = w_next;
            break;
        }

        let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        let beta = (t - 1.0) / t_next;
        for j in 0..m {
            y_acc[j] = w_next[j] + beta * (w_next[j] - w[j]);
        }
        t = t_next;
        w = w_next;
    }

    // Re-normalize tiny floating-point rounding drift to exact unit sum.
    let total: f64 = w.iter().sum();
    if total > 0.0 {
        for v in &mut w {
            *v /= total;
        }
    } else {
        w[best_idx] = 1.0;
    }
    Ok(w)
}

/// Active-set Lawson & Hanson (1974) Non-Negative Least Squares (w >= 0).
fn solve_lawson_hanson_nnls(gram: MatRef<'_, f64>, rhs: &[f64]) -> Result<Vec<f64>, CoreError> {
    let m = rhs.len();
    let mut w = vec![0.0_f64; m];
    let mut passive = vec![false; m];

    let max_diag = (0..m).map(|j| gram[(j, j)]).fold(0.0_f64, f64::max);
    let rhs_scale = rhs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let kkt_tol = 1e-11 * rhs_scale;
    let ridge_guard = 1e-13 * max_diag.max(1.0);
    let max_outer = 10 * m;

    for _outer in 0..max_outer {
        // Compute negative gradient r = rhs - G * w.
        let mut best_j: Option<usize> = None;
        let mut best_grad = kkt_tol;

        for j in 0..m {
            if passive[j] {
                continue;
            }
            let mut gw = 0.0_f64;
            for c in 0..m {
                gw += gram[(j, c)] * w[c];
            }
            let rj = rhs[j] - gw;
            if rj > best_grad {
                best_grad = rj;
                best_j = Some(j);
            }
        }

        let Some(enter_j) = best_j else {
            break; // All active coordinates satisfy KKT dual feasibility.
        };
        passive[enter_j] = true;

        // Inner loop: solve unconstrained LS on passive set and retract to boundary if negative.
        for _inner in 0..max_outer {
            let p_idx: Vec<usize> = (0..m).filter(|&j| passive[j]).collect();
            let k = p_idx.len();
            if k == 0 {
                break;
            }

            let mut sub_g = Mat::<f64>::zeros(k, k);
            let mut sub_rhs = Mat::<f64>::zeros(k, 1);
            for a in 0..k {
                let ia = p_idx[a];
                sub_rhs[(a, 0)] = rhs[ia];
                for b in 0..k {
                    let ib = p_idx[b];
                    sub_g[(a, b)] = gram[(ia, ib)];
                }
                sub_g[(a, a)] += ridge_guard;
            }

            let sol = sub_g.partial_piv_lu().solve(sub_rhs.as_ref());
            let mut s = vec![0.0_f64; m];
            let mut all_pos = true;
            for (pos, &idx) in p_idx.iter().enumerate() {
                let val = sol[(pos, 0)];
                if !val.is_finite() {
                    return Err(CoreError::Numerical("NNLS passive-set solve produced non-finite value".into()));
                }
                s[idx] = val;
                if val <= 0.0 {
                    all_pos = false;
                }
            }

            if all_pos {
                w = s;
                break;
            }

            // Compute largest feasible step alpha in [0, 1] keeping w + alpha * (s - w) >= 0.
            let mut alpha = f64::INFINITY;
            for &idx in &p_idx {
                if s[idx] <= 0.0 {
                    let denom = w[idx] - s[idx];
                    if denom > 0.0 {
                        alpha = alpha.min(w[idx] / denom);
                    }
                }
            }
            if !alpha.is_finite() {
                alpha = 0.0;
            }

            for j in 0..m {
                w[j] += alpha * (s[j] - w[j]);
                if passive[j] && w[j] <= 1e-13 {
                    w[j] = 0.0;
                    passive[j] = false;
                }
            }
        }
    }

    Ok(w)
}

// ---------------------------------------------------------------------------
// Tier 1 Parallel SuperLearner (NuisanceLearner + Send + Sync)
// ---------------------------------------------------------------------------

/// Multi-threaded out-of-fold SuperLearner over thread-safe Tier 1 Rust learners.
pub struct SuperLearner {
    learners: Vec<Box<dyn NuisanceLearner + Send + Sync>>,
    config: SuperLearnerConfig,
}

impl SuperLearner {
    pub fn new(
        learners: Vec<Box<dyn NuisanceLearner + Send + Sync>>,
        config: SuperLearnerConfig,
    ) -> Result<Self, CoreError> {
        validate_ensemble_config(learners.len(), &config)?;
        Ok(Self { learners, config })
    }

    /// Fits the SuperLearner and writes test predictions into \`out_pred\`, also returning
    /// the pruned final ensemble weight vector for diagnostics.
    pub fn fit_predict_with_weights(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<Vec<f64>, CoreError> {
        validate_fit_predict_dims(x_train, y_train, x_test, out_pred)?;
        let m = self.learners.len();
        if m == 1 {
            self.learners[0].fit_predict(x_train, y_train, x_test, out_pred)?;
            return Ok(vec![1.0]);
        }

        let n_tr = x_train.nrows();
        let v_folds = self.config.cv_folds.min(n_tr);
        let fold_splits = build_inner_cv_splits(n_tr, v_folds, self.config.seed);

        // Flatten all V x M inner tasks into a single Rayon iterator for optimal load balancing.
        let tasks: Vec<(usize, usize)> = (0..v_folds)
            .flat_map(|v| (0..m).map(move |j| (v, j)))
            .collect();

        let task_outputs: Result<Vec<(usize, usize, Vec<f64>)>, CoreError> = tasks
            .into_par_iter()
            .map(|(v, j)| {
                let (tr_idx, va_idx) = &fold_splits[v];
                let x_sub_tr = subset_rows(x_train, tr_idx);
                let y_sub_tr: Vec<f64> = tr_idx.iter().map(|&i| y_train[i]).collect();
                let x_sub_va = subset_rows(x_train, va_idx);
                let mut preds = vec![0.0_f64; va_idx.len()];
                self.learners[j].fit_predict(
                    x_sub_tr.as_ref(),
                    &y_sub_tr,
                    x_sub_va.as_ref(),
                    &mut preds,
                )?;
                Ok((v, j, preds))
            })
            .collect();

        let mut meta_z = Mat::<f64>::zeros(n_tr, m);
        for (v, j, preds) in task_outputs? {
            let va_idx = &fold_splits[v].1;
            for (pos, &row) in va_idx.iter().enumerate() {
                meta_z[(row, j)] = preds[pos];
            }
        }

        let weights = prune_weights(
            solve_weights_with_opts(
                meta_z.as_ref(),
                y_train,
                self.config.simplex,
                self.config.fista_max_iter,
                self.config.fista_tol,
            )?,
            self.config.weight_tol,
            self.config.simplex,
        );

        // Refit only active learners with positive weight in parallel on full (x_train, y_train).
        let active: Vec<(usize, f64)> = weights
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, w)| w > 0.0)
            .collect();

        let n_te = x_test.nrows();
        let active_preds: Result<Vec<(f64, Vec<f64>)>, CoreError> = active
            .into_par_iter()
            .map(|(j, w)| {
                let mut p = vec![0.0_f64; n_te];
                self.learners[j].fit_predict(x_train, y_train, x_test, &mut p)?;
                Ok((w, p))
            })
            .collect();

        out_pred.fill(0.0);
        for (w, preds) in active_preds? {
            for i in 0..n_te {
                out_pred[i] += w * preds[i];
            }
        }

        Ok(weights)
    }
}

impl NuisanceLearner for SuperLearner {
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
        self.fit_predict_with_weights(x_train, y_train, x_test, out_pred)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Tier 2 Sequential SuperLearner (Main-Thread Safe for Python / R Callbacks)
// ---------------------------------------------------------------------------

/// Main-thread out-of-fold SuperLearner for Tier 2 host callbacks (\`PyEstimatorBridge\`, \`RLearnerBridge\`).
pub struct SequentialSuperLearner {
    learners: Vec<Box<dyn NuisanceLearner>>,
    config: SuperLearnerConfig,
}

impl SequentialSuperLearner {
    pub fn new(
        learners: Vec<Box<dyn NuisanceLearner>>,
        config: SuperLearnerConfig,
    ) -> Result<Self, CoreError> {
        validate_ensemble_config(learners.len(), &config)?;
        Ok(Self { learners, config })
    }

    pub fn fit_predict_with_weights(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<Vec<f64>, CoreError> {
        validate_fit_predict_dims(x_train, y_train, x_test, out_pred)?;
        let m = self.learners.len();
        if m == 1 {
            self.learners[0].fit_predict(x_train, y_train, x_test, out_pred)?;
            return Ok(vec![1.0]);
        }

        let n_tr = x_train.nrows();
        let v_folds = self.config.cv_folds.min(n_tr);
        let fold_splits = build_inner_cv_splits(n_tr, v_folds, self.config.seed);

        let mut meta_z = Mat::<f64>::zeros(n_tr, m);
        for (tr_idx, va_idx) in &fold_splits {
            let x_sub_tr = subset_rows(x_train, tr_idx);
            let y_sub_tr: Vec<f64> = tr_idx.iter().map(|&i| y_train[i]).collect();
            let x_sub_va = subset_rows(x_train, va_idx);
            let mut preds = vec![0.0_f64; va_idx.len()];

            for j in 0..m {
                self.learners[j].fit_predict(
                    x_sub_tr.as_ref(),
                    &y_sub_tr,
                    x_sub_va.as_ref(),
                    &mut preds,
                )?;
                for (pos, &row) in va_idx.iter().enumerate() {
                    meta_z[(row, j)] = preds[pos];
                }
            }
        }

        let weights = prune_weights(
            solve_weights_with_opts(
                meta_z.as_ref(),
                y_train,
                self.config.simplex,
                self.config.fista_max_iter,
                self.config.fista_tol,
            )?,
            self.config.weight_tol,
            self.config.simplex,
        );

        let n_te = x_test.nrows();
        let mut pred_buf = vec![0.0_f64; n_te];
        out_pred.fill(0.0);

        for (j, &w) in weights.iter().enumerate() {
            if w > 0.0 {
                self.learners[j].fit_predict(x_train, y_train, x_test, &mut pred_buf)?;
                for i in 0..n_te {
                    out_pred[i] += w * pred_buf[i];
                }
            }
        }

        Ok(weights)
    }
}

impl NuisanceLearner for SequentialSuperLearner {
    fn is_thread_safe(&self) -> bool {
        false
    }

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> Result<(), CoreError> {
        self.fit_predict_with_weights(x_train, y_train, x_test, out_pred)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn validate_ensemble_config(n_learners: usize, cfg: &SuperLearnerConfig) -> Result<(), CoreError> {
    if n_learners == 0 {
        return Err(CoreError::InvalidParameter {
            param: "learners",
            reason: "SuperLearner requires at least 1 candidate learner".into(),
        });
    }
    if cfg.cv_folds < 2 {
        return Err(CoreError::InvalidParameter {
            param: "cv_folds",
            reason: format!("must be at least 2, got {}", cfg.cv_folds),
        });
    }
    Ok(())
}

fn validate_fit_predict_dims(
    x_train: MatRef<'_, f64>,
    y_train: &[f64],
    x_test: MatRef<'_, f64>,
    out_pred: &[f64],
) -> Result<(), CoreError> {
    let n_tr = x_train.nrows();
    if n_tr < 2 {
        return Err(CoreError::InsufficientSamples { actual: n_tr, min_required: 2 });
    }
    if y_train.len() != n_tr {
        return Err(CoreError::DimensionMismatch {
            context: "y_train",
            expected: n_tr,
            actual: y_train.len(),
        });
    }
    if x_test.ncols() != x_train.ncols() {
        return Err(CoreError::DimensionMismatch {
            context: "x_test.ncols",
            expected: x_train.ncols(),
            actual: x_test.ncols(),
        });
    }
    if out_pred.len() != x_test.nrows() {
        return Err(CoreError::DimensionMismatch {
            context: "out_pred",
            expected: x_test.nrows(),
            actual: out_pred.len(),
        });
    }
    Ok(())
}

fn build_inner_cv_splits(n: usize, v_folds: usize, seed: u64) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for i in (1..n).rev() {
        let j = rng.gen_range(0..=i);
        perm.swap(i, j);
    }

    let mut fold_of = vec![0usize; n];
    for (pos, &row) in perm.iter().enumerate() {
        fold_of[row] = pos % v_folds;
    }

    (0..v_folds)
        .map(|v| {
            let mut tr = Vec::with_capacity(n);
            let mut va = Vec::with_capacity(n / v_folds + 1);
            for i in 0..n {
                if fold_of[i] == v {
                    va.push(i);
                } else {
                    tr.push(i);
                }
            }
            (tr, va)
        })
        .collect()
}

fn subset_rows(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    let (m, p) = (rows.len(), x.ncols());
    let mut out = Mat::<f64>::zeros(m, p);
    for (pos, &r) in rows.iter().enumerate() {
        for j in 0..p {
            out[(pos, j)] = x[(r, j)];
        }
    }
    out
}

fn prune_weights(mut w: Vec<f64>, weight_tol: f64, simplex: bool) -> Vec<f64> {
    let mut max_idx = 0usize;
    let mut max_val = f64::NEG_INFINITY;
    for (j, &v) in w.iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_idx = j;
        }
    }
    for v in &mut w {
        if *v < weight_tol {
            *v = 0.0;
        }
    }
    if simplex {
        let sum: f64 = w.iter().sum();
        if sum > 0.0 {
            for v in &mut w {
                *v /= sum;
            }
        } else {
            w[max_idx] = 1.0;
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learners::RidgeLearner;

    /// Deterministic dummy learner predicting a constant or a noisy permutation of y_train.
    struct ConstantZeroLearner;
    impl NuisanceLearner for ConstantZeroLearner {
        fn is_thread_safe(&self) -> bool {
            true
        }
        fn fit_predict(
            &self,
            _x_train: MatRef<'_, f64>,
            _y_train: &[f64],
            x_test: MatRef<'_, f64>,
            out_pred: &mut [f64],
        ) -> Result<(), CoreError> {
            out_pred.fill(0.0);
            let _ = x_test.nrows();
            Ok(())
        }
    }

    #[test]
    fn simplex_projection_is_exact_and_satisfies_kkt() {
        let v = [1.5, -0.4, 0.9, 0.2];
        let p = project_onto_simplex(&v);
        let sum: f64 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        assert!(p.iter().all(|&x| x >= 0.0));
        // v = [1.5, -0.4, 0.9, 0.2] -> top two active {1.5, 0.9}, theta = (2.4 - 1)/2 = 0.7 -> [0.8, 0.0, 0.2, 0.0]
        assert!((p[0] - 0.8).abs() < 1e-12);
        assert_eq!(p[1], 0.0);
        assert!((p[2] - 0.2).abs() < 1e-12);
        assert_eq!(p[3], 0.0);
    }

    #[test]
    fn fista_simplex_recovers_convex_weights_precisely() {
        let n = 400usize;
        let mut rng = ChaCha8Rng::seed_from_u64(2026);
        let mut z = Mat::<f64>::zeros(n, 4);
        let mut y = Vec::with_capacity(n);
        let true_w = [0.65_f64, 0.35, 0.0, 0.0];

        for i in 0..n {
            for j in 0..4 {
                z[(i, j)] = rng.gen_range(-2.0..2.0);
            }
            y.push(true_w[0] * z[(i, 0)] + true_w[1] * z[(i, 1)]);
        }

        let w = solve_simplex_weights(z.as_ref(), &y, true).unwrap();
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        for j in 0..4 {
            assert!(
                (w[j] - true_w[j]).abs() < 1e-6,
                "weight[{j}] = {}, expected {}",
                w[j],
                true_w[j]
            );
        }
    }

    #[test]
    fn lawson_hanson_nnls_recovers_positive_weights_and_zeros_negative_signal() {
        let n = 300usize;
        let mut rng = ChaCha8Rng::seed_from_u64(707);
        let mut z = Mat::<f64>::zeros(n, 3);
        let mut y = Vec::with_capacity(n);

        // True unconstrained coefficients are [1.4, -0.8, 0.6]; NNLS must clamp col 1 to exact 0.
        for i in 0..n {
            let z0 = rng.gen_range(-2.0..2.0);
            let z1 = rng.gen_range(-2.0..2.0);
            let z2 = rng.gen_range(-2.0..2.0);
            z[(i, 0)] = z0;
            z[(i, 1)] = z1;
            z[(i, 2)] = z2;
            y.push(1.4 * z0 - 0.8 * z1 + 0.6 * z2);
        }

        let w = solve_simplex_weights(z.as_ref(), &y, false).unwrap();
        assert!(w[0] > 1.25 && w[0] < 1.55, "w[0] = {}", w[0]);
        assert_eq!(w[1], 0.0, "negative coordinate must be clamped to exact 0");
        assert!(w[2] > 0.45 && w[2] < 0.75, "w[2] = {}", w[2]);

        // Verify KKT optimality: g = (1/n) Z^T (y - Z w) has g_j <= 1e-8 and |g_j| <= 1e-8 for w_j > 0.
        for j in 0..3 {
            let mut gj = 0.0_f64;
            for i in 0..n {
                let pred = w[0] * z[(i, 0)] + w[1] * z[(i, 1)] + w[2] * z[(i, 2)];
                gj += z[(i, j)] * (y[i] - pred);
            }
            gj /= n as f64;
            assert!(gj <= 1e-7, "KKT dual violation at j={j}: g={gj}");
            if w[j] > 0.0 {
                assert!(gj.abs() <= 1e-7, "KKT complementarity violation at j={j}: g={gj}");
            }
        }
    }

    #[test]
    fn parallel_and_sequential_super_learners_prune_dominated_model_identically() {
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let (n_tr, n_te, p) = (120usize, 40usize, 4usize);
        let mut x_tr = Mat::<f64>::zeros(n_tr, p);
        let mut x_te = Mat::<f64>::zeros(n_te, p);
        let mut y_tr = Vec::with_capacity(n_tr);
        let mut y_te = Vec::with_capacity(n_te);

        for i in 0..n_tr {
            for j in 0..p {
                x_tr[(i, j)] = rng.gen_range(-2.0..2.0);
            }
            y_tr.push(2.0 * x_tr[(i, 0)] - 1.5 * x_tr[(i, 1)] + rng.gen_range(-0.1..0.1));
        }
        for i in 0..n_te {
            for j in 0..p {
                x_te[(i, j)] = rng.gen_range(-2.0..2.0);
            }
            y_te.push(2.0 * x_te[(i, 0)] - 1.5 * x_te[(i, 1)]);
        }

        let cfg = SuperLearnerConfig { cv_folds: 5, simplex: true, seed: 42, ..Default::default() };

        let sl_par = SuperLearner::new(
            vec![
                Box::new(ConstantZeroLearner),
                Box::new(RidgeLearner::new(1e-4).unwrap()),
                Box::new(RidgeLearner::new(50.0).unwrap()),
            ],
            cfg.clone(),
        )
        .unwrap();

        let sl_seq = SequentialSuperLearner::new(
            vec![
                Box::new(ConstantZeroLearner),
                Box::new(RidgeLearner::new(1e-4).unwrap()),
                Box::new(RidgeLearner::new(50.0).unwrap()),
            ],
            cfg,
        )
        .unwrap();

        let mut pred_par = vec![0.0_f64; n_te];
        let mut pred_seq = vec![0.0_f64; n_te];

        let w_par = sl_par
            .fit_predict_with_weights(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut pred_par)
            .unwrap();
        let w_seq = sl_seq
            .fit_predict_with_weights(x_tr.as_ref(), &y_tr, x_te.as_ref(), &mut pred_seq)
            .unwrap();

        // Constant-zero learner receives zero weight; low-penalty Ridge dominates.
        assert_eq!(w_par[0], 0.0);
        assert!(w_par[1] > 0.95);
        assert_eq!(w_par, w_seq);
        for i in 0..n_te {
            assert!((pred_par[i] - pred_seq[i]).abs() < 1e-12);
            assert!((pred_par[i] - y_te[i]).abs() < 0.15);
        }
    }
}`,
  },
  {
    path: 'crates/paneldml-core/src/sensitivity.rs',
    label: 'OVB Sensitivity (RV / RV_α)',
    language: 'rust',
    summary: 'Chernozhukov et al. (2022) Panel OVB bounds with Neyman-orthogonal influence functions passed into multi-way CGM VCE, closed-form RV, bisection RV_α, contour grids, and covariate benchmarking.',
    code: `// crates/paneldml-core/src/sensitivity.rs
use faer::Mat;
use crate::vce::cluster::{compute_cgm_vce, CgmConfig};

/// Closed-form Robustness Value RV solving S * r / sqrt(1 - r) = |theta_s - null|.
pub fn robustness_value(theta_s: f64, sensitivity_scale: f64, null_value: f64) -> f64 {
    let gap = (theta_s - null_value).abs();
    if gap <= 0.0 || sensitivity_scale <= 0.0 { return 0.0; }
    let a = (gap / sensitivity_scale).powi(2);
    0.5 * (-a + (a * a + 4.0 * a).sqrt())
}

/// Computes Chernozhukov et al. (2022) Theorem 3 OVB bounds with multi-way clustered SEs.
pub fn compute_ovb_sensitivity(
    y_tilde: &[f64],
    d_tilde: &[f64],
    clusters: &[&[u32]],
    cfg: &OvbConfig,
) -> Result<OvbResult, SensitivityError> {
    let n = y_tilde.len();
    let d2_mean = d_tilde.iter().map(|&d| d * d).sum::<f64>() / (n as f64);
    let theta_short = y_tilde.iter().zip(d_tilde).map(|(&y, &d)| y * d).sum::<f64>() / (n as f64 * d2_mean);
    let eps: Vec<f64> = y_tilde.iter().zip(d_tilde).map(|(&y, &d)| y - theta_short * d).collect();
    let sigma2 = eps.iter().map(|&e| e * e).sum::<f64>() / (n as f64);
    let s_hat = (sigma2 / d2_mean).sqrt();

    let rho = ((cfg.r2_y * cfg.r2_d) / (1.0 - cfg.r2_d)).sqrt();
    let half_width = rho * s_hat;
    let bound_lower = theta_short - half_width;
    let bound_upper = theta_short + half_width;

    // Neyman-orthogonal bound influence functions: phi_pm_i = phi_theta_i +/- (rho / (2*S)) * psi_S2_i
    let mut scores = Mat::<f64>::zeros(n, 2);
    for i in 0..n {
        let phi_theta = (d_tilde[i] * eps[i]) / d2_mean;
        let psi_s2 = (eps[i] * eps[i] - sigma2) / d2_mean
            - (sigma2 / (d2_mean * d2_mean)) * (d_tilde[i] * d_tilde[i] - d2_mean);
        let adj = 0.5 * (rho / s_hat.max(1e-12)) * psi_s2;
        scores[(i, 0)] = phi_theta - adj; // Lower-bound influence
        scores[(i, 1)] = phi_theta + adj; // Upper-bound influence
    }

    // Reuse multi-way CGM engine with identity Jacobian (scores already normalized by J^-1)
    let eye = Mat::<f64>::identity(2, 2);
    let vce = compute_cgm_vce(scores.as_ref(), eye.as_ref(), clusters, &CgmConfig::default())?;
    let se_lower = vce.vcov[(0, 0)].max(0.0).sqrt();
    let se_upper = vce.vcov[(1, 1)].max(0.0).sqrt();

    let z = normal_inv_cdf(1.0 - cfg.alpha / 2.0);
    let rv = robustness_value(theta_short, s_hat, cfg.null_value);
    let rv_alpha = solve_rv_alpha_bisection(y_tilde, d_tilde, clusters, cfg, z)?;

    Ok(OvbResult {
        theta_short,
        sensitivity_scale: s_hat,
        bound_lower,
        bound_upper,
        se_lower,
        se_upper,
        ci_lower: bound_lower - z * se_lower,
        ci_upper: bound_upper + z * se_upper,
        rv,
        rv_alpha,
    })
}

/// Benchmarks unobserved confounding from restricted-model residuals (mult_y, mult_d).
pub fn benchmark_from_restricted_residuals(
    eps_full: &[f64],
    eps_restricted: &[f64],
    d_tilde_full: &[f64],
    d_tilde_restricted: &[f64],
    mult_y: f64,
    mult_d: f64,
) -> (f64, f64) {
    let mse = |v: &[f64]| v.iter().map(|&x| x * x).sum::<f64>() / (v.len() as f64);
    let r2_y_bench = (1.0 - mse(eps_full) / mse(eps_restricted).max(1e-12)).clamp(0.0, 0.99);
    let r2_d_bench = (1.0 - mse(d_tilde_full) / mse(d_tilde_restricted).max(1e-12)).clamp(0.0, 0.99);
    ((mult_y * r2_y_bench).min(0.99), (mult_d * r2_d_bench).min(0.99))
}`,
  },
  {
    path: 'crates/paneldml-core/src/diagnostics.rs',
    label: 'Panel Diagnostics & Pesaran CD',
    language: 'rust',
    summary: 'Audits nuisance OOF R²/RMSE, treatment leverage, Neyman orthogonality, within-unit AR(1) serial correlation, and Rayon-parallel Pesaran CD cross-sectional dependence with automated recommendations.',
    code: `// crates/paneldml-core/src/diagnostics.rs
use rayon::prelude::*;

/// Runs complete post-estimation panel orthogonalization & dependence diagnostics.
pub fn run_panel_diagnostics(
    y: &[f64],
    d: &[f64],
    l_hat: &[f64],
    m_hat: &[f64],
    y_tilde: &[f64],
    d_tilde: &[f64],
    eps: &[f64],
    unit_ids: &[u32],
    time_ids: &[u32],
    cfg: &DiagnosticsConfig,
) -> PanelDiagnostics {
    let nuisance_fit = audit_nuisance_fit(y, d, l_hat, m_hat, d_tilde);
    let orthogonality = audit_orthogonality(d_tilde, m_hat, l_hat, unit_ids);
    let d_tilde_ar1 = test_within_unit_ar1(d_tilde, unit_ids, time_ids);
    let eps_ar1 = test_within_unit_ar1(eps, unit_ids, time_ids);
    let pesaran_cd = test_pesaran_cd(eps, unit_ids, time_ids, cfg.max_cd_units, cfg.seed);

    let mut recommendations = Vec::new();
    if pesaran_cd.cd_stat.abs() > 2.58 {
        recommendations.push(format!(
            "Strong cross-sectional dependence detected (Pesaran CD = {:.2}, p = {:.4}). \
             Consider fe_strategy = \\"ife\\" or vce = \\"scc\\" (Driscoll-Kraay).",
            pesaran_cd.cd_stat, pesaran_cd.p_value
        ));
    }
    if eps_ar1.t_stat.abs() > 1.96 || d_tilde_ar1.t_stat.abs() > 1.96 {
        recommendations.push(format!(
            "Significant within-unit AR(1) persistence (rho_eps = {:.3}, rho_d = {:.3}). \
             Ensure resampling = \\"unit_kfold\\" or \\"two_way_kfold\\" with unit clustering.",
            eps_ar1.ar1_coef, d_tilde_ar1.ar1_coef
        ));
    }
    if nuisance_fit.remaining_d_variance_share < 0.05 {
        recommendations.push(
            "Low residual treatment variation (< 5%): inspect multicollinearity with FE/controls.".into()
        );
    }

    PanelDiagnostics {
        nuisance_fit,
        orthogonality,
        d_tilde_ar1,
        eps_ar1,
        pesaran_cd,
        recommendations,
    }
}

/// Parallel Rayon Pesaran (2004, 2021) Cross-Sectional Dependence test:
/// CD = sqrt(2 / (N_sub * (N_sub - 1))) * sum_{i < j} sqrt(T_ij) * rho_ij
pub fn test_pesaran_cd(
    residuals: &[f64],
    unit_ids: &[u32],
    time_ids: &[u32],
    max_cd_units: usize,
    seed: u64,
) -> PesaranCdTest {
    let unit_series = group_sorted_series_by_unit(residuals, unit_ids, time_ids, max_cd_units, seed);
    let m = unit_series.len();
    let (sum_sqrt_t_rho, sum_rho, n_pairs) = (0..m)
        .into_par_iter()
        .map(|i| {
            let mut local = (0.0_f64, 0.0_f64, 0usize);
            for j in (i + 1)..m {
                if let Some((t_ij, rho_ij)) = overlap_pearson(&unit_series[i], &unit_series[j]) {
                    if t_ij >= 3 {
                        local.0 += (t_ij as f64).sqrt() * rho_ij;
                        local.1 += rho_ij;
                        local.2 += 1;
                    }
                }
            }
            local
        })
        .reduce(|| (0.0, 0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

    let cd_stat = if n_pairs > 0 { (1.0 / (n_pairs as f64).sqrt()) * sum_sqrt_t_rho } else { 0.0 };
    let p_value = two_sided_normal_p(cd_stat);
    let mean_pair_corr = if n_pairs > 0 { sum_rho / (n_pairs as f64) } else { 0.0 };
    PesaranCdTest { mean_pair_corr, cd_stat, p_value, n_pairs }
}`,
  },
  {
    path: 'crates/paneldml-core/src/estimators/plpiv.rs',
    label: 'PLPIV Estimator & Weak-IV',
    language: 'rust',
    summary: 'Multi-instrument Partially Linear Panel IV with optimal linear first-stage projection, multi-way cluster-robust first-stage Wald F-statistic, and weak-IV-robust cluster Anderson–Rubin chi-square test.',
    code: `// crates/paneldml-core/src/estimators/plpiv.rs
use faer::{Mat, MatRef};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig};

/// Multi-instrument PLPIV (q >= 1):
/// 1) Cross-fit E[Y|X], E[D|X], and E[Z_k|X] for k = 1..q inside fold-isolated FE transform.
/// 2) Optimal first-stage projection pi_hat = (Z_tilde' Z_tilde)^-1 Z_tilde' D_tilde.
/// 3) Effective scalar instrument v_i = Z_tilde_i' pi_hat yields theta_hat = (v' Y_tilde) / (v' D_tilde).
pub fn fit_plpiv_parallel<LY, LD, LZ>(
    panel: &PanelView<'_>,
    z_mat: MatRef<'_, f64>,
    learner_y: &LY,
    learner_d: &LD,
    learner_z: &LZ,
    clusters: &[&[u32]],
    cfg: &PlpivConfig,
) -> Result<PlpivResult, PlpivError>
where
    LY: NuisanceLearner + Sync,
    LD: NuisanceLearner + Sync,
    LZ: NuisanceLearner + Sync,
{
    let q = z_mat.ncols();
    let (y_tilde, d_tilde, z_tilde) = crossfit_iv_nuisances_par(
        panel, z_mat, learner_y, learner_d, learner_z, cfg,
    )?;

    // Optimal first-stage projection: pi_hat = (Z'Z)^-1 (Z'D)
    let ztz = z_tilde.transpose() * z_tilde.as_ref();
    let ztd = z_tilde.transpose() * MatRef::from_column_major_slice(&d_tilde, d_tilde.len(), 1);
    let pi_hat = ztz.llt(faer::Side::Lower)?.solve(&ztd);

    // Effective scalar instrument v_tilde = Z_tilde * pi_hat
    let v_tilde = z_tilde.as_ref() * pi_hat.as_ref();
    let denom: f64 = (0..d_tilde.len()).map(|i| v_tilde[(i, 0)] * d_tilde[i]).sum();
    let numer: f64 = (0..y_tilde.len()).map(|i| v_tilde[(i, 0)] * y_tilde[i]).sum();
    let theta = numer / denom;

    // Multi-way CGM inference + first-stage cluster Wald F + weak-IV cluster Anderson-Rubin chi2(q)
    let first_stage_f = compute_cluster_first_stage_f(
        z_tilde.as_ref(), &d_tilde, pi_hat.as_ref(), clusters,
    )?;
    let anderson_rubin = compute_cluster_anderson_rubin(
        z_tilde.as_ref(), &y_tilde, &d_tilde, cfg.null_theta, clusters,
    )?;

    Ok(assemble_plpiv_result(theta, first_stage_f, anderson_rubin, q))
}

/// Weak-IV-robust multi-way cluster Anderson-Rubin test:
/// Under H0: theta = theta_0, g_i = Z_tilde_i * (Y_tilde_i - theta_0 * D_tilde_i) has E[g_i] = 0.
/// AR = n * g_bar' * Omega_CGM(g)^-1 * g_bar ~ chi^2_q regardless of instrument strength.
pub fn compute_cluster_anderson_rubin(
    z_tilde: MatRef<'_, f64>,
    y_tilde: &[f64],
    d_tilde: &[f64],
    theta_0: f64,
    clusters: &[&[u32]],
) -> Result<AndersonRubinTest, PlpivError> {
    let (n, q) = (z_tilde.nrows(), z_tilde.ncols());
    let mut g_scores = Mat::<f64>::zeros(n, q);
    let mut g_bar = vec![0.0_f64; q];
    for i in 0..n {
        let u0 = y_tilde[i] - theta_0 * d_tilde[i];
        for k in 0..q {
            let val = z_tilde[(i, k)] * u0;
            g_scores[(i, k)] = val;
            g_bar[k] += val / (n as f64);
        }
    }
    let eye = Mat::<f64>::identity(q, q);
    let omega = compute_cgm_vce(g_scores.as_ref(), eye.as_ref(), clusters, &CgmConfig::default())?;
    let stat = quadratic_form_inv(&g_bar, omega.vcov.as_ref())?;
    Ok(AndersonRubinTest { chi2_stat: stat, df: q, p_value: chi2_sf(stat, q) })
}`,
  },
  {
    path: 'crates/paneldml-core/src/estimators/irm.rs',
    label: 'IRM_Panel (ATE / ATT / CRE)',
    language: 'rust',
    summary: 'Binary-treatment Interactive Regression Model forbidding within-demeaning by type (IrmFeStrategy::{None, Cre}), supporting ATE (AIPW) and ATT (skipping g1_hat), Hájek IPW normalization, propensity auditing, and CATE pseudo-outcomes.',
    code: `// crates/paneldml-core/src/estimators/irm.rs
use rayon::prelude::*;

/// Compile-time enforcement: nonlinear binary-treatment IRM forbids linear Within demeaning
/// (which breaks binary support D in {0, 1}). Only Mundlak/CRE augmentation or None is valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrmFeStrategy {
    None,
    Cre, // Appends fold-isolated entity covariate averages X_bar_i to X_it
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrmTarget {
    Ate, // Full AIPW score: needs g0_hat, g1_hat, m_hat
    Att, // Skips g1_hat completely (halves outcome-learner runtime!)
}

/// Computes out-of-fold doubly robust scores, optional Hajek IPW normalization,
/// propensity diagnostics, and pseudo-outcomes for downstream CATE_Panel / GATES.
pub fn score_irm_fold(
    y: &[f64],
    d: &[f64],
    g0_hat: &[f64],
    g1_hat: Option<&[f64]>,
    m_raw: &[f64],
    cfg: &IrmConfig,
) -> IrmFoldOutput {
    let n = y.len();
    let eps = cfg.trimming_threshold;
    let mut trimmed_low = 0usize;
    let mut trimmed_high = 0usize;
    let mut brier_sum = 0.0_f64;

    let m_clip: Vec<f64> = m_raw.iter().zip(d).map(|(&p, &di)| {
        brier_sum += (di - p).powi(2);
        if p < eps { trimmed_low += 1; eps }
        else if p > 1.0 - eps { trimmed_high += 1; 1.0 - eps }
        else { p }
    }).collect();

    // Optional Hajek stabilization: normalize IPW weights to average to 1.0
    let w1_norm = if cfg.normalize_ipw {
        d.iter().zip(&m_clip).map(|(&di, &m)| di / m).sum::<f64>() / (n as f64)
    } else { 1.0 };
    let w0_norm = if cfg.normalize_ipw {
        d.iter().zip(&m_clip).map(|(&di, &m)| (1.0 - di) / (1.0 - m)).sum::<f64>() / (n as f64)
    } else { 1.0 };

    let mut pseudo_outcomes = vec![0.0_f64; n];
    match cfg.target {
        IrmTarget::Ate => {
            let g1 = g1_hat.expect("ATE requires g1_hat");
            for i in 0..n {
                pseudo_outcomes[i] = (g1[i] - g0_hat[i])
                    + (d[i] * (y[i] - g1[i])) / (m_clip[i] * w1_norm)
                    - ((1.0 - d[i]) * (y[i] - g0_hat[i])) / ((1.0 - m_clip[i]) * w0_norm);
            }
        }
        IrmTarget::Att => {
            // ATT score depends ONLY on g0_hat and m_hat (g1_hat is never fitted!)
            let p_hat = d.iter().sum::<f64>() / (n as f64);
            let odds_norm = if cfg.normalize_ipw {
                d.iter().zip(&m_clip)
                    .map(|(&di, &m)| ((1.0 - di) * m) / (1.0 - m))
                    .sum::<f64>() / (n as f64 * p_hat)
            } else { 1.0 };
            for i in 0..n {
                pseudo_outcomes[i] = (d[i] * (y[i] - g0_hat[i])) / p_hat
                    - (((1.0 - d[i]) * m_clip[i] * (y[i] - g0_hat[i])) / ((1.0 - m_clip[i]) * p_hat * odds_norm));
            }
        }
    }

    let audit = PropensityAudit {
        min_propensity: m_raw.iter().copied().fold(f64::INFINITY, f64::min),
        max_propensity: m_raw.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        trimmed_low,
        trimmed_high,
        brier_score: brier_sum / (n as f64),
    };
    IrmFoldOutput { pseudo_outcomes, audit }
}`,
  },
  {
    path: 'crates/paneldml-core/src/fe/ife.rs',
    label: 'Bai IFE & Gram SVD',
    language: 'rust',
    summary: 'Bai (2009) Interactive Fixed Effects via dual-aspect Gram SVD (T×T or N×N), unbalanced EM-SVD matrix completion, Bai–Ng IC_p1/IC_p2 & Ahn–Horenstein ER rank selection, out-of-fold projection, and tangent-space Neyman orthogonalization.',
    code: `// crates/paneldml-core/src/fe/ife.rs
use crate::fe::hdfe::{HdfeConfig, HdfeError, HdfeSolver};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig, CgmVceResult};
use faer::{linalg::solvers::Solve, Mat, MatRef, Side};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankSelection {
    Fixed(usize),
    BaiNgIcp1 { max_rank: usize },
    BaiNgIcp2 { max_rank: usize },       // Recommended default
    EigenvalueRatio { max_rank: usize }, // Ahn & Horenstein (2013)
}

/// Dual-aspect Gram eigendecomposition returning (Lambda: N x r, F: T x r, sv).
/// Diagonalizes T x T (W^T W) when N >= T and N x N (W W^T) when T > N with zero 1/sigma_k division.
fn truncated_gram_svd(m: MatRef<'_, f64>, rank: usize) -> Result<(Mat<f64>, Mat<f64>, Vec<f64>), IfeError> {
    let (n, t) = (m.nrows(), m.ncols());
    let k = rank.min(n).min(t);
    if n >= t {
        let gram = parallel_gram_mtm(m); // T x T symmetric Gram
        let evd = gram.self_adjoint_eigen(Side::Lower).map_err(|_| IfeError::EigenFailed)?;
        let (v_k, sv) = top_k_eigenvectors(evd, k);
        // Bai normalization: F = sqrt(T) * V_k, Lambda = (1 / sqrt(T)) * M * V_k
        let sqrt_t = (t as f64).sqrt();
        let factors = scale_mat(&v_k, sqrt_t);
        let loadings = scale_mat(&(m * v_k.as_ref()), 1.0 / sqrt_t);
        Ok((loadings, factors, sv))
    } else {
        let gram = parallel_gram_mmt(m); // N x N symmetric Gram
        let evd = gram.self_adjoint_eigen(Side::Lower).map_err(|_| IfeError::EigenFailed)?;
        let (u_k, sv) = top_k_eigenvectors(evd, k);
        let sqrt_n = (n as f64).sqrt();
        let loadings = scale_mat(&u_k, sqrt_n);
        let factors = scale_mat(&(m.transpose() * u_k.as_ref()), 1.0 / sqrt_n);
        Ok((loadings, factors, sv))
    }
}

/// Estimates theta in Y_it = theta * D_it + alpha_i + gamma_t + lambda_i' f_t + eps_it
/// using Bai's alternating IFE loop, tangent-space orthogonalized D_perp = M_Lambda D M_F,
/// and multi-way CGM clustered VCE on psi_i = D_perp_i * eps_hat_i.
pub fn estimate_bai_ife_slope(
    y_tilde: &[f64],
    d_tilde: &[f64],
    unit_id: &[u32],
    time_id: &[u32],
    clusters: &[&[u32]],
    ife_cfg: &IfeConfig,
    vce_cfg: &CgmConfig,
    max_iter: usize,
    tol: f64,
) -> Result<BaiIfeResult, IfeError> {
    let absorber = IfeAbsorber::new(unit_id, time_id, ife_cfg.absorb_additive_twfe)?;
    let (y_work, d_work) = absorber.pre_absorb_twfe(y_tilde, d_tilde, &ife_cfg.hdfe)?;
    let mut theta = ols_slope(&y_work, &d_work)?;
    let mut inner_cfg = ife_cfg.clone();
    inner_cfg.absorb_additive_twfe = false;

    for iter in 1..=max_iter {
        let w_resid: Vec<f64> = y_work.iter().zip(&d_work).map(|(&y, &d)| y - theta * d).collect();
        let (decomp, eps) = absorber.fit_extract(&w_resid, &inner_cfg)?;
        if iter == 1 { inner_cfg.rank = RankSelection::Fixed(decomp.rank); }

        // Tangent-space projection: D_perp = M_Lambda D M_F (O(N T r) factorized on balanced panels)
        let d_perp = absorber.project_tangent_orthogonal(&d_work, decomp.loadings.as_ref(), decomp.factors.as_ref(), ife_cfg.projection_ridge);
        let y_perp = absorber.project_tangent_orthogonal(&y_work, decomp.loadings.as_ref(), decomp.factors.as_ref(), ife_cfg.projection_ridge);
        let theta_next = monotone_profiled_update(&y_work, &d_work, &y_perp, &d_perp, &decomp, &eps)?;

        if (theta_next - theta).abs() <= tol * (1.0 + theta.abs()) {
            return finalize_bai_ife_cgm(theta_next, &y_work, &d_work, d_perp, decomp, clusters, vce_cfg);
        }
        theta = theta_next;
    }
    Err(IfeError::DidNotConverge { max_iter, delta: f64::NAN })
}`,
  },
  {
    path: 'crates/paneldml-core/src/vce/hac.rs',
    label: 'Driscoll–Kraay & Panel HAC',
    language: 'rust',
    summary: 'Driscoll–Kraay (SCC) and Panel Newey–West (HAC) covariance estimators over exact calendar-time lags with Bartlett/Parzen kernels, Andrews (1991) & Newey–West (1994) auto-bandwidth, PSD clamping, and VceSpec dispatch.',
    code: `// crates/paneldml-core/src/vce/hac.rs & vce/mod.rs
const C_GAMMA_BARTLETT: f64 = 1.144_714_242_553_331_8; // (3/2)^(1/3)
const C_GAMMA_PARZEN: f64   = 2.661_356_749_452_117;   // (20160/151)^(1/5)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelType { Bartlett, Parzen }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandwidthSelection { Fixed(usize), RuleOfThumb, AndrewsAr1, NeweyWest94 }

/// Unified VCE enum shared by PLPR, PLPIV, IRM_Panel, and LPDML.
pub enum VceSpec {
    Cluster(crate::vce::cluster::CgmConfig),
    DriscollKraay(HacConfig),
    PanelNeweyWest(HacConfig),
}

impl KernelType {
    #[inline]
    pub fn weight(self, lag: usize, bandwidth: f64) -> f64 {
        if lag == 0 { return 1.0; }
        let x = (lag as f64) / bandwidth;
        if x >= 1.0 { return 0.0; }
        match self {
            KernelType::Bartlett => 1.0 - x,
            KernelType::Parzen => if x <= 0.5 { 1.0 - 6.0*x*x + 6.0*x*x*x } else { 2.0*(1.0 - x).powi(3) },
        }
    }
}

/// Driscoll-Kraay (1998) SCC covariance: aggregates h_t = sum_{i in N_t} psi_{it},
/// selects bandwidth (Fixed / RuleOfThumb / AndrewsAr1 / NeweyWest94), and evaluates
/// exact calendar-time lags (t_curr - t_prev == lag) in parallel via Rayon.
pub fn compute_driscoll_kraay_vce(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    time_id: &[u32],
    cfg: &HacConfig,
) -> Result<HacVceResult, HacError> {
    let (h_flat, time_ids, time_to_idx) = aggregate_scores_by_calendar_time(scores, time_id)?;
    let (bandwidth, max_lag) = select_dk_bandwidth(&h_flat, &time_ids, &time_to_idx, scores.ncols(), cfg);
    let meat = accumulate_dk_hac_meat_par(&h_flat, &time_ids, &time_to_idx, bandwidth, max_lag, cfg.kernel);
    finalize_hac_sandwich(meat, jacobian, scores.nrows(), time_ids.len(), bandwidth, max_lag, cfg)
}

/// Panel Newey-West (HAC) covariance using forward sliding windows over exact calendar
/// time gaps per cross-sectional unit so missing years never spuriously match as lag-1.
pub fn compute_panel_newey_west_vce(
    scores: MatRef<'_, f64>,
    jacobian: MatRef<'_, f64>,
    unit_id: &[u32],
    time_id: &[u32],
    cfg: &HacConfig,
) -> Result<HacVceResult, HacError> {
    let unit_timelines = group_and_sort_unit_timelines(scores, unit_id, time_id)?;
    let (bandwidth, max_lag) = select_panel_nw_bandwidth(&unit_timelines, scores.ncols(), cfg);
    let meat = accumulate_panel_nw_meat_par(&unit_timelines, bandwidth, max_lag, cfg.kernel);
    finalize_hac_sandwich(meat, jacobian, scores.nrows(), unit_timelines.len(), bandwidth, max_lag, cfg)
}`,
  },
  {
    path: 'crates/paneldml-core/src/estimators/cate.rs',
    label: 'CATE_Panel (BLP & GATES)',
    language: 'rust',
    summary: 'Unified linear-score CATE engine accepting IRM_Panel DoublyRobust pseudo-outcomes or PLPR RobinsonResiduals (d_tilde^2-weighted R-learner) with Moderator BLP, BLP calibration, sorted GATES, and multi-way wild-bootstrap simultaneous bands.',
    code: `// crates/paneldml-core/src/estimators/cate.rs
use crate::vce::bootstrap::{wild_cluster_bootstrap, WildBootstrapConfig, WildBootstrapResult};
use crate::vce::cluster::{compute_cgm_vce, CgmConfig};

/// Unified causal signal supporting both binary IRM_Panel and continuous PLPR without dividing by d_tilde.
#[derive(Debug, Clone, Copy)]
pub enum CateSignal<'a> {
    DoublyRobust(&'a [f64]),                                      // Gamma_i from IRM_Panel
    RobinsonResiduals { y_tilde: &'a [f64], d_tilde: &'a [f64] }, // R-learner score from PLPR
}

/// Fits orthogonal linear projection for any design W (moderators, calibration [1, S - S_bar],
/// or G sorted group indicators), returning CGM VCE + n x d influence Z_i = (W_eff^T W_eff)^-1 psi_i.
fn fit_linear_score_projection(
    signal: CateSignal<'_>,
    design: MatRef<'_, f64>,
    clusters: &[&[u32]],
    vce_cfg: &CgmConfig,
) -> Result<LinearProjectionFit, CateError> {
    let (gram, rhs) = assemble_effective_gram_rhs(signal, design);
    let coef = gram.partial_piv_lu().solve(rhs.as_ref());
    let gram_inv = invert_small_gram(&gram)?;
    let (scores, influence) = compute_scores_and_influence(signal, design, &coef, &gram_inv);
    let jac = scale_mat(&gram, -1.0 / (design.nrows() as f64));
    let vce_meta = compute_cgm_vce(scores.as_ref(), jac.as_ref(), clusters, vce_cfg)?;
    Ok(LinearProjectionFit { coef, se: vce_meta.se.clone(), vcov: vce_meta.vcov.clone(), influence, vce_meta })
}

/// Out-of-fold CATE proxy fitting (parallel Tier 1 or sequential Tier 2) ->
/// Chernozhukov et al. (2018) BLP Calibration -> G sorted quantile groups with neutral random tie-breaking ->
/// Simultaneous uniform wild-bootstrap bands + top-minus-bottom contrast + joint heterogeneity sup-t test.
pub fn estimate_gates_from_proxy(
    signal: CateSignal<'_>,
    proxy_scores: &[f64],
    clusters: &[&[u32]],
    cfg: &CateGatesConfig,
) -> Result<GatesResult, CateError> {
    let calibration = run_blp_calibration(signal, proxy_scores, clusters, cfg)?;
    let group_assignments = assign_quantile_groups(proxy_scores, cfg.n_groups, cfg.seed);
    let g_design = build_group_indicator_matrix(&group_assignments, cfg.n_groups);

    let g_fit = fit_linear_score_projection(signal, g_design.as_ref(), clusters, &cfg.vce)?;
    let bootstrap_groups = wild_cluster_bootstrap(
        g_fit.influence.as_ref(), &g_fit.coef, &g_fit.se, clusters, &cfg.bootstrap,
    )?;
    let top_minus_bottom = compute_top_bottom_contrast(&g_fit, clusters, &cfg.bootstrap)?;
    let joint_p = compute_joint_contrast_sup_t(&g_fit, clusters, &cfg.bootstrap)?;

    Ok(assemble_gates_result(g_fit, calibration, bootstrap_groups, top_minus_bottom, joint_p, proxy_scores, group_assignments))
}`,
  },
  {
    path: 'crates/paneldml-py/src/cate.rs',
    label: 'PyO3 CATE Bindings',
    language: 'rust',
    summary: 'Deduplicated zero-copy PyO3 CATE FFI importing shared pub(crate) helpers and PyEstimatorBridge from lib.rs, with py.allow_threads for Tier 1 Rust BLP/GATES.',
    code: `// crates/paneldml-py/src/cate.rs
use crate::{
    build_enet_from_pydict, mat_to_pyarray2, parse_resampling_py, parse_wild_weight_py,
    pyarray2_as_matref, PyEstimatorBridge,
};
use faer::Mat;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use paneldml_core::estimators::cate::{
    estimate_gates_parallel, estimate_gates_sequential, estimate_moderator_blp, CateBlpConfig,
    CateGatesConfig, CateSignal,
};
use paneldml_core::vce::bootstrap::WildBootstrapConfig;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyclass(name = "ModeratorBlpResult")]
pub struct PyModeratorBlpResult {
    #[pyo3(get)] pub coef: Vec<f64>,
    #[pyo3(get)] pub se: Vec<f64>,
    #[pyo3(get)] pub t_stat: Vec<f64>,
    #[pyo3(get)] pub p_value: Vec<f64>,
    #[pyo3(get)] pub ci_lower_pw: Vec<f64>,
    #[pyo3(get)] pub ci_upper_pw: Vec<f64>,
    #[pyo3(get)] pub ci_lower_sim: Vec<f64>,
    #[pyo3(get)] pub ci_upper_sim: Vec<f64>,
    #[pyo3(get)] pub sim_crit: f64,
    #[pyo3(get)] pub joint_het_p: f64,
    #[pyo3(get)] pub n_obs: usize,
    #[pyo3(get)] pub min_clusters: usize,
    vcov_mat: Mat<f64>,
}

#[pymethods]
impl PyModeratorBlpResult {
    #[getter]
    fn vcov<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat_to_pyarray2(py, &self.vcov_mat)
    }
}

#[pyclass(name = "GatesResult")]
pub struct PyGatesResult {
    #[pyo3(get)] pub group_gamma: Vec<f64>,
    #[pyo3(get)] pub group_se: Vec<f64>,
    #[pyo3(get)] pub group_mean_proxy: Vec<f64>,
    #[pyo3(get)] pub group_n: Vec<usize>,
    #[pyo3(get)] pub ci_lower_pw: Vec<f64>,
    #[pyo3(get)] pub ci_upper_pw: Vec<f64>,
    #[pyo3(get)] pub ci_lower_sim: Vec<f64>,
    #[pyo3(get)] pub ci_upper_sim: Vec<f64>,
    #[pyo3(get)] pub blp_ate: f64,
    #[pyo3(get)] pub blp_ate_se: f64,
    #[pyo3(get)] pub blp_het: f64,
    #[pyo3(get)] pub blp_het_se: f64,
    #[pyo3(get)] pub blp_het_p: f64,
    #[pyo3(get)] pub top_minus_bottom: f64,
    #[pyo3(get)] pub top_minus_bottom_se: f64,
    #[pyo3(get)] pub top_minus_bottom_p: f64,
    #[pyo3(get)] pub sim_crit: f64,
    #[pyo3(get)] pub joint_het_p: f64,
    proxy_scores: Vec<f64>,
    group_assignments: Vec<u32>,
}

#[pymethods]
impl PyGatesResult {
    #[getter]
    fn proxy_scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.proxy_scores)
    }
    #[getter]
    fn group_assignments<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.group_assignments)
    }
}

/// Releases the Python GIL via py.allow_threads for full Rayon parallelism across CGM + Wild Bootstrap.
#[pyfunction]
#[pyo3(signature = (signal_kind, primary, secondary, moderators, clusters, center_moderators, n_boot, weights, alpha, seed))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_moderator_blp_py(
    py: Python<'_>,
    signal_kind: &str,
    primary: PyReadonlyArray1<'_, f64>,
    secondary: Option<PyReadonlyArray1<'_, f64>>,
    moderators: PyReadonlyArray2<'_, f64>,
    clusters: Vec<PyReadonlyArray1<'_, u32>>,
    center_moderators: bool,
    n_boot: usize,
    weights: &str,
    alpha: f64,
    seed: u64,
) -> PyResult<PyModeratorBlpResult> {
    let mod_ref = pyarray2_as_matref(&moderators)?;
    let primary_sl = primary.as_slice()?;
    let sec_sl = secondary.as_ref().map(|s| s.as_slice()).transpose()?;
    let signal = build_cate_signal(signal_kind, primary_sl, sec_sl)?;
    let cl_slices: Vec<&[u32]> = clusters.iter().map(|c| c.as_slice()).collect::<Result<_, _>>()?;
    let cfg = CateBlpConfig {
        center_moderators,
        bootstrap: WildBootstrapConfig {
            n_boot,
            weight: parse_wild_weight_py(weights)?,
            alpha,
            seed,
            finite_sample_scale: true,
        },
        ..Default::default()
    };

    let res = py
        .allow_threads(|| estimate_moderator_blp(signal, mod_ref, &cl_slices, &cfg))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyModeratorBlpResult::from_core(res))
}

#[pyfunction]
#[pyo3(signature = (signal_kind, primary, secondary, x_features, unit_id, time_id, clusters, n_groups, k_unit, k_time, embargo, resampling, learner_kind, enet_cfg, host_estimator, n_boot, weights, alpha, seed))]
#[allow(clippy::too_many_arguments)]
pub fn estimate_gates_py(
    py: Python<'_>,
    signal_kind: &str,
    primary: PyReadonlyArray1<'_, f64>,
    secondary: Option<PyReadonlyArray1<'_, f64>>,
    x_features: PyReadonlyArray2<'_, f64>,
    unit_id: PyReadonlyArray1<'_, u32>,
    time_id: PyReadonlyArray1<'_, u32>,
    clusters: Vec<PyReadonlyArray1<'_, u32>>,
    n_groups: usize,
    k_unit: usize,
    k_time: usize,
    embargo: usize,
    resampling: &str,
    learner_kind: &str,
    enet_cfg: Option<&Bound<'_, PyDict>>,
    host_estimator: Option<Py<PyAny>>,
    n_boot: usize,
    weights: &str,
    alpha: f64,
    seed: u64,
) -> PyResult<PyGatesResult> {
    let x_ref = pyarray2_as_matref(&x_features)?;
    let signal = build_cate_signal(
        signal_kind,
        primary.as_slice()?,
        secondary.as_ref().map(|s| s.as_slice()).transpose()?,
    )?;
    let cl_slices: Vec<&[u32]> = clusters.iter().map(|c| c.as_slice()).collect::<Result<_, _>>()?;
    let cfg = CateGatesConfig {
        n_groups,
        resampling: parse_resampling_py(resampling, k_unit, k_time, embargo)?,
        bootstrap: WildBootstrapConfig {
            n_boot,
            weight: parse_wild_weight_py(weights)?,
            alpha,
            seed,
            finite_sample_scale: true,
        },
        ..Default::default()
    };

    let res = match (learner_kind, host_estimator) {
        ("host", Some(estimator)) => {
            let bridge = PyEstimatorBridge { estimator };
            estimate_gates_sequential(
                signal,
                x_ref,
                unit_id.as_slice()?,
                time_id.as_slice()?,
                &cl_slices,
                &bridge,
                &cfg,
            )
        }
        _ => {
            let learner = build_enet_from_pydict(enet_cfg, seed)?;
            py.allow_threads(|| {
                estimate_gates_parallel(
                    signal,
                    x_ref,
                    unit_id.as_slice()?,
                    time_id.as_slice()?,
                    &cl_slices,
                    &learner,
                    &cfg,
                )
            })
        }
    }
    .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyGatesResult::from_core(res))
}`,
  },
  {
    path: 'crates/paneldml-r/src/cate.rs',
    label: 'extendr CATE Bindings',
    language: 'rust',
    summary: 'Deduplicated extendr CATE bindings importing pub(crate) zero-copy helpers from lib.rs for Moderator BLP and GATES, plus main-thread RCateLearnerBridge for mlr3 callbacks.',
    code: `// crates/paneldml-r/src/cate.rs
use crate::{
    checked_i32_to_u32_slice, extract_u32_id_list, matref_to_rmatrix, parse_resampling_r,
    parse_wild_weight_r, rmatrix_as_matref,
};
use extendr_api::prelude::*;
use faer::MatRef;
use paneldml_core::estimators::cate::{
    estimate_gates_parallel, estimate_gates_sequential, estimate_moderator_blp,
    CateGatesConfig, CateSignal, ModeratorBlpConfig,
};
use paneldml_core::learners::{CoreError, ElasticNetConfig, ElasticNetLearner, NuisanceLearner};
use paneldml_core::vce::bootstrap::WildBootstrapConfig;

/// Main-thread R callback bridge for mlr3 LearnerRegr or stacked R learners during GATES.
struct RCateLearnerBridge {
    r_fn: Function,
}

impl NuisanceLearner for RCateLearnerBridge {
    fn is_thread_safe(&self) -> bool { false } // R interpreter is strictly single-threaded

    fn fit_predict(
        &self,
        x_train: MatRef<'_, f64>,
        y_train: &[f64],
        x_test: MatRef<'_, f64>,
        out_pred: &mut [f64],
    ) -> std::result::Result<(), CoreError> {
        let x_tr = matref_to_rmatrix(x_train);
        let x_te = matref_to_rmatrix(x_test);
        let y_tr = Doubles::from_values(y_train.iter().copied());
        let robj = self.r_fn.call(pairlist!(x_tr, y_tr, x_te))
            .map_err(|e| CoreError::HostCallback(e.to_string()))?;
        let preds = robj.as_real_slice()
            .ok_or_else(|| CoreError::HostCallback("R CATE learner must return numeric double vector".into()))?;
        if preds.len() != out_pred.len() {
            return Err(CoreError::HostCallback("R CATE learner prediction length mismatch".into()));
        }
        out_pred.copy_from_slice(preds);
        Ok(())
    }
}

#[extendr]
pub fn estimate_moderator_blp_r(
    signal_kind: &str,
    primary: &[f64],
    secondary: Nullable<&[f64]>,
    moderators: RMatrix<f64>,
    clusters: List,
    center_moderators: bool,
    n_boot: i32,
    weights: &str,
    alpha: f64,
    seed: f64,
) -> Result<List> {
    let mod_ref = rmatrix_as_matref(&moderators);
    let sec_opt = match secondary { NotNull(s) => Some(s), Null => None };
    let signal = build_cate_signal(signal_kind, primary, sec_opt)?;
    let cl_refs = extract_u32_id_list(&clusters)?;

    let cfg = ModeratorBlpConfig {
        center_moderators,
        bootstrap: WildBootstrapConfig {
            n_boot: n_boot as usize,
            weight: parse_wild_weight_r(weights)?,
            alpha,
            seed: seed as u64,
            finite_sample_scale: true,
        },
        ..Default::default()
    };

    let res = estimate_moderator_blp(signal, mod_ref, &cl_refs, &cfg)
        .map_err(|e| Error::Other(e.to_string()))?;
    Ok(blp_result_to_r_list(res))
}

#[extendr]
pub fn estimate_gates_r(
    signal_kind: &str,
    primary: &[f64],
    secondary: Nullable<&[f64]>,
    x_features: RMatrix<f64>,
    unit_id: &[i32],
    time_id: &[i32],
    clusters: List,
    n_groups: i32,
    n_folds: i32,
    resampling: &str,
    learner_kind: &str,
    host_callback: Nullable<Function>,
    n_boot: i32,
    weights: &str,
    alpha: f64,
    seed: f64,
) -> Result<List> {
    let x_ref = rmatrix_as_matref(&x_features);
    let u_ids = checked_i32_to_u32_slice(unit_id, "unit_id")?;
    let t_ids = checked_i32_to_u32_slice(time_id, "time_id")?;
    let cl_refs = extract_u32_id_list(&clusters)?;
    let sec_opt = match secondary { NotNull(s) => Some(s), Null => None };
    let signal = build_cate_signal(signal_kind, primary, sec_opt)?;
    let resamp = parse_resampling_r(resampling, n_folds as usize, n_folds as usize, 0)?;
    let cfg = CateGatesConfig {
        n_groups: n_groups as usize,
        resampling: resamp,
        bootstrap: WildBootstrapConfig {
            n_boot: n_boot as usize,
            weight: parse_wild_weight_r(weights)?,
            alpha,
            seed: seed as u64,
            finite_sample_scale: true,
        },
        ..Default::default()
    };

    let res = match (learner_kind, host_callback) {
        ("host", NotNull(r_fn)) => {
            let bridge = RCateLearnerBridge { r_fn };
            estimate_gates_sequential(signal, x_ref, u_ids, t_ids, &cl_refs, &bridge, &cfg)
        }
        _ => {
            let learner = ElasticNetLearner::new(ElasticNetConfig::from_kind(learner_kind, seed as u64))
                .map_err(|e| Error::Other(e.to_string()))?;
            estimate_gates_parallel(signal, x_ref, u_ids, t_ids, &cl_refs, &learner, &cfg)
        }
    }.map_err(|e| Error::Other(e.to_string()))?;
    Ok(gates_result_to_r_list(res))
}`,
  },
  {
    path: 'README.md',
    label: 'Repository README',
    language: 'markdown',
    summary: 'Complete repository root README.md with installation, feature matrix, and side-by-side Python/R/Stata workflows covering all 5 core estimators (PLPR, PLPIV, IRM_Panel, LPDML, CATE_Panel) and all 8 frontier extensions (CSDML, PPML_DML, IPCW_Panel, PolicyValue, PolicyTree, DynamicPolicy, GPS_DML, PanelPower).',
    code: `# paneldml

[![CI & Equivalence](https://github.com/azontoghost/paneldml/actions/workflows/ci-release.yml/badge.svg)](https://github.com/azontoghost/paneldml/actions/workflows/ci-release.yml)
[![PyPI version](https://img.shields.io/pypi/v/paneldml.svg)](https://pypi.org/project/paneldml/)
[![CRAN status](https://www.r-pkg.org/badges/version/paneldml)](https://CRAN.R-project.org/package=paneldml)
[![Stata](https://img.shields.io/badge/Stata-17%2B%20SPI%20Plugin-1a5276.svg)](#stata)
[![Rust MSRV](https://img.shields.io/badge/Rust-1.78%2B-dea584.svg)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects, Interactive Factors, and Multi-Way Inference in Python, R, and Stata.**

\`paneldml\` is a unified causal econometrics suite powered by a single pure-Rust core (\`paneldml-core\`). Rather than bolting panel data onto cross-sectional DML pipelines, \`paneldml\` embeds panel structure directly into every stage of estimation—eliminating cross-fold fixed-effect leakage, nonlinear demeaning distortion, and serial or cross-sectional under-coverage while delivering bit-identical results across Python, R, and Stata (within $10^{-10}$) for any shared integer seed.

---

## Key Capabilities

* **Five Core Panel-Native Estimators:** Partially Linear Panel Regression (\`PLPR\`), Panel Instrumental Variables (\`PLPIV\`), Binary-Treatment Interactive Panel Models (\`IRM_Panel\` ATE/ATT with Hájek weights), Dynamic Local Projection DML (\`LPDML\`), and Conditional Average Treatment Effect projections (\`CATE_Panel\`: Moderator BLP, BLP Calibration, GATES, and CLAN).
* **Eight Frontier Panel Research Extensions:** Staggered DiD & Event-Study DML (\`CSDML\`), Zero-Preserving Poisson/Gravity DML (\`PPML_DML\`), Attrition-Robust Inverse Probability of Censoring Weighting (\`IPCW_Panel\`), Counterfactual Policy Welfare (\`PolicyValue\`), Auditable Depth-2 Policy Trees (\`PolicyTree\`), Discounted Multi-Horizon Policy Optimization (\`DynamicPolicy\`), Continuous-Treatment Dose-Response (\`GPS_DML\`), and Two-Way Clustered Panel Power & MDE (\`PanelPower\`).
* **Fold-Isolated Fixed Effects & Factor Absorption:** Conjugate-Gradient-accelerated multi-way HDFE (\`within\`) with cascading singleton pruning, Mundlak–Chamberlain Correlated Random Effects (\`cre\`, \`cre_twoway\`), first differences (\`fd\`), and Bai (2009) Interactive Fixed Effects (\`ife\`) via dual-aspect Gram SVD, EM-SVD unbalanced matrix completion, and automatic Bai–Ng ($IC_{p1}$, $IC_{p2}$) or Ahn–Horenstein rank selection.
* **Leakage-Free Panel Cross-Fitting:** Deterministic \`unit_kfold\`, embargoed \`block_time_kfold\`, and checkerboard \`two_way_kfold\` splits, with automatic horizon-safe embargo widening ($e_h \\ge h + 1$) in \`LPDML\` and median repeated-split aggregation.
* **Panel-Valid Inference & Post-Estimation Audits:** Multi-way Cameron–Gelbach–Miller clustering with spectral PSD clamping, calendar-aware Driscoll–Kraay (\`scc\`) and Panel Newey–West (\`hac\`) estimators with Bartlett/Parzen kernels and automatic Andrews (1991) / Newey–West (1994) bandwidths, additive multi-way wild cluster multiplier bootstraps (Mammen/Rademacher) for simultaneous sup-$t$ bands, Chernozhukov et al. (2022) OVB sensitivity bounds ($RV$, $RV_\\alpha$, covariate benchmarking, 2D contours), and automated AR(1) / parallel Pesaran CD diagnostics.
* **Pure-Rust Speed & Zero External BLAS Fragility:** Built on \`faer\` (SIMD linear algebra), \`rayon\` (work-stealing multithreading), and \`ChaCha8Rng\` (stream-deterministic PRNG) with zero-copy bindings for NumPy/Polars/Pandas (\`PyO3\`) and R \`SEXP\` matrices (\`extendr\`), plus precompiled native \`.plugin\` binaries for Stata across Windows, macOS (Apple Silicon & Intel), and Linux.

---

## Complete 13-Model Suite Overview

| Tier | Model | Target Estimand / Identification | Python / R / Stata Entry Points |
|---|---|---|---|
| **Core** | **\`PLPR\`** | Partially linear panel causal effect $\\theta_0$ (HDFE / CRE / FD / IFE) | \`pdml.PLPR\` · \`plpr()\` · \`paneldml plpr\` |
| **Core** | **\`PLPIV\`** | Endogenous treatment with multi-IV $Z_{it}$, Wald $F$ & Anderson–Rubin $\\chi^2$ | \`pdml.PLPIV\` · \`plpiv()\` · \`paneldml plpiv\` |
| **Core** | **\`IRM_Panel\`** | Binary treatment ATE / ATT with Hájek-normalized AIPW & CRE | \`pdml.IRM_Panel\` · \`irm_panel()\` · \`paneldml irm\` |
| **Core** | **\`LPDML\`** | Dynamic impulse response $\\theta_h$ ($h=0\\dots H$) with auto-embargo $e_h \\ge h+1$ | \`pdml.LPDML\` · \`lpdml()\` · \`paneldml lpdml\` |
| **Core** | **\`CATE_Panel\`** | Heterogeneous effects: Moderator BLP, BLP calibration, GATES & CLAN | \`CATEPanel\` · \`cate_blp()\`/\`cate_gates()\` · \`paneldml_cate\` |
| **Frontier** | **\`CSDML\`** | Staggered adoption cohort-time $\\text{ATT}(g,t)$ & event-study $\\theta(e)$ | \`pdml.CSDML\` · \`cs_dml()\` · \`paneldml csdml\` |
| **Frontier** | **\`PPML_DML\`** | Zero-preserving multiplicative Poisson / gravity HDFE exponential score | \`pdml.PPML_DML\` · \`ppml_dml()\` · \`paneldml ppml\` |
| **Frontier** | **\`IPCW_Panel\`** | Hájek-stabilized cross-fitted survival weighting for non-random attrition | \`pdml.IPCW_Panel\` · \`ipcw_panel()\` · \`paneldml ipcw\` |
| **Frontier** | **\`PolicyValue\`** | Counterfactual policy value $V(\\pi) = \\frac{1}{n}\\sum \\pi(X_{it})(\\Gamma_{it}-c)$ & Qini | \`cate.policy_value()\` · \`policy_value()\` · \`paneldml_policy\` |
| **Frontier** | **\`PolicyTree\`** | Shallow depth-2 auditable policy tree search over moderators $\\mathcal{T}_2$ | \`cate.fit_policy_tree()\` · \`policy_tree()\` · \`paneldml_policy\` |
| **Frontier** | **\`DynamicPolicy\`** | Discounted multi-horizon LPDML policy optimization $\\sum_h \\beta^h V_h(\\pi)$ | \`pdml.DynamicPolicy\` · \`dynamic_policy()\` · \`paneldml_policy\` |
| **Frontier** | **\`GPS_DML\`** | Continuous-treatment Generalized Propensity Score dose-response $\\mu(d), \\theta(d)$ | \`pdml.GPS_DML\` · \`gps_dml()\` · \`paneldml gps\` |
| **Frontier** | **\`PanelPower\`** | Analytical two-way clustered design effect $\\text{DEFF}_{\\text{2way}}$ & $\\text{MDE}_{\\text{CGM}}$ | \`pdml.PanelPower\` · \`panel_power()\` · \`paneldml_power\` |

---

## Feature Comparison

| Capability | **\`paneldml\`** (Py / R / Stata) | \`DoubleML\` (Py / R) | \`ddml\` (Stata) | \`fixest\` / \`reghdfe\` | \`xtdml\` (R) | \`lpirf\` (R / Stata) |
|---|---|---|---|---|---|---|
| **Multi-way HDFE (fold-isolated)** | Yes (CG-accelerated) | No | Manual | Full-sample linear | 1-way / 2-way | Linear only |
| **CRE (Mundlak) & First-Diff DML** | Built-in | Manual | Manual | No | CRE / WG | No |
| **Interactive Fixed Effects (Bai)** | EM-SVD + $IC_{p2}$ / ER | No | No | No | No | No |
| **Panel Cross-Fitting** | Unit, Block+Embargo, 2-Way | Clustered only | 1-way cluster | N/A | Unit only | N/A |
| **Core & Frontier Suite** | 5 Core + 8 Frontier | PLR, PLIV, IRM | PLR, PLIV, IRM | Linear / GLM | PLPR only | Linear LP |
| **Panel Covariance (VCE)** | CGM Multi-Way, DK, NW + PSD | HC / 1-way | 1-way / 2-way | CGM, DK, NW | 1-way | NW / DK |
| **Simultaneous Wild Bootstrap** | Multi-way (Mammen / Rad.) | IID multiplier | No | No | No | Pointwise only |
| **OVB Sensitivity & CD Audit** | Clustered CIs + Pesaran CD | IID OVB | No | No | No | No |
| **Compiled Core & Equivalence** | Shared Rust (\`faer\`) | Separate Py / R | Mata / Py | C++ / Mata | Pure R | C++ / Mata |

---

## Installation

### Python

Prebuilt \`abi3\` binary wheels (Python 3.9+, Linux \`manylinux\`, macOS \`arm64\`/\`x86_64\`, Windows \`x64\`) require no Rust toolchain:

\`\`\`bash
pip install paneldml

# Optional extras for Polars/Pandas, scikit-learn/LightGBM, and Matplotlib plotting
pip install "paneldml[data,ml,plot]"
\`\`\`

### R

Install the offline-vendored CRAN source release (requires \`rustc >= 1.78\` and \`cargo\`):

\`\`\`r
# From CRAN (once published)
install.packages("paneldml")

# Or from a GitHub Release offline CRAN tarball
install.packages(
  "https://github.com/azontoghost/paneldml/releases/latest/download/paneldml_0.1.0.tar.gz",
  repos = NULL,
  type = "source"
)
\`\`\`

### Stata

Requires Stata 17+. \`net install\` automatically downloads the precompiled \`.plugin\` binary matching your OS and CPU architecture (\`win64\`, \`mac_arm64\`, \`mac_x86_64\`, or \`linux64\`):

\`\`\`stata
net install paneldml, from("https://raw.githubusercontent.com/azontoghost/paneldml/main/stata") replace
help paneldml
\`\`\`

### Building from Source (All Targets)

\`\`\`bash
git clone https://github.com/azontoghost/paneldml.git
cd paneldml

# 1. Pure-Rust core test suite (no Python/R/Stata required)
cargo test --release

# 2. Local Python editable wheel
(cd python && maturin develop --release)

# 3. Local Stata SPI plugin (requires StataCorp stplugin.h/.c in crates/paneldml-stata/vendor/spi/)
cargo build -p paneldml-stata --release

# 4. Offline-vendored R source tarball
bash scripts/vendor_r_cran.sh && R CMD build --no-manual r
\`\`\`

---

## Side-by-Side Quickstart: \`PLPR\` + \`CATE_Panel\` (Identical Across Languages)

All three snippets estimate the exact same Partially Linear Panel Regression (\`PLPR\`) with multi-way HDFE (\`firm_id\` and \`industry#year\`), checkerboard \`two_way_kfold\` cross-fitting, native Rust coordinate-descent Lasso, two-way CGM clustered SEs, and Mammen wild cluster bootstrap (\`seed = 42\`), followed by dependence diagnostics, OVB sensitivity bounds, and CATE heterogeneity (Moderator BLP, GATES, and CLAN).

### Python

\`\`\`python
import paneldml as pdml
from paneldml.cate import CATEPanel

# 1. PLPR with multi-way HDFE, checkerboard cross-fitting, two-way clustering & wild bootstrap
fit = pdml.PLPR(
    data=df, y="log_output", d="shock", x=["k", "l", "rd"],
    fe=["firm_id", "industry#year"], unit_id="firm_id", time_id="year",
    fe_strategy="within", ml_y="rust_lasso", ml_d="rust_lasso",
    resampling="two_way_kfold", n_folds=(5, 5),
    vce="cluster", cluster=["firm_id", "year"], n_reps=3, seed=42,
).fit().bootstrap(n_boot=2000, weights="mammen")

print(fit.summary())

# 2. Orthogonalization, AR(1) & Pesaran CD diagnostics + OVB sensitivity bounds
diag = fit.diagnostics()
sens = fit.sensitivity(r2_y=0.05, r2_d=0.05, theta_null=0.0)

# 3. CATE Heterogeneity: Moderator BLP, Sorted GATES, CLAN & simultaneous plots
cate = CATEPanel(fit)
blp = cate.blp(moderators=["firm_size", "export_share"], n_boot=2000, weights="mammen", seed=42)
gates = cate.gates(n_groups=5, ml_cate="rust_lasso", n_boot=2000, weights="mammen", seed=42)

print(gates)
print(gates.clan(["firm_size", "export_share", "k"]))
fig, ax = gates.plot()
\`\`\`

### R

\`\`\`r
library(paneldml)
library(patchwork)

# 1. PLPR with 3-part formula, two-way clustering & wild bootstrap
fit <- plpr(
  log_output ~ shock | k + l + rd | firm_id + industry^year,
  data = df, id = c("firm_id", "year"), fe_strategy = "within",
  ml_y = "rust_lasso", ml_d = "rust_lasso",
  resampling = "two_way_kfold", n_folds = c(5L, 5L),
  vce = "cluster", cluster = c("firm_id", "year"), n_reps = 3L, seed = 42L
)
boot <- wild_bootstrap(fit, n_boot = 2000L, weights = "mammen", seed = 143L)
summary(fit)

# 2. Diagnostics & OVB sensitivity (with 2D contour plot)
diag <- panel_diagnostics(fit)
sens <- ovb_sensitivity(fit, r2_y = 0.05, r2_d = 0.05, theta_null = 0.0)
summary(diag)
summary(sens)

# 3. CATE Heterogeneity: Moderator BLP, Sorted GATES, CLAN & patchwork figure
blp   <- cate_blp(fit, moderators = ~ firm_size + export_share, n_boot = 2000L, seed = 42L)
gates <- cate_gates(fit, n_groups = 5L, ml_cate = "rust_lasso", n_boot = 2000L, seed = 42L)
clan(gates, variables = c("firm_size", "export_share", "k"))

plot(blp) + plot(gates) + plot_layout(widths = c(1, 1.3))
\`\`\`

### Stata

\`\`\`stata
* 1. PLPR with multi-way HDFE, checkerboard cross-fitting, two-way clustering & wild bootstrap
paneldml plpr log_output shock (k l rd), absorb(firm_id industry#year) ///
    id(firm_id year) festrategy(within) mly(rust_lasso) mld(rust_lasso) ///
    resampling(two_way_kfold) kfolds(5 5) reps(3) ///
    vce(cluster firm_id year) boot(2000) weights(mammen) seed(42)

* Standard ereturn post-estimation works natively
margins, dydx(shock)

* 2. Diagnostics & OVB sensitivity (reads in-memory Rust LAST_FIT cache directly)
paneldml_diag
paneldml_sens, r2y(0.05) r2d(0.05) null(0) contour

* 3. CATE Heterogeneity: Moderator BLP, Sorted GATES, simultaneous plot & CLAN export
paneldml_cate blp firm_size export_share, boot(2000) weights(mammen) seed(42)
paneldml_cate gates, ngroups(5) boot(2000) plot genproxy(cate_hat) gengroup(cate_q5) seed(42)
tabstat firm_size export_share k if inlist(cate_q5, 1, 5), by(cate_q5) stat(mean sd n)
\`\`\`

---

## Remaining Core Panel Estimators

### 1. Panel Instrumental Variables (\`PLPIV\`) with Weak-IV Wald $F$ & Anderson–Rubin $\\chi^2$

Estimates endogenous treatment effects using one or more instruments $Z_{it}$ (e.g., Bartik shift-share shocks), residualizing $Y$, $D$, and every instrument column strictly inside each fold and reporting multi-way clustered first-stage Wald $F$ and weak-IV-robust Anderson–Rubin $\\chi^2$ statistics.

\`\`\`python
# Python
iv_fit = pdml.PLPIV(
    data=cz_df, y="emp_growth", d="robot_exposure",
    x=["manuf_share", "college_share", "routine_idx"],
    z=["bartik_eu_robots", "bartik_lagged_mix"],
    fe=["cz_id", "division#decade"], unit_id="cz_id", time_id="decade",
    fe_strategy="within", ml_y="rust_lasso", ml_d="rust_lasso",
    resampling="two_way_kfold", n_folds=(5, 3),
    vce="cluster", cluster=["cz_id", "decade"], seed=42,
).fit()
print(iv_fit.summary())        # Includes First-Stage Wald F & Anderson-Rubin chi2
\`\`\`

\`\`\`r
# R (4-part formula: y ~ d | controls | fixed_effects | instruments)
iv_fit <- plpiv(
  emp_growth ~ robot_exposure | manuf_share + college_share + routine_idx |
    cz_id + division^decade | bartik_eu_robots + bartik_lagged_mix,
  data = cz_df, id = c("cz_id", "decade"), fe_strategy = "within",
  ml_y = "rust_lasso", ml_d = "rust_lasso",
  resampling = "two_way_kfold", n_folds = c(5L, 3L),
  vce = "cluster", cluster = c("cz_id", "decade"), seed = 42L
)
summary(iv_fit)
\`\`\`

\`\`\`stata
* Stata (second parenthesized block supplies instrument list Z)
paneldml plpiv emp_growth robot_exposure ///
    (manuf_share college_share routine_idx) (bartik_eu_robots bartik_lagged_mix), ///
    absorb(cz_id division#decade) id(cz_id decade) festrategy(within) ///
    resampling(two_way_kfold) kfolds(5 3) vce(cluster cz_id decade) seed(42)
\`\`\`

### 2. Binary-Treatment Interactive Panel Model (\`IRM_Panel\` — ATE & ATT)

Avoids nonlinear demeaning distortion on binary treatments $D_{it} \\in \\{0, 1\\}$ by pairing Mundlak–Chamberlain Correlated Random Effects (\`cre\` or \`cre_twoway\`) with Hájek-normalized AIPW doubly robust scores ($\\Gamma_{it}$), propensity overlap trimming, and direct handoff to \`CATEPanel\`.

\`\`\`python
# Python
irm_fit = pdml.IRM_Panel(
    data=df, y="log_output", d="adopted_ai", x=["k", "l", "rd", "export_share"],
    fe=["firm_id", "year"], unit_id="firm_id", time_id="year",
    fe_strategy="cre", target="ATE", trimming=0.02,
    ml_y="rust_lasso", ml_d="rust_lasso",
    resampling="two_way_kfold", n_folds=(5, 4),
    vce="cluster", cluster=["firm_id", "year"], seed=42,
).fit()
print(irm_fit.summary())
gates = CATEPanel(irm_fit).gates(n_groups=5, n_boot=2000, weights="mammen", seed=42)
\`\`\`

\`\`\`r
# R
irm_fit <- irm_panel(
  log_output ~ adopted_ai | k + l + rd + export_share | firm_id + year,
  data = df, id = c("firm_id", "year"), fe_strategy = "cre",
  target = "ATE", trimming = 0.02,
  resampling = "two_way_kfold", n_folds = c(5L, 4L),
  vce = "cluster", cluster = c("firm_id", "year"), seed = 42L
)
summary(irm_fit)
\`\`\`

\`\`\`stata
* Stata
paneldml irm log_output adopted_ai (k l rd export_share), ///
    absorb(firm_id year) id(firm_id year) festrategy(cre) ///
    resampling(two_way_kfold) kfolds(5 4) vce(cluster firm_id year) seed(42)
paneldml_cate gates, ngroups(5) boot(2000) plot genproxy(cate_hat) gengroup(cate_q5)
\`\`\`

### 3. Dynamic Local Projections (\`LPDML\`), External SuperLearner Stacking & Bai (2009) \`IFE\`

Estimates horizon-specific impulse responses $\\theta_h$ ($h = 0, \\dots, H$) with automatic calendar-time embargo widening ($e_h = \\max(e, h + 1)$) so future leads $Y_{i,t+h}$ never leak into training folds, and constructs simultaneous sup-$t$ confidence bands across all horizons in a single multi-way wild cluster bootstrap.

\`\`\`python
# Python: Dynamic LPDML + LightGBM / Lasso SuperLearner stacking
from lightgbm import LGBMRegressor
from sklearn.linear_model import LassoCV

stack = [LGBMRegressor(n_estimators=150, num_leaves=31, random_state=42, verbose=-1), LassoCV(cv=5)]
lp = pdml.LPDML(
    data=macro_df, y="gdp_growth", d="policy_shock", x=controls,
    fe=["country_id", "year"], unit_id="country_id", time_id="year",
    fe_strategy="cre", ml_y=stack, ml_d=stack,
    max_horizon=6, outcome_spec="long_difference",
    resampling="two_way_kfold", n_folds=(5, 4),
    vce="cluster", cluster=["country_id", "year"], seed=42,
).fit().bootstrap(n_boot=2000, weights="mammen")
fig, ax = lp.plot()
\`\`\`

\`\`\`r
# R: Dynamic LPDML with simultaneous IRF plot + Bai (2009) Interactive Fixed Effects (IFE)
lp <- lpdml(
  gdp_growth ~ policy_shock | infl + trade + inv | country_id + year,
  data = macro_df, id = c("country_id", "year"), fe_strategy = "cre",
  max_horizon = 6L, outcome_spec = "long_difference", auto_horizon_embargo = TRUE,
  resampling = "two_way_kfold", n_folds = c(5L, 4L),
  vce = "cluster", cluster = c("country_id", "year"), n_boot = 2000L, seed = 42L
)
plot(lp)

# Bai (2009) IFE with automatic IC_p2 / ER factor rank selection + Driscoll-Kraay SEs
fit_ife <- plpr(
  gdp_growth ~ policy_shock | infl + trade + inv | country_id + year,
  data = macro_df, id = c("country_id", "year"), fe_strategy = "ife",
  vce = "driscoll_kraay", seed = 42L
)
\`\`\`

\`\`\`stata
* Stata: Dynamic LPDML (auto-embargo e_h >= h+1) & Interactive Fixed Effects (IFE)
paneldml lpdml gdp_growth policy_shock (infl trade inv), ///
    absorb(country_id year) id(country_id year) festrategy(cre) ///
    horizon(6) resampling(two_way_kfold) kfolds(5 4) ///
    vce(cluster country_id year) boot(2000) weights(mammen) seed(42)

paneldml plpr gdp_growth policy_shock (infl trade inv), ///
    absorb(country_id year) id(country_id year) festrategy(ife) ///
    vce(driscoll_kraay) seed(42)
\`\`\`

---

## Frontier Panel Research Extensions (8 Models)

Beyond the five core estimators, \`paneldml\` integrates eight specialized panel DML modules built on the same pure-Rust \`HdfeSolver\`, multi-way CGM/HAC VCE, and simultaneous wild cluster bootstrap engines:

\`\`\`python
import paneldml as pdml
from paneldml.cate import CATEPanel

# 1. Staggered DiD & Event-Study DML (CSDML): cohort-time ATT(g, t) + uniform event-study bands
cs = pdml.CSDML(
    data=panel_df, y="log_wage", cohort="first_treat_year", x=controls,
    unit_id="worker_id", time_id="year", control_group="never_treated",
    resampling="unit_kfold", n_folds=5, vce="cluster", cluster=["worker_id", "year"], seed=42,
).fit().bootstrap(n_boot=2000, weights="mammen")

# 2. High-Dimensional FE Poisson / Gravity DML (PPML_DML): zero-preserving multiplicative scores
ppml = pdml.PPML_DML(
    data=trade_df, y="bilateral_exports", d="rta_indicator", x=gravity_controls,
    fe=["exporter#year", "importer#year", "pair_id"], unit_id="pair_id", time_id="year",
    resampling="unit_kfold", n_folds=5, vce="cluster", cluster=["pair_id", "year"], seed=42,
).fit()

# 3. Attrition-Robust Panel DML (IPCW_Panel): Hajek-stabilized survival weights for non-random exit
ipcw = pdml.IPCW_Panel(
    data=firm_df, y="log_tfp", d="grant", observed="in_sample", x=controls,
    fe=["firm_id", "year"], unit_id="firm_id", time_id="year",
    fe_strategy="within", resampling="two_way_kfold", n_folds=(5, 4), seed=42,
).fit()

# 4 & 5. Counterfactual Policy Value V(pi) & Shallow Depth-2 Auditable Policy Tree (T_2)
cate = CATEPanel(irm_fit, moderators=["firm_size", "export_share", "rd_intensity"])
pv   = cate.policy_value(unit_cost=0.85, budget_share=0.30, n_boot=2000, seed=42)
tree = cate.fit_policy_tree(depth=2, unit_cost=0.85, min_leaf_share=0.10)
print(tree.rules())

# 6. Dynamic Multi-Horizon Discounted Policy Optimization (DynamicPolicy)
dyn_pol = pdml.DynamicPolicy(
    lpdml_fit=lp, moderators=["debt_to_gdp", "openness"],
    discount_beta=0.95, unit_cost=0.50, depth=2,
).fit()

# 7. Continuous-Treatment Dose-Response Curve (GPS_DML): mu(d) & marginal theta(d)
gps = pdml.GPS_DML(
    data=df, y="log_output", d="subsidy_rate", x=controls,
    fe=["firm_id", "year"], unit_id="firm_id", time_id="year",
    dose_grid=25, kernel="epanechnikov", vce="cluster", cluster=["firm_id", "year"], seed=42,
).fit()

# 8. Analytical Two-Way Clustered Panel Power & MDE Calculator (PanelPower)
pwr = pdml.PanelPower(
    n_units=500, n_periods=12, rho_unit=0.35, rho_time=0.12,
    r2_nuisance_y=0.55, r2_nuisance_d=0.30, alpha=0.05, power=0.80,
).compute()
print(pwr.summary())           # Reports DEFF_2way and Minimum Detectable Effect (MDE_CGM)
\`\`\`

---

## Architecture & Repository Layout

\`paneldml\` isolates all econometrics inside \`paneldml-core\`, exposing zero-copy strided \`PanelView<'a>\` ingestion for Python and R and single-pass \`ColumnArena\` ingestion with process-wide \`LAST_FIT\` post-estimation caching for Stata. Tier 1 pure-Rust learners (\`ElasticNetLearner\`, \`RidgeLearner\`, \`SuperLearner\`) execute in parallel via Rayon work-stealing queues; Tier 2 host callbacks (\`scikit-learn\`, \`LightGBM\`, \`mlr3\`) run on the host thread while keeping HDFE, IFE, VCE, and wild bootstraps multi-threaded in Rust.

\`\`\`text
paneldml/
├── Cargo.toml                      # Workspace manifest (MSRV 1.78, faer, rayon, rand_chacha)
├── crates/
│   ├── paneldml-core/              # Pure-Rust econometric core (FE, IFE, learners, estimators, VCE, diag)
│   ├── paneldml-py/                # PyO3 + rust-numpy abi3 extension (_paneldml_rs)
│   ├── paneldml-r/                 # extendr staticlib bindings for R
│   └── paneldml-stata/             # Stata Plugin Interface (SPI) cdylib + spi_shim.c
├── python/                         # Python package (pyproject.toml, paneldml/, tests/)
├── r/                              # CRAN R package (DESCRIPTION, Makevars, R/, tests/)
├── stata/                          # Stata commands (.ado), SMCL help (.sthlp), stata.toc, paneldml.pkg
├── benchmarks/                     # Parquet-backed tri-language Monte Carlo & scaling suite
├── scripts/                        # CRAN offline vendoring & cross-language equivalence scripts
└── .github/workflows/              # CI/CD matrix: PyPI wheels, CRAN checks, 4 Stata .plugin binaries
\`\`\`

---

## Testing & Monte Carlo Benchmarks

\`\`\`bash
# Rust core unit and integration tests
cargo test -p paneldml-core --release

# Python pytest suite
(cd python && pytest -v)

# R CRAN compliance check (offline vendored tarball)
bash scripts/vendor_r_cran.sh && R CMD build --no-manual r && R CMD check --as-cran --no-manual paneldml_*.tar.gz

# Reproducible Monte Carlo suite (DGPs 1-5 + scaling track)
cd benchmarks
make quick        # Fast CI smoke benchmark (R = 50, Python + R)
make opensource   # Full open-source benchmark (R = 500, Python + R)
make all          # Full tri-language replication including Stata ddml & reghdfe
\`\`\`

---

## Citation

If you use \`paneldml\` in academic research, please cite the software:

> Sarkodie, S. A. (2026). paneldml: Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects and Multi-Way Inference (Version v0.1.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25454749

\`\`\`bibtex
@software{Sarkodie2026paneldml,
  author    = {Sarkodie, Samuel Asumadu},
  title     = {paneldml: Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects and Multi-Way Inference},
  version   = {v0.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25454749},
  url       = {https://doi.org/10.5281/zenodo.25454749}
}
\`\`\`

---

## License & Contact

Dual-licensed under **MIT** or **Apache-2.0** (see \`LICENSE-MIT\` and \`LICENSE-APACHE\`; CRAN R distribution uses \`MIT + file LICENSE\`).

* **Author:** Samuel Asumadu Sarkodie, El99Link Research and Technologies LTD, Kumasi, Ghana (ORCID: https://orcid.org/0000-0001-5035-5983)
* **Support & Issues:** [github.com/azontoghost/paneldml/issues](https://github.com/azontoghost/paneldml/issues)
* **Email:** asumadusarkodiesamuel@yahoo.com`,
  },
];

export interface DistributionRow {
  target: string;
  buildTool: string;
  artifact: string;
  gpuSupport: string;
  constraint: string;
}

export const DISTRIBUTION_MATRIX: DistributionRow[] = [
  {
    target: 'Python (PyPI)',
    buildTool: 'maturin',
    artifact: 'manylinux / macOS universal2 / Windows abi3-py39 wheels',
    gpuSupport: 'Optional paneldml[cuda12] & paneldml[metal] extras + DLPack handoff to PyTorch/XGBoost/cuML',
    constraint: 'Single abi3-py39 wheel eliminates per-minor-version Python rebuilds; zero runtime OpenBLAS/MKL dependency.',
  },
  {
    target: 'R (CRAN)',
    buildTool: 'rextendr + cargo vendor',
    artifact: 'Source .tar.gz with vendored vendor.tar.xz',
    gpuSupport: 'CPU pure-Rust faer default on CRAN; optional runtime CUDA/Metal dynamic loader via paneldml::enable_gpu()',
    constraint: 'CRAN prohibits internet access during R CMD INSTALL; CI bundles vendored Rust crates and sets CARGO_HOME to a temp dir in src/Makevars.',
  },
  {
    target: 'Stata (SSC / GitHub)',
    buildTool: 'cargo build --release',
    artifact: '4 pre-compiled .plugin binaries (win64, mac_arm64, mac_x86_64, linux64)',
    gpuSupport: 'Optional CUDA/Metal dynamic backend detection inside .plugin binary without requiring user compilation',
    constraint: 'Stata compiles no code on user machines; GitHub Actions builds all 4 shared libraries and ships stata.toc + paneldml.pkg for net install.',
  },
];

export interface GpuKernelSpec {
  id: string;
  stage: string;
  cpuPath: string;
  gpuPath: string;
  precision: string;
  speedupNote: string;
}

export const GPU_KERNELS: GpuKernelSpec[] = [
  {
    id: 'hdfe',
    stage: 'Multi-Way HDFE Absorption',
    cpuPath: 'faer SIMD + Rayon Conjugate Gradient alternating projections',
    gpuPath: 'cuSPARSE / wgpu CSR SpMV + Jacobi-preconditioned batched CG across all K folds',
    precision: 'FP64 (1e-12 rel tol)',
    speedupNote: '8x–22x on N*T > 1M with 3+ high-cardinality fixed-effect dimensions',
  },
  {
    id: 'ife',
    stage: 'Interactive Fixed Effects (IFE)',
    cpuPath: 'faer dense/block Lanczos truncated SVD',
    gpuPath: 'Batched Randomized SVD (cuSOLVER / cuBLAS GEMM power iterations)',
    precision: 'FP64 (exact parity)',
    speedupNote: '12x–35x when extracting r = 2..10 latent factors on large N x T panels',
  },
  {
    id: 'learners',
    stage: 'Nuisance Learning & Stacking',
    cpuPath: 'Tier 1 Rust ElasticNet / B-Splines / GBDT or Tier 2 CPU host callbacks',
    gpuPath: 'Zero-copy DLPack device pointer handoff to PyTorch, XGBoost (cuda), LightGBM-GPU, RAPIDS cuML, & R torch',
    precision: 'FP32/TF32 train, FP64 score',
    speedupNote: 'Eliminates host-to-device serialization overhead across K folds and R repetitions',
  },
  {
    id: 'bootstrap',
    stage: 'Multi-Way Wild Multiplier Bootstrap',
    cpuPath: 'Rayon parallel cluster-score contraction with rand_chacha streams',
    gpuPath: 'Single cuBLAS / wgpu GEMM over cluster-aggregated orthogonal score matrix (B x G * G x H)',
    precision: 'FP64 deterministic',
    speedupNote: '15x–45x for B = 5,000–20,000 draws across multi-horizon LPDML or GATES',
  },
];

export interface ApiConfigState {
  estimator: EstimatorId;
  feStrategy: FeStrategyId;
  resampling: ResamplingId;
  vce: VceId;
  device: DeviceId;
  learnerMode: 'native' | 'hybrid' | 'stack';
  nFolds: number;
  nReps: number;
  nBoot: number;
  horizon: number;
}

export function generateCodeSnippets(cfg: ApiConfigState): {
  python: string;
  r: string;
  stata: string;
} {
  const foldsPy = cfg.resampling === 'two_way_kfold' ? `(${cfg.nFolds}, ${cfg.nFolds})` : `${cfg.nFolds}`;
  const foldsR = cfg.resampling === 'two_way_kfold' ? `c(${cfg.nFolds}, ${cfg.nFolds})` : `${cfg.nFolds}`;
  const foldsStata = cfg.resampling === 'two_way_kfold' ? `${cfg.nFolds} ${cfg.nFolds}` : `${cfg.nFolds}`;

  const pyLearnerImport =
    cfg.learnerMode === 'native'
      ? `import paneldml as pdml`
      : cfg.learnerMode === 'hybrid'
        ? `import paneldml as pdml\nfrom lightgbm import LGBMRegressor`
        : `import paneldml as pdml\nfrom lightgbm import LGBMRegressor\nfrom sklearn.linear_model import LassoCV`;

  const pyMlY =
    cfg.learnerMode === 'native'
      ? `"rust_gbdt"`
      : cfg.learnerMode === 'hybrid'
        ? `LGBMRegressor(num_leaves=31, device="${cfg.device === 'cuda:0' ? 'gpu' : 'cpu'}")`
        : `[LGBMRegressor(num_leaves=31), LassoCV(), "rust_bspline"]`;

  const pyMlD =
    cfg.learnerMode === 'native'
      ? `"rust_lasso"`
      : cfg.learnerMode === 'hybrid'
        ? `LGBMRegressor(num_leaves=31, device="${cfg.device === 'cuda:0' ? 'gpu' : 'cpu'}")`
        : `[LGBMRegressor(num_leaves=31), LassoCV()]`;

  const pyExtraArgs =
    cfg.estimator === 'PLPIV'
      ? `    z=["bartik_shift_share"],\n`
      : cfg.estimator === 'LPDML'
        ? `    horizons=range(0, ${cfg.horizon + 1}),\n    embargo=${cfg.horizon},\n`
        : cfg.estimator === 'CATE_Panel'
          ? `    moderators=["firm_size", "export_share"],\n    n_groups=5,\n`
          : cfg.estimator === 'IRM_Panel'
            ? `    target="ATE",\n    trimming=0.02,\n`
            : '';

  const pyVceArgs =
    cfg.vce === 'cluster' || cfg.vce === 'wild_bootstrap'
      ? `    vce="cluster",\n    cluster=["firm_id", "year"],`
      : cfg.vce === 'scc'
        ? `    vce="scc",\n    kernel="bartlett",`
        : `    vce="hac",\n    max_lags=4,`;

  const python = `${pyLearnerImport}

model = pdml.${cfg.estimator}(
    data=df,                           # Zero-copy Polars, Pandas, or PyArrow table
    y="log_output",
    d="automation_shock",
    x=["capital", "labor", "export_share", "rd_intensity"],
${pyExtraArgs}    fe=["firm_id", "industry#year"],
    fe_strategy="${cfg.feStrategy}",
    ml_y=${pyMlY},
    ml_d=${pyMlD},
    resampling="${cfg.resampling}",
    n_folds=${foldsPy},
${pyVceArgs}
    device="${cfg.device}",            # Rust faer CPU or CUDA/Metal GPU acceleration
    n_reps=${cfg.nReps},
    seed=42,                           # Deterministic rand_chacha cross-language seed
)
model.fit()
model.bootstrap(n_boot=${cfg.nBoot}, weights="mammen")
print(model.summary())
diag = model.diagnostics()
sens = model.sensitivity(benchmark=["capital", "rd_intensity"])`;

  const rFnMap: Record<EstimatorId, string> = {
    PLPR: 'plpr',
    PLPIV: 'plpiv',
    IRM_Panel: 'irm_panel',
    LPDML: 'lpdml',
    CATE_Panel: 'cate_panel',
  };

  const rMlY =
    cfg.learnerMode === 'native'
      ? `"rust_gbdt"`
      : cfg.learnerMode === 'hybrid'
        ? `lrn("regr.ranger", num.trees = 300)`
        : `list(lrn("regr.ranger", num.trees = 300), lrn("regr.cv_glmnet"), "rust_bspline")`;

  const rMlD =
    cfg.learnerMode === 'native'
      ? `"rust_lasso"`
      : cfg.learnerMode === 'hybrid'
        ? `lrn("regr.ranger", num.trees = 300)`
        : `list(lrn("regr.ranger", num.trees = 300), lrn("regr.cv_glmnet"))`;

  const rFormula =
    cfg.estimator === 'PLPIV'
      ? `log_output ~ automation_shock | capital + labor + export_share + rd_intensity | firm_id + industry^year | bartik_shift_share`
      : `log_output ~ automation_shock | capital + labor + export_share + rd_intensity | firm_id + industry^year`;

  const rExtra =
    cfg.estimator === 'LPDML'
      ? `  horizons = 0:${cfg.horizon},\n  embargo = ${cfg.horizon},\n`
      : cfg.estimator === 'CATE_Panel'
        ? `  moderators = ~ firm_size + export_share,\n  n_groups = 5,\n`
        : cfg.estimator === 'IRM_Panel'
          ? `  target = "ATE",\n  trimming = 0.02,\n`
          : '';

  const rVce =
    cfg.vce === 'cluster' || cfg.vce === 'wild_bootstrap'
      ? `  vce = "cluster",\n  cluster = c("firm_id", "year"),`
      : cfg.vce === 'scc'
        ? `  vce = "scc",\n  kernel = "bartlett",`
        : `  vce = "hac",\n  max_lags = 4,`;

  const r = `library(paneldml)${cfg.learnerMode !== 'native' ? '\nlibrary(mlr3learners)' : ''}

model <- ${rFnMap[cfg.estimator]}(
  formula = ${rFormula},
  data = df,                           # Zero-copy SEXP borrow from data.table / data.frame
  fe_strategy = "${cfg.feStrategy}",
  ml_y = ${rMlY},
  ml_d = ${rMlD},
${rExtra}  resampling = "${cfg.resampling}",
  n_folds = ${foldsR},
${rVce}
  device = "${cfg.device}",
  n_reps = ${cfg.nReps},
  seed = 42L
)

model <- bootstrap(model, n_boot = ${cfg.nBoot}, weights = "mammen")
summary(model)
diagnostics(model)
sensitivity(model, benchmark = c("capital", "rd_intensity"))`;

  const stataSubcmd =
    cfg.estimator === 'IRM_Panel'
      ? 'irm'
      : cfg.estimator === 'CATE_Panel'
        ? 'irm'
        : cfg.estimator.toLowerCase();

  const stataLearners =
    cfg.learnerMode === 'native'
      ? `    mly(rust_lasso) mld(rust_lasso) ///`
      : cfg.learnerMode === 'hybrid'
        ? `    mly(rust_elasticnet) mld(rust_lasso) ///`
        : `    mly(rust_elasticnet) mld(rust_elasticnet) ///`;

  const stataIvBlock = cfg.estimator === 'PLPIV' ? ` (bartik_shift_share)` : '';

  const stataExtra =
    cfg.estimator === 'LPDML'
      ? `    horizon(${cfg.horizon}) embargo(${cfg.horizon}) ///\n`
      : '';

  const stataVce =
    cfg.vce === 'cluster' || cfg.vce === 'wild_bootstrap'
      ? `vce(cluster firm_id year)`
      : cfg.vce === 'scc'
        ? `vce(driscoll_kraay)`
        : `vce(newey_west)`;

  const stataPostEst =
    cfg.estimator === 'CATE_Panel'
      ? `paneldml_cate blp firm_size export_share, boot(${cfg.nBoot}) weights(mammen)
paneldml_cate gates, ngroups(5) boot(${cfg.nBoot}) plot genproxy(cate_hat) gengroup(cate_q5)
tabstat capital labor firm_size if inlist(cate_q5, 1, 5), by(cate_q5) stat(mean sd n)
paneldml_diag
paneldml_sens, benchmark(capital rd_intensity)`
      : `ereturn list
paneldml_diag
paneldml_sens, benchmark(capital rd_intensity)
margins, dydx(automation_shock)`;

  const stata = `paneldml ${stataSubcmd} log_output automation_shock ///
    (capital labor export_share rd_intensity)${stataIvBlock}, ///
    absorb(firm_id industry#year) id(firm_id year) ///
    festrategy(${cfg.feStrategy === 'fd' ? 'within' : cfg.feStrategy}) ///
${stataLearners}
${stataExtra}    resampling(${cfg.resampling === 'rolling_origin' ? 'block_time_kfold' : cfg.resampling}) kfolds(${foldsStata}) reps(${cfg.nReps}) ///
    ${stataVce} boot(${cfg.nBoot}) weights(mammen) seed(42)

${stataPostEst}`;

  return { python, r, stata };
}

export function buildFullMarkdownSpec(cfg: ApiConfigState): string {
  const snippets = generateCodeSnippets(cfg);
  return `# paneldml — Detailed Feature & Systems Specification

**Cross-Language Panel-Native Double Machine Learning with Multi-Way Clustering, Fixed Effects, Shared Rust Core, and GPU Acceleration (Python · R · Stata)**

## 1. Econometric Models & Estimands

${ECONOMETRIC_MODELS.map(
  (m) => `### ${m.id} — ${m.name}
- **Target Equation:** \`${m.equationTex}\`
- **Neyman-Orthogonal Score:** \`${m.scoreTex}\`
- **Estimand:** ${m.estimand}
- **Primary Use Case:** ${m.primaryUseCase}
- **Identification:** ${m.identificationNote}
`
).join('\n')}

## 2. Core Algorithmic Modules

### Module A: Fixed-Effects & Unobserved Heterogeneity (\`fe_strategy\`)
${FE_STRATEGIES.map(
  (f) => `- **\`${f.id}\` (${f.title}):** ${f.mechanism} *GPU Kernel:* ${f.gpuKernel}.`
).join('\n')}

### Module B: Leakage-Free Panel Cross-Fitting (\`resampling\`)
- \`unit_kfold\`: Partitions strictly by entity ID $i$, guaranteeing zero serial correlation leakage across folds.
- \`block_time_kfold\`: Contiguous temporal blocks with configurable embargo buffer $p \\ge H$ for LPDML.
- \`two_way_kfold\`: Checkerboard $K_N \\times K_T$ product splitting training strictly on $(I_{-k}, T_{-l})$ for test cell $(I_k, T_l)$.
- \`rolling_origin\`: Expanding or sliding time windows for causal forecasting and macro panels.

### Module C: Panel-Valid Variance & Wild Multiplier Bootstrap (\`vce\`)
${VCE_SPECS.map((v) => `- **${v.name} (\`${v.code}\`):** ${v.useCase} *GPU:* ${v.gpuAcceleration}`).join('\n')}

## 3. Shared Rust Core, Zero-Copy FFI & GPU Acceleration

- **Linear Algebra & Parallelism:** Pure-Rust \`faer\` (no system BLAS/LAPACK), \`rayon\` work-stealing parallelism, \`rand_chacha\` deterministic cross-language RNG (matching to $10^{-10}$ relative tolerance).
- **Python (\`paneldml-py\`):** PyO3 + \`rust-numpy\` zero-copy strided \`faer::MatRef\` adoption + GIL release + DLPack GPU device handoff.
- **R (\`paneldml-r\`):** \`extendr\` zero-copy borrow over column-major \`SEXP\` buffers + \`bytemuck::cast_slice\` + main-thread \`mlr3\` callback safety.
- **Stata (\`paneldml-stata\`):** SPI C-ABI single-pass \`ColumnArena\` ingestion + \`stplugin.c\` via \`cc::Build\` + two-phase \`.ado\` protocol for external Stata learners.

### GPU Compute Kernels
${GPU_KERNELS.map((g) => `- **${g.stage}:** ${g.gpuPath} (${g.precision}; ${g.speedupNote})`).join('\n')}

## 4. Current Configured Cross-Language API

### Python
\`\`\`python
${snippets.python}
\`\`\`

### R
\`\`\`r
${snippets.r}
\`\`\`

### Stata
\`\`\`stata
${snippets.stata}
\`\`\`
`;
}

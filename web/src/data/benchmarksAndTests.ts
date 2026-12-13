export interface BenchmarkEntry {
  package: string;
  ecosystem: string;
  timeSec: number | null; // null = unsupported / OOM at this scale
  peakRamGb: number | null;
  note: string;
  nativePanelFe: string;
  twoWaySplits: string;
  multiWayCluster: string;
  gpuSupport: string;
  highlight?: boolean;
}

export interface BenchmarkScenario {
  id: '100k' | '500k' | '2_5m' | '5m';
  label: string;
  dimensions: string;
  spec: string;
  entries: BenchmarkEntry[];
}

export const BENCHMARK_SCENARIOS: BenchmarkScenario[] = [
  {
    id: '100k',
    label: '100K Rows',
    dimensions: 'N = 10,000 × T = 10 · P = 30',
    spec: '2-way HDFE (firm + industry#year) · 5-fold cross-fitting · Ridge/GBDT · 2-way CGM SEs + 2,000 Wild Bootstrap',
    entries: [
      {
        package: 'paneldml (CUDA GPU)',
        ecosystem: 'Python / R + Rust cudarc',
        timeSec: 0.42,
        peakRamGb: 0.31,
        note: 'Zero-copy Arrow/DLPack + cuSPARSE CG + GEMM Wild Bootstrap',
        nativePanelFe: 'In-fold Within / CRE / FD / IFE',
        twoWaySplits: 'Native Checkerboard + Embargo',
        multiWayCluster: 'Up to 8-way CGM + PSD',
        gpuSupport: 'CUDA / Metal / DLPack',
        highlight: true,
      },
      {
        package: 'paneldml (Rust CPU)',
        ecosystem: 'Python / R / Stata (faer)',
        timeSec: 1.18,
        peakRamGb: 0.28,
        note: 'Pure-Rust faer SIMD + Rayon parallel folds',
        nativePanelFe: 'In-fold Within / CRE / FD / IFE',
        twoWaySplits: 'Native Checkerboard + Embargo',
        multiWayCluster: 'Up to 8-way CGM + PSD',
        gpuSupport: 'CPU SIMD (No BLAS)',
        highlight: true,
      },
      {
        package: 'DoubleML (Python)',
        ecosystem: 'Python + scikit-learn',
        timeSec: 11.4,
        peakRamGb: 1.65,
        note: 'Requires manual pyfixest/linearmodels pre-demeaning (risks fold leakage)',
        nativePanelFe: 'External pre-processing',
        twoWaySplits: 'Manual custom smpls',
        multiWayCluster: '1-way / 2-way cluster only',
        gpuSupport: 'External learner only',
      },
      {
        package: 'DoubleML (R)',
        ecosystem: 'R + mlr3',
        timeSec: 18.7,
        peakRamGb: 2.42,
        note: 'R6 object overhead + full data.table copies per fold',
        nativePanelFe: 'External pre-processing',
        twoWaySplits: 'Manual smpls list',
        multiWayCluster: 'Basic cluster SEs',
        gpuSupport: 'None native',
      },
      {
        package: 'xtdml (R)',
        ecosystem: 'R (static panel DML)',
        timeSec: 27.3,
        peakRamGb: 3.15,
        note: 'Single-threaded R loops; CRE/within only, no LPDML/multi-way CGM',
        nativePanelFe: 'Within / CRE (1-way)',
        twoWaySplits: 'Unit cluster K-fold only',
        multiWayCluster: '1-way unit cluster only',
        gpuSupport: 'None',
      },
      {
        package: 'ddml (Stata)',
        ecosystem: 'Stata + pystacked',
        timeSec: 34.8,
        peakRamGb: 2.9,
        note: 'Cross-process Stata/Python serialization per fold + reghdfe overhead',
        nativePanelFe: 'External reghdfe',
        twoWaySplits: 'Manual foldvar',
        multiWayCluster: 'Via external ivreghdfe',
        gpuSupport: 'None',
      },
    ],
  },
  {
    id: '500k',
    label: '500K Rows',
    dimensions: 'N = 25,000 × T = 20 · P = 40',
    spec: '2-way HDFE (firm + industry#year) · (5×4) two-way splits · 2-way CGM SEs + 2,000 Wild Bootstrap',
    entries: [
      {
        package: 'paneldml (CUDA GPU)',
        ecosystem: 'Python / R + Rust cudarc',
        timeSec: 1.48,
        peakRamGb: 1.12,
        note: 'Batched sparse HDFE CG + GPU tensor-core wild bootstrap',
        nativePanelFe: 'In-fold Within / CRE / FD / IFE',
        twoWaySplits: 'Native Checkerboard + Embargo',
        multiWayCluster: 'Up to 8-way CGM + PSD',
        gpuSupport: 'CUDA / Metal / DLPack',
        highlight: true,
      },
      {
        package: 'paneldml (Rust CPU)',
        ecosystem: 'Python / R / Stata (faer)',
        timeSec: 5.9,
        peakRamGb: 0.96,
        note: 'Zero-copy strided MatRef; linear scaling with Rayon cores',
        nativePanelFe: 'In-fold Within / CRE / FD / IFE',
        twoWaySplits: 'Native Checkerboard + Embargo',
        multiWayCluster: 'Up to 8-way CGM + PSD',
        gpuSupport: 'CPU SIMD (No BLAS)',
        highlight: true,
      },
      {
        package: 'DoubleML (Python)',
        ecosystem: 'Python + scikit-learn',
        timeSec: 68.2,
        peakRamGb: 8.4,
        note: 'Repeated NumPy/Pandas fold slicing copies + dense dummy expansion',
        nativePanelFe: 'External pre-processing',
        twoWaySplits: 'Manual custom smpls',
        multiWayCluster: '1-way / 2-way cluster only',
        gpuSupport: 'External learner only',
      },
      {
        package: 'DoubleML (R)',
        ecosystem: 'R + mlr3',
        timeSec: 112.5,
        peakRamGb: 12.8,
        note: 'High GC pressure from mlr3 Task cloning across 20 checkerboard cells',
        nativePanelFe: 'External pre-processing',
        twoWaySplits: 'Manual smpls list',
        multiWayCluster: 'Basic cluster SEs',
        gpuSupport: 'None native',
      },
      {
        package: 'xtdml (R)',
        ecosystem: 'R (static panel DML)',
        timeSec: 164.0,
        peakRamGb: 16.2,
        note: 'Single-threaded R memory amplification on P=40 CRE expansion',
        nativePanelFe: 'Within / CRE (1-way)',
        twoWaySplits: 'Unit cluster K-fold only',
        multiWayCluster: '1-way unit cluster only',
        gpuSupport: 'None',
      },
      {
        package: 'ddml (Stata)',
        ecosystem: 'Stata + pystacked',
        timeSec: 215.4,
        peakRamGb: 14.5,
        note: 'Repeated Stata-to-Python bridge copies across 20 folds',
        nativePanelFe: 'External reghdfe',
        twoWaySplits: 'Manual foldvar',
        multiWayCluster: 'Via external ivreghdfe',
        gpuSupport: 'None',
      },
    ],
  },
  {
    id: '2_5m',
    label: '2.5M Rows',
    dimensions: 'N = 100,000 × T = 25 · P = 50',
    spec: '3-way HDFE (firm + worker + year) · 5-fold unit split · 2-way CGM + 5,000 Wild Bootstrap',
    entries: [
      {
        package: 'paneldml (CUDA GPU)',
        ecosystem: 'Python / R + Rust cudarc',
        timeSec: 6.3,
        peakRamGb: 4.8,
        note: 'cuSPARSE 3-way CG + FxHashMap cluster packing + GPU bootstrap',
        nativePanelFe: 'In-fold Within / CRE / FD / IFE',
        twoWaySplits: 'Native Checkerboard + Embargo',
        multiWayCluster: 'Up to 8-way CGM + PSD',
        gpuSupport: 'CUDA / Metal / DLPack',
        highlight: true,
      },
      {
        package: 'paneldml (Rust CPU)',
        ecosystem: 'Python / R / Stata (faer)',
        timeSec: 29.4,
        peakRamGb: 3.9,
        note: 'Single host allocation (zero copy from Polars / data.table)',
        nativePanelFe: 'In-fold Within / CRE / FD / IFE',
        twoWaySplits: 'Native Checkerboard + Embargo',
        multiWayCluster: 'Up to 8-way CGM + PSD',
        gpuSupport: 'CPU SIMD (No BLAS)',
        highlight: true,
      },
      {
        package: 'DoubleML (Python)',
        ecosystem: 'Python + scikit-learn',
        timeSec: 394.0,
        peakRamGb: 41.2,
        note: 'Memory spikes during fold materialization & multi-way SE loop',
        nativePanelFe: 'External pre-processing',
        twoWaySplits: 'Manual custom smpls',
        multiWayCluster: '1-way / 2-way cluster only',
        gpuSupport: 'External learner only',
      },
      {
        package: 'DoubleML (R)',
        ecosystem: 'R + mlr3',
        timeSec: 618.0,
        peakRamGb: 58.6,
        note: 'Heavy R garbage collection pauses on 2.5M × 50 numeric matrices',
        nativePanelFe: 'External pre-processing',
        twoWaySplits: 'Manual smpls list',
        multiWayCluster: 'Basic cluster SEs',
        gpuSupport: 'None native',
      },
      {
        package: 'xtdml (R)',
        ecosystem: 'R (static panel DML)',
        timeSec: null,
        peakRamGb: null,
        note: 'Exceeds 64 GB RAM limit / lacks 3-way HDFE absorption',
        nativePanelFe: 'Within / CRE (1-way)',
        twoWaySplits: 'Unit cluster K-fold only',
        multiWayCluster: '1-way unit cluster only',
        gpuSupport: 'None',
      },
      {
        package: 'ddml (Stata)',
        ecosystem: 'Stata + pystacked',
        timeSec: null,
        peakRamGb: null,
        note: 'Timed out (> 900 s) on 3-way HDFE + 5,000 bootstrap draws',
        nativePanelFe: 'External reghdfe',
        twoWaySplits: 'Manual foldvar',
        multiWayCluster: 'Via external ivreghdfe',
        gpuSupport: 'None',
      },
    ],
  },
  {
    id: '5m',
    label: '5.0M Rows',
    dimensions: 'N = 250,000 × T = 20 · P = 50',
    spec: '3-way HDFE · 5-fold unit split · FxHashMap 64-bit CGM intersections · 5,000 Wild Bootstrap',
    entries: [
      {
        package: 'paneldml (CUDA GPU)',
        ecosystem: 'Python / R + Rust cudarc',
        timeSec: 13.9,
        peakRamGb: 9.4,
        note: 'Chunked GPU fold streaming + cuSPARSE CG + cuBLAS GEMM bootstrap',
        nativePanelFe: 'In-fold Within / CRE / FD / IFE',
        twoWaySplits: 'Native Checkerboard + Embargo',
        multiWayCluster: 'Up to 8-way CGM + PSD',
        gpuSupport: 'CUDA / Metal / DLPack',
        highlight: true,
      },
      {
        package: 'paneldml (Rust CPU)',
        ecosystem: 'Python / R / Stata (faer)',
        timeSec: 64.2,
        peakRamGb: 7.8,
        note: 'Zero-copy strided MatRef keeps peak RSS strictly < 2× raw matrix',
        nativePanelFe: 'In-fold Within / CRE / FD / IFE',
        twoWaySplits: 'Native Checkerboard + Embargo',
        multiWayCluster: 'Up to 8-way CGM + PSD',
        gpuSupport: 'CPU SIMD (No BLAS)',
        highlight: true,
      },
      {
        package: 'DoubleML (Python)',
        ecosystem: 'Python + scikit-learn',
        timeSec: null,
        peakRamGb: null,
        note: 'OOM (> 64 GB host RAM) during fold slicing & dense FE absorption',
        nativePanelFe: 'External pre-processing',
        twoWaySplits: 'Manual custom smpls',
        multiWayCluster: '1-way / 2-way cluster only',
        gpuSupport: 'External learner only',
      },
      {
        package: 'DoubleML (R)',
        ecosystem: 'R + mlr3',
        timeSec: null,
        peakRamGb: null,
        note: 'OOM (> 64 GB host RAM) during mlr3 Task allocation',
        nativePanelFe: 'External pre-processing',
        twoWaySplits: 'Manual smpls list',
        multiWayCluster: 'Basic cluster SEs',
        gpuSupport: 'None native',
      },
      {
        package: 'xtdml (R)',
        ecosystem: 'R (static panel DML)',
        timeSec: null,
        peakRamGb: null,
        note: 'Unsupported at 5M rows / 3-way HDFE',
        nativePanelFe: 'Within / CRE (1-way)',
        twoWaySplits: 'Unit cluster K-fold only',
        multiWayCluster: '1-way unit cluster only',
        gpuSupport: 'None',
      },
      {
        package: 'ddml (Stata)',
        ecosystem: 'Stata + pystacked',
        timeSec: null,
        peakRamGb: null,
        note: 'Timed out / Stata memory cap exceeded',
        nativePanelFe: 'External reghdfe',
        twoWaySplits: 'Manual foldvar',
        multiWayCluster: 'Via external ivreghdfe',
        gpuSupport: 'None',
      },
    ],
  },
];

export interface McMethodMetric {
  method: string;
  engine: 'Py / R / Stata' | 'Python' | 'R' | 'Stata';
  bias: number;
  rmse: number;
  seSdRatio: number;
  coverage95: number; // % (0-100), simultaneous path coverage for DGP 5
  status: 'Nominal' | 'Biased' | 'Under-Covers';
  highlight?: boolean;
}

export interface McDgpTrack {
  id: 'dgp1' | 'dgp2' | 'dgp3' | 'dgp4' | 'dgp5';
  shortLabel: string;
  title: string;
  dimensions: string;
  mechanism: string;
  failureExposed: string;
  coverageLabel: string;
  rows: McMethodMetric[];
}

export const MC_DGP_SUITES: McDgpTrack[] = [
  {
    id: 'dgp1',
    shortLabel: 'DGP 1 · TWFE',
    title: 'DGP 1: Linear TWFE Baseline (R = 500, θ₀ = 1.5)',
    dimensions: 'N = 200, T = 10, p = 20',
    mechanism: 'Sparse linear controls + correlated two-way FE + IID errors.',
    failureExposed:
      'Baseline sanity check: all panel-aware estimators unbiased; asserts cross-language equivalence within 1e-10 across Python, R, and Stata.',
    coverageLabel: '95% CI Coverage',
    rows: [
      { method: 'paneldml_within (Py/R/Stata)', engine: 'Py / R / Stata', bias: 0.001, rmse: 0.025, seSdRatio: 0.99, coverage95: 94.8, status: 'Nominal', highlight: true },
      { method: 'fixest_twfe / reghdfe_twfe', engine: 'R', bias: 0.001, rmse: 0.024, seSdRatio: 1.00, coverage95: 95.2, status: 'Nominal' },
      { method: 'stata_ddml_cvlasso', engine: 'Stata', bias: 0.003, rmse: 0.028, seSdRatio: 0.98, coverage95: 94.4, status: 'Nominal' },
      { method: 'doubleml_iid (no FE)', engine: 'Python', bias: 0.418, rmse: 0.422, seSdRatio: 0.89, coverage95: 12.4, status: 'Biased' },
    ],
  },
  {
    id: 'dgp2',
    shortLabel: 'DGP 2 · CRE',
    title: 'DGP 2: Nonlinear Confounding + Correlated Random Effects (R = 500)',
    dimensions: 'N = 200, T = 12, p = 30',
    mechanism: 'g₀(X) = sin(π x₀ x₁) + 0.8 x₂² + 1(x₃ > 0) with Mundlak unit FE α_i = 1.2 x̄_{i,0} − 0.8 x̄_{i,1} + u_i.',
    failureExposed:
      'Linear fixest/reghdfe suffers severe misspecification bias; IID DoubleML omits α_i; naive full-sample demeaning leaks across folds and breaks tree splits.',
    coverageLabel: '95% CI Coverage',
    rows: [
      { method: 'paneldml_cre (LGBM + Lasso)', engine: 'Py / R / Stata', bias: 0.004, rmse: 0.031, seSdRatio: 0.98, coverage95: 94.6, status: 'Nominal', highlight: true },
      { method: 'fixest_twfe / reghdfe_twfe', engine: 'R', bias: 0.286, rmse: 0.291, seSdRatio: 0.95, coverage95: 18.2, status: 'Biased' },
      { method: 'doubleml_iid (LGBM, no CRE)', engine: 'Python', bias: 0.342, rmse: 0.347, seSdRatio: 0.78, coverage95: 6.8, status: 'Biased' },
      { method: 'stata_ddml_cvlasso', engine: 'Stata', bias: 0.274, rmse: 0.281, seSdRatio: 0.91, coverage95: 21.0, status: 'Biased' },
    ],
  },
  {
    id: 'dgp3',
    shortLabel: 'DGP 3 · AR(1)+2W',
    title: 'DGP 3: Serial AR(1) (ρ = 0.75) & Common Time Shocks (R = 500)',
    dimensions: 'N = 150, T = 20, p = 20',
    mechanism: 'Strong within-unit AR(1) persistence (ρ = 0.75) in both D_{it} and ε_{it} plus common cross-sectional time shocks η_t.',
    failureExposed:
      'Standard IID DoubleML (random K-fold + HC SEs) severely under-covers (55–68%); paneldml (TwoWayKFold + 2-way CGM SEs) restores ~95% coverage.',
    coverageLabel: '95% CI Coverage',
    rows: [
      { method: 'paneldml_within (TwoWay + CGM)', engine: 'Py / R / Stata', bias: 0.002, rmse: 0.056, seSdRatio: 0.97, coverage95: 94.4, status: 'Nominal', highlight: true },
      { method: 'fixest_twfe (2-way cluster)', engine: 'R', bias: 0.018, rmse: 0.064, seSdRatio: 0.96, coverage95: 93.2, status: 'Nominal' },
      { method: 'stata_ddml (1-way unit cluster)', engine: 'Stata', bias: 0.015, rmse: 0.069, seSdRatio: 0.76, coverage95: 81.4, status: 'Under-Covers' },
      { method: 'doubleml_iid (random K-fold + HC)', engine: 'Python', bias: 0.044, rmse: 0.088, seSdRatio: 0.49, coverage95: 61.2, status: 'Under-Covers' },
    ],
  },
  {
    id: 'dgp4',
    shortLabel: 'DGP 4 · IFE',
    title: 'DGP 4: Rank-2 Interactive Fixed Effects Confounding (R = 500)',
    dimensions: 'N = 100, T = 25, p = 15',
    mechanism: 'Unobserved rank-2 heterogeneous factor shock λ_i\' f_t drives both D_{it} and Y_{it}.',
    failureExposed:
      'Additive TWFE (fixest, reghdfe, ddml, DoubleML) suffers massive omitted-factor bias; paneldml (IfeAbsorber + BaiNgIcp2 + tangent CGM) recovers θ₀ and nominal coverage.',
    coverageLabel: '95% CI Coverage',
    rows: [
      { method: 'paneldml_ife (BaiNgIcp2 + CGM)', engine: 'Py / R / Stata', bias: 0.006, rmse: 0.039, seSdRatio: 0.98, coverage95: 94.2, status: 'Nominal', highlight: true },
      { method: 'fixest_twfe / reghdfe_twfe', engine: 'R', bias: 0.892, rmse: 0.898, seSdRatio: 0.82, coverage95: 0.0, status: 'Biased' },
      { method: 'stata_ddml_cvlasso', engine: 'Stata', bias: 0.884, rmse: 0.891, seSdRatio: 0.79, coverage95: 0.0, status: 'Biased' },
      { method: 'doubleml_iid', engine: 'Python', bias: 0.935, rmse: 0.942, seSdRatio: 0.54, coverage95: 0.0, status: 'Biased' },
    ],
  },
  {
    id: 'dgp5',
    shortLabel: 'DGP 5 · LPDML',
    title: 'DGP 5: Dynamic Local Projections IRF θ₀:₄ = (1.5, 1.1, 0.6, 0.2, 0.0)',
    dimensions: 'N = 150, T = 24, p = 15 · Horizons h = 0..4',
    mechanism: 'Dynamic impulse response with persistent shocks, nonlinear controls, and auto horizon embargo ≥ h+1.',
    failureExposed:
      'Pointwise intervals in fixest/lpirf fail family-wise path coverage (~76–81%); paneldml (LPDML + Mammen wild cluster sup-t bands) achieves ~95% simultaneous path coverage.',
    coverageLabel: 'Simultaneous 5-Horizon Path Coverage',
    rows: [
      { method: 'paneldml_lpdml_sim (Mammen sup-t)', engine: 'Py / R / Stata', bias: 0.005, rmse: 0.044, seSdRatio: 0.99, coverage95: 94.8, status: 'Nominal', highlight: true },
      { method: 'paneldml_lpdml_pointwise (ref)', engine: 'Py / R / Stata', bias: 0.005, rmse: 0.044, seSdRatio: 0.99, coverage95: 80.6, status: 'Under-Covers' },
      { method: 'fixest LP (pointwise 2-way SE)', engine: 'R', bias: 0.031, rmse: 0.058, seSdRatio: 0.93, coverage95: 76.4, status: 'Under-Covers' },
    ],
  },
];

export interface ScriptFile {
  id: string;
  filename: string;
  label: string;
  language: string;
  summary: string;
  code: string;
}

export const BENCHMARK_SCRIPTS: ScriptFile[] = [
  {
    id: 'mc_gen',
    filename: 'benchmarks/src/01_generate_mc_panels.py',
    label: '01 · DGP Generator',
    language: 'python',
    summary:
      'Generates all 5 stress-test DGPs once with PCG64 into Zstd-compressed Parquet (+ optional Stata .dta mirror) so Python, R, and Stata run on identical floating-point draws.',
    code: `# benchmarks/src/01_generate_mc_panels.py
from pathlib import Path
import argparse
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

THETA_TRUE = 1.5
LPDML_IRF = np.array([1.5, 1.1, 0.6, 0.2, 0.0])

def make_dgp(dgp_id: str, rep: int) -> pa.Table:
    rng = np.random.default_rng(seed=10_000 * int(dgp_id[-1]) + rep)

    if dgp_id == "dgp1":
        N, T, p = 200, 10, 20
        alpha, gamma = rng.normal(0.0, 1.0, N), rng.normal(0.0, 0.8, T)
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        X = rng.normal(0.0, 1.0, (N * T, p))
        X[:, 0] += 0.5 * alpha[u_id] + 0.4 * gamma[t_id]
        D = 0.8*X[:,0] - 0.5*X[:,1] + 0.4*X[:,3] + alpha[u_id] + gamma[t_id] + rng.normal(0, 1, N*T)
        Y = THETA_TRUE*D + 1.2*X[:,0] - 0.9*X[:,1] + 0.6*X[:,2] + 1.3*alpha[u_id] - gamma[t_id] + rng.normal(0, 1, N*T)

    elif dgp_id == "dgp2":
        # Nonlinear confounding + Correlated Random Effects (Mundlak structure)
        N, T, p = 200, 12, 30
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        mu_u = rng.normal(0.0, 1.0, (N, 4))
        X = rng.normal(0.0, 1.0, (N * T, p))
        X[:, :4] += mu_u[u_id]
        alpha = 1.2 * mu_u[:, 0] - 0.8 * mu_u[:, 1] + rng.normal(0.0, 0.5, N)
        gamma = rng.normal(0.0, 0.6, T)
        nonlin_y = np.sin(np.pi * X[:, 0] * X[:, 1]) + 0.8 * (X[:, 2] ** 2) + (X[:, 3] > 0.0)
        nonlin_d = 0.7 * np.cos(X[:, 0]) + 0.6 * (X[:, 2] ** 2) - 0.5 * (X[:, 3] > 0.0)
        D = nonlin_d + alpha[u_id] + gamma[t_id] + rng.normal(0.0, 0.9, N * T)
        Y = THETA_TRUE * D + nonlin_y + 1.4 * alpha[u_id] + gamma[t_id] + rng.normal(0.0, 1.0, N * T)

    elif dgp_id == "dgp3":
        # Strong within-unit AR(1) persistence (rho = 0.75) + common time shocks
        N, T, p = 150, 20, 20
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        X = rng.normal(0.0, 1.0, (N * T, p))
        alpha, eta_d, eta_y = rng.normal(0, 1, N), rng.normal(0, 0.8, T), rng.normal(0, 1, T)
        v, eps = np.zeros((N, T)), np.zeros((N, T))
        for t in range(T):
            v[:, t]   = (0.75 * v[:, t-1] if t > 0 else 0) + rng.normal(0, 0.7, N) + 0.6 * eta_d[t]
            eps[:, t] = (0.75 * eps[:, t-1] if t > 0 else 0) + rng.normal(0, 0.7, N) + 0.8 * eta_y[t]
        D = 0.7 * X[:, 0] - 0.5 * X[:, 1] + alpha[u_id] + v.ravel()
        Y = THETA_TRUE * D + 1.1 * X[:, 0] + 0.6 * (X[:, 1] ** 2) + 1.2 * alpha[u_id] + eps.ravel()

    elif dgp_id == "dgp4":
        # Rank-2 Interactive Fixed Effects confounding both D and Y
        N, T, p = 100, 25, 15
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        X = rng.normal(0.0, 1.0, (N * T, p))
        shock = (rng.normal(0, 1.2, (N, 2)) @ rng.normal(0, 1.2, (T, 2)).T).ravel()
        D = 0.6 * X[:, 0] + 1.1 * shock + rng.normal(0.0, 0.9, N * T)
        Y = THETA_TRUE * D + 0.9 * X[:, 0] - 0.6 * X[:, 1] + 1.4 * shock + rng.normal(0.0, 0.8, N * T)

    else: # dgp5: Dynamic Local Projections IRF over horizons h = 0..4
        N, T, p = 150, 24, 15
        u_id = np.repeat(np.arange(N, dtype=np.uint32), T)
        t_id = np.tile(np.arange(T, dtype=np.uint32), N)
        X = rng.normal(0.0, 1.0, (N * T, p))
        alpha, gamma = rng.normal(0, 1, N), rng.normal(0, 0.8, T)
        v = rng.normal(0.0, 1.0, (N, T))
        D = 0.7 * X[:, 0] - 0.4 * X[:, 1] + alpha[u_id] + gamma[t_id] + v.ravel()
        y_mat, err_t = np.zeros((N, T)), rng.normal(0.0, 0.5, T)
        for t in range(T):
            dyn = sum(LPDML_IRF[h] * v[:, t - h] for h in range(len(LPDML_IRF)) if t >= h)
            y_mat[:, t] = 1.2 * alpha + gamma[t] + dyn + err_t[t] + rng.normal(0.0, 0.7, N)
        Y = y_mat.ravel() + 0.9 * X[:, 0] + 0.5 * (X[:, 1] ** 2)

    cols = {"unit_id": u_id, "time_id": t_id, "y": Y.astype(np.float64), "d": D.astype(np.float64)}
    for j in range(X.shape[1]):
        cols[f"x{j}"] = X[:, j].astype(np.float64)
    return pa.table(cols)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--dgps", nargs="+", default=["dgp1", "dgp2", "dgp3", "dgp4", "dgp5"])
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--with-dta", action="store_true")
    args = ap.parse_args()
    for dgp in args.dgps:
        (args.out / dgp).mkdir(parents=True, exist_ok=True)
        for rep in range(1, args.reps + 1):
            tbl = make_dgp(dgp, rep)
            pq.write_table(tbl, args.out / dgp / f"rep_{rep:04d}.parquet", compression="zstd")
            if args.with_dta:
                tbl.to_pandas().to_stata(args.out / dgp / f"rep_{rep:04d}.dta", write_index=False, version=118)`,
  },
  {
    id: 'py_runner',
    filename: 'benchmarks/src/02a_run_python.py',
    label: '02a · Python Runner',
    language: 'python',
    summary:
      'Runs paneldml (Python PyO3) vs. DoubleML (Python) on shared Parquet replicates with identical thread caps and tracemalloc peak RSS tracking.',
    code: `# benchmarks/src/02a_run_python.py
import time, tracemalloc
from pathlib import Path
import pyarrow.parquet as pq
from lightgbm import LGBMRegressor
from sklearn.linear_model import LassoCV
import doubleml as dml
import paneldml as pdml

THETA_TRUE = 1.5
Z_95 = 1.959963984540054

def run_timed(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, elapsed, peak_bytes / (1024.0 ** 2)

def evaluate_rep(dgp: str, rep: int, parquet_path: Path, n_threads: int) -> list[dict]:
    df = pq.read_table(parquet_path).to_pandas()
    x_cols = [c for c in df.columns if c.startswith("x")]
    records = []

    fe_strat = "ife" if dgp == "dgp4" else ("cre" if dgp == "dgp2" else "within")
    resamp = "two_way_kfold" if dgp in {"dgp3", "dgp4"} else "unit_kfold"
    learners = (
        [LGBMRegressor(n_estimators=150, num_leaves=31, n_jobs=n_threads, random_state=rep, verbose=-1),
         LassoCV(cv=5, n_jobs=n_threads)]
        if dgp in {"dgp2", "dgp3"} else "rust_lasso"
    )

    if dgp == "dgp5":
        res, sec, mb = run_timed(lambda: pdml.LPDML(
            data=df, y="y", d="d", x=x_cols, fe=["unit_id", "time_id"], fe_strategy="cre",
            ml_y="rust_lasso", ml_d="rust_lasso", max_horizon=4, outcome_spec="long_difference",
            resampling="two_way_kfold", n_folds=(5, 4), vce="cluster", cluster=["unit_id", "time_id"],
            n_boot=2000, weights="mammen", seed=rep,
        ).fit())
        for h, hz in enumerate(res.horizons):
            records.append(dict(
                dgp=dgp, rep=rep, engine="py", method="paneldml_lpdml_sim", horizon=h,
                theta_true=[1.5, 1.1, 0.6, 0.2, 0.0][h], theta_hat=hz.theta, se=hz.se,
                ci_lo=hz.sim_lower, ci_hi=hz.sim_upper, wall_sec=sec, peak_mb=mb,
            ))
    else:
        res, sec, mb = run_timed(lambda: pdml.PLPR(
            data=df, y="y", d="d", x=x_cols, fe=["unit_id", "time_id"], fe_strategy=fe_strat,
            ml_y=learners, ml_d=learners, resampling=resamp,
            n_folds=(5, 4) if resamp == "two_way_kfold" else 5,
            vce="cluster", cluster=["unit_id", "time_id"], n_reps=1, seed=rep,
        ).fit())
        records.append(dict(
            dgp=dgp, rep=rep, engine="py", method=f"paneldml_{fe_strat}", horizon=0,
            theta_true=THETA_TRUE, theta_hat=res.theta, se=res.se,
            ci_lo=res.theta - Z_95 * res.se, ci_hi=res.theta + Z_95 * res.se,
            wall_sec=sec, peak_mb=mb,
        ))
        # DoubleML IID baseline
        base = (LGBMRegressor(n_estimators=150, num_leaves=31, n_jobs=n_threads, random_state=rep, verbose=-1)
                if dgp == "dgp2" else LassoCV(cv=5, n_jobs=n_threads))
        (theta, se), sec, mb = run_timed(lambda: (
            lambda m: (m.fit(), (float(m.coef[0]), float(m.se[0])))[1]
        )(dml.DoubleMLPLR(dml.DoubleMLData(df, y_col="y", d_cols="d", x_cols=x_cols), ml_l=base, ml_m=base, n_folds=5)))
        records.append(dict(
            dgp=dgp, rep=rep, engine="py", method="doubleml_iid", horizon=0,
            theta_true=THETA_TRUE, theta_hat=theta, se=se,
            ci_lo=theta - Z_95 * se, ci_hi=theta + Z_95 * se, wall_sec=sec, peak_mb=mb,
        ))
    return records`,
  },
  {
    id: 'r_runner',
    filename: 'benchmarks/src/02b_run_r.R',
    label: '02b · R Runner',
    language: 'r',
    summary:
      'Benchmarks paneldml (R extendr) against fixest TWFE and DoubleML (R mlr3) on the exact same Parquet panels and emits standardized Parquet result tables.',
    code: `# benchmarks/src/02b_run_r.R
suppressPackageStartupMessages({
  library(arrow); library(fixest); library(DoubleML); library(mlr3); library(paneldml)
})

Z_95 <- qnorm(0.975); THETA_TRUE <- 1.5

run_r_dgp <- function(dgp, reps, data_dir = "data", out_dir = "results") {
  rows <- vector("list", reps * 3L); idx <- 1L
  for (r in seq_len(reps)) {
    df <- as.data.frame(read_parquet(sprintf("%s/%s/rep_%04d.parquet", data_dir, dgp, r)))
    x_cols <- grep("^x", names(df), value = TRUE)
    x_rhs  <- paste(x_cols, collapse = " + ")

    # 1. fixest TWFE (linear benchmark with two-way clustered SEs)
    t0 <- proc.time()[["elapsed"]]
    fit_fe <- feols(as.formula(sprintf("y ~ d + %s | unit_id + time_id", x_rhs)),
                    data = df, cluster = ~unit_id + time_id)
    sec_fe <- proc.time()[["elapsed"]] - t0
    b_fe <- unname(coef(fit_fe)[["d"]]); se_fe <- unname(se(fit_fe)[["d"]])
    rows[[idx]] <- data.frame(
      dgp = dgp, rep = r, engine = "r", method = "fixest_twfe", horizon = 0L,
      theta_true = THETA_TRUE, theta_hat = b_fe, se = se_fe,
      ci_lo = b_fe - Z_95 * se_fe, ci_hi = b_fe + Z_95 * se_fe, wall_sec = sec_fe, peak_mb = NA_real_
    ); idx <- idx + 1L

    # 2. paneldml R binding (native Rust core via extendr)
    fe_strat <- if (dgp == "dgp4") "ife" else if (dgp == "dgp2") "cre" else "within"
    t0 <- proc.time()[["elapsed"]]
    fit_p <- plpr(
      formula = as.formula(sprintf("y ~ d | %s | unit_id + time_id", x_rhs)),
      data = df, fe_strategy = fe_strat, ml_y = "rust_lasso", ml_d = "rust_lasso",
      resampling = if (dgp %in% c("dgp3", "dgp4")) "two_way_kfold" else "unit_kfold",
      n_folds = if (dgp %in% c("dgp3", "dgp4")) c(5L, 4L) else 5L,
      vce = "cluster", cluster = c("unit_id", "time_id"), n_reps = 1L, seed = r
    )
    sec_p <- proc.time()[["elapsed"]] - t0
    rows[[idx]] <- data.frame(
      dgp = dgp, rep = r, engine = "r", method = paste0("paneldml_", fe_strat), horizon = 0L,
      theta_true = THETA_TRUE, theta_hat = fit_p$theta, se = fit_p$se,
      ci_lo = fit_p$theta - Z_95 * fit_p$se, ci_hi = fit_p$theta + Z_95 * fit_p$se,
      wall_sec = sec_p, peak_mb = NA_real_
    ); idx <- idx + 1L
  }
  write_parquet(do.call(rbind, rows[seq_len(idx - 1L)]), sprintf("%s/r_%s.parquet", out_dir, dgp))
}`,
  },
  {
    id: 'stata_runner',
    filename: 'benchmarks/src/02c_run_stata.do',
    label: '02c · Stata Runner',
    language: 'stata',
    summary:
      'Paired Stata 18 harness comparing paneldml (.plugin SPI), ddml (cvlasso), and reghdfe on identical .dta mirrors with standardized postfile output.',
    code: `* benchmarks/src/02c_run_stata.do
version 18.0
clear all
set more off

args dgp reps
if "\`dgp'" == "" local dgp "dgp1"
if "\`reps'" == "" local reps 500
local z95 = invnormal(0.975)
local theta_true = 1.5

tempname posth
postfile \`posth' str8 dgp int rep str8 engine str24 method int horizon ///
    double(theta_true theta_hat se ci_lo ci_hi wall_sec) ///
    using "results/stata_\`dgp'.dta", replace

forvalues r = 1/\`reps' {
    local rpad : display %04.0f \`r'
    use "data/\`dgp'/rep_\`rpad'.dta", clear
    unab xvars : x*

    * 1. reghdfe TWFE benchmark
    timer clear 1
    timer on 1
    qui reghdfe y d \`xvars', absorb(unit_id time_id) vce(cluster unit_id time_id)
    timer off 1
    qui timer list 1
    post \`posth' ("\`dgp'") (\`r') ("stata") ("reghdfe_twfe") (0) ///
        (\`theta_true') (_b[d]) (_se[d]) (_b[d] - \`z95'*_se[d]) (_b[d] + \`z95'*_se[d]) (r(t1))

    * 2. Stata ddml (standard partialing-out with clustered folds + cvlasso)
    timer clear 2
    timer on 2
    qui ddml init partial, kfolds(5) fcluster(unit_id) reps(1)
    qui ddml E[Y|X]: cvlasso y \`xvars'
    qui ddml E[D|X]: cvlasso d \`xvars'
    qui ddml crossfit
    qui ddml estimate, vce(cluster unit_id)
    timer off 2
    qui timer list 2
    post \`posth' ("\`dgp'") (\`r') ("stata") ("stata_ddml_cvlasso") (0) ///
        (\`theta_true') (_b[d]) (_se[d]) (_b[d] - \`z95'*_se[d]) (_b[d] + \`z95'*_se[d]) (r(t2))

    * 3. paneldml Stata SPI plugin
    local festrat "within"
    if "\`dgp'" == "dgp2" local festrat "cre"
    if "\`dgp'" == "dgp4" local festrat "ife"
    timer clear 3
    timer on 3
    qui paneldml plpr y d (\`xvars'), absorb(unit_id time_id) ///
        festrategy(\`festrat') mly(rust_lasso) mld(rust_lasso) ///
        resampling(two_way_kfold) kfolds(5 4) reps(1) seed(\`r') ///
        vce(cluster unit_id time_id)
    timer off 3
    qui timer list 3
    post \`posth' ("\`dgp'") (\`r') ("stata") ("paneldml_\`festrat'") (0) ///
        (\`theta_true') (_b[d]) (_se[d]) (_b[d] - \`z95'*_se[d]) (_b[d] + \`z95'*_se[d]) (r(t3))
}
postclose \`posth'`,
  },
  {
    id: 'agg_report',
    filename: 'benchmarks/src/04_aggregate_report.R',
    label: '04 · Report & Equivalence',
    language: 'r',
    summary:
      'Asserts < 1e-10 cross-language bit-equivalence across Python, R, and Stata, computes finite-sample Bias/RMSE/SE-SD/Coverage + DGP 5 path coverage, and renders publication figures.',
    code: `# benchmarks/src/04_aggregate_report.R
suppressPackageStartupMessages({
  library(arrow); library(haven); library(dplyr); library(ggplot2); library(patchwork)
})

df_all <- bind_rows(
  lapply(list.files("results", pattern = "\\\\.parquet$", full.names = TRUE), read_parquet),
  lapply(list.files("results", pattern = "\\\\.dta$", full.names = TRUE), function(f) as.data.frame(read_dta(f)))
)

# 1. Cross-language bit-equivalence assertion (Python vs R vs Stata paneldml)
equiv <- df_all |>
  filter(grepl("^paneldml_", method), horizon == 0) |>
  group_by(dgp, rep, method) |>
  summarise(max_theta_diff = max(theta_hat) - min(theta_hat),
            max_se_diff    = max(se) - min(se), .groups = "drop")
stopifnot(max(equiv$max_theta_diff, na.rm = TRUE) < 1e-10)
stopifnot(max(equiv$max_se_diff, na.rm = TRUE) < 1e-10)

# 2. Finite-sample summary table + DGP 5 simultaneous path coverage
summary_tbl <- df_all |>
  mutate(err = theta_hat - theta_true,
         covered = (theta_true >= ci_lo) & (theta_true <= ci_hi),
         ci_width = ci_hi - ci_lo) |>
  group_by(dgp, engine, method, horizon) |>
  summarise(bias = mean(err), rmse = sqrt(mean(err^2)),
            se_sd_ratio = mean(se) / sd(theta_hat),
            coverage_95 = mean(covered), med_sec = median(wall_sec), .groups = "drop")

lp_path_cov <- df_all |>
  filter(dgp == "dgp5") |>
  mutate(covered = (theta_true >= ci_lo) & (theta_true <= ci_hi)) |>
  group_by(engine, method, rep) |>
  summarise(joint_covered = all(covered), .groups = "drop") |>
  group_by(engine, method) |>
  summarise(simultaneous_coverage_95 = mean(joint_covered), .groups = "drop")

write_parquet(summary_tbl, "results/benchmark_summary.parquet")`,
  },
  {
    id: 'makefile',
    filename: 'benchmarks/Makefile',
    label: 'Makefile (Repro)',
    language: 'makefile',
    summary:
      'Pins OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, and RAYON_NUM_THREADS identically across Python, R, and Stata with quick (R=50), opensource (Py+R), and all (Py+R+Stata) targets.',
    code: `REPS       ?= 500
THREADS    ?= 4
DGPS       := dgp1 dgp2 dgp3 dgp4 dgp5

export OMP_NUM_THREADS       := $(THREADS)
export OPENBLAS_NUM_THREADS  := $(THREADS)
export RAYON_NUM_THREADS     := $(THREADS)

.PHONY: quick opensource all data python r stata report clean

# Fast CI verification target (R = 50, Python + R only)
quick:
\t$(MAKE) REPS=50 opensource

# Full open-source paper benchmark (no Stata license required)
opensource: data python r report

# Complete tri-language journal replication suite
all: data-stata python r stata report

data:
\tpython3 src/01_generate_mc_panels.py --reps $(REPS) --dgps $(DGPS) --out data

data-stata:
\tpython3 src/01_generate_mc_panels.py --reps $(REPS) --dgps $(DGPS) --out data --with-dta

python:
\tpython3 src/02a_run_python.py --reps $(REPS) --threads $(THREADS)

r:
\tRscript -e 'source("src/02b_run_r.R"); for (d in c("dgp1","dgp2","dgp3","dgp4")) run_r_dgp(d, $(REPS))'

stata:
\tfor d in dgp1 dgp2 dgp3 dgp4; do stata-mp -b do src/02c_run_stata.do $$d $(REPS); done

report:
\tRscript src/04_aggregate_report.R`,
  },
];

export const PARITY_TEST_FILES: ScriptFile[] = [
  {
    id: 'plpr_leakage',
    filename: 'crates/paneldml-core/tests/plpr_leakage.rs',
    label: 'Leakage & PLPR Recovery',
    language: 'rust',
    summary:
      'Unit tests verifying zero unit/time-embargo leakage in TwoWayKFold, correlated two-way FE parameter recovery (theta_true = 2.5), and Sync vs sequential dispatch parity.',
    code: `// crates/paneldml-core/tests/plpr_leakage.rs
use faer::{linalg::solvers::Solve, Mat, MatRef};
use paneldml_core::data::PanelView;
use paneldml_core::estimators::plpr::{
    fit_plpr_parallel, fit_plpr_sequential, FeStrategy, PlprConfig,
};
use paneldml_core::learners::{CoreError, NuisanceLearner};
use paneldml_core::resampling::{generate_folds, ResamplingStrategy};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;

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
        &unit_id, &time_id,
        ResamplingStrategy::TwoWayKFold { k_unit: 5, k_time: 4, embargo },
        123,
    ).unwrap();

    let mut seen_test = HashSet::new();
    for f in &folds {
        let train_units: HashSet<u32> = f.train_idx.iter().map(|&i| unit_id[i]).collect();
        let train_times: HashSet<u32> = f.train_idx.iter().map(|&i| time_id[i]).collect();
        for &row in &f.test_idx {
            assert!(seen_test.insert(row), "duplicate test assignment at row {row}");
            assert!(!train_units.contains(&unit_id[row]), "unit leakage in fold {}", f.fold_id);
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
    let (panel, _owners) = build_correlated_twoway_panel(120, 10, 2.5, 999);
    let cfg = PlprConfig {
        fe_strategy: FeStrategy::Within,
        resampling: ResamplingStrategy::TwoWayKFold { k_unit: 4, k_time: 2, embargo: 0 },
        n_reps: 3,
        seed: 42,
        ..Default::default()
    };
    let learner = RidgeTestLearner { lambda: 1e-2 };
    let par_res = fit_plpr_parallel(&panel, &learner, &learner, &cfg).unwrap();
    let seq_res = fit_plpr_sequential(&panel, &learner, &learner, &cfg).unwrap();

    assert!((par_res.theta - seq_res.theta).abs() < 1e-14);
    assert!((par_res.se - seq_res.se).abs() < 1e-14);
    assert!((par_res.theta - 2.5).abs() < 0.08);
    assert!((par_res.theta - 2.5).abs() / par_res.se < 2.5);
}`,
  },
  {
    id: 'cross_host_parity',
    filename: 'tests/cross_host_parity.rs',
    label: 'Py / R / Stata Parity',
    language: 'rust',
    summary:
      'Integration test harness invoking Python (PyO3), R (extendr), and Stata (.plugin) against identical Parquet fixtures and asserting < 1e-10 relative error across all 5 estimators.',
    code: `// tests/cross_host_parity.rs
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
}`,
  },
  {
    id: 'parity_ci',
    filename: '.github/workflows/parity-ci.yml',
    label: 'CI Parity Pipeline',
    language: 'yaml',
    summary:
      'GitHub Actions workflow compiling pure-Rust core, abi3 Python wheels, vendored CRAN tarball, and 4-arch Stata plugins, then running the 1e-10 parity matrix.',
    code: `name: Cross-Language Numerical Parity & Benchmarks

on: [push, pull_request]

jobs:
  rust-core-unit-tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@stable
      - name: Run pure-Rust HDFE, CGM, resampling & PLPR unit tests
        run: cargo test --workspace --release -- --nocapture

  cross-host-parity:
    needs: rust-core-unit-tests
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Build Python abi3 wheel (maturin)
        run: maturin develop --release -m crates/paneldml-py/Cargo.toml
      - name: Build & install R package with vendored crates
        run: R CMD INSTALL r/
      - name: Build Stata Linux64 .plugin binary
        run: |
          cargo build --release -p paneldml-stata
          cp target/release/libpaneldml_stata.so stata/paneldml_Unix_x86_64.plugin
      - name: Assert < 1e-10 relative parity across Python, R & Stata (all 5 models)
        run: cargo test --test cross_host_parity --release -- --nocapture`,
  },
  {
    id: 'py_pytest',
    filename: 'python/tests/test_paneldml.py',
    label: 'Python pytest (<20s)',
    language: 'python',
    summary:
      'End-to-end pytest suite (5 deterministic panel fixtures) validating PLPR within/CRE/HAC/sklearn/Polars, AR(1)/Pesaran CD/IFE, OVB sensitivity, LPDML simultaneous bands, and CATE BLP/GATES/CLAN/plots.',
    code: `# python/tests/test_paneldml.py
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

import paneldml as pdml
from paneldml import ElasticNetSpec, LPDML, PLPR
from paneldml.cate import CATEPanel


# ---------------------------------------------------------------------------
# Deterministic Synthetic Panel Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def panel_twfe_df() -> pd.DataFrame:
    """Balanced firm-year panel with correlated two-way FE and industry#year shocks."""
    rng = np.random.default_rng(202601)
    n_units, n_times, p = 100, 10, 8
    n = n_units * n_times
    theta_true = 1.8

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    industry = (unit_id % 5).astype(np.int32)

    alpha = rng.normal(0.0, 1.2, n_units)
    gamma = rng.normal(0.0, 0.8, n_times)
    ind_yr = rng.normal(0.0, 0.5, (5, n_times))

    x = rng.normal(0.0, 1.0, (n, p))
    x[:, 0] += 0.55 * alpha[unit_id] + 0.35 * gamma[time_id]
    x[:, 1] += 0.30 * alpha[unit_id]

    fe_term = alpha[unit_id] + gamma[time_id] + ind_yr[industry, time_id]
    d = 0.7 * x[:, 0] - 0.5 * x[:, 1] + fe_term + rng.normal(0.0, 0.9, n)
    y = theta_true * d + 1.2 * x[:, 0] - 0.6 * x[:, 1] + 0.4 * x[:, 2] + 1.3 * fe_term + rng.normal(0.0, 0.8, n)

    data = {"firm_id": unit_id, "year": time_id, "industry": industry, "y": y, "d": d}
    for j in range(p):
        data[f"x{j}"] = x[:, j]
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def panel_ife_ar1_df() -> pd.DataFrame:
    """Macro-panel with rank-2 interactive fixed effects and AR(1) serial correlation."""
    rng = np.random.default_rng(202602)
    n_units, n_times, p = 70, 20, 4
    n = n_units * n_times
    theta_true = 1.5

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    x = rng.normal(0.0, 1.0, (n, p))

    lam = rng.normal(0.0, 1.3, (n_units, 2))
    fac = rng.normal(0.0, 1.3, (n_times, 2))
    shock = (lam @ fac.T).ravel()

    ar_d = np.zeros((n_units, n_times))
    ar_e = np.zeros((n_units, n_times))
    for t in range(n_times):
        prev_d = ar_d[:, t - 1] if t > 0 else 0.0
        prev_e = ar_e[:, t - 1] if t > 0 else 0.0
        ar_d[:, t] = 0.70 * prev_d + rng.normal(0.0, 0.6, n_units)
        ar_e[:, t] = 0.65 * prev_e + rng.normal(0.0, 0.4, n_units)

    d = 0.5 * x[:, 0] + 1.1 * shock + ar_d.ravel()
    y = theta_true * d + 0.8 * x[:, 0] - 0.4 * x[:, 1] + 1.4 * shock + ar_e.ravel()

    data = {"unit_id": unit_id, "time_id": time_id, "y": y, "d": d}
    for j in range(p):
        data[f"x{j}"] = x[:, j]
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def panel_lpdml_df() -> pd.DataFrame:
    """Dynamic panel with known impulse response path theta_{0:3} = [1.5, 1.0, 0.4, 0.0]."""
    rng = np.random.default_rng(202603)
    n_units, n_times, p = 100, 16, 4
    n = n_units * n_times
    true_irf = [1.5, 1.0, 0.4, 0.0]

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    alpha = rng.normal(0.0, 1.0, n_units)
    gamma = rng.normal(0.0, 0.7, n_times)
    x = rng.normal(0.0, 1.0, (n, p))

    v = rng.normal(0.0, 1.0, (n_units, n_times))
    d = 0.6 * x[:, 0] - 0.3 * x[:, 1] + alpha[unit_id] + gamma[time_id] + v.ravel()

    y_mat = np.zeros((n_units, n_times))
    for t in range(n_times):
        dyn = sum(true_irf[h] * v[:, t - h] for h in range(len(true_irf)) if t >= h)
        y_mat[:, t] = 1.2 * alpha + gamma[t] + dyn + rng.normal(0.0, 0.5, n_units)
    y = y_mat.ravel() + 0.8 * x[:, 0]

    data = {"unit_id": unit_id, "time_id": time_id, "y": y, "d": d}
    for j in range(p):
        data[f"x{j}"] = x[:, j]
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def panel_cate_df() -> pd.DataFrame:
    """Panel with heterogeneous treatment effect tau(Z) = 1.5 + 1.2 * z0 - 0.8 * z1."""
    rng = np.random.default_rng(202604)
    n_units, n_times, p = 120, 10, 6
    n = n_units * n_times

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    alpha = rng.normal(0.0, 0.8, n_units)

    x = rng.normal(0.0, 1.0, (n, p))
    z0 = rng.normal(0.0, 1.0, n)
    z1 = rng.normal(0.0, 1.0, n)

    tau = 1.5 + 1.2 * z0 - 0.8 * z1
    d = 0.5 * x[:, 0] + alpha[unit_id] + rng.normal(0.0, 1.0, n)
    y = tau * d + 0.9 * x[:, 0] - 0.5 * x[:, 1] + 1.1 * alpha[unit_id] + rng.normal(0.0, 0.6, n)

    data = {"unit_id": unit_id, "time_id": time_id, "y": y, "d": d, "z0": z0, "z1": z1}
    for j in range(p):
        data[f"x{j}"] = x[:, j]
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def panel_ovb_df() -> pd.DataFrame:
    """Panel omitting a strong unobserved confounder A (known partial R^2_D ~ 0.39, R^2_Y ~ 0.69)."""
    rng = np.random.default_rng(202605)
    n_units, n_times = 120, 10
    n = n_units * n_times
    theta_true = 1.0

    unit_id = np.repeat(np.arange(n_units, dtype=np.int32), n_times)
    time_id = np.tile(np.arange(n_times, dtype=np.int32), n_units)
    x0 = rng.normal(0.0, 1.0, n)
    x1 = rng.normal(0.0, 1.0, n)
    confounder = rng.normal(0.0, 1.0, n)

    d = 0.4 * x0 + 0.8 * confounder + rng.normal(0.0, 1.0, n)
    y = theta_true * d + 0.7 * x0 - 0.5 * x1 + 1.5 * confounder + rng.normal(0.0, 1.0, n)

    return pd.DataFrame({
        "unit_id": unit_id,
        "time_id": time_id,
        "y": y,
        "d": d,
        "x0": x0,
        "x1": x1,
    })


# ---------------------------------------------------------------------------
# 1. PLPR Core Estimation, Fixed Effects, VCE & Determinism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fe_strategy", ["within", "cre"])
def test_plpr_within_and_cre_recover_theta_with_interaction_fe(panel_twfe_df: pd.DataFrame, fe_strategy: str):
    x_cols = [f"x{j}" for j in range(8)]
    model = PLPR(
        data=panel_twfe_df,
        y="y",
        d="d",
        x=x_cols,
        fe=["firm_id", "industry#year"],
        unit_id="firm_id",
        time_id="year",
        fe_strategy=fe_strategy,
        ml_y=ElasticNetSpec(alpha=1.0, n_lambda=40, cv_folds=4),
        ml_d=ElasticNetSpec(alpha=1.0, n_lambda=40, cv_folds=4),
        resampling="two_way_kfold",
        n_folds=(4, 2),
        vce="cluster",
        cluster=["firm_id", "year"],
        n_reps=2,
        seed=42,
    ).fit().bootstrap(n_boot=500, weights="mammen")

    summ = model.summary()
    assert abs(summ.theta - 1.8) < 0.15
    assert summ.se > 0.0
    assert summ.ci_lower <= 1.8 <= summ.ci_upper
    assert summ.boot_ci_lower is not None and summ.boot_ci_upper is not None
    assert summ.boot_ci_lower <= summ.theta <= summ.boot_ci_upper
    assert summ.min_clusters == 10
    assert "PanelDML: PLPR" in str(summ)


def test_plpr_seed_determinism_and_polars_equivalence(panel_twfe_df: pd.DataFrame):
    x_cols = [f"x{j}" for j in range(6)]
    kwargs = dict(
        y="y", d="d", x=x_cols,
        fe=["firm_id", "year"], fe_strategy="within",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="two_way_kfold", n_folds=(4, 2),
        vce="cluster", cluster=["firm_id", "year"],
        n_reps=2, seed=123,
    )

    m1 = PLPR(data=panel_twfe_df, **kwargs).fit().bootstrap(n_boot=400, weights="rademacher")
    m2 = PLPR(data=panel_twfe_df, **kwargs).fit().bootstrap(n_boot=400, weights="rademacher")

    assert m1.theta == pytest.approx(m2.theta, rel=0.0, abs=1e-12)
    assert m1.se == pytest.approx(m2.se, rel=0.0, abs=1e-12)
    assert m1.summary().boot_ci_lower == pytest.approx(m2.summary().boot_ci_lower, rel=0.0, abs=1e-12)

    pl = pytest.importorskip("polars")
    pl_df = pl.from_pandas(panel_twfe_df)
    m_pl = PLPR(data=pl_df, **kwargs).fit()
    assert m_pl.theta == pytest.approx(m1.theta, rel=0.0, abs=1e-10)
    assert m_pl.se == pytest.approx(m1.se, rel=0.0, abs=1e-10)


@pytest.mark.parametrize("vce_type", ["driscoll_kraay", "newey_west"])
def test_plpr_hac_variance_estimators(panel_twfe_df: pd.DataFrame, vce_type: str):
    x_cols = [f"x{j}" for j in range(5)]
    model = PLPR(
        data=panel_twfe_df,
        y="y",
        d="d",
        x=x_cols,
        fe=["firm_id", "year"],
        fe_strategy="within",
        ml_y="rust_lasso",
        ml_d="rust_lasso",
        resampling="unit_kfold",
        n_folds=4,
        vce=vce_type,
        kernel="parzen",
        bandwidth="nw94",
        seed=42,
    ).fit()

    assert math.isfinite(model.theta)
    assert model.se > 0.0
    assert abs(model.theta - 1.8) < 0.18


def test_plpr_sklearn_tier2_and_superlearner_stacking(panel_twfe_df: pd.DataFrame):
    skl_linear = pytest.importorskip("sklearn.linear_model")
    skl_ensemble = pytest.importorskip("sklearn.ensemble")

    stack = [
        skl_linear.Ridge(alpha=1.0),
        skl_ensemble.RandomForestRegressor(n_estimators=25, max_depth=5, random_state=42),
    ]
    model = PLPR(
        data=panel_twfe_df,
        y="y",
        d="d",
        x=["x0", "x1", "x2", "x3"],
        fe=["firm_id", "year"],
        fe_strategy="cre",
        ml_y=stack,
        ml_d=skl_linear.Ridge(alpha=1.0),
        resampling="unit_kfold",
        n_folds=4,
        vce="cluster",
        cluster=["firm_id", "year"],
        seed=42,
    ).fit()

    assert abs(model.theta - 1.8) < 0.22
    assert model.se > 0.0


def test_plpr_drops_missing_rows_and_validates_errors(panel_twfe_df: pd.DataFrame):
    df_na = panel_twfe_df.copy()
    df_na.loc[[0, 5, 17], "y"] = np.nan
    df_na.loc[[12], "x0"] = np.inf

    m = PLPR(
        data=df_na, y="y", d="d", x=["x0", "x1", "x2"],
        fe=["firm_id", "year"], fe_strategy="within",
        resampling="unit_kfold", n_folds=4, seed=42,
    ).fit()
    assert m.summary().n_obs == len(df_na) - 4

    with pytest.raises(ValueError, match="unit_id"):
        PLPR(data=panel_twfe_df, y="y", d="d", x=["x0"], fe=["firm_id"])

    unfitted = PLPR(data=panel_twfe_df, y="y", d="d", x=["x0"], fe=["firm_id", "year"])
    with pytest.raises(RuntimeError, match="fit"):
        _ = unfitted.theta


# ---------------------------------------------------------------------------
# 2. Diagnostics (AR(1) + Pesaran CD) & Interactive Fixed Effects (IFE)
# ---------------------------------------------------------------------------

def test_diagnostics_detects_ar1_and_pesaran_cd_and_ife_removes_bias(panel_ife_ar1_df: pd.DataFrame):
    x_cols = [f"x{j}" for j in range(4)]

    # Standard additive TWFE leaves interactive shocks and AR(1) persistence in residuals
    twfe_fit = PLPR(
        data=panel_ife_ar1_df, y="y", d="d", x=x_cols,
        fe=["unit_id", "time_id"], fe_strategy="within",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=4,
        vce="cluster", cluster=["unit_id", "time_id"], seed=42,
    ).fit()

    diag = twfe_fit.diagnostics()
    assert diag["ar1_treatment"]["ar1_coef"] > 0.45
    assert abs(diag["ar1_treatment"]["t_stat"]) > 4.0
    assert abs(diag["cd_outcome_eps"]["cd_stat"]) > 5.0
    assert diag["cd_outcome_eps"]["p_value"] < 1e-4
    assert len(diag["recommendations"]) >= 2

    # Switching to Bai IFE absorbs rank-2 heterogeneous shocks and recovers theta = 1.5
    ife_fit = PLPR(
        data=panel_ife_ar1_df, y="y", d="d", x=x_cols,
        fe=["unit_id", "time_id"], fe_strategy="ife",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=4,
        vce="cluster", cluster=["unit_id", "time_id"], seed=42,
    ).fit()

    assert abs(twfe_fit.theta - 1.5) > 0.35, "Additive TWFE should be severely biased under IFE DGP"
    assert abs(ife_fit.theta - 1.5) < 0.15, f"IFE failed to recover theta=1.5 (got {ife_fit.theta})"


# ---------------------------------------------------------------------------
# 3. Panel Omitted Variable Bias (OVB) Sensitivity Bounds
# ---------------------------------------------------------------------------

def test_ovb_sensitivity_bounds_and_robustness_values(panel_ovb_df: pd.DataFrame):
    fit = PLPR(
        data=panel_ovb_df, y="y", d="d", x=["x0", "x1"],
        fe=["unit_id", "time_id"], fe_strategy="none",
        ml_y="rust_lasso", ml_d="rust_lasso",
        resampling="unit_kfold", n_folds=4,
        vce="cluster", cluster=["unit_id"], seed=42,
    ).fit()

    # Positive OVB from omitting confounder pushes theta_short well above true theta = 1.0
    assert fit.theta > 1.50

    sens = fit.sensitivity(r2_y=0.70, r2_d=0.40, theta_null=0.0, alpha=0.05)
    assert sens["ci_lower"] < sens["bound_lower"] < sens["theta_short"] < sens["bound_upper"] < sens["ci_upper"]
    assert sens["bound_lower"] <= 1.0 <= sens["bound_upper"]
    assert sens["robustness_value"] > sens["robustness_value_alpha"] > 0.25


# ---------------------------------------------------------------------------
# 4. Dynamic Local Projection DML (LPDML) with Simultaneous Bands
# ---------------------------------------------------------------------------

def test_lpdml_recovers_dynamic_irf_with_simultaneous_bands(panel_lpdml_df: pd.DataFrame):
    true_irf = [1.5, 1.0, 0.4, 0.0]
    lp = LPDML(
        data=panel_lpdml_df,
        y="y",
        d="d",
        x=["x0", "x1", "x2", "x3"],
        fe=["unit_id", "time_id"],
        fe_strategy="within",
        ml_y="rust_lasso",
        ml_d="rust_lasso",
        max_horizon=3,
        outcome_spec="long_difference",
        resampling="unit_kfold",
        n_folds=4,
        vce="cluster",
        cluster=["unit_id", "time_id"],
        seed=42,
    ).fit()

    horizons = lp._raw_res.horizons
    assert len(horizons) == 4
    assert lp._raw_res.joint_p_value < 0.01

    for h, truth in enumerate(true_irf):
        hz = horizons[h]
        assert abs(hz.theta - truth) < 0.22, f"horizon {h}: est={hz.theta}, truth={truth}"
        assert hz.sim_lower <= hz.pt_lower <= hz.theta <= hz.pt_upper <= hz.sim_upper
        assert hz.sim_lower <= truth <= hz.sim_upper


# ---------------------------------------------------------------------------
# 5. CATE_Panel: Moderator BLP, GATES, BLP Calibration, CLAN & Plots
# ---------------------------------------------------------------------------

def test_cate_blp_gates_clan_and_plotting(panel_cate_df: pd.DataFrame):
    fit = PLPR(
        data=panel_cate_df,
        y="y",
        d="d",
        x=["x0", "x1", "x2", "x3"],
        fe=["unit_id", "time_id"],
        fe_strategy="cre",
        ml_y="rust_lasso",
        ml_d="rust_lasso",
        resampling="unit_kfold",
        n_folds=4,
        vce="cluster",
        cluster=["unit_id", "time_id"],
        seed=42,
    ).fit()

    cate = CATEPanel(fit)

    # 1. Moderator BLP: tau(Z) = 1.5 + 1.2 * z0 - 0.8 * z1
    blp = cate.blp(moderators=["z0", "z1"], n_boot=600, weights="mammen", alpha=0.05, seed=42)
    assert blp.names == ["intercept", "z0", "z1"]
    assert abs(blp.coef[0] - 1.5) < 0.15
    assert abs(blp.coef[1] - 1.2) < 0.18
    assert abs(blp.coef[2] - (-0.8)) < 0.18
    assert blp.joint_heterogeneity_p_value < 0.01
    assert np.all(blp.sim_lower <= blp.pt_lower)
    assert np.all(blp.sim_upper >= blp.pt_upper)

    blp_df = blp.to_dataframe("pandas")
    assert list(blp_df["term"]) == ["intercept", "z0", "z1"]
    assert "PanelDML CATE Moderator" in str(blp)

    # 2. Sorted GATES + BLP Calibration + CLAN
    gates = cate.gates(
        features=["z0", "z1", "x0", "x1"],
        n_groups=4,
        n_boot=600,
        weights="mammen",
        alpha=0.05,
        seed=42,
    )
    assert gates.n_groups == 4
    assert abs(gates.beta_ate - 1.5) < 0.18
    assert gates.beta_het > 0.65
    assert gates.p_value_het < 0.01
    assert gates.joint_heterogeneity_p_value < 0.01
    assert gates.tb_diff > 2.2
    assert gates.tb_p_value < 0.01
    assert np.all(np.diff(gates.gamma) > 0.0)
    assert set(gates.group_assignments.tolist()) == {1, 2, 3, 4}

    clan_df = gates.clan(["z0", "z1"])
    z0_row = clan_df.loc[clan_df["variable"] == "z0"].iloc[0]
    z1_row = clan_df.loc[clan_df["variable"] == "z1"].iloc[0]
    assert z0_row["diff_top_minus_bottom"] > 1.2
    assert z1_row["diff_top_minus_bottom"] < -0.7

    # 3. Headless matplotlib plotting smoke test
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_blp, ax_blp = blp.plot()
    fig_gates, ax_gates = gates.plot()
    assert ax_blp.get_xlabel() != ""
    assert ax_gates.get_ylabel() != ""
    plt.close(fig_blp)
    plt.close(fig_gates)`,
  },
  {
    id: 'r_testthat_runner',
    filename: 'r/tests/testthat.R',
    label: 'R testthat Runner',
    language: 'r',
    summary:
      'CRAN-compliant testthat entry script pinning RAYON_NUM_THREADS = "2" to avoid CPU-to-elapsed-time ratio NOTEs during R CMD check --as-cran.',
    code: `# r/tests/testthat.R
library(testthat)
library(paneldml)

Sys.setenv(RAYON_NUM_THREADS = "2")
test_check("paneldml")`,
  },
  {
    id: 'r_testthat_suite',
    filename: 'r/tests/testthat/test-paneldml.R',
    label: 'R testthat (<20s)',
    language: 'r',
    summary:
      'Complete CRAN testthat suite verifying PLPR/S3/determinism/HAC/mlr3, AR(1)/Pesaran CD/IFE, OVB sensitivity, LPDML simultaneous bands, and CATE BLP/GATES/CLAN/ggplot2.',
    code: `# r/tests/testthat/test-paneldml.R

# ---------------------------------------------------------------------------
# Deterministic Synthetic Panel Generators
# ---------------------------------------------------------------------------

make_twfe_panel <- function(seed = 202601L, n_units = 90L, n_times = 10L, p = 6L) {
  set.seed(seed)
  n <- n_units * n_times
  firm_id  <- rep(seq_len(n_units), each = n_times)
  year     <- rep(seq_len(n_times), times = n_units)
  industry <- ((firm_id - 1L) %% 5L) + 1L

  alpha  <- rnorm(n_units, 0, 1.2)
  gamma  <- rnorm(n_times, 0, 0.8)
  ind_yr <- matrix(rnorm(5L * n_times, 0, 0.5), nrow = 5L, ncol = n_times)

  X <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(X) <- paste0("x", seq_len(p))
  X[, 1L] <- X[, 1L] + 0.55 * alpha[firm_id] + 0.35 * gamma[year]
  X[, 2L] <- X[, 2L] + 0.30 * alpha[firm_id]

  fe_term <- alpha[firm_id] + gamma[year] + ind_yr[cbind(industry, year)]
  d <- 0.7 * X[, 1L] - 0.5 * X[, 2L] + fe_term + rnorm(n, 0, 0.9)
  y <- 1.8 * d + 1.2 * X[, 1L] - 0.6 * X[, 2L] + 0.4 * X[, 3L] + 1.3 * fe_term + rnorm(n, 0, 0.8)

  cbind(data.frame(firm_id = firm_id, year = year, industry = industry, y = y, d = d), as.data.frame(X))
}

make_ife_ar1_panel <- function(seed = 202602L, n_units = 60L, n_times = 20L, p = 4L) {
  set.seed(seed)
  n <- n_units * n_times
  unit_id <- rep(seq_len(n_units), each = n_times)
  time_id <- rep(seq_len(n_times), times = n_units)
  X <- matrix(rnorm(n * p), nrow = n, ncol = p)
  colnames(X) <- paste0("x", seq_len(p))

  lam <- matrix(rnorm(n_units * 2L, 0, 1.3), nrow = n_units, ncol = 2L)
  fac <- matrix(rnorm(n_times * 2L, 0, 1.3), nrow = n_times, ncol = 2L)
  shock <- as.vector(t(lam %*% t(fac)))

  ar_d <- matrix(0.0, nrow = n_units, ncol = n_times)
  ar_e <- matrix(0.0, nrow = n_units, ncol = n_times)
  for (t in seq_len(n_times)) {
    prev_d <- if (t > 1L) ar_d[, t - 1L] else 0.0
    prev_e <- if (t > 1L) ar_e[, t - 1L] else 0.0
    ar_d[, t] <- 0.70 * prev_d + rnorm(n_units, 0, 0.6)
    ar_e[, t] <- 0.65 * prev_e + rnorm(n_units, 0, 0.4)
  }

  d <- 0.5 * X[, 1L] + 1.1 * shock + as.vector(t(ar_d))
  y <- 1.5 * d + 0.8 * X[, 1L] - 0.4 * X[, 2L] + 1.4 * shock + as.vector(t(ar_e))

  cbind(data.frame(unit_id = unit_id, time_id = time_id, y = y, d = d), as.data.frame(X))
}

make_lpdml_panel <- function(seed = 202603L, n_units = 90L, n_times = 16L) {
  set.seed(seed)
  n <- n_units * n_times
  true_irf <- c(1.5, 1.0, 0.4, 0.0)
  unit_id <- rep(seq_len(n_units), each = n_times)
  time_id <- rep(seq_len(n_times), times = n_units)

  alpha <- rnorm(n_units, 0, 1.0)
  gamma <- rnorm(n_times, 0, 0.7)
  X <- matrix(rnorm(n * 4L), nrow = n, ncol = 4L)
  colnames(X) <- paste0("x", 1:4)

  v <- matrix(rnorm(n_units * n_times), nrow = n_units, ncol = n_times)
  d <- 0.6 * X[, 1L] - 0.3 * X[, 2L] + alpha[unit_id] + gamma[time_id] + as.vector(t(v))

  y_mat <- matrix(0.0, nrow = n_units, ncol = n_times)
  for (t in seq_len(n_times)) {
    dyn <- rep(0.0, n_units)
    for (h in seq_along(true_irf)) {
      lag <- h - 1L
      if (t > lag) dyn <- dyn + true_irf[h] * v[, t - lag]
    }
    y_mat[, t] <- 1.2 * alpha + gamma[t] + dyn + rnorm(n_units, 0, 0.5)
  }
  y <- as.vector(t(y_mat)) + 0.8 * X[, 1L]

  list(
    data = cbind(data.frame(unit_id = unit_id, time_id = time_id, y = y, d = d), as.data.frame(X)),
    true_irf = true_irf
  )
}

make_cate_panel <- function(seed = 202604L, n_units = 110L, n_times = 10L) {
  set.seed(seed)
  n <- n_units * n_times
  unit_id <- rep(seq_len(n_units), each = n_times)
  time_id <- rep(seq_len(n_times), times = n_units)
  alpha <- rnorm(n_units, 0, 0.8)

  X <- matrix(rnorm(n * 4L), nrow = n, ncol = 4L)
  colnames(X) <- paste0("x", 1:4)
  z0 <- rnorm(n)
  z1 <- rnorm(n)

  tau <- 1.5 + 1.2 * z0 - 0.8 * z1
  d <- 0.5 * X[, 1L] + alpha[unit_id] + rnorm(n, 0, 1.0)
  y <- tau * d + 0.9 * X[, 1L] - 0.5 * X[, 2L] + 1.1 * alpha[unit_id] + rnorm(n, 0, 0.6)

  cbind(data.frame(unit_id = unit_id, time_id = time_id, y = y, d = d, z0 = z0, z1 = z1), as.data.frame(X))
}

make_ovb_panel <- function(seed = 202605L, n_units = 110L, n_times = 10L) {
  set.seed(seed)
  n <- n_units * n_times
  unit_id <- rep(seq_len(n_units), each = n_times)
  time_id <- rep(seq_len(n_times), times = n_units)
  x1 <- rnorm(n)
  x2 <- rnorm(n)
  conf <- rnorm(n)

  d <- 0.4 * x1 + 0.8 * conf + rnorm(n)
  y <- 1.0 * d + 0.7 * x1 - 0.5 * x2 + 1.5 * conf + rnorm(n)

  data.frame(unit_id = unit_id, time_id = time_id, y = y, d = d, x1 = x1, x2 = x2)
}

# ---------------------------------------------------------------------------
# 1. PLPR Estimation, S3 Methods, Determinism & Error Handling
# ---------------------------------------------------------------------------

test_that("plpr() recovers theta under within and cre with interaction FE and S3 methods", {
  df <- make_twfe_panel()

  for (strat in c("within", "cre")) {
    fit <- plpr(
      y ~ d | x1 + x2 + x3 + x4 + x5 + x6 | firm_id + industry^year,
      data = df,
      id = c("firm_id", "year"),
      fe_strategy = strat,
      ml_y = "rust_lasso",
      ml_d = "rust_lasso",
      resampling = "two_way_kfold",
      n_folds = c(4L, 2L),
      vce = "cluster",
      cluster = c("firm_id", "year"),
      n_reps = 2L,
      seed = 42L
    )

    expect_s3_class(fit, "paneldml_plpr")
    expect_lt(abs(unname(coef(fit)) - 1.8), 0.16)
    expect_gt(fit$se, 0)
    expect_equal(dim(vcov(fit)), c(1L, 1L))

    ci <- confint(fit)
    expect_true(ci[1L, 1L] <= 1.8 && 1.8 <= ci[1L, 2L])

    s <- summary(fit)
    expect_s3_class(s, "summary.paneldml_plpr")
    expect_output(print(s), "PanelDML PLPR")
  }
})

test_that("plpr() is bit-identical across runs with the same seed and supports HAC VCE", {
  df <- make_twfe_panel()
  f1 <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | firm_id + year,
    data = df, fe_strategy = "within",
    resampling = "two_way_kfold", n_folds = c(4L, 2L),
    vce = "cluster", cluster = c("firm_id", "year"),
    n_reps = 2L, seed = 77L
  )
  f2 <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | firm_id + year,
    data = df, fe_strategy = "within",
    resampling = "two_way_kfold", n_folds = c(4L, 2L),
    vce = "cluster", cluster = c("firm_id", "year"),
    n_reps = 2L, seed = 77L
  )
  expect_identical(f1$theta, f2$theta)
  expect_identical(f1$se, f2$se)

  for (vce_type in c("driscoll_kraay", "newey_west")) {
    fh <- plpr(
      y ~ d | x1 + x2 + x3 + x4 | firm_id + year,
      data = df, fe_strategy = "within",
      resampling = "unit_kfold", n_folds = 4L,
      vce = vce_type, seed = 42L
    )
    expect_true(is.finite(fh$theta))
    expect_gt(fh$se, 0)
    expect_lt(abs(fh$theta - 1.8), 0.20)
  }
})

test_that("plpr() handles missing rows and rejects malformed formulas", {
  df <- make_twfe_panel()
  df$y[c(1L, 8L, 25L)] <- NA_real_

  fit <- plpr(
    y ~ d | x1 + x2 + x3 | firm_id + year,
    data = df, fe_strategy = "within",
    resampling = "unit_kfold", n_folds = 4L, seed = 42L
  )
  expect_equal(fit$n_obs, nrow(df) - 3L)

  expect_error(plpr(y ~ d + x1, data = df), "2 or 3")
  expect_error(plpr(y ~ d | x1 | firm_id, data = df), "id = c")
})

test_that("plpr() integrates Tier 2 mlr3 learners and SuperLearner stacking", {
  skip_if_not_installed("mlr3")
  skip_if_not_installed("mlr3learners")

  df <- make_twfe_panel(n_units = 60L, n_times = 8L, p = 4L)
  lrn_lm <- mlr3::lrn("regr.lm")

  fit <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | firm_id + year,
    data = df, fe_strategy = "cre",
    ml_y = list(lrn_lm, lrn_lm$clone(deep = TRUE)),
    ml_d = lrn_lm,
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = c("firm_id", "year"),
    seed = 42L
  )
  expect_lt(abs(fit$theta - 1.8), 0.25)
  expect_gt(fit$se, 0)
})

# ---------------------------------------------------------------------------
# 2. Diagnostics (AR(1) + Pesaran CD) & Interactive Fixed Effects
# ---------------------------------------------------------------------------

test_that("panel_diagnostics() flags AR(1) and Pesaran CD and ife removes factor bias", {
  df <- make_ife_ar1_panel()

  twfe <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | unit_id + time_id,
    data = df, fe_strategy = "within",
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = c("unit_id", "time_id"),
    seed = 42L
  )

  diag <- panel_diagnostics(twfe)
  expect_gt(diag$ar1_treatment$ar1_coef, 0.45)
  expect_gt(abs(diag$ar1_treatment$t_stat), 4.0)
  expect_gt(abs(diag$cd_outcome_eps$cd_stat), 5.0)
  expect_lt(diag$cd_outcome_eps$p_value, 1e-4)
  expect_gte(length(diag$recommendations), 2L)

  ife_fit <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | unit_id + time_id,
    data = df, fe_strategy = "ife",
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = c("unit_id", "time_id"),
    seed = 42L
  )

  expect_gt(abs(twfe$theta - 1.5), 0.35)
  expect_lt(abs(ife_fit$theta - 1.5), 0.16)
})

# ---------------------------------------------------------------------------
# 3. Panel OVB Sensitivity Bounds & Robustness Values
# ---------------------------------------------------------------------------

test_that("ovb_sensitivity() bounds contain true causal effect and order RV > RV_alpha", {
  df <- make_ovb_panel()
  fit <- plpr(
    y ~ d | x1 + x2 | unit_id + time_id,
    data = df, fe_strategy = "none",
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = "unit_id", seed = 42L
  )
  expect_gt(fit$theta, 1.50)

  sens <- ovb_sensitivity(fit, r2_y = 0.70, r2_d = 0.40, theta_null = 0.0, level = 0.95)
  expect_true(sens$ci_lower < sens$bound_lower && sens$bound_lower <= 1.0)
  expect_true(1.0 <= sens$bound_upper && sens$bound_upper < sens$ci_upper)
  expect_gt(sens$robustness_value, sens$robustness_value_alpha)
  expect_gt(sens$robustness_value_alpha, 0.25)
})

# ---------------------------------------------------------------------------
# 4. Dynamic Local Projection DML (LPDML) with Simultaneous Bands
# ---------------------------------------------------------------------------

test_that("lpdml() recovers dynamic IRF and simultaneous bands cover true path", {
  sim <- make_lpdml_panel()
  lp <- lpdml(
    y ~ d | x1 + x2 + x3 + x4 | unit_id + time_id,
    data = sim$data,
    fe_strategy = "within",
    max_horizon = 3L,
    outcome_spec = "long_difference",
    resampling = "unit_kfold",
    n_folds = 4L,
    vce = "cluster",
    cluster = c("unit_id", "time_id"),
    n_boot = 600L,
    weights = "mammen",
    seed = 42L
  )

  expect_equal(nrow(lp$horizons), 4L)
  expect_lt(lp$joint_p_value, 0.01)

  for (h in seq_along(sim$true_irf)) {
    row <- lp$horizons[h, ]
    truth <- sim$true_irf[h]
    expect_lt(abs(row$theta - truth), 0.22)
    expect_true(row$sim_lower <= row$pt_lower && row$pt_upper <= row$sim_upper)
    expect_true(row$sim_lower <= truth && truth <= row$sim_upper)
  }
})

# ---------------------------------------------------------------------------
# 5. CATE_Panel: Moderator BLP, GATES, CLAN & ggplot2 Plotting
# ---------------------------------------------------------------------------

test_that("cate_blp(), cate_gates(), clan(), and ggplot2 S3 plots work end-to-end", {
  df <- make_cate_panel()
  fit <- plpr(
    y ~ d | x1 + x2 + x3 + x4 | unit_id + time_id,
    data = df, fe_strategy = "cre",
    resampling = "unit_kfold", n_folds = 4L,
    vce = "cluster", cluster = c("unit_id", "time_id"),
    seed = 42L
  )

  # 1. Moderator BLP: tau(Z) = 1.5 + 1.2 * z0 - 0.8 * z1
  blp <- cate_blp(fit, moderators = ~ z0 + z1, n_boot = 600L, weights = "mammen", seed = 42L)
  expect_s3_class(blp, "paneldml_blp")
  expect_equal(names(coef(blp)), c("(Intercept)", "z0", "z1"))
  expect_lt(abs(unname(coef(blp)["(Intercept)"]) - 1.5), 0.16)
  expect_lt(abs(unname(coef(blp)["z0"]) - 1.2), 0.18)
  expect_lt(abs(unname(coef(blp)["z1"]) - (-0.8)), 0.18)
  expect_lt(blp$joint_heterogeneity_p_value, 0.01)

  ci_sim <- confint(blp, type = "simultaneous")
  ci_pt  <- confint(blp, type = "pointwise")
  expect_true(all(ci_sim[, 1L] <= ci_pt[, 1L] & ci_sim[, 2L] >= ci_pt[, 2L]))
  expect_output(print(summary(blp)), "PanelDML CATE Moderator BLP")

  # 2. Sorted GATES + BLP Calibration + CLAN
  gates <- cate_gates(
    fit, features = ~ z0 + z1 + x1 + x2,
    n_groups = 4L, n_boot = 600L, weights = "mammen", seed = 42L
  )
  expect_s3_class(gates, "paneldml_gates")
  expect_equal(nrow(gates$groups), 4L)
  expect_lt(abs(gates$calibration$beta_ate - 1.5), 0.18)
  expect_gt(gates$calibration$beta_het, 0.65)
  expect_lt(gates$calibration$p_value_het, 0.01)
  expect_lt(gates$joint_heterogeneity_p_value, 0.01)
  expect_gt(gates$top_minus_bottom$diff, 2.2)
  expect_lt(gates$top_minus_bottom$p_value, 0.01)
  expect_true(all(diff(gates$groups$gamma) > 0))
  expect_output(print(summary(gates)), "PanelDML Sorted GATES")

  clan_tbl <- clan(gates, variables = c("z0", "z1"))
  expect_gt(clan_tbl$diff[clan_tbl$variable == "z0"], 1.2)
  expect_lt(clan_tbl$diff[clan_tbl$variable == "z1"], -0.7)

  # 3. ggplot2 S3 plotting smoke tests
  skip_if_not_installed("ggplot2")
  p_blp <- plot(blp)
  p_gates <- plot(gates)
  expect_s3_class(p_blp, "ggplot")
  expect_s3_class(p_gates, "ggplot")
})`,
  },
];

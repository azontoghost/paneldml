import { Download, Image as ImageIcon } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { ApiConfigState } from '../data/specData';
import {
  EDITORIAL_COLORS,
  EDITORIAL_FONTS,
  EditorialCalloutPill,
  EditorialSvgFrame,
  SEQUENTIAL_RISK_RAMP,
} from '../utils/editorialFigureTheme';
import { exportPngWithWatermark, exportSvgWithWatermark } from '../utils/figureExport';
import { MathTex } from './MathTex';
import { GatesCateLab } from './GatesCateLab';
import { RefereeChallengeLab } from './RefereeChallengeLab';
import { ReproducibilityDiffLab } from './ReproducibilityDiffLab';

type DiagTab = 'lpdml' | 'gates' | 'sensitivity' | 'audit';

interface DiagnosticsSectionProps {
  activeConfig: ApiConfigState;
  onApplyFix?: (patch: Partial<ApiConfigState>) => void;
}

interface HorizonPoint {
  h: number;
  theta: number;
  se: number;
}

const LPDML_DATA_LONG_DIFF: HorizonPoint[] = [
  { h: 0, theta: 0.018, se: 0.014 },
  { h: 1, theta: 0.054, se: 0.019 },
  { h: 2, theta: 0.098, se: 0.023 },
  { h: 3, theta: 0.132, se: 0.026 },
  { h: 4, theta: 0.149, se: 0.029 },
  { h: 5, theta: 0.141, se: 0.031 },
  { h: 6, theta: 0.126, se: 0.033 },
  { h: 7, theta: 0.109, se: 0.035 },
  { h: 8, theta: 0.095, se: 0.037 },
];

const LPDML_DATA_LEVEL: HorizonPoint[] = [
  { h: 0, theta: 0.022, se: 0.015 },
  { h: 1, theta: 0.061, se: 0.020 },
  { h: 2, theta: 0.104, se: 0.024 },
  { h: 3, theta: 0.138, se: 0.028 },
  { h: 4, theta: 0.153, se: 0.030 },
  { h: 5, theta: 0.144, se: 0.033 },
  { h: 6, theta: 0.129, se: 0.035 },
  { h: 7, theta: 0.112, se: 0.037 },
  { h: 8, theta: 0.099, se: 0.039 },
];

// Exact Mammen (1993) two-point constants: E[v]=0, E[v^2]=1, E[v^3]=1
const SQRT_5 = Math.sqrt(5);
const MAMMEN_LO = 0.5 * (1 - SQRT_5);
const MAMMEN_HI = 0.5 * (1 + SQRT_5);
const MAMMEN_P_LO = (SQRT_5 + 1) / (2 * SQRT_5);

function mulberry32Diag(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function boxMuller(rng: () => number) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Complementary error function approximation (Abramowitz & Stegun 7.1.26)
function erfcApprox(x: number) {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t *
                              (-1.13520398 +
                                t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
  return x >= 0 ? r : 2 - r;
}

function twoSidedNormalP(z: number) {
  return Math.min(1, Math.max(0, erfcApprox(Math.abs(z) / Math.SQRT2)));
}

// 2-way CGM scalar variance for normalized influence vector phi (already divided by J)
function cgmTwoWayVariance(phi: number[], unitIds: number[], timeIds: number[]): number {
  const n = phi.length;
  const sumSqByKey = (ids: number[]) => {
    const map = new Map<number, number>();
    for (let i = 0; i < n; i++) {
      map.set(ids[i], (map.get(ids[i]) ?? 0) + phi[i]);
    }
    let acc = 0;
    for (const s of map.values()) acc += s * s;
    const g = map.size;
    const adj = g > 1 ? g / (g - 1) : 1;
    return (adj * acc) / (n * n);
  };
  const vUnit = sumSqByKey(unitIds);
  const vTime = sumSqByKey(timeIds);
  let vHc = 0;
  for (let i = 0; i < n; i++) vHc += phi[i] * phi[i];
  vHc /= n * n;
  return Math.max(1e-16, vUnit + vTime - vHc);
}

// Deterministic panel dataset matching crates/paneldml-core/src/sensitivity.rs unit tests:
// True structural effect theta_true = 1.0, confounded by unobserved A_{it} (gamma = 1.5, pi = 0.8)
interface OvbSample {
  yTilde: number[];
  dTilde: number[];
  unitIds: number[];
  timeIds: number[];
  thetaShort: number;
  sensitivityScale: number;
  d2Mean: number;
  sigma2: number;
  eps: number[];
  r2YBenchBase: number;
  r2DBenchBase: number;
}

function buildOvbPanelSample(): OvbSample {
  const rng = mulberry32Diag(4242);
  const nUnits = 45;
  const nTimes = 10;
  const n = nUnits * nTimes;
  const yTilde = new Array<number>(n);
  const dTilde = new Array<number>(n);
  const unitIds = new Array<number>(n);
  const timeIds = new Array<number>(n);
  const yRestricted = new Array<number>(n);
  const dRestricted = new Array<number>(n);

  const unitShockY = Array.from({ length: nUnits }, () => boxMuller(rng) * 0.25);
  const timeShockY = Array.from({ length: nTimes }, () => boxMuller(rng) * 0.18);

  let idx = 0;
  for (let u = 0; u < nUnits; u++) {
    for (let t = 0; t < nTimes; t++) {
      const aObs = boxMuller(rng) * 0.45; // Observed benchmark covariate (e.g. capital / R&D)
      const uUnobs = boxMuller(rng) * 0.35; // Unobserved time-varying confounder
      const vD = boxMuller(rng) * 0.95;
      const eY = boxMuller(rng) * 0.85 + unitShockY[u] + timeShockY[t];

      const dFull = 0.42 * uUnobs + vD;
      const yFull = 1.0 * dFull + 0.55 * uUnobs + eY;

      // Restricted residuals (if observed benchmark covariate aObs were omitted)
      const dRes = dFull + 0.52 * aObs;
      const yRes = yFull + 0.62 * aObs;

      yTilde[idx] = yFull;
      dTilde[idx] = dFull;
      yRestricted[idx] = yRes;
      dRestricted[idx] = dRes;
      unitIds[idx] = u;
      timeIds[idx] = t;
      idx++;
    }
  }

  let d2Sum = 0;
  let dySum = 0;
  for (let i = 0; i < n; i++) {
    d2Sum += dTilde[i] * dTilde[i];
    dySum += dTilde[i] * yTilde[i];
  }
  const d2Mean = d2Sum / n;
  const thetaShort = dySum / d2Sum;
  const eps = yTilde.map((y, i) => y - thetaShort * dTilde[i]);
  const sigma2 = eps.reduce((acc, e) => acc + e * e, 0) / n;
  const sensitivityScale = Math.sqrt(sigma2 / d2Mean);

  // Restricted model benchmarking (exact benchmark_from_restricted_residuals formula)
  let dRes2 = 0;
  let dyRes = 0;
  for (let i = 0; i < n; i++) {
    dRes2 += dRestricted[i] * dRestricted[i];
    dyRes += dRestricted[i] * yRestricted[i];
  }
  const thetaRes = dyRes / dRes2;
  const epsResMse =
    yRestricted.reduce((acc, y, i) => acc + (y - thetaRes * dRestricted[i]) ** 2, 0) / n;
  const dResMse = dRes2 / n;

  const r2YBenchBase = Math.min(0.95, Math.max(0.01, 1 - sigma2 / epsResMse));
  const r2DBenchBase = Math.min(0.95, Math.max(0.01, 1 - d2Mean / dResMse));

  return {
    yTilde,
    dTilde,
    unitIds,
    timeIds,
    thetaShort,
    sensitivityScale,
    d2Mean,
    sigma2,
    eps,
    r2YBenchBase,
    r2DBenchBase,
  };
}

function evaluateOvbAt(sample: OvbSample, r2Y: number, r2D: number, zCrit = 1.96) {
  const { dTilde, unitIds, timeIds, thetaShort, sensitivityScale, d2Mean, sigma2, eps } = sample;
  const n = dTilde.length;
  const rho = Math.sqrt((r2Y * r2D) / Math.max(1e-6, 1 - r2D));
  const halfWidth = rho * sensitivityScale;
  const boundLower = thetaShort - halfWidth;
  const boundUpper = thetaShort + halfWidth;

  const phiLower = new Array<number>(n);
  const phiUpper = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const phiTheta = (dTilde[i] * eps[i]) / d2Mean;
    const psiS2 =
      (eps[i] * eps[i] - sigma2) / d2Mean -
      (sigma2 / (d2Mean * d2Mean)) * (dTilde[i] * dTilde[i] - d2Mean);
    const adj = 0.5 * (rho / Math.max(sensitivityScale, 1e-12)) * psiS2;
    phiLower[i] = phiTheta - adj;
    phiUpper[i] = phiTheta + adj;
  }

  const seLower = Math.sqrt(cgmTwoWayVariance(phiLower, unitIds, timeIds));
  const seUpper = Math.sqrt(cgmTwoWayVariance(phiUpper, unitIds, timeIds));
  const ciLower = boundLower - zCrit * seLower;
  const ciUpper = boundUpper + zCrit * seUpper;

  return {
    rho,
    halfWidth,
    boundLower,
    boundUpper,
    seLower,
    seUpper,
    ciLower,
    ciUpper,
  };
}

function solveRvAlphaBisection(sample: OvbSample, zCrit = 1.96): number {
  const atZero = evaluateOvbAt(sample, 0, 0, zCrit);
  if (atZero.ciLower <= 0) return 0;
  let lo = 0;
  let hi = 0.95;
  for (let iter = 0; iter < 32; iter++) {
    const mid = 0.5 * (lo + hi);
    const res = evaluateOvbAt(sample, mid, mid, zCrit);
    if (res.ciLower > 0) lo = mid;
    else hi = mid;
  }
  return lo;
}

// Live implementation of crates/paneldml-core/src/diagnostics.rs
function runLivePanelDiagnostics(rhoAr1: number, factorLoading: number, collinStrength: number) {
  const rng = mulberry32Diag(9090);
  const nUnits = 30;
  const nTimes = 12;
  const n = nUnits * nTimes;

  const commonFactor = Array.from({ length: nTimes }, () => boxMuller(rng));
  const unitLoading = Array.from({ length: nUnits }, () => 0.5 + rng() * 0.9);

  const y = new Array<number>(n);
  const d = new Array<number>(n);
  const lHat = new Array<number>(n);
  const mHat = new Array<number>(n);
  const dTilde = new Array<number>(n);
  const eps = new Array<number>(n);
  const unitIds = new Array<number>(n);
  const timeIds = new Array<number>(n);

  const dScale = Math.sqrt(Math.max(0.02, 1 - collinStrength));
  const mScale = Math.sqrt(collinStrength);

  let idx = 0;
  for (let u = 0; u < nUnits; u++) {
    let ePrev = boxMuller(rng);
    let dPrev = boxMuller(rng);
    const innovScale = Math.sqrt(Math.max(0.05, 1 - rhoAr1 * rhoAr1));
    for (let t = 0; t < nTimes; t++) {
      const mVal = mScale * boxMuller(rng);
      dPrev = rhoAr1 * 0.65 * dPrev + Math.sqrt(1 - (rhoAr1 * 0.65) ** 2) * boxMuller(rng);
      const dtVal = dScale * dPrev;
      const dVal = mVal + dtVal;

      ePrev = rhoAr1 * ePrev + innovScale * boxMuller(rng);
      const epsVal = ePrev + factorLoading * unitLoading[u] * commonFactor[t];
      const lVal = 1.4 * mVal + 0.6 * boxMuller(rng);
      const yVal = lVal + 0.85 * dtVal + epsVal;

      y[idx] = yVal;
      d[idx] = dVal;
      lHat[idx] = lVal;
      mHat[idx] = mVal;
      dTilde[idx] = dtVal;
      eps[idx] = epsVal;
      unitIds[idx] = u;
      timeIds[idx] = t;
      idx++;
    }
  }

  // 1) NuisanceFitAudit
  const mean = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / arr.length;
  const varOf = (arr: number[]) => {
    const mu = mean(arr);
    return arr.reduce((a, v) => a + (v - mu) ** 2, 0) / arr.length;
  };
  const mseY = y.reduce((a, v, i) => a + (v - lHat[i]) ** 2, 0) / n;
  const mseD = d.reduce((a, v, i) => a + (v - mHat[i]) ** 2, 0) / n;
  const r2Y = 1 - mseY / Math.max(1e-12, varOf(y));
  const r2D = 1 - mseD / Math.max(1e-12, varOf(d));
  const remainingDShare = varOf(dTilde) / Math.max(1e-12, varOf(d));
  const d2Sum = dTilde.reduce((a, v) => a + v * v, 0);
  const maxLeverage = Math.max(...dTilde.map((v) => (v * v) / Math.max(1e-12, d2Sum)));

  // 2) OrthogonalityAudit: corr(d_tilde, m_hat) & unit-clustered t-stat
  const corrAndUnitT = (a: number[], b: number[]) => {
    const ma = mean(a);
    const mb = mean(b);
    let cov = 0;
    let va = 0;
    let vb = 0;
    const prod = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const da = a[i] - ma;
      const db = b[i] - mb;
      cov += da * db;
      va += da * da;
      vb += db * db;
      prod[i] = da * db;
    }
    const corr = cov / Math.sqrt(Math.max(1e-12, va * vb));
    const unitSums = new Array<number>(nUnits).fill(0);
    const muP = cov / n;
    for (let i = 0; i < n; i++) unitSums[unitIds[i]] += prod[i] - muP;
    const vUnit =
      ((nUnits / (nUnits - 1)) * unitSums.reduce((acc, s) => acc + s * s, 0)) / (n * n);
    const tStat = muP / Math.sqrt(Math.max(1e-16, vUnit));
    return { corr, tStat };
  };
  const orthoM = corrAndUnitT(dTilde, mHat);
  const orthoL = corrAndUnitT(dTilde, lHat);

  // 3) Within-unit AR(1) SerialCorrelationTest (with unit-clustered t-stat)
  const testWithinUnitAr1 = (series: number[]) => {
    let num = 0;
    let den = 0;
    let nPairs = 0;
    const pairs: { u: number; prev: number; curr: number }[] = [];
    for (let u = 0; u < nUnits; u++) {
      for (let t = 1; t < nTimes; t++) {
        const prev = series[u * nTimes + (t - 1)];
        const curr = series[u * nTimes + t];
        num += prev * curr;
        den += prev * prev;
        pairs.push({ u, prev, curr });
        nPairs++;
      }
    }
    const ar1Coef = num / Math.max(1e-12, den);
    const uScore = new Array<number>(nUnits).fill(0);
    for (const p of pairs) {
      const resid = p.curr - ar1Coef * p.prev;
      uScore[p.u] += p.prev * resid;
    }
    const meat = (nUnits / (nUnits - 1)) * uScore.reduce((a, s) => a + s * s, 0);
    const se = Math.sqrt(meat) / Math.max(1e-12, den);
    const tStat = ar1Coef / Math.max(1e-12, se);
    return { ar1Coef, tStat, pValue: twoSidedNormalP(tStat), nPairs };
  };
  const dTildeAr1 = testWithinUnitAr1(dTilde);
  const epsAr1 = testWithinUnitAr1(eps);

  // 4) Exact Pesaran (2004, 2021) Cross-Sectional Dependence test on eps
  let sumSqrtTRho = 0;
  let sumRho = 0;
  let nPairsCd = 0;
  const unitSeries: number[][] = Array.from({ length: nUnits }, (_, u) =>
    eps.slice(u * nTimes, (u + 1) * nTimes)
  );
  for (let i = 0; i < nUnits; i++) {
    const si = unitSeries[i];
    const mi = mean(si);
    const vi = si.reduce((acc, v) => acc + (v - mi) ** 2, 0);
    for (let j = i + 1; j < nUnits; j++) {
      const sj = unitSeries[j];
      const mj = mean(sj);
      let cov = 0;
      let vj = 0;
      for (let t = 0; t < nTimes; t++) {
        cov += (si[t] - mi) * (sj[t] - mj);
        vj += (sj[t] - mj) ** 2;
      }
      const rhoIj = cov / Math.sqrt(Math.max(1e-12, vi * vj));
      sumSqrtTRho += Math.sqrt(nTimes) * rhoIj;
      sumRho += rhoIj;
      nPairsCd++;
    }
  }
  const cdStat = sumSqrtTRho / Math.sqrt(Math.max(1, nPairsCd));
  const cdPVal = twoSidedNormalP(cdStat);
  const meanPairCorr = sumRho / Math.max(1, nPairsCd);

  // 5) Automated recommendations matching diagnostics.rs
  const recommendations: { severity: 'warn' | 'info'; code: string; message: string }[] = [];
  if (Math.abs(cdStat) > 2.58) {
    recommendations.push({
      severity: 'warn',
      code: 'PESARAN_CD',
      message: `Strong cross-sectional dependence detected (Pesaran CD = ${cdStat.toFixed(2)}, p = ${cdPVal < 0.0001 ? '< 0.0001' : cdPVal.toFixed(4)}). Switch to fe_strategy = "ife" (Interactive Fixed Effects) or vce = "scc" (Driscoll–Kraay).`,
    });
  }
  if (Math.abs(epsAr1.tStat) > 1.96 || Math.abs(dTildeAr1.tStat) > 1.96) {
    recommendations.push({
      severity: 'warn',
      code: 'SERIAL_AR1',
      message: `Significant within-unit AR(1) persistence (ρ_eps = ${epsAr1.ar1Coef.toFixed(3)}, t = ${epsAr1.tStat.toFixed(2)}). Use resampling = "unit_kfold" or "two_way_kfold" and cluster VCE on entity ID.`,
    });
  }
  if (remainingDShare < 0.08) {
    recommendations.push({
      severity: 'warn',
      code: 'LOW_RESID_D_VAR',
      message: `Low residual treatment variation (${(remainingDShare * 100).toFixed(1)}% of Var(D) remains). Inspect collinearity between D and absorbed fixed effects or controls.`,
    });
  }
  if (recommendations.length === 0) {
    recommendations.push({
      severity: 'info',
      code: 'PASS_ALL',
      message:
        'All orthogonalization, within-unit AR(1), and Pesaran CD residual checks pass. Standard two-way FE and clustered inference assumptions are well supported.',
    });
  }

  return {
    nuisanceFit: {
      r2Y,
      rmseY: Math.sqrt(mseY),
      r2D,
      rmseD: Math.sqrt(mseD),
      remainingDShare,
      maxLeverage,
    },
    orthogonality: {
      corrM: orthoM.corr,
      tM: orthoM.tStat,
      corrL: orthoL.corr,
      tL: orthoL.tStat,
    },
    dTildeAr1,
    epsAr1,
    pesaranCd: {
      meanPairCorr,
      cdStat,
      pValue: cdPVal,
      nPairs: nPairsCd,
    },
    recommendations,
  };
}

// Runs the exact additive multi-way wild cluster multiplier bootstrap on pre-aggregated cluster sums
function runWildBootstrapSim(
  data: HorizonPoint[],
  weight: 'Mammen' | 'Rademacher',
  nBoot: number,
  alpha: number
) {
  const d = data.length;
  const gUnit = 40;
  const gTime = 16;
  const rngGen = mulberry32Diag(2026);

  const makeAxis = (gCount: number, rho: number, amp: number) => {
    const scale = Math.sqrt(gCount / (gCount - 1));
    const sums: number[][] = [];
    for (let g = 0; g < gCount; g++) {
      const row = new Array(d).fill(0);
      let prev = (rngGen() - 0.5) * 2 * amp;
      for (let h = 0; h < d; h++) {
        const innov = (rngGen() - 0.5) * 2 * amp * Math.sqrt(1 - rho * rho);
        prev = rho * prev + innov;
        row[h] = prev;
      }
      sums.push(row);
    }
    return { gCount, scale, sums };
  };

  const axes = [makeAxis(gUnit, 0.72, 0.012), makeAxis(gTime, 0.65, 0.015)];

  const condVar = new Array(d).fill(0);
  for (const ax of axes) {
    const s2 = ax.scale * ax.scale;
    for (let g = 0; g < ax.gCount; g++) {
      for (let h = 0; h < d; h++) condVar[h] += s2 * ax.sums[g][h] * ax.sums[g][h];
    }
  }
  const condSd = condVar.map((v) => Math.sqrt(Math.max(v, 1e-30)));

  const supTDraws = new Float64Array(nBoot);
  const perHAbsT: Float64Array[] = Array.from({ length: d }, () => new Float64Array(nBoot));

  const sampleWeight = (r: () => number) =>
    weight === 'Rademacher'
      ? r() < 0.5
        ? 1.0
        : -1.0
      : r() < MAMMEN_P_LO
        ? MAMMEN_LO
        : MAMMEN_HI;

  for (let b = 0; b < nBoot; b++) {
    const streamRng = mulberry32Diag(77 + b * 2654435761);
    const delta = new Float64Array(d);
    for (const ax of axes) {
      for (let g = 0; g < ax.gCount; g++) {
        const w = sampleWeight(streamRng) * ax.scale;
        const row = ax.sums[g];
        for (let h = 0; h < d; h++) delta[h] += w * row[h];
      }
    }
    let supT = 0;
    for (let h = 0; h < d; h++) {
      const t = Math.abs(delta[h] / condSd[h]);
      perHAbsT[h][b] = t;
      if (t > supT) supT = t;
    }
    supTDraws[b] = supT;
  }

  const quantile = (arr: Float64Array, q: number) => {
    const sorted = Array.from(arr).sort((a, b) => a - b);
    const rank = Math.min(sorted.length, Math.max(1, Math.ceil(q * sorted.length)));
    return sorted[rank - 1];
  };

  const qLevel = 1 - alpha;
  const critSim = quantile(supTDraws, qLevel);
  const critPt = perHAbsT.map((arr) => quantile(arr, qLevel));

  let obsSupT = 0;
  for (let h = 0; h < d; h++) obsSupT = Math.max(obsSupT, Math.abs(data[h].theta / data[h].se));
  let exceed = 0;
  for (let b = 0; b < nBoot; b++) if (supTDraws[b] >= obsSupT) exceed++;
  const jointP = (exceed + 1) / (nBoot + 1);

  const nBins = 18;
  const maxBinX = 4.5;
  const bins = new Array(nBins).fill(0);
  for (let b = 0; b < nBoot; b++) {
    const idx = Math.min(nBins - 1, Math.floor((supTDraws[b] / maxBinX) * nBins));
    if (idx >= 0) bins[idx]++;
  }
  const maxBinCount = Math.max(...bins, 1);

  return { critSim, critPt, jointP, obsSupT, bins, maxBinCount, maxBinX };
}

export function DiagnosticsSection({ activeConfig, onApplyFix }: DiagnosticsSectionProps) {
  const [tab, setTab] = useState<DiagTab>('lpdml');
  const [showPointwise, setShowPointwise] = useState(true);
  const [showSimultaneous, setShowSimultaneous] = useState(true);
  const [hoveredH, setHoveredH] = useState<number>(4);
  const [bootWeight, setBootWeight] = useState<'Mammen' | 'Rademacher'>('Mammen');
  const [bootDraws, setBootDraws] = useState<number>(1500);
  const [bootAlpha, setBootAlpha] = useState<number>(0.05);
  const [lpSpec, setLpSpec] = useState<'LongDifference' | 'Level'>('LongDifference');

  const lpdmlData = lpSpec === 'LongDifference' ? LPDML_DATA_LONG_DIFF : LPDML_DATA_LEVEL;

  const wildBoot = useMemo(
    () => runWildBootstrapSim(lpdmlData, bootWeight, bootDraws, bootAlpha),
    [lpdmlData, bootWeight, bootDraws, bootAlpha]
  );

  // Panel OVB Sensitivity state (exact Chernozhukov et al. 2022 Theorem 3 engine)
  const ovbSample = useMemo(() => buildOvbPanelSample(), []);
  const [cfY, setCfY] = useState<number>(0.14);
  const [cfD, setCfD] = useState<number>(0.12);

  const ovbMetrics = useMemo(() => {
    const evalRes = evaluateOvbAt(ovbSample, cfY, cfD, 1.96);
    const a = (Math.abs(ovbSample.thetaShort) / ovbSample.sensitivityScale) ** 2;
    const rv = 0.5 * (-a + Math.sqrt(a * a + 4 * a));
    const rvAlpha = solveRvAlphaBisection(ovbSample, 1.96);

    return {
      ...evalRes,
      thetaShort: ovbSample.thetaShort,
      sensitivityScale: ovbSample.sensitivityScale,
      rv,
      rvAlpha,
      pointCrossesZero: evalRes.boundLower <= 0,
      ciCrossesZero: evalRes.ciLower <= 0,
    };
  }, [ovbSample, cfY, cfD]);

  const irfSvgRef = useRef<SVGSVGElement | null>(null);
  const ovbSvgRef = useRef<SVGSVGElement | null>(null);

  // Publication OVB Dual-Contour Geometry
  const ovbW = 580;
  const ovbH = 404;
  const ovbPadL = 62;
  const ovbPadR = 30;
  const ovbPadT = 114;
  const ovbPadB = 64;
  const ovbPlotW = ovbW - ovbPadL - ovbPadR;
  const ovbPlotH = ovbH - ovbPadT - ovbPadB;
  const ovbMapX = (r2d: number) => ovbPadL + (r2d / 0.85) * ovbPlotW;
  const ovbMapY = (r2y: number) => ovbPadT + ovbPlotH - (r2y / 0.85) * ovbPlotH;

  // Point-bound zero contour (RV) & 95% CI zero contour (RV_alpha)
  const { pointContourPath, ciContourPath } = useMemo(() => {
    const maxAxis = 0.85;
    const mapX = (r2d: number) => ovbPadL + (r2d / maxAxis) * ovbPlotW;
    const mapY = (r2y: number) => ovbPadT + ovbPlotH - (r2y / maxAxis) * ovbPlotH;

    // Point-bound contour: r2y * r2d / (1 - r2d) = (thetaShort / S)^2
    const targetSq = (ovbSample.thetaShort / ovbSample.sensitivityScale) ** 2;
    const ptPts: string[] = [];
    for (let i = 1; i <= 70; i++) {
      const r2d = (i / 70) * maxAxis;
      const r2y = (targetSq * (1 - r2d)) / r2d;
      if (r2y <= maxAxis && r2y >= 0) {
        ptPts.push(`${ptPts.length === 0 ? 'M' : 'L'} ${mapX(r2d).toFixed(1)} ${mapY(r2y).toFixed(1)}`);
      }
    }

    // 95% CI contour: bisection on r2y for each r2d so ciLower(r2y, r2d) == 0
    const ciPts: string[] = [];
    for (let i = 2; i <= 40; i++) {
      const r2d = (i / 40) * maxAxis;
      const atMax = evaluateOvbAt(ovbSample, maxAxis, r2d, 1.96);
      const atMin = evaluateOvbAt(ovbSample, 0.001, r2d, 1.96);
      if (atMin.ciLower > 0 && atMax.ciLower <= 0) {
        let lo = 0.001;
        let hi = maxAxis;
        for (let k = 0; k < 16; k++) {
          const mid = 0.5 * (lo + hi);
          if (evaluateOvbAt(ovbSample, mid, r2d, 1.96).ciLower > 0) lo = mid;
          else hi = mid;
        }
        ciPts.push(`${ciPts.length === 0 ? 'M' : 'L'} ${mapX(r2d).toFixed(1)} ${mapY(lo).toFixed(1)}`);
      }
    }

    return { pointContourPath: ptPts.join(' '), ciContourPath: ciPts.join(' ') };
  }, [ovbSample, ovbPlotW, ovbPlotH]);

  // Live Diagnostics Runner State (crates/paneldml-core/src/diagnostics.rs)
  const [diagAr1, setDiagAr1] = useState<number>(0.12);
  const [diagFactor, setDiagFactor] = useState<number>(0.08);
  const [diagCollin, setDiagCollin] = useState<number>(0.62);

  const liveDiag = useMemo(
    () => runLivePanelDiagnostics(diagAr1, diagFactor, diagCollin),
    [diagAr1, diagFactor, diagCollin]
  );

  const activeHorizon = lpdmlData[hoveredH] ?? lpdmlData[4];
  const simCrit = wildBoot.critSim;
  const ptCritActive = wildBoot.critPt[activeHorizon.h] ?? 1.96;

  // Publication SVG Coordinate mapping for LPDML IRF Chart
  const svgW = 700;
  const svgH = 406;
  const padL = 62;
  const padR = 30;
  const padT = 114;
  const padB = 64;
  const yMin = -0.06;
  const yMax = 0.28;

  const xScaleH = (h: number) => padL + (h / 8) * (svgW - padL - padR);
  const yScaleVal = (v: number) =>
    padT + ((yMax - v) / (yMax - yMin)) * (svgH - padT - padB);

  const linePath = lpdmlData
    .map(
      (d, i) => `${i === 0 ? 'M' : 'L'} ${xScaleH(d.h).toFixed(1)} ${yScaleVal(d.theta).toFixed(1)}`
    )
    .join(' ');

  const buildBandPath = (crits: number[]) => {
    const upper = lpdmlData
      .map(
        (d, i) =>
          `${i === 0 ? 'M' : 'L'} ${xScaleH(d.h).toFixed(1)} ${yScaleVal(d.theta + crits[i] * d.se).toFixed(1)}`
      )
      .join(' ');
    const lower = [...lpdmlData]
      .reverse()
      .map((d, revIdx) => {
        const origIdx = lpdmlData.length - 1 - revIdx;
        return `L ${xScaleH(d.h).toFixed(1)} ${yScaleVal(d.theta - crits[origIdx] * d.se).toFixed(1)}`;
      })
      .join(' ');
    return `${upper} ${lower} Z`;
  };

  return (
    <section id="diagnostics" className="scroll-mt-20 py-16 space-y-10">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-medium text-accent tracking-wide mb-2">
            Section 05 · Empirical Validation &amp; Post-Estimation
          </p>
          <h2 className="text-2xl md:text-3xl font-bold tracking-tight text-ink text-balance">
            05. Diagnostics, Sensitivity Analysis &amp; Post-Estimation
          </h2>
        </div>
        <p className="text-sm text-ink-secondary max-w-xl leading-relaxed">
          Interactive runners wired directly to the mathematical engines in{' '}
          <span className="font-mono">bootstrap.rs</span>,{' '}
          <span className="font-mono">sensitivity.rs</span>, and{' '}
          <span className="font-mono">diagnostics.rs</span>—exported natively to Python, R, and
          Stata.
        </p>
      </div>

      {/* Diagnostic View Switcher */}
      <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
        {(
          [
            ['lpdml', 'LPDML Impulse Response'],
            ['gates', 'CATE_Panel GATES'],
            ['sensitivity', 'Panel OVB Sensitivity'],
            ['audit', 'Residual & Pesaran CD Audit'],
          ] as [DiagTab, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setTab(id)}
            className={`px-3.5 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              tab === id
                ? 'bg-surface text-ink shadow-xs'
                : 'text-ink-secondary hover:text-ink'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* TAB 1: LPDML Impulse Response + Live Multi-Way Wild Bootstrap */}
      {tab === 'lpdml' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start border border-rule rounded-lg p-6 md:p-8 bg-surface">
          <div className="lg:col-span-8 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-base font-bold text-ink">
                  Dynamic Impulse Response:{' '}
                  {lpSpec === 'LongDifference' ? 'Y(t+h) − Y(t−1)' : 'Level Y(t+h)'}
                </h3>
                <div className="text-xs text-ink-muted mt-0.5">
                  LPDML · Auto Horizon Embargo ≥ {lpSpec === 'LongDifference' ? 'h+1' : 'h'} ·
                  Additive 2-Way Wild Cluster Bootstrap ({bootWeight}, B ={' '}
                  {bootDraws.toLocaleString()})
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <label className="inline-flex items-center gap-1.5 cursor-pointer text-ink-strong">
                  <input
                    type="checkbox"
                    checked={showPointwise}
                    onChange={(e) => setShowPointwise(e.target.checked)}
                    className="accent-accent"
                  />
                  <span>{Math.round((1 - bootAlpha) * 100)}% Pointwise</span>
                </label>
                <label className="inline-flex items-center gap-1.5 cursor-pointer text-ink-strong">
                  <input
                    type="checkbox"
                    checked={showSimultaneous}
                    onChange={(e) => setShowSimultaneous(e.target.checked)}
                    className="accent-accent"
                  />
                  <span>{Math.round((1 - bootAlpha) * 100)}% Simultaneous</span>
                </label>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => exportSvgWithWatermark(irfSvgRef.current, 'paneldml-lpdml-irf')}
                    className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Download className="w-3 h-3" aria-hidden="true" />
                    <span>SVG</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => exportPngWithWatermark(irfSvgRef.current, 'paneldml-lpdml-irf')}
                    className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <ImageIcon className="w-3 h-3" aria-hidden="true" />
                    <span>PNG</span>
                  </button>
                </div>
              </div>
            </div>

            {/* Interactive Wild Bootstrap Parameters Bar */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 p-3 bg-surface-subtle border border-rule rounded-md text-xs">
              <div>
                <label htmlFor="wb-weight" className="block text-[11px] text-ink-muted mb-1">
                  Wild Multiplier
                </label>
                <select
                  id="wb-weight"
                  value={bootWeight}
                  onChange={(e) => setBootWeight(e.target.value as 'Mammen' | 'Rademacher')}
                  className="w-full px-2 py-1 font-mono text-xs bg-surface border border-rule-strong rounded text-ink"
                >
                  <option value="Mammen">Mammen (1993)</option>
                  <option value="Rademacher">Rademacher</option>
                </select>
              </div>
              <div>
                <label htmlFor="wb-spec" className="block text-[11px] text-ink-muted mb-1">
                  LpOutcomeSpec
                </label>
                <select
                  id="wb-spec"
                  value={lpSpec}
                  onChange={(e) => setLpSpec(e.target.value as 'LongDifference' | 'Level')}
                  className="w-full px-2 py-1 font-mono text-xs bg-surface border border-rule-strong rounded text-ink"
                >
                  <option value="LongDifference">LongDifference</option>
                  <option value="Level">Level</option>
                </select>
              </div>
              <div>
                <label htmlFor="wb-alpha" className="block text-[11px] text-ink-muted mb-1">
                  Confidence Level
                </label>
                <select
                  id="wb-alpha"
                  value={bootAlpha}
                  onChange={(e) => setBootAlpha(Number(e.target.value))}
                  className="w-full px-2 py-1 font-mono text-xs bg-surface border border-rule-strong rounded text-ink"
                >
                  <option value={0.1}>90% (α = 0.10)</option>
                  <option value={0.05}>95% (α = 0.05)</option>
                  <option value={0.01}>99% (α = 0.01)</option>
                </select>
              </div>
              <div>
                <label htmlFor="wb-draws" className="block text-[11px] text-ink-muted mb-1">
                  Bootstrap Draws (B)
                </label>
                <select
                  id="wb-draws"
                  value={bootDraws}
                  onChange={(e) => setBootDraws(Number(e.target.value))}
                  className="w-full px-2 py-1 font-mono text-xs bg-surface border border-rule-strong rounded text-ink"
                >
                  <option value={500}>500 draws</option>
                  <option value={1500}>1,500 draws</option>
                  <option value={3000}>3,000 draws</option>
                </select>
              </div>
            </div>

            <div className="overflow-x-auto border border-[#d6d3cb] rounded-md bg-white">
              <EditorialSvgFrame
                svgRef={irfSvgRef}
                width={svgW}
                height={svgH}
                kicker="PANELDML  ·  DYNAMIC IMPULSE RESPONSE (LPDML)"
                title={`Dynamic Local Projection Response: ${lpSpec === 'LongDifference' ? 'Y(t+h) − Y(t−1)' : 'Level Y(t+h)'}`}
                subtitle={`Auto-embargo ≥ ${lpSpec === 'LongDifference' ? 'h + 1' : 'h'} · Two-way additive ${bootWeight} wild cluster bootstrap (B = ${bootDraws.toLocaleString()}, α = ${bootAlpha.toFixed(2)})`}
                sourceLeft="Source: Sarkodie (2026), paneldml · crates/paneldml-core/src/bootstrap.rs"
                methodRight={`Uniform sup-t Crit c = ${simCrit.toFixed(2)}`}
                ariaLabel="LPDML Dynamic Impulse Response Function plot with pointwise and simultaneous confidence bands"
                className="w-full h-auto min-w-[540px] select-none cursor-crosshair block"
                legendItems={[
                  { label: 'LPDML Estimate θ(h)', color: EDITORIAL_COLORS.prussianBlue, kind: 'marker' },
                  { label: `${Math.round((1 - bootAlpha) * 100)}% Pointwise CI`, color: EDITORIAL_COLORS.prussianBlue, kind: 'band' },
                  { label: `${Math.round((1 - bootAlpha) * 100)}% Simultaneous sup-t`, color: EDITORIAL_COLORS.prussianBand, kind: 'band' },
                ]}
              >
                {/* Horizontal Gridlines & Y Ticks */}
                {[-0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25].map((tick) => {
                  const y = yScaleVal(tick);
                  return (
                    <g key={tick}>
                      <line
                        x1={padL}
                        x2={svgW - padR}
                        y1={y}
                        y2={y}
                        stroke={tick === 0 ? EDITORIAL_COLORS.obsidian : EDITORIAL_COLORS.gridline}
                        strokeOpacity={tick === 0 ? 0.5 : 1}
                        strokeDasharray={tick === 0 ? '4 3' : undefined}
                        strokeWidth={tick === 0 ? 1 : 0.75}
                      />
                      <text
                        x={padL - 9}
                        y={y + 3.2}
                        textAnchor="end"
                        fontFamily={EDITORIAL_FONTS.mono}
                        fontSize="9.5"
                        fill={EDITORIAL_COLORS.footerSlate}
                      >
                        {tick.toFixed(2)}
                      </text>
                    </g>
                  );
                })}

                {/* Left & Bottom Spines Only */}
                <line x1={padL} y1={padT} x2={padL} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
                <line x1={padL} y1={svgH - padB} x2={svgW - padR} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

                {showSimultaneous && (
                  <path
                    d={buildBandPath(lpdmlData.map(() => simCrit))}
                    fill={EDITORIAL_COLORS.prussianBand}
                    fillOpacity={0.38}
                    stroke={EDITORIAL_COLORS.prussianBlue}
                    strokeOpacity={0.45}
                    strokeWidth={0.9}
                    strokeDasharray="3 3"
                  />
                )}

                {showPointwise && (
                  <path
                    d={buildBandPath(wildBoot.critPt)}
                    fill={EDITORIAL_COLORS.prussianBlue}
                    fillOpacity={0.22}
                    stroke="none"
                  />
                )}

                {/* Active Horizon Guide */}
                <line
                  x1={xScaleH(activeHorizon.h)}
                  x2={xScaleH(activeHorizon.h)}
                  y1={padT}
                  y2={svgH - padB}
                  stroke={EDITORIAL_COLORS.burnishedGold}
                  strokeWidth={1.15}
                  strokeDasharray="2 2"
                />

                {/* IRF Line (Royal Prussian Blue) */}
                <path d={linePath} fill="none" stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth={2.4} />

                {/* Interactive Horizon Markers (White-Centered) */}
                {lpdmlData.map((pt) => {
                  const cx = xScaleH(pt.h);
                  const cy = yScaleVal(pt.theta);
                  const isActive = pt.h === activeHorizon.h;
                  return (
                    <g
                      key={pt.h}
                      onMouseEnter={() => setHoveredH(pt.h)}
                      onClick={() => setHoveredH(pt.h)}
                      className="cursor-pointer"
                    >
                      <rect
                        x={cx - 24}
                        y={padT}
                        width={48}
                        height={svgH - padT - padB}
                        fill="transparent"
                      />
                      <circle
                        cx={cx}
                        cy={cy}
                        r={isActive ? 5.2 : 3.6}
                        fill="#ffffff"
                        stroke={isActive ? EDITORIAL_COLORS.burnishedGold : EDITORIAL_COLORS.prussianBlue}
                        strokeWidth={isActive ? 2.4 : 1.7}
                      />
                      <text
                        x={cx}
                        y={svgH - padB + 15}
                        textAnchor="middle"
                        fontFamily={EDITORIAL_FONTS.mono}
                        fontSize="9.5"
                        fontWeight={isActive ? '700' : '400'}
                        fill={isActive ? EDITORIAL_COLORS.prussianBlue : EDITORIAL_COLORS.footerSlate}
                      >
                        h = {pt.h}
                      </text>
                    </g>
                  );
                })}

                {/* Gold-Bordered Active Horizon Callout Pill in Open Whitespace */}
                <EditorialCalloutPill
                  boxX={activeHorizon.h <= 4 ? svgW - padR - 156 : padL + 14}
                  boxY={padT + 8}
                  boxW={146}
                  boxH={32}
                  line1={`h=${activeHorizon.h}: θ = +${activeHorizon.theta.toFixed(3)}`}
                  line2={`CGM SE = ${activeHorizon.se.toFixed(3)} · c = ${simCrit.toFixed(2)}`}
                  targetX={xScaleH(activeHorizon.h)}
                  targetY={yScaleVal(activeHorizon.theta)}
                  accentColor={EDITORIAL_COLORS.prussianBlue}
                />

                {/* Axis Titles */}
                <text x={padL + (svgW - padL - padR) / 2} y={svgH - 36} textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                  Forecast Horizon (Periods Post-Shock h)
                </text>
                <text
                  x={18}
                  y={padT + (svgH - padT - padB) / 2}
                  textAnchor="middle"
                  transform={`rotate(-90 18 ${padT + (svgH - padT - padB) / 2})`}
                  fontFamily={EDITORIAL_FONTS.sans}
                  fontSize="10"
                  fontWeight="600"
                  fill={EDITORIAL_COLORS.obsidian}
                >
                  Dynamic Effect θ(h)
                </text>
              </EditorialSvgFrame>
            </div>
          </div>

          <div className="lg:col-span-4 border border-rule rounded-md p-5 bg-surface-subtle space-y-4">
            <div className="flex items-center justify-between text-xs border-b border-rule pb-3">
              <span className="font-semibold text-ink">Horizon &amp; sup-t Inspector</span>
              <span className="font-mono font-semibold text-accent">h = {activeHorizon.h}</span>
            </div>

            <div className="grid grid-cols-2 gap-4 text-xs">
              <div>
                <div className="text-ink-muted">Point Estimate</div>
                <div className="text-xl font-mono font-bold text-ink tabular-nums mt-0.5">
                  +{activeHorizon.theta.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">CGM Clustered SE</div>
                <div className="text-xl font-mono font-bold text-ink tabular-nums mt-0.5">
                  {activeHorizon.se.toFixed(3)}
                </div>
              </div>
            </div>

            <div className="space-y-2 pt-3 border-t border-rule text-xs font-mono tabular-nums">
              <div className="flex justify-between">
                <span className="text-ink-secondary font-sans">Pointwise Band</span>
                <span className="text-ink">
                  [{(activeHorizon.theta - ptCritActive * activeHorizon.se).toFixed(3)},{' '}
                  {(activeHorizon.theta + ptCritActive * activeHorizon.se).toFixed(3)}]
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-ink-secondary font-sans">Simultaneous Band</span>
                <span className="text-accent font-semibold">
                  [{(activeHorizon.theta - simCrit * activeHorizon.se).toFixed(3)},{' '}
                  {(activeHorizon.theta + simCrit * activeHorizon.se).toFixed(3)}]
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-ink-secondary font-sans">Uniform sup-t Crit</span>
                <span className="text-ink font-semibold">
                  c = {simCrit.toFixed(3)} (pt {ptCritActive.toFixed(2)})
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-ink-secondary font-sans">Joint H₀ sup-t p-val</span>
                <span className="text-positive font-semibold">
                  {wildBoot.jointP < 0.001 ? '< 0.001' : wildBoot.jointP.toFixed(4)}
                </span>
              </div>
            </div>

            <div className="pt-3 border-t border-rule">
              <div className="flex items-center justify-between text-[11px] mb-1.5">
                <span className="font-semibold text-ink-strong">Empirical sup-t Distribution</span>
                <span className="font-mono text-accent">c = {simCrit.toFixed(2)}</span>
              </div>
              <div className="bg-white border border-[#d6d3cb] rounded p-2">
                <svg
                  viewBox="0 0 220 80"
                  className="w-full h-auto block"
                  role="img"
                  aria-label="Empirical sup-t bootstrap histogram"
                >
                  <rect x={0} y={0} width={220} height={80} fill="#ffffff" />
                  <line x1={8} y1={6} x2={8} y2={60} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.85} />
                  <line x1={8} y1={60} x2={214} y2={60} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.85} />
                  {wildBoot.bins.map((count, idx) => {
                    const bw = 206 / wildBoot.bins.length;
                    const bh = (count / wildBoot.maxBinCount) * 52;
                    const binCenter = ((idx + 0.5) / wildBoot.bins.length) * wildBoot.maxBinX;
                    const inTail = binCenter >= simCrit;
                    return (
                      <rect
                        key={idx}
                        x={8 + idx * bw + 0.8}
                        y={60 - bh}
                        width={Math.max(1, bw - 1.6)}
                        height={bh}
                        fill={inTail ? EDITORIAL_COLORS.imperialClaret : EDITORIAL_COLORS.prussianBand}
                      />
                    );
                  })}
                  <line
                    x1={8 + (Math.min(simCrit, wildBoot.maxBinX) / wildBoot.maxBinX) * 206}
                    x2={8 + (Math.min(simCrit, wildBoot.maxBinX) / wildBoot.maxBinX) * 206}
                    y1={4}
                    y2={61}
                    stroke={EDITORIAL_COLORS.burnishedGold}
                    strokeWidth={1.4}
                    strokeDasharray="2 2"
                  />
                  <text x={8} y={74} fontFamily={EDITORIAL_FONTS.mono} fontSize="8" fill={EDITORIAL_COLORS.footerSlate}>
                    0.0
                  </text>
                  <text
                    x={110}
                    y={74}
                    textAnchor="middle"
                    fontFamily={EDITORIAL_FONTS.mono}
                    fontSize="8"
                    fill={EDITORIAL_COLORS.obsidian}
                  >
                    T*(b) = max_h |Δ*_h / σ_h|
                  </text>
                  <text x={214} y={74} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="8" fill={EDITORIAL_COLORS.footerSlate}>
                    4.5
                  </text>
                </svg>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: CATE_Panel GATES (Live estimators/cate.rs Engine) */}
      {tab === 'gates' && <GatesCateLab />}

      {/* TAB 3: Panel OVB Sensitivity Analysis (Live sensitivity.rs Engine) */}
      {tab === 'sensitivity' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start border border-rule rounded-lg p-6 md:p-8 bg-surface">
          <div className="lg:col-span-5 space-y-5">
            <div>
              <h3 className="text-base font-bold text-ink">
                Panel OVB Sensitivity &amp; Multi-Way CGM Bound SEs (Chernozhukov et al. 2022)
              </h3>
              <p className="text-xs text-ink-secondary mt-1 leading-relaxed">
                Computes exact Theorem 3 Neyman-orthogonal bound influence functions{' '}
                <MathTex tex="\phi_{\pm, i}" /> passed into 2-way CGM clustering (N = 45, T = 10),
                closed-form <span className="font-mono">RV</span>, and bisection-solved{' '}
                <span className="font-mono">RV_α</span>.
              </p>
            </div>

            <div className="space-y-4 pt-1">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="cf-y" className="text-ink-strong">
                    Outcome Confounding <MathTex tex="r_Y^2 = R^2_{Y \sim A \mid D, X}" />
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    {(cfY * 100).toFixed(1)}%
                  </span>
                </div>
                <input
                  id="cf-y"
                  type="range"
                  min={0.01}
                  max={0.8}
                  step={0.01}
                  value={cfY}
                  onChange={(e) => setCfY(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="cf-d" className="text-ink-strong">
                    Treatment Confounding <MathTex tex="r_D^2 = R^2_{D \sim A \mid X}" />
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    {(cfD * 100).toFixed(1)}%
                  </span>
                </div>
                <input
                  id="cf-d"
                  type="range"
                  min={0.01}
                  max={0.8}
                  step={0.01}
                  value={cfD}
                  onChange={(e) => setCfD(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <span className="text-xs text-ink-muted">Benchmark Multipliers:</span>
                <button
                  type="button"
                  onClick={() => {
                    setCfY(Number(ovbSample.r2YBenchBase.toFixed(2)));
                    setCfD(Number(ovbSample.r2DBenchBase.toFixed(2)));
                  }}
                  className="px-2.5 py-1 text-xs font-medium bg-surface-muted hover:bg-surface-muted text-ink-strong rounded transition-colors cursor-pointer"
                >
                  1× Observed
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setCfY(Number(Math.min(0.8, 2 * ovbSample.r2YBenchBase).toFixed(2)));
                    setCfD(Number(Math.min(0.8, 2 * ovbSample.r2DBenchBase).toFixed(2)));
                  }}
                  className="px-2.5 py-1 text-xs font-medium bg-surface-muted hover:bg-surface-muted text-ink-strong rounded transition-colors cursor-pointer"
                >
                  2× Observed
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setCfY(Number(Math.min(0.8, 4 * ovbSample.r2YBenchBase).toFixed(2)));
                    setCfD(Number(Math.min(0.8, 4 * ovbSample.r2DBenchBase).toFixed(2)));
                  }}
                  className="px-2.5 py-1 text-xs font-medium bg-surface-muted hover:bg-surface-muted text-ink-strong rounded transition-colors cursor-pointer"
                >
                  4× Stress Test
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-x-4 gap-y-3 pt-4 border-t border-rule text-xs">
              <div>
                <div className="text-ink-muted">Short Estimate &amp; Scale</div>
                <div className="font-mono font-semibold text-ink tabular-nums mt-0.5">
                  θ̂_s = {ovbMetrics.thetaShort.toFixed(3)} · Ŝ ={' '}
                  {ovbMetrics.sensitivityScale.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Robustness Values</div>
                <div className="font-mono font-bold text-accent tabular-nums mt-0.5">
                  RV = {(ovbMetrics.rv * 100).toFixed(1)}% · RV_α ={' '}
                  {(ovbMetrics.rvAlpha * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Point Bounds [θ̂₋, θ̂₊]</div>
                <div className="font-mono font-semibold text-ink tabular-nums mt-0.5">
                  [{ovbMetrics.boundLower.toFixed(3)}, {ovbMetrics.boundUpper.toFixed(3)}]
                </div>
              </div>
              <div>
                <div className="text-ink-muted">CGM Bound SEs (se₋, se₊)</div>
                <div className="font-mono text-ink-strong tabular-nums mt-0.5">
                  ({ovbMetrics.seLower.toFixed(3)}, {ovbMetrics.seUpper.toFixed(3)})
                </div>
              </div>
              <div>
                <div className="text-ink-muted">95% Robust CI</div>
                <div className="font-mono font-semibold text-ink tabular-nums mt-0.5">
                  [{ovbMetrics.ciLower.toFixed(3)}, {ovbMetrics.ciUpper.toFixed(3)}]
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Zero-Null Verdict</div>
                <div
                  className={`font-semibold mt-0.5 ${
                    ovbMetrics.pointCrossesZero
                      ? 'text-accent'
                      : ovbMetrics.ciCrossesZero
                        ? 'text-warn'
                        : 'text-positive'
                  }`}
                >
                  {ovbMetrics.pointCrossesZero
                    ? 'Point Bound Crosses Zero'
                    : ovbMetrics.ciCrossesZero
                      ? '95% CI Crosses Zero'
                      : 'Significant & Sign-Robust'}
                </div>
              </div>
            </div>
          </div>

          {/* Right SVG Dual-Contour Plot (RV & RV_alpha) */}
          <div className="lg:col-span-7 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-ink">
                Zero-Effect Contour Boundaries in Partial-R² Space
              </span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => exportSvgWithWatermark(ovbSvgRef.current, 'paneldml-ovb-sensitivity-contour')}
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="w-3 h-3" aria-hidden="true" />
                  <span>SVG</span>
                </button>
                <button
                  type="button"
                  onClick={() => exportPngWithWatermark(ovbSvgRef.current, 'paneldml-ovb-sensitivity-contour')}
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <ImageIcon className="w-3 h-3" aria-hidden="true" />
                  <span>PNG</span>
                </button>
              </div>
            </div>
            <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
              <EditorialSvgFrame
                svgRef={ovbSvgRef}
                width={ovbW}
                height={ovbH}
                kicker="PANELDML  ·  OMITTED VARIABLE BIAS SENSITIVITY"
                title="Zero-Effect Contour Boundaries in Partial-R² Space"
                subtitle={`Chernozhukov et al. (2022) Theorem 3 · Two-Way CGM Bounds · RV = ${(ovbMetrics.rv * 100).toFixed(1)}% · RV_α = ${(ovbMetrics.rvAlpha * 100).toFixed(1)}%`}
                sourceLeft="Source: Sarkodie (2026), paneldml · crates/paneldml-core/src/sensitivity.rs"
                methodRight="Sequential Risk Contours"
                ariaLabel="Panel OVB sensitivity dual contour plot showing RV and RV_alpha boundaries"
                legendItems={[
                  { label: 'Point Bound Zero (RV)', color: EDITORIAL_COLORS.imperialClaret, kind: 'dashed' },
                  { label: '95% CGM CI Zero (RV_α)', color: EDITORIAL_COLORS.burnishedGold, kind: 'line' },
                  { label: 'Active Confounder', color: EDITORIAL_COLORS.prussianBlue, kind: 'marker' },
                ]}
              >
                <defs>
                  <linearGradient id="ovb-risk-ramp" x1="0%" y1="100%" x2="100%" y2="0%">
                    <stop offset="0%" stopColor={SEQUENTIAL_RISK_RAMP[0]} stopOpacity="0.35" />
                    <stop offset="35%" stopColor={SEQUENTIAL_RISK_RAMP[1]} stopOpacity="0.28" />
                    <stop offset="68%" stopColor={SEQUENTIAL_RISK_RAMP[2]} stopOpacity="0.22" />
                    <stop offset="100%" stopColor={SEQUENTIAL_RISK_RAMP[3]} stopOpacity="0.18" />
                  </linearGradient>
                </defs>

                {/* Subtle Sequential Risk Ramp Backdrop inside Plot Frame */}
                <rect x={ovbPadL} y={ovbPadT} width={ovbPlotW} height={ovbPlotH} fill="url(#ovb-risk-ramp)" />

                {/* Subtle Gridlines & Ticks */}
                {[0, 0.2, 0.4, 0.6, 0.8].map((v) => {
                  const x = ovbMapX(v);
                  const y = ovbMapY(v);
                  return (
                    <g key={v}>
                      <line x1={x} x2={x} y1={ovbPadT} y2={ovbPadT + ovbPlotH} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.75} />
                      <line x1={ovbPadL} x2={ovbPadL + ovbPlotW} y1={y} y2={y} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.75} />
                      <text x={x} y={ovbPadT + ovbPlotH + 15} textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                        {(v * 100).toFixed(0)}%
                      </text>
                      <text x={ovbPadL - 8} y={y + 3.2} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                        {(v * 100).toFixed(0)}%
                      </text>
                    </g>
                  );
                })}

                {/* Left & Bottom Spines Only */}
                <line x1={ovbPadL} x2={ovbPadL + ovbPlotW} y1={ovbPadT + ovbPlotH} y2={ovbPadT + ovbPlotH} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
                <line x1={ovbPadL} x2={ovbPadL} y1={ovbPadT} y2={ovbPadT + ovbPlotH} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

                {/* Diagonal r_Y^2 = r_D^2 guide */}
                <line
                  x1={ovbPadL}
                  y1={ovbPadT + ovbPlotH}
                  x2={ovbPadL + ovbPlotW}
                  y2={ovbPadT}
                  stroke={EDITORIAL_COLORS.spineSlate}
                  strokeWidth={0.9}
                  strokeDasharray="2 3"
                />

                {/* 95% CI Zero Contour (Burnished Gold) */}
                {ciContourPath && (
                  <path d={ciContourPath} fill="none" stroke={EDITORIAL_COLORS.burnishedGold} strokeWidth={2.0} />
                )}

                {/* Point-Bound Zero Contour (Imperial Claret Dashed) */}
                {pointContourPath && (
                  <path
                    d={pointContourPath}
                    fill="none"
                    stroke={EDITORIAL_COLORS.imperialClaret}
                    strokeWidth={2.2}
                    strokeDasharray="5 3"
                  />
                )}

                {/* RV & RV_alpha White-Centered Markers along Diagonal */}
                <circle
                  cx={ovbMapX(ovbMetrics.rv)}
                  cy={ovbMapY(ovbMetrics.rv)}
                  r={4.2}
                  fill="#ffffff"
                  stroke={EDITORIAL_COLORS.imperialClaret}
                  strokeWidth={1.9}
                />
                <text
                  x={ovbMapX(ovbMetrics.rv) + 8}
                  y={ovbMapY(ovbMetrics.rv) - 5}
                  fontFamily={EDITORIAL_FONTS.mono}
                  fontSize="9"
                  fontWeight="700"
                  fill={EDITORIAL_COLORS.imperialClaret}
                  paintOrder="stroke"
                  stroke="#ffffff"
                  strokeWidth="3.2"
                >
                  RV = {(ovbMetrics.rv * 100).toFixed(1)}%
                </text>

                <circle
                  cx={ovbMapX(ovbMetrics.rvAlpha)}
                  cy={ovbMapY(ovbMetrics.rvAlpha)}
                  r={4.2}
                  fill="#ffffff"
                  stroke={EDITORIAL_COLORS.burnishedGold}
                  strokeWidth={1.9}
                />
                <text
                  x={ovbMapX(ovbMetrics.rvAlpha) + 8}
                  y={ovbMapY(ovbMetrics.rvAlpha) + 12}
                  fontFamily={EDITORIAL_FONTS.mono}
                  fontSize="9"
                  fontWeight="700"
                  fill={EDITORIAL_COLORS.burnishedGold}
                  paintOrder="stroke"
                  stroke="#ffffff"
                  strokeWidth="3.2"
                >
                  RV_α = {(ovbMetrics.rvAlpha * 100).toFixed(1)}%
                </text>

                {/* Active Confounder Coordinate (White-Centered) */}
                <circle
                  cx={ovbMapX(cfD)}
                  cy={ovbMapY(cfY)}
                  r={5.5}
                  fill="#ffffff"
                  stroke={
                    ovbMetrics.pointCrossesZero
                      ? EDITORIAL_COLORS.imperialClaret
                      : ovbMetrics.ciCrossesZero
                        ? EDITORIAL_COLORS.burnishedGold
                        : EDITORIAL_COLORS.prussianBlue
                  }
                  strokeWidth={2.5}
                />

                {/* Gold-Bordered Active Scenario Callout Pill */}
                <EditorialCalloutPill
                  boxX={cfD > 0.42 ? ovbPadL + 14 : ovbW - ovbPadR - 166}
                  boxY={ovbPadT + 10}
                  boxW={156}
                  boxH={32}
                  line1={`r_D²=${(cfD * 100).toFixed(0)}% · r_Y²=${(cfY * 100).toFixed(0)}%`}
                  line2={`95% CI [${ovbMetrics.ciLower.toFixed(2)}, ${ovbMetrics.ciUpper.toFixed(2)}]`}
                  targetX={ovbMapX(cfD)}
                  targetY={ovbMapY(cfY)}
                  accentColor={
                    ovbMetrics.pointCrossesZero
                      ? EDITORIAL_COLORS.imperialClaret
                      : ovbMetrics.ciCrossesZero
                        ? EDITORIAL_COLORS.burnishedGold
                        : EDITORIAL_COLORS.prussianBlue
                  }
                />

                {/* Axis Titles */}
                <text x={ovbPadL + ovbPlotW / 2} y={ovbH - 36} textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                  Treatment Confounding r_D² = R²(D ~ A | X)
                </text>
                <text
                  x={18}
                  y={ovbPadT + ovbPlotH / 2}
                  textAnchor="middle"
                  transform={`rotate(-90 18 ${ovbPadT + ovbPlotH / 2})`}
                  fontFamily={EDITORIAL_FONTS.sans}
                  fontSize="10"
                  fontWeight="600"
                  fill={EDITORIAL_COLORS.obsidian}
                >
                  Outcome Confounding r_Y²
                </text>
              </EditorialSvgFrame>
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: Live Residual & Pesaran CD Diagnostics Audit (diagnostics.rs) */}
      {tab === 'audit' && (
        <div className="border border-rule rounded-lg bg-surface overflow-hidden">
          <div className="p-6 border-b border-rule space-y-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <h3 className="text-base font-bold text-ink">
                  Live Panel Residual, Orthogonality &amp; Pesaran CD Audit (
                  <span className="font-mono text-sm">diagnostics.rs</span>)
                </h3>
                <p className="text-xs text-ink-muted mt-0.5">
                  Stress-test within-unit AR(1) persistence, unobserved common factors, and treatment
                  collinearity on an <span className="font-mono">N = 30, T = 12</span> panel to
                  verify live <span className="font-mono">run_panel_diagnostics</span> triggers.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setDiagAr1(0.08);
                    setDiagFactor(0.05);
                    setDiagCollin(0.6);
                  }}
                  className="px-2.5 py-1.5 text-xs font-medium bg-surface-muted hover:bg-surface-muted text-ink-strong rounded transition-colors cursor-pointer"
                >
                  Clean Panel
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setDiagAr1(0.55);
                    setDiagFactor(0.85);
                    setDiagCollin(0.65);
                  }}
                  className="px-2.5 py-1.5 text-xs font-medium bg-surface-muted hover:bg-surface-muted text-ink-strong rounded transition-colors cursor-pointer"
                >
                  Inject Factor + AR(1)
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setDiagAr1(0.1);
                    setDiagFactor(0.05);
                    setDiagCollin(0.95);
                  }}
                  className="px-2.5 py-1.5 text-xs font-medium bg-surface-muted hover:bg-surface-muted text-ink-strong rounded transition-colors cursor-pointer"
                >
                  High FE Collinearity
                </button>
              </div>
            </div>

            {/* Interactive Stress Controls */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-5 pt-2">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="diag-ar1" className="text-ink-strong">
                    Within-Unit AR(1) Persistence <MathTex tex="\rho_1" />
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    {diagAr1.toFixed(2)}
                  </span>
                </div>
                <input
                  id="diag-ar1"
                  type="range"
                  min={0}
                  max={0.8}
                  step={0.05}
                  value={diagAr1}
                  onChange={(e) => setDiagAr1(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="diag-factor" className="text-ink-strong">
                    Common Factor Loading <MathTex tex="\lambda_i f_t" />
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    {diagFactor.toFixed(2)}
                  </span>
                </div>
                <input
                  id="diag-factor"
                  type="range"
                  min={0}
                  max={1.2}
                  step={0.05}
                  value={diagFactor}
                  onChange={(e) => setDiagFactor(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="diag-collin" className="text-ink-strong">
                    Treatment Explained Share <MathTex tex="R^2(D \sim X, \text{FE})" />
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    {(diagCollin * 100).toFixed(0)}%
                  </span>
                </div>
                <input
                  id="diag-collin"
                  type="range"
                  min={0.2}
                  max={0.96}
                  step={0.02}
                  value={diagCollin}
                  onChange={(e) => setDiagCollin(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>
            </div>
          </div>

          {/* Live Diagnostic Audit Table */}
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-surface-subtle border-b border-rule font-semibold text-ink-secondary">
                  <th className="py-3 px-5">Diagnostic Module</th>
                  <th className="py-3 px-4">Key Statistic</th>
                  <th className="py-3 px-4">Secondary Audit</th>
                  <th className="py-3 px-5 text-right">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule font-mono tabular-nums">
                <tr>
                  <td className="py-3.5 px-5 font-sans font-semibold text-ink">
                    NuisanceFitAudit (Outcome &amp; Treatment)
                  </td>
                  <td className="py-3.5 px-4 text-ink">
                    R²_Y = {liveDiag.nuisanceFit.r2Y.toFixed(3)} · R²_D ={' '}
                    {liveDiag.nuisanceFit.r2D.toFixed(3)}
                  </td>
                  <td className="py-3.5 px-4 text-ink-secondary">
                    Rem. Var(D̃) = {(liveDiag.nuisanceFit.remainingDShare * 100).toFixed(1)}% · Max
                    Leverage = {liveDiag.nuisanceFit.maxLeverage.toFixed(4)}
                  </td>
                  <td
                    className={`py-3.5 px-5 text-right font-semibold ${
                      liveDiag.nuisanceFit.remainingDShare < 0.08
                        ? 'text-warn'
                        : 'text-positive'
                    }`}
                  >
                    {liveDiag.nuisanceFit.remainingDShare < 0.08 ? 'WARN: LOW VAR' : 'PASS'}
                  </td>
                </tr>
                <tr>
                  <td className="py-3.5 px-5 font-sans font-semibold text-ink">
                    OrthogonalityAudit (Neyman Score Check)
                  </td>
                  <td className="py-3.5 px-4 text-ink">
                    corr(D̃, m̂) = {liveDiag.orthogonality.corrM.toFixed(4)} (t ={' '}
                    {liveDiag.orthogonality.tM.toFixed(2)})
                  </td>
                  <td className="py-3.5 px-4 text-ink-secondary">
                    corr(D̃, l̂) = {liveDiag.orthogonality.corrL.toFixed(4)} (t ={' '}
                    {liveDiag.orthogonality.tL.toFixed(2)})
                  </td>
                  <td
                    className={`py-3.5 px-5 text-right font-semibold ${
                      Math.abs(liveDiag.orthogonality.tM) > 1.96
                        ? 'text-warn'
                        : 'text-positive'
                    }`}
                  >
                    {Math.abs(liveDiag.orthogonality.tM) > 1.96 ? 'CHECK LEAKAGE' : 'PASS'}
                  </td>
                </tr>
                <tr>
                  <td className="py-3.5 px-5 font-sans font-semibold text-ink">
                    SerialCorrelationTest (Within-Unit AR(1))
                  </td>
                  <td className="py-3.5 px-4 text-ink">
                    ρ̂_ε = {liveDiag.epsAr1.ar1Coef.toFixed(3)} (t ={' '}
                    {liveDiag.epsAr1.tStat.toFixed(2)})
                  </td>
                  <td className="py-3.5 px-4 text-ink-secondary">
                    ρ̂_D̃ = {liveDiag.dTildeAr1.ar1Coef.toFixed(3)} (t ={' '}
                    {liveDiag.dTildeAr1.tStat.toFixed(2)}, n_pairs = {liveDiag.epsAr1.nPairs})
                  </td>
                  <td
                    className={`py-3.5 px-5 text-right font-semibold ${
                      Math.abs(liveDiag.epsAr1.tStat) > 1.96
                        ? 'text-warn'
                        : 'text-positive'
                    }`}
                  >
                    {Math.abs(liveDiag.epsAr1.tStat) > 1.96 ? 'WARN: AR(1)' : 'PASS'}
                  </td>
                </tr>
                <tr>
                  <td className="py-3.5 px-5 font-sans font-semibold text-ink">
                    PesaranCdTest (Cross-Sectional Dependence)
                  </td>
                  <td className="py-3.5 px-4 text-ink">
                    CD = {liveDiag.pesaranCd.cdStat.toFixed(2)} (p ={' '}
                    {liveDiag.pesaranCd.pValue < 0.0001
                      ? '< 0.0001'
                      : liveDiag.pesaranCd.pValue.toFixed(4)}
                    )
                  </td>
                  <td className="py-3.5 px-4 text-ink-secondary">
                    mean ρ_ij = {liveDiag.pesaranCd.meanPairCorr.toFixed(4)} (n_pairs ={' '}
                    {liveDiag.pesaranCd.nPairs})
                  </td>
                  <td
                    className={`py-3.5 px-5 text-right font-semibold ${
                      Math.abs(liveDiag.pesaranCd.cdStat) > 2.58
                        ? 'text-accent'
                        : 'text-positive'
                    }`}
                  >
                    {Math.abs(liveDiag.pesaranCd.cdStat) > 2.58 ? 'WARN: FACTOR CD' : 'PASS'}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          {/* Automated Recommendations Output */}
          <div className="p-5 bg-surface-subtle border-t border-rule space-y-2.5">
            <div className="text-xs font-semibold text-ink">
              Automated Engine Recommendations (
              <span className="font-mono font-normal text-ink-secondary">
                diag.recommendations
              </span>
              )
            </div>
            <div className="space-y-2">
              {liveDiag.recommendations.map((rec) => {
                const fixSpec: { label: string; patch: Partial<ApiConfigState> } | null =
                  rec.code === 'PESARAN_CD'
                    ? { label: 'Apply Fix: IFE + SCC', patch: { feStrategy: 'ife', vce: 'scc' } }
                    : rec.code === 'SERIAL_AR1'
                      ? {
                          label: 'Apply Fix: Two-Way + Cluster',
                          patch: { resampling: 'two_way_kfold', vce: 'cluster' },
                        }
                      : rec.code === 'LOW_RESID_D_VAR'
                        ? { label: 'Apply Fix: Mundlak CRE', patch: { feStrategy: 'cre' } }
                        : null;
                return (
                  <div
                    key={rec.code}
                    className={`text-xs px-3.5 py-2.5 rounded-md border leading-relaxed flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${
                      rec.severity === 'warn'
                        ? 'bg-warn-soft border-warn-border text-warn'
                        : 'bg-positive-soft border-positive-border text-positive'
                    }`}
                  >
                    <div>
                      <span className="font-mono font-semibold mr-2">[{rec.code}]</span>
                      {rec.message}
                    </div>
                    {fixSpec && onApplyFix && (
                      <button
                        type="button"
                        onClick={() => {
                          onApplyFix(fixSpec.patch);
                          document
                            .getElementById('api-studio')
                            ?.scrollIntoView({ behavior: 'smooth' });
                        }}
                        className="px-3 py-1.5 text-[11px] font-medium text-white bg-accent hover:bg-accent-hover rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        {fixSpec.label}
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Reproducibility Specification Diff Mode */}
      <ReproducibilityDiffLab activeConfig={activeConfig} />

      {/* 60-Second Referee Stress-Test Challenge */}
      <RefereeChallengeLab />
    </section>
  );
}

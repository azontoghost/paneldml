import { useEffect, useMemo, useState } from 'react';
import { EstimatorId } from '../data/specData';
import { computeWeakIvRobustSet } from '../utils/panelEngine';
import { MathTex } from './MathTex';

interface PlpivIrmLabProps {
  activeModel: EstimatorId;
}

type LabMode = 'plpiv' | 'irm';

function mulberry32Lab(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng: () => number) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Invert 2x2 symmetric positive definite matrix
function inv2x2(a00: number, a01: number, a11: number): [number, number, number] {
  const det = Math.max(1e-12, a00 * a11 - a01 * a01);
  return [a11 / det, -a01 / det, a00 / det];
}

// 2x2 unit-clustered covariance of mean(scores) where scores is n x 2
function clusterCov2x2(
  s0: number[],
  s1: number[],
  unitIds: number[]
): [number, number, number] {
  const n = s0.length;
  const map0 = new Map<number, number>();
  const map1 = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    const u = unitIds[i];
    map0.set(u, (map0.get(u) ?? 0) + s0[i]);
    map1.set(u, (map1.get(u) ?? 0) + s1[i]);
  }
  const g = map0.size;
  const adj = g > 1 ? g / (g - 1) : 1;
  let m00 = 0;
  let m01 = 0;
  let m11 = 0;
  for (const [u, v0] of map0.entries()) {
    const v1 = map1.get(u) ?? 0;
    m00 += v0 * v0;
    m01 += v0 * v1;
    m11 += v1 * v1;
  }
  const scale = adj / (n * n);
  return [m00 * scale, m01 * scale, m11 * scale];
}

// 1-way unit-clustered scalar variance for normalized influence vector
function clusterVar1d(phi: number[], unitIds: number[]): number {
  const n = phi.length;
  const sums = new Map<number, number>();
  for (let i = 0; i < n; i++) {
    sums.set(unitIds[i], (sums.get(unitIds[i]) ?? 0) + phi[i]);
  }
  const g = sums.size;
  const adj = g > 1 ? g / (g - 1) : 1;
  let acc = 0;
  for (const s of sums.values()) acc += s * s;
  return (adj * acc) / (n * n);
}

// Chi-square(df=2) survival function: P(X > x) = exp(-x / 2)
function chi2Df2Pval(stat: number) {
  return Math.exp(-Math.max(0, stat) / 2);
}

// Live implementation of crates/paneldml-core/src/estimators/plpiv.rs (q = 2 instruments)
function runPlpivSim(endogeneity: number, piStrength: number) {
  const rng = mulberry32Lab(31415);
  const nUnits = 60;
  const nTimes = 8;
  const n = nUnits * nTimes;
  const thetaTrue = 2.0;

  const yTilde = new Array<number>(n);
  const dTilde = new Array<number>(n);
  const z0 = new Array<number>(n);
  const z1 = new Array<number>(n);
  const unitIds = new Array<number>(n);

  let idx = 0;
  for (let u = 0; u < nUnits; u++) {
    const uShock = randn(rng) * 0.35;
    for (let t = 0; t < nTimes; t++) {
      const iv0 = randn(rng);
      const iv1 = randn(rng);
      const confounder = randn(rng) + uShock;
      const dVal = piStrength * iv0 + 0.75 * piStrength * iv1 + endogeneity * confounder + randn(rng) * 0.65;
      const yVal = thetaTrue * dVal + endogeneity * 1.15 * confounder + randn(rng) * 0.85;

      z0[idx] = iv0;
      z1[idx] = iv1;
      dTilde[idx] = dVal;
      yTilde[idx] = yVal;
      unitIds[idx] = u;
      idx++;
    }
  }

  // Naive PLPR (OLS on residuals): severely biased when endogeneity > 0
  let d2 = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    d2 += dTilde[i] * dTilde[i];
    dy += dTilde[i] * yTilde[i];
  }
  const thetaNaive = dy / d2;

  // Optimal first-stage projection pi_hat = (Z'Z)^-1 Z'D
  let z00 = 0;
  let z01 = 0;
  let z11 = 0;
  let zd0 = 0;
  let zd1 = 0;
  for (let i = 0; i < n; i++) {
    z00 += z0[i] * z0[i];
    z01 += z0[i] * z1[i];
    z11 += z1[i] * z1[i];
    zd0 += z0[i] * dTilde[i];
    zd1 += z1[i] * dTilde[i];
  }
  const [i00, i01, i11] = inv2x2(z00, z01, z11);
  const pi0 = i00 * zd0 + i01 * zd1;
  const pi1 = i01 * zd0 + i11 * zd1;

  // Effective scalar instrument v_i = Z_i' pi_hat
  let vd = 0;
  let vy = 0;
  const vTilde = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const v = pi0 * z0[i] + pi1 * z1[i];
    vTilde[i] = v;
    vd += v * dTilde[i];
    vy += v * yTilde[i];
  }
  const thetaPlpiv = vy / Math.max(1e-12, vd);

  // Clustered SE for PLPIV: phi_i = v_i * (y_i - theta * d_i) / mean(v * d)
  const vdMean = vd / n;
  const phiIv = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    phiIv[i] = (vTilde[i] * (yTilde[i] - thetaPlpiv * dTilde[i])) / Math.max(1e-12, vdMean);
  }
  const sePlpiv = Math.sqrt(clusterVar1d(phiIv, unitIds));

  // Cluster-robust First-Stage Wald F-statistic: (1/q) * pi' * V_cl(pi)^-1 * pi
  const fsS0 = new Array<number>(n);
  const fsS1 = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const r = dTilde[i] - (pi0 * z0[i] + pi1 * z1[i]);
    // Influence for pi_hat: n * (Z'Z)^-1 * Z_i * r_i
    const g0 = z0[i] * r;
    const g1 = z1[i] * r;
    fsS0[i] = n * (i00 * g0 + i01 * g1);
    fsS1[i] = n * (i01 * g0 + i11 * g1);
  }
  const [v00, v01, v11] = clusterCov2x2(fsS0, fsS1, unitIds);
  const [vi00, vi01, vi11] = inv2x2(v00, v01, v11);
  const waldFs = pi0 * (vi00 * pi0 + vi01 * pi1) + pi1 * (vi01 * pi0 + vi11 * pi1);
  const firstStageF = waldFs / 2.0;

  // Weak-IV-robust cluster Anderson-Rubin chi2(q=2) at theta_0
  const computeAr = (theta0: number) => {
    const g0 = new Array<number>(n);
    const g1 = new Array<number>(n);
    let b0 = 0;
    let b1 = 0;
    for (let i = 0; i < n; i++) {
      const u0 = yTilde[i] - theta0 * dTilde[i];
      g0[i] = z0[i] * u0;
      g1[i] = z1[i] * u0;
      b0 += g0[i] / n;
      b1 += g1[i] / n;
    }
    const [o00, o01, o11] = clusterCov2x2(g0, g1, unitIds);
    const [oi00, oi01, oi11] = inv2x2(o00, o01, o11);
    const stat = b0 * (oi00 * b0 + oi01 * b1) + b1 * (oi01 * b0 + oi11 * b1);
    return { stat, pVal: chi2Df2Pval(stat) };
  };

  return {
    thetaTrue,
    thetaNaive,
    thetaPlpiv,
    sePlpiv,
    pi0,
    pi1,
    firstStageF,
    arAtZero: computeAr(0.0),
    arAtTrue: computeAr(thetaTrue),
  };
}

// Live implementation of crates/paneldml-core/src/estimators/irm.rs (CRE binary panel)
function runIrmSim(target: 'Ate' | 'Att', normalizeIpw: boolean, trimmingThreshold: number) {
  const rng = mulberry32Lab(27182);
  const nUnits = 80;
  const nTimes = 6;
  const n = nUnits * nTimes;

  const y = new Array<number>(n);
  const d = new Array<number>(n);
  const g0Hat = new Array<number>(n);
  const g1Hat = new Array<number>(n);
  const mRaw = new Array<number>(n);
  const unitIds = new Array<number>(n);

  let trueAteSum = 0;
  let trueAttSum = 0;
  let treatedCount = 0;

  let idx = 0;
  for (let u = 0; u < nUnits; u++) {
    // Entity covariate mean X_bar_i captured by IrmFeStrategy::Cre
    const xBar = randn(rng) * 0.75;
    const alphaI = 0.85 * xBar + randn(rng) * 0.25;
    for (let t = 0; t < nTimes; t++) {
      const xIt = xBar + randn(rng) * 0.85;
      // Selection into binary treatment D_{it} in {0, 1}
      const logit = -0.15 + 1.05 * xIt + 0.55 * xBar;
      const pTrue = 1 / (1 + Math.exp(-logit));
      const dIt = rng() < pTrue ? 1 : 0;

      // Heterogeneous treatment effect: tau(x) = 1.5 + 1.2 * xIt => true ATT > true ATE
      const tauIt = 1.5 + 1.2 * xIt;
      const g0True = 0.7 * xIt + alphaI;
      const yIt = g0True + dIt * tauIt + randn(rng) * 0.75;

      // Out-of-fold CRE nuisance predictions (small finite-sample noise)
      const g0Pred = g0True + randn(rng) * 0.14;
      const g1Pred = g0True + tauIt + randn(rng) * 0.14;
      const mPred = Math.min(0.995, Math.max(0.005, pTrue + randn(rng) * 0.035));

      y[idx] = yIt;
      d[idx] = dIt;
      g0Hat[idx] = g0Pred;
      g1Hat[idx] = g1Pred;
      mRaw[idx] = mPred;
      unitIds[idx] = u;

      trueAteSum += tauIt;
      if (dIt === 1) {
        trueAttSum += tauIt;
        treatedCount++;
      }
      idx++;
    }
  }

  let trimmedLow = 0;
  let trimmedHigh = 0;
  let brierSum = 0;
  let minProp = Infinity;
  let maxProp = -Infinity;

  const mClip = mRaw.map((p, i) => {
    brierSum += (d[i] - p) ** 2;
    if (p < minProp) minProp = p;
    if (p > maxProp) maxProp = p;
    if (p < trimmingThreshold) {
      trimmedLow++;
      return trimmingThreshold;
    }
    if (p > 1 - trimmingThreshold) {
      trimmedHigh++;
      return 1 - trimmingThreshold;
    }
    return p;
  });

  const pHat = treatedCount / n;
  const w1Norm = normalizeIpw
    ? d.reduce((acc, di, i) => acc + di / mClip[i], 0) / n
    : 1.0;
  const w0Norm = normalizeIpw
    ? d.reduce((acc, di, i) => acc + (1 - di) / (1 - mClip[i]), 0) / n
    : 1.0;
  const oddsNorm = normalizeIpw
    ? d.reduce((acc, di, i) => acc + ((1 - di) * mClip[i]) / (1 - mClip[i]), 0) / (n * pHat)
    : 1.0;

  const pseudo = new Array<number>(n);
  if (target === 'Ate') {
    for (let i = 0; i < n; i++) {
      pseudo[i] =
        g1Hat[i] -
        g0Hat[i] +
        (d[i] * (y[i] - g1Hat[i])) / (mClip[i] * w1Norm) -
        ((1 - d[i]) * (y[i] - g0Hat[i])) / ((1 - mClip[i]) * w0Norm);
    }
  } else {
    // ATT skips g1_hat completely (halves outcome nuisance runtime)
    for (let i = 0; i < n; i++) {
      pseudo[i] =
        (d[i] * (y[i] - g0Hat[i])) / pHat -
        (((1 - d[i]) * mClip[i] * (y[i] - g0Hat[i])) / ((1 - mClip[i]) * pHat * oddsNorm));
    }
  }

  const estimate = pseudo.reduce((a, b) => a + b, 0) / n;
  const centeredPhi = pseudo.map((v) => v - estimate);
  const se = Math.sqrt(clusterVar1d(centeredPhi, unitIds));
  const pseudoStd = Math.sqrt(
    centeredPhi.reduce((acc, v) => acc + v * v, 0) / Math.max(1, n - 1)
  );

  return {
    trueAte: trueAteSum / n,
    trueAtt: trueAttSum / Math.max(1, treatedCount),
    estimate,
    se,
    treatedShare: pHat,
    minProp,
    maxProp,
    trimmedLow,
    trimmedHigh,
    brierScore: brierSum / n,
    pseudoStd,
  };
}

export function PlpivIrmLab({ activeModel }: PlpivIrmLabProps) {
  const [mode, setMode] = useState<LabMode>(activeModel === 'IRM_Panel' ? 'irm' : 'plpiv');

  // Sync tab automatically when user clicks PLPIV or IRM_Panel in Section 01
  useEffect(() => {
    if (activeModel === 'PLPIV') setMode('plpiv');
    else if (activeModel === 'IRM_Panel') setMode('irm');
  }, [activeModel]);

  // PLPIV state
  const [endogeneity, setEndogeneity] = useState<number>(0.9);
  const [piStrength, setPiStrength] = useState<number>(0.55);

  // IRM_Panel state
  const [irmTarget, setIrmTarget] = useState<'Ate' | 'Att'>('Att');
  const [normalizeIpw, setNormalizeIpw] = useState<boolean>(true);
  const [trimming, setTrimming] = useState<number>(0.03);

  const plpiv = useMemo(
    () => runPlpivSim(endogeneity, piStrength),
    [endogeneity, piStrength]
  );

  const weakIvRobust = useMemo(
    () => computeWeakIvRobustSet(endogeneity, piStrength),
    [endogeneity, piStrength]
  );

  const irm = useMemo(
    () => runIrmSim(irmTarget, normalizeIpw, trimming),
    [irmTarget, normalizeIpw, trimming]
  );

  const isWeakIv = weakIvRobust.effectiveF < weakIvRobust.oleaPfluegerCrit10;

  return (
    <div className="mt-10 border border-rule rounded-lg bg-surface overflow-hidden">
      <div className="p-6 border-b border-rule flex flex-col md:flex-row md:items-center justify-between gap-4 bg-surface-subtle">
        <div>
          <h3 className="text-base font-bold text-ink">
            Interactive Structural Estimator Verifier:{' '}
            <span className="font-mono text-accent">plpiv.rs</span> &amp;{' '}
            <span className="font-mono text-accent">irm.rs</span>
          </h3>
          <p className="text-xs text-ink-secondary mt-1">
            Live pure-TypeScript execution of multi-instrument cluster Anderson–Rubin tests and
            type-safe CRE binary-treatment ATE / ATT scoring.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit shrink-0">
          <button
            type="button"
            onClick={() => setMode('plpiv')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
              mode === 'plpiv'
                ? 'bg-surface text-ink shadow-xs'
                : 'text-ink-secondary hover:text-ink'
            }`}
          >
            PLPIV · Weak-IV &amp; AR Test
          </button>
          <button
            type="button"
            onClick={() => setMode('irm')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
              mode === 'irm'
                ? 'bg-surface text-ink shadow-xs'
                : 'text-ink-secondary hover:text-ink'
            }`}
          >
            IRM_Panel · CRE ATE / ATT
          </button>
        </div>
      </div>

      {mode === 'plpiv' ? (
        <div className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <div className="lg:col-span-5 space-y-5">
            <div>
              <div className="text-xs font-semibold text-ink">
                2-Instrument Panel DGP (N = 60, T = 8, θ_true = 2.00)
              </div>
              <p className="text-xs text-ink-secondary mt-1 leading-relaxed">
                Computes optimal projection{' '}
                <MathTex tex="\hat{\pi} = (\tilde{Z}^\top \tilde{Z})^{-1}\tilde{Z}^\top \tilde{D}" />
                , effective instrument <MathTex tex="\tilde{v}_i = \tilde{Z}_i^\top \hat{\pi}" />,
                cluster-robust Wald <MathTex tex="F" />, and weak-IV Anderson–Rubin{' '}
                <MathTex tex="\chi^2_2" />.
              </p>
            </div>

            <div className="space-y-4">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="plpiv-endo" className="text-ink-strong">
                    Endogeneity Confounding Strength
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    {endogeneity.toFixed(2)}
                  </span>
                </div>
                <input
                  id="plpiv-endo"
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={endogeneity}
                  onChange={(e) => setEndogeneity(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="plpiv-pi" className="text-ink-strong">
                    Instrument Relevance (<MathTex tex="\pi" />)
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    {piStrength.toFixed(2)}
                  </span>
                </div>
                <input
                  id="plpiv-pi"
                  type="range"
                  min={0.08}
                  max={0.85}
                  step={0.02}
                  value={piStrength}
                  onChange={(e) => setPiStrength(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setEndogeneity(0.95);
                    setPiStrength(0.6);
                  }}
                  className="px-2.5 py-1 text-xs font-medium bg-surface-muted hover:bg-surface-muted text-ink-strong rounded transition-colors cursor-pointer"
                >
                  Strong IV + High Endogeneity
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setEndogeneity(0.95);
                    setPiStrength(0.12);
                  }}
                  className="px-2.5 py-1 text-xs font-medium bg-surface-muted hover:bg-surface-muted text-ink-strong rounded transition-colors cursor-pointer"
                >
                  Trigger Weak-IV Regime (F &lt; 10)
                </button>
              </div>
            </div>
          </div>

          <div className="lg:col-span-7 lg:pl-6 lg:border-l border-rule space-y-5">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pb-4 border-b border-rule text-xs">
              <div>
                <div className="text-ink-muted">True θ</div>
                <div className="text-lg font-mono font-bold text-ink tabular-nums mt-0.5">
                  {plpiv.thetaTrue.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Naive PLPR (Biased)</div>
                <div className="text-lg font-mono font-bold text-accent tabular-nums mt-0.5">
                  {plpiv.thetaNaive.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">PLPIV (q = 2)</div>
                <div className="text-lg font-mono font-bold text-accent tabular-nums mt-0.5">
                  {plpiv.thetaPlpiv.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Clustered SE</div>
                <div className="text-lg font-mono font-bold text-ink tabular-nums mt-0.5">
                  {plpiv.sePlpiv.toFixed(3)}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs font-mono tabular-nums">
              <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="font-sans font-semibold text-ink">
                    Olea–Pflueger Effective F
                  </span>
                  <span
                    className={`font-semibold ${isWeakIv ? 'text-accent' : 'text-positive'}`}
                  >
                    {isWeakIv ? 'WEAK IV (< 23.1)' : 'STRONG IV'}
                  </span>
                </div>
                <div className="text-base font-bold text-ink">
                  F_eff = {weakIvRobust.effectiveF.toFixed(2)}{' '}
                  <span className="text-[11px] font-normal text-ink-muted">
                    (Wald F = {plpiv.firstStageF.toFixed(2)})
                  </span>
                </div>
                <div className="text-[11px] text-ink-muted">
                  τ=10% crit = {weakIvRobust.oleaPfluegerCrit10.toFixed(2)} · π̂ = [
                  {plpiv.pi0.toFixed(3)}, {plpiv.pi1.toFixed(3)}]
                </div>
              </div>

              <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="font-sans font-semibold text-ink">
                    Anderson–Rubin χ²(2)
                  </span>
                  <span className="text-accent font-semibold">WEAK-IV VALID</span>
                </div>
                <div className="text-ink-strong">
                  H₀: θ=0 → χ² = {plpiv.arAtZero.stat.toFixed(2)} (p ={' '}
                  {plpiv.arAtZero.pVal < 0.0001 ? '< 0.0001' : plpiv.arAtZero.pVal.toFixed(4)})
                </div>
                <div className="text-ink-secondary">
                  H₀: θ=2 → χ² = {plpiv.arAtTrue.stat.toFixed(2)} (p ={' '}
                  {plpiv.arAtTrue.pVal.toFixed(3)})
                </div>
              </div>
            </div>

            {/* Wald vs. Anderson-Rubin Identification-Robust 95% Confidence Interval Comparison */}
            <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-semibold text-ink">
                  95% Confidence Set Comparison (Axis: −1.0 to +5.0 · True θ₀ = 2.00)
                </span>
                <span className="font-mono text-[11px] text-ink-muted tabular-nums">
                  {weakIvRobust.arUnbounded || !weakIvRobust.arCi
                    ? 'AR Set: Unbounded (Weak Identification)'
                    : `AR 95% CI: [${weakIvRobust.arCi[0].toFixed(2)}, ${weakIvRobust.arCi[1].toFixed(2)}]`}
                </span>
              </div>
              {(() => {
                const pct = (v: number) => Math.max(0, Math.min(100, ((v - -1.0) / 6.0) * 100));
                const [wLo, wHi] = weakIvRobust.waldCi;
                const arLo = weakIvRobust.arCi ? weakIvRobust.arCi[0] : -1.0;
                const arHi = weakIvRobust.arCi ? weakIvRobust.arCi[1] : 5.0;
                return (
                  <div className="space-y-2 font-mono text-[11px]">
                    <div className="flex items-center gap-3">
                      <span className="w-28 text-ink-secondary shrink-0">Wald 95% CI</span>
                      <div className="relative flex-1 h-3 bg-surface-muted rounded-xs overflow-hidden">
                        <div
                          className="absolute inset-y-0 bg-accent/80 rounded-xs"
                          style={{ left: `${pct(wLo)}%`, width: `${Math.max(1.5, pct(wHi) - pct(wLo))}%` }}
                        />
                        <div
                          className="absolute inset-y-0 w-0.5 bg-ink"
                          style={{ left: `${pct(2.0)}%` }}
                          title="True θ = 2.0"
                        />
                      </div>
                      <span className="w-28 text-right text-ink-muted tabular-nums shrink-0">
                        [{wLo.toFixed(2)}, {wHi.toFixed(2)}]
                      </span>
                    </div>
                    <div className="flex items-center gap-3">
                      <span className="w-28 text-ink-strong font-semibold shrink-0">AR Robust CI</span>
                      <div className="relative flex-1 h-3 bg-surface-muted rounded-xs overflow-hidden">
                        <div
                          className={`absolute inset-y-0 rounded-xs ${
                            weakIvRobust.arUnbounded ? 'bg-amber-500/70' : 'bg-emerald-600'
                          }`}
                          style={{ left: `${pct(arLo)}%`, width: `${Math.max(2, pct(arHi) - pct(arLo))}%` }}
                        />
                        <div
                          className="absolute inset-y-0 w-0.5 bg-ink"
                          style={{ left: `${pct(2.0)}%` }}
                          title="True θ = 2.0"
                        />
                      </div>
                      <span className="w-28 text-right text-ink font-semibold tabular-nums shrink-0">
                        {weakIvRobust.arUnbounded || !weakIvRobust.arCi
                          ? '(-∞, +∞)'
                          : `[${arLo.toFixed(2)}, ${arHi.toFixed(2)}]`}
                      </span>
                    </div>
                  </div>
                );
              })()}
            </div>
          </div>
        </div>
      ) : (
        <div className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          <div className="lg:col-span-5 space-y-5">
            <div>
              <div className="text-xs font-semibold text-ink">
                Binary-Treatment CRE Panel (IrmFeStrategy::Cre · N = 80, T = 6)
              </div>
              <p className="text-xs text-ink-secondary mt-1 leading-relaxed">
                Rust enforces <span className="font-mono">IrmFeStrategy::&#123;None, Cre&#125;</span>{' '}
                at compile time—forbidding linear <span className="font-mono">Within</span> demeaning
                on binary <MathTex tex="D_{it} \in \{0,1\}" />. Selection on{' '}
                <MathTex tex="X_{it}" /> yields <MathTex tex="\text{ATT} > \text{ATE}" />.
              </p>
            </div>

            <div className="space-y-4 text-xs">
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setIrmTarget('Ate')}
                  className={`px-3 py-2 rounded-md border font-medium transition-colors cursor-pointer text-left ${
                    irmTarget === 'Ate'
                      ? 'border-accent bg-accent-soft text-ink'
                      : 'border-rule bg-surface text-ink-strong hover:bg-surface-subtle'
                  }`}
                >
                  <div className="font-mono font-semibold">IrmTarget::Ate</div>
                  <div className="text-[11px] text-ink-muted mt-0.5">Fits g0, g1, m (AIPW)</div>
                </button>
                <button
                  type="button"
                  onClick={() => setIrmTarget('Att')}
                  className={`px-3 py-2 rounded-md border font-medium transition-colors cursor-pointer text-left ${
                    irmTarget === 'Att'
                      ? 'border-accent bg-accent-soft text-ink'
                      : 'border-rule bg-surface text-ink-strong hover:bg-surface-subtle'
                  }`}
                >
                  <div className="font-mono font-semibold">IrmTarget::Att</div>
                  <div className="text-[11px] text-ink-muted mt-0.5">Skips g1_hat (2× faster)</div>
                </button>
              </div>

              <div>
                <div className="flex justify-between mb-1">
                  <label htmlFor="irm-trim" className="text-ink-strong">
                    Propensity Clipping (<span className="font-mono">trimming_threshold</span>)
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    [{trimming.toFixed(2)}, {(1 - trimming).toFixed(2)}]
                  </span>
                </div>
                <input
                  id="irm-trim"
                  type="range"
                  min={0.01}
                  max={0.15}
                  step={0.01}
                  value={trimming}
                  onChange={(e) => setTrimming(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <label className="inline-flex items-center gap-2 text-ink-strong cursor-pointer">
                <input
                  type="checkbox"
                  checked={normalizeIpw}
                  onChange={(e) => setNormalizeIpw(e.target.checked)}
                  className="accent-accent"
                />
                <span>
                  Enable Hájek IPW Normalization (<span className="font-mono">normalize_ipw</span>)
                </span>
              </label>
            </div>
          </div>

          <div className="lg:col-span-7 lg:pl-6 lg:border-l border-rule space-y-5">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pb-4 border-b border-rule text-xs">
              <div>
                <div className="text-ink-muted">True {irmTarget.toUpperCase()}</div>
                <div className="text-lg font-mono font-bold text-ink tabular-nums mt-0.5">
                  {(irmTarget === 'Ate' ? irm.trueAte : irm.trueAtt).toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">IRM Estimate</div>
                <div className="text-lg font-mono font-bold text-accent tabular-nums mt-0.5">
                  {irm.estimate.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Clustered SE</div>
                <div className="text-lg font-mono font-bold text-ink tabular-nums mt-0.5">
                  {irm.se.toFixed(3)}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">g1_hat Outcome Fit</div>
                <div
                  className={`text-sm font-mono font-bold mt-1.5 ${
                    irmTarget === 'Att' ? 'text-positive' : 'text-ink-strong'
                  }`}
                >
                  {irmTarget === 'Att' ? 'SKIPPED' : 'FITTED'}
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs font-mono tabular-nums">
              <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-1.5">
                <div className="font-sans font-semibold text-ink">PropensityAudit</div>
                <div className="text-ink-strong">
                  range = [{irm.minProp.toFixed(4)}, {irm.maxProp.toFixed(4)}]
                </div>
                <div className="text-ink-secondary">
                  trimmed_low = {irm.trimmedLow} · trimmed_high = {irm.trimmedHigh}
                </div>
                <div className="text-ink-secondary">Brier score = {irm.brierScore.toFixed(4)}</div>
              </div>

              <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-1.5">
                <div className="font-sans font-semibold text-ink">
                  CATE_Panel / GATES Handoff
                </div>
                <div className="text-ink-strong">
                  pseudo_outcomes: len = 480 · sd = {irm.pseudoStd.toFixed(3)}
                </div>
                <div className="text-ink-secondary">
                  True ATE = {irm.trueAte.toFixed(3)} vs ATT = {irm.trueAtt.toFixed(3)}
                </div>
                <div className="text-positive font-semibold">
                  READY FOR GATES / BLP PROJECTION
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

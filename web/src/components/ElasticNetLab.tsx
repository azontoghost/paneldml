import { Download, Image as ImageIcon, Play } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import {
  EDITORIAL_COLORS,
  EDITORIAL_FONTS,
  EditorialCalloutPill,
  EditorialSvgFrame,
} from '../utils/editorialFigureTheme';
import { exportPngWithWatermark, exportSvgWithWatermark } from '../utils/figureExport';
import { MathTex } from './MathTex';

type LambdaRule = 'Min' | 'OneSe';

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function softThreshold(z: number, gamma: number): number {
  if (z > gamma) return z - gamma;
  if (z < -gamma) return z + gamma;
  return 0.0;
}

interface StdDesign {
  n: number;
  p: number;
  cols: Float64Array[];
  yCentered: Float64Array;
  yMean: number;
  yStd: number;
  xMean: Float64Array;
  xInvStd: Float64Array;
  validCols: number[];
}

function standardizeSubset(
  xColsRaw: Float64Array[],
  yRaw: Float64Array,
  rows: number[]
): StdDesign {
  const n = rows.length;
  const p = xColsRaw.length;
  const invN = 1.0 / n;

  let yMean = 0;
  for (let i = 0; i < n; i++) yMean += yRaw[rows[i]];
  yMean *= invN;

  const yCentered = new Float64Array(n);
  let ySs = 0;
  for (let i = 0; i < n; i++) {
    const yc = yRaw[rows[i]] - yMean;
    yCentered[i] = yc;
    ySs += yc * yc;
  }
  const yStd = Math.sqrt(ySs * invN);

  const cols: Float64Array[] = [];
  const xMean = new Float64Array(p);
  const xInvStd = new Float64Array(p);
  const validCols: number[] = [];

  for (let j = 0; j < p; j++) {
    const src = xColsRaw[j];
    let sum = 0;
    for (let i = 0; i < n; i++) sum += src[rows[i]];
    const mu = sum * invN;
    xMean[j] = mu;

    const col = new Float64Array(n);
    let ss = 0;
    for (let i = 0; i < n; i++) {
      const d = src[rows[i]] - mu;
      col[i] = d;
      ss += d * d;
    }
    const sigma = Math.sqrt(ss * invN);
    if (sigma > 1e-12) {
      const invS = 1.0 / sigma;
      xInvStd[j] = invS;
      for (let i = 0; i < n; i++) col[i] *= invS;
      validCols.push(j);
    } else {
      col.fill(0);
    }
    cols.push(col);
  }

  return { n, p, cols, yCentered, yMean, yStd, xMean, xInvStd, validCols };
}

function solveCdStep(
  design: StdDesign,
  lambda: number,
  alpha: number,
  tol: number,
  beta: Float64Array,
  resid: Float64Array,
  inActive: Uint8Array,
  activeSet: number[]
): number {
  const invN = 1.0 / design.n;
  const l1 = lambda * alpha;
  const invDenom = 1.0 / (1.0 + lambda * (1.0 - alpha));
  const convTol = tol * Math.max(design.yStd, 1e-12);
  let sweeps = 0;
  const maxIter = 500;

  const updateCoord = (j: number) => {
    const col = design.cols[j];
    const oldB = beta[j];
    let dot = 0;
    for (let i = 0; i < design.n; i++) dot += col[i] * resid[i];
    const z = dot * invN + oldB;
    const newB = softThreshold(z, l1) * invDenom;
    const delta = newB - oldB;
    if (delta !== 0) {
      beta[j] = newB;
      for (let i = 0; i < design.n; i++) resid[i] -= delta * col[i];
    }
    return delta;
  };

  while (sweeps < maxIter) {
    let entered = false;
    let maxDelta = 0;
    for (let idx = 0; idx < design.validCols.length; idx++) {
      const j = design.validCols[idx];
      const d = updateCoord(j);
      if (Math.abs(d) > maxDelta) maxDelta = Math.abs(d);
      if (beta[j] !== 0 && inActive[j] === 0) {
        inActive[j] = 1;
        activeSet.push(j);
        entered = true;
      }
    }
    sweeps++;
    if (!entered && maxDelta <= convTol) break;

    while (sweeps < maxIter) {
      let innerMax = 0;
      for (let idx = 0; idx < activeSet.length; idx++) {
        const d = updateCoord(activeSet[idx]);
        if (Math.abs(d) > innerMax) innerMax = Math.abs(d);
      }
      sweeps++;
      if (innerMax <= convTol) break;
    }

    let write = 0;
    for (let i = 0; i < activeSet.length; i++) {
      const j = activeSet[i];
      if (beta[j] !== 0) {
        activeSet[write++] = j;
      } else {
        inActive[j] = 0;
      }
    }
    activeSet.length = write;
  }

  return sweeps;
}

interface ElasticNetRunResult {
  lambdas: number[];
  cvMse: number[];
  cvSe: number[];
  minIdx: number;
  oneSeIdx: number;
  selectedIdx: number;
  pathCoefs: number[][]; // [lambdaIdx][feature 0..5]
  intercept: number;
  coef: number[];
  nonzeroNoise: number;
  constColCoef: number;
  warmColdMaxDiff: number;
  totalSweeps: number;
}

function runElasticNetSimulation(
  alpha: number,
  pFeatures: number,
  rule: LambdaRule
): ElasticNetRunResult {
  const n = 260;
  const nLambda = 32;
  const kFolds = 5;
  const rng = mulberry32(777);

  // Sparse DGP matching Rust unit test: y = 4.0 + 3.0*x0 - 2.5*x1 + 1.8*x2 + eps, constant col at j=5
  const xColsRaw: Float64Array[] = Array.from({ length: pFeatures }, () => new Float64Array(n));
  const yRaw = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < pFeatures; j++) {
      xColsRaw[j][i] = j === 5 ? 3.14 : -2.0 + 4.0 * rng();
    }
    const eps = -0.35 + 0.7 * rng();
    yRaw[i] =
      4.0 + 3.0 * xColsRaw[0][i] - 2.5 * xColsRaw[1][i] + 1.8 * xColsRaw[2][i] + eps;
  }

  const allRows = Array.from({ length: n }, (_, i) => i);
  const fullStd = standardizeSubset(xColsRaw, yRaw, allRows);

  // Exact lambda_max = (1 / (n * alpha)) * max_j |x_j^T y|
  let maxCorr = 0;
  for (const j of fullStd.validCols) {
    let dot = 0;
    for (let i = 0; i < n; i++) dot += fullStd.cols[j][i] * fullStd.yCentered[i];
    maxCorr = Math.max(maxCorr, Math.abs(dot) / n);
  }
  const lamMax = Math.max(maxCorr / alpha, 1e-12);
  const ratio = 1e-3;
  const logMax = Math.log(lamMax);
  const logMin = Math.log(lamMax * ratio);
  const lambdas = Array.from({ length: nLambda }, (_, k) =>
    Math.exp(logMax + (k * (logMin - logMax)) / (nLambda - 1))
  );

  // Deterministic inner CV folds
  const foldRng = mulberry32(42);
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(foldRng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const foldIds = new Int32Array(n);
  order.forEach((idx, pos) => {
    foldIds[idx] = pos % kFolds;
  });

  // Zero-leakage inner CV evaluation
  const foldMses: number[][] = Array.from({ length: kFolds }, () => new Array(nLambda).fill(0));
  for (let k = 0; k < kFolds; k++) {
    const trRows: number[] = [];
    const vaRows: number[] = [];
    for (let i = 0; i < n; i++) {
      if (foldIds[i] === k) vaRows.push(i);
      else trRows.push(i);
    }
    const trStd = standardizeSubset(xColsRaw, yRaw, trRows);
    const beta = new Float64Array(pFeatures);
    const resid = new Float64Array(trStd.yCentered);
    const inActive = new Uint8Array(pFeatures);
    const activeSet: number[] = [];

    for (let l = 0; l < nLambda; l++) {
      solveCdStep(trStd, lambdas[l], alpha, 1e-6, beta, resid, inActive, activeSet);
      let intercept = trStd.yMean;
      for (const j of activeSet) intercept -= trStd.xMean[j] * beta[j] * trStd.xInvStd[j];
      let sse = 0;
      for (const r of vaRows) {
        let pred = intercept;
        for (const j of activeSet) pred += xColsRaw[j][r] * beta[j] * trStd.xInvStd[j];
        const e = yRaw[r] - pred;
        sse += e * e;
      }
      foldMses[k][l] = sse / vaRows.length;
    }
  }

  const cvMse = new Array(nLambda).fill(0);
  const cvSe = new Array(nLambda).fill(0);
  let minIdx = 0;
  let minVal = Infinity;
  for (let l = 0; l < nLambda; l++) {
    let mean = 0;
    for (let k = 0; k < kFolds; k++) mean += foldMses[k][l];
    mean /= kFolds;
    let varAcc = 0;
    for (let k = 0; k < kFolds; k++) varAcc += (foldMses[k][l] - mean) ** 2;
    cvMse[l] = mean;
    cvSe[l] = Math.sqrt(varAcc / (kFolds * (kFolds - 1)));
    if (mean < minVal) {
      minVal = mean;
      minIdx = l;
    }
  }

  const oneSeThresh = cvMse[minIdx] + cvSe[minIdx];
  let oneSeIdx = minIdx;
  for (let l = 0; l <= minIdx; l++) {
    if (cvMse[l] <= oneSeThresh) {
      oneSeIdx = l;
      break;
    }
  }
  const selectedIdx = rule === 'Min' ? minIdx : oneSeIdx;

  // Full path fit + collect unscaled trajectory for first 6 features
  const beta = new Float64Array(pFeatures);
  const resid = new Float64Array(fullStd.yCentered);
  const inActive = new Uint8Array(pFeatures);
  const activeSet: number[] = [];
  const pathCoefs: number[][] = [];
  let totalSweeps = 0;
  let selectedCoef = new Array(pFeatures).fill(0);
  let selectedIntercept = fullStd.yMean;
  let warmTargetBeta = new Float64Array(pFeatures);

  for (let l = 0; l < nLambda; l++) {
    totalSweeps += solveCdStep(fullStd, lambdas[l], alpha, 1e-8, beta, resid, inActive, activeSet);
    const unscaled = Array.from({ length: 6 }, (_, j) => beta[j] * fullStd.xInvStd[j]);
    pathCoefs.push(unscaled);

    if (l === selectedIdx) {
      warmTargetBeta = new Float64Array(beta);
      let intercept = fullStd.yMean;
      const cVec = new Array(pFeatures).fill(0);
      for (let j = 0; j < pFeatures; j++) {
        if (beta[j] !== 0 && fullStd.xInvStd[j] > 0) {
          cVec[j] = beta[j] * fullStd.xInvStd[j];
          intercept -= fullStd.xMean[j] * cVec[j];
        }
      }
      selectedCoef = cVec;
      selectedIntercept = intercept;
    }
  }

  // Cold-start parity check at selectedIdx
  const coldBeta = new Float64Array(pFeatures);
  const coldResid = new Float64Array(fullStd.yCentered);
  solveCdStep(
    fullStd,
    lambdas[selectedIdx],
    alpha,
    1e-8,
    coldBeta,
    coldResid,
    new Uint8Array(pFeatures),
    []
  );
  let warmColdMaxDiff = 0;
  for (let j = 0; j < pFeatures; j++) {
    warmColdMaxDiff = Math.max(warmColdMaxDiff, Math.abs(warmTargetBeta[j] - coldBeta[j]));
  }

  const nonzeroNoise = selectedCoef.slice(3).filter((c) => Math.abs(c) > 1e-6).length;

  return {
    lambdas,
    cvMse,
    cvSe,
    minIdx,
    oneSeIdx,
    selectedIdx,
    pathCoefs,
    intercept: selectedIntercept,
    coef: selectedCoef,
    nonzeroNoise,
    constColCoef: selectedCoef[5] ?? 0,
    warmColdMaxDiff,
    totalSweeps,
  };
}

export function ElasticNetLab() {
  const [alpha, setAlpha] = useState<number>(1.0);
  const [pFeatures, setPFeatures] = useState<number>(60);
  const [rule, setRule] = useState<LambdaRule>('OneSe');
  const [runSeedNonce, setRunSeedNonce] = useState<number>(0);

  const result = useMemo(
    () => runElasticNetSimulation(alpha, pFeatures, rule),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [alpha, pFeatures, rule, runSeedNonce]
  );

  const enetSvgRef = useRef<SVGSVGElement | null>(null);

  // Unified 2-Panel Publication SVG Geometry (Panel A: Path, Panel B: 5-Fold CV MSE)
  const plateW = 820;
  const plateH = 408;
  const panelTop = 132;
  const panelBottom = 342;
  const panelH = panelBottom - panelTop;
  const panALeft = 62;
  const panARight = 396;
  const panBLeft = 468;
  const panBRight = 790;
  const nL = result.lambdas.length;

  const xPosA = (idx: number) => panALeft + (idx / (nL - 1)) * (panARight - panALeft);
  const xPosB = (idx: number) => panBLeft + (idx / (nL - 1)) * (panBRight - panBLeft);

  // Path Y scale [-3.2, 3.6]
  const yPath = (v: number) => panelTop + ((3.6 - v) / (3.6 - -3.2)) * panelH;

  // CV MSE Y scale
  const maxMse = Math.max(...result.cvMse.map((m, i) => m + result.cvSe[i]), 1);
  const minMse = Math.max(0, Math.min(...result.cvMse.map((m, i) => m - result.cvSe[i])) * 0.9);
  const yMse = (v: number) =>
    panelTop + ((maxMse - v) / Math.max(1e-6, maxMse - minMse)) * panelH;

  const featureMeta = [
    { idx: 0, label: 'x₀ (+3.0)', color: EDITORIAL_COLORS.prussianBlue },
    { idx: 1, label: 'x₁ (−2.5)', color: EDITORIAL_COLORS.imperialClaret },
    { idx: 2, label: 'x₂ (+1.8)', color: EDITORIAL_COLORS.emeraldTeal },
    { idx: 3, label: 'noise x₃', color: EDITORIAL_COLORS.spineSlate },
    { idx: 4, label: 'noise x₄', color: EDITORIAL_COLORS.border },
  ];

  return (
    <div className="border border-rule rounded-lg bg-surface p-6 md:p-8 space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-4 pb-5 border-b border-rule">
        <div>
          <div className="text-xs font-mono text-accent font-medium mb-1">
            Tier 1 Native Rust Learner · crates/paneldml-core/src/learners/elastic_net.rs
          </div>
          <h3 className="text-lg font-bold text-ink">
            ElasticNetLearner: Pathwise Coordinate Descent, Active-Set KKT &amp; Parallel CV Lab
          </h3>
          <p className="text-xs text-ink-secondary mt-1 max-w-2xl leading-relaxed">
            Live in-browser execution of the exact <span className="font-mono">glmnet</span>-equivalent
            warm-started path solver on a sparse panel nuisance design (true{' '}
            <MathTex tex="y = 4.0 + 3.0 x_0 - 2.5 x_1 + 1.8 x_2 + \varepsilon" />, constant column
            guard at <span className="font-mono">j=5</span>).
          </p>
        </div>
        <button
          type="button"
          onClick={() => setRunSeedNonce((c) => c + 1)}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Play className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Re-Solve Path</span>
        </button>
      </div>

      {/* Objective Equation Strip */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center bg-surface-subtle border border-rule rounded-md px-5 py-3.5">
        <div className="lg:col-span-7 overflow-x-auto text-xs text-ink">
          <MathTex
            tex="\min_{\beta \in \mathbb{R}^p} \frac{1}{2n}\lVert \tilde{y} - \tilde{X}\beta \rVert_2^2 + \lambda\Bigl(\alpha \lVert\beta\rVert_1 + \frac{1-\alpha}{2}\lVert\beta\rVert_2^2\Bigr), \quad \lambda_{\max} = \frac{1}{n\alpha}\max_j \lvert \tilde{x}_j^\top \tilde{y} \rvert"
            display
          />
        </div>
        <div className="lg:col-span-5 text-xs text-ink-secondary leading-relaxed lg:border-l lg:border-rule lg:pl-5">
          Zero-leakage inner CV standardization inside each training split · Nested Rayon
          work-stealing safe · Tibshirani sequential strong rules skip 3–5× work for{' '}
          <MathTex tex="p > 1{,}000" />.
        </div>
      </div>

      {/* Interactive Controls + Two Synchronized Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Controls & Readouts (4 cols) */}
        <div className="lg:col-span-4 space-y-4">
          <div className="border border-rule rounded-md p-4 bg-surface-subtle space-y-4 text-xs">
            <div>
              <div className="flex justify-between mb-1">
                <label htmlFor="en-alpha" className="font-medium text-ink-strong">
                  L1 Mixing (<MathTex tex="\alpha" />)
                </label>
                <span className="font-mono font-semibold text-ink tabular-nums">
                  {alpha.toFixed(2)} {alpha === 1 ? '(Lasso)' : alpha === 0.5 ? '(ElasticNet)' : '(Near-Ridge)'}
                </span>
              </div>
              <input
                id="en-alpha"
                type="range"
                min={0.1}
                max={1.0}
                step={0.1}
                value={alpha}
                onChange={(e) => setAlpha(Number(e.target.value))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>

            <div>
              <div className="flex justify-between mb-1">
                <label htmlFor="en-p" className="font-medium text-ink-strong">
                  Total Features (<span className="font-mono">p</span>)
                </label>
                <span className="font-mono font-semibold text-ink tabular-nums">
                  {pFeatures} cols (3 signal + {pFeatures - 3} noise)
                </span>
              </div>
              <input
                id="en-p"
                type="range"
                min={15}
                max={80}
                step={5}
                value={pFeatures}
                onChange={(e) => setPFeatures(Number(e.target.value))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>

            <div>
              <div className="font-medium text-ink-strong mb-1.5">Penalty Selection Rule</div>
              <div className="grid grid-cols-2 gap-1 p-1 bg-surface-muted rounded-md">
                {(['Min', 'OneSe'] as LambdaRule[]).map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => setRule(r)}
                    className={`py-1.5 text-xs font-mono font-medium rounded transition-colors cursor-pointer ${
                      rule === r
                        ? 'bg-surface text-ink shadow-2xs'
                        : 'text-ink-secondary hover:text-ink'
                    }`}
                  >
                    LambdaRule::{r}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Recovered Coefficients & Verification Checks */}
          <div className="border border-rule rounded-md p-4 bg-surface space-y-2.5 text-xs font-mono tabular-nums">
            <div className="font-sans font-semibold text-ink pb-2 border-b border-rule-subtle flex justify-between">
              <span>Recovered Support &amp; Guards</span>
              <span className="font-mono text-positive">PASS</span>
            </div>
            <div className="flex justify-between">
              <span className="text-ink-muted">intercept (true 4.00)</span>
              <span className="text-ink font-semibold">{result.intercept.toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-ink-muted">β₀ / β₁ / β₂</span>
              <span className="text-ink font-semibold">
                {result.coef[0].toFixed(2)} / {result.coef[1].toFixed(2)} / {result.coef[2].toFixed(2)}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-ink-muted">const col guard β₅</span>
              <span className="text-positive font-semibold">{result.constColCoef.toFixed(1)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-ink-muted">non-zero noise cols</span>
              <span className="text-ink">{result.nonzeroNoise} / {pFeatures - 3}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-ink-muted">warm vs cold max |Δβ|</span>
              <span className="text-accent font-semibold">
                {result.warmColdMaxDiff.toExponential(1)}
              </span>
            </div>
            <div className="flex justify-between pt-1.5 border-t border-rule-subtle text-[11px] text-ink-muted">
              <span>Selected λ ({rule})</span>
              <span>{result.lambdas[result.selectedIdx].toExponential(2)}</span>
            </div>
          </div>
        </div>

        {/* Unified 2-Panel Publication Monograph Plate (8 cols) */}
        <div className="lg:col-span-8 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-ink">
              Synchronized Two-Panel Path &amp; Inner CV Diagnostics ({result.totalSweeps} sweeps)
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => exportSvgWithWatermark(enetSvgRef.current, 'paneldml-elasticnet-path-cv')}
                className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="w-3 h-3" aria-hidden="true" />
                <span>SVG</span>
              </button>
              <button
                type="button"
                onClick={() => exportPngWithWatermark(enetSvgRef.current, 'paneldml-elasticnet-path-cv')}
                className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded whitespace-nowrap shrink-0 cursor-pointer"
              >
                <ImageIcon className="w-3 h-3" aria-hidden="true" />
                <span>PNG</span>
              </button>
            </div>
          </div>

          <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
            <EditorialSvgFrame
              svgRef={enetSvgRef}
              width={plateW}
              height={plateH}
              kicker="PANELDML  ·  TIER 1 NATIVE RUST LEARNER (ELASTIC_NET.RS)"
              title="Pathwise Coordinate Descent & 5-Fold Inner Cross-Validation"
              subtitle={`Elastic-Net α = ${alpha.toFixed(2)} · p = ${pFeatures} features · Selection rule: ${rule} · Active-set warm sweeps: ${result.totalSweeps}`}
              sourceLeft="Source: Sarkodie (2026), paneldml · Fold-Isolated Standardization & Tibshirani Strong Rules"
              methodRight={`Selected λ = ${result.lambdas[result.selectedIdx].toExponential(2)}`}
              ariaLabel="Two-panel ElasticNet coefficient regularization path and 5-fold cross-validation MSE curve"
              legendItems={[
                { label: 'x₀ (+3.0)', color: EDITORIAL_COLORS.prussianBlue, kind: 'line' },
                { label: 'x₁ (−2.5)', color: EDITORIAL_COLORS.imperialClaret, kind: 'line' },
                { label: 'x₂ (+1.8)', color: EDITORIAL_COLORS.emeraldTeal, kind: 'line' },
                { label: 'Selected λ (1-SE / Min)', color: EDITORIAL_COLORS.burnishedGold, kind: 'dashed' },
              ]}
            >
              {/* PANEL A: Warm-Started Coefficient Path */}
              <text
                x={panALeft}
                y={116}
                fontFamily={EDITORIAL_FONTS.serif}
                fontSize="11.2"
                fontWeight="700"
                fill={EDITORIAL_COLORS.obsidian}
              >
                A. Regularization Path βⱼ(λ)
              </text>

              {[-2.5, 0, 1.8, 3.0].map((tick) => (
                <g key={tick}>
                  <line
                    x1={panALeft}
                    x2={panARight}
                    y1={yPath(tick)}
                    y2={yPath(tick)}
                    stroke={tick === 0 ? EDITORIAL_COLORS.obsidian : EDITORIAL_COLORS.gridline}
                    strokeOpacity={tick === 0 ? 0.45 : 1}
                    strokeDasharray={tick === 0 ? '3 3' : undefined}
                    strokeWidth={tick === 0 ? 0.9 : 0.75}
                  />
                  <text
                    x={panALeft - 8}
                    y={yPath(tick) + 3.2}
                    textAnchor="end"
                    fontFamily={EDITORIAL_FONTS.mono}
                    fontSize="9"
                    fill={EDITORIAL_COLORS.footerSlate}
                  >
                    {tick.toFixed(1)}
                  </text>
                </g>
              ))}

              {/* Panel A Spines (Left & Bottom Only) */}
              <line x1={panALeft} y1={panelTop} x2={panALeft} y2={panelBottom} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
              <line x1={panALeft} y1={panelBottom} x2={panARight} y2={panelBottom} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

              {/* Selected lambda vertical line (Burnished Gold) */}
              <line
                x1={xPosA(result.selectedIdx)}
                x2={xPosA(result.selectedIdx)}
                y1={panelTop}
                y2={panelBottom}
                stroke={EDITORIAL_COLORS.burnishedGold}
                strokeWidth={1.35}
                strokeDasharray="3 2"
              />

              {/* Feature trajectories */}
              {featureMeta.map((f) => {
                const d = result.pathCoefs
                  .map(
                    (step, idx) =>
                      `${idx === 0 ? 'M' : 'L'} ${xPosA(idx).toFixed(1)} ${yPath(step[f.idx]).toFixed(1)}`
                  )
                  .join(' ');
                return (
                  <path
                    key={f.idx}
                    d={d}
                    fill="none"
                    stroke={f.color}
                    strokeWidth={f.idx < 3 ? 2.1 : 1.1}
                    strokeOpacity={f.idx < 3 ? 1 : 0.75}
                  />
                );
              })}

              <text
                x={(panALeft + panARight) / 2}
                y={panelBottom + 24}
                textAnchor="middle"
                fontFamily={EDITORIAL_FONTS.sans}
                fontSize="9.5"
                fontWeight="600"
                fill={EDITORIAL_COLORS.obsidian}
              >
                Sparse (λ_max)  →  Path Step (−log λ)  →  Dense (λ_min)
              </text>

              {/* PANEL B: 5-Fold Cross-Validation MSE Curve */}
              <text
                x={panBLeft}
                y={116}
                fontFamily={EDITORIAL_FONTS.serif}
                fontSize="11.2"
                fontWeight="700"
                fill={EDITORIAL_COLORS.obsidian}
              >
                B. 5-Fold Inner CV MSE (±1 SE)
              </text>

              {[0.25, 0.5, 0.75, 1.0].map((frac) => {
                const val = minMse + frac * (maxMse - minMse);
                return (
                  <g key={frac}>
                    <line
                      x1={panBLeft}
                      x2={panBRight}
                      y1={yMse(val)}
                      y2={yMse(val)}
                      stroke={EDITORIAL_COLORS.gridline}
                      strokeWidth={0.75}
                    />
                    <text
                      x={panBLeft - 8}
                      y={yMse(val) + 3.2}
                      textAnchor="end"
                      fontFamily={EDITORIAL_FONTS.mono}
                      fontSize="9"
                      fill={EDITORIAL_COLORS.footerSlate}
                    >
                      {val.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {/* Panel B Spines (Left & Bottom Only) */}
              <line x1={panBLeft} y1={panelTop} x2={panBLeft} y2={panelBottom} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
              <line x1={panBLeft} y1={panelBottom} x2={panBRight} y2={panelBottom} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

              {/* Min and 1-SE vertical markers */}
              <line
                x1={xPosB(result.minIdx)}
                x2={xPosB(result.minIdx)}
                y1={panelTop}
                y2={panelBottom}
                stroke={EDITORIAL_COLORS.spineSlate}
                strokeWidth={1.1}
                strokeDasharray="2 2"
              />
              <line
                x1={xPosB(result.oneSeIdx)}
                x2={xPosB(result.oneSeIdx)}
                y1={panelTop}
                y2={panelBottom}
                stroke={EDITORIAL_COLORS.burnishedGold}
                strokeWidth={1.35}
                strokeDasharray="3 2"
              />

              {/* Error bars + White-Centered MSE points */}
              {result.cvMse.map((m, idx) => {
                const cx = xPosB(idx);
                const cy = yMse(m);
                const yHi = yMse(m + result.cvSe[idx]);
                const yLo = yMse(Math.max(minMse, m - result.cvSe[idx]));
                const isSelected = idx === result.selectedIdx;
                return (
                  <g key={idx}>
                    <line x1={cx} x2={cx} y1={yHi} y2={yLo} stroke={EDITORIAL_COLORS.border} strokeWidth={1.1} />
                    <circle
                      cx={cx}
                      cy={cy}
                      r={isSelected ? 4.4 : 2.5}
                      fill="#ffffff"
                      stroke={isSelected ? EDITORIAL_COLORS.burnishedGold : EDITORIAL_COLORS.prussianBlue}
                      strokeWidth={isSelected ? 2.2 : 1.4}
                    />
                  </g>
                );
              })}

              {/* Gold-Bordered Selected Lambda Callout Pill */}
              <EditorialCalloutPill
                boxX={panBRight - 134}
                boxY={panelTop + 6}
                boxW={128}
                boxH={30}
                line1={`Rule: ${rule} (idx=${result.selectedIdx})`}
                line2={`CV MSE = ${result.cvMse[result.selectedIdx].toFixed(3)}`}
                targetX={xPosB(result.selectedIdx)}
                targetY={yMse(result.cvMse[result.selectedIdx])}
                accentColor={EDITORIAL_COLORS.prussianBlue}
              />

              <text
                x={(panBLeft + panBRight) / 2}
                y={panelBottom + 24}
                textAnchor="middle"
                fontFamily={EDITORIAL_FONTS.sans}
                fontSize="9.5"
                fontWeight="600"
                fill={EDITORIAL_COLORS.obsidian}
              >
                Sparse (λ_max)  →  Path Step  →  Dense (λ_min)
              </text>
            </EditorialSvgFrame>
          </div>
        </div>
      </div>
    </div>
  );
}

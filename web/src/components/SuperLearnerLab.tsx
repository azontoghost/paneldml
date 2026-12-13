import { useMemo, useState } from 'react';
import { MathTex } from './MathTex';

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

// Exact O(M log M) Euclidean projection onto unit simplex (Duchi et al., 2008)
function projectOntoSimplex(v: number[]): number[] {
  const u = [...v].sort((a, b) => b - a);
  let cssv = 0;
  let rho = 0;
  for (let j = 0; j < u.length; j++) {
    cssv += u[j];
    if (u[j] > (cssv - 1.0) / (j + 1)) rho = j;
  }
  let sumTop = 0;
  for (let j = 0; j <= rho; j++) sumTop += u[j];
  const tau = (sumTop - 1.0) / (rho + 1);
  return v.map((vi) => Math.max(0, vi - tau));
}

// FISTA with O'Donoghue & Candes (2015) adaptive gradient restart on the unit simplex
function solveSimplexFista(
  gram: number[][],
  b: number[],
  initWinner: number,
  tol = 1e-11,
  maxIter = 1500
): { weights: number[]; iters: number; restarts: number } {
  const m = b.length;
  let frobSq = 0;
  for (let j = 0; j < m; j++) {
    for (let k = 0; k < m; k++) frobSq += gram[j][k] * gram[j][k];
  }
  const step = 1.0 / Math.max(Math.sqrt(frobSq), 1e-12);
  let w = new Array(m).fill(0);
  w[initWinner] = 1.0;
  let yAcc = [...w];
  let tNest = 1.0;
  let restarts = 0;
  let iters = 0;

  for (let iter = 1; iter <= maxIter; iter++) {
    iters = iter;
    const cand = new Array(m).fill(0);
    for (let j = 0; j < m; j++) {
      let g = -b[j];
      for (let k = 0; k < m; k++) g += gram[j][k] * yAcc[k];
      cand[j] = yAcc[j] - step * g;
    }
    const wNext = projectOntoSimplex(cand);
    let restartDot = 0;
    let maxDiff = 0;
    for (let j = 0; j < m; j++) {
      const d = wNext[j] - w[j];
      maxDiff = Math.max(maxDiff, Math.abs(d));
      restartDot += (yAcc[j] - wNext[j]) * d;
    }
    if (maxDiff <= tol) {
      w = wNext;
      break;
    }
    if (restartDot > 0) {
      tNest = 1.0;
      yAcc = [...wNext];
      restarts++;
    } else {
      const tNext = 0.5 * (1 + Math.sqrt(1 + 4 * tNest * tNest));
      const beta = (tNest - 1) / tNext;
      yAcc = wNext.map((wn, j) => wn + beta * (wn - w[j]));
      tNest = tNext;
    }
    w = wNext;
  }
  return { weights: w, iters, restarts };
}

// Small linear solver (Gaussian elimination with partial pivoting) for Lawson-Hanson passive sets
function solveLinearSystem(aIn: number[][], bIn: number[]): number[] {
  const k = bIn.length;
  const a = aIn.map((row) => [...row]);
  const b = [...bIn];
  for (let col = 0; col < k; col++) {
    let piv = col;
    for (let r = col + 1; r < k; r++) {
      if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
    }
    [a[col], a[piv]] = [a[piv], a[col]];
    [b[col], b[piv]] = [b[piv], b[col]];
    const diag = Math.abs(a[col][col]) < 1e-14 ? 1e-14 : a[col][col];
    for (let r = col + 1; r < k; r++) {
      const f = a[r][col] / diag;
      for (let c = col; c < k; c++) a[r][c] -= f * a[col][c];
      b[r] -= f * b[col];
    }
  }
  const x = new Array(k).fill(0);
  for (let r = k - 1; r >= 0; r--) {
    let sum = b[r];
    for (let c = r + 1; c < k; c++) sum -= a[r][c] * x[c];
    x[r] = sum / (Math.abs(a[r][r]) < 1e-14 ? 1e-14 : a[r][r]);
  }
  return x;
}

// Lawson-Hanson (1974) active-set NNLS solver (w >= 0, unconstrained sum)
function solveLawsonHanson(gram: number[][], b: number[], tol = 1e-10): { weights: number[]; iters: number } {
  const m = b.length;
  let w = new Array(m).fill(0);
  const passive = new Array(m).fill(false);
  let iters = 0;

  for (let outer = 0; outer < 50; outer++) {
    iters++;
    let bestJ = -1;
    let maxDual = tol;
    for (let j = 0; j < m; j++) {
      if (passive[j]) continue;
      let gw = 0;
      for (let k = 0; k < m; k++) gw += gram[j][k] * w[k];
      const dual = b[j] - gw;
      if (dual > maxDual) {
        maxDual = dual;
        bestJ = j;
      }
    }
    if (bestJ === -1) break;
    passive[bestJ] = true;

    for (let inner = 0; inner < 50; inner++) {
      const pIdx = passive.map((p, idx) => (p ? idx : -1)).filter((idx) => idx >= 0);
      if (pIdx.length === 0) break;
      const gSub = pIdx.map((r) => pIdx.map((c) => gram[r][c]));
      const bSub = pIdx.map((r) => b[r]);
      const sSub = solveLinearSystem(gSub, bSub);
      const s = new Array(m).fill(0);
      let allPos = true;
      pIdx.forEach((orig, pos) => {
        s[orig] = sSub[pos];
        if (s[orig] <= tol) allPos = false;
      });
      if (allPos) {
        w = s;
        break;
      }
      let alpha = 1.0;
      for (const jr of pIdx) {
        if (s[jr] <= tol && w[jr] - s[jr] > 0) {
          alpha = Math.min(alpha, w[jr] / (w[jr] - s[jr]));
        }
      }
      for (let j = 0; j < m; j++) {
        w[j] += alpha * (s[j] - w[j]);
        if (passive[j] && w[j] <= tol) {
          w[j] = 0;
          passive[j] = false;
        }
      }
    }
  }
  return { weights: w, iters };
}

const CANDIDATES = [
  { name: 'ElasticNet (Lasso)', role: 'Captures sparse linear x₃' },
  { name: 'Quadratic Basis OLS', role: 'Captures nonlinear x₀² curvature' },
  { name: 'B-Spline Ridge', role: 'Smooth partial overlap' },
  { name: 'Misspecified Mean', role: 'Weak baseline (pruned to 0)' },
];

export function SuperLearnerLab() {
  const [nonlinearShare, setNonlinearShare] = useState<number>(0.45);
  const [convex, setConvex] = useState<boolean>(true);
  const [weightTol, setWeightTol] = useState<number>(1e-4);

  const sim = useMemo(() => {
    const n = 400;
    const rng = mulberry32(808);
    const zMat: number[][] = [];
    const y: number[] = [];

    const linW = 1 - nonlinearShare;
    const quadW = nonlinearShare;

    for (let i = 0; i < n; i++) {
      const x0 = -1.5 + 3.0 * rng();
      const x3 = -1.5 + 3.0 * rng();
      const trueG = 2.2 * linW * x3 + 2.2 * quadW * (x0 * x0 - 0.75);
      const yi = trueG + (-0.4 + 0.8 * rng());
      y.push(yi);

      // Out-of-fold predictions of 4 candidate learners
      const pLasso = 2.15 * linW * x3 + (-0.15 + 0.3 * rng());
      const pQuad = 2.18 * quadW * (x0 * x0 - 0.75) + (-0.15 + 0.3 * rng());
      const pSpline =
        0.55 * (2.2 * linW * x3) + 0.55 * (2.2 * quadW * (x0 * x0 - 0.75)) + (-0.35 + 0.7 * rng());
      const pWeak = 0.05 + (-0.5 + 1.0 * rng());

      zMat.push([pLasso, pQuad, pSpline, pWeak]);
    }

    const m = 4;
    const invN = 1 / n;
    const learnerMse = new Array(m).fill(0);
    let discreteWinner = 0;
    let bestMse = Infinity;
    for (let j = 0; j < m; j++) {
      let sse = 0;
      for (let i = 0; i < n; i++) sse += (y[i] - zMat[i][j]) ** 2;
      learnerMse[j] = sse * invN;
      if (learnerMse[j] < bestMse) {
        bestMse = learnerMse[j];
        discreteWinner = j;
      }
    }

    const gram = Array.from({ length: m }, () => new Array(m).fill(0));
    const b = new Array(m).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < m; j++) {
        b[j] += zMat[i][j] * y[i] * invN;
        for (let k = j; k < m; k++) {
          gram[j][k] += zMat[i][j] * zMat[i][k] * invN;
        }
      }
    }
    for (let j = 0; j < m; j++) {
      for (let k = j + 1; k < m; k++) gram[k][j] = gram[j][k];
      gram[j][j] += 1e-10;
    }

    const solved = convex
      ? solveSimplexFista(gram, b, discreteWinner)
      : { ...solveLawsonHanson(gram, b), restarts: 0 };

    let weights = solved.weights.map((w) => (w <= weightTol ? 0 : w));
    const sumW = weights.reduce((acc, v) => acc + v, 0);
    if (convex && sumW > 0) {
      weights = weights.map((w) => w / sumW);
    }

    let ensSse = 0;
    for (let i = 0; i < n; i++) {
      let pred = 0;
      for (let j = 0; j < m; j++) pred += zMat[i][j] * weights[j];
      ensSse += (y[i] - pred) ** 2;
    }
    const ensembleMse = ensSse * invN;
    const prunedCount = weights.filter((w) => w === 0).length;

    return {
      weights,
      sumWeights: weights.reduce((a, v) => a + v, 0),
      learnerMse,
      ensembleMse,
      discreteWinner,
      prunedCount,
      iters: solved.iters,
      restarts: solved.restarts,
      mseGainPct: ((learnerMse[discreteWinner] - ensembleMse) / learnerMse[discreteWinner]) * 100,
    };
  }, [nonlinearShare, convex, weightTol]);

  return (
    <div className="border border-rule rounded-lg bg-surface p-6 md:p-8 space-y-6">
      <div className="pb-5 border-b border-rule">
        <div className="text-xs font-mono text-accent font-medium mb-1">
          Composable Stacking · crates/paneldml-core/src/learners/super_learner.rs
        </div>
        <h3 className="text-lg font-bold text-ink">
          SuperLearner: Simplex-Constrained FISTA &amp; Lawson–Hanson NNLS Lab
        </h3>
        <p className="text-xs text-ink-secondary mt-1 max-w-2xl leading-relaxed">
          Solves optimal out-of-fold meta-learner weights on a mixed sparse-linear + nonlinear panel
          nuisance surface (<MathTex tex="g(X) = c_1 x_3 + c_2 x_0^2" />), demonstrating adaptive
          weight allocation and zero-weight refit pruning.
        </p>
      </div>

      {/* Equation Banner */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center bg-surface-subtle border border-rule rounded-md px-5 py-3.5">
        <div className="lg:col-span-7 overflow-x-auto text-xs text-ink">
          <MathTex
            tex="\min_{w \in \mathbb{R}^M} \frac{1}{2n}\lVert y_{\text{tr}} - Z w \rVert_2^2 + \frac{\gamma}{2}\lVert w \rVert_2^2 \quad \text{s.t. } w_m \ge 0,\; \bigl(\mathbf{1}^\top w = 1 \text{ if convex}\bigr)"
            display
          />
        </div>
        <div className="lg:col-span-5 text-xs text-ink-secondary leading-relaxed lg:border-l lg:border-rule lg:pl-5">
          Flattens <MathTex tex="V \times M" /> inner tasks into a single Rayon pool · Dual{' '}
          <span className="font-mono">SuperLearner</span> (<span className="font-mono">Sync</span>)
          and <span className="font-mono">SequentialSuperLearner</span> (Python GIL / R mlr3).
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Controls (4 cols) */}
        <div className="lg:col-span-4 border border-rule rounded-md p-5 bg-surface-subtle space-y-5 text-xs">
          <div>
            <div className="font-medium text-ink-strong mb-1.5">Meta-Learner Solver</div>
            <div className="grid grid-cols-2 gap-1 p-1 bg-surface-muted rounded-md">
              <button
                type="button"
                onClick={() => setConvex(true)}
                className={`py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                  convex ? 'bg-surface text-ink shadow-2xs' : 'text-ink-secondary hover:text-ink'
                }`}
              >
                Simplex FISTA
              </button>
              <button
                type="button"
                onClick={() => setConvex(false)}
                className={`py-1.5 text-xs font-medium rounded transition-colors cursor-pointer ${
                  !convex ? 'bg-surface text-ink shadow-2xs' : 'text-ink-secondary hover:text-ink'
                }`}
              >
                Lawson–Hanson
              </button>
            </div>
          </div>

          <div>
            <div className="flex justify-between mb-1">
              <label htmlFor="sl-nl" className="font-medium text-ink-strong">
                Nonlinear <MathTex tex="x_0^2" /> Share
              </label>
              <span className="font-mono font-semibold text-ink tabular-nums">
                {Math.round(nonlinearShare * 100)}% nonlinear / {Math.round((1 - nonlinearShare) * 100)}% linear
              </span>
            </div>
            <input
              id="sl-nl"
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={nonlinearShare}
              onChange={(e) => setNonlinearShare(Number(e.target.value))}
              className="w-full accent-accent cursor-pointer"
            />
          </div>

          <div>
            <div className="flex justify-between mb-1">
              <label htmlFor="sl-tol" className="font-medium text-ink-strong">
                Zero-Weight Refit Prune Threshold
              </label>
              <span className="font-mono font-semibold text-ink tabular-nums">
                {weightTol.toExponential(0)}
              </span>
            </div>
            <select
              id="sl-tol"
              value={weightTol}
              onChange={(e) => setWeightTol(Number(e.target.value))}
              className="w-full px-3 py-2 text-xs font-mono bg-surface border border-rule-strong rounded-md text-ink"
            >
              <option value={1e-8}>1e-8 (default exact)</option>
              <option value={1e-4}>1e-4 (standard prune)</option>
              <option value={5e-2}>5e-2 (aggressive sparse)</option>
            </select>
          </div>

          <div className="pt-3 border-t border-rule space-y-2 font-mono tabular-nums">
            <div className="flex justify-between">
              <span className="font-sans text-ink-secondary">Weight Sum Σw</span>
              <span className="text-ink font-semibold">{sim.sumWeights.toFixed(6)}</span>
            </div>
            <div className="flex justify-between">
              <span className="font-sans text-ink-secondary">Pruned From Refit</span>
              <span className="text-accent font-semibold">
                {sim.prunedCount} / {CANDIDATES.length} models
              </span>
            </div>
            <div className="flex justify-between">
              <span className="font-sans text-ink-secondary">Optimizer Steps</span>
              <span className="text-ink">
                {sim.iters} iters {convex ? `(${sim.restarts} restarts)` : '(active-set)'}
              </span>
            </div>
          </div>
        </div>

        {/* Right Weights & MSE Breakdown (8 cols) */}
        <div className="lg:col-span-8 space-y-5">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
            <div className="border border-rule rounded-md p-4 bg-surface">
              <div className="text-ink-muted">Discrete Winner CV MSE</div>
              <div className="text-xl font-mono font-bold text-ink tabular-nums mt-0.5">
                {sim.learnerMse[sim.discreteWinner].toFixed(4)}
              </div>
              <div className="text-[11px] text-ink-muted mt-0.5 truncate">
                {CANDIDATES[sim.discreteWinner].name}
              </div>
            </div>
            <div className="border border-rule rounded-md p-4 bg-surface">
              <div className="text-ink-muted">Stacked Ensemble CV MSE</div>
              <div className="text-xl font-mono font-bold text-accent tabular-nums mt-0.5">
                {sim.ensembleMse.toFixed(4)}
              </div>
              <div className="text-[11px] text-positive font-medium mt-0.5 tabular-nums">
                {sim.mseGainPct >= 0
                  ? `−${sim.mseGainPct.toFixed(1)}% vs best single model`
                  : `+${Math.abs(sim.mseGainPct).toFixed(1)}%`}
              </div>
            </div>
            <div className="border border-rule rounded-md p-4 bg-surface">
              <div className="text-ink-muted">Mode &amp; Constraint</div>
              <div className="text-sm font-mono font-bold text-ink mt-1">
                {convex ? 'w ≥ 0, Σw = 1' : 'w ≥ 0 (NNLS)'}
              </div>
              <div className="text-[11px] text-ink-muted mt-1">
                {convex ? 'Duchi Simplex Projection' : 'Lawson–Hanson Pivoting'}
              </div>
            </div>
          </div>

          <div className="border border-rule rounded-md p-5 bg-surface space-y-4">
            <div className="text-xs font-semibold text-ink">
              Candidate Ensemble Weights &amp; Out-of-Fold MSE
            </div>
            <div className="space-y-3.5">
              {CANDIDATES.map((cand, idx) => {
                const w = sim.weights[idx];
                const isPruned = w === 0;
                const barPct = Math.min(100, Math.max(0, w * 100));
                return (
                  <div key={cand.name} className="grid grid-cols-12 gap-3 items-center text-xs">
                    <div className="col-span-4">
                      <div className="font-semibold text-ink">{cand.name}</div>
                      <div className="text-[11px] text-ink-muted">{cand.role}</div>
                    </div>
                    <div className="col-span-5">
                      <div className="h-3.5 bg-surface-muted rounded-xs overflow-hidden">
                        <div
                          className={`h-full transition-all duration-200 ${
                            isPruned ? 'bg-rule-strong' : 'bg-accent'
                          }`}
                          style={{ width: `${barPct}%` }}
                        />
                      </div>
                    </div>
                    <div className="col-span-3 text-right font-mono tabular-nums">
                      <div className={`font-semibold ${isPruned ? 'text-ink-muted' : 'text-ink'}`}>
                        w = {w.toFixed(3)} {isPruned ? '(Pruned)' : ''}
                      </div>
                      <div className="text-[11px] text-ink-muted">
                        MSE {sim.learnerMse[idx].toFixed(3)}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

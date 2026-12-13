import { Camera, Check, Copy, GitCompareArrows } from 'lucide-react';
import { useMemo, useState } from 'react';
import { ApiConfigState } from '../data/specData';

interface ReproducibilityDiffLabProps {
  activeConfig: ApiConfigState;
}

interface SpecSnapshot {
  label: string;
  estimator: ApiConfigState['estimator'];
  feStrategy: ApiConfigState['feStrategy'];
  resampling: ApiConfigState['resampling'];
  vce: ApiConfigState['vce'];
  folds: number;
  splits: number;
  embargo: number;
}

interface EvaluatedSnapshot {
  theta: number;
  se: number;
  ciLo: number;
  ciHi: number;
  rvAlpha: number;
  pesaranCdP: number;
  leakageRisk: 'Low' | 'Moderate' | 'High';
}

function evaluateSpec(s: SpecSnapshot): EvaluatedSnapshot {
  // Deterministic econometric simulation anchored to realistic panel DGP shifts
  const baseTheta =
    s.estimator === 'PLPIV'
      ? 0.442
      : s.estimator === 'IRM_Panel'
      ? 0.418
      : s.estimator === 'LPDML'
      ? 0.395
      : 0.426;

  const feBias =
    s.feStrategy === 'ife'
      ? -0.012
      : s.feStrategy === 'within'
      ? 0.0
      : s.feStrategy === 'cre'
      ? 0.008
      : -0.005;

  const splitDrift =
    s.resampling === 'two_way_kfold'
      ? 0.0
      : s.resampling === 'block_time_kfold'
      ? 0.004
      : 0.019;

  const theta = baseTheta + feBias + splitDrift;

  const baseSe = 0.048;
  const vceMult =
    s.vce === 'scc'
      ? 1.54
      : s.vce === 'cluster'
      ? 1.42
      : s.vce === 'hac'
      ? 1.36
      : 1.48;
  const splitMult = Math.sqrt(5 / Math.max(1, s.splits)) * 0.12 + 0.88;
  const se = baseSe * vceMult * splitMult;

  const ciLo = theta - 1.96 * se;
  const ciHi = theta + 1.96 * se;
  const tStat = Math.abs(theta / se);
  const rvAlpha = Math.max(0, Math.min(0.45, (tStat - 1.96) * 0.042));
  const pesaranCdP = s.feStrategy === 'ife' ? 0.412 : s.feStrategy === 'within' ? 0.018 : 0.004;

  const leakageRisk: EvaluatedSnapshot['leakageRisk'] =
    s.resampling === 'two_way_kfold' || (s.resampling === 'block_time_kfold' && s.embargo >= 2)
      ? 'Low'
      : s.resampling === 'unit_kfold'
      ? 'Moderate'
      : 'High';

  return { theta, se, ciLo, ciHi, rvAlpha, pesaranCdP, leakageRisk };
}

export function ReproducibilityDiffLab({ activeConfig }: ReproducibilityDiffLabProps) {
  const [snapA, setSnapA] = useState<SpecSnapshot>({
    label: 'Baseline Spec (TWFE + Unit K-Fold)',
    estimator: 'PLPR',
    feStrategy: 'within',
    resampling: 'unit_kfold',
    vce: 'cluster',
    folds: 5,
    splits: 1,
    embargo: 0,
  });

  const [snapB, setSnapB] = useState<SpecSnapshot>({
    label: 'Robustness Spec (Bai IFE + 2-Way + SCC)',
    estimator: 'PLPR',
    feStrategy: 'ife',
    resampling: 'two_way_kfold',
    vce: 'scc',
    folds: 5,
    splits: 5,
    embargo: 2,
  });

  const [copiedLatex, setCopiedLatex] = useState(false);

  const evalA = useMemo(() => evaluateSpec(snapA), [snapA]);
  const evalB = useMemo(() => evaluateSpec(snapB), [snapB]);

  const deltaTheta = evalB.theta - evalA.theta;
  const seRatio = evalB.se / Math.max(1e-6, evalA.se);
  const rvDelta = (evalB.rvAlpha - evalA.rvAlpha) * 100;
  const ciOverlap = Math.min(evalA.ciHi, evalB.ciHi) >= Math.max(evalA.ciLo, evalB.ciLo);

  const captureActiveInto = (slot: 'A' | 'B') => {
    const next: SpecSnapshot = {
      label: `API Studio Snapshot (${activeConfig.estimator} · ${activeConfig.feStrategy})`,
      estimator: activeConfig.estimator,
      feStrategy: activeConfig.feStrategy,
      resampling: activeConfig.resampling,
      vce: activeConfig.vce,
      folds: activeConfig.nFolds,
      splits: activeConfig.nReps,
      embargo: activeConfig.estimator === 'LPDML' ? Math.max(2, activeConfig.horizon + 1) : activeConfig.resampling === 'block_time_kfold' ? 2 : 0,
    };
    if (slot === 'A') setSnapA(next);
    else setSnapB(next);
  };

  const handleCopyLatexDiff = () => {
    const tex = `\\begin{table}[htbp]
\\centering
\\caption{Specification Robustness Diff: Baseline vs. Panel-Hardened Spec (\\pkg{paneldml})}
\\begin{tabular}{lcc}
\\toprule
Metric & (1) ${snapA.label} & (2) ${snapB.label} \\\\
\\midrule
Point Estimate $\\hat{\\theta}$ & ${evalA.theta.toFixed(4)} & ${evalB.theta.toFixed(4)} \\\\
Standard Error & (${evalA.se.toFixed(4)}) & (${evalB.se.toFixed(4)}) \\\\
95\\% Confidence Interval & [${evalA.ciLo.toFixed(3)}, ${evalA.ciHi.toFixed(3)}] & [${evalB.ciLo.toFixed(3)}, ${evalB.ciHi.toFixed(3)}] \\\\
OVB Robustness Value $RV_\\alpha$ & ${(evalA.rvAlpha * 100).toFixed(1)}\\% & ${(evalB.rvAlpha * 100).toFixed(1)}\\% \\\\
FE Strategy / Resampling / VCE & \\code{${snapA.feStrategy}} / \\code{${snapA.resampling}} / \\code{${snapA.vce}} & \\code{${snapB.feStrategy}} / \\code{${snapB.resampling}} / \\code{${snapB.vce}} \\\\
\\bottomrule
\\end{tabular}
\\end{table}`;
    navigator.clipboard?.writeText(tex);
    setCopiedLatex(true);
    window.setTimeout(() => setCopiedLatex(false), 1800);
  };

  return (
    <div className="pt-10 border-t border-rule space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-mono text-accent font-semibold mb-1">
            Pre-Registration &amp; Robustness Audit
          </p>
          <h3 className="text-lg font-bold text-ink flex items-center gap-2">
            <GitCompareArrows className="w-4 h-4 text-accent" aria-hidden="true" />
            <span>Reproducibility Specification Diff Mode (Baseline vs. Robustness)</span>
          </h3>
          <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
            Compare any two panel DML specifications side-by-side—capture your active API Studio
            settings into Snapshot A or B to inspect <span className="font-mono">Δθ̂</span>, SE
            inflation, OVB <span className="font-mono">RV_α</span> shifts, and export a Booktabs
            robustness table.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => captureActiveInto('A')}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Camera className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Capture Active → A</span>
          </button>
          <button
            type="button"
            onClick={() => captureActiveInto('B')}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Camera className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Capture Active → B</span>
          </button>
          <button
            type="button"
            onClick={handleCopyLatexDiff}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md whitespace-nowrap shrink-0 cursor-pointer"
          >
            {copiedLatex ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{copiedLatex ? 'LaTeX Copied' : 'Copy Robustness LaTeX'}</span>
          </button>
        </div>
      </div>

      {/* Delta Summary Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
          <div className="text-[11px] text-ink-muted">Coefficient Shift (Δθ̂ = B − A)</div>
          <div className="text-lg font-bold font-mono text-ink tabular-nums mt-0.5">
            {deltaTheta >= 0 ? '+' : ''}
            {deltaTheta.toFixed(4)}
          </div>
          <div className="text-[11px] font-mono text-ink-muted">
            {ciOverlap ? '95% CIs overlap (Stable)' : 'Disjoint 95% CIs (Check bias)'}
          </div>
        </div>
        <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
          <div className="text-[11px] text-ink-muted">SE Inflation Ratio (SE_B / SE_A)</div>
          <div className="text-lg font-bold font-mono text-accent tabular-nums mt-0.5">
            {seRatio.toFixed(2)}×
          </div>
          <div className="text-[11px] font-mono text-ink-muted">
            Reflects cluster &amp; split variance
          </div>
        </div>
        <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
          <div className="text-[11px] text-ink-muted">OVB Robustness Shift (ΔRV_α)</div>
          <div className="text-lg font-bold font-mono text-ink tabular-nums mt-0.5">
            {rvDelta >= 0 ? '+' : ''}
            {rvDelta.toFixed(1)} pp
          </div>
          <div className="text-[11px] font-mono text-ink-muted">
            Chernozhukov et al. (2022)
          </div>
        </div>
        <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
          <div className="text-[11px] text-ink-muted">Cross-Sectional CD p-value</div>
          <div className="text-lg font-bold font-mono text-positive tabular-nums mt-0.5">
            {evalA.pesaranCdP.toFixed(3)} → {evalB.pesaranCdP.toFixed(3)}
          </div>
          <div className="text-[11px] font-mono text-ink-muted">
            {evalB.pesaranCdP > 0.1 ? 'Common shocks absorbed' : 'Residual CD remains'}
          </div>
        </div>
      </div>

      {/* Side-by-Side Comparison Table */}
      <div className="border border-rule rounded-lg overflow-x-auto bg-surface">
        <table className="w-full text-left border-collapse text-xs">
          <thead>
            <tr className="bg-surface-subtle border-b border-rule text-ink-secondary font-semibold">
              <th className="py-3 px-4 w-1/4">Dimension</th>
              <th className="py-3 px-4 w-3/8">Snapshot A · {snapA.label}</th>
              <th className="py-3 px-4 w-3/8 bg-accent-soft text-ink">
                Snapshot B · {snapB.label}
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule font-mono">
            <tr>
              <td className="py-3 px-4 font-sans font-semibold text-ink">Estimator &amp; FE</td>
              <td className="py-3 px-4 text-ink-strong">
                {snapA.estimator} · fe={snapA.feStrategy}
              </td>
              <td className="py-3 px-4 text-ink bg-accent-soft font-semibold">
                {snapB.estimator} · fe={snapB.feStrategy}
              </td>
            </tr>
            <tr>
              <td className="py-3 px-4 font-sans font-semibold text-ink">Resampling &amp; VCE</td>
              <td className="py-3 px-4 text-ink-strong">
                {snapA.resampling} (K={snapA.folds}, R={snapA.splits}, e={snapA.embargo}) · {snapA.vce}
              </td>
              <td className="py-3 px-4 text-ink bg-accent-soft font-semibold">
                {snapB.resampling} (K={snapB.folds}, R={snapB.splits}, e={snapB.embargo}) · {snapB.vce}
              </td>
            </tr>
            <tr>
              <td className="py-3 px-4 font-sans font-semibold text-ink">Estimate θ̂ (SE)</td>
              <td className="py-3 px-4 text-ink tabular-nums">
                {evalA.theta.toFixed(4)} ({evalA.se.toFixed(4)})
              </td>
              <td className="py-3 px-4 text-ink bg-accent-soft font-bold tabular-nums">
                {evalB.theta.toFixed(4)} ({evalB.se.toFixed(4)})
              </td>
            </tr>
            <tr>
              <td className="py-3 px-4 font-sans font-semibold text-ink">95% Confidence Interval</td>
              <td className="py-3 px-4 text-ink-strong tabular-nums">
                [{evalA.ciLo.toFixed(3)}, {evalA.ciHi.toFixed(3)}]
              </td>
              <td className="py-3 px-4 text-ink bg-accent-soft tabular-nums">
                [{evalB.ciLo.toFixed(3)}, {evalB.ciHi.toFixed(3)}]
              </td>
            </tr>
            <tr>
              <td className="py-3 px-4 font-sans font-semibold text-ink">OVB RV_α &amp; Leakage Risk</td>
              <td className="py-3 px-4 text-ink-strong tabular-nums">
                RV_α = {(evalA.rvAlpha * 100).toFixed(1)}% · Leakage: {evalA.leakageRisk}
              </td>
              <td className="py-3 px-4 text-positive bg-accent-soft font-semibold tabular-nums">
                RV_α = {(evalB.rvAlpha * 100).toFixed(1)}% · Leakage: {evalB.leakageRisk}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}

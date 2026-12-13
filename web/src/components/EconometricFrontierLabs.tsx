import { Check, Copy, Compass, GitBranch, Layers, ShieldCheck } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  EDITORIAL_COLORS,
  EDITORIAL_FONTS,
  EditorialSvgFrame,
} from '../utils/editorialFigureTheme';
import {
  computeConleyDyadicVce,
  runDynamicNickellSim,
  runHalfPanelJackknifeIfeSim,
  runStaggeredDidSim,
} from '../utils/panelEngine';
import { MathTex } from './MathTex';

type FrontierTab = 'ab_dml' | 'hpj_ife' | 'staggered' | 'conley';

export function EconometricFrontierLabs() {
  const [tab, setTab] = useState<FrontierTab>('ab_dml');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Tab 1: AB_DML (Dynamic Nickell Bias)
  const [dynT, setDynT] = useState(6);
  const [dynRho, setDynRho] = useState(0.75);

  // Tab 2: Half-Panel Jackknife IFE
  const [hpjT, setHpjT] = useState(8);

  // Tab 3: Staggered DiD Forbidden Comparisons
  const [rampSlope, setRampSlope] = useState(0.8);

  // Tab 4: Conley Spatial & Dyadic VCE
  const [cutoffKm, setCutoffKm] = useState(200);
  const [spatialRho, setSpatialRho] = useState(0.65);

  const dynRes = useMemo(() => runDynamicNickellSim(dynT, dynRho), [dynT, dynRho]);
  const hpjRes = useMemo(() => runHalfPanelJackknifeIfeSim(hpjT), [hpjT]);
  const didRes = useMemo(() => runStaggeredDidSim(rampSlope), [rampSlope]);
  const conleyRes = useMemo(
    () => computeConleyDyadicVce(cutoffKm, spatialRho),
    [cutoffKm, spatialRho]
  );

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1800);
  };

  return (
    <div className="mt-14 pt-12 border-t border-rule space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-mono text-accent font-semibold mb-1">
            Methodological Frontier · Referee-Grade Identification &amp; Spatial Inference
          </p>
          <h3 className="text-lg md:text-xl font-bold text-ink tracking-tight">
            Dynamic <span className="font-mono">AB_DML</span>, Half-Panel Jackknife IFE, Staggered
            DiD Clean Controls &amp; Conley/Dyadic VCE
          </h3>
          <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
            Interactive finite-sample verification labs addressing the four toughest macro, corporate
            finance, labor, and trade referee objections in panel causal ML.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
          {(
            [
              ['ab_dml', 'Dynamic AB_DML', Layers],
              ['hpj_ife', 'HPJ Bai IFE', ShieldCheck],
              ['staggered', 'Staggered DiD', GitBranch],
              ['conley', 'Conley & Dyadic VCE', Compass],
            ] as [FrontierTab, string, typeof Layers][]
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                tab === id
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              <Icon className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
              <span>{label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* TAB 1: Dynamic AB_DML (Forward Orthogonal Deviations / Sequential Exogeneity) */}
      {tab === 'ab_dml' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 border border-rule rounded-lg bg-surface overflow-hidden divide-y lg:divide-y-0 lg:divide-x divide-rule">
          <div className="lg:col-span-4 p-6 bg-surface-subtle space-y-5">
            <div className="space-y-1.5">
              <div className="text-xs font-mono text-accent font-semibold">
                Sequential Exogeneity · Arellano–Bover (1995) Helmert FOD
              </div>
              <h4 className="text-sm font-bold text-ink">
                Eliminating $O(1/T)$ Nickell Bias in Dynamic Panels
              </h4>
              <p className="text-xs text-ink-secondary leading-relaxed">
                When lagged outcomes feed back into treatment (<MathTex tex="Y_{i,t-1} \to D_{it}" />
                ), within-demeaning correlates transformed errors with future realizations.{' '}
                <span className="font-mono text-ink">AB_DML</span> applies fold-isolated Forward
                Orthogonal Deviations (<MathTex tex="x^*_{it}" />) instrumented by predetermined lags.
              </p>
            </div>

            <div className="bg-surface border border-rule rounded-md p-3 text-xs overflow-x-auto">
              <MathTex
                tex="x^*_{it} = \sqrt{\frac{T-t}{T-t+1}}\Bigl(x_{it} - \frac{1}{T-t}\sum_{s=t+1}^T x_{is}\Bigr)"
                display
              />
            </div>

            <div className="space-y-4 text-xs">
              <div>
                <div className="flex justify-between mb-1">
                  <label htmlFor="dyn-t" className="text-ink-secondary">
                    Panel Horizon (<span className="font-mono">T</span>)
                  </label>
                  <span className="font-mono font-semibold tabular-nums">T = {dynT}</span>
                </div>
                <input
                  id="dyn-t"
                  type="range"
                  min={4}
                  max={24}
                  step={2}
                  value={dynT}
                  onChange={(e) => setDynT(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between mb-1">
                  <label htmlFor="dyn-rho" className="text-ink-secondary">
                    Outcome Persistence (<MathTex tex="\rho" />)
                  </label>
                  <span className="font-mono font-semibold tabular-nums">{dynRho.toFixed(2)}</span>
                </div>
                <input
                  id="dyn-rho"
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={dynRho}
                  onChange={(e) => setDynRho(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="bg-surface border border-rule rounded-md p-3">
                <div className="text-ink-muted">Within-FE Bias</div>
                <div className="text-base font-mono font-bold text-accent tabular-nums mt-0.5">
                  {dynRes.withinBias >= 0 ? '+' : ''}
                  {dynRes.withinBias.toFixed(3)}
                </div>
                <div className="text-[11px] font-mono text-ink-muted">
                  θ̂ = {dynRes.withinTheta.toFixed(3)} (true 1.00)
                </div>
              </div>
              <div className="bg-surface border border-positive-border rounded-md p-3">
                <div className="text-ink-muted">AB_DML (FOD) Bias</div>
                <div className="text-base font-mono font-bold text-positive tabular-nums mt-0.5">
                  {dynRes.fodBias >= 0 ? '+' : ''}
                  {dynRes.fodBias.toFixed(3)}
                </div>
                <div className="text-[11px] font-mono text-ink-muted">
                  θ̂ = {dynRes.fodTheta.toFixed(3)} (true 1.00)
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={() =>
                handleCopy(
                  'ab_dml',
                  `from paneldml import AB_DML\nfit = AB_DML(df, y="log_emp", d="log_wage", x=["log_cap", "log_out"], unit="firm_id", time="year", transform="fod", lag_instruments=(2, 4), resampling="unit_kfold", vce="cluster_2way").fit()`
                )
              }
              className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded-md cursor-pointer"
            >
              {copiedId === 'ab_dml' ? (
                <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
              ) : (
                <Copy className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <span>{copiedId === 'ab_dml' ? 'AB_DML Snippet Copied' : 'Copy AB_DML Python Spec'}</span>
            </button>
          </div>

          <div className="lg:col-span-8 p-6 space-y-4">
            <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
              {(() => {
                const W = 680;
                const H = 310;
                const pL = 62;
                const pR = 28;
                const pT = 92;
                const pB = 54;
                const plotW = W - pL - pR;
                const plotH = H - pT - pB;
                const maxAbs = Math.max(
                  0.35,
                  ...dynRes.horizonCurve.map((pt) => Math.max(Math.abs(pt.withinBias), Math.abs(pt.fodBias)))
                );
                const xScale = (t: number) => pL + ((t - 4) / 20) * plotW;
                const yScale = (b: number) => pT + ((maxAbs - b) / (2 * maxAbs)) * plotH;
                const withinPath = dynRes.horizonCurve
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xScale(pt.t).toFixed(1)} ${yScale(pt.withinBias).toFixed(1)}`)
                  .join(' ');
                const fodPath = dynRes.horizonCurve
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xScale(pt.t).toFixed(1)} ${yScale(pt.fodBias).toFixed(1)}`)
                  .join(' ');

                return (
                  <EditorialSvgFrame
                    width={W}
                    height={H}
                    kicker="PANELDML  ·  DYNAMIC SEQUENTIAL EXOGENEITY"
                    title="Nickell Bias Collapse vs. Forward Orthogonal Deviations (AB_DML)"
                    subtitle={`Dynamic feedback Y_{i,t-1} → D_{it} with ρ = ${dynRho.toFixed(2)}, N = 220 · Zero-bias line = 0.00`}
                    sourceLeft="Source: paneldml in-browser dynamic panel verification kernel"
                    methodRight="Helmert FOD + Predetermined Lags"
                    ariaLabel="Comparison of Within-FE Nickell bias vs AB_DML Forward Orthogonal Deviations across panel length T"
                    legendItems={[
                      { label: 'Naive Within-FE DML', color: EDITORIAL_COLORS.imperialClaret, kind: 'line' },
                      { label: 'AB_DML (Helmert FOD)', color: EDITORIAL_COLORS.prussianBlue, kind: 'line' },
                    ]}
                  >
                    <line x1={pL} y1={yScale(0)} x2={W - pR} y2={yScale(0)} stroke={EDITORIAL_COLORS.emeraldTeal} strokeDasharray="5 3" strokeWidth={1.2} />
                    <line x1={pL} y1={pT} x2={pL} y2={pT + plotH} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
                    <line x1={pL} y1={pT + plotH} x2={W - pR} y2={pT + plotH} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

                    {[-maxAbs, 0, maxAbs].map((v, i) => (
                      <text key={i} x={pL - 8} y={yScale(v) + 3} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="8.8" fill={EDITORIAL_COLORS.footerSlate}>
                        {v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}
                      </text>
                    ))}
                    {dynRes.horizonCurve.map((pt) => (
                      <g key={pt.t}>
                        <text x={xScale(pt.t)} y={pT + plotH + 15} textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="8.8" fill={EDITORIAL_COLORS.footerSlate}>
                          T={pt.t}
                        </text>
                        <circle cx={xScale(pt.t)} cy={yScale(pt.withinBias)} r={3.5} fill={EDITORIAL_COLORS.imperialClaret} />
                        <circle cx={xScale(pt.t)} cy={yScale(pt.fodBias)} r={3.5} fill={EDITORIAL_COLORS.prussianBlue} />
                      </g>
                    ))}
                    <path d={withinPath} fill="none" stroke={EDITORIAL_COLORS.imperialClaret} strokeWidth={2.1} />
                    <path d={fodPath} fill="none" stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth={2.2} />
                    <line x1={xScale(dynT)} y1={pT} x2={xScale(dynT)} y2={pT + plotH} stroke={EDITORIAL_COLORS.burnishedGold} strokeDasharray="3 3" strokeWidth={1.2} />
                  </EditorialSvgFrame>
                );
              })()}
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Half-Panel Jackknife Bai IFE (Dhaene & Jochmans 2015) */}
      {tab === 'hpj_ife' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 border border-rule rounded-lg bg-surface overflow-hidden divide-y lg:divide-y-0 lg:divide-x divide-rule">
          <div className="lg:col-span-4 p-6 bg-surface-subtle space-y-5">
            <div className="space-y-1.5">
              <div className="text-xs font-mono text-accent font-semibold">
                Dhaene &amp; Jochmans (2015) · Split-Panel Debiasing
              </div>
              <h4 className="text-sm font-bold text-ink">
                Half-Panel Jackknife Bai IFE for Short-<MathTex tex="T" /> Panels
              </h4>
              <p className="text-xs text-ink-secondary leading-relaxed">
                Under serially correlated errors and short <MathTex tex="T" />, Bai (2009) IFE
                incurs <MathTex tex="O(1/T)" /> incidental-parameter bias. Splitting the panel
                chronologically into two halves eliminates the leading bias term automatically:
              </p>
            </div>

            <div className="bg-surface border border-rule rounded-md p-3 text-xs overflow-x-auto">
              <MathTex
                tex="\hat{\theta}_{\mathrm{HPJ}} = 2\,\hat{\theta}_{1:T} - \tfrac{1}{2}\bigl(\hat{\theta}_{1:\lfloor T/2 \rfloor} + \hat{\theta}_{\lfloor T/2 \rfloor+1:T}\bigr)"
                display
              />
            </div>

            <div className="text-xs">
              <div className="flex justify-between mb-1">
                <label htmlFor="hpj-t" className="text-ink-secondary">
                  Periods (<span className="font-mono">T</span>)
                </label>
                <span className="font-mono font-semibold tabular-nums">T = {hpjT}</span>
              </div>
              <input
                id="hpj-t"
                type="range"
                min={6}
                max={20}
                step={2}
                value={hpjT}
                onChange={(e) => setHpjT(Number(e.target.value))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="bg-surface border border-rule rounded-md p-3">
                <div className="text-ink-muted">Raw Bai IFE Bias</div>
                <div className="text-base font-mono font-bold text-accent tabular-nums mt-0.5">
                  {hpjRes.rawIfeBias >= 0 ? '+' : ''}
                  {hpjRes.rawIfeBias.toFixed(3)}
                </div>
                <div className="text-[11px] font-mono text-ink-muted">
                  θ̂ = {hpjRes.rawIfeTheta.toFixed(3)}
                </div>
              </div>
              <div className="bg-surface border border-positive-border rounded-md p-3">
                <div className="text-ink-muted">HPJ Debiased Bias</div>
                <div className="text-base font-mono font-bold text-positive tabular-nums mt-0.5">
                  {hpjRes.jackknifeBias >= 0 ? '+' : ''}
                  {hpjRes.jackknifeBias.toFixed(3)}
                </div>
                <div className="text-[11px] font-mono text-ink-muted">
                  θ̂ = {hpjRes.jackknifeTheta.toFixed(3)}
                </div>
              </div>
            </div>

            <div className="text-[11px] font-mono text-ink-muted">
              Half-splits: θ̂₁ = {hpjRes.firstHalfTheta.toFixed(3)} · θ̂₂ ={' '}
              {hpjRes.secondHalfTheta.toFixed(3)} (true θ₀ = {hpjRes.thetaTrue.toFixed(2)})
            </div>
          </div>

          <div className="lg:col-span-8 p-6">
            <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
              {(() => {
                const W = 680;
                const H = 310;
                const pL = 62;
                const pR = 28;
                const pT = 92;
                const pB = 54;
                const plotW = W - pL - pR;
                const plotH = H - pT - pB;
                const maxAbs = Math.max(
                  0.25,
                  ...hpjRes.tProfile.map((pt) => Math.max(Math.abs(pt.rawBias), Math.abs(pt.hpjBias)))
                );
                const xScale = (t: number) => pL + ((t - 6) / 14) * plotW;
                const yScale = (b: number) => pT + ((maxAbs - b) / (2 * maxAbs)) * plotH;
                const rawPath = hpjRes.tProfile
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xScale(pt.t).toFixed(1)} ${yScale(pt.rawBias).toFixed(1)}`)
                  .join(' ');
                const hpjPath = hpjRes.tProfile
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xScale(pt.t).toFixed(1)} ${yScale(pt.hpjBias).toFixed(1)}`)
                  .join(' ');

                return (
                  <EditorialSvgFrame
                    width={W}
                    height={H}
                    kicker="PANELDML  ·  INTERACTIVE FIXED EFFECTS DEBIASING"
                    title="Short-T Bai (2009) IFE Bias vs. Half-Panel Jackknife (Dhaene–Jochmans 2015)"
                    subtitle="Rank-1 interactive factor model with AR(1) errors (N = 90, θ₀ = 1.50) · Enable via ife_bias_correction='jackknife'"
                    sourceLeft="Source: paneldml in-browser alternating SVD + split-panel jackknife verifier"
                    methodRight="O(1/T) Bias Cancellation"
                    ariaLabel="Short-T bias comparison between Raw Bai IFE and Half-Panel Jackknife IFE"
                    legendItems={[
                      { label: 'Raw Bai IFE (EM-SVD)', color: EDITORIAL_COLORS.imperialClaret, kind: 'line' },
                      { label: 'Half-Panel Jackknife IFE', color: EDITORIAL_COLORS.emeraldTeal, kind: 'line' },
                    ]}
                  >
                    <line x1={pL} y1={yScale(0)} x2={W - pR} y2={yScale(0)} stroke={EDITORIAL_COLORS.spineSlate} strokeDasharray="5 3" strokeWidth={1} />
                    <line x1={pL} y1={pT} x2={pL} y2={pT + plotH} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
                    <line x1={pL} y1={pT + plotH} x2={W - pR} y2={pT + plotH} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

                    {[-maxAbs, 0, maxAbs].map((v, i) => (
                      <text key={i} x={pL - 8} y={yScale(v) + 3} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="8.8" fill={EDITORIAL_COLORS.footerSlate}>
                        {v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2)}
                      </text>
                    ))}
                    {hpjRes.tProfile.map((pt) => (
                      <g key={pt.t}>
                        <text x={xScale(pt.t)} y={pT + plotH + 15} textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="8.8" fill={EDITORIAL_COLORS.footerSlate}>
                          T={pt.t}
                        </text>
                        <circle cx={xScale(pt.t)} cy={yScale(pt.rawBias)} r={3.5} fill={EDITORIAL_COLORS.imperialClaret} />
                        <circle cx={xScale(pt.t)} cy={yScale(pt.hpjBias)} r={3.5} fill={EDITORIAL_COLORS.emeraldTeal} />
                      </g>
                    ))}
                    <path d={rawPath} fill="none" stroke={EDITORIAL_COLORS.imperialClaret} strokeWidth={2.1} />
                    <path d={hpjPath} fill="none" stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth={2.2} />
                    <line x1={xScale(hpjT)} y1={pT} x2={xScale(hpjT)} y2={pT + plotH} stroke={EDITORIAL_COLORS.burnishedGold} strokeDasharray="3 3" strokeWidth={1.2} />
                  </EditorialSvgFrame>
                );
              })()}
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: Staggered DiD Forbidden Comparisons (CSDML & Clean-Control LP-DiD) */}
      {tab === 'staggered' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 border border-rule rounded-lg bg-surface overflow-hidden divide-y lg:divide-y-0 lg:divide-x divide-rule">
          <div className="lg:col-span-4 p-6 bg-surface-subtle space-y-5">
            <div className="space-y-1.5">
              <div className="text-xs font-mono text-accent font-semibold">
                Goodman-Bacon (2021) · Dube et al. (2023) Clean Controls
              </div>
              <h4 className="text-sm font-bold text-ink">
                Forbidden Comparisons &amp; Negative TWFE Weights
              </h4>
              <p className="text-xs text-ink-secondary leading-relaxed">
                When treatment effects evolve dynamically after adoption (<MathTex tex="\tau(e) = 1 + \delta e" />
                ), naive TWFE uses already-treated early cohorts as controls for late adopters—assigning
                <strong> negative weights</strong> and even flipping the sign.{' '}
                <span className="font-mono text-ink">CSDML</span> and{' '}
                <span className="font-mono text-ink">LPDML(clean_controls=True)</span> enforce
                not-yet-treated / never-treated control pools.
              </p>
            </div>

            <div className="text-xs">
              <div className="flex justify-between mb-1">
                <label htmlFor="did-ramp" className="text-ink-secondary">
                  Dynamic Effect Growth (<MathTex tex="\delta" /> per period)
                </label>
                <span className="font-mono font-semibold tabular-nums">+{rampSlope.toFixed(2)}</span>
              </div>
              <input
                id="did-ramp"
                type="range"
                min={0}
                max={1.8}
                step={0.1}
                value={rampSlope}
                onChange={(e) => setRampSlope(Number(e.target.value))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="bg-surface border border-rule rounded-md p-3">
                <div className="text-ink-muted">Naive TWFE β̂</div>
                <div className="text-base font-mono font-bold text-accent tabular-nums mt-0.5">
                  {didRes.twfeBeta.toFixed(3)}
                </div>
                <div className="text-[11px] font-mono text-ink-muted">
                  Bias: {didRes.twfeBias.toFixed(3)}
                </div>
              </div>
              <div className="bg-surface border border-positive-border rounded-md p-3">
                <div className="text-ink-muted">CSDML / LP-DiD ATT</div>
                <div className="text-base font-mono font-bold text-positive tabular-nums mt-0.5">
                  {didRes.csDmlAtt.toFixed(3)}
                </div>
                <div className="text-[11px] font-mono text-ink-muted">
                  True ATT: {didRes.trueAtt.toFixed(3)}
                </div>
              </div>
            </div>

            <div className="bg-surface border border-rule rounded-md p-3 text-xs space-y-1.5">
              <div className="flex justify-between font-mono">
                <span className="text-ink-muted">Treated cells w/ negative TWFE weight:</span>
                <span className="font-bold text-accent tabular-nums">
                  {didRes.negWeightSharePct.toFixed(1)}%
                </span>
              </div>
              {didRes.cohortEffects.map((c) => (
                <div key={c.cohort} className="flex justify-between font-mono text-[11px]">
                  <span className="text-ink-secondary">{c.cohort}</span>
                  <span className="tabular-nums">
                    TWFE w = <strong className={c.twfeWeight < 0 ? 'text-accent' : 'text-ink'}>{c.twfeWeight.toFixed(2)}</strong> · Clean w = <strong>{c.cleanWeight.toFixed(2)}</strong>
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="lg:col-span-8 p-6">
            <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
              {(() => {
                const W = 680;
                const H = 290;
                const pL = 170;
                const pR = 60;
                const pT = 92;
                const plotW = W - pL - pR;
                const bars = [
                  { label: 'True Population ATT', val: didRes.trueAtt, col: EDITORIAL_COLORS.emeraldTeal },
                  { label: 'paneldml CSDML (Clean)', val: didRes.csDmlAtt, col: EDITORIAL_COLORS.prussianBlue },
                  { label: 'paneldml LP-DiD (Clean)', val: didRes.lpDidCleanAtt, col: EDITORIAL_COLORS.prussianBlue },
                  { label: 'Naive Two-Way FE (Biased)', val: didRes.twfeBeta, col: EDITORIAL_COLORS.imperialClaret },
                ];
                const minV = Math.min(-0.5, ...bars.map((b) => b.val)) - 0.2;
                const maxV = Math.max(2.5, ...bars.map((b) => b.val)) + 0.3;
                const xOf = (v: number) => pL + ((v - minV) / (maxV - minV)) * plotW;
                const xZero = xOf(0);

                return (
                  <EditorialSvgFrame
                    width={W}
                    height={H}
                    kicker="PANELDML  ·  STAGGERED ADOPTION IDENTIFICATION"
                    title="Negative-Weight Contamination in TWFE vs. Clean-Control CSDML & LP-DiD"
                    subtitle={`Early (G=2), Late (G=6), Never-Treated cohorts · Dynamic slope δ = +${rampSlope.toFixed(2)}/period`}
                    sourceLeft="Source: Exact Goodman-Bacon / de Chaisemartin decomposition"
                    methodRight={`Neg. TWFE Cells: ${didRes.negWeightSharePct.toFixed(0)}%`}
                    ariaLabel="Comparison of True ATT, CSDML, LP-DiD, and Naive TWFE under staggered adoption"
                  >
                    <line x1={xZero} y1={pT - 4} x2={xZero} y2={pT + bars.length * 36} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={1} />
                    <line x1={xOf(didRes.trueAtt)} y1={pT - 4} x2={xOf(didRes.trueAtt)} y2={pT + bars.length * 36} stroke={EDITORIAL_COLORS.emeraldTeal} strokeDasharray="4 3" strokeWidth={1.4} />
                    {bars.map((b, idx) => {
                      const y = pT + idx * 36 + 6;
                      const x1 = Math.min(xZero, xOf(b.val));
                      const w = Math.max(4, Math.abs(xOf(b.val) - xZero));
                      return (
                        <g key={b.label}>
                          <text x={pL - 10} y={y + 14} textAnchor="end" fontFamily={EDITORIAL_FONTS.sans} fontSize="9.8" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                            {b.label}
                          </text>
                          <rect x={x1} y={y} width={w} height={20} rx={2.5} fill={b.col} />
                          <text x={b.val >= 0 ? x1 + w + 8 : x1 - 8} y={y + 14} textAnchor={b.val >= 0 ? 'start' : 'end'} fontFamily={EDITORIAL_FONTS.mono} fontSize="9.8" fontWeight="700" fill={b.col}>
                            {b.val.toFixed(3)}
                          </text>
                        </g>
                      );
                    })}
                  </EditorialSvgFrame>
                );
              })()}
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: Conley (1999) Spatial Kernel & Dyadic/Network VCE */}
      {tab === 'conley' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 border border-rule rounded-lg bg-surface overflow-hidden divide-y lg:divide-y-0 lg:divide-x divide-rule">
          <div className="lg:col-span-5 p-6 bg-surface-subtle space-y-5">
            <div className="space-y-1.5">
              <div className="text-xs font-mono text-accent font-semibold">
                Conley (1999) · Cameron–Miller Dyadic Inference
              </div>
              <h4 className="text-sm font-bold text-ink">
                Spatial Kernel &amp; Trade/Network Dyadic VCE
              </h4>
              <p className="text-xs text-ink-secondary leading-relaxed">
                Urban, environmental, and international trade panels violate independent-cluster
                assumptions across geographic distance or shared origin/destination nodes.{' '}
                <span className="font-mono text-ink">paneldml</span> supports Bartlett Haversine
                spatial kernels (<span className="font-mono">vce=&quot;conley&quot;</span>) and
                origin–destination–pair inclusion–exclusion (<span className="font-mono">vce=&quot;dyadic&quot;</span>).
              </p>
            </div>

            <div className="space-y-4 text-xs">
              <div>
                <div className="flex justify-between mb-1">
                  <label htmlFor="conley-km" className="text-ink-secondary">
                    Spatial Distance Cutoff (<span className="font-mono">dist_cutoff_km</span>)
                  </label>
                  <span className="font-mono font-semibold tabular-nums">{cutoffKm} km</span>
                </div>
                <input
                  id="conley-km"
                  type="range"
                  min={0}
                  max={360}
                  step={20}
                  value={cutoffKm}
                  onChange={(e) => setCutoffKm(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between mb-1">
                  <label htmlFor="conley-rho" className="text-ink-secondary">
                    Spatial Spillover Decay (<MathTex tex="\rho_{\text{spatial}}" />)
                  </label>
                  <span className="font-mono font-semibold tabular-nums">{spatialRho.toFixed(2)}</span>
                </div>
                <input
                  id="conley-rho"
                  type="range"
                  min={0}
                  max={0.95}
                  step={0.05}
                  value={spatialRho}
                  onChange={(e) => setSpatialRho(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>
            </div>

            <div className="bg-surface border border-rule rounded-md p-3 text-[11px] font-mono text-ink-secondary flex justify-between">
              <span>Active spatial kernel pairs:</span>
              <span className="font-bold text-ink tabular-nums">
                {conleyRes.activeSpatialPairs} / {conleyRes.totalPairs} pairs
              </span>
            </div>
          </div>

          <div className="lg:col-span-7 p-6 space-y-5">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              {[
                { label: 'HC1 (Naive)', val: conleyRes.seHc1, note: 'Ignores space', accent: false },
                { label: '1-Way Cluster', val: conleyRes.seOneWay, note: 'Origin only', accent: false },
                { label: 'Conley Spatial', val: conleyRes.seConley, note: `${cutoffKm} km Bartlett`, accent: true },
                { label: 'Dyadic Network', val: conleyRes.seDyadic, note: 'Orig + Dest − Pair', accent: true },
              ].map((m) => (
                <div
                  key={m.label}
                  className={`p-3.5 rounded-md border ${
                    m.accent ? 'border-accent-border bg-accent-soft' : 'border-rule bg-surface-subtle'
                  }`}
                >
                  <div className="text-ink-muted">{m.label}</div>
                  <div className="text-lg font-mono font-bold text-ink tabular-nums mt-0.5">
                    {m.val.toFixed(3)}
                  </div>
                  <div className="text-[11px] text-ink-secondary mt-0.5">{m.note}</div>
                </div>
              ))}
            </div>

            <div className="border border-code-border rounded-md bg-code-bg text-code-ink overflow-hidden">
              <div className="px-4 py-2.5 border-b border-code-border bg-code-header flex items-center justify-between text-xs">
                <span className="font-mono text-accent-bright">
                  Cross-Language Conley &amp; Dyadic VCE Specification
                </span>
                <button
                  type="button"
                  onClick={() =>
                    handleCopy(
                      'conley_code',
                      `# Python — Conley Spatial HAC (Haversine km cutoff) & Dyadic Trade VCE\nfit_spatial = PLPR(df, y="log_rent", d="zoning_reform", x=X, fe=["county", "year"], vce="conley", coords=("lat", "lon"), dist_cutoff_km=${cutoffKm}).fit()\nfit_dyadic  = PLPR(trade_df, y="log_exports", d="tariff_cut", x=X, fe=["origin#year", "dest#year", "pair"], vce="dyadic", dyad=("origin_id", "dest_id")).fit()`
                    )
                  }
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] text-code-ink bg-code-bg border border-code-border rounded cursor-pointer"
                >
                  {copiedId === 'conley_code' ? (
                    <Check className="w-3 h-3 text-emerald-400" aria-hidden="true" />
                  ) : (
                    <Copy className="w-3 h-3" aria-hidden="true" />
                  )}
                  <span>{copiedId === 'conley_code' ? 'Copied' : 'Copy'}</span>
                </button>
              </div>
              <pre className="p-4 text-xs font-mono leading-relaxed overflow-x-auto text-code-ink">
                <code>{`# Python — Conley Spatial HAC (Haversine km) & Dyadic Network VCE
fit_spatial = PLPR(df, y="log_rent", d="zoning_reform", x=X,
    fe=["county", "year"], vce="conley", coords=("lat", "lon"), dist_cutoff_km=${cutoffKm}).fit()

fit_dyadic = PLPR(trade_df, y="log_exports", d="tariff_cut", x=X,
    fe=["origin#year", "dest#year", "pair"], vce="dyadic", dyad=("origin_id", "dest_id")).fit()`}</code>
              </pre>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

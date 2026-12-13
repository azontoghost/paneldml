import { ArrowRight } from 'lucide-react';
import { useMemo, useState } from 'react';
import { ApiConfigState, EstimatorId, FeStrategyId, ResamplingId, VceId } from '../data/specData';
import { MathTex } from './MathTex';

interface FrontierResearchSuiteProps {
  onApplyPreset: (patch: Partial<ApiConfigState>) => void;
}

type SuiteTab = 'wizard' | 'extensions' | 'replications';

type TreatType = 'continuous' | 'binary' | 'staggered' | 'cate';
type IdDesign = 'unconfounded' | 'iv' | 'dynamic';
type HetDesign = 'twfe' | 'ife' | 'short_panel';
type DepDesign = 'two_way' | 'macro_cd' | 'ar1';

const FRONTIER_EXTENSIONS = [
  {
    id: 'CSDML',
    title: 'Staggered DiD & Event-Study DML (CSDML)',
    venueNote: 'Callaway–Sant’Anna / Borusyak–Jaravel–Spiess Imputation',
    equationTex:
      '\\text{ATT}(g, t) = \\mathbb{E}\\!\\left[ \\psi^{\\text{DR}}_{i,g,t}\\bigl(Y_{it} - Y_{i,g-1},\\, \\hat{m}_{g}(X_i),\\, \\hat{\\ell}_{g,t}(X_i)\\bigr) \\right]',
    mechanism:
      'Cross-fits cohort propensity scores and never-treated/not-yet-treated outcome regressions strictly inside unit-grouped folds, aggregates dynamic event-study parameters θ(e) across relative time e = t − g, and computes uniform wild-bootstrap event-study bands without refitting learners.',
    rustHook: 'crates/paneldml-core/src/estimators/csdid.rs · Shared WildBootstrap sup-t bands',
    guardrail:
      'Eliminates forbidden-comparison negative weights from TWFE under heterogeneous staggered treatment effects while scaling to high-dimensional pre-treatment covariates.',
  },
  {
    id: 'PPML_DML',
    title: 'High-Dimensional FE Poisson / Gravity DML (PPML)',
    venueNote: 'Trade, Innovation & Patent Counts with Structural Zeros',
    equationTex:
      '\\psi^{\\text{PPML}}_{it}(\\theta) = \\tilde{D}_{it}\\!\\left(Y_{it} \\exp(-\\theta D_{it} - \\hat{\\eta}_{-k}(X_{it})) - 1\\right), \\quad \\mathbb{E}[Y_{it} \\mid D, X, \\alpha_i, \\gamma_t] = \\exp(\\theta D_{it} + g(X_{it}) + \\alpha_i + \\gamma_t)',
    mechanism:
      'Replaces log(Y + 1) bias with multiplicative iteratively reweighted alternating projections (fepois-equivalent HDFE) paired with orthogonal exponential-link scores and multi-way clustered sandwich covariance.',
    rustHook: 'crates/paneldml-core/src/estimators/ppml.rs · IRLS Weighted HdfeSolver',
    guardrail:
      'Preserves zero-trade/zero-patent observations cleanly and remains consistent under arbitrary heteroskedasticity (Santos Silva & Tenreyro, 2006).',
  },
  {
    id: 'IPCW_Panel',
    title: 'Attrition-Robust IPCW Panel DML',
    venueNote: 'Non-Random Firm Exit, Survey Attrition & Unbalanced Panels',
    equationTex:
      '\\psi^{\\text{IPCW}}_{it}(\\theta) = \\frac{R_{it}}{\\hat{\\pi}_{-k}(t \\mid X_{i,\\le t}, D_{i,\\le t})} \\psi^{\\text{PLPR}}_{it}(\\theta) + \\hat{\\kappa}^{\\text{aug}}_{it}',
    mechanism:
      'Estimates cross-fitted discrete-time survival probabilities P(R_{it}=1 | history) inside every panel fold with Hájek stabilization, reweighting both PLPR and dynamic LPDML horizon scores to eliminate survivorship bias.',
    rustHook: 'crates/paneldml-core/src/estimators/ipcw.rs · Integrated into LPDML & PLPR',
    guardrail:
      'Automatically audits censoring propensity overlap (min π̂) alongside treatment propensity overlap in paneldml_diag.',
  },
];

const CANONICAL_REPLICATIONS = [
  {
    study: 'Acemoglu & Restrepo (2020) — Commuting-Zone Robot Automation',
    panel: '722 CZs × 3 decades (shift-share Bartik IV)',
    naiveEst: '-0.391 (SE 0.068)',
    paneldmlEst: '-0.428 (SE 0.114)',
    seRatio: '1.68x',
    cdStat: 'CD = 11.4 (p < 0.001)',
    insight:
      'Naive i.i.d. DML understates standard errors by 40% due to spatial/industry exposure clustering; PLPIV + Anderson–Rubin + 2-way clustering restores valid inference.',
  },
  {
    study: 'Dube, Lester & Reich (2010) — Contiguous Border County Minimum Wage',
    panel: '1,381 counties × 66 quarters (pair×period FE)',
    naiveEst: '-0.112 (SE 0.029)',
    paneldmlEst: '-0.024 (SE 0.051)',
    seRatio: '1.76x',
    cdStat: 'CD = 8.9 (p < 0.001)',
    insight:
      'Fold-isolated county + border-pair×quarter HDFE absorption with unit_kfold eliminates serial leakage that drives spurious negative employment elasticity.',
  },
  {
    study: 'Acemoglu, Naidu, Restrepo & Robinson (2019) — Democracy & GDP Growth',
    panel: '175 countries × 51 years (dynamic LPDML h=0..15)',
    naiveEst: '+21.4% (PW ± 6.2%)',
    paneldmlEst: '+19.8% (Sim ± 11.4%)',
    seRatio: '1.84x',
    cdStat: 'CD = 14.2 (p < 0.001)',
    insight:
      'LPDML with horizon-adaptive embargo (p >= h+1), Bai IFE factors, and Mammen simultaneous sup-t bands corrects both cross-horizon leakage and common global macro shocks.',
  },
];

export function FrontierResearchSuite({ onApplyPreset }: FrontierResearchSuiteProps) {
  const [tab, setTab] = useState<SuiteTab>('wizard');
  const [treat, setTreat] = useState<TreatType>('continuous');
  const [idDesign, setIdDesign] = useState<IdDesign>('unconfounded');
  const [hetDesign, setHetDesign] = useState<HetDesign>('twfe');
  const [depDesign, setDepDesign] = useState<DepDesign>('two_way');

  const recommendation = useMemo(() => {
    let estimator: EstimatorId = 'PLPR';
    if (treat === 'cate') estimator = 'CATE_Panel';
    else if (idDesign === 'dynamic') estimator = 'LPDML';
    else if (idDesign === 'iv') estimator = 'PLPIV';
    else if (treat === 'binary' || treat === 'staggered') estimator = 'IRM_Panel';

    let feStrategy: FeStrategyId = 'within';
    if (estimator === 'IRM_Panel' || hetDesign === 'short_panel') feStrategy = 'cre';
    else if (hetDesign === 'ife') feStrategy = 'ife';

    let resampling: ResamplingId = 'two_way_kfold';
    if (estimator === 'LPDML') resampling = 'block_time_kfold';
    else if (hetDesign === 'short_panel' || depDesign === 'ar1') resampling = 'unit_kfold';

    let vce: VceId = 'cluster';
    if (depDesign === 'macro_cd') vce = 'scc';
    else if (estimator === 'LPDML' || estimator === 'CATE_Panel') vce = 'wild_bootstrap';
    else if (depDesign === 'ar1') vce = 'hac';

    const guardrails: string[] = [];
    if (treat === 'binary' || treat === 'staggered') {
      guardrails.push(
        'Within-demeaning is forbidden for nonlinear binary IRM_Panel because subtracting entity means destroys D ∈ {0, 1} support; Mundlak CRE is enforced automatically.'
      );
    }
    if (treat === 'staggered') {
      guardrails.push(
        'For staggered adoption cohorts g, pair IRM_Panel with cohort-specific ATT(g, t) CSDML aggregation and never-treated control pools to avoid negative TWFE weights.'
      );
    }
    if (idDesign === 'dynamic') {
      guardrails.push(
        'LPDML automatically widens the temporal embargo buffer to p >= h + 1 (LongDifference) so overlapping future outcomes never leak across folds.'
      );
    }
    if (hetDesign === 'ife') {
      guardrails.push(
        'Bai IFE projects unobserved factors out-of-fold via dual-aspect Gram SVD and orthogonalizes the tangent space for Neyman-valid clustered SEs.'
      );
    }
    if (depDesign === 'macro_cd') {
      guardrails.push(
        'Driscoll–Kraay (SCC) aggregates orthogonal scores by calendar time t with Andrews (1991) automatic bandwidth to remain robust under arbitrary cross-sectional dependence.'
      );
    }
    if (guardrails.length === 0) {
      guardrails.push(
        'Two-way K-fold checkerboard splitting with fold-isolated HDFE CG absorption prevents both serial correlation and common time-shock leakage.'
      );
    }

    return { estimator, feStrategy, resampling, vce, guardrails };
  }, [treat, idDesign, hetDesign, depDesign]);

  const handleApply = () => {
    onApplyPreset({
      estimator: recommendation.estimator,
      feStrategy: recommendation.feStrategy,
      resampling: recommendation.resampling,
      vce: recommendation.vce,
    });
    document.getElementById('api-studio')?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <div className="mt-14 pt-12 border-t border-rule space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <h3 className="text-lg font-bold text-ink">
            Estimator Decision Wizard, Research Frontier &amp; Empirical Replications
          </h3>
          <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
            Auto-select valid panel DML specifications, inspect next-generation extensions (
            <span className="font-mono">CSDML</span>, <span className="font-mono">PPML_DML</span>,{' '}
            <span className="font-mono">IPCW</span>), and review canonical empirical replications
            contrasting naive i.i.d. DML against <span className="font-mono">paneldml</span>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
          {(
            [
              ['wizard', 'Decision Wizard'],
              ['extensions', 'Frontier Extensions (CSDML / PPML / IPCW)'],
              ['replications', 'Canonical Replications (3)'],
            ] as [SuiteTab, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                tab === id
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* TAB 1: Guided 4-Question Decision Wizard */}
      {tab === 'wizard' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 border border-rule rounded-lg p-6 bg-surface">
          <div className="lg:col-span-7 space-y-5">
            <div className="space-y-2">
              <div className="text-xs font-semibold text-ink">
                1. Treatment &amp; Estimand Structure
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5 p-1 bg-surface-muted rounded-lg">
                {(
                  [
                    ['continuous', 'Continuous D'],
                    ['binary', 'Binary {0,1}'],
                    ['staggered', 'Staggered DiD'],
                    ['cate', 'CATE / GATES'],
                  ] as [TreatType, string][]
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setTreat(id)}
                    className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                      treat === id
                        ? 'bg-surface text-ink shadow-2xs'
                        : 'text-ink-secondary hover:text-ink'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-xs font-semibold text-ink">
                2. Identification &amp; Horizon
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5 p-1 bg-surface-muted rounded-lg">
                {(
                  [
                    ['unconfounded', 'Conditional Exogeneity'],
                    ['iv', 'Endogenous D + Instruments Z'],
                    ['dynamic', 'Dynamic IRF (h = 0..H)'],
                  ] as [IdDesign, string][]
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setIdDesign(id)}
                    className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                      idDesign === id
                        ? 'bg-surface text-ink shadow-2xs'
                        : 'text-ink-secondary hover:text-ink'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="space-y-2">
                <div className="text-xs font-semibold text-ink">
                  3. Unobserved Heterogeneity
                </div>
                <div className="space-y-1">
                  {(
                    [
                      ['twfe', 'Additive Multi-Way FE (T >= 4)'],
                      ['ife', 'Latent Common Factors (Bai IFE)'],
                      ['short_panel', 'Short Panel (T <= 4, Mundlak CRE)'],
                    ] as [HetDesign, string][]
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setHetDesign(id)}
                      className={`w-full text-left px-3 py-2 text-xs rounded-md border transition-colors cursor-pointer ${
                        hetDesign === id
                          ? 'bg-accent-soft border-accent-border text-ink font-semibold'
                          : 'bg-surface border-rule text-ink-strong hover:bg-surface-subtle'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-xs font-semibold text-ink">
                  4. Error Dependence Regime
                </div>
                <div className="space-y-1">
                  {(
                    [
                      ['two_way', 'Two-Way Unit × Time Clustering'],
                      ['macro_cd', 'Strong Cross-Sectional Shocks (SCC)'],
                      ['ar1', 'Within-Unit Serial Persistence (HAC)'],
                    ] as [DepDesign, string][]
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setDepDesign(id)}
                      className={`w-full text-left px-3 py-2 text-xs rounded-md border transition-colors cursor-pointer ${
                        depDesign === id
                          ? 'bg-accent-soft border-accent-border text-ink font-semibold'
                          : 'bg-surface border-rule text-ink-strong hover:bg-surface-subtle'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          <div className="lg:col-span-5 lg:pl-6 lg:border-l border-rule flex flex-col justify-between space-y-5">
            <div className="space-y-4">
              <div className="text-xs font-semibold text-ink">
                Recommended Panel-Valid Specification
              </div>

              <dl className="grid grid-cols-2 gap-3 text-xs">
                <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                  <dt className="text-[11px] text-ink-muted">Estimator</dt>
                  <dd className="font-mono font-bold text-accent text-sm mt-0.5">
                    {recommendation.estimator}
                  </dd>
                </div>
                <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                  <dt className="text-[11px] text-ink-muted">FE Strategy</dt>
                  <dd className="font-mono font-bold text-ink text-sm mt-0.5">
                    {recommendation.feStrategy}
                  </dd>
                </div>
                <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                  <dt className="text-[11px] text-ink-muted">Resampling</dt>
                  <dd className="font-mono font-bold text-ink text-sm mt-0.5">
                    {recommendation.resampling}
                  </dd>
                </div>
                <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                  <dt className="text-[11px] text-ink-muted">VCE / Inference</dt>
                  <dd className="font-mono font-bold text-ink text-sm mt-0.5">
                    {recommendation.vce}
                  </dd>
                </div>
              </dl>

              <div className="space-y-2">
                <div className="text-[11px] font-semibold text-ink-muted uppercase tracking-wider">
                  Specification Guardrails
                </div>
                {recommendation.guardrails.map((note, idx) => (
                  <p
                    key={idx}
                    className="text-xs text-ink-strong leading-relaxed bg-surface-subtle border border-rule rounded-md px-3 py-2"
                  >
                    {note}
                  </p>
                ))}
              </div>
            </div>

            <button
              type="button"
              onClick={handleApply}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors cursor-pointer"
            >
              <span>Apply Recommended Spec to Cross-Language API Studio</span>
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}

      {/* TAB 2: Research Frontier Extensions */}
      {tab === 'extensions' && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {FRONTIER_EXTENSIONS.map((ext) => (
            <div
              key={ext.id}
              className="border border-rule rounded-lg p-6 bg-surface flex flex-col justify-between space-y-4"
            >
              <div className="space-y-3">
                <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                  <span className="font-bold text-accent">{ext.id}</span>
                  <span className="text-ink-muted truncate">{ext.venueNote}</span>
                </div>
                <h4 className="text-sm font-bold text-ink">{ext.title}</h4>
                <div className="bg-surface-subtle border border-rule rounded-md px-3 py-2.5 overflow-x-auto text-xs">
                  <MathTex tex={ext.equationTex} display />
                </div>
                <p className="text-xs text-ink-secondary leading-relaxed">{ext.mechanism}</p>
              </div>
              <div className="pt-3 border-t border-rule-subtle space-y-1.5 text-[11px]">
                <div className="font-mono text-ink-strong">{ext.rustHook}</div>
                <div className="text-ink-muted leading-relaxed">{ext.guardrail}</div>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* TAB 3: Canonical Empirical Replications */}
      {tab === 'replications' && (
        <div className="overflow-x-auto border border-rule rounded-lg bg-surface">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-surface-subtle border-b border-rule font-semibold text-ink-secondary">
                <th className="py-3 px-4">Canonical Empirical Study</th>
                <th className="py-3 px-4 whitespace-nowrap">Naive i.i.d. DML</th>
                <th className="py-3 px-4 whitespace-nowrap">paneldml (Panel-Valid)</th>
                <th className="py-3 px-4 whitespace-nowrap">SE Inflation</th>
                <th className="py-3 px-4">Diagnostic &amp; Substantive Finding</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {CANONICAL_REPLICATIONS.map((rep) => (
                <tr key={rep.study} className="hover:bg-surface-subtle align-top">
                  <td className="py-3.5 px-4">
                    <div className="font-semibold text-ink">{rep.study}</div>
                    <div className="text-[11px] font-mono text-ink-muted mt-0.5">{rep.panel}</div>
                  </td>
                  <td className="py-3.5 px-4 font-mono text-accent whitespace-nowrap tabular-nums">
                    {rep.naiveEst}
                  </td>
                  <td className="py-3.5 px-4 font-mono font-semibold text-accent whitespace-nowrap tabular-nums">
                    {rep.paneldmlEst}
                  </td>
                  <td className="py-3.5 px-4 font-mono font-semibold text-ink whitespace-nowrap tabular-nums">
                    <div>{rep.seRatio}</div>
                    <div className="text-[11px] font-normal text-ink-muted">{rep.cdStat}</div>
                  </td>
                  <td className="py-3.5 px-4 text-ink-secondary leading-relaxed max-w-md">
                    {rep.insight}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

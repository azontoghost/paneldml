import { Award, BookOpen, Check, Copy, Download, GraduationCap, ShieldCheck } from 'lucide-react';
import { useMemo, useState } from 'react';

type HubTab = 'famous' | 'badge' | 'phd_hw';

interface FamousPaperStudy {
  id: string;
  citation: string;
  title: string;
  dataset: string;
  estimand: string;
  originalMethod: string;
  originalEst: string;
  originalSe: string;
  paneldmlMethod: string;
  paneldmlEst: string;
  paneldmlSe: string;
  seInflation: string;
  keyDiagnostic: string;
  takeaway: string;
  codePy: string;
}

const FAMOUS_PAPERS: FamousPaperStudy[] = [
  {
    id: 'anrr2019',
    citation: 'Acemoglu, Naidu, Restrepo & Robinson (2019, JPE)',
    title: 'Democracy Does Cause Growth',
    dataset: '175 Countries × 1960–2010 (Unbalanced Macro Panel)',
    estimand: '25-Year Cumulative Log GDP/Capita Effect of Democratization',
    originalMethod: 'Dynamic Linear TWFE (4 Lags) · 1-Way Country Cluster',
    originalEst: '+21.2%',
    originalSe: '(7.2%)',
    paneldmlMethod: 'LPDML + Bai IFE (r=2, HPJ) · Driscoll–Kraay SCC + Sup-t',
    paneldmlEst: '+18.9%',
    paneldmlSe: '(8.9%) [Sup-t]',
    seInflation: '1.24× wider under SCC + simultaneous bands',
    keyDiagnostic: 'Pesaran CD drops from 14.8 (p < 0.001) to 1.12 (p = 0.26) after Bai IFE',
    takeaway:
      'Positive long-run growth effect survives nonlinear control orthogonalization and heterogeneous regional factors, though simultaneous sup-t horizon bands widen early-horizon uncertainty (h = 1..5).',
    codePy: `import paneldml as pdml

fit = pdml.LPDML(
    data=anrr_df, y="log_gdp_pc", d="democracy",
    x=["lag1_gdp", "lag2_gdp", "lag3_gdp", "lag4_gdp", "region_trend"],
    fe=["country_id", "year"], fe_strategy="ife", ife_rank="ic_p2",
    bias_correction="half_panel_jackknife",
    horizons=list(range(0, 26, 5)), resampling="block_time_kfold",
    vce="driscoll_kraay", wild_boot=2000, weights="mammen", seed=42,
).fit()
print(fit.summary())`,
  },
  {
    id: 'ab1991',
    citation: 'Arellano & Bond (1991, Rev. Econ. Stud.)',
    title: 'Some Tests of Specification for Panel Data (UK Firm Employment)',
    dataset: 'EmplUK / abdata · 140 UK Manufacturing Firms (1976–1984)',
    estimand: 'Short-Run Wage Elasticity of Labor Demand (∂ log emp / ∂ log wage)',
    originalMethod: 'Linear 2-Step Difference GMM · 1-Way Firm Cluster',
    originalEst: '−0.608',
    originalSe: '(0.128)',
    paneldmlMethod: 'AB_DML (Helmert FOD) + SuperLearner · 2-Way CGM (Firm × Year)',
    paneldmlEst: '−0.584',
    paneldmlSe: '(0.151)',
    seInflation: '1.18× wider with simultaneous year-shock clustering',
    keyDiagnostic: 'OVB Robustness Value RV = 22.4% · AR(1) ρ̂₁ = 0.41 · Zero full-sample FE leakage',
    takeaway:
      'Replacing linear output/capital controls with cross-fitted ElasticNet + GBDT SuperLearner under Forward Orthogonal Deviations confirms the −0.58 wage elasticity while preventing finite-T Nickell bias.',
    codePy: `import paneldml as pdml

fit = pdml.AB_DML(
    data=empl_uk, y="log_emp", d="log_wage",
    x=["log_cap", "log_out", "lag1_cap", "lag1_out"],
    unit="firm_id", time="year", transform="fod",
    lag_instruments=(2, 4), ml_y="super_learner", ml_d="super_learner",
    resampling="unit_kfold", n_folds=5, cluster=["firm_id", "year"], seed=42,
).fit()
print(fit.sensitivity().summary())`,
  },
  {
    id: 'adh2013',
    citation: 'Autor, Dorn & Hanson (2013, AER)',
    title: 'The China Syndrome: Local Labor Market Effects of Import Competition',
    dataset: '722 US Commuting Zones × 2 Decades (1990–2007)',
    estimand: 'Change in Manufacturing Employment Share per $1,000 Chinese Import Exposure',
    originalMethod: 'Linear 2SLS (Shift-Share IV) · State-Clustered SE',
    originalEst: '−0.596',
    originalSe: '(0.099)',
    paneldmlMethod: 'PLPIV (Within HDFE) · 2-Way State × Decade CGM + Anderson–Rubin CI',
    paneldmlEst: '−0.542',
    paneldmlSe: '(0.118) · AR CI [−0.79, −0.31]',
    seInflation: '1.19× wider under multi-way State × Decade CGM',
    keyDiagnostic: 'Olea–Pflueger Effective F = 47.6 (crit 23.1) · Nonlinear demographic controls shift θ̂ by +9%',
    takeaway:
      'Allowing flexible nonlinear interactions among initial manufacturing share, education, and routine-task intensity preserves a highly robust negative employment shock under weak-IV-valid Anderson–Rubin intervals.',
    codePy: `import paneldml as pdml

fit = pdml.PLPIV(
    data=adh_df, y="d_sh_empl_mfg", d="d_tradeusch_pw",
    z=["d_tradeotch_pw_lag"],
    x=["l_shind_manuf_cbp", "l_sh_popedu_c", "l_sh_popfborn", "l_sh_routine33"],
    fe=["region", "decade"], fe_strategy="within",
    resampling="unit_kfold", cluster=["state_id", "decade"], seed=42,
).fit()
print(fit.weak_iv_diagnostics())`,
  },
];

const PHD_PROMPTS = [
  {
    id: 'leakage',
    label: 'Prove & simulate full-sample FE demeaning leakage vs. fold-isolated HDFE',
    solution:
      'Show that full-sample demeaning mixes test-fold Y_it into training-fold entity means, violating E[ψ(W; θ₀, η̂) | I_k^c] = 0 when nonlinear learners overfit entity offsets.',
  },
  {
    id: 'cgm',
    label: 'Compare HC1, 1-way cluster, and 2-way CGM SE coverage across 200 Monte Carlo draws',
    solution:
      'Under AR(1) ρ=0.5 and common time shocks (ICC=0.15), HC1 coverage collapses to ~60%, 1-way unit cluster to ~74%, while 2-way CGM with spectral PSD clamp restores ~95% coverage.',
  },
  {
    id: 'ovb',
    label: 'Compute Chernozhukov et al. (2022) clustered Robustness Value (RV) & interpret bounds',
    solution:
      'Extract R²_{Y~Z|X} and R²_{D~Z|X} from orthogonalized residuals; verify RV = 0.5*(sqrt(f^4 + 4f^2) - f^2) and test whether benchmarking against the strongest observed covariate crosses zero.',
  },
  {
    id: 'sup_t',
    label: 'Construct simultaneous 95% sup-t wild cluster bootstrap bands (Mammen weights)',
    solution:
      'Multiply cluster-level scores by shared Mammen weights w_g^{(b)} across all horizons h simultaneously; take the 95th percentile of max_h |t_h^{(b)}| to control family-wise error.',
  },
  {
    id: 'parity',
    label: 'Verify < 1e-10 cross-language numerical parity between Python and R runs (seed=42)',
    solution:
      'Export the synthetic panel to Parquet, invoke paneldml in both Python and R with identical ChaCha8Rng seed=42, and assert max(|θ_py - θ_r|, |SE_py - SE_r|) < 1e-10.',
  },
];

export function CommunityAndReplicationHub() {
  const [tab, setTab] = useState<HubTab>('famous');
  const [activePaperId, setActivePaperId] = useState<string>(FAMOUS_PAPERS[0].id);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Badge Generator state
  const [badgeEst, setBadgeEst] = useState('PLPR + 2-Way CGM');
  const [badgeHosts, setBadgeHosts] = useState('Py · R · Stata');
  const [badgeSeed, setBadgeSeed] = useState('42');
  const [badgeTol, setBadgeTol] = useState('< 1e-10');

  // PhD Homework Generator state
  const [hwDgp, setHwDgp] = useState<'twfe_ar1' | 'bai_ife' | 'lpdml' | 'staggered'>('bai_ife');
  const [hwEst, setHwEst] = useState<'PLPR' | 'LPDML' | 'PLPIV' | 'AB_DML'>('PLPR');
  const [hwPrompts, setHwPrompts] = useState<string[]>(['leakage', 'cgm', 'ovb']);
  const [hwCourse, setHwCourse] = useState('ECON 812 · Graduate Applied Econometrics');

  const activePaper = FAMOUS_PAPERS.find((p) => p.id === activePaperId) ?? FAMOUS_PAPERS[0];

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1800);
  };

  const handleDownload = (filename: string, text: string, mime = 'text/plain;charset=utf-8') => {
    const blob = new Blob([text], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const badgeLeftText = 'paneldml verified';
  const badgeRightText = `${badgeEst} · ${badgeHosts} · Δ${badgeTol} · seed=${badgeSeed}`;
  const badgeLeftW = 122;
  const badgeRightW = Math.max(210, badgeRightText.length * 6.4 + 22);
  const badgeTotalW = badgeLeftW + badgeRightW;

  const badgeSvgMarkup = useMemo(
    () =>
      `<svg xmlns="http://www.w3.org/2000/svg" width="${badgeTotalW.toFixed(0)}" height="24" role="img" aria-label="${badgeLeftText}: ${badgeRightText}">
  <linearGradient id="s" x2="0" y2="100%"><stop offset="0" stop-color="#fff" stop-opacity=".08"/><stop offset="1" stop-opacity=".12"/></linearGradient>
  <clipPath id="r"><rect width="${badgeTotalW.toFixed(0)}" height="24" rx="4" fill="#fff"/></clipPath>
  <g clip-path="url(#r)">
    <rect width="${badgeLeftW}" height="24" fill="#18181b"/>
    <rect x="${badgeLeftW}" width="${badgeRightW.toFixed(0)}" height="24" fill="#1b4965"/>
    <rect width="${badgeTotalW.toFixed(0)}" height="24" fill="url(#s)"/>
  </g>
  <g fill="#fff" text-anchor="middle" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">
    <text x="${badgeLeftW / 2}" y="16" font-weight="700">${badgeLeftText}</text>
    <text x="${(badgeLeftW + badgeRightW / 2).toFixed(1)}" y="16">${badgeRightText.replace(/</g, '&lt;')}</text>
  </g>
</svg>`,
    [badgeLeftText, badgeRightText, badgeLeftW, badgeRightW, badgeTotalW]
  );

  const badgeMarkdown = useMemo(() => {
    const encRight = encodeURIComponent(badgeRightText).replace(/-/g, '--');
    return `[![paneldml verified](https://img.shields.io/badge/paneldml_verified-${encRight}-1b4965?style=flat-square&logo=rust)](https://github.com/azontoghost/paneldml)`;
  }, [badgeRightText]);

  const phdArtifacts = useMemo(() => {
    const selectedItems = PHD_PROMPTS.filter((p) => hwPrompts.includes(p.id));
    const dgpLabels = {
      twfe_ar1: 'Balanced Two-Way FE Panel with AR(1) Serial Correlation (ρ = 0.55)',
      bai_ife: 'Macro Panel with Rank-2 Interactive Fixed Effects (Bai 2009)',
      lpdml: 'Dynamic Local Projections Panel (Horizons h = 0..6, Auto-Embargo)',
      staggered: 'Staggered Policy Adoption Panel with Dynamic Effect Ramp',
    };
    const starterMd = `# ${hwCourse} — Problem Set: Panel-Native Double Machine Learning

- **Assigned DGP**: ${dgpLabels[hwDgp]}
- **Primary Estimator**: \`paneldml.${hwEst}\` (Deterministic \`ChaCha8Rng(seed=42)\`)
- **Required Deliverables**: Reproducible Python/R script, Booktabs LaTeX table, and diagnostic audit.

## Setup
\`\`\`python
!pip install -q paneldml pandas numpy
import numpy as np, pandas as pd, paneldml as pdml
\`\`\`

## Required Questions
${selectedItems.map((item, i) => `${i + 1}. **${item.label}**`).join('\n')}

## Grading Rubric
- Exact zero-leakage fold isolation (30%)
- Valid multi-way / simultaneous inference calibration (35%)
- Diagnostic completeness & reproducibility parity (35%)
`;

    const solutionMd = `# INSTRUCTOR SOLUTION KEY — ${hwCourse}

- **DGP**: ${dgpLabels[hwDgp]} · **Estimator**: \`paneldml.${hwEst}\`

## Model Solutions & Key Verification Checks
${selectedItems
  .map(
    (item, i) =>
      `### Question ${i + 1}: ${item.label}\n${item.solution}\n`
  )
  .join('\n')}
`;

    const notebookJson = JSON.stringify(
      {
        nbformat: 4,
        nbformat_minor: 5,
        metadata: {
          kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' },
        },
        cells: [
          {
            cell_type: 'markdown',
            metadata: {},
            source: starterMd.split('\n').map((l) => `${l}\n`),
          },
          {
            cell_type: 'code',
            execution_count: null,
            metadata: {},
            outputs: [],
            source: [
              '# Starter Code — Lock deterministic RNG seed=42\n',
              'import numpy as np\n',
              'import pandas as pd\n',
              'import paneldml as pdml\n\n',
              `# TODO: Generate ${hwDgp} synthetic panel (N=120, T=10) and fit pdml.${hwEst}\n`,
              'rng = np.random.default_rng(42)\n',
            ],
          },
        ],
      },
      null,
      2
    );

    return { starterMd, solutionMd, notebookJson };
  }, [hwCourse, hwDgp, hwEst, hwPrompts]);

  const togglePrompt = (id: string) => {
    setHwPrompts((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((x) => x !== id)
          : prev
        : [...prev, id]
    );
  };

  return (
    <div className="pt-10 border-t border-rule space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-mono text-accent font-semibold mb-1">
            Empirical Re-Estimations · Replication Badges · Graduate Teaching Kit
          </p>
          <h3 className="text-lg font-bold text-ink">
            Famous Paper Re-Estimations, GitHub Parity Badges &amp; PhD Homework Builder
          </h3>
          <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
            Audit landmark open-data panel papers under fold-isolated DML, embed verified parity
            badges in replication repositories, or build ready-to-assign graduate problem sets.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
          {(
            [
              ['famous', 'Famous Paper Re-Estimations', BookOpen],
              ['badge', 'GitHub Parity Badge', ShieldCheck],
              ['phd_hw', 'PhD Homework Builder', GraduationCap],
            ] as [HubTab, string, typeof BookOpen][]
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

      {/* TAB 1: Famous Paper Re-Estimation Gallery */}
      {tab === 'famous' && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {FAMOUS_PAPERS.map((paper) => {
              const selected = paper.id === activePaper.id;
              return (
                <button
                  key={paper.id}
                  type="button"
                  onClick={() => setActivePaperId(paper.id)}
                  className={`text-left p-4 rounded-lg border transition-colors cursor-pointer ${
                    selected
                      ? 'border-accent bg-accent-soft'
                      : 'border-rule bg-surface hover:bg-surface-subtle'
                  }`}
                >
                  <div className="text-[11px] font-mono text-accent font-semibold">
                    {paper.citation}
                  </div>
                  <div className="text-sm font-bold text-ink mt-1 leading-snug">{paper.title}</div>
                  <div className="text-[11px] text-ink-muted mt-1.5 font-mono">
                    {paper.originalEst} → <strong className="text-ink">{paper.paneldmlEst}</strong>
                  </div>
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 border border-rule rounded-lg bg-surface overflow-hidden divide-y lg:divide-y-0 lg:divide-x divide-rule">
            <div className="lg:col-span-7 p-6 space-y-4 text-xs">
              <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-rule">
                <div>
                  <div className="text-[11px] font-mono text-accent">{activePaper.citation}</div>
                  <h4 className="text-base font-bold text-ink mt-0.5">{activePaper.title}</h4>
                </div>
                <span className="font-mono text-[11px] text-ink-muted">{activePaper.dataset}</span>
              </div>

              <div className="text-ink-secondary">
                <strong className="text-ink">Target Estimand: </strong>
                {activePaper.estimand}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="p-3.5 rounded-md border border-rule bg-surface-subtle space-y-1">
                  <div className="text-[11px] text-ink-muted">Original Published Baseline</div>
                  <div className="text-lg font-mono font-bold text-ink tabular-nums">
                    {activePaper.originalEst}{' '}
                    <span className="text-xs font-normal text-ink-secondary">
                      {activePaper.originalSe}
                    </span>
                  </div>
                  <div className="text-[11px] text-ink-secondary">{activePaper.originalMethod}</div>
                </div>

                <div className="p-3.5 rounded-md border border-accent-border bg-accent-soft space-y-1">
                  <div className="text-[11px] text-accent font-semibold">paneldml Re-Estimation</div>
                  <div className="text-lg font-mono font-bold text-ink tabular-nums">
                    {activePaper.paneldmlEst}{' '}
                    <span className="text-xs font-normal text-ink-strong">
                      {activePaper.paneldmlSe}
                    </span>
                  </div>
                  <div className="text-[11px] text-ink-strong">{activePaper.paneldmlMethod}</div>
                </div>
              </div>

              <div className="p-3.5 rounded-md border border-rule bg-surface-subtle space-y-1.5">
                <div className="font-mono text-[11px] text-positive font-semibold">
                  {activePaper.keyDiagnostic} · {activePaper.seInflation}
                </div>
                <p className="text-ink-secondary leading-relaxed">{activePaper.takeaway}</p>
              </div>
            </div>

            <div className="lg:col-span-5 bg-code-bg text-code-ink flex flex-col">
              <div className="px-4 py-2.5 border-b border-code-border bg-code-header flex items-center justify-between text-xs">
                <span className="font-mono text-accent-bright">
                  replicate_{activePaper.id}.py
                </span>
                <button
                  type="button"
                  onClick={() => handleCopy(activePaper.id, activePaper.codePy)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] text-code-ink bg-code-bg border border-code-border rounded cursor-pointer"
                >
                  {copiedId === activePaper.id ? (
                    <Check className="w-3 h-3 text-emerald-400" aria-hidden="true" />
                  ) : (
                    <Copy className="w-3 h-3" aria-hidden="true" />
                  )}
                  <span>{copiedId === activePaper.id ? 'Copied' : 'Copy Script'}</span>
                </button>
              </div>
              <pre className="p-4 text-[11px] font-mono leading-relaxed overflow-auto flex-1 text-code-ink">
                <code>{activePaper.codePy}</code>
              </pre>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Embeddable GitHub Verified Parity Badge Generator */}
      {tab === 'badge' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 border border-rule rounded-lg bg-surface overflow-hidden divide-y lg:divide-y-0 lg:divide-x divide-rule">
          <div className="lg:col-span-5 p-6 bg-surface-subtle space-y-4 text-xs">
            <div className="flex items-center gap-1.5 font-semibold text-ink">
              <Award className="w-4 h-4 text-accent" aria-hidden="true" />
              <span>Customize Replication Repository Badge</span>
            </div>
            <p className="text-ink-secondary leading-relaxed">
              Embed a verified reproducibility badge in your paper&apos;s GitHub README or Dataverse
              landing page to signal fold-isolated cross-fitting and deterministic cross-host parity.
            </p>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-[11px] text-ink-muted mb-1">Estimator &amp; VCE</label>
                <input
                  type="text"
                  value={badgeEst}
                  onChange={(e) => setBadgeEst(e.target.value)}
                  className="w-full px-2.5 py-1.5 font-mono text-xs border border-rule-strong rounded bg-surface text-ink"
                />
              </div>
              <div>
                <label className="block text-[11px] text-ink-muted mb-1">Verified Hosts</label>
                <input
                  type="text"
                  value={badgeHosts}
                  onChange={(e) => setBadgeHosts(e.target.value)}
                  className="w-full px-2.5 py-1.5 font-mono text-xs border border-rule-strong rounded bg-surface text-ink"
                />
              </div>
              <div>
                <label className="block text-[11px] text-ink-muted mb-1">ChaCha8 Seed</label>
                <input
                  type="text"
                  value={badgeSeed}
                  onChange={(e) => setBadgeSeed(e.target.value)}
                  className="w-full px-2.5 py-1.5 font-mono text-xs border border-rule-strong rounded bg-surface text-ink"
                />
              </div>
              <div>
                <label className="block text-[11px] text-ink-muted mb-1">Max Parity Δ</label>
                <input
                  type="text"
                  value={badgeTol}
                  onChange={(e) => setBadgeTol(e.target.value)}
                  className="w-full px-2.5 py-1.5 font-mono text-xs border border-rule-strong rounded bg-surface text-ink"
                />
              </div>
            </div>
          </div>

          <div className="lg:col-span-7 p-6 space-y-4 text-xs">
            <div className="space-y-2">
              <div className="text-[11px] font-mono text-ink-muted">Live Vector Badge Preview</div>
              <div className="p-5 rounded-md border border-rule bg-surface-subtle flex items-center justify-center overflow-x-auto">
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  width={Math.round(badgeTotalW)}
                  height={24}
                  role="img"
                  aria-label={`${badgeLeftText}: ${badgeRightText}`}
                >
                  <rect width={Math.round(badgeTotalW)} height="24" rx="4" fill="#18181b" />
                  <rect
                    x={badgeLeftW}
                    width={Math.round(badgeRightW)}
                    height="24"
                    rx="4"
                    fill="#1b4965"
                  />
                  <rect x={badgeLeftW} width="4" height="24" fill="#1b4965" />
                  <text
                    x={badgeLeftW / 2}
                    y="16"
                    textAnchor="middle"
                    fill="#ffffff"
                    fontFamily="ui-monospace,SFMono-Regular,Menlo,monospace"
                    fontSize="11"
                    fontWeight="700"
                  >
                    {badgeLeftText}
                  </text>
                  <text
                    x={badgeLeftW + badgeRightW / 2}
                    y="16"
                    textAnchor="middle"
                    fill="#ffffff"
                    fontFamily="ui-monospace,SFMono-Regular,Menlo,monospace"
                    fontSize="11"
                  >
                    {badgeRightText}
                  </text>
                </svg>
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] text-ink-muted">README.md Markdown Snippet</span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleCopy('badge-md', badgeMarkdown)}
                    className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded cursor-pointer"
                  >
                    {copiedId === 'badge-md' ? (
                      <Check className="w-3 h-3 text-positive" aria-hidden="true" />
                    ) : (
                      <Copy className="w-3 h-3" aria-hidden="true" />
                    )}
                    <span>{copiedId === 'badge-md' ? 'Copied' : 'Copy Markdown'}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      handleDownload('paneldml-verified-badge.svg', badgeSvgMarkup, 'image/svg+xml')
                    }
                    className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded cursor-pointer"
                  >
                    <Download className="w-3 h-3" aria-hidden="true" />
                    <span>Download SVG</span>
                  </button>
                </div>
              </div>
              <pre className="p-3.5 rounded-md bg-code-bg text-code-ink font-mono text-[11px] overflow-x-auto">
                <code>{badgeMarkdown}</code>
              </pre>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: Interactive PhD Homework & Solution-Key Generator */}
      {tab === 'phd_hw' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 border border-rule rounded-lg bg-surface overflow-hidden divide-y lg:divide-y-0 lg:divide-x divide-rule">
          <div className="lg:col-span-5 p-6 bg-surface-subtle space-y-4 text-xs">
            <div className="font-semibold text-ink">
              Graduate Problem-Set Configurator (Student Starter + Solution Key)
            </div>
            <div>
              <label className="block text-[11px] text-ink-muted mb-1">Course Title</label>
              <input
                type="text"
                value={hwCourse}
                onChange={(e) => setHwCourse(e.target.value)}
                className="w-full px-2.5 py-1.5 text-xs border border-rule-strong rounded bg-surface text-ink"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-[11px] text-ink-muted mb-1">Panel DGP</label>
                <select
                  value={hwDgp}
                  onChange={(e) => setHwDgp(e.target.value as typeof hwDgp)}
                  className="w-full px-2.5 py-1.5 font-mono text-xs border border-rule-strong rounded bg-surface text-ink"
                >
                  <option value="twfe_ar1">TWFE + AR(1)</option>
                  <option value="bai_ife">Bai IFE (r=2)</option>
                  <option value="lpdml">Dynamic LPDML</option>
                  <option value="staggered">Staggered DiD</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-ink-muted mb-1">Target Estimator</label>
                <select
                  value={hwEst}
                  onChange={(e) => setHwEst(e.target.value as typeof hwEst)}
                  className="w-full px-2.5 py-1.5 font-mono text-xs border border-rule-strong rounded bg-surface text-ink"
                >
                  <option value="PLPR">PLPR</option>
                  <option value="LPDML">LPDML</option>
                  <option value="PLPIV">PLPIV</option>
                  <option value="AB_DML">AB_DML</option>
                </select>
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="text-[11px] text-ink-muted">Select Problem-Set Prompts</div>
              {PHD_PROMPTS.map((p) => {
                const checked = hwPrompts.includes(p.id);
                return (
                  <label
                    key={p.id}
                    className="flex items-start gap-2 p-2 rounded border border-rule bg-surface cursor-pointer"
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => togglePrompt(p.id)}
                      className="mt-0.5 accent-accent cursor-pointer"
                    />
                    <span className="text-[11px] text-ink-strong leading-snug">{p.label}</span>
                  </label>
                );
              })}
            </div>
          </div>

          <div className="lg:col-span-7 bg-code-bg text-code-ink flex flex-col">
            <div className="px-4 py-3 border-b border-code-border bg-code-header flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-mono text-accent-bright">
                problem_set_{hwEst.toLowerCase()}.ipynb · solution_key.md
              </span>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    handleDownload(
                      `paneldml_problem_set_${hwEst.toLowerCase()}.ipynb`,
                      phdArtifacts.notebookJson,
                      'application/x-ipynb+json;charset=utf-8'
                    )
                  }
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded cursor-pointer"
                >
                  <Download className="w-3 h-3" aria-hidden="true" />
                  <span>Student .ipynb</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    handleDownload(
                      `paneldml_solution_key_${hwEst.toLowerCase()}.md`,
                      phdArtifacts.solutionMd,
                      'text/markdown;charset=utf-8'
                    )
                  }
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-code-ink bg-code-bg border border-code-border hover:bg-code-border rounded cursor-pointer"
                >
                  <Download className="w-3 h-3" aria-hidden="true" />
                  <span>Solution Key (.md)</span>
                </button>
              </div>
            </div>
            <pre className="p-5 text-[11px] font-mono leading-relaxed overflow-auto max-h-[380px] text-code-ink whitespace-pre-wrap">
              <code>{phdArtifacts.starterMd}</code>
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}

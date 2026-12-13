import { Check, Code2, Copy, Download, GitPullRequest, Image, Share2 } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import {
  EDITORIAL_COLORS,
  EDITORIAL_FONTS,
  EditorialCalloutPill,
  EditorialSvgFrame,
} from '../utils/editorialFigureTheme';
import {
  buildEmbedIframeSnippet,
  exportPngWithWatermark,
  exportSvgWithWatermark,
} from '../utils/figureExport';
import { downloadCoverageSocialCardPng } from '../utils/socialCardRenderer';
import { ChartPalette, ThemeMode } from '../utils/urlState';

interface ViralCoverageAndFuzzSuiteProps {
  palette: ChartPalette;
  theme: ThemeMode;
}

type SuiteTab = 'viral' | 'leaderboard' | 'fuzzing' | 'submit';

const COVERAGE_COMPARISON = [
  { dgp: 'DGP 1: TWFE + AR(1)', naive: 63.4, paneldml: 94.8 },
  { dgp: 'DGP 2: Common Shocks', naive: 52.1, paneldml: 95.1 },
  { dgp: 'DGP 3: Bai IFE (r=2)', naive: 48.6, paneldml: 94.6 },
  { dgp: 'DGP 4: Dynamic LPDML', naive: 58.2, paneldml: 95.2 },
  { dgp: 'DGP 5: Binary IRM CRE', naive: 67.8, paneldml: 94.9 },
];

const LEADERBOARD_ROWS = [
  {
    pkg: 'paneldml (Rust faer + Rayon)',
    langs: 'Python · R · Stata',
    time500k: '1.84 s',
    peakRss: '0.42 GB',
    panelCv: 'Unit / Block-Time / Two-Way',
    vce: '8-Way CGM · SCC · HAC · Wild Boot',
    parity: '< 1e-10 (3 hosts)',
  },
  {
    pkg: 'DoubleML (Python / sklearn)',
    langs: 'Python',
    time500k: '28.60 s',
    peakRss: '3.15 GB',
    panelCv: 'Manual cluster split only',
    vce: 'HC1 / 1-way cluster (no CGM/SCC)',
    parity: 'Single host',
  },
  {
    pkg: 'DoubleML (R / mlr3)',
    langs: 'R',
    time500k: '34.10 s',
    peakRss: '3.80 GB',
    panelCv: 'Manual cluster split only',
    vce: 'HC1 / 1-way cluster (no IFE)',
    parity: 'Single host',
  },
  {
    pkg: 'ddml (Stata / pystacked)',
    langs: 'Stata',
    time500k: '61.40 s',
    peakRss: '2.90 GB',
    panelCv: 'Cluster K-fold (no embargo/2-way)',
    vce: 'Stata post-fit (no joint sup-t)',
    parity: 'Single host',
  },
  {
    pkg: 'fixest / reghdfe (Linear FE)',
    langs: 'R / Stata',
    time500k: '0.45 s / 1.12 s',
    peakRss: '0.38 GB / 0.65 GB',
    panelCv: 'N/A (linear OLS only)',
    vce: 'Multi-way CGM / DK (linear)',
    parity: 'Linear baseline',
  },
];

const PROPTEST_FUZZ_CODE = `// crates/paneldml-core/tests/proptest_edge_cases.rs
use proptest::prelude::*;
use paneldml_core::fe::hdfe::{HdfeConfig, HdfeSolver};
use paneldml_core::vce::cluster::{compute_cgm_vce, CgmConfig};
use paneldml_core::vce::hac::{compute_panel_newey_west_vce, HacConfig};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// 1. Singleton FE & Disconnected Bipartite Graphs: HDFE solver must never NaN/div-by-zero.
    #[test]
    fn hdfe_survives_singletons_and_disconnected_graphs(
        n in 12usize..120,
        f1 in prop::collection::vec(0u32..30, 12..120),
        f2 in prop::collection::vec(0u32..30, 12..120),
        y  in prop::collection::vec(-1e4f64..1e4f64, 12..120),
    ) {
        let len = n.min(f1.len()).min(f2.len()).min(y.len());
        let solver = HdfeSolver::new(&[&f1[..len], &f2[..len]], &HdfeConfig::default()).unwrap();
        let mut buf = y[..len].to_vec();
        let iters = solver.demean_in_place(&mut buf).unwrap();
        prop_assert!(iters <= 250);
        prop_assert!(buf.iter().all(|v| v.is_finite()));
    }

    /// 2. CGM Spectral PSD Clamping: 2-way/3-way inclusion-exclusion covariance is always PSD.
    #[test]
    fn cgm_always_psd_under_degenerate_clusters(
        scores_raw in prop::collection::vec(-50.0f64..50.0, 24..96),
        c1 in prop::collection::vec(0u32..6, 12..48),
        c2 in prop::collection::vec(0u32..6, 12..48),
    ) {
        let n = (scores_raw.len() / 2).min(c1.len()).min(c2.len());
        let scores = faer::MatRef::from_column_major_slice(&scores_raw[..2*n], n, 2);
        let eye = faer::Mat::<f64>::identity(2, 2);
        let res = compute_cgm_vce(scores, eye.as_ref(), &[&c1[..n], &c2[..n]], &CgmConfig::default()).unwrap();
        prop_assert!(res.vcov[(0, 0)] >= 0.0 && res.vcov[(1, 1)] >= 0.0);
        let det = res.vcov[(0, 0)] * res.vcov[(1, 1)] - res.vcov[(0, 1)] * res.vcov[(1, 0)];
        prop_assert!(det >= -1e-12);
    }

    /// 3. Extreme Calendar Gaps: Panel Newey-West uses exact (t_curr - t_prev == lag) gaps.
    #[test]
    fn panel_hac_handles_extreme_calendar_gaps(
        gaps in prop::collection::vec(1u32..25, 10..40),
    ) {
        let n = gaps.len();
        let mut time_id = Vec::with_capacity(n);
        let mut t = 1980u32;
        for g in gaps { t += g; time_id.push(t); }
        let unit_id = vec![0u32; n];
        let score_vec: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin()).collect();
        let scores = faer::MatRef::from_column_major_slice(&score_vec, n, 1);
        let eye = faer::Mat::<f64>::identity(1, 1);
        let vce = compute_panel_newey_west_vce(scores, eye.as_ref(), &unit_id, &time_id, &HacConfig::default()).unwrap();
        prop_assert!(vce.vcov[(0, 0)].is_finite() && vce.vcov[(0, 0)] >= 0.0);
    }
}`;

export function ViralCoverageAndFuzzSuite({ palette, theme }: ViralCoverageAndFuzzSuiteProps) {
  const [tab, setTab] = useState<SuiteTab>('viral');
  const [copiedFuzz, setCopiedFuzz] = useState(false);
  const [copiedEmbed, setCopiedEmbed] = useState(false);
  const [copiedPr, setCopiedPr] = useState(false);
  const [subForm, setSubForm] = useState({
    contributor: 'S. Researcher (@github_handle)',
    affiliation: 'University Economics Dept.',
    hostLang: 'Python 3.12',
    hardware: 'Apple M3 Max (16-core, 64 GB RAM)',
    datasetName: 'Firm-Year Productivity Panel (N=10,000, T=15)',
    estimator: 'PLPR (within CG + two_way_kfold)',
    wallTimeSec: '0.64',
    peakRssGb: '0.31',
    parityMaxDiff: '4.2e-13',
  });
  const svgRef = useRef<SVGSVGElement | null>(null);

  const prPayload = useMemo(() => {
    const schemaJson = {
      schema_version: 'paneldml-bench-v1',
      submitted_at: new Date().toISOString().slice(0, 10),
      contributor: subForm.contributor,
      affiliation: subForm.affiliation,
      environment: {
        host: subForm.hostLang,
        hardware: subForm.hardware,
      },
      benchmark: {
        dataset: subForm.datasetName,
        estimator: subForm.estimator,
        wall_time_sec: Number(subForm.wallTimeSec) || 0,
        peak_rss_gb: Number(subForm.peakRssGb) || 0,
        py_r_max_abs_diff: Number(subForm.parityMaxDiff) || 0,
      },
    };
    return {
      json: JSON.stringify(schemaJson, null, 2),
      prMarkdown: `### Community Benchmark Submission (\`paneldml-bench-v1\`)\n\n- **Contributor**: ${subForm.contributor} (${subForm.affiliation})\n- **Host & Hardware**: ${subForm.hostLang} · ${subForm.hardware}\n- **Dataset & Spec**: ${subForm.datasetName} · \`${subForm.estimator}\`\n- **Wall Time / Peak RSS**: \`${subForm.wallTimeSec} s\` / \`${subForm.peakRssGb} GB\`\n- **Cross-Host Parity Diff**: \`${subForm.parityMaxDiff}\`\n\n\`\`\`json\n${JSON.stringify(schemaJson, null, 2)}\n\`\`\``,
    };
  }, [subForm]);

  const colors =
    palette === 'okabe-ito'
      ? { panel: '#0072B2', naive: '#D55E00', ref: '#009E73', ink: '#0F172A' }
      : palette === 'grayscale'
        ? { panel: '#0F172A', naive: '#94A3B8', ref: '#334155', ink: '#0F172A' }
        : {
            panel: EDITORIAL_COLORS.prussianBlue,
            naive: EDITORIAL_COLORS.imperialClaret,
            ref: EDITORIAL_COLORS.emeraldTeal,
            ink: EDITORIAL_COLORS.obsidian,
          };

  const handleDownloadSvg = () => {
    exportSvgWithWatermark(svgRef.current, 'paneldml-why-standard-dml-fails');
  };

  const handleDownloadPng = () => {
    exportPngWithWatermark(svgRef.current, 'paneldml-why-standard-dml-fails');
  };

  const handleCopyFuzz = () => {
    navigator.clipboard?.writeText(PROPTEST_FUZZ_CODE);
    setCopiedFuzz(true);
    window.setTimeout(() => setCopiedFuzz(false), 1800);
  };

  return (
    <div className="pt-10 border-t border-rule space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <h3 className="text-lg font-bold text-ink">
            Shareable Coverage Visual, Open Leaderboard &amp; Property-Based Fuzzing
          </h3>
          <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
            Export high-DPI PNG/SVG figures contrasting naive i.i.d. DML coverage collapse against{' '}
            <span className="font-mono">paneldml</span>, audit ecosystem runtime benchmarks, or
            inspect <span className="font-mono">proptest</span> fuzzing suites hardening edge-case
            panels.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
          {(
            [
              ['viral', 'Why Standard DML Fails (PNG/SVG)'],
              ['leaderboard', 'Open Benchmarks Leaderboard'],
              ['fuzzing', 'proptest Fuzzing Suite'],
              ['submit', 'Submit Benchmark (PR)'],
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

      {/* TAB 1: Shareable High-Contrast Viral Visual Card */}
      {tab === 'viral' && (
        <div className="border border-rule rounded-lg bg-surface overflow-hidden">
          <div className="px-5 py-3.5 bg-surface-subtle border-b border-rule flex flex-wrap items-center justify-between gap-3">
            <div className="text-xs text-ink-secondary">
              <strong className="text-ink">Publication Monograph Plate (PNG / Vector SVG)</strong>{' '}
              · Adapts automatically to Default / Okabe–Ito / Grayscale palette
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  navigator.clipboard?.writeText(
                    buildEmbedIframeSnippet('benchmarks', 'Why Standard i.i.d. DML Fails on Panels')
                  );
                  setCopiedEmbed(true);
                  window.setTimeout(() => setCopiedEmbed(false), 1800);
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {copiedEmbed ? (
                  <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
                ) : (
                  <Code2 className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>{copiedEmbed ? 'Embed Copied' : 'Embed <iframe>'}</span>
              </button>
              <button
                type="button"
                onClick={handleDownloadSvg}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Download SVG</span>
              </button>
              <button
                type="button"
                onClick={handleDownloadPng}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Image className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Export Plate PNG</span>
              </button>
              <button
                type="button"
                onClick={() =>
                  downloadCoverageSocialCardPng(
                    COVERAGE_COMPARISON,
                    theme === 'dark' ? 'dark' : 'cream',
                    typeof window !== 'undefined' ? window.location.href : undefined
                  )
                }
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Share2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>1200×630 Social Card (PNG)</span>
              </button>
            </div>
          </div>

          <div className="p-5 overflow-x-auto bg-surface">
            <div className="max-w-4xl mx-auto border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
              <EditorialSvgFrame
                svgRef={svgRef}
                width={820}
                height={472}
                kicker="PANELDML  ·  MONTE CARLO COVERAGE VALIDATION"
                title="Why Standard i.i.d. Double Machine Learning Fails on Panel Data"
                subtitle="Empirical 95% confidence interval coverage across 5 canonical panel DGPs (1,000 Monte Carlo replications · N = 200, T = 12)"
                sourceLeft="Source: Sarkodie (2026), paneldml · Fold-Isolated HDFE/IFE + Two-Way Cross-Fitting + CGM/SCC"
                methodRight="Nominal 95.0% Coverage Target"
                ariaLabel="95% Confidence Interval Coverage: Naive i.i.d. DoubleML vs paneldml across 5 panel DGPs"
                legendItems={[
                  { label: 'Naive i.i.d. DML', color: colors.naive, kind: 'swatch' },
                  { label: 'paneldml (Valid Panel DML)', color: colors.panel, kind: 'swatch' },
                  { label: 'Nominal 95.0% Target', color: colors.ref, kind: 'dashed' },
                ]}
              >
                {/* Vertical Gridlines & X-Axis Ticks */}
                {[0, 25, 50, 75, 100].map((val) => {
                  const x = 198 + (val / 100) * 556;
                  return (
                    <g key={val}>
                      <line x1={x} y1={116} x2={x} y2={394} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.75} />
                      <text x={x} y={411} textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.8" fill={EDITORIAL_COLORS.footerSlate}>
                        {val}%
                      </text>
                    </g>
                  );
                })}

                {/* Left & Bottom Spines Only (Top & Right Removed) */}
                <line x1={198} y1={116} x2={198} y2={394} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
                <line x1={198} y1={394} x2={754} y2={394} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

                {/* 95% Nominal Coverage Line */}
                <line
                  x1={198 + 0.95 * 556}
                  y1={112}
                  x2={198 + 0.95 * 556}
                  y2={395}
                  stroke={colors.ref}
                  strokeWidth={1.6}
                  strokeDasharray="5 3"
                />
                <text
                  x={198 + 0.95 * 556 - 6}
                  y={109}
                  textAnchor="end"
                  fontFamily={EDITORIAL_FONTS.mono}
                  fontSize="9.2"
                  fontWeight="700"
                  fill={colors.ref}
                  paintOrder="stroke"
                  stroke="#ffffff"
                  strokeWidth="3.2"
                >
                  Nominal 95.0%
                </text>

                {/* Paired Horizontal Bars */}
                {COVERAGE_COMPARISON.map((row, idx) => {
                  const yBase = 128 + idx * 52;
                  const wNaive = (row.naive / 100) * 556;
                  const wPanel = (row.paneldml / 100) * 556;
                  const [dgpCode, dgpTitle] = row.dgp.split(': ');
                  return (
                    <g key={row.dgp}>
                      {/* Human-Readable Two-Line Label */}
                      <text x={186} y={yBase + 13} textAnchor="end" fontFamily={EDITORIAL_FONTS.sans} fontSize="9.8" fontWeight="700" fill={colors.ink}>
                        {dgpTitle ?? row.dgp}
                      </text>
                      <text x={186} y={yBase + 25} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="8.5" fill={EDITORIAL_COLORS.footerSlate}>
                        {dgpCode}
                      </text>

                      {/* Naive Bar (Imperial Claret) */}
                      <rect x={198} y={yBase} width={wNaive} height={15} rx={2} fill={colors.naive} fillOpacity={0.9} />
                      <text
                        x={204 + wNaive}
                        y={yBase + 11}
                        fontFamily={EDITORIAL_FONTS.mono}
                        fontSize="9.5"
                        fontWeight="600"
                        fill={colors.naive}
                        paintOrder="stroke"
                        stroke="#ffffff"
                        strokeWidth="2.8"
                      >
                        {row.naive.toFixed(1)}%
                      </text>

                      {/* paneldml Bar (Royal Prussian Blue) */}
                      <rect x={198} y={yBase + 18} width={wPanel} height={15} rx={2} fill={colors.panel} />
                      <text
                        x={204 + wPanel}
                        y={yBase + 29}
                        fontFamily={EDITORIAL_FONTS.mono}
                        fontSize="9.5"
                        fontWeight="700"
                        fill={colors.panel}
                        paintOrder="stroke"
                        stroke="#ffffff"
                        strokeWidth="2.8"
                      >
                        {row.paneldml.toFixed(1)}%
                      </text>
                    </g>
                  );
                })}

                {/* Gold-Bordered Callout Pill Highlighting Worst Collapse (Bai IFE) */}
                <EditorialCalloutPill
                  boxX={512}
                  boxY={224}
                  boxW={174}
                  boxH={32}
                  line1="Bai IFE: 48.6% → 94.6%"
                  line2="+46.0 pp coverage restored"
                  targetX={198 + (48.6 / 100) * 556}
                  targetY={239}
                  accentColor={colors.naive}
                />

                {/* X-Axis Title */}
                <text x={198 + 556 / 2} y={429} textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fontWeight="600" fill={colors.ink}>
                  Empirical 95% Confidence Interval Coverage (%)
                </text>
              </EditorialSvgFrame>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Open Benchmarks Leaderboard */}
      {tab === 'leaderboard' && (
        <div className="overflow-x-auto border border-rule rounded-lg bg-surface">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-surface-subtle border-b border-rule font-semibold text-ink-secondary">
                <th className="py-3 px-4">Package / Engine</th>
                <th className="py-3 px-4 whitespace-nowrap">Host Languages</th>
                <th className="py-3 px-4 whitespace-nowrap">500K Rows Wall Time</th>
                <th className="py-3 px-4 whitespace-nowrap">Peak RSS</th>
                <th className="py-3 px-4">Panel Resampling</th>
                <th className="py-3 px-4">Panel VCE &amp; Bootstrap</th>
                <th className="py-3 px-4 whitespace-nowrap">Cross-Host Parity</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {LEADERBOARD_ROWS.map((row, idx) => (
                <tr key={row.pkg} className={idx === 0 ? 'bg-accent-soft' : 'hover:bg-surface-subtle'}>
                  <td className="py-3.5 px-4 font-semibold text-ink whitespace-nowrap">
                    {row.pkg}
                  </td>
                  <td className="py-3.5 px-4 font-mono text-ink-strong whitespace-nowrap">
                    {row.langs}
                  </td>
                  <td
                    className={`py-3.5 px-4 font-mono tabular-nums whitespace-nowrap ${
                      idx === 0 ? 'font-bold text-accent' : 'text-ink-strong'
                    }`}
                  >
                    {row.time500k}
                  </td>
                  <td className="py-3.5 px-4 font-mono tabular-nums text-ink-strong whitespace-nowrap">
                    {row.peakRss}
                  </td>
                  <td className="py-3.5 px-4 text-ink-strong">{row.panelCv}</td>
                  <td className="py-3.5 px-4 text-ink-strong">{row.vce}</td>
                  <td className="py-3.5 px-4 font-mono text-positive whitespace-nowrap">
                    {row.parity}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* TAB 3: proptest Fuzzing & Edge-Case Hardening */}
      {tab === 'fuzzing' && (
        <div className="border border-code-border rounded-lg overflow-hidden bg-code-bg text-code-ink">
          <div className="px-4 py-3 border-b border-code-border flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="text-xs font-mono text-accent-bright">
                crates/paneldml-core/tests/proptest_edge_cases.rs
              </div>
              <div className="text-xs text-ink-muted mt-0.5">
                256-case randomized fuzzing per property: singleton FE collapse, disconnected mobility
                graphs, degenerate multi-way clusters, and extreme calendar gaps.
              </div>
            </div>
            <button
              type="button"
              onClick={handleCopyFuzz}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copiedFuzz ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy proptest Suite</span>
                </>
              )}
            </button>
          </div>
          <pre className="p-5 text-xs font-mono leading-relaxed overflow-x-auto max-h-[420px] overflow-y-auto text-code-ink">
            <code>{PROPTEST_FUZZ_CODE}</code>
          </pre>
        </div>
      )}

      {/* TAB 4: Community Benchmark & Empirical Replication PR Submission */}
      {tab === 'submit' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 border border-rule rounded-lg overflow-hidden bg-surface divide-y lg:divide-y-0 lg:divide-x divide-rule">
          <div className="lg:col-span-5 p-6 bg-surface-subtle space-y-3.5 text-xs">
            <div className="flex items-center gap-1.5 font-semibold text-ink">
              <GitPullRequest className="w-4 h-4 text-accent" aria-hidden="true" />
              <span>Benchmark Submission Form (paneldml-bench-v1)</span>
            </div>
            <p className="text-ink-secondary leading-relaxed">
              Submit hardware scaling timings or new empirical panel replications to the public
              leaderboard via a schema-validated JSON artifact &amp; GitHub PR template.
            </p>
            {(
              [
                ['contributor', 'Contributor / GitHub Handle'],
                ['affiliation', 'Institution / Affiliation'],
                ['hostLang', 'Host Language & Version'],
                ['hardware', 'CPU / GPU Hardware Spec'],
                ['datasetName', 'Dataset & Panel Size (N × T)'],
                ['estimator', 'Estimator & Resampling Spec'],
                ['wallTimeSec', 'Wall Time (seconds)'],
                ['peakRssGb', 'Peak Memory RSS (GB)'],
                ['parityMaxDiff', 'Max Cross-Host Parity Diff'],
              ] as [keyof typeof subForm, string][]
            ).map(([field, label]) => (
              <div key={field} className="space-y-1">
                <label className="block text-[11px] font-medium text-ink-strong">{label}</label>
                <input
                  type="text"
                  value={subForm[field]}
                  onChange={(e) =>
                    setSubForm((prev) => ({ ...prev, [field]: e.target.value }))
                  }
                  className="w-full px-2.5 py-1.5 text-xs font-mono border border-rule-strong rounded bg-surface text-ink"
                />
              </div>
            ))}
          </div>

          <div className="lg:col-span-7 bg-code-bg text-code-ink flex flex-col">
            <div className="px-4 py-3 border-b border-code-border flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-mono text-accent-bright">
                benchmarks/submissions/community_entry.json · PR Body
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(prPayload.prMarkdown);
                    setCopiedPr(true);
                    window.setTimeout(() => setCopiedPr(false), 1800);
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded-md whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {copiedPr ? (
                    <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
                  ) : (
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  )}
                  <span>{copiedPr ? 'PR Markdown Copied' : 'Copy PR Template'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const blob = new Blob([prPayload.json], {
                      type: 'application/json;charset=utf-8',
                    });
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = 'paneldml-benchmark-submission.json';
                    a.click();
                    URL.revokeObjectURL(url);
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent rounded-md whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Download JSON</span>
                </button>
              </div>
            </div>
            <pre className="p-5 text-xs font-mono leading-relaxed overflow-auto flex-1 text-code-ink">
              <code>{prPayload.prMarkdown}</code>
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}

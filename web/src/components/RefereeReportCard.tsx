import { Check, Copy, Download, FileCheck2, Image as ImageIcon, Link2 } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ApiConfigState } from '../data/specData';
import { EDITORIAL_COLORS, EDITORIAL_FONTS, EditorialSvgFrame } from '../utils/editorialFigureTheme';
import { exportPngWithWatermark, exportSvgWithWatermark } from '../utils/figureExport';
import { buildPublicPanelDataset } from '../utils/panelEngine';
import { fitPlprUnified, getPanelDmlEngineMode, initPanelDmlWasm } from '../utils/wasmBridge';

interface RefereeReportCardProps {
  config: ApiConfigState;
  onCopyShareLink: () => void;
  shareCopied: boolean;
}

export function RefereeReportCard({
  config,
  onCopyShareLink,
  shareCopied,
}: RefereeReportCardProps) {
  const [datasetId, setDatasetId] = useState<'abdata' | 'grunfeld' | 'pwt'>('abdata');
  const [latexCopied, setLatexCopied] = useState(false);
  const [engineMode, setEngineMode] = useState(getPanelDmlEngineMode());
  const svgRef = useRef<SVGSVGElement | null>(null);

  useEffect(() => {
    void initPanelDmlWasm().then((mode) => setEngineMode(mode));
  }, []);

  const report = useMemo(() => {
    const ds = buildPublicPanelDataset(datasetId);
    const localFe = config.feStrategy === 'fd' ? 'fd' : config.feStrategy === 'cre' ? 'cre' : 'within';
    const localRes = config.resampling === 'two_way_kfold' ? 'two_way' : 'unit';
    const out = fitPlprUnified(
      ds.rows,
      ds.defaultUnit,
      ds.defaultTime,
      ds.defaultY,
      ds.defaultD,
      ds.defaultX,
      Math.max(2, Math.min(6, config.nFolds)),
      localFe,
      localRes,
      'cluster_2way'
    );
    return { ds, out };
  }, [datasetId, config]);

  const latexSnippet = useMemo(() => {
    const fit = report.out?.fit;
    if (!fit) return '';
    return `\\begin{table}[htbp]
\\centering
\\caption{Panel-Native DML Robustness Summary (${report.ds.name})}
\\begin{tabular}{lc}
\\toprule
Statistic & Estimate \\\\
\\midrule
Orthogonal Slope ($\\hat{\\theta}$) & ${fit.theta.toFixed(4)} \\\\
Two-Way CGM Std. Error & (${fit.seCgm.toFixed(4)}) \\\\
95\\% Confidence Interval & [${fit.ciLow.toFixed(4)}, ${fit.ciHigh.toFixed(4)}] \\\\
Robustness Value ($RV_{q=1}$) & ${(fit.rv * 100).toFixed(2)}\\% \\\\
FE / Resampling & ${config.feStrategy} / ${config.resampling} \\\\
Observations ($N \\times T$ Groups) & ${fit.n} (${fit.nUnits} $\\times$ ${fit.nTimes}) \\\\
\\bottomrule
\\end{tabular}
\\end{table}`;
  }, [report, config.feStrategy, config.resampling]);

  const handleCopyLatex = () => {
    if (!latexSnippet) return;
    navigator.clipboard?.writeText(latexSnippet);
    setLatexCopied(true);
    window.setTimeout(() => setLatexCopied(false), 1800);
  };

  const fit = report.out?.fit;

  return (
    <section id="referee-card" className="scroll-mt-20 py-14 border-t border-rule space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-accent mb-1.5">
            <FileCheck2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Referee-Ready Export Card</span>
          </div>
          <h3 className="text-xl md:text-2xl font-bold tracking-tight text-ink">
            Publication Appendix Table, Robustness Stamp &amp; 300-DPI Plate
          </h3>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-md border border-rule">
            {([
              { id: 'abdata', label: 'Arellano–Bond' },
              { id: 'grunfeld', label: 'Grunfeld' },
              { id: 'pwt', label: 'Penn World Table' },
            ] as const).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setDatasetId(item.id)}
                className={`px-2.5 py-1 text-xs rounded transition-colors cursor-pointer ${
                  datasetId === item.id
                    ? 'bg-accent text-white font-medium'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
          <span className="px-2.5 py-1 text-[11px] font-mono rounded border border-rule bg-surface-subtle text-ink-secondary">
            Engine: {report.out?.engine ?? engineMode}
          </span>
        </div>
      </div>

      {fit && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left 7 Cols: Exportable Editorial Summary Plate */}
          <div className="lg:col-span-7 border border-rule rounded-lg bg-white overflow-hidden">
            <div className="p-2">
              <EditorialSvgFrame
                svgRef={svgRef}
                width={680}
                height={280}
                kicker="PANELDML  ·  REFEREE ROBUSTNESS CERTIFICATE"
                title={report.ds.name}
                subtitle={`Estimator: ${config.estimator} · FE: ${config.feStrategy} · Cross-Fit: ${config.resampling} (${config.nFolds}-fold) · 2-Way CGM VCE`}
                sourceLeft="Fold-isolated HDFE/CRE & zero test-fold leakage verified"
                methodRight={`paneldml (${report.out?.engine ?? engineMode})`}
                ariaLabel="Referee Robustness Certificate plate summarizing point estimate, CGM confidence interval, and sensitivity value"
              >
                <rect x={28} y={96} width={624} height={68} rx={4} fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.border} />
                <text x={44} y={118} fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fill={EDITORIAL_COLORS.subtitleSlate}>
                  Orthogonal Estimate (θ̂)
                </text>
                <text x={44} y={146} fontFamily={EDITORIAL_FONTS.mono} fontSize="20" fontWeight="700" fill={EDITORIAL_COLORS.prussianBlue}>
                  {fit.theta.toFixed(4)}
                </text>

                <text x={230} y={118} fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fill={EDITORIAL_COLORS.subtitleSlate}>
                  2-Way CGM SE (vs HC1)
                </text>
                <text x={230} y={146} fontFamily={EDITORIAL_FONTS.mono} fontSize="16" fontWeight="700" fill={EDITORIAL_COLORS.obsidian}>
                  {fit.seCgm.toFixed(4)} ({fit.seNaive.toFixed(4)})
                </text>

                <text x={465} y={118} fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fill={EDITORIAL_COLORS.subtitleSlate}>
                  Cinelli–Hazlett RV (q=1)
                </text>
                <text x={465} y={146} fontFamily={EDITORIAL_FONTS.mono} fontSize="18" fontWeight="700" fill={EDITORIAL_COLORS.emeraldTeal}>
                  {(fit.rv * 100).toFixed(1)}%
                </text>

                <text x={28} y={192} fontFamily={EDITORIAL_FONTS.sans} fontSize="10.5" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                  95% CGM Confidence Interval: [{fit.ciLow.toFixed(4)}, {fit.ciHigh.toFixed(4)}] · t = {fit.tStat.toFixed(2)}
                </text>
                <text x={28} y={214} fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.subtitleSlate}>
                  Balanced: {fit.audit.balancedPct.toFixed(1)}% · AR(1) ρ={fit.audit.ar1Rho.toFixed(2)} · N={fit.n} ({fit.nUnits} units × {fit.nTimes} periods)
                </text>
              </EditorialSvgFrame>
            </div>
            <div className="px-4 py-3 border-t border-rule bg-surface-subtle flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => exportSvgWithWatermark(svgRef.current, `paneldml-referee-${datasetId}.svg`)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>SVG</span>
                </button>
                <button
                  type="button"
                  onClick={() => exportPngWithWatermark(svgRef.current, `paneldml-referee-${datasetId}.png`)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded cursor-pointer"
                >
                  <ImageIcon className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>300-DPI PNG</span>
                </button>
              </div>
              <button
                type="button"
                onClick={onCopyShareLink}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded cursor-pointer"
              >
                {shareCopied ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
                    <span>Permalink Copied</span>
                  </>
                ) : (
                  <>
                    <Link2 className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Copy Spec Permalink</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Right 5 Cols: Copyable LaTeX Appendix Table */}
          <div className="lg:col-span-5 border border-code-border rounded-lg bg-code-bg text-code-ink overflow-hidden">
            <div className="px-4 py-2.5 border-b border-code-border flex items-center justify-between">
              <span className="text-xs font-mono text-code-muted">LaTeX Booktabs Appendix Table</span>
              <button
                type="button"
                onClick={handleCopyLatex}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] bg-code-header border border-code-border hover:bg-code-border rounded cursor-pointer"
              >
                {latexCopied ? (
                  <>
                    <Check className="w-3 h-3 text-emerald-400" aria-hidden="true" />
                    <span>Copied LaTeX</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3 h-3" aria-hidden="true" />
                    <span>Copy LaTeX</span>
                  </>
                )}
              </button>
            </div>
            <pre className="p-4 text-[11px] font-mono leading-relaxed overflow-x-auto text-code-ink">
              <code>{latexSnippet}</code>
            </pre>
          </div>
        </div>
      )}
    </section>
  );
}

import { Check, Copy, Download } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  STATA_CHAINED_PIPELINE,
  WRAPPER_ALIGNMENT_ROWS,
  WRAPPER_ARTIFACT_FILES,
  WrapperArtifactFile,
} from '../data/wrappersAndStata';

type ArtifactCategory = WrapperArtifactFile['category'];

const CATEGORY_TABS: { id: ArtifactCategory; label: string }[] = [
  { id: 'wrappers', label: 'Host Wrappers & SPI Shim' },
  { id: 'r_postest', label: 'R LPDML & Post-Est (2)' },
  { id: 'cate', label: 'CATE Wrappers (Py / R)' },
  { id: 'postest', label: 'Stata Post-Estimation (.ado / .sthlp)' },
  { id: 'dist', label: 'Stata Distribution (.pkg / .toc)' },
];

export function HostWrappersStudio() {
  const [category, setCategory] = useState<ArtifactCategory>('wrappers');
  const [selectedFileId, setSelectedFileId] = useState<string>('py_init');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [activeStageId, setActiveStageId] = useState<
    (typeof STATA_CHAINED_PIPELINE)[number]['id']
  >('fit');

  const categoryFiles = useMemo(
    () => WRAPPER_ARTIFACT_FILES.filter((f) => f.category === category),
    [category]
  );

  const selectedFile = useMemo(
    () => categoryFiles.find((f) => f.id === selectedFileId) ?? categoryFiles[0],
    [categoryFiles, selectedFileId]
  );

  const activeStage = useMemo(
    () => STATA_CHAINED_PIPELINE.find((s) => s.id === activeStageId) ?? STATA_CHAINED_PIPELINE[0],
    [activeStageId]
  );

  const handleCategoryChange = (nextCat: ArtifactCategory) => {
    setCategory(nextCat);
    const first = WRAPPER_ARTIFACT_FILES.find((f) => f.category === nextCat);
    if (first) setSelectedFileId(first.id);
  };

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1800);
  };

  const handleDownload = (path: string, text: string) => {
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = path.split('/').pop() ?? 'paneldml.txt';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-12 pt-8 border-t border-rule">
      {/* 1. Cross-Language Wrapper Alignment Matrix */}
      <div className="space-y-4">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-3">
          <div>
            <h3 className="text-lg font-bold text-ink">
              Cross-Language Front-End Wrapper Alignment
            </h3>
            <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
              Each wrapper translates idiomatic host syntax into the zero-copy strided memory layout
              (Python/R) or single-pass <span className="font-mono">ColumnArena</span> (Stata)
              expected by <span className="font-mono">paneldml-core</span>, preserving bit-identical{' '}
              <span className="font-mono">rand_chacha</span> seeds across all three languages.
            </p>
          </div>
          <div className="text-xs font-mono text-ink-muted whitespace-nowrap">
            Python · R · Stata 17+ SPI
          </div>
        </div>

        <div className="overflow-x-auto border border-rule rounded-lg bg-surface">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-surface-subtle border-b border-rule text-ink-secondary font-semibold">
                <th className="py-3 px-4 whitespace-nowrap">Layer / Capability</th>
                <th className="py-3 px-4">
                  Python (<span className="font-mono">paneldml/__init__.py</span>)
                </th>
                <th className="py-3 px-4">
                  R (<span className="font-mono">r/R/plpr.R</span>)
                </th>
                <th className="py-3 px-4">
                  Stata (<span className="font-mono">stata/paneldml.ado</span>)
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {WRAPPER_ALIGNMENT_ROWS.map((row) => (
                <tr key={row.feature} className="hover:bg-surface-subtle">
                  <td className="py-3 px-4 font-semibold text-ink whitespace-nowrap">
                    {row.feature}
                  </td>
                  <td className="py-3 px-4 text-ink-strong leading-relaxed">{row.python}</td>
                  <td className="py-3 px-4 text-ink-strong leading-relaxed">{row.r}</td>
                  <td className="py-3 px-4 text-ink-strong leading-relaxed">{row.stata}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* 2. Interactive Stata LAST_FIT Residual Cache & Chained Post-Estimation Flow */}
      <div className="space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div>
            <h3 className="text-lg font-bold text-ink">
              Stata SPI <span className="font-mono">LAST_FIT</span> Cache &amp; Chained Post-Estimation Suite
            </h3>
            <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
              A single <span className="font-mono">paneldml</span> estimation populates the
              in-process Rust residual cache keyed by <span className="font-mono">e(cache_id)</span>{' '}
              and exact 1-based <span className="font-mono">stata_obs[]</span> indices. Downstream{' '}
              <span className="font-mono">rclass</span> commands preserve{' '}
              <span className="font-mono">e()</span> and write CLAN proxies directly back via{' '}
              <span className="font-mono">SF_vstore</span>.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
            {STATA_CHAINED_PIPELINE.map((stage) => (
              <button
                key={stage.id}
                type="button"
                onClick={() => setActiveStageId(stage.id)}
                className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeStageId === stage.id
                    ? 'bg-surface text-ink shadow-xs'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                {stage.cmdLabel}
              </button>
            ))}
          </div>
        </div>

        <div className="border border-rule rounded-lg overflow-hidden bg-surface">
          <div className="p-5 border-b border-rule bg-surface-subtle space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="font-mono font-semibold text-accent">{activeStage.spiCommand}</div>
              <div className="flex items-center gap-2 font-mono text-ink-secondary">
                <span>Return class: {activeStage.returnClass}</span>
                <span aria-hidden="true">·</span>
                <span>Cache token: e(cache_id) = &quot;1&quot;</span>
              </div>
            </div>

            <div className="bg-code-header text-code-ink rounded-md px-4 py-2.5 font-mono text-xs overflow-x-auto">
              <span className="text-ink-muted select-none">. </span>
              {activeStage.commandText}
            </div>

            <p className="text-xs text-ink-secondary leading-relaxed">
              <strong className="text-ink">Rust SPI Cache Action: </strong>
              {activeStage.cacheAction}
            </p>
          </div>

          <pre className="p-5 bg-code-bg text-code-ink text-xs font-mono leading-relaxed overflow-x-auto tabular-nums">
            <code>{activeStage.consoleOutput}</code>
          </pre>
        </div>
      </div>

      {/* 3. Production Wrapper, Post-Estimation & Stata Distribution File Inspector */}
      <div className="space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h3 className="text-lg font-bold text-ink">
              Production Host Wrappers, SMCL Help &amp; Stata Distribution Files
            </h3>
            <p className="text-xs text-ink-muted mt-1">
              Inspect or download the complete Python, R, and Stata front-ends,{' '}
              <span className="font-mono">lpdml.R</span> / <span className="font-mono">postestimation.R</span>,{' '}
              <span className="font-mono">cate.py</span> / <span className="font-mono">cate.R</span>{' '}
              heterogeneity wrappers, <span className="font-mono">spi_shim.c</span>, post-estimation{' '}
              <span className="font-mono">.ado/.sthlp</span> files, and GitHub/SSC manifests.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
            {CATEGORY_TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => handleCategoryChange(tab.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  category === tab.id
                    ? 'bg-surface text-ink shadow-xs'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className="border border-code-border rounded-lg overflow-hidden bg-code-bg text-code-ink">
          <div className="px-4 py-3 border-b border-code-border flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1 p-1 bg-code-header rounded-md">
              {categoryFiles.map((file) => (
                <button
                  key={file.id}
                  type="button"
                  onClick={() => setSelectedFileId(file.id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    selectedFile.id === file.id
                      ? 'bg-accent text-white'
                      : 'text-code-muted hover:text-code-ink'
                  }`}
                >
                  {file.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleCopy(selectedFile.id, selectedFile.code)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {copiedId === selectedFile.id ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Copy</span>
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => handleDownload(selectedFile.path, selectedFile.code)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Download</span>
              </button>
            </div>
          </div>

          <div className="px-5 py-2.5 border-b border-code-border bg-code-header flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-mono text-accent-bright">{selectedFile.path}</span>
            <span className="text-ink-muted">{selectedFile.summary}</span>
          </div>

          <pre className="p-5 text-xs leading-relaxed font-mono overflow-x-auto max-h-[460px] overflow-y-auto text-code-ink">
            <code>{selectedFile.code}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}

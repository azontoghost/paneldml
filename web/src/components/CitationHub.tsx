import { Check, Copy, Download } from 'lucide-react';
import { useState } from 'react';

export const PANELDML_BIBTEX = `@article{paneldml2026jss,
  title   = {{\\pkg{paneldml}}: Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects and Multi-Way Inference in {\\proglang{Python}}, {\\proglang{R}}, and {\\proglang{Stata}}},
  author  = {Sarkodie, Samuel Asumadu},
  journal = {Journal of Statistical Software},
  year    = {2026},
  note    = {Pure-Rust faer core; Python (PyO3), R (extendr), and Stata SPI bindings},
  url     = {https://github.com/azontoghost/paneldml}
}`;

const APA_CITATION =
  'Sarkodie, S. A. (2026). paneldml: Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects and Multi-Way Inference in Python, R, and Stata. Journal of Statistical Software (Manuscript Blueprint & Replication Suite). https://github.com/azontoghost/paneldml';

const JSS_INLINE_CITATION =
  'Sarkodie SA (2026). "paneldml: Panel-Native Double/Debiased Machine Learning with High-Dimensional Fixed Effects and Multi-Way Inference in Python, R, and Stata." Journal of Statistical Software.';

type CiteFormat = 'bibtex' | 'apa' | 'jss';

export function CitationHub() {
  const [format, setFormat] = useState<CiteFormat>('bibtex');
  const [copied, setCopied] = useState(false);

  const activeText =
    format === 'bibtex' ? PANELDML_BIBTEX : format === 'apa' ? APA_CITATION : JSS_INLINE_CITATION;

  const handleCopy = () => {
    navigator.clipboard?.writeText(activeText);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const handleDownloadBib = () => {
    const blob = new Blob([PANELDML_BIBTEX], { type: 'application/x-bibtex;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'paneldml.bib';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="pt-8 border-t border-rule space-y-5">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h3 className="text-lg font-bold text-ink">
            Citation Hub, BibTeX &amp; Reproducibility Ledger
          </h3>
          <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
            Copy ready-to-cite <span className="font-mono">CITATION.bib</span>, APA, or JSS
            bibliography entries and verify distribution targets across PyPI, CRAN, and SSC/GitHub.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-lg">
            {(
              [
                ['bibtex', 'BibTeX (.bib)'],
                ['apa', 'APA 7th'],
                ['jss', 'JSS Style'],
              ] as [CiteFormat, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setFormat(id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  format === id
                    ? 'bg-surface text-ink shadow-xs'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Copy Citation</span>
              </>
            )}
          </button>
          <button
            type="button"
            onClick={handleDownloadBib}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>CITATION.bib</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <pre className="lg:col-span-8 p-5 text-xs font-mono bg-code-bg text-code-ink rounded-lg border border-code-border overflow-x-auto leading-relaxed whitespace-pre-wrap">
          <code>{activeText}</code>
        </pre>

        <div className="lg:col-span-4 border border-rule rounded-lg bg-surface-subtle p-5 flex flex-col justify-between space-y-3 text-xs">
          <div className="font-semibold text-ink">Distribution &amp; Parity Readiness</div>
          <dl className="space-y-2.5">
            <div className="flex justify-between gap-3 pb-2 border-b border-rule">
              <dt className="text-ink-muted">PyPI Release</dt>
              <dd className="font-mono font-semibold text-ink">abi3-py39 · OIDC</dd>
            </div>
            <div className="flex justify-between gap-3 pb-2 border-b border-rule">
              <dt className="text-ink-muted">CRAN Compliance</dt>
              <dd className="font-mono font-semibold text-ink">Offline vendor.tar.xz</dd>
            </div>
            <div className="flex justify-between gap-3 pb-2 border-b border-rule">
              <dt className="text-ink-muted">Stata Distribution</dt>
              <dd className="font-mono font-semibold text-ink">4-OS .plugin + SSC</dd>
            </div>
            <div className="flex justify-between gap-3">
              <dt className="text-ink-muted">Parity Assertion</dt>
              <dd className="font-mono font-semibold text-positive tabular-nums">
                11 metrics &le; 1e-10
              </dd>
            </div>
          </dl>
        </div>
      </div>
    </div>
  );
}

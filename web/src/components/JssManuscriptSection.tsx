import { Check, Copy, Download, ExternalLink } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  buildJssLatexTemplate,
  COURSE_SYLLABUS_PACK,
  JSS_ECOSYSTEM_ROWS,
  JSS_NOTATION_ROWS,
  JSS_PAPER_BIBTEX,
  JSS_REFEREE_CHECKLIST,
  JSS_REPLICATION_MAKEFILE,
  JSS_SECTIONS,
  JSS_SYNCED_MODELS,
  PANELDML_CITATION_CFF,
  PROOF_TO_CODE_TRACE,
} from '../data/jssManuscript';
import { CitationHub } from './CitationHub';
import { CommunityAndReplicationHub } from './CommunityAndReplicationHub';
import { MathTex } from './MathTex';

type JssTab = 'outline' | 'notation' | 'ecosystem' | 'latex_rep';
type CodeArtifactTab = 'latex' | 'bibtex' | 'makefile' | 'cff' | 'syllabus';

function openInOverleaf(texContent: string) {
  const form = document.createElement('form');
  form.method = 'POST';
  form.action = 'https://www.overleaf.com/docs';
  form.target = '_blank';
  const input = document.createElement('input');
  input.type = 'hidden';
  input.name = 'snip';
  input.value = texContent;
  form.appendChild(input);
  document.body.appendChild(form);
  form.submit();
  document.body.removeChild(form);
}

export function JssManuscriptSection() {
  const [activeTab, setActiveTab] = useState<JssTab>('outline');
  const [selectedSectionId, setSelectedSectionId] = useState<string>(JSS_SECTIONS[0].id);
  const [codeArtifact, setCodeArtifact] = useState<CodeArtifactTab>('latex');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [checkedIds, setCheckedIds] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(JSS_REFEREE_CHECKLIST.map((item) => [item.id, item.defaultChecked]))
  );

  const latexSource = useMemo(() => buildJssLatexTemplate(), []);
  const selectedSection =
    JSS_SECTIONS.find((s) => s.id === selectedSectionId) ?? JSS_SECTIONS[0];
  const totalPages = useMemo(
    () => JSS_SECTIONS.reduce((acc, s) => acc + s.pages, 0),
    []
  );
  const completedChecks = useMemo(
    () => Object.values(checkedIds).filter(Boolean).length,
    [checkedIds]
  );

  const toggleCheck = (id: string) => {
    setCheckedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1800);
  };

  const handleDownload = (filename: string, text: string) => {
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const activeSourceCode =
    codeArtifact === 'latex'
      ? latexSource
      : codeArtifact === 'bibtex'
        ? JSS_PAPER_BIBTEX
        : codeArtifact === 'cff'
          ? PANELDML_CITATION_CFF
          : codeArtifact === 'syllabus'
            ? COURSE_SYLLABUS_PACK
            : JSS_REPLICATION_MAKEFILE;
  const activeFilename =
    codeArtifact === 'latex'
      ? 'paneldml_jss.tex'
      : codeArtifact === 'bibtex'
        ? 'paneldml.bib'
        : codeArtifact === 'cff'
          ? 'CITATION.cff'
          : codeArtifact === 'syllabus'
            ? 'paneldml_phd_course_module.md'
            : 'Makefile';

  return (
    <section id="jss-paper" className="scroll-mt-20 py-16 border-t border-rule space-y-10">
      {/* Section Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-medium text-accent tracking-wide mb-2">
            Section 07 · Publication Blueprint &amp; Replication Package
          </p>
          <h2 className="text-2xl md:text-3xl font-bold tracking-tight text-ink text-balance">
            07. Journal of Statistical Software (JSS) Manuscript Blueprint
          </h2>
        </div>
        <p className="text-sm text-ink-secondary max-w-xl leading-relaxed">
          Complete <span className="font-mono text-ink">\documentclass[article]&#123;jss&#125;</span>{' '}
          article architecture (~32–38 pages), collision-free mathematical notation table, mandatory
          ecosystem matrix, two-tier replication bundle, and referee submission audit.
        </p>
      </div>

      {/* Manuscript Metadata Banner (Single-Elevation Clinical Surface) */}
      <div className="border border-rule rounded-lg bg-surface-subtle p-6 space-y-5">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-8 space-y-2">
            <div className="text-xs font-mono text-ink-muted">
              Working Title · Journal of Statistical Software (Article Format · jss.cls / jss.bst)
            </div>
            <h3 className="text-base md:text-lg font-bold text-ink leading-snug">
              <span className="font-mono">paneldml</span>: Panel-Native Double/Debiased Machine
              Learning with High-Dimensional Fixed Effects and Multi-Way Inference in Python, R, and
              Stata
            </h3>
            <p className="text-xs text-ink-secondary leading-relaxed max-w-3xl">
              Introduces the first unified, compiled-core econometrics suite embedding high-dimensional
              additive and interactive fixed effects, leakage-free panel cross-fitting, multi-way
              clustered/HAC inference, and simultaneous wild cluster multiplier bootstraps directly
              into the DML pipeline—delivering bit-identical outputs across Python, R, and Stata
              from a single pure-Rust <span className="font-mono">faer</span> engine.
            </p>
          </div>

          <div className="lg:col-span-4 lg:pl-6 lg:border-l border-rule space-y-2.5 text-xs">
            <div className="flex justify-between gap-4">
              <span className="text-ink-muted">Planned Length</span>
              <span className="font-mono font-semibold text-ink tabular-nums">
                {totalPages} pages (Target 32–38)
              </span>
            </div>
            <div className="flex justify-between gap-4">
              <span className="text-ink-muted">JSS Macros</span>
              <span className="font-mono text-ink-strong">\pkg&#123;&#125; · \proglang&#123;&#125; · \code&#123;&#125;</span>
            </div>
            <div className="flex justify-between gap-4">
              <span className="text-ink-muted">Figures &amp; Tables</span>
              <span className="font-mono text-ink-strong">4 Vector PDFs · 7 Tables</span>
            </div>
            <div className="flex justify-between gap-4">
              <span className="text-ink-muted">Models Synced</span>
              <span className="font-mono font-semibold text-positive tabular-nums">
                {JSS_SYNCED_MODELS.length} (
                {JSS_SYNCED_MODELS.filter((m) => m.tier === 'Core').length} Core +{' '}
                {JSS_SYNCED_MODELS.filter((m) => m.tier === 'Frontier').length} Frontier)
              </span>
            </div>
            <div className="flex justify-between gap-4">
              <span className="text-ink-muted">Referee Readiness</span>
              <span className="font-mono font-semibold text-accent tabular-nums">
                {completedChecks} / {JSS_REFEREE_CHECKLIST.length} Verified
              </span>
            </div>
          </div>
        </div>

        {/* Synchronized Model Registry Strip */}
        <div className="pt-4 border-t border-rule flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span className="font-semibold text-ink-strong">
            Blueprint Synced Models (Sec. 2, Notation &amp; jss.cls):
          </span>
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 font-mono text-ink-strong">
            {JSS_SYNCED_MODELS.map((m, idx) => (
              <span key={m.id}>
                <span className={m.tier === 'Frontier' ? 'text-accent font-semibold' : 'text-ink'}>
                  {m.id}
                </span>
                {idx < JSS_SYNCED_MODELS.length - 1 && (
                  <span className="text-ink-faint ml-2.5" aria-hidden="true">
                    ·
                  </span>
                )}
              </span>
            ))}
          </div>
        </div>

        {/* Proportional Page-Budget Strip across Sections 1–7 */}
        <div className="pt-4 border-t border-rule space-y-2">
          <div className="flex items-center justify-between text-[11px] text-ink-muted font-mono">
            <span>Manuscript Page Allocation (Sections 1–7)</span>
            <span className="tabular-nums">Total: {totalPages} pp. + Appendices A &amp; B</span>
          </div>
          <div className="flex w-full h-3 rounded-xs overflow-hidden bg-surface-muted gap-px">
            {JSS_SECTIONS.map((sec) => {
              const pct = (sec.pages / totalPages) * 100;
              const isSelected = activeTab === 'outline' && selectedSectionId === sec.id;
              return (
                <button
                  key={sec.id}
                  type="button"
                  title={`${sec.number}: ${sec.title} (~${sec.pages} pp.)`}
                  onClick={() => {
                    setActiveTab('outline');
                    setSelectedSectionId(sec.id);
                  }}
                  style={{ width: `${pct}%` }}
                  className={`h-full transition-colors cursor-pointer ${
                    isSelected ? 'bg-accent' : 'bg-rule-strong hover:bg-accent-hover'
                  }`}
                />
              );
            })}
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] font-mono text-ink-secondary tabular-nums">
            {JSS_SECTIONS.map((sec) => (
              <span key={sec.id}>
                S{sec.id.replace('sec', '')}: {sec.pages}p
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Segmented Navigation Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
          {(
            [
              ['outline', 'Section-by-Section Outline'],
              ['notation', 'Formal Notation Blueprint'],
              ['ecosystem', 'JSS Ecosystem Table'],
              ['latex_rep', 'LaTeX, Replication & Checklist'],
            ] as [JssTab, string][]
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setActiveTab(id)}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === id
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => openInOverleaf(latexSource)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <ExternalLink className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
            <span>Open in Overleaf</span>
          </button>
          <button
            type="button"
            onClick={() => handleDownload('paneldml_jss.tex', latexSource)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Download Complete JSS (.tex)</span>
          </button>
        </div>
      </div>

      {/* TAB 1: Interactive 7-Section + Appendices Outline */}
      {activeTab === 'outline' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 border border-rule rounded-lg overflow-hidden bg-surface">
          <div className="lg:col-span-4 border-b lg:border-b-0 lg:border-r border-rule bg-surface-subtle p-4 space-y-1">
            {JSS_SECTIONS.map((sec) => {
              const isSelected = sec.id === selectedSection.id;
              return (
                <button
                  key={sec.id}
                  type="button"
                  onClick={() => setSelectedSectionId(sec.id)}
                  className={`w-full text-left px-3.5 py-2.5 rounded-md transition-colors cursor-pointer ${
                    isSelected
                      ? 'bg-surface text-ink border border-rule shadow-2xs'
                      : 'text-ink-secondary hover:bg-surface-muted hover:text-ink border border-transparent'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className="font-mono font-semibold text-accent">{sec.number}</span>
                    <span className="font-mono text-[11px] text-ink-muted tabular-nums">
                      ~{sec.pages} pp.
                    </span>
                  </div>
                  <div className="text-xs font-semibold text-ink mt-0.5 leading-snug">
                    {sec.title}
                  </div>
                </button>
              );
            })}
          </div>

          <div className="lg:col-span-8 p-6 md:p-8 space-y-6">
            <div className="pb-4 border-b border-rule space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-mono font-semibold text-accent">
                  {selectedSection.number} · Target ~{selectedSection.pages} pages
                </span>
                <span className="font-mono text-ink-muted">{selectedSection.artifacts}</span>
              </div>
              <h4 className="text-xl font-bold text-ink">{selectedSection.title}</h4>
              <p className="text-xs text-ink-secondary leading-relaxed">{selectedSection.role}</p>
            </div>

            <div className="divide-y divide-rule-subtle">
              {selectedSection.subsections.map((sub) => (
                <div key={sub.code} className="py-4 first:pt-0 last:pb-0 space-y-1.5">
                  <div className="flex items-baseline gap-2.5">
                    <span className="font-mono text-xs font-semibold text-accent shrink-0 tabular-nums">
                      {sub.code}
                    </span>
                    <h5 className="text-sm font-bold text-ink">{sub.heading}</h5>
                  </div>
                  <p className="text-xs text-ink-secondary leading-relaxed pl-8">{sub.detail}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Collision-Free Formal Notation Blueprint + Proof-to-Code Traceability */}
      {activeTab === 'notation' && (
        <div className="space-y-6">
          <div className="border border-rule rounded-lg overflow-x-auto bg-surface">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-surface-subtle border-b border-rule text-ink-secondary font-semibold">
                  <th className="py-3 px-4 whitespace-nowrap">Domain</th>
                  <th className="py-3 px-4 whitespace-nowrap">Formal Symbols</th>
                  <th className="py-3 px-4">Definition &amp; Dimension</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule">
                {JSS_NOTATION_ROWS.map((row) => (
                  <tr key={row.domain} className="hover:bg-surface-subtle">
                    <td className="py-3.5 px-4 font-semibold text-ink whitespace-nowrap align-top">
                      {row.domain}
                    </td>
                    <td className="py-3.5 px-4 text-ink whitespace-nowrap align-top">
                      <MathTex tex={row.symbolTex} />
                    </td>
                    <td className="py-3.5 px-4 text-ink-secondary leading-relaxed align-top">
                      {row.definition}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="border border-rule rounded-lg overflow-hidden bg-surface">
            <div className="px-4 py-3 bg-surface-subtle border-b border-rule flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-bold text-ink">
                Referee Proof-to-Code Traceability Matrix (Appendix A ↔ paneldml-core)
              </div>
              <span className="text-[11px] font-mono text-ink-muted">
                Direct audit map from formal propositions to Rust implementations &amp; tests
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-rule text-ink-muted font-semibold">
                    <th className="py-2.5 px-4 whitespace-nowrap">Result</th>
                    <th className="py-2.5 px-4">Formal Claim</th>
                    <th className="py-2.5 px-4 whitespace-nowrap">Rust Implementation</th>
                    <th className="py-2.5 px-4 whitespace-nowrap">Automated Verification Test</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-rule-subtle">
                  {PROOF_TO_CODE_TRACE.map((row) => (
                    <tr key={row.label} className="hover:bg-surface-subtle align-top">
                      <td className="py-3 px-4 whitespace-nowrap">
                        <div className="font-semibold text-accent">{row.theorem}</div>
                        <div className="font-mono text-[10px] text-ink-muted">{row.label}</div>
                      </td>
                      <td className="py-3 px-4 text-ink-secondary leading-relaxed">
                        {row.statement}
                      </td>
                      <td className="py-3 px-4 font-mono text-[11px] whitespace-nowrap">
                        <div className="text-ink font-medium">{row.rustSymbol}</div>
                        <div className="text-ink-muted text-[10px]">{row.rustFile}</div>
                      </td>
                      <td className="py-3 px-4 font-mono text-[11px] text-positive whitespace-nowrap">
                        {row.unitTest}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: Mandatory JSS Ecosystem Comparison Table */}
      {activeTab === 'ecosystem' && (
        <div className="border border-rule rounded-lg overflow-x-auto bg-surface">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-surface-subtle border-b border-rule text-ink-secondary font-semibold">
                <th className="py-3 px-4">Capability</th>
                <th className="py-3 px-3 text-accent font-mono whitespace-nowrap">
                  paneldml (Py/R/Stata)
                </th>
                <th className="py-3 px-3 font-mono whitespace-nowrap">DoubleML (Py/R)</th>
                <th className="py-3 px-3 font-mono whitespace-nowrap">ddml (Stata)</th>
                <th className="py-3 px-3 font-mono whitespace-nowrap">fixest / reghdfe</th>
                <th className="py-3 px-3 font-mono whitespace-nowrap">xtdml (R)</th>
                <th className="py-3 px-3 font-mono whitespace-nowrap">lpirf (Stata/R)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {JSS_ECOSYSTEM_ROWS.map((row) => (
                <tr key={row.capability} className="hover:bg-surface-subtle">
                  <td className="py-3 px-4 font-semibold text-ink">{row.capability}</td>
                  <td className="py-3 px-3 font-semibold text-ink bg-accent-soft whitespace-nowrap">
                    {row.paneldml}
                  </td>
                  <td className="py-3 px-3 text-ink-secondary whitespace-nowrap">{row.doubleml}</td>
                  <td className="py-3 px-3 text-ink-secondary whitespace-nowrap">{row.ddml}</td>
                  <td className="py-3 px-3 text-ink-secondary whitespace-nowrap">{row.fixest}</td>
                  <td className="py-3 px-3 text-ink-secondary whitespace-nowrap">{row.xtdml}</td>
                  <td className="py-3 px-3 text-ink-secondary whitespace-nowrap">{row.lpirf}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* TAB 4: LaTeX Skeleton, Replication Makefile & Interactive Referee Checklist */}
      {activeTab === 'latex_rep' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left: LaTeX / Makefile Inspector (7 cols) */}
          <div className="lg:col-span-7 border border-code-border rounded-lg overflow-hidden bg-code-bg text-code-ink">
            <div className="px-4 py-3 border-b border-code-border flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1 p-1 bg-code-header rounded-md">
                {(
                  [
                    ['latex', 'paneldml_jss.tex'],
                    ['bibtex', 'paneldml.bib'],
                    ['cff', 'CITATION.cff'],
                    ['syllabus', 'PhD Syllabus'],
                    ['makefile', 'Makefile'],
                  ] as [CodeArtifactTab, string][]
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setCodeArtifact(id)}
                    className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      codeArtifact === id
                        ? 'bg-accent text-white'
                        : 'text-code-muted hover:text-code-ink'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleCopy(codeArtifact, activeSourceCode)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {copiedId === codeArtifact ? (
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
                  onClick={() => handleDownload(activeFilename, activeSourceCode)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Download</span>
                </button>
              </div>
            </div>

            <pre className="p-5 text-xs leading-relaxed font-mono overflow-x-auto max-h-[500px] overflow-y-auto text-code-ink">
              <code>{activeSourceCode}</code>
            </pre>
          </div>

          {/* Right: Interactive Pre-Submission JSS Referee Checklist (5 cols) */}
          <div className="lg:col-span-5 border border-rule rounded-lg bg-surface p-6 space-y-5">
            <div className="flex items-baseline justify-between gap-2 pb-3 border-b border-rule">
              <div>
                <h4 className="text-sm font-bold text-ink">
                  Pre-Submission JSS Referee Checklist
                </h4>
                <p className="text-xs text-ink-muted mt-0.5">
                  Interactive submission gate audit for desk-review &amp; replication checks.
                </p>
              </div>
              <span className="font-mono text-xs font-semibold text-accent tabular-nums shrink-0">
                {completedChecks}/{JSS_REFEREE_CHECKLIST.length}
              </span>
            </div>

            <div className="divide-y divide-rule-subtle">
              {JSS_REFEREE_CHECKLIST.map((item) => {
                const isChecked = !!checkedIds[item.id];
                return (
                  <label
                    key={item.id}
                    className="flex items-start gap-3 py-3 first:pt-0 last:pb-0 cursor-pointer"
                  >
                    <input
                      type="checkbox"
                      checked={isChecked}
                      onChange={() => toggleCheck(item.id)}
                      className="mt-0.5 accent-accent cursor-pointer"
                    />
                    <div className="space-y-1 text-xs">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-mono text-[11px] text-ink-muted">
                          {item.category}
                        </span>
                        <span aria-hidden="true" className="text-ink-faint">
                          ·
                        </span>
                        <span
                          className={`font-semibold ${
                            isChecked ? 'text-ink' : 'text-ink-strong'
                          }`}
                        >
                          {item.title}
                        </span>
                      </div>
                      <p className="text-ink-secondary leading-relaxed">{item.detail}</p>
                    </div>
                  </label>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {/* Famous Paper Re-Estimations, GitHub Parity Badge & PhD Homework Builder */}
      <CommunityAndReplicationHub />

      {/* Citation Hub, BibTeX & Reproducibility Ledger */}
      <CitationHub />
    </section>
  );
}

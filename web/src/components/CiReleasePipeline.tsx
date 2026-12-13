import { Archive, Check, Copy, Download, Terminal } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  CI_ARTIFACT_FILES,
  CI_PIPELINE_STAGES,
  EQUIVALENCE_METRICS,
  RELEASE_HYGIENE_NOTES,
} from '../data/ciReleaseData';
import {
  CARGO_PYTHON_MANIFESTS,
  COMPATIBILITY_PINS,
  CRAN_ACCEPTANCE_CHECKLIST,
  CRAN_R_MANIFESTS,
  FIRST_BUILD_SEQUENCE,
  FULL_BUILD_VERIFICATION_SCRIPT,
  PackagingManifestFile,
} from '../data/packagingManifests';
import { buildZipBlob } from '../utils/zipBuilder';

type PipelineView = 'manifests' | 'cran' | 'scripts' | 'parity';

export function CiReleasePipeline() {
  const [activeStageId, setActiveStageId] = useState<string>(CI_PIPELINE_STAGES[0].id);
  const [activeView, setActiveView] = useState<PipelineView>('manifests');
  const [selectedFileId, setSelectedFileId] = useState<string>(CI_ARTIFACT_FILES[0].id);
  const [selectedManifestId, setSelectedManifestId] = useState<string>(
    CARGO_PYTHON_MANIFESTS[0].id
  );
  const [selectedCranId, setSelectedCranId] = useState<string>(CRAN_R_MANIFESTS[0].id);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const activeStage = useMemo(
    () => CI_PIPELINE_STAGES.find((s) => s.id === activeStageId) ?? CI_PIPELINE_STAGES[0],
    [activeStageId]
  );

  const selectedFile = useMemo(
    () => CI_ARTIFACT_FILES.find((f) => f.id === selectedFileId) ?? CI_ARTIFACT_FILES[0],
    [selectedFileId]
  );

  const selectedManifest = useMemo(
    () =>
      CARGO_PYTHON_MANIFESTS.find((f) => f.id === selectedManifestId) ??
      CARGO_PYTHON_MANIFESTS[0],
    [selectedManifestId]
  );

  const selectedCranFile = useMemo(
    () => CRAN_R_MANIFESTS.find((f) => f.id === selectedCranId) ?? CRAN_R_MANIFESTS[0],
    [selectedCranId]
  );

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
    a.download = path.split('/').pop() ?? 'paneldml-file.txt';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadManifestBundle = (scope: 'all' | 'cran') => {
    const vendorScript = CI_ARTIFACT_FILES.find((f) => f.id === 'vendor_r_cran');
    const files =
      scope === 'cran'
        ? [
            ...CRAN_R_MANIFESTS.map((f) => ({ path: `paneldml-cran/${f.path}`, content: f.code })),
            ...(vendorScript
              ? [{ path: `paneldml-cran/${vendorScript.path}`, content: vendorScript.code }]
              : []),
          ]
        : [
            ...CARGO_PYTHON_MANIFESTS.map((f) => ({
              path: `paneldml-packaging/${f.path}`,
              content: f.code,
            })),
            ...CRAN_R_MANIFESTS.map((f) => ({
              path: `paneldml-packaging/${f.path}`,
              content: f.code,
            })),
            ...(vendorScript
              ? [{ path: `paneldml-packaging/${vendorScript.path}`, content: vendorScript.code }]
              : []),
          ];

    const blob = buildZipBlob(files);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download =
      scope === 'cran' ? 'paneldml-r-cran-packaging.zip' : 'paneldml-workspace-manifests.zip';
    a.click();
    URL.revokeObjectURL(url);
  };

  const renderManifestInspector = (
    files: PackagingManifestFile[],
    active: PackagingManifestFile,
    onSelect: (id: string) => void,
    bundleScope: 'all' | 'cran',
    bundleLabel: string
  ) => (
    <div className="border border-code-border rounded-lg overflow-hidden bg-code-bg text-code-ink">
      <div className="px-4 py-3 border-b border-code-border flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-code-header rounded-md">
          {files.map((file) => (
            <button
              key={file.id}
              type="button"
              onClick={() => onSelect(file.id)}
              className={`px-2.5 py-1.5 text-xs font-mono font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                active.id === file.id
                  ? 'bg-accent text-white'
                  : 'text-code-muted hover:text-code-ink'
              }`}
            >
              {file.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => handleCopy(active.id, active.code)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {copiedId === active.id ? (
              <>
                <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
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
            onClick={() => handleDownload(active.path, active.code)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>File</span>
          </button>
          <button
            type="button"
            onClick={() => handleDownloadManifestBundle(bundleScope)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Archive className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{bundleLabel}</span>
          </button>
        </div>
      </div>

      <div className="px-5 py-2.5 border-b border-code-border bg-code-header flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2.5">
          <span className="font-mono text-accent-bright font-semibold">{active.path}</span>
          <span className="text-[11px] font-mono text-code-muted border border-code-border px-2 py-0.5 rounded">
            {active.badge}
          </span>
        </div>
        <span className="text-code-muted max-w-2xl">{active.summary}</span>
      </div>

      <pre className="p-5 text-xs leading-relaxed font-mono overflow-x-auto max-h-[460px] overflow-y-auto text-code-ink">
        <code>{active.code}</code>
      </pre>
    </div>
  );

  const tabItems: [PipelineView, string][] = [
    ['manifests', 'Cargo & PyPI (6)'],
    ['cran', 'R CRAN Packaging (8)'],
    ['scripts', 'Workflow & Scripts (4)'],
    ['parity', '11-Metric Parity Gate'],
  ];

  return (
    <div className="space-y-8 pt-10 border-t border-rule">
      {/* Header */}
      <div className="flex flex-col xl:flex-row xl:items-end justify-between gap-4">
        <div>
          <h3 className="text-lg font-bold text-ink">
            Unified Tri-Language CI/CD, Workspace Manifests &amp; CRAN Packaging
          </h3>
          <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
            Version-locked Cargo workspace (<span className="font-mono">faer 0.20</span>,{' '}
            <span className="font-mono">pyo3/numpy 0.23</span>,{' '}
            <span className="font-mono">rand 0.8</span>,{' '}
            <span className="font-mono">extendr-api 0.7</span>), offline CRAN R packaging files,
            and six-stage GitHub Actions release pipeline enforcing{' '}
            <span className="font-mono">1e-10</span> cross-language parity.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted border border-rule rounded-lg w-fit">
          {tabItems.map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setActiveView(id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeView === id
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Interactive 6-Stage GitHub Actions Pipeline Explorer */}
      <div className="border border-rule rounded-lg overflow-hidden bg-surface">
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 border-b border-rule bg-surface-subtle">
          {CI_PIPELINE_STAGES.map((stage) => {
            const isSelected = stage.id === activeStage.id;
            return (
              <button
                key={stage.id}
                type="button"
                onClick={() => setActiveStageId(stage.id)}
                className={`text-left p-4 border-b lg:border-b-0 border-r border-rule last:border-r-0 transition-colors cursor-pointer ${
                  isSelected
                    ? 'bg-surface text-ink shadow-2xs'
                    : 'text-ink-secondary hover:bg-surface-muted hover:text-ink'
                }`}
              >
                <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                  <span className={isSelected ? 'text-accent font-semibold' : 'text-ink-muted'}>
                    {stage.order}
                  </span>
                </div>
                <div className="text-xs font-semibold mt-1 leading-snug">{stage.title}</div>
                <div className="text-[11px] font-mono text-ink-muted truncate mt-1">
                  {stage.jobName}
                </div>
              </button>
            );
          })}
        </div>

        <div className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <div className="lg:col-span-7 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-mono font-semibold text-accent">{activeStage.jobName}</span>
              <span className="font-mono text-ink-muted">{activeStage.needs}</span>
            </div>
            <p className="text-xs text-ink-strong leading-relaxed">{activeStage.details}</p>
            <div className="bg-code-header text-code-ink rounded-md px-3.5 py-2.5 font-mono text-xs overflow-x-auto">
              <span className="text-code-muted select-none">gate$ </span>
              {activeStage.verificationGate}
            </div>
          </div>

          <div className="lg:col-span-5 lg:pl-6 lg:border-l border-rule space-y-3 text-xs">
            <div>
              <div className="text-[11px] font-semibold text-ink-muted uppercase tracking-wider">
                CI Matrix Runners
              </div>
              <ul className="mt-1.5 space-y-1 font-mono text-[11px] text-ink-strong">
                {activeStage.runners.map((runner) => (
                  <li key={runner}>{runner}</li>
                ))}
              </ul>
            </div>
            <div className="pt-2.5 border-t border-rule-subtle">
              <div className="text-[11px] font-semibold text-ink-muted uppercase tracking-wider">
                Produced Artifacts
              </div>
              <div className="mt-1 font-mono text-[11px] text-ink-strong">
                {activeStage.artifacts}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* View 1: Cargo & PyPI Manifests (6) + First-Build Sequence + Compatibility Pins */}
      {activeView === 'manifests' && (
        <div className="space-y-6">
          {renderManifestInspector(
            CARGO_PYTHON_MANIFESTS,
            selectedManifest,
            setSelectedManifestId,
            'all',
            'All Manifests (.zip)'
          )}

          {/* First-Build Verification Sequence */}
          <div className="border border-rule rounded-lg bg-surface overflow-hidden">
            <div className="px-5 py-3.5 border-b border-rule bg-surface-subtle flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Terminal className="w-4 h-4 text-accent" aria-hidden="true" />
                <div>
                  <h4 className="text-xs font-bold text-ink">
                    First-Build Verification Sequence (Zero-Friction Compilation Order)
                  </h4>
                  <p className="text-[11px] text-ink-muted">
                    Run these four checks sequentially after cloning to validate core, Python,
                    Stata, and offline CRAN targets.
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => handleCopy('full_build_seq', FULL_BUILD_VERIFICATION_SCRIPT)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {copiedId === 'full_build_seq' ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
                    <span>Copied Script</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Copy All 4 Steps</span>
                  </>
                )}
              </button>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-rule">
              {FIRST_BUILD_SEQUENCE.map((step, idx) => (
                <div
                  key={step.order}
                  className={`p-5 space-y-2.5 ${idx >= 2 ? 'border-t border-rule' : ''}`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-mono font-bold text-accent">
                        STEP {step.order}
                      </span>
                      <span className="text-xs font-semibold text-ink">{step.title}</span>
                    </div>
                    <span className="text-[11px] font-mono text-ink-muted">{step.target}</span>
                  </div>

                  <div className="flex items-center justify-between gap-2 bg-code-bg border border-code-border rounded-md px-3 py-2">
                    <code className="text-[11px] font-mono text-code-ink overflow-x-auto whitespace-nowrap">
                      {step.command}
                    </code>
                    <button
                      type="button"
                      onClick={() => handleCopy(`step_${step.order}`, step.command)}
                      aria-label={`Copy step ${step.order} command`}
                      className="p-1 text-code-muted hover:text-code-ink shrink-0 cursor-pointer"
                    >
                      {copiedId === `step_${step.order}` ? (
                        <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
                      ) : (
                        <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                    </button>
                  </div>

                  <p className="text-[11px] text-ink-secondary leading-relaxed">{step.rationale}</p>
                </div>
              ))}
            </div>
          </div>

          {/* 3 Key Compatibility Pins */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            {COMPATIBILITY_PINS.map((pin) => (
              <div
                key={pin.crates}
                className="border border-rule rounded-lg p-5 bg-surface-subtle space-y-2"
              >
                <div className="flex items-center justify-between gap-2 text-[11px] font-mono">
                  <span className="font-semibold text-accent">{pin.crates}</span>
                  <span className="text-ink-muted">{pin.version}</span>
                </div>
                <h4 className="text-xs font-bold text-ink">{pin.title}</h4>
                <p className="text-xs text-ink-secondary leading-relaxed">{pin.rationale}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* View 2: R CRAN Packaging (8) + 3-Point CRAN Rust Acceptance Checklist */}
      {activeView === 'cran' && (
        <div className="space-y-6">
          {renderManifestInspector(
            CRAN_R_MANIFESTS,
            selectedCranFile,
            setSelectedCranId,
            'cran',
            'CRAN Bundle (.zip)'
          )}

          {/* 3-Point CRAN Rust Acceptance Checklist */}
          <div className="border border-rule rounded-lg bg-surface overflow-hidden">
            <div className="px-5 py-3.5 border-b border-rule bg-surface-subtle">
              <h4 className="text-xs font-bold text-ink">
                CRAN Rust Acceptance Checklist (Zero-NOTE Offline Verification)
              </h4>
              <p className="text-[11px] text-ink-muted mt-0.5">
                Mandatory CRAN policy guardrails enforced by{' '}
                <span className="font-mono">r/src/Makevars</span>,{' '}
                <span className="font-mono">r/src/Makevars.win</span>, and{' '}
                <span className="font-mono">scripts/vendor_r_cran.sh</span> before submission.
              </p>
            </div>

            <div className="divide-y divide-rule">
              {CRAN_ACCEPTANCE_CHECKLIST.map((item, idx) => (
                <div key={item.id} className="p-5 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <span className="text-[11px] font-mono font-bold text-accent">
                        0{idx + 1}
                      </span>
                      <h5 className="text-xs font-bold text-ink">{item.title}</h5>
                    </div>
                    <span className="text-[11px] font-mono text-ink-muted">{item.target}</span>
                  </div>
                  <p className="text-xs text-ink-secondary leading-relaxed">{item.detail}</p>
                  {item.snippet && (
                    <div className="relative bg-code-bg border border-code-border rounded-md overflow-hidden">
                      <div className="flex items-center justify-between px-3.5 py-1.5 border-b border-code-border bg-code-header text-[11px] font-mono text-code-muted">
                        <span>Shell Command</span>
                        <button
                          type="button"
                          onClick={() => handleCopy(item.id, item.snippet!)}
                          className="inline-flex items-center gap-1 text-code-ink hover:text-accent-bright cursor-pointer"
                        >
                          {copiedId === item.id ? (
                            <>
                              <Check className="w-3 h-3 text-positive" aria-hidden="true" />
                              <span>Copied</span>
                            </>
                          ) : (
                            <>
                              <Copy className="w-3 h-3" aria-hidden="true" />
                              <span>Copy</span>
                            </>
                          )}
                        </button>
                      </div>
                      <pre className="p-3.5 text-[11px] font-mono text-code-ink overflow-x-auto leading-relaxed">
                        <code>{item.snippet}</code>
                      </pre>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* View 3: Workflow & Scripts (4) */}
      {activeView === 'scripts' && (
        <div className="border border-code-border rounded-lg overflow-hidden bg-code-bg text-code-ink">
          <div className="px-4 py-3 border-b border-code-border flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1 p-1 bg-code-header rounded-md">
              {CI_ARTIFACT_FILES.map((file) => (
                <button
                  key={file.id}
                  type="button"
                  onClick={() => setSelectedFileId(file.id)}
                  className={`px-3 py-1.5 text-xs font-mono font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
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
                    <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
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
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Download</span>
              </button>
            </div>
          </div>

          <div className="px-5 py-2.5 border-b border-code-border bg-code-header flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-mono text-accent-bright">{selectedFile.path}</span>
            <span className="text-code-muted">{selectedFile.summary}</span>
          </div>

          <pre className="p-5 text-xs leading-relaxed font-mono overflow-x-auto max-h-[460px] overflow-y-auto text-code-ink">
            <code>{selectedFile.code}</code>
          </pre>
        </div>
      )}

      {/* View 4: 11-Metric Parity Table */}
      {activeView === 'parity' && (
        <div className="overflow-x-auto border border-rule rounded-lg bg-surface">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-surface-subtle border-b border-rule font-semibold text-ink-secondary">
                <th className="py-3 px-4">Estimator / Module</th>
                <th className="py-3 px-4">Audited Metric</th>
                <th className="py-3 px-4 whitespace-nowrap">Max |Py − R| Gate</th>
                <th className="py-3 px-4">Shared Verification Specification (seed = 42)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule">
              {EQUIVALENCE_METRICS.map((row) => (
                <tr key={`${row.group}-${row.metric}`} className="hover:bg-surface-subtle">
                  <td className="py-3 px-4 font-semibold text-ink whitespace-nowrap">
                    {row.group}
                  </td>
                  <td className="py-3 px-4 font-mono text-accent whitespace-nowrap">
                    {row.metric}
                  </td>
                  <td className="py-3 px-4 font-mono font-semibold text-positive tabular-nums whitespace-nowrap">
                    &le; {row.tolerance}
                  </td>
                  <td className="py-3 px-4 text-ink-secondary">{row.notes}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Release & Security Hygiene Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-5">
        {RELEASE_HYGIENE_NOTES.map((note) => (
          <div
            key={note.title}
            className="border border-rule rounded-lg p-5 bg-surface-subtle space-y-2"
          >
            <div className="text-[11px] font-mono font-semibold text-accent">{note.scope}</div>
            <h4 className="text-xs font-bold text-ink">{note.title}</h4>
            <p className="text-xs text-ink-secondary leading-relaxed">{note.rule}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

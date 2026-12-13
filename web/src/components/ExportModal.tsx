import { Archive, Check, Copy, Download, ExternalLink, Terminal, X } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import {
  ApiConfigState,
  buildFullMarkdownSpec,
  DISTRIBUTION_MATRIX,
  ECONOMETRIC_MODELS,
  FE_STRATEGIES,
  generateCodeSnippets,
  GPU_KERNELS,
  VCE_SPECS,
  WORKSPACE_FILES,
} from '../data/specData';
import { BENCHMARK_SCENARIOS, PARITY_TEST_FILES } from '../data/benchmarksAndTests';
import { CI_ARTIFACT_FILES } from '../data/ciReleaseData';
import {
  buildJssLatexTemplate,
  COURSE_SYLLABUS_PACK,
  JSS_PAPER_BIBTEX,
  JSS_REPLICATION_MAKEFILE,
  PANELDML_CITATION_CFF,
} from '../data/jssManuscript';
import { CARGO_PYTHON_MANIFESTS, CRAN_R_MANIFESTS } from '../data/packagingManifests';
import { WRAPPER_ARTIFACT_FILES } from '../data/wrappersAndStata';
import { buildZipBlob } from '../utils/zipBuilder';
import { PANELDML_BIBTEX } from './CitationHub';

interface ExportModalProps {
  open: boolean;
  onClose: () => void;
  config: ApiConfigState;
}

type ExportFormat = 'markdown' | 'json' | 'latex' | 'ipynb' | 'qmd' | 'pap';

function buildJupyterNotebook(config: ApiConfigState): string {
  const snippets = generateCodeSnippets(config);
  const nb = {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: {
        display_name: 'Python 3 (paneldml)',
        language: 'python',
        name: 'python3',
      },
      language_info: { name: 'python', version: '3.12' },
    },
    cells: [
      {
        cell_type: 'markdown',
        metadata: {},
        source: [
          `# paneldml Reproducible Analysis Notebook (${config.estimator})\n`,
          '\n',
          `Auto-generated from the **paneldml** Technical Workbench.\n`,
          `- **Estimator**: \`${config.estimator}\`\n`,
          `- **FE Strategy**: \`${config.feStrategy}\`\n`,
          `- **Resampling**: \`${config.resampling}\` (K=${config.nFolds}, R=${config.nReps}, B=${config.nBoot})\n`,
          `- **VCE**: \`${config.vce}\` · Deterministic seed: \`42\` (\`ChaCha8Rng\`)\n`,
        ],
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: snippets.python.split('\n').map((l, i, arr) => (i < arr.length - 1 ? `${l}\n` : l)),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: [
          '# Post-estimation OVB sensitivity, Depth-2 Policy Tree & Counterfactual Welfare\n',
          'from paneldml.cate import CATEPanel\n',
          '\n',
          'sens = model.sensitivity(benchmark_covariates=["x_1", "x_2"])\n',
          'print(sens.summary())\n',
          '\n',
          'cate = CATEPanel(model, moderators=["firm_size", "export_share", "rd_intensity"])\n',
          'tree = cate.fit_policy_tree(depth=2, unit_cost=0.85, min_leaf_share=0.10)\n',
          'print(tree.rules())\n',
        ],
      },
    ],
  };
  return JSON.stringify(nb, null, 2);
}

function buildQuartoDocument(config: ApiConfigState): string {
  const snippets = generateCodeSnippets(config);
  return `---
title: "Panel-Native Double Machine Learning Analysis (${config.estimator})"
author: "Reproducible Research Pipeline (paneldml)"
format:
  pdf:
    documentclass: article
    keep-tex: true
  html:
    code-fold: true
execute:
  echo: true
  warning: false
---

## Empirical Specification

This Quarto manuscript executes **paneldml** using fold-isolated \`${config.feStrategy}\` fixed-effects absorption, \`${config.resampling}\` cross-fitting ($K = ${config.nFolds}$, $R = ${config.nReps}$, wild bootstrap $B = ${config.nBoot}$), and \`${config.vce}\` inference under deterministic \`ChaCha8Rng(seed = 42)\`.

## Python Estimation & Counterfactual Policy Evaluation

\`\`\`{python}
${snippets.python}
\`\`\`

## Cross-Host Verification in R (Bit-Parity < 1e-10)

\`\`\`{r}
#| eval: false
${snippets.r}
\`\`\`
`;
}

function buildPreAnalysisPlan(config: ApiConfigState): string {
  return `# Pre-Analysis Plan (AEA RCT / EGAP / OSF Methodology Section)

## 1. Structural Identification & Estimator
We estimate the causal effect of treatment $D_{it}$ on longitudinal outcome $Y_{it}$ using **paneldml**'s \`${config.estimator}\` Neyman-orthogonal estimator backed by a deterministic pure-Rust (\`faer\`) core. Unobserved panel heterogeneity is removed strictly inside each cross-fitting fold via \`fe_strategy = "${config.feStrategy}"\` to eliminate full-sample demeaning leakage.

## 2. Leakage-Free Panel Cross-Fitting Protocol
Nuisance functions $\\eta_0$ are estimated out-of-fold using \`resampling = "${config.resampling}"\` with $K = ${config.nFolds}$ folds, $R = ${config.nReps}$ repeated splits (median-aggregated with Chernozhukov et al. 2018 split-variance correction), and horizon embargo $e_h = ${config.estimator === 'LPDML' ? `\\max(2, h + 1)` : `2`}$ periods where applicable. All random number streams are locked to \`ChaCha8Rng(seed = 42)\` for cross-language reproducibility across Python, R, and Stata ($< 10^{-10}$ tolerance).

## 3. Panel-Valid Inference, Heterogeneity & Sensitivity Pre-Commitments
- **Variance-Covariance Estimator**: \`vce = "${config.vce}"\` (multi-way Cameron–Gelbach–Miller with spectral PSD clamp or calendar-lag Driscoll–Kraay / Newey–West HAC).
- **Simultaneous Uniform Inference**: Where multiple horizons or subgroup CATEs (BLP / GATES / Depth-2 Policy Trees / PolicyValue $V(\\pi)$) are tested, we report 95% simultaneous sup-$t$ wild cluster multiplier bootstrap bands ($B = 2{,}000$, Mammen weights).
- **Omitted Variable Bias & Residual Diagnostics**: We pre-commit to reporting Chernozhukov et al. (2022) clustered Robustness Values ($RV$ and $RV_\\alpha$), Pesaran Cross-Sectional Dependence (CD) tests, and orthogonalization balance checks prior to interpreting headline estimates.
`;
}

export function ExportModal({ open, onClose, config }: ExportModalProps) {
  const [format, setFormat] = useState<ExportFormat>('markdown');
  const [copied, setCopied] = useState(false);
  const [copiedColab, setCopiedColab] = useState(false);
  const overleafFormRef = useRef<HTMLFormElement | null>(null);

  const jssLatex = useMemo(() => buildJssLatexTemplate(), []);

  const content = useMemo(() => {
    if (format === 'markdown') return buildFullMarkdownSpec(config);
    if (format === 'latex') return jssLatex;
    if (format === 'ipynb') return buildJupyterNotebook(config);
    if (format === 'qmd') return buildQuartoDocument(config);
    if (format === 'pap') return buildPreAnalysisPlan(config);
    return JSON.stringify(
      {
        package: 'paneldml',
        core: {
          language: 'Rust',
          linearAlgebra: 'faer 0.20 (no system BLAS/LAPACK)',
          parallelism: 'rayon 1.10',
          rng: 'rand_chacha 0.3 (cross-language deterministic)',
          gpuBackends: ['CUDA (cudarc/cuSPARSE/cuSOLVER/DLPack)', 'Apple Metal (wgpu)'],
          wasmTarget: 'paneldml-wasm (wasm32-unknown-unknown + simd128)',
        },
        activeApiConfiguration: config,
        models: ECONOMETRIC_MODELS,
        feStrategies: FE_STRATEGIES,
        vceMethods: VCE_SPECS,
        gpuKernels: GPU_KERNELS,
        distribution: DISTRIBUTION_MATRIX,
        benchmarks: BENCHMARK_SCENARIOS,
        parityTestSuite: PARITY_TEST_FILES.map((f) => ({
          filename: f.filename,
          summary: f.summary,
        })),
      },
      null,
      2
    );
  }, [format, config, jssLatex]);

  if (!open) return null;

  const handleCopy = () => {
    navigator.clipboard?.writeText(content);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const handleCopyColabCell = () => {
    const snippets = generateCodeSnippets(config);
    const colabCell = `# Google Colab Setup Cell — paneldml (${config.estimator})
!pip install -q paneldml pandas numpy

${snippets.python}`;
    navigator.clipboard?.writeText(colabCell);
    setCopiedColab(true);
    window.setTimeout(() => setCopiedColab(false), 1800);
  };

  const handleDownload = () => {
    const meta: Record<ExportFormat, { filename: string; mime: string }> = {
      markdown: { filename: 'paneldml-feature-spec.md', mime: 'text/markdown;charset=utf-8' },
      json: { filename: 'paneldml-feature-spec.json', mime: 'application/json;charset=utf-8' },
      latex: { filename: 'paneldml_jss.tex', mime: 'application/x-tex;charset=utf-8' },
      ipynb: {
        filename: `paneldml-${config.estimator.toLowerCase()}.ipynb`,
        mime: 'application/x-ipynb+json;charset=utf-8',
      },
      qmd: {
        filename: `paneldml-${config.estimator.toLowerCase()}.qmd`,
        mime: 'text/plain;charset=utf-8',
      },
      pap: {
        filename: `paneldml-pre-analysis-plan-${config.estimator.toLowerCase()}.md`,
        mime: 'text/markdown;charset=utf-8',
      },
    };
    const { filename, mime } = meta[format];
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadZipKit = () => {
    const snippets = generateCodeSnippets(config);
    const verifyPy = CI_ARTIFACT_FILES.find((f) => f.id === 'verify_equiv_py')?.code ?? '';
    const verifyR = CI_ARTIFACT_FILES.find((f) => f.id === 'run_r_equiv')?.code ?? '';
    const vendorCran = CI_ARTIFACT_FILES.find((f) => f.id === 'vendor_r_cran')?.code ?? '';
    const hostModules = WRAPPER_ARTIFACT_FILES.filter(
      (f) =>
        f.id === 'py_init' ||
        f.id === 'py_cate' ||
        f.id === 'r_plpr' ||
        f.id === 'r_lpdml' ||
        f.id === 'r_postestimation' ||
        f.id === 'r_cate'
    );
    const pyAndRTests = PARITY_TEST_FILES.filter(
      (f) => f.id === 'py_pytest' || f.id === 'r_testthat_runner' || f.id === 'r_testthat_suite'
    );
    const repoReadme = WORKSPACE_FILES.find((f) => f.path === 'README.md')?.code ?? '';
    const rustCoreAndFfi = WORKSPACE_FILES.filter((f) =>
      [
        'crates/paneldml-core/src/lib.rs',
        'crates/paneldml-core/src/data.rs',
        'crates/paneldml-core/src/resampling.rs',
        'crates/paneldml-core/src/learners/mod.rs',
        'crates/paneldml-core/src/learners/elastic_net.rs',
        'crates/paneldml-core/src/learners/super_learner.rs',
        'crates/paneldml-core/src/fe/mod.rs',
        'crates/paneldml-core/src/fe/hdfe.rs',
        'crates/paneldml-core/src/estimators/mod.rs',
        'crates/paneldml-core/src/estimators/plpr.rs',
        'crates/paneldml-core/src/estimators/lpdml.rs',
        'crates/paneldml-core/src/vce/mod.rs',
        'crates/paneldml-core/src/vce/cluster.rs',
        'crates/paneldml-core/src/vce/bootstrap.rs',
        'crates/paneldml-py/src/lib.rs',
        'crates/paneldml-py/src/cate.rs',
        'crates/paneldml-r/src/lib.rs',
        'crates/paneldml-r/src/cate.rs',
      ].includes(f.path)
    );

    const blob = buildZipBlob([
      { path: 'paneldml-replication-kit/README.md', content: repoReadme },
      { path: 'paneldml-replication-kit/README-spec.md', content: buildFullMarkdownSpec(config) },
      { path: 'paneldml-replication-kit/packaging/README.md', content: repoReadme },
      { path: 'paneldml-replication-kit/paneldml_jss.tex', content: jssLatex },
      { path: 'paneldml-replication-kit/paper/paneldml_jss.tex', content: jssLatex },
      { path: 'paneldml-replication-kit/paper/paneldml.bib', content: JSS_PAPER_BIBTEX },
      { path: 'paneldml-replication-kit/Makefile', content: JSS_REPLICATION_MAKEFILE },
      { path: 'paneldml-replication-kit/CITATION.bib', content: PANELDML_BIBTEX },
      { path: 'paneldml-replication-kit/CITATION.cff', content: PANELDML_CITATION_CFF },
      { path: 'paneldml-replication-kit/teaching/phd_course_module.md', content: COURSE_SYLLABUS_PACK },
      { path: 'paneldml-replication-kit/notebooks/paneldml_analysis.ipynb', content: buildJupyterNotebook(config) },
      { path: 'paneldml-replication-kit/notebooks/paneldml_manuscript.qmd', content: buildQuartoDocument(config) },
      { path: 'paneldml-replication-kit/pre_analysis_plan.md', content: buildPreAnalysisPlan(config) },
      { path: 'paneldml-replication-kit/examples/run_python.py', content: snippets.python },
      { path: 'paneldml-replication-kit/examples/run_r.R', content: snippets.r },
      { path: 'paneldml-replication-kit/examples/run_stata.do', content: snippets.stata },
      { path: 'paneldml-replication-kit/scripts/verify_equivalence.py', content: verifyPy },
      { path: 'paneldml-replication-kit/scripts/run_r_equiv.R', content: verifyR },
      { path: 'paneldml-replication-kit/scripts/vendor_r_cran.sh', content: vendorCran },
      ...CARGO_PYTHON_MANIFESTS.map((m) => ({
        path: `paneldml-replication-kit/packaging/${m.path}`,
        content: m.code,
      })),
      ...CRAN_R_MANIFESTS.map((m) => ({
        path: `paneldml-replication-kit/packaging/${m.path}`,
        content: m.code,
      })),
      ...hostModules.map((m) => ({
        path: `paneldml-replication-kit/packaging/${m.path}`,
        content: m.code,
      })),
      ...rustCoreAndFfi.map((c) => ({
        path: `paneldml-replication-kit/packaging/${c.path}`,
        content: c.code,
      })),
      ...pyAndRTests.map((t) => ({
        path: `paneldml-replication-kit/packaging/${t.filename}`,
        content: t.code,
      })),
    ]);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `paneldml-replication-kit-${config.estimator.toLowerCase()}.zip`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const formatButtons: [ExportFormat, string][] = [
    ['markdown', 'Spec (.md)'],
    ['json', 'JSON (.json)'],
    ['latex', 'JSS (.tex)'],
    ['ipynb', 'Jupyter (.ipynb)'],
    ['qmd', 'Quarto (.qmd)'],
    ['pap', 'Pre-Analysis Plan'],
  ];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="export-modal-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-4xl bg-surface border border-rule-strong rounded-lg overflow-hidden shadow-2xl flex flex-col max-h-[86vh]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 border-b border-rule flex items-center justify-between gap-4">
          <div>
            <h3 id="export-modal-title" className="text-base font-bold text-ink">
              Export Specification, Notebooks, Pre-Analysis Plan &amp; Replication Kit
            </h3>
            <p className="text-xs text-ink-muted mt-0.5">
              Download executable Jupyter (.ipynb), Quarto (.qmd), AEA/EGAP Pre-Analysis Plan, JSS
              LaTeX (.tex), or the complete .zip replication archive.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close export modal"
            className="p-2 text-ink-muted hover:text-ink rounded-md hover:bg-surface-hover cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="px-6 py-3 bg-surface-subtle border-b border-rule flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted border border-rule rounded-md">
            {formatButtons.map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setFormat(id)}
                className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  format === id
                    ? 'bg-accent text-white'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <form
              ref={overleafFormRef}
              method="POST"
              action="https://www.overleaf.com/docs"
              target="_blank"
              rel="noopener noreferrer"
              className="hidden"
            >
              <input type="hidden" name="snip_name" value="paneldml_jss.tex" />
              <input type="hidden" name="snip" value={jssLatex} />
            </form>
            <button
              type="button"
              onClick={() => overleafFormRef.current?.submit()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Open in Overleaf</span>
            </button>
            <button
              type="button"
              onClick={handleCopyColabCell}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copiedColab ? (
                <>
                  <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
                  <span>Colab Cell Copied</span>
                </>
              ) : (
                <>
                  <Terminal className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy Colab Cell</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copied ? (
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
              onClick={handleDownload}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink bg-surface-muted border border-rule-strong hover:bg-surface-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Download File</span>
            </button>
            <button
              type="button"
              onClick={handleDownloadZipKit}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Archive className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Replication Kit (.zip)</span>
            </button>
          </div>
        </div>

        <pre className="p-6 text-xs font-mono text-code-ink bg-code-bg overflow-auto flex-1 leading-relaxed">
          <code>{content}</code>
        </pre>
      </div>
    </div>
  );
}

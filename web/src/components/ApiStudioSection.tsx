import { Check, Copy, Link2 } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  ApiConfigState,
  DeviceId,
  ECONOMETRIC_MODELS,
  EstimatorId,
  FeStrategyId,
  generateCodeSnippets,
  ResamplingId,
  VceId,
} from '../data/specData';
import { ElasticNetLab } from './ElasticNetLab';
import { HostWrappersStudio } from './HostWrappersStudio';
import { PanelCsvSandbox } from './PanelCsvSandbox';
import { PolicyCounterfactualWidget } from './PolicyCounterfactualWidget';
import { SuperLearnerLab } from './SuperLearnerLab';

interface ApiStudioSectionProps {
  config: ApiConfigState;
  onChangeConfig: (next: ApiConfigState) => void;
  onCopyShareLink: () => void;
  shareCopied: boolean;
}

type LangTab = 'python' | 'r' | 'stata';

export function ApiStudioSection({
  config,
  onChangeConfig,
  onCopyShareLink,
  shareCopied,
}: ApiStudioSectionProps) {
  const [activeLang, setActiveLang] = useState<LangTab>('python');
  const [copiedLang, setCopiedLang] = useState<LangTab | null>(null);
  const [labTab, setLabTab] = useState<'elastic_net' | 'super_learner'>('elastic_net');

  const snippets = useMemo(() => generateCodeSnippets(config), [config]);

  const handleCopy = (lang: LangTab) => {
    navigator.clipboard?.writeText(snippets[lang]);
    setCopiedLang(lang);
    window.setTimeout(() => setCopiedLang(null), 1800);
  };

  const update = <K extends keyof ApiConfigState>(key: K, value: ApiConfigState[K]) => {
    onChangeConfig({ ...config, [key]: value });
  };

  return (
    <section id="api-studio" className="scroll-mt-20 py-16 border-b border-rule space-y-12">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-medium text-accent tracking-wide mb-2">
            Section 04 · Hybrid Learners &amp; Cross-Language Parity
          </p>
          <h2 className="text-2xl md:text-3xl font-bold tracking-tight text-ink text-balance">
            04. Hybrid Learner Architecture &amp; Unified API Studio
          </h2>
        </div>
        <p className="text-sm text-ink-secondary max-w-xl leading-relaxed">
          Identical parameter names, defaults, and numerical outputs to machine precision across
          Python, R, and Stata. Configure an estimator below to generate synchronized code.
        </p>
      </div>

      {/* Two-Tier Learner Architecture Summary */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="border border-rule rounded-lg p-6 bg-surface">
          <div className="text-xs font-mono text-accent mb-1.5">Tier 1 · Zero-Dependency</div>
          <h3 className="text-base font-bold text-ink mb-2">
            Native Rust &amp; GPU Learners
          </h3>
          <p className="text-xs text-ink-secondary leading-relaxed">
            Coordinate-descent Lasso, Ridge, and ElasticNet with warm starts across folds; automated
            B-Spline &amp; tensor-product polynomial basis expansion; native GBDT / LightGBM C-API
            supporting monotonic and interaction constraints. Runs fully parallel across Rayon
            threads with GIL released.
          </p>
        </div>

        <div className="border border-rule rounded-lg p-6 bg-surface">
          <div className="text-xs font-mono text-accent mb-1.5">Tier 2 · Ecosystem Hooks</div>
          <h3 className="text-base font-bold text-ink mb-2">
            Zero-Copy Host Learners
          </h3>
          <p className="text-xs text-ink-secondary leading-relaxed">
            Python accepts any <span className="font-mono">scikit-learn</span>, LightGBM, XGBoost,
            or PyTorch estimator (with DLPack GPU handoff). R accepts any{' '}
            <span className="font-mono">mlr3</span> learner (<span className="font-mono">ranger</span>
            , <span className="font-mono">cv_glmnet</span>, <span className="font-mono">torch</span>
            ). Stata interfaces with <span className="font-mono">pystacked</span>,{' '}
            <span className="font-mono">lassopack</span>, or custom <span className="font-mono">.ado</span>{' '}
            routines.
          </p>
        </div>

        <div className="border border-rule rounded-lg p-6 bg-surface">
          <div className="text-xs font-mono text-accent mb-1.5">Ensemble · In-Fold NNLS</div>
          <h3 className="text-base font-bold text-ink mb-2">
            Built-In SuperLearner Stacking
          </h3>
          <p className="text-xs text-ink-secondary leading-relaxed">
            Passing a list of Tier 1 and/or Tier 2 learners automatically computes out-of-fold
            non-negative least squares (NNLS) ensemble weights inside every training fold, adapting
            between sparse-linear and smooth-nonlinear nuisance surfaces without user tuning.
          </p>
        </div>
      </div>

      {/* Interactive Tier 1 Rust Learner Labs Switcher */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
            <button
              type="button"
              onClick={() => setLabTab('elastic_net')}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                labTab === 'elastic_net'
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              ElasticNet (CD + KKT)
            </button>
            <button
              type="button"
              onClick={() => setLabTab('super_learner')}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                labTab === 'super_learner'
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              SuperLearner (Simplex FISTA &amp; NNLS)
            </button>
          </div>
          <span className="text-xs text-ink-muted">
            Interactive Pure-Rust Nuisance Learner Verifiers
          </span>
        </div>

        {labTab === 'elastic_net' ? <ElasticNetLab /> : <SuperLearnerLab />}
      </div>

      {/* Interactive Cross-Language API Builder */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Config Controls (4 cols) */}
        <div className="lg:col-span-4 border border-rule rounded-lg p-6 bg-surface-subtle space-y-5">
          <div className="text-xs font-semibold text-ink">Estimator Configuration</div>

          <div>
            <label htmlFor="cfg-estimator" className="block text-xs text-ink-secondary mb-1.5">
              Model Class
            </label>
            <select
              id="cfg-estimator"
              value={config.estimator}
              onChange={(e) => update('estimator', e.target.value as EstimatorId)}
              className="w-full px-3 py-2 text-xs font-mono bg-surface border border-rule-strong rounded-md text-ink focus:outline-2 focus:outline-blue-600"
            >
              {ECONOMETRIC_MODELS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id} — {m.name}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="cfg-fe" className="block text-xs text-ink-secondary mb-1.5">
                FE Strategy
              </label>
              <select
                id="cfg-fe"
                value={config.feStrategy}
                onChange={(e) => update('feStrategy', e.target.value as FeStrategyId)}
                className="w-full px-3 py-2 text-xs font-mono bg-surface border border-rule-strong rounded-md text-ink focus:outline-2 focus:outline-blue-600"
              >
                <option value="within">within (HDFE)</option>
                <option value="cre">cre (Mundlak)</option>
                <option value="fd">fd (k-Diff)</option>
                <option value="ife">ife (Factors)</option>
              </select>
            </div>
            <div>
              <label htmlFor="cfg-resampling" className="block text-xs text-ink-secondary mb-1.5">
                Resampling
              </label>
              <select
                id="cfg-resampling"
                value={config.resampling}
                onChange={(e) => update('resampling', e.target.value as ResamplingId)}
                className="w-full px-3 py-2 text-xs font-mono bg-surface border border-rule-strong rounded-md text-ink focus:outline-2 focus:outline-blue-600"
              >
                <option value="two_way_kfold">two_way_kfold</option>
                <option value="unit_kfold">unit_kfold</option>
                <option value="block_time_kfold">block_time_kfold</option>
                <option value="rolling_origin">rolling_origin</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="cfg-vce" className="block text-xs text-ink-secondary mb-1.5">
                VCE / Inference
              </label>
              <select
                id="cfg-vce"
                value={config.vce}
                onChange={(e) => update('vce', e.target.value as VceId)}
                className="w-full px-3 py-2 text-xs font-mono bg-surface border border-rule-strong rounded-md text-ink focus:outline-2 focus:outline-blue-600"
              >
                <option value="cluster">cluster (CGM)</option>
                <option value="scc">scc (Driscoll-Kraay)</option>
                <option value="hac">hac (Newey-West)</option>
                <option value="wild_bootstrap">wild_bootstrap</option>
              </select>
            </div>
            <div>
              <label htmlFor="cfg-device" className="block text-xs text-ink-secondary mb-1.5">
                Compute Device
              </label>
              <select
                id="cfg-device"
                value={config.device}
                onChange={(e) => update('device', e.target.value as DeviceId)}
                className="w-full px-3 py-2 text-xs font-mono bg-surface border border-rule-strong rounded-md text-ink focus:outline-2 focus:outline-blue-600"
              >
                <option value="auto">auto (CUDA/Metal/CPU)</option>
                <option value="cuda:0">cuda:0 (NVIDIA GPU)</option>
                <option value="mps">mps (Apple Silicon)</option>
                <option value="cpu">cpu (faer + rayon)</option>
              </select>
            </div>
          </div>

          <div>
            <div className="text-xs text-ink-secondary mb-1.5">Learner Tier</div>
            <div className="grid grid-cols-3 gap-1 p-1 bg-surface-muted rounded-md">
              {(
                [
                  ['native', 'Tier 1 Rust'],
                  ['hybrid', 'Tier 2 Host'],
                  ['stack', 'NNLS Stack'],
                ] as const
              ).map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => update('learnerMode', mode)}
                  className={`py-1.5 text-[11px] font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    config.learnerMode === mode
                      ? 'bg-surface text-ink shadow-2xs'
                      : 'text-ink-secondary hover:text-ink'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4 pt-2 border-t border-rule">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-ink-secondary">Folds</span>
                <span className="font-mono font-semibold tabular-nums">{config.nFolds}</span>
              </div>
              <input
                type="range"
                min={2}
                max={10}
                value={config.nFolds}
                onChange={(e) => update('nFolds', Number(e.target.value))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-ink-secondary">Repeats</span>
                <span className="font-mono font-semibold tabular-nums">{config.nReps}</span>
              </div>
              <input
                type="range"
                min={1}
                max={10}
                value={config.nReps}
                onChange={(e) => update('nReps', Number(e.target.value))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>
          </div>
        </div>

        {/* Right Code Output Panel (8 cols) */}
        <div className="lg:col-span-8 border border-code-border rounded-lg overflow-hidden bg-code-bg text-code-ink">
          <div className="px-4 py-3 border-b border-code-border flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-1 p-1 bg-code-header rounded-md">
              {(
                [
                  ['python', 'Python (paneldml)'],
                  ['r', 'R (paneldml)'],
                  ['stata', 'Stata (.ado)'],
                ] as [LangTab, string][]
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveLang(id)}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    activeLang === id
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
                onClick={onCopyShareLink}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {shareCopied ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
                    <span>URL Copied</span>
                  </>
                ) : (
                  <>
                    <Link2 className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Share Link</span>
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => handleCopy(activeLang)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {copiedLang === activeLang ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
                    <span>Copied</span>
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Copy Snippet</span>
                  </>
                )}
              </button>
            </div>
          </div>

          <pre className="p-6 text-xs leading-relaxed font-mono overflow-x-auto text-code-ink min-h-[340px]">
            <code>{snippets[activeLang]}</code>
          </pre>

          <div className="px-6 py-3 border-t border-code-border bg-code-header flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-code-muted">
            <span>
              Deterministic RNG: rand_chacha(seed=42) · Parity tolerance &lt; 1e-10
            </span>
            <span>
              Runtime: {config.learnerMode === 'native' ? 'Rayon Parallel + GIL Released' : 'Host Callback + Multi-Threaded HDFE/VCE'}
            </span>
          </div>
        </div>
      </div>

      {/* Interactive Counterfactual Policy Simulation & Qini Welfare Frontier */}
      <PolicyCounterfactualWidget />

      {/* In-Browser CSV Panel Sandbox, fixest/reghdfe Migration & Overleaf Tables */}
      <PanelCsvSandbox />

      {/* Production Host Wrappers, Stata SPI Cache Flow & Distribution Suite */}
      <HostWrappersStudio />
    </section>
  );
}

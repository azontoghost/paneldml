import { ArrowUpRight } from 'lucide-react';
import { ApiConfigState, ECONOMETRIC_MODELS, EstimatorId } from '../data/specData';
import { EconometricFrontierLabs } from './EconometricFrontierLabs';
import { FrontierResearchSuite } from './FrontierResearchSuite';
import { MathTex } from './MathTex';
import { PlpivIrmLab } from './PlpivIrmLab';
import { ResearchFrontierWorkbench } from './ResearchFrontierWorkbench';

interface ModelsSectionProps {
  selectedModel: EstimatorId;
  onSelectModel: (id: EstimatorId) => void;
  onSyncToStudio: (id: EstimatorId) => void;
  onApplyPreset: (patch: Partial<ApiConfigState>) => void;
}

export function ModelsSection({
  selectedModel,
  onSelectModel,
  onSyncToStudio,
  onApplyPreset,
}: ModelsSectionProps) {
  const active =
    ECONOMETRIC_MODELS.find((m) => m.id === selectedModel) ?? ECONOMETRIC_MODELS[0];

  return (
    <section id="models" className="scroll-mt-20 py-16 border-b border-rule">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-10">
        <div>
          <p className="text-xs font-medium text-accent tracking-wide mb-2">
            Section 01 · Structural Estimators
          </p>
          <h2 className="text-2xl md:text-3xl font-bold tracking-tight text-ink text-balance">
            01. Econometric Models &amp; Estimands
          </h2>
        </div>
        <p className="text-sm text-ink-secondary max-w-xl leading-relaxed">
          Five core panel estimators built strictly on out-of-fold Neyman-orthogonal scores,
          eliminating regularization bias while preserving entity, temporal, and multi-way
          fixed-effect structure.
        </p>
      </div>

      {/* Model Selector Tabs */}
      <div
        role="tablist"
        aria-label="Econometric estimator classes"
        className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg mb-8 w-fit max-w-full overflow-x-auto"
      >
        {ECONOMETRIC_MODELS.map((model) => {
          const isActive = model.id === active.id;
          return (
            <button
              key={model.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              onClick={() => onSelectModel(model.id)}
              className={`px-4 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${
                isActive
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              <span className="font-mono font-semibold">{model.shortLabel}</span>
            </button>
          );
        })}
      </div>

      {/* Active Estimator Specification Sheet */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left 8 Cols: Mathematical Specification */}
        <div className="lg:col-span-8 border border-rule rounded-lg bg-surface">
          <div className="p-6 md:p-8 border-b border-rule flex flex-col sm:flex-row sm:items-start justify-between gap-4">
            <div>
              <div className="flex items-center gap-2 text-xs text-ink-muted mb-1.5">
                <span className="font-mono text-accent font-medium">{active.id}</span>
                <span aria-hidden="true">·</span>
                <span>Neyman-Orthogonal Panel Estimator</span>
              </div>
              <h3 className="text-xl font-bold text-ink tracking-tight">
                {active.name}
              </h3>
            </div>
            <button
              type="button"
              onClick={() => onSyncToStudio(active.id)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-accent bg-accent-soft hover:bg-accent-soft-strong rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <span>Configure in API Studio</span>
              <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>

          {/* Equations */}
          <div className="p-6 md:p-8 space-y-6">
            <div>
              <div className="text-xs font-medium text-ink-muted mb-2">
                Target Structural Equation
              </div>
              <div className="bg-surface-subtle border border-rule rounded-md px-5 py-4 text-ink">
                <MathTex tex={active.equationTex} display />
              </div>
            </div>

            <div>
              <div className="text-xs font-medium text-ink-muted mb-2">
                Out-of-Fold Neyman-Orthogonal Score Function
              </div>
              <div className="bg-surface-subtle border border-rule rounded-md px-5 py-4 text-ink">
                <MathTex tex={active.scoreTex} display />
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-2">
              <div>
                <h4 className="text-xs font-semibold text-ink mb-2.5">
                  Cross-Fitted Nuisance Functions
                </h4>
                <ul className="space-y-2 text-sm text-ink-strong">
                  {active.nuisanceFunctions.map((fn, idx) => (
                    <li
                      key={idx}
                      className="py-1.5 border-b border-rule-subtle last:border-b-0 overflow-x-auto"
                    >
                      <MathTex tex={fn} />
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <h4 className="text-xs font-semibold text-ink mb-2.5">
                  Primary Empirical Use Case &amp; Identification
                </h4>
                <p className="text-sm text-ink-strong leading-relaxed mb-3">
                  {active.primaryUseCase}
                </p>
                <p className="text-xs text-ink-muted leading-relaxed">
                  {active.identificationNote}
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Right 4 Cols: Compatibility & GPU Operations */}
        <div className="lg:col-span-4 border border-rule rounded-lg bg-surface-subtle p-6 space-y-6">
          <div>
            <h4 className="text-xs font-semibold text-ink mb-2">
              Target Estimand
            </h4>
            <div className="text-sm text-ink-strong leading-relaxed">
              <MathTex tex={active.estimand} />
            </div>
          </div>

          <div className="pt-4 border-t border-rule">
            <h4 className="text-xs font-semibold text-ink mb-2">
              Recommended FE Strategies
            </h4>
            <div className="text-xs font-mono text-ink-strong flex flex-wrap items-center gap-x-2 gap-y-1">
              {active.recommendedFe.map((fe, idx) => (
                <span key={fe}>
                  {fe}
                  {idx < active.recommendedFe.length - 1 && (
                    <span className="text-ink-muted ml-2" aria-hidden="true">
                      ·
                    </span>
                  )}
                </span>
              ))}
            </div>
          </div>

          <div className="pt-4 border-t border-rule">
            <h4 className="text-xs font-semibold text-ink mb-2">
              Recommended Resampling
            </h4>
            <div className="text-xs font-mono text-ink-strong flex flex-wrap items-center gap-x-2 gap-y-1">
              {active.recommendedResampling.map((rs, idx) => (
                <span key={rs}>
                  {rs}
                  {idx < active.recommendedResampling.length - 1 && (
                    <span className="text-ink-muted ml-2" aria-hidden="true">
                      ·
                    </span>
                  )}
                </span>
              ))}
            </div>
          </div>

          <div className="pt-4 border-t border-rule">
            <h4 className="text-xs font-semibold text-ink mb-2.5">
              GPU-Accelerated Pipeline Stages
            </h4>
            <ul className="space-y-2 text-xs text-ink-secondary leading-relaxed">
              {active.gpuAcceleratedOps.map((op, idx) => (
                <li key={idx} className="flex items-start gap-2">
                  <span className="font-mono text-accent shrink-0 tabular-nums">
                    0{idx + 1}.
                  </span>
                  <span>{op}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      {/* Compact Reference Matrix */}
      <div className="mt-10 overflow-x-auto border border-rule rounded-lg">
        <table className="w-full text-left border-collapse text-sm">
          <thead>
            <tr className="bg-surface-subtle border-b border-rule text-xs font-semibold text-ink-secondary">
              <th className="py-3 px-4">Model Class</th>
              <th className="py-3 px-4">Target Equation / Estimand</th>
              <th className="py-3 px-4">Primary Use Case</th>
              <th className="py-3 px-4 text-right">Select</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule bg-surface">
            {ECONOMETRIC_MODELS.map((m) => {
              const isSelected = m.id === active.id;
              return (
                <tr
                  key={m.id}
                  onClick={() => onSelectModel(m.id)}
                  className={`transition-colors cursor-pointer ${
                    isSelected ? 'bg-accent-soft' : 'hover:bg-surface-subtle'
                  }`}
                >
                  <td className="py-3.5 px-4 align-top whitespace-nowrap">
                    <div className="font-mono font-semibold text-ink">{m.id}</div>
                    <div className="text-xs text-ink-muted mt-0.5">{m.name}</div>
                  </td>
                  <td className="py-3.5 px-4 align-top text-xs text-ink-strong">
                    <MathTex tex={m.equationTex} />
                  </td>
                  <td className="py-3.5 px-4 align-top text-xs text-ink-secondary max-w-md leading-relaxed">
                    {m.primaryUseCase}
                  </td>
                  <td className="py-3.5 px-4 align-top text-right whitespace-nowrap">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onSelectModel(m.id);
                      }}
                      className={`text-xs font-medium transition-colors cursor-pointer ${
                        isSelected
                          ? 'text-accent font-semibold'
                          : 'text-ink-muted hover:text-ink'
                      }`}
                    >
                      {isSelected ? 'Viewing' : 'Inspect'}
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {/* Interactive PLPIV & IRM_Panel Verifier */}
      <PlpivIrmLab activeModel={active.id} />

      {/* Guided Decision Wizard, Frontier Extensions & Empirical Replications */}
      <FrontierResearchSuite onApplyPreset={onApplyPreset} />

      {/* Causal DAG Builder, Continuous Dose-Response (GPS_DML) & Panel Power / MDE */}
      <ResearchFrontierWorkbench onApplyPreset={onApplyPreset} />

      {/* Dynamic AB_DML, Half-Panel Jackknife IFE, Staggered DiD & Conley/Dyadic VCE Labs */}
      <EconometricFrontierLabs />
    </section>
  );
}

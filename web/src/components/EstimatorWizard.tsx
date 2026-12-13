import { ArrowRight, Check, Compass, Copy, Sliders } from 'lucide-react';
import { useMemo, useState } from 'react';
import { ApiConfigState, EstimatorId, FeStrategyId, ResamplingId, VceId } from '../data/specData';

type WizardEstimator = 'PLPR' | 'PLPIV' | 'IRM_Panel' | 'LPDML' | 'StaggeredDiD';
type WizardFe = 'within' | 'cre' | 'ife' | 'ife_jackknife' | 'fd';
type WizardDep = 'two_way_cluster' | 'unit_cluster' | 'driscoll_kraay' | 'newey_west';
type WizardLearner = 'rust_lasso' | 'rust_gbdt' | 'superlearner';

interface EstimatorWizardProps {
  onApplyPreset: (patch: Partial<ApiConfigState>) => void;
  onJumpToStudio?: () => void;
}

export function EstimatorWizard({ onApplyPreset, onJumpToStudio }: EstimatorWizardProps) {
  const [estimator, setEstimator] = useState<WizardEstimator>('PLPR');
  const [feMode, setFeMode] = useState<WizardFe>('within');
  const [dependence, setDependence] = useState<WizardDep>('two_way_cluster');
  const [learner, setLearner] = useState<WizardLearner>('rust_gbdt');
  const [lang, setLang] = useState<'python' | 'r' | 'stata'>('python');
  const [copied, setCopied] = useState(false);
  const [applied, setApplied] = useState(false);

  const generatedCode = useMemo(() => {
    const pyFe = feMode === 'ife_jackknife' ? 'ife' : feMode;
    const mlExpr =
      learner === 'rust_gbdt'
        ? 'pdml.GbdtSpec(n_estimators=120, max_depth=3)'
        : learner === 'rust_lasso'
          ? '"rust_lasso"'
          : '[LassoCV(), HistGradientBoostingRegressor()]';
    const rMlExpr = learner === 'rust_gbdt' ? '"rust_gbdt"' : '"rust_lasso"';
    const vcePy =
      dependence === 'driscoll_kraay'
        ? 'vce="driscoll_kraay", kernel="bartlett", bandwidth="nw94"'
        : dependence === 'newey_west'
          ? 'vce="newey_west", kernel="parzen", bandwidth="nw94"'
          : dependence === 'two_way_cluster'
            ? 'vce="cluster", cluster=["unit_id", "year"]'
            : 'vce="cluster", cluster=["unit_id"]';
    const resPy =
      dependence === 'two_way_cluster'
        ? 'resampling="two_way_kfold", n_folds=(5, 4), embargo=1'
        : 'resampling="unit_kfold", n_folds=5';

    if (lang === 'python') {
      if (estimator === 'PLPIV') {
        return `import paneldml as pdml

fit = pdml.PLPIV(
    data=df, y="y", d="d", x=["x0", "x1", "x2"], z=["bartik_iv"],
    fe=["unit_id", "year"], fe_strategy="${pyFe === 'ife' ? 'within' : pyFe}",
    ml_y=${mlExpr}, ml_d=${mlExpr}, ml_z="rust_lasso",
    ${resPy}, cluster=["unit_id", "year"], seed=42,
).fit()
print(f"theta={fit.theta:.4f}, SE={fit.se:.4f}, F={fit.first_stage_f:.2f}, AR p={fit.ar_p_value:.4f}")`;
      }
      if (estimator === 'IRM_Panel') {
        return `import paneldml as pdml

fit = pdml.IRM(
    data=df, y="y", d="d_binary", x=["x0", "x1", "x2"],
    unit_id="unit_id", time_id="year",
    fe_strategy="cre", estimand="ate",
    ml_g0=${mlExpr}, ml_g1=${mlExpr}, ml_m="rust_lasso",
    resampling="unit_kfold", n_folds=5, cluster=["unit_id"], seed=42,
).fit()
cate = pdml.CATEPanel(fit).gates(features=["x0", "x1", "x2"], n_groups=4)`;
      }
      if (estimator === 'LPDML') {
        return `import paneldml as pdml

lp = pdml.LPDML(
    data=df, y="y", d="shock", x=["x0", "x1", "x2"],
    fe=["unit_id", "year"], fe_strategy="${pyFe === 'ife' ? 'within' : pyFe}",
    ml_y=${mlExpr}, ml_d="rust_lasso",
    max_horizon=6, outcome_spec="long_difference", auto_horizon_embargo=True,
    cluster=["unit_id", "year"], n_boot=2000, seed=42,
).fit()`;
      }
      if (estimator === 'StaggeredDiD') {
        return `import paneldml as pdml

did = pdml.StaggeredDiD(
    data=df, y="y", d="treated", x=["x0", "x1", "x2"],
    unit_id="unit_id", time_id="year", cohort_id="first_treat",
    control_group="not_yet_treated", min_event_time=-4, max_event_time=6,
    ml_m=${mlExpr}, ml_p="rust_lasso",
    k_unit_folds=4, n_boot=1000, seed=42,
).fit()
print(did.overall_att, did.overall_se, did.pretrend_p_value)`;
      }
      return `import paneldml as pdml

fit = pdml.PLPR(
    data=df, y="y", d="d", x=["x0", "x1", "x2"],
    fe=["unit_id", "year"], fe_strategy="${pyFe}",${feMode === 'ife_jackknife' ? '\n    jackknife_bias_correct=True,' : ''}
    ml_y=${mlExpr}, ml_d=${mlExpr},
    ${resPy},
    ${vcePy}, seed=42,
).fit()
print(fit.summary())`;
    }

    if (lang === 'r') {
      if (estimator === 'PLPIV') {
        return `library(paneldml)
fit <- paneldml_plpiv(y ~ d | x0 + x1 + x2 | bartik_iv | unit_id + year, data = df, fe_strategy = "within", ml_y = ${rMlExpr}, seed = 42L)`;
      }
      if (estimator === 'IRM_Panel') {
        return `library(paneldml)
fit <- paneldml_irm(y ~ d_binary | x0 + x1 + x2 | unit_id + year, data = df, estimand = "ate", ml_g0 = ${rMlExpr}, ml_g1 = ${rMlExpr}, seed = 42L)`;
      }
      if (estimator === 'StaggeredDiD') {
        return `library(paneldml)
did <- paneldml_did(y ~ treated | x0 + x1 + x2 | first_treat | unit_id + year, data = df, control_group = "not_yet_treated", ml_m = ${rMlExpr}, seed = 42L)`;
      }
      return `library(paneldml)
fit <- plpr(y ~ d | x0 + x1 + x2 | unit_id + year, data = df, id = c("unit_id", "year"), fe_strategy = "${pyFe}", ml_y = ${rMlExpr}, ml_d = ${rMlExpr}, resampling = "two_way_kfold", seed = 42L)`;
    }

    const stataCmd =
      estimator === 'PLPIV'
        ? 'plpiv y d (x0 x1 x2) (bartik_iv)'
        : estimator === 'IRM_Panel'
          ? 'irm y d_binary (x0 x1 x2), estimand(ate)'
          : estimator === 'LPDML'
            ? 'lpdml y shock (x0 x1 x2), maxhorizon(6) autoembargo'
            : estimator === 'StaggeredDiD'
              ? 'staggered_did y treated (x0 x1 x2), cohort(first_treat) controlgroup(not_yet_treated)'
              : 'plpr y d (x0 x1 x2)';
    const mlOpt = learner === 'rust_gbdt' ? 'rust_gbdt' : 'rust_lasso';
    const jkOpt = feMode === 'ife_jackknife' ? ' jackknife' : '';
    return `paneldml ${stataCmd}, ///
    absorb(unit_id year) id(unit_id year) ///
    festrategy(${pyFe})${jkOpt} mly(${mlOpt}) mld(${mlOpt}) ///
    vce(${dependence === 'driscoll_kraay' ? 'driscoll_kraay' : dependence === 'newey_west' ? 'newey_west' : 'cluster unit_id year'}) seed(42)`;
  }, [estimator, feMode, dependence, learner, lang]);

  const handleApplyToStudio = () => {
    const mappedEst: EstimatorId =
      estimator === 'StaggeredDiD' ? 'LPDML' : estimator;
    const mappedFe: FeStrategyId =
      feMode === 'ife_jackknife' ? 'ife' : feMode;
    const mappedResamp: ResamplingId =
      estimator === 'LPDML' || estimator === 'StaggeredDiD'
        ? 'block_time_kfold'
        : dependence === 'two_way_cluster'
          ? 'two_way_kfold'
          : 'unit_kfold';
    const mappedVce: VceId =
      dependence === 'driscoll_kraay' ? 'scc' : dependence === 'newey_west' ? 'hac' : 'cluster';

    onApplyPreset({
      estimator: mappedEst,
      feStrategy: estimator === 'IRM_Panel' ? 'cre' : mappedFe,
      resampling: mappedResamp,
      vce: mappedVce,
      learnerMode: learner === 'superlearner' ? 'stack' : 'native',
    });
    setApplied(true);
    window.setTimeout(() => setApplied(false), 1800);
    onJumpToStudio?.();
  };

  const handleCopy = () => {
    navigator.clipboard?.writeText(generatedCode);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  };

  return (
    <section id="estimator-wizard" className="scroll-mt-20 py-14 border-b border-rule space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-accent mb-1.5">
            <Compass className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Interactive Estimator Decision Wizard</span>
          </div>
          <h3 className="text-xl md:text-2xl font-bold tracking-tight text-ink">
            Pick Your Panel Design in Four Steps
          </h3>
        </div>
        <button
          type="button"
          onClick={handleApplyToStudio}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors cursor-pointer shrink-0"
        >
          <Sliders className="w-3.5 h-3.5" aria-hidden="true" />
          <span>{applied ? 'Synced to API Studio' : 'Sync Spec to API Studio'}</span>
          <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
        </button>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Step 1 */}
        <div className="p-4 rounded-lg border border-rule bg-surface space-y-2.5">
          <div className="text-[11px] font-mono font-semibold text-accent">Step 01 · Estimand</div>
          <div className="space-y-1.5">
            {[
              { id: 'PLPR', label: 'Continuous / Discrete Slope (PLPR)' },
              { id: 'PLPIV', label: 'Endogenous + IV / Bartik (PLPIV)' },
              { id: 'IRM_Panel', label: 'Binary ATE / ATT / CATE (IRM)' },
              { id: 'LPDML', label: 'Dynamic Impulse Response (LPDML)' },
              { id: 'StaggeredDiD', label: 'Staggered Event Study (DR DiD)' },
            ].map((o) => (
              <button
                key={o.id}
                type="button"
                onClick={() => setEstimator(o.id as WizardEstimator)}
                className={`w-full text-left px-2.5 py-1.5 rounded text-xs transition-colors cursor-pointer ${
                  estimator === o.id
                    ? 'bg-accent text-white font-medium'
                    : 'bg-surface-subtle text-ink-strong hover:bg-surface-muted'
                }`}
              >
                {o.label}
              </button>
            ))}
          </div>
        </div>

        {/* Step 2 */}
        <div className="p-4 rounded-lg border border-rule bg-surface space-y-2.5">
          <div className="text-[11px] font-mono font-semibold text-accent">Step 02 · Heterogeneity / FE</div>
          <div className="space-y-1.5">
            {[
              { id: 'within', label: 'Multi-way HDFE (within CG)' },
              { id: 'cre', label: 'Correlated Random Effects (CRE)' },
              { id: 'ife', label: 'Bai (2009) Interactive FE (SVD)' },
              { id: 'ife_jackknife', label: 'IFE + Split-Panel Jackknife' },
              { id: 'fd', label: 'First-Difference (FD)' },
            ].map((o) => (
              <button
                key={o.id}
                type="button"
                onClick={() => setFeMode(o.id as WizardFe)}
                className={`w-full text-left px-2.5 py-1.5 rounded text-xs transition-colors cursor-pointer ${
                  feMode === o.id
                    ? 'bg-accent text-white font-medium'
                    : 'bg-surface-subtle text-ink-strong hover:bg-surface-muted'
                }`}
              >
                {o.label}
              </button>
            ))}
          </div>
        </div>

        {/* Step 3 */}
        <div className="p-4 rounded-lg border border-rule bg-surface space-y-2.5">
          <div className="text-[11px] font-mono font-semibold text-accent">Step 03 · Dependence &amp; VCE</div>
          <div className="space-y-1.5">
            {[
              { id: 'two_way_cluster', label: '2-Way CGM Cluster + Two-Way K-Fold' },
              { id: 'unit_cluster', label: 'Unit-Clustered + Unit K-Fold' },
              { id: 'driscoll_kraay', label: 'Driscoll–Kraay Spatial-Time HAC' },
              { id: 'newey_west', label: 'Calendar Panel Newey–West HAC' },
            ].map((o) => (
              <button
                key={o.id}
                type="button"
                onClick={() => setDependence(o.id as WizardDep)}
                className={`w-full text-left px-2.5 py-1.5 rounded text-xs transition-colors cursor-pointer ${
                  dependence === o.id
                    ? 'bg-accent text-white font-medium'
                    : 'bg-surface-subtle text-ink-strong hover:bg-surface-muted'
                }`}
              >
                {o.label}
              </button>
            ))}
          </div>
        </div>

        {/* Step 4 */}
        <div className="p-4 rounded-lg border border-rule bg-surface space-y-2.5">
          <div className="text-[11px] font-mono font-semibold text-accent">Step 04 · Nuisance Learner</div>
          <div className="space-y-1.5">
            {[
              { id: 'rust_gbdt', label: 'Pure-Rust Histogram GBDT' },
              { id: 'rust_lasso', label: 'Pure-Rust ElasticNet / Lasso' },
              { id: 'superlearner', label: 'SuperLearner NNLS Stack' },
            ].map((o) => (
              <button
                key={o.id}
                type="button"
                onClick={() => setLearner(o.id as WizardLearner)}
                className={`w-full text-left px-2.5 py-1.5 rounded text-xs transition-colors cursor-pointer ${
                  learner === o.id
                    ? 'bg-accent text-white font-medium'
                    : 'bg-surface-subtle text-ink-strong hover:bg-surface-muted'
                }`}
              >
                {o.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Output Code Box */}
      <div className="border border-code-border rounded-lg overflow-hidden bg-code-bg text-code-ink">
        <div className="px-4 py-2.5 border-b border-code-border flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1">
            {(['python', 'r', 'stata'] as const).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => setLang(l)}
                className={`px-2.5 py-1 text-[11px] font-mono rounded transition-colors cursor-pointer ${
                  lang === l ? 'bg-accent text-white' : 'text-code-muted hover:text-code-ink'
                }`}
              >
                {l}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded cursor-pointer"
          >
            {copied ? (
              <>
                <Check className="w-3 h-3 text-emerald-400" aria-hidden="true" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-3 h-3" aria-hidden="true" />
                <span>Copy Recipe</span>
              </>
            )}
          </button>
        </div>
        <pre className="p-4 text-xs font-mono leading-relaxed overflow-x-auto text-code-ink">
          <code>{generatedCode}</code>
        </pre>
      </div>
    </section>
  );
}

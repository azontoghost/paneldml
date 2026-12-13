import { BookOpen, Check, Copy } from 'lucide-react';
import { useMemo, useState } from 'react';
import { buildPublicPanelDataset, runPanelPlprFit } from '../utils/panelEngine';

interface CaseConfig {
  id: 'grunfeld' | 'abdata' | 'pwt' | 'minwage';
  shortTitle: string;
  citation: string;
  pitfall: string;
  feMode: 'within' | 'cre' | 'fd';
  resampling: 'unit' | 'two_way';
  pythonSnippet: string;
}

const CASES: CaseConfig[] = [
  {
    id: 'grunfeld',
    shortTitle: 'Grunfeld Corporate Investment',
    citation: 'Grunfeld (1958) · 10 Firms × 20 Years',
    pitfall: 'Serial correlation in firm investment residuals inflates naive t-stats unless 2-way CGM clustering is enforced.',
    feMode: 'within',
    resampling: 'unit',
    pythonSnippet: `fit = pdml.PLPR(df, y="invest", d="market_value", x=["capital_stock"], fe=["firm_id", "year"], fe_strategy="within", cluster=["firm_id", "year"]).fit()`,
  },
  {
    id: 'abdata',
    shortTitle: 'Arellano–Bond UK Labor Demand',
    citation: 'Arellano & Bond (1991) · 42 Unbalanced Firms',
    pitfall: 'Unbalanced entry/exit and persistent wages induce Nickell bias under naive OLS without fold-isolated differencing/HDFE.',
    feMode: 'within',
    resampling: 'two_way',
    pythonSnippet: `fit = pdml.PLPR(df, y="log_emp", d="log_wage", x=["log_cap", "log_out"], fe=["firm_id", "year"], resampling="two_way_kfold", n_folds=(4, 2), embargo=1, cluster=["firm_id", "year"]).fit()`,
  },
  {
    id: 'pwt',
    shortTitle: 'Penn World Table Macro Growth',
    citation: 'PWT 10.01 Benchmark · 32 Countries × 12 Years',
    pitfall: 'Global 2008–09 shock loadings vary by country; 2-way CGM / Driscoll–Kraay widens standard errors substantially vs HC1.',
    feMode: 'within',
    resampling: 'two_way',
    pythonSnippet: `fit = pdml.PLPR(df, y="gdp_growth", d="inv_shock", x=["human_cap", "openness"], fe=["country_id", "year"], fe_strategy="ife", vce="driscoll_kraay").fit()`,
  },
  {
    id: 'minwage',
    shortTitle: 'County Minimum Wage & Employment',
    citation: 'Dynamic Staggered Policy Benchmark · 45 Counties × 8 Quarters',
    pitfall: 'Regional spatial/temporal shocks bias HC1 variance downward and require embargoed cross-fitting or staggered DR DiD.',
    feMode: 'cre',
    resampling: 'two_way',
    pythonSnippet: `did = pdml.StaggeredDiD(df, y="log_emp", d="treated", x=["pop_growth", "mfg_share"], unit_id="county_id", time_id="quarter", cohort_id="first_treat").fit()`,
  },
];

export function ClassicReplicationsGallery() {
  const [activeId, setActiveId] = useState<CaseConfig['id']>('abdata');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const cards = useMemo(() => {
    return CASES.map((c) => {
      const ds = buildPublicPanelDataset(c.id);
      const baseline = runPanelPlprFit(
        ds.rows,
        ds.defaultUnit,
        ds.defaultTime,
        ds.defaultY,
        ds.defaultD,
        ds.defaultX,
        4,
        'cre',
        'unit',
        'hc1'
      );
      const panelValid = runPanelPlprFit(
        ds.rows,
        ds.defaultUnit,
        ds.defaultTime,
        ds.defaultY,
        ds.defaultD,
        ds.defaultX,
        4,
        c.feMode,
        c.resampling,
        'cluster_2way'
      );
      return { cfg: c, ds, baseline, panelValid };
    });
  }, []);

  const activeCard = cards.find((c) => c.cfg.id === activeId) ?? cards[0];

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1600);
  };

  return (
    <section id="replications-gallery" className="scroll-mt-20 py-14 border-b border-rule space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-accent mb-1.5">
            <BookOpen className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Classic Empirical Benchmarks</span>
          </div>
          <h3 className="text-xl md:text-2xl font-bold tracking-tight text-ink">
            Four Classic Panel Replications: Naive Inference vs. Panel-Native DML
          </h3>
        </div>
        <p className="text-xs text-ink-secondary max-w-md leading-relaxed">
          Computed live in your browser on benchmark panel datasets comparing HC1 SEs against
          fold-isolated HDFE/CRE and 2-way CGM clustering, with Cinelli–Hazlett{' '}
          <span className="font-mono text-ink">RV_0.05</span>.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {cards.map(({ cfg, baseline, panelValid }) => {
          const isSelected = cfg.id === activeCard.cfg.id;
          const seRatio =
            baseline && panelValid && baseline.seNaive > 0
              ? panelValid.seCgm / baseline.seNaive
              : 1.0;

          return (
            <button
              key={cfg.id}
              type="button"
              onClick={() => setActiveId(cfg.id)}
              className={`text-left p-4 rounded-lg border transition-colors cursor-pointer space-y-3 ${
                isSelected
                  ? 'border-accent bg-accent-soft'
                  : 'border-rule bg-surface hover:border-rule-strong'
              }`}
            >
              <div>
                <div className="text-[11px] font-mono text-accent">{cfg.citation}</div>
                <div className="text-sm font-bold text-ink mt-1">{cfg.shortTitle}</div>
              </div>

              {panelValid && baseline ? (
                <div className="grid grid-cols-2 gap-2 pt-2 border-t border-rule text-xs font-mono">
                  <div>
                    <div className="text-[10px] text-ink-muted">paneldml θ̂</div>
                    <div className="font-bold text-ink">{panelValid.theta.toFixed(4)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-ink-muted">CGM / HC1 SE</div>
                    <div className="font-bold text-accent">{seRatio.toFixed(2)}×</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-ink-muted">2-Way CGM SE</div>
                    <div className="text-ink-strong">{panelValid.seCgm.toFixed(4)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-ink-muted">RV (q = 1)</div>
                    <div className="text-ink-strong">{(panelValid.rv * 100).toFixed(1)}%</div>
                  </div>
                </div>
              ) : null}
            </button>
          );
        })}
      </div>

      {/* Selected Benchmark Inspection Bar */}
      <div className="p-5 rounded-lg border border-rule bg-surface flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="space-y-1.5 max-w-2xl">
          <div className="text-xs font-bold text-ink">{activeCard.ds.name}</div>
          <p className="text-xs text-ink-secondary leading-relaxed">{activeCard.cfg.pitfall}</p>
          <code className="block mt-2 p-2.5 rounded bg-code-bg text-code-ink text-[11px] font-mono overflow-x-auto">
            {activeCard.cfg.pythonSnippet}
          </code>
        </div>
        <button
          type="button"
          onClick={() => handleCopy(activeCard.cfg.id, activeCard.cfg.pythonSnippet)}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-ink-strong bg-surface-subtle border border-rule-strong hover:bg-surface-hover rounded-md transition-colors cursor-pointer shrink-0 self-start lg:self-center"
        >
          {copiedId === activeCard.cfg.id ? (
            <>
              <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
              <span>Copied Snippet</span>
            </>
          ) : (
            <>
              <Copy className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Copy Python Call</span>
            </>
          )}
        </button>
      </div>
    </section>
  );
}

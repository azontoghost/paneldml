import { useState } from 'react';

interface ProofDgp {
  id: 'ar1' | 'ife' | 'lpdml' | 'nonlinear';
  short: string;
  label: string;
  naive: {
    cov: number;
    seSd: number;
    bias: string;
    note: string;
  };
  paneldml: {
    cov: number;
    seSd: number;
    bias: string;
    note: string;
  };
}

const PROOF_DGPS: ProofDgp[] = [
  {
    id: 'ar1',
    short: 'AR(1) + Shocks',
    label: 'DGP 3 · AR(1) Persistence & Common Time Shocks',
    naive: {
      cov: 61.4,
      seSd: 0.52,
      bias: '+0.064',
      note: 'IID splitting leaks serial dynamics; HC1 SEs understate uncertainty by 48%.',
    },
    paneldml: {
      cov: 95.2,
      seSd: 1.0,
      bias: '+0.005',
      note: 'Embargoed two_way_kfold + Mammen 2-way wild cluster bootstrap restores nominal coverage.',
    },
  },
  {
    id: 'ife',
    short: 'Bai IFE (r=2)',
    label: 'DGP 4 · Rank-2 Interactive Fixed Effects',
    naive: {
      cov: 0.0,
      seSd: 0.89,
      bias: '+0.412',
      note: 'Additive TWFE ignores heterogeneous factor loadings λᵢ′fₜ, severely biasing θ̂.',
    },
    paneldml: {
      cov: 94.4,
      seSd: 0.98,
      bias: '-0.004',
      note: 'Fold-isolated Bai EM-SVD (IC_p2 selects r̂=2) + tangent-space projection eliminates bias.',
    },
  },
  {
    id: 'lpdml',
    short: 'LPDML Path',
    label: 'DGP 5 · 5-Horizon Dynamic Local Projections',
    naive: {
      cov: 74.2,
      seSd: 0.78,
      bias: '+0.041',
      note: 'Pointwise ±1.96 bands fail family-wise joint path coverage across horizons h = 0..4.',
    },
    paneldml: {
      cov: 94.8,
      seSd: 1.0,
      bias: '+0.003',
      note: 'Auto horizon embargo e_h = h+1 + simultaneous Mammen sup-t bands cover the full path.',
    },
  },
  {
    id: 'nonlinear',
    short: 'Nonlinear CRE',
    label: 'DGP 2 · Nonlinear Controls + Correlated FE',
    naive: {
      cov: 43.6,
      seSd: 0.78,
      bias: '+0.091',
      note: 'Full-sample demeaning leaks unit means into tree splits and distorts nonlinear surfaces.',
    },
    paneldml: {
      cov: 94.8,
      seSd: 0.99,
      bias: '+0.006',
      note: 'Fold-local Mundlak CRE augmentation + Rust-stacked SuperLearner preserves nonlinearity.',
    },
  },
];

export function HeroInteractiveProof() {
  const [mode, setMode] = useState<'paneldml' | 'naive'>('paneldml');
  const [dgpId, setDgpId] = useState<ProofDgp['id']>('ar1');

  const activeDgp = PROOF_DGPS.find((d) => d.id === dgpId) ?? PROOF_DGPS[0];
  const stats = mode === 'paneldml' ? activeDgp.paneldml : activeDgp.naive;
  const isValid = mode === 'paneldml';

  return (
    <div className="lg:col-span-4 border border-rule rounded-lg bg-surface p-6 flex flex-col justify-between space-y-5">
      <div className="space-y-4">
        <div className="flex items-center justify-between gap-2">
          <span className="text-xs font-semibold text-ink">3-Second Coverage Proof</span>
          <span className="font-mono text-[11px] text-ink-muted tabular-nums">Target: 95.0%</span>
        </div>

        {/* Mode Toggle: Naive vs paneldml */}
        <div
          className="grid grid-cols-2 gap-1 p-1 bg-surface-muted border border-rule rounded-md"
          role="tablist"
          aria-label="Compare Naive IID DML against paneldml"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'naive'}
            onClick={() => setMode('naive')}
            className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
              mode === 'naive'
                ? 'bg-accent text-white'
                : 'text-ink-secondary hover:text-ink'
            }`}
          >
            Naive IID DML
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'paneldml'}
            onClick={() => setMode('paneldml')}
            className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap cursor-pointer ${
              mode === 'paneldml'
                ? 'bg-accent text-white'
                : 'text-ink-secondary hover:text-ink'
            }`}
          >
            paneldml
          </button>
        </div>

        {/* DGP Selector */}
        <div className="grid grid-cols-2 gap-1.5">
          {PROOF_DGPS.map((dgp) => (
            <button
              key={dgp.id}
              type="button"
              onClick={() => setDgpId(dgp.id)}
              className={`px-2 py-1 text-[11px] font-mono rounded border text-left truncate transition-colors cursor-pointer ${
                dgpId === dgp.id
                  ? 'border-accent-border bg-accent-soft text-accent font-semibold'
                  : 'border-rule bg-surface-subtle text-ink-secondary hover:text-ink'
              }`}
            >
              {dgp.short}
            </button>
          ))}
        </div>

        {/* Live Coverage Meter */}
        <div className="p-3.5 rounded-md border border-rule bg-surface-subtle space-y-2.5">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-[11px] text-ink-muted">Empirical 95% Coverage</span>
            <span
              className={`text-xl font-mono font-bold tabular-nums ${
                isValid ? 'text-positive' : 'text-accent'
              }`}
            >
              {stats.cov.toFixed(1)}%
            </span>
          </div>

          <div className="relative h-2.5 bg-surface-muted rounded-xs overflow-hidden">
            <div
              className={`h-full transition-transform duration-200 origin-left ${
                isValid ? 'bg-positive' : 'bg-accent'
              }`}
              style={{ transform: `scaleX(${Math.max(0.02, stats.cov / 100)})` }}
            />
            <div
              className="absolute inset-y-0 w-0.5 bg-ink"
              style={{ left: '95%' }}
              aria-hidden="true"
            />
          </div>

          <div className="grid grid-cols-2 gap-2 pt-1 text-[11px] font-mono tabular-nums">
            <div className="flex justify-between">
              <span className="text-ink-muted">SE / SD</span>
              <span className={isValid ? 'text-ink font-semibold' : 'text-accent font-semibold'}>
                {stats.seSd.toFixed(2)}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-ink-muted">Bias</span>
              <span className={isValid ? 'text-ink font-semibold' : 'text-accent font-semibold'}>
                {stats.bias}
              </span>
            </div>
          </div>

          <p className="text-[11px] text-ink-secondary leading-relaxed pt-1 border-t border-rule-subtle">
            {stats.note}
          </p>
        </div>
      </div>

      {/* Compact Core Architectural Guarantees */}
      <dl className="space-y-2 text-[11px] pt-3 border-t border-rule">
        <div className="flex justify-between gap-3">
          <dt className="text-ink-muted">Pure-Rust Core</dt>
          <dd className="font-mono font-medium text-ink text-right">faer 0.20 (Zero BLAS)</dd>
        </div>
        <div className="flex justify-between gap-3">
          <dt className="text-ink-muted">Cross-Host Parity</dt>
          <dd className="font-mono font-medium text-ink text-right tabular-nums">
            Py / R / Stata &lt; 1e-10
          </dd>
        </div>
        <div className="flex justify-between gap-3">
          <dt className="text-ink-muted">GPU &amp; Browser</dt>
          <dd className="font-mono font-medium text-ink text-right">CUDA · Metal · WASM</dd>
        </div>
      </dl>
    </div>
  );
}

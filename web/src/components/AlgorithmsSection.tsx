import { useMemo, useState } from 'react';
import {
  FE_STRATEGIES,
  FeStrategyId,
  ResamplingId,
  VCE_SPECS,
  VceId,
} from '../data/specData';
import { MathTex } from './MathTex';
import { IfeHacLab } from './IfeHacLab';

type CellRole = 'test' | 'train' | 'embargo' | 'leakage_blocked';

const N_UNITS = 10;
const T_PERIODS = 16;

export function AlgorithmsSection() {
  const [activeFe, setActiveFe] = useState<FeStrategyId>('cre');
  const [resampling, setResampling] = useState<ResamplingId>('two_way_kfold');
  const [kUnits, setKUnits] = useState<number>(5);
  const [kTime, setKTime] = useState<number>(4);
  const [activeUnitFold, setActiveUnitFold] = useState<number>(1);
  const [activeTimeFold, setActiveTimeFold] = useState<number>(1);
  const [embargo, setEmbargo] = useState<number>(2);
  const [rollingWindow, setRollingWindow] = useState<'expanding' | 'sliding'>('expanding');
  const [activeVce, setActiveVce] = useState<VceId>('cluster');

  const selectedFeSpec =
    FE_STRATEGIES.find((f) => f.id === activeFe) ?? FE_STRATEGIES[0];
  const selectedVceSpec =
    VCE_SPECS.find((v) => v.id === activeVce) ?? VCE_SPECS[0];

  // Clamp active fold indices when K changes
  const clampedUnitFold = Math.min(activeUnitFold, kUnits - 1);
  const clampedTimeFold = Math.min(activeTimeFold, kTime - 1);

  // Compute N x T matrix cell assignments for the active resampling strategy
  const { grid, counts } = useMemo(() => {
    const matrix: CellRole[][] = [];
    const roleCounts: Record<CellRole, number> = {
      test: 0,
      train: 0,
      embargo: 0,
      leakage_blocked: 0,
    };

    const unitFoldOf = (i: number) => Math.floor((i * kUnits) / N_UNITS);
    const timeFoldOf = (t: number) => Math.floor((t * kTime) / T_PERIODS);

    // Find start/end indices of active time fold for block/rolling schemes
    let tStart = T_PERIODS;
    let tEnd = -1;
    for (let t = 0; t < T_PERIODS; t++) {
      if (timeFoldOf(t) === clampedTimeFold) {
        tStart = Math.min(tStart, t);
        tEnd = Math.max(tEnd, t);
      }
    }

    // For rolling_origin, test block starts at fold >= 1
    const rollingTestFold = Math.max(1, clampedTimeFold);
    let rStart = T_PERIODS;
    let rEnd = -1;
    for (let t = 0; t < T_PERIODS; t++) {
      if (timeFoldOf(t) === rollingTestFold) {
        rStart = Math.min(rStart, t);
        rEnd = Math.max(rEnd, t);
      }
    }

    for (let i = 0; i < N_UNITS; i++) {
      const row: CellRole[] = [];
      const uFold = unitFoldOf(i);
      for (let t = 0; t < T_PERIODS; t++) {
        const tFold = timeFoldOf(t);
        let role: CellRole = 'train';

        if (resampling === 'unit_kfold') {
          role = uFold === clampedUnitFold ? 'test' : 'train';
        } else if (resampling === 'block_time_kfold') {
          if (tFold === clampedTimeFold) {
            role = 'test';
          } else if (
            (t >= tStart - embargo && t < tStart) ||
            (t > tEnd && t <= tEnd + embargo)
          ) {
            role = 'embargo';
          } else {
            role = 'train';
          }
        } else if (resampling === 'two_way_kfold') {
          if (uFold === clampedUnitFold && tFold === clampedTimeFold) {
            role = 'test';
          } else if (uFold === clampedUnitFold || tFold === clampedTimeFold) {
            role = 'leakage_blocked';
          } else {
            role = 'train';
          }
        } else if (resampling === 'rolling_origin') {
          if (t >= rStart && t <= rEnd) {
            role = 'test';
          } else if (t > rEnd) {
            role = 'leakage_blocked';
          } else if (t >= rStart - embargo && t < rStart) {
            role = 'embargo';
          } else if (rollingWindow === 'sliding' && t < rStart - embargo - 5) {
            role = 'leakage_blocked';
          } else {
            role = 'train';
          }
        }

        row.push(role);
        roleCounts[role] += 1;
      }
      matrix.push(row);
    }

    return { grid: matrix, counts: roleCounts };
  }, [resampling, kUnits, kTime, clampedUnitFold, clampedTimeFold, embargo, rollingWindow]);

  const handleCellClick = (unitIdx: number, timeIdx: number) => {
    const newUnitFold = Math.floor((unitIdx * kUnits) / N_UNITS);
    const newTimeFold = Math.floor((timeIdx * kTime) / T_PERIODS);
    setActiveUnitFold(newUnitFold);
    setActiveTimeFold(resampling === 'rolling_origin' ? Math.max(1, newTimeFold) : newTimeFold);
  };

  return (
    <section id="algorithms" className="scroll-mt-20 py-16 border-b border-rule space-y-16">
      {/* Section Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-medium text-accent tracking-wide mb-2">
            Section 02 · Panel Primitives
          </p>
          <h2 className="text-2xl md:text-3xl font-bold tracking-tight text-ink text-balance">
            02. Core Algorithmic Modules
          </h2>
        </div>
        <p className="text-sm text-ink-secondary max-w-xl leading-relaxed">
          Entity heterogeneity, serial dependence, and multi-way clustered inference are enforced
          inside every training fold rather than applied as leaky pre-processing steps.
        </p>
      </div>

      {/* MODULE A: Fixed-Effects & Unobserved Heterogeneity */}
      <div>
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-6">
          <div>
            <h3 className="text-lg font-bold text-ink">
              Module A. Fixed-Effects &amp; Unobserved Heterogeneity Engine
            </h3>
            <p className="text-xs text-ink-muted mt-1">
              Parameter <span className="font-mono text-ink-strong">fe_strategy</span> · Executed
              strictly inside each training fold to eliminate test-fold leakage and demeaning bias.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
            {FE_STRATEGIES.map((fe) => {
              const isSelected = fe.id === activeFe;
              return (
                <button
                  key={fe.id}
                  type="button"
                  onClick={() => setActiveFe(fe.id)}
                  className={`px-3.5 py-1.5 text-xs font-mono font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    isSelected
                      ? 'bg-surface text-ink shadow-xs'
                      : 'text-ink-secondary hover:text-ink'
                  }`}
                >
                  {fe.id}
                </button>
              );
            })}
          </div>
        </div>

        {/* Why naive demeaning fails callout (clean all-around hairline, no left bar) */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          <div className="lg:col-span-7 border border-rule rounded-lg p-6 bg-surface flex flex-col justify-between space-y-5">
            <div>
              <div className="text-xs font-mono text-accent font-medium mb-1">
                fe_strategy=&quot;{selectedFeSpec.id}&quot;
              </div>
              <h4 className="text-base font-bold text-ink mb-3">
                {selectedFeSpec.title}
              </h4>
              <div className="bg-surface-subtle border border-rule rounded-md px-4 py-3 mb-4 text-ink">
                <MathTex tex={selectedFeSpec.equationTex} display />
              </div>
              <p className="text-sm text-ink-strong leading-relaxed mb-4">
                {selectedFeSpec.mechanism}
              </p>
              <p className="text-xs text-ink-secondary leading-relaxed">
                <span className="font-semibold text-ink">In-Fold Guarantee: </span>
                {selectedFeSpec.inFoldGuarantee}
              </p>
            </div>

            <div className="pt-4 border-t border-rule grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
              <div>
                <div className="text-ink-muted mb-1">Optimal Learners</div>
                <div className="text-ink font-medium">{selectedFeSpec.bestFor}</div>
              </div>
              <div>
                <div className="text-ink-muted mb-1">GPU Compute Kernel</div>
                <div className="text-ink font-medium">{selectedFeSpec.gpuKernel}</div>
              </div>
              <div>
                <div className="text-ink-muted mb-1">Per-Fold Complexity</div>
                <div className="text-ink font-mono">
                  <MathTex tex={selectedFeSpec.complexity} />
                </div>
              </div>
            </div>
          </div>

          {/* Right 5 cols: Mathematical Pitfall Guardrail */}
          <div className="lg:col-span-5 border border-rule rounded-lg p-6 bg-surface-subtle flex flex-col justify-between space-y-4">
            <div>
              <div className="text-xs font-semibold text-ink mb-2">
                Why Naive Full-Sample Demeaning Fails in Nonlinear DML
              </div>
              <p className="text-xs text-ink-secondary leading-relaxed mb-3">
                When <MathTex tex="g_0(X_{it})" /> is learned by trees or neural networks,
                demeaning <MathTex tex="Y_{it}" /> and <MathTex tex="X_{it}" /> before fitting
                introduces functional-form bias:
              </p>
              <div className="bg-surface border border-rule rounded-md px-4 py-3 text-xs text-ink mb-3">
                <MathTex
                  tex="\mathbb{E}\!\bigl[Y_{it} - \bar{Y}_i \mid X_{it} - \bar{X}_i\bigr] \;\neq\; g_0(X_{it} - \bar{X}_i)"
                  display
                />
              </div>
              <p className="text-xs text-ink-secondary leading-relaxed">
                Moreover, computing <MathTex tex="\bar{Y}_i" /> or <MathTex tex="\bar{X}_i" />{' '}
                across all periods prior to cross-fitting leaks held-out test observations into the
                training folds, violating the Neyman orthogonality rate condition.
              </p>
            </div>
            <div className="pt-4 border-t border-rule text-xs text-ink-strong space-y-1.5">
              <div className="font-semibold text-ink">paneldml Enforcement Rule</div>
              <p className="leading-relaxed text-ink-secondary">
                All four strategies execute strictly inside the training partition{' '}
                <MathTex tex="\mathcal{I}_{-k}" />. Pair{' '}
                <span className="font-mono text-ink">within</span> with linear/spline bases
                and <span className="font-mono text-ink">cre</span> /{' '}
                <span className="font-mono text-ink">ife</span> with tree or neural learners.
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* MODULE B: Interactive Leakage-Free Panel Cross-Fitting Lab */}
      <div className="pt-10 border-t border-rule">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-6">
          <div>
            <h3 className="text-lg font-bold text-ink">
              Module B. Leakage-Free Panel Cross-Fitting Lab
            </h3>
            <p className="text-xs text-ink-muted mt-1">
              Parameter <span className="font-mono text-ink-strong">resampling</span> · Click any
              cell in the <MathTex tex="N \times T" /> panel matrix to inspect active test fold
              assignment, valid training observations, and purged leakage buffers.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
            {(
              [
                ['unit_kfold', 'unit_kfold'],
                ['block_time_kfold', 'block_time_kfold'],
                ['two_way_kfold', 'two_way_kfold'],
                ['rolling_origin', 'rolling_origin'],
              ] as [ResamplingId, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setResampling(id)}
                className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  resampling === id
                    ? 'bg-surface text-ink shadow-xs'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Left Controls (4 cols) */}
          <div className="lg:col-span-4 border border-rule rounded-lg p-6 bg-surface-subtle space-y-5">
            <div>
              <div className="text-xs font-semibold text-ink mb-1">
                Active Strategy Semantics
              </div>
              <p className="text-xs text-ink-secondary leading-relaxed">
                {resampling === 'unit_kfold' &&
                  'Partitions strictly by entity ID i. Guarantees zero serial correlation leakage across folds; optimal for micro-panels where N >> T.'}
                {resampling === 'block_time_kfold' &&
                  'Partitions the time dimension into contiguous blocks with a purging/embargo buffer of p periods. Essential for LPDML where p >= H prevents lead outcomes from overlapping test periods.'}
                {resampling === 'two_way_kfold' &&
                  'Checkerboard (Product K-Fold): Simultaneously splits entities into K_N folds and periods into K_T folds. Test cell (I_k, T_l) trains exclusively on (I_{-k}, T_{-l}), blocking both serial correlation and common time-shock leakage.'}
                {resampling === 'rolling_origin' &&
                  'Causal expanding or sliding temporal splits ensuring future observations never inform past nuisance estimates in macro-panels and forecasting.'}
              </p>
            </div>

            <div className="space-y-4 pt-4 border-t border-rule">
              {(resampling === 'unit_kfold' || resampling === 'two_way_kfold') && (
                <div>
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <label htmlFor="k-units-range" className="font-medium text-ink-strong">
                      Entity Folds (<span className="font-mono">K_N</span>)
                    </label>
                    <span className="font-mono font-semibold text-ink tabular-nums">
                      {kUnits} folds
                    </span>
                  </div>
                  <input
                    id="k-units-range"
                    type="range"
                    min={2}
                    max={5}
                    value={kUnits}
                    onChange={(e) => setKUnits(Number(e.target.value))}
                    className="w-full accent-accent cursor-pointer"
                  />
                </div>
              )}

              {resampling !== 'unit_kfold' && (
                <div>
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <label htmlFor="k-time-range" className="font-medium text-ink-strong">
                      Time Folds (<span className="font-mono">K_T</span>)
                    </label>
                    <span className="font-mono font-semibold text-ink tabular-nums">
                      {kTime} blocks
                    </span>
                  </div>
                  <input
                    id="k-time-range"
                    type="range"
                    min={2}
                    max={4}
                    value={kTime}
                    onChange={(e) => setKTime(Number(e.target.value))}
                    className="w-full accent-accent cursor-pointer"
                  />
                </div>
              )}

              {(resampling === 'block_time_kfold' || resampling === 'rolling_origin') && (
                <div>
                  <div className="flex items-center justify-between text-xs mb-1.5">
                    <label htmlFor="embargo-range" className="font-medium text-ink-strong">
                      Embargo / Purging Buffer (<span className="font-mono">p</span>)
                    </label>
                    <span className="font-mono font-semibold text-warn tabular-nums">
                      {embargo} periods
                    </span>
                  </div>
                  <input
                    id="embargo-range"
                    type="range"
                    min={0}
                    max={4}
                    value={embargo}
                    onChange={(e) => setEmbargo(Number(e.target.value))}
                    className="w-full accent-accent cursor-pointer"
                  />
                </div>
              )}

              {resampling === 'rolling_origin' && (
                <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-md">
                  {(['expanding', 'sliding'] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setRollingWindow(mode)}
                      className={`flex-1 py-1.5 text-xs font-medium rounded transition-colors capitalize cursor-pointer ${
                        rollingWindow === mode
                          ? 'bg-surface text-ink shadow-xs'
                          : 'text-ink-secondary hover:text-ink'
                      }`}
                    >
                      {mode} window
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Live Cell Count Readout */}
            <div className="pt-4 border-t border-rule grid grid-cols-2 gap-3 text-xs">
              <div>
                <div className="text-ink-muted">Training Obs</div>
                <div className="font-mono text-base font-semibold text-ink tabular-nums">
                  {counts.train}{' '}
                  <span className="text-xs font-normal text-ink-muted">
                    ({Math.round((counts.train / (N_UNITS * T_PERIODS)) * 100)}%)
                  </span>
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Held-Out Test Obs</div>
                <div className="font-mono text-base font-semibold text-accent tabular-nums">
                  {counts.test}{' '}
                  <span className="text-xs font-normal text-ink-muted">
                    ({Math.round((counts.test / (N_UNITS * T_PERIODS)) * 100)}%)
                  </span>
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Purged / Embargo</div>
                <div className="font-mono text-base font-semibold text-warn tabular-nums">
                  {counts.embargo}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Leakage-Blocked</div>
                <div className="font-mono text-base font-semibold text-ink-muted tabular-nums">
                  {counts.leakage_blocked}
                </div>
              </div>
            </div>
          </div>

          {/* Right N x T Panel Grid Visualizer (8 cols) */}
          <div className="lg:col-span-8 border border-rule rounded-lg p-6 bg-surface">
            <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
              <div className="text-xs font-mono text-ink-strong">
                Active Evaluation Fold:{' '}
                <span className="font-semibold text-ink">
                  {resampling === 'unit_kfold' && `Entity Fold I_${clampedUnitFold + 1}`}
                  {resampling === 'block_time_kfold' &&
                    `Time Block T_${clampedTimeFold + 1} (embargo p=${embargo})`}
                  {resampling === 'two_way_kfold' &&
                    `Cell (I_${clampedUnitFold + 1}, T_${clampedTimeFold + 1}) -> Train on (I_-${clampedUnitFold + 1}, T_-${clampedTimeFold + 1})`}
                  {resampling === 'rolling_origin' &&
                    `Forecast Block T_${Math.max(1, clampedTimeFold) + 1} (${rollingWindow})`}
                </span>
              </div>
              {/* Legend: clean square swatches with text labels */}
              <div className="flex flex-wrap items-center gap-4 text-xs text-ink-secondary">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-xs bg-accent inline-block" aria-hidden="true" />
                  Test (OOF Score)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-xs bg-positive-soft border border-emerald-400 inline-block" aria-hidden="true" />
                  Valid Train
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-xs bg-warn-soft border border-amber-400 inline-block" aria-hidden="true" />
                  Embargo Buffer
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-3 rounded-xs bg-surface-muted border border-rule-strong inline-block" aria-hidden="true" />
                  Excluded / Blocked
                </span>
              </div>
            </div>

            <div className="overflow-x-auto">
              <div className="min-w-[560px]">
                {/* Time Period Column Header */}
                <div className="grid grid-cols-[64px_repeat(16,minmax(0,1fr))] gap-1 mb-1.5 items-center">
                  <div className="text-[11px] font-mono text-ink-muted">i \ t</div>
                  {Array.from({ length: T_PERIODS }).map((_, t) => (
                    <div
                      key={t}
                      className="text-center text-[11px] font-mono text-ink-muted tabular-nums"
                    >
                      t{t + 1}
                    </div>
                  ))}
                </div>

                {/* Entity Rows */}
                <div className="space-y-1">
                  {grid.map((row, i) => (
                    <div
                      key={i}
                      className="grid grid-cols-[64px_repeat(16,minmax(0,1fr))] gap-1 items-center"
                    >
                      <div className="text-[11px] font-mono text-ink-muted tabular-nums">
                        Unit {i + 1}
                      </div>
                      {row.map((role, t) => {
                        const cellClass =
                          role === 'test'
                            ? 'bg-accent border-accent text-white'
                            : role === 'train'
                              ? 'bg-positive-soft border-positive-border hover:bg-positive-soft text-positive'
                              : role === 'embargo'
                                ? 'bg-warn-soft border-warn-border text-warn'
                                : 'bg-surface-muted border-rule text-ink-muted';

                        const symbol =
                          role === 'test'
                            ? 'E'
                            : role === 'train'
                              ? 'T'
                              : role === 'embargo'
                                ? 'P'
                                : '×';

                        return (
                          <button
                            key={t}
                            type="button"
                            onClick={() => handleCellClick(i, t)}
                            title={`Unit ${i + 1}, Period t${t + 1}: ${role.replace('_', ' ')}`}
                            className={`h-7 rounded-xs border text-[10px] font-mono font-medium transition-colors cursor-pointer flex items-center justify-center ${cellClass}`}
                          >
                            {symbol}
                          </button>
                        );
                      })}
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="mt-4 pt-3 border-t border-rule-subtle flex flex-wrap items-center justify-between gap-2 text-xs text-ink-muted">
              <span>
                Symbols: <strong className="font-mono text-ink-strong">E</strong> Evaluate Test Fold
                · <strong className="font-mono text-ink-strong">T</strong> Train Nuisance ·{' '}
                <strong className="font-mono text-ink-strong">P</strong> Purged Embargo ·{' '}
                <strong className="font-mono text-ink-strong">×</strong> Leakage-Blocked
              </span>
              <span className="font-mono tabular-nums text-ink-secondary">
                10 entities × 16 periods = 160 cells
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* MODULE C: Panel-Valid Variance & Bootstrap Inference */}
      <div className="pt-10 border-t border-rule">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-6">
          <div>
            <h3 className="text-lg font-bold text-ink">
              Module C. Panel-Valid Variance &amp; Wild Multiplier Bootstrap
            </h3>
            <p className="text-xs text-ink-muted mt-1">
              Parameter <span className="font-mono text-ink-strong">vce</span> · Computed over
              out-of-fold orthogonal scores <MathTex tex="\hat{\psi}_{it}" /> without re-fitting ML
              learners.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
            {VCE_SPECS.map((v) => (
              <button
                key={v.id}
                type="button"
                onClick={() => setActiveVce(v.id)}
                className={`px-3.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  activeVce === v.id
                    ? 'bg-surface text-ink shadow-xs'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                {v.name.split(' ')[0]} {v.id === 'wild_bootstrap' ? 'Bootstrap' : v.id === 'cluster' ? 'CGM' : v.id.toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        <div className="border border-rule rounded-lg bg-surface p-6 md:p-8">
          <div className="flex flex-wrap items-baseline justify-between gap-4 mb-4">
            <h4 className="text-base font-bold text-ink">{selectedVceSpec.name}</h4>
            <span className="text-xs font-mono text-accent">{selectedVceSpec.code}</span>
          </div>

          <div className="bg-surface-subtle border border-rule rounded-md px-5 py-4 mb-6 text-ink">
            <MathTex tex={selectedVceSpec.formulaTex} display />
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-xs leading-relaxed">
            <div>
              <div className="font-semibold text-ink mb-1.5">Dependence Structure</div>
              <p className="text-ink-secondary">{selectedVceSpec.useCase}</p>
            </div>
            <div>
              <div className="font-semibold text-ink mb-1.5">
                Finite-Sample &amp; Kernel Precision
              </div>
              <p className="text-ink-secondary">{selectedVceSpec.finiteSampleDetail}</p>
            </div>
            <div>
              <div className="font-semibold text-ink mb-1.5">
                Rust / GPU Execution Path
              </div>
              <p className="text-ink-secondary">{selectedVceSpec.gpuAcceleration}</p>
            </div>
          </div>
        </div>
      </div>

      {/* Live IFE & HAC Core Verifier */}
      <IfeHacLab activeFe={activeFe} activeVce={activeVce} />
    </section>
  );
}

import {
  Award,
  Check,
  Copy,
  Image as ImageIcon,
  Play,
  RotateCcw,
  ShieldAlert,
  Timer,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { downloadRefereeScorecardPng } from '../utils/socialCardRenderer';

interface ChallengeQuestion {
  id: string;
  tag: string;
  scenario: string;
  codeSnippet: string;
  options: { id: string; text: string }[];
  correctId: string;
  explanation: string;
  paneldmlFix: string;
}

const QUESTIONS: ChallengeQuestion[] = [
  {
    id: 'q1_fe_leak',
    tag: 'Trap 01 · Fixed-Effect Leakage',
    scenario:
      'An applied paper demeaned Y, D, and X by firm & year across the full panel before running 5-fold cross-fitting with LightGBM.',
    codeSnippet: `df_dm = df.groupby("firm_id").transform(lambda s: s - s.mean())\ndml = DoubleMLPLR(df_dm, ml_l=LGBMRegressor(), n_folds=5).fit()`,
    options: [
      { id: 'a', text: 'Valid: within-demeaning is linear and never leaks out-of-fold labels.' },
      {
        id: 'b',
        text: 'Invalid: full-sample unit means leak test-fold outcomes into training nuisance learners, violating Neyman orthogonality.',
      },
      { id: 'c', text: 'Only invalid if T > 50; harmless in short micro panels.' },
    ],
    correctId: 'b',
    explanation:
      'Full-sample demeaning uses test-fold Y_it to compute the entity mean subtracted from training rows. Nonlinear learners (GBDT/RF) memorize the entity offset and bias θ̂.',
    paneldmlFix: 'fe_strategy="within" (fold-isolated Symmetric Kaczmarz CG inside each fold)',
  },
  {
    id: 'q2_lp_embargo',
    tag: 'Trap 02 · Dynamic Horizon Leakage',
    scenario:
      'A macro study estimates Local Projections at horizon h = 4 years using contiguous 5-block time cross-fitting with embargo = 0.',
    codeSnippet: `lp = LPDML(df, y="gdp_growth", d="rate_shock", horizons=[0, 1, 2, 3, 4], resampling="block_time_kfold", embargo=0)`,
    options: [
      { id: 'a', text: 'Valid: contiguous time blocks completely isolate serial correlation.' },
      { id: 'b', text: 'Invalid: overlapping h-step outcome Y_{i,t+4} leaks across block boundaries; requires embargo e_h >= h + 1.' },
      { id: 'c', text: 'Invalid only when using ElasticNet; tree models are unaffected.' },
    ],
    correctId: 'b',
    explanation:
      'At horizon h = 4, training observations near the fold boundary share future outcome shocks with adjacent test observations. A temporal buffer of at least h + 1 periods is mandatory.',
    paneldmlFix: 'LPDML automatic horizon embargo (e_h = max(embargo, h + 1))',
  },
  {
    id: 'q3_common_shock',
    tag: 'Trap 03 · Common Macro Shocks',
    scenario:
      'A country-year panel (N = 140, T = 25) shows Pesaran CD = 18.4 (p < 0.001) on DML residuals, yet reports 1-way unit-clustered standard errors.',
    codeSnippet: `fit = PLPR(df, y="tfp", d="tariff", fe=["country", "year"], vce="cluster_1way")`,
    options: [
      { id: 'a', text: 'Valid: including year fixed effects removes all cross-sectional dependence.' },
      { id: 'b', text: 'Invalid: heterogeneous factor loadings λ_i′f_t survive additive year FEs, collapsing 1-way cluster coverage.' },
      { id: 'c', text: 'Fix by raising n_folds from 5 to 20.' },
    ],
    correctId: 'b',
    explanation:
      'Additive time FEs only remove homogeneous shocks (λ_i = 1). When units load heterogeneously on macro factors, 1-way cluster SEs collapse to ~50–65% empirical coverage.',
    paneldmlFix: 'fe_strategy="ife" (Bai EM-SVD + IC_p2) + vce="scc" (Driscoll–Kraay)',
  },
  {
    id: 'q4_simultaneous',
    tag: 'Trap 04 · Multiple-Horizon Band Coverage',
    scenario:
      'An event-study / LPDML figure plots pointwise ±1.96×SE bands across 12 horizons and claims uniform 95% confidence for the entire trajectory.',
    codeSnippet: `ci_lo, ci_hi = theta_h - 1.96 * se_h, theta_h + 1.96 * se_h  # across h = 0..11`,
    options: [
      { id: 'a', text: 'Invalid: pointwise bands suffer severe family-wise under-coverage (~58% uniform); requires simultaneous sup-t wild cluster bands.' },
      { id: 'b', text: 'Valid whenever standard errors are clustered two-way.' },
      { id: 'c', text: 'Valid if Mammen weights are replaced by Gaussian noise.' },
    ],
    correctId: 'a',
    explanation:
      'Pointwise 1.96 bands only cover a single pre-specified horizon at 95%. Joint trajectory inference requires the (1−α) quantile of max_h |t_h^{(b)}| from a wild cluster multiplier bootstrap.',
    paneldmlFix: 'wild_boot=2000, weights="mammen" -> simultaneous sup-t uniform bands',
  },
  {
    id: 'q5_attrition',
    tag: 'Trap 05 · Selective Firm Exit',
    scenario:
      'In a 10-year firm panel, 34% of low-productivity firms exit after receiving a credit shock. The analyst drops exiting firms and estimates unweighted PLPR.',
    codeSnippet: `balanced = df.groupby("firm_id").filter(lambda g: len(g) == 10)\nPLPR(balanced, y="log_sales", d="credit_shock", fe=["firm_id", "year"]).fit()`,
    options: [
      { id: 'a', text: 'Valid: balanced panels eliminate finite-sample Nickell bias.' },
      { id: 'b', text: 'Invalid: conditioning on survival R_it = 1 opens a collider path; requires cross-fitted Hájek survival IPCW weights.' },
      { id: 'c', text: 'Valid as long as firm fixed effects are absorbed.' },
    ],
    correctId: 'b',
    explanation:
      'Selecting on post-treatment survival R_it = 1 induces collider selection bias even with two-way fixed effects. Cross-fitted Inverse Probability of Censoring Weighting restores consistency.',
    paneldmlFix: 'IPCW_Panel (Hájek-stabilized cross-fitted survival weights)',
  },
];

export function RefereeChallengeLab() {
  const [started, setStarted] = useState(false);
  const [timedMode, setTimedMode] = useState(true);
  const [secondsLeft, setSecondsLeft] = useState(60);
  const [currentIdx, setCurrentIdx] = useState(0);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [finished, setFinished] = useState(false);
  const [copiedCard, setCopiedCard] = useState(false);

  useEffect(() => {
    if (!started || finished || !timedMode) return;
    if (secondsLeft <= 0) {
      setFinished(true);
      return;
    }
    const id = window.setInterval(() => {
      setSecondsLeft((prev) => Math.max(0, prev - 1));
    }, 1000);
    return () => window.clearInterval(id);
  }, [started, finished, timedMode, secondsLeft]);

  const score = QUESTIONS.reduce(
    (acc, q) => acc + (answers[q.id] === q.correctId ? 1 : 0),
    0
  );

  const verdict =
    score === 5
      ? { label: 'Accept as Is · Senior Journal Referee', color: 'text-positive' }
      : score >= 3
      ? { label: 'Minor Revision · Sharp Applied Econometrician', color: 'text-accent' }
      : { label: 'Desk Reject Risk · Review Panel DML Traps', color: 'text-accent' };

  const currentQ = QUESTIONS[currentIdx];
  const selectedOpt = answers[currentQ.id];

  const handleStart = () => {
    setStarted(true);
    setFinished(false);
    setAnswers({});
    setCurrentIdx(0);
    setSecondsLeft(60);
  };

  const handleSelect = (optId: string) => {
    if (answers[currentQ.id]) return;
    setAnswers((prev) => ({ ...prev, [currentQ.id]: optId }));
  };

  const handleNext = () => {
    if (currentIdx + 1 < QUESTIONS.length) {
      setCurrentIdx((i) => i + 1);
    } else {
      setFinished(true);
    }
  };

  const handleCopyScorecard = () => {
    const grid = QUESTIONS.map((q) => (answers[q.id] === q.correctId ? '■' : '□')).join(' ');
    const text = `paneldml Referee Stress-Test Challenge: ${score}/5 (${verdict.label})\n${grid} · ${timedMode ? `${60 - secondsLeft}s` : 'Untimed'}\nCan you spot the 5 panel DML identification & inference traps?`;
    navigator.clipboard?.writeText(text);
    setCopiedCard(true);
    window.setTimeout(() => setCopiedCard(false), 1800);
  };

  return (
    <div className="pt-10 border-t border-rule space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-mono text-accent font-semibold mb-1">
            Interactive Diagnostic Challenge · 5 Empirical Traps
          </p>
          <h3 className="text-lg font-bold text-ink flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-accent" aria-hidden="true" />
            <span>60-Second &ldquo;Referee Stress-Test&rdquo; Panel DML Challenge</span>
          </h3>
          <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
            Spot the five classic mistakes that trigger desk rejections when applying cross-sectional
            Double Machine Learning to longitudinal panels—and generate a shareable referee scorecard.
          </p>
        </div>

        <div className="flex items-center gap-3">
          {!started && (
            <label className="inline-flex items-center gap-2 text-xs text-ink-secondary cursor-pointer">
              <input
                type="checkbox"
                checked={timedMode}
                onChange={(e) => setTimedMode(e.target.checked)}
                className="accent-accent cursor-pointer"
              />
              <span>60s Timer</span>
            </label>
          )}
          {started && timedMode && !finished && (
            <div className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono font-semibold text-ink bg-surface-muted border border-rule rounded-md tabular-nums">
              <Timer className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
              <span>{secondsLeft}s remaining</span>
            </div>
          )}
          {started && (
            <button
              type="button"
              onClick={handleStart}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-secondary hover:text-ink bg-surface border border-rule rounded-md whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Restart</span>
            </button>
          )}
        </div>
      </div>

      {!started && (
        <div className="border border-rule rounded-lg bg-surface-subtle p-6 flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div className="space-y-1.5 max-w-2xl">
            <div className="text-sm font-bold text-ink">
              Can you catch all 5 panel DML identification &amp; inference flaws?
            </div>
            <p className="text-xs text-ink-secondary leading-relaxed">
              Covers full-sample FE leakage, un-embargoed Local Projections, common-shock Pesaran CD
              failure, pointwise vs. simultaneous sup-t bands, and selective firm exit collider bias.
            </p>
          </div>
          <button
            type="button"
            onClick={handleStart}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-xs font-semibold text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Start Referee Stress-Test</span>
          </button>
        </div>
      )}

      {started && !finished && (
        <div className="border border-rule rounded-lg bg-surface overflow-hidden">
          <div className="px-6 py-3.5 bg-surface-subtle border-b border-rule flex items-center justify-between text-xs font-mono">
            <span className="font-semibold text-accent">{currentQ.tag}</span>
            <span className="text-ink-muted tabular-nums">
              Case {currentIdx + 1} / {QUESTIONS.length} · Score {score}
            </span>
          </div>

          <div className="p-6 space-y-5">
            <p className="text-sm font-medium text-ink leading-relaxed">{currentQ.scenario}</p>
            <pre className="p-4 rounded-md bg-code-bg text-code-ink font-mono text-xs overflow-x-auto leading-relaxed">
              <code>{currentQ.codeSnippet}</code>
            </pre>

            <div className="space-y-2">
              {currentQ.options.map((opt) => {
                const isChosen = selectedOpt === opt.id;
                const isRight = opt.id === currentQ.correctId;
                let style = 'border-rule bg-surface hover:border-rule-strong text-ink-strong';
                if (selectedOpt) {
                  if (isRight) style = 'border-positive-border bg-positive-soft text-ink';
                  else if (isChosen) style = 'border-accent bg-accent-soft text-ink';
                  else style = 'border-rule bg-surface-subtle text-ink-muted';
                }
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => handleSelect(opt.id)}
                    className={`w-full text-left px-4 py-3 rounded-md border text-xs leading-relaxed transition-colors cursor-pointer ${style}`}
                  >
                    <span className="font-mono font-bold mr-2 uppercase">{opt.id}.</span>
                    {opt.text}
                  </button>
                );
              })}
            </div>

            {selectedOpt && (
              <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-2 text-xs">
                <div className="font-semibold text-ink">
                  {selectedOpt === currentQ.correctId
                    ? 'Correct Referee Diagnosis'
                    : 'Missed Trap — Referee Explanation'}
                </div>
                <p className="text-ink-secondary leading-relaxed">{currentQ.explanation}</p>
                <div className="font-mono text-[11px] text-accent pt-1">
                  paneldml Remediation: {currentQ.paneldmlFix}
                </div>
                <div className="pt-2">
                  <button
                    type="button"
                    onClick={handleNext}
                    className="px-4 py-1.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md cursor-pointer"
                  >
                    {currentIdx + 1 < QUESTIONS.length ? 'Next Case →' : 'View Final Scorecard'}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {finished && (
        <div className="border border-rule rounded-lg bg-surface p-6 space-y-5">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-rule">
            <div className="space-y-1">
              <div className="flex items-center gap-2 text-xs font-mono text-ink-muted">
                <Award className="w-4 h-4 text-accent" aria-hidden="true" />
                <span>Referee Stress-Test Complete</span>
              </div>
              <div className={`text-xl font-bold ${verdict.color}`}>
                Score: {score} / {QUESTIONS.length} — {verdict.label}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  const activeTheme =
                    typeof document !== 'undefined' &&
                    document.documentElement.classList.contains('dark')
                      ? 'dark'
                      : 'cream';
                  downloadRefereeScorecardPng(
                    {
                      score,
                      total: QUESTIONS.length,
                      verdict: verdict.label,
                      elapsedLabel: timedMode ? `${60 - secondsLeft}s` : 'Untimed',
                      results: QUESTIONS.map((q) => ({
                        tag: q.tag,
                        passed: answers[q.id] === q.correctId,
                      })),
                    },
                    activeTheme
                  );
                }}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md whitespace-nowrap shrink-0 cursor-pointer"
              >
                <ImageIcon className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Download 1200×630 Scorecard (PNG)</span>
              </button>
              <button
                type="button"
                onClick={handleCopyScorecard}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md whitespace-nowrap shrink-0 cursor-pointer"
              >
                {copiedCard ? (
                  <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
                ) : (
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                )}
                <span>{copiedCard ? 'Text Copied' : 'Copy Text Summary'}</span>
              </button>
              <button
                type="button"
                onClick={handleStart}
                className="px-3.5 py-2 text-xs font-medium text-ink-strong bg-surface-muted hover:bg-surface-muted rounded-md whitespace-nowrap shrink-0 cursor-pointer"
              >
                Try Again
              </button>
            </div>
          </div>

          <div className="divide-y divide-rule-subtle text-xs">
            {QUESTIONS.map((q) => {
              const ok = answers[q.id] === q.correctId;
              return (
                <div key={q.id} className="py-2.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                  <div>
                    <span className={`font-mono font-bold mr-2 ${ok ? 'text-positive' : 'text-accent'}`}>
                      {ok ? 'PASS' : 'MISS'}
                    </span>
                    <span className="font-semibold text-ink">{q.tag}</span>
                  </div>
                  <span className="font-mono text-[11px] text-accent">{q.paneldmlFix}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

import { ArrowRightLeft, Check, Copy } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';

interface ParsedRegression {
  sourceKind: 'fixest' | 'reghdfe' | 'ivreghdfe' | 'doubleml' | 'xtscc' | 'csdid' | 'irm' | 'generic';
  estimator: 'PLPR' | 'PLPIV' | 'LPDML' | 'IRM' | 'StaggeredDiD';
  y: string;
  d: string;
  x: string[];
  fe: string[];
  z: string[];
  cohort: string;
  cluster: string[];
  vce: 'cluster' | 'scc';
  feStrategy: 'within' | 'cre' | 'ife';
  warnings: string[];
}

const PRESET_INPUTS: { id: string; label: string; code: string }[] = [
  {
    id: 'fixest',
    label: 'R fixest::feols',
    code: 'feols(log_emp ~ log_wage + log_cap + log_out | firm_id + year, data = empl_uk, cluster = ~firm_id + year)',
  },
  {
    id: 'reghdfe',
    label: 'Stata reghdfe',
    code: 'reghdfe log_output robot_intensity capital labor rd_share, absorb(firm_id industry#year) vce(cluster firm_id year)',
  },
  {
    id: 'ivreghdfe',
    label: 'Stata ivreghdfe (Bartik)',
    code: 'ivreghdfe emp_growth manuf_share pop_share (robot_shock = eu_robots), absorb(czone decade) cluster(state decade)',
  },
  {
    id: 'csdid',
    label: 'R did::att_gt / Stata csdid',
    code: 'att_gt(yname = "log_emp", tname = "year", idname = "county_id", gname = "first_treat", xformla = ~ pop_growth + mfg_share, data = df)',
  },
  {
    id: 'irm',
    label: 'Binary DoubleMLIRM',
    code: 'DoubleMLIRM(dml_data, y_col="log_wage", d_cols="job_training", x_cols=["age", "educ", "tenure"], score="ATE", n_folds=5)',
  },
  {
    id: 'doubleml',
    label: 'Python DoubleML (IID)',
    code: 'DoubleMLPLR(dml_data, y_col="log_rgdp", d_cols="inv_shock", x_cols=["lag_gdp", "hc", "openness"], n_folds=5)',
  },
  {
    id: 'xtscc',
    label: 'Stata xtscc (DK)',
    code: 'xtscc log_rgdp inv_share human_cap trade_open, fe',
  },
];

function cleanTokens(raw: string): string[] {
  return raw
    .split(/[+,\s]+/)
    .map((t) => t.replace(/['"`()~[\]]/g, '').trim())
    .filter((t) => t.length > 0 && t !== '1' && t !== '0');
}

function parseLegacyRegression(rawInput: string): ParsedRegression {
  const text = rawInput.trim();
  const lower = text.toLowerCase();

  let sourceKind: ParsedRegression['sourceKind'] = 'generic';
  let estimator: ParsedRegression['estimator'] = 'PLPR';
  let y = 'y';
  let d = 'd';
  let x: string[] = ['x1', 'x2'];
  let fe: string[] = ['unit_id', 'year'];
  let z: string[] = [];
  let cohort = 'first_treat';
  let cluster: string[] = ['unit_id', 'year'];
  let vce: 'cluster' | 'scc' = 'cluster';
  let feStrategy: 'within' | 'cre' | 'ife' = 'within';
  const warnings: string[] = [];

  if (lower.includes('att_gt') || lower.startsWith('csdid')) {
    sourceKind = 'csdid';
    estimator = 'StaggeredDiD';
    const yM = text.match(/yname\s*=\s*["']([^"']+)["']/i);
    const tM = text.match(/tname\s*=\s*["']([^"']+)["']/i);
    const iM = text.match(/idname\s*=\s*["']([^"']+)["']/i);
    const gM = text.match(/gname\s*=\s*["']([^"']+)["']/i);
    const xM = text.match(/xformla\s*=\s*~([^,)]+)/i);
    y = yM ? yM[1] : cleanTokens(text.replace(/^csdid\s+/i, '').split(',')[0])[0] ?? 'y';
    d = 'treated';
    if (xM) x = cleanTokens(xM[1]);
    fe = [iM?.[1] ?? 'county_id', tM?.[1] ?? 'year'];
    cohort = gM?.[1] ?? 'first_treat';
    cluster = [fe[0]];
    warnings.push(
      'Upgraded staggered DiD call to cross-fitted Doubly Robust StaggeredDiD with clean not-yet-treated pools and simultaneous sup-t wild bootstrap bands.'
    );
  } else if (lower.includes('doublemlirm') || lower.includes('teffects')) {
    sourceKind = 'irm';
    estimator = 'IRM';
    const yM = text.match(/y_col\s*=\s*["']([^"']+)["']/i);
    const dM = text.match(/d_cols?\s*=\s*["']([^"']+)["']/i);
    const xM = text.match(/x_cols\s*=\s*\[([^\]]+)\]/i);
    if (yM) y = yM[1];
    if (dM) d = dM[1];
    if (xM) x = cleanTokens(xM[1]);
    feStrategy = 'cre';
    warnings.push(
      'Binary treatment IRM enforces CRE (Mundlak-Chamberlain) rather than Within-demeaning to preserve support D in {0, 1}, paired with Hajek IPW & propensity trimming.'
    );
  } else if (lower.includes('feols(') || lower.includes('fepois(')) {
    sourceKind = 'fixest';
    const formulaMatch = text.match(/fe(?:ols|pois)\(\s*([^,)]+)/i);
    if (formulaMatch) {
      const parts = formulaMatch[1].split('|').map((s) => s.trim());
      const lhsRhs = parts[0].split('~');
      if (lhsRhs.length === 2) {
        y = lhsRhs[0].trim();
        const rhsTerms = cleanTokens(lhsRhs[1]);
        if (rhsTerms.length > 0) {
          d = rhsTerms[0];
          x = rhsTerms.slice(1);
        }
      }
      if (parts[1]) fe = cleanTokens(parts[1]);
      if (parts[2] && parts[2].includes('~')) {
        estimator = 'PLPIV';
        const ivParts = parts[2].split('~');
        if (ivParts[0].trim()) d = ivParts[0].trim();
        z = cleanTokens(ivParts[1]);
      }
    }
    const clMatch = text.match(/cluster\s*=\s*~?\s*([^,)]+)/i);
    if (clMatch) cluster = cleanTokens(clMatch[1]);
    if (lower.includes('dk') || lower.includes('driscoll')) {
      vce = 'scc';
      feStrategy = 'ife';
    }
    warnings.push(
      'Upgraded linear OLS controls to fold-isolated cross-fitted ML nuisances while preserving exact HDFE & multi-way CGM clustering.'
    );
  } else if (lower.startsWith('ivreghdfe')) {
    sourceKind = 'ivreghdfe';
    estimator = 'PLPIV';
    const [mainPart, optsPart = ''] = text.split(',');
    const ivParen = mainPart.match(/\(([^=]+)=([^)]+)\)/);
    if (ivParen) {
      d = cleanTokens(ivParen[1])[0] ?? 'd';
      z = cleanTokens(ivParen[2]);
    }
    const beforeIv = mainPart.replace(/^ivreghdfe\s+/i, '').replace(/\([^)]+\)/, '').trim();
    const vars = cleanTokens(beforeIv);
    if (vars.length > 0) y = vars[0];
    if (vars.length > 1) x = vars.slice(1);
    const absMatch = optsPart.match(/absorb\(([^)]+)\)/i);
    if (absMatch) fe = cleanTokens(absMatch[1]);
    const clMatch = optsPart.match(/(?:vce\(\s*cluster|cluster)\s*\(?([^)]+)\)/i);
    if (clMatch) cluster = cleanTokens(clMatch[1]);
    warnings.push(
      'Replaced linear 2SLS controls with orthogonal PLPIV + automatic multi-way clustered Wald F, Anderson–Rubin χ², and Olea–Pflueger weak-IV safeguards.'
    );
  } else if (lower.startsWith('reghdfe')) {
    sourceKind = 'reghdfe';
    const [mainPart, optsPart = ''] = text.split(',');
    const vars = cleanTokens(mainPart.replace(/^reghdfe\s+/i, ''));
    if (vars.length >= 2) {
      y = vars[0];
      d = vars[1];
      x = vars.slice(2);
    }
    const absMatch = optsPart.match(/absorb\(([^)]+)\)/i);
    if (absMatch) fe = cleanTokens(absMatch[1]);
    const clMatch = optsPart.match(/vce\(\s*cluster\s+([^)]+)\)/i);
    if (clMatch) cluster = cleanTokens(clMatch[1]);
    else {
      cluster = fe.slice(0, 2);
      warnings.push('No multi-way vce(cluster ...) detected; added 2-way CGM clustering over FE IDs.');
    }
    warnings.push(
      'Replaced full-sample linear projection with fold-isolated Symmetric Kaczmarz CG HDFE + two-way checkerboard cross-fitting.'
    );
  } else if (lower.includes('doubleml')) {
    sourceKind = 'doubleml';
    const yM = text.match(/y_col\s*=\s*["']([^"']+)["']/i);
    const dM = text.match(/d_cols?\s*=\s*["']([^"']+)["']/i);
    const xM = text.match(/x_cols\s*=\s*\[([^\]]+)\]/i);
    if (yM) y = yM[1];
    if (dM) d = dM[1];
    if (xM) x = cleanTokens(xM[1]);
    feStrategy = 'cre';
    warnings.push(
      'CRITICAL FIX: Replaced IID K-fold splitting (serial/common-shock leakage) and HC1 SEs with two_way_kfold + fold-isolated CRE + 2-way CGM clustering.'
    );
  } else if (lower.startsWith('xtscc')) {
    sourceKind = 'xtscc';
    vce = 'scc';
    feStrategy = 'ife';
    const [mainPart] = text.split(',');
    const vars = cleanTokens(mainPart.replace(/^xtscc\s+/i, ''));
    if (vars.length >= 2) {
      y = vars[0];
      d = vars[1];
      x = vars.slice(2);
    }
    fe = ['country_id', 'year'];
    cluster = ['country_id', 'year'];
    warnings.push(
      'Preserved Driscoll–Kraay (SCC) covariance and upgraded additive FE to Bai Interactive Fixed Effects (IC_p2 rank selection) for heterogeneous macro shocks.'
    );
  } else {
    warnings.push(
      'Parsed generic specification into panel-native PLPR with fold-isolated HDFE, two_way_kfold, and 2-way CGM clustering.'
    );
  }

  if (x.length === 0) x = ['x1', 'x2'];
  if (fe.length === 0) fe = ['unit_id', 'year'];
  if (cluster.length === 0) cluster = fe.slice(0, 2);

  return { sourceKind, estimator, y, d, x, fe, z, cohort, cluster, vce, feStrategy, warnings };
}

export function RegressionTranspiler() {
  const [inputCode, setInputCode] = useState(() => {
    try {
      return window.localStorage?.getItem('paneldml_transpiler_cmd') || PRESET_INPUTS[0].code;
    } catch {
      return PRESET_INPUTS[0].code;
    }
  });
  const [outLang, setOutLang] = useState<'python' | 'r' | 'stata'>(() => {
    try {
      const saved = window.localStorage?.getItem('paneldml_transpiler_lang');
      return saved === 'r' || saved === 'stata' ? saved : 'python';
    } catch {
      return 'python';
    }
  });
  const [useJackknifeIfe, setUseJackknifeIfe] = useState(false);
  const [useLpDidClean, setUseLpDidClean] = useState(false);
  const [useRustGbdt, setUseRustGbdt] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    try {
      window.localStorage?.setItem('paneldml_transpiler_cmd', inputCode);
      window.localStorage?.setItem('paneldml_transpiler_lang', outLang);
    } catch {
      // Ignore storage restrictions
    }
  }, [inputCode, outLang]);

  const parsed = useMemo(() => parseLegacyRegression(inputCode), [inputCode]);

  const outputCode = useMemo(() => {
    const unitId = parsed.fe[0]?.split('#')[0] ?? 'unit_id';
    const timeId = parsed.fe[1]?.split('#').pop() ?? 'year';
    const fePy = parsed.fe.map((f) => `"${f}"`).join(', ');
    const xPy = parsed.x.map((v) => `"${v}"`).join(', ');
    const clPy = parsed.cluster.map((c) => `"${c}"`).join(', ');
    const zPy = parsed.z.map((v) => `"${v}"`).join(', ');
    const effectiveFe = useJackknifeIfe ? 'ife' : parsed.feStrategy;
    const effectiveEst = useLpDidClean ? 'LPDML' : parsed.estimator;
    const pyLearner = useRustGbdt ? 'pdml.GbdtSpec(n_estimators=120, max_depth=3)' : '"rust_lasso"';
    const rLearner = useRustGbdt ? '"rust_gbdt"' : '"rust_lasso"';
    const stataLearner = useRustGbdt ? 'rust_gbdt' : 'rust_lasso';

    if (outLang === 'python') {
      if (effectiveEst === 'StaggeredDiD') {
        return `import paneldml as pdml

fit = pdml.StaggeredDiD(
    data=df, y="${parsed.y}", d="${parsed.d}", x=[${xPy}],
    unit_id="${unitId}", time_id="${timeId}", cohort_id="${parsed.cohort}",
    control_group="not_yet_treated", min_event_time=-4, max_event_time=6,
    ml_m=${pyLearner}, ml_p="rust_lasso",
    k_unit_folds=4, n_boot=1000, seed=42,
).fit()
print(fit.event_study_dataframe())`;
      }
      if (effectiveEst === 'IRM') {
        return `import paneldml as pdml

fit = pdml.IRM(
    data=df, y="${parsed.y}", d="${parsed.d}", x=[${xPy}],
    unit_id="${unitId}", time_id="${timeId}",
    fe_strategy="cre", estimand="ate",
    ml_g0=${pyLearner}, ml_g1=${pyLearner}, ml_m="rust_lasso",
    resampling="unit_kfold", n_folds=5, cluster=[${clPy}], seed=42,
).fit()
print(f"ATE={fit.theta:.4f}, SE={fit.se:.4f}")`;
      }
      const extraLines: string[] = [];
      if (effectiveEst === 'PLPIV') extraLines.push(`    z=[${zPy || '"z1"'}],`);
      if (effectiveEst === 'LPDML') {
        extraLines.push(`    max_horizon=6, auto_horizon_embargo=True,`);
      }
      if (useJackknifeIfe) extraLines.push(`    jackknife_bias_correct=True,`);
      const vceLine =
        parsed.vce === 'scc'
          ? `    vce="driscoll_kraay", kernel="bartlett", bandwidth="nw94",`
          : `    vce="cluster", cluster=[${clPy}],`;

      return `import paneldml as pdml

fit = pdml.${effectiveEst}(
    data=df, y="${parsed.y}", d="${parsed.d}", x=[${xPy}],
${extraLines.join('\n')}${extraLines.length ? '\n' : ''}    fe=[${fePy}], unit_id="${unitId}", time_id="${timeId}",
    fe_strategy="${effectiveFe}",
    ml_y=${pyLearner}, ml_d=${pyLearner},
    resampling="two_way_kfold", n_folds=(5, 3), embargo=1,
${vceLine}
    seed=42,
).fit()
print(fit.summary())`;
    }

    if (outLang === 'r') {
      if (effectiveEst === 'StaggeredDiD') {
        return `library("paneldml")

fit <- paneldml_did(
  ${parsed.y} ~ ${parsed.d} | ${parsed.x.join(' + ')} | ${parsed.cohort} | ${unitId} + ${timeId},
  data = df, control_group = "not_yet_treated", ml_m = ${rLearner}, seed = 42L
)`;
      }
      if (effectiveEst === 'IRM') {
        return `library("paneldml")

fit <- paneldml_irm(
  ${parsed.y} ~ ${parsed.d} | ${parsed.x.join(' + ')} | ${unitId} + ${timeId},
  data = df, estimand = "ate", ml_g0 = ${rLearner}, ml_g1 = ${rLearner}, seed = 42L
)`;
      }
      const fn =
        effectiveEst === 'PLPIV' ? 'paneldml_plpiv' : effectiveEst === 'LPDML' ? 'lpdml' : 'plpr';
      const feR = parsed.fe.map((f) => f.replace('#', '^')).join(' + ');
      const xR = parsed.x.join(' + ');
      const ivPart = effectiveEst === 'PLPIV' ? ` | ${parsed.z.join(' + ') || 'z1'}` : '';
      const clR = parsed.cluster.map((c) => `"${c}"`).join(', ');
      const extras: string[] = [];
      if (effectiveEst === 'LPDML') {
        extras.push(`  max_horizon = 6L, auto_horizon_embargo = TRUE,`);
      }
      if (useJackknifeIfe) extras.push(`  jackknife_bias_correct = TRUE,`);
      const vceR =
        parsed.vce === 'scc'
          ? `  vce = "driscoll_kraay", kernel = "bartlett",`
          : `  vce = "cluster", cluster = c(${clR}),`;

      return `library("paneldml")

fit <- ${fn}(
  ${parsed.y} ~ ${parsed.d} | ${xR} | ${feR}${ivPart},
  data = df, id = c("${unitId}", "${timeId}"),
  fe_strategy = "${effectiveFe}",
  ml_y = ${rLearner}, ml_d = ${rLearner},
  resampling = "two_way_kfold", n_folds = c(5L, 3L), embargo = 1L,
${extras.join('\n')}${extras.length ? '\n' : ''}${vceR}
  seed = 42L
)`;
    }

    const cmd =
      effectiveEst === 'PLPIV'
        ? 'plpiv'
        : effectiveEst === 'LPDML'
          ? 'lpdml'
          : effectiveEst === 'IRM'
            ? 'irm'
            : effectiveEst === 'StaggeredDiD'
              ? 'staggered_did'
              : 'plpr';
    const ivStata = effectiveEst === 'PLPIV' ? ` (${parsed.z.join(' ') || 'z1'})` : '';
    const vceStata =
      parsed.vce === 'scc'
        ? `vce(driscoll_kraay)`
        : `vce(cluster ${parsed.cluster.join(' ')})`;
    const extraStata = [
      effectiveEst === 'LPDML' ? 'maxhorizon(6) autoembargo' : '',
      effectiveEst === 'StaggeredDiD' ? `cohort(${parsed.cohort}) controlgroup(not_yet_treated)` : '',
      useJackknifeIfe ? 'jackknife' : '',
    ]
      .filter(Boolean)
      .join(' ');

    return `paneldml ${cmd} ${parsed.y} ${parsed.d} (${parsed.x.join(' ')})${ivStata}, ///
    absorb(${parsed.fe.join(' ')}) id(${unitId} ${timeId}) ///
    festrategy(${effectiveFe}) mly(${stataLearner}) mld(${stataLearner}) ///
    resampling(two_way_kfold) kfolds(5 3) embargo(1) ///
    ${vceStata} ${extraStata ? `${extraStata} ///\n    ` : ''}seed(42)`;
  }, [parsed, outLang, useJackknifeIfe, useLpDidClean, useRustGbdt]);

  const handleCopy = () => {
    navigator.clipboard?.writeText(outputCode);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="border border-rule rounded-lg bg-surface p-6 space-y-5">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-3">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-mono font-semibold text-accent mb-1">
            <ArrowRightLeft className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Interactive Regression Transpiler</span>
          </div>
          <h4 className="text-sm font-bold text-ink">
            Paste Legacy <span className="font-mono">fixest</span> / <span className="font-mono">reghdfe</span> /{' '}
            <span className="font-mono">DoubleML</span> → Get Panel-Valid <span className="font-mono">paneldml</span>
          </h4>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {PRESET_INPUTS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => setInputCode(preset.code)}
              className="px-2.5 py-1 text-[11px] font-mono border border-rule rounded bg-surface-subtle hover:bg-surface-muted text-ink-strong cursor-pointer whitespace-nowrap"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <div className="lg:col-span-5 flex flex-col justify-between space-y-3">
          <div className="space-y-2">
            <label htmlFor="legacy-reg-input" className="block text-xs font-medium text-ink-secondary">
              Legacy R, Stata, or Python Call
            </label>
            <textarea
              id="legacy-reg-input"
              rows={4}
              value={inputCode}
              onChange={(e) => setInputCode(e.target.value)}
              className="w-full p-3 font-mono text-xs bg-surface-subtle border border-rule-strong rounded-md text-ink leading-relaxed"
              spellCheck={false}
            />
          </div>

          {/* Frontier Research Safeguard Toggles */}
          <div className="space-y-2 pt-2 border-t border-rule text-xs">
            <label className="flex items-start gap-2 text-ink-secondary cursor-pointer">
              <input
                type="checkbox"
                checked={useRustGbdt}
                onChange={(e) => setUseRustGbdt(e.target.checked)}
                className="mt-0.5 accent-accent cursor-pointer"
              />
              <span>
                Use pure-Rust Histogram GBDT (<span className="font-mono text-ink">GbdtSpec</span> /{' '}
                <span className="font-mono text-ink">rust_gbdt</span>)
              </span>
            </label>
            <label className="flex items-start gap-2 text-ink-secondary cursor-pointer">
              <input
                type="checkbox"
                checked={useJackknifeIfe}
                onChange={(e) => setUseJackknifeIfe(e.target.checked)}
                className="mt-0.5 accent-accent cursor-pointer"
              />
              <span>
                Enable <span className="font-mono text-ink">jackknife_bias_correct</span> IFE (Dhaene &amp;
                Jochmans 2015 small-T bias correction)
              </span>
            </label>
            <label className="flex items-start gap-2 text-ink-secondary cursor-pointer">
              <input
                type="checkbox"
                checked={useLpDidClean}
                onChange={(e) => setUseLpDidClean(e.target.checked)}
                className="mt-0.5 accent-accent cursor-pointer"
              />
              <span>
                Switch to <span className="font-mono text-ink">LPDML</span> + LP-DiD{' '}
                <span className="font-mono text-ink">clean_controls=&quot;not_yet_treated&quot;</span>
              </span>
            </label>
          </div>

          <div className="p-3 rounded-md bg-accent-soft border border-accent-border text-[11px] text-ink space-y-1">
            <div className="font-semibold text-accent">Automated Upgrade Diagnostics</div>
            {parsed.warnings.map((w, idx) => (
              <p key={idx} className="leading-relaxed text-ink-strong">
                {w}
              </p>
            ))}
          </div>
        </div>

        <div className="lg:col-span-7 border border-code-border rounded-md overflow-hidden bg-code-bg text-code-ink flex flex-col">
          <div className="px-3.5 py-2.5 border-b border-code-border flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1">
              {(['python', 'r', 'stata'] as const).map((lang) => (
                <button
                  key={lang}
                  type="button"
                  onClick={() => setOutLang(lang)}
                  className={`px-2.5 py-1 text-[11px] font-mono rounded transition-colors cursor-pointer whitespace-nowrap ${
                    outLang === lang
                      ? 'bg-accent text-white'
                      : 'text-code-muted hover:text-code-ink'
                  }`}
                >
                  {lang}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded cursor-pointer whitespace-nowrap"
            >
              {copied ? (
                <>
                  <Check className="w-3 h-3 text-emerald-400" aria-hidden="true" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" aria-hidden="true" />
                  <span>Copy paneldml</span>
                </>
              )}
            </button>
          </div>

          <pre className="p-4 text-xs font-mono leading-relaxed overflow-x-auto flex-1 text-code-ink">
            <code>{outputCode}</code>
          </pre>

          <div className="px-4 py-2 border-t border-code-border bg-code-header text-[11px] font-mono text-code-muted flex flex-wrap justify-between gap-2">
            <span>
              Detected: {parsed.sourceKind} → {useLpDidClean ? 'LPDML' : parsed.estimator}
            </span>
            <span>
              y={parsed.y} · d={parsed.d} · FE=[{parsed.fe.join(', ')}]
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

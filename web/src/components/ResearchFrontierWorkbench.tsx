import {
  Activity,
  ArrowRight,
  Check,
  Copy,
  Download,
  Gauge,
  Image as ImageIcon,
  Network,
} from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { ApiConfigState } from '../data/specData';
import {
  EDITORIAL_COLORS,
  EDITORIAL_FONTS,
  EditorialCalloutPill,
  EditorialSvgFrame,
} from '../utils/editorialFigureTheme';
import { exportPngWithWatermark, exportSvgWithWatermark } from '../utils/figureExport';
import { MathTex } from './MathTex';

interface ResearchFrontierWorkbenchProps {
  onApplyPreset: (patch: Partial<ApiConfigState>) => void;
}

type WorkbenchTab = 'dag' | 'gps_dml' | 'power_mde';
type DoseShape = 'inverted_u' | 'concave' | 'threshold';

function normalCdf(x: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989422804014327 * Math.exp((-x * x) / 2);
  const prob =
    d *
    t *
    (0.31938153 +
      t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  return x >= 0 ? 1 - prob : prob;
}

function normalInv(p: number): number {
  if (p <= 0.5) return 0;
  // Standard z quantiles for academic alpha / power levels
  if (Math.abs(p - 0.975) < 1e-4) return 1.959964;
  if (Math.abs(p - 0.995) < 1e-4) return 2.575829;
  if (Math.abs(p - 0.95) < 1e-4) return 1.644854;
  if (Math.abs(p - 0.9) < 1e-4) return 1.281552;
  if (Math.abs(p - 0.85) < 1e-4) return 1.036433;
  if (Math.abs(p - 0.8) < 1e-4) return 0.841621;
  // Newton refinement from rough approx
  let z = 1.5;
  for (let i = 0; i < 8; i++) {
    const f = normalCdf(z) - p;
    const fp = 0.3989422804 * Math.exp((-z * z) / 2);
    z -= f / Math.max(1e-8, fp);
  }
  return z;
}

interface DagState {
  unitFe: boolean;
  timeShocks: boolean;
  interactiveFe: boolean;
  binaryInteractive: boolean;
  serialLags: boolean;
  bartikIv: boolean;
  moderators: boolean;
  policyRule: boolean;
  auditableTree: boolean;
  staggeredCohort: boolean;
  nonnegCount: boolean;
  attrition: boolean;
  continuousDose: boolean;
  powerDesign: boolean;
}

type AllModelId =
  | 'PLPR'
  | 'PLPIV'
  | 'IRM_Panel'
  | 'LPDML'
  | 'CATE_Panel'
  | 'CSDML'
  | 'PPML_DML'
  | 'IPCW_Panel'
  | 'PolicyValue'
  | 'PolicyTree'
  | 'DynamicPolicy'
  | 'GPS_DML'
  | 'PanelPower';

interface DagModelPreset {
  id: AllModelId;
  tier: 'Core' | 'Frontier';
  state: DagState;
}

const EMPTY_DAG: DagState = {
  unitFe: false,
  timeShocks: false,
  interactiveFe: false,
  binaryInteractive: false,
  serialLags: false,
  bartikIv: false,
  moderators: false,
  policyRule: false,
  auditableTree: false,
  staggeredCohort: false,
  nonnegCount: false,
  attrition: false,
  continuousDose: false,
  powerDesign: false,
};

const ALL_13_DAG_PRESETS: DagModelPreset[] = [
  {
    id: 'PLPR',
    tier: 'Core',
    state: { ...EMPTY_DAG, unitFe: true, timeShocks: true },
  },
  {
    id: 'PLPIV',
    tier: 'Core',
    state: { ...EMPTY_DAG, unitFe: true, timeShocks: true, bartikIv: true },
  },
  {
    id: 'IRM_Panel',
    tier: 'Core',
    state: { ...EMPTY_DAG, unitFe: true, timeShocks: true, binaryInteractive: true },
  },
  {
    id: 'LPDML',
    tier: 'Core',
    state: { ...EMPTY_DAG, unitFe: true, interactiveFe: true, serialLags: true },
  },
  {
    id: 'CATE_Panel',
    tier: 'Core',
    state: { ...EMPTY_DAG, unitFe: true, timeShocks: true, binaryInteractive: true, moderators: true },
  },
  {
    id: 'CSDML',
    tier: 'Frontier',
    state: { ...EMPTY_DAG, unitFe: true, timeShocks: true, binaryInteractive: true, staggeredCohort: true },
  },
  {
    id: 'PPML_DML',
    tier: 'Frontier',
    state: { ...EMPTY_DAG, unitFe: true, timeShocks: true, nonnegCount: true },
  },
  {
    id: 'IPCW_Panel',
    tier: 'Frontier',
    state: { ...EMPTY_DAG, unitFe: true, timeShocks: true, attrition: true },
  },
  {
    id: 'PolicyValue',
    tier: 'Frontier',
    state: {
      ...EMPTY_DAG,
      unitFe: true,
      timeShocks: true,
      binaryInteractive: true,
      moderators: true,
      policyRule: true,
    },
  },
  {
    id: 'PolicyTree',
    tier: 'Frontier',
    state: {
      ...EMPTY_DAG,
      unitFe: true,
      timeShocks: true,
      binaryInteractive: true,
      moderators: true,
      policyRule: true,
      auditableTree: true,
    },
  },
  {
    id: 'DynamicPolicy',
    tier: 'Frontier',
    state: {
      ...EMPTY_DAG,
      unitFe: true,
      timeShocks: true,
      serialLags: true,
      moderators: true,
      policyRule: true,
    },
  },
  {
    id: 'GPS_DML',
    tier: 'Frontier',
    state: { ...EMPTY_DAG, unitFe: true, timeShocks: true, continuousDose: true },
  },
  {
    id: 'PanelPower',
    tier: 'Frontier',
    state: { ...EMPTY_DAG, unitFe: true, timeShocks: true, powerDesign: true },
  },
];

export function ResearchFrontierWorkbench({ onApplyPreset }: ResearchFrontierWorkbenchProps) {
  const [tab, setTab] = useState<WorkbenchTab>('dag');

  // --- TAB 1: Causal DAG State (Covers All 13 Models) ---
  const [dag, setDag] = useState<DagState>(ALL_13_DAG_PRESETS[0].state);
  const [appliedDag, setAppliedDag] = useState(false);
  const dagSvgRef = useRef<SVGSVGElement | null>(null);

  // --- TAB 2: GPS-DML State ---
  const [doseShape, setDoseShape] = useState<DoseShape>('inverted_u');
  const [bandwidthH, setBandwidthH] = useState<number>(0.35);
  const [evalDose, setEvalDose] = useState<number>(5.0);
  const [copiedGps, setCopiedGps] = useState(false);
  const gpsSvgRef = useRef<SVGSVGElement | null>(null);

  // --- TAB 3: Panel Power & MDE State ---
  const [unitsN, setUnitsN] = useState<number>(300);
  const [periodsT, setPeriodsT] = useState<number>(10);
  const [rhoAr1, setRhoAr1] = useState<number>(0.55);
  const [timeIcc, setTimeIcc] = useState<number>(0.08);
  const [treatShare, setTreatShare] = useState<number>(0.4);
  const [targetPower, setTargetPower] = useState<number>(0.8);
  const [alphaLevel, setAlphaLevel] = useState<number>(0.05);
  const [copiedPap, setCopiedPap] = useState(false);
  const powerSvgRef = useRef<SVGSVGElement | null>(null);

  // --- 13-Model DAG Identification Engine ---
  const dagDiagnosis = useMemo(() => {
    let primaryModel: AllModelId = 'PLPR';
    let estimator: ApiConfigState['estimator'] = 'PLPR';
    let label = 'PLPR (Partially Linear Panel Regression)';
    let idConditionTex = 'Y_{it}(d) \\perp\\!\\!\\perp D_{it} \\mid X_{it}, \\alpha_i, \\gamma_t';
    let targetEdgeLabel = 'θ₀ (Causal)';

    let feStrategy: ApiConfigState['feStrategy'] = dag.interactiveFe
      ? 'ife'
      : dag.binaryInteractive
      ? 'cre'
      : dag.unitFe || dag.timeShocks
      ? 'within'
      : 'cre';
    let resampling: ApiConfigState['resampling'] =
      dag.serialLags || dag.timeShocks ? 'two_way_kfold' : 'unit_kfold';
    let vce: ApiConfigState['vce'] =
      dag.interactiveFe || dag.timeShocks ? 'scc' : 'cluster';

    if (dag.bartikIv) {
      primaryModel = 'PLPIV';
      estimator = 'PLPIV';
      label = 'PLPIV (Panel Partially Linear IV + Anderson–Rubin χ²)';
      idConditionTex = '\\mathbb{E}[\\varepsilon_{it} \\mid Z_{it}, X_{it}, \\alpha_i, \\gamma_t] = 0,\\; \\mathrm{Cov}(\\tilde{D}_{it}, \\tilde{Z}_{it}) \\neq 0';
      targetEdgeLabel = 'θ_IV (LATE)';
    } else if (dag.staggeredCohort) {
      primaryModel = 'CSDML';
      estimator = 'IRM_Panel';
      label = 'CSDML (Staggered DiD Cohort-Time ATT(g, t) DML)';
      idConditionTex = '\\mathbb{E}[Y_{it}(0) - Y_{i,g-1}(0) \\mid G_i=g, X_i] = \\mathbb{E}[Y_{it}(0) - Y_{i,g-1}(0) \\mid G_i=\\infty, X_i]';
      targetEdgeLabel = 'ATT(g, t)';
      resampling = 'unit_kfold';
    } else if (dag.nonnegCount) {
      primaryModel = 'PPML_DML';
      estimator = 'PLPR';
      label = 'PPML_DML (Zero-Preserving Exponential-Link HDFE Poisson DML)';
      idConditionTex = '\\mathbb{E}[Y_{it} \\mid D_{it}, X_{it}, \\alpha_i, \\gamma_t] = \\exp(\\theta D_{it} + g(X_{it}) + \\alpha_i + \\gamma_t)';
      targetEdgeLabel = 'exp(θ Dᵢₜ)';
    } else if (dag.continuousDose) {
      primaryModel = 'GPS_DML';
      estimator = 'PLPR';
      label = 'GPS_DML (Continuous-Treatment Orthogonal Dose-Response)';
      idConditionTex = 'Y_{it}(d) \\perp\\!\\!\\perp D_{it} \\mid r(d, X_{it}), \\alpha_i, \\gamma_t,\\; f_{D|X}(d \\mid x) > 0';
      targetEdgeLabel = 'μ(d) / θ(d)';
    } else if (dag.serialLags && (dag.policyRule || dag.auditableTree)) {
      primaryModel = 'DynamicPolicy';
      estimator = 'LPDML';
      label = 'DynamicPolicy (Multi-Horizon Discounted LPDML Policy Optimization)';
      idConditionTex = '\\max_{\\pi} \\sum_{h=0}^H \\beta^h V_h(\\pi),\\; e_h \\ge h+1,\\; \\text{Simultaneous sup-}t';
      targetEdgeLabel = 'Σ βʰ Vₕ(π)';
      resampling = 'block_time_kfold';
    } else if (dag.serialLags) {
      primaryModel = 'LPDML';
      estimator = 'LPDML';
      label = 'LPDML (Dynamic Local Projections + Auto-Embargo e_h = h+1)';
      idConditionTex = 'Y_{i,t+h}(d) \\perp\\!\\!\\perp D_{it} \\mid \\mathcal{F}_{i,t-1}, X_{it}, \\lambda_i^\\top f_t';
      targetEdgeLabel = 'θₕ (h=0..H)';
      resampling = 'block_time_kfold';
    } else if (dag.auditableTree) {
      primaryModel = 'PolicyTree';
      estimator = 'CATE_Panel';
      label = 'PolicyTree (Depth-2 Auditable Panel Policy Tree Search T₂)';
      idConditionTex = '\\hat{\\pi}_{\\mathcal{T}_2} = \\arg\\max_{\\pi \\in \\mathcal{T}_2} \\frac{1}{n}\\sum \\pi(W_{it})(\\Gamma_{it} - c)';
      targetEdgeLabel = 'V(T₂) Tree';
    } else if (dag.policyRule) {
      primaryModel = 'PolicyValue';
      estimator = 'CATE_Panel';
      label = 'PolicyValue (Counterfactual Policy Welfare V(π) & Qini Frontier)';
      idConditionTex = 'V(\\pi) = \\mathbb{E}[\\pi(W_{it})(\\Gamma_{it} - c)],\\; \\Delta V = V(\\pi) - V_{\\text{rand}}(q)';
      targetEdgeLabel = 'V(π) − c';
    } else if (dag.moderators) {
      primaryModel = 'CATE_Panel';
      estimator = 'CATE_Panel';
      label = 'CATE_Panel (Heterogeneous BLP / GATES / CLAN Engine)';
      idConditionTex = '\\tau(w) = \\mathbb{E}[\\Gamma_{it} \\mid W_{it} = w],\\; \\text{Simultaneous Wild Bands}';
      targetEdgeLabel = 'τ(Wᵢₜ)';
    } else if (dag.attrition && !dag.binaryInteractive) {
      primaryModel = 'IPCW_Panel';
      estimator = 'PLPR';
      label = 'IPCW_Panel (Attrition-Robust Hájek Survival Weighting DML)';
      idConditionTex = 'R_{it} \\perp\\!\\!\\perp Y_{it}(d) \\mid \\mathcal{F}_{i,t-1},\\; \\pi_0(t \\mid \\mathcal{F}_{i,t-1}) > 0';
      targetEdgeLabel = 'θ_IPCW';
    } else if (dag.powerDesign) {
      primaryModel = 'PanelPower';
      estimator = 'PLPR';
      label = 'PanelPower (Two-Way Clustered Design Effect & MDE Calculator)';
      idConditionTex = '\\mathrm{MDE}_{\\text{CGM}} = (z_{1-\\alpha/2} + z_{1-\\beta}) \\sqrt{\\mathrm{DEFF}_{2\\text{way}} / (n p(1-p))}';
      targetEdgeLabel = 'MDE_CGM';
    } else if (dag.binaryInteractive) {
      primaryModel = 'IRM_Panel';
      estimator = 'IRM_Panel';
      label = 'IRM_Panel (Interactive Regression Model — Hájek AIPW ATE/ATT)';
      idConditionTex = 'Y_{it}(a) \\perp\\!\\!\\perp D_{it} \\mid X_{it}, \\bar{X}_i,\\; \\eta \\le m_0(X_{it}) \\le 1-\\eta';
      targetEdgeLabel = 'ATE / ATT';
    }

    const frontierAddons: string[] = [];
    if (dag.staggeredCohort && primaryModel !== 'CSDML') frontierAddons.push('CSDML (Cohort ATT(g,t))');
    if (dag.nonnegCount && primaryModel !== 'PPML_DML') frontierAddons.push('PPML_DML (Exponential Link)');
    if (dag.attrition && primaryModel !== 'IPCW_Panel') frontierAddons.push('IPCW_Panel (Hájek Survival Weights)');
    if (dag.continuousDose && primaryModel !== 'GPS_DML') frontierAddons.push('GPS_DML (Kernel Dose-Response)');
    if (dag.auditableTree && primaryModel !== 'PolicyTree') frontierAddons.push('PolicyTree (Depth-2 T₂)');
    else if (dag.policyRule && primaryModel !== 'PolicyValue' && primaryModel !== 'DynamicPolicy')
      frontierAddons.push('PolicyValue (V(π) & Qini)');
    if (dag.powerDesign && primaryModel !== 'PanelPower') frontierAddons.push('PanelPower (2-Way MDE)');

    const threats: string[] = [];
    if (dag.unitFe && !dag.binaryInteractive)
      threats.push('Full-sample demeaning leaks test outcomes into training folds → fold-isolated CG-HDFE.');
    if (dag.binaryInteractive)
      threats.push('Linear within-demeaning breaks binary propensity m₀(X) ∈ (0,1) → use CRE Mundlak + Hájek AIPW.');
    if (dag.interactiveFe)
      threats.push('Unobserved factor loadings λᵢ′fₜ violate additive TWFE → Bai (2009) EM-SVD Interactive FE.');
    if (dag.serialLags)
      threats.push('Overlapping h-step forecast errors leak across time folds → auto horizon embargo e_h ≥ h+1.');
    if (dag.bartikIv)
      threats.push('Simultaneous endogeneity Uᵢₜ → (Dᵢₜ, Yᵢₜ) invalidates PLPR → orthogonalized PLPIV + Anderson–Rubin χ².');
    if (dag.staggeredCohort)
      threats.push('Staggered adoption causes negative-weight TWFE contamination → CSDML cohort-time ATT(g,t).');
    if (dag.nonnegCount)
      threats.push('log(Y + c) creates scale-dependent bias with structural zeros → zero-preserving IRLS PPML_DML.');
    if (dag.moderators)
      threats.push('Subgroup cherry-picking inflates false positives → simultaneous wild cluster sup-t bands on BLP/GATES.');
    if (dag.policyRule || dag.auditableTree)
      threats.push('In-sample policy evaluation overfits welfare V(π) → cross-fitted AIPW scores Γᵢₜ with 2-way CGM SEs.');
    if (dag.timeShocks)
      threats.push('Common macro shocks γₜ collapse 1-way cluster coverage → 2-way CGM or Driscoll–Kraay SCC.');
    if (dag.attrition)
      threats.push('Conditioning on surviving units Rᵢₜ = 1 opens a collider path → cross-fitted survival IPCW weights.');
    if (dag.continuousDose)
      threats.push('Nonlinear treatment intensity biases constant slope θ → GPS_DML kernel dose-response curve.');
    if (dag.powerDesign)
      threats.push('Naive i.i.d. power formulas understate MDE by 2–4× on panels → adjust with DEFF₂way (AR(1) + Time ICC).');

    if (threats.length === 0) {
      threats.push('Baseline i.i.d. cross-section without panel confounding — standard unit_kfold PLPR suffices.');
    }

    return {
      primaryModel,
      estimator,
      label,
      idConditionTex,
      targetEdgeLabel,
      feStrategy,
      resampling,
      vce,
      frontierAddons,
      threats,
      patch: { estimator, feStrategy, resampling, vce } as Partial<ApiConfigState>,
    };
  }, [dag]);

  // --- GPS-DML Dose-Response Curve Engine ---
  const gpsResult = useMemo(() => {
    const evalCurve = (d: number) => {
      if (doseShape === 'inverted_u') {
        return 1.8 * Math.sin(d * 0.28) + 0.22 * d - 0.025 * d * d;
      }
      if (doseShape === 'concave') {
        return 2.6 * (1 - Math.exp(-0.32 * d));
      }
      // S-curve threshold response
      return 2.8 / (1 + Math.exp(-0.95 * (d - 4.8))) - 0.05 * d;
    };

    const grid = Array.from({ length: 41 }, (_, i) => {
      const d = (i / 40) * 10;
      const trueVal = evalCurve(d);
      // Bandwidth smoothing bias vs variance trade-off
      const bias =
        (evalCurve(Math.min(10, d + bandwidthH)) + evalCurve(Math.max(0, d - bandwidthH)) - 2 * trueVal) *
        0.38;
      const muHat = trueVal + bias;
      // Boundary variance inflation near d=0 and d=10 + 1/sqrt(h) kernel rate
      const boundaryFactor = 1 + 0.65 * Math.pow((d - 5) / 5, 4);
      const se = (0.14 / Math.sqrt(bandwidthH)) * boundaryFactor;
      const simHalf = 2.48 * se; // simultaneous sup-t critical value over dose grid
      return { d, muHat, trueVal, se, simHalf };
    });

    // Marginal derivative at evalDose via central difference
    const eps = 0.1;
    const muAt = evalCurve(evalDose);
    const marginalAt = (evalCurve(Math.min(10, evalDose + eps)) - evalCurve(Math.max(0, evalDose - eps))) / (2 * eps);

    let bestPt = grid[0];
    for (const pt of grid) {
      if (pt.muHat > bestPt.muHat) bestPt = pt;
    }

    const snippet = `import paneldml as pdml

# Continuous-Treatment Generalized Propensity Score DML (GPS_DML)
gps = pdml.GPS_DML(
    df, y="log_emissions", d="carbon_price", x=controls,
    fe=["firm_id", "year"], kernel="epanechnikov", bandwidth=${bandwidthH.toFixed(2)},
    resampling="two_way_kfold", vce="cluster_2way", wild_boot=2000, seed=42
).fit(dose_grid=np.linspace(0, 10, 41))

print(gps.at_dose(${evalDose.toFixed(1)}))  # mu(d)=${muAt.toFixed(3)}, d(mu)/dd=${marginalAt.toFixed(3)}, optimal d*=${bestPt.d.toFixed(1)}`;

    return { grid, muAt, marginalAt, bestPt, snippet };
  }, [doseShape, bandwidthH, evalDose]);

  // --- Panel Power & MDE Calculator Engine ---
  const powerResult = useMemo(() => {
    const totalObs = unitsN * periodsT;
    const zAlpha = normalInv(1 - alphaLevel / 2);
    const zBeta = normalInv(targetPower);

    // Kish / AR(1) within-unit serial correlation variance inflation:
    // DEFF_unit = 1 + (2 / T) * sum_{k=1}^{T-1} (T - k) * rho^k
    let ar1Sum = 0;
    for (let k = 1; k < periodsT; k++) {
      ar1Sum += (periodsT - k) * Math.pow(rhoAr1, k);
    }
    const deffUnit = 1 + (2 / periodsT) * ar1Sum;

    // Cross-sectional common-shock variance inflation across N units in same period
    const deffTime = 1 + (unitsN - 1) * timeIcc * 0.12;

    // Combined 2-way CGM design effect (approximate additive variance inflation)
    const deff2Way = Math.max(1, deffUnit + (deffTime - 1));
    const nEff = totalObs / deff2Way;

    const varTreat = treatShare * (1 - treatShare);
    const seIid = 1 / Math.sqrt(totalObs * varTreat);
    const se2Way = Math.sqrt(deff2Way) * seIid;

    const mdeIid = (zAlpha + zBeta) * seIid;
    const mde2Way = (zAlpha + zBeta) * se2Way;

    // Power curve across standardized effect sizes delta in [0, maxDelta]
    const maxDelta = Math.max(0.25, Math.ceil(mde2Way * 1.45 * 20) / 20);
    const curve = Array.from({ length: 41 }, (_, i) => {
      const delta = (i / 40) * maxDelta;
      const pwr2Way =
        normalCdf(delta / se2Way - zAlpha) + normalCdf(-delta / se2Way - zAlpha);
      const pwrIid =
        normalCdf(delta / seIid - zAlpha) + normalCdf(-delta / seIid - zAlpha);
      return { delta, pwr2Way, pwrIid };
    });

    const papParagraph = `Statistical Power & MDE (Pre-Analysis Plan): With N = ${unitsN.toLocaleString()} panel units observed over T = ${periodsT} periods (n = ${totalObs.toLocaleString()} observations, treatment share p = ${(treatShare * 100).toFixed(0)}%), assuming within-unit AR(1) serial correlation ρ = ${rhoAr1.toFixed(2)} and common time-shock ICC = ${timeIcc.toFixed(2)}, the two-way Cameron–Gelbach–Miller design effect is DEFF = ${deff2Way.toFixed(2)}× (effective sample size n_eff = ${Math.round(nEff).toLocaleString()}). At two-sided α = ${alphaLevel.toFixed(2)} and ${(targetPower * 100).toFixed(0)}% power, the panel-valid Minimum Detectable Effect is MDE = ${mde2Way.toFixed(3)} SD (versus a severely understated naive i.i.d. MDE of ${mdeIid.toFixed(3)} SD).`;

    return {
      totalObs,
      deffUnit,
      deffTime,
      deff2Way,
      nEff,
      mdeIid,
      mde2Way,
      maxDelta,
      curve,
      papParagraph,
    };
  }, [unitsN, periodsT, rhoAr1, timeIcc, treatShare, targetPower, alphaLevel]);

  // Publication SVG layout geometry (dedicated header band + top legend + bottom micro-footer)
  const svgW = 680;
  const svgH = 388;
  const padL = 62;
  const padR = 30;
  const padT = 114;
  const padB = 64;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const gpsYBounds = useMemo(() => {
    let minV = 0;
    let maxV = 1;
    for (const p of gpsResult.grid) {
      minV = Math.min(minV, p.muHat - p.simHalf);
      maxV = Math.max(maxV, p.muHat + p.simHalf);
    }
    const pad = Math.max(0.2, (maxV - minV) * 0.12);
    return { min: minV - pad, max: maxV + pad };
  }, [gpsResult]);

  const gpsX = (d: number) => padL + (d / 10) * plotW;
  const gpsY = (v: number) =>
    padT + ((gpsYBounds.max - v) / Math.max(1e-6, gpsYBounds.max - gpsYBounds.min)) * plotH;

  const pwrX = (delta: number) => padL + (delta / Math.max(1e-6, powerResult.maxDelta)) * plotW;
  const pwrY = (p: number) => padT + (1 - p) * plotH;

  return (
    <div className="pt-10 border-t border-rule space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <p className="text-xs font-mono text-accent font-semibold mb-1">
            Identification &amp; Research Design Workbench
          </p>
          <h3 className="text-lg font-bold text-ink">
            Causal DAG Builder, Continuous Dose-Response (GPS_DML) &amp; Panel Power / MDE
          </h3>
          <p className="text-xs text-ink-muted mt-1 max-w-2xl leading-relaxed">
            Map panel causal graphs directly to <span className="font-mono">paneldml</span>{' '}
            estimators, inspect continuous-treatment orthogonal dose-response curves, and compute
            two-way cluster-adjusted Minimum Detectable Effects for pre-analysis plans.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit">
          {(
            [
              ['dag', 'Causal DAG Builder', Network],
              ['gps_dml', 'Dose-Response (GPS_DML)', Activity],
              ['power_mde', 'Panel Power & MDE', Gauge],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                tab === id
                  ? 'bg-surface text-ink shadow-2xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              <Icon className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
              <span>{label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* TAB 1: CAUSAL DAG & IDENTIFICATION GRAPH BUILDER (ALL 13 MODELS) */}
      {tab === 'dag' && (
        <div className="border border-rule rounded-lg overflow-hidden bg-surface">
          {/* Canonical 13-Model Preset Selector Bar */}
          <div className="px-6 py-4 bg-surface-subtle border-b border-rule space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-ink">
                Canonical DAG Presets — All 13 Models (5 Core + 8 Frontier)
              </span>
              <span className="font-mono text-[11px] text-ink-muted">
                Active Identification: <strong className="text-accent">{dagDiagnosis.primaryModel}</strong>
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {ALL_13_DAG_PRESETS.map((preset) => {
                const isActive = dagDiagnosis.primaryModel === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => setDag(preset.state)}
                    className={`px-2.5 py-1 text-[11px] font-mono rounded border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      isActive
                        ? 'bg-accent text-white border-accent font-semibold'
                        : preset.tier === 'Core'
                        ? 'bg-surface text-ink-strong border-rule-strong hover:border-accent'
                        : 'bg-surface-muted text-ink-strong border-rule hover:border-accent'
                    }`}
                  >
                    {preset.id}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-rule">
            {/* Left: Complete 14 Structural Toggles (5 cols) */}
            <div className="lg:col-span-5 p-6 bg-surface-subtle space-y-5">
              <div className="space-y-2">
                <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-ink-muted">
                  A. Unobserved Confounding &amp; Fixed Effects
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-2 text-xs">
                  {(
                    [
                      ['unitFe', 'Unit Fixed Effects (αᵢ)', 'Time-invariant entity heterogeneity'],
                      ['timeShocks', 'Common Time Shocks (γₜ)', 'Macro calendar shocks across all units'],
                      ['interactiveFe', 'Interactive Factors (λᵢ′fₜ)', 'Bai (2009) heterogeneous loadings'],
                      ['bartikIv', 'Endogeneity + Excluded IV (Zᵢₜ)', 'Unobserved Uᵢₜ broken by Bartik/IV → PLPIV'],
                    ] as [keyof DagState, string, string][]
                  ).map(([key, title, sub]) => (
                    <label key={key} className="flex items-start gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={dag[key]}
                        onChange={() => setDag((prev) => ({ ...prev, [key]: !prev[key] }))}
                        className="mt-0.5 accent-accent cursor-pointer"
                      />
                      <div>
                        <div className="font-semibold text-ink">{title}</div>
                        <div className="text-[11px] text-ink-muted">{sub}</div>
                      </div>
                    </label>
                  ))}
                </div>
              </div>

              <div className="space-y-2 pt-3 border-t border-rule">
                <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-ink-muted">
                  B. Treatment, Outcome &amp; Dynamics
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-2 text-xs">
                  {(
                    [
                      ['binaryInteractive', 'Binary Interactive D ∈ {0,1}', 'Fully flexible g₀(X), g₁(X) → IRM_Panel'],
                      ['staggeredCohort', 'Staggered Cohort Adoption (Gᵢ)', 'Cohort-time ATT(g,t) → CSDML'],
                      ['serialLags', 'Dynamic Carryover (Dₜ₋₁ → Yₜ₊ₕ)', 'Horizon responses e_h ≥ h+1 → LPDML'],
                      ['nonnegCount', 'Nonnegative / Gravity Zeros (Y ≥ 0)', 'Exponential-link IRLS → PPML_DML'],
                      ['continuousDose', 'Continuous Dose Intensity (D ∈ ℝ₊)', 'Kernel dose-response → GPS_DML'],
                      ['attrition', 'Selective Panel Exit Collider (Rᵢₜ)', 'Cross-fitted survival weights → IPCW_Panel'],
                    ] as [keyof DagState, string, string][]
                  ).map(([key, title, sub]) => (
                    <label key={key} className="flex items-start gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={dag[key]}
                        onChange={() => setDag((prev) => ({ ...prev, [key]: !prev[key] }))}
                        className="mt-0.5 accent-accent cursor-pointer"
                      />
                      <div>
                        <div className="font-semibold text-ink">{title}</div>
                        <div className="text-[11px] text-ink-muted">{sub}</div>
                      </div>
                    </label>
                  ))}
                </div>
              </div>

              <div className="space-y-2 pt-3 border-t border-rule">
                <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-ink-muted">
                  C. Heterogeneity, Policy &amp; Study Design
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-2 text-xs">
                  {(
                    [
                      ['moderators', 'Effect Modifiers (Wᵢₜ × Dᵢₜ)', 'BLP / GATES / CLAN → CATE_Panel'],
                      ['policyRule', 'Counterfactual Policy Rule π(Wᵢₜ)', 'Welfare V(π) & Qini → PolicyValue / DynamicPolicy'],
                      ['auditableTree', 'Depth-2 Auditable Tree (T₂)', 'Transparent eligibility rules → PolicyTree'],
                      ['powerDesign', 'Pre-Analysis Power & MDE Gate', '2-way cluster DEFF₂way → PanelPower'],
                    ] as [keyof DagState, string, string][]
                  ).map(([key, title, sub]) => (
                    <label key={key} className="flex items-start gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={dag[key]}
                        onChange={() => setDag((prev) => ({ ...prev, [key]: !prev[key] }))}
                        className="mt-0.5 accent-accent cursor-pointer"
                      />
                      <div>
                        <div className="font-semibold text-ink">{title}</div>
                        <div className="text-[11px] text-ink-muted">{sub}</div>
                      </div>
                    </label>
                  ))}
                </div>
              </div>

              <div className="pt-3 border-t border-rule flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => {
                    onApplyPreset(dagDiagnosis.patch);
                    setAppliedDag(true);
                    window.setTimeout(() => setAppliedDag(false), 1800);
                    document.getElementById('api-studio')?.scrollIntoView({ behavior: 'smooth' });
                  }}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  {appliedDag ? (
                    <>
                      <Check className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Applied to API Studio</span>
                    </>
                  ) : (
                    <>
                      <span>Apply Spec to API Studio</span>
                      <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                    </>
                  )}
                </button>
                {dagDiagnosis.primaryModel === 'GPS_DML' && (
                  <button
                    type="button"
                    onClick={() => setTab('gps_dml')}
                    className="px-3 py-2 text-xs font-medium text-accent bg-accent-soft hover:bg-accent-soft-strong border border-accent-border rounded-md whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Open GPS_DML Lab →
                  </button>
                )}
                {dagDiagnosis.primaryModel === 'PanelPower' && (
                  <button
                    type="button"
                    onClick={() => setTab('power_mde')}
                    className="px-3 py-2 text-xs font-medium text-accent bg-accent-soft hover:bg-accent-soft-strong border border-accent-border rounded-md whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Open Power / MDE Lab →
                  </button>
                )}
              </div>
            </div>

            {/* Right: Live 13-Model SVG Panel DAG + Identification Theorem (7 cols) */}
            <div className="lg:col-span-7 p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-ink">
                  Live Causal Identification Graph ({dagDiagnosis.primaryModel})
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      exportSvgWithWatermark(
                        dagSvgRef.current,
                        `paneldml-causal-dag-${dagDiagnosis.primaryModel.toLowerCase()}`
                      )
                    }
                    className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded cursor-pointer"
                  >
                    <Download className="w-3 h-3" aria-hidden="true" />
                    <span>SVG</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      exportPngWithWatermark(
                        dagSvgRef.current,
                        `paneldml-causal-dag-${dagDiagnosis.primaryModel.toLowerCase()}`
                      )
                    }
                    className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded cursor-pointer"
                  >
                    <ImageIcon className="w-3 h-3" aria-hidden="true" />
                    <span>PNG</span>
                  </button>
                </div>
              </div>

              <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
                <EditorialSvgFrame
                  svgRef={dagSvgRef}
                  width={700}
                  height={410}
                  kicker="PANELDML  ·  CAUSAL IDENTIFICATION"
                  title={`Panel Structural Causal Graph — ${dagDiagnosis.primaryModel}`}
                  subtitle={`Identified strategy: fe=${dagDiagnosis.feStrategy} · split=${dagDiagnosis.resampling} · vce=${dagDiagnosis.vce}`}
                  sourceLeft="Source: Sarkodie (2026), paneldml · 13-Model Structural Identification Engine"
                  methodRight="Neyman-Orthogonal Panel DAG"
                  ariaLabel={`Interactive panel causal directed acyclic graph for ${dagDiagnosis.primaryModel}`}
                  legendItems={[
                    { label: 'Target Causal Path', color: EDITORIAL_COLORS.prussianBlue, kind: 'line' },
                    { label: 'Confounder / Backdoor', color: EDITORIAL_COLORS.imperialClaret, kind: 'dashed' },
                    { label: 'IV / Moderator', color: EDITORIAL_COLORS.emeraldTeal, kind: 'line' },
                    { label: 'Survival / Policy', color: EDITORIAL_COLORS.burnishedGold, kind: 'swatch' },
                  ]}
                >
                  <defs>
                    <marker id="ed-arrow-primary" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                      <path d="M 0 1 L 10 5 L 0 9 z" fill={EDITORIAL_COLORS.prussianBlue} />
                    </marker>
                    <marker id="ed-arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                      <path d="M 0 1 L 10 5 L 0 9 z" fill={EDITORIAL_COLORS.subtitleSlate} />
                    </marker>
                    <marker id="ed-arrow-claret" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                      <path d="M 0 1 L 10 5 L 0 9 z" fill={EDITORIAL_COLORS.imperialClaret} />
                    </marker>
                    <marker id="ed-arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                      <path d="M 0 1 L 10 5 L 0 9 z" fill={EDITORIAL_COLORS.emeraldTeal} />
                    </marker>
                    <marker id="ed-arrow-plum" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                      <path d="M 0 1 L 10 5 L 0 9 z" fill={EDITORIAL_COLORS.velvetPlum} />
                    </marker>
                  </defs>

                  <g transform="translate(20, 98)">
                    {/* Observed Covariates X_it -> D_it and Y_it */}
                    <line x1="330" y1="62" x2="216" y2="128" stroke={EDITORIAL_COLORS.subtitleSlate} strokeWidth="1.4" markerEnd="url(#ed-arrow-muted)" />
                    <line x1="330" y1="62" x2="444" y2="128" stroke={EDITORIAL_COLORS.subtitleSlate} strokeWidth="1.4" markerEnd="url(#ed-arrow-muted)" />

                    {/* Causal Target Edge: D_it -> Y_it */}
                    <line x1="234" y1="150" x2="424" y2="150" stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth="2.8" markerEnd="url(#ed-arrow-primary)" />
                    <text
                      x="330"
                      y="138"
                      textAnchor="middle"
                      fontFamily={EDITORIAL_FONTS.mono}
                      fontSize="10.5"
                      fontWeight="700"
                      fill={EDITORIAL_COLORS.prussianBlue}
                      paintOrder="stroke"
                      stroke="#ffffff"
                      strokeWidth="3.5"
                    >
                      {dagDiagnosis.targetEdgeLabel}
                    </text>

                    {/* Unit FE / Time Shocks / IFE Confounder Node (Top Left) */}
                    {(dag.unitFe || dag.timeShocks || dag.interactiveFe) && (
                      <g>
                        <line x1="128" y1="54" x2="184" y2="124" stroke={EDITORIAL_COLORS.imperialClaret} strokeWidth="1.5" strokeDasharray="4 3" markerEnd="url(#ed-arrow-claret)" />
                        <path d="M 164 40 Q 330 4 446 122" fill="none" stroke={EDITORIAL_COLORS.imperialClaret} strokeWidth="1.5" strokeDasharray="4 3" markerEnd="url(#ed-arrow-claret)" />
                        <rect x="28" y="22" width="150" height="32" rx="16" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.imperialClaret} strokeWidth="1.4" strokeDasharray="3 2" />
                        <text x="103" y="42" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="10.2" fontWeight="600" fill={EDITORIAL_COLORS.imperialClaret}>
                          {dag.interactiveFe
                            ? 'λᵢ′fₜ (Bai IFE)'
                            : dag.unitFe && dag.timeShocks
                              ? 'αᵢ + γₜ (TWFE)'
                              : dag.unitFe
                                ? 'αᵢ (Unit FE)'
                                : 'γₜ (Time FE)'}
                        </text>
                      </g>
                    )}

                    {/* Moderator Node W_it (Top Right) -> modifies D -> Y */}
                    {(dag.moderators || dag.policyRule || dag.auditableTree) && (
                      <g>
                        <line x1="518" y1="56" x2="342" y2="144" stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth="1.6" strokeDasharray="3 2" markerEnd="url(#ed-arrow-teal)" />
                        <rect x="466" y="20" width="152" height="36" rx="5" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth="1.4" />
                        <text x="542" y="36" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="10.2" fontWeight="700" fill={EDITORIAL_COLORS.emeraldTeal}>
                          Wᵢₜ (Moderators)
                        </text>
                        <text x="542" y="49" textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="8.5" fill={EDITORIAL_COLORS.subtitleSlate}>
                          Effect Modifier τ(Wᵢₜ)
                        </text>
                      </g>
                    )}

                    {/* Counterfactual Policy Rule Node pi(W_it) or Depth-2 Tree T_2 */}
                    {(dag.policyRule || dag.auditableTree) && (
                      <g>
                        <line
                          x1="252"
                          y1="226"
                          x2="212"
                          y2="180"
                          stroke={dag.auditableTree ? EDITORIAL_COLORS.velvetPlum : EDITORIAL_COLORS.prussianBlue}
                          strokeWidth="1.7"
                          markerEnd={dag.auditableTree ? 'url(#ed-arrow-plum)' : 'url(#ed-arrow-primary)'}
                        />
                        <rect
                          x="190"
                          y="228"
                          width="164"
                          height="38"
                          rx="5"
                          fill={EDITORIAL_COLORS.alabaster}
                          stroke={dag.auditableTree ? EDITORIAL_COLORS.velvetPlum : EDITORIAL_COLORS.prussianBlue}
                          strokeWidth="1.5"
                        />
                        <text
                          x="272"
                          y="244"
                          textAnchor="middle"
                          fontFamily={EDITORIAL_FONTS.mono}
                          fontSize="10.2"
                          fontWeight="700"
                          fill={dag.auditableTree ? EDITORIAL_COLORS.velvetPlum : EDITORIAL_COLORS.prussianBlue}
                        >
                          {dag.auditableTree ? 'T₂(Wᵢₜ) Policy Tree' : 'π(Wᵢₜ) Policy Rule'}
                        </text>
                        <text x="272" y="257" textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="8.5" fill={EDITORIAL_COLORS.subtitleSlate}>
                          {dag.serialLags ? 'Discounted Σ βʰ Vₕ(π)' : 'Optimizes V(π) − c'}
                        </text>
                      </g>
                    )}

                    {/* Bartik IV Node Z_it + Unobserved U_it */}
                    {dag.bartikIv && (
                      <g>
                        <line x1="98" y1="150" x2="164" y2="150" stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth="2" markerEnd="url(#ed-arrow-teal)" />
                        <circle cx="70" cy="150" r="24" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth="1.6" />
                        <text x="70" y="154" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="11" fontWeight="700" fill={EDITORIAL_COLORS.emeraldTeal}>
                          Zᵢₜ
                        </text>
                        <path d="M 225 174 Q 330 226 435 174" fill="none" stroke={EDITORIAL_COLORS.imperialClaret} strokeWidth="1.5" strokeDasharray="4 3" markerEnd="url(#ed-arrow-claret)" />
                        <text
                          x="330"
                          y="214"
                          textAnchor="middle"
                          fontFamily={EDITORIAL_FONTS.mono}
                          fontSize="9.5"
                          fill={EDITORIAL_COLORS.imperialClaret}
                          paintOrder="stroke"
                          stroke="#ffffff"
                          strokeWidth="3"
                        >
                          Unobserved Uᵢₜ ↔ (Dᵢₜ, Yᵢₜ)
                        </text>
                      </g>
                    )}

                    {/* Staggered Adoption Cohort Node G_i */}
                    {dag.staggeredCohort && (
                      <g>
                        <line x1="114" y1="106" x2="174" y2="134" stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth="1.6" markerEnd="url(#ed-arrow-primary)" />
                        <rect x="24" y="88" width="92" height="32" rx="5" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth="1.4" />
                        <text x="70" y="108" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="10.2" fontWeight="700" fill={EDITORIAL_COLORS.prussianBlue}>
                          Gᵢ Cohort
                        </text>
                      </g>
                    )}

                    {/* Serial Lags Node D_{i,t-1} */}
                    {dag.serialLags && (
                      <g>
                        <line x1="118" y1="214" x2="178" y2="174" stroke={EDITORIAL_COLORS.subtitleSlate} strokeWidth="1.5" markerEnd="url(#ed-arrow-muted)" />
                        <rect x="28" y="202" width="102" height="36" rx="5" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.border} strokeWidth="1.3" />
                        <text x="79" y="218" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="10.2" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                          Dᵢ,ₜ₋₁
                        </text>
                        <text x="79" y="231" textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="8.3" fill={EDITORIAL_COLORS.subtitleSlate}>
                          Embargo eₕ ≥ h+1
                        </text>
                      </g>
                    )}

                    {/* Attrition Collider Node R_it */}
                    {dag.attrition && (
                      <g>
                        <line x1="496" y1="150" x2="546" y2="150" stroke={EDITORIAL_COLORS.imperialClaret} strokeWidth="1.5" markerEnd="url(#ed-arrow-claret)" />
                        <rect x="550" y="130" width="92" height="40" rx="5" fill="#ffffff" stroke={EDITORIAL_COLORS.burnishedGold} strokeWidth="1.5" />
                        <text x="596" y="147" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="10.2" fontWeight="700" fill={EDITORIAL_COLORS.burnishedGold}>
                          Rᵢₜ = 1
                        </text>
                        <text x="596" y="161" textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="8.3" fill={EDITORIAL_COLORS.subtitleSlate}>
                          IPCW Survival
                        </text>
                      </g>
                    )}

                    {/* Design / Power Node */}
                    {dag.powerDesign && (
                      <g>
                        <line x1="528" y1="226" x2="478" y2="180" stroke={EDITORIAL_COLORS.subtitleSlate} strokeWidth="1.3" strokeDasharray="3 2" markerEnd="url(#ed-arrow-muted)" />
                        <rect x="462" y="228" width="178" height="38" rx="5" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.hairlineGold} strokeWidth="1.3" />
                        <text x="551" y="244" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.8" fontWeight="700" fill={EDITORIAL_COLORS.obsidian}>
                          (N, T, ρ, ICC) → DEFF₂way
                        </text>
                        <text x="551" y="257" textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="8.3" fill={EDITORIAL_COLORS.subtitleSlate}>
                          2-Way Cluster Power &amp; MDE
                        </text>
                      </g>
                    )}

                    {/* Core Nodes: X_it, D_it, Y_it */}
                    <rect x="286" y="30" width="88" height="32" rx="5" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.border} strokeWidth="1.4" />
                    <text x="330" y="50" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="11" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                      Xᵢₜ (p)
                    </text>

                    <circle cx="200" cy="150" r="32" fill="#ffffff" stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth="2.2" />
                    <text
                      x="200"
                      y={dag.binaryInteractive || dag.continuousDose ? '146' : '153.5'}
                      textAnchor="middle"
                      fontFamily={EDITORIAL_FONTS.mono}
                      fontSize="12"
                      fontWeight="700"
                      fill={EDITORIAL_COLORS.prussianBlue}
                    >
                      D<tspan fontSize="8.5" dy="2.5">it</tspan>
                    </text>
                    {(dag.binaryInteractive || dag.continuousDose) && (
                      <text x="200" y="162" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="8.5" fill={EDITORIAL_COLORS.subtitleSlate}>
                        {dag.continuousDose ? 'd ∈ ℝ₊' : '{0, 1}'}
                      </text>
                    )}

                    <circle cx="460" cy="150" r="32" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.obsidian} strokeWidth="2.2" />
                    <text
                      x="460"
                      y={dag.nonnegCount ? '146' : '153.5'}
                      textAnchor="middle"
                      fontFamily={EDITORIAL_FONTS.mono}
                      fontSize="12"
                      fontWeight="700"
                      fill={EDITORIAL_COLORS.obsidian}
                    >
                      Y<tspan fontSize="8.5" dy="2.5">{dag.serialLags ? 'i,t+h' : 'it'}</tspan>
                    </text>
                    {dag.nonnegCount && (
                      <text x="460" y="162" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="8" fill={EDITORIAL_COLORS.emeraldTeal}>
                        Y ≥ 0 (PPML)
                      </text>
                    )}
                  </g>
                </EditorialSvgFrame>
              </div>

              {/* Formal Identification Output Card */}
              <div className="border border-rule rounded-md p-4 bg-surface-subtle space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-ink">
                    Primary Model:{' '}
                    <span className="font-mono text-accent">{dagDiagnosis.label}</span>
                  </span>
                  <span className="font-mono text-[11px] text-ink-secondary">
                    fe={dagDiagnosis.feStrategy} · split={dagDiagnosis.resampling} · vce={dagDiagnosis.vce}
                  </span>
                </div>

                <div className="px-3 py-2 bg-surface border border-rule rounded text-xs text-ink-strong overflow-x-auto">
                  <span className="text-[11px] font-mono text-ink-muted mr-2">Identification:</span>
                  <MathTex tex={dagDiagnosis.idConditionTex} />
                </div>

                {dagDiagnosis.frontierAddons.length > 0 && (
                  <div className="text-xs font-mono text-positive">
                    Additional Co-Active Frontier Modules: {dagDiagnosis.frontierAddons.join(' + ')}
                  </div>
                )}

                <ul className="space-y-1 text-xs text-ink-secondary list-disc pl-4 leading-relaxed">
                  {dagDiagnosis.threats.map((t, i) => (
                    <li key={i}>{t}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: CONTINUOUS-TREATMENT DOSE-RESPONSE (GPS_DML) */}
      {tab === 'gps_dml' && (
        <div className="border border-rule rounded-lg overflow-hidden bg-surface">
          <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-rule">
            <div className="lg:col-span-4 p-6 bg-surface-subtle space-y-5">
              <div className="space-y-1">
                <h4 className="text-sm font-bold text-ink">
                  Continuous-Treatment <span className="font-mono">GPS_DML</span>
                </h4>
                <p className="text-xs text-ink-secondary leading-relaxed">
                  Estimates nonlinear dose-response{' '}
                  <MathTex tex="\mu(d) = \mathbb{E}[Y_{it}(d)]" /> and marginal effect{' '}
                  <MathTex tex="\theta(d) = \partial_d \mu(d)" /> via cross-fitted Generalized
                  Propensity Score kernel orthogonalization.
                </p>
              </div>

              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-ink-strong">Structural Response Shape</div>
                <div className="grid grid-cols-1 gap-1.5">
                  {(
                    [
                      ['inverted_u', 'Inverted-U (Optimal Tax / Subsidy Peak)'],
                      ['concave', 'Concave Diminishing Marginal Returns'],
                      ['threshold', 'S-Curve Policy Adoption Threshold'],
                    ] as [DoseShape, string][]
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setDoseShape(id)}
                      className={`text-left px-3 py-2 text-xs font-medium rounded border transition-colors cursor-pointer ${
                        doseShape === id
                          ? 'bg-surface border-accent text-ink'
                          : 'bg-surface border-rule text-ink-secondary hover:border-rule-strong'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-2 pt-3 border-t border-rule">
                <div className="flex justify-between text-xs">
                  <label htmlFor="gps-bw" className="font-semibold text-ink-strong">
                    Kernel Bandwidth (h)
                  </label>
                  <span className="font-mono font-semibold text-accent tabular-nums">
                    {bandwidthH.toFixed(2)}
                  </span>
                </div>
                <input
                  id="gps-bw"
                  type="range"
                  min={0.15}
                  max={0.8}
                  step={0.05}
                  value={bandwidthH}
                  onChange={(e) => setBandwidthH(parseFloat(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div className="space-y-2">
                <div className="flex justify-between text-xs">
                  <label htmlFor="gps-dose" className="font-semibold text-ink-strong">
                    Inspect Dose Intensity (d)
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    d = {evalDose.toFixed(1)}
                  </span>
                </div>
                <input
                  id="gps-dose"
                  type="range"
                  min={0.5}
                  max={9.5}
                  step={0.5}
                  value={evalDose}
                  onChange={(e) => setEvalDose(parseFloat(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>
            </div>

            <div className="lg:col-span-8 p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="grid grid-cols-3 gap-3 flex-1 min-w-[260px]">
                  <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                    <div className="text-[11px] text-ink-muted">Dose Effect μ̂(d)</div>
                    <div className="text-base font-bold font-mono text-ink tabular-nums mt-0.5">
                      {gpsResult.muAt.toFixed(3)}
                    </div>
                  </div>
                  <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                    <div className="text-[11px] text-ink-muted">Marginal θ̂(d) = ∂μ/∂d</div>
                    <div
                      className={`text-base font-bold font-mono tabular-nums mt-0.5 ${
                        gpsResult.marginalAt >= 0 ? 'text-positive' : 'text-accent'
                      }`}
                    >
                      {gpsResult.marginalAt >= 0 ? '+' : ''}
                      {gpsResult.marginalAt.toFixed(3)}
                    </div>
                  </div>
                  <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                    <div className="text-[11px] text-ink-muted">Optimal Dose Peak d*</div>
                    <div className="text-base font-bold font-mono text-accent tabular-nums mt-0.5">
                      d* = {gpsResult.bestPt.d.toFixed(1)}
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => exportSvgWithWatermark(gpsSvgRef.current, 'paneldml-gps-dose-response')}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>SVG</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => exportPngWithWatermark(gpsSvgRef.current, 'paneldml-gps-dose-response')}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <ImageIcon className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>PNG</span>
                  </button>
                </div>
              </div>

              <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
                <EditorialSvgFrame
                  svgRef={gpsSvgRef}
                  width={svgW}
                  height={svgH}
                  kicker="PANELDML  ·  CONTINUOUS DOSE-RESPONSE (GPS_DML)"
                  title="Orthogonal Continuous-Treatment Dose-Response Curve"
                  subtitle={`Kernel bandwidth h = ${bandwidthH.toFixed(2)} · Optimal dose peak d* = ${gpsResult.bestPt.d.toFixed(1)} · 95% simultaneous uniform wild band`}
                  sourceLeft="Source: Sarkodie (2026), paneldml · Cross-Fitted GPS Kernel Orthogonalization"
                  methodRight="Two-Way Clustered Uniform Band"
                  ariaLabel="Continuous treatment dose-response curve with simultaneous 95% confidence band"
                  legendItems={[
                    { label: 'GPS_DML Est. μ(d)', color: EDITORIAL_COLORS.prussianBlue, kind: 'marker' },
                    { label: 'True Structural DGP', color: EDITORIAL_COLORS.obsidian, kind: 'dashed' },
                    { label: '95% Simultaneous Band', color: EDITORIAL_COLORS.prussianBand, kind: 'band' },
                    { label: `Inspected Dose (d=${evalDose.toFixed(1)})`, color: EDITORIAL_COLORS.emeraldTeal, kind: 'marker' },
                  ]}
                >
                  {/* Subtle Horizontal Gridlines */}
                  {Array.from({ length: 5 }, (_, i) => {
                    const v = gpsYBounds.min + ((gpsYBounds.max - gpsYBounds.min) * i) / 4;
                    const y = gpsY(v);
                    return (
                      <g key={i}>
                        <line x1={padL} y1={y} x2={svgW - padR} y2={y} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.75} />
                        <text x={padL - 8} y={y + 3.2} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                          {v.toFixed(1)}
                        </text>
                      </g>
                    );
                  })}

                  {/* X-axis Ticks & Subtle Grid */}
                  {[0, 2.5, 5, 7.5, 10].map((d) => (
                    <g key={d}>
                      <line x1={gpsX(d)} y1={padT} x2={gpsX(d)} y2={svgH - padB} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.6} strokeOpacity={0.65} />
                      <text x={gpsX(d)} y={svgH - padB + 15} textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                        {d.toFixed(1)}
                      </text>
                    </g>
                  ))}

                  {/* Left and Bottom Spines Only (Top & Right Removed) */}
                  <line x1={padL} y1={padT} x2={padL} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
                  <line x1={padL} y1={svgH - padB} x2={svgW - padR} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

                  {/* Simultaneous Uniform Band */}
                  <path
                    d={`${gpsResult.grid
                      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${gpsX(p.d).toFixed(1)} ${gpsY(p.muHat + p.simHalf).toFixed(1)}`)
                      .join(' ')} ${[...gpsResult.grid]
                      .reverse()
                      .map((p) => `L ${gpsX(p.d).toFixed(1)} ${gpsY(p.muHat - p.simHalf).toFixed(1)}`)
                      .join(' ')} Z`}
                    fill={EDITORIAL_COLORS.prussianBand}
                    fillOpacity={0.42}
                  />

                  {/* True DGP Curve (Deep Obsidian Dashed) */}
                  <path
                    d={gpsResult.grid
                      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${gpsX(p.d).toFixed(1)} ${gpsY(p.trueVal).toFixed(1)}`)
                      .join(' ')}
                    fill="none"
                    stroke={EDITORIAL_COLORS.obsidian}
                    strokeWidth={1.4}
                    strokeDasharray="4 3"
                  />

                  {/* Estimated GPS-DML Curve (Royal Prussian Blue) */}
                  <path
                    d={gpsResult.grid
                      .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${gpsX(p.d).toFixed(1)} ${gpsY(p.muHat).toFixed(1)}`)
                      .join(' ')}
                    fill="none"
                    stroke={EDITORIAL_COLORS.prussianBlue}
                    strokeWidth={2.3}
                  />

                  {/* White-Centered Line Markers */}
                  {gpsResult.grid
                    .filter((_, idx) => idx % 4 === 0)
                    .map((p) => (
                      <circle
                        key={p.d}
                        cx={gpsX(p.d)}
                        cy={gpsY(p.muHat)}
                        r={3}
                        fill="#ffffff"
                        stroke={EDITORIAL_COLORS.prussianBlue}
                        strokeWidth={1.6}
                      />
                    ))}

                  {/* Active Inspection Vertical Guide & White-Centered Emerald Marker */}
                  <line x1={gpsX(evalDose)} y1={padT} x2={gpsX(evalDose)} y2={svgH - padB} stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth={1.2} strokeDasharray="3 2" />
                  <circle cx={gpsX(evalDose)} cy={gpsY(gpsResult.muAt)} r={5} fill="#ffffff" stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth={2.2} />

                  {/* Gold-Bordered Callout Pill placed in clear whitespace */}
                  <EditorialCalloutPill
                    boxX={evalDose > 6 ? padL + 16 : svgW - padR - 142}
                    boxY={padT + 8}
                    boxW={132}
                    boxH={30}
                    line1={`Est. μ(${evalDose.toFixed(1)}) = ${gpsResult.muAt.toFixed(2)}`}
                    line2={`Marginal ∂μ/∂d = ${gpsResult.marginalAt >= 0 ? '+' : ''}${gpsResult.marginalAt.toFixed(2)}`}
                    targetX={gpsX(evalDose)}
                    targetY={gpsY(gpsResult.muAt)}
                    accentColor={EDITORIAL_COLORS.emeraldTeal}
                  />

                  {/* Axis Labels */}
                  <text x={padL + plotW / 2} y={svgH - 36} textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                    Continuous Treatment Dose Intensity (d)
                  </text>
                  <text
                    x={18}
                    y={padT + plotH / 2}
                    textAnchor="middle"
                    transform={`rotate(-90 18 ${padT + plotH / 2})`}
                    fontFamily={EDITORIAL_FONTS.sans}
                    fontSize="10"
                    fontWeight="600"
                    fill={EDITORIAL_COLORS.obsidian}
                  >
                    Expected Outcome μ(d)
                  </text>
                </EditorialSvgFrame>
              </div>

              <div className="bg-code-bg text-code-ink rounded-md overflow-hidden">
                <div className="px-4 py-2 border-b border-code-border flex items-center justify-between text-[11px] font-mono text-code-muted">
                  <span>Python · GPS_DML Continuous Dose-Response</span>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(gpsResult.snippet);
                      setCopiedGps(true);
                      window.setTimeout(() => setCopiedGps(false), 1800);
                    }}
                    className="inline-flex items-center gap-1 text-code-ink hover:text-white cursor-pointer"
                  >
                    {copiedGps ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                    <span>{copiedGps ? 'Copied' : 'Copy'}</span>
                  </button>
                </div>
                <pre className="p-4 text-[11px] font-mono overflow-x-auto leading-relaxed">
                  <code>{gpsResult.snippet}</code>
                </pre>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: PANEL POWER & MDE CALCULATOR */}
      {tab === 'power_mde' && (
        <div className="border border-rule rounded-lg overflow-hidden bg-surface">
          <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-rule">
            <div className="lg:col-span-4 p-6 bg-surface-subtle space-y-4">
              <div className="text-xs font-semibold text-ink">
                Two-Way Clustered Panel Design Parameters
              </div>

              <div className="space-y-1.5">
                <div className="flex justify-between text-xs">
                  <label htmlFor="pwr-n" className="text-ink-strong font-medium">Panel Units (N)</label>
                  <span className="font-mono font-semibold text-ink tabular-nums">{unitsN}</span>
                </div>
                <input id="pwr-n" type="range" min={50} max={2000} step={50} value={unitsN} onChange={(e) => setUnitsN(parseInt(e.target.value, 10))} className="w-full accent-accent cursor-pointer" />
              </div>

              <div className="space-y-1.5">
                <div className="flex justify-between text-xs">
                  <label htmlFor="pwr-t" className="text-ink-strong font-medium">Time Periods (T)</label>
                  <span className="font-mono font-semibold text-ink tabular-nums">{periodsT}</span>
                </div>
                <input id="pwr-t" type="range" min={3} max={30} step={1} value={periodsT} onChange={(e) => setPeriodsT(parseInt(e.target.value, 10))} className="w-full accent-accent cursor-pointer" />
              </div>

              <div className="space-y-1.5">
                <div className="flex justify-between text-xs">
                  <label htmlFor="pwr-rho" className="text-ink-strong font-medium">AR(1) Serial Correlation (ρ)</label>
                  <span className="font-mono font-semibold text-accent tabular-nums">{rhoAr1.toFixed(2)}</span>
                </div>
                <input id="pwr-rho" type="range" min={0} max={0.9} step={0.05} value={rhoAr1} onChange={(e) => setRhoAr1(parseFloat(e.target.value))} className="w-full accent-accent cursor-pointer" />
              </div>

              <div className="space-y-1.5">
                <div className="flex justify-between text-xs">
                  <label htmlFor="pwr-icc" className="text-ink-strong font-medium">Common-Shock Time ICC</label>
                  <span className="font-mono font-semibold text-accent tabular-nums">{timeIcc.toFixed(2)}</span>
                </div>
                <input id="pwr-icc" type="range" min={0} max={0.35} step={0.01} value={timeIcc} onChange={(e) => setTimeIcc(parseFloat(e.target.value))} className="w-full accent-accent cursor-pointer" />
              </div>

              <div className="grid grid-cols-2 gap-3 pt-2 border-t border-rule">
                <div className="space-y-1">
                  <label htmlFor="pwr-target" className="text-[11px] font-medium text-ink-secondary">Target Power</label>
                  <select
                    id="pwr-target"
                    value={targetPower}
                    onChange={(e) => setTargetPower(parseFloat(e.target.value))}
                    className="w-full px-2.5 py-1.5 text-xs font-mono border border-rule-strong rounded bg-surface"
                  >
                    <option value={0.8}>80% (0.80)</option>
                    <option value={0.85}>85% (0.85)</option>
                    <option value={0.9}>90% (0.90)</option>
                    <option value={0.95}>95% (0.95)</option>
                  </select>
                </div>
                <div className="space-y-1">
                  <label htmlFor="pwr-alpha" className="text-[11px] font-medium text-ink-secondary">Two-Sided α</label>
                  <select
                    id="pwr-alpha"
                    value={alphaLevel}
                    onChange={(e) => setAlphaLevel(parseFloat(e.target.value))}
                    className="w-full px-2.5 py-1.5 text-xs font-mono border border-rule-strong rounded bg-surface"
                  >
                    <option value={0.1}>0.10</option>
                    <option value={0.05}>0.05</option>
                    <option value={0.01}>0.01</option>
                  </select>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="flex justify-between text-xs">
                  <label htmlFor="pwr-share" className="text-ink-strong font-medium">Treated Share (p)</label>
                  <span className="font-mono text-ink tabular-nums">{Math.round(treatShare * 100)}%</span>
                </div>
                <input id="pwr-share" type="range" min={0.1} max={0.5} step={0.05} value={treatShare} onChange={(e) => setTreatShare(parseFloat(e.target.value))} className="w-full accent-accent cursor-pointer" />
              </div>
            </div>

            <div className="lg:col-span-8 p-6 space-y-5">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                  <div className="text-[11px] text-ink-muted">Panel-Valid MDE</div>
                  <div className="text-lg font-bold font-mono text-accent tabular-nums mt-0.5">
                    {powerResult.mde2Way.toFixed(3)} SD
                  </div>
                </div>
                <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                  <div className="text-[11px] text-ink-muted">Naive i.i.d. MDE</div>
                  <div className="text-lg font-bold font-mono text-accent tabular-nums mt-0.5">
                    {powerResult.mdeIid.toFixed(3)} SD
                  </div>
                </div>
                <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                  <div className="text-[11px] text-ink-muted">2-Way Design Effect</div>
                  <div className="text-lg font-bold font-mono text-ink tabular-nums mt-0.5">
                    {powerResult.deff2Way.toFixed(2)}×
                  </div>
                </div>
                <div className="border border-rule rounded-md p-3 bg-surface-subtle">
                  <div className="text-[11px] text-ink-muted">Effective Sample n_eff</div>
                  <div className="text-lg font-bold font-mono text-ink tabular-nums mt-0.5">
                    {Math.round(powerResult.nEff).toLocaleString()}
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-ink">
                    Statistical Power Curve: Two-Way CGM Valid vs. Naive i.i.d. Assumption
                  </span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => exportSvgWithWatermark(powerSvgRef.current, 'paneldml-power-mde-curve')}
                      className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded cursor-pointer"
                    >
                      <Download className="w-3 h-3" />
                      <span>SVG</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => exportPngWithWatermark(powerSvgRef.current, 'paneldml-power-mde-curve')}
                      className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded cursor-pointer"
                    >
                      <ImageIcon className="w-3 h-3" />
                      <span>PNG</span>
                    </button>
                  </div>
                </div>

                <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
                  <EditorialSvgFrame
                    svgRef={powerSvgRef}
                    width={svgW}
                    height={svgH}
                    kicker="PANELDML  ·  EXPERIMENTAL DESIGN & POWER"
                    title="Two-Way Clustered Panel Statistical Power & MDE"
                    subtitle={`Panel N = ${unitsN}, T = ${periodsT} · AR(1) ρ = ${rhoAr1.toFixed(2)}, Time ICC = ${timeIcc.toFixed(2)} · 2-Way DEFF = ${powerResult.deff2Way.toFixed(2)}×`}
                    sourceLeft="Source: Sarkodie (2026), paneldml · Two-Way CGM Panel Power Engine"
                    methodRight={`Two-Sided α = ${alphaLevel.toFixed(2)}`}
                    ariaLabel="Statistical power curves comparing two-way clustered panel power against naive i.i.d. power"
                    legendItems={[
                      { label: 'Two-Way CGM Valid Power', color: EDITORIAL_COLORS.prussianBlue, kind: 'marker' },
                      { label: 'Naive i.i.d. Assumption', color: EDITORIAL_COLORS.imperialClaret, kind: 'dashed' },
                      { label: `Target Power (${Math.round(targetPower * 100)}%)`, color: EDITORIAL_COLORS.emeraldTeal, kind: 'dashed' },
                    ]}
                  >
                    {/* Subtle Gridlines */}
                    {[0, 0.25, 0.5, 0.75, 1].map((p) => (
                      <g key={p}>
                        <line x1={padL} y1={pwrY(p)} x2={svgW - padR} y2={pwrY(p)} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.75} />
                        <text x={padL - 8} y={pwrY(p) + 3.2} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                          {Math.round(p * 100)}%
                        </text>
                      </g>
                    ))}
                    {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                      const dVal = frac * powerResult.maxDelta;
                      return (
                        <g key={frac}>
                          <line x1={pwrX(dVal)} y1={padT} x2={pwrX(dVal)} y2={svgH - padB} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.6} strokeOpacity={0.65} />
                          <text x={pwrX(dVal)} y={svgH - padB + 15} textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                            {dVal.toFixed(2)}
                          </text>
                        </g>
                      );
                    })}

                    {/* Left & Bottom Spines Only */}
                    <line x1={padL} y1={padT} x2={padL} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
                    <line x1={padL} y1={svgH - padB} x2={svgW - padR} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

                    {/* Target Power Horizontal Reference */}
                    <line x1={padL} y1={pwrY(targetPower)} x2={svgW - padR} y2={pwrY(targetPower)} stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth={1.25} strokeDasharray="4 3" />
                    <text
                      x={svgW - padR - 4}
                      y={pwrY(targetPower) - 5}
                      textAnchor="end"
                      fontFamily={EDITORIAL_FONTS.mono}
                      fontSize="8.8"
                      fontWeight="600"
                      fill={EDITORIAL_COLORS.emeraldTeal}
                      paintOrder="stroke"
                      stroke="#ffffff"
                      strokeWidth="3"
                    >
                      Target {Math.round(targetPower * 100)}%
                    </text>

                    {/* Naive i.i.d. Power Curve (Imperial Claret Dashed) */}
                    <path
                      d={powerResult.curve
                        .map((c, idx) => `${idx === 0 ? 'M' : 'L'} ${pwrX(c.delta).toFixed(1)} ${pwrY(c.pwrIid).toFixed(1)}`)
                        .join(' ')}
                      fill="none"
                      stroke={EDITORIAL_COLORS.imperialClaret}
                      strokeWidth={1.8}
                      strokeDasharray="5 3"
                    />

                    {/* Panel-Valid 2-Way CGM Power Curve (Royal Prussian Blue) */}
                    <path
                      d={powerResult.curve
                        .map((c, idx) => `${idx === 0 ? 'M' : 'L'} ${pwrX(c.delta).toFixed(1)} ${pwrY(c.pwr2Way).toFixed(1)}`)
                        .join(' ')}
                      fill="none"
                      stroke={EDITORIAL_COLORS.prussianBlue}
                      strokeWidth={2.4}
                    />
                    {powerResult.curve
                      .filter((_, idx) => idx % 5 === 0)
                      .map((c) => (
                        <circle
                          key={c.delta}
                          cx={pwrX(c.delta)}
                          cy={pwrY(c.pwr2Way)}
                          r={2.9}
                          fill="#ffffff"
                          stroke={EDITORIAL_COLORS.prussianBlue}
                          strokeWidth={1.6}
                        />
                      ))}

                    {/* MDE Vertical Drop & White-Centered Marker */}
                    <line x1={pwrX(powerResult.mde2Way)} y1={pwrY(targetPower)} x2={pwrX(powerResult.mde2Way)} y2={svgH - padB} stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth={1.2} strokeDasharray="2 2" />
                    <circle cx={pwrX(powerResult.mde2Way)} cy={pwrY(targetPower)} r={4.8} fill="#ffffff" stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth={2.2} />

                    {/* Gold-Bordered MDE Callout Pill in Lower-Right Whitespace */}
                    <EditorialCalloutPill
                      boxX={svgW - padR - 154}
                      boxY={svgH - padB - 48}
                      boxW={144}
                      boxH={32}
                      line1={`Valid MDE = ${powerResult.mde2Way.toFixed(3)} SD`}
                      line2={`vs. Naive ${powerResult.mdeIid.toFixed(3)} SD`}
                      targetX={pwrX(powerResult.mde2Way)}
                      targetY={pwrY(targetPower)}
                      accentColor={EDITORIAL_COLORS.prussianBlue}
                    />

                    {/* Axis Titles */}
                    <text x={padL + plotW / 2} y={svgH - 36} textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                      True Standardized Treatment Effect Size (δ in SD)
                    </text>
                    <text
                      x={18}
                      y={padT + plotH / 2}
                      textAnchor="middle"
                      transform={`rotate(-90 18 ${padT + plotH / 2})`}
                      fontFamily={EDITORIAL_FONTS.sans}
                      fontSize="10"
                      fontWeight="600"
                      fill={EDITORIAL_COLORS.obsidian}
                    >
                      Statistical Power (1 − β)
                    </text>
                  </EditorialSvgFrame>
                </div>
              </div>

              <div className="border border-rule rounded-md p-4 bg-surface-subtle space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-ink">
                    Auto-Generated Pre-Analysis Plan (PAP) Power Statement
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      navigator.clipboard?.writeText(powerResult.papParagraph);
                      setCopiedPap(true);
                      window.setTimeout(() => setCopiedPap(false), 1800);
                    }}
                    className="inline-flex items-center gap-1.5 px-3 py-1 text-xs font-medium text-accent bg-accent-soft hover:bg-accent-soft-strong border border-accent-border rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    {copiedPap ? <Check className="w-3.5 h-3.5 text-positive" /> : <Copy className="w-3.5 h-3.5" />}
                    <span>{copiedPap ? 'Copied PAP Text' : 'Copy for PAP'}</span>
                  </button>
                </div>
                <p className="text-xs text-ink-secondary leading-relaxed">{powerResult.papParagraph}</p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

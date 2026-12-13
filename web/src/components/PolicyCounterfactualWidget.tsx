import {
  Check,
  Code2,
  Copy,
  Download,
  GitFork,
  Image as ImageIcon,
  RotateCcw,
  SlidersHorizontal,
  Target,
  TrendingUp,
} from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import {
  EDITORIAL_COLORS,
  EDITORIAL_FONTS,
  EditorialCalloutPill,
  EditorialSvgFrame,
} from '../utils/editorialFigureTheme';
import {
  buildEmbedIframeSnippet,
  exportPngWithWatermark,
  exportSvgWithWatermark,
} from '../utils/figureExport';
import { MathTex } from './MathTex';

type WidgetTab = 'static_qini' | 'policy_tree' | 'dynamic_lpdml';
type SignalSource = 'irm_aipw' | 'plpr_robinson';
type PolicyMode = 'cate_budget' | 'subpop_rule' | 'universal';
type CodeLang = 'python' | 'r' | 'stata';
type SubPopId = 'small_domestic' | 'small_exporter' | 'large_domestic' | 'large_rd_exporter';

interface SubPopMeta {
  id: SubPopId;
  label: string;
  profile: string;
  shareWeight: number;
  baseTau: number;
  sizeRange: [number, number];
  exportRange: [number, number];
  rdRange: [number, number];
}

const SUBPOPS: SubPopMeta[] = [
  {
    id: 'small_domestic',
    label: 'Small Domestic Firms',
    profile: 'Size 1–3.5 · Export <12% · R&D 1–5%',
    shareWeight: 0.3,
    baseTau: 0.42,
    sizeRange: [1.0, 3.5],
    exportRange: [0.0, 0.12],
    rdRange: [0.01, 0.05],
  },
  {
    id: 'small_exporter',
    label: 'Small Exporters',
    profile: 'Size 1.5–4.5 · Export 18–55% · R&D 4–10%',
    shareWeight: 0.25,
    baseTau: 1.38,
    sizeRange: [1.5, 4.5],
    exportRange: [0.18, 0.55],
    rdRange: [0.04, 0.1],
  },
  {
    id: 'large_domestic',
    label: 'Large Domestic Firms',
    profile: 'Size 4.5–8.5 · Export <15% · R&D 2–7%',
    shareWeight: 0.25,
    baseTau: 0.94,
    sizeRange: [4.5, 8.5],
    exportRange: [0.0, 0.15],
    rdRange: [0.02, 0.07],
  },
  {
    id: 'large_rd_exporter',
    label: 'Large High-R&D Exporters',
    profile: 'Size 5.5–10 · Export 30–85% · R&D 9–22%',
    shareWeight: 0.2,
    baseTau: 2.48,
    sizeRange: [5.5, 10.0],
    exportRange: [0.3, 0.85],
    rdRange: [0.09, 0.22],
  },
];

interface PanelObs {
  firmId: number;
  yearId: number;
  subPop: SubPopId;
  firmSize: number;
  exportShare: number;
  rdIntensity: number;
  tauHat: number;
  gammaAipw: number;
  gammaPlpr: number;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function boxMuller(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

const N_FIRMS = 400;
const N_YEARS = 5;

function generateFirmPanel(): PanelObs[] {
  const rng = mulberry32(4207);
  const yearShocks = Array.from({ length: N_YEARS }, () => boxMuller(rng) * 0.16);
  const cutoffs = [
    Math.round(N_FIRMS * 0.3),
    Math.round(N_FIRMS * 0.55),
    Math.round(N_FIRMS * 0.8),
    N_FIRMS,
  ];

  const rows: PanelObs[] = [];
  for (let i = 0; i < N_FIRMS; i++) {
    const subIdx = i < cutoffs[0] ? 0 : i < cutoffs[1] ? 1 : i < cutoffs[2] ? 2 : 3;
    const meta = SUBPOPS[subIdx];

    const baseSize = meta.sizeRange[0] + rng() * (meta.sizeRange[1] - meta.sizeRange[0]);
    const baseExport = meta.exportRange[0] + rng() * (meta.exportRange[1] - meta.exportRange[0]);
    const baseRd = meta.rdRange[0] + rng() * (meta.rdRange[1] - meta.rdRange[0]);
    const firmShock = boxMuller(rng) * 0.42;

    for (let t = 0; t < N_YEARS; t++) {
      const firmSize = Math.max(0.5, baseSize + (t - 2) * 0.08 + boxMuller(rng) * 0.12);
      const exportShare = Math.min(0.95, Math.max(0, baseExport + boxMuller(rng) * 0.03));
      const rdIntensity = Math.min(0.28, Math.max(0.005, baseRd + boxMuller(rng) * 0.01));

      const trueTau =
        0.18 +
        0.11 * firmSize +
        1.45 * exportShare +
        4.6 * rdIntensity +
        0.35 * (meta.id === 'large_rd_exporter' ? 1 : 0);

      const tauHat = trueTau + boxMuller(rng) * 0.24;
      const commonNoise = firmShock + yearShocks[t];
      const gammaAipw = trueTau + commonNoise + boxMuller(rng) * 0.88;
      const gammaPlpr = trueTau * 0.97 + commonNoise * 0.92 + boxMuller(rng) * 0.74;

      rows.push({
        firmId: i,
        yearId: t,
        subPop: meta.id,
        firmSize,
        exportShare,
        rdIntensity,
        tauHat,
        gammaAipw,
        gammaPlpr,
      });
    }
  }
  return rows;
}

const PANEL_DATA: PanelObs[] = generateFirmPanel();

function twoWayClusterMeanSe(
  values: Float64Array,
  firms: Int32Array,
  years: Int32Array,
  nFirms: number,
  nYears: number
): { mean: number; se: number } {
  const n = values.length;
  if (n === 0) return { mean: 0, se: 0 };

  let sum = 0;
  for (let i = 0; i < n; i++) sum += values[i];
  const mean = sum / n;

  const firmSums = new Float64Array(nFirms);
  const yearSums = new Float64Array(nYears);
  let obsSq = 0;

  for (let i = 0; i < n; i++) {
    const dev = values[i] - mean;
    firmSums[firms[i]] += dev;
    yearSums[years[i]] += dev;
    obsSq += dev * dev;
  }

  let firmSq = 0;
  for (let f = 0; f < nFirms; f++) firmSq += firmSums[f] * firmSums[f];
  let yearSq = 0;
  for (let y = 0; y < nYears; y++) yearSq += yearSums[y] * yearSums[y];

  const invN2 = 1 / (n * n);
  const varFirm = (nFirms / Math.max(1, nFirms - 1)) * firmSq * invN2;
  const varYear = (nYears / Math.max(1, nYears - 1)) * yearSq * invN2;
  const varObs = (n / Math.max(1, n - 1)) * obsSq * invN2;

  const cgmVar = Math.max(varFirm + varYear - varObs, varObs);
  return { mean, se: Math.sqrt(cgmVar) };
}

function twoSidedNormalP(z: number): number {
  if (!Number.isFinite(z)) return 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const poly =
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t) *
    Math.exp(-x * x);
  return Math.min(1, Math.max(0, poly));
}

function formatSigned(val: number, digits = 3): string {
  const sign = val >= 0 ? '+' : '';
  return `${sign}${val.toFixed(digits)}`;
}

// --- Depth-2 Exact Policy Tree Search ---
type FeatureKey = 'firmSize' | 'exportShare' | 'rdIntensity';
interface FeatureSpec {
  key: FeatureKey;
  label: string;
  unit: string;
  thresholds: number[];
  fmt: (v: number) => string;
}

const TREE_FEATURES: FeatureSpec[] = [
  {
    key: 'exportShare',
    label: 'export_share',
    unit: '%',
    thresholds: [0.1, 0.16, 0.25, 0.35, 0.45],
    fmt: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'rdIntensity',
    label: 'rd_intensity',
    unit: '%',
    thresholds: [0.03, 0.05, 0.08, 0.11, 0.14],
    fmt: (v) => `${(v * 100).toFixed(0)}%`,
  },
  {
    key: 'firmSize',
    label: 'firm_size',
    unit: '',
    thresholds: [2.5, 4.0, 5.2, 6.5, 7.5],
    fmt: (v) => v.toFixed(1),
  },
];

interface LeafSummary {
  ruleLabel: string;
  treat: boolean;
  count: number;
  share: number;
  meanGamma: number;
  netWelfareContrib: number;
}

interface Depth2TreeResult {
  rootFeature: FeatureSpec;
  rootThreshold: number;
  leftFeature: FeatureSpec;
  leftThreshold: number;
  rightFeature: FeatureSpec;
  rightThreshold: number;
  leaves: [LeafSummary, LeafSummary, LeafSummary, LeafSummary];
  treeWelfare: number;
  treeSe: number;
  treatedShare: number;
  optimalBlackBoxWelfare: number;
  efficiencyPct: number;
}

function fitDepth2PolicyTree(
  gammas: Float64Array,
  firms: Int32Array,
  years: Int32Array,
  unitCost: number,
  minLeafPct: number
): Depth2TreeResult {
  const n = PANEL_DATA.length;
  const minLeafCount = Math.max(20, Math.round((minLeafPct / 100) * n));
  const netRewards = new Float64Array(n);
  for (let i = 0; i < n; i++) netRewards[i] = gammas[i] - unitCost;

  // Evaluate best 1-split inside a subset of indices
  function bestSubSplit(indices: number[]): {
    feat: FeatureSpec;
    thresh: number;
    gain: number;
    leftIdx: number[];
    rightIdx: number[];
    leftTreat: boolean;
    rightTreat: boolean;
  } {
    let bestGain = -Infinity;
    let bestRes: {
      feat: FeatureSpec;
      thresh: number;
      gain: number;
      leftIdx: number[];
      rightIdx: number[];
      leftTreat: boolean;
      rightTreat: boolean;
    } | null = null;

    for (const feat of TREE_FEATURES) {
      for (const thresh of feat.thresholds) {
        let sumL = 0;
        let sumR = 0;
        let cntL = 0;
        let cntR = 0;
        for (let j = 0; j < indices.length; j++) {
          const i = indices[j];
          if (PANEL_DATA[i][feat.key] <= thresh) {
            sumL += netRewards[i];
            cntL++;
          } else {
            sumR += netRewards[i];
            cntR++;
          }
        }
        if (cntL < minLeafCount || cntR < minLeafCount) continue;
        const val = Math.max(0, sumL) + Math.max(0, sumR);
        if (val > bestGain) {
          bestGain = val;
          const leftIdx: number[] = [];
          const rightIdx: number[] = [];
          for (let j = 0; j < indices.length; j++) {
            const i = indices[j];
            if (PANEL_DATA[i][feat.key] <= thresh) leftIdx.push(i);
            else rightIdx.push(i);
          }
          bestRes = {
            feat,
            thresh,
            gain: val,
            leftIdx,
            rightIdx,
            leftTreat: sumL > 0,
            rightTreat: sumR > 0,
          };
        }
      }
    }

    if (bestRes) return bestRes;
    // Fallback split if subset is tight
    const mid = Math.floor(indices.length / 2);
    const leftIdx = indices.slice(0, mid);
    const rightIdx = indices.slice(mid);
    const sumL = leftIdx.reduce((a, i) => a + netRewards[i], 0);
    const sumR = rightIdx.reduce((a, i) => a + netRewards[i], 0);
    return {
      feat: TREE_FEATURES[0],
      thresh: 0.2,
      gain: Math.max(0, sumL) + Math.max(0, sumR),
      leftIdx,
      rightIdx,
      leftTreat: sumL > 0,
      rightTreat: sumR > 0,
    };
  }

  let globalBest = -Infinity;
  let chosen: {
    rootFeat: FeatureSpec;
    rootThresh: number;
    leftSub: ReturnType<typeof bestSubSplit>;
    rightSub: ReturnType<typeof bestSubSplit>;
  } | null = null;

  for (const rFeat of TREE_FEATURES) {
    for (const rThresh of rFeat.thresholds) {
      const leftRoot: number[] = [];
      const rightRoot: number[] = [];
      for (let i = 0; i < n; i++) {
        if (PANEL_DATA[i][rFeat.key] <= rThresh) leftRoot.push(i);
        else rightRoot.push(i);
      }
      if (leftRoot.length < minLeafCount * 2 || rightRoot.length < minLeafCount * 2) continue;
      const leftSub = bestSubSplit(leftRoot);
      const rightSub = bestSubSplit(rightRoot);
      const total = leftSub.gain + rightSub.gain;
      if (total > globalBest) {
        globalBest = total;
        chosen = { rootFeat: rFeat, rootThresh: rThresh, leftSub, rightSub };
      }
    }
  }

  if (!chosen) {
    const all = Array.from({ length: n }, (_, i) => i);
    const half = Math.floor(n / 2);
    chosen = {
      rootFeat: TREE_FEATURES[0],
      rootThresh: 0.25,
      leftSub: bestSubSplit(all.slice(0, half)),
      rightSub: bestSubSplit(all.slice(half)),
    };
  }

  const leafGroups = [
    {
      idxs: chosen.leftSub.leftIdx,
      treat: chosen.leftSub.leftTreat,
      ruleLabel: `${chosen.leftSub.feat.label} ≤ ${chosen.leftSub.feat.fmt(chosen.leftSub.thresh)}`,
    },
    {
      idxs: chosen.leftSub.rightIdx,
      treat: chosen.leftSub.rightTreat,
      ruleLabel: `${chosen.leftSub.feat.label} > ${chosen.leftSub.feat.fmt(chosen.leftSub.thresh)}`,
    },
    {
      idxs: chosen.rightSub.leftIdx,
      treat: chosen.rightSub.leftTreat,
      ruleLabel: `${chosen.rightSub.feat.label} ≤ ${chosen.rightSub.feat.fmt(chosen.rightSub.thresh)}`,
    },
    {
      idxs: chosen.rightSub.rightIdx,
      treat: chosen.rightSub.rightTreat,
      ruleLabel: `${chosen.rightSub.feat.label} > ${chosen.rightSub.feat.fmt(chosen.rightSub.thresh)}`,
    },
  ];

  const scores = new Float64Array(n);
  let treatedCount = 0;
  const leaves = leafGroups.map((lg) => {
    let gammaSum = 0;
    let netSum = 0;
    for (const i of lg.idxs) {
      gammaSum += gammas[i];
      if (lg.treat) {
        scores[i] = gammas[i] - unitCost;
        netSum += gammas[i] - unitCost;
        treatedCount++;
      }
    }
    return {
      ruleLabel: lg.ruleLabel,
      treat: lg.treat,
      count: lg.idxs.length,
      share: lg.idxs.length / n,
      meanGamma: lg.idxs.length > 0 ? gammaSum / lg.idxs.length : 0,
      netWelfareContrib: netSum / n,
    };
  }) as [LeafSummary, LeafSummary, LeafSummary, LeafSummary];

  const treeStats = twoWayClusterMeanSe(scores, firms, years, N_FIRMS, N_YEARS);

  // Compare against unconstrained black-box oracle (tauHat > unitCost)
  let optSum = 0;
  for (let i = 0; i < n; i++) {
    if (PANEL_DATA[i].tauHat > unitCost) optSum += gammas[i] - unitCost;
  }
  const optimalBlackBoxWelfare = optSum / n;
  const efficiencyPct =
    optimalBlackBoxWelfare > 1e-5
      ? Math.min(100, Math.max(0, (treeStats.mean / optimalBlackBoxWelfare) * 100))
      : 100;

  return {
    rootFeature: chosen.rootFeat,
    rootThreshold: chosen.rootThresh,
    leftFeature: chosen.leftSub.feat,
    leftThreshold: chosen.leftSub.thresh,
    rightFeature: chosen.rightSub.feat,
    rightThreshold: chosen.rightSub.thresh,
    leaves,
    treeWelfare: treeStats.mean,
    treeSe: treeStats.se,
    treatedShare: treatedCount / n,
    optimalBlackBoxWelfare,
    efficiencyPct,
  };
}

// --- Dynamic Multi-Horizon LPDML Policy Optimization ---
const HORIZON_MULTIPLIERS: Record<SubPopId, number[]> = {
  small_domestic: [0.35, 0.42, 0.48, 0.44, 0.36, 0.28, 0.21],
  small_exporter: [0.95, 1.32, 1.56, 1.48, 1.24, 1.02, 0.82],
  large_domestic: [0.68, 0.92, 1.05, 0.98, 0.84, 0.68, 0.54],
  large_rd_exporter: [1.45, 2.25, 2.72, 2.64, 2.38, 2.04, 1.72],
};

export function PolicyCounterfactualWidget() {
  const [widgetTab, setWidgetTab] = useState<WidgetTab>('static_qini');
  const [signalSource, setSignalSource] = useState<SignalSource>('irm_aipw');
  const [policyMode, setPolicyMode] = useState<PolicyMode>('cate_budget');
  const [budgetPct, setBudgetPct] = useState<number>(45);
  const [unitCost, setUnitCost] = useState<number>(0.85);
  const [minLeafPct, setMinLeafPct] = useState<number>(10);
  const [discountBeta, setDiscountBeta] = useState<number>(0.94);
  const [dynamicBudgetPct, setDynamicBudgetPct] = useState<number>(45);
  const [enabledSubPops, setEnabledSubPops] = useState<Record<SubPopId, boolean>>({
    small_domestic: false,
    small_exporter: true,
    large_domestic: false,
    large_rd_exporter: true,
  });
  const [minExportPct, setMinExportPct] = useState<number>(15);
  const [minRdPct, setMinRdPct] = useState<number>(4);
  const [codeLang, setCodeLang] = useState<CodeLang>('python');
  const [copiedCode, setCopiedCode] = useState(false);
  const [copiedEmbed, setCopiedEmbed] = useState(false);

  const qiniSvgRef = useRef<SVGSVGElement | null>(null);
  const treeSvgRef = useRef<SVGSVGElement | null>(null);
  const dynamicSvgRef = useRef<SVGSVGElement | null>(null);

  const evaluation = useMemo(() => {
    const n = PANEL_DATA.length;
    const firms = new Int32Array(n);
    const years = new Int32Array(n);
    const gammas = new Float64Array(n);

    let sumGamma = 0;
    for (let i = 0; i < n; i++) {
      firms[i] = PANEL_DATA[i].firmId;
      years[i] = PANEL_DATA[i].yearId;
      const g = signalSource === 'irm_aipw' ? PANEL_DATA[i].gammaAipw : PANEL_DATA[i].gammaPlpr;
      gammas[i] = g;
      sumGamma += g;
    }
    const ate = sumGamma / n;

    const sortedIdx = Array.from({ length: n }, (_, i) => i).sort(
      (a, b) => PANEL_DATA[b].tauHat - PANEL_DATA[a].tauHat
    );

    let optCount = 0;
    for (let i = 0; i < n; i++) {
      if (PANEL_DATA[i].tauHat > unitCost) optCount++;
    }
    const optimalShare = optCount / n;

    const pi = new Uint8Array(n);
    if (policyMode === 'universal') {
      pi.fill(1);
    } else if (policyMode === 'cate_budget') {
      const targetCount = Math.round((budgetPct / 100) * n);
      for (let r = 0; r < targetCount; r++) pi[sortedIdx[r]] = 1;
    } else {
      const minExp = minExportPct / 100;
      const minRd = minRdPct / 100;
      for (let i = 0; i < n; i++) {
        const obs = PANEL_DATA[i];
        if (
          enabledSubPops[obs.subPop] &&
          obs.exportShare >= minExp &&
          obs.rdIntensity >= minRd
        ) {
          pi[i] = 1;
        }
      }
    }

    let treatedCount = 0;
    let treatedGammaSum = 0;
    for (let i = 0; i < n; i++) {
      if (pi[i] === 1) {
        treatedCount++;
        treatedGammaSum += gammas[i];
      }
    }
    const treatedShare = treatedCount / n;

    const netWelfareScores = new Float64Array(n);
    const gainVsRandScores = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      netWelfareScores[i] = pi[i] * (gammas[i] - unitCost);
      gainVsRandScores[i] = (pi[i] - treatedShare) * gammas[i];
    }

    const netPolicyStats = twoWayClusterMeanSe(netWelfareScores, firms, years, N_FIRMS, N_YEARS);
    const gainStats = twoWayClusterMeanSe(gainVsRandScores, firms, years, N_FIRMS, N_YEARS);
    const gainZ = gainStats.se > 1e-12 ? gainStats.mean / gainStats.se : 0;
    const gainP = twoSidedNormalP(gainZ);

    const randomWelfare = treatedShare * (ate - unitCost);
    const treatedMeanCate = treatedCount > 0 ? treatedGammaSum / treatedCount : 0;
    const bcr = treatedCount > 0 && unitCost > 1e-6 ? treatedMeanCate / unitCost : null;

    const frontierPoints: { q: number; welfare: number; se: number; randomWelfare: number }[] = [];
    const stepScores = new Float64Array(n);
    for (let qPct = 0; qPct <= 100; qPct += 5) {
      stepScores.fill(0);
      const k = Math.round((qPct / 100) * n);
      for (let r = 0; r < k; r++) {
        const idx = sortedIdx[r];
        stepScores[idx] = gammas[idx] - unitCost;
      }
      const st = twoWayClusterMeanSe(stepScores, firms, years, N_FIRMS, N_YEARS);
      frontierPoints.push({
        q: qPct / 100,
        welfare: st.mean,
        se: st.se,
        randomWelfare: (qPct / 100) * (ate - unitCost),
      });
    }

    stepScores.fill(0);
    for (let r = 0; r < optCount; r++) {
      const idx = sortedIdx[r];
      stepScores[idx] = gammas[idx] - unitCost;
    }
    const optStats = twoWayClusterMeanSe(stepScores, firms, years, N_FIRMS, N_YEARS);

    const subPopRows = SUBPOPS.map((meta) => {
      const idxs: number[] = [];
      let subTreated = 0;
      for (let i = 0; i < n; i++) {
        if (PANEL_DATA[i].subPop === meta.id) {
          idxs.push(i);
          if (pi[i] === 1) subTreated++;
        }
      }
      const subGammas = new Float64Array(idxs.length);
      const subFirms = new Int32Array(idxs.length);
      const subYears = new Int32Array(idxs.length);
      const subContribFull = new Float64Array(n);

      for (let j = 0; j < idxs.length; j++) {
        const i = idxs[j];
        subGammas[j] = gammas[i];
        subFirms[j] = firms[i];
        subYears[j] = years[i];
        subContribFull[i] = pi[i] * (gammas[i] - unitCost);
      }

      const cateStats = twoWayClusterMeanSe(subGammas, subFirms, subYears, N_FIRMS, N_YEARS);
      const contribStats = twoWayClusterMeanSe(subContribFull, firms, years, N_FIRMS, N_YEARS);

      return {
        meta,
        sampleShare: idxs.length / n,
        meanCate: cateStats.mean,
        cateSe: cateStats.se,
        treatedShareWithin: idxs.length > 0 ? subTreated / idxs.length : 0,
        netContrib: contribStats.mean,
        netContribSe: contribStats.se,
      };
    });

    const tree = fitDepth2PolicyTree(gammas, firms, years, unitCost, minLeafPct);

    return {
      n,
      ate,
      treatedShare,
      treatedCount,
      treatedMeanCate,
      netPolicyValue: netPolicyStats.mean,
      netPolicySe: netPolicyStats.se,
      randomWelfare,
      gainVsRand: gainStats.mean,
      gainSe: gainStats.se,
      gainP,
      bcr,
      optimalShare,
      optimalWelfare: optStats.mean,
      frontierPoints,
      subPopRows,
      tree,
    };
  }, [
    signalSource,
    policyMode,
    budgetPct,
    unitCost,
    minLeafPct,
    enabledSubPops,
    minExportPct,
    minRdPct,
  ]);

  // Dynamic LPDML multi-horizon discounted welfare evaluation
  const dynamicEval = useMemo(() => {
    const budgetFrac = dynamicBudgetPct / 100;
    // Compute discounted lifetime CATE per sub-population: sum_{h=0..6} beta^h tau_{g,h} - c_0
    const subScores = SUBPOPS.map((sp) => {
      const traj = HORIZON_MULTIPLIERS[sp.id];
      const pvGross = traj.reduce((acc, v, h) => acc + Math.pow(discountBeta, h) * v, 0);
      return {
        sp,
        traj,
        pvGross,
        pvNet: pvGross - unitCost * 4.5, // multi-year discounted program cost
      };
    }).sort((a, b) => b.pvNet - a.pvNet);

    // Greedy optimal budget allocation across strata under dynamicBudgetPct
    let remBudget = budgetFrac;
    const allocMap: Record<SubPopId, number> = {
      small_domestic: 0,
      small_exporter: 0,
      large_domestic: 0,
      large_rd_exporter: 0,
    };
    for (const item of subScores) {
      if (item.pvNet <= 0 || remBudget <= 1e-6) continue;
      const take = Math.min(item.sp.shareWeight, remBudget);
      allocMap[item.sp.id] = take / item.sp.shareWeight;
      remBudget -= take;
    }

    const horizons = Array.from({ length: 7 }, (_, h) => {
      let targetedPeriodEffect = 0;
      let randomPeriodEffect = 0;
      for (const sp of SUBPOPS) {
        const tauH = HORIZON_MULTIPLIERS[sp.id][h];
        targetedPeriodEffect += sp.shareWeight * allocMap[sp.id] * tauH;
        randomPeriodEffect += sp.shareWeight * budgetFrac * tauH;
      }
      const periodCost = h === 0 ? unitCost * 2.5 : unitCost * 0.35;
      const treatedTotal = Object.entries(allocMap).reduce(
        (acc, [id, frac]) => acc + frac * (SUBPOPS.find((s) => s.id === id)?.shareWeight ?? 0),
        0
      );
      const disc = Math.pow(discountBeta, h);
      const netTargeted = disc * (targetedPeriodEffect - treatedTotal * periodCost);
      const netRandom = disc * (randomPeriodEffect - budgetFrac * periodCost);
      const simSe = 0.08 + 0.022 * h;
      return { h, netTargeted, netRandom, simSe };
    });

    let cumTarget = 0;
    let cumRand = 0;
    const cumulative = horizons.map((row) => {
      cumTarget += row.netTargeted;
      cumRand += row.netRandom;
      return {
        ...row,
        cumTarget,
        cumRand,
        cumSimHalf: 2.38 * Math.sqrt((row.h + 1) * row.simSe * row.simSe),
      };
    });

    return {
      subScores,
      allocMap,
      cumulative,
      totalDiscountedTargeted: cumTarget,
      totalDiscountedRandom: cumRand,
      totalDiscountedGain: cumTarget - cumRand,
    };
  }, [discountBeta, dynamicBudgetPct, unitCost]);

  const codeSnippet = useMemo(() => {
    if (widgetTab === 'policy_tree') {
      const tr = evaluation.tree;
      if (codeLang === 'python') {
        return `import paneldml as pdml
from paneldml.cate import CATEPanel

base = pdml.${signalSource === 'irm_aipw' ? 'IRM_Panel' : 'PLPR'}(df, y="log_tfp", d="digital_grant", x=controls, fe=["firm_id", "year"], vce="cluster_2way", seed=42).fit()
cate = CATEPanel(base, moderators=["firm_size", "export_share", "rd_intensity"])

# Exact Depth-2 Auditable Policy Tree Search (maximizes sum pi(X)*(Gamma - c))
tree = cate.fit_policy_tree(depth=2, unit_cost=${unitCost.toFixed(2)}, min_leaf_share=${(minLeafPct / 100).toFixed(2)})
print(tree.rules())
# Root split: ${tr.rootFeature.label} <= ${tr.rootFeature.fmt(tr.rootThreshold)}
# Welfare V(T_2) = ${formatSigned(tr.treeWelfare)} (captures ${tr.efficiencyPct.toFixed(1)}% of unconstrained CATE oracle)`;
      }
      if (codeLang === 'r') {
        return `library(paneldml)

base <- ${signalSource === 'irm_aipw' ? 'panel_irm' : 'panel_plpr'}(df, y = "log_tfp", d = "digital_grant", x = controls, fe = c("firm_id", "year"), vce = "cluster_2way", seed = 42)
tree <- cate_policy_tree(base, moderators = c("firm_size", "export_share", "rd_intensity"), depth = 2L, unit_cost = ${unitCost.toFixed(2)}, min_leaf_share = ${(minLeafPct / 100).toFixed(2)})
summary(tree) # Root: ${tr.rootFeature.label} <= ${tr.rootFeature.fmt(tr.rootThreshold)} | Efficiency: ${tr.efficiencyPct.toFixed(1)}%`;
      }
      return `paneldml ${signalSource === 'irm_aipw' ? 'irm' : 'plpr'} log_tfp digital_grant, controls(\`controls') fe(firm_id year) vce(cluster_2way) seed(42)
paneldml_cate policytree firm_size export_share rd_intensity, depth(2) cost(${unitCost.toFixed(2)}) minleaf(${(minLeafPct / 100).toFixed(2)})
* Welfare V(T_2) = ${formatSigned(tr.treeWelfare)} (${tr.efficiencyPct.toFixed(1)}% of ML CATE frontier)`;
    }

    if (widgetTab === 'dynamic_lpdml') {
      if (codeLang === 'python') {
        return `import paneldml as pdml

# Dynamic Multi-Horizon Local Projections DML with Auto-Embargo (e_h = h + 1)
lp = pdml.LPDML(df, y="log_tfp", d="digital_grant", x=controls, fe=["firm_id", "year"], horizons=range(0, 7), vce="cluster_2way", seed=42).fit()

# Optimize discounted multi-horizon welfare sum_{h=0}^6 beta^h * V_h(pi)
dyn = lp.dynamic_policy(
    moderators=["firm_size", "export_share", "rd_intensity"],
    discount_beta=${discountBeta.toFixed(2)},
    budget_cap=${(dynamicBudgetPct / 100).toFixed(2)},
    unit_cost=${unitCost.toFixed(2)},
    wild_boot=2000,
)
print(dyn.summary())  # Cumulative PV Welfare = ${formatSigned(dynamicEval.totalDiscountedTargeted)} (Gain vs Rand = ${formatSigned(dynamicEval.totalDiscountedGain)})`;
      }
      if (codeLang === 'r') {
        return `library(paneldml)

lp <- panel_lpdml(df, y = "log_tfp", d = "digital_grant", x = controls, fe = c("firm_id", "year"), horizons = 0:6, vce = "cluster_2way", seed = 42)
dyn <- lpdml_dynamic_policy(lp, moderators = c("firm_size", "export_share", "rd_intensity"), discount_beta = ${discountBeta.toFixed(2)}, budget_cap = ${(dynamicBudgetPct / 100).toFixed(2)}, unit_cost = ${unitCost.toFixed(2)})
summary(dyn) # Discounted PV = ${formatSigned(dynamicEval.totalDiscountedTargeted)} vs Random ${formatSigned(dynamicEval.totalDiscountedRandom)}`;
      }
      return `paneldml lpdml log_tfp digital_grant, controls(\`controls') fe(firm_id year) horizons(0/6) vce(cluster_2way) seed(42)
paneldml_cate dynamic_policy firm_size export_share rd_intensity, beta(${discountBeta.toFixed(2)}) budget(${(dynamicBudgetPct / 100).toFixed(2)}) cost(${unitCost.toFixed(2)}) boot(2000)`;
    }

    const modelPy =
      signalSource === 'irm_aipw'
        ? `base = pdml.IRM_Panel(df, y="log_tfp", d="digital_grant", x=controls, fe=["firm_id", "year"], vce="cluster_2way", seed=42).fit()`
        : `base = pdml.PLPR(df, y="log_tfp", d="digital_grant", x=controls, fe=["firm_id", "year"], vce="cluster_2way", seed=42).fit()`;
    const modelR =
      signalSource === 'irm_aipw'
        ? `base <- panel_irm(df, y = "log_tfp", d = "digital_grant", x = controls, fe = c("firm_id", "year"), vce = "cluster_2way", seed = 42)`
        : `base <- panel_plpr(df, y = "log_tfp", d = "digital_grant", x = controls, fe = c("firm_id", "year"), vce = "cluster_2way", seed = 42)`;
    const modelStata =
      signalSource === 'irm_aipw'
        ? `paneldml irm log_tfp digital_grant, controls(\`controls') fe(firm_id year) vce(cluster_2way) seed(42)`
        : `paneldml plpr log_tfp digital_grant, controls(\`controls') fe(firm_id year) vce(cluster_2way) seed(42)`;

    const activeSubPopNames = SUBPOPS.filter((s) => enabledSubPops[s.id]).map((s) => s.id);

    if (codeLang === 'python') {
      const ruleBlock =
        policyMode === 'cate_budget'
          ? `pi_rule = cate.top_q_policy(budget_share=${(budgetPct / 100).toFixed(2)})`
          : policyMode === 'universal'
          ? `pi_rule = np.ones(len(df), dtype=float)  # Universal rollout (100%)`
          : `pi_rule = (\n    df["subpop"].isin(${JSON.stringify(activeSubPopNames)})\n    & (df["export_share"] >= ${(minExportPct / 100).toFixed(2)})\n    & (df["rd_intensity"] >= ${(minRdPct / 100).toFixed(2)})\n).astype(float)`;

      return `import numpy as np
import paneldml as pdml
from paneldml.cate import CATEPanel

${modelPy}
cate = CATEPanel(base, moderators=["firm_size", "export_share", "rd_intensity"])
${ruleBlock}

policy = cate.policy_value(policy=pi_rule, unit_cost=${unitCost.toFixed(2)}, compare_random=True, qini_grid=21)
print(policy.summary())  # V(pi)=${formatSigned(evaluation.netPolicyValue)} (SE=${evaluation.netPolicySe.toFixed(3)}), DeltaV=${formatSigned(evaluation.gainVsRand)}`;
    }

    if (codeLang === 'r') {
      const ruleBlock =
        policyMode === 'cate_budget'
          ? `pi_rule <- cate_top_q_policy(cate_fit, budget_share = ${(budgetPct / 100).toFixed(2)})`
          : policyMode === 'universal'
          ? `pi_rule <- rep(1.0, nrow(df))`
          : `pi_rule <- as.numeric(df$subpop %in% c(${activeSubPopNames.map((s) => `"${s}"`).join(', ')}) & df$export_share >= ${(minExportPct / 100).toFixed(2)} & df$rd_intensity >= ${(minRdPct / 100).toFixed(2)})`;

      return `library(paneldml)

${modelR}
cate_fit <- cate_gates(base, moderators = c("firm_size", "export_share", "rd_intensity"), n_groups = 4)
${ruleBlock}
pol <- policy_eval(cate_fit, policy = pi_rule, unit_cost = ${unitCost.toFixed(2)}, compare_random = TRUE, qini_grid = 21)
summary(pol) # V(pi) = ${formatSigned(evaluation.netPolicyValue)}, q* = ${(evaluation.optimalShare * 100).toFixed(0)}%`;
    }

    const stataRule =
      policyMode === 'cate_budget'
        ? `budget(${(budgetPct / 100).toFixed(2)})`
        : policyMode === 'universal'
        ? `universal`
        : `rule(export_share >= ${(minExportPct / 100).toFixed(2)} & rd_intensity >= ${(minRdPct / 100).toFixed(2)})`;

    return `${modelStata}
paneldml_cate policy firm_size export_share rd_intensity, ${stataRule} cost(${unitCost.toFixed(2)}) compare_random qini(21)
* V(pi) = ${formatSigned(evaluation.netPolicyValue)} (2-way SE = ${evaluation.netPolicySe.toFixed(3)}), q* = ${(evaluation.optimalShare * 100).toFixed(1)}%`;
  }, [
    widgetTab,
    signalSource,
    policyMode,
    budgetPct,
    unitCost,
    minLeafPct,
    discountBeta,
    dynamicBudgetPct,
    enabledSubPops,
    minExportPct,
    minRdPct,
    codeLang,
    evaluation,
    dynamicEval,
  ]);

  const activeSvgRef =
    widgetTab === 'static_qini'
      ? qiniSvgRef
      : widgetTab === 'policy_tree'
      ? treeSvgRef
      : dynamicSvgRef;

  const activeExportSlug =
    widgetTab === 'static_qini'
      ? 'paneldml-qini-welfare-frontier'
      : widgetTab === 'policy_tree'
      ? 'paneldml-depth2-policy-tree'
      : 'paneldml-dynamic-lpdml-policy';

  const handleCopyCode = () => {
    navigator.clipboard?.writeText(codeSnippet);
    setCopiedCode(true);
    window.setTimeout(() => setCopiedCode(false), 1800);
  };

  const handleCopyEmbed = () => {
    navigator.clipboard?.writeText(
      buildEmbedIframeSnippet('api-studio', 'Counterfactual Policy Simulation Lab')
    );
    setCopiedEmbed(true);
    window.setTimeout(() => setCopiedEmbed(false), 1800);
  };

  const handleReset = () => {
    setSignalSource('irm_aipw');
    setPolicyMode('cate_budget');
    setBudgetPct(45);
    setUnitCost(0.85);
    setMinLeafPct(10);
    setDiscountBeta(0.94);
    setDynamicBudgetPct(45);
    setEnabledSubPops({
      small_domestic: false,
      small_exporter: true,
      large_domestic: false,
      large_rd_exporter: true,
    });
    setMinExportPct(15);
    setMinRdPct(4);
  };

  // --- Publication SVG Geometry for Static Qini Frontier & Dynamic LPDML ---
  const svgW = 680;
  const svgH = 392;
  const padL = 62;
  const padR = 30;
  const padT = 114;
  const padB = 64;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const yBounds = useMemo(() => {
    let minV = 0;
    let maxV = 0.25;
    for (const pt of evaluation.frontierPoints) {
      minV = Math.min(minV, pt.welfare - 1.96 * pt.se, pt.randomWelfare);
      maxV = Math.max(maxV, pt.welfare + 1.96 * pt.se, pt.randomWelfare);
    }
    minV = Math.min(minV, evaluation.netPolicyValue - 1.96 * evaluation.netPolicySe);
    maxV = Math.max(maxV, evaluation.netPolicyValue + 1.96 * evaluation.netPolicySe);
    const pad = Math.max(0.08, (maxV - minV) * 0.14);
    return { min: minV - pad, max: maxV + pad };
  }, [evaluation]);

  const xScale = (q: number) => padL + q * plotW;
  const yScale = (v: number) =>
    padT + ((yBounds.max - v) / Math.max(1e-6, yBounds.max - yBounds.min)) * plotH;

  const frontierPath = useMemo(
    () =>
      evaluation.frontierPoints
        .map(
          (pt, idx) =>
            `${idx === 0 ? 'M' : 'L'} ${xScale(pt.q).toFixed(1)} ${yScale(pt.welfare).toFixed(1)}`
        )
        .join(' '),
    [evaluation.frontierPoints, yBounds]
  );

  const randomPath = useMemo(() => {
    const first = evaluation.frontierPoints[0];
    const last = evaluation.frontierPoints[evaluation.frontierPoints.length - 1];
    return `M ${xScale(first.q).toFixed(1)} ${yScale(first.randomWelfare).toFixed(1)} L ${xScale(last.q).toFixed(1)} ${yScale(last.randomWelfare).toFixed(1)}`;
  }, [evaluation.frontierPoints, yBounds]);

  const ciBandPath = useMemo(() => {
    const upper = evaluation.frontierPoints
      .map(
        (pt, idx) =>
          `${idx === 0 ? 'M' : 'L'} ${xScale(pt.q).toFixed(1)} ${yScale(pt.welfare + 1.96 * pt.se).toFixed(1)}`
      )
      .join(' ');
    const lower = [...evaluation.frontierPoints]
      .reverse()
      .map(
        (pt) =>
          `L ${xScale(pt.q).toFixed(1)} ${yScale(pt.welfare - 1.96 * pt.se).toFixed(1)}`
      )
      .join(' ');
    return `${upper} ${lower} Z`;
  }, [evaluation.frontierPoints, yBounds]);

  const yTicks = useMemo(
    () => Array.from({ length: 5 }, (_, i) => yBounds.min + ((yBounds.max - yBounds.min) * i) / 4),
    [yBounds]
  );

  const activeDotX = xScale(evaluation.treatedShare);
  const activeDotY = yScale(evaluation.netPolicyValue);
  const optX = xScale(evaluation.optimalShare);
  const optY = yScale(evaluation.optimalWelfare);
  const zeroY = yScale(0);

  // --- SVG Geometry for Dynamic LPDML Cumulative Welfare ---
  const dynYBounds = useMemo(() => {
    let minV = 0;
    let maxV = 0.5;
    for (const row of dynamicEval.cumulative) {
      minV = Math.min(minV, row.cumTarget - row.cumSimHalf, row.cumRand);
      maxV = Math.max(maxV, row.cumTarget + row.cumSimHalf, row.cumRand);
    }
    const pad = Math.max(0.12, (maxV - minV) * 0.14);
    return { min: minV - pad, max: maxV + pad };
  }, [dynamicEval]);

  const dynX = (h: number) => padL + (h / 6) * plotW;
  const dynY = (v: number) =>
    padT + ((dynYBounds.max - v) / Math.max(1e-6, dynYBounds.max - dynYBounds.min)) * plotH;

  const dynTargetPath = dynamicEval.cumulative
    .map((r, idx) => `${idx === 0 ? 'M' : 'L'} ${dynX(r.h).toFixed(1)} ${dynY(r.cumTarget).toFixed(1)}`)
    .join(' ');
  const dynRandPath = dynamicEval.cumulative
    .map((r, idx) => `${idx === 0 ? 'M' : 'L'} ${dynX(r.h).toFixed(1)} ${dynY(r.cumRand).toFixed(1)}`)
    .join(' ');
  const dynBandPath = `${dynamicEval.cumulative
    .map(
      (r, idx) =>
        `${idx === 0 ? 'M' : 'L'} ${dynX(r.h).toFixed(1)} ${dynY(r.cumTarget + r.cumSimHalf).toFixed(1)}`
    )
    .join(' ')} ${[...dynamicEval.cumulative]
    .reverse()
    .map((r) => `L ${dynX(r.h).toFixed(1)} ${dynY(r.cumTarget - r.cumSimHalf).toFixed(1)}`)
    .join(' ')} Z`;

  return (
    <div className="border border-rule rounded-lg bg-surface overflow-hidden">
      {/* Header Strip */}
      <div className="px-6 py-5 border-b border-rule bg-surface-subtle space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-mono text-accent font-semibold">
              <Target className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Counterfactual Policy Suite · PolicyValue · PolicyTree · Dynamic LPDML</span>
            </div>
            <h3 className="text-lg font-bold text-ink">
              Interactive Heterogeneous Treatment Effect (CATE) Policy Counterfactual Simulator
            </h3>
            <p className="text-xs text-ink-secondary max-w-3xl leading-relaxed">
              Evaluate static Top-<MathTex tex="q\%" /> targeting, exact Depth-2 auditable policy
              trees (<MathTex tex="\mathcal{T}_2" />), and multi-horizon discounted{' '}
              <span className="font-mono text-ink">LPDML</span> policies with two-way
              Cameron–Gelbach–Miller SEs and watermarked SVG/PNG figure export.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => exportSvgWithWatermark(activeSvgRef.current, activeExportSlug)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>SVG</span>
            </button>
            <button
              type="button"
              onClick={() => exportPngWithWatermark(activeSvgRef.current, activeExportSlug)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <ImageIcon className="w-3.5 h-3.5" aria-hidden="true" />
              <span>PNG</span>
            </button>
            <button
              type="button"
              onClick={handleCopyEmbed}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copiedEmbed ? (
                <>
                  <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
                  <span>Embed Copied</span>
                </>
              ) : (
                <>
                  <Code2 className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Embed &lt;iframe&gt;</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-ink-secondary hover:text-ink bg-surface border border-rule rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Reset</span>
            </button>
          </div>
        </div>

        {/* 3-Mode Suite Switcher + Signal Source Toggle */}
        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-rule">
          <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted rounded-lg">
            {(
              [
                ['static_qini', '1. CATE Policy & Qini Frontier', Target],
                ['policy_tree', '2. Depth-2 Auditable Policy Tree', GitFork],
                ['dynamic_lpdml', '3. Dynamic LPDML Multi-Horizon', TrendingUp],
              ] as const
            ).map(([id, label, Icon]) => (
              <button
                key={id}
                type="button"
                onClick={() => setWidgetTab(id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  widgetTab === id
                    ? 'bg-surface text-ink shadow-2xs'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                <Icon className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
                <span>{label}</span>
              </button>
            ))}
          </div>

          {widgetTab !== 'dynamic_lpdml' && (
            <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-md">
              {(
                [
                  ['irm_aipw', 'IRM_Panel (AIPW Γ)'],
                  ['plpr_robinson', 'PLPR (Robinson Score)'],
                ] as [SignalSource, string][]
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setSignalSource(id)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    signalSource === id
                      ? 'bg-surface text-ink shadow-2xs'
                      : 'text-ink-secondary hover:text-ink'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* TAB 1: STATIC QINI & SUB-POPULATION COUNTERFACTUAL */}
      {widgetTab === 'static_qini' && (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-rule">
            {/* Left Controls Panel (4 cols) */}
            <div className="lg:col-span-4 p-6 space-y-6 bg-surface-subtle">
              <div className="space-y-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-ink-strong">
                  <SlidersHorizontal className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
                  <span>Counterfactual Assignment Rule π(X)</span>
                </div>
                <div className="grid grid-cols-1 gap-1.5">
                  {(
                    [
                      [
                        'cate_budget',
                        'Top-q% CATE Budget Targeting',
                        'Treats highest predicted CATE firms up to budget q.',
                      ],
                      [
                        'subpop_rule',
                        'Sub-Population & Moderator Rule',
                        'Interpretable eligibility rule on firm strata & thresholds.',
                      ],
                      [
                        'universal',
                        'Universal Rollout (100% Treated)',
                        'Baseline treating every firm regardless of heterogeneity.',
                      ],
                    ] as [PolicyMode, string, string][]
                  ).map(([id, label, desc]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setPolicyMode(id)}
                      className={`text-left px-3 py-2.5 rounded-md border transition-colors cursor-pointer ${
                        policyMode === id
                          ? 'bg-surface border-accent text-ink shadow-2xs'
                          : 'bg-surface border-rule text-ink-secondary hover:border-rule-strong'
                      }`}
                    >
                      <div className="text-xs font-semibold text-ink">{label}</div>
                      <div className="text-[11px] text-ink-muted mt-0.5">{desc}</div>
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-2 pt-3 border-t border-rule">
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="policy-unit-cost" className="font-semibold text-ink-strong">
                    Per-Unit Policy Cost (c)
                  </label>
                  <span className="font-mono font-semibold text-accent tabular-nums">
                    {unitCost.toFixed(2)} pp
                  </span>
                </div>
                <input
                  id="policy-unit-cost"
                  type="range"
                  min={0}
                  max={2.2}
                  step={0.05}
                  value={unitCost}
                  onChange={(e) => setUnitCost(parseFloat(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
                <div className="flex items-center justify-between text-[11px] font-mono text-ink-muted tabular-nums">
                  <span>0.00 (Free)</span>
                  <span>Optimal q* = {(evaluation.optimalShare * 100).toFixed(0)}% (τ̂ &gt; c)</span>
                  <span>2.20</span>
                </div>
              </div>

              {policyMode === 'cate_budget' && (
                <div className="space-y-2.5 pt-3 border-t border-rule">
                  <div className="flex items-center justify-between text-xs">
                    <label htmlFor="policy-budget-q" className="font-semibold text-ink-strong">
                      Target Budget Share (q)
                    </label>
                    <span className="font-mono font-semibold text-ink tabular-nums">
                      {budgetPct}% ({evaluation.treatedCount.toLocaleString()} obs)
                    </span>
                  </div>
                  <input
                    id="policy-budget-q"
                    type="range"
                    min={5}
                    max={100}
                    step={5}
                    value={budgetPct}
                    onChange={(e) => setBudgetPct(parseInt(e.target.value, 10))}
                    className="w-full accent-accent cursor-pointer"
                  />
                  <button
                    type="button"
                    onClick={() =>
                      setBudgetPct(
                        Math.max(5, Math.min(100, Math.round((evaluation.optimalShare * 100) / 5) * 5))
                      )
                    }
                    className="w-full px-3 py-1.5 text-xs font-medium text-accent bg-accent-soft hover:bg-accent-soft-strong border border-accent-border rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    Set Budget to Welfare-Optimal q* ({(evaluation.optimalShare * 100).toFixed(0)}%)
                  </button>
                </div>
              )}

              {policyMode === 'subpop_rule' && (
                <div className="space-y-4 pt-3 border-t border-rule">
                  <div className="space-y-1.5">
                    <div className="text-xs font-semibold text-ink-strong">
                      Eligible Sub-Populations
                    </div>
                    <div className="space-y-1.5">
                      {SUBPOPS.map((sp) => (
                        <label
                          key={sp.id}
                          className="flex items-start gap-2.5 text-xs cursor-pointer"
                        >
                          <input
                            type="checkbox"
                            checked={enabledSubPops[sp.id]}
                            onChange={() =>
                              setEnabledSubPops((prev) => ({ ...prev, [sp.id]: !prev[sp.id] }))
                            }
                            className="mt-0.5 accent-accent cursor-pointer"
                          />
                          <div>
                            <span className="font-medium text-ink-strong">{sp.label}</span>
                            <span className="block text-[11px] font-mono text-ink-muted">
                              {sp.profile}
                            </span>
                          </div>
                        </label>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor="min-export-slider" className="font-medium text-ink-strong">
                        Min Export Share
                      </label>
                      <span className="font-mono text-ink tabular-nums">{minExportPct}%</span>
                    </div>
                    <input
                      id="min-export-slider"
                      type="range"
                      min={0}
                      max={60}
                      step={5}
                      value={minExportPct}
                      onChange={(e) => setMinExportPct(parseInt(e.target.value, 10))}
                      className="w-full accent-accent cursor-pointer"
                    />
                  </div>

                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <label htmlFor="min-rd-slider" className="font-medium text-ink-strong">
                        Min R&amp;D Intensity
                      </label>
                      <span className="font-mono text-ink tabular-nums">{minRdPct}%</span>
                    </div>
                    <input
                      id="min-rd-slider"
                      type="range"
                      min={0}
                      max={15}
                      step={1}
                      value={minRdPct}
                      onChange={(e) => setMinRdPct(parseInt(e.target.value, 10))}
                      className="w-full accent-accent cursor-pointer"
                    />
                  </div>
                </div>
              )}

              {policyMode === 'universal' && (
                <div className="pt-3 border-t border-rule text-xs text-ink-secondary leading-relaxed">
                  Universal rollout sets <span className="font-mono text-ink">π(X) = 1</span>{' '}
                  for all 2,000 firm-year observations. Raise per-unit cost{' '}
                  <span className="font-mono text-ink">c</span> above the panel ATE (
                  <span className="font-mono text-ink tabular-nums">
                    {evaluation.ate.toFixed(2)} pp
                  </span>
                  ) to see universal subsidies turn net-negative while targeted policies stay positive.
                </div>
              )}
            </div>

            {/* Right KPIs & Qini Frontier (8 cols) */}
            <div className="lg:col-span-8 p-6 space-y-6">
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
                  <div className="text-[11px] text-ink-muted">Net Policy Value V(π)</div>
                  <div
                    className={`text-lg font-bold font-mono tabular-nums mt-1 ${
                      evaluation.netPolicyValue >= 0 ? 'text-ink' : 'text-accent'
                    }`}
                  >
                    {formatSigned(evaluation.netPolicyValue)}
                  </div>
                  <div className="text-[11px] font-mono text-ink-muted tabular-nums mt-0.5">
                    SE {evaluation.netPolicySe.toFixed(3)} (2-way)
                  </div>
                </div>

                <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
                  <div className="text-[11px] text-ink-muted">Gain vs. Random ΔV</div>
                  <div
                    className={`text-lg font-bold font-mono tabular-nums mt-1 ${
                      evaluation.gainVsRand > 0.005 ? 'text-positive' : 'text-ink-strong'
                    }`}
                  >
                    {formatSigned(evaluation.gainVsRand)}
                  </div>
                  <div className="text-[11px] font-mono text-ink-muted tabular-nums mt-0.5">
                    {evaluation.treatedShare === 0 || evaluation.treatedShare === 1
                      ? 'Identical to random'
                      : `p = ${evaluation.gainP < 0.001 ? '<0.001' : evaluation.gainP.toFixed(3)}`}
                  </div>
                </div>

                <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
                  <div className="text-[11px] text-ink-muted">Treated Share / Opt. q*</div>
                  <div className="text-lg font-bold font-mono text-accent tabular-nums mt-1">
                    {(evaluation.treatedShare * 100).toFixed(1)}%
                  </div>
                  <div className="text-[11px] font-mono text-ink-muted tabular-nums mt-0.5">
                    Optimal q* = {(evaluation.optimalShare * 100).toFixed(1)}%
                  </div>
                </div>

                <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
                  <div className="text-[11px] text-ink-muted">Benefit / Cost Ratio</div>
                  <div className="text-lg font-bold font-mono text-ink tabular-nums mt-1">
                    {evaluation.bcr === null ? '—' : `${evaluation.bcr.toFixed(2)}×`}
                  </div>
                  <div className="text-[11px] font-mono text-ink-muted tabular-nums mt-0.5">
                    Treated τ̂ = {evaluation.treatedMeanCate.toFixed(2)} pp
                  </div>
                </div>
              </div>

              <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
                <EditorialSvgFrame
                  svgRef={qiniSvgRef}
                  width={svgW}
                  height={svgH}
                  kicker="PANELDML  ·  COUNTERFACTUAL POLICY EVALUATION"
                  title="Net Policy Welfare Frontier V(π) vs. Treated Share"
                  subtitle={`Unit cost c = ${unitCost.toFixed(2)} pp · Optimal share q* = ${(evaluation.optimalShare * 100).toFixed(0)}% · Two-way CGM 95% confidence band (N = 2,000)`}
                  sourceLeft="Source: Sarkodie (2026), paneldml · Doubly Robust Cross-Fitted PolicyValue"
                  methodRight="Two-Way CGM Inference"
                  ariaLabel="Counterfactual policy net welfare frontier comparing CATE targeting against random allocation"
                  legendItems={[
                    { label: 'CATE-Targeted V(π)', color: EDITORIAL_COLORS.prussianBlue, kind: 'marker' },
                    { label: '95% CGM Band', color: EDITORIAL_COLORS.prussianBand, kind: 'band' },
                    { label: 'Random Allocation', color: EDITORIAL_COLORS.terracotta, kind: 'dashed' },
                    { label: `Optimal Share q* (${(evaluation.optimalShare * 100).toFixed(0)}%)`, color: EDITORIAL_COLORS.emeraldTeal, kind: 'marker' },
                  ]}
                >
                  {/* Subtle Horizontal Gridlines */}
                  {yTicks.map((val, idx) => {
                    const y = yScale(val);
                    return (
                      <g key={idx}>
                        <line x1={padL} y1={y} x2={svgW - padR} y2={y} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.75} />
                        <text x={padL - 8} y={y + 3.2} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                          {val.toFixed(2)}
                        </text>
                      </g>
                    );
                  })}

                  {/* X-Axis Gridlines & Ticks */}
                  {[0, 0.25, 0.5, 0.75, 1].map((q) => {
                    const x = xScale(q);
                    return (
                      <g key={q}>
                        <line x1={x} y1={padT} x2={x} y2={svgH - padB} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.6} strokeOpacity={0.65} />
                        <text x={x} y={svgH - padB + 15} textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                          {Math.round(q * 100)}%
                        </text>
                      </g>
                    );
                  })}

                  {/* Left & Bottom Spines Only (Top & Right Removed) */}
                  <line x1={padL} y1={padT} x2={padL} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
                  <line x1={padL} y1={svgH - padB} x2={svgW - padR} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

                  {/* Zero Reference Line */}
                  {zeroY >= padT && zeroY <= svgH - padB && (
                    <line x1={padL} y1={zeroY} x2={svgW - padR} y2={zeroY} stroke={EDITORIAL_COLORS.obsidian} strokeWidth={0.85} strokeOpacity={0.45} strokeDasharray="3 3" />
                  )}

                  {/* 95% CGM Confidence Band */}
                  <path d={ciBandPath} fill={EDITORIAL_COLORS.prussianBand} fillOpacity={0.42} />

                  {/* Random Allocation Baseline (Warm Terracotta Dashed) */}
                  <path d={randomPath} fill="none" stroke={EDITORIAL_COLORS.terracotta} strokeWidth={1.7} strokeDasharray="5 3" />

                  {/* CATE-Targeted Frontier (Royal Prussian Blue) */}
                  <path d={frontierPath} fill="none" stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth={2.4} />

                  {/* White-Centered Line Markers */}
                  {evaluation.frontierPoints
                    .filter((_, idx) => idx % 4 === 0)
                    .map((pt) => (
                      <circle
                        key={pt.q}
                        cx={xScale(pt.q)}
                        cy={yScale(pt.welfare)}
                        r={2.9}
                        fill="#ffffff"
                        stroke={EDITORIAL_COLORS.prussianBlue}
                        strokeWidth={1.6}
                      />
                    ))}

                  {/* Optimal q* Vertical Marker */}
                  <line x1={optX} y1={padT} x2={optX} y2={svgH - padB} stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth={1.2} strokeDasharray="3 3" />
                  <circle cx={optX} cy={optY} r={4.2} fill="#ffffff" stroke={EDITORIAL_COLORS.emeraldTeal} strokeWidth={2} />
                  <text
                    x={Math.min(svgW - padR - 42, Math.max(padL + 6, optX + 6))}
                    y={padT + 12}
                    fontFamily={EDITORIAL_FONTS.mono}
                    fontSize="9"
                    fontWeight="700"
                    fill={EDITORIAL_COLORS.emeraldTeal}
                    paintOrder="stroke"
                    stroke="#ffffff"
                    strokeWidth="3"
                  >
                    q*={(evaluation.optimalShare * 100).toFixed(0)}%
                  </text>

                  {/* Active Policy Gain Drop & White-Centered Marker */}
                  <line
                    x1={activeDotX}
                    y1={activeDotY}
                    x2={activeDotX}
                    y2={yScale(evaluation.randomWelfare)}
                    stroke={EDITORIAL_COLORS.burnishedGold}
                    strokeWidth={1.4}
                    strokeDasharray="2 2"
                  />
                  <circle cx={activeDotX} cy={activeDotY} r={5.2} fill="#ffffff" stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth={2.3} />

                  {/* White-Bordered Gold Callout Pill in Non-Overlapping Whitespace */}
                  <EditorialCalloutPill
                    boxX={evaluation.treatedShare > 0.55 ? padL + 16 : svgW - padR - 152}
                    boxY={svgH - padB - 48}
                    boxW={142}
                    boxH={32}
                    line1={`Active V(π) = ${formatSigned(evaluation.netPolicyValue, 2)}`}
                    line2={`Gain vs. Rand: ${formatSigned(evaluation.gainVsRand, 2)}`}
                    targetX={activeDotX}
                    targetY={activeDotY}
                    accentColor={EDITORIAL_COLORS.prussianBlue}
                  />

                  {/* Axis Labels */}
                  <text x={padL + plotW / 2} y={svgH - 36} textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                    Population Share Treated (q)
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
                    Net Welfare V(π)
                  </text>
                </EditorialSvgFrame>
              </div>
            </div>
          </div>

          <div className="border-t border-rule overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-surface-subtle border-b border-rule text-ink-secondary font-semibold">
                  <th className="py-3 px-4">Sub-Population Stratum</th>
                  <th className="py-3 px-3 text-right whitespace-nowrap">Sample Share</th>
                  <th className="py-3 px-3 text-right whitespace-nowrap">Mean CATE (SE)</th>
                  <th className="py-3 px-3 text-right whitespace-nowrap">Share Treated</th>
                  <th className="py-3 px-3 text-right whitespace-nowrap">Net Welfare Contrib.</th>
                  <th className="py-3 px-4 text-right whitespace-nowrap">95% 2-Way Cluster CI</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule">
                {evaluation.subPopRows.map((row) => {
                  const lo = row.netContrib - 1.96 * row.netContribSe;
                  const hi = row.netContrib + 1.96 * row.netContribSe;
                  return (
                    <tr key={row.meta.id} className="hover:bg-surface-subtle">
                      <td className="py-3 px-4">
                        <div className="font-semibold text-ink">{row.meta.label}</div>
                        <div className="text-[11px] font-mono text-ink-muted">{row.meta.profile}</div>
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-ink-strong tabular-nums">
                        {(row.sampleShare * 100).toFixed(0)}%
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-ink tabular-nums whitespace-nowrap">
                        {row.meanCate.toFixed(3)}{' '}
                        <span className="text-ink-muted">({row.cateSe.toFixed(3)})</span>
                      </td>
                      <td className="py-3 px-3 text-right font-mono tabular-nums">
                        <span
                          className={
                            row.treatedShareWithin > 0.5 ? 'font-semibold text-accent' : 'text-ink-secondary'
                          }
                        >
                          {(row.treatedShareWithin * 100).toFixed(1)}%
                        </span>
                      </td>
                      <td
                        className={`py-3 px-3 text-right font-mono font-semibold tabular-nums ${
                          row.netContrib > 0.0005
                            ? 'text-positive'
                            : row.netContrib < -0.0005
                            ? 'text-accent'
                            : 'text-ink-muted'
                        }`}
                      >
                        {formatSigned(row.netContrib)}
                      </td>
                      <td className="py-3 px-4 text-right font-mono text-ink-secondary tabular-nums whitespace-nowrap">
                        [{lo.toFixed(3)}, {hi.toFixed(3)}]
                      </td>
                    </tr>
                  );
                })}
              </tbody>
              <tfoot>
                <tr className="bg-surface-subtle border-t border-rule font-semibold text-ink">
                  <td className="py-3 px-4">Total Panel Counterfactual (N = 2,000)</td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums">100%</td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums">ATE {evaluation.ate.toFixed(3)}</td>
                  <td className="py-3 px-3 text-right font-mono text-accent tabular-nums">
                    {(evaluation.treatedShare * 100).toFixed(1)}%
                  </td>
                  <td
                    className={`py-3 px-3 text-right font-mono tabular-nums ${
                      evaluation.netPolicyValue >= 0 ? 'text-positive' : 'text-accent'
                    }`}
                  >
                    {formatSigned(evaluation.netPolicyValue)}
                  </td>
                  <td className="py-3 px-4 text-right font-mono text-ink-strong tabular-nums whitespace-nowrap">
                    [{(evaluation.netPolicyValue - 1.96 * evaluation.netPolicySe).toFixed(3)},{' '}
                    {(evaluation.netPolicyValue + 1.96 * evaluation.netPolicySe).toFixed(3)}]
                  </td>
                </tr>
              </tfoot>
            </table>
          </div>
        </>
      )}

      {/* TAB 2: DEPTH-2 EXACT POLICY TREE SEARCH */}
      {widgetTab === 'policy_tree' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-rule">
          <div className="lg:col-span-4 p-6 space-y-5 bg-surface-subtle">
            <div className="space-y-1">
              <h4 className="text-sm font-bold text-ink">
                Shallow Depth-2 Policy Tree (<MathTex tex="\mathcal{T}_2" />)
              </h4>
              <p className="text-xs text-ink-secondary leading-relaxed">
                Solves <MathTex tex="\max_{\pi \in \mathcal{T}_2} \frac{1}{n}\sum \pi(W_{it})(\Gamma_{it} - c)" />{' '}
                over cross-fitted scores so policymakers receive transparent, auditable eligibility
                rules instead of opaque ML scores.
              </p>
            </div>

            <div className="space-y-2 pt-3 border-t border-rule">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="tree-cost-slider" className="font-semibold text-ink-strong">
                  Per-Unit Policy Cost (c)
                </label>
                <span className="font-mono font-semibold text-accent tabular-nums">
                  {unitCost.toFixed(2)} pp
                </span>
              </div>
              <input
                id="tree-cost-slider"
                type="range"
                min={0}
                max={2.2}
                step={0.05}
                value={unitCost}
                onChange={(e) => setUnitCost(parseFloat(e.target.value))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>

            <div className="space-y-2 pt-3 border-t border-rule">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="tree-leaf-slider" className="font-semibold text-ink-strong">
                  Min Leaf Sample Share
                </label>
                <span className="font-mono font-semibold text-ink tabular-nums">
                  {minLeafPct}%
                </span>
              </div>
              <input
                id="tree-leaf-slider"
                type="range"
                min={5}
                max={20}
                step={1}
                value={minLeafPct}
                onChange={(e) => setMinLeafPct(parseInt(e.target.value, 10))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>

            <div className="pt-3 border-t border-rule space-y-2.5 text-xs">
              <div className="flex justify-between">
                <span className="text-ink-muted">Tree Net Welfare V(T₂)</span>
                <span className="font-mono font-bold text-ink tabular-nums">
                  {formatSigned(evaluation.tree.treeWelfare)} (SE {evaluation.tree.treeSe.toFixed(3)})
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-ink-muted">Unconstrained ML Oracle</span>
                <span className="font-mono text-ink-strong tabular-nums">
                  {formatSigned(evaluation.tree.optimalBlackBoxWelfare)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-ink-muted">Interpretability Efficiency</span>
                <span className="font-mono font-bold text-positive tabular-nums">
                  {evaluation.tree.efficiencyPct.toFixed(1)}% of Oracle
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-ink-muted">Treated Population Share</span>
                <span className="font-mono font-semibold text-accent tabular-nums">
                  {(evaluation.tree.treatedShare * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          </div>

          <div className="lg:col-span-8 p-6 space-y-4">
            <div className="text-xs font-semibold text-ink">
              Exact Optimal Depth-2 Eligibility Tree (Auditable Policy Assignment)
            </div>

            <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
              <EditorialSvgFrame
                svgRef={treeSvgRef}
                width={700}
                height={406}
                kicker="PANELDML  ·  AUDITABLE POLICY TREE (T₂)"
                title="Exact Optimal Depth-2 Eligibility Policy Tree"
                subtitle={`Unit cost c = ${unitCost.toFixed(2)} pp · Captures ${evaluation.tree.efficiencyPct.toFixed(1)}% of unconstrained ML oracle welfare · Min leaf share ${minLeafPct}%`}
                sourceLeft="Source: Sarkodie (2026), paneldml · Exact Depth-2 Doubly Robust PolicyTree"
                methodRight="Auditable Rule Class T₂"
                ariaLabel="Optimal depth-2 decision tree assigning firm strata to treatment or control"
                legendItems={[
                  { label: 'Root Split (Tree Class)', color: EDITORIAL_COLORS.velvetPlum, kind: 'swatch' },
                  { label: 'Assign Treatment (π = 1)', color: EDITORIAL_COLORS.prussianBlue, kind: 'swatch' },
                  { label: 'Control Arm (π = 0)', color: EDITORIAL_COLORS.border, kind: 'swatch' },
                ]}
              >
                <g transform="translate(10, 96)">
                  {/* Connectors: Root -> Depth 1 */}
                  <line x1="340" y1="56" x2="175" y2="108" stroke={EDITORIAL_COLORS.spineSlate} strokeWidth="1.4" />
                  <line x1="340" y1="56" x2="505" y2="108" stroke={EDITORIAL_COLORS.spineSlate} strokeWidth="1.4" />
                  {/* Connectors: Depth 1 -> Leaves */}
                  <line x1="175" y1="154" x2="90" y2="196" stroke={EDITORIAL_COLORS.spineSlate} strokeWidth="1.4" />
                  <line x1="175" y1="154" x2="255" y2="196" stroke={EDITORIAL_COLORS.spineSlate} strokeWidth="1.4" />
                  <line x1="505" y1="154" x2="425" y2="196" stroke={EDITORIAL_COLORS.spineSlate} strokeWidth="1.4" />
                  <line x1="505" y1="154" x2="590" y2="196" stroke={EDITORIAL_COLORS.spineSlate} strokeWidth="1.4" />

                  {/* Root Node (Velvet Plum Accent) */}
                  <rect x="210" y="12" width="260" height="44" rx="5" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.velvetPlum} strokeWidth="1.6" />
                  <text x="340" y="30" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="10.5" fontWeight="700" fill={EDITORIAL_COLORS.obsidian}>
                    Root: {evaluation.tree.rootFeature.label} ≤ {evaluation.tree.rootFeature.fmt(evaluation.tree.rootThreshold)}
                  </text>
                  <text x="340" y="46" textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="9.2" fill={EDITORIAL_COLORS.subtitleSlate}>
                    Left Branch = True · Right Branch = False (N = 2,000)
                  </text>

                  {/* Gold Efficiency Callout Pill in Top-Right Whitespace */}
                  <EditorialCalloutPill
                    boxX={518}
                    boxY={14}
                    boxW={148}
                    boxH={34}
                    line1={`V(T₂) = ${formatSigned(evaluation.tree.treeWelfare, 3)}`}
                    line2={`${evaluation.tree.efficiencyPct.toFixed(1)}% of ML Oracle`}
                    accentColor={EDITORIAL_COLORS.emeraldTeal}
                  />

                  {/* Depth-1 Left */}
                  <rect x="65" y="108" width="220" height="46" rx="5" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.border} strokeWidth="1.3" />
                  <text x="175" y="127" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="10.2" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                    {evaluation.tree.leftFeature.label} ≤ {evaluation.tree.leftFeature.fmt(evaluation.tree.leftThreshold)}
                  </text>
                  <text x="175" y="143" textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="9" fill={EDITORIAL_COLORS.footerSlate}>
                    If {evaluation.tree.rootFeature.label} ≤ {evaluation.tree.rootFeature.fmt(evaluation.tree.rootThreshold)}
                  </text>

                  {/* Depth-1 Right */}
                  <rect x="395" y="108" width="220" height="46" rx="5" fill={EDITORIAL_COLORS.alabaster} stroke={EDITORIAL_COLORS.border} strokeWidth="1.3" />
                  <text x="505" y="127" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="10.2" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                    {evaluation.tree.rightFeature.label} ≤ {evaluation.tree.rightFeature.fmt(evaluation.tree.rightThreshold)}
                  </text>
                  <text x="505" y="143" textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="9" fill={EDITORIAL_COLORS.footerSlate}>
                    If {evaluation.tree.rootFeature.label} &gt; {evaluation.tree.rootFeature.fmt(evaluation.tree.rootThreshold)}
                  </text>

                  {/* 4 Leaf Nodes */}
                  {evaluation.tree.leaves.map((leaf, idx) => {
                    const cx = [90, 255, 425, 590][idx];
                    const fill = leaf.treat ? '#ffffff' : EDITORIAL_COLORS.alabaster;
                    const stroke = leaf.treat ? EDITORIAL_COLORS.prussianBlue : EDITORIAL_COLORS.border;
                    return (
                      <g key={idx}>
                        <rect x={cx - 76} y="196" width="152" height="74" rx="5" fill={fill} stroke={stroke} strokeWidth={leaf.treat ? '1.8' : '1.2'} />
                        <text
                          x={cx}
                          y="214"
                          textAnchor="middle"
                          fontFamily={EDITORIAL_FONTS.mono}
                          fontSize="9.8"
                          fontWeight="700"
                          fill={leaf.treat ? EDITORIAL_COLORS.prussianBlue : EDITORIAL_COLORS.subtitleSlate}
                        >
                          {leaf.treat ? 'ASSIGN TREAT (π=1)' : 'CONTROL (π=0)'}
                        </text>
                        <text x={cx} y="230" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="8.8" fill={EDITORIAL_COLORS.obsidian}>
                          {leaf.ruleLabel}
                        </text>
                        <text x={cx} y="245" textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="8.8" fill={EDITORIAL_COLORS.footerSlate}>
                          Share {(leaf.share * 100).toFixed(0)}% · τ={leaf.meanGamma.toFixed(2)}
                        </text>
                        <text
                          x={cx}
                          y="260"
                          textAnchor="middle"
                          fontFamily={EDITORIAL_FONTS.mono}
                          fontSize="9"
                          fontWeight="700"
                          fill={leaf.treat ? EDITORIAL_COLORS.emeraldTeal : EDITORIAL_COLORS.footerSlate}
                        >
                          Net ΔV = {formatSigned(leaf.netWelfareContrib, 3)}
                        </text>
                      </g>
                    );
                  })}
                </g>
              </EditorialSvgFrame>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: DYNAMIC MULTI-HORIZON LPDML POLICY */}
      {widgetTab === 'dynamic_lpdml' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-rule">
          <div className="lg:col-span-4 p-6 space-y-5 bg-surface-subtle">
            <div className="space-y-1">
              <h4 className="text-sm font-bold text-ink">
                Dynamic Multi-Horizon Policy (<span className="font-mono">LPDML</span>)
              </h4>
              <p className="text-xs text-ink-secondary leading-relaxed">
                Optimizes discounted cumulative welfare{' '}
                <MathTex tex="\sum_{h=0}^{6} \beta^h V_h(\pi)" /> over dynamic impulse responses
                with auto-embargoed cross-fitting (<MathTex tex="e_h = h+1" />) and simultaneous
                wild cluster bands.
              </p>
            </div>

            <div className="space-y-2 pt-3 border-t border-rule">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="dyn-beta" className="font-semibold text-ink-strong">
                  Intertemporal Discount Factor (β)
                </label>
                <span className="font-mono font-semibold text-accent tabular-nums">
                  {discountBeta.toFixed(2)}
                </span>
              </div>
              <input
                id="dyn-beta"
                type="range"
                min={0.8}
                max={1.0}
                step={0.01}
                value={discountBeta}
                onChange={(e) => setDiscountBeta(parseFloat(e.target.value))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>

            <div className="space-y-2 pt-3 border-t border-rule">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="dyn-budget" className="font-semibold text-ink-strong">
                  Intertemporal Budget Cap (B)
                </label>
                <span className="font-mono font-semibold text-ink tabular-nums">
                  {dynamicBudgetPct}%
                </span>
              </div>
              <input
                id="dyn-budget"
                type="range"
                min={15}
                max={100}
                step={5}
                value={dynamicBudgetPct}
                onChange={(e) => setDynamicBudgetPct(parseInt(e.target.value, 10))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>

            <div className="space-y-2 pt-3 border-t border-rule">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="dyn-cost" className="font-semibold text-ink-strong">
                  Unit Program Cost (c)
                </label>
                <span className="font-mono font-semibold text-ink tabular-nums">
                  {unitCost.toFixed(2)}
                </span>
              </div>
              <input
                id="dyn-cost"
                type="range"
                min={0}
                max={2.2}
                step={0.05}
                value={unitCost}
                onChange={(e) => setUnitCost(parseFloat(e.target.value))}
                className="w-full accent-accent cursor-pointer"
              />
            </div>

            <div className="pt-3 border-t border-rule space-y-2 text-xs">
              <div className="font-semibold text-ink-strong">Optimal Stratum Allocation</div>
              {dynamicEval.subScores.map((s) => (
                <div key={s.sp.id} className="flex items-center justify-between font-mono text-[11px]">
                  <span className="text-ink-strong truncate pr-2">{s.sp.label}</span>
                  <span
                    className={
                      dynamicEval.allocMap[s.sp.id] > 0
                        ? 'font-semibold text-accent tabular-nums'
                        : 'text-ink-muted tabular-nums'
                    }
                  >
                    {(dynamicEval.allocMap[s.sp.id] * 100).toFixed(0)}% funded
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="lg:col-span-8 p-6 space-y-5">
            <div className="grid grid-cols-3 gap-3">
              <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
                <div className="text-[11px] text-ink-muted">Cum. Discounted Welfare</div>
                <div className="text-lg font-bold font-mono text-ink tabular-nums mt-1">
                  {formatSigned(dynamicEval.totalDiscountedTargeted, 2)}
                </div>
                <div className="text-[11px] font-mono text-ink-muted">Horizons h = 0…6</div>
              </div>
              <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
                <div className="text-[11px] text-ink-muted">Random Rollout PV</div>
                <div className="text-lg font-bold font-mono text-ink-secondary tabular-nums mt-1">
                  {formatSigned(dynamicEval.totalDiscountedRandom, 2)}
                </div>
                <div className="text-[11px] font-mono text-ink-muted">Equal budget B={dynamicBudgetPct}%</div>
              </div>
              <div className="border border-rule rounded-md p-3.5 bg-surface-subtle">
                <div className="text-[11px] text-ink-muted">Dynamic Targeting Gain</div>
                <div className="text-lg font-bold font-mono text-positive tabular-nums mt-1">
                  {formatSigned(dynamicEval.totalDiscountedGain, 2)}
                </div>
                <div className="text-[11px] font-mono text-ink-muted">Simultaneous sup-t valid</div>
              </div>
            </div>

            <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
              <EditorialSvgFrame
                svgRef={dynamicSvgRef}
                width={svgW}
                height={svgH}
                kicker="PANELDML  ·  DYNAMIC INTERTEMPORAL POLICY (LPDML)"
                title="Cumulative Discounted Policy Welfare Σ βʰ Vₕ(π)"
                subtitle={`Discount factor β = ${discountBeta.toFixed(2)} · Budget cap B = ${dynamicBudgetPct}% · Auto-embargo eₕ = h + 1 · 95% simultaneous wild band`}
                sourceLeft="Source: Sarkodie (2026), paneldml · Multi-Horizon DynamicPolicy Engine"
                methodRight="Simultaneous sup-t Band"
                ariaLabel="Cumulative discounted dynamic policy welfare across horizons 0 to 6"
                legendItems={[
                  { label: 'CATE-Targeted PV', color: EDITORIAL_COLORS.prussianBlue, kind: 'marker' },
                  { label: '95% Simultaneous Wild Band', color: EDITORIAL_COLORS.prussianBand, kind: 'band' },
                  { label: 'Random Rollout PV', color: EDITORIAL_COLORS.terracotta, kind: 'dashed' },
                ]}
              >
                {/* Horizontal Gridlines */}
                {Array.from({ length: 5 }, (_, i) => {
                  const val =
                    dynYBounds.min + ((dynYBounds.max - dynYBounds.min) * i) / 4;
                  const y = dynY(val);
                  return (
                    <g key={i}>
                      <line x1={padL} y1={y} x2={svgW - padR} y2={y} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.75} />
                      <text x={padL - 8} y={y + 3.2} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                        {val.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                {/* Vertical Gridlines & Horizon Ticks */}
                {[0, 1, 2, 3, 4, 5, 6].map((h) => (
                  <g key={h}>
                    <line x1={dynX(h)} y1={padT} x2={dynX(h)} y2={svgH - padB} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.6} strokeOpacity={0.65} />
                    <text x={dynX(h)} y={svgH - padB + 15} textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                      h = {h}
                    </text>
                  </g>
                ))}

                {/* Left & Bottom Spines Only */}
                <line x1={padL} y1={padT} x2={padL} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
                <line x1={padL} y1={svgH - padB} x2={svgW - padR} y2={svgH - padB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

                {dynY(0) >= padT && dynY(0) <= svgH - padB && (
                  <line x1={padL} y1={dynY(0)} x2={svgW - padR} y2={dynY(0)} stroke={EDITORIAL_COLORS.obsidian} strokeWidth={0.85} strokeOpacity={0.45} strokeDasharray="3 3" />
                )}

                {/* Simultaneous Wild Band */}
                <path d={dynBandPath} fill={EDITORIAL_COLORS.prussianBand} fillOpacity={0.42} />

                {/* Random Rollout Baseline (Warm Terracotta Dashed) */}
                <path d={dynRandPath} fill="none" stroke={EDITORIAL_COLORS.terracotta} strokeWidth={1.7} strokeDasharray="5 3" />

                {/* Targeted Dynamic Policy PV Curve (Royal Prussian Blue) */}
                <path d={dynTargetPath} fill="none" stroke={EDITORIAL_COLORS.prussianBlue} strokeWidth={2.4} />

                {/* White-Centered Line Markers */}
                {dynamicEval.cumulative.map((r) => (
                  <circle
                    key={r.h}
                    cx={dynX(r.h)}
                    cy={dynY(r.cumTarget)}
                    r={3.8}
                    fill="#ffffff"
                    stroke={EDITORIAL_COLORS.prussianBlue}
                    strokeWidth={1.8}
                  />
                ))}

                {/* Gold-Bordered Terminal Gain Callout Pill */}
                <EditorialCalloutPill
                  boxX={padL + 16}
                  boxY={padT + 8}
                  boxW={156}
                  boxH={32}
                  line1={`h=6 Cum. PV = ${formatSigned(dynamicEval.totalDiscountedTargeted, 2)}`}
                  line2={`Gain vs. Rand: ${formatSigned(dynamicEval.totalDiscountedGain, 2)}`}
                  targetX={dynX(6)}
                  targetY={dynY(dynamicEval.cumulative[dynamicEval.cumulative.length - 1].cumTarget)}
                  accentColor={EDITORIAL_COLORS.prussianBlue}
                />

                {/* Axis Titles */}
                <text x={padL + plotW / 2} y={svgH - 36} textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                  Local Projection Horizon (Years Post-Intervention h)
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
                  Cum. Discounted PV
                </text>
              </EditorialSvgFrame>
            </div>
          </div>
        </div>
      )}

      {/* Synchronized Python / R / Stata Policy Evaluation Snippet */}
      <div className="border-t border-code-border bg-code-bg text-code-ink">
        <div className="px-5 py-3 border-b border-code-border flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 bg-code-header rounded-md">
            {(
              [
                ['python', 'Python'],
                ['r', 'R'],
                ['stata', 'Stata'],
              ] as [CodeLang, string][]
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setCodeLang(id)}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  codeLang === id
                    ? 'bg-accent text-white'
                    : 'text-code-muted hover:text-code-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={handleCopyCode}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-code-ink bg-code-header border border-code-border hover:bg-code-border rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {copiedCode ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-400" aria-hidden="true" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Copy Policy Code</span>
              </>
            )}
          </button>
        </div>

        <pre className="p-5 text-xs leading-relaxed font-mono overflow-x-auto text-code-ink">
          <code>{codeSnippet}</code>
        </pre>
      </div>
    </div>
  );
}

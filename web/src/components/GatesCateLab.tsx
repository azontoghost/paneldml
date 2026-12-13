import { Download, Image as ImageIcon } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import {
  EDITORIAL_COLORS,
  EDITORIAL_FONTS,
  EditorialSvgFrame,
} from '../utils/editorialFigureTheme';
import { exportPngWithWatermark, exportSvgWithWatermark } from '../utils/figureExport';
import { MathTex } from './MathTex';

type SignalMode = 'DoublyRobust' | 'RobinsonResiduals';
type RegimeMode = 'heterogeneous' | 'null';

const SQRT_5 = Math.sqrt(5);
const MAMMEN_LO = 0.5 * (1 - SQRT_5);
const MAMMEN_HI = 0.5 * (1 + SQRT_5);
const MAMMEN_P_LO = (SQRT_5 + 1) / (2 * SQRT_5);

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randUniform(rng: () => number, lo: number, hi: number) {
  return lo + (hi - lo) * rng();
}

// Gauss-Jordan solver for small d x d SPD linear system + inverse (d <= 6)
function invertSmallMatrix(a: number[][]): number[][] {
  const d = a.length;
  const aug = a.map((row, i) => [
    ...row,
    ...Array.from({ length: d }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let col = 0; col < d; col++) {
    let piv = col;
    for (let r = col + 1; r < d; r++) {
      if (Math.abs(aug[r][col]) > Math.abs(aug[piv][col])) piv = r;
    }
    [aug[col], aug[piv]] = [aug[piv], aug[col]];
    const diag = Math.abs(aug[col][col]) > 1e-12 ? aug[col][col] : 1e-12;
    for (let j = 0; j < 2 * d; j++) aug[col][j] /= diag;
    for (let r = 0; r < d; r++) {
      if (r === col) continue;
      const factor = aug[r][col];
      for (let j = 0; j < 2 * d; j++) aug[r][j] -= factor * aug[col][j];
    }
  }
  return aug.map((row) => row.slice(d));
}

// Unified linear-score projection matching crates/paneldml-core/src/estimators/cate.rs
function fitLinearScoreProjection(
  signalMode: SignalMode,
  gamma: number[],
  yTilde: number[],
  dTilde: number[],
  design: number[][],
  unitIds: number[],
  timeIds: number[]
) {
  const n = design.length;
  const d = design[0].length;
  const gram = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  const rhs = new Array<number>(d).fill(0);

  if (signalMode === 'DoublyRobust') {
    for (let i = 0; i < n; i++) {
      const yi = gamma[i];
      for (let r = 0; r < d; r++) {
        const wir = design[i][r];
        if (wir === 0) continue;
        rhs[r] += wir * yi;
        for (let c = r; c < d; c++) gram[r][c] += wir * design[i][c];
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      const di = dTilde[i];
      const d2 = di * di;
      const dy = di * yTilde[i];
      for (let r = 0; r < d; r++) {
        const wir = design[i][r];
        if (wir === 0) continue;
        rhs[r] += wir * dy;
        for (let c = r; c < d; c++) gram[r][c] += d2 * wir * design[i][c];
      }
    }
  }
  for (let r = 0; r < d; r++) {
    gram[r][r] += 1e-10;
    for (let c = r + 1; c < d; c++) gram[c][r] = gram[r][c];
  }

  const gramInv = invertSmallMatrix(gram);
  const coef = Array.from({ length: d }, (_, r) =>
    rhs.reduce((acc, val, c) => acc + gramInv[r][c] * val, 0)
  );

  // Observation-level influence Z_i = (W_eff^T W_eff)^{-1} psi_i
  const influence: number[][] = Array.from({ length: n }, () => new Array<number>(d).fill(0));
  for (let i = 0; i < n; i++) {
    let pred = 0;
    for (let j = 0; j < d; j++) pred += design[i][j] * coef[j];
    const psi = new Array<number>(d);
    if (signalMode === 'DoublyRobust') {
      const res = gamma[i] - pred;
      for (let j = 0; j < d; j++) psi[j] = design[i][j] * res;
    } else {
      const di = dTilde[i];
      const res = yTilde[i] - pred * di;
      for (let j = 0; j < d; j++) psi[j] = di * design[i][j] * res;
    }
    for (let r = 0; r < d; r++) {
      let acc = 0;
      for (let c = 0; c < d; c++) acc += gramInv[r][c] * psi[c];
      influence[i][r] = acc;
    }
  }

  // 2-way CGM covariance directly on normalized influence Z_i
  const sumCovBy = (ids: number[]) => {
    const sums = new Map<number, number[]>();
    for (let i = 0; i < n; i++) {
      let row = sums.get(ids[i]);
      if (!row) {
        row = new Array<number>(d).fill(0);
        sums.set(ids[i], row);
      }
      for (let j = 0; j < d; j++) row[j] += influence[i][j];
    }
    const g = sums.size;
    const adj = g > 1 ? g / (g - 1) : 1;
    const cov = Array.from({ length: d }, () => new Array<number>(d).fill(0));
    for (const s of sums.values()) {
      for (let r = 0; r < d; r++) {
        for (let c = r; c < d; c++) cov[r][c] += adj * s[r] * s[c];
      }
    }
    for (let r = 0; r < d; r++) for (let c = r + 1; c < d; c++) cov[c][r] = cov[r][c];
    return cov;
  };

  const covU = sumCovBy(unitIds);
  const covT = sumCovBy(timeIds);
  const vcov = Array.from({ length: d }, (_, r) =>
    Array.from({ length: d }, (_, c) => {
      let hc = 0;
      for (let i = 0; i < n; i++) hc += influence[i][r] * influence[i][c];
      const raw = covU[r][c] + covT[r][c] - hc;
      return r === c ? Math.max(1e-14, raw) : raw;
    })
  );
  const se = Array.from({ length: d }, (_, j) => Math.sqrt(vcov[j][j]));

  return { coef, se, vcov, influence };
}

// Additive 2-way Mammen wild cluster bootstrap returning simultaneous crit, pointwise crit, and joint p-val
function runWildBootOnInfluence(
  influence: number[][],
  theta: number[],
  se: number[],
  unitIds: number[],
  timeIds: number[],
  nBoot = 600
) {
  const n = influence.length;
  const d = theta.length;
  const aggAxis = (ids: number[]) => {
    const map = new Map<number, number[]>();
    for (let i = 0; i < n; i++) {
      let row = map.get(ids[i]);
      if (!row) {
        row = new Array<number>(d).fill(0);
        map.set(ids[i], row);
      }
      for (let j = 0; j < d; j++) row[j] += influence[i][j];
    }
    const list = Array.from(map.values());
    const scale = list.length > 1 ? Math.sqrt(list.length / (list.length - 1)) : 1;
    return { list, scale };
  };

  const axes = [aggAxis(unitIds), aggAxis(timeIds)];
  const condVar = new Array<number>(d).fill(0);
  for (const ax of axes) {
    const s2 = ax.scale * ax.scale;
    for (const row of ax.list) {
      for (let j = 0; j < d; j++) condVar[j] += s2 * row[j] * row[j];
    }
  }
  const condSd = condVar.map((v) => Math.sqrt(Math.max(1e-24, v)));

  const supT = new Float64Array(nBoot);
  const perJ = Array.from({ length: d }, () => new Float64Array(nBoot));
  const rng = mulberry32(9911);

  for (let b = 0; b < nBoot; b++) {
    const delta = new Float64Array(d);
    for (const ax of axes) {
      for (const row of ax.list) {
        const w = (rng() < MAMMEN_P_LO ? MAMMEN_LO : MAMMEN_HI) * ax.scale;
        for (let j = 0; j < d; j++) delta[j] += w * row[j];
      }
    }
    let mx = 0;
    for (let j = 0; j < d; j++) {
      const t = Math.abs(delta[j] / condSd[j]);
      perJ[j][b] = t;
      if (t > mx) mx = t;
    }
    supT[b] = mx;
  }

  const q95 = (arr: Float64Array) => {
    const s = Array.from(arr).sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.ceil(0.95 * s.length) - 1)];
  };

  const simCrit = q95(supT);
  const ptCrit = perJ.map((arr) => q95(arr));

  let obsSup = 0;
  for (let j = 0; j < d; j++) obsSup = Math.max(obsSup, Math.abs(theta[j] / Math.max(1e-12, se[j])));
  let exceed = 0;
  for (let b = 0; b < nBoot; b++) if (supT[b] >= obsSup) exceed++;
  const jointP = (exceed + 1) / (nBoot + 1);

  return { simCrit, ptCrit, jointP };
}

function runCateGatesSim(signalMode: SignalMode, regime: RegimeMode, nGroups: number) {
  const nUnits = 90;
  const nTimes = 8;
  const n = nUnits * nTimes;
  const rng = mulberry32(4242);

  const unitIds = new Array<number>(n);
  const timeIds = new Array<number>(n);
  const z0 = new Array<number>(n);
  const z1 = new Array<number>(n);
  const gamma = new Array<number>(n);
  const dTilde = new Array<number>(n);
  const yTilde = new Array<number>(n);

  let idx = 0;
  for (let u = 0; u < nUnits; u++) {
    const uShock = randUniform(rng, -0.35, 0.35);
    for (let t = 0; t < nTimes; t++) {
      unitIds[idx] = u;
      timeIds[idx] = t;
      const v0 = randUniform(rng, -1.4, 1.4);
      const v1 = randUniform(rng, -1.4, 1.4);
      z0[idx] = v0;
      z1[idx] = v1;

      const tau = regime === 'heterogeneous' ? 1.5 + 1.15 * v0 - 0.75 * v1 : 2.0;
      const eps = uShock + randUniform(rng, -0.75, 0.75);
      const dt = randUniform(rng, -1.2, 1.2);
      gamma[idx] = tau + eps;
      dTilde[idx] = dt;
      yTilde[idx] = tau * dt + eps;
      idx++;
    }
  }

  // 1) Moderator BLP: E[tau(Z) | Z] = beta_0 + beta_1 z0 + beta_2 z1
  const m0 = z0.reduce((a, b) => a + b, 0) / n;
  const m1 = z1.reduce((a, b) => a + b, 0) / n;
  const modDesign = Array.from({ length: n }, (_, i) => [1, z0[i] - m0, z1[i] - m1]);
  const modBlp = fitLinearScoreProjection(
    signalMode,
    gamma,
    yTilde,
    dTilde,
    modDesign,
    unitIds,
    timeIds
  );

  // 2) Out-of-fold 5-fold UnitKFold CATE proxy S_{-k}(X)
  const proxy = new Array<number>(n).fill(0);
  const kUnit = 5;
  for (let k = 0; k < kUnit; k++) {
    // Fit Ridge proxy on train units (u % kUnit != k)
    const g = [
      [1e-6, 0, 0],
      [0, 1.0, 0],
      [0, 0, 1.0],
    ];
    const rhs = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      if (unitIds[i] % kUnit === k) continue;
      if (signalMode === 'DoublyRobust') {
        const x = [1, z0[i], z1[i]];
        for (let r = 0; r < 3; r++) {
          rhs[r] += x[r] * gamma[i];
          for (let c = 0; c < 3; c++) g[r][c] += x[r] * x[c];
        }
      } else {
        const dt = dTilde[i];
        const x = [dt, dt * z0[i], dt * z1[i]];
        for (let r = 0; r < 3; r++) {
          rhs[r] += x[r] * yTilde[i];
          for (let c = 0; c < 3; c++) g[r][c] += x[r] * x[c];
        }
      }
    }
    const gInv = invertSmallMatrix(g);
    const b = [0, 1, 2].map((r) => rhs.reduce((acc, v, c) => acc + gInv[r][c] * v, 0));
    for (let i = 0; i < n; i++) {
      if (unitIds[i] % kUnit === k) {
        // Under null regime, ensure non-degenerate exogenous proxy for sorting test
        proxy[i] =
          regime === 'null'
            ? z0[i] - 0.5 * z1[i]
            : b[0] + b[1] * z0[i] + b[2] * z1[i];
      }
    }
  }

  // 3) Chernozhukov et al. (2018) BLP Calibration: [1, S_i - S_bar]
  const sMean = proxy.reduce((a, b) => a + b, 0) / n;
  const calDesign = proxy.map((s) => [1, s - sMean]);
  const calFit = fitLinearScoreProjection(
    signalMode,
    gamma,
    yTilde,
    dTilde,
    calDesign,
    unitIds,
    timeIds
  );
  const calBoot = runWildBootOnInfluence(
    calFit.influence.map((r) => [r[1]]),
    [calFit.coef[1]],
    [calFit.se[1]],
    unitIds,
    timeIds,
    500
  );

  // 4) Sort into G quantile groups with neutral tie-breaking
  const tieRng = mulberry32(8181);
  const ranked = proxy.map((s, i) => ({ s, tie: tieRng(), i }));
  ranked.sort((a, b) => a.s - b.s || a.tie - b.tie);
  const groupAssign = new Array<number>(n);
  for (let rank = 0; rank < n; rank++) {
    groupAssign[ranked[rank].i] = Math.floor((rank * nGroups) / n);
  }

  const gDesign = Array.from({ length: n }, (_, i) => {
    const row = new Array<number>(nGroups).fill(0);
    row[groupAssign[i]] = 1;
    return row;
  });
  const gFit = fitLinearScoreProjection(
    signalMode,
    gamma,
    yTilde,
    dTilde,
    gDesign,
    unitIds,
    timeIds
  );
  const gBoot = runWildBootOnInfluence(
    gFit.influence,
    gFit.coef,
    gFit.se,
    unitIds,
    timeIds,
    600
  );

  const groups = Array.from({ length: nGroups }, (_, g) => ({
    label: g === 0 ? `G1 (Lowest)` : g === nGroups - 1 ? `G${g + 1} (Highest)` : `G${g + 1}`,
    gamma: gFit.coef[g],
    se: gFit.se[g],
    simLo: gFit.coef[g] - gBoot.simCrit * gFit.se[g],
    simHi: gFit.coef[g] + gBoot.simCrit * gFit.se[g],
    ptLo: gFit.coef[g] - gBoot.ptCrit[g] * gFit.se[g],
    ptHi: gFit.coef[g] + gBoot.ptCrit[g] * gFit.se[g],
  }));

  // 5) Top-minus-bottom contrast & Joint heterogeneity test H0: gamma_1-gamma_0 = ... = gamma_{G-1}-gamma_0 = 0
  const top = nGroups - 1;
  const diff = gFit.coef[top] - gFit.coef[0];
  const seDiff = Math.sqrt(
    Math.max(1e-12, gFit.vcov[top][top] + gFit.vcov[0][0] - 2 * gFit.vcov[top][0])
  );
  const diffBoot = runWildBootOnInfluence(
    gFit.influence.map((r) => [r[top] - r[0]]),
    [diff],
    [seDiff],
    unitIds,
    timeIds,
    500
  );

  const contrastTheta: number[] = [];
  const contrastSe: number[] = [];
  for (let g = 1; g < nGroups; g++) {
    contrastTheta.push(gFit.coef[g] - gFit.coef[0]);
    contrastSe.push(
      Math.sqrt(Math.max(1e-12, gFit.vcov[g][g] + gFit.vcov[0][0] - 2 * gFit.vcov[g][0]))
    );
  }
  const contrastInf = gFit.influence.map((r) =>
    Array.from({ length: nGroups - 1 }, (_, k) => r[k + 1] - r[0])
  );
  const jointBoot = runWildBootOnInfluence(
    contrastInf,
    contrastTheta,
    contrastSe,
    unitIds,
    timeIds,
    600
  );

  return {
    groups,
    simCrit: gBoot.simCrit,
    calAte: calFit.coef[0],
    calSeAte: calFit.se[0],
    calHet: calFit.coef[1],
    calSeHet: calFit.se[1],
    calHetP: calBoot.jointP,
    modBlp,
    topBottom: { diff, se: seDiff, pVal: diffBoot.jointP },
    jointHetP: jointBoot.jointP,
  };
}

export function GatesCateLab() {
  const [signalMode, setSignalMode] = useState<SignalMode>('DoublyRobust');
  const [regime, setRegime] = useState<RegimeMode>('heterogeneous');
  const [nGroups, setNGroups] = useState<number>(5);

  const res = useMemo(
    () => runCateGatesSim(signalMode, regime, nGroups),
    [signalMode, regime, nGroups]
  );

  const gatesSvgRef = useRef<SVGSVGElement | null>(null);

  // Publication Forest Plot SVG geometry
  const fW = 700;
  const fH = 382;
  const fPadL = 132;
  const fPadR = 112;
  const fPadT = 116;
  const fPadB = 62;
  const fPlotW = fW - fPadL - fPadR;
  const fPlotH = fH - fPadT - fPadB;
  const minX = Math.min(-0.6, ...res.groups.map((g) => g.simLo - 0.15));
  const maxX = Math.max(3.6, ...res.groups.map((g) => g.simHi + 0.15));
  const mapX = (v: number) => fPadL + ((v - minX) / Math.max(1e-6, maxX - minX)) * fPlotW;
  const xTicks = Array.from({ length: 5 }, (_, i) => minX + ((maxX - minX) * i) / 4);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start border border-rule rounded-lg p-6 md:p-8 bg-surface">
      <div className="lg:col-span-8 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h3 className="text-base font-bold text-ink">
              CATE_Panel: Sorted GATES &amp; BLP Calibration (
              <span className="font-mono text-sm">estimators/cate.rs</span>)
            </h3>
            <div className="text-xs text-ink-muted mt-0.5">
              Out-of-Fold UnitKFold Proxy · Simultaneous Mammen Wild Bootstrap Bands (c ={' '}
              <span className="font-mono">{res.simCrit.toFixed(2)}</span>)
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              aria-label="CATE Signal Type"
              value={signalMode}
              onChange={(e) => setSignalMode(e.target.value as SignalMode)}
              className="px-2.5 py-1.5 font-mono text-xs bg-surface-subtle border border-rule-strong rounded text-ink"
            >
              <option value="DoublyRobust">CateSignal::DoublyRobust (IRM)</option>
              <option value="RobinsonResiduals">CateSignal::RobinsonResiduals (PLPR)</option>
            </select>
            <select
              aria-label="Effect Heterogeneity Regime"
              value={regime}
              onChange={(e) => setRegime(e.target.value as RegimeMode)}
              className="px-2.5 py-1.5 font-mono text-xs bg-surface-subtle border border-rule-strong rounded text-ink"
            >
              <option value="heterogeneous">Heterogeneous τ(Z) = 1.5 + 1.15z₀ − 0.75z₁</option>
              <option value="null">Homogeneous Null τ = 2.00</option>
            </select>
            <select
              aria-label="Number of quantile groups"
              value={nGroups}
              onChange={(e) => setNGroups(Number(e.target.value))}
              className="px-2.5 py-1.5 font-mono text-xs bg-surface-subtle border border-rule-strong rounded text-ink"
            >
              <option value={4}>4 Quartiles</option>
              <option value={5}>5 Quintiles</option>
            </select>
            <button
              type="button"
              onClick={() => exportSvgWithWatermark(gatesSvgRef.current, 'paneldml-cate-gates-forest')}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3 h-3" aria-hidden="true" />
              <span>SVG</span>
            </button>
            <button
              type="button"
              onClick={() => exportPngWithWatermark(gatesSvgRef.current, 'paneldml-cate-gates-forest')}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-subtle rounded whitespace-nowrap shrink-0 cursor-pointer"
            >
              <ImageIcon className="w-3 h-3" aria-hidden="true" />
              <span>PNG</span>
            </button>
          </div>
        </div>

        {/* Publication GATES Forest Plot SVG */}
        <div className="border border-[#d6d3cb] rounded-md bg-white overflow-hidden">
          <EditorialSvgFrame
            svgRef={gatesSvgRef}
            width={fW}
            height={fH}
            kicker="PANELDML  ·  HETEROGENEOUS EFFECTS (CATE_PANEL)"
            title="Sorted Group Average Treatment Effects (GATES)"
            subtitle={`Signal: ${signalMode} · ${nGroups} sorted quantile groups · Simultaneous Mammen wild critical value c = ${res.simCrit.toFixed(2)}`}
            sourceLeft="Source: Sarkodie (2026), paneldml · crates/paneldml-core/src/estimators/cate.rs"
            methodRight={`Joint Heterogeneity p = ${res.jointHetP < 0.005 ? '< 0.005' : res.jointHetP.toFixed(3)}`}
            ariaLabel="Sorted GATES forest plot with pointwise and simultaneous wild cluster confidence intervals"
            legendItems={[
              { label: 'Group Est. γ(k)', color: EDITORIAL_COLORS.prussianBlue, kind: 'marker' },
              { label: '95% Pointwise CI', color: EDITORIAL_COLORS.prussianBlue, kind: 'band' },
              { label: '95% Simultaneous Band', color: EDITORIAL_COLORS.prussianBand, kind: 'band' },
              { label: `BLP ATE (${res.calAte.toFixed(2)})`, color: EDITORIAL_COLORS.burnishedGold, kind: 'dashed' },
            ]}
          >
            {/* Vertical Gridlines & X-Axis Ticks */}
            {xTicks.map((v, idx) => {
              const x = mapX(v);
              return (
                <g key={idx}>
                  <line x1={x} y1={fPadT} x2={x} y2={fH - fPadB} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.75} />
                  <text x={x} y={fH - fPadB + 15} textAnchor="middle" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.5" fill={EDITORIAL_COLORS.footerSlate}>
                    {v.toFixed(1)}
                  </text>
                </g>
              );
            })}

            {/* Left & Bottom Spines Only */}
            <line x1={fPadL} y1={fPadT} x2={fPadL} y2={fH - fPadB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />
            <line x1={fPadL} y1={fH - fPadB} x2={fW - fPadR} y2={fH - fPadB} stroke={EDITORIAL_COLORS.spineSlate} strokeWidth={0.9} />

            {/* Overall ATE Vertical Reference Line (Burnished Gold Dashed) */}
            <line
              x1={mapX(res.calAte)}
              y1={fPadT}
              x2={mapX(res.calAte)}
              y2={fH - fPadB}
              stroke={EDITORIAL_COLORS.burnishedGold}
              strokeWidth={1.35}
              strokeDasharray="4 3"
            />
            <text
              x={mapX(res.calAte)}
              y={fPadT - 5}
              textAnchor="middle"
              fontFamily={EDITORIAL_FONTS.mono}
              fontSize="8.8"
              fontWeight="700"
              fill={EDITORIAL_COLORS.burnishedGold}
              paintOrder="stroke"
              stroke="#ffffff"
              strokeWidth="3"
            >
              ATE = {res.calAte.toFixed(2)}
            </text>

            {/* Right Column Header */}
            <text x={fW - 28} y={fPadT - 5} textAnchor="end" fontFamily={EDITORIAL_FONTS.sans} fontSize="8.8" fontWeight="600" fill={EDITORIAL_COLORS.footerSlate}>
              Estimate (SE)
            </text>

            {/* Forest Plot Rows */}
            {res.groups.map((row, idx) => {
              const rowStep = fPlotH / res.groups.length;
              const cy = fPadT + rowStep * (idx + 0.5);
              const xSimLo = mapX(row.simLo);
              const xSimHi = mapX(row.simHi);
              const xPtLo = mapX(row.ptLo);
              const xPtHi = mapX(row.ptHi);
              const xEst = mapX(row.gamma);
              return (
                <g key={row.label}>
                  {/* Subtle Row Guide */}
                  <line x1={fPadL} y1={cy} x2={fW - fPadR} y2={cy} stroke={EDITORIAL_COLORS.gridline} strokeWidth={0.6} strokeDasharray="2 2" />
                  {/* Human-Readable Row Label */}
                  <text x={fPadL - 10} y={cy + 3.5} textAnchor="end" fontFamily={EDITORIAL_FONTS.sans} fontSize="9.8" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                    {row.label}
                  </text>
                  {/* Simultaneous Band */}
                  <rect
                    x={xSimLo}
                    y={cy - 6}
                    width={Math.max(2, xSimHi - xSimLo)}
                    height={12}
                    rx={2}
                    fill={EDITORIAL_COLORS.prussianBand}
                    fillOpacity={0.55}
                    stroke={EDITORIAL_COLORS.prussianBlue}
                    strokeOpacity={0.45}
                    strokeWidth={0.8}
                  />
                  {/* Pointwise CI Bar */}
                  <rect
                    x={xPtLo}
                    y={cy - 3}
                    width={Math.max(2, xPtHi - xPtLo)}
                    height={6}
                    rx={1.5}
                    fill={EDITORIAL_COLORS.prussianBlue}
                    fillOpacity={0.72}
                  />
                  {/* White-Centered Point Estimate Marker */}
                  <circle
                    cx={xEst}
                    cy={cy}
                    r={4.4}
                    fill="#ffffff"
                    stroke={EDITORIAL_COLORS.prussianBlue}
                    strokeWidth={2.2}
                  />
                  {/* Right Tabular Value */}
                  <text x={fW - 28} y={cy + 3.2} textAnchor="end" fontFamily={EDITORIAL_FONTS.mono} fontSize="9.2" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
                    {row.gamma.toFixed(2)}{' '}
                    <tspan fill={EDITORIAL_COLORS.footerSlate} fontWeight="400">
                      ({row.se.toFixed(2)})
                    </tspan>
                  </text>
                </g>
              );
            })}

            {/* X-Axis Title */}
            <text x={fPadL + fPlotW / 2} y={fH - 36} textAnchor="middle" fontFamily={EDITORIAL_FONTS.sans} fontSize="10" fontWeight="600" fill={EDITORIAL_COLORS.obsidian}>
              Conditional Group Average Treatment Effect γ_k
            </text>
          </EditorialSvgFrame>
        </div>

        <div className="text-xs text-ink-secondary pt-1 flex flex-wrap items-center justify-between gap-2">
          <span>
            {signalMode === 'RobinsonResiduals' ? (
              <>
                Exact <MathTex tex="\tilde{D}_i^2" />-weighted R-learner score avoids dividing by
                small <MathTex tex="\tilde{D}_i" />.
              </>
            ) : (
              <>
                Direct linear projection onto <span className="font-mono">IRM_Panel</span> AIPW
                pseudo-outcomes <MathTex tex="\Gamma_i" />.
              </>
            )}
          </span>
          <span className="font-mono text-ink-muted">
            Gold Dashed Line = Overall BLP ATE ({res.calAte.toFixed(2)})
          </span>
        </div>
      </div>

      {/* Right HUD: BLP Calibration, Moderator BLP & Joint Heterogeneity Test */}
      <div className="lg:col-span-4 border border-rule rounded-md p-5 bg-surface-subtle space-y-4 text-xs">
        <div className="flex items-center justify-between border-b border-rule pb-2.5">
          <span className="font-semibold text-ink">BLP Calibration &amp; Joint Tests</span>
          <span
            className={`font-mono font-semibold ${
              res.jointHetP < 0.05 ? 'text-accent' : 'text-positive'
            }`}
          >
            {res.jointHetP < 0.05 ? 'HET. DETECTED' : 'NULL SUPPORTED'}
          </span>
        </div>

        <div className="space-y-2 font-mono tabular-nums">
          <div className="flex justify-between">
            <span className="font-sans text-ink-secondary">BLP ATE (β_ate)</span>
            <span className="text-ink font-semibold">
              {res.calAte.toFixed(3)} ({res.calSeAte.toFixed(3)})
            </span>
          </div>
          <div className="flex justify-between">
            <span className="font-sans text-ink-secondary">BLP Loading (β_het)</span>
            <span className="text-ink font-semibold">
              {res.calHet.toFixed(3)} (p = {res.calHetP < 0.005 ? '< 0.005' : res.calHetP.toFixed(3)})
            </span>
          </div>
          <div className="flex justify-between">
            <span className="font-sans text-ink-secondary">Top − Bottom (G{nGroups}−G1)</span>
            <span className="text-accent font-semibold">
              {res.topBottom.diff >= 0 ? '+' : ''}
              {res.topBottom.diff.toFixed(3)} ({res.topBottom.se.toFixed(3)})
            </span>
          </div>
          <div className="flex justify-between">
            <span className="font-sans text-ink-secondary">Joint sup-t H₀: γ₁=…=γ_G</span>
            <span className="text-ink font-semibold">
              p = {res.jointHetP < 0.005 ? '< 0.005' : res.jointHetP.toFixed(3)}
            </span>
          </div>
        </div>

        <div className="pt-3 border-t border-rule space-y-1.5 font-mono tabular-nums">
          <div className="font-sans font-semibold text-ink mb-1">
            Moderator BLP Slopes [β₀, β₁, β₂]
          </div>
          <div className="flex justify-between text-ink-strong">
            <span>β₀ (ATE): {res.modBlp.coef[0].toFixed(3)}</span>
            <span className="text-ink-muted">
              true {regime === 'heterogeneous' ? '1.50' : '2.00'}
            </span>
          </div>
          <div className="flex justify-between text-ink-strong">
            <span>β₁ (z₀): {res.modBlp.coef[1].toFixed(3)}</span>
            <span className="text-ink-muted">
              true {regime === 'heterogeneous' ? '1.15' : '0.00'}
            </span>
          </div>
          <div className="flex justify-between text-ink-strong">
            <span>β₂ (z₁): {res.modBlp.coef[2].toFixed(3)}</span>
            <span className="text-ink-muted">
              true {regime === 'heterogeneous' ? '-0.75' : '0.00'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

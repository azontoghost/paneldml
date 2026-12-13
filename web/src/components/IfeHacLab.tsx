import { useEffect, useMemo, useState } from 'react';
import { FeStrategyId, VceId } from '../data/specData';
import { MathTex } from './MathTex';

interface IfeHacLabProps {
  activeFe: FeStrategyId;
  activeVce: VceId;
}

type LabTab = 'ife' | 'hac';
type RankRule = 'BaiNgIcp2' | 'BaiNgIcp1' | 'EigenvalueRatio' | 'Fixed2';
type KernelChoice = 'Bartlett' | 'Parzen';
type BandwidthChoice = 'NeweyWest94' | 'AndrewsAr1' | 'RuleOfThumb' | 'Fixed3';

const C_GAMMA_BARTLETT = 1.1447142425533318;
const C_GAMMA_PARZEN = 2.661356749452117;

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

// Cyclic Jacobi symmetric eigendecomposition for small m x m symmetric Gram matrix (m <= 20)
function symmetricEigen(gram: number[][]): { eigvals: number[]; eigvecs: number[][] } {
  const m = gram.length;
  const a = gram.map((row) => [...row]);
  const v: number[][] = Array.from({ length: m }, (_, i) =>
    Array.from({ length: m }, (_, j) => (i === j ? 1 : 0))
  );

  for (let sweep = 0; sweep < 28; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < m; p++) {
      for (let q = p + 1; q < m; q++) {
        const apq = a[p][q];
        if (Math.abs(apq) > maxOff) maxOff = Math.abs(apq);
        if (Math.abs(apq) < 1e-13) continue;
        const tau = (a[q][q] - a[p][p]) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        const app = a[p][p];
        const aqq = a[q][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0;
        a[q][p] = 0;

        for (let r = 0; r < m; r++) {
          if (r === p || r === q) continue;
          const arp = a[r][p];
          const arq = a[r][q];
          a[r][p] = c * arp - s * arq;
          a[p][r] = a[r][p];
          a[r][q] = s * arp + c * arq;
          a[q][r] = a[r][q];
        }
        for (let r = 0; r < m; r++) {
          const vrp = v[r][p];
          const vrq = v[r][q];
          v[r][p] = c * vrp - s * vrq;
          v[r][q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOff < 1e-12) break;
  }

  const order = Array.from({ length: m }, (_, i) => i).sort((i, j) => a[j][j] - a[i][i]);
  const eigvals = order.map((idx) => Math.max(0, a[idx][idx]));
  // eigvecs[row][col] -> col k is k-th eigenvector
  const eigvecs = Array.from({ length: m }, (_, r) => order.map((idx) => v[r][idx]));
  return { eigvals, eigvecs };
}

// Dual-aspect Gram SVD for N >= T: diagonalizes T x T matrix W^T W
function truncatedGramSvd(w: number[][], rank: number) {
  const n = w.length;
  const t = w[0].length;
  const gram = Array.from({ length: t }, () => new Array<number>(t).fill(0));
  for (let c1 = 0; c1 < t; c1++) {
    for (let c2 = c1; c2 < t; c2++) {
      let acc = 0;
      for (let i = 0; i < n; i++) acc += w[i][c1] * w[i][c2];
      gram[c1][c2] = acc;
      gram[c2][c1] = acc;
    }
  }
  const { eigvals, eigvecs } = symmetricEigen(gram);
  const sv = eigvals.map((ev) => Math.sqrt(Math.max(0, ev)));
  const k = Math.min(rank, t);
  const sqrtT = Math.sqrt(t);
  const invSqrtT = 1 / sqrtT;

  const factors = Array.from({ length: t }, (_, ti) =>
    Array.from({ length: k }, (_, r) => sqrtT * eigvecs[ti][r])
  );
  const loadings = Array.from({ length: n }, (_, u) =>
    Array.from({ length: k }, (_, r) => {
      let acc = 0;
      for (let ti = 0; ti < t; ti++) acc += w[u][ti] * eigvecs[ti][r];
      return invSqrtT * acc;
    })
  );
  return { loadings, factors, sv };
}

// Demean observed cells of an N x T panel for additive two-way FE
function demeanTwfePanel(mat: number[][], mask: boolean[][]) {
  const n = mat.length;
  const t = mat[0].length;
  const out = mat.map((row) => [...row]);
  for (let sweep = 0; sweep < 6; sweep++) {
    for (let u = 0; u < n; u++) {
      let sum = 0;
      let cnt = 0;
      for (let ti = 0; ti < t; ti++) {
        if (mask[u][ti]) {
          sum += out[u][ti];
          cnt++;
        }
      }
      if (cnt > 0) {
        const mu = sum / cnt;
        for (let ti = 0; ti < t; ti++) if (mask[u][ti]) out[u][ti] -= mu;
      }
    }
    for (let ti = 0; ti < t; ti++) {
      let sum = 0;
      let cnt = 0;
      for (let u = 0; u < n; u++) {
        if (mask[u][ti]) {
          sum += out[u][ti];
          cnt++;
        }
      }
      if (cnt > 0) {
        const mu = sum / cnt;
        for (let u = 0; u < n; u++) if (mask[u][ti]) out[u][ti] -= mu;
      }
    }
  }
  return out;
}

// Live execution of Bai (2009) IfeAbsorber + EM-SVD + RankSelection + Tangent-Space Bai Slope
function runIfeLabSim(missingRate: number, shockStrength: number, rankRule: RankRule) {
  const nUnits = 32;
  const nTimes = 14;
  const thetaTrue = 1.5;
  const rng = mulberry32(9090);

  const lamTrue = Array.from({ length: nUnits }, () => [
    randUniform(rng, -1.4, 1.4),
    randUniform(rng, -1.4, 1.4),
  ]);
  const facTrue = Array.from({ length: nTimes }, () => [
    randUniform(rng, -1.4, 1.4),
    randUniform(rng, -1.4, 1.4),
  ]);

  const yMat = Array.from({ length: nUnits }, () => new Array<number>(nTimes).fill(0));
  const dMat = Array.from({ length: nUnits }, () => new Array<number>(nTimes).fill(0));
  const mask = Array.from({ length: nUnits }, () => new Array<boolean>(nTimes).fill(true));
  let nObs = 0;

  for (let u = 0; u < nUnits; u++) {
    for (let t = 0; t < nTimes; t++) {
      const keep = missingRate === 0 || rng() >= missingRate;
      mask[u][t] = keep;
      if (keep) {
        nObs++;
        const shock = lamTrue[u][0] * facTrue[t][0] + lamTrue[u][1] * facTrue[t][1];
        const dVal = 0.9 * shockStrength * shock + randUniform(rng, -0.8, 0.8);
        const yVal = thetaTrue * dVal + 1.15 * shockStrength * shock + randUniform(rng, -0.45, 0.45);
        dMat[u][t] = dVal;
        yMat[u][t] = yVal;
      }
    }
  }

  const yTwfe = demeanTwfePanel(yMat, mask);
  const dTwfe = demeanTwfePanel(dMat, mask);

  // 1) Biased additive TWFE slope
  let dySum = 0;
  let d2Sum = 0;
  for (let u = 0; u < nUnits; u++) {
    for (let t = 0; t < nTimes; t++) {
      if (mask[u][t]) {
        dySum += yTwfe[u][t] * dTwfe[u][t];
        d2Sum += dTwfe[u][t] * dTwfe[u][t];
      }
    }
  }
  const thetaTwfe = dySum / Math.max(1e-12, d2Sum);

  // EM-SVD fixed-rank helper
  const decomposeRank = (wObs: number[][], r: number, maxIter = 45) => {
    const work = wObs.map((row, u) => row.map((v, t) => (mask[u][t] ? v : 0)));
    if (r === 0) {
      return { loadings: [] as number[][], factors: [] as number[][], sv: [] as number[], emIters: 0 };
    }
    if (missingRate === 0) {
      const res = truncatedGramSvd(work, r);
      return { ...res, emIters: 0 };
    }
    let last = truncatedGramSvd(work, r);
    let emIters = 0;
    for (let iter = 1; iter <= maxIter; iter++) {
      emIters = iter;
      last = truncatedGramSvd(work, r);
      let diffSq = 0;
      let normSq = 0;
      for (let u = 0; u < nUnits; u++) {
        for (let t = 0; t < nTimes; t++) {
          if (!mask[u][t]) {
            let pred = 0;
            for (let k = 0; k < r; k++) pred += last.loadings[u][k] * last.factors[t][k];
            const d = pred - work[u][t];
            diffSq += d * d;
            normSq += pred * pred;
            work[u][t] = pred;
          }
        }
      }
      if (Math.sqrt(diffSq) / Math.max(1e-12, Math.sqrt(normSq)) < 1e-6) break;
    }
    return { ...last, emIters };
  };

  // Rank selection on initial W = Y - theta_init * D
  const maxRank = 5;
  const wInit = yTwfe.map((row, u) => row.map((v, t) => (mask[u][t] ? v - thetaTwfe * dTwfe[u][t] : 0)));
  const penaltyBase = (nUnits + nTimes) / (nUnits * nTimes);
  const pen1 = penaltyBase * Math.log((nUnits * nTimes) / (nUnits + nTimes));
  const pen2 = penaltyBase * Math.log(Math.min(nUnits, nTimes));

  const criteria: { k: number; val: number }[] = [];
  let selectedRank = 2;
  let diagSv: number[] = [];

  if (rankRule === 'Fixed2') {
    selectedRank = 2;
    diagSv = decomposeRank(wInit, maxRank, 25).sv;
  } else if (rankRule === 'EigenvalueRatio') {
    const res = decomposeRank(wInit, maxRank + 1, 25);
    diagSv = res.sv;
    let bestEr = -Infinity;
    for (let k = 1; k <= maxRank; k++) {
      const er = (res.sv[k - 1] ** 2) / Math.max(1e-12, res.sv[k] ** 2);
      criteria.push({ k, val: er });
      if (er > bestEr) {
        bestEr = er;
        selectedRank = k;
      }
    }
  } else {
    const pen = rankRule === 'BaiNgIcp1' ? pen1 : pen2;
    let bestIc = Infinity;
    for (let k = 0; k <= maxRank; k++) {
      const dec = decomposeRank(wInit, k, 20);
      if (k === maxRank) diagSv = dec.sv;
      let sse = 0;
      for (let u = 0; u < nUnits; u++) {
        for (let t = 0; t < nTimes; t++) {
          if (!mask[u][t]) continue;
          let fit = 0;
          for (let c = 0; c < k; c++) fit += dec.loadings[u][c] * dec.factors[t][c];
          const e = wInit[u][t] - fit;
          sse += e * e;
        }
      }
      const ic = Math.log(Math.max(1e-15, sse / nObs)) + k * pen;
      criteria.push({ k, val: ic });
      if (ic < bestIc) {
        bestIc = ic;
        selectedRank = k;
      }
    }
  }

  // Bai alternating IFE loop with locked selectedRank
  let theta = thetaTwfe;
  let baiIters = 0;
  let emItersLast = 0;
  let finalLoadings: number[][] = [];
  let finalFactors: number[][] = [];

  for (let iter = 1; iter <= 40; iter++) {
    baiIters = iter;
    const wCur = yTwfe.map((row, u) => row.map((v, t) => (mask[u][t] ? v - theta * dTwfe[u][t] : 0)));
    const dec = decomposeRank(wCur, selectedRank, 25);
    emItersLast = dec.emIters;
    finalLoadings = dec.loadings;
    finalFactors = dec.factors;

    let num = 0;
    for (let u = 0; u < nUnits; u++) {
      for (let t = 0; t < nTimes; t++) {
        if (!mask[u][t]) continue;
        let lf = 0;
        for (let c = 0; c < selectedRank; c++) lf += dec.loadings[u][c] * dec.factors[t][c];
        num += dTwfe[u][t] * (yTwfe[u][t] - lf);
      }
    }
    const thetaNext = num / Math.max(1e-12, d2Sum);
    const delta = Math.abs(thetaNext - theta);
    theta = thetaNext;
    if (delta < 1e-6) break;
  }

  // Tangent-space orthogonalized D_perp (2-pass alternating projection on observed cells)
  const dPerp = dTwfe.map((row) => [...row]);
  if (selectedRank > 0) {
    for (let sw = 0; sw < 4; sw++) {
      // Project each unit onto factors
      for (let u = 0; u < nUnits; u++) {
        for (let c = 0; c < selectedRank; c++) {
          let num = 0;
          let den = 1e-6;
          for (let t = 0; t < nTimes; t++) {
            if (!mask[u][t]) continue;
            num += finalFactors[t][c] * dPerp[u][t];
            den += finalFactors[t][c] * finalFactors[t][c];
          }
          const b = num / den;
          for (let t = 0; t < nTimes; t++) if (mask[u][t]) dPerp[u][t] -= b * finalFactors[t][c];
        }
      }
      // Project each time onto loadings
      for (let t = 0; t < nTimes; t++) {
        for (let c = 0; c < selectedRank; c++) {
          let num = 0;
          let den = 1e-6;
          for (let u = 0; u < nUnits; u++) {
            if (!mask[u][t]) continue;
            num += finalLoadings[u][c] * dPerp[u][t];
            den += finalLoadings[u][c] * finalLoadings[u][c];
          }
          const b = num / den;
          for (let u = 0; u < nUnits; u++) if (mask[u][t]) dPerp[u][t] -= b * finalLoadings[u][c];
        }
      }
    }
  }

  // Tangent-space clustered SE
  let dp2 = 0;
  const uSums = new Array<number>(nUnits).fill(0);
  const tSums = new Array<number>(nTimes).fill(0);
  let hc0 = 0;
  for (let u = 0; u < nUnits; u++) {
    for (let t = 0; t < nTimes; t++) {
      if (!mask[u][t]) continue;
      let lf = 0;
      for (let c = 0; c < selectedRank; c++) lf += finalLoadings[u][c] * finalFactors[t][c];
      const eps = yTwfe[u][t] - theta * dTwfe[u][t] - lf;
      const psi = dPerp[u][t] * eps;
      dp2 += dPerp[u][t] * dPerp[u][t];
      uSums[u] += psi;
      tSums[t] += psi;
      hc0 += psi * psi;
    }
  }
  const vU = (nUnits / (nUnits - 1)) * uSums.reduce((a, s) => a + s * s, 0);
  const vT = (nTimes / (nTimes - 1)) * tSums.reduce((a, s) => a + s * s, 0);
  const meat = Math.max(1e-12, vU + vT - hc0);
  const seIfe = Math.sqrt(meat) / Math.max(1e-12, dp2);

  return {
    thetaTrue,
    thetaTwfe,
    thetaIfe: theta,
    seIfe,
    selectedRank,
    baiIters,
    emItersLast,
    nObs,
    totalCells: nUnits * nTimes,
    criteria,
    topSv: diagSv.slice(0, 5),
  };
}

// Kernel weight k(lag / b)
function kernelWeight(kernel: KernelChoice, lag: number, bandwidth: number): number {
  if (lag === 0) return 1.0;
  if (bandwidth <= 0) return 0;
  const x = lag / bandwidth;
  if (x >= 1) return 0;
  if (kernel === 'Bartlett') return 1 - x;
  return x <= 0.5 ? 1 - 6 * x * x + 6 * x * x * x : 2 * (1 - x) ** 3;
}

// Live execution of crates/paneldml-core/src/vce/hac.rs (Driscoll-Kraay SCC & Panel NW HAC)
function runHacLabSim(
  rhoAr1: number,
  macroShock: number,
  kernel: KernelChoice,
  bwRule: BandwidthChoice,
  injectCalendarGap: boolean
) {
  const nUnits = 40;
  const nTimesRaw = 32;
  const rng = mulberry32(2026);

  // Common AR(1) macro shock
  const fMacro = new Array<number>(nTimesRaw).fill(0);
  for (let t = 1; t < nTimesRaw; t++) {
    fMacro[t] = rhoAr1 * fMacro[t - 1] + randUniform(rng, -1, 1);
  }

  // Calendar timestamps: optionally inject a 2-year gap at t >= 15 to verify calendar lag safety
  const calendarTimes = Array.from({ length: nTimesRaw }, (_, t) =>
    injectCalendarGap && t >= 15 ? t + 3 : t
  );

  // Observation scores s[u][t]
  const scores: number[][] = [];
  for (let u = 0; u < nUnits; u++) {
    let s = 0;
    const row = new Array<number>(nTimesRaw);
    for (let t = 0; t < nTimesRaw; t++) {
      s = rhoAr1 * s + randUniform(rng, -1, 1);
      row[t] = s + macroShock * fMacro[t];
    }
    scores.push(row);
  }

  const n = nUnits * nTimesRaw;
  const qOrder = kernel === 'Bartlett' ? 1 : 2;
  const cGamma = kernel === 'Bartlett' ? C_GAMMA_BARTLETT : C_GAMMA_PARZEN;
  const rotLag = (tEff: number) =>
    Math.floor(4 * (tEff / 100) ** (kernel === 'Bartlett' ? 2 / 9 : 4 / 25));

  const chooseBw = (acov: number[], rhoEst: number, sigma2Est: number, tEff: number) => {
    if (bwRule === 'Fixed3') return { bw: 4.0, maxLag: 3 };
    if (bwRule === 'RuleOfThumb') {
      const l = rotLag(tEff);
      return { bw: l + 1, maxLag: l };
    }
    if (bwRule === 'AndrewsAr1') {
      const r = Math.max(-0.97, Math.min(0.97, rhoEst));
      const s4 = sigma2Est * sigma2Est;
      const den = s4 / (1 - r) ** 4;
      const num =
        kernel === 'Bartlett'
          ? (4 * r * r * s4) / ((1 - r) ** 6 * (1 + r) ** 2)
          : (4 * r * r * s4) / (1 - r) ** 8;
      const alphaQ = den > 1e-30 ? num / den : 0;
      const raw = cGamma * (alphaQ * tEff) ** (1 / (2 * qOrder + 1));
      const bw = Math.min(18, Math.max(1, raw));
      return { bw, maxLag: Math.max(0, Math.ceil(bw) - 1) };
    }
    // NeweyWest94
    let s0 = acov[0];
    let sq = 0;
    for (let l = 1; l < acov.length; l++) {
      s0 += 2 * acov[l];
      sq += 2 * l ** qOrder * acov[l];
    }
    const ratioSq = (sq / Math.max(acov[0] * 1e-4, Math.abs(s0))) ** 2;
    const raw = cGamma * (ratioSq * tEff) ** (1 / (2 * qOrder + 1));
    const bw = Math.min(18, Math.max(1, raw));
    return { bw, maxLag: Math.max(0, Math.ceil(bw) - 1) };
  };

  // HC0 baseline (lag 0 only)
  let hc0Meat = 0;
  for (let u = 0; u < nUnits; u++) {
    for (let t = 0; t < nTimesRaw; t++) hc0Meat += scores[u][t] ** 2;
  }
  const seHc0 = Math.sqrt(hc0Meat) / n;

  // 1) Panel Newey-West HAC (exact calendar-time lags per unit)
  const nPre = rotLag(nTimesRaw);
  const nwAcov = new Array<number>(nPre + 1).fill(0);
  let numAr = 0;
  let denAr = 0;
  let pairsAr = 0;
  for (let u = 0; u < nUnits; u++) {
    for (let a = 0; a < nTimesRaw; a++) {
      nwAcov[0] += scores[u][a] ** 2 / n;
      for (let b = a + 1; b < nTimesRaw; b++) {
        const lag = calendarTimes[b] - calendarTimes[a];
        if (lag > nPre) break;
        nwAcov[lag] += (scores[u][a] * scores[u][b]) / n;
      }
      if (a + 1 < nTimesRaw && calendarTimes[a + 1] - calendarTimes[a] === 1) {
        numAr += scores[u][a + 1] * scores[u][a];
        denAr += scores[u][a] ** 2;
        pairsAr++;
      }
    }
  }
  const rhoNw = denAr > 1e-12 ? numAr / denAr : 0;
  let rssNw = 0;
  for (let u = 0; u < nUnits; u++) {
    for (let a = 0; a + 1 < nTimesRaw; a++) {
      if (calendarTimes[a + 1] - calendarTimes[a] === 1) {
        rssNw += (scores[u][a + 1] - rhoNw * scores[u][a]) ** 2;
      }
    }
  }
  const nwBw = chooseBw(nwAcov, rhoNw, rssNw / Math.max(1, pairsAr), nTimesRaw);

  let nwMeat = hc0Meat;
  for (let u = 0; u < nUnits; u++) {
    for (let a = 0; a < nTimesRaw; a++) {
      for (let b = a + 1; b < nTimesRaw; b++) {
        const lag = calendarTimes[b] - calendarTimes[a];
        if (lag > nwBw.maxLag) break;
        const w = kernelWeight(kernel, lag, nwBw.bw);
        nwMeat += 2 * w * scores[u][a] * scores[u][b];
      }
    }
  }
  const seNw = Math.sqrt(Math.max(1e-12, nwMeat)) / n;

  // 2) Driscoll-Kraay SCC (cross-sectional sum h_t = sum_u s_{ut}, exact calendar lags)
  const h = new Array<number>(nTimesRaw).fill(0);
  const timeToIdx = new Map<number, number>();
  for (let t = 0; t < nTimesRaw; t++) {
    timeToIdx.set(calendarTimes[t], t);
    let acc = 0;
    for (let u = 0; u < nUnits; u++) acc += scores[u][t];
    h[t] = acc;
  }

  const dkAcov = new Array<number>(nPre + 1).fill(0);
  for (let t = 0; t < nTimesRaw; t++) dkAcov[0] += (h[t] * h[t]) / nTimesRaw;
  for (let lag = 1; lag <= nPre; lag++) {
    for (let t = 0; t < nTimesRaw; t++) {
      const prevIdx = timeToIdx.get(calendarTimes[t] - lag);
      if (prevIdx !== undefined) dkAcov[lag] += (h[t] * h[prevIdx]) / nTimesRaw;
    }
  }
  let dkNum = 0;
  let dkDen = 0;
  let dkPairs = 0;
  for (let t = 0; t < nTimesRaw; t++) {
    const prevIdx = timeToIdx.get(calendarTimes[t] - 1);
    if (prevIdx !== undefined) {
      dkNum += h[t] * h[prevIdx];
      dkDen += h[prevIdx] ** 2;
      dkPairs++;
    }
  }
  const rhoDk = dkDen > 1e-12 ? dkNum / dkDen : 0;
  let rssDk = 0;
  for (let t = 0; t < nTimesRaw; t++) {
    const prevIdx = timeToIdx.get(calendarTimes[t] - 1);
    if (prevIdx !== undefined) rssDk += (h[t] - rhoDk * h[prevIdx]) ** 2;
  }
  const dkBw = chooseBw(dkAcov, rhoDk, rssDk / Math.max(1, dkPairs), nTimesRaw);

  let dkMeat = h.reduce((acc, v) => acc + v * v, 0);
  for (let lag = 1; lag <= dkBw.maxLag; lag++) {
    const w = kernelWeight(kernel, lag, dkBw.bw);
    if (w <= 0) continue;
    for (let t = 0; t < nTimesRaw; t++) {
      const prevIdx = timeToIdx.get(calendarTimes[t] - lag);
      if (prevIdx !== undefined) dkMeat += 2 * w * h[t] * h[prevIdx];
    }
  }
  const seDk = Math.sqrt(Math.max(1e-12, dkMeat)) / n;

  // Kernel weights curve for visualization (lags 0..10)
  const kernelCurve = Array.from({ length: 11 }, (_, lag) => ({
    lag,
    wDk: kernelWeight(kernel, lag, dkBw.bw),
    wNw: kernelWeight(kernel, lag, nwBw.bw),
  }));

  const theoryAr1Ratio = Math.sqrt((1 + rhoAr1) / Math.max(0.05, 1 - rhoAr1));

  return {
    seHc0,
    seNw,
    seDk,
    nwRatio: seNw / Math.max(1e-12, seHc0),
    dkRatio: seDk / Math.max(1e-12, seHc0),
    dkOverNw: seDk / Math.max(1e-12, seNw),
    theoryAr1Ratio,
    nwBw,
    dkBw,
    kernelCurve,
  };
}

export function IfeHacLab({ activeFe, activeVce }: IfeHacLabProps) {
  const [tab, setTab] = useState<LabTab>('ife');

  useEffect(() => {
    if (activeFe === 'ife') setTab('ife');
  }, [activeFe]);

  useEffect(() => {
    if (activeVce === 'scc' || activeVce === 'hac') setTab('hac');
  }, [activeVce]);

  // IFE Controls
  const [missingRate, setMissingRate] = useState<number>(0.15);
  const [shockStrength, setShockStrength] = useState<number>(1.2);
  const [rankRule, setRankRule] = useState<RankRule>('BaiNgIcp2');

  // HAC Controls
  const [rhoAr1, setRhoAr1] = useState<number>(0.75);
  const [macroShock, setMacroShock] = useState<number>(0.65);
  const [kernel, setKernel] = useState<KernelChoice>('Parzen');
  const [bwRule, setBwRule] = useState<BandwidthChoice>('AndrewsAr1');
  const [calendarGap, setCalendarGap] = useState<boolean>(false);

  const ifeRes = useMemo(
    () => runIfeLabSim(missingRate, shockStrength, rankRule),
    [missingRate, shockStrength, rankRule]
  );

  const hacRes = useMemo(
    () => runHacLabSim(rhoAr1, macroShock, kernel, bwRule, calendarGap),
    [rhoAr1, macroShock, kernel, bwRule, calendarGap]
  );

  return (
    <div className="pt-10 border-t border-rule">
      <div className="border border-rule rounded-lg bg-surface overflow-hidden">
        <div className="p-6 border-b border-rule bg-surface-subtle flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-bold text-ink">
              Live Core Engine Verifier:{' '}
              <span className="font-mono text-accent">fe/ife.rs</span> &amp;{' '}
              <span className="font-mono text-accent">vce/hac.rs</span>
            </h3>
            <p className="text-xs text-ink-secondary mt-1">
              Executes dual-aspect Gram SVD + unbalanced EM-SVD rank selection (Bai 2009) and
              calendar-gap-safe Driscoll–Kraay / Panel Newey–West automatic bandwidths live.
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-surface-muted rounded-lg w-fit shrink-0">
            <button
              type="button"
              onClick={() => setTab('ife')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                tab === 'ife'
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              Bai IFE · Gram SVD &amp; EM
            </button>
            <button
              type="button"
              onClick={() => setTab('hac')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                tab === 'hac'
                  ? 'bg-surface text-ink shadow-xs'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              Driscoll–Kraay &amp; Panel HAC
            </button>
          </div>
        </div>

        {tab === 'ife' ? (
          <div className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            <div className="lg:col-span-5 space-y-5">
              <div>
                <div className="text-xs font-semibold text-ink">
                  Rank-2 Interactive Shock Panel (N = 32, T = 14, θ_true = 1.50)
                </div>
                <p className="text-xs text-ink-secondary mt-1 leading-relaxed">
                  Unobserved <MathTex tex="\lambda_i' f_t" /> enters both <MathTex tex="D_{it}" />{' '}
                  and <MathTex tex="Y_{it}" />. Additive TWFE is severely biased;{' '}
                  <span className="font-mono">IfeAbsorber</span> diagonalizes{' '}
                  <MathTex tex="W^\top W \in \mathbb{R}^{T\times T}" /> and projects{' '}
                  <MathTex tex="D_\perp = M_{\hat{\Lambda}} D M_{\hat{F}}" />.
                </p>
              </div>

              <div className="space-y-4 text-xs">
                <div>
                  <label htmlFor="ife-rule" className="block text-ink-strong mb-1">
                    Rank Selection Rule (<span className="font-mono">RankSelection</span>)
                  </label>
                  <select
                    id="ife-rule"
                    value={rankRule}
                    onChange={(e) => setRankRule(e.target.value as RankRule)}
                    className="w-full px-2.5 py-1.5 font-mono text-xs bg-surface border border-rule-strong rounded text-ink"
                  >
                    <option value="BaiNgIcp2">BaiNgIcp2 (Recommended Default)</option>
                    <option value="BaiNgIcp1">BaiNgIcp1 (Bai &amp; Ng 2002)</option>
                    <option value="EigenvalueRatio">EigenvalueRatio (Ahn &amp; Horenstein 2013)</option>
                    <option value="Fixed2">Fixed(2)</option>
                  </select>
                </div>

                <div>
                  <div className="flex justify-between mb-1">
                    <label htmlFor="ife-miss" className="text-ink-strong">
                      Missing Panel Cells (Unbalanced EM-SVD)
                    </label>
                    <span className="font-mono font-semibold text-ink tabular-nums">
                      {(missingRate * 100).toFixed(0)}%
                    </span>
                  </div>
                  <input
                    id="ife-miss"
                    type="range"
                    min={0}
                    max={0.25}
                    step={0.05}
                    value={missingRate}
                    onChange={(e) => setMissingRate(Number(e.target.value))}
                    className="w-full accent-accent cursor-pointer"
                  />
                </div>

                <div>
                  <div className="flex justify-between mb-1">
                    <label htmlFor="ife-shock" className="text-ink-strong">
                      Heterogeneous Shock Strength (<MathTex tex="\lambda_i' f_t" />)
                    </label>
                    <span className="font-mono font-semibold text-ink tabular-nums">
                      {shockStrength.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="ife-shock"
                    type="range"
                    min={0.4}
                    max={1.8}
                    step={0.1}
                    value={shockStrength}
                    onChange={(e) => setShockStrength(Number(e.target.value))}
                    className="w-full accent-accent cursor-pointer"
                  />
                </div>
              </div>
            </div>

            <div className="lg:col-span-7 lg:pl-6 lg:border-l border-rule space-y-5">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pb-4 border-b border-rule text-xs">
                <div>
                  <div className="text-ink-muted">Biased TWFE θ̂</div>
                  <div className="text-lg font-mono font-bold text-accent tabular-nums mt-0.5">
                    {ifeRes.thetaTwfe.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-ink-muted">Bai IFE θ̂ (true 1.50)</div>
                  <div className="text-lg font-mono font-bold text-accent tabular-nums mt-0.5">
                    {ifeRes.thetaIfe.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-ink-muted">Tangent CGM SE</div>
                  <div className="text-lg font-mono font-bold text-ink tabular-nums mt-0.5">
                    {ifeRes.seIfe.toFixed(3)}
                  </div>
                </div>
                <div>
                  <div className="text-ink-muted">Selected Rank r̂</div>
                  <div
                    className={`text-lg font-mono font-bold tabular-nums mt-0.5 ${
                      ifeRes.selectedRank === 2 ? 'text-positive' : 'text-warn'
                    }`}
                  >
                    r = {ifeRes.selectedRank}{' '}
                    <span className="text-[11px] font-normal">
                      ({ifeRes.selectedRank === 2 ? 'EXACT' : 'TRUE=2'})
                    </span>
                  </div>
                </div>
              </div>

              {/* Leading Singular Values & Convergence Diagnostics */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-2">
                  <div className="font-semibold text-ink">
                    Leading Singular Values (T×T Gram SVD)
                  </div>
                  <div className="space-y-1.5">
                    {ifeRes.topSv.map((sv, idx) => {
                      const maxSv = Math.max(...ifeRes.topSv, 1);
                      const pct = Math.max(4, (sv / maxSv) * 100);
                      const isSignal = idx < ifeRes.selectedRank;
                      return (
                        <div key={idx} className="flex items-center gap-2 font-mono tabular-nums">
                          <span className="w-6 text-ink-muted">σ{idx + 1}</span>
                          <div className="flex-1 h-2 bg-surface-muted rounded-xs overflow-hidden">
                            <div
                              className={`h-full ${isSignal ? 'bg-accent' : 'bg-rule-strong'}`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                          <span className="w-12 text-right text-ink-strong">{sv.toFixed(1)}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-2 font-mono tabular-nums">
                  <div className="font-sans font-semibold text-ink">
                    Solver &amp; EM-SVD Metadata
                  </div>
                  <div className="text-ink-strong">
                    Observed cells: {ifeRes.nObs} / {ifeRes.totalCells} (
                    {missingRate === 0 ? 'Balanced 1-shot' : 'Unbalanced EM'})
                  </div>
                  <div className="text-ink-secondary">
                    EM-SVD iters = {ifeRes.emItersLast} · Bai alternating iters = {ifeRes.baiIters}
                  </div>
                  <div className="text-ink-secondary">
                    |θ̂_IFE − 1.50| = {Math.abs(ifeRes.thetaIfe - 1.5).toFixed(4)} vs TWFE bias{' '}
                    +{Math.abs(ifeRes.thetaTwfe - 1.5).toFixed(3)}
                  </div>
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="p-6 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            <div className="lg:col-span-5 space-y-4 text-xs">
              <div>
                <div className="font-semibold text-ink">
                  Calendar-Time HAC &amp; SCC Panel (N = 40, T = 32)
                </div>
                <p className="text-ink-secondary mt-1 leading-relaxed">
                  Compare <span className="font-mono">compute_driscoll_kraay_vce</span> (cross-sectional
                  + serial) vs. <span className="font-mono">compute_panel_newey_west_vce</span> (serial
                  only) across exact calendar lags <MathTex tex="t_{\text{curr}} - t_{\text{prev}} = \ell" />.
                </p>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label htmlFor="hac-kernel" className="block text-ink-secondary mb-1">
                    Kernel
                  </label>
                  <select
                    id="hac-kernel"
                    value={kernel}
                    onChange={(e) => setKernel(e.target.value as KernelChoice)}
                    className="w-full px-2 py-1.5 font-mono text-xs bg-surface border border-rule-strong rounded text-ink"
                  >
                    <option value="Bartlett">Bartlett (q=1)</option>
                    <option value="Parzen">Parzen (q=2)</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="hac-bw" className="block text-ink-secondary mb-1">
                    Bandwidth Rule
                  </label>
                  <select
                    id="hac-bw"
                    value={bwRule}
                    onChange={(e) => setBwRule(e.target.value as BandwidthChoice)}
                    className="w-full px-2 py-1.5 font-mono text-xs bg-surface border border-rule-strong rounded text-ink"
                  >
                    <option value="AndrewsAr1">AndrewsAr1 (1991)</option>
                    <option value="NeweyWest94">NeweyWest94</option>
                    <option value="RuleOfThumb">RuleOfThumb</option>
                    <option value="Fixed3">Fixed(3)</option>
                  </select>
                </div>
              </div>

              <div>
                <div className="flex justify-between mb-1">
                  <label htmlFor="hac-rho" className="text-ink-strong">
                    AR(1) Serial Persistence (<MathTex tex="\rho" />)
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    {rhoAr1.toFixed(2)}
                  </span>
                </div>
                <input
                  id="hac-rho"
                  type="range"
                  min={0}
                  max={0.85}
                  step={0.05}
                  value={rhoAr1}
                  onChange={(e) => setRhoAr1(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between mb-1">
                  <label htmlFor="hac-macro" className="text-ink-strong">
                    Common Macro Shock Loading
                  </label>
                  <span className="font-mono font-semibold text-ink tabular-nums">
                    {macroShock.toFixed(2)}
                  </span>
                </div>
                <input
                  id="hac-macro"
                  type="range"
                  min={0}
                  max={1.2}
                  step={0.05}
                  value={macroShock}
                  onChange={(e) => setMacroShock(Number(e.target.value))}
                  className="w-full accent-accent cursor-pointer"
                />
              </div>

              <label className="inline-flex items-center gap-2 text-ink-strong cursor-pointer">
                <input
                  type="checkbox"
                  checked={calendarGap}
                  onChange={(e) => setCalendarGap(e.target.checked)}
                  className="accent-accent"
                />
                <span>Inject 3-Year Calendar Gap at t = 15 (Verify Exact Calendar Lag)</span>
              </label>
            </div>

            <div className="lg:col-span-7 lg:pl-6 lg:border-l border-rule space-y-5">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pb-4 border-b border-rule text-xs">
                <div>
                  <div className="text-ink-muted">HC0 SE (Lag 0)</div>
                  <div className="text-lg font-mono font-bold text-ink-muted tabular-nums mt-0.5">
                    {hacRes.seHc0.toFixed(4)}
                  </div>
                </div>
                <div>
                  <div className="text-ink-muted">Panel NW HAC SE</div>
                  <div className="text-lg font-mono font-bold text-ink tabular-nums mt-0.5">
                    {hacRes.seNw.toFixed(4)}
                  </div>
                </div>
                <div>
                  <div className="text-ink-muted">Driscoll–Kraay SE</div>
                  <div className="text-lg font-mono font-bold text-accent tabular-nums mt-0.5">
                    {hacRes.seDk.toFixed(4)}
                  </div>
                </div>
                <div>
                  <div className="text-ink-muted">DK / NW Ratio</div>
                  <div className="text-lg font-mono font-bold text-ink tabular-nums mt-0.5">
                    {hacRes.dkOverNw.toFixed(2)}×
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
                <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-1.5 font-mono tabular-nums">
                  <div className="font-sans font-semibold text-ink">
                    Selected Automatic Bandwidths
                  </div>
                  <div className="text-ink-strong">
                    Panel NW: b = {hacRes.nwBw.bw.toFixed(2)} (max_lag L = {hacRes.nwBw.maxLag})
                  </div>
                  <div className="text-accent font-semibold">
                    Driscoll–Kraay: b = {hacRes.dkBw.bw.toFixed(2)} (max_lag L = {hacRes.dkBw.maxLag})
                  </div>
                  <div className="text-ink-muted">
                    NW/HC0 = {hacRes.nwRatio.toFixed(2)}× (AR(1) theory{' '}
                    {hacRes.theoryAr1Ratio.toFixed(2)}×)
                  </div>
                </div>

                <div className="p-4 rounded-md border border-rule bg-surface-subtle space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-ink">
                      {kernel} Kernel Weights k(ℓ / b)
                    </span>
                    <span className="font-mono text-[11px] text-accent">
                      DK b={hacRes.dkBw.bw.toFixed(1)}
                    </span>
                  </div>
                  <div className="flex items-end gap-1 h-12 pt-1">
                    {hacRes.kernelCurve.map((pt) => (
                      <div key={pt.lag} className="flex-1 flex flex-col items-center gap-0.5">
                        <div className="w-full bg-surface-muted h-9 flex items-end rounded-t-xs overflow-hidden">
                          <div
                            className="w-full bg-accent transition-all duration-150"
                            style={{ height: `${Math.round(pt.wDk * 100)}%` }}
                          />
                        </div>
                        <span className="text-[9px] font-mono text-ink-muted">{pt.lag}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

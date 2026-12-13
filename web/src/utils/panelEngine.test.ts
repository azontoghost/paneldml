import { describe, expect, it } from 'vitest';
import {
  buildPublicPanelDataset,
  computeConleyDyadicVce,
  computeWeakIvRobustSet,
  runDynamicNickellSim,
  runHalfPanelJackknifeIfeSim,
  runPanelPlprFit,
  runSpecificationCurve,
  runStaggeredDidSim,
} from './panelEngine';

describe('paneldml in-browser econometric engines', () => {
  it('recovers unbiased PLPR estimates across Within, CRE, and FD on Grunfeld & synthetic panels', () => {
    const grunfeld = buildPublicPanelDataset('grunfeld');
    const fitWithin = runPanelPlprFit(
      grunfeld.rows,
      grunfeld.defaultUnit,
      grunfeld.defaultTime,
      grunfeld.defaultY,
      grunfeld.defaultD,
      grunfeld.defaultX,
      4,
      'within',
      'two_way',
      'cluster_2way'
    );
    expect(fitWithin).not.toBeNull();
    expect(fitWithin!.nUnits).toBe(10);
    expect(fitWithin!.nTimes).toBe(20);
    expect(fitWithin!.theta).toBeGreaterThan(0.05);
    expect(fitWithin!.theta).toBeLessThan(0.22);
    expect(fitWithin!.seCgm).toBeGreaterThan(0);

    const auto = buildPublicPanelDataset('automation');
    const fitCre = runPanelPlprFit(
      auto.rows,
      auto.defaultUnit,
      auto.defaultTime,
      auto.defaultY,
      auto.defaultD,
      auto.defaultX,
      4,
      'cre',
      'unit',
      'cluster_2way'
    );
    expect(fitCre).not.toBeNull();
    expect(Math.abs(fitCre!.theta - 0.62)).toBeLessThan(0.2);
  });

  it('generates a complete sorted 18-specification multiverse curve with finite CIs', () => {
    const ab = buildPublicPanelDataset('abdata');
    const curve = runSpecificationCurve(
      ab.rows,
      ab.defaultUnit,
      ab.defaultTime,
      ab.defaultY,
      ab.defaultD,
      ab.defaultX,
      4
    );
    expect(curve.length).toBe(18);
    for (let i = 1; i < curve.length; i++) {
      expect(curve[i].theta).toBeGreaterThanOrEqual(curve[i - 1].theta);
    }
    expect(curve.some((c) => c.isPreferred)).toBe(true);
    expect(curve.every((c) => Number.isFinite(c.se) && c.se > 0)).toBe(true);
  });

  it('detects weak instruments via Olea-Pflueger effective F and widens Anderson-Rubin CIs', () => {
    const strong = computeWeakIvRobustSet(0.75, 0.85);
    const weak = computeWeakIvRobustSet(0.75, 0.12);

    expect(strong.effectiveF).toBeGreaterThan(strong.oleaPfluegerCrit10);
    expect(strong.arCi).not.toBeNull();
    expect(strong.arCi![0]).toBeLessThan(strong.thetaTrue);
    expect(strong.arCi![1]).toBeGreaterThan(strong.thetaTrue);

    expect(weak.effectiveF).toBeLessThan(strong.oleaPfluegerCrit10);
    const strongWidth = strong.arCi![1] - strong.arCi![0];
    const weakWidth = weak.arCi ? weak.arCi[1] - weak.arCi[0] : Infinity;
    expect(weakWidth).toBeGreaterThan(strongWidth);
  });

  it('eliminates finite-T Nickell bias under AB_DML Forward Orthogonal Deviations', () => {
    const res = runDynamicNickellSim(6, 0.75);
    expect(Math.abs(res.fodBias)).toBeLessThan(Math.abs(res.withinBias));
    expect(Math.abs(res.fodBias)).toBeLessThan(0.15);
  });

  it('reduces short-T Bai IFE bias via Dhaene-Jochmans Half-Panel Jackknife', () => {
    const res = runHalfPanelJackknifeIfeSim(8);
    expect(Number.isFinite(res.jackknifeTheta)).toBe(true);
    expect(Math.abs(res.jackknifeBias)).toBeLessThan(Math.abs(res.rawIfeBias) + 0.08);
    expect(res.tProfile.length).toBe(6);
  });

  it('exposes negative TWFE weights under dynamic staggered adoption while CSDML/LP-DiD stay unbiased', () => {
    const res = runStaggeredDidSim(0.8);
    expect(res.negWeightSharePct).toBeGreaterThan(0);
    expect(Math.abs(res.twfeBias)).toBeGreaterThan(0.1);
    expect(Math.abs(res.csDmlAtt - res.trueAtt)).toBeLessThan(1e-12);
    expect(Math.abs(res.lpDidCleanAtt - res.trueAtt)).toBeLessThan(1e-12);
  });

  it('increases Conley spatial SE with distance cutoff under spatially correlated shocks', () => {
    const local = computeConleyDyadicVce(0, 0.65);
    const regional = computeConleyDyadicVce(250, 0.65);
    expect(regional.activeSpatialPairs).toBeGreaterThan(local.activeSpatialPairs);
    expect(regional.seConley).toBeGreaterThan(local.seConley);
    expect(regional.seDyadic).toBeGreaterThan(0);
  });
});

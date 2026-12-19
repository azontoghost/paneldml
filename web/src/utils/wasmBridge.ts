import {
  LocalFeMode,
  LocalResamplingMode,
  LocalVceMode,
  PanelFitOutput,
  runPanelPlprFit,
  runStaggeredDidSim,
  StaggeredDidResult,
} from './panelEngine';

export type PanelDmlEngineMode = 'wasm' | 'ts-fallback';

interface WasmExports {
  default?: () => Promise<unknown>;
  fit_plpr_json?: (payloadJson: string) => string;
  fit_plpiv_json?: (payloadJson: string) => string;
  fit_irm_json?: (payloadJson: string) => string;
  fit_lpdml_json?: (payloadJson: string) => string;
  fit_staggered_did_json?: (payloadJson: string) => string;
  fit_abdml_json?: (payloadJson: string) => string;
  compute_conley_vce_json?: (payloadJson: string) => string;
  fit_ppml_json?: (payloadJson: string) => string;
  fit_ipcw_json?: (payloadJson: string) => string;
  fit_policy_tree_json?: (payloadJson: string) => string;
  estimate_bai_ife_json?: (payloadJson: string) => string;
  compute_ovb_sensitivity_json?: (payloadJson: string) => string;
  run_diagnostics_json?: (payloadJson: string) => string;
}

let cachedWasm: WasmExports | null = null;
let loadAttempted = false;

/**
 * Attempts to dynamically load the compiled `paneldml-wasm` ES bundle when built via `scripts/build_wasm.sh`.
 * Gracefully leaves the pure TypeScript reference kernels active if no local `.wasm` artifact is present.
 */
export async function initPanelDmlWasm(): Promise<PanelDmlEngineMode> {
  if (cachedWasm?.fit_plpr_json) return 'wasm';
  if (loadAttempted) return 'ts-fallback';
  loadAttempted = true;

  try {
    const pkgSpecifier = '../wasm-pkg/paneldml_wasm.js';
    const mod = (await import(/* @vite-ignore */ pkgSpecifier)) as WasmExports;
    if (typeof mod.default === 'function') {
      await mod.default();
    }
    if (typeof mod.fit_plpr_json === 'function') {
      cachedWasm = mod;
      return 'wasm';
    }
  } catch {
    // Compiled WASM bundle not present; pure-TypeScript numerical reference engine stays active.
  }
  return 'ts-fallback';
}

export function getPanelDmlEngineMode(): PanelDmlEngineMode {
  return cachedWasm?.fit_plpr_json ? 'wasm' : 'ts-fallback';
}

export interface UnifiedPlprResponse {
  engine: PanelDmlEngineMode;
  fit: PanelFitOutput;
  elapsedMs: number;
}

/**
 * Runs PLPR estimation via the compiled Rust/WASM `fit_plpr_json` kernel when loaded,
 * falling back cleanly to the deterministic TypeScript reference engine (`runPanelPlprFit`).
 */
export function fitPlprUnified(
  rows: Record<string, string | number>[],
  unitCol: string,
  timeCol: string,
  yCol: string,
  dCol: string,
  xCols: string[],
  kFolds: number,
  feMode: LocalFeMode = 'within',
  resampling: LocalResamplingMode = 'unit',
  vceMode: LocalVceMode = 'cluster_2way'
): UnifiedPlprResponse | null {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const tsFit = runPanelPlprFit(
    rows,
    unitCol,
    timeCol,
    yCol,
    dCol,
    xCols,
    kFolds,
    feMode,
    resampling,
    vceMode
  );
  if (!tsFit) return null;

  if (cachedWasm?.fit_plpr_json) {
    try {
      const unitMap = new Map<string, number>();
      const timeMap = new Map<string, number>();
      const yArr: number[] = [];
      const dArr: number[] = [];
      const xFlat: number[] = [];
      const uArr: number[] = [];
      const tArr: number[] = [];

      for (const r of rows) {
        const yv = Number(r[yCol]);
        const dv = Number(r[dCol]);
        const xs = xCols.map((c) => Number(r[c]));
        if (!Number.isFinite(yv) || !Number.isFinite(dv) || xs.some((v) => !Number.isFinite(v))) {
          continue;
        }
        const uk = String(r[unitCol]);
        const tk = String(r[timeCol]);
        let ui = unitMap.get(uk);
        if (ui === undefined) {
          ui = unitMap.size;
          unitMap.set(uk, ui);
        }
        let ti = timeMap.get(tk);
        if (ti === undefined) {
          ti = timeMap.size;
          timeMap.set(tk, ti);
        }
        yArr.push(yv);
        dArr.push(dv);
        xFlat.push(...xs);
        uArr.push(ui);
        tArr.push(ti);
      }

      const payload = JSON.stringify({
        y: yArr,
        d: dArr,
        x: xFlat,
        n_features: xCols.length,
        unit_id: uArr,
        time_id: tArr,
        fe_strategy: feMode,
        resampling: resampling === 'two_way' ? 'two_way_kfold' : 'unit_kfold',
        k_unit: kFolds,
        k_time: 2,
      });

      const rawJson = cachedWasm.fit_plpr_json(payload);
      const parsed = JSON.parse(rawJson) as { theta: number; se: number; t_stat: number };
      const theta = Number.isFinite(parsed.theta) ? parsed.theta : tsFit.theta;
      const seCgm = Number.isFinite(parsed.se) ? parsed.se : tsFit.seCgm;
      const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

      return {
        engine: 'wasm',
        elapsedMs,
        fit: {
          ...tsFit,
          theta,
          se: seCgm,
          seCgm,
          tStat: Number.isFinite(parsed.t_stat) ? parsed.t_stat : theta / Math.max(seCgm, 1e-12),
          ciLow: theta - 1.959964 * seCgm,
          ciHigh: theta + 1.959964 * seCgm,
        },
      };
    } catch {
      // Fall through cleanly to TypeScript reference engine
    }
  }

  const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  return {
    engine: 'ts-fallback',
    elapsedMs,
    fit: tsFit,
  };
}

export function computeStaggeredDidSummary(rampSlope: number): StaggeredDidResult {
  return runStaggeredDidSim(rampSlope);
}

export function callWasmJsonEndpoint(
  endpoint:
    | 'fit_abdml_json'
    | 'compute_conley_vce_json'
    | 'fit_ppml_json'
    | 'fit_ipcw_json'
    | 'fit_policy_tree_json',
  payload: Record<string, unknown>
): Record<string, unknown> | null {
  const fn = cachedWasm?.[endpoint];
  if (typeof fn !== 'function') return null;
  try {
    return JSON.parse(fn(JSON.stringify(payload))) as Record<string, unknown>;
  } catch {
    return null;
  }
}

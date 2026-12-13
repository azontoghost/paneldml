import { ApiConfigState, DeviceId, EstimatorId, FeStrategyId, ResamplingId, VceId } from '../data/specData';

export type RoleTrack = 'all' | 'economist' | 'systems' | 'referee';
export type ChartPalette = 'default' | 'okabe-ito' | 'grayscale';
export type ThemeMode = 'dark' | 'light';

export interface UrlAppState {
  config: ApiConfigState;
  role: RoleTrack;
  palette: ChartPalette;
  theme: ThemeMode;
}

const VALID_EST: EstimatorId[] = ['PLPR', 'PLPIV', 'IRM_Panel', 'LPDML', 'CATE_Panel'];
const VALID_FE: FeStrategyId[] = ['within', 'cre', 'fd', 'ife'];
const VALID_RESAMP: ResamplingId[] = ['two_way_kfold', 'unit_kfold', 'block_time_kfold', 'rolling_origin'];
const VALID_VCE: VceId[] = ['cluster', 'scc', 'hac', 'wild_bootstrap'];
const VALID_DEV: DeviceId[] = ['auto', 'cuda:0', 'mps', 'cpu'];
const VALID_LEARNER: ApiConfigState['learnerMode'][] = ['native', 'hybrid', 'stack'];
const VALID_ROLE: RoleTrack[] = ['all', 'economist', 'systems', 'referee'];
const VALID_PALETTE: ChartPalette[] = ['default', 'okabe-ito', 'grayscale'];
const VALID_THEME: ThemeMode[] = ['dark', 'light'];

export const DEFAULT_API_CONFIG: ApiConfigState = {
  estimator: 'PLPR',
  feStrategy: 'cre',
  resampling: 'two_way_kfold',
  vce: 'cluster',
  device: 'auto',
  learnerMode: 'stack',
  nFolds: 5,
  nReps: 5,
  nBoot: 2000,
  horizon: 8,
};

export function readStateFromUrl(): UrlAppState {
  if (typeof window === 'undefined') {
    return { config: DEFAULT_API_CONFIG, role: 'all', palette: 'default', theme: 'dark' };
  }
  const params = new URLSearchParams(window.location.search);
  const est = params.get('est') as EstimatorId | null;
  const fe = params.get('fe') as FeStrategyId | null;
  const rs = params.get('rs') as ResamplingId | null;
  const vce = params.get('vce') as VceId | null;
  const dev = params.get('dev') as DeviceId | null;
  const ml = params.get('ml') as ApiConfigState['learnerMode'] | null;
  const role = params.get('role') as RoleTrack | null;
  const palette = params.get('palette') as ChartPalette | null;
  const qTheme = params.get('theme') as ThemeMode | null;

  let storedTheme: ThemeMode | null = null;
  try {
    const raw = window.localStorage?.getItem('paneldml_theme');
    if (raw === 'dark' || raw === 'light') storedTheme = raw;
  } catch {
    // Ignore storage restrictions
  }
  const theme: ThemeMode =
    qTheme && VALID_THEME.includes(qTheme) ? qTheme : storedTheme ?? 'dark';

  const parseBounded = (key: string, fallback: number, min: number, max: number) => {
    const raw = params.get(key);
    if (!raw) return fallback;
    const num = Number(raw);
    return Number.isFinite(num) ? Math.min(max, Math.max(min, Math.round(num))) : fallback;
  };

  return {
    config: {
      estimator: est && VALID_EST.includes(est) ? est : DEFAULT_API_CONFIG.estimator,
      feStrategy: fe && VALID_FE.includes(fe) ? fe : DEFAULT_API_CONFIG.feStrategy,
      resampling: rs && VALID_RESAMP.includes(rs) ? rs : DEFAULT_API_CONFIG.resampling,
      vce: vce && VALID_VCE.includes(vce) ? vce : DEFAULT_API_CONFIG.vce,
      device: dev && VALID_DEV.includes(dev) ? dev : DEFAULT_API_CONFIG.device,
      learnerMode: ml && VALID_LEARNER.includes(ml) ? ml : DEFAULT_API_CONFIG.learnerMode,
      nFolds: parseBounded('k', DEFAULT_API_CONFIG.nFolds, 2, 10),
      nReps: parseBounded('reps', DEFAULT_API_CONFIG.nReps, 1, 10),
      nBoot: parseBounded('boot', DEFAULT_API_CONFIG.nBoot, 500, 10000),
      horizon: parseBounded('h', DEFAULT_API_CONFIG.horizon, 1, 16),
    },
    role: role && VALID_ROLE.includes(role) ? role : 'all',
    palette: palette && VALID_PALETTE.includes(palette) ? palette : 'default',
    theme,
  };
}

export function buildShareableUrl(state: UrlAppState): string {
  if (typeof window === 'undefined') return '';
  const params = new URLSearchParams(window.location.search);
  params.set('est', state.config.estimator);
  params.set('fe', state.config.feStrategy);
  params.set('rs', state.config.resampling);
  params.set('vce', state.config.vce);
  params.set('dev', state.config.device);
  params.set('ml', state.config.learnerMode);
  params.set('k', String(state.config.nFolds));
  params.set('reps', String(state.config.nReps));
  params.set('h', String(state.config.horizon));
  if (state.role !== 'all') params.set('role', state.role);
  else params.delete('role');
  if (state.palette !== 'default') params.set('palette', state.palette);
  else params.delete('palette');
  if (state.theme !== 'dark') params.set('theme', state.theme);
  else params.delete('theme');
  return `${window.location.origin}${window.location.pathname}?${params.toString()}${window.location.hash}`;
}

export function syncStateToUrl(state: UrlAppState): void {
  if (typeof window === 'undefined') return;
  try {
    const nextUrl = buildShareableUrl(state);
    window.history.replaceState(null, '', nextUrl);
  } catch {
    // Ignore history restrictions in sandboxed environments
  }
}

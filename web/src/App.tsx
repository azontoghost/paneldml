import { ArrowRight, ArrowUp, Check, Link2, Moon, Search, Sun } from 'lucide-react';
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { CommandPalette } from './components/CommandPalette';
import { HeroInteractiveProof } from './components/HeroInteractiveProof';
import { ModelsSection } from './components/ModelsSection';
import { SectionRailNav } from './components/SectionRailNav';
import { ApiConfigState, EstimatorId } from './data/specData';
import {
  buildShareableUrl,
  ChartPalette,
  readStateFromUrl,
  RoleTrack,
  syncStateToUrl,
  ThemeMode,
} from './utils/urlState';

// Code-split heavy below-the-fold sections and modal for faster initial load
const AlgorithmsSection = lazy(() =>
  import('./components/AlgorithmsSection').then((m) => ({ default: m.AlgorithmsSection }))
);
const RustGpuSection = lazy(() =>
  import('./components/RustGpuSection').then((m) => ({ default: m.RustGpuSection }))
);
const ApiStudioSection = lazy(() =>
  import('./components/ApiStudioSection').then((m) => ({ default: m.ApiStudioSection }))
);
const DiagnosticsSection = lazy(() =>
  import('./components/DiagnosticsSection').then((m) => ({ default: m.DiagnosticsSection }))
);
const BenchmarksParitySection = lazy(() =>
  import('./components/BenchmarksParitySection').then((m) => ({
    default: m.BenchmarksParitySection,
  }))
);
const JssManuscriptSection = lazy(() =>
  import('./components/JssManuscriptSection').then((m) => ({ default: m.JssManuscriptSection }))
);
const EstimatorWizard = lazy(() =>
  import('./components/EstimatorWizard').then((m) => ({ default: m.EstimatorWizard }))
);
const ClassicReplicationsGallery = lazy(() =>
  import('./components/ClassicReplicationsGallery').then((m) => ({
    default: m.ClassicReplicationsGallery,
  }))
);
const RefereeReportCard = lazy(() =>
  import('./components/RefereeReportCard').then((m) => ({ default: m.RefereeReportCard }))
);
const ExportModal = lazy(() =>
  import('./components/ExportModal').then((m) => ({ default: m.ExportModal }))
);

function SectionFallback({ label }: { label: string }) {
  return (
    <div className="py-16 border-t border-rule text-xs font-mono text-ink-muted animate-pulse">
      Loading {label}…
    </div>
  );
}

const SECTION_SHORTCUT_IDS = [
  'models',
  'algorithms',
  'rust-gpu',
  'api-studio',
  'diagnostics',
  'benchmarks',
  'jss-paper',
] as const;

const ROLE_TRACK_SECTIONS: Record<RoleTrack, Set<string>> = {
  all: new Set(['models', 'algorithms', 'rust-gpu', 'api-studio', 'diagnostics', 'benchmarks', 'jss-paper']),
  economist: new Set(['models', 'api-studio', 'diagnostics', 'jss-paper']),
  systems: new Set(['algorithms', 'rust-gpu', 'benchmarks']),
  referee: new Set(['diagnostics', 'benchmarks', 'jss-paper']),
};

const ROLE_LABELS: { id: RoleTrack; label: string }[] = [
  { id: 'all', label: 'All (7)' },
  { id: 'economist', label: 'Applied Economist' },
  { id: 'systems', label: 'Rust / Systems' },
  { id: 'referee', label: 'Journal Referee' },
];

const PALETTE_LABELS: { id: ChartPalette; label: string }[] = [
  { id: 'default', label: 'Editorial' },
  { id: 'okabe-ito', label: 'Okabe–Ito' },
  { id: 'grayscale', label: 'Print B&W' },
];

export default function App() {
  const [initialUrlState] = useState(() => readStateFromUrl());
  const [selectedModel, setSelectedModel] = useState<EstimatorId>(initialUrlState.config.estimator);
  const [apiConfig, setApiConfig] = useState<ApiConfigState>(initialUrlState.config);
  const [roleTrack, setRoleTrack] = useState<RoleTrack>(initialUrlState.role);
  const [palette, setPalette] = useState<ChartPalette>(initialUrlState.palette);
  const [theme, setTheme] = useState<ThemeMode>(initialUrlState.theme);
  const [exportOpen, setExportOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [shareCopied, setShareCopied] = useState(false);
  const [atFooter, setAtFooter] = useState(false);
  const [scrollProgress, setScrollProgress] = useState(0);
  const footerRef = useRef<HTMLElement | null>(null);

  // Sync Dark Charcoal (#0f0f0f) / Editorial Cream (#e8e3dc) theme on <html> and localStorage
  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      window.localStorage?.setItem('paneldml_theme', theme);
    } catch {
      // Ignore storage restrictions
    }
  }, [theme]);

  // Sync active API configuration, reading track, palette, and theme into URL query params
  useEffect(() => {
    syncStateToUrl({ config: apiConfig, role: roleTrack, palette, theme });
  }, [apiConfig, roleTrack, palette, theme]);

  // Passive reading progress hairline listener
  useEffect(() => {
    const onScroll = () => {
      const doc = document.documentElement;
      const scrollable = Math.max(1, doc.scrollHeight - doc.clientHeight);
      setScrollProgress(Math.min(100, Math.max(0, (window.scrollY / scrollable) * 100)));
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  // Global keyboard shortcuts: Cmd/Ctrl+K, '/', 1-7 jump sections, T theme, E export, G sandbox
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isTyping =
        target?.tagName === 'INPUT' ||
        target?.tagName === 'TEXTAREA' ||
        target?.tagName === 'SELECT' ||
        target?.isContentEditable;

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
        return;
      }
      if (isTyping || e.metaKey || e.ctrlKey || e.altKey) return;

      const lower = e.key.toLowerCase();
      if (e.key === '/') {
        e.preventDefault();
        setPaletteOpen(true);
      } else if (lower === 't') {
        setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
      } else if (lower === 'e') {
        setExportOpen((prev) => !prev);
      } else if (lower === 'g') {
        document.getElementById('api-studio')?.scrollIntoView({ behavior: 'smooth' });
      } else if (e.key >= '1' && e.key <= '7') {
        const targetId = SECTION_SHORTCUT_IDS[Number(e.key) - 1];
        if (targetId) {
          setRoleTrack('all');
          window.setTimeout(() => {
            document.getElementById(targetId)?.scrollIntoView({ behavior: 'smooth' });
          }, 40);
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleCopyShareLink = useCallback(() => {
    const url = buildShareableUrl({ config: apiConfig, role: roleTrack, palette, theme });
    navigator.clipboard?.writeText(url);
    setShareCopied(true);
    window.setTimeout(() => setShareCopied(false), 1800);
  }, [apiConfig, roleTrack, palette, theme]);

  // Reveal minimalist "Move to top" button when the user scrolls into/near the footer
  useEffect(() => {
    const el = footerRef.current;
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const observer = new IntersectionObserver(
      ([entry]) => {
        setAtFooter(entry.isIntersecting);
      },
      { rootMargin: '0px 0px 140px 0px', threshold: 0.05 }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const handleScrollToTop = useCallback(() => {
    const reduceMotion =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    window.scrollTo({ top: 0, behavior: reduceMotion ? 'auto' : 'smooth' });
  }, []);

  const handleJumpSection = useCallback((sectionId: string) => {
    setRoleTrack((prev) => {
      if (!ROLE_TRACK_SECTIONS[prev].has(sectionId)) return 'all';
      return prev;
    });
    window.setTimeout(() => {
      document.getElementById(sectionId)?.scrollIntoView({ behavior: 'smooth' });
    }, 30);
  }, []);

  const handleSyncToStudio = (id: EstimatorId) => {
    setApiConfig((prev) => ({
      ...prev,
      estimator: id,
      resampling: id === 'LPDML' ? 'block_time_kfold' : prev.resampling,
      feStrategy: id === 'IRM_Panel' ? 'cre' : prev.feStrategy,
    }));
    handleJumpSection('api-studio');
  };

  const handleApplyConfigPatch = useCallback(
    (patch: Partial<ApiConfigState>) => {
      setApiConfig((prev) => {
        const next = { ...prev, ...patch };
        if (patch.estimator) setSelectedModel(patch.estimator);
        return next;
      });
      setRoleTrack((prev) => (!ROLE_TRACK_SECTIONS[prev].has('api-studio') ? 'all' : prev));
    },
    []
  );

  const visible = ROLE_TRACK_SECTIONS[roleTrack];

  return (
    <div
      data-palette={palette}
      data-theme={theme}
      className="min-h-screen bg-canvas text-ink flex flex-col transition-colors duration-200"
    >
      {/* Top Bar: Strict 3-zone single-row contract */}
      <header className="sticky top-0 z-40 bg-header backdrop-blur-xs border-b border-rule">
        <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          {/* Zone 1: Single-element Brand Wordmark */}
          <a
            href="#top"
            className="text-lg font-bold tracking-tight font-mono text-ink whitespace-nowrap shrink-0"
          >
            paneldml
          </a>

          {/* Zone 2: 5 concise single-line nav links */}
          <nav
            aria-label="Primary specification sections"
            className="hidden md:flex items-center gap-7 text-sm font-medium text-ink-secondary"
          >
            <button
              type="button"
              onClick={() => handleJumpSection('models')}
              className="hover:text-accent hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Models
            </button>
            <button
              type="button"
              onClick={() => handleJumpSection('algorithms')}
              className="hover:text-accent hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Algorithms
            </button>
            <button
              type="button"
              onClick={() => handleJumpSection('rust-gpu')}
              className="hover:text-accent hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Rust &amp; GPU
            </button>
            <button
              type="button"
              onClick={() => handleJumpSection('api-studio')}
              className="hover:text-accent hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              API Studio
            </button>
            <button
              type="button"
              onClick={() => handleJumpSection('benchmarks')}
              className="hover:text-accent hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Benchmarks
            </button>
          </nav>

          {/* Zone 3: 1 Primary Action */}
          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={() => setExportOpen(true)}
              className="px-4 py-2 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
            >
              Export Spec
            </button>
          </div>
        </div>
        {/* Subtle 2px Reading Progress Hairline */}
        <div className="no-print h-[2px] w-full bg-transparent overflow-hidden" aria-hidden="true">
          <div
            className="h-full bg-accent transition-[width] duration-100 ease-out"
            style={{ width: `${scrollProgress}%` }}
          />
        </div>
      </header>

      {/* Main Technical Monograph Container */}
      <main id="top" className="flex-1 max-w-[1360px] w-full mx-auto px-6">
        {/* Hero Specification Header */}
        <section className="py-14 md:py-16 border-b border-rule">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-stretch">
            <div className="lg:col-span-8 flex flex-col justify-between space-y-6">
              <div>
                <div className="flex flex-wrap items-center gap-2 text-xs text-ink-muted mb-4">
                  <span className="font-semibold text-accent">Technical Feature Specification</span>
                  <span aria-hidden="true">·</span>
                  <span>Python, R &amp; Stata</span>
                  <span aria-hidden="true">·</span>
                  <span>Shared Rust Core (faer)</span>
                  <span aria-hidden="true">·</span>
                  <span>CUDA &amp; Metal GPU Acceleration</span>
                </div>

                <h1 className="text-3xl sm:text-4xl lg:text-[44px] font-bold tracking-tight text-ink leading-[1.12] text-balance max-w-3xl">
                  Panel-Native Double Machine Learning with Multi-Way Clustering, Fixed Effects &amp;
                  GPU Acceleration
                </h1>

                <p className="mt-5 text-base text-ink-secondary leading-relaxed max-w-2xl">
                  <span className="font-mono font-semibold text-ink">paneldml</span> unifies
                  causal panel econometrics across Python, R, and Stata over a single pure-Rust{' '}
                  <span className="font-mono text-ink">faer</span> linear algebra core. Entity
                  heterogeneity, serial dependence, common time shocks, and high-dimensional fixed
                  effects are enforced as first-class primitives inside every cross-fitting fold.
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3 pt-2">
                <button
                  type="button"
                  onClick={() => handleJumpSection('algorithms')}
                  className="px-4 py-2.5 text-xs font-medium text-white bg-accent hover:bg-accent-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Open Cross-Fitting Lab
                </button>
                <button
                  type="button"
                  onClick={() => handleJumpSection('api-studio')}
                  className="px-4 py-2.5 text-xs font-medium text-ink bg-surface border border-rule-strong hover:bg-surface-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  CSV Sandbox &amp; API Studio
                </button>
                <button
                  type="button"
                  onClick={() => handleJumpSection('rust-gpu')}
                  className="px-3 py-2.5 text-xs font-medium text-ink-secondary hover:text-accent underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Rust &amp; CI/CD
                </button>
                <button
                  type="button"
                  onClick={() => handleJumpSection('diagnostics')}
                  className="px-3 py-2.5 text-xs font-medium text-ink-secondary hover:text-accent underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Diagnostics &amp; OVB
                </button>
                <button
                  type="button"
                  onClick={() => handleJumpSection('jss-paper')}
                  className="px-3 py-2.5 text-xs font-medium text-ink-secondary hover:text-accent underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  JSS Paper &amp; BibTeX
                </button>
              </div>
            </div>

            {/* Right 3-Second Interactive Coverage Proof & Core Guarantees */}
            <HeroInteractiveProof />
          </div>

          {/* 4-Column Structural Specification Strip below hero split */}
          <div className="mt-10 pt-8 border-t border-rule grid grid-cols-2 lg:grid-cols-4 gap-6">
            <div>
              <div className="text-xs text-ink-muted">Structural Estimators</div>
              <div className="text-2xl font-mono font-bold text-ink tabular-nums mt-1">
                5 + 8
              </div>
              <div className="text-xs text-ink-secondary mt-1">
                Core 5 + CSDML · PPML · IPCW · Policy/Tree · GPS · Power
              </div>
            </div>
            <div>
              <div className="text-xs text-ink-muted">In-Fold FE Strategies</div>
              <div className="text-2xl font-mono font-bold text-ink tabular-nums mt-1">
                4
              </div>
              <div className="text-xs text-ink-secondary mt-1">
                within (CG) · cre · fd · ife (SVD)
              </div>
            </div>
            <div>
              <div className="text-xs text-ink-muted">Panel Resampling Modes</div>
              <div className="text-2xl font-mono font-bold text-ink tabular-nums mt-1">
                4
              </div>
              <div className="text-xs text-ink-secondary mt-1">
                unit · block_time · two_way · rolling
              </div>
            </div>
            <div>
              <div className="text-xs text-ink-muted">Variance &amp; Bootstrap</div>
              <div className="text-2xl font-mono font-bold text-ink tabular-nums mt-1">
                Up to 8-Way
              </div>
              <div className="text-xs text-ink-secondary mt-1">
                CGM PSD · Conley · Driscoll–Kraay · Wild Boot
              </div>
            </div>
          </div>

          {/* Three-Journey Entry Mode Bar */}
          <div className="no-print mt-8 pt-6 border-t border-rule grid grid-cols-1 md:grid-cols-3 gap-3">
            {[
              {
                kicker: 'Journey 01 · Quick Estimator Wizard',
                title: 'Select Design & Emit Python / R / Stata',
                desc: 'Answer 4 modeling questions (PLPR, PLPIV, IRM, LPDML, StaggeredDiD, GBDT, IFE Jackknife) and sync straight to the API Studio.',
                target: 'estimator-wizard',
              },
              {
                kicker: 'Journey 02 · Replications & CSV Lab',
                title: 'Audit Classic Panels & Upload CSV',
                desc: 'Compare Naive HC1 vs paneldml on Grunfeld, Arellano–Bond, and PWT data, transpile legacy code, or test your own CSV.',
                target: 'replications-gallery',
              },
              {
                kicker: 'Journey 03 · Benchmarks & Referee Card',
                title: 'Measured Rust Benchmarks & Export Card',
                desc: 'Inspect native Rust+Python Monte Carlo accuracy, 5–20× wall-clock speedups, LaTeX tables, and 300-DPI Referee plates.',
                target: 'referee-card',
              },
            ].map((card) => (
              <button
                key={card.title}
                type="button"
                onClick={() => handleJumpSection(card.target)}
                className="group text-left p-4 rounded-lg border border-rule bg-surface hover:border-accent hover:bg-surface-subtle transition-colors cursor-pointer"
              >
                <div className="flex items-center justify-between text-[11px] font-mono text-accent">
                  <span>{card.kicker}</span>
                  <ArrowRight className="w-3.5 h-3.5 transition-transform group-hover:translate-x-0.5" aria-hidden="true" />
                </div>
                <div className="text-xs font-bold text-ink mt-1">{card.title}</div>
                <p className="text-[11px] text-ink-muted mt-1 leading-relaxed">{card.desc}</p>
              </button>
            ))}
          </div>

          {/* Role-Based Track Switcher, Workspace Theme Switcher, Figure Palette & Command Bar */}
          <div className="no-print mt-8 pt-6 border-t border-rule flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-xs font-semibold text-ink-secondary">Reading Track:</span>
              <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted border border-rule rounded-lg">
                {ROLE_LABELS.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setRoleTrack(t.id)}
                    className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      roleTrack === t.id
                        ? 'bg-accent text-white'
                        : 'text-ink-secondary hover:text-ink'
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {/* Dual-Theme Workspace Switcher: Dark Charcoal (#0f0f0f) vs Editorial Cream (#e8e3dc) */}
              <div
                className="flex items-center gap-1 p-1 bg-surface-muted border border-rule rounded-lg"
                role="group"
                aria-label="Interface theme"
              >
                <button
                  type="button"
                  onClick={() => setTheme('dark')}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    theme === 'dark'
                      ? 'bg-accent text-white'
                      : 'text-ink-secondary hover:text-ink'
                  }`}
                >
                  <Moon className="w-3 h-3" aria-hidden="true" />
                  <span>Dark</span>
                </button>
                <button
                  type="button"
                  onClick={() => setTheme('light')}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    theme === 'light'
                      ? 'bg-accent text-white'
                      : 'text-ink-secondary hover:text-ink'
                  }`}
                >
                  <Sun className="w-3 h-3" aria-hidden="true" />
                  <span>Editorial Cream</span>
                </button>
              </div>

              <div className="flex items-center gap-1 p-1 bg-surface-muted border border-rule rounded-lg">
                {PALETTE_LABELS.map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setPalette(p.id)}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      palette === p.id
                        ? 'bg-surface-active text-ink border border-rule-strong'
                        : 'text-ink-secondary hover:text-ink'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={handleCopyShareLink}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {shareCopied ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-positive" aria-hidden="true" />
                    <span>Link Copied</span>
                  </>
                ) : (
                  <>
                    <Link2 className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Share URL</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => setPaletteOpen(true)}
                className="inline-flex items-center gap-2 px-3 py-1.5 text-xs font-medium text-ink-strong bg-surface border border-rule-strong hover:bg-surface-hover rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Search className="w-3.5 h-3.5 text-ink-muted" aria-hidden="true" />
                <span>Quick Jump</span>
                <kbd className="font-mono text-[10px] text-ink-muted border border-rule bg-surface-subtle px-1.5 py-0.5 rounded">
                  ⌘K
                </kbd>
              </button>
            </div>
          </div>

          {roleTrack !== 'all' && (
            <div className="no-print mt-4 px-4 py-2.5 bg-accent-soft border border-accent-border rounded-md flex flex-wrap items-center justify-between gap-2 text-xs text-ink">
              <span>
                Focused Track active:{' '}
                <strong className="text-accent">{ROLE_LABELS.find((r) => r.id === roleTrack)?.label}</strong> — displaying{' '}
                {visible.size} of 7 monograph sections.
              </span>
              <button
                type="button"
                onClick={() => setRoleTrack('all')}
                className="font-semibold text-accent underline underline-offset-2 hover:text-accent-hover cursor-pointer"
              >
                Show all 7 sections
              </button>
            </div>
          )}
        </section>

        {/* Interactive Four-Step Estimator Wizard */}
        <Suspense fallback={<SectionFallback label="Estimator Decision Wizard" />}>
          <EstimatorWizard
            onApplyPreset={handleApplyConfigPatch}
            onJumpToStudio={() => handleJumpSection('api-studio')}
          />
        </Suspense>

        {/* Four Classic Empirical Benchmark Replications */}
        <Suspense fallback={<SectionFallback label="Classic Replications Gallery" />}>
          <ClassicReplicationsGallery />
        </Suspense>

        {/* Section 01: Econometric Models, Decision Wizard & Frontier Extensions */}
        {visible.has('models') && (
          <ModelsSection
            selectedModel={selectedModel}
            onSelectModel={setSelectedModel}
            onSyncToStudio={handleSyncToStudio}
            onApplyPreset={handleApplyConfigPatch}
          />
        )}

        {/* Section 02: Core Algorithmic Modules */}
        {visible.has('algorithms') && (
          <Suspense fallback={<SectionFallback label="Section 02 · Algorithms & HDFE" />}>
            <AlgorithmsSection />
          </Suspense>
        )}

        {/* Section 03: Shared Rust Core, FFI, GPU Acceleration & Tri-Language CI/CD */}
        {visible.has('rust-gpu') && (
          <Suspense fallback={<SectionFallback label="Section 03 · Rust Core & GPU" />}>
            <RustGpuSection />
          </Suspense>
        )}

        {/* Section 04: Hybrid Learners, CSV Sandbox, Migration Guide & Unified API Studio */}
        {visible.has('api-studio') && (
          <Suspense fallback={<SectionFallback label="Section 04 · CSV Sandbox & API Studio" />}>
            <ApiStudioSection
              config={apiConfig}
              onChangeConfig={setApiConfig}
              onCopyShareLink={handleCopyShareLink}
              shareCopied={shareCopied}
            />
          </Suspense>
        )}

        {/* Section 05: Diagnostics (with Click-to-Fix), Diff Mode & Referee Stress-Test */}
        {visible.has('diagnostics') && (
          <Suspense fallback={<SectionFallback label="Section 05 · Diagnostics & OVB" />}>
            <DiagnosticsSection activeConfig={apiConfig} onApplyFix={handleApplyConfigPatch} />
          </Suspense>
        )}

        {/* Section 06: Benchmarks, Viral Coverage Card, Leaderboard & proptest Fuzzing */}
        {visible.has('benchmarks') && (
          <Suspense fallback={<SectionFallback label="Section 06 · Benchmarks & Parity" />}>
            <BenchmarksParitySection palette={palette} theme={theme} />
          </Suspense>
        )}

        {/* Referee-Ready Robustness Certificate, LaTeX Appendix & 300-DPI Export */}
        <Suspense fallback={<SectionFallback label="Referee Report Card" />}>
          <RefereeReportCard
            config={apiConfig}
            onCopyShareLink={handleCopyShareLink}
            shareCopied={shareCopied}
          />
        </Suspense>

        {/* Section 07: JSS Manuscript Blueprint & Citation Hub */}
        {visible.has('jss-paper') && (
          <Suspense fallback={<SectionFallback label="Section 07 · JSS Manuscript & Citations" />}>
            <JssManuscriptSection />
          </Suspense>
        )}
      </main>

      <SectionRailNav visibleSections={visible} onJumpSection={handleJumpSection} />

      {/* Quiet Footer */}
      <footer ref={footerRef} className="border-t border-rule bg-surface mt-8">
        <div className="max-w-[1360px] mx-auto px-6 py-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-ink-muted">
          <div className="font-mono text-ink-strong">
            paneldml · Cross-Language Panel-Native Double Machine Learning Specification
          </div>
          <div className="flex flex-wrap items-center gap-6">
            <button
              type="button"
              onClick={() => handleJumpSection('models')}
              className="hover:text-accent transition-colors cursor-pointer"
            >
              Models
            </button>
            <button
              type="button"
              onClick={() => handleJumpSection('algorithms')}
              className="hover:text-accent transition-colors cursor-pointer"
            >
              Algorithms
            </button>
            <button
              type="button"
              onClick={() => handleJumpSection('rust-gpu')}
              className="hover:text-accent transition-colors cursor-pointer"
            >
              Rust &amp; GPU
            </button>
            <button
              type="button"
              onClick={() => handleJumpSection('diagnostics')}
              className="hover:text-accent transition-colors cursor-pointer"
            >
              Diagnostics
            </button>
            <button
              type="button"
              onClick={() => handleJumpSection('benchmarks')}
              className="hover:text-accent transition-colors cursor-pointer"
            >
              Benchmarks
            </button>
            <button
              type="button"
              onClick={() => handleJumpSection('jss-paper')}
              className="hover:text-accent transition-colors cursor-pointer"
            >
              JSS Paper
            </button>
            <button
              type="button"
              onClick={() => setExportOpen(true)}
              className="text-accent hover:text-accent-hover font-medium cursor-pointer"
            >
              Export Replication Kit (.zip)
            </button>
          </div>
        </div>
      </footer>

      {/* Minimalist Back-to-Top button revealed when scrolled to the footer */}
      <button
        type="button"
        onClick={handleScrollToTop}
        aria-label="Move to top"
        title="Move to top"
        tabIndex={atFooter ? 0 : -1}
        aria-hidden={!atFooter}
        className={`no-print fixed bottom-4 left-4 2xl:left-auto 2xl:right-5 z-30 inline-flex items-center justify-center w-9 h-9 rounded-full border border-rule-strong bg-surface/90 backdrop-blur-xs text-ink-secondary hover:text-ink hover:border-accent shadow-sm transition-all duration-200 cursor-pointer ${
          atFooter
            ? 'opacity-100 translate-y-0'
            : 'opacity-0 translate-y-2 pointer-events-none'
        }`}
      >
        <ArrowUp className="w-4 h-4" aria-hidden="true" />
      </button>

      {exportOpen && (
        <Suspense fallback={null}>
          <ExportModal open={exportOpen} onClose={() => setExportOpen(false)} config={apiConfig} />
        </Suspense>
      )}

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onJumpSection={handleJumpSection}
        onSelectModel={(id) => {
          setSelectedModel(id);
          setApiConfig((prev) => ({ ...prev, estimator: id }));
        }}
        onOpenExport={() => setExportOpen(true)}
        onCopyShareLink={handleCopyShareLink}
        onSetRole={setRoleTrack}
        onSetPalette={setPalette}
        onSetTheme={setTheme}
      />
    </div>
  );
}

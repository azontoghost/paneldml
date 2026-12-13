import { CornerDownLeft, Search, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ECONOMETRIC_MODELS, EstimatorId, WORKSPACE_FILES } from '../data/specData';
import { ChartPalette, RoleTrack, ThemeMode } from '../utils/urlState';

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onJumpSection: (sectionId: string) => void;
  onSelectModel: (id: EstimatorId) => void;
  onOpenExport: () => void;
  onCopyShareLink: () => void;
  onSetRole: (role: RoleTrack) => void;
  onSetPalette: (palette: ChartPalette) => void;
  onSetTheme: (theme: ThemeMode) => void;
}

interface PaletteItem {
  id: string;
  category: string;
  title: string;
  subtitle: string;
  keywords: string;
  run: () => void;
}

export function CommandPalette({
  open,
  onClose,
  onJumpSection,
  onSelectModel,
  onOpenExport,
  onCopyShareLink,
  onSetRole,
  onSetPalette,
  onSetTheme,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const items: PaletteItem[] = useMemo(() => {
    const sections: PaletteItem[] = [
      {
        id: 'sec-models',
        category: 'Section',
        title: '01. Econometric Models, Decision Wizard & Frontier Extensions',
        subtitle: 'PLPR, PLPIV, IRM, LPDML, CATE, CSDML, PPML, IPCW',
        keywords: 'models wizard csdml ppml ipcw staggered did gravity replications',
        run: () => onJumpSection('models'),
      },
      {
        id: 'sec-algorithms',
        category: 'Section',
        title: '02. Core Algorithms: HDFE, Cross-Fitting, Bai IFE & HAC',
        subtitle: 'Interactive panel splitting grid, IFE Gram SVD & Driscoll–Kraay lab',
        keywords: 'algorithms hdfe cre ife hac driscoll kraay cgm cross-fitting',
        run: () => onJumpSection('algorithms'),
      },
      {
        id: 'sec-rust-gpu',
        category: 'Section',
        title: '03. Rust faer Core, PyO3/extendr FFI, GPU & CI/CD Pipeline',
        subtitle: '24 Rust crates, live CG verifier, GPU scaling & 6-stage GitHub Actions',
        keywords: 'rust faer gpu cuda metal pyo3 extendr stata spi ci release',
        run: () => onJumpSection('rust-gpu'),
      },
      {
        id: 'sec-api',
        category: 'Section',
        title: '04. API Studio, Browser CSV Sandbox & Migration Cheat Sheet',
        subtitle: 'Bring-your-own CSV PLPR, fixest/reghdfe translation, Overleaf Booktabs, cate.py/cate.R',
        keywords: 'api python r stata csv sandbox wasm fixest reghdfe overleaf latex cate',
        run: () => onJumpSection('api-studio'),
      },
      {
        id: 'sec-diag',
        category: 'Section',
        title: '05. Diagnostics, OVB Sensitivity & GATES / CATE Lab',
        subtitle: 'Wild cluster bootstrap, Chernozhukov OVB RV, Pesaran CD clickable fixes',
        keywords: 'diagnostics ovb sensitivity pesaran cd gates blp clan bootstrap',
        run: () => onJumpSection('diagnostics'),
      },
      {
        id: 'sec-bench',
        category: 'Section',
        title: '06. Benchmarks, Viral Coverage Card & proptest Fuzzing',
        subtitle: 'Monte Carlo 5-DGP coverage, shareable PNG/SVG card, leaderboard, Rust parity',
        keywords: 'benchmarks monte carlo coverage viral png svg proptest fuzzing parity',
        run: () => onJumpSection('benchmarks'),
      },
      {
        id: 'sec-jss',
        category: 'Section',
        title: '07. JSS Manuscript Blueprint, BibTeX & Citation Hub',
        subtitle: '37-page jss.cls outline, notation table, referee checklist, BibTeX/APA',
        keywords: 'jss manuscript latex bibtex citation referee checklist makefile',
        run: () => onJumpSection('jss-paper'),
      },
    ];

    const models: PaletteItem[] = ECONOMETRIC_MODELS.map((m) => ({
      id: `model-${m.id}`,
      category: 'Estimator',
      title: `${m.id} — ${m.name}`,
      subtitle: m.primaryUseCase,
      keywords: `${m.id} ${m.name} ${m.recommendedFe.join(' ')}`,
      run: () => {
        onSelectModel(m.id);
        onJumpSection('models');
      },
    }));

    const crates: PaletteItem[] = WORKSPACE_FILES.slice(0, 12).map((f) => ({
      id: `crate-${f.path}`,
      category: 'Rust / FFI',
      title: f.label,
      subtitle: f.path,
      keywords: `${f.label} ${f.path} ${f.summary}`,
      run: () => onJumpSection('rust-gpu'),
    }));

    const actions: PaletteItem[] = [
      {
        id: 'act-export',
        category: 'Action',
        title: 'Export Replication Kit (.zip) / Markdown / JSON / LaTeX',
        subtitle: 'Opens Export Modal with full replication bundle',
        keywords: 'export zip download markdown json latex replication kit',
        run: onOpenExport,
      },
      {
        id: 'act-share',
        category: 'Action',
        title: 'Copy Shareable Specification URL',
        subtitle: 'Encodes active estimator, FE, VCE, and view mode into URL parameters',
        keywords: 'share url deep link copy link',
        run: onCopyShareLink,
      },
      {
        id: 'act-role-econ',
        category: 'View Track',
        title: 'Switch Track: Applied Economist',
        subtitle: 'Focuses Models, Wizard, CSV Sandbox, API Studio, Diagnostics & JSS',
        keywords: 'track role applied economist filter',
        run: () => onSetRole('economist'),
      },
      {
        id: 'act-role-sys',
        category: 'View Track',
        title: 'Switch Track: Rust / Systems Engineer',
        subtitle: 'Focuses Algorithms, Rust/GPU Core, CI/CD & Benchmarks/Fuzzing',
        keywords: 'track role rust systems contributor',
        run: () => onSetRole('systems'),
      },
      {
        id: 'act-role-ref',
        category: 'View Track',
        title: 'Switch Track: Journal Referee / Replication Reviewer',
        subtitle: 'Focuses Diagnostics, Monte Carlo Coverage, Parity & JSS Checklist',
        keywords: 'track role referee reviewer replication',
        run: () => onSetRole('referee'),
      },
      {
        id: 'act-role-all',
        category: 'View Track',
        title: 'Reset Track: Show All 7 Sections',
        subtitle: 'Display the complete technical monograph',
        keywords: 'track role all reset show',
        run: () => onSetRole('all'),
      },
      {
        id: 'act-theme-dark',
        category: 'Appearance',
        title: 'Theme: Dark Charcoal Slate (#0f0f0f + Crimson Red)',
        subtitle: 'Default premium dark workspace with high-fidelity red accents',
        keywords: 'theme dark mode charcoal slate obsidian red default',
        run: () => onSetTheme('dark'),
      },
      {
        id: 'act-theme-light',
        category: 'Appearance',
        title: 'Theme: Light Editorial Cream (#e8e3dc + Crimson Red)',
        subtitle: 'Warm print-inspired broadsheet newspaper aesthetic with charcoal ink',
        keywords: 'theme light mode editorial cream newspaper sandy paper',
        run: () => onSetTheme('light'),
      },
      {
        id: 'act-pal-cb',
        category: 'Accessibility',
        title: 'Figure Palette: Okabe–Ito Colorblind-Safe Mode',
        subtitle: 'Applies high-contrast Okabe–Ito hues across figures and charts',
        keywords: 'colorblind okabe ito palette accessibility',
        run: () => onSetPalette('okabe-ito'),
      },
      {
        id: 'act-pal-gray',
        category: 'Accessibility',
        title: 'Figure Palette: Journal Print Grayscale Mode',
        subtitle: 'High-contrast monochrome mode optimized for B&W journal printing',
        keywords: 'grayscale print monochrome journal palette',
        run: () => onSetPalette('grayscale'),
      },
      {
        id: 'act-pal-def',
        category: 'Accessibility',
        title: 'Figure Palette: Default Editorial Publication',
        subtitle: 'Restore harmonized publication monograph palette on white figure plates',
        keywords: 'default editorial palette reset',
        run: () => onSetPalette('default'),
      },
    ];

    return [...sections, ...actions, ...models, ...crates];
  }, [onJumpSection, onSelectModel, onOpenExport, onCopyShareLink, onSetRole, onSetPalette, onSetTheme]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items.slice(0, 12);
    return items
      .filter(
        (item) =>
          item.title.toLowerCase().includes(q) ||
          item.subtitle.toLowerCase().includes(q) ||
          item.keywords.toLowerCase().includes(q) ||
          item.category.toLowerCase().includes(q)
      )
      .slice(0, 12);
  }, [items, query]);

  useEffect(() => {
    if (open) {
      setQuery('');
      setActiveIdx(0);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  useEffect(() => {
    setActiveIdx(0);
  }, [query]);

  if (!open) return null;

  const executeItem = (item: PaletteItem | undefined) => {
    if (!item) return;
    onClose();
    item.run();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/65 pt-[12vh] px-4"
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
      onClick={onClose}
    >
      <div
        className="w-full max-w-xl bg-surface border border-rule-strong rounded-lg shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 px-4 py-3 border-b border-rule">
          <Search className="w-4 h-4 text-ink-muted shrink-0" aria-hidden="true" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'ArrowDown') {
                e.preventDefault();
                setActiveIdx((i) => Math.min(filtered.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setActiveIdx((i) => Math.max(0, i - 1));
              } else if (e.key === 'Enter') {
                e.preventDefault();
                executeItem(filtered[activeIdx]);
              } else if (e.key === 'Escape') {
                e.preventDefault();
                onClose();
              }
            }}
            placeholder="Jump to estimator, theme, Rust crate, CSV sandbox, or action..."
            className="w-full text-sm bg-transparent text-ink placeholder:text-ink-muted focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close command palette"
            className="p-1 text-ink-muted hover:text-ink cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="max-h-[380px] overflow-y-auto divide-y divide-rule-subtle">
          {filtered.length === 0 ? (
            <div className="px-4 py-8 text-center text-xs text-ink-muted">
              No matching sections, estimators, crates, or actions found for &ldquo;{query}&rdquo;.
            </div>
          ) : (
            filtered.map((item, idx) => {
              const active = idx === activeIdx;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => setActiveIdx(idx)}
                  onClick={() => executeItem(item)}
                  className={`w-full text-left px-4 py-3 flex items-center justify-between gap-4 transition-colors cursor-pointer ${
                    active ? 'bg-accent-soft' : 'bg-surface hover:bg-surface-hover'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-mono text-accent shrink-0">
                        {item.category}
                      </span>
                      <span className="text-xs font-semibold text-ink truncate">
                        {item.title}
                      </span>
                    </div>
                    <div className="text-[11px] text-ink-muted truncate mt-0.5">{item.subtitle}</div>
                  </div>
                  {active && (
                    <CornerDownLeft className="w-3.5 h-3.5 text-accent shrink-0" aria-hidden="true" />
                  )}
                </button>
              );
            })
          )}
        </div>

        <div className="px-4 py-2 bg-surface-subtle border-t border-rule flex items-center justify-between text-[11px] font-mono text-ink-muted">
          <span>↑↓ navigate · Enter select · Esc close</span>
          <span>paneldml quick jump</span>
        </div>
      </div>
    </div>
  );
}

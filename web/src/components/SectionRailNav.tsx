import { List, X } from 'lucide-react';
import { useEffect, useState } from 'react';

export interface RailSectionItem {
  id: string;
  num: string;
  label: string;
}

const ALL_RAIL_SECTIONS: RailSectionItem[] = [
  { id: 'models', num: '01', label: 'Models & DAGs' },
  { id: 'algorithms', num: '02', label: 'Algorithms & FE' },
  { id: 'rust-gpu', num: '03', label: 'Rust Core & GPU' },
  { id: 'api-studio', num: '04', label: 'API & CSV Lab' },
  { id: 'diagnostics', num: '05', label: 'OVB & Referee' },
  { id: 'benchmarks', num: '06', label: 'Benchmarks' },
  { id: 'jss-paper', num: '07', label: 'JSS & Citation' },
];

interface SectionRailNavProps {
  visibleSections: Set<string>;
  onJumpSection: (id: string) => void;
}

export function SectionRailNav({ visibleSections, onJumpSection }: SectionRailNavProps) {
  const [activeId, setActiveId] = useState<string>('models');
  const [drawerOpen, setDrawerOpen] = useState(false);

  const items = ALL_RAIL_SECTIONS.filter((s) => visibleSections.has(s.id));

  useEffect(() => {
    const elements = items
      .map((item) => document.getElementById(item.id))
      .filter((el): el is HTMLElement => el !== null);
    if (elements.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0 && visible[0].target.id) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: '-20% 0px -65% 0px', threshold: 0.01 }
    );

    elements.forEach((el) => observer.observe(el));
    return () => observer.disconnect();
  }, [items]);

  const handleSelect = (id: string) => {
    setActiveId(id);
    setDrawerOpen(false);
    onJumpSection(id);
  };

  return (
    <>
      {/* Desktop Sticky Outline Rail (non-intrusive right-edge dock on 2xl screens, compact inline bar on md-xl) */}
      <aside
        aria-label="Section index"
        className="no-print hidden 2xl:flex fixed right-5 top-1/2 -translate-y-1/2 z-30 flex-col w-44 border border-rule rounded-lg bg-surface/95 backdrop-blur-xs p-2.5 space-y-1"
      >
        <div className="px-2 py-1 text-[10px] font-mono text-ink-muted border-b border-rule mb-1">
          Section Index
        </div>
        {items.map((item) => {
          const active = activeId === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleSelect(item.id)}
              aria-current={active ? 'location' : undefined}
              className={`w-full text-left px-2 py-1.5 rounded text-[11px] flex items-center gap-2 transition-colors whitespace-nowrap truncate cursor-pointer ${
                active
                  ? 'bg-accent-soft text-accent font-semibold'
                  : 'text-ink-secondary hover:text-ink hover:bg-surface-subtle'
              }`}
            >
              <span className="font-mono text-[10px] tabular-nums shrink-0">{item.num}</span>
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </aside>

      {/* Mobile / Compact Floating Outline Trigger (respects 15% mobile sticky height cap) */}
      <div className="no-print 2xl:hidden fixed bottom-4 right-4 z-30">
        <button
          type="button"
          onClick={() => setDrawerOpen((o) => !o)}
          aria-expanded={drawerOpen}
          aria-label="Open section navigation"
          className="inline-flex items-center gap-1.5 px-3.5 py-2.5 text-xs font-medium text-ink bg-surface border border-rule-strong rounded-lg shadow-lg hover:bg-surface-hover cursor-pointer"
        >
          {drawerOpen ? (
            <X className="w-4 h-4 text-accent" aria-hidden="true" />
          ) : (
            <List className="w-4 h-4 text-accent" aria-hidden="true" />
          )}
          <span className="whitespace-nowrap">Sections</span>
        </button>

        {drawerOpen && (
          <nav
            aria-label="Mobile section jump menu"
            className="absolute bottom-12 right-0 w-56 border border-rule-strong rounded-lg bg-surface shadow-xl p-2 space-y-1"
          >
            {items.map((item) => {
              const active = activeId === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleSelect(item.id)}
                  className={`w-full text-left px-3 py-2 rounded-md text-xs flex items-center gap-2.5 transition-colors cursor-pointer ${
                    active
                      ? 'bg-accent text-white font-semibold'
                      : 'text-ink-secondary hover:text-ink hover:bg-surface-subtle'
                  }`}
                >
                  <span className="font-mono text-[11px] tabular-nums">{item.num}</span>
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        )}
      </div>
    </>
  );
}

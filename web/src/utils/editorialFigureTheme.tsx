import React from 'react';

/**
 * Unified Editorial Publication Theme
 * (Nature / Econometrica / Financial Times monograph specification · 300 DPI)
 */
export const EDITORIAL_COLORS = {
  // Canvas & surfaces
  canvas: '#ffffff',
  alabaster: '#f9f8f4',
  border: '#d6d3cb',

  // Typography & chrome
  obsidian: '#0f172a',
  kickerGold: '#9a7332',
  hairlineGold: '#b08d57',
  subtitleSlate: '#475569',
  footerSlate: '#64748b',
  spineSlate: '#94a3b8',
  gridline: '#e2e8f0',

  // Harmonized publication data palette
  prussianBlue: '#1d4e89',
  prussianBand: '#c5d7ea',
  emeraldTeal: '#0f766e',
  emeraldBand: '#cce7e4',
  burnishedGold: '#b07d2b',
  terracotta: '#c86d2d',
  imperialClaret: '#9f1d35',
  velvetPlum: '#6b3fa0',
} as const;

export const SEQUENTIAL_RISK_RAMP = [
  '#efeae0',
  '#e5cca3',
  '#d99252',
  '#b5383c',
  '#7a1632',
  '#3b0a1c',
] as const;

export const EDITORIAL_FONTS = {
  serif: 'Georgia, "DejaVu Serif", "Times New Roman", serif',
  sans: '"Segoe UI", "Public Sans", "DejaVu Sans", -apple-system, sans-serif',
  mono: '"IBM Plex Mono", "DejaVu Sans Mono", ui-monospace, monospace',
} as const;

export interface EditorialLegendItem {
  label: string;
  color: string;
  kind?: 'line' | 'dashed' | 'swatch' | 'marker' | 'band';
}

interface EditorialSvgFrameProps {
  svgRef?: React.RefObject<SVGSVGElement | null>;
  width: number;
  height: number;
  kicker: string;
  title: string;
  subtitle: string;
  sourceLeft?: string;
  methodRight?: string;
  ariaLabel: string;
  legendItems?: EditorialLegendItem[];
  className?: string;
  children: React.ReactNode;
}

/**
 * Computes standard vertical geometry for the dedicated Top Header Band
 * and Bottom Micro-Footer so plot areas never crowd editorial chrome.
 */
export function getEditorialLayout(width: number, height: number, hasTopLegend = false) {
  const marginX = 28;
  const headerBottom = hasTopLegend ? 104 : 82;
  const footerTop = height - 28;
  return {
    marginX,
    headerBottom,
    footerTop,
    contentTop: headerBottom + 8,
    contentBottom: footerTop - 10,
    contentWidth: width - marginX * 2,
  };
}

/**
 * Pure-white 300-DPI-ready Publication SVG monograph plate with
 * explicit header band (antique-gold kicker, Georgia serif title,
 * antique-gold hairline, slate subtitle), optional unified top-center
 * legend, and two-sided micro-footer.
 */
export function EditorialSvgFrame({
  svgRef,
  width,
  height,
  kicker,
  title,
  subtitle,
  sourceLeft = 'Source: Sarkodie (2026), paneldml · Panel-Native Double Machine Learning',
  methodRight = 'Rust faer core · Monograph Plate',
  ariaLabel,
  legendItems,
  className = 'w-full h-auto block select-none',
  children,
}: EditorialSvgFrameProps) {
  const mx = 28;
  const footerLineY = height - 26;
  const footerTextY = height - 11;

  // Proportional per-item legend layout inside a crisp white box (#ffffff, #d6d3cb frame)
  const legendLayout = (() => {
    if (!legendItems || legendItems.length === 0) return null;
    const maxAvail = width - mx * 2;
    const baseFont = 9.0;
    const estimateWidths = (fs: number) =>
      legendItems.map((it) => 22 + Math.ceil(it.label.length * (fs * 0.57)) + 16);
    let fontSize = baseFont;
    let widths = estimateWidths(fontSize);
    let innerW = widths.reduce((a, b) => a + b, 0) - 16;
    if (innerW + 24 > maxAvail) {
      fontSize = Math.max(7.6, baseFont * ((maxAvail - 24) / Math.max(1, innerW)));
      widths = estimateWidths(fontSize);
      innerW = widths.reduce((a, b) => a + b, 0) - 16;
    }
    const boxW = Math.min(maxAvail, innerW + 24);
    const boxX = (width - boxW) / 2;
    let cursor = boxX + 12;
    const positioned = legendItems.map((item, idx) => {
      const x = cursor;
      cursor += widths[idx];
      return { item, x };
    });
    return { fontSize, boxX, boxW, positioned };
  })();

  return (
    <svg
      ref={svgRef}
      xmlns="http://www.w3.org/2000/svg"
      viewBox={`0 0 ${width} ${height}`}
      data-editorial-chrome="true"
      data-export-title={title}
      className={className}
      role="img"
      aria-label={ariaLabel}
    >
      {/* Pure White Canvas */}
      <rect x={0} y={0} width={width} height={height} fill={EDITORIAL_COLORS.canvas} />

      {/* Top Header Band — Explicit dedicated spacing */}
      <g>
        <text
          x={mx}
          y={22}
          fontFamily={EDITORIAL_FONTS.sans}
          fontSize="8.8"
          fontWeight="700"
          letterSpacing="1.35"
          fill={EDITORIAL_COLORS.kickerGold}
        >
          {kicker.toUpperCase()}
        </text>
        <text
          x={mx}
          y={45}
          fontFamily={EDITORIAL_FONTS.serif}
          fontSize="17.5"
          fontWeight="700"
          fill={EDITORIAL_COLORS.obsidian}
        >
          {title}
        </text>
        <line
          x1={mx}
          y1={53}
          x2={width - mx}
          y2={53}
          stroke={EDITORIAL_COLORS.hairlineGold}
          strokeWidth={0.9}
          strokeOpacity={0.65}
        />
        <text
          x={mx}
          y={68}
          fontFamily={EDITORIAL_FONTS.sans}
          fontSize="9.6"
          fill={EDITORIAL_COLORS.subtitleSlate}
        >
          {subtitle}
        </text>
      </g>

      {/* Optional Unified Horizontal Top-Center Legend (Crisp #ffffff box, #d6d3cb hairline) */}
      {legendLayout && (
        <g>
          <rect
            x={legendLayout.boxX}
            y={75}
            width={legendLayout.boxW}
            height={20}
            rx={3}
            fill={EDITORIAL_COLORS.canvas}
            stroke={EDITORIAL_COLORS.border}
            strokeWidth={0.85}
          />
          {legendLayout.positioned.map(({ item, x }) => (
            <g key={item.label} transform={`translate(${x}, 87.5)`}>
              {item.kind === 'swatch' ? (
                <rect x={0} y={-7} width={11} height={8.5} rx={1.5} fill={item.color} />
              ) : item.kind === 'band' ? (
                <rect
                  x={0}
                  y={-7}
                  width={14}
                  height={8.5}
                  rx={1.5}
                  fill={item.color}
                  fillOpacity={0.48}
                  stroke={item.color}
                  strokeWidth={0.75}
                />
              ) : item.kind === 'dashed' ? (
                <line
                  x1={0}
                  y1={-2.5}
                  x2={15}
                  y2={-2.5}
                  stroke={item.color}
                  strokeWidth={1.8}
                  strokeDasharray="4 3"
                />
              ) : item.kind === 'marker' ? (
                <g>
                  <line x1={0} y1={-2.5} x2={15} y2={-2.5} stroke={item.color} strokeWidth={1.8} />
                  <circle cx={7.5} cy={-2.5} r={3} fill="#ffffff" stroke={item.color} strokeWidth={1.6} />
                </g>
              ) : (
                <g>
                  <line x1={0} y1={-2.5} x2={15} y2={-2.5} stroke={item.color} strokeWidth={2.2} />
                  <circle cx={7.5} cy={-2.5} r={2.6} fill="#ffffff" stroke={item.color} strokeWidth={1.5} />
                </g>
              )}
              <text
                x={20}
                y={0.5}
                fontFamily={EDITORIAL_FONTS.sans}
                fontSize={legendLayout.fontSize.toFixed(1)}
                fontWeight="500"
                fill={EDITORIAL_COLORS.obsidian}
              >
                {item.label}
              </text>
            </g>
          ))}
        </g>
      )}

      {/* Plot Body */}
      {children}

      {/* Bottom Micro-Footer */}
      <g>
        <line
          x1={mx}
          y1={footerLineY}
          x2={width - mx}
          y2={footerLineY}
          stroke={EDITORIAL_COLORS.border}
          strokeWidth={0.75}
        />
        <text
          x={mx}
          y={footerTextY}
          fontFamily={EDITORIAL_FONTS.sans}
          fontSize="7.8"
          fill={EDITORIAL_COLORS.footerSlate}
        >
          {sourceLeft}
        </text>
        <text
          x={width - mx}
          y={footerTextY}
          textAnchor="end"
          fontFamily={EDITORIAL_FONTS.sans}
          fontSize="7.8"
          fill={EDITORIAL_COLORS.footerSlate}
        >
          {methodRight}
        </text>
      </g>
    </svg>
  );
}

/**
 * Crisp white-bordered callout pill (#ffffff, #b08d57 gold edge) with optional leader line.
 */
export function EditorialCalloutPill({
  boxX,
  boxY,
  boxW,
  boxH = 28,
  line1,
  line2,
  targetX,
  targetY,
  accentColor = EDITORIAL_COLORS.obsidian,
}: {
  boxX: number;
  boxY: number;
  boxW: number;
  boxH?: number;
  line1: string;
  line2?: string;
  targetX?: number;
  targetY?: number;
  accentColor?: string;
}) {
  // Pick closest edge anchor on the callout box to the target point
  const anchorX =
    targetX !== undefined
      ? targetX < boxX
        ? boxX
        : targetX > boxX + boxW
          ? boxX + boxW
          : boxX + boxW / 2
      : boxX;
  const anchorY =
    targetY !== undefined
      ? targetY < boxY
        ? boxY
        : targetY > boxY + boxH
          ? boxY + boxH
          : boxY + boxH / 2
      : boxY;

  return (
    <g>
      {targetX !== undefined && targetY !== undefined && (
        <>
          <line
            x1={anchorX}
            y1={anchorY}
            x2={targetX}
            y2={targetY}
            stroke={EDITORIAL_COLORS.hairlineGold}
            strokeWidth={1}
          />
          <circle cx={targetX} cy={targetY} r={2.2} fill={EDITORIAL_COLORS.hairlineGold} />
        </>
      )}
      <rect
        x={boxX}
        y={boxY}
        width={boxW}
        height={boxH}
        rx={4}
        fill="#ffffff"
        stroke={EDITORIAL_COLORS.hairlineGold}
        strokeWidth={1}
      />
      <text
        x={boxX + boxW / 2}
        y={line2 ? boxY + 11.5 : boxY + boxH / 2 + 3.2}
        textAnchor="middle"
        fontFamily={EDITORIAL_FONTS.mono}
        fontSize="8.8"
        fontWeight="700"
        fill={accentColor}
      >
        {line1}
      </text>
      {line2 && (
        <text
          x={boxX + boxW / 2}
          y={boxY + 22.5}
          textAnchor="middle"
          fontFamily={EDITORIAL_FONTS.sans}
          fontSize="8.2"
          fill={EDITORIAL_COLORS.subtitleSlate}
        >
          {line2}
        </text>
      )}
    </g>
  );
}

/**
 * Standalone publication-ready SVG & true 300-DPI PNG figure exporter
 * implementing the Publication Monograph standard
 * with embedded PNG pHYs 300-DPI physical resolution chunk and BibTeX attribution.
 */

import { EDITORIAL_COLORS, EDITORIAL_FONTS } from './editorialFigureTheme';

const TARGET_DPI = 300;
const CSS_PX_PER_INCH = 96;
const SCALE_300_DPI = TARGET_DPI / CSS_PX_PER_INCH; // 3.125x exact 300 DPI scaling
const PIXELS_PER_METER_300_DPI = Math.round(TARGET_DPI / 0.0254); // 11811 px/m

const CITATION_WATERMARK =
  'Source: Sarkodie (2026), paneldml · Panel-Native Double Machine Learning · @article{sarkodie2026paneldml}';

// Standard IEEE 802.3 CRC-32 table for valid PNG pHYs chunk injection
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/**
 * Injects an exact 300 DPI `pHYs` chunk right after the PNG `IHDR` chunk so
 * LaTeX graphicx, Preview, Acrobat, and journal submission pipelines read 300 DPI.
 */
function injectPng300DpiMetadata(pngBytes: Uint8Array): Uint8Array {
  // PNG signature (8 bytes) + IHDR chunk (4 len + 4 type + 13 data + 4 crc = 25 bytes) => offset 33
  const ihdrEnd = 33;
  if (pngBytes.length < ihdrEnd) return pngBytes;

  // pHYs chunk: 4 len (9) + 4 type ('pHYs') + 9 data + 4 crc = 21 bytes
  const phys = new Uint8Array(21);
  const view = new DataView(phys.buffer);
  view.setUint32(0, 9, false); // payload length = 9
  phys[4] = 0x70; // 'p'
  phys[5] = 0x48; // 'H'
  phys[6] = 0x59; // 'Y'
  phys[7] = 0x73; // 's'
  view.setUint32(8, PIXELS_PER_METER_300_DPI, false); // X pixels per meter
  view.setUint32(12, PIXELS_PER_METER_300_DPI, false); // Y pixels per meter
  phys[16] = 1; // unit specifier: meters
  const checksum = crc32(phys.subarray(4, 17));
  view.setUint32(17, checksum, false);

  const out = new Uint8Array(pngBytes.length + phys.length);
  out.set(pngBytes.subarray(0, ihdrEnd), 0);
  out.set(phys, ihdrEnd);
  out.set(pngBytes.subarray(ihdrEnd), ihdrEnd + phys.length);
  return out;
}

function resolveCssVariablesInSvg(svgEl: SVGSVGElement): { serialized: string; width: number; height: number } {
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  const computedRoot = window.getComputedStyle(svgEl);

  const varDefaults: Record<string, string> = {
    '--chart-primary': EDITORIAL_COLORS.prussianBlue,
    '--chart-secondary': EDITORIAL_COLORS.emeraldTeal,
    '--chart-accent': EDITORIAL_COLORS.burnishedGold,
    '--chart-terracotta': EDITORIAL_COLORS.terracotta,
    '--chart-danger': EDITORIAL_COLORS.imperialClaret,
    '--chart-plum': EDITORIAL_COLORS.velvetPlum,
    '--chart-band': EDITORIAL_COLORS.prussianBand,
    '--chart-muted': EDITORIAL_COLORS.subtitleSlate,
  };

  const resolved: Record<string, string> = {};
  for (const [v, fallback] of Object.entries(varDefaults)) {
    resolved[v] = computedRoot.getPropertyValue(v).trim() || fallback;
  }

  const vb = svgEl.getAttribute('viewBox')?.split(/\s+/).map(Number) ?? [0, 0, 760, 420];
  const width = vb[2] || 760;
  const height = vb[3] || 420;
  const hasEditorialChrome = svgEl.getAttribute('data-editorial-chrome') === 'true';

  let exportRoot: SVGSVGElement;
  let totalH = height;

  if (hasEditorialChrome) {
    // Figure already contains complete Publication header, hairline, and bottom micro-footer
    clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    clone.setAttribute('viewBox', `0 0 ${width} ${height}`);
    clone.setAttribute('width', String(width));
    clone.setAttribute('height', String(height));
    exportRoot = clone;
  } else {
    // Wrap legacy SVG with full Publication chrome
    const padTop = 76;
    const footerH = 30;
    totalH = height + padTop + footerH;
    const wrapper = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    wrapper.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    wrapper.setAttribute('viewBox', `0 0 ${width} ${totalH}`);
    wrapper.setAttribute('width', String(width));
    wrapper.setAttribute('height', String(totalH));

    const bg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    bg.setAttribute('x', '0');
    bg.setAttribute('y', '0');
    bg.setAttribute('width', String(width));
    bg.setAttribute('height', String(totalH));
    bg.setAttribute('fill', '#ffffff');
    wrapper.appendChild(bg);

    const kickerEl = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    kickerEl.setAttribute('x', '24');
    kickerEl.setAttribute('y', '20');
    kickerEl.setAttribute('font-family', EDITORIAL_FONTS.sans);
    kickerEl.setAttribute('font-size', '8.8');
    kickerEl.setAttribute('font-weight', '700');
    kickerEl.setAttribute('letter-spacing', '1.3');
    kickerEl.setAttribute('fill', EDITORIAL_COLORS.kickerGold);
    kickerEl.textContent = 'PANELDML  ·  MONOGRAPH FIGURE';
    wrapper.appendChild(kickerEl);

    const titleText = svgEl.getAttribute('data-export-title') || 'paneldml Publication Figure';
    const titleEl = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    titleEl.setAttribute('x', '24');
    titleEl.setAttribute('y', '42');
    titleEl.setAttribute('font-family', EDITORIAL_FONTS.serif);
    titleEl.setAttribute('font-size', '17');
    titleEl.setAttribute('font-weight', '700');
    titleEl.setAttribute('fill', EDITORIAL_COLORS.obsidian);
    titleEl.textContent = titleText;
    wrapper.appendChild(titleEl);

    const goldLine = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    goldLine.setAttribute('x1', '24');
    goldLine.setAttribute('y1', '50');
    goldLine.setAttribute('x2', String(width - 24));
    goldLine.setAttribute('y2', '50');
    goldLine.setAttribute('stroke', EDITORIAL_COLORS.hairlineGold);
    goldLine.setAttribute('stroke-width', '0.85');
    goldLine.setAttribute('stroke-opacity', '0.65');
    wrapper.appendChild(goldLine);

    const innerGroup = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    innerGroup.setAttribute('transform', `translate(0, ${padTop})`);
    while (clone.firstChild) {
      innerGroup.appendChild(clone.firstChild);
    }
    wrapper.appendChild(innerGroup);

    const divider = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    divider.setAttribute('x1', '24');
    divider.setAttribute('y1', String(totalH - footerH + 4));
    divider.setAttribute('x2', String(width - 24));
    divider.setAttribute('y2', String(totalH - footerH + 4));
    divider.setAttribute('stroke', EDITORIAL_COLORS.border);
    divider.setAttribute('stroke-width', '0.75');
    wrapper.appendChild(divider);

    const foot = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    foot.setAttribute('x', '24');
    foot.setAttribute('y', String(totalH - 10));
    foot.setAttribute('font-family', EDITORIAL_FONTS.sans);
    foot.setAttribute('font-size', '7.8');
    foot.setAttribute('fill', EDITORIAL_COLORS.footerSlate);
    foot.textContent = CITATION_WATERMARK;
    wrapper.appendChild(foot);

    const footRight = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    footRight.setAttribute('x', String(width - 24));
    footRight.setAttribute('y', String(totalH - 10));
    footRight.setAttribute('text-anchor', 'end');
    footRight.setAttribute('font-family', EDITORIAL_FONTS.sans);
    footRight.setAttribute('font-size', '7.8');
    footRight.setAttribute('fill', EDITORIAL_COLORS.footerSlate);
    footRight.textContent = 'Rust faer core · Monograph Plate';
    wrapper.appendChild(footRight);

    exportRoot = wrapper;
  }

  let serialized = new XMLSerializer().serializeToString(exportRoot);
  for (const [varName, hex] of Object.entries(resolved)) {
    serialized = serialized.replaceAll(`var(${varName})`, hex);
  }
  // Inline any Tailwind utility classes so standalone SVG/PNG viewers render identically
  serialized = serialized
    .replaceAll('class="fill-slate-500 font-mono text-[10px]"', 'fill="#64748b" font-family="IBM Plex Mono, monospace" font-size="10"')
    .replaceAll('class="fill-slate-500 font-mono text-[9px]"', 'fill="#64748b" font-family="IBM Plex Mono, monospace" font-size="9"')
    .replaceAll('class="fill-slate-500 font-mono text-[8px]"', 'fill="#64748b" font-family="IBM Plex Mono, monospace" font-size="8"')
    .replaceAll('class="fill-slate-600 text-[11px] font-medium"', 'fill="#475569" font-family="Segoe UI, Public Sans, sans-serif" font-size="11" font-weight="500"')
    .replaceAll('class="fill-slate-600 text-[10px] font-medium"', 'fill="#475569" font-family="Segoe UI, Public Sans, sans-serif" font-size="10" font-weight="500"')
    .replaceAll('class="font-mono text-[10px] font-bold fill-slate-900"', 'fill="#0f172a" font-family="IBM Plex Mono, monospace" font-size="10" font-weight="700"')
    .replaceAll('class="font-mono text-[10px] font-semibold"', 'font-family="IBM Plex Mono, monospace" font-size="10" font-weight="600"');

  return { serialized, width, height: totalH };
}

export function exportSvgWithWatermark(svgEl: SVGSVGElement | null, filename: string): void {
  if (!svgEl) return;
  const { serialized } = resolveCssVariablesInSvg(svgEl);
  const blob = new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename.endsWith('.svg') ? filename : `${filename}.svg`;
  a.click();
  URL.revokeObjectURL(url);
}

/**
 * Renders any SVG figure onto a pure-white canvas at exact 300 DPI (3.125x raster scale)
 * and injects the PNG pHYs 300 DPI header metadata chunk prior to download.
 */
export function exportPngWithWatermark(svgEl: SVGSVGElement | null, filename: string): void {
  if (!svgEl) return;
  const { serialized, width, height } = resolveCssVariablesInSvg(svgEl);
  const svgBlob = new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(svgBlob);
  const img = new window.Image();
  img.onload = () => {
    const targetW = Math.round(width * SCALE_300_DPI);
    const targetH = Math.round(height * SCALE_300_DPI);
    const canvas = document.createElement('canvas');
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, targetW, targetH);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, targetW, targetH);

      canvas.toBlob((rawBlob) => {
        if (!rawBlob) return;
        rawBlob.arrayBuffer().then((buf) => {
          const withDpi = injectPng300DpiMetadata(new Uint8Array(buf));
          const dpiBlob = new Blob([withDpi.buffer as ArrayBuffer], { type: 'image/png' });
          const pngUrl = URL.createObjectURL(dpiBlob);
          const a = document.createElement('a');
          a.href = pngUrl;
          const cleanName = filename.endsWith('.png')
            ? filename
            : `${filename}.png`;
          a.download = cleanName;
          a.click();
          URL.revokeObjectURL(pngUrl);
        });
      }, 'image/png');
    }
    URL.revokeObjectURL(url);
  };
  img.src = url;
}

export function buildEmbedIframeSnippet(sectionHash: string, title: string): string {
  const origin =
    typeof window !== 'undefined' ? window.location.origin + window.location.pathname : 'https://paneldml.org/';
  return `<iframe\n  src="${origin}#${sectionHash}"\n  title="${title} — paneldml Interactive Workbench"\n  width="100%"\n  height="680"\n  style="border:1px solid #d6d3cb;border-radius:8px;background:#ffffff;"\n  loading="lazy"\n></iframe>`;
}

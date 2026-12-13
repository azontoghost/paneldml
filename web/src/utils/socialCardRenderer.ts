// Pure HTML5 Canvas 1200x630 Social Share Card Renderer (X / Bluesky / LinkedIn / GitHub)

export interface CoverageCardRow {
  dgp: string;
  naive: number;
  paneldml: number;
}

export interface RefereeScorecardPayload {
  score: number;
  total: number;
  verdict: string;
  elapsedLabel: string;
  results: { tag: string; passed: boolean }[];
}

function triggerPngDownload(canvas: HTMLCanvasElement, filename: string) {
  const url = canvas.toDataURL('image/png');
  const a = document.createElement('a');
  a.href = url;
  a.download = filename.endsWith('.png') ? filename : `${filename}.png`;
  a.click();
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

export function downloadCoverageSocialCardPng(
  rows: CoverageCardRow[],
  theme: 'dark' | 'cream' = 'dark',
  shareUrl?: string
) {
  const W = 1200;
  const H = 630;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const isDark = theme === 'dark';
  const bg = isDark ? '#0f0f0f' : '#e8e3dc';
  const panel = isDark ? '#161618' : '#f4f0e9';
  const border = isDark ? '#2a2a2f' : '#cbc2b5';
  const ink = isDark ? '#f4f2ee' : '#171614';
  const muted = isDark ? '#9a968f' : '#655f57';
  const accent = isDark ? '#e53935' : '#b91c1c';
  const validCol = isDark ? '#34d399' : '#115e4b';
  const panelBar = isDark ? '#38bdf8' : '#1d4e89';

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  // Outer editorial frame
  drawRoundedRect(ctx, 36, 32, W - 72, H - 64, 12);
  ctx.fillStyle = panel;
  ctx.fill();
  ctx.strokeStyle = border;
  ctx.lineWidth = 2;
  ctx.stroke();

  // Top crimson hairline accent
  ctx.fillStyle = accent;
  ctx.fillRect(36, 32, W - 72, 5);

  // Kicker & Brand
  ctx.fillStyle = accent;
  ctx.font = '600 16px "IBM Plex Mono", monospace';
  ctx.fillText('PANELDML  ·  PANEL-NATIVE DOUBLE MACHINE LEARNING', 74, 82);

  ctx.fillStyle = muted;
  ctx.textAlign = 'right';
  ctx.font = '500 15px "IBM Plex Mono", monospace';
  ctx.fillText('Python · R · Stata · Pure-Rust faer Core', W - 74, 82);
  ctx.textAlign = 'left';

  // Headline
  ctx.fillStyle = ink;
  ctx.font = '700 36px "Playfair Display", Georgia, serif';
  ctx.fillText('Why Standard i.i.d. DML Fails on Panel Data', 74, 134);

  ctx.fillStyle = muted;
  ctx.font = '400 18px "Public Sans", sans-serif';
  ctx.fillText(
    'Empirical 95% confidence interval coverage across 5 canonical panel DGPs (Nominal Target = 95.0%)',
    74,
    168
  );

  // Legend
  ctx.fillStyle = accent;
  ctx.fillRect(74, 192, 16, 12);
  ctx.fillStyle = ink;
  ctx.font = '600 15px "Public Sans", sans-serif';
  ctx.fillText('Naive i.i.d. DML (HC1 / Leakage)', 98, 203);

  ctx.fillStyle = panelBar;
  ctx.fillRect(380, 192, 16, 12);
  ctx.fillStyle = ink;
  ctx.fillText('paneldml (Fold-Isolated FE + 2-Way CGM / Wild Boot)', 404, 203);

  // Chart area
  const chartX = 330;
  const chartW = 760;
  const topY = 232;
  const rowGap = 62;

  // Vertical reference gridlines
  [0, 25, 50, 75, 95, 100].forEach((pct) => {
    const x = chartX + (pct / 100) * chartW;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x, topY - 8);
    ctx.lineTo(x, topY + rows.length * rowGap - 10);
    if (pct === 95) {
      ctx.strokeStyle = validCol;
      ctx.lineWidth = 2.5;
      ctx.setLineDash([7, 5]);
    } else {
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
    }
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = pct === 95 ? validCol : muted;
    ctx.font = pct === 95 ? '700 13px "IBM Plex Mono", monospace' : '500 13px "IBM Plex Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(`${pct}%`, x, topY + rows.length * rowGap + 12);
  });
  ctx.textAlign = 'left';

  rows.forEach((row, idx) => {
    const y = topY + idx * rowGap;
    ctx.fillStyle = ink;
    ctx.font = '600 16px "Public Sans", sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(row.dgp, chartX - 18, y + 26);
    ctx.textAlign = 'left';

    const wNaive = (Math.min(100, Math.max(0, row.naive)) / 100) * chartW;
    const wPanel = (Math.min(100, Math.max(0, row.paneldml)) / 100) * chartW;

    // Naive bar
    drawRoundedRect(ctx, chartX, y + 2, wNaive, 17, 3);
    ctx.fillStyle = accent;
    ctx.fill();
    ctx.fillStyle = accent;
    ctx.font = '700 14px "IBM Plex Mono", monospace';
    ctx.fillText(`${row.naive.toFixed(1)}%`, chartX + wNaive + 10, y + 15);

    // paneldml bar
    drawRoundedRect(ctx, chartX, y + 23, wPanel, 17, 3);
    ctx.fillStyle = panelBar;
    ctx.fill();
    ctx.fillStyle = isDark ? '#e4e1db' : '#171614';
    ctx.font = '700 14px "IBM Plex Mono", monospace';
    ctx.fillText(`${row.paneldml.toFixed(1)}%`, chartX + wPanel + 10, y + 36);
  });

  // Footer
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(74, H - 72);
  ctx.lineTo(W - 74, H - 72);
  ctx.stroke();

  ctx.fillStyle = muted;
  ctx.font = '500 14px "IBM Plex Mono", monospace';
  ctx.fillText('github.com/azontoghost/paneldml  ·  Bit-parity < 1e-10 across Py / R / Stata', 74, H - 46);

  if (shareUrl) {
    ctx.textAlign = 'right';
    const compact = shareUrl.replace(/^https?:\/\//, '').slice(0, 48);
    ctx.fillText(compact, W - 74, H - 46);
    ctx.textAlign = 'left';
  }

  triggerPngDownload(canvas, `paneldml-social-coverage-card-${theme}.png`);
}

export function downloadRefereeScorecardPng(
  payload: RefereeScorecardPayload,
  theme: 'dark' | 'cream' = 'dark'
) {
  const W = 1200;
  const H = 630;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const isDark = theme === 'dark';
  const bg = isDark ? '#0f0f0f' : '#e8e3dc';
  const panel = isDark ? '#161618' : '#f4f0e9';
  const border = isDark ? '#2a2a2f' : '#cbc2b5';
  const ink = isDark ? '#f4f2ee' : '#171614';
  const muted = isDark ? '#9a968f' : '#655f57';
  const accent = isDark ? '#e53935' : '#b91c1c';
  const positive = isDark ? '#34d399' : '#115e4b';

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  drawRoundedRect(ctx, 40, 36, W - 80, H - 72, 12);
  ctx.fillStyle = panel;
  ctx.fill();
  ctx.strokeStyle = border;
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = accent;
  ctx.fillRect(40, 36, W - 80, 5);

  ctx.fillStyle = accent;
  ctx.font = '600 16px "IBM Plex Mono", monospace';
  ctx.fillText('PANELDML  ·  60-SECOND JSS REFEREE STRESS-TEST', 84, 92);

  ctx.fillStyle = muted;
  ctx.textAlign = 'right';
  ctx.font = '500 16px "IBM Plex Mono", monospace';
  ctx.fillText(`Completion: ${payload.elapsedLabel}`, W - 84, 92);
  ctx.textAlign = 'left';

  ctx.fillStyle = ink;
  ctx.font = '700 44px "Playfair Display", Georgia, serif';
  ctx.fillText(`Score: ${payload.score} / ${payload.total}`, 84, 162);

  ctx.fillStyle = payload.score === payload.total ? positive : accent;
  ctx.font = '600 22px "Public Sans", sans-serif';
  ctx.fillText(payload.verdict, 84, 202);

  // 5 Case Audit Rows
  payload.results.forEach((item, idx) => {
    const y = 248 + idx * 58;
    drawRoundedRect(ctx, 84, y, W - 168, 44, 6);
    ctx.fillStyle = isDark ? '#1c1c1f' : '#ede8df';
    ctx.fill();
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = item.passed ? positive : accent;
    ctx.font = '700 15px "IBM Plex Mono", monospace';
    ctx.fillText(item.passed ? 'PASS' : 'MISS', 108, y + 27);

    ctx.fillStyle = ink;
    ctx.font = '600 17px "Public Sans", sans-serif';
    ctx.fillText(item.tag, 186, y + 27);
  });

  ctx.fillStyle = muted;
  ctx.font = '500 15px "IBM Plex Mono", monospace';
  ctx.fillText(
    'Can you catch all 5 panel DML identification & inference traps?  ·  github.com/azontoghost/paneldml',
    84,
    H - 54
  );

  triggerPngDownload(canvas, `paneldml-referee-scorecard-${payload.score}of${payload.total}.png`);
}

export interface PanelAuditCardPayload {
  datasetLabel: string;
  nObs: number;
  nUnits: number;
  nTimes: number;
  balancedPct: number;
  ar1Rho: number;
  timeShockIcc: number;
  seInflation: number;
  rvPct: number;
  specSignificantCount: number;
  specTotalCount: number;
  recommendation: string;
}

export function downloadPanelAuditCardPng(
  payload: PanelAuditCardPayload,
  theme: 'dark' | 'cream' = 'dark'
) {
  const W = 1200;
  const H = 630;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const isDark = theme === 'dark';
  const bg = isDark ? '#0f0f0f' : '#e8e3dc';
  const panel = isDark ? '#161618' : '#f4f0e9';
  const card = isDark ? '#1c1c1f' : '#ede8df';
  const border = isDark ? '#2a2a2f' : '#cbc2b5';
  const ink = isDark ? '#f4f2ee' : '#171614';
  const muted = isDark ? '#9a968f' : '#655f57';
  const accent = isDark ? '#e53935' : '#b91c1c';
  const positive = isDark ? '#34d399' : '#115e4b';

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  drawRoundedRect(ctx, 36, 32, W - 72, H - 64, 12);
  ctx.fillStyle = panel;
  ctx.fill();
  ctx.strokeStyle = border;
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = accent;
  ctx.fillRect(36, 32, W - 72, 5);

  ctx.fillStyle = accent;
  ctx.font = '600 15px "IBM Plex Mono", monospace';
  ctx.fillText('PANELDML  ·  ZERO-DATA-LEAKAGE PANEL DEPENDENCE AUDIT', 76, 82);

  ctx.fillStyle = positive;
  ctx.textAlign = 'right';
  ctx.font = '600 14px "IBM Plex Mono", monospace';
  ctx.fillText('CLIENT-SIDE ONLY · NO RAW ROWS EXPORTED', W - 76, 82);
  ctx.textAlign = 'left';

  ctx.fillStyle = ink;
  ctx.font = '700 36px "Playfair Display", Georgia, serif';
  const cleanTitle = payload.datasetLabel.slice(0, 46);
  ctx.fillText(cleanTitle, 76, 138);

  ctx.fillStyle = muted;
  ctx.font = '500 17px "IBM Plex Mono", monospace';
  ctx.fillText(
    `N = ${payload.nUnits.toLocaleString()} units  ·  T = ${payload.nTimes} periods  ·  ${payload.nObs.toLocaleString()} obs  ·  ${payload.balancedPct.toFixed(1)}% balanced`,
    76,
    174
  );

  // 4 Key Metric Tiles
  const tiles = [
    {
      k: '2-WAY CGM / HC1 SE RATIO',
      v: `${payload.seInflation.toFixed(2)}×`,
      sub: payload.seInflation > 1.25 ? 'Naive HC1 understates SE' : 'Low cluster inflation',
      highlight: payload.seInflation > 1.25,
    },
    {
      k: 'RESIDUAL AR(1) ρ₁',
      v: `${payload.ar1Rho >= 0 ? '+' : ''}${payload.ar1Rho.toFixed(2)}`,
      sub: Math.abs(payload.ar1Rho) > 0.25 ? 'Serial embargo needed' : 'Mild persistence',
      highlight: Math.abs(payload.ar1Rho) > 0.25,
    },
    {
      k: 'OVB ROBUSTNESS VALUE',
      v: `${payload.rvPct.toFixed(1)}%`,
      sub: 'Confounding needed to kill θ̂',
      highlight: false,
    },
    {
      k: 'MULTIVERSE STABILITY',
      v: `${payload.specSignificantCount} / ${payload.specTotalCount}`,
      sub: 'Specs sig. at 95% (3 FE × 2 CV × 3 VCE)',
      highlight: false,
    },
  ];

  const tileW = 248;
  const tileH = 152;
  const gap = 20;
  tiles.forEach((t, i) => {
    const x = 76 + i * (tileW + gap);
    const y = 212;
    drawRoundedRect(ctx, x, y, tileW, tileH, 8);
    ctx.fillStyle = card;
    ctx.fill();
    ctx.strokeStyle = t.highlight ? accent : border;
    ctx.lineWidth = t.highlight ? 2 : 1;
    ctx.stroke();

    ctx.fillStyle = muted;
    ctx.font = '600 12px "IBM Plex Mono", monospace';
    ctx.fillText(t.k, x + 18, y + 34);

    ctx.fillStyle = t.highlight ? accent : ink;
    ctx.font = '700 40px "IBM Plex Mono", monospace';
    ctx.fillText(t.v, x + 18, y + 96);

    ctx.fillStyle = muted;
    ctx.font = '400 13px "Public Sans", sans-serif';
    ctx.fillText(t.sub, x + 18, y + 130);
  });

  // Recommendation bar
  drawRoundedRect(ctx, 76, 398, W - 152, 108, 8);
  ctx.fillStyle = card;
  ctx.fill();
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.fillStyle = accent;
  ctx.font = '600 13px "IBM Plex Mono", monospace';
  ctx.fillText('AUTOMATED ECONOMETRIC SPECIFICATION DIAGNOSIS', 100, 430);

  ctx.fillStyle = ink;
  ctx.font = '500 18px "Public Sans", sans-serif';
  const rec = payload.recommendation.length > 96 ? `${payload.recommendation.slice(0, 93)}...` : payload.recommendation;
  ctx.fillText(rec, 100, 466);

  ctx.fillStyle = muted;
  ctx.font = '500 14px "IBM Plex Mono", monospace';
  ctx.fillText(
    `Time-Shock ICC: ${(payload.timeShockIcc * 100).toFixed(1)}%  ·  github.com/azontoghost/paneldml  ·  Fold-Isolated Panel DML`,
    76,
    H - 52
  );

  triggerPngDownload(canvas, 'paneldml-my-panel-audit-1200x630.png');
}

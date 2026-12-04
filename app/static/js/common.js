/* Shared helpers: theme, toasts, API calls and a small dependency-free canvas chart. */

// ------------------------------------------------------------------ theme toggle
(function () {
  const saved = localStorage.getItem('gaitbeat-theme');
  if (saved) document.documentElement.dataset.theme = saved;
  document.getElementById('themeToggle')?.addEventListener('click', () => {
    const dark = getComputedStyle(document.documentElement).getPropertyValue('color-scheme').trim() === 'dark';
    const next = dark ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('gaitbeat-theme', next);
    document.dispatchEvent(new Event('themechange'));
  });
})();

const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const $ = (sel) => document.querySelector(sel);
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '–' : Number(v).toFixed(d);

function toast(msg, isError = false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = 'toast show' + (isError ? ' error' : '');
  clearTimeout(el._t);
  el._t = setTimeout(() => { el.className = 'toast'; }, 4200);
}

async function api(url, options = {}) {
  const res = await fetch(url, options);
  let data;
  try { data = await res.json(); } catch { data = {}; }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}

// ------------------------------------------------------------------ chart
function niceTicks(min, max, count = 5) {
  const span = max - min || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const r = raw / mag;
  const step = (r >= 7.5 ? 10 : r >= 3.5 ? 5 : r >= 1.5 ? 2 : 1) * mag;
  const ticks = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

/**
 * Draw a line / area / bar chart into `el`.
 * opts: { series:[{label, color:'--series-1', data:[...] }], type:'line'|'area'|'bar',
 *         x0, dx, xUnit, yMin, yMax, yFormat, xFormat, refLine:{y,label}, directLabels }
 * One y-axis only. Hover shows a crosshair (lines) or highlights the bar, with a tooltip.
 */
function drawChart(el, opts) {
  el.innerHTML = '';
  const canvas = document.createElement('canvas');
  const tip = document.createElement('div');
  tip.className = 'tooltip';
  tip.hidden = true;
  el.append(canvas, tip);
  const ctx = canvas.getContext('2d');

  const type = opts.type || 'line';
  const n = Math.max(...opts.series.map((s) => s.data.length));
  const x0 = opts.x0 || 0, dx = opts.dx || 1;
  const xFmt = opts.xFormat || ((x) => fmt(x, 1) + (opts.xUnit || ''));
  const yFmt = opts.yFormat || ((y) => fmt(y, 2));
  const all = opts.series.flatMap((s) => s.data).filter(Number.isFinite);
  let yMin = opts.yMin ?? Math.min(0, ...all);
  let yMax = opts.yMax ?? Math.max(...all) * 1.05;
  if (yMax === yMin) yMax = yMin + 1;
  const yTicks = niceTicks(yMin, yMax, opts.yTickCount || 4);
  if (opts.yMax === undefined) yMax = Math.max(yMax, yTicks[yTicks.length - 1]);
  let hover = null;

  const xAt = (i, g) => type === 'bar'
    ? g.l + (i + 0.5) * (g.w / n)
    : g.l + (n > 1 ? (i / (n - 1)) * g.w : g.w / 2);
  const yAt = (v, g) => g.t + g.h - ((v - yMin) / (yMax - yMin)) * g.h;

  function render() {
    const W = el.clientWidth, H = el.clientHeight, dpr = window.devicePixelRatio || 1;
    if (!W || !H) return;
    canvas.width = W * dpr; canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const g = { l: 46, r: opts.directLabels ? 84 : 12, t: 10, b: 26 };
    g.w = W - g.l - g.r; g.h = H - g.t - g.b;
    const textC = cssVar('--text-secondary'), gridC = cssVar('--grid'), surface = cssVar('--surface-1');
    ctx.font = '11px system-ui, sans-serif';

    // grid + y labels (solid hairlines, recessive)
    ctx.strokeStyle = gridC; ctx.lineWidth = 1; ctx.fillStyle = textC; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    yTicks.forEach((v) => {
      const y = Math.round(yAt(v, g)) + 0.5;
      ctx.beginPath(); ctx.moveTo(g.l, y); ctx.lineTo(g.l + g.w, y); ctx.stroke();
      ctx.fillText(yFmt(v), g.l - 8, y);
    });
    // x labels
    const xMax = x0 + (n - 1) * dx;
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    niceTicks(x0, xMax, Math.max(2, Math.floor(g.w / 90))).forEach((xv) => {
      const i = (xv - x0) / dx;
      if (i < -0.01 || i > n - 0.99) return;
      ctx.fillText(xFmt(xv), xAt(i, g), g.t + g.h + 8);
    });

    // marks
    opts.series.forEach((s) => {
      const color = cssVar(s.color);
      if (type === 'bar') {
        const bw = Math.max(1, g.w / n - 2);                  // 2px surface gap between bars
        s.data.forEach((v, i) => {
          const x = xAt(i, g) - bw / 2, y = yAt(v, g), y0 = yAt(yMin, g);
          ctx.fillStyle = color;
          ctx.globalAlpha = hover === null || hover === i ? 1 : 0.45;
          ctx.beginPath();
          ctx.roundRect(x, y, bw, Math.max(0, y0 - y), [Math.min(4, bw / 2), Math.min(4, bw / 2), 0, 0]);
          ctx.fill();
        });
        ctx.globalAlpha = 1;
        return;
      }
      ctx.beginPath();
      s.data.forEach((v, i) => (i ? ctx.lineTo(xAt(i, g), yAt(v, g)) : ctx.moveTo(xAt(i, g), yAt(v, g))));
      if (type === 'area') {
        ctx.save();
        ctx.lineTo(xAt(s.data.length - 1, g), yAt(yMin, g)); ctx.lineTo(xAt(0, g), yAt(yMin, g)); ctx.closePath();
        ctx.fillStyle = color; ctx.globalAlpha = 0.22; ctx.fill(); ctx.restore();
        ctx.beginPath();
        s.data.forEach((v, i) => (i ? ctx.lineTo(xAt(i, g), yAt(v, g)) : ctx.moveTo(xAt(i, g), yAt(v, g))));
      }
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.stroke();
    });

    // reference line on top of the marks (solid, labelled on a surface chip)
    if (opts.refLine) {
      const y = Math.round(yAt(opts.refLine.y, g)) + 0.5;
      ctx.strokeStyle = cssVar('--text-primary'); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(g.l, y); ctx.lineTo(g.l + g.w, y); ctx.stroke();
      ctx.font = '11px system-ui, sans-serif';
      const tw = ctx.measureText(opts.refLine.label).width;
      ctx.fillStyle = surface; ctx.fillRect(g.l + g.w - tw - 8, y - 17, tw + 8, 15);
      ctx.fillStyle = cssVar('--text-primary'); ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
      ctx.fillText(opts.refLine.label, g.l + g.w - 4, y - 4);
    }

    // selective direct labels at the line ends (text ink, colored marker carries identity)
    if (opts.directLabels && type !== 'bar') {
      const labels = opts.series.map((s) => ({ s, y: yAt(s.data[s.data.length - 1], g) })).sort((a, b) => a.y - b.y);
      for (let i = 1; i < labels.length; i++) if (labels[i].y - labels[i - 1].y < 15) labels[i].y = labels[i - 1].y + 15;
      ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.font = '12px system-ui, sans-serif';
      labels.forEach(({ s, y }) => {
        ctx.fillStyle = cssVar(s.color); ctx.fillRect(g.l + g.w + 8, y - 1.5, 10, 3);
        ctx.fillStyle = cssVar('--text-primary'); ctx.fillText(s.label, g.l + g.w + 22, y);
      });
    }

    // hover layer
    if (hover !== null && type !== 'bar') {
      const x = Math.round(xAt(hover, g)) + 0.5;
      ctx.strokeStyle = cssVar('--text-secondary'); ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, g.t); ctx.lineTo(x, g.t + g.h); ctx.stroke();
      opts.series.forEach((s) => {
        const v = s.data[hover];
        if (!Number.isFinite(v)) return;
        ctx.beginPath(); ctx.arc(x, yAt(v, g), 4.5, 0, 2 * Math.PI);
        ctx.fillStyle = cssVar(s.color); ctx.fill();
        ctx.lineWidth = 2; ctx.strokeStyle = surface; ctx.stroke();      // 2px surface ring
      });
    }
    canvas._g = g;
  }

  canvas.addEventListener('mousemove', (e) => {
    const g = canvas._g; if (!g) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (mx < g.l - 4 || mx > g.l + g.w + 4) { hover = null; tip.hidden = true; render(); return; }
    const i = type === 'bar'
      ? Math.floor(((mx - g.l) / g.w) * n)
      : Math.round(((mx - g.l) / g.w) * (n - 1));
    hover = Math.max(0, Math.min(n - 1, i));
    render();
    const rows = opts.series.map((s) =>
      `<div><i style="background:${cssVar(s.color)}"></i>${s.label}: <strong>${yFmt(s.data[hover])}</strong></div>`).join('');
    tip.innerHTML = `<div class="muted">${(opts.tooltipX || xFmt)(x0 + hover * dx, hover)}</div>${rows}`;
    tip.hidden = false;
    const tx = mx + 14 + tip.offsetWidth > rect.width ? mx - tip.offsetWidth - 14 : mx + 14;
    tip.style.left = `${tx}px`;
    tip.style.top = `${Math.max(0, e.clientY - rect.top - tip.offsetHeight - 8)}px`;
  });
  canvas.addEventListener('mouseleave', () => { hover = null; tip.hidden = true; render(); });
  new ResizeObserver(render).observe(el);
  document.addEventListener('themechange', render);
  render();
}

function legendHTML(series) {
  return series.map((s) => `<span><i style="background:${cssVar(s.color)}"></i>${s.label}</span>`).join('');
}

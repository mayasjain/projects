// Two neck controllers following the same walking visitor, seen through the same camera
// (12.7 readings/s, 0.21 s old, noisy). "Ease" restarts a minimum-jerk move from standstill on
// every reading (the first version). "Quintic" re-plans from the current position, speed and
// acceleration and aims through an alpha-beta filter (the final version).
const W = 820, H = 300, PAD = { l: 44, r: 12, t: 16, b: 26 };
const DT = 0.002, DUR = 7, HZ = 12.7, DELAY = 0.21, NOISE = 0.5;

function quintic(p0, v0, a0, p1, v1, T) {
  const h = p1 - p0, T2 = T * T;
  const c = [p0, v0, a0 / 2, (20 * h - (8 * v1 + 12 * v0) * T - 3 * a0 * T2) / (2 * T2 * T),
    (-30 * h + (14 * v1 + 16 * v0) * T + 3 * a0 * T2) / (2 * T2 * T2), (12 * h - 6 * (v1 + v0) * T - a0 * T2) / (2 * T2 * T2 * T)];
  return (t) => {
    if (t >= T) return [p1 + v1 * (t - T), v1, 0];
    return [c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5])))),
      c[1] + t * (2 * c[2] + t * (3 * c[3] + t * (4 * c[4] + t * 5 * c[5]))),
      2 * c[2] + t * (6 * c[3] + t * (12 * c[4] + t * 20 * c[5]))];
  };
}
const turnTime = (d) => Math.max(0.45, Math.sqrt(5.77 * Math.abs(d) / 1200), 1.875 * Math.abs(d) / 300);
const gauss = () => (Math.random() + Math.random() + Math.random() - 1.5) * 1.41;

function simulate(seed) {
  const a = 18 + 10 * seed, f = 0.7 + 0.4 * seed, jump = (seed > 0.5 ? 1 : -1) * (10 + 8 * seed);
  const person = (t) => a * Math.sin(f * t) + (t > 3.6 ? jump : 0) - 6;
  const run = (mode) => {
    let plan = quintic(0, 0, 0, 0, 0, 0.001), t0 = 0, next = 0.3;
    let est = null, rate = 0, lastSeen = 0, aim = 0;
    const hist = [], out = [];
    for (let t = 0; t <= DUR; t += DT) {
      const [p, v, acc] = plan(t - t0);  // eslint-disable-line no-unused-vars
      hist.push([t, p]);
      if (t >= next) {
        next += 1 / HZ;
        const shot = t - DELAY;
        const neckThen = hist.findLast((h) => h[0] <= shot)?.[1] ?? 0;
        const bearing = neckThen + (person(shot) - neckThen) + NOISE * gauss();
        if (mode === 'ease') {
          plan = quintic(p, 0, 0, bearing, 0, turnTime(bearing - p)); t0 = t;   // from standstill, every time
        } else {
          const el = t - lastSeen;
          if (est === null || Math.abs(bearing - (est + rate * el)) > 6) { est = bearing; rate = 0; }
          else { const pred = est + rate * el, miss = bearing - pred; est = pred + 0.35 * miss; rate += 0.06 * miss / el; }
          lastSeen = t;
          const target = est + rate * (DELAY + 0.15);
          if (Math.abs(target - aim) > 1.5) {
            const T = turnTime(target - p);
            plan = quintic(p, v, acc, target + rate * T, rate, T); t0 = t; aim = target;
          }
        }
      }
      out.push([t, p, 0]);
    }
    // acceleration as the servo would feel it: from the commanded position itself, over 20 ms,
    // so a velocity that snaps to zero on a re-plan shows up as the spike it is
    const k = Math.round(0.01 / DT);
    for (let i = k; i < out.length - k; i++) {
      const vA = (out[i][1] - out[i - k][1]) / (k * DT), vB = (out[i + k][1] - out[i][1]) / (k * DT);
      out[i][2] = (vB - vA) / (k * DT);
    }
    return out;
  };
  const truth = [];
  for (let t = 0; t <= DUR; t += 0.02) truth.push([t, person(t)]);
  return { truth, ease: run('ease'), quintic: run('quintic') };
}

export function mountChart(el) {
  const canvas = el.querySelector('canvas'), ctx = canvas.getContext('2d');
  const css = getComputedStyle(document.documentElement);
  const C = { ink: css.getPropertyValue('--ink').trim() || '#f5f5f7', faint: css.getPropertyValue('--faint').trim() || '#82828b',
    line: css.getPropertyValue('--line').trim(), accent: css.getPropertyValue('--accent').trim() || '#ff5b2e', old: '#8a8f99' };
  const peakEl = { ease: el.querySelector('[data-peak="ease"]'), quintic: el.querySelector('[data-peak="quintic"]') };
  const draw = (sim) => {
    const dpr = Math.min(devicePixelRatio, 2), w = canvas.clientWidth || W, h = canvas.clientHeight || H;
    canvas.width = w * dpr; canvas.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '11px "DM Mono", ui-monospace, monospace';
    const panels = [{ y0: PAD.t, y1: h * 0.56, key: 1, unit: '°', title: 'neck angle' },
      { y0: h * 0.56 + 22, y1: h - PAD.b, key: 2, unit: '°/s²', title: 'acceleration' }];
    const x = (t) => PAD.l + (t / DUR) * (w - PAD.l - PAD.r);
    for (const pn of panels) {
      const series = pn.key === 1 ? [sim.truth.map(([t, v]) => [t, v]), sim.ease.map((s) => [s[0], s[1]]), sim.quintic.map((s) => [s[0], s[1]])]
        : [null, sim.ease.map((s) => [s[0], s[2]]), sim.quintic.map((s) => [s[0], s[2]])];
      let lo = Infinity, hi = -Infinity;
      series.forEach((s, i) => s && s.forEach(([, v]) => { if (pn.key === 2 && i === 1) return; lo = Math.min(lo, v); hi = Math.max(hi, v); }));
      if (pn.key === 2) { const m = Math.max(Math.abs(lo), Math.abs(hi)) * 2.2; lo = -m; hi = m; }
      const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
      const y = (v) => pn.y1 - ((v - lo) / (hi - lo)) * (pn.y1 - pn.y0);
      ctx.strokeStyle = C.line; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(PAD.l, pn.y1); ctx.lineTo(w - PAD.r, pn.y1); ctx.stroke();
      if (lo < 0 && hi > 0) { ctx.setLineDash([2, 4]); ctx.beginPath(); ctx.moveTo(PAD.l, y(0)); ctx.lineTo(w - PAD.r, y(0)); ctx.stroke(); ctx.setLineDash([]); }
      ctx.fillStyle = C.faint; ctx.textAlign = 'left';
      ctx.fillText(`${pn.title} (${pn.unit})`, PAD.l + 2, pn.y0 + 2);
      ctx.textAlign = 'right';
      ctx.fillText(Math.round(hi - pad).toLocaleString('en'), PAD.l - 6, y(hi - pad) + 4);
      ctx.fillText(Math.round(lo + pad).toLocaleString('en'), PAD.l - 6, y(lo + pad) + 4);
      ctx.save(); ctx.beginPath(); ctx.rect(PAD.l, pn.y0 - 4, w - PAD.l - PAD.r, pn.y1 - pn.y0 + 8); ctx.clip();
      const styles = [[C.faint, 1, [3, 3]], [C.old, 1.2, []], [C.accent, 1.8, []]];
      series.forEach((s, i) => {
        if (!s) return;
        ctx.strokeStyle = styles[i][0]; ctx.lineWidth = styles[i][1]; ctx.setLineDash(styles[i][2]); ctx.beginPath();
        s.forEach(([t, v], j) => (j ? ctx.lineTo(x(t), y(v)) : ctx.moveTo(x(t), y(v))));
        ctx.stroke(); ctx.setLineDash([]);
      });
      ctx.restore();
    }
    ctx.fillStyle = C.faint; ctx.textAlign = 'center';
    for (let t = 0; t <= DUR; t++) ctx.fillText(`${t} s`, x(t), h - 8);
    const peak = (s) => Math.max(...s.map((q) => Math.abs(q[2])));
    if (peakEl.ease) peakEl.ease.textContent = Math.round(peak(sim.ease) / 100) * 100 > 0 ? Math.round(peak(sim.ease) / 100) * 100 + '' : '';
    if (peakEl.quintic) peakEl.quintic.textContent = Math.round(peak(sim.quintic) / 10) * 10 + '';
    [peakEl.ease, peakEl.quintic].forEach((e) => e && (e.textContent = Number(e.textContent).toLocaleString('en').replace(/,/g, ' ')));
  };
  let sim = simulate(0.55);
  const redraw = () => draw(sim);
  el.querySelector('[data-act="rerun"]')?.addEventListener('click', () => { sim = simulate(Math.random()); redraw(); });
  new ResizeObserver(redraw).observe(canvas);
  redraw();
}

const el = document.querySelector('.lucy-chart');
if (el) mountChart(el);

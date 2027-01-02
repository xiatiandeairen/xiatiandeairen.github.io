// The boards print what aq 0.8.0's own dashboard prints (src/app/top.rs).
import { grow, seen } from '../grow.js';
const en = document.documentElement.lang === 'en', t9 = (zh, e) => (en ? e : zh);
const $ = (id) => document.getElementById(id), still = matchMedia('(prefers-reduced-motion: reduce)').matches, slim = matchMedia('(max-width: 899px)');
for (const a of document.querySelectorAll('a[href^=http]')) a.target = '_blank';
for (const b of document.querySelectorAll('[data-copy]')) b.addEventListener('click', async () => { const s = b.querySelector(':scope > span'); try { await navigator.clipboard.writeText(b.querySelector('code').textContent); s.textContent = t9('已复制', 'Copied'); } catch { s.textContent = t9('请手动复制', 'Copy by hand'); } setTimeout(() => (s.textContent = t9('复制', 'Copy')), 1600); });

const cut = (s, w) => (s.length <= w ? s.padEnd(w) : s.slice(0, w - 1) + '…'), clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
const tint = { running: 'g', queued: 'y', held: 'c', waiting: 'm' }, line = (h, k) => `<span class="row"${k ? ` data-k="${k}"` : ''}>${h || ' '}</span>`;
const gauge = (l, p, v = `${p}%`) => { const q = Math.min(100, p), f = Math.floor((q * 20 + 50) / 100); return `${l.padEnd(6)}[<span class="${q >= 80 ? 'gy' : 'gg'}">${'█'.repeat(f)}${'░'.repeat(20 - f)}</span>] ${v.padStart(5)}`; };
const was = new WeakMap();
function board(box, f, max = 6, share = 0) {
  const s = slim.matches, W = s ? 38 : Math.max(Number(box.dataset.cols), Math.floor((box.clientWidth - 37) / 8.13)); box.style.setProperty('--cols', W);
  const table = (title, rows, none, max) => {
    if (!rows.length) return line(`<b>${title}</b>`) + line(`  <span class="d">${none}</span>`);
    const rest = W - (s ? 21 : 31), a = s ? rest : Math.max(12, Math.floor((rest * 45) / 100)), b = rest - a - 2;
    return line(`<b>${title}</b>${rows.length > max ? `<span class="cutnote">${t9(`共 ${rows.length} 个，列出前 ${max} 个`, `first ${max} of ${rows.length}`)}</span>` : ''}`) + line(`<span class="d">  ${s ? '' : 'ID'.padEnd(10)}${'STATUS'.padEnd(10)}${'TIME'.padStart(7)}  ${s ? 'WHAT' : `${'COMMAND / DEVICE'.padEnd(a)}  NOTE`}</span>`)
      + rows.slice(0, max).map((r) => line(`  ${s ? '' : r.id.padEnd(10)}<span class="${tint[r.st]}">${r.st.padEnd(10)}</span>${clock(r.t).padStart(7)}  ${cut(r.what, a)}${s ? '' : `  ${cut(r.note, b).trimEnd()}`}`, r.id)).join('');
  };
  const spare = (L) => Math.max(0, max - L.length), mt = max + (share ? spare(f.holds) : 0), mh = max + (share ? spare(f.tasks) : 0);
  const n = (L, st) => L.filter((r) => r.st === st).length, head = `aq · running ${n(f.tasks, 'running')} · queued ${n(f.tasks, 'queued')} · held ${n(f.holds, 'held')}`;
  const g = [gauge('CPU', f.cpu), gauge('MEM', f.mem), gauge('DISK', f.disk), gauge('HEAVY', (f.heavy / f.slots) * 100, `${f.heavy}/${f.slots}`)];
  const old = new Map([...box.querySelectorAll('[data-k]')].map((e) => [e.dataset.k, e.offsetTop])), st0 = was.get(box) ?? new Map();
  box.innerHTML = line(`<b>${head}</b>${s ? '' : `${' '.repeat(Math.max(1, W - head.length - 14))}<span class="d">Ctrl-C to quit</span>`}`) + (s ? g.map((x) => line(x)).join('') : line(`${g[0]}  ${g[1]}`) + line(`${g[2]}  ${g[3]}`)) + line('')
    + table('TASKS', f.tasks, 'no tasks', mt) + line('') + table('HOLDS', f.holds, 'nothing borrowed', mh);
  if (!still && old.size) for (const e of box.querySelectorAll('[data-k]')) { const k = e.dataset.k, y = old.get(k), r = [...f.tasks, ...f.holds].find((z) => z.id === k);
    if (y === undefined) e.animate([{ opacity: 0 }, {}], 300); else if (y !== e.offsetTop) e.animate([{ transform: `translateY(${y - e.offsetTop}px)` }, {}], { duration: 380, easing: 'cubic-bezier(.2,.8,.2,1)' });
    if (st0.has(k) && st0.get(k) !== r.st) e.animate([{ background: 'color-mix(in srgb, var(--useb) 35%, transparent)' }, { background: 'transparent' }], 900); }
  was.set(box, new Map([...f.tasks, ...f.holds].map((r) => [r.id, r.st])));
}
const watch = (el, fn, every = 250) => { let on = true; seen(el, (v) => (on = v)); let t0 = performance.now(); setInterval(() => { const t = performance.now(), dt = Math.min(1, (t - t0) / 1000); t0 = t; if (on && !document.hidden) fn(dt); }, every); };

// First screen: one measured run. The curves stand still; only the playhead and the board move.
const top = $('top'), D = JSON.parse($('ab').textContent), at = (s, t) => { let a = s[0]; for (const p of s) { if (p[0] > t) break; a = p; } return a; };
const ids = (p, i) => `${p}_${['01kq7e', '01kqxv', '01kqxy', '01kqyt', '01kqyw', '01kqzq'][i]}`;
function frame(t) {
  const p = at(D.s, t), tasks = [], holds = [], heavy = t >= 19 && t < 122 ? 6 : 0;
  D.a.forEach((o, i) => { for (const [k, w] of [['b', 'cargo build --release'], ['t', 'xcodebuild test']]) { const [, s, e] = o[k]; if (t >= s && t < e) tasks.push({ id: ids('ex', i), st: 'running', t: t - s, what: w, note: k === 'b' && t < 19 ? 'estimate: first seen' : 'estimate: measured' }); }
    const [q, s] = o.h, end = o.r[2]; if (t >= q && t < end) holds.push({ id: ids('hd', i), st: t >= s ? 'held' : 'waiting', t: t >= s ? t - s : t - q, what: t >= s ? `ios-sim ${['45302788', '7C1D09E2', '1F60B7A4', '9D8301CE', 'B06E44F1', '2A9C73D8'][i]}` : '', note: t >= s ? `owner pid ${41148 + i * 37}` : 'wait: previous simulator boot' }); });
  holds.sort((a, b) => (a.st === b.st ? 0 : a.st === 'held' ? -1 : 1));
  return { cpu: p[4], mem: p[1], disk: 77, heavy, slots: 2, tasks, holds };
}
{
  const seek = $('seek'), FROM = Number(seek.min), END = Number(seek.max), START = 194; let t = still ? 215 : START, play = !still, hold = 0;
  const same = $('which').textContent, first = t9('头一次跑，跑起来才知道是重活', 'first run: only now known to be heavy');
  const show = () => { const f = frame(t); board(top, f, 2, slim.matches ? 0 : 1); $('which').textContent = f.heavy > f.slots ? first : same; $('head').style.left = `${((t - FROM) / (END - FROM)) * 100}%`; seek.value = t; };
  const set = (p) => { play = p; $('toggle').textContent = p ? t9('暂停', 'Pause') : t9('播放', 'Play'); };
  seek.addEventListener('input', () => { t = Number(seek.value); set(false); show(); });
  $('toggle').addEventListener('click', () => { if (!play && t >= END) t = START; set(!play); }); set(play); show(); addEventListener('resize', show);
  watch(top, (dt) => { if (!play) return; if (t >= END) { hold += dt; if (hold > 2.5) { hold = 0; t = START; show(); } return; } t = Math.min(END, t + dt * 8); show(); });
}

grow($('top'));

{ // The ledger strip: read any moment of those 24 minutes. It walks once to a busy moment, then stays where you leave it.
  const box = $('gantt'), when = $('when'), W = JSON.parse($('led').textContent), N = W.span, STOP = 560, out = [...$('now').children]; let t = still ? STOP : 0, auto = !still;
  const sum = (l) => Math.round(l.reduce((a, w) => a + w[4], 0));
  const show = () => { const run = W.window.filter((w) => w[1] <= t && t < w[2]), wait = W.window.filter((w) => w[0] <= t && t < w[1]), all = run.concat(wait), m = 597 + Math.floor(t / 60);
    $('at').style.left = `${(t / N) * 100}%`; when.value = t; out[0].textContent = `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(m % 60).padStart(2, '0')}`;
    out[1].innerHTML = run.length ? t9(`在跑 <strong>${run.length} 个</strong>`, `<strong>${run.length}</strong> running`) : t9('这会儿没活', 'Nothing running');
    out[2].innerHTML = wait.length ? t9(`在排 <strong>${wait.length} 个</strong>`, `<strong>${wait.length}</strong> waiting`) : t9('没人在排', 'Nobody waiting');
    out[3].innerHTML = !run.length ? '' : wait.length ? t9(`用着 ${sum(run)} GB，全放进来要 <strong>${sum(all)} GB</strong>`, `Using ${sum(run)} GB; all at once would need <strong>${sum(all)} GB</strong>`) : t9(`用着 ${sum(run)} GB`, `Using ${sum(run)} GB`); };
  const to = (v) => { auto = false; t = Math.max(0, Math.min(N, v)); show(); };
  when.addEventListener('input', () => to(Number(when.value)));
  when.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse' && !e.buttons) { const r = when.getBoundingClientRect(); to(Math.round(((e.clientX - r.left) / r.width) * N)); } });
  show(); watch(box, (dt) => { if (!auto) return; t = Math.min(STOP, t + dt * 160); if (t >= STOP) auto = false; show(); }, 40); // the line and the words above it read the same moment
}

for (const a of document.querySelectorAll('a[href="#proof"]')) a.addEventListener('click', () => { $('proof').open = true; });
if (location.hash === '#proof') $('proof').open = true;

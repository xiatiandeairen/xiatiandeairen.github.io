// First screen: five rules from one real run, each with the evidence that run left.
import { seen } from '../grow.js';
const en = document.documentElement.lang === 'en', t9 = (zh, e) => (en ? e : zh);
const $ = (id) => document.getElementById(id), still = matchMedia('(prefers-reduced-motion: reduce)').matches;
for (const a of document.querySelectorAll('a[href^=http]')) a.target = '_blank';
for (const b of document.querySelectorAll('[data-copy]')) b.addEventListener('click', async () => { const s = b.querySelector(':scope > span'); try { await navigator.clipboard.writeText(b.querySelector('code').textContent); s.textContent = t9('已复制', 'Copied'); } catch { s.textContent = t9('请手动复制', 'Copy by hand'); } setTimeout(() => (s.textContent = t9('复制', 'Copy')), 1600); });
{ // The recording drives the notes: each screen brings its own, the home screen and every transition have none.
  const vid = $('vid'), box = $('stage'), spot = $('spot'), notes = $('notes'), steps = [...$('steps').querySelectorAll('[data-k]')], phone = matchMedia('(max-width: 899px)');
  const ON = [[2.6, 6.7], [7.2, 10.25], [11.4, 13.5], [15.0, 18.1], [20.2, 23.75]], GO = [1.2, 6.6, 10.2, 13.4, 19.5];
  const TOUCH = [[0.95, 1.35, 339, 222], [6.65, 7.05, 50, 337], [10.2, 10.65, 200, 640, 200, 330], [13.3, 13.65, 182, 805], [14.25, 14.6, 353, 511], [18.1, 18.5, 200, 330, 200, 560], [19.4, 19.75, 72, 183]];
  let play = !still, on = false, cur = 0, step = -1, ready = false;
  // Light rests on one part at a time; the recording waits for it.
  const TURN = 1500; let now = -1, spent = 0, last = 0;
  const light = (n) => { const lis = notes.children[cur]?.children ?? []; now = n; for (const e of notes.querySelectorAll('.now')) e.classList.remove('now'); notes.classList.toggle('turn', n >= 0); [...lis].forEach((e, q) => e.classList.toggle('now', q === n)); const b = lis[n]?.dataset.box.split(',').map(Number); if (b) { if (b[2] < 300) { b[0] -= 7; b[1] -= 7; b[2] += 14; b[3] += 14; b[4] += 5; } const fresh = !spot.classList.contains('on'); if (fresh) spot.style.transition = 'opacity 0.4s'; Object.assign(spot.style, { left: b[0] / 4.02 + '%', top: b[1] / 8.74 + '%', width: b[2] / 4.02 + '%', height: b[3] / 8.74 + '%', borderRadius: b[4] * 0.64 + 'px' }); spot.offsetWidth; if (fresh) setTimeout(() => (spot.style.transition = ''), 60); } spot.classList.toggle('on', !!b); };
  const fit = () => { const L = notes.children[Math.max(cur, 0)]; notes.style.height = phone.matches ? L.offsetHeight + 'px' : ''; };
  new ResizeObserver(fit).observe(box); document.fonts?.ready.then(fit);
  const show = (k) => { if (k === cur) return; cur = k; spent = 0; for (const e of box.querySelectorAll('.marks')) e.classList.toggle('on', +e.dataset.k === k); if (k >= 0) fit(); light(k < 0 ? -1 : 0); };
  const tick = () => { const t = vid.currentTime, k = t < 0.95 ? -1 : GO.findLastIndex((s) => t >= s); show(vid.seeking && ON.findIndex(([a, b]) => t >= a && t < b) !== cur ? -1 : ON.findIndex(([a, b]) => t >= a && t < b)); if (k !== step) { step = k; steps.forEach((b, n) => (n === k ? b.setAttribute('aria-current', 'true') : b.removeAttribute('aria-current'))); }
    const c = performance.now(); if (cur >= 0 && play && on && ready) { spent += Math.min(c - last, 100); const N = notes.children[cur].children.length, n = Math.floor(spent / TURN); if (n < N) { if (n !== now) light(n); if (!vid.paused && t > ON[cur][0] + 0.25) vid.pause(); } else if (vid.paused) { vid.currentTime = Math.max(t, ON[cur][1] - 0.3); vid.play().catch(() => {}); } } else if (cur < 0 && play && on && ready && vid.paused && !vid.seeking) vid.play().catch(() => {}); last = c;
    const p = TOUCH.find(([a, b]) => t >= a && t < b), e = $('touch'); e.style.opacity = p ? 1 : 0; if (p) { const [a, b, x, y, x2 = x, y2 = y] = p, q = (t - a) / (b - a); e.style.left = (x + (x2 - x) * q) / 4.02 + '%'; e.style.top = (y + (y2 - y) * q) / 8.74 + '%'; } requestAnimationFrame(tick); };
  const go = () => { play && on && ready ? vid.play().catch(() => {}) : vid.pause(); $('toggle').classList.toggle('off', !play); $('toggle').setAttribute('aria-label', play ? t9('暂停', 'Pause') : t9('播放', 'Play')); };
  $('toggle').addEventListener('click', () => { play = !play; go(); }); steps.forEach((b, k) => b.addEventListener('click', () => { vid.currentTime = play ? Math.max(GO[k], (ON[k - 1]?.[1] ?? 0) + 0.03) : ON[k][0] + 0.5; go(); })); [...notes.querySelectorAll('li')].forEach((li) => { const n = [...li.parentNode.children].indexOf(li); li.addEventListener('pointerenter', () => { light(n); spent = n * TURN; }); });
  seen(vid, (x) => { on = x; go(); }); if (!still) { vid.poster = '/products/agent-verify/media/home.jpg'; show(-1); }
  // Loaded whole, so jumping works on servers that cannot send part of a file.
  fetch(vid.currentSrc || vid.src).then((r) => r.blob()).then((f) => { vid.src = URL.createObjectURL(f); if (still) vid.addEventListener('loadedmetadata', () => (vid.currentTime = 4), { once: true }); }).catch(() => {}).finally(() => { ready = true; go(); tick(); });
}

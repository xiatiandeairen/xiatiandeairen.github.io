// Every line in the first terminal is what agb 0.2.0 printed in the measured run.
import { grow, seen } from '../grow.js';
const en = document.documentElement.lang === 'en', t9 = (zh, e) => (en ? e : zh);
const $ = (id) => document.getElementById(id), still = matchMedia('(prefers-reduced-motion: reduce)').matches, D = JSON.parse($('data').textContent);
for (const a of document.querySelectorAll('a[href^=http]')) a.target = '_blank';
for (const b of document.querySelectorAll('[data-copy]')) b.addEventListener('click', async () => { const s = b.querySelector(':scope > span'); try { await navigator.clipboard.writeText(b.querySelector('code').textContent); s.textContent = t9('已复制', 'Copied'); } catch { s.textContent = t9('请手动复制', 'Copy by hand'); } setTimeout(() => (s.textContent = t9('复制', 'Copy')), 1600); });
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;'), row = (s, c = '') => `<p class="${c}">${esc(s).replace(/ (-[a-z]+)/g, ' <span class="nw">$1</span>')}</p>`;
const watch = (el, fn) => { let on = true; seen(el, (v) => (on = v)); let t0 = performance.now(); setInterval(() => { const t = performance.now(), dt = Math.min(1, (t - t0) / 1000); t0 = t; if (on && !document.hidden) fn(dt); }, 100); };

{ // First screen: both builds on one clock.
  const CMD = "$ agb xcodebuild build -project Wikipedia.xcodeproj -scheme Wikipedia -destination 'generic/platform=iOS Simulator'", END = D.plain, seek = $('seek');
  let t = still ? END : D.agb * 0.55, play = !still, hold = 0, shown = -1;
  const show = () => { const L = D.log.filter((l) => l[0] <= t), done = L.length === D.log.length; if (shown !== L.length) { shown = L.length; $('term').innerHTML = row(CMD, 'dim') + D.log.map((l, i) => row(l[1], i >= L.length ? 'todo' : l[1].startsWith('agb: ok') ? 'ok' : '')).join(''); }
    $('lp').style.width = `${(t / END) * 100}%`; $('la').style.width = `${Math.min(1, t / D.agb) * 100}%`; $('hp').style.left = `${(t / END) * 100}%`; $('ha').style.left = `${(Math.min(t, D.agb) / END) * 100}%`; seek.value = t; for (const [id, len] of [['lp', END], ['la', D.agb]]) $(id).closest('.lane').classList.toggle('done', t >= len); };
  const set = (p) => { play = p; $('toggle').textContent = p ? t9('暂停', 'Pause') : t9('播放', 'Play'); };
  seek.addEventListener('input', () => { t = Number(seek.value); set(false); show(); }); $('toggle').addEventListener('click', () => { if (!play && t >= END) t = 0; set(!play); }); set(play); show();
  watch($('stage'), (dt) => { if (!play) return; if (t >= END) { hold += dt; if (hold > 3) { hold = 0; t = 0; show(); } return; } t = Math.min(END, t + dt * 12); show(); });
}

{ // Bars grow the first time they are seen.
  const box = $('runs'); if (!still) { box.classList.add('wait'); new IntersectionObserver((e, o) => { if (e[0].isIntersecting) { box.classList.remove('wait'); o.disconnect(); } }, { threshold: 0.15 }).observe(box); }
}
grow($('term'));

for (const a of document.querySelectorAll('a[href="#proof"]')) a.addEventListener('click', () => { $('proof').open = true; });
if (location.hash === '#proof') $('proof').open = true;

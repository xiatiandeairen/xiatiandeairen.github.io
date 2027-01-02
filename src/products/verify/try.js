import { address } from '../../data/site.js';
import { rulesOf } from './rules.js';
// Second screen: hand in the real run (av 0.2.0, run 1230-02) yourself. Evidence is what that run left in the original report.
const t9 = (zh, e) => (document.documentElement.lang === 'en' ? e : zh);
const box = document.getElementById('sheet'), $ = (id) => document.getElementById(id), still = matchMedia('(prefers-reduced-motion: reduce)').matches, wait = (ms) => new Promise((r) => setTimeout(r, still ? 0 : ms)), slim = matchMedia('(max-width: 899px)');
const PAGE = t9(address('report'), address('report', 'en'));
const { R, must } = rulesOf(t9);
let st, sel, rev, over, busy;
const left = () => R.filter((r) => !st[r.id]);
const dot = (r) => (st[r.id] ? (rev && r.doubt ? 'doubt' : r.ask ? 'ask' : 'yes') : 'none'), word = { none: t9('还没证据', 'No evidence'), yes: t9('有证据', 'Evidence'), ask: t9('等你定', 'You decide'), doubt: t9('对不上', 'Mismatch') };
function list() {
  const at = document.activeElement?.dataset?.k; // redrawing must not throw a keyboard back to the top
  box.insertBefore(ev, slim.matches && sel < 0 ? box.firstChild : box.querySelector('.deliver'));
  $('rules').innerHTML = R.map((r, k) => `<li class="${dot(r)}${k === sel ? ' sel' : ''}"><button data-k="${k}" aria-pressed="${k === sel}"><i></i><b>${r.name}</b><em>${word[dot(r)]}</em></button></li>`).join('');
  const off = R.filter((r) => r.doubt).length; $('cnt').textContent = rev ? off : `${R.length - left().length} / 10`; $('cnt').nextElementSibling.textContent = rev ? t9('条对不上', 'do not match') : t9('条有证据', 'have evidence'); if (slim.matches && sel >= 0) $('rules').children[sel].append(ev);
  if (at !== undefined) $('rules').querySelector(`[data-k="${at}"]`).focus({ preventScroll: true });
}
const land = (e) => { e.tabIndex = -1; e.focus({ preventScroll: true }); };
const miss = async () => { for (const li of $('rules').querySelectorAll('.none')) { li.classList.remove('hit'); li.offsetWidth; li.classList.add('hit'); await wait(45); } };

const ev = $('ev'), AUTO = R.filter((r) => r.html === must);
const say = (s, c = '') => { const e = $('say'); e.className = c; e.innerHTML = s; if (!still) e.animate([{ opacity: 0, transform: 'translateY(4px)' }, {}], { duration: 260, easing: 'cubic-bezier(.2,.8,.2,1)' }); };
const pane = (note = '') => {
  const r = R[sel], on = st[r.id];
  ev.innerHTML = `<p class="kind">${on ? r.kind : t9('规矩', 'Rule')}</p><h3>${on ? r.line : r.name}</h3><p class="rule">${r.rule}</p>` + (on
    ? `<div class="proofs">${r.html}</div>${rev && r.doubt ? `<p class="doubtline"><b>${t9('审的 agent 说', 'The reviewer says')}</b>${r.doubt}</p>` : ''}<a href="${PAGE}#c-${r.id}">${t9('在报告里看', 'See it in the report')}</a>`
    : `<div class="pick"><button class="ghost" id="check">${t9('去查这一条', 'Check this one')}</button><button class="plain" id="fake">${t9('贴一张没有的截图', 'Cite a missing screenshot')}</button></div><p class="no">${note}</p><div class="need">${r.need.map((n) => `<span>${n}</span>`).join('')}</div>`);
  ev.querySelector('video')?.play().catch(() => {}); if (!still) ev.animate([{ opacity: 0.2 }, {}], 260);
};
const draw = () => { const n = left().length; list(); $('all').hidden = over || (!n && rev); $('all').textContent = n === 10 ? t9('全部查一遍', 'Check them all') : n ? t9(`把剩下 ${n} 条查完`, `Check the other ${n}`) : t9('请另一个 agent 审', 'Ask another agent'); $('go').textContent = over ? t9('重来', 'Start over') : t9('交活', 'Hand it in'); };
const reset = () => { st = {}; sel = 0; rev = over = busy = false; draw(); pane(); say(t9('agent 说活干完了。点“交活”，看它放不放行。', 'The agent says it is done. Hand it in and see if av lets you.')); };
const cover = () => {
  sel = -1; list(); if (slim.matches) scrollTo({ top: box.getBoundingClientRect().top + scrollY - 76, behavior: still ? 'auto' : 'smooth' });
  const n = [[9, '条，agent 说通过', 'passed, says the agent'], [1, '条，等你定', 'for you to decide'], [5, '处，另一个 agent 说对不上', 'mismatches, says another agent']].map(([k, zh, e]) => `<div><dt>${k}</dt><dd>${t9(zh, e)}</dd></div>`).join('');
  ev.innerHTML = `<p class="kind">${over ? t9('你收到的', 'What you get') : t9('审完了', 'Reviewed')}</p><h3>${t9('部分可信', 'Partly trusted')}</h3><dl>${n}</dl><p class="rule">${t9('四处标在规矩上了。最弱的这一处，十条规矩都没管到：', 'Four are marked on the rules. The weakest one falls outside all ten:')}</p><figure class="weak"><img src="/products/agent-verify/media/e-weak.webp" alt="${t9('浅色下的 Open only 按钮', 'The Open only button in light mode')}"><figcaption>${t9('“Open only” 对比度 <b>3.79</b>，要求 4.5', '“Open only” contrast <b>3.79</b>, needs 4.5')}</figcaption></figure><a href="${PAGE}">${t9('打开这份报告', 'Open the report')}</a>${over ? `<a href="#install">${t9('装上它', 'Install it')}</a>` : ''}`;
};
// The three automatic rules run as one command, so they are logged together.
const check = (k) => { const r = R[k]; sel = k; for (const x of AUTO.includes(r) ? AUTO : [r]) st[x.id] = 1; draw(); pane(); };
const act = {
  check() { check(sel); land(ev.querySelector('h3')); const n = left().length; say(n ? t9(`有证据了，还差 ${n} 条。`, `That one has evidence. ${n} to go.`) : t9('十条都有证据了。交活试试。', 'All ten have evidence. Try handing it in.')); },
  fake() { pane(t9('av：证据不存在：nofile.png', 'av: no such evidence: nofile.png')); $('fake').focus({ preventScroll: true }); say(t9('不收。文件得真的在。', 'Refused. The file has to exist.'), 'stop'); },
  async all() {
    if (!left().length) { rev = true; draw(); cover(); land(ev.querySelector('h3')); return say(t9('审的 agent 没参与改动。它挑出 5 处对不上，都记下了。', 'The reviewer took no part in the change. It found 5 mismatches, all logged.')); }
    busy = true; for (const r of left()) { if (st[r.id]) continue; check(R.indexOf(r)); const n = left().length; say(n ? t9(`正在查，还差 ${n} 条。`, `Checking. ${n} to go.`) : t9('查完了。', 'All checked.')); await wait(620); }
    busy = false; sel = 1; list(); pane(); say(t9('十条都有证据了：9 条过，1 条等你定。交活试试。', 'All ten have evidence: 9 passed, 1 is for you to decide. Try handing it in.'));
  },
  go() {
    if (over) return reset(); const n = left().length;
    if (n) { say(t9(`<b>av</b> 还有 ${n} 条约束没登记结果，没有结束`, `<b>av</b> No result logged for ${n} constraints, so the run stays open`), 'stop'); return miss(); }
    if (!rev) return say(t9('<b>av</b> 还没有审视结论，没有结束。交给没参与这次改动的 agent 审', '<b>av</b> No review yet, so the run stays open. Hand it to an agent that took no part in the change'), 'stop');
    over = true; draw(); cover(); $('go').focus({ preventScroll: true }); say(t9('交掉了。有问题的活它不拦，但问题都写在报告里，藏不住。', 'Handed in. av does not block flawed work, but the report shows every flaw.'));
  },
};
box.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b || busy) return; if (b.dataset.k) { sel = +b.dataset.k; list(); pane(); } else act[b.id]?.(); });
slim.addEventListener('change', draw); reset();

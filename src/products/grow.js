// A panel is as tall as what it holds. When its content changes, the height eases to the new value instead of keeping empty room.
const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
export function grow(el, content = el) {
  let last = el.offsetHeight, run = null, frames, goal = last; const opt = { duration: 320, easing: 'cubic-bezier(.2,.8,.2,1)' };
  const fit = () => {
    const live = run?.playState === 'running', now = live ? el.getBoundingClientRect().height : last, at = live ? run.currentTime : 0; run?.cancel(); run = null;
    const to = el.offsetHeight; last = to; if (still || Math.abs(to - now) < 1) { goal = to; return; }
    const same = live && to === goal; if (!same) frames = [{ height: `${now}px` }, { height: `${to}px` }]; goal = to;
    run = el.animate(frames, opt); if (same) run.currentTime = at;
  };
  new MutationObserver(fit).observe(content, { childList: true, subtree: true, characterData: true });
  addEventListener('resize', () => { run?.cancel(); run = null; last = goal = el.offsetHeight; });
}
// Play only while most of the panel is on screen, so nothing moves under someone reading further down.
export const seen = (el, fn) => new IntersectionObserver(([e]) => fn(e.isIntersecting && (e.intersectionRatio >= 0.5 || e.intersectionRect.height >= innerHeight * 0.5)), { threshold: [0, 0.25, 0.5, 0.75, 1] }).observe(el);

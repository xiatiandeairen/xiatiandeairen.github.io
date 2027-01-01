// The page follows the system until the visitor picks. Picking the system's own look again goes back to following it.
const system = matchMedia('(prefers-color-scheme: dark)'), root = document.documentElement;
class Theme extends EventTarget { get dark() { return root.classList.contains('dark'); } }
export const theme = new Theme();
function apply(dark, picked) {
  root.classList.toggle('dark', dark);
  if (picked) root.dataset.theme = dark ? 'dark' : 'light'; else delete root.dataset.theme;
  theme.dispatchEvent(new Event('change'));
}
system.addEventListener('change', () => { if (!root.dataset.theme) apply(system.matches, false); });
export function bindToggle(button) {
  const label = () => { const say = theme.dark ? button.dataset.light : button.dataset.dark; button.title = say; button.setAttribute('aria-label', say); };
  label(); theme.addEventListener('change', label);
  button.addEventListener('click', () => {
    const dark = !theme.dark, picked = dark !== system.matches;
    try { if (picked) localStorage.setItem('theme', dark ? 'dark' : 'light'); else localStorage.removeItem('theme'); } catch {}
    if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) return apply(dark, picked);
    root.classList.add('turning');
    document.startViewTransition(() => apply(dark, picked)).finished.finally(() => root.classList.remove('turning'));
  });
}

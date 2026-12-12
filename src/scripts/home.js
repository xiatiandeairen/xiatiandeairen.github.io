import { quay } from './quay.js';
import { say } from './say.js';
import { verify } from './verify.js';

const copy = JSON.parse(document.getElementById('page-copy').textContent);

// `live` was set in the head, before this file was known to arrive; `ready` confirms it did (see HomePage.astro).
const root = document.documentElement;
root.classList.add('ready');
if (root.classList.contains('live'))
  import('../story/index.js')
    .then(({ play }) => play())
    .catch((error) => {
      console.error(error);
      root.classList.remove('live');
    });

quay(document.getElementById('quay'), copy.quay);
verify(document.getElementById('verify'), copy.verify);

for (const button of document.querySelectorAll('.install'))
  button.addEventListener('click', async () => {
    const label = button.querySelector('span');
    const copied = await navigator.clipboard.writeText(button.querySelector('code').textContent).then(() => true, () => false);
    label.textContent = copied ? copy.copy.done : copy.copy.failed;
    setTimeout(() => (label.textContent = copy.copy.idle), 1600);
  });

const picks = [...document.querySelectorAll('.picker button')];
const fixes = [...document.querySelectorAll('.fix')];
picks.forEach((button, i) =>
  button.addEventListener('click', () => {
    picks.forEach((other, j) => other.setAttribute('aria-pressed', String(i === j)));
    fixes.forEach((fix, j) => fix.classList.toggle('on', i === j));
  }));

document.querySelector('.feature')?.addEventListener('pointerenter', () => say('writing-robot', copy.hovered), { once: true });

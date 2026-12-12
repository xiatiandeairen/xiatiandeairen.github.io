// agent-verify as a toy: a run cannot end before someone has reviewed it.
import { say } from './say.js';

export function verify(root, copy) {
  const outcome = root.querySelector('.outcome');
  let reviewed = false;

  const show = ([title, detail, comment], refused = false) => {
    outcome.querySelector('strong').textContent = title;
    outcome.querySelector('span').textContent = detail;
    outcome.classList.remove('refused');
    void outcome.offsetWidth; // restarts the shake
    outcome.classList.toggle('refused', refused);
    say('verify-robot', comment);
  };

  root.querySelector('[data-end]').addEventListener('click', () => {
    if (reviewed) show(copy.ended);
    else show(copy.refused, true);
    reviewed = false;
  });
  root.querySelector('[data-review]').addEventListener('click', () => {
    reviewed = true;
    show(copy.reviewed);
  });
}

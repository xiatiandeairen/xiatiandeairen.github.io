// agent-quay as a toy: three devices, a queue, first come first served.
import { robot } from '../lib/sprites.js';

const LONGEST_QUEUE = 12;
const SHOWN = 8;

export function quay(root, copy) {
  const dock = root.querySelector('.dock');
  const queue = root.querySelector('.queue');
  const devices = copy.devices.map((name, i) => ({ name, loan: 3000 + i * 900, card: dock.children[i] }));
  const waiting = [];
  let agents = 0;

  const lend = (device, agent) => {
    device.agent = agent;
    device.card.style.setProperty('--loan', `${device.loan}ms`);
    device.card.innerHTML = `${robot(52)}<span>agent ${agent}</span>`;
    device.card.classList.add('busy');
    setTimeout(() => giveBack(device), device.loan);
  };
  const giveBack = (device) => {
    device.agent = undefined;
    device.card.classList.remove('busy');
    device.card.innerHTML = `<span>${device.name}</span><span>${copy.free}</span>`;
    void device.card.offsetWidth; // so the next loan restarts its animation
    update();
  };

  function update() {
    for (const device of devices) if (!device.agent && waiting.length) lend(device, waiting.shift());
    const n = waiting.length;
    const first = (text) => `<span class="first"><span class="says">${text}</span>${robot(36)}</span>`;
    if (n) {
      const { short, long, crowd } = copy.says;
      const others = robot(36).repeat(Math.min(n, SHOWN) - 1);
      queue.innerHTML = `${first(n > 8 ? crowd : n > 2 ? long : short)}${others}<span>${copy.waiting.replace('{n}', n)}</span>`;
    } else if (devices.some((device) => device.agent)) {
      queue.innerHTML = `<span class="quiet">${copy.nobody}</span>`;
    } else {
      queue.innerHTML = first(copy.says.idle);
    }
  }

  root.querySelectorAll('[data-send]').forEach((button) =>
    button.addEventListener('click', () => {
      for (let i = 0; i < Number(button.dataset.send) && waiting.length < LONGEST_QUEUE; i++) waiting.push(++agents);
      update();
    }));
}

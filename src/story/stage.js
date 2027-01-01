// What stands where. Five scenes, each one a set of voxels, a camera and the moments at which its lines are spoken.
import { LONGEST, MAX, shared } from '../lib/builds.js';
import { ME, ROBOT } from '../lib/sprites.js';
import { COLOR as c, createModel, GROUP } from './voxels.js';

const rgb = (hex) => [1, 3, 5].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255) ** 2.2);
const palette = (colors) => Object.fromEntries(Object.entries(colors).map(([name, hex]) => [name, rgb(hex)]));

export const LIGHT = palette({
  background: '#f4f5f7', ink: '#23272e', body: '#23272e', white: '#ffffff', skin: '#efbd8d', red: '#e5483f', gray: '#b9c2cc', glass: '#ffffff', plate: '#b9c2cc',
});
export const DARK = palette({
  background: '#0b0f14', ink: '#dfe6ee', body: '#343d49', white: '#ffffff', skin: '#e0a878', red: '#ff5f55', gray: '#4b5663', glass: '#1b222b', plate: '#1b222b',
});

const lane = (i) => -40 + i * 16;
/** Builds start at 2 % and end at 80 % of the second scene, so the last robot has time to complain. */
const builtAt = (seconds) => (seconds / LONGEST) * 0.8;

/** One function per scene, each returning its voxels, so the caller can spread the work over several tasks. */
export function sceneBuilders({ copy, portrait, density }) {
  const me = { K: c.body, W: c.white, S: c.skin, R: c.red };
  const robot = (color) => ({ K: color, F: color === c.red ? c.white : c.plate });
  const scene = (build) => () => {
    const model = createModel(density);
    build(model);
    return model.voxels();
  };

  return [
    scene((m) => {
      const x = portrait ? 0 : 66;
      m.sprite(ME, x, 0, -26, 4, 16, me);
      [[-58, 4], [-36, 17], [-12, 26], [13, 26], [37, 17], [59, 4]].forEach(([dx, z], i) =>
        m.sprite(ROBOT, x + dx * (portrait ? 0.92 : 1), 0, z, 2, 8, robot(i === 2 ? c.red : c.ink)));
      const home = 'home' in document.getElementById('story').dataset;
      copy[0].title.forEach((line, i) => {
        const color = i === 2 ? c.red : c.ink;
        if (portrait) m.word(line, -62, 124 - i * 26, -30, 24, 3, color);
        else m.word(line, home ? -152 : -136, 56 - i * 25, -16, 25, 5, color);
      });
    }),

    scene((m) => {
      const perSecond = 8;
      shared[MAX].forEach((end, i) => {
        const start = i ? shared[MAX][i - 1] : 0;
        const [from, to] = [Math.round(start * perSecond), Math.round(end * perSecond)];
        m.box(from - 38, 0, lane(i), to - from, 7, 5, c.red, { birthAt: (x) => builtAt(start + x / perSecond) });
        m.box(-38, 0, lane(i) + 7, Math.floor(LONGEST * perSecond), 2, 2, c.gray, { birthAt: (x) => builtAt(x / perSecond) });
        m.sprite(ROBOT, -50, 0, lane(i) + 3, 3, 6, robot(c.ink), { scale: 0.55, birth: builtAt(end), group: GROUP.finishes });
        m.word(end.toFixed(1), end * perSecond - 36, 0, lane(i) + 1, 9, 2, c.red, { birth: builtAt(end) });
      });
      m.word(copy[1].title[0], -2, 4, -62, portrait ? 25 : 30, 5, c.ink, { centered: true });
    }),

    scene((m) => {
      const phone = (x, y, z) => {
        const corner = Math.min(x, 27 - x) + Math.min(y, 55 - y);
        if (corner <= 2) return 0;
        const bezel = x < 2 || x > 25 || y < 3 || y > 52;
        const notch = y > 48 && y < 51 && x > 9 && x < 18;
        if (z < 3 || bezel || notch) return c.body;
        if (y > 33 && y < 46 && x > 4 && x < 23) return c.red;
        if (y > 8 && y < 32 && y % 7 > 3 && x > 4 && x < 23 - ((y * 5) % 9)) return c.gray;
        return c.glass;
      };
      [-44, 0, 44].forEach((x) => {
        m.shell(x - 13.5, 0.5, -16, 28, 56, 4, phone);
        m.sprite(ROBOT, x, 0, 6, 2, 7, robot(c.ink));
        m.sprite(ROBOT, x - 4, 0, 48, 2, 7, robot(c.gray), { scale: 0.8 });
      });
      m.word(copy[2].title[0], 0, 60, -20, 34, 5, c.red, { centered: true, maxWidth: portrait ? 112 : Infinity });
    }),

    scene((m) => {
      m.box(8, 0, -26, 7, 58, 9, c.ink);
      m.box(8, 0, 22, 7, 58, 9, c.ink);
      m.box(8, 58, -26, 7, 7, 57, c.ink);
      m.box(10, 0, -17, 3, 57, 39, c.red, { group: GROUP.door });
      for (let i = 0; i < 6; i++) m.sprite(ROBOT, -92 + i * 18, 0, 2, 2, 7, robot(c.ink), { group: GROUP.queue, scale: 0.75 });
      m.word(copy[3].title[0], portrait ? -96 : -108, portrait ? 44 : 30, -40, portrait ? 34 : 38, 6, c.ink, { maxWidth: portrait ? 92 : 98 });
    }),

    scene((m) => {
      const [title, height] = [copy[4].title[0], portrait ? 44 : 56];
      const baseline = /[gjpqy]/.test(title) ? height * 0.2 : -2; // keeps descenders above the floor
      m.word(title, 0, baseline, -6, height, 9, c.ink, { centered: true, accent: c.red, maxWidth: portrait ? 118 : 172 });
      for (let i = 0; i < 6; i++)
        m.sprite(ROBOT, -60 + i * 24, portrait ? 26 : 38, -2, 2, 7, robot(i === 2 ? c.red : c.ink), { group: GROUP.hops });
    }),
  ];
}

/** Per scene: yaw, pitch, distance, height and x of the point the camera looks at. */
const CAMERAS = {
  landscape: [[-0.07, 0.13, 232, 30, -4], [-0.4, 0.46, 178, 8, -6], [-0.22, 0.18, 228, 34, 0], [-0.34, 0.19, 200, 35, -38], [-0.1, 0.15, 186, 38, 0]],
  portrait: [[-0.1, 0.13, 250, 58, 0], [-0.4, 0.5, 254, 14, 3], [-0.22, 0.2, 238, 44, 0], [-0.36, 0.2, 262, 40, -38], [-0.1, 0.16, 225, 34, 0]],
};
export const cameras = (portrait) => (portrait ? CAMERAS.portrait : CAMERAS.landscape);

/** Per scene, one cue per line of copy: spoken from … until … (scene progress), above a point; `walks` with the queue. */
export function cues(portrait) {
  const x = portrait ? 0 : 66;
  const top = portrait ? 70 : 82;
  const racer = (i) => [-50, 13, lane(i) + 3];
  return [
    [
      { from: 0, until: 0.42, at: [x - 58, 20, 4] },
      { from: 0.16, until: 0.6, at: [x + 37, 20, 17] },
      { from: 0.34, until: 1, at: [x, 62, -18] },
    ],
    [
      { from: 0.02, until: 0.13, at: racer(0) },
      { from: 0.15, until: 0.3, at: racer(0) },
      { from: 0.2, until: 0.46, at: racer(3) },
      { from: 0.36, until: 0.62, at: racer(5) },
      { from: 0.5, until: 0.72, at: [48, 6, lane(2) + 8] },
      { from: 0.8, until: 1, at: racer(5) },
    ],
    [
      { from: 0.04, until: 0.4, at: [-44, 20, 6] },
      { from: 0.16, until: 0.52, at: [0, 20, 6] },
      { from: 0.28, until: 0.66, at: [44, 20, 6] },
      { from: 0.46, until: 0.86, at: [-48, 17, 48] },
      { from: 0.6, until: 1, at: [-4, 17, 48] },
      { from: 0.74, until: 1, at: [40, 17, 48] },
    ],
    [
      { from: 0.02, until: 0.3, at: [-2, 15, 4], walks: true },
      { from: 0.12, until: 0.4, at: [12, 68, 2] },
      { from: 0.26, until: 0.44, at: [-38, 15, 4], walks: true },
      { from: 0.43, until: 0.62, at: [12, 68, 2] },
      { from: 0.64, until: 1, at: [-2, 15, 4], walks: true },
    ],
    [
      { from: 0.1, until: 0.6, at: [-60, top, -2] },
      { from: 0.3, until: 1, at: [36, top, -2] },
    ],
  ];
}

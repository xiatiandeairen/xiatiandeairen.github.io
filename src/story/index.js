// The director: turns scroll position into scene and progress, moves the camera, shows who is speaking.
// Without WebGL2, with reduced motion, or after a graphics failure the page stays the still comic strip it is in HTML.
import { theme } from '../lib/theme.js';
import { arrange, createEngine, extend } from './engine.js';
import { along, clamp, dot, lookAt, mix, multiply, normalize, perspective, project, smoothstep, sub } from './math.js';
import { cameras, cues, DARK, LIGHT, sceneBuilders } from './stage.js';
import { STRIDE } from './voxels.js';

const ZOOM = 1 / Math.tan(0.3);
const root = document.documentElement;
const story = document.getElementById('story');
const { scenes: copy, yells } = JSON.parse(document.getElementById('story-copy').textContent);
const textOf = (line) => line.boss ?? line;

const nextTask = () => new Promise((done) => setTimeout(done));

/** Moves a value towards another at the same speed whatever the frame rate. */
const ease = (dt, speed) => 1 - Math.exp(-dt * speed);

export async function play() {
  const canvas = story.querySelector('canvas');
  let running = 0;
  const palette = () => (theme.dark ? DARK : LIGHT);
  const engine = createEngine(canvas, palette());
  if (!engine) return becomeStill();
  canvas.addEventListener('webglcontextlost', becomeStill);
  theme.addEventListener('change', () => engine.setColors(palette()));

  // The headlines are built from the page's font, so it has to be there first; a slow network only costs its look.
  await Promise.race([document.fonts.load('600 40px "Geist Variable"', 'agents 0123'), new Promise((done) => setTimeout(done, 1500))]);

  const narrow = matchMedia('(max-width: 899px)');
  const stats = { voxels: document.getElementById('voxels'), fps: document.getElementById('fps') };
  const speech = createSpeech();
  const sections = [...story.querySelectorAll('[data-scene]')];

  let scale = 1;
  let view = { width: 1, height: 1 };
  let resized = true;
  let shots;
  /** Setting its size empties a canvas, so this only happens right before something is drawn. */
  function resize() {
    resized = false;
    view = { width: canvas.clientWidth, height: canvas.clientHeight };
    const ratio = Math.min(devicePixelRatio, narrow.matches ? 1.75 : 2) * scale;
    canvas.width = view.width * ratio;
    canvas.height = view.height * ratio;
  }
  let build = 0;
  let loaded = 0; // scenes there are to show
  async function rebuild(opened) {
    const mine = ++build;
    const portrait = narrow.matches;
    const density = portrait || navigator.hardwareConcurrency < 6 ? 1 : 2;
    // Keeps the page responsive while tens of thousands of voxels are placed. False: the orientation changed again meanwhile.
    const goOn = async () => (await nextTask(), mine === build);
    let shown = 0;
    function show(arranged) {
      stats.voxels.textContent = engine.setScenes(arranged, shown > 0).toLocaleString('en');
      loaded = shown = arranged.length;
      shots = cameras(portrait);
      // On the home page the cards stand in front of the scene, so the camera steps back.
      if ('home' in story.dataset && !portrait) shots[0] = [-0.07, 0.15, 258, 24, -8];
      speech.setCues(cues(portrait));
    }

    const scenes = [];
    const arranged = [];
    for (const buildScene of sceneBuilders({ copy, portrait, density }).slice(0, sections.length)) { // the home page only has the first
      scenes.push(buildScene());
      if (!(await goOn())) return;
      // The film opens with its first scene while the others are still being built.
      if (!loaded && position(sections).scene === 0) {
        arranged.push(arrange(scenes[0], scenes[0].length / STRIDE, 0));
        if (!(await goOn())) return;
        show(arranged);
        opened();
        if (!(await goOn())) return;
      }
    }
    // Every scene gets as many voxels as the fullest one.
    const size = Math.max(...scenes.map((scene) => scene.length));
    if (shown && arranged[0].length < size) arranged[0] = extend(arranged[0], size / STRIDE);
    for (let i = arranged.length; i < scenes.length; i++) {
      arranged.push(arrange(scenes[i], size / STRIDE, i * 7));
      if (!(await goOn())) return;
    }
    if (shown < scenes.length) show(arranged);
  }
  let whole;
  await new Promise((opened, failed) => (whole = rebuild(opened)).then(opened, failed));
  new ResizeObserver(() => (resized = true)).observe(canvas);
  narrow.addEventListener('change', () => rebuild());

  // Pointer: moving pushes voxels aside and turns the camera a little, pressing blows them apart.
  const pointer = { x: 0, y: 0, stirred: 0 };
  let click;
  const toClip = (event) => {
    const box = canvas.getBoundingClientRect();
    return [((event.clientX - box.left) / box.width) * 2 - 1, 1 - ((event.clientY - box.top) / box.height) * 2];
  };
  addEventListener(
    'pointermove',
    (event) => {
      [pointer.x, pointer.y] = toClip(event);
      pointer.stirred = Math.min(1, pointer.stirred + Math.hypot(event.movementX, event.movementY) * 0.02);
    },
    { passive: true },
  );
  story.addEventListener('click', (event) => {
    if (event.target.closest('a')) return;
    click = toClip(event);
    const box = canvas.getBoundingClientRect();
    speech.yell(yells[Math.floor(Math.random() * yells.length)], event.clientX - box.left, event.clientY - box.top - 18);
  });

  const camera = [...shots[0]];
  const sway = { x: 0, y: 0 };
  let shift = 0.02;
  let push = 0;
  let poke; // the robot whose card is under the pointer
  for (const card of document.querySelectorAll('[data-robot]')) {
    const on = () => { poke = [66 + Number(card.dataset.robot), 9, 12]; pointer.stirred = 1; };
    card.addEventListener('pointerenter', on); card.addEventListener('focus', on);
    card.addEventListener('pointerleave', () => (poke = undefined)); card.addEventListener('blur', () => (poke = undefined));
  }
  let ring = [0, 0, 0, 0];
  let fps = 60;
  let frames = 0;
  let last = performance.now();

  function frame(now) {
    const elapsed = Math.max(1, now - last);
    const dt = Math.min(elapsed / 1000, 0.033);
    last = now;
    fps = mix(fps, 1000 / elapsed, 0.05);
    if (++frames % 30 === 0) {
      stats.fps.textContent = Math.round(fps);
      // Slow graphics: fewer pixels, not fewer frames.
      if (frames > 150 && fps < 42 && scale > 0.55) {
        scale *= 0.82;
        fps = 60;
        resized = true;
      }
    }
    if (resized) resize();

    const { scene, progress } = position(sections, loaded);
    const wide = !narrow.matches;
    const aspect = view.width / view.height;

    const shot = shots[scene];
    const turned = scene === 1 ? progress * 0.25 : 0;
    shot.forEach((v, i) => (camera[i] = mix(camera[i], i === 0 ? v + turned : v, ease(dt, 2.6))));
    sway.x = mix(sway.x, pointer.x, ease(dt, 3.7));
    sway.y = mix(sway.y, pointer.y, ease(dt, 3.7));
    shift = mix(shift, wide ? [0.02, 0, 0.04, 0.02, 0.02][scene] : 0.02, ease(dt, 3));

    const [yaw, pitch] = [camera[0] + sway.x * 0.22, clamp(camera[1] - sway.y * 0.1, 0.06, 1.3)];
    const fit = wide ? Math.max(1, 1.6 / aspect) * 1.22 : Math.max(1, 0.98 / aspect) * 1.1;
    const distance = camera[2] * fit;
    const target = [camera[4], camera[3], 0];
    const eye = along(target, [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)], distance);
    const look = lookAt(eye, target);
    const matrix = multiply(perspective(ZOOM, aspect, 5, 1400, [0, shift]), look.matrix);
    const rayTo = ([x, y]) =>
      normalize([0, 1, 2].map((i) => (look.x[i] * x * aspect + look.y[i] * (y - shift)) / ZOOM - look.z[i]));

    push = mix(push, pointer.stirred, ease(dt, 7.7));
    pointer.stirred *= Math.exp(-dt * 3.7);
    ring = [ring[0], ring[1], ring[2] + dt * 150, ring[3] * Math.exp(-dt * 2.1)];
    let blast;
    if (click) {
      const direction = rayTo(click);
      blast = along(eye, direction, dot(sub([0, 12, 0], eye), direction));
      ring = [blast[0], blast[2], 2, 1];
      click = undefined;
    }

    const walked = scene === 3 ? smoothstep(0.56, 0.98, progress) : 0;
    const walk = { distance: walked * 104, moving: walked > 0 && walked < 1 };
    engine.simulate({
      scene,
      dt,
      push,
      blast,
      walk,
      time: now / 1000,
      progress: scene === 1 ? progress * 1.05 : 1,
      door: scene === 3 ? smoothstep(0.42, 0.6, progress) : 0,
      ray: { origin: eye, direction: poke ? normalize(sub(poke, eye)) : rayTo([pointer.x, pointer.y]) },
    });
    engine.draw({ camera: matrix, eye, ring, dark: theme.dark });
    // Each card's tail points at the robot that says it. The columns in opening.css keep the card under that robot.
    for (const card of document.querySelectorAll('[data-robot]')) {
      const [x, , z] = [66 + Number(card.dataset.robot), 0, 17];
      const clip = project(matrix, [x, 2, z]);
      const box = card.getBoundingClientRect();
      card.style.setProperty('--tail', `${clamp((clip[0] / 2 + 0.5) * view.width - box.left, 26, box.width - 26)}px`);
    }
    speech.update({ scene, progress, matrix, view, walked: walk.distance, oneAtATime: !wide });
  }

  // Only runs while the story is on screen; browsers already stop animation frames in background tabs.
  const loop = (now) => {
    running = requestAnimationFrame(loop);
    frame(now);
  };
  new IntersectionObserver(([entry]) => {
    cancelAnimationFrame(running);
    last = performance.now();
    if (entry.isIntersecting && root.classList.contains('live')) running = requestAnimationFrame(loop);
  }).observe(story);

  // The film is already playing when one of its later scenes turns out not to build.
  await whole.catch((error) => {
    becomeStill();
    throw error;
  });

  function becomeStill() {
    cancelAnimationFrame(running);
    root.classList.remove('live');
  }
}

/** Which of the first `limit` scenes is on, and how far into it the reader has scrolled. */
function position(sections, limit = sections.length) {
  if (sections.length === 1) return { scene: 0, progress: 0.3 };
  const line = innerHeight * 0.55;
  let now = { scene: 0, progress: 0 };
  sections.forEach((section, scene) => {
    const { top, height } = section.getBoundingClientRect();
    if (top < line && scene < limit) now = { scene, progress: clamp((line - top) / (height - innerHeight * 0.25)) };
  });
  return now;
}

/** Speech bubbles that follow points in the scene, and the subtitle. */
function createSpeech() {
  const layer = document.getElementById('speech');
  const subtitle = document.getElementById('subtitle');
  let shown;
  const bubble = (text) => {
    const anchor = document.createElement('span');
    const body = document.createElement('b');
    body.textContent = text;
    anchor.append(body);
    layer.append(anchor);
    return anchor;
  };
  const bubbles = copy.map((scene) =>
    scene.lines.map((line) => {
      const element = bubble(textOf(line));
      if (line.boss) element.className = 'boss';
      return { element };
    }));

  return {
    setCues: (all) => all.forEach((scene, i) => scene.forEach((cue, j) => Object.assign(bubbles[i][j], cue))),

    update({ scene, progress, matrix, view, walked, oneAtATime }) {
      const speaking = bubbles[scene].filter((b) => progress >= b.from && progress < b.until);
      const visible = oneAtATime && scene > 0 ? speaking.slice(-1) : speaking;
      for (const b of bubbles.flat()) {
        const on = visible.includes(b);
        b.element.classList.toggle('on', on);
        if (!on) continue;
        const [x, y, z] = b.at;
        const clip = project(matrix, [x + (b.walks ? walked : 0), y, z]);
        const px = (clip[0] / 2 + 0.5) * view.width;
        const half = b.element.offsetWidth / 2 + 10;
        const left = clamp(px, half, view.width - half);
        b.element.style.setProperty('--tail', `${clamp(px - left, 26 - half, half - 26)}px`);
        b.element.style.transform = `translate(${left}px, ${(0.5 - clip[1] / 2) * view.height}px)`;
      }

      document.getElementById('cue')?.classList.toggle('gone', scene > 0 || progress > 0.38);

      const { text } = copy[scene].subtitles.findLast((s) => progress >= s.from);
      if (text === shown) return;
      shown = text;
      subtitle.replaceChildren(...typed(text));
    },

    yell(text, x, y) {
      const element = bubble(text);
      element.className = 'on yell';
      element.style.transform = `translate(${x}px, ${y}px)`;
      setTimeout(() => element.remove(), 1100);
    },
  };
}

/** One element per character, each fading in a little later; Latin words are kept whole when the line wraps. */
function typed(text) {
  let i = 0;
  return text.split(/(\s+)/).map((word) => {
    const group = document.createElement('span');
    if (/^[\x21-\x7e“”’.,]+$/.test(word)) group.className = 'word';
    for (const char of word) {
      const element = document.createElement('i');
      element.textContent = char;
      element.style.animationDelay = `${i++ * 16}ms`;
      group.append(element);
    }
    return group;
  });
}

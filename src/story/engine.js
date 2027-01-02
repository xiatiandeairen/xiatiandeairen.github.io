// The WebGL2 side: owns buffers and programs, knows nothing about scrolling or copy.
// Every frame `simulate` moves the voxels towards a scene and `draw` paints them twice: depth from the sun, then the picture.
import { hash, lookAt, multiply, normalize } from './math.js';
import * as shaders from './shaders.js';
import { COLOR, STRIDE } from './voxels.js';

const FLOAT = 4;
const STATE = 12; // floats per voxel in the simulation buffers: position + size, velocity + seed, colour
const SHADOW = 2048;

const SUN = normalize([-0.55, 1, 0.62]);
const SUN_CAMERA = multiply(
  [1 / 125, 0, 0, 0, 0, 1 / 110, 0, 0, 0, 0, -2 / 380, 0, 0, 0, -390 / 380, 1],
  lookAt(SUN.map((v) => v * 200), [0, 0, 0]).matrix,
);

/** Returns undefined when the browser has no WebGL2. */
export function createEngine(canvas, palette) {
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
  if (!gl) return undefined;

  let colors;
  let table; // the palette as the simulation reads it: three floats per number in COLOR
  function setColors(next) {
    colors = next;
    table = new Float32Array((Object.keys(COLOR).length + 1) * 3);
    for (const [name, number] of Object.entries(COLOR)) table.set(colors[name], number * 3);
    if (count) return;
    // Until there is a picture the canvas looks like the page; untouched, it would be a black box.
    gl.clearColor(...colors.background.map((v) => v ** (1 / 2.2)), 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }
  let count = 0;
  setColors(palette);

  const simulation = program(gl, shaders.simulate, shaders.depth.fragment, ['oPosition', 'oVelocity', 'oColor']);
  const voxel = program(gl, shaders.voxel.vertex, shaders.voxel.fragment);
  const depth = program(gl, shaders.depth.vertex, shaders.depth.fragment);
  const floor = program(gl, shaders.floor.vertex, shaders.floor.fragment);
  const cube = buffer(gl, cubeVertices());
  const feedback = gl.createTransformFeedback();
  const { texture: shadow, framebuffer: shadowPass } = shadowMap(gl);

  let targets = [];
  let states = [];
  let simulationInputs = []; // [state][scene]
  let drawInputs = []; // [state]
  let current = 0;

  /** Takes what `arrange` returns for each scene. They all have the same number of voxels, so each one always has somewhere to fly to.
   * `more`: the first scene is the one on screen, `extend`ed; its voxels fly on and the new ones join them. */
  function setScenes(scenes, more = false) {
    targets.forEach((b) => gl.deleteBuffer(b));
    [...simulationInputs.flat(), ...drawInputs].forEach((v) => gl.deleteVertexArray(v));
    targets = scenes.map((scene) => buffer(gl, scene));
    const size = scenes[0].length / STRIDE;
    if (size !== count) {
      const start = scattered(scenes[0], size, table);
      const next = [0, 1].map(() => buffer(gl, start, gl.DYNAMIC_COPY));
      if (more) {
        gl.bindBuffer(gl.COPY_READ_BUFFER, states[current]);
        for (const state of next) {
          gl.bindBuffer(gl.COPY_WRITE_BUFFER, state);
          gl.copyBufferSubData(gl.COPY_READ_BUFFER, gl.COPY_WRITE_BUFFER, 0, 0, count * STATE * FLOAT);
        }
        // A buffer bound anywhere else cannot take what the simulation writes.
        gl.bindBuffer(gl.COPY_READ_BUFFER, null);
        gl.bindBuffer(gl.COPY_WRITE_BUFFER, null);
      }
      states.forEach((b) => gl.deleteBuffer(b));
      states = next;
      count = size;
    }

    simulationInputs = states.map((state) =>
      targets.map((target) =>
        vertexArray(gl, () => {
          attributes(gl, state, STATE, [[0, 4], [1, 4], [2, 4]]);
          attributes(gl, target, STRIDE, [[3, 4], [4, 4]]);
        })));
    drawInputs = states.map((state) =>
      vertexArray(gl, () => {
        attributes(gl, state, STATE, [[0, 4], [1, 4], [2, 4]], 1);
        attributes(gl, cube, 6, [[6, 3], [7, 3]]);
      }));
    return count;
  }

  function simulate({ scene, progress, dt, time, door, walk, ray, push, blast }) {
    const u = simulation.uniforms;
    const STEPS = 2;
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.useProgram(simulation.program);
    gl.uniform1f(u.uDt, dt / STEPS);
    gl.uniform1f(u.uProgress, progress);
    gl.uniform1f(u.uTime, time);
    gl.uniform1f(u.uDoor, door);
    gl.uniform1f(u.uWalk, walk.distance);
    gl.uniform1f(u.uWalking, walk.moving ? 1 : 0);
    gl.uniform1f(u.uPush, push);
    gl.uniform3f(u.uRayOrigin, ...ray.origin);
    gl.uniform3f(u.uRay, ...ray.direction);
    gl.uniform3fv(u['uPalette[0]'], table);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, feedback);
    for (let step = 0; step < STEPS; step++) {
      gl.uniform4f(u.uBlast, ...(blast && step === 0 ? [...blast, 300] : [0, 0, 0, 0]));
      gl.bindVertexArray(simulationInputs[current][scene]);
      gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, states[1 - current]);
      gl.beginTransformFeedback(gl.POINTS);
      gl.drawArrays(gl.POINTS, 0, count);
      gl.endTransformFeedback();
      current = 1 - current;
    }
    gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, null);
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);
    gl.disable(gl.RASTERIZER_DISCARD);
  }

  function draw({ camera, eye, ring, dark }) {
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.bindVertexArray(drawInputs[current]);

    gl.bindFramebuffer(gl.FRAMEBUFFER, shadowPass);
    gl.viewport(0, 0, SHADOW, SHADOW);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.useProgram(depth.program);
    gl.uniformMatrix4fv(depth.uniforms.uSunCamera, false, SUN_CAMERA);
    gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, count);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(...colors.background.map((v) => v ** (1 / 2.2)), 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.bindTexture(gl.TEXTURE_2D, shadow);
    for (const pass of [voxel, floor]) {
      const u = pass.uniforms;
      gl.useProgram(pass.program);
      gl.uniformMatrix4fv(u.uCamera, false, camera);
      gl.uniformMatrix4fv(u.uSunCamera, false, SUN_CAMERA);
      gl.uniform1i(u.uShadow, 0);
      gl.uniform3f(u.uSun, ...SUN);
      gl.uniform3f(u.uEye, ...eye);
      gl.uniform3f(u.uBackground, ...colors.background);
      gl.uniform1f(u.uDark, dark ? 1 : 0);
      if (pass === voxel) {
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, count);
      } else {
        gl.uniform4f(u.uRing, ...ring);
        gl.disable(gl.CULL_FACE);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
    }
  }

  return { setColors, setScenes, simulate, draw };
}

/** Repeats voxels (with size 0) until there are `size` of them, sorted left to right so morphs read as a sweep. */
export function arrange(scene, size, salt) {
  const n = scene.length / STRIDE;
  // One number holds where a voxel sorts and, below that, which one it is: numbers sort far faster than a list with a comparison.
  // They stay exact while x > −512 and (x + 538) · n < 2²⁸: about 380,000 voxels in a scene, where the fullest now has 110,000.
  const order = new Float64Array(n);
  for (let i = 0; i < n; i++) order[i] = Math.round((scene[i * STRIDE] + hash(i + salt) * 26 + 512) * 2 ** 25) * n + i;
  order.sort();

  const out = new Float32Array(size * STRIDE);
  for (let i = 0, previous = -1; i < size; i++) {
    const slot = Math.floor((i * n) / size);
    const [from, to] = [(order[slot] % n) * STRIDE, i * STRIDE];
    for (let k = 0; k < STRIDE - 1; k++) out[to + k] = scene[from + k];
    if (slot === previous) out[to + 3] = 0;
    out[to + STRIDE - 1] = hash(i);
    previous = slot;
  }
  return out;
}

/** Adds voxels of size 0 to an arranged scene until there are `size`, on its right, and leaves the others where they are. */
export function extend(arranged, size) {
  const n = arranged.length / STRIDE;
  const out = new Float32Array(size * STRIDE);
  out.set(arranged);
  for (let i = n; i < size; i++) {
    const from = (n - 1 - ((size - 1 - i) % n)) * STRIDE;
    out.set(arranged.subarray(from, from + STRIDE), i * STRIDE);
    out[i * STRIDE + 3] = 0;
    out[(i + 1) * STRIDE - 1] = hash(i);
  }
  return out;
}

/** The opening: voxels of the first scene, thrown in a wide ring around it. */
function scattered(scene, count, table) {
  const out = new Float32Array(count * STATE);
  for (let i = 0; i < count; i++) {
    const [radius, angle] = [hash(i + 9), hash(i + 99) * Math.PI * 2];
    const [from, to] = [i * STRIDE, i * STATE];
    out[to] = Math.cos(angle) * (60 + radius * 160);
    out[to + 1] = 20 + hash(i + 5) * 150;
    out[to + 2] = Math.sin(angle) * (60 + radius * 120) - 40;
    out[to + 3] = scene[from + 3];
    for (let k = 0; k < 3; k++) out[to + 8 + k] = table[scene[from + 4] * 3 + k];
  }
  return out;
}

/** 36 vertices of a unit cube: position, normal. */
function cubeVertices() {
  const out = [];
  for (let axis = 0; axis < 3; axis++)
    for (const side of [1, -1]) {
      const corners = [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]];
      for (const [i, j] of side > 0 ? corners : corners.map(([a, b]) => [b, a])) {
        const position = [0, 0, 0];
        const normal = [0, 0, 0];
        position[axis] = side / 2;
        position[(axis + 1) % 3] = i / 2;
        position[(axis + 2) % 3] = j / 2;
        normal[axis] = side;
        out.push(...position, ...normal);
      }
    }
  return new Float32Array(out);
}

function program(gl, vertex, fragment, outputs) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(p, shader);
  }
  if (outputs) gl.transformFeedbackVaryings(p, outputs, gl.INTERLEAVED_ATTRIBS);
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const uniforms = {};
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const { name } = gl.getActiveUniform(p, i);
    uniforms[name] = gl.getUniformLocation(p, name);
  }
  return { program: p, uniforms };
}

function buffer(gl, data, usage = gl.STATIC_DRAW) {
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, data, usage);
  return b;
}

function vertexArray(gl, describe) {
  const v = gl.createVertexArray();
  gl.bindVertexArray(v);
  describe();
  gl.bindVertexArray(null);
  return v;
}

/** Consecutive float attributes `[location, size]` of one interleaved buffer, `stride` floats per vertex. */
function attributes(gl, source, stride, layout, divisor = 0) {
  gl.bindBuffer(gl.ARRAY_BUFFER, source);
  let offset = 0;
  for (const [location, size] of layout) {
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location, size, gl.FLOAT, false, stride * FLOAT, offset * FLOAT);
    gl.vertexAttribDivisor(location, divisor);
    offset += size;
  }
}

function shadowMap(gl) {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SHADOW, SHADOW);
  for (const [name, value] of [
    [gl.TEXTURE_MIN_FILTER, gl.NEAREST],
    [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
    [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
  ])
    gl.texParameteri(gl.TEXTURE_2D, name, value);
  const framebuffer = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, texture, 0);
  gl.drawBuffers([gl.NONE]);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return { texture, framebuffer };
}

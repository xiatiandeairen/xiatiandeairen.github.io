// GLSL for the story. The simulation runs in a vertex shader whose outputs are written back to a buffer
// (transform feedback), so tens of thousands of springs never touch the CPU.
import { COLOR, GROUP } from './voxels.js';

const HEADER = '#version 300 es\nprecision highp float;\n';
const is = (group) => `(group > ${group - 0.5} && group < ${group + 0.5})`;

export const simulate = `${HEADER}
layout(location=0) in vec4 aPosition;   // xyz, size
layout(location=1) in vec4 aVelocity;   // xyz, seed
layout(location=2) in vec4 aColor;
layout(location=3) in vec4 tPosition;   // where this voxel belongs in the current scene
layout(location=4) in vec4 tLook;       // number of the colour, birth, group, seed
uniform float uDt, uProgress, uPush, uTime, uDoor, uWalk, uWalking;
uniform vec4 uBlast;                    // xyz, strength
uniform vec3 uRayOrigin, uRay, uPalette[${Object.keys(COLOR).length + 1}];
out vec4 oPosition, oVelocity, oColor;

void main() {
  vec3 target = tPosition.xyz, color = uPalette[int(tLook.x + .5)];
  float size = tPosition.w, group = tLook.z, seed = tLook.w;
  bool born = uProgress >= tLook.y;

  if (${is(GROUP.door)}) {              // shatters as uDoor goes 0 → 1
    float gone = smoothstep(seed * .6, seed * .6 + .4, uDoor);
    size *= 1. - gone;
    target += vec3(26. + seed * 50., 30. * seed, (seed - .5) * 70.) * gone;
  }
  if (${is(GROUP.hops)}) target.y += 24. + max(0., sin(uTime * 2. + target.x * .06)) * 5.;
  if (${is(GROUP.queue)}) {
    target.x += uWalk;
    target.y += abs(sin(uWalk * .35)) * 1.2 * uWalking;
  }
  if (${is(GROUP.finishes)}) {          // a robot turns red when its build is done
    if (born) color = uPalette[${COLOR.red}];
  } else if (!born) {
    size = 0.;
    target.y += 14. + seed * 10.;
  }

  vec3 position = aPosition.xyz, velocity = aVelocity.xyz;
  vec3 gap = target - position;
  float far = length(gap), stiffness = mix(22., 70., seed);

  // Damped spring home, with a pull that stops growing beyond 38 units and a swirl that differs per voxel.
  vec3 force = stiffness * gap * min(1., 38. / max(far, .001)) - velocity * 2. * sqrt(stiffness) * .78;
  force += cross(gap / max(far, .001), vec3(.25, 1., .15)) * min(far, 50.) * 9. * (seed - .35);

  // The pointer is a ray into the scene; voxels near it are pushed aside.
  vec3 fromRay = position - uRayOrigin;
  vec3 away = fromRay - uRay * dot(fromRay, uRay);
  float distance = length(away);
  force += (away / max(distance, .01) * .9 - uRay * .5 + vec3(0, .35, 0)) * exp(-distance * distance / 90.) * uPush * 2600.;

  if (uBlast.w > 0.) {
    vec3 out_ = position - uBlast.xyz;
    float r = length(out_);
    velocity += (out_ / max(r, .5) + vec3(0, .55, 0)) * uBlast.w * exp(-r / 34.) * (.5 + seed);
  }

  velocity += force * uDt;
  position += velocity * uDt;
  float ground = aPosition.w * .5;
  if (position.y < ground && size > 0.) {
    position.y = ground;
    if (velocity.y < 0.) velocity.y *= -.35;
    velocity.xz *= .94;
  }

  float ease = 1. - exp(-uDt * 7.);
  oPosition = vec4(position, mix(aPosition.w, size, ease));
  oVelocity = vec4(velocity, seed);
  oColor = vec4(mix(aColor.rgb, color, ease), 1);
}`;

/** Fast voxels tumble; resting ones sit straight. */
const TUMBLE = `
mat3 tumble(vec4 velocity) {
  float speed = length(velocity.xyz), angle = min(speed * .03, 3.1) * smoothstep(1.5, 14., speed);
  vec3 a = normalize(velocity.zxy + vec3(velocity.w - .5, .3, .2));
  float c = cos(angle), s = sin(angle), i = 1. - c;
  return mat3(c + a.x*a.x*i, a.y*a.x*i + a.z*s, a.z*a.x*i - a.y*s,
              a.x*a.y*i - a.z*s, c + a.y*a.y*i, a.z*a.y*i + a.x*s,
              a.x*a.z*i + a.y*s, a.y*a.z*i - a.x*s, c + a.z*a.z*i);
}`;

// Depth is compared here instead of with a hardware shadow sampler: Safari in the iOS simulator returned
// "in shadow" everywhere with sampler2DShadow.
const LIGHTING = `
uniform highp sampler2D uShadow;
uniform vec3 uSun, uEye, uBackground;
uniform float uDark;
float lit(vec4 fromSun) {
  vec3 p = fromSun.xyz * .5 + .5;
  if (p.x < 0. || p.x > 1. || p.y < 0. || p.y > 1. || p.z > 1.) return 1.;
  float sum = 0.;
  for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++)
    sum += step(p.z - .0014, texture(uShadow, p.xy + vec2(x, y) * 1.2 / float(textureSize(uShadow, 0).x)).r);
  return sum / 25.;
}
vec3 display(vec3 linear) { return pow(clamp(linear, 0., 1.), vec3(1. / 2.2)); }`;

export const voxel = {
  vertex: `${HEADER}
layout(location=0) in vec4 aPosition;
layout(location=1) in vec4 aVelocity;
layout(location=2) in vec4 aColor;
layout(location=6) in vec3 aCorner;
layout(location=7) in vec3 aNormal;
uniform mat4 uCamera, uSunCamera;
out vec3 world, normal, color, corner;
out vec4 fromSun;
out float open;
${TUMBLE}
void main() {
  mat3 turn = tumble(aVelocity);
  world = aPosition.xyz + turn * aCorner * aPosition.w;
  normal = turn * aNormal;
  color = aColor.rgb;
  corner = aCorner;
  fromSun = uSunCamera * vec4(world + normal * .4, 1);
  open = smoothstep(-2., 16., world.y);
  gl_Position = uCamera * vec4(world, 1);
}`,
  fragment: `${HEADER}
in vec3 world, normal, color, corner;
in vec4 fromSun;
in float open;
out vec4 pixel;
${LIGHTING}
void main() {
  vec3 view = normalize(uEye - world);

  // Round the edges: tilt the normal outwards where the second-largest coordinate nears the cube's border.
  vec3 q = abs(corner);
  float largest = max(q.x, max(q.y, q.z)), second = q.x + q.y + q.z - largest - min(q.x, min(q.y, q.z));
  float edge = smoothstep(.40, .5, second);
  vec3 n = normalize(normalize(normal) + sign(corner) * edge * .35 * step(.40, q));

  float sun = max(dot(n, uSun), 0.) * lit(fromSun);
  float shine = pow(max(dot(n, normalize(uSun + view)), 0.), 48.) * sun;
  float rim = pow(1. - max(dot(n, view), 0.), 4.);
  vec3 sky = mix(vec3(.62, .66, .74), vec3(.20, .24, .34), uDark);
  vec3 ground = mix(vec3(.55, .52, .50), vec3(.05, .05, .07), uDark);
  vec3 ambient = mix(ground, sky, n.y * .5 + .5) * mix(.55, 1., open);

  vec3 c = color * (ambient * .62 + vec3(1., .96, .9) * sun * 1.05) + shine * .28 + rim * sky * .16 * open;
  pixel = vec4(display(c * (1. - edge * .10)), 1);
}`,
};

export const depth = {
  vertex: `${HEADER}
layout(location=0) in vec4 aPosition;
layout(location=1) in vec4 aVelocity;
layout(location=6) in vec3 aCorner;
uniform mat4 uSunCamera;
${TUMBLE}
void main() { gl_Position = uSunCamera * vec4(aPosition.xyz + tumble(aVelocity) * aCorner * aPosition.w, 1); }`,
  fragment: `${HEADER}void main() {}`,
};

export const floor = {
  vertex: `${HEADER}
uniform mat4 uCamera, uSunCamera;
out vec3 world;
out vec4 fromSun;
void main() {
  vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2. - 1.;
  world = vec3(q.x * 700., 0., q.y * 700.);
  fromSun = uSunCamera * vec4(world, 1);
  gl_Position = uCamera * vec4(world, 1);
}`,
  fragment: `${HEADER}
in vec3 world;
in vec4 fromSun;
out vec4 pixel;
uniform vec4 uRing;                     // centre x, z · radius · strength
${LIGHTING}
void main() {
  float r = length(world.xz), fade = 1. - smoothstep(90., 230., r);
  vec3 c = uBackground * mix(1., mix(.50, .38, uDark) + mix(.50, .62, uDark) * lit(fromSun), fade);
  c += uBackground * uDark * fade * .9 * exp(-r * r / 5200.);
  vec2 cell = abs(fract(world.xz / 12.) - .5);
  float line = smoothstep(.485, .5, max(cell.x, cell.y));
  c = mix(c, uBackground * mix(.86, 2.2, uDark), line * fade * .55);
  float off = length(world.xz - uRing.xy) - uRing.z, ring = exp(-off * off / 60.) * uRing.w;
  c = mix(c, mix(vec3(.80, .10, .07), vec3(1., .16, .12), uDark), ring * (.25 + line * .75) * fade);
  pixel = vec4(display(c), 1);
}`,
};

/**
 * ReelEngine — Motion Choreography, Closed-Form Springs & 2.5D Camera Rig
 * (renderer/motion_choreography.js)
 *
 * 100% deterministic pure functions of time `t` (zero Date.now, zero Math.random,
 * zero requestAnimationFrame loops) so any sub-frame renders identically.
 */

export function clamp(v, lo = 0, hi = 1) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function lerp(a, b, u) {
  return a + (b - a) * u;
}

export const Ease = {
  linear: (t) => clamp(t),
  // Long-tailed arrival ease: fast entry, velvety deceleration
  expoOut: (t) => {
    const x = clamp(t);
    return x >= 1 ? 1 : 1 - Math.pow(2, -10 * x);
  },
  power4Out: (t) => {
    const x = clamp(t);
    return 1 - Math.pow(1 - x, 4);
  },
  // Symmetric camera move / color flood
  power2InOut: (t) => {
    const x = clamp(t);
    return x < 0.5 ? 2 * x * x : 1 - Math.pow(-2 * x + 2, 2) / 2;
  },
  // Accelerating exit / zoom-through (40-50% shorter than arrival)
  power3In: (t) => {
    const x = clamp(t);
    return x * x * x;
  },
  // Subtle overshoot pop for badges/chips
  backOut: (t, s = 1.35) => {
    const x = clamp(t) - 1;
    return 1 + (s + 1) * x * x * x + s * x * x;
  },
};

/**
 * Closed-form analytical damped harmonic oscillator (spring physics).
 * Evaluates displacement x(t) from 0 -> 1 with zero numerical integration drift.
 *
 * Damping ratio zeta = damping / (2 * sqrt(stiffness * mass)):
 *   zeta ~ 0.75-0.85 : crisp, premium UI settle
 *   zeta ~ 0.50-0.65 : lively playful pop
 *   zeta >= 1.0      : critically/over-damped (no overshoot)
 */
export function spring(t, { stiffness = 240, damping = 22, mass = 1 } = {}) {
  if (t <= 0) return 0;
  const w0 = Math.sqrt(stiffness / mass);
  const zeta = damping / (2 * Math.sqrt(stiffness * mass));

  if (zeta < 1) {
    const wd = w0 * Math.sqrt(1 - zeta * zeta);
    const env = Math.exp(-zeta * w0 * t);
    return 1 - env * (Math.cos(wd * t) + (zeta / Math.sqrt(1 - zeta * zeta)) * Math.sin(wd * t));
  }
  if (Math.abs(zeta - 1) < 1e-4) {
    return 1 - Math.exp(-w0 * t) * (1 + w0 * t);
  }
  const s = Math.sqrt(zeta * zeta - 1);
  const r1 = -w0 * (zeta - s);
  const r2 = -w0 * (zeta + s);
  const c2 = r1 / (r1 - r2);
  const c1 = 1 - c2;
  return 1 - (c1 * Math.exp(r1 * t) + c2 * Math.exp(r2 * t));
}

export function remap(t, inStart, inEnd, outStart, outEnd, ease = Ease.linear) {
  if (inEnd === inStart) return t >= inEnd ? outEnd : outStart;
  const u = clamp((t - inStart) / (inEnd - inStart), 0, 1);
  return lerp(outStart, outEnd, ease(u));
}

/**
 * Staggered arrival with 30-50% overlap.
 */
export function staggerSpring(t, start, index, stepSec = 0.08, springOpts = { stiffness: 260, damping: 21, mass: 1 }) {
  return spring(t - (start + index * stepSec), springOpts);
}

/**
 * Seeded deterministic PRNG (Mulberry32) for procedural grain/particles.
 */
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Deterministic 2.5D Parallax Camera Rig.
 * Returns CSS 3D transforms for Background, Midground (sandwiched typography/HUD),
 * and Foreground (RGBA cutout subject) given virtual camera state.
 */
export function compute25DTransforms({ camX = 0, camY = 0, zoom = 1, tiltX = 0, tiltY = 0, roll = 0 }) {
  return {
    bg: `translate3d(${(-camX * 0.35).toFixed(2)}px, ${(-camY * 0.35).toFixed(2)}px, 0) scale(${(1.06 + (zoom - 1) * 0.45).toFixed(4)}) rotate(${(roll * 0.35).toFixed(3)}deg)`,
    mid: `translate3d(${(-camX * 0.78).toFixed(2)}px, ${(-camY * 0.78).toFixed(2)}px, 0) scale(${(1.0 + (zoom - 1) * 0.88).toFixed(4)}) rotate(${(roll * 0.7).toFixed(3)}deg)`,
    fg: `perspective(1200px) translate3d(${(-camX * 1.28).toFixed(2)}px, ${(-camY * 1.28).toFixed(2)}px, 0) scale(${(1.0 + (zoom - 1) * 1.32).toFixed(4)}) rotateX(${tiltX.toFixed(3)}deg) rotateY(${tiltY.toFixed(3)}deg) rotate(${roll.toFixed(3)}deg)`,
  };
}

/**
 * Motivated transition calculators:
 *   - whipPan: fast horizontal/vertical smear between two scenes
 *   - zoomThrough: card/portal expands past frame bounds to reveal next world
 *   - irisReveal: circular clip-path opening from a focal anchor
 */
export function whipPanOffset(t, cutTime, halfDur = 0.16, distance = 1120) {
  if (t < cutTime - halfDur) return { outX: 0, inX: distance, active: false };
  if (t > cutTime + halfDur) return { outX: -distance, inX: 0, active: false };
  if (t < cutTime) {
    const u = (t - (cutTime - halfDur)) / halfDur;
    const p = Ease.power3In(u);
    return { outX: -distance * p, inX: distance, active: true };
  }
  const u = (t - cutTime) / halfDur;
  const p = Ease.expoOut(u);
  return { outX: -distance, inX: distance * (1 - p), active: true };
}

export function irisClip(t, start, dur = 0.32, cx = 50, cy = 50) {
  const p = Ease.expoOut((t - start) / dur);
  const radius = (p * 135).toFixed(2);
  return `circle(${radius}% at ${cx}% ${cy}%)`;
}

/**
 * Smooth energy lookup from Music-as-Clock per-frame curve.
 */
export function sampleEnergy(energyCurve, t, fps = 30) {
  if (!energyCurve || !energyCurve.length) return 0.3;
  const f = t * fps;
  const i0 = clamp(Math.floor(f), 0, energyCurve.length - 1);
  const i1 = clamp(i0 + 1, 0, energyCurve.length - 1);
  return lerp(energyCurve[i0], energyCurve[i1], f - Math.floor(f));
}

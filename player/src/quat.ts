import type { QuatWXYZ, Vec3 } from "./frames.ts";

/** Quaternions [w, x, y, z] and vectors, in the engine's world axes. */
export const qmul = (a: QuatWXYZ, b: QuatWXYZ): QuatWXYZ => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
];
export const qconj = (q: QuatWXYZ): QuatWXYZ => [q[0], -q[1], -q[2], -q[3]];
export const qnorm = (q: readonly number[]): QuatWXYZ => {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
};
export const qrot = (q: QuatWXYZ, v: readonly number[]): Vec3 => {
  const [w, x, y, z] = q;
  // v + 2 u x (u x v + w v)
  const cx = y * v[2] - z * v[1] + w * v[0];
  const cy = z * v[0] - x * v[2] + w * v[1];
  const cz = x * v[1] - y * v[0] + w * v[2];
  return [v[0] + 2 * (y * cz - z * cy), v[1] + 2 * (z * cx - x * cz), v[2] + 2 * (x * cy - y * cx)];
};
export const qaxis = (axis: readonly number[], deg: number): QuatWXYZ => {
  const n = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const h = (deg * Math.PI) / 360;
  const s = Math.sin(h) / n;
  return [Math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s];
};
export const add = (a: readonly number[], b: readonly number[]): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: readonly number[], b: readonly number[]): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

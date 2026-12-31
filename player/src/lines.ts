import { toThreeAxes, type QuatXYZW, type Vec3 } from "./frames.ts";
import type { Line } from "./scene.ts";

/** Thinnest line drawn (m): a cable of 3 mm would vanish at the default camera distance. */
export const MIN_LINE_RADIUS = 0.005;

/**
 * Where a unit cylinder (along three's Y, one metre long, centred on its origin) goes to join two
 * engine points: its centre, turn and length, in three's axes.
 */
export function segmentPose(a: readonly number[], b: readonly number[]): { pos: Vec3; quat: QuatXYZW; length: number } {
  const p = toThreeAxes(a), q = toThreeAxes(b);
  const d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
  const length = Math.hypot(d[0], d[1], d[2]);
  const pos: Vec3 = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
  if (length < 1e-9) return { pos, quat: [0, 0, 0, 1], length: 0 };
  const [x, y, z] = d.map((v) => v / length);
  if (y < -1 + 1e-9) return { pos, quat: [1, 0, 0, 0], length };
  // the shortest turn from +Y to (x, y, z): axis Y x d = (z, 0, -x), w = 1 + y
  const n = Math.hypot(z, x, 1 + y);
  return { pos, quat: [z / n, 0, (0 - x) / n, (1 + y) / n], length };
}

/** The end of a cable's or a band's line that something outside the hands holds, or null. */
export function anchorPoint(line: Line, frame: number): Vec3 | null {
  return line.anchor && line.anchor !== "feet" ? toThreeAxes(line.points[frame][1]) : null;
}

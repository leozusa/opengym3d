import type { QuatWXYZ, Vec3 } from "./frames.ts";
import type { SceneBundle } from "./scene.ts";
import { add, qaxis, qconj, qmul, qnorm, qrot, sub } from "./quat.ts";

/**
 * What the body holds, in an approximate pose. In the compiled motion a grip ties the object to the hand; a pose
 * made by turning joints has to take it along, or the hand would turn inside a dumbbell that stays where it was.
 *
 *   one hand            the object keeps its place in the hand (a kettlebell that swings only its point in it)
 *   on the back         it goes with the trunk, whatever the hands on it do
 *   both hands          halfway between the two palms, along the line that joins them, rolled as both hands roll
 */
export type Rigid = { pos: Vec3; quat: QuatWXYZ };
type Move = { turn: QuatWXYZ; from: Vec3; to: Vec3 };
type At = (body: string) => Rigid | null;

/** The parts of a prop that are held or carried; the others (a bench, a mat, a fixed bar) stay where they are. */
const HELD = new Set(["handle", "shaft", "grip", "rope", "horns"]);
/** An end of a rope or a band this near a palm is in that hand (m). */
const IN_HAND = 0.07;
const NONE: QuatWXYZ = [1, 0, 0, 0];

const apply = (m: Move, p: readonly number[]): Vec3 => add(m.to, qrot(m.turn, sub(p, m.from)));
const mid = (a: Vec3, b: Vec3): Vec3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const dot = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (v: Vec3): Vec3 => {
  const n = Math.hypot(...v) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
};

/** The shortest turn from one direction to another. */
function swing(a: Vec3, b: Vec3): QuatWXYZ {
  const w = 1 + dot(a, b);
  if (w < 1e-9) return NONE;
  return qnorm([w, a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]);
}

/** How far (deg) a turn goes round an axis. */
function roll(q: QuatWXYZ, axis: Vec3): number {
  const s = dot([q[1], q[2], q[3]], axis);
  const deg = (2 * Math.atan2(s, q[0]) * 180) / Math.PI;
  return deg > 180 ? deg - 360 : deg < -180 ? deg + 360 : deg;
}

type Grip = { move: Move; hand: boolean; free: boolean };

/** Moves the props and the line ends of ``out`` (the recorded pose) with the bodies that hold them. */
export function carry(b: SceneBundle, frame: number, before: At, after: At,
                      out: { geomPos: Vec3[]; geomQuat: QuatWXYZ[]; lines: [Vec3, Vec3][] }): void {
  const held = new Map<string, Grip[]>();
  for (const c of b.contacts) {
    const [root, name, part] = c.on.split(".");
    if (root !== "prop" || !HELD.has(part) || c.lock === "none" || !c.frames.some(([a, z]) => a <= frame && frame <= z)) continue;
    const patch = b.skeleton.patches[c.site];
    const was = patch && before(patch.body);
    const is = patch && after(patch.body);
    if (!patch || !was || !is) continue;
    const sum = patch.points.reduce<Vec3>((s, p) => add(s, p), [0, 0, 0]);
    const point = sum.map((v) => v / patch.points.length);
    const move: Move = { turn: qnorm(qmul(is.quat, qconj(was.quat))), from: add(was.pos, qrot(was.quat, point)), to: add(is.pos, qrot(is.quat, point)) };
    const key = `prop.${name}`;
    held.set(key, [...(held.get(key) ?? []), { move, hand: c.site.startsWith("palm_center."), free: c.lock === "position" }]);
  }
  for (const [prop, grips] of held) {
    const move = together(grips);
    b.geoms.forEach((g, k) => {
      if (g.segment !== prop) return;
      out.geomPos[k] = apply(move, out.geomPos[k]);
      const q = qmul(move.turn, out.geomQuat[k]);
      out.geomQuat[k] = q[0] < 0 ? [-q[0], -q[1], -q[2], -q[3]] : q;
    });
    (b.lines ?? []).forEach((l, k) => {
      if (l.prop !== prop && `prop.${l.prop}` !== prop) return;
      if (l.kind === "rail") return;
      out.lines[k] = out.lines[k].map((p, end) => {
        if (end === 1 && l.anchor) return p;                       // the pulley, the point or the feet
        const own = grips.find((g) => g.hand && Math.hypot(...sub(p, g.move.from)) < IN_HAND);
        return apply(own ? own.move : move, p);
      }) as [Vec3, Vec3];
    });
  }
}

function together(grips: Grip[]): Move {
  const body = grips.find((g) => !g.hand);
  if (body) return body.move;
  if (grips.length === 1) return grips[0].free ? { ...grips[0].move, turn: NONE } : grips[0].move;
  const [a, c] = grips.map((g) => g.move);
  const axis = unit(sub(c.to, a.to));
  const lean = swing(unit(sub(c.from, a.from)), axis);
  const by = grips.some((g) => g.free) ? 0 : (roll(qmul(a.turn, qconj(lean)), axis) + roll(qmul(c.turn, qconj(lean)), axis)) / 2;
  return { turn: qnorm(qmul(qaxis(axis, by), lean)), from: mid(a.from, c.from), to: mid(a.to, c.to) };
}

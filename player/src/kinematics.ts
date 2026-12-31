import type { QuatWXYZ, Vec3 } from "./frames.ts";
import type { Joint, SceneBundle } from "./scene.ts";

/**
 * Forward kinematics of the bundle's skeleton: the pose of every body geom at a frame from the
 * recorded hinge angles, with some degrees of freedom replaced. Positions are metres and
 * quaternions [w, x, y, z] in the engine's world axes, the same as `bundle.frames`.
 */
export type Pose = { geomPos: Vec3[]; geomQuat: QuatWXYZ[] };

const qmul = (a: QuatWXYZ, b: QuatWXYZ): QuatWXYZ => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
];
const qconj = (q: QuatWXYZ): QuatWXYZ => [q[0], -q[1], -q[2], -q[3]];
const qnorm = (q: readonly number[]): QuatWXYZ => {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
};
const qrot = (q: QuatWXYZ, v: readonly number[]): Vec3 => {
  const [w, x, y, z] = q;
  // v + 2 u x (u x v + w v)
  const cx = y * v[2] - z * v[1] + w * v[0];
  const cy = z * v[0] - x * v[2] + w * v[1];
  const cz = x * v[1] - y * v[0] + w * v[2];
  return [v[0] + 2 * (y * cz - z * cy), v[1] + 2 * (z * cx - x * cz), v[2] + 2 * (x * cy - y * cx)];
};
const qaxis = (axis: readonly number[], deg: number): QuatWXYZ => {
  const n = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const h = (deg * Math.PI) / 360;
  const s = Math.sin(h) / n;
  return [Math.cos(h), axis[0] * s, axis[1] * s, axis[2] * s];
};
const add = (a: readonly number[], b: readonly number[]): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: readonly number[], b: readonly number[]): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

type Index = {
  hinge: Map<string, number>; // dof -> column of frames.joints
  joint: Map<string, Joint>;
  hingesOf: Map<string, { j: Joint; col: number }[]>;
  virtualOf: Map<string, Joint[]>;
  geomsOfBody: Map<string, { k: number; pos: number[]; quat: number[] }[]>;
};
const indexes = new WeakMap<SceneBundle, Index>();

function indexOf(b: SceneBundle): Index {
  let ix = indexes.get(b);
  if (ix) return ix;
  const sk = b.skeleton;
  const byId = new Map(b.geoms.map((g, k) => [g.id, k]));
  ix = { hinge: new Map(), joint: new Map(), hingesOf: new Map(), virtualOf: new Map(), geomsOfBody: new Map() };
  let col = 0;
  for (const j of sk.joints) {
    ix.joint.set(j.dof, j);
    if (j.virtual) {
      ix.virtualOf.set(j.body, [...(ix.virtualOf.get(j.body) ?? []), j]);
    } else {
      ix.hinge.set(j.dof, col);
      ix.hingesOf.set(j.body, [...(ix.hingesOf.get(j.body) ?? []), { j, col }]);
      col++;
    }
  }
  for (const g of sk.geoms) {
    const k = byId.get(g.id);
    if (k === undefined) continue;
    ix.geomsOfBody.set(g.body, [...(ix.geomsOfBody.get(g.body) ?? []), { k, pos: g.pos, quat: g.quat }]);
  }
  indexes.set(b, ix);
  return ix;
}

/** The range of a DOF in the units of its measure (degrees): the hinge range, mirrored when the measure is the negated hinge. */
export function measureRange(b: SceneBundle, dof: string): [number, number] {
  const j = indexOf(b).joint.get(dof);
  if (!j) throw new RangeError(`unknown degree of freedom: ${dof}`);
  if (!j.range) return [-Infinity, Infinity];
  const [a, c] = [j.range[0] * j.sign, j.range[1] * j.sign];
  return a <= c ? [a, c] : [c, a];
}

type World = Map<string, { pos: Vec3; quat: QuatWXYZ }>;

type JointFrame = { pos: Vec3; quat: QuatWXYZ };

function walk(
  b: SceneBundle,
  frame: number,
  hingeDeg: number[],
  virtualDelta: Map<string, number>,
  rec?: Map<string, JointFrame>,
): World {
  const ix = indexOf(b);
  const out: World = new Map();
  for (const body of b.skeleton.bodies) {
    let pos: Vec3;
    let quat: QuatWXYZ;
    if (body.parent === null) {
      pos = b.frames.root.pos[frame] as Vec3;
      quat = qnorm(b.frames.root.quat[frame]);
    } else {
      const p = out.get(body.parent)!;
      pos = add(p.pos, qrot(p.quat, body.pos));
      quat = qmul(p.quat, body.quat as QuatWXYZ);
    }
    for (const { j, col } of ix.hingesOf.get(body.name) ?? []) {
      const anchor = add(pos, qrot(quat, j.pos));
      rec?.set(j.dof, { pos: anchor, quat: qnorm(quat) });
      quat = qmul(quat, qaxis(j.axis, hingeDeg[col]));
      pos = sub(anchor, qrot(quat, j.pos));
    }
    const virt = ix.virtualOf.get(body.name);
    if (virt && rec) {
      const pivot = add(pos, qrot(quat, virt[0].pos));
      for (const j of virt) rec.set(j.dof, { pos: pivot, quat: out.get(j.frame!)!.quat });
    }
    if (virt && virt.some((j) => virtualDelta.get(j.dof))) {
      // controls turn the humerus about axes fixed in another body (the thorax), about its pivot
      let r: QuatWXYZ = [1, 0, 0, 0];
      let frameBody = out.get(virt[0].frame!)!;
      for (const j of virt) {
        const d = virtualDelta.get(j.dof);
        if (d) r = qmul(r, qaxis(j.axis, d));
        frameBody = out.get(j.frame!)!;
      }
      const t = frameBody.quat;
      const worldTurn = qmul(qmul(t, r), qconj(t));
      const pivot = add(pos, qrot(quat, virt[0].pos));
      quat = qmul(worldTurn, quat);
      pos = sub(pivot, qrot(quat, virt[0].pos));
    }
    out.set(body.name, { pos, quat: qnorm(quat) });
  }
  return out;
}

function centroid(b: SceneBundle, world: World, site: string): Vec3 | null {
  const patch = b.skeleton.patches[site];
  const w = patch && world.get(patch.body);
  if (!patch || !w) return null;
  const c: Vec3 = [0, 0, 0];
  for (const p of patch.points) {
    const q = add(w.pos, qrot(w.quat, p));
    c[0] += q[0]; c[1] += q[1]; c[2] += q[2];
  }
  const n = patch.points.length || 1;
  return [c[0] / n, c[1] / n, c[2] / n];
}

/** The first locked contact on the frame that rests on the floor (any locked one when none does). */
function anchorSite(b: SceneBundle, frame: number): string | null {
  const live = b.contacts.filter(
    (c) => c.lock !== "none" && b.skeleton.patches[c.site] && c.frames.some(([a, z]) => a <= frame && frame <= z),
  );
  return (live.find((c) => c.on === "floor") ?? live[0])?.site ?? null;
}

function solve(b: SceneBundle, frame: number, overrides: Record<string, number>) {
  if (!Number.isInteger(frame) || frame < 0 || frame >= b.n_frames) throw new RangeError(`frame ${frame} is outside the motion`);
  const ix = indexOf(b);
  const hingeDeg = [...b.frames.joints[frame]];
  const delta = new Map<string, number>();
  for (const [dof, raw] of Object.entries(overrides)) {
    const j = ix.joint.get(dof);
    if (!j) throw new RangeError(`unknown degree of freedom: ${dof}`);
    if (!Number.isFinite(raw)) throw new RangeError(`${dof}: ${String(raw)} is not a number`);
    const [lo, hi] = measureRange(b, dof);
    const v = Math.min(Math.max(raw, lo), hi);
    if (j.virtual) {
      const now = b.series[j.measure ?? dof]?.values[frame];
      if (now === null || now === undefined) throw new RangeError(`${dof}: the motion does not record this angle on frame ${frame}`);
      delta.set(dof, v - now);
    } else {
      hingeDeg[ix.hinge.get(dof)!] = v / j.sign;
    }
  }
  const exact = Object.keys(overrides).length === 0;
  const world = walk(b, frame, hingeDeg, delta);
  let shift: Vec3 = [0, 0, 0];
  if (!exact) {
    const site = anchorSite(b, frame);
    if (site) {
      const before = centroid(b, walk(b, frame, b.frames.joints[frame], new Map()), site)!;
      const after = centroid(b, world, site)!;
      shift = sub(before, after);
    }
  }
  return { world, shift };
}

/**
 * The pose of every geom at `frame` with `overrides` (degrees of the measure, keyed by DOF name)
 * replacing the recorded angles. Each value is clamped to the DOF's range. The root is shifted so
 * the first locked support contact active on the frame keeps its world position: feet stay on the
 * floor, hands on the mat. Geoms outside the skeleton (the floor, props) keep their recorded pose.
 */
export function poseFrame(b: SceneBundle, frame: number, overrides: Record<string, number>): Pose {
  const ix = indexOf(b);
  const { world, shift } = solve(b, frame, overrides);
  const geomPos: Vec3[] = b.frames.pos[frame].map((p) => [p[0], p[1], p[2]] as Vec3);
  const geomQuat: QuatWXYZ[] = b.frames.quat[frame].map((q) => [q[0], q[1], q[2], q[3]] as QuatWXYZ);
  for (const [body, list] of ix.geomsOfBody) {
    const w = world.get(body)!;
    for (const g of list) {
      geomPos[g.k] = add(add(w.pos, qrot(w.quat, g.pos)), shift);
      const q = qmul(w.quat, g.quat as QuatWXYZ);
      geomQuat[g.k] = q[0] < 0 ? [-q[0], -q[1], -q[2], -q[3]] : q;
    }
  }
  return { geomPos, geomQuat };
}

/** World position (centroid of the contact points) of a contact site under the same overrides as `poseFrame`. */
export function patchPoint(b: SceneBundle, frame: number, overrides: Record<string, number>, site: string): Vec3 {
  const { world, shift } = solve(b, frame, overrides);
  const c = centroid(b, world, site);
  if (!c) throw new RangeError(`unknown contact site: ${site}`);
  return add(c, shift);
}

/** The joint as the skeleton describes it; throws on an unknown DOF. */
export function jointOf(b: SceneBundle, dof: string): Joint {
  const j = indexOf(b).joint.get(dof);
  if (!j) throw new RangeError(`unknown degree of freedom: ${dof}`);
  return j;
}

/**
 * The angle of a DOF on `frame` in the units of its measure (degrees) with `overrides` applied
 * (not clamped), or null when the motion does not record it on that frame.
 */
export function measureValue(b: SceneBundle, frame: number, overrides: Record<string, number>, dof: string): number | null {
  const j = jointOf(b, dof);
  if (overrides[dof] !== undefined) return overrides[dof];
  if (j.virtual) return b.series[j.measure ?? dof]?.values[frame] ?? null;
  return b.frames.joints[frame][indexOf(b).hinge.get(dof)!] * j.sign;
}

/**
 * Where a DOF turns: the world pivot (shifted like `poseFrame`) and the world orientation of the
 * frame its axis is expressed in, just before this DOF turns. The ring of a DOF is drawn here, so
 * it does not turn with the DOF itself. A joint drawn elsewhere (``at``) has its ring at that pivot.
 */
export function jointFrameAt(b: SceneBundle, frame: number, overrides: Record<string, number>, dof: string): { pos: Vec3; quat: QuatWXYZ } {
  jointOf(b, dof);
  const ix = indexOf(b);
  const hingeDeg = [...b.frames.joints[frame]];
  const delta = new Map<string, number>();
  for (const [name, raw] of Object.entries(overrides)) {
    const j = ix.joint.get(name);
    if (!j || !Number.isFinite(raw)) continue;
    const [lo, hi] = measureRange(b, name);
    const v = Math.min(Math.max(raw, lo), hi);
    if (j.virtual) {
      const now = b.series[j.measure ?? name]?.values[frame];
      if (now !== null && now !== undefined) delta.set(name, v - now);
    } else hingeDeg[ix.hinge.get(name)!] = v / j.sign;
  }
  const rec = new Map<string, JointFrame>();
  walk(b, frame, hingeDeg, delta, rec);
  const { shift } = solve(b, frame, overrides);
  const r = rec.get(dof)!;
  const at = rec.get(jointOf(b, dof).at ?? dof) ?? r; // the forearm's turn is drawn at the wrist
  return { pos: add(at.pos, shift), quat: r.quat };
}

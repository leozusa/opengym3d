import * as THREE from "three";
import { jointOf, measureRange, measureValue } from "./kinematics.ts";
import type { Joint, SceneBundle } from "./scene.ts";

/**
 * Pure helpers of the rotation rings. A ring lies in the plane perpendicular to the hinge axis,
 * drawn in the frame of the parent segment; its angle runs counter-clockwise about the axis and
 * the zero of the DOF points along the limb (ring angle -90 degrees).
 */

/** The part of a Joint the ring maths needs. */
export type DofLike = Pick<Joint, "sign"> & { virtual?: boolean };

/** Hinge angle of a value of the measure; the virtual (control) joints turn by the measure itself. */
const turn = (dof: DofLike, value: number): number => value * (dof.virtual ? 1 : dof.sign);

/** Angle (degrees, counter-clockwise from the ring's local +x) at which a value of the DOF sits on its ring. */
export function ringAngle(dof: DofLike, value: number): number {
  return -90 + turn(dof, value);
}

const wrap180 = (a: number): number => {
  let d = a % 360;
  if (d > 180) d -= 360;
  if (d <= -180) d += 360;
  return d;
};

/**
 * Change of the DOF's value (degrees of the measure) for a pointer move from `prevScreenAngle` to
 * `screenAngle` (degrees, counter-clockwise on screen). `facingSign` is +1 when the ring's axis
 * points toward the camera, so that screen and ring turn the same way, and -1 when it points away.
 */
export function valueFromDrag(dof: DofLike, prevScreenAngle: number, screenAngle: number, facingSign: number, sensitivity: number): number {
  return wrap180(screenAngle - prevScreenAngle) * facingSign * turn(dof, 1) * sensitivity;
}

/**
 * The rotation that tips a ring plane toward the camera when it is closer than `minDeg` to edge-on
 * (the angle between the plane and the line of sight), just far enough to reach `minDeg`; null when
 * it is already seen at least that open. `normal` and `toCamera` need not be unit length.
 */
export function tiltToward(normal: THREE.Vector3, toCamera: THREE.Vector3, minDeg = 35): THREE.Quaternion | null {
  const n = normal.clone().normalize();
  const t = toCamera.clone().normalize();
  const c = n.dot(t);
  const open = (Math.asin(Math.min(1, Math.abs(c))) * 180) / Math.PI;
  if (open >= minDeg) return null;
  const axis = new THREE.Vector3().crossVectors(n, t);
  if (axis.lengthSq() < 1e-12) return null;
  const have = Math.acos(Math.min(1, Math.abs(c)));
  const want = Math.PI / 2 - (minDeg * Math.PI) / 180;
  return new THREE.Quaternion().setFromAxisAngle(axis.normalize(), (have - want) * (c < 0 ? -1 : 1));
}

/** Unit axis, and unit vector at zero of the DOF, both in the frame the axis is expressed in. */
export function ringBasis(b: SceneBundle, dof: string): { x: [number, number, number]; y: [number, number, number]; z: [number, number, number] } {
  const j = jointOf(b, dof);
  const z = new THREE.Vector3(...(j.axis as [number, number, number])).normalize();
  // the direction of the limb: from the pivot to the nearest descendant that is not on the axis
  const bodies = b.skeleton.bodies;
  const pivot = new THREE.Vector3(...(j.pos as [number, number, number]));
  const queue: { name: string; off: THREE.Vector3 }[] = [{ name: j.body, off: new THREE.Vector3() }];
  let ref: THREE.Vector3 | null = null;
  for (let i = 0; i < queue.length && !ref; i++) {
    for (const c of bodies.filter((x) => x.parent === queue[i].name)) {
      const off = queue[i].off.clone().add(new THREE.Vector3(...(c.pos as [number, number, number])));
      const d = off.clone().sub(pivot);
      d.addScaledVector(z, -d.dot(z));
      if (d.length() > 5e-3) {
        ref = d.normalize();
        break;
      }
      queue.push({ name: c.name, off });
    }
  }
  if (!ref) {
    // along the axis (a twist): any direction across it, the local axis least aligned with it
    const least = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)].sort((p, q) => Math.abs(p.dot(z)) - Math.abs(q.dot(z)))[0];
    ref = least.addScaledVector(z, -least.dot(z)).normalize();
  }
  const y = ref.clone().negate();
  const x = new THREE.Vector3().crossVectors(y, z);
  return { x: x.toArray() as [number, number, number], y: y.toArray() as [number, number, number], z: z.toArray() as [number, number, number] };
}

const SAGITTAL = ["hip_flex", "knee_flex", "ankle_dorsi"] as const;
const FOOT = /^(talus|calcaneus|toes)\.(L|R)$/;

/** True when a contact with the whole foot fixed (position and orientation) is active on the frame. */
function footPlanted(b: SceneBundle, frame: number, side: string): boolean {
  return b.contacts.some((c) => {
    if (c.lock !== "full") return false;
    const patch = b.skeleton.patches[c.site];
    const m = patch && FOOT.exec(patch.body);
    return !!m && m[2] === side && c.frames.some(([a, z]) => a <= frame && frame <= z);
  });
}

const has = (b: SceneBundle, dof: string): boolean => b.skeleton.joints.some((j) => j.dof === dof);

/**
 * The angles the pose really takes for the edited ones: with a foot planted and the pelvis kept
 * where it is, the hip, knee and ankle turn about the same line, so their hinge angles (weighted
 * by the alignment of their axes) must add up to what they were. Editing the knee therefore drags
 * the hip, and editing only the ankle drags the knee. Everything else is returned as given.
 */
export function effectiveOverrides(b: SceneBundle, frame: number, overrides: Record<string, number>): Record<string, number> {
  const out = { ...overrides };
  for (const side of ["L", "R"]) {
    const [hip, knee, ankle] = SAGITTAL.map((n) => `${n}.${side}`);
    if (!SAGITTAL.every((_n, i) => has(b, [hip, knee, ankle][i])) || !footPlanted(b, frame, side)) continue;
    const editedKnee = overrides[knee] !== undefined;
    const editedAnkle = overrides[ankle] !== undefined;
    if (!editedKnee && !editedAnkle) continue;
    const comp = editedKnee ? hip : knee;
    const axisHip = new THREE.Vector3(...(jointOf(b, hip).axis as [number, number, number])).normalize();
    const weight = (d: string) => new THREE.Vector3(...(jointOf(b, d).axis as [number, number, number])).normalize().dot(axisHip);
    let sum = 0;
    for (const d of [knee, ankle]) {
      if (d === comp || overrides[d] === undefined) continue;
      const [lo, hi] = measureRange(b, d);
      const now = Math.min(Math.max(overrides[d], lo), hi);
      sum += (weight(d) * (now - measureValue(b, frame, {}, d)!)) / jointOf(b, d).sign;
    }
    const jc = jointOf(b, comp);
    const delta = (-sum / weight(comp)) * jc.sign;
    out[comp] = measureValue(b, frame, overrides, comp)! + delta;
  }
  return out;
}

/** Names of the DOFs outside their range under `eff` (virtual ones only when set). */
function outOfRange(b: SceneBundle, frame: number, eff: Record<string, number>): string[] {
  const out: string[] = [];
  for (const j of b.skeleton.joints) {
    if (!j.range || (j.virtual && eff[j.dof] === undefined)) continue;
    const v = measureValue(b, frame, eff, j.dof);
    if (v === null) continue;
    const [lo, hi] = measureRange(b, j.dof);
    if (v < lo - 0.01 || v > hi + 0.01) out.push(j.dof);
  }
  return out;
}

/**
 * The value `dof` can take toward `value`: never outside its own range (then `limitedBy` is the
 * DOF itself), and never past the point where another DOF the change drags along would leave its
 * range (then `limitedBy` names that DOF). A DOF that was already out of range before the move
 * does not stop it.
 */
export function clampWithCoupling(
  b: SceneBundle,
  frame: number,
  overrides: Record<string, number>,
  dof: string,
  value: number,
): { value: number; limitedBy: string | null } {
  const [lo, hi] = measureRange(b, dof);
  let target = Math.min(Math.max(value, lo), hi);
  let limitedBy: string | null = target !== value ? dof : null;
  const start = measureValue(b, frame, overrides, dof);
  if (start === null) return { value: start ?? target, limitedBy };
  const already = new Set(outOfRange(b, frame, effectiveOverrides(b, frame, overrides)));
  const blocker = (x: number): string | null => {
    const bad = outOfRange(b, frame, effectiveOverrides(b, frame, { ...overrides, [dof]: x })).filter((d) => !already.has(d));
    return bad.length ? bad[0] : null;
  };
  if (!blocker(target)) return { value: target, limitedBy };
  let good = Math.min(Math.max(start, lo), hi);
  let bad = target;
  for (let i = 0; i < 40; i++) {
    const mid = (good + bad) / 2;
    if (blocker(mid)) bad = mid;
    else good = mid;
  }
  limitedBy = blocker(bad);
  target = good;
  return { value: target, limitedBy };
}

/** Name of the keypose of the phase holding `frame`, or null outside every phase. */
export function keyposeAt(b: SceneBundle, frame: number): string | null {
  return b.phases.find((p) => frame >= p.frames[0] && frame <= p.frames[1])?.keypose ?? null;
}

/** True on the frames of a keypose, where corrections are written: the holds, and with a keypose
 *  list also the last frame of a movement that ends at an edit point without a pause. */
export function isKeypose(b: SceneBundle, frame: number): boolean {
  if (Array.isArray(b.keyposes) && b.keyposes.length) return b.keyposes.some((k) => frame >= k.frames[0] && frame <= k.frames[1]);
  return b.phases.some((p) => p.name === "hold" && frame >= p.frames[0] && frame <= p.frames[1]);
}

/** Tab cycles the degrees of freedom only while focus is on the canvas or nowhere; on any other element it keeps its normal job. */
export function tabBelongsToEditor(active: unknown, canvas: unknown, body: unknown): boolean {
  return active === null || active === undefined || active === body || active === canvas;
}

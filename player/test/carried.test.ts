import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseScene, type SceneBundle } from "../src/scene.ts";
import type { QuatWXYZ, Vec3 } from "../src/frames.ts";
import { patchPoint, poseFrame } from "../src/kinematics.ts";
import { qconj, qmul, qrot, sub } from "../src/quat.ts";

const bundle: SceneBundle = parseScene(JSON.parse(readFileSync(new URL("./fixtures/example_mixed_grip_deadlift.male.scene.json", import.meta.url), "utf8")));
const F = 40;
const palm = (s: string, on: string, lock = "full") => ({ site: `palm_center.${s}`, on, lock, frames: [[0, bundle.n_frames - 1]] });
const feet = bundle.contacts.filter((c) => c.site.startsWith("sole"));
const holding = (contacts: unknown[], more: Partial<SceneBundle> = {}): SceneBundle => ({ ...bundle, ...more, contacts: [...feet, ...contacts] as SceneBundle["contacts"] });
const geom = (segment: string) => bundle.geoms.findIndex((g) => g.segment === segment);
const dist = (a: readonly number[], b: readonly number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** Where a prop is, seen from a hand. */
function inHand(b: SceneBundle, over: Record<string, number>, s: string) {
  const p = poseFrame(b, F, over);
  const [h, k] = [geom(`hand.${s}`), geom("prop.bar")];
  const back = qconj(p.geomQuat[h]);
  const q = qmul(back, p.geomQuat[k]);
  return { at: qrot(back, sub(p.geomPos[k], p.geomPos[h])), turn: q[0] < 0 ? (q.map((v) => -v) as QuatWXYZ) : q };
}

test("what one hand holds keeps its place in it, whichever joint turns", () => {
  const b = holding([palm("L", "prop.bar.handle")]);
  const still = inHand(b, {}, "L");
  for (const over of [{ "forearm_pro.L": -60 }, { "wrist_flex.L": 70 }, { "wrist_dev.L": 25 }, { "elbow_flex.L": 90, "shoulder_abd.L": 60 }, { "hip_flex.L": 20 }] as Record<string, number>[]) {
    const now = inHand(b, over, "L");
    assert.ok(dist(now.at, still.at) < 1e-4, `${JSON.stringify(over)}: ${dist(now.at, still.at)} m`);
    assert.ok(Math.max(...now.turn.map((v, i) => Math.abs(v - still.turn[i]))) < 1e-4, JSON.stringify(over));
    assert.ok(dist(poseFrame(b, F, over).geomPos[geom("prop.bar")], bundle.frames.pos[F][geom("prop.bar")]) > 0.001, "and it did move");
  }
});

test("a kettlebell that swings follows the hand and stays upright", () => {
  const b = holding([palm("L", "prop.bar.handle", "position")]);
  const p = poseFrame(b, F, { "elbow_flex.L": 80 });
  const k = geom("prop.bar");
  assert.deepEqual(p.geomQuat[k].map((v) => +v.toFixed(6)), bundle.frames.quat[F][k].map((v) => +v.toFixed(6)));
  const by = sub(p.geomPos[k], bundle.frames.pos[F][k] as Vec3);
  const hand = sub(patchPoint(b, F, { "elbow_flex.L": 80 }, "palm_center.L"), patchPoint(b, F, {}, "palm_center.L"));
  assert.ok(dist(by, hand) < 1e-6);
});

test("a bar in both hands stays between them and along the line that joins them", () => {
  const over = { "elbow_flex.L": 70, "elbow_flex.R": 30 };
  const p = poseFrame(bundle, F, over);
  const at = (o: Record<string, number>) => ["L", "R"].map((s) => patchPoint(bundle, F, o, `palm_center.${s}`));
  const middle = ([a, c]: Vec3[]) => a.map((v, i) => (v + c[i]) / 2);
  const k = geom("prop.bar");
  assert.ok(Math.abs(dist(p.geomPos[k], middle(at(over))) - dist(bundle.frames.pos[F][k], middle(at({})))) < 1e-4);
  const line = ([a, c]: Vec3[]) => { const d = sub(c, a); const n = Math.hypot(...d); return d.map((v) => v / n); };
  const along = (q: number[], v: number[]) => qrot(qconj(q as QuatWXYZ), v);
  assert.ok(dist(along(p.geomQuat[k], line(at(over))), along(bundle.frames.quat[F][k], line(at({})))) < 1e-4, "the hands stay along the bar");
});

test("a bar on the back goes with the trunk", () => {
  const patches = { ...bundle.skeleton.patches, upper_back: { body: "thorax", points: [[0.05, 0.1, 0.1], [-0.05, 0.1, 0.1]] } };
  const b = holding([palm("L", "prop.bar.shaft"), palm("R", "prop.bar.shaft"), { site: "upper_back", on: "prop.bar.shaft", lock: "full", frames: [[0, bundle.n_frames - 1]] }],
    { skeleton: { ...bundle.skeleton, patches } as SceneBundle["skeleton"] });
  const p = poseFrame(b, F, { "elbow_flex.L": 100, "elbow_flex.R": 100 });
  assert.ok(dist(p.geomPos[geom("prop.bar")], bundle.frames.pos[F][geom("prop.bar")]) < 1e-4, "turning the elbows leaves it");
  assert.ok(dist(poseFrame(b, F, { lumbar_flex: 30 }).geomPos[geom("prop.bar")], bundle.frames.pos[F][geom("prop.bar")]) > 0.02);
});

test("benches, mats and fixed bars stay where they are", () => {
  for (const on of ["prop.bar.pad", "prop.bar.surface", "prop.bar.bar"]) {
    const p = poseFrame(holding([palm("L", on)]), F, { "elbow_flex.L": 90 });
    assert.ok(dist(p.geomPos[geom("prop.bar")], bundle.frames.pos[F][geom("prop.bar")]) < 1e-9, on);
  }
});

test("a cable follows the hand and stays on its pulley", () => {
  const start = patchPoint(bundle, F, {}, "palm_center.L");
  const pulley: Vec3 = [0.5, -1, 0.2];
  const cable = { prop: "bar", name: "cable", kind: "cable", radius: 0.003, anchor: "pulley", points: Array.from({ length: bundle.n_frames }, () => [start, pulley]) };
  const b = holding([palm("L", "prop.bar.handle")], { lines: [cable] as SceneBundle["lines"] });
  assert.deepEqual(poseFrame(b, F, {}).lines, [[start, pulley]]);
  const [end, fixed] = poseFrame(b, F, { "elbow_flex.L": 90 }).lines[0];
  assert.ok(dist(end, patchPoint(b, F, { "elbow_flex.L": 90 }, "palm_center.L")) < 1e-6);
  assert.deepEqual(fixed, pulley);
});

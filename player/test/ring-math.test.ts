import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { parseScene, type SceneBundle } from "../src/scene.ts";
import { jointFrameAt, measureValue } from "../src/kinematics.ts";
import {
  clampWithCoupling,
  effectiveOverrides,
  isKeypose,
  tabBelongsToEditor,
  ringAngle,
  ringBasis,
  tiltToward,
  valueFromDrag,
} from "../src/ring-math.ts";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/example_pushup.male.scene.json", import.meta.url), "utf8"));
const bundle: SceneBundle = parseScene(fixture);
const HOLD = 70; // a hold at the bottom keypose
const deg = (r: number) => (r * 180) / Math.PI;

/** A copy with the left foot fixed and the left hip at `hipDeg` of flexion on frame `f`. */
function squatLike(f: number, hipDeg: number): SceneBundle {
  const b: SceneBundle = structuredClone(bundle);
  b.contacts = [{ site: "toe_tip.L", on: "floor", lock: "full", frames: [[0, b.n_frames - 1]] }];
  const col = b.skeleton.joints.filter((j) => !j.virtual).findIndex((j) => j.dof === "hip_flex.L");
  b.frames.joints[f][col] = hipDeg;
  return b;
}

test("a +30 degree drag on screen with sensitivity 0.5 moves the DOF by 15 degrees", () => {
  const knee = { sign: 1 };
  assert.ok(Math.abs(valueFromDrag(knee, 10, 40, 1, 0.5) - 15) < 1e-9);
  assert.ok(Math.abs(valueFromDrag(knee, 10, 40, -1, 0.5) + 15) < 1e-9, "axis away from the camera reverses");
  assert.ok(Math.abs(valueFromDrag({ sign: -1 }, 10, 40, 1, 1) + 30) < 1e-9, "negated hinge reverses");
  assert.ok(Math.abs(valueFromDrag(knee, 170, -170, 1, 1) - 20) < 1e-9, "wraps across 180");
});

test("ring angle puts zero along the limb and follows the sign", () => {
  assert.equal(ringAngle({ sign: 1 }, 0), -90);
  assert.equal(ringAngle({ sign: 1 }, 30), -60);
  assert.equal(ringAngle({ sign: -1 }, 30), -120);
  assert.equal(ringAngle({ sign: -1, virtual: true }, 30), -60, "virtual joints turn by the measure");
});

test("a value past the range clamps and reports the DOF itself", () => {
  const r = clampWithCoupling(bundle, HOLD, {}, "knee_flex.L", 400);
  assert.equal(r.value, 150);
  assert.equal(r.limitedBy, "knee_flex.L");
  const lo = clampWithCoupling(bundle, HOLD, {}, "hip_add.L", 90);
  assert.equal(lo.value, 45, "range of the negated hinge is mirrored");
  const inside = clampWithCoupling(bundle, HOLD, {}, "knee_flex.L", 60);
  assert.deepEqual(inside, { value: 60, limitedBy: null });
});

test("a knee edit with the foot planted drags the hip and stops where the hip reaches its end stop", () => {
  const b = squatLike(HOLD, 100);
  const start = measureValue(b, HOLD, {}, "knee_flex.L")!;
  const eff = effectiveOverrides(b, HOLD, { "knee_flex.L": start + 10 });
  assert.ok(Math.abs(eff["hip_flex.L"] - 110) < 1e-6, `hip follows the knee: ${eff["hip_flex.L"]}`);
  const r = clampWithCoupling(b, HOLD, {}, "knee_flex.L", start + 60);
  assert.equal(r.limitedBy, "hip_flex.L");
  assert.ok(Math.abs(r.value - (start + 20)) < 0.01, `stops at +20 degrees (${r.value - start})`);
  const after = effectiveOverrides(b, HOLD, { "knee_flex.L": r.value });
  assert.ok(after["hip_flex.L"] <= 120.01);
});

test("without a fixed foot a knee edit drags nothing", () => {
  const eff = effectiveOverrides(bundle, HOLD, { "knee_flex.L": 40 });
  assert.deepEqual(eff, { "knee_flex.L": 40 });
  assert.equal(clampWithCoupling(bundle, HOLD, {}, "knee_flex.L", 140).limitedBy, null);
});

test("tiltToward: null at 60 degrees, exactly 35 degrees after tilting from 10", () => {
  const n = new THREE.Vector3(0, 0, 1);
  const at = (planeDeg: number) => new THREE.Vector3(Math.cos((planeDeg * Math.PI) / 180), 0, Math.sin((planeDeg * Math.PI) / 180));
  assert.equal(tiltToward(n, at(60)), null);
  assert.equal(tiltToward(n, at(35)), null);
  for (const [planeDeg, sign] of [[10, 1], [10, -1], [0, 1]] as const) {
    const toCam = at(planeDeg).multiplyScalar(sign);
    const q = tiltToward(n, toCam)!;
    assert.ok(q);
    const open = deg(Math.asin(Math.abs(n.clone().applyQuaternion(q).dot(toCam.clone().normalize()))));
    assert.ok(Math.abs(open - 35) < 1e-6, `plane ${planeDeg} -> ${open}`);
  }
});

test("hinge rings are drawn so that the limb lies at the handle's angle", () => {
  // knee: the shank (knee -> ankle pivot) projected on the ring plane sits at ringAngle(value)
  for (const [dof, child] of [["knee_flex.L", "ankle_dorsi.L"], ["hip_flex.L", "knee_flex.L"]] as const) {
    for (const f of [0, 40, HOLD]) {
      const j = bundle.skeleton.joints.find((x) => x.dof === dof)!;
      const v = measureValue(bundle, f, {}, dof)!;
      const a = jointFrameAt(bundle, f, {}, dof);
      const c = jointFrameAt(bundle, f, {}, child);
      const basis = ringBasis(bundle, dof);
      const q = new THREE.Quaternion(a.quat[1], a.quat[2], a.quat[3], a.quat[0]);
      const ex = new THREE.Vector3(...basis.x).applyQuaternion(q);
      const ey = new THREE.Vector3(...basis.y).applyQuaternion(q);
      const d = new THREE.Vector3(c.pos[0] - a.pos[0], c.pos[1] - a.pos[1], c.pos[2] - a.pos[2]);
      const got = deg(Math.atan2(d.dot(ey), d.dot(ex)));
      const want = ringAngle(j, v);
      const diff = Math.abs((((got - want) % 360) + 540) % 360 - 180);
      assert.ok(diff < 1.5, `${dof} frame ${f}: limb at ${got}, handle at ${want}`);
    }
  }
});

test("keypose frames are the holds", () => {
  assert.equal(isKeypose(bundle, 0), true);
  assert.equal(isKeypose(bundle, 30), false);
  assert.equal(isKeypose(bundle, 70), true);
});

test("with a keypose list, the end of a movement towards an edit point is a keypose frame too", () => {
  const kp = [
    { name: "top", frames: [0, 6], kind: "hold", origin: "spec", removable: "never" },
    { name: "edit_1", frames: [36, 36], kind: "end_of_to", origin: "added", removable: "free" },
    { name: "bottom", frames: [67, 75], kind: "hold", origin: "spec", removable: "confirm" },
  ];
  const withList = { ...bundle, keyposes: kp } as SceneBundle;
  assert.equal(isKeypose(withList, 36), true);
  assert.equal(isKeypose(withList, 35), false);
  assert.equal(isKeypose(withList, 70), true);
  assert.equal(isKeypose(withList, 30), false);
  assert.equal(isKeypose(bundle, 36), false, "without a list only holds count");
});

test("Tab is the editor's only when the canvas or nothing is focused", () => {
  const canvas = { tagName: "CANVAS" };
  const body = { tagName: "BODY" };
  assert.equal(tabBelongsToEditor(null, canvas, body), true);
  assert.equal(tabBelongsToEditor(body, canvas, body), true);
  assert.equal(tabBelongsToEditor(canvas, canvas, body), true);
  assert.equal(tabBelongsToEditor({ tagName: "BUTTON" }, canvas, body), false);
  assert.equal(tabBelongsToEditor({ tagName: "A" }, canvas, body), false);
});

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseScene, type SceneBundle } from "../src/scene.ts";
import { poseFrame, patchPoint, measureRange } from "../src/kinematics.ts";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/example_pushup.male.scene.json", import.meta.url), "utf8"));
const bundle: SceneBundle = parseScene(fixture);
const MID = 60;

const dist = (a: readonly number[], b: readonly number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const quatGap = (a: readonly number[], b: readonly number[]) => {
  const same = Math.max(...a.map((v, i) => Math.abs(v - b[i])));
  const flip = Math.max(...a.map((v, i) => Math.abs(v + b[i])));
  return Math.min(same, flip);
};
const maxGap = (f: number, over: Record<string, number>, ref = f) => {
  const p = poseFrame(bundle, f, over);
  let worst = 0;
  bundle.geoms.forEach((_g, k) => {
    worst = Math.max(worst, dist(p.geomPos[k], bundle.frames.pos[ref][k]), quatGap(p.geomQuat[k], bundle.frames.quat[ref][k]));
  });
  return worst;
};
const withContacts = (contacts: SceneBundle["contacts"]): SceneBundle => ({ ...bundle, contacts });

test("without overrides the pose equals the exported transforms", () => {
  for (const f of [0, 1, 30, 66, 100, 120]) assert.ok(maxGap(f, {}) < 1e-4, `frame ${f}: ${maxGap(f, {})}`);
});

test("an override equal to the frame's own angle changes nothing (sign and virtual joints)", () => {
  const sk = bundle.skeleton;
  let tried = 0;
  for (const names of Object.values(sk.editable)) {
    for (const dof of names) {
      const j = sk.joints.find((x) => x.dof === dof)!;
      const s = bundle.series[j.measure ?? ""];
      if (!s || s.values[MID] === null) continue;
      tried++;
      const g = maxGap(MID, { [dof]: s.values[MID] as number });
      assert.ok(g < 2e-4, `${dof}: ${g}`);
    }
  }
  assert.ok(tried >= 10, `tried ${tried}`);
});

test("an override beyond the range is clamped to the end stop", () => {
  const [lo, hi] = measureRange(bundle, "knee_flex.L");
  assert.deepEqual([lo, hi], [-5, 150]);
  const hiPose = poseFrame(bundle, MID, { "knee_flex.L": hi });
  const farPose = poseFrame(bundle, MID, { "knee_flex.L": 9000 });
  const loPose = poseFrame(bundle, MID, { "knee_flex.L": lo });
  const underPose = poseFrame(bundle, MID, { "knee_flex.L": -9000 });
  assert.deepEqual(farPose, hiPose);
  assert.deepEqual(underPose, loPose);
  assert.notDeepEqual(hiPose, loPose);
  // the measure of a negated hinge has the mirrored range
  assert.deepEqual(measureRange(bundle, "hip_add.L"), [-30, 45]);
  assert.deepEqual(measureRange(bundle, "shoulder_abd.L"), [0, 180]);
});

test("a knee override moves the leg and keeps the locked foot where it was", () => {
  const feet = withContacts([
    { site: "toe_tip.L", on: "floor", lock: "position", frames: [[0, 120]] },
    { site: "toe_tip.R", on: "floor", lock: "position", frames: [[0, 120]] },
  ]);
  const over = { "knee_flex.L": 80, "knee_flex.R": 80 };
  const base = poseFrame(feet, MID, {});
  const moved = poseFrame(feet, MID, over);
  const tibia = feet.geoms.findIndex((g) => g.segment === "tibia.L");
  assert.ok(dist(base.geomPos[tibia], moved.geomPos[tibia]) > 0.02, "the tibia moved");
  for (const site of ["toe_tip.L", "toe_tip.R"]) {
    const d = dist(patchPoint(feet, MID, {}, site), patchPoint(feet, MID, over, site));
    assert.ok(d < 1e-3, `${site} stayed within 1 mm (${d})`);
  }
  // one knee only: the first locked contact is the one kept
  const one = { "knee_flex.L": 80 };
  assert.ok(dist(patchPoint(feet, MID, {}, "toe_tip.L"), patchPoint(feet, MID, one, "toe_tip.L")) < 1e-3);
});

test("with the hands locked a hip override keeps the palms on the mat", () => {
  const over = { "hip_flex.L": 70, "hip_flex.R": 70 };
  for (const site of ["palm_center.L", "palm_center.R"]) {
    const d = dist(patchPoint(bundle, MID, {}, site), patchPoint(bundle, MID, over, site));
    assert.ok(d < 1e-3, `${site} ${d}`);
  }
});

test("a contact not active on the frame does not anchor the root", () => {
  const late = withContacts([{ site: "toe_tip.L", on: "floor", lock: "position", frames: [[100, 120]] }]);
  const a = poseFrame(late, MID, {});
  const b = poseFrame(late, MID, { "knee_flex.L": 80 });
  assert.deepEqual(a.geomPos[1], b.geomPos[1], "the pelvis stays put");
});

test("an unknown DOF is an error and the input bundle is untouched", () => {
  const before = JSON.stringify(bundle.frames.pos[MID]);
  assert.throws(() => poseFrame(bundle, MID, { nope: 3 }), /nope/);
  poseFrame(bundle, MID, { "knee_flex.L": 80 });
  assert.equal(JSON.stringify(bundle.frames.pos[MID]), before);
});

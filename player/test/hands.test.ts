import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { GRIP_STYLES, parseScene, type GripStyle, type HandState } from "../src/scene.ts";
import { handAt, handParts, wrap, type Part, type Unt } from "../src/hands.ts";
import { jointFrameAt, poseFrame } from "../src/kinematics.ts";

const load = (f: string) => JSON.parse(readFileSync(new URL(`./fixtures/${f}.scene.json`, import.meta.url), "utf8"));
const raw = load("example_mixed_grip_deadlift.male");
const bundle = parseScene(raw);
const hands = bundle.hands!;
const held = hands.L[0];
const parts = (style: GripStyle, state: HandState = held): Part[] => handParts(hands.shape.L, state, style);
const limbs = (ps: Part[], name: string) => ps.filter((p): p is Extract<Part, { kind: "limb" }> => p.kind === "limb" && p.name.startsWith(name));
const bar: [number, number] = [-held.point![2], -held.point![0]]; // (toward the knuckles, out of the palm)
const fromBar = (p: Unt): number => Math.hypot(p[0] - bar[0], p[1] - bar[1]);

test("a bundle without hands is still a bundle", () => {
  assert.equal(parseScene(load("example_pushup.male")).hands, undefined);
});

test("parseScene checks the hands", () => {
  const bad = (edit: (h: any) => void) => { const s = structuredClone(raw); edit(s.hands); return () => parseScene(s); };
  assert.throws(bad((h) => { h.L[0].style = "fingertips"; }), /hands\.L\[0\]\.style/);
  assert.throws(bad((h) => { h.R[0].state = "pinch"; }), /hands\.R\[0\]\.state/);
  assert.throws(bad((h) => { h.R[0].frames[1] -= 1; }), /hands\.R/);
  assert.throws(bad((h) => { h.shape.L.geom = 999; }), /hands\.shape\.L\.geom/);
  assert.throws(bad((h) => { delete h.L[0].axis; }), /hands\.L\[0\]\.axis/);
});

test("a finger wraps round what it holds without entering it", () => {
  const joints = wrap([0, -0.02], [0.01, 0], 0.02, [0.03, 0.03, 0.03]);
  assert.equal(joints.length, 4);
  for (let i = 0; i < 3; i++) for (let k = 0; k <= 10; k++) {
    const [a, b] = [joints[i], joints[i + 1]];
    const p = [a[0] + (k / 10) * (b[0] - a[0]), a[1] + (k / 10) * (b[1] - a[1])];
    assert.ok(Math.hypot(p[0] - 0.01, p[1]) > 0.02 - 1e-9);
  }
});

test("the thumb tells the styles apart", () => {
  const tip = (s: GripStyle) => limbs(parts(s), "thumb").at(-1)!.b;
  const fingers = (s: GripStyle) => limbs(parts(s), "index");
  // full: over the fingers, on their far side from the bar; hook: against the bar, under them
  const r = held.radius!;
  const rThumb = limbs(parts("full"), "thumb")[0].r;
  assert.ok(fromBar(tip("full")) > r + 2 * fingers("full")[0].r, "a full grip closes over the fingers");
  assert.ok(Math.abs(fromBar(tip("hook")) - (r + rThumb)) < 1e-6, "a hooked thumb lies on the bar");
  assert.ok(Math.max(...fingers("hook").map((f) => fromBar(f.b))) > r + 2 * rThumb, "with the index finger over it");
  const hook = limbs(parts("hook"), "thumb").at(-1)!;
  assert.ok(Math.abs(hook.b[2] - hook.a[2]) > 0.9 * Math.hypot(hook.b[0] - hook.a[0], hook.b[1] - hook.a[1], hook.b[2] - hook.a[2]), "along the bar");
  // thumbless: on the fingers' side of the bar, beside the index finger
  assert.ok(tip("thumbless")[2] > limbs(parts("thumbless"), "index")[0].a[2] + 2 * fingers("full")[0].r - 1e-3);
  assert.ok(limbs(parts("thumbless"), "thumb")[1].a[1] < bar[1], "it comes over with the fingers");
});

test("only straps bring a strap, and the rest of the hand is that of a full grip", () => {
  for (const s of GRIP_STYLES) assert.equal(parts(s).some((p) => p.tone === "strap"), s === "straps");
  assert.deepEqual(parts("straps").filter((p) => p.tone !== "strap"), parts("full"));
});

test("open, relaxed and closed hands are different hands", () => {
  const frames: [number, number] = [0, 120];
  const reach = (state: HandState["state"]) => limbs(handParts(hands.shape.L, { frames, state }), "middle").at(-1)!.b[0];
  assert.ok(reach("open") > reach("relaxed") && reach("relaxed") > reach("fist"));
});

test("handAt finds the state of a frame", () => {
  const states: HandState[] = [{ frames: [0, 9], state: "open" }, { frames: [10, 20], state: "fist" }];
  assert.equal(handAt(states, 9)!.state, "open");
  assert.equal(handAt(states, 10)!.state, "fist");
  assert.equal(handAt(states, 21), null);
});

test("the forearm's turn is handled at the wrist, about its own axis", () => {
  const at = jointFrameAt(bundle, 60, {}, "forearm_pro.L");
  const wrist = jointFrameAt(bundle, 60, {}, "wrist_flex.L");
  const elbow = jointFrameAt(bundle, 60, {}, "elbow_flex.L");
  assert.deepEqual(at.pos, wrist.pos);
  assert.ok(Math.hypot(...at.pos.map((v, i) => v - elbow.pos[i])) > 0.15);
  // turning it turns the hand and leaves the wrist where it is
  const k = bundle.geoms.findIndex((g) => g.id === hands.shape.L.geom);
  const now = bundle.series["forearm_pro.L"]?.values[60] ?? 0;
  assert.notDeepEqual(poseFrame(bundle, 60, { "forearm_pro.L": now - 40 }).geomQuat[k], poseFrame(bundle, 60, {}).geomQuat[k]);
});

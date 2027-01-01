import test from "node:test";
import assert from "node:assert/strict";
import { partTone, reach } from "../src/machine.ts";
import { quatToThree, toThreeAxes } from "../src/frames.ts";
import type { Geom } from "../src/scene.ts";

const geom = (patch: Partial<Geom>): Geom => ({ id: 1, kind: "capsule", role: "prop", segment: "prop.arm", size: [0.02, 0.5], ...patch });

test("a machine's padding and its frame have tones of their own, other props none", () => {
  for (const part of ["roller", "platform", "shoulders.L", "seat", "back", "top"]) assert.equal(partTone(geom({ part })), "pad", part);
  for (const part of ["beam.a", "stub", "handle.L", "brace.b", "post"]) assert.equal(partTone(geom({ part })), "frame", part);
  assert.equal(partTone(geom({})), null);
});

test("both ends of a machine's arm count for the camera, a bar's shaft keeps its centre", () => {
  assert.deepEqual(reach(geom({ part: "beam.a" })), [[0, 0, -0.5], [0, 0, 0.5]]);
  assert.deepEqual(reach(geom({})), []);
  assert.equal(reach(geom({ kind: "box", size: [0.3, 0.2, 0.02] })).length, 8);
});

test("the ends go through the same axis change as the poses", () => {
  // a capsule turned 90 deg about engine x: its long axis (z) lies along -y, which is three's +z
  const s = Math.SQRT1_2;
  const [x, y, z, w] = quatToThree([s, s, 0, 0]);
  const v = toThreeAxes([0, 0, 0.5]);
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  const out = [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]];
  toThreeAxes([0, -0.5, 0]).forEach((e, k) => assert.ok(Math.abs(out[k] - e) < 1e-9, `${out}`));
});

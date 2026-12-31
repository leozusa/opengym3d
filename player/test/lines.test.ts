import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { anchorPoint, segmentPose } from "../src/lines.ts";
import { toThreeAxes } from "../src/frames.ts";
import { parseScene, type Line } from "../src/scene.ts";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/example_pushup.male.scene.json", import.meta.url), "utf8"));
const n: number = fixture.n_frames;
const line = (patch: Record<string, unknown> = {}): Record<string, unknown> => ({
  prop: "cable", name: "line", kind: "cable", radius: 0.003, anchor: "pulley",
  points: Array.from({ length: n }, () => [[0, -0.3, 1], [0, -0.4, 2]]), ...patch,
});

/** Turns the vector v by the quaternion [x, y, z, w]. */
const turn = ([x, y, z, w]: readonly number[], v: readonly number[]): number[] => {
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]];
};

test("segmentPose lays a unit cylinder between the two points", () => {
  const pairs = [[[0, 0, 0], [0, 0, 2]], [[0, 0, 2], [0, 0, 0]], [[1, 2, 3], [-1, 0.5, 0.2]], [[0, 0, 1], [0, 1, 1]]];
  for (const [a, b] of pairs) {
    const s = segmentPose(a, b);
    const half = turn(s.quat, [0, s.length / 2, 0]);
    const pa = toThreeAxes(a), pb = toThreeAxes(b);
    for (let k = 0; k < 3; k++) {
      assert.ok(Math.abs(s.pos[k] + half[k] - pb[k]) < 1e-9, `end b of ${JSON.stringify([a, b])}`);
      assert.ok(Math.abs(s.pos[k] - half[k] - pa[k]) < 1e-9, `end a of ${JSON.stringify([a, b])}`);
    }
  }
  assert.equal(segmentPose([1, 1, 1], [1, 1, 1]).length, 0);
});

test("parseScene accepts a bundle with lines and one without them", () => {
  assert.equal(parseScene(fixture).lines, undefined);
  assert.equal(parseScene({ ...fixture, lines: [line()] }).lines?.length, 1);
});

test("parseScene names the bad key of a line", () => {
  const points = (line().points as number[][][]);
  assert.throws(() => parseScene({ ...fixture, lines: [line({ radius: 0 })] }), /lines\[0\]\.radius/);
  assert.throws(() => parseScene({ ...fixture, lines: [line({ points: points.slice(1) })] }), /lines\[0\]\.points/);
  assert.throws(() => parseScene({ ...fixture, lines: [line({ points: points.map((p) => [p[0]]) })] }), /lines\[0\]\.points\[0\]/);
  assert.throws(() => parseScene({ ...fixture, lines: [line({ kind: undefined })] }), /lines\[0\]\.kind/);
});

test("a mark goes on a pulley or a fixed point, not on the feet or a rail", () => {
  assert.deepEqual(anchorPoint(line() as Line, 0), [0, 2, 0.4]);
  assert.ok(anchorPoint(line({ kind: "band", anchor: "point" }) as Line, 0));
  assert.equal(anchorPoint(line({ kind: "band", anchor: "feet" }) as Line, 0), null);
  assert.equal(anchorPoint(line({ kind: "rail", anchor: undefined }) as Line, 0), null);
});

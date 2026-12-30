import test from "node:test";
import assert from "node:assert/strict";
import { frameAtTime, timeOfFrame, toThreeAxes, quatToThree } from "../src/frames.ts";

test("frameAtTime loops at the rep length", () => {
  assert.equal(frameAtTime(4.0, 30, 121, true), 0);
  assert.equal(frameAtTime(1.0, 30, 121, false), 30);
});

test("frameAtTime clamps without loop and wraps negative times with loop", () => {
  assert.equal(frameAtTime(99, 30, 121, false), 120);
  assert.equal(frameAtTime(-1, 30, 121, false), 0);
  assert.equal(frameAtTime(-1 / 30, 30, 121, true), 119);
  assert.equal(frameAtTime(2.0, 30, 1, true), 0);
});

test("timeOfFrame is the inverse of frameAtTime on whole frames", () => {
  assert.equal(timeOfFrame(30, 30), 1);
  for (const f of [0, 1, 37, 119]) assert.equal(frameAtTime(timeOfFrame(f, 30), 30, 121, true), f);
});

test("toThreeAxes keeps the subject's front toward +Z", () => {
  assert.deepEqual(toThreeAxes([0, -1, 0]), [0, 0, 1]);
  assert.deepEqual(toThreeAxes([1, 2, 3]), [1, 3, -2]);
  assert.ok(Object.is(toThreeAxes([0, 0, 0])[2], 0));
});

test("quatToThree reorders to x,y,z,w and applies the same axis change", () => {
  assert.deepEqual(quatToThree([1, 0, 0, 0]), [0, 0, 0, 1]);
  assert.deepEqual(quatToThree([0.5, 0.1, 0.2, 0.3]), [0.1, 0.3, -0.2, 0.5]);
});

test("quatToThree rotates a vector like the engine rotation followed by the axis change", () => {
  const rot = (q: number[], v: number[]) => { // q as x,y,z,w
    const [x, y, z, w] = q, [vx, vy, vz] = v;
    const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
    return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)];
  };
  const s = Math.SQRT1_2; // 90 degrees about engine Z
  const eng = rot([0, 0, s, s], [1, 0, 0]);
  const thr = rot(quatToThree([s, 0, 0, s]), toThreeAxes([1, 0, 0]));
  const want = toThreeAxes(eng as [number, number, number]);
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(thr[i] - want[i]) < 1e-12);
});

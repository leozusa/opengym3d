import test from "node:test";
import assert from "node:assert/strict";
import { cubeCssMatrix, viewDirection, type ViewName } from "../src/viewcube.ts";

test("viewDirection returns the three-axes direction of each view", () => {
  assert.deepEqual(viewDirection("front"), [0, 0, 1]);
  assert.deepEqual(viewDirection("back"), [0, 0, -1]);
  assert.deepEqual(viewDirection("right"), [-1, 0, 0]);
  assert.deepEqual(viewDirection("left"), [1, 0, 0]);
  assert.deepEqual(viewDirection("top"), [0, 1, 0.001]);
  assert.deepEqual(viewDirection("bottom"), [0, -1, 0.001]);
});

test("cubeCssMatrix of the identity is the identity matrix3d", () => {
  const id = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  assert.equal(cubeCssMatrix(id), "matrix3d(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1)");
});

test("cubeCssMatrix flips the y row and column signs like the maquette", () => {
  // Column-major rotation of 90 degrees about Z: x -> y.
  const m = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1];
  assert.equal(cubeCssMatrix(m), "matrix3d(0,-1,0,0,1,0,0,0,0,0,1,0,0,0,0,1)");
});

import { slerpDirection } from "../src/viewcube.ts";

test("slerpDirection keeps unit length and glides through antipodal views", () => {
  const pairs: Array<[ViewName, ViewName]> = [["front", "back"], ["right", "left"], ["top", "bottom"], ["front", "right"]];
  for (const [p, q] of pairs) {
    const a = viewDirection(p);
    const b = viewDirection(q);
    let prev = a;
    for (let i = 0; i <= 20; i++) {
      const v = slerpDirection(a, b, i / 20);
      assert.ok(Math.abs(Math.hypot(...v) - 1) < 1e-9, `${p}->${q} unit at ${i}`);
      assert.ok(Math.hypot(v[0] - prev[0], v[1] - prev[1], v[2] - prev[2]) < 0.4, `${p}->${q} smooth at ${i}`);
      prev = v;
    }
    const e = slerpDirection(a, b, 1);
    const bn = Math.hypot(...b);
    assert.ok(Math.hypot(e[0] - b[0] / bn, e[1] - b[1] / bn, e[2] - b[2] / bn) < 1e-9, `${p}->${q} ends at target`);
  }
  const mid = slerpDirection(viewDirection("front"), viewDirection("back"), 0.5);
  assert.ok(Math.abs(mid[1]) < 1e-9 && Math.abs(mid[2]) < 1e-9 && Math.abs(Math.abs(mid[0]) - 1) < 1e-9, "front->back passes through a side");
});

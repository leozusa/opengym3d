import test from "node:test";
import assert from "node:assert/strict";
import { cubeCssMatrix, viewDirection } from "../src/viewcube.ts";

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

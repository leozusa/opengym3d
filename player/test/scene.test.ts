import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseScene, SceneError } from "../src/scene.ts";

const fixture = JSON.parse(readFileSync(new URL("./fixtures/example_pushup.male.scene.json", import.meta.url), "utf8"));
const bad = (patch: Record<string, unknown>) => ({ ...fixture, ...patch });

test("parseScene accepts the exported example", () => {
  const s = parseScene(fixture);
  assert.equal(s.format, "titere.scene/1");
  assert.equal(s.n_frames, 121);
  assert.equal(s.frames.pos.length, 121);
  assert.equal(s.geoms.length, s.frames.pos[0].length);
});

test("parseScene names the bad key", () => {
  assert.throws(() => parseScene(bad({ n_frames: 3 })), /n_frames/);
  assert.throws(() => parseScene(bad({ n_frames: 3 })), SceneError);
});

test("parseScene rejects another format and non-objects", () => {
  assert.throws(() => parseScene(bad({ format: "titere.scene/2" })), /format/);
  assert.throws(() => parseScene(null), /scene/);
  assert.throws(() => parseScene([]), /scene/);
});

test("parseScene rejects missing or mistyped keys", () => {
  for (const k of ["slug", "profile", "motion_key", "fps", "stature_m", "geoms", "frames", "phases", "contacts", "series", "corridors", "issues", "muscles", "skeleton"]) {
    const o = { ...fixture }; delete o[k];
    assert.throws(() => parseScene(o), new RegExp(k), k);
  }
  assert.throws(() => parseScene(bad({ fps: 0 })), /fps/);
  assert.throws(() => parseScene(bad({ geoms: {} })), /geoms/);
});

test("parseScene rejects NaN and wrong shapes in the frames", () => {
  const pos = structuredClone(fixture.frames.pos); pos[5][2][1] = NaN;
  assert.throws(() => parseScene(bad({ frames: { ...fixture.frames, pos } })), /frames\.pos\[5\]\[2\]\[1\]/);
  const quat = structuredClone(fixture.frames.quat); quat[0][0] = [1, 0, 0];
  assert.throws(() => parseScene(bad({ frames: { ...fixture.frames, quat } })), /frames\.quat\[0\]\[0\]/);
  const short = fixture.frames.pos.slice(0, 120);
  assert.throws(() => parseScene(bad({ frames: { ...fixture.frames, pos: short } })), /n_frames/);
  const row = structuredClone(fixture.frames.pos); row[3].pop();
  assert.throws(() => parseScene(bad({ frames: { ...fixture.frames, pos: row } })), /frames\.pos\[3\]/);
});

test("parseScene checks series length and values", () => {
  const series = structuredClone(fixture.series); const k = Object.keys(series)[0];
  series[k].values = series[k].values.slice(1);
  assert.throws(() => parseScene(bad({ series })), new RegExp(`series.${k}`));
});

test("parseScene checks the skeleton and the hinge tables", () => {
  const sk = structuredClone(fixture.skeleton); sk.bodies[1].parent = "nowhere";
  assert.throws(() => parseScene(bad({ skeleton: sk })), /skeleton\.bodies\[1\]\.parent/);
  const sk2 = structuredClone(fixture.skeleton); sk2.joints[0].sign = 2;
  assert.throws(() => parseScene(bad({ skeleton: sk2 })), /skeleton\.joints\[0\]\.sign/);
  const sk3 = structuredClone(fixture.skeleton); delete sk3.patches;
  assert.throws(() => parseScene(bad({ skeleton: sk3 })), /skeleton\.patches/);
  const joints = structuredClone(fixture.frames.joints); joints[4].pop();
  assert.throws(() => parseScene(bad({ frames: { ...fixture.frames, joints } })), /frames\.joints\[4\]/);
  const { root: _r, ...noRoot } = fixture.frames;
  assert.throws(() => parseScene(bad({ frames: noRoot })), /frames\.root/);
});

test("parseScene accepts a box prop, static on every frame", () => {
  const n = fixture.n_frames as number;
  const s = parseScene(bad({
    geoms: [...fixture.geoms, { id: 999, kind: "box", role: "prop", segment: "prop.box", size: [0.3, 0.2, 0.15] }],
    frames: {
      ...fixture.frames,
      pos: fixture.frames.pos.map((f: number[][]) => [...f, [0, -0.4, 0.15]]),
      quat: fixture.frames.quat.map((f: number[][]) => [...f, [1, 0, 0, 0]]),
    },
  }));
  const k = s.geoms.findIndex((g) => g.segment === "prop.box");
  assert.deepEqual(s.geoms[k].size, [0.3, 0.2, 0.15]);
  assert.equal(new Set(s.frames.pos.map((f) => f[k].join())).size, 1);
  assert.equal(s.frames.pos.length, n);
});

test("a motion that advances is played on the spot, the floor left where it is", () => {
  const n = fixture.n_frames;
  const walk = { ...fixture, dynamics: { flights: [], advance_m: [1.2, 0.1] } };
  const s = parseScene(walk);
  const floor = fixture.geoms.findIndex((g: { kind: string }) => g.kind === "plane"), body = fixture.geoms.findIndex((g: { kind: string }) => g.kind !== "plane");
  const near = (a: number[], b: number[]): void => a.forEach((v, k) => assert.ok(Math.abs(v - b[k]) < 1e-9, `${a} ${b}`));
  const was = fixture.frames.pos[n - 1][body];
  near(s.frames.pos[n - 1][body], [was[0] - 0.1, was[1] + 1.2, was[2]]);
  near(s.frames.pos[0][body], fixture.frames.pos[0][body]);
  const root = fixture.frames.root.pos[n - 1];
  near(s.frames.root.pos[n - 1], [root[0] - 0.1, root[1] + 1.2, root[2]]);
  if (floor >= 0) near(s.frames.pos[n - 1][floor], fixture.frames.pos[n - 1][floor]);
  near(walk.frames.pos[n - 1][body], was);                                  // what was given is not touched
  near(parseScene(s).frames.pos[n - 1][body], s.frames.pos[n - 1][body]);   // and it is moved once
  assert.equal(parseScene({ ...fixture, dynamics: { flights: [[3, 9]] } }).onTheSpot, undefined);
  assert.throws(() => parseScene({ ...fixture, dynamics: { flights: [], advance_m: [1] } }), /advance_m/);
});

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { parseScene, type FootShape, type SceneBundle, type Side } from "../src/scene.ts";
import { footModel, footParts, type FootModel, type FootPart } from "../src/feet.ts";

const load = (f: string) => JSON.parse(readFileSync(new URL(`./fixtures/${f}.json`, import.meta.url), "utf8"));
const raw = load("example_mixed_grip_deadlift.male.scene");
const plain = load("example_pushup.male.scene");
const bundle = parseScene(raw);
const women = load("legs.female") as SceneBundle; // the legs alone of a woman's bundle

type P3 = number[];
type Tri = [P3, P3, P3];
const DEG = Math.PI / 180;
const MM = 1000;
const SOLE_TOLERANCE = 0.002;
const add = (a: P3, b: P3): P3 => a.map((v, i) => v + b[i]);
const sub = (a: P3, b: P3): P3 => a.map((v, i) => v - b[i]);
const dot = (a: P3, b: P3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: P3, b: P3): P3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const triangles = (p: { points: P3[]; faces: number[][] }): Tri[] => p.faces.map((f) => f.map((i) => p.points[i]) as Tri);
/** A foot of another size: everything the drawing reads, scaled. */
const scaled = (m: FootModel, k: number): FootModel => {
  const s = (v: number[]) => v.map((x) => x * k);
  const points = Object.fromEntries(Object.entries(m.shape.points).map(([n, v]) => [n, s(v)])) as FootShape["points"];
  return { shape: { ...m.shape, points, length: m.shape.length * k }, hinge: s(m.hinge), ankle: s(m.ankle), shin: { end: s(m.shin.end), radius: m.shin.radius * k } };
};
const FEET: [string, FootModel][] = (["L", "R"] as Side[]).flatMap((side): [string, FootModel][] => {
  const man = footModel(bundle, side)!, woman = footModel(women, side)!;
  return [[`man ${side}`, man], [`woman ${side}`, woman], [`1.50 m woman ${side}`, scaled(woman, 1.5 / women.stature_m)], [`2.00 m man ${side}`, scaled(man, 2 / bundle.stature_m)]];
});

/** Heights at which the vertical through (x, y) crosses a surface. */
function crossings(tris: Tri[], x: number, y: number): number[] {
  const out: number[] = [];
  for (const [a, b, c] of tris) {
    const d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (Math.abs(d) < 1e-14) continue;
    const u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d;
    const v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d;
    if (u >= 0 && v >= 0 && u + v <= 1) out.push(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]));
  }
  return out.sort((p, q) => p - q);
}
const inside = (tris: Tri[], p: P3): boolean => crossings(tris, p[0] + 1.3e-7, p[1] + 2.1e-7).filter((z) => z > p[2]).length % 2 === 1;

/** A point turned about the axis through ``c`` that raises the toes. */
const raise = (p: P3, c: P3, deg: number): P3 => {
  const [, y, z] = sub(p, c), a = deg * DEG;
  return add(c, [p[0] - c[0], y * Math.cos(a) + z * Math.sin(a), z * Math.cos(a) - y * Math.sin(a)]);
};
const hindfoot = (parts: FootPart[]): FootPart => parts.find((p) => p.on === "hindfoot")!;
const toesOf = (parts: FootPart[]): FootPart[] => parts.filter((p) => p.on === "toes");
const lowest = (ps: P3[]): number => Math.min(...ps.map((p) => p[2]));

test("a bundle without feet is still a bundle, and draws none", () => {
  const b = parseScene(plain);
  assert.equal(b.feet, undefined);
  assert.equal(footModel(b, "L"), null);
});

test("parseScene checks the feet", () => {
  const bad = (edit: (f: any) => void) => { const s = structuredClone(raw); edit(s.feet); return () => parseScene(s); };
  assert.throws(bad((f) => { delete f.R; }), /feet\.R/);
  assert.throws(bad((f) => { f.L.geom = 999; }), /feet\.L\.geom/);
  assert.throws(bad((f) => { f.L.toes.geom = f.R.toes.geom; }), /feet\.L\.toes\.geom/);
  assert.throws(bad((f) => { delete f.R.points.mt1_head; }), /feet\.R\.points\.mt1_head/);
  assert.throws(bad((f) => { f.L.up = [0, 1]; }), /feet\.L\.up/);
  assert.throws(bad((f) => { f.L.length = 0; }), /feet\.L\.length/);
});

test("the surfaces are closed and look out, on both sides", () => {
  for (const [name, m] of FEET) for (const p of footParts(m)) {
    const edges = new Map<string, number>();
    for (const [a, b, c] of p.faces) for (const [i, j] of [[a, b], [b, c], [c, a]]) edges.set(`${i},${j}`, (edges.get(`${i},${j}`) ?? 0) + 1);
    for (const [e, n] of edges) assert.ok(n === 1 && edges.get(e.split(",").reverse().join(",")) === 1, `${name} ${p.name}: edge ${e}`);
    const volume = triangles(p).reduce((s, [a, b, c]) => s + dot(a, cross(b, c)) / 6, 0);
    assert.ok(volume > 0, `${name} ${p.name} looks out`);
    assert.ok(p.points.every((q) => q.every(Number.isFinite)));
  }
});

test("the left foot is the mirror image of the right one", () => {
  const [l, r] = (["L", "R"] as Side[]).map((s) => footParts(footModel(bundle, s)!));
  l.forEach((p, i) => p.points.forEach((q, j) => {
    const o = r[i].points[j];
    assert.ok(Math.abs(q[0] + o[0]) < 1e-9 && Math.abs(q[1] - o[1]) < 1e-9 && Math.abs(q[2] - o[2]) < 1e-9);
  }));
});

test("the drawn sole is the plane of the model's plantar points", (t) => {
  for (const [name, m] of FEET) {
    const parts = footParts(m), foot = triangles(hindfoot(parts));
    const floor = m.shape.points.heel_med[2];
    const toes = toesOf(parts).map((p) => lowest(p.points.map((q) => add(q, m.hinge))) - floor);
    const all = [lowest(hindfoot(parts).points) - floor, ...toes];
    for (const d of all) assert.ok(Math.abs(d) <= SOLE_TOLERANCE, `${name}: a part ends ${(MM * d).toFixed(2)} mm from the sole's plane`);
    const under = (["heel_med", "heel_lat", "mt1_head", "mt5_head"] as const).map((k) => {
      const [x, y] = m.shape.points[k];
      const d = crossings(foot, x, y)[0] - floor;
      assert.ok(Math.abs(d) <= SOLE_TOLERANCE, `${name}: the sole at ${k} is ${(MM * d).toFixed(2)} mm off`);
      return `${k} ${(MM * d).toFixed(2)}`;
    });
    t.diagnostic(`${name}: lowest ${all.map((d) => (MM * d).toFixed(2)).join(" ")} mm; ${under.join(", ")} mm`);
  }
});

test("it has a foot's shape: an arch inside, a ball wider than the heel, a big toe and four stepped ones", () => {
  for (const [name, m] of FEET) {
    const parts = footParts(m), foot = hindfoot(parts), { points, medial, length } = m.shape;
    const k = length / 0.265;
    const floor = points.heel_med[2];
    const mid = points.heel_med.map((v, i) => (v + points.mt1_head[i]) / 2);
    const lat = points.heel_lat.map((v, i) => (v + points.mt5_head[i]) / 2);
    const tris = triangles(foot);
    assert.ok(crossings(tris, mid[0] * 0.8, mid[1])[0] - floor > 0.007 * k, `${name}: the arch`);
    assert.ok(crossings(tris, lat[0] * 0.8, lat[1])[0] - floor < 0.003 * k, `${name}: the outer edge lies on the floor`);
    const width = (y: number): number => {
      const xs = foot.points.filter((p) => Math.abs(p[1] - y) < 0.012 * k).map((p) => p[0]);
      return Math.max(...xs) - Math.min(...xs);
    };
    assert.ok(width(points.mt1_head[1]) > 1.35 * width(points.heel_med[1]), `${name}: the ball is the widest`);
    const toes = toesOf(parts);
    assert.equal(toes.length, 5);
    const across = toes.map((p) => dot(p.points.reduce(add, [0, 0, 0]).map((v) => v / p.points.length), medial));
    const ends = toes.map((p) => Math.min(...p.points.map((q) => q[1])));
    for (let i = 1; i < 5; i++) assert.ok(across[i] < across[i - 1] && ends[i] > ends[i - 1], `${name}: toe ${i + 1} is beside and behind the one before`);
    const wide = toes.map((p) => Math.max(...p.points.map((q) => q[0])) - Math.min(...p.points.map((q) => q[0])));
    assert.ok(wide[0] > 1.35 * Math.max(...wide.slice(1)), `${name}: the big toe is the thickest`);
    assert.ok(Math.abs(ends[0] - (points.toe_tip[1] - m.hinge[1])) < 0.002, `${name}: it ends at the model's toe tip`);
  }
});

test("bent toes stay rooted in the ball: no gap at the hinge", () => {
  const [lo, hi] = bundle.skeleton.joints.find((j) => j.dof === "mtp_ext.L")!.range!;
  for (const [name, m] of FEET.slice(0, 2)) {
    const parts = footParts(m), foot = triangles(hindfoot(parts));
    for (const toe of toesOf(parts)) {
      const root = toe.points.filter((p) => p[1] >= -1e-9); // all of the toe that is not in front of the hinge
      assert.ok(root.length > 30);
      for (let deg = lo; deg <= hi; deg += (hi - lo) / 10) for (const p of root) {
        const q = raise(add(p, m.hinge), m.hinge, deg);
        assert.ok(inside(foot, q), `${name}: ${toe.name} leaves the ball at ${deg} deg`);
      }
    }
  }
});

test("on tiptoe the toes and the ball stand on the floor", (t) => {
  for (const [name, m] of FEET) {
    const parts = footParts(m), floor = m.shape.points.heel_med[2];
    const ball: string[] = [];
    // the heel up and the toes flat: the foot turned about the hinge, whose height the toes keep
    for (const deg of [10, 20, 30, 40, 50, 60]) {
      const d = lowest(hindfoot(parts).points.map((p) => raise(p, m.hinge, -deg))) - floor;
      assert.ok(Math.abs(d) <= SOLE_TOLERANCE, `${name}: the ball is ${(MM * d).toFixed(2)} mm off the floor at ${deg} deg`);
      ball.push((MM * d).toFixed(2));
    }
    // standing on the ends of the toes, as in a push-up: the drawn tip is where the model's is
    const ends: string[] = [];
    for (const deg of [15, 30, 45, 60, 75, 90]) {
      const at = (p: P3): P3 => raise(p, m.hinge, -deg);
      const d = Math.min(...toesOf(parts).map((p) => lowest(p.points.map((q) => at(add(q, m.hinge)))))) - at(m.shape.points.toe_tip)[2];
      assert.ok(Math.abs(d) <= SOLE_TOLERANCE, `${name}: the toe ends ${(MM * d).toFixed(2)} mm off at ${deg} deg`);
      ends.push((MM * d).toFixed(2));
    }
    t.diagnostic(`${name}: ball ${ball.join(" ")} mm, toe ends ${ends.join(" ")} mm`);
  }
});

test("the end of the leg joins the capsule above to the foot below", () => {
  for (const [name, m] of FEET) {
    const parts = footParts(m), leg = parts.find((p) => p.on === "shank")!;
    const tris = triangles(leg), foot = triangles(hindfoot(parts));
    for (let i = 0; i <= 10; i++) assert.ok(inside(tris, m.shin.end.map((v, j) => v + (i / 10) * 0.98 * (m.ankle[j] - v))), `${name}: solid down to the ankle`);
    // its end turns about the ankle without leaving the foot open: always in it, whatever the ankle's angle
    const end = leg.points.map((p) => sub(p, m.ankle)).filter((p) => p[2] < 0);
    const reach = Math.max(...end.map((p) => Math.hypot(p[1], p[2])));
    assert.ok(inside(foot, [0, 0, -0.9 * reach]), `${name}: the foot holds the ankle`);
  }
});

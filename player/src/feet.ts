import type { Vec3 } from "./frames.ts";
import type { FootShape, SceneBundle, Side } from "./scene.ts";

/**
 * The mannequin's bare foot as a few closed surfaces: the hindfoot from the heel to the ball, five toes that turn
 * with their own body, and the end of the lower leg down to the ankle. Drawn in place of the two capsules the model
 * has; no part of the motion.
 *
 * Everything is laid out in three directions of the foot: ``u`` from the ankle toward the toes, ``t`` toward the big
 * toe and ``n`` up from the sole, in metres. Sizes are those of a foot REF.length long (own estimates) and scale with
 * the model's own points: the heel's and the ball's width, the ankle's and the hinge's height, the length.
 *
 * The ball ends round about the toes' hinge and each toe starts in a round root on it, so that they turn into each
 * other without opening; the leg ends in a solid of revolution about the ankle's axis for the same reason.
 */
export type FootTone = "foot" | "toe";
/** The body a surface moves with. */
export type FootBody = "hindfoot" | "toes" | "shank";
export type FootPart = {
  name: string;
  tone: FootTone;
  on: FootBody;
  /** Corners in the frame of its body (the engine's axes), and triangles that look out. */
  points: Vec3[];
  faces: [number, number, number][];
};
/** What a foot is drawn from: its shape and what the skeleton says of its hinge, its ankle and the leg above. */
export type FootModel = { shape: FootShape; hinge: number[]; ankle: number[]; shin: { end: number[]; radius: number } };

const REF = { length: 0.2654, ankle: 0.0698, hinge: 0.0233, heel: 0.0531, ball: 0.0876 };
const ANKLE_AT = 0.23, HINGE_AT = 0.73; // fractions of the length, from the heel, of the stations below
/** From the heel to the hinge: at, medial and lateral edge from the middle, top, height of the widest line, arch, lateral slope, squareness of the dome. */
const STATIONS = [
  [0.0, 0.034, 0.034, 0.058, 0.021, 0, 0, 2.4],
  [0.1, 0.034, 0.034, 0.07, 0.021, 0, 0, 2.7],
  [0.17, 0.0335, 0.0345, 0.082, 0.022, 0, 0, 3.1],
  [0.23, 0.032, 0.0345, 0.088, 0.024, 0.003, 0.02, 3.2],
  [0.32, 0.0315, 0.036, 0.085, 0.028, 0.012, 0.06, 2.9],
  [0.41, 0.0325, 0.038, 0.076, 0.031, 0.019, 0.14, 2.5],
  [0.5, 0.035, 0.0415, 0.0645, 0.03, 0.019, 0.22, 2.3],
  [0.6, 0.0435, 0.048, 0.052, 0.026, 0.01, 0.28, 2.2],
  [0.67, 0.05, 0.052, 0.0445, 0.0238, 0.003, 0.3, 2.2],
  [0.73, 0.052, 0.052, 0.0395, 0.0233, 0, 0.3, 2.2],
] as const;
const HEEL_ROUND = 0.1; // of the length
const BALL_SLANT = 0.016; // how much further back the ball ends at the little toe's side than at the big toe's
/** Per toe: across at its root and its tip, how far along the foot it ends, half width, cap and the tip's top. */
const TOES = [
  { name: "big", from: 0.0315, to: 0.0278, end: 1, half: 0.0136, cap: 0.0095, top: 0.0215 },
  { name: "second", from: 0.0095, to: 0.0055, end: 0.968, half: 0.0084, cap: 0.0078, top: 0.0165 },
  { name: "third", from: -0.0065, to: -0.0092, end: 0.934, half: 0.0082, cap: 0.0075, top: 0.016 },
  { name: "fourth", from: -0.022, to: -0.0233, end: 0.895, half: 0.008, cap: 0.0073, top: 0.0155 },
  { name: "little", from: -0.036, to: -0.0364, end: 0.853, half: 0.0082, cap: 0.0073, top: 0.015 },
];
const ROOT_UNDER = 0.0012; // a toe's root stays this far under the ball
const BIG_TOE_OVER = 0.0016; // a rounded tip stands on its pad a little behind its end
const ANKLE = { across: 0.0335, round: 0.0305 };
const AROUND = 32, LEG_AROUND = 20; // the leg has as many sides as the capsule it continues, so that they meet flush

type P3 = [number, number, number];
type Ring = P3[];
const dot = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const mix = (a: number, b: number, f: number): number => a + (b - a) * f;
const smooth = (a: number, b: number, x: number): number => {
  const f = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return f * f * (3 - 2 * f);
};

/** A smooth curve through a column of a table whose first column is the abscissa. */
function curve(rows: readonly (readonly number[])[], col: number): (x: number) => number {
  const slope = (i: number): number => {
    const a = rows[Math.max(0, i - 1)], b = rows[Math.min(rows.length - 1, i + 1)];
    return (b[col] - a[col]) / (b[0] - a[0]);
  };
  return (x) => {
    let i = 0;
    while (i < rows.length - 2 && x > rows[i + 1][0]) i++;
    const h = rows[i + 1][0] - rows[i][0];
    const f = Math.min(1, Math.max(0, (x - rows[i][0]) / h));
    const f2 = f * f, f3 = f2 * f;
    return (2 * f3 - 3 * f2 + 1) * rows[i][col] + (f3 - 2 * f2 + f) * h * slope(i) + (3 * f2 - 2 * f3) * rows[i + 1][col] + (f3 - f2) * h * slope(i + 1);
  };
}

type Section = { u: number; mid: number; medial: number; lateral: number; low: number; wide: number; top: number; flat: number; dome?: number; arch?: number; slope?: number };

/** A section across the foot: flat below, domed above, widest at ``wide``. */
function section(s: Section, slant: (t: number) => number = () => 0): Ring {
  const out: Ring = [];
  for (let i = 0; i < AROUND; i++) {
    const a = (2 * Math.PI * i) / AROUND;
    const c = Math.cos(a), v = Math.sin(a);
    const under = v < 0;
    const square = 2 / (under ? s.flat : (s.dome ?? 2.2));
    const x = Math.sign(c) * Math.abs(c) ** square;
    const y = Math.abs(v) ** square;
    const t = s.mid + x * (x > 0 ? s.medial : s.lateral);
    const n = under
      ? s.wide - (s.wide - s.low) * y + (s.arch ?? 0) * y * smooth(-0.35, 0.9, x)
      : s.wide + (s.top - s.wide) * y * (1 - (s.slope ?? 0) * 0.5 * (1 - x));
    out.push([s.u + slant(t), t, n]);
  }
  return out;
}

/** Height of a section's upper side at a point across it. */
function topAt(ring: Ring, t: number): number {
  for (let i = 0; i < AROUND / 2; i++) {
    const [a, b] = [ring[i], ring[i + 1]]; // from the big toe's side over the top to the other
    if (t <= a[1] && t >= b[1]) return mix(a[2], b[2], (a[1] - t) / Math.max(a[1] - b[1], 1e-9));
  }
  return ring[0][2];
}

/** The closed surface over a row of rings, looking out. */
function surface(rings: Ring[]): { points: P3[]; faces: [number, number, number][] } {
  const points = rings.flat();
  const m = rings[0].length;
  const faces: [number, number, number][] = [];
  for (let r = 0; r + 1 < rings.length; r++) for (let i = 0; i < m; i++) {
    const j = (i + 1) % m;
    const [a, b, c, d] = [r * m + i, r * m + j, (r + 1) * m + i, (r + 1) * m + j];
    faces.push([a, c, b], [b, c, d]);
  }
  for (const [r, last] of [[0, false], [rings.length - 1, true]] as const) {
    const ring = rings[r];
    const pole = points.push([0, 1, 2].map((k) => ring.reduce((sum, p) => sum + p[k], 0) / m) as P3) - 1;
    for (let i = 0; i < m; i++) {
      const [a, b] = [r * m + i, r * m + ((i + 1) % m)];
      faces.push(last ? [a, pole, b] : [b, pole, a]);
    }
  }
  return { points, faces };
}

const volume = (points: readonly P3[], faces: readonly (readonly number[])[]): number =>
  faces.reduce((sum, [a, b, c]) => {
    const [p, q, r] = [points[a], points[b], points[c]];
    return sum + p[0] * (q[1] * r[2] - q[2] * r[1]) + p[1] * (q[2] * r[0] - q[0] * r[2]) + p[2] * (q[0] * r[1] - q[1] * r[0]);
  }, 0) / 6;

/** The model of one foot of a bundle, or null when it carries none. */
export function footModel(b: SceneBundle, side: Side): FootModel | null {
  const shape = b.feet?.[side];
  if (!shape) return null;
  const bodies = new Map(b.skeleton.bodies.map((x) => [x.name, x]));
  const own = b.skeleton.geoms.find((g) => g.id === shape.shank.geom);
  const size = b.geoms.find((g) => g.id === shape.shank.geom)?.size;
  const toes = bodies.get(shape.toes.body);
  if (!own || !size || !toes || toes.parent !== shape.body) return null;
  // the ankle in the leg's frame: the bodies between them, all parallel at rest
  let ankle = [0, 0, 0];
  for (let at = shape.body; at !== shape.shank.body;) {
    const body = bodies.get(at);
    if (!body?.parent) return null;
    ankle = ankle.map((v, i) => v + body.pos[i]);
    at = body.parent;
  }
  const [w, x, y, z] = own.quat;
  const axis = [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)];
  const half = (size[1] ?? 0) * (dot(axis, shape.up) > 0 ? -1 : 1);
  return { shape, hinge: toes.pos, ankle, shin: { end: own.pos.map((v, i) => v + half * axis[i]), radius: size[0] } };
}

/** The surfaces of one foot. */
export function footParts(m: FootModel): FootPart[] {
  const { shape } = m;
  const local = (v: readonly number[]): P3 => [dot(v, shape.forward), dot(v, shape.medial), dot(v, shape.up)];
  const at = Object.fromEntries(Object.entries(shape.points).map(([k, v]) => [k, local(v)])) as Record<keyof FootShape["points"], P3>;
  const floor = at.heel_med[2];
  const hinge = local(m.hinge);
  const R = hinge[2] - floor;
  const tip = at.toe_tip[0];
  const back = tip - shape.length;
  const k = shape.length / REF.length;
  const heel = { mid: (at.heel_med[1] + at.heel_lat[1]) / 2, k: (at.heel_med[1] - at.heel_lat[1]) / REF.heel };
  const ball = { mid: (at.mt1_head[1] + at.mt5_head[1]) / 2, k: (at.mt1_head[1] - at.mt5_head[1]) / REF.ball };
  const high = { ankle: -floor / REF.ankle, hinge: R / REF.hinge };

  const parts: FootPart[] = [];
  const add = (name: string, tone: FootTone, on: FootBody, origin: readonly number[], rings: Ring[]): void => {
    const { points, faces } = surface(rings);
    const body = points.map(([u, t, n]) => [0, 1, 2].map((i) =>
      u * shape.forward[i] + t * shape.medial[i] + (n + floor) * shape.up[i] - origin[i]) as Vec3);
    // the right foot is a mirror image: its triangles turn the other way
    parts.push({ name, tone, on, points: body, faces: volume(body, faces) < 0 ? faces.map(([a, b, c]) => [a, c, b]) : faces });
  };

  // ---- heel to ball
  const [medial, lateral, top, wide, arch, slope, dome] = [1, 2, 3, 4, 5, 6, 7].map((c) => curve(STATIONS, c));
  const big = ball.mid + TOES[0].from * ball.k;
  const slantAt = (s: number) => (t: number): number => (BALL_SLANT * k * smooth(0.5, HINGE_AT, s) * (t - big)) / (0.085 * ball.k);
  const stationAt = (s: number): Section => {
    const f = smooth(0.3, 0.6, s);
    const kt = mix(heel.k, ball.k, f), kn = mix(high.ankle, high.hinge, smooth(0.4, HINGE_AT, s));
    return {
      u: s < ANKLE_AT ? mix(back, 0, s / ANKLE_AT) : mix(0, hinge[0], (s - ANKLE_AT) / (HINGE_AT - ANKLE_AT)),
      mid: mix(heel.mid, ball.mid, f), medial: medial(s) * kt, lateral: lateral(s) * kt,
      low: 0, wide: wide(s) * kn, top: top(s) * kn, flat: 8, arch: arch(s) * kn, slope: slope(s), dome: dome(s),
    };
  };
  /** A section drawn in by ``f`` toward its widest line, as a round end does; by ``under`` below it. */
  const drawnIn = (s: Section, f: number, narrow: number, under = f): Section => ({
    ...s, medial: s.medial * narrow, lateral: s.lateral * narrow, low: mix(s.wide, s.low, under), top: mix(s.wide, s.top, f), arch: (s.arch ?? 0) * f,
  });
  const rings: Ring[] = [];
  for (const deg of [6, 16, 28, 42, 56, 72]) {
    const f = Math.sin((deg * Math.PI) / 180);
    rings.push(section(drawnIn(stationAt(HEEL_ROUND * (1 - Math.cos((deg * Math.PI) / 180))), f, f ** 0.9)));
  }
  for (let i = 0; i <= 22; i++) {
    const s = mix(HEEL_ROUND, HINGE_AT, i / 22);
    rings.push(section(stationAt(s), slantAt(s)));
  }
  const end = { ...stationAt(HINGE_AT), wide: R };
  for (const deg of [14, 28, 42, 55, 67, 77, 85]) {
    const f = Math.cos((deg * Math.PI) / 180);
    rings.push(section({ ...drawnIn(end, f, 1 - 0.2 * (1 - f)), u: hinge[0] + R * Math.sin((deg * Math.PI) / 180) }, slantAt(HINGE_AT)));
  }
  const over = section(end);
  add("hindfoot", "foot", "hindfoot", [0, 0, 0], rings);

  // ---- toes
  for (const toe of TOES) {
    const last = mix(hinge[0], tip, (toe.end - HINGE_AT) / (1 - HINGE_AT)) + (toe.end === 1 ? BIG_TOE_OVER * k : 0);
    const cap = toe.cap * k, half = toe.half * ball.k;
    // the root's radius about the hinge: as high as the ball allows
    const root = Math.min(...[-0.7, 0, 0.7].map((x) => topAt(over, ball.mid + toe.from * ball.k + x * half))) - R - ROOT_UNDER * k;
    const long = last - cap - hinge[0];
    const stage = (v: number): Section => {
      const tall = mix(R + root, toe.top * high.hinge, smooth(0, 1, v) * 0.75 + v * 0.25);
      const low = (R - root) * (1 - smooth(0, 0.62, v));
      const w = half * (1 - 0.07 * Math.sin(Math.PI * v) + 0.05 * v);
      return { u: hinge[0] + v * long, mid: ball.mid + mix(toe.from, toe.to, v) * ball.k, medial: w, lateral: w, low, wide: mix(R, 0.3 * toe.top * high.hinge, smooth(0, 0.7, v)), top: tall, flat: 2.6 };
    };
    const toeRings: Ring[] = [];
    for (const deg of [8, 25, 45, 65]) {
      const a = (deg * Math.PI) / 180;
      toeRings.push(section({ ...drawnIn(stage(0), Math.sin(a), Math.sin(a)), u: hinge[0] - root * Math.cos(a) }));
    }
    for (let i = 0; i <= 10; i++) toeRings.push(section(stage(i / 10)));
    for (const deg of [18, 36, 54, 70, 83]) {
      const a = (deg * Math.PI) / 180;
      toeRings.push(section({ ...drawnIn(stage(1), Math.cos(a), Math.cos(a) ** 0.8, Math.cos(a) ** 0.6), u: last - cap + cap * Math.sin(a) }));
    }
    add(`toe.${toe.name}`, "toe", "toes", m.hinge, toeRings);
  }

  // ---- the end of the leg, from the capsule the model has down to the ankle
  const from = local(m.shin.end.map((v, i) => v - m.ankle[i]));
  const r0 = m.shin.radius * 1.002;
  const across = ANKLE.across * k, round = ANKLE.round * k;
  if (from[2] > 0.25 * round) {
    const ringAt = (u: number, t: number, n: number, ru: number, rt: number): Ring =>
      Array.from({ length: LEG_AROUND }, (_, i) => {
        const a = (2 * Math.PI * i) / LEG_AROUND;
        return [u + ru * Math.sin(a), t + rt * Math.cos(a), n - floor];
      });
    // it starts as a dome inside the capsule, so that no edge shows where it comes out
    const leg: Ring[] = [80, 60, 40, 20].map((deg) => {
      const a = (deg * Math.PI) / 180;
      return ringAt(from[0], from[1], from[2] + r0 * Math.sin(a), r0 * Math.cos(a), r0 * Math.cos(a));
    });
    for (let i = 0; i <= 10; i++) {
      const f = i / 10, g = smooth(0, 1, f);
      leg.push(ringAt(mix(from[0], 0, f), mix(from[1], 0, f), mix(from[2], 0, f), mix(r0, round, g), mix(r0, across, g)));
    }
    for (const deg of [15, 30, 45, 60, 75, 86]) {
      const a = (deg * Math.PI) / 180;
      leg.push(ringAt(0, 0, -round * Math.sin(a), round * Math.cos(a), across * Math.cos(a)));
    }
    add("ankle", "foot", "shank", m.ankle.map((v) => -v), leg);
  }
  return parts;
}

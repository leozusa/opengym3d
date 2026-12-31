import { toThreeAxes, type Vec3 } from "./frames.ts";
import type { GripStyle, HandShape, HandState } from "./scene.ts";

/**
 * The mannequin's hand as a handful of solids: a palm, four fingers of three segments, a thumb and, for straps,
 * a cuff and a band. It says which way the palm faces, what the hand closes around and how; it is drawn in
 * place of the one capsule the model has and is no part of the motion.
 *
 * Everything is placed in three directions of the hand: ``u`` from the wrist to the knuckles, ``n`` out of the
 * palm and ``t`` toward the thumb, in metres from the wrist. Sizes are those of an adult hand whose wrist and
 * knuckles are REF_LENGTH apart and scale with it (own estimates).
 */
export type Tone = "palm" | "finger" | "thumb" | "strap";
export type Unt = [number, number, number];
export type Part =
  | { kind: "limb"; tone: Tone; name: string; a: Unt; b: Unt; r: number }
  | { kind: "block"; tone: Tone; name: string; u: [number, number]; n: [number, number]; t: [number, number]; taper: number }
  | { kind: "ring"; tone: Tone; name: string; a: Unt; b: Unt; r: number }
  | { kind: "band"; tone: Tone; name: string; a: Unt; b: Unt; width: number; thick: number };

const REF_LENGTH = 0.0886;
const PALM = { from: 0.004, thick: 0.026, thumbSide: 0.041, littleSide: -0.039, taper: 0.74 };
const FINGERS = [
  { name: "index", t: 0.0295, u: -0.002, r: 0.0088, len: [0.044, 0.026, 0.02], spread: 0.09 },
  { name: "middle", t: 0.0097, u: 0.002, r: 0.0092, len: [0.049, 0.03, 0.021], spread: 0.02 },
  { name: "ring", t: -0.0107, u: -0.002, r: 0.0088, len: [0.045, 0.028, 0.021], spread: -0.06 },
  { name: "little", t: -0.0302, u: -0.009, r: 0.0077, len: [0.035, 0.021, 0.018], spread: -0.15 },
];
const THUMB = { r: 0.0104, base: [0.016, 0.031] as const };
const STRAP = { cuff: 0.0345, cuffHalf: 0.014, cuffAt: -0.016, over: 0.0042, from: -0.074, to: -0.042, width: 0.024, thick: 0.004 };
const FINGERS_OVER_HOOK = 2; // the index and the middle finger hold the thumb down
const HOOK_REACH = 1.35; // drawn a little longer there, so that their tips are seen over the thumb

const DEG = Math.PI / 180;
type P2 = [number, number];
const polar = (c: P2, r: number, deg: number): P2 => [c[0] + r * Math.cos(deg * DEG), c[1] + r * Math.sin(deg * DEG)];

/**
 * The joints of a chain of segments laid round a circle from outside it, each segment touching it: from ``p``
 * over the side away from the palm and back toward the wrist, the way a finger closes round a bar.
 */
export function wrap(p: P2, c: P2, radius: number, lengths: readonly number[]): P2[] {
  const out: P2[] = [p];
  for (const l of lengths) {
    const [x, y] = out[out.length - 1];
    const d = Math.hypot(c[0] - x, c[1] - y);
    const to = Math.atan2(c[1] - y, c[0] - x);
    const dir = to - (d > radius ? Math.asin(radius / d) : Math.PI / 2);
    out.push([x + l * Math.cos(dir), y + l * Math.sin(dir)]);
  }
  return out;
}

/** The same finger bent round a circle: its first joint where it can turn under, the rest shared by the other two. */
function closing(p: P2, c: P2, radius: number, lengths: readonly number[]): number[] {
  const total = lengths.reduce((a, b) => a + b, 0);
  const first = Math.min(lengths[0], Math.max(0.35 * lengths[0], c[0] - p[0] + 0.9 * radius));
  return [first, 0.58 * (total - first), 0.42 * (total - first)];
}

const dot = (a: readonly number[], b: readonly number[]): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The solids of one hand in one state, drawn with ``style`` (the state's own when not given). */
export function handParts(shape: HandShape, state: HandState, style?: GripStyle): Part[] {
  const k = shape.length / REF_LENGTH;
  const s = (v: number): number => v * k;
  const local = (v: readonly number[]): Unt => [dot(v, shape.fingers), dot(v, shape.palm), dot(v, shape.thumb)];
  const parts: Part[] = [];
  const chain = (name: string, tone: Tone, r: number, joints: Unt[]): void => {
    for (let i = 0; i + 1 < joints.length; i++) parts.push({ kind: "limb", tone, name: `${name}.${i + 1}`, a: joints[i], b: joints[i + 1], r });
  };

  const holds = state.state === "fist" && state.point !== undefined && state.axis !== undefined && state.radius !== undefined;
  const how: GripStyle = holds ? (style ?? state.style ?? "full") : "full";
  // where the palm's surface is: on what it lies on, or behind the bar it closes around
  let face = shape.surface;
  let r = s(0.004);
  let at: Unt = [0, 0, 0];
  let axis: Unt = [0, 0, 1];
  let knuckles = shape.length;
  if (state.state === "fist") {
    if (holds) {
      r = state.radius!;
      at = local(state.point!);
      axis = local(state.axis!);
      face = Math.min(shape.surface, at[1] - r + s(0.001));
      knuckles = Math.min(shape.length, at[0] - s(0.002));
    } else {
      face = 0;
      at = [knuckles - s(0.03), face + s(0.013), 0];
    }
  }
  /** Centre of what the hand holds, across the fingers, beside a point ``t`` of the hand's width. */
  const centre = (t: number): P2 => {
    const f = Math.abs(axis[2]) > 0.3 ? (t - at[2]) / axis[2] : 0;
    return [at[0] + f * axis[0], at[1] + f * axis[1]];
  };

  parts.push({
    kind: "block", tone: "palm", name: "palm",
    u: [s(PALM.from), knuckles + s(0.004)], n: [face - s(PALM.thick), face], t: [s(PALM.littleSide), s(PALM.thumbSide)], taper: PALM.taper,
  });

  const rt = s(THUMB.r);
  FINGERS.forEach((f, i) => {
    const rf = s(f.r);
    const t = s(f.t);
    const start: P2 = [knuckles + s(f.u), face - (state.state === "fist" ? s(0.0115) : rf)];
    let lens = f.len.map(s);
    if (state.state === "fist") {
      let c = centre(t);
      let radius = r + rf;
      if (how === "hook" && i < FINGERS_OVER_HOOK) {
        c = polar(c, rt, HOOK_AT);
        radius += 0.6 * rt;
        lens = lens.map((l) => l * HOOK_REACH);
      }
      chain(f.name, "finger", rf, wrap(start, c, radius, closing(start, c, radius, lens)).map(([u, n]): Unt => [u, n, t]));
      return;
    }
    const bends = state.state === "open" ? [0, 0, 0] : [24, 30, 18];
    let bend = 0;
    let q: Unt = [start[0], start[1], t];
    const joints: Unt[] = [q];
    lens.forEach((l, j) => {
      bend += bends[j];
      const along = l * Math.cos(bend * DEG);
      q = [q[0] + along * Math.cos(f.spread), q[1] + l * Math.sin(bend * DEG), q[2] + along * Math.sin(f.spread)];
      joints.push(q);
    });
    chain(f.name, "finger", rf, joints);
  });

  const base: Unt = [s(THUMB.base[0]), face - s(0.011), s(THUMB.base[1])];
  let thumb: Unt[];
  const round = (t: number, radius: number, deg: number): Unt => [...polar(centre(s(t)), radius, deg), s(t)] as Unt;
  if (state.state === "open") {
    const n = face - rt;
    thumb = [base, [s(0.047), n, s(0.058)], [s(0.072), n, s(0.074)], [s(0.092), n, s(0.081)]];
  } else if (state.state === "relaxed") {
    thumb = [base, [s(0.045), face - s(0.002), s(0.052)], [s(0.073), face + s(0.009), s(0.053)], [s(0.094), face + s(0.017), s(0.045)]];
  } else if (how === "thumbless") {
    const from: P2 = [knuckles - s(0.012), face - s(0.004)];
    thumb = [base, ...wrap(from, centre(s(0.05)), r + rt, [s(0.036), s(0.03)]).map(([u, n]): Unt => [u, n, s(0.0495)])];
  } else if (how === "hook") {
    thumb = [base, round(0.052, r + rt, 178), round(0.041, r + rt, HOOK_AT + 12), round(0.001, r + rt, HOOK_AT)];
  } else {
    const over = r + 2 * s(FINGERS[0].r) + rt;
    thumb = [base, round(0.051, r + rt + s(0.002), 184), round(0.035, over, 128), round(0.012, over, 84)];
  }
  chain("thumb", "thumb", rt, thumb);

  if (how === "straps") {
    const [a, b] = [STRAP.from, STRAP.to].map((t): Unt => [...centre(s(t)), s(t)] as Unt);
    parts.push({ kind: "ring", tone: "strap", name: "strap.cuff", a: [s(STRAP.cuffAt - STRAP.cuffHalf), 0, 0], b: [s(STRAP.cuffAt + STRAP.cuffHalf), 0, 0], r: s(STRAP.cuff) });
    parts.push({ kind: "ring", tone: "strap", name: "strap.wrap", a, b, r: r + s(STRAP.over) });
    const mid = 0.5 * (STRAP.from + STRAP.to);
    const c = centre(s(mid));
    parts.push({
      kind: "band", tone: "strap", name: "strap.tail",
      a: [s(STRAP.cuffAt), s(0.012), s(-0.031)], b: [c[0] - r - s(0.002), c[1], s(mid)], width: s(STRAP.width), thick: s(STRAP.thick),
    });
  }
  return parts;
}

/** Where round the bar a hooked thumb lies, degrees from the knuckles' side toward the front of the palm. */
const HOOK_AT = 52;

/** A point of the hand in the hand's body frame, in three's axes. */
export function toBody(shape: HandShape, p: readonly number[]): Vec3 {
  const v = [0, 1, 2].map((i) => p[0] * shape.fingers[i] + p[1] * shape.palm[i] + p[2] * shape.thumb[i]);
  return toThreeAxes(v);
}

/** The state of a hand on a frame. */
export function handAt(states: HandState[], frame: number): HandState | null {
  return states.find((s) => frame >= s.frames[0] && frame <= s.frames[1]) ?? null;
}

export class SceneError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SceneError";
  }
}

export type Geom = {
  id: number;
  kind: "plane" | "capsule" | "sphere" | string;
  role: string;
  segment: string;
  size: number[];
  /** Which part of its prop it is, on a motion with a machine (roller, beam.a, platform, seat...). */
  part?: string;
};
export type Keypose = {
  name: string;
  frames: [number, number];
  kind: "hold" | "end_of_to";
  origin: "spec" | "added";
  removable: "free" | "confirm" | "never";
};
export type Phase = { name: string; keypose: string; frames: [number, number] };
export type Contact = { site: string; on: string; lock: string; frames: number[][] };
export type Series = { unit: string; values: (number | null)[] };
export type Issue = {
  family: string;
  check: string;
  status: string;
  frames: number[][];
  segments?: string[];
  [key: string]: unknown;
};
/**
 * A flexible line of a held prop (a cable, a band, a rope's strand) or the rail of a guided bar: a
 * straight segment between two world points per frame. The second point of a line with an ``anchor``
 * is what it is anchored to.
 */
export type Line = {
  prop: string;
  name: string;
  kind: "cable" | "band" | "rope" | "rail";
  radius: number;
  points: [number[], number[]][];
  anchor?: "pulley" | "point" | "feet";
  tension_N?: (number | null)[];
};
/** How a hand closes on a bar. It is only drawn: the motion is the same with any of them. */
export type GripStyle = "full" | "hook" | "thumbless" | "straps";
export const GRIP_STYLES: readonly GripStyle[] = ["full", "hook", "thumbless", "straps"];
/** Where a hand is and which way it faces, in the frame of its body (the wrist is the origin). */
export type HandShape = {
  body: string;
  /** The geom the drawn hand stands for. */
  geom: number;
  palm: number[];
  thumb: number[];
  fingers: number[];
  /** Wrist to knuckles, and how far in front of the bones the palm's surface is (m). */
  length: number;
  surface: number;
};
/** What a hand does on a range of frames; a fist round something says what, where and how. */
export type HandState = {
  frames: [number, number];
  state: "fist" | "open" | "relaxed";
  on?: string;
  radius?: number;
  point?: number[];
  axis?: number[];
  style?: GripStyle;
  /** The styles that suit what it holds. */
  styles?: GripStyle[];
};
export type Side = "L" | "R";
export type Hands = { shape: Record<Side, HandShape> } & Record<Side, HandState[]>;
/** A body and the geom of it that a drawn part stands for or continues. */
export type DrawnPart = { body: string; geom: number };
/** Where a foot is and its size, in the frame of the hindfoot's body (the ankle is the origin). */
export type FootShape = DrawnPart & {
  toes: DrawnPart;
  shank: DrawnPart;
  forward: number[];
  medial: number[];
  up: number[];
  /** The model's plantar points with the toes straight: the plane of the sole. */
  points: Record<"heel_med" | "heel_lat" | "mt1_head" | "mt5_head" | "toe_tip", number[]>;
  /** Heel to toe tip (m). */
  length: number;
};
export type Feet = Record<Side, FootShape>;
export type MuscleRole = "main" | "assist";
export type MuscleGroup = {
  group: string;
  direction: string;
  segments: string[];
  /** Whether the position favours the group for this torque; absent where no rule says. */
  role?: MuscleRole;
  /** What the role follows from, e.g. "forearm_pro:neutral". */
  position?: string;
};
export type PhaseMuscles = { phase: number; groups: MuscleGroup[] };

export type Body = { name: string; parent: string | null; pos: number[]; quat: number[] };
export type SkeletonGeom = { id: number; body: string; pos: number[]; quat: number[] };
export type Joint = {
  dof: string;
  body: string;
  pos: number[];
  axis: number[];
  /** End stops in hinge degrees. */
  range: [number, number] | null;
  measure: string | null;
  /** measure = sign * hinge angle. */
  sign: number;
  plane: "sagittal" | "frontal" | "transverse" | null;
  virtual?: boolean;
  frame?: string;
  /** The joint at whose pivot the control is drawn, when that is not its own. */
  at?: string;
};
export type Skeleton = {
  bodies: Body[];
  geoms: SkeletonGeom[];
  joints: Joint[];
  editable: Record<string, string[]>;
  windows: Record<string, Record<string, [number, number]>>;
  patches: Record<string, { body: string; points: number[][] }>;
};

export type SceneBundle = {
  format: "titere.scene/1";
  slug: string;
  profile: string;
  motion_key: string;
  fps: number;
  n_frames: number;
  stature_m: number;
  geoms: Geom[];
  /** Cables, bands, ropes and rails (absent when the motion has none). */
  lines?: Line[];
  /** What each hand does (absent in older bundles: the hands are then drawn as the model has them). */
  hands?: Hands;
  /** Where the feet are (absent in older bundles: they are then drawn as the model has them). */
  feet?: Feet;
  frames: {
    pos: number[][][];
    quat: number[][][];
    /** Hinge degrees per frame, in the order of the skeleton's non-virtual joints. */
    joints: number[][];
    root: { pos: number[][]; quat: number[][] };
  };
  skeleton: Skeleton;
  phases: Phase[];
  /** Edit points of one rep (absent in older bundles). */
  keyposes?: Keypose[];
  contacts: Contact[];
  series: Record<string, Series>;
  corridors: Record<string, number[][]>;
  issues: Issue[];
  muscles: PhaseMuscles[];
  /** Only on a motion moved by forces: the frames in the air, and how far forward and to the left a rep carries the body (m). */
  dynamics?: { flights: [number, number][]; advance_m?: [number, number]; jump_height_m?: number };
  /** Set on a motion that advances once its frames are on the spot (onTheSpot). */
  onTheSpot?: boolean;
};

/**
 * A motion that ends ahead of where it began (a walk), on a treadmill: every frame is moved back by its share of the
 * advance, so that the last one is the first again and the loop has no jump. The floor slides instead (the player's
 * grid). The plane of the floor stays; the bundle given is left as it is.
 */
export function onTheSpot(b: SceneBundle): SceneBundle {
  const [forward, left] = b.dynamics?.advance_m ?? [0, 0];
  if (b.onTheSpot || (!forward && !left) || b.n_frames < 2) return b;
  const back = (p: readonly number[], i: number): number[] => {      // the subject faces -y, its left is +x
    const part = i / (b.n_frames - 1);
    return [p[0] - left * part, p[1] + forward * part, p[2]];
  };
  return {
    ...b,
    onTheSpot: true,
    ...(b.lines ? { lines: b.lines.map((l) => ({ ...l, points: l.points.map(([p, q], i) => [back(p, i), back(q, i)] as [number[], number[]]) })) } : {}),
    frames: {
      ...b.frames,
      pos: b.frames.pos.map((row, i) => row.map((p, k) => (b.geoms[k].kind === "plane" ? p : back(p, i)))),
      root: { ...b.frames.root, pos: b.frames.root.pos.map(back) },
    },
  };
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const fail = (path: string, what: string): never => {
  throw new SceneError(`${path}: ${what}`);
};
const num = (v: unknown, path: string): number => {
  if (typeof v !== "number" || !Number.isFinite(v)) fail(path, `expected a finite number, got ${String(v)}`);
  return v as number;
};
const str = (v: unknown, path: string): string => {
  if (typeof v !== "string" || v === "") fail(path, "expected a non-empty string");
  return v as string;
};
const arr = (v: unknown, path: string): unknown[] => {
  if (!Array.isArray(v)) fail(path, "expected an array");
  return v as unknown[];
};
const obj = (v: unknown, path: string): Record<string, unknown> => {
  if (!isObj(v)) fail(path, "expected an object");
  return v as Record<string, unknown>;
};

const vec3 = (v: unknown, path: string): void => {
  if (arr(v, path).length !== 3) fail(path, "expected 3 numbers");
  (v as unknown[]).forEach((e, i) => num(e, `${path}[${i}]`));
};

function checkTable(table: unknown, path: string, nFrames: number, nGeoms: number, width: number, what = "geom"): void {
  const rows = arr(table, path);
  if (rows.length !== nFrames) fail("n_frames", `is ${nFrames} but ${path} has ${rows.length} frames`);
  for (let i = 0; i < rows.length; i++) {
    const row = arr(rows[i], `${path}[${i}]`);
    if (row.length !== nGeoms) fail(`${path}[${i}]`, `expected ${nGeoms} entries (one per ${what}), got ${row.length}`);
    for (let g = 0; g < row.length; g++) {
      const e = arr(row[g], `${path}[${i}][${g}]`);
      if (e.length !== width) fail(`${path}[${i}][${g}]`, `expected ${width} numbers, got ${e.length}`);
      for (let k = 0; k < width; k++) num(e[k], `${path}[${i}][${g}][${k}]`);
    }
  }
}

function checkHands(v: unknown, geoms: unknown[], nFrames: number): void {
  const hands = obj(v, "hands");
  const shape = obj(hands.shape, "hands.shape");
  for (const side of ["L", "R"]) {
    const sh = obj(shape[side], `hands.shape.${side}`);
    if (!geoms.some((g) => (g as Geom).id === sh.geom)) fail(`hands.shape.${side}.geom`, "names no geom");
    for (const k of ["palm", "thumb", "fingers"]) vec3(sh[k], `hands.shape.${side}.${k}`);
    if (num(sh.length, `hands.shape.${side}.length`) <= 0) fail(`hands.shape.${side}.length`, "must be positive");
    num(sh.surface, `hands.shape.${side}.surface`);
    let next = 0;
    arr(hands[side], `hands.${side}`).forEach((h, i) => {
      const path = `hands.${side}[${i}]`;
      const o = obj(h, path);
      const [a, b] = arr(o.frames, `${path}.frames`) as number[];
      if (a !== next || !Number.isInteger(b) || b < a) fail(`${path}.frames`, `expected a range from frame ${next}`);
      next = b + 1;
      if (!["fist", "open", "relaxed"].includes(o.state as string)) fail(`${path}.state`, `unknown state ${String(o.state)}`);
      if (o.on !== undefined) {
        if (num(o.radius, `${path}.radius`) <= 0) fail(`${path}.radius`, "must be positive");
        vec3(o.point, `${path}.point`);
        vec3(o.axis, `${path}.axis`);
      }
      for (const st of [...(o.style === undefined ? [] : [o.style]), ...(o.styles === undefined ? [] : arr(o.styles, `${path}.styles`))]) {
        if (!GRIP_STYLES.includes(st as GripStyle)) fail(`${path}.style`, `unknown grip style ${String(st)}`);
      }
    });
    if (next !== nFrames) fail(`hands.${side}`, `covers ${next} of ${nFrames} frames`);
  }
}

function checkFeet(v: unknown, geoms: unknown[]): void {
  const feet = obj(v, "feet");
  for (const side of ["L", "R"]) {
    const path = `feet.${side}`;
    const f = obj(feet[side], path);
    for (const [part, at] of [[f, path], [f.toes, `${path}.toes`], [f.shank, `${path}.shank`]] as const) {
      const o = obj(part, at);
      str(o.body, `${at}.body`);
      if (!geoms.some((g) => (g as Geom).id === o.geom && (g as Geom).segment === o.body)) fail(`${at}.geom`, `names no geom of ${String(o.body)}`);
    }
    for (const k of ["forward", "medial", "up"]) vec3(f[k], `${path}.${k}`);
    const points = obj(f.points, `${path}.points`);
    for (const k of ["heel_med", "heel_lat", "mt1_head", "mt5_head", "toe_tip"]) vec3(points[k], `${path}.points.${k}`);
    if (num(f.length, `${path}.length`) <= 0) fail(`${path}.length`, "must be positive");
  }
}

/** Validates a scene bundle; throws SceneError naming the first bad key. A motion that advances comes back on the spot. */
export function parseScene(json: unknown): SceneBundle {
  const s = obj(json, "scene");
  if (s.format !== "titere.scene/1") fail("format", `expected "titere.scene/1", got ${JSON.stringify(s.format)}`);
  for (const k of ["slug", "profile", "motion_key"]) str(s[k], k);
  const fps = num(s.fps, "fps");
  if (fps <= 0) fail("fps", "must be positive");
  const n = num(s.n_frames, "n_frames");
  if (!Number.isInteger(n) || n < 1) fail("n_frames", "must be a positive integer");
  if (num(s.stature_m, "stature_m") <= 0) fail("stature_m", "must be positive");

  const geoms = arr(s.geoms, "geoms");
  geoms.forEach((g, i) => {
    const o = obj(g, `geoms[${i}]`);
    num(o.id, `geoms[${i}].id`);
    for (const k of ["kind", "role", "segment"]) str(o[k], `geoms[${i}].${k}`);
    if (o.part !== undefined) str(o.part, `geoms[${i}].part`);
    arr(o.size, `geoms[${i}].size`).forEach((v, j) => num(v, `geoms[${i}].size[${j}]`));
  });

  if (s.lines !== undefined) {
    arr(s.lines, "lines").forEach((l, i) => {
      const o = obj(l, `lines[${i}]`);
      for (const k of ["prop", "name", "kind"]) str(o[k], `lines[${i}].${k}`);
      if (num(o.radius, `lines[${i}].radius`) <= 0) fail(`lines[${i}].radius`, "must be positive");
      if (o.anchor !== undefined) str(o.anchor, `lines[${i}].anchor`);
      checkTable(o.points, `lines[${i}].points`, n, 2, 3, "end");
    });
  }

  if (s.hands !== undefined) checkHands(s.hands, geoms, n);
  if (s.feet !== undefined) checkFeet(s.feet, geoms);

  const frames = obj(s.frames, "frames");
  checkTable(frames.pos, "frames.pos", n, geoms.length, 3);
  checkTable(frames.quat, "frames.quat", n, geoms.length, 4);

  const rows = (v: unknown, path: string, width: number): void => {
    const a = arr(v, path);
    if (a.length !== n) fail("n_frames", `is ${n} but ${path} has ${a.length} frames`);
    a.forEach((r, i) => {
      const row = arr(r, `${path}[${i}]`);
      if (row.length !== width) fail(`${path}[${i}]`, `expected ${width} numbers, got ${row.length}`);
      row.forEach((x, j) => num(x, `${path}[${i}][${j}]`));
    });
  };
  const skel = obj(s.skeleton, "skeleton");
  const bodyNames = new Set<string>();
  arr(skel.bodies, "skeleton.bodies").forEach((b, i) => {
    const o = obj(b, `skeleton.bodies[${i}]`);
    const name = str(o.name, `skeleton.bodies[${i}].name`);
    if (o.parent !== null) {
      const parent = str(o.parent, `skeleton.bodies[${i}].parent`);
      if (!bodyNames.has(parent)) fail(`skeleton.bodies[${i}].parent`, `${parent} must come before ${name}`);
    }
    bodyNames.add(name);
    if (arr(o.pos, `skeleton.bodies[${i}].pos`).length !== 3) fail(`skeleton.bodies[${i}].pos`, "expected 3 numbers");
    if (arr(o.quat, `skeleton.bodies[${i}].quat`).length !== 4) fail(`skeleton.bodies[${i}].quat`, "expected 4 numbers");
  });
  arr(skel.geoms, "skeleton.geoms").forEach((g, i) => {
    const o = obj(g, `skeleton.geoms[${i}]`);
    num(o.id, `skeleton.geoms[${i}].id`);
    if (!bodyNames.has(str(o.body, `skeleton.geoms[${i}].body`))) fail(`skeleton.geoms[${i}].body`, "names no body");
  });
  let hinges = 0;
  arr(skel.joints, "skeleton.joints").forEach((j, i) => {
    const o = obj(j, `skeleton.joints[${i}]`);
    str(o.dof, `skeleton.joints[${i}].dof`);
    if (!bodyNames.has(str(o.body, `skeleton.joints[${i}].body`))) fail(`skeleton.joints[${i}].body`, "names no body");
    if (arr(o.axis, `skeleton.joints[${i}].axis`).length !== 3) fail(`skeleton.joints[${i}].axis`, "expected 3 numbers");
    if (arr(o.pos, `skeleton.joints[${i}].pos`).length !== 3) fail(`skeleton.joints[${i}].pos`, "expected 3 numbers");
    if (o.sign !== 1 && o.sign !== -1) fail(`skeleton.joints[${i}].sign`, "must be 1 or -1");
    if (o.range !== null && arr(o.range, `skeleton.joints[${i}].range`).length !== 2) fail(`skeleton.joints[${i}].range`, "expected [lo, hi] or null");
    if (o.virtual) {
      if (!bodyNames.has(str(o.frame, `skeleton.joints[${i}].frame`))) fail(`skeleton.joints[${i}].frame`, "names no body");
    } else hinges++;
  });
  obj(skel.editable, "skeleton.editable");
  obj(skel.windows, "skeleton.windows");
  for (const [site, p] of Object.entries(obj(skel.patches, "skeleton.patches"))) {
    const o = obj(p, `skeleton.patches.${site}`);
    if (!bodyNames.has(str(o.body, `skeleton.patches.${site}.body`))) fail(`skeleton.patches.${site}.body`, "names no body");
    arr(o.points, `skeleton.patches.${site}.points`).forEach((pt, k) => {
      if (arr(pt, `skeleton.patches.${site}.points[${k}]`).length !== 3) fail(`skeleton.patches.${site}.points[${k}]`, "expected 3 numbers");
    });
  }
  rows(frames.joints, "frames.joints", hinges);
  const root = obj(frames.root, "frames.root");
  rows(root.pos, "frames.root.pos", 3);
  rows(root.quat, "frames.root.quat", 4);

  arr(s.phases, "phases");
  arr(s.contacts, "contacts");
  arr(s.issues, "issues");
  arr(s.muscles, "muscles");
  const series = obj(s.series, "series");
  for (const [name, v] of Object.entries(series)) {
    const o = obj(v, `series.${name}`);
    const values = arr(o.values, `series.${name}.values`);
    if (values.length !== n) fail(`series.${name}.values`, `expected ${n} values, got ${values.length}`);
    values.forEach((x, i) => {
      if (x !== null) num(x, `series.${name}.values[${i}]`);
    });
  }
  const corridors = obj(s.corridors, "corridors");
  for (const [name, v] of Object.entries(corridors)) {
    arr(v, `corridors.${name}`).forEach((r, i) => {
      const row = arr(r, `corridors.${name}[${i}]`);
      if (row.length !== 4) fail(`corridors.${name}[${i}]`, "expected [from, to, lo, hi]");
      row.forEach((x, j) => num(x, `corridors.${name}[${i}][${j}]`));
    });
  }
  if (s.dynamics !== undefined) {
    const d = obj(s.dynamics, "dynamics");
    arr(d.flights, "dynamics.flights");
    if (d.advance_m !== undefined) {
      const ahead = arr(d.advance_m, "dynamics.advance_m");
      if (ahead.length !== 2) fail("dynamics.advance_m", "expected [forward, left]");
      ahead.forEach((v, i) => num(v, `dynamics.advance_m[${i}]`));
    }
  }
  return onTheSpot(s as unknown as SceneBundle);
}

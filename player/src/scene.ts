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
export type MuscleGroup = { group: string; direction: string; segments: string[] };
export type PhaseMuscles = { phase: number; groups: MuscleGroup[] };

export type SceneBundle = {
  format: "titere.scene/1";
  slug: string;
  profile: string;
  motion_key: string;
  fps: number;
  n_frames: number;
  stature_m: number;
  geoms: Geom[];
  frames: { pos: number[][][]; quat: number[][][] };
  phases: Phase[];
  contacts: Contact[];
  series: Record<string, Series>;
  corridors: Record<string, number[][]>;
  issues: Issue[];
  muscles: PhaseMuscles[];
};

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

function checkTable(table: unknown, path: string, nFrames: number, nGeoms: number, width: number): void {
  const rows = arr(table, path);
  if (rows.length !== nFrames) fail("n_frames", `is ${nFrames} but ${path} has ${rows.length} frames`);
  for (let i = 0; i < rows.length; i++) {
    const row = arr(rows[i], `${path}[${i}]`);
    if (row.length !== nGeoms) fail(`${path}[${i}]`, `expected ${nGeoms} entries (one per geom), got ${row.length}`);
    for (let g = 0; g < row.length; g++) {
      const e = arr(row[g], `${path}[${i}][${g}]`);
      if (e.length !== width) fail(`${path}[${i}][${g}]`, `expected ${width} numbers, got ${e.length}`);
      for (let k = 0; k < width; k++) num(e[k], `${path}[${i}][${g}][${k}]`);
    }
  }
}

/** Validates a scene bundle; throws SceneError naming the first bad key. */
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
    arr(o.size, `geoms[${i}].size`).forEach((v, j) => num(v, `geoms[${i}].size[${j}]`));
  });

  const frames = obj(s.frames, "frames");
  checkTable(frames.pos, "frames.pos", n, geoms.length, 3);
  checkTable(frames.quat, "frames.quat", n, geoms.length, 4);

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
  return s as unknown as SceneBundle;
}

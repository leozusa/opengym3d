import * as THREE from "three";

export type Tokens = {
  stage: string;
  clay: string;
  clayDark: string;
  muscle: string;
  fail: string;
  warn: string;
  line: string;
  bandEdge: string;
  approx: string;
};

/** Values of the maqueta :root blocks, used only when a token is not defined on the page. */
const FALLBACK: Record<"light" | "dark", Tokens> = {
  light: {
    stage: "#f4f4f2",
    clay: "#a2a6a8",
    clayDark: "#7d8386",
    muscle: "#c4291d",
    fail: "#9a3d1c",
    warn: "#a87d00",
    line: "#d8dad6",
    bandEdge: "#c9cec9",
    approx: "#6a4fa0",
  },
  dark: {
    stage: "#14171a",
    clay: "#7d8386",
    clayDark: "#9aa0a3",
    muscle: "#ff7a6b",
    fail: "#e0566e",
    warn: "#b88a1c",
    line: "#343a40",
    bandEdge: "#3d454c",
    approx: "#c3aaf2",
  },
};

const VARS: Record<keyof Tokens, string> = {
  stage: "--stage",
  clay: "--clay",
  clayDark: "--clay-dark",
  muscle: "--muscle",
  fail: "--fail",
  warn: "--warn",
  line: "--line",
  bandEdge: "--band-edge",
  approx: "--approx",
};

/** Reads the colour tokens from the CSS of the canvas' document, falling back to the maqueta values. */
export function readTokens(canvas: HTMLCanvasElement, theme: "light" | "dark" = "light"): Tokens {
  const out = { ...FALLBACK[theme] };
  const doc = canvas.ownerDocument;
  const view = doc?.defaultView;
  if (!doc || !view) return out;
  const cs = view.getComputedStyle(doc.documentElement);
  for (const key of Object.keys(VARS) as (keyof Tokens)[]) {
    const v = cs.getPropertyValue(VARS[key]).trim();
    if (v) out[key] = v;
  }
  return out;
}

export type Materials = {
  clay: THREE.MeshStandardMaterial;
  prop: THREE.MeshStandardMaterial;
  /** The padding of a machine: its rollers, seats, backrests and plates, apart from its frame. */
  pad: THREE.MeshStandardMaterial;
  /** Fingers a little lighter than the palm and the thumb lighter still, so that the way it faces reads at a glance. */
  finger: THREE.MeshStandardMaterial;
  thumb: THREE.MeshStandardMaterial;
  /** Lifting straps. */
  strap: THREE.MeshStandardMaterial;
  /** Cables, bands, ropes, rails and what they are anchored to. */
  line: THREE.MeshStandardMaterial;
  muscle: THREE.MeshStandardMaterial;
  /** Segments of groups that only assist. */
  muscleAssist: THREE.MeshStandardMaterial;
  /** Segments of groups the engine gives no role: they work, and nothing says how much they matter. */
  muscleOther: THREE.MeshStandardMaterial;
  fail: THREE.MeshStandardMaterial;
  warn: THREE.MeshStandardMaterial;
  /** Approximate preview: translucent violet body. */
  preview: THREE.MeshStandardMaterial;
  /** Approximate preview: violet dashed outline. */
  previewLine: THREE.LineDashedMaterial;
  floor: THREE.ShadowMaterial;
};

const std = (color: string, roughness = 0.85): THREE.MeshStandardMaterial =>
  new THREE.MeshStandardMaterial({ color: new THREE.Color(color), roughness, metalness: 0 });

const mix = (a: string, b: string, t: number): THREE.Color => new THREE.Color(a).lerp(new THREE.Color(b), t);
/** Colours made from the tokens: [material, colour]. */
const derived = (t: Tokens): [keyof Materials, THREE.Color][] => [
  ["finger", mix(t.clay, "#ffffff", 0.14)],
  ["thumb", mix(t.clay, "#ffffff", 0.42)],
  ["pad", mix(t.clayDark, "#2f4a48", 0.6)],
  ["strap", new THREE.Color("#456585")], // no hue of the body, a finding or a muscle, on either stage
  ["muscleAssist", mix(t.muscle, t.clay, 0.45)],
  ["muscleOther", mix(t.muscle, t.clay, 0.78)],
];

export function makeMaterials(t: Tokens): Materials {
  const own = Object.fromEntries(derived(t).map(([k, c]) => [k, std(`#${c.getHexString()}`, k === "strap" ? 0.95 : 0.8)]));
  return {
    clay: std(t.clay),
    finger: own.finger,
    thumb: own.thumb,
    strap: own.strap,
    pad: own.pad,
    muscleAssist: own.muscleAssist,
    muscleOther: own.muscleOther,
    prop: std(t.clayDark, 0.7),
    line: std(t.clayDark, 0.5),
    muscle: std(t.muscle, 0.6),
    fail: std(t.fail, 0.6),
    warn: std(t.warn, 0.6),
    preview: new THREE.MeshStandardMaterial({ color: new THREE.Color(t.approx), roughness: 0.8, metalness: 0, transparent: true, opacity: 0.55, depthWrite: false }),
    previewLine: new THREE.LineDashedMaterial({ color: new THREE.Color(t.approx), dashSize: 0.03, gapSize: 0.02 }),
    floor: new THREE.ShadowMaterial({ opacity: 0.22 }),
  };
}

export function updateMaterials(m: Materials, t: Tokens): void {
  m.clay.color.set(t.clay);
  for (const [k, c] of derived(t)) (m[k] as THREE.MeshStandardMaterial).color.copy(c);
  m.prop.color.set(t.clayDark);
  m.line.color.set(t.clayDark);
  m.muscle.color.set(t.muscle);
  m.fail.color.set(t.fail);
  m.warn.color.set(t.warn);
  m.preview.color.set(t.approx);
  m.previewLine.color.set(t.approx);
}

export function disposeMaterials(m: Materials): void {
  for (const mat of Object.values(m)) mat.dispose();
}

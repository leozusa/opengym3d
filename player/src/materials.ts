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
  /** Cables, bands, ropes, rails and what they are anchored to. */
  line: THREE.MeshStandardMaterial;
  muscle: THREE.MeshStandardMaterial;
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

export function makeMaterials(t: Tokens): Materials {
  return {
    clay: std(t.clay),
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

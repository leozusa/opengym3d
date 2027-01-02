import * as THREE from "three";
import { floorSlide, frameAtTime, quatToThree, toThreeAxes } from "./frames.ts";
import { anchorPoint, MIN_LINE_RADIUS, segmentPose } from "./lines.ts";
import { disposeMaterials, makeMaterials, readTokens, updateMaterials, type Materials } from "./materials.ts";
import { poseFrame } from "./kinematics.ts";
import { partTone, reach } from "./machine.ts";
import { footModel, footParts, type FootBody, type FootPart, type FootTone } from "./feet.ts";
import { handAt, handParts, toBody, type Part, type Tone } from "./hands.ts";
import { GRIP_STYLES, onTheSpot, type Geom, type GripStyle, type HandShape, type HandState, type Line, type MuscleRole, type SceneBundle, type Side } from "./scene.ts";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

export class PlayerUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PlayerUnavailableError";
  }
}

export class NotAvailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NotAvailableError";
  }
}

export type Quality = "preview" | "gold";
export type Highlight = { segments: string[]; status: "FAIL" | "WARN" } | null;
export type PlayerOptions = { theme?: "light" | "dark"; quality?: Quality };

export type Player = {
  load(s: SceneBundle): void;
  /** Remove the loaded bundle's meshes and draw an empty stage. */
  clear(): void;
  setFrame(i: number): void;
  readonly frame: number;
  play(): void;
  pause(): void;
  readonly playing: boolean;
  onFrame(cb: (i: number) => void): () => void;
  setBody(b: "mannequin" | "skin" | "both"): void;
  setQuality(q: Quality): void;
  highlight(h: Highlight): void;
  /** Tint the segments of the muscle groups of the current phase: the ones that lead, lighter the ones that assist, and lightest those without a role. */
  setMuscles(on: boolean): void;
  /**
   * Draw the hands that hold something with another grip style, both or one side; null goes back to the bundle's.
   * Only the drawing changes. A hand whose hold the style does not suit keeps its own (see `gripStyles`). Throws
   * on an unknown style.
   */
  setGripStyle(style: GripStyle | Partial<Record<Side, GripStyle>> | null): void;
  /** How each hand is drawn on the current frame: a grip style while it holds something, else null. */
  readonly gripStyle: Record<Side, GripStyle | null>;
  /** The styles that suit what the hands hold anywhere in the motion (empty without hands that hold a thing). */
  gripStyles(side?: Side): GripStyle[];
  refreshTokens(): void;
  resize(): void;
  /**
   * Draw the current frame with some degrees of freedom replaced (degrees of the measure per DOF
   * name, clamped to the range; the support contact keeps its place): an approximate pose in
   * violet dashed outline. null returns to the exact frame. Throws on an unknown DOF and then
   * leaves the previous state.
   */
  setPreview(overrides: Record<string, number> | null): void;
  /** True while an approximate pose is drawn. */
  readonly preview: boolean;
  /** Redraw the current frame (camera moved). */
  render(): void;
  /** Called after every draw, e.g. to sync overlays with the camera. */
  onDraw(cb: () => void): () => void;
  /** Called just before every draw (move overlays that must be in the frame being drawn). */
  onBeforeDraw(cb: () => void): () => void;
  /** The loaded bundle, or null. */
  readonly bundle: SceneBundle | null;
  /** Called after a bundle was loaded and the default camera was set. */
  onLoad(cb: () => void): () => void;
  /** Replace the active camera (projection switch); its aspect/frustum are fitted to the canvas. */
  setCamera(c: THREE.PerspectiveCamera | THREE.OrthographicCamera): void;
  /** Bounding box of the bundle's bodies and lines over the whole motion, or null before load. */
  bounds(): THREE.Box3 | null;
  readonly canvas: HTMLCanvasElement;
  dispose(): void;
  three: { scene: THREE.Scene; renderer: THREE.WebGLRenderer; camera: THREE.PerspectiveCamera | THREE.OrthographicCamera };
};

const QUALITY = {
  preview: { shadow: 1024, pixelRatio: 1 },
  gold: { shadow: 2048, pixelRatio: 2 },
};

function geometryFor(g: Geom): THREE.BufferGeometry {
  const s = g.size;
  switch (g.kind) {
    case "plane": {
      // Engine plane normal is +Z, which is three +Y.
      const p = new THREE.PlaneGeometry(10, 10);
      p.rotateX(-Math.PI / 2);
      return p;
    }
    case "capsule":
      // Engine capsule axis is local Z, which is three local Y; size = [radius, half length].
      return new THREE.CapsuleGeometry(s[0], 2 * (s[1] ?? 0), 8, 20);
    case "sphere":
      return new THREE.SphereGeometry(s[0], 28, 18);
    case "cylinder":
      return new THREE.CylinderGeometry(s[0], s[0], 2 * (s[1] ?? s[0]), 32);
    case "box":
      return new THREE.BoxGeometry(2 * s[0], 2 * (s[2] ?? s[0]), 2 * (s[1] ?? s[0]));
    default:
      return new THREE.BoxGeometry(0.05, 0.05, 0.05);
  }
}

const SIDES: readonly Side[] = ["L", "R"];
const v3 = (p: readonly number[]): THREE.Vector3 => new THREE.Vector3(p[0], p[1], p[2]);

/** One solid of a hand as a geometry in the hand's body frame (three's axes). */
function partGeometry(shape: HandShape, p: Part): THREE.BufferGeometry {
  const at = (q: readonly number[]): THREE.Vector3 => v3(toBody(shape, q));
  if (p.kind === "block") {
    const size = [p.t[1] - p.t[0], p.u[1] - p.u[0], p.n[1] - p.n[0]]; // across, along, thick
    const g = new RoundedBoxGeometry(size[0], size[1], size[2], 3, 0.42 * size[2]);
    const pos = g.getAttribute("position");
    const mid = [(p.t[0] + p.t[1]) / 2, (p.u[0] + p.u[1]) / 2, (p.n[0] + p.n[1]) / 2];
    for (let i = 0; i < pos.count; i++) {
      const along = pos.getY(i) / size[1] + 0.5; // 0 at the wrist, 1 at the knuckles
      const across = pos.getX(i) * (p.taper + (1 - p.taper) * Math.min(1, along * 1.5));
      const q = at([mid[1] + pos.getY(i), mid[2] + pos.getZ(i), mid[0] + across]);
      pos.setXYZ(i, q.x, q.y, q.z);
    }
    return outward(g);
  }
  const a = at(p.a), b = at(p.b);
  const d = b.clone().sub(a);
  const len = Math.max(d.length(), 1e-6);
  const turn = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().divideScalar(len));
  let g: THREE.BufferGeometry;
  if (p.kind === "limb") g = new THREE.CapsuleGeometry(p.r, len, 5, 14);
  else if (p.kind === "ring") g = new THREE.CylinderGeometry(p.r, p.r, len, 28);
  else {
    // a flat band: its width lies along the thumb's direction
    g = new RoundedBoxGeometry(p.width, len, p.thick, 2, 0.45 * p.thick);
    const y = d.clone().divideScalar(len);
    const x = v3(toBody(shape, [0, 0, 1]));
    x.addScaledVector(y, -x.dot(y)).normalize();
    turn.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, new THREE.Vector3().crossVectors(x, y)));
  }
  g.applyQuaternion(turn);
  g.translate((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
  return g;
}

/** The surfaces of a foot that move with one body as one geometry in that body's frame (three's axes). */
function footGeometry(parts: FootPart[]): THREE.BufferGeometry {
  const points: number[] = [], faces: number[] = [];
  for (const p of parts) {
    const first = points.length / 3;
    for (const q of p.points) points.push(...toThreeAxes(q));
    for (const f of p.faces) faces.push(...f.map((i) => first + i));
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  g.setIndex(faces);
  g.computeVertexNormals();
  return g;
}

/** Normals and faces of a solid placed point by point, looking out (the right hand is a mirror image). */
function outward(g: THREE.BufferGeometry): THREE.BufferGeometry {
  g.computeVertexNormals();
  g.computeBoundingBox();
  const c = g.boundingBox!.getCenter(new THREE.Vector3());
  const pos = g.getAttribute("position"), nor = g.getAttribute("normal");
  let sum = 0;
  for (let i = 0; i < pos.count; i++) sum += (pos.getX(i) - c.x) * nor.getX(i) + (pos.getY(i) - c.y) * nor.getY(i) + (pos.getZ(i) - c.z) * nor.getZ(i);
  if (sum >= 0) return g;
  const idx = g.getIndex();
  const get = (i: number): number => (idx ? idx.getX(i) : i);
  const n = idx ? idx.count : pos.count;
  const flipped: number[] = [];
  for (let i = 0; i < n; i += 3) flipped.push(get(i), get(i + 2), get(i + 1));
  g.setIndex(flipped);
  g.computeVertexNormals();
  return g;
}

export function createPlayer(canvas: HTMLCanvasElement, opts: PlayerOptions = {}): Player {
  let renderer: THREE.WebGLRenderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  } catch (e) {
    throw new PlayerUnavailableError(`WebGL could not start: ${e instanceof Error ? e.message : String(e)}`);
  }
  if (!renderer.getContext()) throw new PlayerUnavailableError("WebGL could not start: no context");

  const theme = opts.theme ?? "light";
  let quality: Quality = opts.quality ?? "preview";
  let tokens = readTokens(canvas, theme);
  const mats: Materials = makeMaterials(tokens);

  const scene = new THREE.Scene();
  let camera: THREE.PerspectiveCamera | THREE.OrthographicCamera = new THREE.PerspectiveCamera(35, 1, 0.05, 60);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f92, 1.15));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(2.5, 4.5, 3);
  sun.castShadow = true;
  sun.shadow.camera.left = -3;
  sun.shadow.camera.right = 3;
  sun.shadow.camera.top = 3;
  sun.shadow.camera.bottom = -3;
  sun.shadow.camera.near = 0.5;
  sun.shadow.camera.far = 14;
  sun.shadow.bias = -0.0004;
  sun.shadow.radius = 4;
  scene.add(sun);

  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  const GRID = { size: 4, cells: 16 };
  const gridOf = (middle: string): THREE.GridHelper => {
    const g = new THREE.GridHelper(GRID.size, GRID.cells, middle, tokens.line);
    const mat = g.material as THREE.Material;
    mat.transparent = true;
    mat.opacity = 0.45;
    g.position.y = 0.0005;
    scene.add(g);
    return g;
  };
  const grid = gridOf(tokens.bandEdge);
  // the floor of a walk slides under it: every line alike, or the ones in the middle would jump back with each cell
  const belt = gridOf(tokens.line);
  belt.visible = false;

  let bundle: SceneBundle | null = null;
  let meshes: THREE.Mesh[] = [];
  let geometries: THREE.BufferGeometry[] = [];
  let lines: { line: Line; tube: THREE.Mesh; anchor: THREE.Mesh | null }[] = [];
  /** The drawn hands: per side the pose of the geom each stands for in the hand's frame, and a group per state and style. */
  type Hand = { side: Side; shape: HandShape; k: number; local: THREE.Matrix4; made: Map<string, THREE.Group>; shown: THREE.Group | null };
  let drawnHands: Hand[] = [];
  /** The drawn feet: a mesh per body, on the pose of the geom of that body. */
  type OnBody = { k: number; local: THREE.Matrix4 };
  let drawnFeet: { mesh: THREE.Mesh; at: OnBody }[] = [];
  let gripChoice: Partial<Record<Side, GripStyle>> = {};
  let frame = 0;
  let playing = false;
  let raf = 0;
  let startedAt = 0;
  let startFrame = 0;
  let hl: Highlight = null;
  let muscles = false;
  let disposed = false;
  let overrides: Record<string, number> | null = null;
  let outlines: THREE.LineSegments[] = [];
  const listeners = new Set<(i: number) => void>();
  const drawListeners = new Set<() => void>();
  const beforeDrawListeners = new Set<() => void>();
  const loadListeners = new Set<() => void>();

  function applyQuality(): void {
    const q = QUALITY[quality];
    renderer.setPixelRatio(Math.min(q.pixelRatio, window.devicePixelRatio || 1));
    if (sun.shadow.mapSize.x !== q.shadow) {
      sun.shadow.mapSize.set(q.shadow, q.shadow);
      sun.shadow.map?.dispose();
      sun.shadow.map = null;
    }
  }

  function resize(): void {
    const w = canvas.clientWidth || canvas.width || 300;
    const h = canvas.clientHeight || canvas.height || 150;
    renderer.setSize(w, h, false);
    fitCameraToCanvas(w / h);
    draw();
  }

  function fitCameraToCanvas(aspect: number): void {
    if (camera instanceof THREE.OrthographicCamera) {
      camera.left = -camera.top * aspect;
      camera.right = camera.top * aspect;
    } else {
      camera.aspect = aspect;
    }
    camera.updateProjectionMatrix();
  }

  function draw(): void {
    if (disposed) return;
    for (const cb of [...beforeDrawListeners]) cb();
    renderer.setClearColor(new THREE.Color(tokens.stage), 1);
    renderer.render(scene, camera);
    for (const cb of [...drawListeners]) cb();
  }

  /** The segments of the phase's muscle groups; the strongest role on a segment decides for it. */
  function segmentsOfPhase(): Map<string, MuscleRole | "other"> {
    const out = new Map<string, MuscleRole | "other">();
    const rank = { other: 0, assist: 1, main: 2 };
    if (!bundle) return out;
    const phases = bundle.phases;
    let idx = phases.findIndex((p) => frame >= p.frames[0] && frame <= p.frames[1]);
    if (idx < 0) idx = 0;
    const entry = bundle.muscles.find((m) => m.phase === idx) ?? bundle.muscles[0];
    for (const g of entry?.groups ?? []) {
      const role = g.role ?? "other";
      for (const s of g.segments) if (rank[role] >= rank[out.get(s) ?? "other"]) out.set(s, role);
    }
    return out;
  }

  function applyMaterials(): void {
    if (!bundle) return;
    const hlSet = hl ? new Set(hl.segments) : null;
    // an approximate pose keeps its own colour: the muscles are those of the compiled motion
    const muscleSet = muscles && !overrides ? segmentsOfPhase() : null;
    const tint = (segment: string, own: THREE.Material): THREE.Material => {
      if (hlSet?.has(segment)) return hl!.status === "FAIL" ? mats.fail : mats.warn;
      const role = muscleSet?.get(segment);
      return role ? { main: mats.muscle, assist: mats.muscleAssist, other: mats.muscleOther }[role] : own;
    };
    for (const mesh of meshes) {
      const g = mesh.userData.geom as Geom;
      if (g.kind === "plane") continue;
      mesh.material = tint(g.segment, g.role === "body" ? (overrides ? mats.preview : mats.clay) : partTone(g) === "pad" ? mats.pad : mats.prop);
    }
    const tones: Record<Tone, THREE.Material> = { palm: mats.clay, finger: mats.finger, thumb: mats.thumb, strap: mats.strap };
    for (const h of drawnHands) {
      for (const mesh of (h.shown?.children ?? []) as THREE.Mesh[]) {
        const tone = mesh.userData.tone as Tone;
        mesh.material = tone === "strap" ? mats.strap : tint(h.shape.body, overrides ? mats.preview : tones[tone]);
      }
    }
    const footTones: Record<FootTone, THREE.Material> = { foot: mats.clay, toe: mats.finger };
    for (const { mesh } of drawnFeet) {
      mesh.material = tint(mesh.userData.segment as string, overrides ? mats.preview : footTones[mesh.userData.tone as FootTone]);
    }
  }

  function computeBounds(b: SceneBundle): THREE.Box3 {
    const box = new THREE.Box3();
    const v = new THREE.Vector3();
    for (let i = 0; i < b.n_frames; i += Math.max(1, Math.floor(b.n_frames / 24))) {
      b.geoms.forEach((g, k) => {
        if (g.kind === "plane") return;
        const [x, y, z] = toThreeAxes(b.frames.pos[i][k]);
        box.expandByPoint(v.set(x, y, z));
        const far = reach(g);
        if (!far.length) return;
        const q = new THREE.Quaternion(...quatToThree(b.frames.quat[i][k] as [number, number, number, number]));
        for (const p of far) {
          v.set(...toThreeAxes(p)).applyQuaternion(q);
          box.expandByPoint(v.set(v.x + x, v.y + y, v.z + z));
        }
      });
      for (const l of b.lines ?? []) {
        for (const p of l.points[i]) {
          const [x, y, z] = toThreeAxes(p);
          box.expandByPoint(v.set(x, y, z));
        }
      }
    }
    if (box.isEmpty()) box.set(new THREE.Vector3(-0.5, 0, -0.5), new THREE.Vector3(0.5, b.stature_m, 0.5));
    box.min.y = Math.min(box.min.y, 0);
    return box;
  }

  function frameCamera(b: SceneBundle): void {
    if (!(camera instanceof THREE.PerspectiveCamera)) return;
    const box = computeBounds(b);
    const c = box.getCenter(new THREE.Vector3());
    const r = Math.max(box.getSize(new THREE.Vector3()).length() * 0.5, 0.6);
    // a line may end at the very top of the box (a high pulley): leave it room
    const dist = (r / Math.sin((camera.fov * Math.PI) / 360)) * (b.lines ? 1.15 : 0.9);
    camera.position.set(c.x + dist * 0.62, c.y + dist * 0.38, c.z + dist * 0.68);
    camera.lookAt(c);
    camera.far = dist * 6;
    camera.updateProjectionMatrix();
  }

  /** Where a body is, from the pose of one of its geoms: the geom's place in the bundle and the body in its frame. */
  function onGeom(b: SceneBundle, geom: number): OnBody | null {
    const k = b.geoms.findIndex((g) => g.id === geom);
    const own = b.skeleton.geoms.find((g) => g.id === geom);
    if (k < 0 || !own) return null;
    const local = new THREE.Matrix4().compose(v3(toThreeAxes(own.pos)), new THREE.Quaternion(...quatToThree(own.quat)), new THREE.Vector3(1, 1, 1));
    return { k, local: local.invert() };
  }

  function placeOn(o: THREE.Object3D, at: OnBody, pos: number[][], quat: number[][]): void {
    o.matrix.compose(v3(toThreeAxes(pos[at.k])), new THREE.Quaternion(...quatToThree(quat[at.k])), new THREE.Vector3(1, 1, 1)).multiply(at.local);
  }

  function clearHands(): void {
    for (const h of drawnHands) {
      for (const g of h.made.values()) {
        scene.remove(g);
        for (const m of g.children as THREE.Mesh[]) m.geometry.dispose();
      }
    }
    drawnHands = [];
  }

  function addHands(b: SceneBundle): void {
    if (!b.hands) return;
    for (const side of SIDES) {
      const shape = b.hands.shape[side];
      const at = onGeom(b, shape.geom);
      if (!at) continue;
      drawnHands.push({ side, shape, ...at, made: new Map(), shown: null });
      meshes[at.k].visible = false;
    }
  }

  function clearFeet(): void {
    for (const { mesh } of drawnFeet) {
      scene.remove(mesh);
      mesh.geometry.dispose();
    }
    drawnFeet = [];
  }

  function addFeet(b: SceneBundle): void {
    for (const side of SIDES) {
      const model = footModel(b, side);
      if (!model) continue;
      const { shape } = model;
      const on: Record<FootBody, { body: string; at: OnBody | null }> = {
        hindfoot: { body: shape.body, at: onGeom(b, shape.geom) },
        toes: { body: shape.toes.body, at: onGeom(b, shape.toes.geom) },
        shank: { body: shape.shank.body, at: onGeom(b, shape.shank.geom) },
      };
      if (!on.hindfoot.at || !on.toes.at || !on.shank.at) continue;
      const byBody = new Map<FootBody, FootPart[]>();
      for (const p of footParts(model)) byBody.set(p.on, [...(byBody.get(p.on) ?? []), p]);
      for (const [name, parts] of byBody) {
        const { body, at } = on[name];
        const mesh = new THREE.Mesh(footGeometry(parts), mats.clay);
        mesh.name = `foot:${side}:${name}`;
        mesh.userData.tone = parts[0].tone;
        mesh.userData.segment = body;
        mesh.castShadow = true;
        mesh.matrixAutoUpdate = false;
        scene.add(mesh);
        drawnFeet.push({ mesh, at: at! });
      }
      // the leg keeps its capsules: the drawn ankle continues them
      b.geoms.forEach((g, k) => { if (g.segment === shape.body || g.segment === shape.toes.body) meshes[k].visible = false; });
    }
  }

  /** The style a hand is drawn with in a state: the chosen one when it suits what the hand holds. */
  function styleOf(side: Side, st: HandState | null): GripStyle | null {
    if (st?.state !== "fist" || st.on === undefined) return null;
    const want = gripChoice[side];
    return want && (st.styles ?? GRIP_STYLES).includes(want) ? want : (st.style ?? "full");
  }

  /** Put each hand on its body for the poses being drawn, in the state of the frame. True when a hand changed. */
  function poseHands(i: number, pos: number[][], quat: number[][]): boolean {
    let changed = false;
    for (const h of drawnHands) {
      const list = bundle!.hands![h.side];
      const st = handAt(list, i);
      const style = styleOf(h.side, st);
      const key = `${st ? list.indexOf(st) : -1}|${style}`;
      let group = h.made.get(key) ?? null;
      if (!group && st) {
        group = new THREE.Group();
        group.name = `hand:${h.side}`;
        const byTone = new Map<Tone, THREE.BufferGeometry[]>();
        for (const p of handParts(h.shape, st, style ?? undefined)) {
          const g = partGeometry(h.shape, p);
          const flat = g.index ? g.toNonIndexed() : g;
          if (flat !== g) g.dispose();
          byTone.set(p.tone, [...(byTone.get(p.tone) ?? []), flat]);
        }
        for (const [tone, list_] of byTone) {
          const mesh = new THREE.Mesh(mergeGeometries(list_), mats.clay);
          for (const g of list_) g.dispose();
          mesh.name = `hand:${h.side}:${tone}`;
          mesh.userData.tone = tone;
          mesh.userData.segment = h.shape.body;
          mesh.castShadow = true;
          group.add(mesh);
        }
        group.matrixAutoUpdate = false;
        h.made.set(key, group);
        scene.add(group);
      }
      if (group !== h.shown) {
        if (h.shown) h.shown.visible = false;
        if (group) group.visible = true;
        h.shown = group;
        changed = true;
      }
      if (group) placeOn(group, h, pos, quat);
    }
    return changed;
  }

  function clearMeshes(): void {
    clearOutlines();
    clearHands();
    clearFeet();
    for (const m of meshes) scene.remove(m);
    for (const l of lines) {
      scene.remove(l.tube);
      if (l.anchor) scene.remove(l.anchor);
    }
    for (const g of geometries) g.dispose();
    meshes = [];
    geometries = [];
    lines = [];
  }

  function addLines(b: SceneBundle): void {
    const add = (geo: THREE.BufferGeometry, name: string): THREE.Mesh => {
      geometries.push(geo);
      const mesh = new THREE.Mesh(geo, mats.line);
      mesh.name = name;
      mesh.castShadow = true;
      scene.add(mesh);
      return mesh;
    };
    for (const line of b.lines ?? []) {
      const r = Math.max(line.radius, MIN_LINE_RADIUS);
      const id = `line:${line.prop}.${line.name}`;
      const tube = add(new THREE.CylinderGeometry(r, r, 1, 12), id);
      // a pulley is a wheel in the sagittal plane, a fixed point a small ball; feet need no mark
      const anchor = !anchorPoint(line, 0) ? null :
        add(line.anchor === "pulley" ? new THREE.TorusGeometry(0.045, 0.012, 10, 32).rotateY(Math.PI / 2) :
          new THREE.SphereGeometry(0.03, 20, 14), `${id}:anchor`);
      lines.push({ line, tube, anchor });
    }
  }

  function poseLines(i: number, ends: readonly (readonly number[][])[] | null): void {
    for (const [k, { line, tube, anchor }] of lines.entries()) {
      const [from, to] = ends?.[k] ?? line.points[i];
      const s = segmentPose(from, to);
      tube.position.set(...s.pos);
      tube.quaternion.set(...s.quat);
      tube.scale.set(1, Math.max(s.length, 1e-6), 1);
      const at = anchor && anchorPoint(line, i);
      if (anchor && at) anchor.position.set(...at);
    }
  }

  function clearOutlines(): void {
    for (const l of outlines) {
      l.parent?.remove(l);
      l.geometry.dispose();
    }
    outlines = [];
  }

  function addOutlines(): void {
    for (const mesh of meshes) {
      const g = mesh.userData.geom as Geom;
      if (g.kind === "plane" || g.role !== "body" || !mesh.visible) continue;
      const line = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, 50), mats.previewLine);
      line.computeLineDistances();
      line.name = "preview-outline";
      mesh.add(line);
      outlines.push(line);
    }
    const drawn = [...drawnHands.flatMap((h) => [...(h.shown?.children ?? [])] as THREE.Mesh[]), ...drawnFeet.map((f) => f.mesh)];
    for (const mesh of drawn) {
      const line = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, 62), mats.previewLine);
      line.computeLineDistances();
      line.name = "preview-outline";
      mesh.add(line);
      outlines.push(line);
    }
  }

  function pose(i: number): void {
    if (!bundle) return;
    let pos: number[][] = bundle.frames.pos[i];
    let quat: number[][] = bundle.frames.quat[i];
    let ends: number[][][] | null = null;
    if (overrides) {
      try {
        const p = poseFrame(bundle, i, overrides);
        pos = p.geomPos;
        quat = p.geomQuat;
        ends = p.lines;
      } catch {
        // an angle the motion does not record on this frame: show the exact frame
      }
    }
    for (let k = 0; k < meshes.length; k++) {
      const [x, y, z] = toThreeAxes(pos[k]);
      const [qx, qy, qz, qw] = quatToThree(quat[k]);
      meshes[k].position.set(x, y, z);
      meshes[k].quaternion.set(qx, qy, qz, qw);
    }
    belt.visible = !!bundle.onTheSpot;
    grid.visible = !belt.visible;
    if (belt.visible) [belt.position.x, belt.position.z] = floorSlide(bundle.dynamics?.advance_m, i, bundle.n_frames, GRID.size / GRID.cells);
    poseLines(i, ends);
    for (const f of drawnFeet) placeOn(f.mesh, f.at, pos, quat);
    if (poseHands(i, pos, quat)) {
      if (overrides) {
        clearOutlines();
        addOutlines();
      }
      applyMaterials();
    }
  }

  function setFrame(i: number): void {
    if (!bundle) return;
    const n = Math.min(Math.max(Math.round(i), 0), bundle.n_frames - 1);
    const changed = n !== frame;
    frame = n;
    pose(n);
    if (muscles && changed) applyMaterials();
    draw();
    if (changed) for (const cb of [...listeners]) cb(n);
  }

  function tick(now: number): void {
    if (!playing || !bundle) return;
    const f = frameAtTime((now - startedAt) / 1000 + startFrame / bundle.fps, bundle.fps, bundle.n_frames, true);
    if (f !== frame) setFrame(f);
    raf = requestAnimationFrame(tick);
  }

  applyQuality();

  const player: Player = {
    load(given) {
      clearMeshes();
      const s = onTheSpot(given);
      bundle = s;
      overrides = null;
      s.geoms.forEach((g) => {
        const geo = geometryFor(g);
        geometries.push(geo);
        const mesh = new THREE.Mesh(geo, g.kind === "plane" ? mats.floor : mats.clay);
        mesh.name = `geom:${g.id}`;
        mesh.userData.geom = g;
        mesh.userData.segment = g.segment;
        mesh.castShadow = g.kind !== "plane";
        mesh.receiveShadow = g.kind === "plane";
        scene.add(mesh);
        meshes.push(mesh);
      });
      addLines(s);
      gripChoice = {};
      addHands(s);
      addFeet(s);
      frame = 0;
      applyMaterials();
      resize();
      frameCamera(s);
      pose(0);
      draw();
      for (const cb of [...loadListeners]) cb();
    },
    clear() {
      playing = false;
      cancelAnimationFrame(raf);
      clearMeshes();
      bundle = null;
      overrides = null;
      hl = null;
      frame = 0;
      draw();
      for (const cb of [...loadListeners]) cb(); // the scene changed: attached editors drop what they drew
    },
    setFrame,
    get frame() {
      return frame;
    },
    play() {
      if (playing || !bundle) return;
      playing = true;
      startedAt = performance.now();
      startFrame = frame;
      raf = requestAnimationFrame(tick);
    },
    pause() {
      playing = false;
      cancelAnimationFrame(raf);
    },
    get playing() {
      return playing;
    },
    onFrame(cb) {
      listeners.add(cb);
      return () => void listeners.delete(cb);
    },
    setBody(b) {
      if (b !== "mannequin") throw new NotAvailableError(`body "${b}" is not available yet`);
    },
    setQuality(q) {
      quality = q;
      applyQuality();
      draw();
    },
    highlight(h) {
      hl = h;
      applyMaterials();
      draw();
    },
    setMuscles(on) {
      muscles = on;
      applyMaterials();
      draw();
    },
    setGripStyle(style) {
      const both = style === null ? {} : typeof style === "string" ? { L: style, R: style } : { ...style };
      for (const [side, st] of Object.entries(both)) {
        if (!SIDES.includes(side as Side)) throw new RangeError(`unknown hand: ${side}`);
        if (st !== undefined && !GRIP_STYLES.includes(st)) throw new RangeError(`unknown grip style: ${String(st)}`);
      }
      gripChoice = both;
      if (!bundle) return;
      pose(frame);
      draw();
    },
    get gripStyle() {
      const of = (side: Side): GripStyle | null => styleOf(side, bundle?.hands ? handAt(bundle.hands[side], frame) : null);
      return { L: of("L"), R: of("R") };
    },
    gripStyles(side) {
      const held = (side ? [side] : SIDES).flatMap((s) => bundle?.hands?.[s] ?? []).filter((h) => h.on !== undefined);
      return GRIP_STYLES.filter((st) => held.some((h) => (h.styles ?? GRIP_STYLES).includes(st)));
    },
    refreshTokens() {
      tokens = readTokens(canvas, theme);
      updateMaterials(mats, tokens);
      draw();
    },
    setPreview(next) {
      if (!bundle) return;
      if (next !== null) poseFrame(bundle, frame, next); // validates before anything changes
      const was = overrides !== null;
      overrides = next === null ? null : { ...next };
      if (overrides && !was) addOutlines();
      if (!overrides && was) clearOutlines();
      applyMaterials();
      pose(frame);
      draw();
    },
    get preview() {
      return overrides !== null;
    },
    resize,
    render: draw,
    get bundle() {
      return bundle;
    },
    onBeforeDraw(cb) {
      beforeDrawListeners.add(cb);
      return () => void beforeDrawListeners.delete(cb);
    },
    onDraw(cb) {
      drawListeners.add(cb);
      return () => void drawListeners.delete(cb);
    },
    onLoad(cb) {
      loadListeners.add(cb);
      return () => void loadListeners.delete(cb);
    },
    setCamera(c) {
      camera = c;
      const w = canvas.clientWidth || canvas.width || 300;
      const h = canvas.clientHeight || canvas.height || 150;
      fitCameraToCanvas(w / h);
      this.three.camera = c;
      draw();
    },
    bounds() {
      return bundle ? computeBounds(bundle) : null;
    },
    canvas,
    dispose() {
      this.pause();
      disposed = true;
      listeners.clear();
      drawListeners.clear();
      beforeDrawListeners.clear();
      loadListeners.clear();
      clearMeshes();
      for (const g of [grid, belt]) {
        g.geometry.dispose();
        (g.material as THREE.Material).dispose();
      }
      disposeMaterials(mats);
      renderer.dispose();
    },
    three: { scene, renderer, camera },
  };
  return player;
}

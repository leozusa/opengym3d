import * as THREE from "three";
import { frameAtTime, quatToThree, toThreeAxes } from "./frames.ts";
import { anchorPoint, MIN_LINE_RADIUS, segmentPose } from "./lines.ts";
import { disposeMaterials, makeMaterials, readTokens, updateMaterials, type Materials } from "./materials.ts";
import { poseFrame } from "./kinematics.ts";
import type { Geom, Line, SceneBundle } from "./scene.ts";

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
  setMuscles(on: boolean): void;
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

  const grid = new THREE.GridHelper(4, 16, tokens.bandEdge, tokens.line);
  const gridMat = grid.material as THREE.Material;
  gridMat.transparent = true;
  gridMat.opacity = 0.45;
  grid.position.y = 0.0005;
  scene.add(grid);

  let bundle: SceneBundle | null = null;
  let meshes: THREE.Mesh[] = [];
  let geometries: THREE.BufferGeometry[] = [];
  let lines: { line: Line; tube: THREE.Mesh; anchor: THREE.Mesh | null }[] = [];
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

  function segmentsOfPhase(): Set<string> {
    const out = new Set<string>();
    if (!bundle) return out;
    const phases = bundle.phases;
    let idx = phases.findIndex((p) => frame >= p.frames[0] && frame <= p.frames[1]);
    if (idx < 0) idx = 0;
    const entry = bundle.muscles.find((m) => m.phase === idx) ?? bundle.muscles[0];
    for (const g of entry?.groups ?? []) for (const s of g.segments) out.add(s);
    return out;
  }

  function applyMaterials(): void {
    if (!bundle) return;
    const hlSet = hl ? new Set(hl.segments) : null;
    const muscleSet = muscles ? segmentsOfPhase() : null;
    for (const mesh of meshes) {
      const g = mesh.userData.geom as Geom;
      if (g.kind === "plane") continue;
      let m = g.role === "body" ? (overrides ? mats.preview : mats.clay) : mats.prop;
      if (muscleSet?.has(g.segment)) m = mats.muscle;
      if (hlSet?.has(g.segment)) m = hl!.status === "FAIL" ? mats.fail : mats.warn;
      mesh.material = m;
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

  function clearMeshes(): void {
    clearOutlines();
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

  function poseLines(i: number): void {
    for (const { line, tube, anchor } of lines) {
      const s = segmentPose(line.points[i][0], line.points[i][1]);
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
      if (g.kind === "plane" || g.role !== "body") continue;
      const line = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, 50), mats.previewLine);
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
    if (overrides) {
      try {
        const p = poseFrame(bundle, i, overrides);
        pos = p.geomPos;
        quat = p.geomQuat;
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
    poseLines(i);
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
    load(s) {
      clearMeshes();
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
      grid.geometry.dispose();
      gridMat.dispose();
      disposeMaterials(mats);
      renderer.dispose();
    },
    three: { scene, renderer, camera },
  };
  return player;
}

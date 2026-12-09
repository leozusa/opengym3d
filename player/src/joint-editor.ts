import * as THREE from "three";
import { quatToThree, toThreeAxes } from "./frames.ts";
import { jointFrameAt, jointOf, measureRange, measureValue } from "./kinematics.ts";
import type { Player } from "./player.ts";
import type { SceneBundle } from "./scene.ts";
import { clampWithCoupling, effectiveOverrides, isKeypose, keyposeAt, ringAngle, ringBasis, tabBelongsToEditor, tiltToward, valueFromDrag } from "./ring-math.ts";

export type JointChange = { group: string; dof: string; value: number; limitedBy: string | null; overrides: Record<string, number>; via: "drag" | "key" | "api" };
export type JointSelection = { group: string | null; dof: string | null };

export type JointEditorOptions = {
  /** Multiplier of ring drags and arrow-key steps (1 degree x sensitivity). */
  sensitivity: () => number;
  /** Names to show while hovering a joint node or a ring handle, keyed by group or DOF. */
  labels: Record<string, string>;
  /** Host veto on editing (while playing, on an old version); keypose frames are required as well. Default: allowed. */
  canEdit?: () => boolean;
  onChange: (e: JointChange) => void;
  onSelect: (e: JointSelection) => void;
  /** The pose changed under the edits (another frame, or a new bundle): they were dropped. */
  onReset?: () => void;
  /** A ring drag was released (one gesture is complete). */
  onDragEnd?: () => void;
};

export type JointEditor = {
  /** Select a joint group; the same group again turns to its next degree of freedom; null deselects. */
  select(group: string | null): void;
  /** Next degree of freedom of the selected group. */
  nextDof(): void;
  /** Move the active degree of freedom by `deltaDeg`, stopping at its limits. No-op unless `enabled`. */
  nudge(deltaDeg: number): void;
  /** The degrees (of the measure, by DOF name) the user has set on this frame. */
  readonly overrides: Record<string, number>;
  /** Drop the edits and show the exact frame. */
  reset(): void;
  /** Replace the edits with a copy of `values` (undo and redo); no change event is emitted. */
  setOverrides(values: Record<string, number>): void;
  /** True only on keypose frames of a loaded bundle. */
  readonly enabled: boolean;
  readonly group: string | null;
  readonly dof: string | null;
  /** Re-read the colour tokens (theme switch). */
  refreshColors(): void;
  dispose(): void;
};

const D2R = Math.PI / 180;
const FALLBACK = {
  light: { clayDark: "#7d8386", approx: "#6a4fa0", joint: "#1d2226", fwd: "#1f5f9e", up: "#1f7f76", lat: "#7d8386" },
  dark: { clayDark: "#9aa0a3", approx: "#c3aaf2", joint: "#eceeea", fwd: "#8cc2ff", up: "#5fd0c2", lat: "#a2a9ae" },
};
type Colors = (typeof FALLBACK)["light"];

function readColors(canvas: HTMLCanvasElement): Colors {
  const doc = canvas.ownerDocument;
  const view = doc.defaultView;
  const root = doc.documentElement;
  const attr = root.getAttribute("data-theme");
  const dark = attr === "dark" || (attr !== "light" && !!view?.matchMedia?.("(prefers-color-scheme: dark)").matches);
  const out = { ...FALLBACK[dark ? "dark" : "light"] };
  if (!view) return out;
  const cs = view.getComputedStyle(root);
  const vars: Record<keyof Colors, string> = { clayDark: "--clay-dark", approx: "--approx", joint: "--joint", fwd: "--ax-fwd", up: "--ax-up", lat: "--ax-lat" };
  for (const k of Object.keys(vars) as (keyof Colors)[]) {
    const v = cs.getPropertyValue(vars[k]).trim();
    if (v) out[k] = v;
  }
  return out;
}

const planeColor = (c: Colors, plane: string | null): string => {
  if (plane === "sag" || plane === "sagittal") return c.fwd;
  if (plane === "fro" || plane === "frontal") return c.up;
  return c.lat;
};

/** The window of technique of a measure ("elbow_flex.L" -> "elbow_flex") on the keypose of the frame. */
function windowOf(b: SceneBundle, frame: number, measure: string | null): [number, number] | null {
  const kp = keyposeAt(b, frame);
  if (!kp || !measure) return null;
  const w = b.skeleton.windows[kp];
  return w?.[measure] ?? w?.[measure.replace(/\.[LR]$/, "")] ?? null;
}

function arc(a0: number, a1: number, r: number, tube: number, color: string, opacity: number): THREE.Mesh {
  const pts: THREE.Vector3[] = [];
  const n = Math.max(4, Math.ceil(Math.abs(a1 - a0) / 4));
  for (let i = 0; i <= n; i++) {
    const a = (a0 + ((a1 - a0) * i) / n) * D2R;
    pts.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, 0));
  }
  const m = new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), n * 2, tube, 8, false),
    new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true, opacity }),
  );
  m.renderOrder = 12;
  return m;
}

function disposeTree(o: THREE.Object3D): void {
  o.traverse((c) => {
    const m = c as THREE.Mesh;
    m.geometry?.dispose();
    const mat = m.material as THREE.Material | THREE.Material[] | undefined;
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
    else mat?.dispose();
  });
}

export function attachJointEditor(player: Player, opts: JointEditorOptions): JointEditor {
  const canvas = player.canvas;
  const scene = player.three.scene;
  let colors = readColors(canvas);
  let group: string | null = null;
  let dofIdx = 0;
  let overrides: Record<string, number> = {};
  let version = 0;
  let placedKey = "";
  let phaseOfEdits = -1;
  let ringKeypose: string | null = null;

  // joint nodes
  const nodes = new THREE.Group();
  nodes.name = "joint-nodes";
  scene.add(nodes);
  let nodeMeshes: THREE.Mesh[] = [];
  let nodeGeo: THREE.SphereGeometry | null = null;
  const nodeMat = new THREE.MeshBasicMaterial({ color: colors.joint, depthTest: false, transparent: true, opacity: 0.9 });
  const nodeSel = new THREE.MeshBasicMaterial({ color: colors.approx, depthTest: false });

  // ring
  const ring = new THREE.Group();
  ring.name = "joint-ring";
  ring.visible = false;
  scene.add(ring);
  let handle: THREE.Group | null = null;
  let hits: THREE.Object3D[] = [];
  const base = { pos: new THREE.Vector3(), quat: new THREE.Quaternion() };

  const bundle = (): SceneBundle | null => player.bundle;
  const stature = (): number => bundle()?.stature_m ?? 1.7;
  const radius = (): number => 0.17 * stature();
  const dofsOf = (g: string): string[] => bundle()?.skeleton.editable[g] ?? [];
  const activeDof = (): string | null => (group ? (dofsOf(group)[dofIdx] ?? null) : null);
  const keypose = (): boolean => {
    const b = bundle();
    return !!b && isKeypose(b, player.frame);
  };

  function effective(): Record<string, number> {
    const b = bundle();
    return b ? effectiveOverrides(b, player.frame, overrides) : {};
  }

  function currentValue(dof: string): number | null {
    const b = bundle();
    return b ? measureValue(b, player.frame, effective(), dof) : null;
  }

  function disposeNodes(): void {
    for (const m of nodeMeshes) nodes.remove(m);
    nodeGeo?.dispose();
    nodeGeo = null;
    nodeMeshes = [];
  }

  function buildNodes(): void {
    disposeNodes();
    const b = bundle();
    if (!b) return;
    nodeGeo = new THREE.SphereGeometry(0.018 * b.stature_m, 16, 12);
    for (const g of Object.keys(b.skeleton.editable)) {
      const m = new THREE.Mesh(nodeGeo, nodeMat);
      m.name = `joint-node:${g}`;
      m.userData.group = g;
      m.renderOrder = 10;
      nodes.add(m);
      nodeMeshes.push(m);
    }
    placedKey = "";
  }

  function disposeRing(): void {
    for (const c of [...ring.children]) {
      ring.remove(c);
      disposeTree(c);
    }
    handle = null;
    hits = [];
  }

  function buildRing(): void {
    disposeRing();
    const b = bundle();
    ringKeypose = b ? keyposeAt(b, player.frame) : null;
    const dof = activeDof();
    if (!b || !dof) {
      ring.visible = false;
      return;
    }
    const j = jointOf(b, dof);
    const R = radius();
    const col = planeColor(colors, j.plane);
    const [lo, hi] = measureRange(b, dof);
    const a0 = ringAngle(j, lo);
    const a1 = ringAngle(j, hi);
    // translucent fan of the range: shows the plane of the turn from any camera angle
    const fan = new THREE.Mesh(
      new THREE.CircleGeometry(R, 48, Math.min(a0, a1) * D2R, Math.abs(a1 - a0) * D2R),
      new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide, transparent: true, opacity: 0.16, depthTest: false }),
    );
    fan.renderOrder = 11;
    fan.name = "ring-fan";
    ring.add(fan);
    const range = arc(a0, a1, R, 0.0046 * b.stature_m, colors.clayDark, 0.9);
    range.name = "ring-range";
    ring.add(range);
    const w = windowOf(b, player.frame, j.measure ?? dof);
    if (w) {
      const win = arc(ringAngle(j, w[0]), ringAngle(j, w[1]), R, 0.0078 * b.stature_m, colors.approx, 0.75);
      win.name = "ring-window";
      ring.add(win);
    }
    for (const a of [a0, a1]) {
      const tick = new THREE.Mesh(
        new THREE.BoxGeometry(0.0034 * b.stature_m, 0.026 * b.stature_m, 0.0034 * b.stature_m),
        new THREE.MeshBasicMaterial({ color: colors.clayDark, depthTest: false }),
      );
      tick.position.set(Math.cos(a * D2R) * R, Math.sin(a * D2R) * R, 0);
      tick.rotation.z = a * D2R;
      tick.renderOrder = 12;
      tick.name = "ring-tick";
      ring.add(tick);
    }
    // handle: a ball with two arrow heads along the ring
    const s = b.stature_m;
    handle = new THREE.Group();
    handle.name = "ring-handle";
    const hm = new THREE.MeshBasicMaterial({ color: col, depthTest: false });
    const ball = new THREE.Mesh(new THREE.SphereGeometry(0.0175 * s, 16, 12), hm);
    ball.renderOrder = 13;
    handle.add(ball);
    for (const side of [1, -1]) {
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.0125 * s, 0.03 * s, 12), hm);
      cone.position.set(0, side * 0.034 * s, 0);
      if (side < 0) cone.rotation.z = Math.PI;
      cone.renderOrder = 13;
      handle.add(cone);
    }
    const hit = new THREE.Mesh(new THREE.SphereGeometry(0.034 * s, 8, 6), new THREE.MeshBasicMaterial({ visible: false }));
    handle.add(hit);
    hits = [hit, ball];
    ring.add(handle);
    ring.visible = true;
    placedKey = "";
  }

  /** Place nodes, ring and handle for the frame and edits being drawn (cached; the camera part is per draw). */
  function place(): void {
    const b = bundle();
    if (!b) return;
    const key = `${player.frame}|${version}|${group}|${dofIdx}`;
    if (key === placedKey) return;
    placedKey = key;
    const eff = effective();
    for (const m of nodeMeshes) {
      const g = m.userData.group as string;
      const first = dofsOf(g)[0];
      if (!first) continue;
      const p = toThreeAxes(jointFrameAt(b, player.frame, eff, first).pos);
      m.position.set(p[0], p[1], p[2]);
      m.material = g === group ? nodeSel : nodeMat;
    }
    const dof = activeDof();
    if (!dof || !handle) return;
    const j = jointOf(b, dof);
    const jf = jointFrameAt(b, player.frame, eff, dof);
    const p = toThreeAxes(jf.pos);
    base.pos.set(p[0], p[1], p[2]);
    const fq = quatToThree(jf.quat);
    const basis = ringBasis(b, dof);
    const mat = new THREE.Matrix4().makeBasis(
      new THREE.Vector3(...toThreeAxes(basis.x)),
      new THREE.Vector3(...toThreeAxes(basis.y)),
      new THREE.Vector3(...toThreeAxes(basis.z)),
    );
    base.quat.set(fq[0], fq[1], fq[2], fq[3]).multiply(new THREE.Quaternion().setFromRotationMatrix(mat));
    const v = measureValue(b, player.frame, eff, dof);
    handle.visible = v !== null;
    if (v !== null) {
      const a = ringAngle(j, v) * D2R;
      const R = radius();
      handle.position.set(Math.cos(a) * R, Math.sin(a) * R, 0);
      handle.rotation.z = a;
    }
  }

  function camera(): THREE.Camera {
    return player.three.camera;
  }

  function toCamera(from: THREE.Vector3): THREE.Vector3 {
    const cam = camera();
    if (cam instanceof THREE.OrthographicCamera) return cam.getWorldDirection(new THREE.Vector3()).negate();
    return cam.position.clone().sub(from).normalize();
  }

  function scaleFor(at: THREE.Vector3): number {
    const d = camera().position.distanceTo(at);
    return Math.min(Math.max(d / (1.8 * stature()), 0.55), 3);
  }

  /** The ring grows with the camera distance and never gets smaller than 0.7. */
  function ringScaleFor(at: THREE.Vector3): number {
    const d = camera().position.distanceTo(at);
    return Math.min(Math.max(d / (1.8 * stature()), 0.7), 3);
  }

  function beforeDraw(): void {
    if (!bundle()) return;
    place();
    for (const m of nodeMeshes) m.scale.setScalar(scaleFor(m.position));
    if (!ring.visible) return;
    ring.position.copy(base.pos);
    ring.quaternion.copy(base.quat);
    ring.scale.setScalar(ringScaleFor(base.pos));
    ring.updateMatrixWorld(true);
    const n = new THREE.Vector3(0, 0, 1).applyQuaternion(ring.quaternion);
    const tilt = tiltToward(n, toCamera(base.pos));
    if (tilt) ring.quaternion.premultiply(tilt);
  }

  // ---- state changes ----
  const emitSelect = () => opts.onSelect({ group, dof: activeDof() });

  function changed(): void {
    version++;
    placedKey = "";
  }

  function applyPreview(): void {
    const b = bundle();
    if (!b) return;
    if (Object.keys(overrides).length === 0) player.setPreview(null);
    else player.setPreview(effective());
  }

  function nudgeVia(deltaDeg: number, via: "drag" | "key" | "api"): void {
    const dof = activeDof();
    const b = bundle();
    if (!dof || !b || !group || !editor.enabled || !Number.isFinite(deltaDeg)) return;
    const cur = currentValue(dof);
    if (cur === null) return;
    const r = clampWithCoupling(b, player.frame, overrides, dof, cur + deltaDeg);
    phaseOfEdits = b.phases.findIndex((p) => player.frame >= p.frames[0] && player.frame <= p.frames[1]);
    overrides[dof] = r.value;
    changed();
    applyPreview();
    player.render();
    opts.onChange({ group, dof, value: r.value, limitedBy: r.limitedBy, overrides: { ...overrides }, via });
  }

  const editor: JointEditor = {
    select(g) {
      const b = bundle();
      if (g === null) {
        group = null;
        dofIdx = 0;
      } else {
        if (!b || !b.skeleton.editable[g]) throw new RangeError(`unknown joint group: ${String(g)}`);
        if (g === group) dofIdx = (dofIdx + 1) % dofsOf(g).length;
        else {
          group = g;
          dofIdx = 0;
        }
      }
      buildRing();
      changed();
      player.render();
      emitSelect();
    },
    nextDof() {
      if (!group) return;
      dofIdx = (dofIdx + 1) % dofsOf(group).length;
      buildRing();
      changed();
      player.render();
      emitSelect();
    },
    nudge(deltaDeg) {
      nudgeVia(deltaDeg, "api");
    },
    setOverrides(values) {
      const b = bundle();
      overrides = {};
      for (const [k, v] of Object.entries(values)) if (Number.isFinite(v)) overrides[k] = v;
      phaseOfEdits = b && Object.keys(overrides).length ? b.phases.findIndex((p) => player.frame >= p.frames[0] && player.frame <= p.frames[1]) : -1;
      changed();
      applyPreview();
      player.render();
    },
    get overrides() {
      return overrides;
    },
    reset() {
      overrides = {};
      phaseOfEdits = -1;
      changed();
      applyPreview();
      player.render();
    },
    get enabled() {
      return keypose() && (opts.canEdit?.() ?? true);
    },
    get group() {
      return group;
    },
    get dof() {
      return activeDof();
    },
    refreshColors() {
      colors = readColors(canvas);
      (nodeMat.color as THREE.Color).set(colors.joint);
      (nodeSel.color as THREE.Color).set(colors.approx);
      buildRing();
      player.render();
    },
    dispose() {
      offBefore();
      offFrame();
      offLoad();
      canvas.removeEventListener("pointerdown", onDown, true);
      canvas.removeEventListener("pointermove", onMove, true);
      canvas.removeEventListener("pointerup", onUp, true);
      canvas.removeEventListener("pointercancel", onUp, true);
      window.removeEventListener("keydown", onKey);
      disposeRing();
      disposeNodes();
      scene.remove(ring, nodes);
      nodeMat.dispose();
      nodeSel.dispose();
    },
  };

  // ---- pointer ----
  const ray = new THREE.Raycaster();
  const ptr = new THREE.Vector2();
  let drag: { a: number; facing: number; id: number; cx: number; cy: number } | null = null;

  function setPtr(ev: PointerEvent): void {
    const r = canvas.getBoundingClientRect();
    ptr.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ptr, camera());
  }

  /** Where the ring's centre is on screen. */
  function centerPx(): { cx: number; cy: number } {
    const r = canvas.getBoundingClientRect();
    const c = base.pos.clone().project(camera());
    return { cx: r.left + ((c.x + 1) / 2) * r.width, cy: r.top + ((1 - c.y) / 2) * r.height };
  }

  // The body shifts under the pose while a ring is dragged (the support stays put), so a drag
  // measures the pointer against the centre where it started, not against the moving ring.
  function screenAngle(ev: PointerEvent, cx: number, cy: number): number {
    return (Math.atan2(-(ev.clientY - cy), ev.clientX - cx) * 180) / Math.PI;
  }

  const onHandle = (): boolean => ring.visible && !!handle?.visible && ray.intersectObjects(hits, false).length > 0;
  const nodeAt = (): string | null => (ray.intersectObjects(nodeMeshes, false)[0]?.object.userData.group as string | undefined) ?? null;

  function onDown(ev: PointerEvent): void {
    if (ev.button !== 0 || !bundle()) return;
    player.three.camera.updateMatrixWorld();
    setPtr(ev);
    if (onHandle() && editor.enabled) {
      ev.stopImmediatePropagation();
      ev.preventDefault();
      const axis = new THREE.Vector3(0, 0, 1).applyQuaternion(ring.quaternion);
      const c = centerPx();
      drag = { a: screenAngle(ev, c.cx, c.cy), facing: axis.dot(toCamera(base.pos)) >= 0 ? 1 : -1, id: ev.pointerId, cx: c.cx, cy: c.cy };
      canvas.setPointerCapture?.(ev.pointerId);
      return;
    }
    const g = nodeAt();
    if (g) {
      ev.stopImmediatePropagation();
      ev.preventDefault();
      editor.select(g);
    }
  }

  function onMove(ev: PointerEvent): void {
    const b = bundle();
    if (!b) return;
    if (drag) {
      ev.stopImmediatePropagation();
      const dof = activeDof();
      if (!dof) return;
      const a = screenAngle(ev, drag.cx, drag.cy);
      const delta = valueFromDrag(jointOf(b, dof), drag.a, a, drag.facing, opts.sensitivity());
      drag.a = a;
      if (delta !== 0) nudgeVia(delta, "drag");
      return;
    }
    if (ev.buttons) return;
    setPtr(ev);
    const overHandle = onHandle();
    const g = overHandle ? null : nodeAt();
    canvas.style.cursor = overHandle ? (editor.enabled ? "grab" : "not-allowed") : g ? "pointer" : "";
    const dof = activeDof();
    canvas.title = overHandle && dof ? (opts.labels[dof] ?? dof) : g ? (opts.labels[g] ?? g) : "";
  }

  function onUp(ev: PointerEvent): void {
    if (!drag) return;
    ev.stopImmediatePropagation();
    try {
      canvas.releasePointerCapture?.(drag.id);
    } catch {
      // the pointer was already released
    }
    drag = null;
    opts.onDragEnd?.();
  }

  function onKey(ev: KeyboardEvent): void {
    const t = ev.target as HTMLElement | null;
    if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
    if (!group || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (ev.key === "Escape") editor.select(null);
    else if (ev.key === "Tab" && dofsOf(group).length > 1 && tabBelongsToEditor(canvas.ownerDocument.activeElement, canvas, canvas.ownerDocument.body)) {
      ev.preventDefault();
      editor.nextDof();
    } else if (ev.key === "ArrowUp" || ev.key === "ArrowDown") {
      ev.preventDefault();
      nudgeVia((ev.key === "ArrowUp" ? 1 : -1) * opts.sensitivity(), "key");
    }
  }

  canvas.addEventListener("pointerdown", onDown, true);
  canvas.addEventListener("pointermove", onMove, true);
  canvas.addEventListener("pointerup", onUp, true);
  canvas.addEventListener("pointercancel", onUp, true);
  window.addEventListener("keydown", onKey);

  const offBefore = player.onBeforeDraw(beforeDraw);
  const offFrame = player.onFrame((f) => {
    const b = bundle();
    if (!b) return;
    const phase = b.phases.findIndex((p) => f >= p.frames[0] && f <= p.frames[1]);
    if (Object.keys(overrides).length && (phase !== phaseOfEdits || !isKeypose(b, f))) {
      overrides = {};
      phaseOfEdits = -1;
      player.setPreview(null);
      opts.onReset?.();
    }
    changed();
    const kp = keyposeAt(b, f);
    if (group && kp !== ringKeypose) {
      buildRing(); // the window of technique follows the keypose
      player.render();
    }
  });
  const offLoad = player.onLoad(() => {
    overrides = {};
    phaseOfEdits = -1;
    group = null;
    dofIdx = 0;
    buildRing();
    buildNodes();
    changed();
    player.render();
    opts.onReset?.();
    emitSelect();
  });
  if (bundle()) {
    buildNodes();
    player.render();
  }
  return editor;
}

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { Player } from "./player.ts";
import { buildCube, cubeCssMatrix, DEFAULT_CUBE_LABELS, viewDirection, type CubeLabels, type ViewName } from "./viewcube.ts";

export type NavMode = "rotate" | "pan" | "zoom";
export type Projection = "perspective" | "orthographic";

export type Navigation = {
  setMode(m: NavMode): void;
  fit(): void;
  setProjection(p: Projection): void;
  goView(v: ViewName): Promise<void>;
  /** Resolves when the running view animation (if any) has finished. */
  settled(): Promise<void>;
  readonly target: THREE.Vector3;
  readonly projection: Projection;
  dispose(): void;
};

export type ToolbarLabels = { rotate: string; pan: string; zoom: string; fit: string; projection: string; toolbar: string };

export const DEFAULT_TOOLBAR_LABELS: ToolbarLabels = {
  rotate: "Orbit",
  pan: "Pan",
  zoom: "Zoom",
  fit: "Fit to view",
  projection: "Perspective / orthographic",
  toolbar: "Navigation",
};

export type NavigationUi = {
  cube: HTMLElement;
  toolbar: HTMLElement;
  labels?: { cube?: Partial<CubeLabels>; toolbar?: Partial<ToolbarLabels> };
};

const SVG = (body: string, join = "stroke-linecap=\"round\"") =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" ${join} aria-hidden="true">${body}</svg>`;

const ICONS = {
  rotate: SVG('<path d="M20 12a8 8 0 1 1-2.3-5.6"/><path d="M20 4v4h-4"/>'),
  pan: SVG('<path d="M12 3v18M3 12h18M12 3l-3 3M12 3l3 3M12 21l-3-3M12 21l3-3M3 12l3-3M3 12l3 3M21 12l-3-3M21 12l-3 3"/>'),
  zoom: SVG('<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5L21 21M8 10.5h5M10.5 8v5"/>'),
  fit: SVG('<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/><rect x="8.5" y="8.5" width="7" height="7" rx="1"/>'),
  projection: SVG('<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>', 'stroke-linejoin="round"'),
};

const MOUSE: Record<NavMode, THREE.MOUSE> = { rotate: THREE.MOUSE.ROTATE, pan: THREE.MOUSE.PAN, zoom: THREE.MOUSE.DOLLY };
const DEFAULT_DIR = new THREE.Vector3(0.62, 0.38, 0.68).normalize();
const ease = (t: number): number => t * t * (3 - 2 * t);

function toolbarHtml(l: ToolbarLabels): string {
  const mode = (m: NavMode, pressed: boolean) =>
    `<button type="button" data-mode="${m}" aria-pressed="${pressed}" title="${l[m]}" aria-label="${l[m]}">${ICONS[m]}</button>`;
  return (
    mode("rotate", true) + mode("pan", false) + mode("zoom", false) + "<hr>" +
    `<button type="button" data-action="fit" title="${l.fit}" aria-label="${l.fit}">${ICONS.fit}</button>` +
    `<button type="button" data-action="projection" aria-pressed="false" title="${l.projection}" aria-label="${l.projection}">${ICONS.projection}</button>`
  );
}

export function attachNavigation(player: Player, ui: NavigationUi): Navigation {
  const persp = player.three.camera instanceof THREE.PerspectiveCamera ? player.three.camera : new THREE.PerspectiveCamera(35, 1, 0.05, 60);
  const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.05, 60);
  let projection: Projection = "perspective";
  const dom = player.canvas;
  const controls = new OrbitControls(persp, dom);
  controls.enableDamping = false;
  controls.mouseButtons.LEFT = MOUSE.rotate;
  controls.mouseButtons.MIDDLE = THREE.MOUSE.DOLLY;
  controls.mouseButtons.RIGHT = THREE.MOUSE.PAN;
  // The wheel only zooms: OrbitControls maps it to dolly and never scrolls the page.
  controls.enableZoom = true;
  controls.addEventListener("change", () => player.render());

  const labels: ToolbarLabels = { ...DEFAULT_TOOLBAR_LABELS, ...(ui.labels?.toolbar ?? {}) };
  if (!ui.toolbar.querySelector("button")) {
    ui.toolbar.innerHTML = toolbarHtml(labels);
    ui.toolbar.setAttribute("role", "toolbar");
    ui.toolbar.setAttribute("aria-label", labels.toolbar);
  }
  const cube = buildCube(ui.cube, { ...DEFAULT_CUBE_LABELS, ...(ui.labels?.cube ?? {}) }, (v) => void nav.goView(v));

  const cleanups: Array<() => void> = [];
  const on = (el: Element, ev: string, fn: EventListener) => {
    el.addEventListener(ev, fn);
    cleanups.push(() => el.removeEventListener(ev, fn));
  };

  const active = (): THREE.PerspectiveCamera | THREE.OrthographicCamera => (projection === "perspective" ? persp : ortho);
  const halfHeightAt = (dist: number) => dist * Math.tan((persp.fov * Math.PI) / 360);

  function distance(): number {
    return active().position.distanceTo(controls.target);
  }

  function place(dir: THREE.Vector3, dist: number): void {
    const cam = active();
    cam.position.copy(controls.target).addScaledVector(dir.clone().normalize(), dist);
    cam.lookAt(controls.target);
  }

  function frameBox(dir: THREE.Vector3): void {
    const box = player.bounds();
    if (!box) return;
    box.getCenter(controls.target);
    const r = Math.max(box.getSize(new THREE.Vector3()).length() * 0.5, 0.6);
    const dist = (r / Math.sin((persp.fov * Math.PI) / 360)) * 0.9;
    persp.far = dist * 6;
    persp.updateProjectionMatrix();
    ortho.far = dist * 6;
    ortho.zoom = 1;
    ortho.top = halfHeightAt(dist);
    ortho.bottom = -ortho.top;
    place(dir, dist);
    player.resize();
    controls.update();
  }

  function currentDir(): THREE.Vector3 {
    return active().position.clone().sub(controls.target).normalize();
  }

  function setPressed(sel: string, attr: string, value: string): void {
    ui.toolbar.querySelectorAll(sel).forEach((b) => b.setAttribute("aria-pressed", String(b.getAttribute(attr) === value)));
  }

  let anim = 0;
  let running: Promise<void> = Promise.resolve();
  const nav: Navigation = {
    setMode(m) {
      controls.mouseButtons.LEFT = MOUSE[m];
      setPressed("[data-mode]", "data-mode", m);
    },
    fit() {
      frameBox(currentDir());
    },
    setProjection(p) {
      if (p === projection) return;
      const dir = currentDir();
      let dist = distance();
      if (p === "orthographic") {
        ortho.zoom = 1;
        ortho.top = halfHeightAt(dist);
        ortho.bottom = -ortho.top;
        ortho.far = persp.far;
      } else {
        dist /= ortho.zoom;
      }
      projection = p;
      const cam = active();
      controls.object = cam;
      place(dir, dist);
      player.setCamera(cam);
      controls.update();
      const btn = ui.toolbar.querySelector("[data-action=projection]");
      btn?.setAttribute("aria-pressed", String(p === "orthographic"));
    },
    goView(v) {
      cancelAnimationFrame(anim);
      const dir = new THREE.Vector3(...viewDirection(v)).normalize();
      const cam = active();
      const dist = distance();
      const from = cam.position.clone();
      const to = controls.target.clone().addScaledVector(dir, dist);
      const t0 = performance.now();
      running = new Promise<void>((resolve) => {
        const step = (now: number) => {
          const k = Math.min(1, (now - t0) / 350);
          cam.position.lerpVectors(from, to, ease(k)).sub(controls.target).setLength(dist).add(controls.target);
          cam.lookAt(controls.target);
          player.render();
          if (k >= 1) resolve();
          else anim = requestAnimationFrame(step);
        };
        anim = requestAnimationFrame(step);
      });
      return running;
    },
    settled() {
      return running;
    },
    get target() {
      return controls.target;
    },
    get projection() {
      return projection;
    },
    dispose() {
      cancelAnimationFrame(anim);
      cleanups.forEach((c) => c());
      cube.dispose();
      offDraw();
      offLoad();
      controls.dispose();
    },
  };

  ui.toolbar.querySelectorAll<HTMLElement>("[data-mode]").forEach((b) => on(b, "click", () => nav.setMode(b.dataset.mode as NavMode)));
  ui.toolbar.querySelectorAll<HTMLElement>("[data-action]").forEach((b) =>
    on(b, "click", () => {
      if (b.dataset.action === "fit") nav.fit();
      else if (b.dataset.action === "projection") nav.setProjection(projection === "perspective" ? "orthographic" : "perspective");
    }),
  );

  const offDraw = player.onDraw(() => {
    active().updateMatrixWorld();
    cube.inner.style.transform = cubeCssMatrix(active().matrixWorldInverse.elements);
  });
  const offLoad = player.onLoad(() => frameBox(DEFAULT_DIR));

  if (player.bounds()) frameBox(DEFAULT_DIR);
  player.render();
  return nav;
}

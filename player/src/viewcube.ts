export type ViewName = "front" | "back" | "right" | "left" | "top" | "bottom";

export const VIEW_NAMES: ViewName[] = ["front", "back", "right", "left", "top", "bottom"];

const VIEWS: Record<ViewName, [number, number, number]> = {
  front: [0, 0, 1],
  back: [0, 0, -1],
  right: [-1, 0, 0],
  left: [1, 0, 0],
  top: [0, 1, 0.001],
  bottom: [0, -1, 0.001],
};

/** Direction from the target towards the camera, in three axes (not normalised). */
export function viewDirection(v: ViewName): [number, number, number] {
  return [...VIEWS[v]];
}

/** CSS transform of the cube face that points at each view. */
export const FACE_TRANSFORM: Record<ViewName, string> = {
  front: "rotateY(0deg)",
  back: "rotateY(180deg)",
  right: "rotateY(-90deg)",
  left: "rotateY(90deg)",
  top: "rotateX(90deg)",
  bottom: "rotateX(-90deg)",
};

/** matrix3d for the cube from the camera's matrixWorldInverse (column-major elements). */
export function cubeCssMatrix(m: ArrayLike<number>): string {
  return `matrix3d(${m[0]},${-m[1]},${m[2]},0,${-m[4]},${m[5]},${-m[6]},0,${m[8]},${-m[9]},${m[10]},0,0,0,0,1)`;
}

export type CubeLabels = Record<ViewName, string>;

export const DEFAULT_CUBE_LABELS: CubeLabels = {
  front: "FRONT",
  back: "BACK",
  right: "RIGHT",
  left: "LEFT",
  top: "TOP",
  bottom: "BOTTOM",
};

/** Builds the six faces inside `cube` (if empty) and wires clicks. Returns the inner cube element. */
export function buildCube(
  cube: HTMLElement,
  labels: CubeLabels,
  onView: (v: ViewName) => void,
): { inner: HTMLElement; dispose(): void } {
  let inner = cube.querySelector<HTMLElement>(".cube");
  if (!inner) {
    inner = cube.ownerDocument.createElement("div");
    inner.className = "cube";
    cube.appendChild(inner);
  }
  inner.style.transformStyle = "preserve-3d";
  const cleanups: Array<() => void> = [];
  for (const v of VIEW_NAMES) {
    let face = inner.querySelector<HTMLElement>(`[data-view="${v}"]`);
    if (!face) {
      face = cube.ownerDocument.createElement("div");
      face.dataset.view = v;
      face.textContent = labels[v];
      inner.appendChild(face);
    }
    face.style.transform = `${FACE_TRANSFORM[v]} translateZ(26px)`;
    const h = () => onView(v);
    face.addEventListener("click", h);
    cleanups.push(() => face!.removeEventListener("click", h));
  }
  return { inner, dispose: () => cleanups.forEach((c) => c()) };
}

type V3 = [number, number, number];

/**
 * Unit direction at fraction k (0..1) of the great-circle arc from a to b.
 * Antipodal inputs rotate about the up axis (or X when a is vertical) so the
 * path is defined and never crosses the origin.
 */
export function slerpDirection(a: V3, b: V3, k: number): V3 {
  const norm = (v: V3): V3 => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return [v[0] / l, v[1] / l, v[2] / l];
  };
  const cross = (u: V3, v: V3): V3 => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const dot = (u: V3, v: V3) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const A = norm(a);
  const B = norm(b);
  const d = Math.max(-1, Math.min(1, dot(A, B)));
  let axis = cross(A, B);
  let angle = Math.acos(d);
  if (Math.hypot(axis[0], axis[1], axis[2]) < 1e-6) {
    if (d > 0) return A;
    axis = Math.abs(A[1]) < 0.99 ? [0, 1, 0] : [1, 0, 0];
    angle = Math.PI;
  }
  axis = norm(axis);
  const th = angle * k;
  const c = Math.cos(th);
  const s = Math.sin(th);
  const x = cross(axis, A);
  const p = dot(axis, A);
  return norm([
    A[0] * c + x[0] * s + axis[0] * p * (1 - c),
    A[1] * c + x[1] * s + axis[1] * p * (1 - c),
    A[2] * c + x[2] * s + axis[2] * p * (1 - c),
  ]);
}

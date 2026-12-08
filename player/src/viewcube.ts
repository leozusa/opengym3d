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

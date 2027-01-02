import type { Geom } from "./scene.ts";

/** What a part of a machine is made of: padding that touches the body, or the frame that carries it. */
export type PartTone = "pad" | "frame";

const PADS = ["roller", "platform", "shoulders", "knees", "seat", "back", "pad", "top"];

/** The tone of a part of a prop, or null when the scene names no parts (a motion without a machine). */
export function partTone(g: Geom): PartTone | null {
  if (g.part === undefined) return null;
  return PADS.includes(g.part.split(".")[0]) ? "pad" : "frame";
}

/**
 * The points of a solid, in its own engine axes, that belong in the camera's frame besides its centre: a box's
 * corners, and both ends of a machine's part (the arm of a lever is as long as a leg). Other capsules keep to
 * their centre: a bar's plates already mark its ends.
 */
export function reach(g: Geom): [number, number, number][] {
  const [a, b, c] = g.size;
  if (g.kind === "box") return [-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [-1, 1].map((z): [number, number, number] => [x * a, y * b, z * c])));
  if (g.part !== undefined && (g.kind === "capsule" || g.kind === "cylinder")) return [[0, 0, -b], [0, 0, b]];
  return [];
}

export type Vec3 = [number, number, number];
export type QuatWXYZ = [number, number, number, number];
export type QuatXYZW = [number, number, number, number];

/**
 * Frame index shown at `tSeconds`. The last frame of a looping motion equals the first, so a loop
 * runs over `nFrames - 1` frames; without looping the time is clamped to the last frame.
 */
export function frameAtTime(tSeconds: number, fps: number, nFrames: number, loop: boolean): number {
  if (nFrames <= 1) return 0;
  const raw = Math.floor(tSeconds * fps + 1e-9);
  if (loop) {
    const period = nFrames - 1;
    return ((raw % period) + period) % period;
  }
  return Math.min(Math.max(raw, 0), nFrames - 1);
}

export function timeOfFrame(frame: number, fps: number): number {
  return frame / fps;
}

/** Engine Z-up (subject facing -Y) to three Y-up (subject facing +Z): [x, z, -y]. */
export function toThreeAxes([x, y, z]: readonly number[]): Vec3 {
  return [x, z, 0 - y];
}

/** Engine quaternion [w, x, y, z] to three [x, y, z, w] with the same axis change. */
export function quatToThree([w, x, y, z]: readonly number[]): QuatXYZW {
  return [x, z, 0 - y, w];
}

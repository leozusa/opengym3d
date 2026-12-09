// Headless render smoke test. Usage: node test/render.smoke.mjs (after npm run build)
import http from "node:http";
import { readFileSync, existsSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const require = createRequire(import.meta.url);
const candidates = [process.env.PLAYWRIGHT_CORE, "playwright-core"].filter(Boolean);
let chromium;
for (const c of candidates) {
  try { ({ chromium } = require(c)); break; } catch {}
}
if (!chromium) throw new Error("playwright-core not found (set PLAYWRIGHT_CORE)");

const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json" };
const server = http.createServer((req, res) => {
  const p = path.join(root, decodeURIComponent(req.url.split("?")[0]).replace(/^\/test\//, "/test/"));
  if (!p.startsWith(root) || !existsSync(p)) { res.writeHead(404).end(); return; }
  res.writeHead(200, { "content-type": types[path.extname(p)] ?? "application/octet-stream" }).end(readFileSync(p));
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const browser = await chromium.launch({
  args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
});
let failed = false;
try {
  const page = await browser.newPage({ viewport: { width: 700, height: 440 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(`http://127.0.0.1:${port}/test/smoke.html`);
  await page.waitForFunction(() => window.__ready === true);
  const scene = JSON.parse(readFileSync(path.join(root, "test/fixtures/example_pushup.male.scene.json"), "utf8"));

  const res = await page.evaluate(async (json) => {
    const { createPlayer, parseScene } = window.api;
    const canvas = document.getElementById("c");
    const player = createPlayer(canvas, { quality: "preview" });
    const bundle = parseScene(json);
    player.load(bundle);
    player.setFrame(Math.floor(bundle.n_frames / 2));
    const meshes = [];
    player.three.scene.traverse((o) => { if (o.isMesh) meshes.push(o); });
    const seg = meshes.find((m) => m.userData.segment === "femur.L");
    const before = seg.material.uuid;
    const beforeColor = seg.material.color.getHex();
    player.highlight({ segments: ["femur.L"], status: "FAIL" });
    const failColor = seg.material.color.getHex();
    const changed = seg.material.uuid !== before;
    player.highlight(null);
    const restored = seg.material.uuid === before;
    player.setMuscles(true);
    const muscleColor = seg.material.color.getHex();
    player.setMuscles(false);
    let body = "";
    try { player.setBody("skin"); } catch (e) { body = e.name; }
    // pixel check on a 2D copy of the canvas (render is synchronous; readback right after draw)
    player.setFrame(Math.floor(bundle.n_frames / 2));
    const c2 = document.createElement("canvas");
    c2.width = canvas.width; c2.height = canvas.height;
    const ctx = c2.getContext("2d");
    ctx.drawImage(canvas, 0, 0);
    const d = ctx.getImageData(0, 0, c2.width, c2.height).data;
    const bg = [d[0], d[1], d[2]];
    let diff = 0;
    for (let i = 0; i < d.length; i += 4) {
      if (Math.abs(d[i] - bg[0]) + Math.abs(d[i + 1] - bg[1]) + Math.abs(d[i + 2] - bg[2]) > 12) diff++;
    }
    // context-less canvas
    const dead = document.createElement("canvas");
    dead.getContext = () => null;
    let unavailable = "";
    try { createPlayer(dead); } catch (e) { unavailable = e.name; }
    return { n: meshes.length, geoms: bundle.geoms.length, changed, restored, beforeColor, failColor, muscleColor, body,
      frac: diff / (d.length / 4), unavailable, instanceOK: unavailable === window.api.PlayerUnavailableError.name };
  }, scene);

  const nav = await page.evaluate(async (json) => {
    const { createPlayer, parseScene, attachNavigation } = window.api;
    const player = createPlayer(document.getElementById("c"), { quality: "preview" });
    player.load(parseScene(json));
    const navigation = attachNavigation(player, { cube: document.getElementById("cube"), toolbar: document.getElementById("toolbar") });
    const faces = [...document.querySelectorAll("#cube [data-view]")].map((e) => e.dataset.view);
    const buttons = document.querySelectorAll("#toolbar button").length;
    document.querySelector('#cube [data-view="right"]').click();
    await new Promise((r) => setTimeout(r, 20));
    await navigation.settled();
    const cam = player.three.camera;
    const target = navigation.target;
    const rightX = cam.position.x - target.x;
    const dirBefore = cam.position.clone().sub(target).normalize();
    navigation.setProjection("orthographic");
    const ortho = player.three.camera;
    const dirAfter = ortho.position.clone().sub(target).normalize();
    const kept = dirBefore.distanceTo(dirAfter);
    navigation.setProjection("perspective");
    const back = player.three.camera.isPerspectiveCamera;
    await navigation.goView("top");
    const topY = player.three.camera.position.y - target.y;
    await navigation.goView("front");
    const frontZ = player.three.camera.position.z - target.z;
    const midSamples = [];
    const p = navigation.goView("back");
    for (let i = 0; i < 6; i++) {
      await new Promise((r) => setTimeout(r, 40));
      midSamples.push(player.three.camera.position.clone().sub(target).length());
    }
    await p;
    const backZ = player.three.camera.position.z - target.z;
    const distSpread = Math.max(...midSamples) - Math.min(...midSamples);
    navigation.fit();
    const cubeT = document.querySelector("#cube .cube").style.transform;
    return { faces, buttons, rightX, isOrtho: ortho.isOrthographicCamera, kept, back, topY, frontZ, backZ, distSpread, cubeT };
  }, scene);
  assert.equal(nav.faces.length, 6, "six cube faces");
  assert.ok(nav.buttons >= 5, "toolbar buttons");
  assert.ok(nav.rightX < -0.5, `right view puts the camera on the -X side (${nav.rightX})`);
  assert.ok(nav.isOrtho && nav.kept < 1e-6, "orthographic keeps the view direction");
  assert.ok(nav.back, "back to perspective");
  assert.ok(nav.topY > 0.5, "top view");
  assert.ok(nav.frontZ > 0.5 && nav.backZ < -0.5, `back view after front (${nav.frontZ}, ${nav.backZ})`);
  assert.ok(nav.distSpread < 1e-6, `distance constant during front->back (${nav.distSpread})`);
  assert.match(nav.cubeT, /^matrix3d\(/, "cube is synced");
  console.log("navigation smoke OK", JSON.stringify(nav));

  const cleared = await page.evaluate(async (json) => {
    const { createPlayer, parseScene } = window.api;
    const player = createPlayer(document.getElementById("c"), { quality: "preview" });
    player.load(parseScene(json));
    const before = []; player.three.scene.traverse((o) => { if (o.isMesh) before.push(o); });
    player.clear();
    const after = []; player.three.scene.traverse((o) => { if (o.isMesh) after.push(o); });
    return { before: before.length, after: after.length, bounds: player.bounds() };
  }, scene);
  assert.ok(cleared.before > 0 && cleared.after === 0 && cleared.bounds === null, `clear() removes the meshes ${JSON.stringify(cleared)}`);

  const prev = await page.evaluate(async (json) => {
    const { createPlayer, parseScene } = window.api;
    const player = createPlayer(document.getElementById("c"), { quality: "preview" });
    player.load(parseScene(json));
    player.setFrame(60);
    const tibia = () => { let m; player.three.scene.traverse((o) => { if (o.isMesh && o.userData.segment === "tibia.L") m = o; }); return m; };
    const snap = () => { const m = tibia(); return { p: m.position.toArray(), q: m.quaternion.toArray(), mat: m.material.uuid, kids: m.children.length, dashed: m.children.some((c) => c.material?.isLineDashedMaterial) }; };
    const exact = snap();
    const flagBefore = player.preview;
    player.setPreview({ "knee_flex.L": 80 });
    const approx = snap();
    const flagOn = player.preview;
    const color = tibia().material.color.getHex();
    let threw = "";
    try { player.setPreview({ nope: 1 }); } catch (e) { threw = String(e.message); }
    const stillOn = player.preview;
    player.setFrame(61);
    const moved = snap();
    player.setFrame(60);
    player.setPreview(null);
    const back = snap();
    return { exact, approx, flagBefore, flagOn, color, threw, stillOn, moved, back, flagOff: player.preview };
  }, scene);
  assert.equal(prev.flagBefore, false);
  assert.ok(prev.flagOn && prev.stillOn, "preview flag");
  assert.notDeepEqual(prev.approx.p, prev.exact.p, "knee override moves the tibia");
  assert.notEqual(prev.approx.mat, prev.exact.mat, "preview material differs");
  assert.ok(prev.approx.dashed && prev.exact.kids === 0, "dashed outline only in preview");
  assert.match(prev.threw, /nope/);
  assert.notDeepEqual(prev.moved.p, prev.approx.p, "preview follows the frame");
  assert.deepEqual(prev.back, prev.exact, "setPreview(null) restores the exact frame");
  assert.equal(prev.flagOff, false);
  console.log("preview smoke OK");

  assert.deepEqual(errors, [], "page errors");
  assert.equal(res.n, res.geoms, "one mesh per geom");
  assert.ok(res.frac > 0.02, `non-background pixels ${res.frac}`);
  assert.ok(res.changed && res.failColor !== res.beforeColor, "highlight changes the material");
  assert.ok(res.restored, "highlight(null) restores the material");
  assert.notEqual(res.muscleColor, res.beforeColor, "muscles tint the segment");
  assert.equal(res.body, "NotAvailableError");
  assert.equal(res.unavailable, "PlayerUnavailableError");
  console.log("render smoke OK", JSON.stringify(res));
} catch (e) {
  failed = true;
  console.error(e);
} finally {
  await browser.close();
  server.close();
}
process.exit(failed ? 1 : 0);

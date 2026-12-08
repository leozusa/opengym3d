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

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

  // ---- flexible lines and their anchors ----
  const lined = structuredClone(scene);
  const still = (a, b) => Array.from({ length: scene.n_frames }, (_, i) => [[a[0], a[1], a[2] + i * 0.001], b]);
  lined.lines = [
    { prop: "cable", name: "line", kind: "cable", radius: 0.003, anchor: "pulley", points: still([0, -0.4, 0.5], [0, -0.4, 2]) },
    { prop: "band", name: "line", kind: "band", radius: 0.008, anchor: "feet", points: still([0.2, 0, 1], [0.1, 0, 0]) },
  ];
  const drawn = await page.evaluate(async (json) => {
    const { createPlayer, parseScene } = window.api;
    const player = createPlayer(document.getElementById("c"), { quality: "preview" });
    player.load(parseScene(json));
    const find = () => { const out = {}; player.three.scene.traverse((o) => { if (o.name.startsWith("line:")) out[o.name] = { y: o.position.y, len: o.scale.y }; }); return out; };
    const first = find();
    player.setFrame(100);
    const later = find();
    const top = player.bounds().max.y;
    player.clear();
    return { first, later, top, left: Object.keys(find()).length };
  }, lined);
  assert.deepEqual(Object.keys(drawn.first).sort(), ["line:band.line", "line:cable.line", "line:cable.line:anchor"]);
  assert.ok(Math.abs(drawn.first["line:cable.line"].len - 1.5) < 1e-6 && Math.abs(drawn.later["line:cable.line"].len - 1.4) < 1e-6, "the cable follows the hands");
  assert.ok(Math.abs(drawn.later["line:cable.line:anchor"].y - 2) < 1e-6 && drawn.top >= 2, "the pulley is drawn and framed");
  assert.equal(drawn.left, 0, "clear() removes the lines");
  console.log("lines smoke OK");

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

  // ---- hands: drawn from the bundle, restyled without another bundle, tinted by role ----
  const mixed = JSON.parse(readFileSync(path.join(root, "test/fixtures/example_mixed_grip_deadlift.male.scene.json"), "utf8"));
  const handsSeen = await page.evaluate(async ([json, plain]) => {
    const { createPlayer, parseScene } = window.api;
    const player = createPlayer(document.getElementById("c"), { quality: "preview" });
    const bundle = parseScene(json);
    const hands = () => { const out = []; player.three.scene.traverse((o) => { if (o.isMesh && o.name.startsWith("hand:") && o.parent.visible) out.push(o); }); return out; };
    const names = () => hands().map((m) => m.name).sort();
    const capsules = () => { const out = []; player.three.scene.traverse((o) => { if (o.isMesh && o.userData.geom && /^hand\./.test(o.userData.segment)) out.push(o.visible); }); return out; };
    player.load(parseScene(plain));
    const old = { hands: hands().length, capsules: capsules(), styles: player.gripStyles(), style: player.gripStyle };
    player.setGripStyle("hook"); // nothing to restyle, nothing breaks
    player.load(bundle);
    player.setFrame(70);
    const first = { names: names(), capsules: capsules(), style: player.gripStyle, styles: player.gripStyles() };
    // the palms of a mixed grip face opposite ways
    const palmZ = ["L", "R"].map((s) => {
      const m = hands().find((x) => x.name === `hand:${s}:palm`);
      m.updateWorldMatrix(true, false);
      const n = bundle.hands.shape[s].palm;
      return new m.position.constructor(n[0], n[2], -n[1]).transformDirection(m.matrixWorld).z;
    });
    const thumb = () => hands().find((m) => m.name === "hand:L:thumb").geometry.uuid;
    const full = thumb();
    player.setGripStyle("hook");
    const hook = { style: player.gripStyle, other: thumb() !== full };
    player.setGripStyle({ R: "straps" });
    const one = { style: player.gripStyle, names: names(), back: thumb() === full };
    let threw = "";
    try { player.setGripStyle("fingertips"); } catch (e) { threw = String(e.message); }
    player.setGripStyle(null);
    const reset = player.gripStyle;
    // the hands follow an approximate pose
    const at = () => { const m = hands().find((x) => x.name === "hand:L:palm"); m.updateWorldMatrix(true, false); return m.matrixWorld.elements.slice(12, 15); };
    const p0 = at();
    player.setPreview({ "elbow_flex.L": 60 });
    const moved = at(), outlined = hands().every((m) => m.children.some((c) => c.name === "preview-outline"));
    player.setPreview(null);
    const p1 = at(), clean = hands().every((m) => m.children.length === 0);
    player.highlight({ segments: ["hand.L"], status: "FAIL" });
    const lit = new Set(hands().filter((m) => m.name.startsWith("hand:L")).map((m) => m.material.uuid)).size;
    player.highlight(null);
    player.setMuscles(true);
    const colour = (seg) => { let c; player.three.scene.traverse((o) => { if (o.isMesh && o.userData.segment === seg && o.userData.geom) c = o.material.color.getHex(); }); return c; };
    player.setFrame(30);
    const roles = { L: colour("ulna.L"), R: colour("ulna.R"), humerus: colour("humerus.L") };
    player.setPreview({ "knee_flex.L": 80 });
    roles.preview = colour("humerus.L") === colour("tibia.L") && colour("humerus.L") !== roles.humerus;
    player.setPreview(null);
    roles.back = colour("humerus.L") === roles.humerus;
    player.clear();
    return { old, first, palmZ, hook, one, threw, reset, p0, moved, p1, outlined, clean, lit, roles, left: hands().length };
  }, [mixed, scene]);
  assert.deepEqual(handsSeen.old, { hands: 0, capsules: [true, true], styles: [], style: { L: null, R: null } }, "a bundle without hands is drawn as before");
  assert.deepEqual(handsSeen.first.names, ["L", "R"].flatMap((s) => [`hand:${s}:finger`, `hand:${s}:palm`, `hand:${s}:thumb`]));
  assert.deepEqual(handsSeen.first.capsules, [false, false], "the drawn hand takes the capsule's place");
  assert.deepEqual(handsSeen.first.style, { L: "full", R: "full" });
  assert.deepEqual(handsSeen.first.styles, ["full", "hook", "thumbless", "straps"]);
  assert.ok(handsSeen.palmZ[0] < -0.7 && handsSeen.palmZ[1] > 0.7, `one palm back, one palm forward ${handsSeen.palmZ}`);
  assert.deepEqual(handsSeen.hook, { style: { L: "hook", R: "hook" }, other: true });
  assert.deepEqual(handsSeen.one.style, { L: "full", R: "straps" });
  assert.ok(handsSeen.one.back && handsSeen.one.names.includes("hand:R:strap") && !handsSeen.one.names.includes("hand:L:strap"), "one hand at a time");
  assert.match(handsSeen.threw, /fingertips/);
  assert.deepEqual(handsSeen.reset, { L: "full", R: "full" });
  assert.notDeepEqual(handsSeen.moved, handsSeen.p0, "the hand follows a preview");
  assert.deepEqual(handsSeen.p1, handsSeen.p0);
  assert.ok(handsSeen.roles.preview && handsSeen.roles.back, "a preview keeps its own colour over the muscles");
  assert.ok(handsSeen.outlined && handsSeen.clean, "outlined only in a preview");
  assert.equal(handsSeen.lit, 1, "a highlighted hand has one colour");
  assert.ok(handsSeen.roles.L === handsSeen.roles.humerus && handsSeen.roles.R !== handsSeen.roles.L, `the brachioradialis leads on one side and assists on the other ${JSON.stringify(handsSeen.roles)}`);
  assert.equal(handsSeen.left, 0, "clear() removes the hands");
  console.log("hands smoke OK");

  // ---- feet: drawn in place of the capsules, on the floor, tinted by body, bent with the toes ----
  const bent = { ...scene, feet: mixed.feet }; // the same man, so the same feet
  const feetSeen = await page.evaluate(async ([flat, bent, plain]) => {
    const { createPlayer, parseScene } = window.api;
    const player = createPlayer(document.getElementById("c"), { quality: "preview" });
    const all = (test) => { const out = []; player.three.scene.traverse((o) => { if (o.isMesh && test(o)) out.push(o); }); return out; };
    const feet = () => all((o) => o.name.startsWith("foot:"));
    const get = (name) => feet().find((m) => m.name === name);
    const capsules = () => all((o) => o.userData.geom && /^(calcaneus|toes)\./.test(o.userData.segment)).map((o) => o.visible);
    const lowest = (m) => {
      m.updateWorldMatrix(true, false);
      const p = m.geometry.getAttribute("position"), v = new m.position.constructor();
      let y = Infinity;
      for (let i = 0; i < p.count; i++) y = Math.min(y, v.fromBufferAttribute(p, i).applyMatrix4(m.matrixWorld).y);
      return y;
    };
    /** Lowest and highest, over the motion, of the lowest point of some meshes. */
    const ground = (names) => {
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < player.bundle.n_frames; i += 10) {
        player.setFrame(i);
        for (const s of ["L", "R"]) { const y = Math.min(...names.map((n) => lowest(get(`foot:${s}:${n}`)))); lo = Math.min(lo, y); hi = Math.max(hi, y); }
      }
      return [lo, hi];
    };
    player.load(parseScene(plain));
    const old = { feet: feet().length, capsules: capsules() };
    player.load(parseScene(bent));
    const tips = ground(["hindfoot", "toes"]);
    player.load(parseScene(flat));
    const names = feet().map((m) => m.name).sort(), hidden = capsules();
    const sole = ground(["hindfoot"]);
    player.setFrame(60);
    const mat = (n) => get(n).material.uuid;
    const own = mat("foot:L:hindfoot");
    player.highlight({ segments: ["calcaneus.L"], status: "FAIL" });
    const lit = { foot: mat("foot:L:hindfoot") !== own, toes: mat("foot:L:toes") === mat("foot:R:toes"), other: mat("foot:R:hindfoot") === own };
    player.highlight({ segments: ["tibia.L"], status: "WARN" });
    const shin = all((o) => o.userData.geom && o.userData.segment === "tibia.L")[0];
    const leg = mat("foot:L:shank") === shin.material.uuid && mat("foot:L:shank") !== own;
    player.highlight(null);
    const at = (n) => { const m = get(n); m.updateWorldMatrix(true, false); return m.matrixWorld.elements.slice(); };
    const p0 = at("foot:L:toes");
    player.setPreview({ "ankle_dorsi.L": -20 });
    const violet = feet().every((m) => m.material.uuid === shin.material.uuid && m.children.some((c) => c.name === "preview-outline"));
    const moved = at("foot:L:toes");
    player.setPreview(null);
    const p1 = at("foot:L:toes"), clean = feet().every((m) => m.children.length === 0);
    player.clear();
    return { old, tips, names, hidden, sole, lit, leg, p0, p1, moved, violet, clean, left: feet().length };
  }, [mixed, bent, scene]);
  assert.deepEqual(feetSeen.old, { feet: 0, capsules: [true, true, true, true] }, "a bundle without feet is drawn as before");
  assert.deepEqual(feetSeen.names, ["L", "R"].flatMap((s) => ["hindfoot", "shank", "toes"].map((n) => `foot:${s}:${n}`)));
  assert.deepEqual(feetSeen.hidden, [false, false, false, false], "the drawn foot takes the capsules' place");
  assert.ok(feetSeen.sole.every((y) => Math.abs(y) < 0.002), `flat feet stand on the floor on every frame ${feetSeen.sole}`);
  assert.ok(feetSeen.tips.every((y) => Math.abs(y) < 0.002), `and so do the ends of bent toes ${feetSeen.tips}`);
  assert.deepEqual(feetSeen.lit, { foot: true, toes: true, other: true }, "a highlight stays on its segment");
  assert.ok(feetSeen.leg, "the drawn ankle is tinted with its leg");
  assert.ok(feetSeen.violet && feetSeen.clean, "violet and outlined only in a preview");
  assert.notDeepEqual(feetSeen.moved, feetSeen.p0, "the foot follows a preview");
  assert.deepEqual(feetSeen.p1, feetSeen.p0);
  assert.equal(feetSeen.left, 0, "clear() removes the feet");
  console.log("feet smoke OK", JSON.stringify({ sole_mm: feetSeen.sole.map((y) => 1000 * y), tips_mm: feetSeen.tips.map((y) => 1000 * y) }));

  // ---- joint editor: clicks on nodes, cycling, rings, drag ----
  await page.evaluate((json) => {
    const { createPlayer, parseScene, attachJointEditor } = window.api;
    const canvas = document.createElement("canvas");
    canvas.id = "ed";
    canvas.width = 640; canvas.height = 400;
    canvas.style.cssText = "position:fixed;left:0;top:0;z-index:50;width:640px;height:400px";
    document.body.appendChild(canvas);
    const player = createPlayer(canvas, { quality: "preview" });
    player.load(parseScene(json));
    player.setFrame(70); // a hold
    const events = [], changes = [];
    let sens = 1;
    const editor = attachJointEditor(player, {
      sensitivity: () => sens, labels: {},
      canEdit: () => window.ed.allow !== false,
      onChange: (e) => changes.push(e), onSelect: (e) => events.push(e),
    });
    Object.assign(window, { ed: { player, editor, events, changes, setSens: (v) => { sens = v; } } });
  }, scene);
  const nodePx = (group) => page.evaluate((g) => {
    const { player } = window.ed;
    player.render();
    let m; player.three.scene.traverse((o) => { if (o.name === `joint-node:${g}`) m = o; });
    const v = m.position.clone().project(player.three.camera);
    const r = player.canvas.getBoundingClientRect();
    return { x: r.left + (v.x + 1) / 2 * r.width, y: r.top + (1 - v.y) / 2 * r.height };
  }, group);
  const handlePx = () => page.evaluate(() => {
    const { player } = window.ed;
    let h; player.three.scene.traverse((o) => { if (o.name === "ring-handle") h = o; });
    const p = h.getWorldPosition(new h.position.constructor());
    const v = p.project(player.three.camera);
    const r = player.canvas.getBoundingClientRect();
    return { x: r.left + (v.x + 1) / 2 * r.width, y: r.top + (1 - v.y) / 2 * r.height };
  });
  const sel = () => page.evaluate(() => ({ g: window.ed.editor.group, d: window.ed.editor.dof, n: window.ed.events.length }));
  const click = async (group) => { const p = await nodePx(group); await page.mouse.click(p.x, p.y); };
  await click("knee.L");
  assert.deepEqual(await sel(), { g: "knee.L", d: "knee_flex.L", n: 1 }, "knee node selects knee.L");
  await click("knee.L");
  assert.equal((await sel()).d, "knee_flex.L", "a single-DOF joint stays on its DOF");
  await click("hip.L");
  assert.equal((await sel()).d, "hip_flex.L");
  await click("hip.L");
  assert.equal((await sel()).d, "hip_add.L", "clicking the hip twice selects hip_add.L");
  const ringInfo = await page.evaluate(() => {
    const { player, editor } = window.ed;
    const names = []; player.three.scene.traverse((o) => { if (o.name.startsWith("ring-")) names.push(o.name); });
    return { names, enabled: editor.enabled };
  });
  for (const n of ["ring-fan", "ring-range", "ring-tick", "ring-handle"]) assert.ok(ringInfo.names.includes(n), `ring part ${n}`);
  assert.ok(ringInfo.enabled, "frame 70 is a keypose");
  // the handle sits at the current value: drag it and compare the value to the ring angle
  await click("elbow.L");
  const centerPx = () => page.evaluate(() => {
    const { player } = window.ed;
    let g; player.three.scene.traverse((o) => { if (o.name === "joint-ring") g = o; });
    const v = g.position.clone().project(player.three.camera);
    const r = player.canvas.getBoundingClientRect();
    return { x: r.left + (v.x + 1) / 2 * r.width, y: r.top + (1 - v.y) / 2 * r.height };
  });
  // dragging the handle around the ring: the value turns with the pointer, whichever way the ring faces
  const results = [];
  const handleAngle = async () => { const c = await centerPx(), h = await handlePx(); return (Math.atan2(h.y - c.y, h.x - c.x) * 180) / Math.PI; };
  const wrap = (d) => ((d + 540) % 360) - 180;
  for (const turn of [20, -20]) {
    const c = await centerPx(), h0 = await handlePx();
    const v0 = await page.evaluate(() => window.ed.editor.overrides["elbow_flex.L"] ?? 94.9152 /* the recorded angle on frame 70 */);
    const a0 = await handleAngle();
    const ang = (turn * Math.PI) / 180; // screen coordinates run down: positive is clockwise on screen
    const dx = h0.x - c.x, dy = h0.y - c.y;
    const target = { x: c.x + dx * Math.cos(ang) - dy * Math.sin(ang), y: c.y + dx * Math.sin(ang) + dy * Math.cos(ang) };
    await page.mouse.move(h0.x, h0.y);
    await page.mouse.down();
    for (let i = 1; i <= 6; i++) await page.mouse.move(h0.x + (target.x - h0.x) * i / 6, h0.y + (target.y - h0.y) * i / 6);
    await page.mouse.up();
    const v1 = await page.evaluate(() => window.ed.editor.overrides["elbow_flex.L"]);
    results.push({ turn, dValue: v1 - v0, dHandle: wrap((await handleAngle()) - a0) });
  }
  for (const r of results) {
    assert.ok(Math.abs(Math.abs(r.dValue) - 20) < 6, `value follows the pointer by about 20 degrees ${JSON.stringify(results)}`);
    assert.ok(Math.sign(r.dHandle) === Math.sign(r.turn) && Math.abs(r.dHandle) > 8, `handle turns the way the pointer does ${JSON.stringify(results)}`);
  }
  assert.ok(Math.sign(results[0].dValue) === -Math.sign(results[1].dValue), "opposite turns, opposite changes");
  const dragged = await page.evaluate(() => {
    const { player, editor, changes } = window.ed;
    return { n: changes.length, last: changes[changes.length - 1], preview: player.preview, keys: Object.keys(editor.overrides) };
  });
  assert.ok(dragged.n > 0 && dragged.keys.includes("elbow_flex.L") && dragged.preview, `drag edits the DOF ${JSON.stringify(dragged)}`);
  assert.ok(dragged.last.value >= -5 && dragged.last.value <= 150, "inside the range");
  // a half-sensitivity step of the arrow keys moves half as far
  const stepOf = async (s) => {
    await page.evaluate((v) => window.ed.setSens(v), s);
    const a = await page.evaluate(() => window.ed.editor.overrides["elbow_flex.L"]);
    await page.keyboard.press("ArrowUp");
    const b = await page.evaluate(() => window.ed.editor.overrides["elbow_flex.L"]);
    return b - a;
  };
  const full = await stepOf(1), half = await stepOf(0.5);
  assert.ok(Math.abs(full - 1) < 1e-6 && Math.abs(half - 0.5) < 1e-6, `arrow steps ${full}, ${half}`);
  // off a keypose the edit is refused and the edits are dropped on leaving the pose
  const off = await page.evaluate(() => {
    const { player, editor } = window.ed;
    player.setFrame(30);
    const dropped = Object.keys(editor.overrides).length === 0 && !player.preview;
    const en = editor.enabled;
    editor.nudge(5);
    return { dropped, en, after: Object.keys(editor.overrides).length };
  });
  assert.deepEqual(off, { dropped: true, en: false, after: 0 }, "no edits off a keypose");
  // the host can veto editing (playing, an old version): the keypose alone is not enough
  const vetoed = await page.evaluate(() => {
    const { player, editor } = window.ed;
    player.setFrame(70);
    window.ed.allow = false;
    const en = editor.enabled;
    editor.nudge(5);
    const n = Object.keys(editor.overrides).length;
    window.ed.allow = true;
    return { en, n, back: editor.enabled };
  });
  assert.deepEqual(vetoed, { en: false, n: 0, back: true }, "canEdit vetoes edits");
  // the wrist: the forearm's turn, flexion and deviation, all three at the wrist
  await page.evaluate((json) => {
    const { player } = window.ed;
    player.load(window.api.parseScene(json));
    player.setFrame(70);
    player.three.camera.position.set(0.9, 0.6, 1.2);
    player.three.camera.lookAt(0.3, 0.3, 0.3);
    player.three.camera.updateMatrixWorld(true);
  }, mixed);
  const wrist = [];
  for (let i = 0; i < 4; i++) {
    await click("wrist.L");
    wrist.push(await page.evaluate(() => {
      const { player, editor } = window.ed;
      let node, ring; player.three.scene.traverse((o) => { if (o.name === "joint-node:wrist.L") node = o; if (o.name === "joint-ring") ring = o; });
      editor.nudge(3);
      return { dof: editor.dof, gap: ring.position.distanceTo(node.position), edits: Object.keys(editor.overrides).length, preview: player.preview };
    }));
  }
  assert.deepEqual(wrist.map((w) => w.dof), ["forearm_pro.L", "wrist_flex.L", "wrist_dev.L", "forearm_pro.L"], "the wrist cycles through its three DOFs");
  assert.ok(wrist.every((w) => w.gap < 1e-6 && w.preview), `the rings are drawn at the wrist ${JSON.stringify(wrist)}`);
  assert.equal(wrist[2].edits, 3, "each of the three can be edited");
  console.log("wrist smoke OK");

  // the ankle's node is still there to click on the drawn foot, and turns it
  const footAt = () => page.evaluate(() => { let m; window.ed.player.three.scene.traverse((o) => { if (o.name === "foot:L:hindfoot") m = o; }); m.updateWorldMatrix(true, false); return m.matrixWorld.elements.slice(); });
  const still0 = await footAt();
  await click("ankle.L");
  const ankleDof = await page.evaluate(() => { window.ed.editor.nudge(-8); return window.ed.editor.dof; });
  assert.equal(ankleDof, "ankle_dorsi.L");
  assert.notDeepEqual(await footAt(), still0, "the ankle's ring turns the drawn foot");

  // clearing the scene takes the joint nodes and the ring with it
  const clearedNodes = await page.evaluate(() => {
    const { player } = window.ed;
    player.clear();
    const names = []; player.three.scene.traverse((o) => { if (o.name.startsWith("joint-node:") || o.name.startsWith("ring-")) names.push(o.name); });
    return names;
  });
  assert.deepEqual(clearedNodes, [], "no joint nodes or ring left after clear()");
  await page.evaluate(() => { window.ed.editor.select(null); window.ed.editor.dispose(); });
  console.log("joint editor smoke OK", JSON.stringify({ dragged: dragged.last.value }));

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

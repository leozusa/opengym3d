import { build } from "esbuild";

await build({
  entryPoints: ["src/index.ts"],
  outfile: "dist/titere-player.js",
  bundle: true,
  format: "esm",
  target: "es2022",
  external: ["three"],
  // Bundle the orbit controls (esbuild would otherwise treat three/addons/* as external).
  alias: { "three/addons": "./node_modules/three/examples/jsm" },
  sourcemap: false,
  logLevel: "info",
});

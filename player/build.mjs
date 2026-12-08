import { build } from "esbuild";

await build({
  entryPoints: ["src/index.ts"],
  outfile: "dist/titere-player.js",
  bundle: true,
  format: "esm",
  target: "es2022",
  external: ["three", "three/addons/*"],
  sourcemap: false,
  logLevel: "info",
});

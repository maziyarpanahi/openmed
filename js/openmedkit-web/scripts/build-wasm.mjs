#!/usr/bin/env node
// Build the wasm core (native/crates/openmed-wasm) into dist/ with a pinned
// wasm-pack, so the npm package ships the .wasm binary and its loader glue.
//
//   node scripts/build-wasm.mjs
//
// The crate itself is owned by the wasm-core issue; this script only wires the
// pinned build into the package directory and fails closed when the crate is
// not present, so a release can never ship without the wasm core.
import { existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const PACKAGE_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const CRATE_DIR = resolve(PACKAGE_DIR, "..", "..", "native", "crates", "openmed-wasm");
const WASM_PACK_VERSION = "0.13.1";

export function buildWasm({ packageDir = PACKAGE_DIR, crateDir = CRATE_DIR } = {}) {
  if (!existsSync(join(crateDir, "Cargo.toml"))) {
    console.error(
      `build-wasm: wasm core crate is missing at ${crateDir}; ` +
        "the wasm core must land before the npm package can ship it",
    );
    process.exit(1);
  }
  const outDir = join(packageDir, "dist");
  execFileSync(
    "npx",
    [
      "--yes",
      `wasm-pack@${WASM_PACK_VERSION}`,
      "build",
      "--target",
      "web",
      "--out-dir",
      outDir,
      crateDir,
    ],
    { stdio: "inherit" },
  );
  return outDir;
}

const isMain = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  buildWasm();
}

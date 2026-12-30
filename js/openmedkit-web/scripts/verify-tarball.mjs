#!/usr/bin/env node
// Verify that the packed `openmed` npm tarball ships the wasm core and its
// loader module, that the license and type declarations are still packed, and
// that the wasm binary actually compiles in Node. Records the wasm sha256
// digest so the release workflow can attach it to the release artifact.
//
//   node scripts/verify-tarball.mjs                       # packs and checks
//   node scripts/verify-tarball.mjs --tarball openmed-x.tgz  # checks an existing tarball
//   node scripts/verify-tarball.mjs --digest-out digest.txt  # also write the digest
//
// Exits 1 when the tarball lacks the wasm core or its loader (fail closed).
// Runs fully offline; the wasm smoke test compiles the binary locally with the
// Node WebAssembly engine and never instantiates it against a network.
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import {
  appendFileSync,
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_PACKAGE_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "..");

function fail(message) {
  console.error(`verify-tarball: ${message}`);
  process.exit(1);
}

function parseArgs(argv) {
  const args = { packageDir: DEFAULT_PACKAGE_DIR, tarball: null, digestOut: null };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--tarball") {
      args.tarball = argv[++i];
    } else if (arg === "--package-dir") {
      args.packageDir = resolve(argv[++i]);
    } else if (arg === "--digest-out") {
      args.digestOut = resolve(argv[++i]);
    } else {
      fail(`unknown argument: ${arg}`);
    }
  }
  return args;
}

function packTarball(packageDir, workDir) {
  const manifest = execFileSync(
    "npm",
    ["pack", "--json", "--ignore-scripts", "--pack-destination", workDir],
    { cwd: packageDir, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 },
  );
  const entries = JSON.parse(manifest);
  const filename = entries[0]?.filename;
  if (!filename) {
    fail("npm pack --json did not report a tarball filename");
  }
  return join(workDir, filename);
}

function listTarball(tarball) {
  const listing = execFileSync("tar", ["-tzf", tarball], { encoding: "utf8" });
  return listing.split("\n").filter(Boolean);
}

function extractTarball(tarball, destDir) {
  execFileSync("tar", ["-xzf", tarball, "-C", destDir]);
}

export async function verifyTarball({ tarball, packageDir, digestOut }) {
  const workDir = mkdtempSync(join(tmpdir(), "openmed-verify-"));
  try {
    const packed = tarball ?? packTarball(packageDir, workDir);
    if (!existsSync(packed)) {
      fail(`tarball not found: ${packed}`);
    }
    const files = listTarball(packed);
    const packedFiles = files.filter((entry) => entry.startsWith("package/"));
    const names = new Set(packedFiles.map((entry) => entry.slice("package/".length)));

    // Retain the existing license and types checks.
    const license = [...names].find((name) => /^LICEN[CS]E/i.test(basename(name)));
    if (!license) {
      fail("packed tarball is missing the LICENSE file");
    }
    if (!names.has("dist/index.d.ts")) {
      fail("packed tarball is missing the type declarations (dist/index.d.ts)");
    }

    // The wasm core and its loader module must both be packed.
    const wasmFiles = [...names]
      .filter((name) => name.startsWith("dist/") && name.endsWith(".wasm"))
      .sort();
    if (wasmFiles.length === 0) {
      fail("packed tarball is missing the wasm core (no dist/*.wasm file)");
    }
    const wasmName = wasmFiles[0];
    const wasmBasename = basename(wasmName);

    const loader = [...names].find(
      (name) =>
        name.startsWith("dist/") &&
        name.endsWith(".js") &&
        !name.endsWith(".map"),
    );
    if (!loader) {
      fail("packed tarball is missing the loader module (no dist/*.js entry)");
    }

    const extractDir = join(workDir, "extracted");
    execFileSync("mkdir", ["-p", extractDir]);
    extractTarball(packed, extractDir);
    const packageRoot = join(extractDir, "package");

    // The loader (or another dist module) must reference the wasm binary.
    const jsModules = [...names].filter(
      (name) => name.startsWith("dist/") && name.endsWith(".js"),
    );
    const referencesWasm = jsModules.some((name) =>
      readFileSync(join(packageRoot, name), "utf8").includes(wasmBasename),
    );
    if (!referencesWasm) {
      fail(`no packed dist module references the wasm core ${wasmBasename}`);
    }

    // Node smoke test: the packed wasm must compile with the local engine.
    const wasmBytes = readFileSync(join(packageRoot, wasmName));
    try {
      await WebAssembly.compile(wasmBytes);
    } catch (error) {
      fail(`packed wasm core ${wasmName} does not compile in Node: ${error.message}`);
    }

    const digest = createHash("sha256").update(wasmBytes).digest("hex");
    console.log(`wasm_sha256=${digest}`);
    console.log(`wasm_file=${wasmName}`);
    if (digestOut) {
      writeFileSync(digestOut, `${digest}  ${wasmBasename}\n`, "utf8");
    }
    if (process.env.GITHUB_OUTPUT) {
      appendFileSync(process.env.GITHUB_OUTPUT, `wasm_sha256=${digest}\n`, "utf8");
    }
    return { digest, wasmFile: wasmName };
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  await verifyTarball(args);
}

const isMain = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((error) => {
    fail(error instanceof Error ? error.message : String(error));
  });
}

"""Regression tests for shipping the wasm core inside the published npm package.

Covers the release-check wiring in ``.github/workflows/publish.yml`` and the
offline behavior of ``js/openmedkit-web/scripts/verify-tarball.mjs`` using
synthetic fixtures (a minimal valid wasm binary), including negative controls.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
PUBLISH_WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"
WEB_PACKAGE = ROOT / "js" / "openmedkit-web" / "package.json"
VERIFY_SCRIPT = ROOT / "js" / "openmedkit-web" / "scripts" / "verify-tarball.mjs"

# Minimal valid wasm module: magic + version, no sections. Compiles in Node.
SYNTHETIC_WASM = bytes([0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00])


def _load_workflow() -> dict[str, object]:
    return yaml.load(PUBLISH_WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _step_names(job: dict) -> list[str]:
    return [step.get("name", "") for step in job["steps"]]


def test_npm_verify_gates_wasm_tarball_before_pack_inspection():
    workflow = _load_workflow()
    content = PUBLISH_WORKFLOW.read_text(encoding="utf-8")
    npm_verify = workflow["jobs"]["npm-verify"]
    names = _step_names(npm_verify)

    build = names.index("Build, typecheck, and test npm package")
    wasm_build = names.index("Build wasm core")
    wasm_verify = names.index("Verify wasm core and loader are packed")
    digest_artifact = names.index("Record wasm digest as a release artifact")
    inspect = names.index("Inspect npm package tarball")

    assert build < wasm_build < wasm_verify < digest_artifact < inspect
    assert "node scripts/verify-tarball.mjs" in content
    assert "npm run build:wasm" in content
    assert "npm pack --dry-run" in content  # existing tarball inspection retained


def test_npm_publish_repeats_wasm_gate_before_upload():
    workflow = _load_workflow()
    npm_publish = workflow["jobs"]["npm-publish"]
    names = _step_names(npm_publish)

    build = names.index("Build npm distribution")
    wasm_build = names.index("Build wasm core")
    wasm_verify = names.index("Verify wasm core and loader are packed before publish")
    release_check = names.index("Check for an existing matching npm release")

    assert build < wasm_build < wasm_verify < release_check


def test_evidence_job_records_wasm_digest_in_release_artifact():
    workflow = _load_workflow()
    content = PUBLISH_WORKFLOW.read_text(encoding="utf-8")
    evidence = workflow["jobs"]["evidence"]
    names = _step_names(evidence)

    assert "Download npm wasm digest" in names
    assert "npm-wasm-digest/npm-wasm-digest.txt" in content
    attach = next(
        step for step in evidence["steps"] if step.get("name") == "Attach release evidence to the tagged GitHub release"
    )
    assert "steps.npm-wasm-digest.outcome == 'success'" in attach["if"]


def test_package_manifest_exposes_wasm_scripts():
    package = json.loads(WEB_PACKAGE.read_text(encoding="utf-8"))
    assert package["scripts"]["build:wasm"] == "node scripts/build-wasm.mjs"
    assert package["scripts"]["verify:tarball"] == "node scripts/verify-tarball.mjs"
    assert VERIFY_SCRIPT.is_file()


def _make_fixture_package(
    package_dir: Path, *, with_wasm: bool = True, loader_references_wasm: bool = True
) -> tuple[Path, bytes]:
    """Create a synthetic npm package and pack it; returns (tarball, wasm bytes)."""
    dist = package_dir / "dist"
    dist.mkdir(parents=True)
    package = {
        "name": "openmed-wasm-fixture",
        "version": "0.0.0",
        "license": "Apache-2.0",
        "files": ["dist"],
    }
    (package_dir / "package.json").write_text(json.dumps(package), encoding="utf-8")
    (package_dir / "LICENSE").write_text("synthetic fixture license\n", encoding="utf-8")
    (dist / "index.d.ts").write_text("export {};\n", encoding="utf-8")
    loader_body = (
        "export { default } from './core.wasm';\n"
        if loader_references_wasm
        else "export {};\n"
    )
    (dist / "index.js").write_text(loader_body, encoding="utf-8")
    wasm = b""
    if with_wasm:
        wasm = SYNTHETIC_WASM
        (dist / "core.wasm").write_bytes(wasm)
    result = subprocess.run(
        ["npm", "pack", "--json", "--ignore-scripts", "--pack-destination", str(package_dir)],
        cwd=package_dir,
        capture_output=True,
        text=True,
        env={"PATH": __import__("os").environ["PATH"], "npm_config_update_notifier": "false"},
    )
    assert result.returncode == 0, result.stderr
    tarball = package_dir / json.loads(result.stdout)[0]["filename"]
    return tarball, wasm


@pytest.mark.skipif(shutil.which("npm") is None, reason="npm is not installed")
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_verify_tarball_accepts_packed_wasm_and_reports_digest(tmp_path):
    package_dir = tmp_path / "pkg"
    tarball, wasm = _make_fixture_package(package_dir)
    digest_out = tmp_path / "digest.txt"

    result = subprocess.run(
        ["node", str(VERIFY_SCRIPT), "--tarball", str(tarball), "--digest-out", str(digest_out)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    expected = hashlib.sha256(wasm).hexdigest()
    assert f"wasm_sha256={expected}" in result.stdout
    assert expected in digest_out.read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("npm") is None, reason="npm is not installed")
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_verify_tarball_fails_closed_without_wasm(tmp_path):
    package_dir = tmp_path / "pkg"
    tarball, _ = _make_fixture_package(package_dir, with_wasm=False)

    result = subprocess.run(
        ["node", str(VERIFY_SCRIPT), "--tarball", str(tarball)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "wasm" in result.stderr


@pytest.mark.skipif(shutil.which("npm") is None, reason="npm is not installed")
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_verify_tarball_fails_when_loader_does_not_reference_wasm(tmp_path):
    package_dir = tmp_path / "pkg"
    tarball, _ = _make_fixture_package(package_dir, loader_references_wasm=False)

    result = subprocess.run(
        ["node", str(VERIFY_SCRIPT), "--tarball", str(tarball)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "wasm" in result.stderr

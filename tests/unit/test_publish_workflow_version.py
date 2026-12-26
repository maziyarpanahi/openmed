"""Release workflow regression tests."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
PUBLISH_WORKFLOW = ROOT / ".github" / "workflows" / "publish.yml"
PROVENANCE_WORKFLOW = ROOT / ".github" / "workflows" / "provenance.yml"
IMAGE_SBOM_WORKFLOW = ROOT / ".github" / "workflows" / "sbom-image.yml"
DOCKERIGNORE = ROOT / ".dockerignore"
ANDROID_PUBLISH_WORKFLOW = ROOT / ".github" / "workflows" / "android-publish.yml"
ANDROID_BUILD = ROOT / "android" / "openmedkit" / "build.gradle.kts"
ANDROID_README = ROOT / "android" / "README.md"
JITPACK_CONFIG = ROOT / "jitpack.yml"
ABOUT_FILE = ROOT / "openmed" / "__about__.py"
PYPROJECT = ROOT / "pyproject.toml"
WEB_PACKAGE = ROOT / "js" / "openmedkit-web" / "package.json"
WEB_PACKAGE_README = ROOT / "js" / "openmedkit-web" / "README.md"
REST_CLIENT_DIR = ROOT / "clients" / "typescript"
REST_CLIENT_PACKAGE = REST_CLIENT_DIR / "package.json"
REST_CLIENT_LOCK = REST_CLIENT_DIR / "package-lock.json"
REST_CLIENT_README = REST_CLIENT_DIR / "README.md"
REST_CLIENT_PACK_FILES = frozenset({"package.json", "README.md", "LICENSE"})
BRAND_CLAIMS = ROOT / "docs" / "brand" / "system" / "claims.yml"
SWIFT_GUIDE = ROOT / "docs" / "swift-openmedkit.md"
ANDROID_ONNX_GUIDE = ROOT / "docs" / "export-onnx-android.md"
SWIFT_PACKAGE = ROOT / "Package.swift"
SWIFT_WORKFLOW = ROOT / ".github" / "workflows" / "swift-test.yml"
PUBLIC_ONNX_MODEL = "OpenMed/OpenMed-PII-ClinicalE5-Small-33M-v1-onnx-android"
PUBLIC_TOKEN_CLASSIFIER = "dslim/bert-base-NER"
PUBLIC_CAUSAL_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def _load_workflow(path: Path) -> dict[str, object]:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _release_version() -> str:
    content = ABOUT_FILE.read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', content)
    assert match is not None
    return match.group(1)


def test_publish_workflow_reads_version_without_importing_openmed_package():
    """The publish job installs build tools before runtime deps.

    Reading the release version must not import ``openmed`` because the package
    root imports runtime modules that depend on installed project dependencies.
    """

    publish_workflow = PUBLISH_WORKFLOW.read_text(encoding="utf-8")
    provenance_workflow = PROVENANCE_WORKFLOW.read_text(encoding="utf-8")

    assert "from openmed import __version__" not in publish_workflow
    assert "from openmed import __version__" not in provenance_workflow
    assert "openmed/__about__.py" in provenance_workflow


def test_about_version_is_parseable_without_runtime_dependencies():
    content = ABOUT_FILE.read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', content)

    assert match is not None
    assert re.fullmatch(r"\d+\.\d+\.\d+", match.group(1))


@pytest.fixture
def release_preflight():
    spec = importlib.util.spec_from_file_location(
        "release_version_preflight", ROOT / "scripts/release/check_release_version.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "stale_path",
    [
        "packaging/standalone_manifest.py",
        "docs/rest-recipes.md",
        "examples/openhim-mediator/mediator-config.json",
        "docs/android-quickstart.md",
        "android/openmedkit/README.md",
        "android/openmedkit/src/main/kotlin/com/openmed/openmedkit/OpenMedKit.kt",
        "docs/index.zh.md",
        "docs/index.hi.md",
        "docs/feature-map.md",
        "js/openmedkit-web/package-lock.json",
        "clients/typescript/package.json",
        "clients/typescript/package-lock.json",
        "deploy/operator/deployment.yaml",
    ],
)
def test_release_preflight_rejects_stale_active_surfaces(
    release_preflight, monkeypatch, capsys, stale_path
):
    monkeypatch.setattr(sys, "argv", ["preflight", "--skip-origin-tag-check"])
    monkeypatch.setattr(release_preflight, "tag_exists_locally", lambda _tag: False)
    monkeypatch.setattr(
        release_preflight, "has_text", lambda path, _expected: path != stale_path
    )

    assert release_preflight.main() == 1
    assert stale_path in capsys.readouterr().err


@pytest.mark.parametrize("returncode,exists", [(0, True), (2, False)])
def test_release_preflight_distinguishes_existing_and_absent_remote_tags(
    release_preflight, monkeypatch, returncode, exists
):
    monkeypatch.setattr(
        release_preflight,
        "run_git",
        lambda _args: subprocess.CompletedProcess([], returncode, "", ""),
    )
    assert release_preflight.tag_exists_on_origin("v3.0.0") is exists


def test_release_preflight_does_not_treat_network_failure_as_an_unused_tag(
    release_preflight, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", ["preflight"])
    monkeypatch.setattr(release_preflight, "tag_exists_locally", lambda _tag: False)
    monkeypatch.setattr(release_preflight, "has_text", lambda _path, _expected: True)
    monkeypatch.setattr(
        release_preflight,
        "run_git",
        lambda _args: subprocess.CompletedProcess(
            [], 128, "", "Could not resolve host: github.com"
        ),
    )

    assert release_preflight.main() == 1
    assert "Could not verify origin tag" in capsys.readouterr().err


def test_release_preflight_accepts_current_active_surface_versions(
    release_preflight, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", ["preflight", "--skip-origin-tag-check"])
    monkeypatch.setattr(release_preflight, "tag_exists_locally", lambda _tag: False)

    assert release_preflight.main() == 0
    assert "Release version preflight passed" in capsys.readouterr().out


def test_release_preflight_does_not_require_release_note_drafts(
    release_preflight, monkeypatch
):
    """A clean checkout must pass without ignored notes or a new release page."""
    version = _release_version()
    private_notes = f"RELEASE_NOTES_v{version}.md"
    public_notes = f"docs/release/v{version}.md"
    checked_paths = []
    has_text = release_preflight.has_text

    def without_notes(path, expected):
        checked_paths.append(path)
        if path in {private_notes, public_notes}:
            return False
        return has_text(path, expected)

    monkeypatch.setattr(sys, "argv", ["preflight", "--skip-origin-tag-check"])
    monkeypatch.setattr(release_preflight, "tag_exists_locally", lambda _tag: False)
    monkeypatch.setattr(release_preflight, "has_text", without_notes)

    assert release_preflight.main() == 0
    assert private_notes not in checked_paths
    assert public_notes not in checked_paths


def test_npm_package_tracks_openmed_release_version():
    content = ABOUT_FILE.read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', content)
    package = json.loads(WEB_PACKAGE.read_text(encoding="utf-8"))

    assert match is not None
    assert package["name"] == "openmed"
    assert package["version"] == match.group(1)
    assert package["publishConfig"] == {
        "access": "public",
        "provenance": True,
    }


def test_npm_package_readme_uses_public_unpinned_package_name():
    readme = WEB_PACKAGE_README.read_text(encoding="utf-8")

    assert "npm install openmed" in readme
    assert 'from "openmed"' in readme
    assert "npm install openmed@" not in readme
    assert "@openmed/openmedkit-web" not in readme


def _rest_client_metadata_failures(
    package: dict[str, object], version: str
) -> list[str]:
    """Return the publishable-metadata fields that do not match the release."""
    expected: dict[str, object] = {
        "name": "@openmed/rest-client",
        "version": version,
        "type": "module",
        "license": "Apache-2.0",
        "repository": {
            "type": "git",
            "url": "git+https://github.com/maziyarpanahi/openmed.git",
            "directory": "clients/typescript",
        },
        "engines": {"node": ">=20"},
        "exports": {
            ".": {
                "types": "./dist/index.d.ts",
                "import": "./dist/index.js",
                "default": "./dist/index.js",
            },
            "./package.json": "./package.json",
        },
        "files": ["dist", "README.md", "LICENSE"],
        "publishConfig": {"access": "public", "provenance": True},
        "dependencies": {},
    }
    failures = [key for key, value in expected.items() if package.get(key) != value]
    if "private" in package:
        failures.append("private")
    return failures


def test_rest_client_package_tracks_openmed_release_version():
    version = _release_version()
    package = json.loads(REST_CLIENT_PACKAGE.read_text(encoding="utf-8"))
    lock = json.loads(REST_CLIENT_LOCK.read_text(encoding="utf-8"))

    assert _rest_client_metadata_failures(package, version) == []
    assert lock["name"] == package["name"]
    assert lock["version"] == version
    assert lock["packages"][""]["version"] == version
    assert (REST_CLIENT_DIR / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"version": "0.0.0"}, "version"),
        ({"private": True}, "private"),
        ({"files": ["dist", "src", "README.md", "LICENSE"]}, "files"),
        ({"publishConfig": {"access": "public"}}, "publishConfig"),
        ({"license": None}, "license"),
    ],
)
def test_rest_client_metadata_check_rejects_unpublishable_changes(change, field):
    package = json.loads(REST_CLIENT_PACKAGE.read_text(encoding="utf-8"))
    package.update(change)

    assert _rest_client_metadata_failures(package, _release_version()) == [field]


def test_rest_client_readme_documents_the_published_hand_written_client():
    readme = REST_CLIENT_README.read_text(encoding="utf-8")

    assert "npm install @openmed/rest-client" in readme
    assert "npm install @openmed/rest-client@" not in readme
    assert "written by hand" in readme
    assert "replaces it in a later major release" in readme


def _npm_pack_entry(output: str) -> dict:
    """Return the only packed entry; npm 12 keys the entries by package name."""
    payload = json.loads(output)
    (entry,) = payload.values() if isinstance(payload, dict) else payload
    return entry


def _npm_pack_files(package_dir: Path) -> list[str]:
    npm = shutil.which("npm")
    assert npm is not None
    result = subprocess.run(
        [npm, "pack", "--dry-run", "--json", "--ignore-scripts"],
        cwd=package_dir,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "npm_config_update_notifier": "false"},
    )
    assert result.returncode == 0, result.stderr
    return sorted(entry["path"] for entry in _npm_pack_entry(result.stdout)["files"])


def test_npm_pack_metadata_supports_list_and_keyed_output():
    entry = {"filename": "synthetic.tgz"}
    for payload in ([entry], {"synthetic": entry}):
        assert _npm_pack_entry(json.dumps(payload)) == entry
    workflow = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    assert workflow.count("Object.values(JSON.parse(") == 2
    assert "'utf8'))[0].filename" not in workflow


@pytest.mark.skipif(shutil.which("npm") is None, reason="npm is not installed")
def test_rest_client_npm_pack_lists_only_dist_readme_and_license(tmp_path):
    package_dir = tmp_path / "rest-client"
    shutil.copytree(
        REST_CLIENT_DIR,
        package_dir,
        ignore=shutil.ignore_patterns("node_modules", "dist", "*.tgz"),
    )
    dist = package_dir / "dist"
    dist.mkdir()
    (dist / "index.js").write_text("export {};\n", encoding="utf-8")
    (dist / "index.d.ts").write_text("export {};\n", encoding="utf-8")

    files = _npm_pack_files(package_dir)

    assert REST_CLIENT_PACK_FILES <= set(files)
    assert {"dist/index.js", "dist/index.d.ts"} <= set(files)
    assert [
        path
        for path in files
        if path not in REST_CLIENT_PACK_FILES and not path.startswith("dist/")
    ] == []

    # Negative control: widening `files` would publish the sources and tests.
    package = json.loads((package_dir / "package.json").read_text(encoding="utf-8"))
    package["files"] = [*package["files"], "src", "tests"]
    (package_dir / "package.json").write_text(json.dumps(package), encoding="utf-8")
    widened = _npm_pack_files(package_dir)
    assert any(path.startswith("src/") for path in widened)
    assert any(path.startswith("tests/") for path in widened)


def test_only_publish_workflow_uses_pypi_publish_action():
    publishing_workflows = [
        workflow
        for workflow in WORKFLOWS_DIR.glob("*.yml")
        if "pypa/gh-action-pypi-publish" in workflow.read_text(encoding="utf-8")
    ]

    assert publishing_workflows == [PUBLISH_WORKFLOW]

    for workflow in WORKFLOWS_DIR.glob("*.yml"):
        content = workflow.read_text(encoding="utf-8")
        assert "hatch publish" not in content
        assert "HATCH_INDEX_AUTH" not in content

    publish_workflow = PUBLISH_WORKFLOW.read_text(encoding="utf-8")
    assert "PYPI_API_TOKEN" in publish_workflow


def test_distribution_builder_stays_compatible_with_pypi_publish_action():
    pyproject = PYPROJECT.read_text(encoding="utf-8")
    provenance_workflow = PROVENANCE_WORKFLOW.read_text(encoding="utf-8")

    # PEP 639 license metadata needs Hatchling 1.27+; the provenance build pins
    # 1.31.0 below, which satisfies the floor.
    assert 'requires = ["hatchling>=1.27"]' in pyproject
    assert pyproject.count('core-metadata-version = "2.4"') == 2
    assert "pip install build twine 'hatchling==1.31.0'" in provenance_workflow
    assert "python -m build --no-isolation" in provenance_workflow
    assert "Verify distribution metadata compatibility" in provenance_workflow
    assert 'expected_metadata_version = "2.4"' in provenance_workflow
    assert 'wheel_metadata["Metadata-Version"]' in provenance_workflow
    assert 'sdist_metadata["Metadata-Version"]' in provenance_workflow


def test_publish_workflow_keeps_release_gates():
    publish_workflow = PUBLISH_WORKFLOW.read_text(encoding="utf-8")
    provenance_workflow = PROVENANCE_WORKFLOW.read_text(encoding="utf-8")
    workflow = _load_workflow(PUBLISH_WORKFLOW)
    publish_job = workflow["jobs"]["publish"]
    publish_step = next(
        step
        for step in publish_job["steps"]
        if step.get("uses", "").startswith("pypa/gh-action-pypi-publish@")
    )

    assert "tags:\n      - 'v*'" in publish_workflow
    assert workflow["on"]["workflow_dispatch"]["inputs"]["tag"] == {
        "description": "Existing immutable vX.Y.Z tag to publish.",
        "required": "true",
        "type": "string",
    }
    assert "pull_request:" not in publish_workflow
    assert workflow["concurrency"] == {
        "group": "publish-openmed-${{ inputs.tag || github.ref_name }}",
        "cancel-in-progress": "false",
    }
    assert "uses: ./.github/workflows/provenance.yml" in publish_workflow
    assert "pypa/gh-action-pypi-publish@" in publish_workflow
    assert "HATCH_INDEX_AUTH: ${{ secrets.PYPI_API_TOKEN }}" not in publish_workflow

    assert publish_job["environment"]["name"] == "pypi"
    assert publish_job["environment"]["url"] == "https://pypi.org/p/openmed"
    assert publish_job["permissions"] == {"contents": "read"}
    assert "id-token" not in publish_job["permissions"]
    assert publish_step["with"]["password"] == "${{ secrets.PYPI_API_TOKEN }}"
    assert publish_step["with"]["attestations"] == "false"
    assert publish_job["needs"] == ["provenance", "npm-verify"]

    assert "fetch-depth: 0" in provenance_workflow
    assert "id-token: write" in provenance_workflow
    assert "python scripts/release/check_repo_policy.py" in provenance_workflow
    assert "Compute release metadata" in provenance_workflow
    assert 'python "$WORKFLOW_CHANGELOG"' in provenance_workflow
    assert '"${WORKFLOW_REVISION}:scripts/release/changelog.py"' in provenance_workflow
    assert "--release-version" in provenance_workflow
    assert "steps.release_metadata.outputs.next_version" not in provenance_workflow
    assert "Verify version matches tag" in provenance_workflow
    assert "Verify release source ref" in provenance_workflow
    assert "Verify API compatibility and migration guide" in provenance_workflow
    assert "PREVIOUS_TAG=$(git describe --tags --abbrev=0" in provenance_workflow
    assert "scripts/release/api_surface_diff.py" in provenance_workflow
    assert 'API_ARGS+=(--check "$MIGRATION_GUIDE")' in provenance_workflow
    assert "twine check dist/*" in provenance_workflow


def test_publish_workflow_verifies_and_publishes_npm_package():
    workflow = _load_workflow(PUBLISH_WORKFLOW)
    content = PUBLISH_WORKFLOW.read_text(encoding="utf-8")
    npm_verify = workflow["jobs"]["npm-verify"]
    npm_publish = workflow["jobs"]["npm-publish"]
    sbom = workflow["jobs"]["sbom"]
    publish_step = next(
        step
        for step in npm_publish["steps"]
        if step.get("name") == "Publish npm package with provenance"
    )
    existing_release_step = next(
        step
        for step in npm_publish["steps"]
        if step.get("name") == "Check for an existing matching npm release"
    )

    assert npm_verify["permissions"] == {"contents": "read"}
    assert npm_verify["steps"][0]["with"]["ref"] == ("${{ inputs.tag || github.ref }}")
    assert "actions/setup-node@" in content
    assert "node-version: '24'" in content
    assert "package-manager-cache: false" in content
    npm_verify_steps = {step.get("name"): step for step in npm_verify["steps"]}
    shipped_audit = npm_verify_steps["Audit shipped npm dependencies"]
    tooling_audit = npm_verify_steps["Audit npm build tooling"]
    assert shipped_audit["run"] == "npm audit --omit=dev --audit-level=low"
    assert tooling_audit["run"] == "npm audit --audit-level=high"
    for step in (shipped_audit, tooling_audit):
        assert step["working-directory"] == "js/openmedkit-web"
        assert "continue-on-error" not in step
    step_names = list(npm_verify_steps)
    assert step_names.index("Install npm dependencies") < step_names.index(
        "Audit shipped npm dependencies"
    )
    assert step_names.index("Audit npm build tooling") < step_names.index(
        "Build, typecheck, and test npm package"
    )
    assert "npm test" in content
    assert "npm pack --dry-run" in content
    assert "NPM_VERSION" in content

    assert npm_publish["needs"] == ["provenance", "npm-verify"]
    assert npm_publish["environment"] == {
        "name": "npm",
        "url": "https://www.npmjs.com/package/openmed",
    }
    assert npm_publish["permissions"] == {
        "contents": "read",
        "id-token": "write",
    }
    assert npm_publish["runs-on"] == "ubuntu-latest"
    assert "NPM_ACCESS_TOKEN" not in content
    assert "NODE_AUTH_TOKEN" not in content
    assert publish_step["run"] == (
        'npm publish --ignore-scripts --access public --provenance --tag "$DIST_TAG"'
    )
    dist_tag_step = next(
        step for step in npm_publish["steps"] if step.get("id") == "npm-dist-tag"
    )
    assert dist_tag_step["if"] == "steps.npm-release.outputs.exists != 'true'"
    assert 'https://registry.npmjs.org/openmed"' in dist_tag_step["run"]
    assert "scripts/release/npm_dist_tag.py" in dist_tag_step["run"]
    assert existing_release_step["id"] == "npm-release"
    assert "registry_git_head" in existing_release_step["run"]
    assert "downloaded_shasum" in existing_release_step["run"]
    assert "registry_content_digest" in existing_release_step["run"]
    assert "diff --recursive --brief --no-dereference" in existing_release_step["run"]
    assert 'echo "exists=true" >> "$GITHUB_OUTPUT"' in existing_release_step["run"]
    assert publish_step["if"] == "steps.npm-release.outputs.exists != 'true'"
    assert publish_step["env"] == {"DIST_TAG": "${{ steps.npm-dist-tag.outputs.tag }}"}
    assert npm_publish["steps"][0]["with"]["ref"] == ("${{ inputs.tag || github.ref }}")
    assert sbom["needs"] == ["publish", "npm-publish"]


# The PyPI job, byte for byte. Changing it needs docs/release/trusted-publishing.md
# and this constant updated in the same change.
PYPI_PUBLISH_JOB = """\
  publish:
    name: Publish distributions
    needs: [provenance, npm-verify]
    if: >-
      (github.event_name == 'push' && github.ref_type == 'tag' &&
       startsWith(github.ref_name, 'v')) ||
      (github.event_name == 'workflow_dispatch' && startsWith(inputs.tag, 'v'))
    runs-on: ubuntu-latest
    environment:
      name: pypi
      url: https://pypi.org/p/openmed
    permissions:
      contents: read

    steps:
      - name: Download distributions
        uses: actions/download-artifact@3e5f45b2cfb9172054b4087a40e8e0b5a5461e7c # v8
        with:
          name: python-package-distributions
          path: dist/

      - name: Publish package distributions to PyPI
        uses: pypa/gh-action-pypi-publish@ba38be9e461d3875417946c167d0b5f3d385a247 # v1.14.1
        with:
          password: ${{ secrets.PYPI_API_TOKEN }}
          attestations: false

"""
REST_CLIENT_TAG_GATE = (
    "vars.REST_CLIENT_NPM_TRUSTED_PUBLISHER == 'configured' && "
    "((github.event_name == 'push' && github.ref_type == 'tag' && "
    "startsWith(github.ref_name, 'v')) || "
    "(github.event_name == 'workflow_dispatch' && startsWith(inputs.tag, 'v')))"
)


def test_pypi_publish_job_is_byte_identical_with_the_rest_client_jobs():
    content = PUBLISH_WORKFLOW.read_text(encoding="utf-8")
    start = content.index("\n  publish:\n") + 1
    end = content.index("\n  npm-publish:\n", start) + 1

    assert content[start:end] == PYPI_PUBLISH_JOB
    jobs = _load_workflow(PUBLISH_WORKFLOW)["jobs"]
    for job in ("publish", "npm-publish", "evidence", "sbom"):
        assert not {"rest-client-verify", "rest-client-publish"} & set(
            jobs[job]["needs"]
        ), job


def test_publish_workflow_verifies_and_gates_the_rest_client_package():
    workflow = _load_workflow(PUBLISH_WORKFLOW)
    verify = workflow["jobs"]["rest-client-verify"]
    publish = workflow["jobs"]["rest-client-publish"]
    verify_text = json.dumps(verify)
    steps = {step.get("name"): step for step in publish["steps"]}
    release_step = steps["Check for an existing matching REST client release"]
    publish_step = steps["Publish REST client with provenance"]

    assert "pull_request" not in workflow["on"]
    assert verify["permissions"] == {"contents": "read"}
    assert verify["steps"][0]["with"]["ref"] == "${{ inputs.tag || github.ref }}"
    for command in (
        "npm ci",
        "npm audit --audit-level=low",
        "npm run typecheck",
        "npm run build",
        "npm run test:workflow",
        "npm run test:decisions",
        "npm pack --dry-run",
        "CLIENT_VERSION",
        "./clients/typescript/package.json",
    ):
        assert command in verify_text, command
    assert all(
        step.get("working-directory", "clients/typescript") == "clients/typescript"
        for step in verify["steps"][3:]
    )

    assert publish["needs"] == ["provenance", "npm-verify", "rest-client-verify"]
    assert " ".join(publish["if"].split()) == REST_CLIENT_TAG_GATE
    assert publish["environment"] == {
        "name": "npm",
        "url": "https://www.npmjs.com/package/@openmed/rest-client",
    }
    assert publish["permissions"] == {"contents": "read", "id-token": "write"}
    assert publish["runs-on"] == "ubuntu-latest"
    assert publish["steps"][0]["with"]["ref"] == "${{ inputs.tag || github.ref }}"
    assert steps["Build REST client distribution"]["run"] == "npm run build"
    assert release_step["id"] == "rest-client-release"
    assert release_step["working-directory"] == "clients/typescript"
    assert publish_step["run"] == (
        'npm publish --ignore-scripts --access public --provenance --tag "$DIST_TAG"'
    )
    assert publish_step["if"] == "steps.rest-client-release.outputs.exists != 'true'"
    assert publish_step["working-directory"] == "clients/typescript"
    assert publish_step["env"] == {
        "DIST_TAG": "${{ steps.rest-client-dist-tag.outputs.tag }}"
    }
    dist_tag_step = steps["Choose the REST client dist-tag"]
    assert dist_tag_step["if"] == "steps.rest-client-release.outputs.exists != 'true'"
    assert 'https://registry.npmjs.org/$registry_name"' in dist_tag_step["run"]
    content = json.dumps(publish)
    for secret in ("NPM_TOKEN", "NPM_ACCESS_TOKEN", "NODE_AUTH_TOKEN", "secrets."):
        assert secret not in content, secret


def test_trusted_publishing_docs_cover_the_rest_client_gate():
    docs = (ROOT / "docs" / "release" / "trusted-publishing.md").read_text(
        encoding="utf-8"
    )
    section = docs.split("## TypeScript REST client workflow contract", 1)[1]

    for expected in (
        "`@openmed/rest-client`",
        "`REST_CLIENT_NPM_TRUSTED_PUBLISHER`",
        "`configured`",
        "`rest-client-verify`",
        "`rest-client-publish`",
        "workflow filename\n   `publish.yml` and environment `npm`",
        "npm publish --ignore-scripts --access public --provenance",
        "never from a pull request",
    ):
        assert expected in section, expected


_FAKE_CURL = """#!/usr/bin/env bash
set -euo pipefail
output=""
write_out=""
url=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output) output=$2; shift 2 ;;
    --write-out) write_out=$2; shift 2 ;;
    --*) shift ;;
    *) url=$1; shift ;;
  esac
done
echo "$url" >> "$FAKE_REGISTRY/requests.log"
case "$url" in
  *.tgz) cp "$FAKE_REGISTRY/registry.tgz" "$output" ;;
  *)
    status=404
    if [ -f "$FAKE_REGISTRY/metadata.json" ]; then
      cp "$FAKE_REGISTRY/metadata.json" "$output"
      status=200
    else
      echo '{"error":"Not found"}' > "$output"
    fi
    if [ -n "$write_out" ]; then printf '%s' "$status"; fi
    ;;
esac
"""
_FAKE_GIT = '#!/usr/bin/env bash\necho "$FAKE_RELEASE_COMMIT"\n'
_SYNTHETIC_COMMIT = "1" * 40
_RELEASE_TOOLS = ("bash", "node", "npm", "tar", "sha1sum", "sha256sum", "diff", "awk")


def _synthetic_client(path: Path, body: str) -> Path:
    (path / "dist").mkdir(parents=True)
    (path / "package.json").write_text(
        json.dumps(
            {"name": "@openmed/rest-client", "version": "9.9.9", "files": ["dist"]}
        ),
        encoding="utf-8",
    )
    (path / "dist" / "index.js").write_text(body, encoding="utf-8")
    return path


def _run_rest_client_release_check(
    tmp_path: Path,
    *,
    registry_body: str | None,
    git_head: str = _SYNTHETIC_COMMIT,
    shasum: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], str, str]:
    step = next(
        step
        for step in _load_workflow(PUBLISH_WORKFLOW)["jobs"]["rest-client-publish"][
            "steps"
        ]
        if step.get("id") == "rest-client-release"
    )
    package = _synthetic_client(tmp_path / "package", "export const value = 1;\n")
    registry = tmp_path / "registry"
    registry.mkdir()
    if registry_body is not None:
        source = _synthetic_client(tmp_path / "registry-source", registry_body)
        packed = subprocess.run(
            [shutil.which("npm"), "pack", "--ignore-scripts", "--json"],
            cwd=source,
            capture_output=True,
            text=True,
            check=True,
        )
        tarball = source / _npm_pack_entry(packed.stdout)["filename"]
        shutil.copyfile(tarball, registry / "registry.tgz")
        digest = subprocess.run(
            [shutil.which("sha1sum"), str(registry / "registry.tgz")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[0]
        (registry / "metadata.json").write_text(
            json.dumps(
                {
                    "version": "9.9.9",
                    "gitHead": git_head,
                    "dist": {
                        "shasum": shasum or digest,
                        "tarball": "https://registry.npmjs.org/@openmed/rest-client/-/"
                        "rest-client-9.9.9.tgz",
                    },
                }
            ),
            encoding="utf-8",
        )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, script in (("curl", _FAKE_CURL), ("git", _FAKE_GIT)):
        (bin_dir / name).write_text(script, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    output = tmp_path / "github-output"
    output.write_text("", encoding="utf-8")
    result = subprocess.run(
        [shutil.which("bash"), "-c", step["run"]],
        cwd=package,
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "RELEASE_TAG": "v9.9.9",
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_OUTPUT": str(output),
            "FAKE_REGISTRY": str(registry),
            "FAKE_RELEASE_COMMIT": _SYNTHETIC_COMMIT,
            "npm_config_update_notifier": "false",
        },
    )
    requests = (registry / "requests.log").read_text(encoding="utf-8")
    return result, output.read_text(encoding="utf-8"), requests


_needs_release_tools = pytest.mark.skipif(
    sys.platform == "win32"
    or any(shutil.which(tool) is None for tool in _RELEASE_TOOLS),
    reason="the release check needs bash, node, npm and GNU-style digest tools",
)


@_needs_release_tools
def test_rest_client_release_check_publishes_an_unreleased_version(tmp_path):
    result, output, requests = _run_rest_client_release_check(
        tmp_path, registry_body=None
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert output == "exists=false\n"
    assert requests == "https://registry.npmjs.org/@openmed%2frest-client/9.9.9\n"


@_needs_release_tools
def test_rest_client_release_rerun_skips_upload_after_a_digest_match(tmp_path):
    result, output, requests = _run_rest_client_release_check(
        tmp_path, registry_body="export const value = 1;\n"
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert output == "exists=true\n"
    assert "skipping npm upload" in result.stdout
    assert requests.splitlines() == [
        "https://registry.npmjs.org/@openmed%2frest-client/9.9.9",
        "https://registry.npmjs.org/@openmed/rest-client/-/rest-client-9.9.9.tgz",
    ]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"registry_body": "export const value = 2;\n"}, "do not match"),
        (
            {"registry_body": "export const value = 1;\n", "git_head": "2" * 40},
            "does not match the immutable tag",
        ),
        (
            {"registry_body": "export const value = 1;\n", "shasum": "0" * 40},
            "failed its registry digest",
        ),
    ],
)
@_needs_release_tools
def test_rest_client_release_rerun_fails_closed_on_a_mismatch(
    tmp_path, change, message
):
    result, output, _requests = _run_rest_client_release_check(tmp_path, **change)

    assert result.returncode != 0
    assert "exists=" not in output
    assert message in result.stdout


def test_image_sbom_workflow_builds_and_validates_cyclonedx_image_sbom():
    workflow = IMAGE_SBOM_WORKFLOW.read_text(encoding="utf-8")

    assert "name: Image SBOM" in workflow
    assert "docker/build-push-action" in workflow
    assert "anchore/sbom-action" in workflow
    assert "format: cyclonedx-json" in workflow
    assert "Validate image SBOM" in workflow
    assert 'bom.get("bomFormat") != "CycloneDX"' in workflow
    assert "image SBOM is empty" in workflow
    assert "image SBOM is malformed JSON" in workflow
    assert "pkg:deb/" in workflow
    assert "pkg:pypi/" in workflow
    assert "if-no-files-found: error" in workflow


def test_docker_context_excludes_generated_and_dependency_artifacts():
    ignored = {
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }

    assert {
        "sbom.cdx.json",
        "image-sbom.cdx.json",
        "image-sbom.cdx.json.sha256",
        "pip-audit-report.json",
        "vulnerability-reports/",
        "node_modules/",
        "**/node_modules/",
    } <= ignored


def test_image_sbom_release_path_attaches_artifact_without_publishing_image():
    workflow = IMAGE_SBOM_WORKFLOW.read_text(encoding="utf-8")

    assert "gh release upload" in workflow
    assert "image-sbom.cdx.json" in workflow
    assert "image-sbom.cdx.json.sha256" in workflow
    assert "docker/login-action" not in workflow
    assert "push: true" not in workflow
    assert "org.opencontainers.image.sbom.digest" not in workflow


@pytest.mark.skipif(sys.platform == "win32", reason="SBOM shell steps run on Ubuntu.")
@pytest.mark.parametrize(
    ("tag", "workflow_ref", "accepted"),
    [
        ("v1.2.3", "refs/heads/master", True),
        ("v1.2.3", "refs/heads/unreviewed", False),
        ("v99.0.0", "refs/heads/master", False),
        ("v1.2.3\nrelease_commit=other", "refs/heads/master", False),
    ],
)
def test_image_sbom_recovery_resolves_only_known_tags_from_master(
    tmp_path, tag, workflow_ref, accepted
):
    workflow = _load_workflow(IMAGE_SBOM_WORKFLOW)
    script = next(
        step["run"]
        for step in workflow["jobs"]["image-sbom"]["steps"]
        if step.get("name") == "Resolve SBOM release source"
    )
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "GITHUB_REF": workflow_ref,
        "GITHUB_REF_TYPE": "branch",
        "REQUESTED_RELEASE_TAG": tag,
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
    }
    for args in [
        ["init", "--quiet"],
        [
            "-c",
            "user.name=Release Maintainer",
            "-c",
            "user.email=maintainer@example.test",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "Release fixture",
        ],
        ["tag", "v1.2.3"],
    ]:
        subprocess.run(["git", *args], cwd=tmp_path, env=env, check=True)
    result = subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    output = tmp_path / "outputs"
    if accepted:
        assert result.returncode == 0, result.stderr
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=tmp_path, env=env, text=True
        ).strip()
        assert output.read_text() == f"release_tag=v1.2.3\nrelease_commit={commit}\n"
    else:
        assert result.returncode != 0
        assert not output.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="SBOM shell steps run on Ubuntu.")
@pytest.mark.parametrize("failure", ["", "provenance", "digest"])
def test_image_sbom_release_scan_refuses_unverified_images(tmp_path, failure):
    workflow = _load_workflow(IMAGE_SBOM_WORKFLOW)
    script = next(
        step["run"]
        for step in workflow["jobs"]["image-sbom"]["steps"]
        if step.get("name") == "Verify and pull the published release image"
    )
    tools_dir = tmp_path / "bin"
    tools_dir.mkdir()
    tool_source = (
        f"#!{sys.executable}\n"
        + """
import os
import pathlib
import sys

args = sys.argv[1:]
if pathlib.Path(sys.argv[0]).name == "docker":
    if args[:3] == ["buildx", "imagetools", "inspect"]:
        print("invalid-digest" if os.environ["FAILURE"] == "digest" else "sha256:" + "a" * 64)
    else:
        assert args == ["pull", "--platform", "linux/amd64", "ghcr.io/exampleorg/openmed@sha256:" + "a" * 64]
        pathlib.Path(os.environ["PULLED"]).touch()
else:
    assert args[:2] == ["attestation", "verify"]
    assert args[args.index("--repo") + 1] == "ExampleOrg/OpenMed"
    assert args[args.index("--predicate-type") + 1] == "https://slsa.dev/provenance/v1"
    assert args[args.index("--source-digest") + 1] == "b" * 40
    assert args[args.index("--source-ref") + 1] == "refs/tags/v1.2.3"
    assert args[args.index("--signer-workflow") + 1] == "github.com/ExampleOrg/OpenMed/.github/workflows/container-multiarch.yml"
    assert args[2] == "oci://ghcr.io/exampleorg/openmed@sha256:" + "a" * 64
    sys.exit(1 if os.environ["FAILURE"] == "provenance" else 0)
"""
    )
    for name in ("docker", "gh"):
        path = tools_dir / name
        path.write_text(tool_source)
        path.chmod(0o755)
    sleep = tools_dir / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n")
    sleep.chmod(0o755)
    env = {
        **os.environ,
        "PATH": str(tools_dir) + os.pathsep + os.environ["PATH"],
        "GITHUB_REPOSITORY": "ExampleOrg/OpenMed",
        "RELEASE_TAG": "v1.2.3",
        "RELEASE_COMMIT": "b" * 40,
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "RUNNER_TEMP": str(tmp_path),
        "FAILURE": failure,
        "PULLED": str(tmp_path / "pulled"),
    }
    result = subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    if failure:
        assert result.returncode != 0
        assert not (tmp_path / "pulled").exists()
        assert not (tmp_path / "outputs").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "pulled").exists()
        assert (tmp_path / "outputs").read_text() == (
            "image_ref=ghcr.io/exampleorg/openmed@sha256:" + "a" * 64 + "\n"
        )


def test_android_publish_skips_unchanged_artifacts_and_runs_its_own_tests():
    content = ANDROID_PUBLISH_WORKFLOW.read_text(encoding="utf-8")
    workflow = _load_workflow(ANDROID_PUBLISH_WORKFLOW)
    guard = workflow["jobs"]["guard"]
    build = workflow["jobs"]["build"]
    publish = workflow["jobs"]["publish"]
    credential_step = next(
        step
        for step in guard["steps"]
        if step.get("name") == "Detect optional Central Portal credentials"
    )
    central_steps = [
        step
        for step in build["steps"]
        if step.get("name")
        in {
            "Build signed Maven Central bundle",
            "Upload Central Portal bundle artifact",
        }
    ]

    assert "fetch-depth: 0" in content
    assert "Detect Android artifact changes" in content
    assert 'git describe --tags --abbrev=0 "${GITHUB_SHA}^"' in content
    assert "android/ models.jsonl scripts/android/build_android_catalog.py" in content
    assert "':(exclude,glob)android/**/*.md'" in content
    assert 'echo "publish_android=false"' in content
    assert build["if"] == "needs.guard.outputs.publish_android == 'true'"
    assert publish["if"] == (
        "needs.guard.outputs.publish_android == 'true' && "
        "needs.guard.outputs.central_portal_configured == 'true'"
    )
    assert guard["outputs"]["central_portal_configured"] == (
        "${{ steps.central_credentials.outputs.configured }}"
    )
    assert set(credential_step["env"]) == {
        "ANDROID_SIGNING_KEY",
        "ANDROID_SIGNING_KEY_PASSWORD",
        "SONATYPE_USERNAME",
        "SONATYPE_PASSWORD",
    }
    assert 'if [ "$GITHUB_EVENT_NAME" = "workflow_dispatch" ]' in credential_step["run"]
    assert (
        "the immutable tag remains available through JitPack" in credential_step["run"]
    )
    assert len(central_steps) == 2
    assert all(
        step["if"] == "needs.guard.outputs.central_portal_configured == 'true'"
        for step in central_steps
    )
    assert ":openmedkit:assembleDebug" in content
    assert ":openmedkit:testDebugUnitTest" in content
    assert "check-runs" not in content
    assert "Android AAR size and cold-start gate" not in content


def test_swift_workflow_validates_documented_root_package_and_resources():
    manifest = SWIFT_PACKAGE.read_text(encoding="utf-8")
    workflow = _load_workflow(SWIFT_WORKFLOW)
    steps = {
        step.get("name"): step for step in workflow["jobs"]["build-and-test"]["steps"]
    }

    assert 'path: "swift/OpenMedKit/Sources/OpenMedKit"' in manifest
    assert '.process("Resources")' in manifest
    assert steps["Resolve documented root package dependencies"]["run"] == (
        "swift package resolve"
    )
    assert steps["Build documented root package"]["run"] == "swift build"
    assert steps["Test documented root package"]["run"] == "swift test"
    assert all(
        "working-directory" not in steps[name]
        for name in (
            "Resolve documented root package dependencies",
            "Build documented root package",
            "Test documented root package",
        )
    )


def test_jitpack_builds_the_latest_android_release_from_github():
    config = _load_workflow(JITPACK_CONFIG)
    install_command = config["install"][0]
    before_install = config["before_install"]
    android_build = ANDROID_BUILD.read_text(encoding="utf-8")
    android_readme = ANDROID_README.read_text(encoding="utf-8")

    assert config["jdk"] == ["openjdk17"]
    assert "https://astral.sh/uv/0.11.16/install.sh" in before_install[0]
    assert "uv python install 3.12" in before_install[1]
    assert "cd android" in install_command
    assert "uv python find 3.12" in install_command
    assert ":openmedkit:publishReleasePublicationToMavenLocal" in install_command
    assert '-PopenmedAndroidVersion="$VERSION"' in install_command
    assert '-PopenmedAndroidGroup="$GROUP"' in install_command
    assert '-PopenmedAndroidArtifact="$ARTIFACT"' in install_command
    assert '-PopenmedPython="$PYTHON_BIN"' in install_command

    assert 'gradleProperty("openmedAndroidGroup")' in android_build
    assert 'gradleProperty("openmedAndroidArtifact")' in android_build
    assert "groupId = publicationGroup" in android_build
    assert "artifactId = publicationArtifact" in android_build
    assert 'it.name.startsWith("publish")' not in android_build

    coordinates = f"com.github.maziyarpanahi:openmed:v{_release_version()}"
    assert coordinates in android_readme
    assert coordinates in (ROOT / "README.md").read_text(encoding="utf-8")
    assert coordinates in ANDROID_ONNX_GUIDE.read_text(encoding="utf-8")
    assert "master-SNAPSHOT" not in android_readme


def test_readme_install_guidance_uses_stable_release_coordinates():
    version = _release_version()
    swift_requirement = f'from: "{version}"'
    android_coordinate = f"com.github.maziyarpanahi:openmed:v{version}"
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert swift_requirement in root_readme
    assert swift_requirement in SWIFT_GUIDE.read_text(encoding="utf-8")
    assert android_coordinate in root_readme
    assert android_coordinate in ANDROID_README.read_text(encoding="utf-8")
    assert android_coordinate in ANDROID_ONNX_GUIDE.read_text(encoding="utf-8")

    readmes = set(ROOT.glob("README*.md"))
    for directory in ("android", "deploy", "examples", "js", "openmed", "swift"):
        readmes.update((ROOT / directory).glob("**/README.md"))
    readmes = sorted(
        path
        for path in readmes
        if not any(part.startswith(".") for part in path.relative_to(ROOT).parts)
        and "node_modules" not in path.parts
    )
    assert readmes

    violations = []
    for path in readmes:
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(ROOT)
        if "master-SNAPSHOT" in text:
            violations.append(f"{relative}: moving Android package")
        if re.search(r'openmed\.git", branch: "master"', text):
            violations.append(f"{relative}: moving Swift package")
        if 'openmed.git", from:' in text and swift_requirement not in text:
            violations.append(f"{relative}: stale Swift release requirement")
        if re.search(r"openmed:[0-9]+\.[0-9]+", text):
            violations.append(f"{relative}: pinned Docker tag")
        if re.search(r"npm install openmed@\d", text):
            violations.append(f"{relative}: pinned npm package")
        if "@openmed/openmedkit-web" in text:
            violations.append(f"{relative}: unpublished npm package name")
        for line in text.splitlines():
            if 'pip install "openmed' in line and "pip install --upgrade" not in line:
                violations.append(f"{relative}: install does not use --upgrade")

    assert violations == []


def test_documented_model_ids_use_concrete_public_examples():
    token_classifier_guides = [
        ROOT / "README.md",
        ROOT / "docs" / "android-parity.md",
        ROOT / "docs" / "export-mlx-quant.md",
        ANDROID_ONNX_GUIDE,
        ROOT / "docs" / "export-transformersjs.md",
        ROOT / "docs" / "runtimes" / "openvino.md",
    ]
    causal_model_guides = [
        ROOT / "docs" / "export-awq.md",
        ROOT / "docs" / "export-gptq.md",
    ]
    checked_guides = token_classifier_guides + causal_model_guides

    assert PUBLIC_ONNX_MODEL in (ROOT / "README.md").read_text(encoding="utf-8")
    assert PUBLIC_ONNX_MODEL in ANDROID_ONNX_GUIDE.read_text(encoding="utf-8")
    assert all(
        PUBLIC_TOKEN_CLASSIFIER in path.read_text(encoding="utf-8")
        for path in token_classifier_guides
    )
    assert all(
        PUBLIC_CAUSAL_MODEL in path.read_text(encoding="utf-8")
        for path in causal_model_guides
    )
    assert all(
        "OpenMed/example-token-classifier" not in path.read_text(encoding="utf-8")
        and "OpenMed/example-v1-onnx-android" not in path.read_text(encoding="utf-8")
        for path in checked_guides
    )


def test_localized_readmes_omit_unverified_model_count():
    readmes = sorted(ROOT.glob("README*.md"))
    claims = json.loads(BRAND_CLAIMS.read_text(encoding="utf-8"))["claims"]

    assert len(readmes) >= 14
    assert claims["broader_compatible_model_count"]["status"] == "unverified"
    for path in readmes:
        content = path.read_text(encoding="utf-8")
        assert "2%2C000+" not in content
        assert "2,000+ models" not in content

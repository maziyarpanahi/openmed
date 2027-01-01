"""Static and offline checks for the privacy-proxy container image."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from openmed.cli.main import build_parser
from openmed.service.auth import hash_api_key
from openmed.service.privacy_proxy.serve import prepare_privacy_proxy
from openmed.service.privacy_proxy.settings import (
    DEFAULT_LISTEN_PORT,
    load_privacy_proxy_config,
)

ROOT = Path(__file__).resolve().parents[3]
DOCKERFILE = ROOT / "Dockerfile.proxy"
DOCKERIGNORE = ROOT / ".dockerignore"
DOCS = ROOT / "docs" / "service" / "privacy-proxy.md"
WORKFLOW = ROOT / ".github" / "workflows" / "container-multiarch.yml"
PYPROJECT = ROOT / "pyproject.toml"
CONFIG_PATH = "/etc/openmed/proxy.toml"
FAKE_KEY = "synthetic-container-proxy-key-0001"

FROM_RE = re.compile(
    r"^FROM(?: --platform=\S+)? (?P<image>\S+)(?: AS \S+)?$", re.MULTILINE
)
PINNED_PYTHON_RE = re.compile(r"^python:3\.11-slim@sha256:[0-9a-f]{64}$")


@pytest.fixture(autouse=True)
def _dev_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS",
        "OPENMED_SERVICE_AUTH_ENABLED",
        "OPENMED_SERVICE_AUTH_API_KEYS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENMED_PROFILE", "dev")


def _dockerfile() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


def _instructions(source: str) -> list[str]:
    """Return Dockerfile instructions with continuation lines joined."""
    joined = re.sub(r"\\\n\s*", " ", source)
    return [
        line.strip()
        for line in joined.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _json_instruction(source: str, keyword: str) -> list[str]:
    (line,) = [line for line in _instructions(source) if line.startswith(keyword)]
    value = json.loads(line.removeprefix(keyword).strip())
    assert isinstance(value, list)
    return value


def _recipe_problems(source: str) -> set[str]:
    """Return the acceptance rules a Dockerfile recipe breaks."""
    problems = set()
    images = [match.group("image") for match in FROM_RE.finditer(source)]
    if not images or not all(PINNED_PYTHON_RE.fullmatch(image) for image in images):
        problems.add("unpinned_base")
    users = [line for line in _instructions(source) if line.startswith("USER ")]
    if not users or users[-1].split()[1].split(":")[0] in {"0", "root"}:
        problems.add("root_user")
    installs = " ".join(
        line for line in _instructions(source) if line.startswith("RUN ")
    )
    if "download.pytorch.org" in installs or re.search(
        r"pip install[^&]*(?:\btorch\b|\[[^\]]*\bhf\b)", installs
    ):
        problems.add("torch_install")
    try:
        entrypoint = _json_instruction(source, "ENTRYPOINT")
    except ValueError:
        entrypoint = []
    if entrypoint != ["openmed", "proxy", "serve"]:
        problems.add("entrypoint")
    return problems


def _docs() -> str:
    return DOCS.read_text(encoding="utf-8")


def _container_section() -> str:
    text = _docs()
    start = text.index("## Container image")
    return text[start : text.index("\n## ", start + 1)]


def _docker_run_commands(text: str) -> list[list[str]]:
    commands = []
    for block in re.findall(r"```(?:bash|sh|shell)\n(.*?)```", text, re.DOTALL):
        for command in re.sub(r"\\\n\s*", " ", block).splitlines():
            if command.strip().startswith("docker run"):
                commands.append(shlex.split(command))
    return commands


def _published_ports(command: list[str]) -> list[str]:
    ports = []
    for index, token in enumerate(command):
        if token in {"-p", "--publish"}:
            ports.append(command[index + 1])
        elif token.startswith("--publish="):
            ports.append(token.split("=", 1)[1])
    return ports


def _container_toml() -> str:
    (block,) = re.findall(r"```toml\n(.*?)```", _container_section(), re.DOTALL)
    return block


def _workflow() -> dict[str, object]:
    return yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


# ---------------------------------------------------------------------------
# Dockerfile recipe
# ---------------------------------------------------------------------------


def test_base_image_is_a_digest_pinned_slim_python() -> None:
    images = [match.group("image") for match in FROM_RE.finditer(_dockerfile())]

    assert images, "Dockerfile.proxy declares a base image"
    assert all(PINNED_PYTHON_RE.fullmatch(image) for image in images)


def test_recipe_meets_the_acceptance_rules() -> None:
    assert _recipe_problems(_dockerfile()) == set()


_PINNED = "python:3.11-slim@sha256:"


@pytest.mark.parametrize(
    ("mutate", "problem"),
    [
        (lambda s: re.sub(_PINNED + r"[0-9a-f]{64}", "python:3.11-slim", s), "unpinned_base"),
        (lambda s: s.replace("USER 65532:65532", "USER root"), "root_user"),
        (lambda s: re.sub(r"^USER .*$\n", "", s, flags=re.MULTILINE), "root_user"),
        (lambda s: s.replace(".[onnx-runtime,service]", ".[hf,service]"), "torch_install"),
        (lambda s: s.replace("pip check", "pip check && pip install torch"), "torch_install"),
        (lambda s: s.replace('"proxy", "serve"', '"serve"'), "entrypoint"),
    ],
    ids=["unpinned", "root", "no-user", "hf-extra", "torch", "entrypoint"],
)  # fmt: skip
def test_recipe_rules_catch_regressions(mutate, problem: str) -> None:
    assert problem in _recipe_problems(mutate(_dockerfile()))


def test_image_runs_as_the_shared_non_root_user() -> None:
    source = _dockerfile()
    users = [line for line in _instructions(source) if line.startswith("USER ")]

    assert users == ["USER 65532:65532"]
    assert "useradd --uid 65532 --gid 65532" in source
    assert "ENV HOME=/home/nonroot" in source
    assert "install -d -o 65532 -g 65532 -m 0755 /home/nonroot/.cache" in source
    assert source.index("python -m pip uninstall --yes pip") < source.index(
        "USER 65532:65532"
    )
    assert source.index("USER 65532:65532") < source.index("ENTRYPOINT ")


def test_image_installs_onnx_runtime_and_never_torch() -> None:
    source = _dockerfile()
    installs = [
        line
        for line in _instructions(source)
        if line.startswith("RUN ") and "pip" in line
    ]

    assert len(installs) == 1
    (install,) = installs
    assert 'pip install --no-cache-dir ".[onnx-runtime,service]"' in install
    assert "download.pytorch.org" not in source
    assert not re.search(r"pip install[^&]*\btorch\b", install)
    for extra in ("hf", "mcp", "journey", "pii"):
        assert f"[{extra}" not in install and f",{extra}" not in install
    # The build fails if a dependency pulls Torch in transitively.
    assert "find_spec('torch') is not None" in install
    assert "python -m pip check" in install


def test_onnx_and_service_extras_stay_torch_free() -> None:
    extras = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]

    for name in ("onnx-runtime", "service"):
        requirements = " ".join(extras[name]).lower()
        assert "torch" not in requirements
        assert "transformers" not in requirements
    assert any(req.startswith("onnxruntime") for req in extras["onnx-runtime"])
    assert any(req.startswith("uvicorn") for req in extras["service"])


def test_entrypoint_serves_the_mounted_proxy_config() -> None:
    source = _dockerfile()

    assert _json_instruction(source, "ENTRYPOINT") == ["openmed", "proxy", "serve"]
    assert _json_instruction(source, "CMD") == ["--config", CONFIG_PATH]
    assert f"EXPOSE {DEFAULT_LISTEN_PORT}" in source
    scripts = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["openmed"] == "openmed.cli:main"
    args = build_parser().parse_args(["proxy", "serve", "--config", CONFIG_PATH])
    assert str(args.config) == CONFIG_PATH


def test_healthcheck_probes_health_on_the_listen_port() -> None:
    (healthcheck,) = [
        line for line in _instructions(_dockerfile()) if line.startswith("HEALTHCHECK")
    ]

    assert f"http://127.0.0.1:{DEFAULT_LISTEN_PORT}/health" in healthcheck
    assert "curl" not in healthcheck and "wget" not in healthcheck


def test_image_bakes_in_no_config_weights_or_unrelated_sources() -> None:
    source = _dockerfile()
    copies = [line for line in _instructions(source) if line.startswith("COPY ")]

    assert "COPY . /app" not in source
    assert "COPY openmed /app/openmed" in copies
    # The wheel force-includes the red-team corpus, so the build needs it.
    assert any("adversarial_phi.jsonl" in line for line in copies)
    for line in copies:
        assert ".toml /etc" not in line
        assert "secrets" not in line
        assert ".onnx" not in line and ".safetensors" not in line
    assert "hf download" not in source and "snapshot_download" not in source
    ignored = DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
    assert {".git", ".venv", "tests/"} <= set(ignored)


# ---------------------------------------------------------------------------
# Documentation
# ---------------------------------------------------------------------------


def test_every_documented_docker_run_binds_the_host_port_to_loopback() -> None:
    commands = [
        command
        for path in sorted((ROOT / "docs").rglob("*.md"))
        if "openmed-proxy" in path.read_text(encoding="utf-8")
        for command in _docker_run_commands(path.read_text(encoding="utf-8"))
        if any("openmed-proxy" in token for token in command)
    ]

    assert len(commands) >= 2
    serving = [command for command in commands if _published_ports(command)]
    assert serving, "the docs show the one-command serve"
    for command in commands:
        for port in _published_ports(command):
            assert port.startswith("127.0.0.1:"), port
        assert "--read-only" in command
        assert f"./proxy.toml:{CONFIG_PATH}:ro" in command


def test_documented_serve_command_mounts_a_writable_cache_only() -> None:
    (serve,) = [
        command
        for command in _docker_run_commands(_container_section())
        if _published_ports(command)
    ]
    mounts = [serve[index + 1] for index, token in enumerate(serve) if token == "-v"]

    assert serve[-1] == "openmed-proxy:local"
    assert "--tmpfs" in serve and "/tmp" in serve
    assert "openmed-proxy-cache:/home/nonroot/.cache" in mounts
    assert all(mount.endswith(":ro") for mount in mounts if mount.startswith("./"))
    assert "docker build -f Dockerfile.proxy -t openmed-proxy:local ." in _docs()


def test_documented_container_config_serves_with_auth(tmp_path: Path) -> None:
    keys = tmp_path / "secrets" / "proxy-api-keys.json"
    keys.parent.mkdir()
    keys.write_text(
        json.dumps(
            [
                {
                    "id": "proxy",
                    "key_hash": hash_api_key(FAKE_KEY),
                    "scopes": ["pii:write"],
                }
            ]
        ),
        encoding="utf-8",
    )
    keys.chmod(0o400)
    path = tmp_path / "proxy.toml"
    path.write_text(_container_toml(), encoding="utf-8")

    config = load_privacy_proxy_config(path)
    prepared = prepare_privacy_proxy(config)

    assert config.listen.host == "0.0.0.0"
    assert config.listen.port == DEFAULT_LISTEN_PORT
    assert config.auth_enabled is True
    assert prepared.api_key_count == 1
    # The image has no Torch, so the redaction model needs an ONNX export.
    assert "onnx" in config.redaction_model
    body = {"messages": [{"role": "user", "content": "hello"}]}
    with TestClient(prepared.app, base_url="http://127.0.0.1:8787") as client:
        health = client.get("/health")
        anonymous = client.post("/v1/chat/completions", json=body)
        keyed = client.post(
            "/v1/chat/completions", json=body, headers={"x-api-key": FAKE_KEY}
        )
    # The same responses the workflow smoke expects from the running image.
    assert health.json() == {"status": "ok", "transport_configured": False}
    assert anonymous.status_code == 401
    assert keyed.status_code == 503
    assert "privacy_proxy_not_configured" in keyed.text


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


def test_workflow_builds_and_smokes_the_proxy_image_without_pushing() -> None:
    workflow = _workflow()
    jobs = workflow["jobs"]
    job = jobs["proxy-smoke"]
    steps = {step.get("name", ""): step for step in job["steps"]}
    build = steps["Build privacy-proxy image"]

    assert "Dockerfile.proxy" in workflow["on"]["pull_request"]["paths"]
    assert build["with"]["file"] == "Dockerfile.proxy"
    assert build["with"]["push"] == "false"
    assert build["with"]["load"] == "true"
    assert "linux/arm64" in job["strategy"]["matrix"]
    assert job.get("permissions", workflow["permissions"]) == {"contents": "read"}
    assert "proxy-smoke" not in jobs["publish"]["needs"]
    assert "Dockerfile.proxy" not in json.dumps(jobs["publish"])


def test_workflow_smoke_binds_loopback_and_checks_the_fail_closed_paths() -> None:
    steps = {
        step.get("name", ""): step
        for step in _workflow()["jobs"]["proxy-smoke"]["steps"]
    }
    smoke = steps["Smoke the proxy with a synthetic configuration"]["run"]
    image = steps["Check the image runs as non-root without Torch"]["run"]

    published = re.findall(r"(?:\s-p|--publish)[ =](\S*\d+:\d+)", smoke)
    assert published == ["127.0.0.1:8787:8787"]
    assert smoke.count("--read-only") == 3
    assert 'test "$status" -eq 2' in smoke
    assert 'test "$unauthenticated" = "401"' in smoke
    assert 'test "$refused" = "503"' in smoke
    assert "privacy_proxy_not_configured" in smoke
    assert "synthetic-ci-proxy-key-0001" in smoke
    assert '"65532:65532"' in image
    assert "find_spec('torch') is not None" in image


# ---------------------------------------------------------------------------
# The entrypoint without Torch
# ---------------------------------------------------------------------------


def test_proxy_check_runs_without_torch_or_transformers(tmp_path: Path) -> None:
    path = tmp_path / "proxy.toml"
    path.write_text("[listen]\nport = 8787\n", encoding="utf-8")
    script = textwrap.dedent(
        """
        import sys

        # A None entry makes the import fail and find_spec report the module
        # missing, as in an image without Torch or Transformers.
        sys.modules["torch"] = None
        sys.modules["transformers"] = None
        from openmed.cli import main

        code = main(["proxy", "check", "--config", sys.argv[1], "--json"])
        assert sys.modules["torch"] is None
        sys.exit(code)
        """
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HF_", "OPENMED_"))
    }
    env["OPENMED_PROFILE"] = "prod"
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT), env.get("PYTHONPATH")))
    )

    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    data = json.loads(result.stdout)["data"]
    assert data["valid"] is True
    assert data["routes"] == ["/v1/chat/completions", "/chat/completions"]

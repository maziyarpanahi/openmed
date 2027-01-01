"""The slim ``openmed[pii]`` extra de-identifies through ONNX Runtime only."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[3]
PYPROJECT = ROOT / "pyproject.toml"
LICENSE_POLICY = ROOT / "scripts" / "release" / "check_license_policy.py"
TINY_PII = ROOT / "tests" / "fixtures" / "onnx" / "tiny_pii"

PII_RUNTIME = {"numpy", "onnxruntime", "tokenizers"}
# filelock and fsspec reach the extra through tokenizers -> huggingface-hub;
# they are listed only to carry the same security floors as the other extras.
PII_SECURITY_FLOORS = {"filelock", "fsspec"}
HEAVY_RUNTIMES = {"torch", "transformers", "accelerate", "sentencepiece"}


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _extras() -> dict[str, list[str]]:
    with PYPROJECT.open("rb") as handle:
        return tomllib.load(handle)["project"]["optional-dependencies"]


def _names(requirements: list[str]) -> set[str]:
    policy = _load_module("openmed_license_policy_for_pii", LICENSE_POLICY)
    return {policy.dependency_name(requirement) for requirement in requirements}


def test_pii_extra_installs_onnx_runtime_without_torch() -> None:
    extras = _extras()
    assert "pii" in extras
    names = _names(extras["pii"])

    assert PII_RUNTIME <= names
    assert names <= PII_RUNTIME | PII_SECURITY_FLOORS
    assert not names & HEAVY_RUNTIMES


def test_pii_extra_keeps_the_tokenizers_major_cap() -> None:
    tokenizers = [req for req in _extras()["pii"] if req.startswith("tokenizers")]

    assert tokenizers == ["tokenizers>=0.15,<1"]


def test_pii_extra_dependencies_pass_the_license_policy() -> None:
    policy = _load_module("openmed_license_policy_for_pii", LICENSE_POLICY)

    results = [
        result
        for result in policy.audit_pyproject(PYPROJECT)
        if result.entry.group == "pii"
    ]

    assert {result.entry.name for result in results} == (
        PII_RUNTIME | PII_SECURITY_FLOORS
    )
    assert all(result.allowed for result in results)


def test_onnx_backend_availability_does_not_need_the_hub_client() -> None:
    from openmed.core.backends import OnnxBackend

    assert "huggingface_hub" not in OnnxBackend._RUNTIME_MODULES
    assert set(OnnxBackend._RUNTIME_MODULES) == PII_RUNTIME


def test_missing_backend_error_names_the_pii_extra(monkeypatch) -> None:
    from openmed.core import backends

    for backend_class in (
        backends.MLXBackend,
        backends.HuggingFaceBackend,
        backends.OnnxBackend,
    ):
        monkeypatch.setattr(backend_class, "is_available", lambda self: False)

    with pytest.raises(RuntimeError) as caught:
        backends.get_backend()

    assert "openmed[pii]" in str(caught.value)


def test_model_loader_points_core_only_installs_at_the_pii_extra(
    monkeypatch,
) -> None:
    from openmed.core import models
    from openmed.core.backends import OnnxBackend
    from openmed.core.config import OpenMedConfig
    from openmed.core.errors import MissingExtraError

    monkeypatch.setattr(models, "HF_AVAILABLE", False)
    monkeypatch.setattr(OnnxBackend, "is_available", lambda self: False)

    with pytest.raises(MissingExtraError) as caught:
        models.ModelLoader(OpenMedConfig())

    assert "openmed[pii]" in str(caught.value)


def test_model_loader_accepts_auto_backend_when_only_onnx_is_installed(
    monkeypatch,
) -> None:
    from openmed.core import models
    from openmed.core.backends import OnnxBackend
    from openmed.core.config import OpenMedConfig

    monkeypatch.setattr(models, "HF_AVAILABLE", False)
    monkeypatch.setattr(OnnxBackend, "is_available", lambda self: True)

    loader = models.ModelLoader(OpenMedConfig())

    assert loader.config.backend is None


def test_onnx_runtime_import_error_names_the_pii_extra(monkeypatch) -> None:
    from openmed.onnx import inference

    monkeypatch.setitem(sys.modules, "onnxruntime", None)

    with pytest.raises(ImportError) as caught:
        inference._load_runtime_dependencies()

    assert "openmed[pii]" in str(caught.value)


# A ``None`` entry in ``sys.modules`` makes ``import torch`` raise ImportError
# and ``importlib.util.find_spec("torch")`` return None, which is exactly what
# an environment without Torch or Transformers looks like to OpenMed.
_DEIDENTIFY_WITHOUT_TORCH = r"""
import json
import sys

HEAVY = ("torch", "transformers")
for name in HEAVY:
    sys.modules[name] = None

import openmed
from openmed.core.offline import network_blocked_if_offline

text = (
    "Patient Avery Quill lives at 12 Lantern Way in Northbridge. "
    "Email avery.quill@example.org or phone 555-0100."
)
with network_blocked_if_offline(local_only=True):
    result = openmed.deidentify(text, model_name=sys.argv[1], method="mask")

loaded = sorted(
    name
    for name in sys.modules
    if name.split(".")[0] in HEAVY and sys.modules[name] is not None
)
print(json.dumps({
    "deidentified": result.deidentified_text,
    "labels": sorted({entity.label for entity in result.pii_entities}),
    "heavy_modules": loaded,
}))
"""


SYNTHETIC_IDENTIFIERS = (
    "Avery",
    "Quill",
    "Lantern",
    "Northbridge",
    "avery.quill@example.org",
    "555-0100",
)

_REDACT_CLI_WITHOUT_TORCH = r"""
import json
import sys

HEAVY = ("torch", "transformers")
for name in HEAVY:
    sys.modules[name] = None

from openmed.cli import main
from openmed.core.offline import network_blocked_if_offline

source, target, model = sys.argv[1:4]
with network_blocked_if_offline(local_only=True):
    code = main(["redact", source, target, "--model", model])

loaded = sorted(
    name
    for name in sys.modules
    if name.split(".")[0] in HEAVY and sys.modules[name] is not None
)
print(json.dumps({"exit_code": code, "heavy_modules": loaded}))
"""


def _offline_env(tmp_path: Path) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HF_", "OPENMED_"))
    }
    env.update(
        {
            "HF_HOME": str(tmp_path / "hf-home"),
            "HF_HUB_OFFLINE": "1",
            "OPENMED_CACHE_DIR": str(tmp_path / "openmed-cache"),
            "OPENMED_OFFLINE": "1",
            "PYTHONPATH": str(ROOT),
        }
    )
    return env


def _run(script: str, *args: str, tmp_path: Path) -> dict[str, object]:
    completed = subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=tmp_path,
        env=_offline_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_deidentify_runs_on_the_pii_runtime_without_torch(tmp_path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")

    payload = _run(_DEIDENTIFY_WITHOUT_TORCH, str(TINY_PII), tmp_path=tmp_path)

    assert payload["heavy_modules"] == []
    for identifier in SYNTHETIC_IDENTIFIERS:
        assert identifier not in payload["deidentified"]
    assert {"email", "first_name", "last_name", "phone_number"} <= set(
        payload["labels"]
    )


def test_redact_cli_runs_on_the_pii_runtime_without_torch(tmp_path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    source = tmp_path / "note.txt"
    source.write_text(
        "Patient Avery Quill lives at 12 Lantern Way in Northbridge.\n"
        "Email avery.quill@example.org or phone 555-0100.\n",
        encoding="utf-8",
    )
    target = tmp_path / "note.redacted.txt"

    payload = _run(
        _REDACT_CLI_WITHOUT_TORCH,
        str(source),
        str(target),
        str(TINY_PII),
        tmp_path=tmp_path,
    )

    assert payload == {"exit_code": 0, "heavy_modules": []}
    redacted = target.read_text(encoding="utf-8")
    for identifier in SYNTHETIC_IDENTIFIERS:
        assert identifier not in redacted
    assert redacted.count("\n") == 2

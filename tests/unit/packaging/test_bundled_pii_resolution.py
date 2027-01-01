"""Default English PII model resolution through the companion wheel."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from openmed.core import bundled_pii
from openmed.core.bundled_pii import (
    BundledModelIntegrityError,
    default_english_pii_model,
    load_bundled_pii_model,
    resolve_onnx_pii_model,
)
from openmed.core.errors import MissingExtraError, ModelLoadError
from openmed.core.offline import network_blocked_if_offline
from tests.fixtures.onnx.companion import (
    COMPANION_ROOT,
    SYNTHETIC_REPO_ID,
    SYNTHETIC_REVISION,
    TINY_FILES,
    TINY_PII,
    install_synthetic_companion,
    synthetic_manifest,
)

ROOT = Path(__file__).resolve().parents[3]
MODULE = "openmed_pii_model_en"
SYNTHETIC_IDENTIFIERS = (
    "Avery",
    "Quill",
    "Lantern",
    "Northbridge",
    "avery.quill@example.org",
    "555-0100",
)


@pytest.fixture
def no_companion(monkeypatch):
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    bundled_pii.clear_verification_cache()
    yield
    sys.modules.pop(MODULE, None)
    bundled_pii.clear_verification_cache()


@pytest.fixture
def companion(tmp_path, monkeypatch, no_companion):
    package = install_synthetic_companion(tmp_path / "site")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    return package


def _flip_last_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[-2] ^= 0x01
    path.write_bytes(bytes(data))


def test_default_model_resolves_to_the_bundled_directory_offline(companion):
    with network_blocked_if_offline(local_only=True):
        target, source = resolve_onnx_pii_model(default_english_pii_model())

    assert Path(target) == companion / "model"
    assert source == {
        "source": "bundled",
        "distribution": "openmed-pii-model-en",
        "version": "0.1.0",
        "repo_id": SYNTHETIC_REPO_ID,
        "revision": SYNTHETIC_REVISION,
        "variant": "int8",
        "qualification": "not_qualified",
    }
    assert str(companion) not in json.dumps(source)


def test_explicit_model_ids_and_paths_are_left_unchanged(companion):
    hub_target, hub_source = resolve_onnx_pii_model(
        "OpenMed/Example-PII-onnx", revision="abc123"
    )
    local_target, local_source = resolve_onnx_pii_model(str(TINY_PII))

    assert hub_target == "OpenMed/Example-PII-onnx"
    assert hub_source == {
        "source": "hub",
        "repo_id": "OpenMed/Example-PII-onnx",
        "revision": "abc123",
    }
    assert local_target == str(TINY_PII)
    assert local_source == {"source": "local"}


def test_tampered_bundled_file_fails_digest_verification(companion, tmp_path):
    _flip_last_byte(companion / "model" / "tokenizer.json")

    with pytest.raises(BundledModelIntegrityError) as caught:
        load_bundled_pii_model()

    error = caught.value
    assert isinstance(error, ModelLoadError)
    assert error.details["files"] == ["tokenizer.json"]
    assert error.details["reason"] == "bundled_model_integrity"
    assert "sha256" in str(error)
    assert "--force-reinstall openmed-pii-model-en" in str(error)
    assert str(tmp_path) not in str(error)
    assert str(tmp_path) not in json.dumps(error.to_dict())


def test_missing_bundled_file_is_reported_by_name(companion):
    (companion / "model" / "config.json").unlink()

    with pytest.raises(BundledModelIntegrityError) as caught:
        load_bundled_pii_model()

    assert caught.value.details["files"] == ["config.json"]


def test_malformed_manifest_entry_is_rejected(companion):
    manifest = synthetic_manifest()
    manifest["files"][0]["path"] = "../outside.onnx"
    (companion / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(BundledModelIntegrityError) as caught:
        load_bundled_pii_model()

    assert caught.value.details["files"] == ["manifest.json"]
    assert "outside" not in str(caught.value)


def test_digests_are_checked_once_until_a_file_changes(companion, monkeypatch):
    calls: list[str] = []
    real_sha256 = bundled_pii._sha256

    def counting_sha256(path):
        calls.append(path.name)
        return real_sha256(path)

    monkeypatch.setattr(bundled_pii, "_sha256", counting_sha256)

    load_bundled_pii_model()
    load_bundled_pii_model()
    assert sorted(calls) == sorted(TINY_FILES)

    target = companion / "model" / "config.json"
    stat = target.stat()
    os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    load_bundled_pii_model()
    assert len(calls) == 2 * len(TINY_FILES)


def test_default_model_without_companion_fails_before_any_network_call(
    no_companion, monkeypatch
):
    monkeypatch.setattr(bundled_pii, "companion_installed", lambda: False)

    with network_blocked_if_offline(local_only=True):
        with pytest.raises(MissingExtraError) as caught:
            resolve_onnx_pii_model(default_english_pii_model())

    assert "pip install openmed-pii-model-en" in str(caught.value)
    assert caught.value.package == "openmed-pii-model-en"


def test_auto_backend_never_masks_a_bundled_integrity_error(no_companion):
    from openmed.core import models
    from openmed.core.config import OpenMedConfig

    error = BundledModelIntegrityError("synthetic integrity failure")

    class FailingBackend:
        def create_pipeline(self, *args, **kwargs):
            raise error

    loader = models.ModelLoader.__new__(models.ModelLoader)
    loader.config = OpenMedConfig()
    loader._models, loader._tokenizers, loader._pipelines = {}, {}, {}
    with (
        patch.object(models, "HF_AVAILABLE", True),
        patch("openmed.core.backends.get_backend", return_value=FailingBackend()),
        patch.object(
            models.ModelLoader,
            "_create_hf_pipeline",
            side_effect=AssertionError("HF fallback must not run"),
        ),
    ):
        with pytest.raises(BundledModelIntegrityError) as caught:
            loader.create_pipeline("OpenMed/synthetic-model")

    assert caught.value is error


def test_auto_backend_failure_propagates_when_transformers_is_missing(no_companion):
    from openmed.core import models
    from openmed.core.config import OpenMedConfig

    class FailingBackend:
        def create_pipeline(self, *args, **kwargs):
            raise FileNotFoundError("synthetic missing graph")

    loader = models.ModelLoader.__new__(models.ModelLoader)
    loader.config = OpenMedConfig()
    loader._models, loader._tokenizers, loader._pipelines = {}, {}, {}
    with (
        patch.object(models, "HF_AVAILABLE", False),
        patch("openmed.core.backends.get_backend", return_value=FailingBackend()),
    ):
        with pytest.raises(FileNotFoundError):
            loader.create_pipeline("OpenMed/synthetic-model")


# ``None`` in sys.modules blocks the import and makes find_spec return None.
_DEFAULT_DEIDENTIFY = r"""
import json
import sys

for name in ("torch", "transformers"):
    sys.modules[name] = None

from openmed.cli import main
from openmed.core.offline import network_blocked_if_offline
import openmed

mode = sys.argv[1]
text = (
    "Patient Avery Quill lives at 12 Lantern Way in Northbridge. "
    "Email avery.quill@example.org or phone 555-0100."
)
with network_blocked_if_offline(local_only=True):
    if mode == "api":
        result = openmed.deidentify(text, method="mask")
        print(json.dumps({
            "text": result.deidentified_text,
            "source": result.metadata.get("model_source"),
        }))
    else:
        code = main(["redact", sys.argv[2], sys.argv[3]])
        print(json.dumps({"exit_code": code}))
"""


def _build_and_install_wheel(tmp_path: Path) -> Path:
    spec = importlib.util.spec_from_file_location(
        "openmed_pii_model_en_builder_for_resolution",
        COMPANION_ROOT / "build_wheel.py",
    )
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = builder
    spec.loader.exec_module(builder)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(synthetic_manifest()), encoding="utf-8")
    manifest = builder.load_manifest(manifest_path)
    wheel, _ = builder.build_wheel(
        manifest, builder.local_sources(manifest, TINY_PII), tmp_path / "dist"
    )
    site = tmp_path / "site"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)
    return site


def _run(site: Path, tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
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
            "PYTHONPATH": os.pathsep.join([str(site), str(ROOT)]),
        }
    )
    return subprocess.run(
        [sys.executable, "-c", _DEFAULT_DEIDENTIFY, *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


def test_first_default_deidentify_uses_the_installed_wheel_offline(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    site = _build_and_install_wheel(tmp_path)

    completed = _run(site, tmp_path, "api")

    assert completed.returncode == 0, completed.stderr[-2000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    for identifier in SYNTHETIC_IDENTIFIERS:
        assert identifier not in payload["text"]
    assert payload["source"]["source"] == "bundled"
    assert payload["source"]["repo_id"] == SYNTHETIC_REPO_ID
    assert str(tmp_path) not in json.dumps(payload["source"])


def test_default_redact_cli_uses_the_installed_wheel_offline(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    site = _build_and_install_wheel(tmp_path)
    source = tmp_path / "note.txt"
    source.write_text(
        "Patient Avery Quill lives at 12 Lantern Way in Northbridge.\n",
        encoding="utf-8",
    )
    target = tmp_path / "note.redacted.txt"

    completed = _run(site, tmp_path, "cli", str(source), str(target))

    assert completed.returncode == 0, completed.stderr[-2000:]
    assert json.loads(completed.stdout.strip().splitlines()[-1]) == {"exit_code": 0}
    redacted = target.read_text(encoding="utf-8")
    for identifier in ("Avery", "Quill", "Lantern", "Northbridge"):
        assert identifier not in redacted


def test_tampered_installed_wheel_stops_default_deidentify(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    site = _build_and_install_wheel(tmp_path)
    _flip_last_byte(site / MODULE / "model" / "tokenizer.json")

    completed = _run(site, tmp_path, "api")

    assert completed.returncode != 0
    assert "BundledModelIntegrityError" in completed.stderr
    assert "tokenizer.json" not in completed.stdout
    for identifier in SYNTHETIC_IDENTIFIERS:
        assert identifier not in completed.stderr

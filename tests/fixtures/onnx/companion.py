"""Lay out a synthetic ``openmed_pii_model_en`` companion package for tests.

The package uses the real module from ``packaging/pii-model-en`` and the tiny
synthetic ONNX classifier from ``tests/fixtures/onnx/tiny_pii``. It matches the
layout the companion wheel installs, so tests exercise the resolver without
model downloads.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
COMPANION_ROOT = ROOT / "packaging" / "pii-model-en"
COMPANION_MODULE_SOURCE = COMPANION_ROOT / "src" / "openmed_pii_model_en"
TINY_PII = Path(__file__).resolve().parent / "tiny_pii"
TINY_FILES = ("config.json", "model_int8.onnx", "tokenizer.json")
SYNTHETIC_REPO_ID = "OpenMed/synthetic-tiny-pii-onnx"
SYNTHETIC_REVISION = "0" * 40


def synthetic_manifest(source: Path = TINY_PII) -> dict:
    """Return the committed manifest re-pinned to the tiny synthetic files."""
    manifest = json.loads((COMPANION_ROOT / "manifest.json").read_text("utf-8"))
    manifest["model"]["repo_id"] = SYNTHETIC_REPO_ID
    manifest["model"]["revision"] = SYNTHETIC_REVISION
    manifest["files"] = [
        {
            "path": name,
            "sha256": hashlib.sha256((source / name).read_bytes()).hexdigest(),
            "size": (source / name).stat().st_size,
        }
        for name in TINY_FILES
    ]
    return manifest


def install_synthetic_companion(site: Path) -> Path:
    """Write the companion package under ``site`` and return its directory."""
    package = Path(site) / "openmed_pii_model_en"
    model = package / "model"
    model.mkdir(parents=True)
    for module in COMPANION_MODULE_SOURCE.glob("*.py"):
        shutil.copyfile(module, package / module.name)
    for name in TINY_FILES:
        shutil.copyfile(TINY_PII / name, model / name)
    (package / "manifest.json").write_text(
        json.dumps(synthetic_manifest(), indent=2) + "\n", encoding="utf-8"
    )
    return package

"""Bundled English PII ONNX model for the ``openmed[pii]`` install.

The wheel ships the model files under ``model/`` next to a ``manifest.json``
that pins the Hugging Face repository, revision, license and the sha256 digest
of every file. Importing this module reads only that manifest. It never loads
the model, imports ONNX Runtime or makes a network request.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

MANIFEST_FILE = "manifest.json"
MODEL_SUBDIR = "model"
_CHUNK_BYTES = 1024 * 1024


def package_dir() -> Path:
    """Return the installed package directory."""
    return Path(__file__).resolve().parent


def model_dir() -> Path:
    """Return the directory that holds the bundled ONNX model files.

    Returns:
        A directory inside the installed package. Pass it as ``model_name`` to
        ``openmed.deidentify`` or ``openmed redact --model``.
    """
    return package_dir() / MODEL_SUBDIR


@lru_cache(maxsize=1)
def _manifest_text() -> str:
    return (package_dir() / MANIFEST_FILE).read_text(encoding="utf-8")


def manifest() -> dict[str, Any]:
    """Return the packaged manifest: repo id, revision, license and digests."""
    return json.loads(_manifest_text())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path | None = None) -> list[str]:
    """Check every bundled file against the manifest.

    Args:
        root: Directory to check. Defaults to :func:`model_dir`.

    Returns:
        Sorted relative paths of files that are missing or whose size or
        sha256 digest differs from the manifest. An empty list means the
        bundle is intact. File contents are never returned.
    """
    base = Path(root) if root is not None else model_dir()
    failures: list[str] = []
    for entry in manifest()["files"]:
        relative = str(entry["path"])
        path = base / relative
        if not path.is_file():
            failures.append(relative)
            continue
        if path.stat().st_size != int(entry["size"]):
            failures.append(relative)
            continue
        if _sha256(path) != entry["sha256"]:
            failures.append(relative)
    return sorted(failures)


__version__ = str(manifest()["version"])

__all__ = [
    "MANIFEST_FILE",
    "MODEL_SUBDIR",
    "__version__",
    "manifest",
    "model_dir",
    "package_dir",
    "verify",
]

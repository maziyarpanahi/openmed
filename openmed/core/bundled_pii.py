"""Resolve the English PII model shipped in the ``openmed-pii-model-en`` wheel.

``openmed[pii]`` de-identifies through ONNX Runtime. When the companion wheel
is installed and the ONNX backend is asked for the default English PII model,
the model loads from the files inside that wheel once their sizes and sha256
digests match the packaged manifest. Nothing is downloaded. An explicit model
id or local path is passed through unchanged.

The default English model id names a PyTorch-only repository, so without the
companion the ONNX backend raises an actionable error instead of starting a
download that cannot succeed.

Every result carries value-free source metadata: ``bundled`` with the pinned
repository and revision, ``hub`` with the requested repository, or ``local``
without the path.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from .errors import MissingExtraError, ModelLoadError

COMPANION_MODULE = "openmed_pii_model_en"
COMPANION_DISTRIBUTION = "openmed-pii-model-en"
COMPANION_MANIFEST_SCHEMA = "openmed.pii_model_companion.v1"
SOURCE_BUNDLED = "bundled"
SOURCE_HUB = "hub"
SOURCE_LOCAL = "local"
_CHUNK_BYTES = 1024 * 1024

_VERIFIED: dict[tuple[Any, ...], "BundledPIIModel"] = {}
_VERIFIED_LOCK = threading.Lock()


class BundledModelIntegrityError(ModelLoadError):
    """A bundled model file is missing or differs from the packaged manifest.

    ``details`` lists the affected file names, the distribution and its
    version. It never contains file contents or local paths.
    """

    reason = "bundled_model_integrity"


@dataclass(frozen=True)
class BundledPIIModel:
    """A verified bundled PII model.

    Attributes:
        path: Directory that holds the verified model files.
        repo_id: Hugging Face repository the files were taken from.
        revision: Pinned repository revision.
        version: Installed companion distribution version.
        variant: ONNX graph variant, for example ``int8``.
        qualification: Qualification status recorded in the manifest.
    """

    path: Path
    repo_id: str
    revision: str
    version: str
    variant: str
    qualification: str

    def source_metadata(self) -> dict[str, str]:
        """Return value-free metadata describing where the model came from."""
        return {
            "source": SOURCE_BUNDLED,
            "distribution": COMPANION_DISTRIBUTION,
            "version": self.version,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "variant": self.variant,
            "qualification": self.qualification,
        }


def default_english_pii_model() -> str:
    """Return the model id that requests the default English PII model."""
    from .pii_i18n import DEFAULT_PII_MODELS

    return DEFAULT_PII_MODELS["en"]


def companion_installed() -> bool:
    """Return whether the companion package can be imported, without importing it."""
    try:
        return importlib.util.find_spec(COMPANION_MODULE) is not None
    except (ImportError, ValueError):
        return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _integrity_error(
    message: str, *, files: list[str], version: str
) -> BundledModelIntegrityError:
    return BundledModelIntegrityError(
        message,
        model_name=COMPANION_DISTRIBUTION,
        details={
            "reason": BundledModelIntegrityError.reason,
            "distribution": COMPANION_DISTRIBUTION,
            "version": version,
            "files": sorted(files),
        },
    )


def _manifest_entries(manifest: Mapping[str, Any], version: str) -> list[dict]:
    entries = manifest.get("files")
    if (
        manifest.get("schema_version") != COMPANION_MANIFEST_SCHEMA
        or not isinstance(entries, list)
        or not entries
    ):
        raise _integrity_error(
            f"The installed {COMPANION_DISTRIBUTION} manifest is not a supported "
            f"companion manifest. Reinstall {COMPANION_DISTRIBUTION}.",
            files=["manifest.json"],
            version=version,
        )
    checked: list[dict] = []
    for entry in entries:
        name = entry.get("path") if isinstance(entry, Mapping) else None
        if (
            not isinstance(name, str)
            or not name
            or "/" in name
            or "\\" in name
            or name.startswith(".")
            or not isinstance(entry.get("sha256"), str)
            or not isinstance(entry.get("size"), int)
        ):
            raise _integrity_error(
                f"The installed {COMPANION_DISTRIBUTION} manifest has a malformed "
                f"file entry. Reinstall {COMPANION_DISTRIBUTION}.",
                files=["manifest.json"],
                version=version,
            )
        checked.append(dict(entry))
    return checked


def load_bundled_pii_model() -> Optional[BundledPIIModel]:
    """Return the verified bundled English PII model, if the companion is installed.

    Digests are computed once per process for an unchanged set of files.

    Returns:
        The verified model, or ``None`` when the companion is not installed.

    Raises:
        BundledModelIntegrityError: If a bundled file is missing or its size
            or sha256 digest differs from the packaged manifest.
    """
    if not companion_installed():
        return None
    module = importlib.import_module(COMPANION_MODULE)
    manifest = module.manifest()
    version = str(manifest.get("version", "unknown"))
    entries = _manifest_entries(manifest, version)
    root = Path(module.model_dir())

    missing = [
        entry["path"] for entry in entries if not (root / entry["path"]).is_file()
    ]
    if missing:
        raise _integrity_error(
            f"{len(missing)} bundled model file(s) are missing from "
            f"{COMPANION_DISTRIBUTION} {version}. Reinstall it with "
            f"`pip install --force-reinstall {COMPANION_DISTRIBUTION}`.",
            files=missing,
            version=version,
        )
    stats = tuple((entry["path"], (root / entry["path"]).stat()) for entry in entries)
    cache_key = (
        str(root),
        tuple(
            (name, entry["sha256"], stat.st_size, stat.st_mtime_ns)
            for (name, stat), entry in zip(stats, entries)
        ),
    )
    with _VERIFIED_LOCK:
        cached = _VERIFIED.get(cache_key)
    if cached is not None:
        return cached

    mismatched = [
        entry["path"]
        for (_, stat), entry in zip(stats, entries)
        if stat.st_size != entry["size"]
        or _sha256(root / entry["path"]) != entry["sha256"]
    ]
    if mismatched:
        raise _integrity_error(
            f"{len(mismatched)} bundled model file(s) in {COMPANION_DISTRIBUTION} "
            f"{version} do not match the packaged sha256 digests. Reinstall it "
            f"with `pip install --force-reinstall {COMPANION_DISTRIBUTION}`.",
            files=mismatched,
            version=version,
        )

    model = manifest.get("model") if isinstance(manifest.get("model"), Mapping) else {}
    qualification = manifest.get("qualification")
    verified = BundledPIIModel(
        path=root,
        repo_id=str(model.get("repo_id", "unknown")),
        revision=str(model.get("revision", "unknown")),
        version=version,
        variant=str(manifest.get("variant", "unknown")),
        qualification=str(
            qualification.get("status", "unknown")
            if isinstance(qualification, Mapping)
            else "unknown"
        ),
    )
    with _VERIFIED_LOCK:
        _VERIFIED[cache_key] = verified
    return verified


def clear_verification_cache() -> None:
    """Forget cached digest checks so the next load re-hashes every file."""
    with _VERIFIED_LOCK:
        _VERIFIED.clear()


def resolve_onnx_pii_model(
    model_name: str, *, revision: Optional[str] = None
) -> tuple[str, dict[str, str]]:
    """Resolve what the ONNX backend should load for ``model_name``.

    Args:
        model_name: Requested model id or local path.
        revision: Hub revision used for a repository id.

    Returns:
        The model id or directory to load, and value-free source metadata.

    Raises:
        BundledModelIntegrityError: If the bundled files fail verification.
        MissingExtraError: If the default English model is requested and the
            companion is not installed.
    """
    if model_name == default_english_pii_model():
        bundled = load_bundled_pii_model()
        if bundled is not None:
            return str(bundled.path), bundled.source_metadata()
        raise MissingExtraError(
            "The default English PII model is published for PyTorch only, so the "
            "ONNX backend cannot load it. Install the bundled ONNX model with "
            f"`pip install {COMPANION_DISTRIBUTION}`, pass model_name= a local "
            "ONNX export directory, or install `openmed[hf]` for the PyTorch "
            "model.",
            package=COMPANION_DISTRIBUTION,
            feature="bundled English PII model for ONNX Runtime",
            extra="pii",
        )
    if Path(model_name).expanduser().exists():
        return model_name, {"source": SOURCE_LOCAL}
    return model_name, {
        "source": SOURCE_HUB,
        "repo_id": model_name,
        "revision": revision or "main",
    }


__all__ = [
    "COMPANION_DISTRIBUTION",
    "COMPANION_MODULE",
    "BundledModelIntegrityError",
    "BundledPIIModel",
    "clear_verification_cache",
    "companion_installed",
    "default_english_pii_model",
    "load_bundled_pii_model",
    "resolve_onnx_pii_model",
]

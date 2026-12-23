#!/usr/bin/env python3
"""Build the ``openmed-pii-model-en`` companion wheel reproducibly.

The wheel carries the English PII ONNX model that ``openmed[pii]`` resolves
locally. Model files are never committed: the build reads them from a local
directory (``--source-dir``) or, only when ``--fetch`` is passed, downloads
them from the Hugging Face revision pinned in ``manifest.json``. Every file must
match the committed size and sha256 digest before anything is written.

The writer uses only the standard library. Entries are sorted, timestamps come
from ``SOURCE_DATE_EPOCH`` (or 1980-01-01), and permissions are fixed, so two
builds from the same files produce byte-identical wheels with the same Python
and zlib. The build prints a JSON report with the wheel size and digest; it
never prints file contents, tokens or local paths.

Publishing the wheel is a maintainer step outside this script::

    python packaging/pii-model-en/build_wheel.py --fetch --out-dir dist/
    python packaging/pii-model-en/build_wheel.py --source-dir ./snapshot
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PACKAGE_ROOT / "manifest.json"
PACKAGE_SOURCE = PACKAGE_ROOT / "src" / "openmed_pii_model_en"
LICENSE_FILES = ("LICENSE", "NOTICE")

MANIFEST_SCHEMA_VERSION = "openmed.pii_model_companion.v1"
REPORT_SCHEMA_VERSION = "openmed.pii_model_companion.build_report.v1"
MODEL_SUBDIR = "model"
PYPI_DEFAULT_FILE_LIMIT_BYTES = 100 * 1024 * 1024
DEFAULT_DATE_TIME = (1980, 1, 1, 0, 0, 0)
FILE_MODE = 0o644
CHUNK_BYTES = 1024 * 1024
WHEEL_TAG = "py3-none-any"
GENERATOR = "openmed-pii-model-en build_wheel"
PROJECT_URL = "https://github.com/maziyarpanahi/openmed"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
_DISTRIBUTION = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_IMPORT_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")
_VERSION = re.compile(r"^\d+(?:\.\d+){1,3}$")
_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PERMISSIVE_LICENSES = frozenset({"apache-2.0", "mit", "bsd-3-clause"})

Downloader = Callable[..., str]


class BuildError(RuntimeError):
    """A build input failed validation.

    The message carries a reason code and, where useful, a manifest file name
    and digests. It never carries file contents.
    """

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


@dataclass(frozen=True)
class FileEntry:
    """One pinned model file."""

    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class Manifest:
    """Validated companion manifest."""

    raw: Mapping[str, Any]
    text: bytes
    distribution: str
    import_name: str
    version: str
    repo_id: str
    revision: str
    files: tuple[FileEntry, ...]

    @property
    def dist_info(self) -> str:
        return f"{self.import_name}-{self.version}.dist-info"

    @property
    def wheel_name(self) -> str:
        return f"{self.import_name}-{self.version}-{WHEEL_TAG}.whl"


def _require(condition: bool, code: str, detail: str = "") -> None:
    if not condition:
        raise BuildError(code, detail)


def load_manifest(path: Path = DEFAULT_MANIFEST) -> Manifest:
    """Load and validate a companion manifest.

    Args:
        path: Manifest JSON file.

    Returns:
        The validated manifest.

    Raises:
        BuildError: If a field is missing or malformed. The error names the
            field, never its value.
    """
    try:
        text = Path(path).read_bytes()
        raw = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BuildError("manifest_unreadable", type(exc).__name__) from None
    _require(isinstance(raw, dict), "manifest_invalid", "root")
    _require(
        raw.get("schema_version") == MANIFEST_SCHEMA_VERSION,
        "manifest_invalid",
        "schema_version",
    )
    for field, pattern in (
        ("distribution", _DISTRIBUTION),
        ("import_name", _IMPORT_NAME),
        ("version", _VERSION),
    ):
        value = raw.get(field)
        _require(
            isinstance(value, str) and bool(pattern.match(value)),
            "manifest_invalid",
            field,
        )
    _require(
        raw["distribution"].replace("-", "_") == raw["import_name"],
        "manifest_invalid",
        "import_name",
    )
    for field in ("summary", "requires_python", "license"):
        _require(
            isinstance(raw.get(field), str) and bool(raw[field].strip()),
            "manifest_invalid",
            field,
        )
    model = raw.get("model")
    _require(isinstance(model, dict), "manifest_invalid", "model")
    _require(
        isinstance(model.get("repo_id"), str)
        and bool(_REPO_ID.match(model["repo_id"])),
        "manifest_invalid",
        "model.repo_id",
    )
    _require(
        isinstance(model.get("revision"), str)
        and bool(_REVISION.match(model["revision"])),
        "manifest_invalid",
        "model.revision",
    )
    _require(
        str(model.get("license", "")).lower() in _PERMISSIVE_LICENSES,
        "manifest_invalid",
        "model.license",
    )
    entries = raw.get("files")
    _require(isinstance(entries, list) and bool(entries), "manifest_invalid", "files")
    files: list[FileEntry] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries):
        where = f"files[{index}]"
        _require(isinstance(entry, dict), "manifest_invalid", where)
        name = entry.get("path")
        _require(
            isinstance(name, str) and bool(_FILE_NAME.match(name)) and ".." not in name,
            "manifest_invalid",
            f"{where}.path",
        )
        _require(name not in seen, "manifest_invalid", f"{where}.path duplicate")
        seen.add(name)
        digest = entry.get("sha256")
        _require(
            isinstance(digest, str) and bool(_SHA256.match(digest)),
            "manifest_invalid",
            f"{where}.sha256",
        )
        size = entry.get("size")
        _require(
            isinstance(size, int) and not isinstance(size, bool) and size >= 0,
            "manifest_invalid",
            f"{where}.size",
        )
        files.append(FileEntry(name, digest, size))
    _require(
        any(item.path.endswith(".onnx") for item in files),
        "manifest_invalid",
        "files: no ONNX graph",
    )
    _require(
        any(item.path == "tokenizer.json" for item in files),
        "manifest_invalid",
        "files: no tokenizer.json",
    )
    return Manifest(
        raw=raw,
        text=text,
        distribution=raw["distribution"],
        import_name=raw["import_name"],
        version=raw["version"],
        repo_id=model["repo_id"],
        revision=model["revision"],
        files=tuple(sorted(files, key=lambda item: item.path)),
    )


def sha256_file(path: Path) -> str:
    """Return the hex sha256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_sources(manifest: Manifest, source_dir: Path) -> dict[str, Path]:
    """Map each manifest file to ``source_dir/<name>``."""
    base = Path(source_dir)
    return {entry.path: base / entry.path for entry in manifest.files}


def _default_downloader() -> Downloader:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise BuildError(
            "fetch_unavailable",
            "install huggingface_hub, or pass --source-dir",
        ) from None
    return hf_hub_download


def fetch_sources(
    manifest: Manifest,
    *,
    cache_dir: Path | None = None,
    downloader: Downloader | None = None,
) -> dict[str, Path]:
    """Download each pinned file from the manifest revision.

    Args:
        manifest: Validated manifest.
        cache_dir: Optional Hugging Face cache directory.
        downloader: ``hf_hub_download``-compatible callable; injected in tests.

    Returns:
        A mapping of manifest file name to downloaded local path.
    """
    download = downloader or _default_downloader()
    sources: dict[str, Path] = {}
    for entry in manifest.files:
        try:
            local = download(
                repo_id=manifest.repo_id,
                filename=entry.path,
                revision=manifest.revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
        except Exception as exc:
            raise BuildError(
                "fetch_failed", f"{entry.path}: {type(exc).__name__}"
            ) from None
        sources[entry.path] = Path(local)
    return sources


def verify_sources(manifest: Manifest, sources: Mapping[str, Path]) -> None:
    """Require every source file to match its committed size and digest.

    Raises:
        BuildError: ``source_missing``, ``size_mismatch`` or
            ``digest_mismatch`` naming the manifest file and digests.
    """
    for entry in manifest.files:
        path = sources.get(entry.path)
        if path is None or not Path(path).is_file():
            raise BuildError("source_missing", entry.path)
        size = Path(path).stat().st_size
        if size != entry.size:
            raise BuildError(
                "size_mismatch", f"{entry.path}: expected {entry.size}, got {size}"
            )
        actual = sha256_file(Path(path))
        if actual != entry.sha256:
            raise BuildError(
                "digest_mismatch",
                f"{entry.path}: expected sha256:{entry.sha256}, got sha256:{actual}",
            )


def _date_time() -> tuple[int, int, int, int, int, int]:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if not epoch:
        return DEFAULT_DATE_TIME
    try:
        stamp = time.gmtime(max(int(epoch), 315532800))
    except (ValueError, OverflowError):
        raise BuildError("invalid_source_date_epoch") from None
    return stamp[:6]


def _record_hash(digest: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _metadata(manifest: Manifest) -> bytes:
    raw = manifest.raw
    model = raw["model"]
    qualification = raw.get("qualification", {})
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {manifest.distribution}",
        f"Version: {manifest.version}",
        f"Summary: {raw['summary']}",
        f"License-Expression: {raw['license']}",
        *(f"License-File: {name}" for name in LICENSE_FILES),
        f"Requires-Python: {raw['requires_python']}",
        f"Project-URL: Source, {PROJECT_URL}",
        f"Project-URL: Model, https://huggingface.co/{manifest.repo_id}",
        "Classifier: Programming Language :: Python :: 3 :: Only",
        "Classifier: Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Description-Content-Type: text/markdown",
        "",
        f"# {manifest.distribution}",
        "",
        "English PII token-classification model in ONNX format for the",
        "`openmed[pii]` install. `openmed_pii_model_en.model_dir()` returns the",
        "directory that holds the model files.",
        "",
        f"- Model: `{manifest.repo_id}` at revision `{manifest.revision}`",
        f"- Model license: {model['license']}",
        f"- Variant: {raw.get('variant', 'unknown')}",
        f"- Qualification: {qualification.get('status', 'unknown')}",
        "",
        "See NOTICE for attribution and the qualification report.",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _wheel_file() -> bytes:
    return (
        "Wheel-Version: 1.0\n"
        f"Generator: {GENERATOR}\n"
        "Root-Is-Purelib: true\n"
        f"Tag: {WHEEL_TAG}\n"
    ).encode("utf-8")


def _zip_info(name: str, date_time: tuple[int, ...]) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=date_time)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (0o100000 | FILE_MODE) << 16
    return info


class _WheelWriter:
    def __init__(self, archive: zipfile.ZipFile, date_time: tuple[int, ...]):
        self._archive = archive
        self._date_time = date_time
        self.records: list[tuple[str, str, int]] = []

    def add_bytes(self, name: str, data: bytes) -> None:
        self._archive.writestr(_zip_info(name, self._date_time), data)
        self.records.append(
            (name, _record_hash(hashlib.sha256(data).digest()), len(data))
        )

    def add_file(self, name: str, path: Path) -> None:
        info = _zip_info(name, self._date_time)
        info.file_size = path.stat().st_size
        digest = hashlib.sha256()
        with path.open("rb") as source, self._archive.open(info, "w") as target:
            for chunk in iter(lambda: source.read(CHUNK_BYTES), b""):
                digest.update(chunk)
                target.write(chunk)
        self.records.append((name, _record_hash(digest.digest()), info.file_size))

    def add_record(self, name: str) -> None:
        buffer = io.StringIO()
        for path, digest, size in self.records:
            buffer.write(f"{path},{digest},{size}\n")
        buffer.write(f"{name},,\n")
        self._archive.writestr(
            _zip_info(name, self._date_time), buffer.getvalue().encode("utf-8")
        )


def build_wheel(
    manifest: Manifest,
    sources: Mapping[str, Path],
    out_dir: Path,
    *,
    package_source: Path = PACKAGE_SOURCE,
    license_root: Path = PACKAGE_ROOT,
) -> tuple[Path, dict[str, Any]]:
    """Verify sources and write the companion wheel.

    Args:
        manifest: Validated manifest.
        sources: Manifest file name to local path.
        out_dir: Directory for the wheel.
        package_source: Directory with the package's Python modules.
        license_root: Directory with ``LICENSE`` and ``NOTICE``.

    Returns:
        The wheel path and a value-free build report.

    Raises:
        BuildError: If a source file is missing or does not match the manifest.
    """
    verify_sources(manifest, sources)
    for name in LICENSE_FILES:
        _require((license_root / name).is_file(), "license_file_missing", name)
    modules = sorted(Path(package_source).glob("*.py"))
    _require(bool(modules), "package_source_missing", "no Python modules")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / manifest.wheel_name
    package = manifest.import_name
    dist_info = manifest.dist_info
    date_time = _date_time()

    fd, partial_name = tempfile.mkstemp(prefix=".partial-", suffix=".whl", dir=str(out))
    os.close(fd)
    partial = Path(partial_name)
    try:
        with zipfile.ZipFile(partial, "w") as archive:
            writer = _WheelWriter(archive, date_time)
            for module in modules:
                writer.add_bytes(f"{package}/{module.name}", module.read_bytes())
            for name in LICENSE_FILES:
                writer.add_bytes(
                    f"{package}/{name}", (license_root / name).read_bytes()
                )
            writer.add_bytes(f"{package}/manifest.json", manifest.text)
            for entry in manifest.files:
                writer.add_file(
                    f"{package}/{MODEL_SUBDIR}/{entry.path}", Path(sources[entry.path])
                )
            for name in LICENSE_FILES:
                writer.add_bytes(
                    f"{dist_info}/licenses/{name}", (license_root / name).read_bytes()
                )
            writer.add_bytes(f"{dist_info}/METADATA", _metadata(manifest))
            writer.add_bytes(f"{dist_info}/WHEEL", _wheel_file())
            writer.add_record(f"{dist_info}/RECORD")
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise

    wheel_bytes = target.stat().st_size
    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "distribution": manifest.distribution,
        "version": manifest.version,
        "wheel": target.name,
        "wheel_sha256": sha256_file(target),
        "wheel_bytes": wheel_bytes,
        "pypi_default_file_limit_bytes": PYPI_DEFAULT_FILE_LIMIT_BYTES,
        "fits_pypi_default_file_limit": wheel_bytes <= PYPI_DEFAULT_FILE_LIMIT_BYTES,
        "model": {"repo_id": manifest.repo_id, "revision": manifest.revision},
        "model_files": len(manifest.files),
        "model_bytes": sum(entry.size for entry in manifest.files),
        "qualification_status": manifest.raw.get("qualification", {}).get(
            "status", "unknown"
        ),
    }
    return target, report


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--source-dir",
        type=Path,
        help="Directory that already holds the pinned model files.",
    )
    source.add_argument(
        "--fetch",
        action="store_true",
        help="Download the pinned files from the Hugging Face Hub (network).",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    parser.add_argument(
        "--cache-dir", type=Path, default=None, help="Hugging Face cache for --fetch."
    )
    parser.add_argument(
        "--report", type=Path, default=None, help="Also write the JSON report here."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Build the wheel and print a JSON report.

    Returns:
        0 on success, 1 when an input fails validation.
    """
    args = build_parser().parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        if args.fetch:
            sources = fetch_sources(manifest, cache_dir=args.cache_dir)
        else:
            sources = local_sources(manifest, args.source_dir)
        _, report = build_wheel(manifest, sources, args.out_dir)
    except BuildError as exc:
        print(json.dumps({"error": exc.code, "detail": exc.detail}), file=sys.stderr)
        return 1
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

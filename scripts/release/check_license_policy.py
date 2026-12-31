#!/usr/bin/env python3
"""Fail closed when installable direct dependencies are not permissive."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Mapping, Sequence

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised by Python 3.10 CI
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYPROJECT = ROOT / "pyproject.toml"
ICU_RULES_PATH = Path("openmed/processing/resources/segmenter/indic_rules.json")
ICU_LICENSE_PATH = Path("openmed/processing/resources/segmenter/ICU.txt")
ICU_SOURCE_REPOSITORY = "https://github.com/unicode-org/icu"
ICU_SOURCE_REVISION = "0c5873f89bf64f6bbc0a24b84f07d79b25785a42"
ICU_SOURCE_PATH = "icu4c/source/data/brkitr/rules/char.txt"
ICU_SOURCE_COPYRIGHT = (
    "Copyright (C) 2002-2016, International Business Machines Corporation "
    "and others. All Rights Reserved."
)
ICU_SOURCE_RETRIEVED = "2026-07-28"
ICU_LICENSE_MARKERS = (
    "Copyright (C) 2002-2016, International Business Machines Corporation and others.",
    "ICU License - ICU 1.8.1 and later",
    "Copyright (c) 1995-2016 International Business Machines Corporation and others",
    "Permission is hereby granted, free of charge",
)

EXCLUDED_OPTIONAL_GROUPS = frozenset({"dev"})

ALLOWED_LICENSE_MARKERS = (
    "MIT",
    "APACHE-2.0",
    "APACHE SOFTWARE LICENSE",
    "BSD",
    "BSD-2-CLAUSE",
    "BSD-3-CLAUSE",
    "ISC",
    "MPL-2.0",
    "MOZILLA PUBLIC LICENSE 2.0",
    "HPND",
    "HISTORICAL PERMISSION NOTICE AND DISCLAIMER",
)

DISALLOWED_LICENSE_MARKERS = (
    "AGPL",
    "AFFRO GENERAL PUBLIC LICENSE",
    "COMMONS CLAUSE",
    "ELASTIC",
    "GENERAL PUBLIC LICENSE",
    "GPL",
    "LGPL",
    "LESSER GENERAL PUBLIC LICENSE",
    "POLYFORM",
    "SERVER SIDE PUBLIC LICENSE",
    "SSPL",
)

GPL_BRIDGE_EXCEPTIONS = {
    "extract-msg": "GPL-3.0-only; optional out-of-process Outlook MSG bridge",
    "sdcmicro": "GPL-2.0-only; optional out-of-process disclosure-control bridge",
}

REVIEWED_LICENSES = {
    "sherpa-onnx": "Apache-2.0",
    "psutil": "BSD-3-Clause",
    "accelerate": "Apache-2.0",
    "adlfs": "BSD-3-Clause",
    "aiohttp": "Apache-2.0 AND MIT",
    "apache-airflow": "Apache-2.0",
    "apache-beam": "Apache-2.0",
    "auto-gptq": "MIT",
    "autoawq": "MIT",
    "banks": "MIT",
    "click": "BSD-3-Clause",
    "confluent-kafka": "Apache-2.0",
    "coremltools": "BSD-3-Clause",
    "cryptography": "Apache-2.0 OR BSD-3-Clause",
    "dagster": "Apache-2.0",
    "dask": "BSD-3-Clause",
    "datasets": "Apache-2.0",
    "duckdb": "MIT",
    "easyocr": "Apache-2.0",
    "extract-msg": "GPL-3.0-only",
    "faker": "MIT",
    "fastapi": "MIT",
    # 3.20.3 uses Unlicense; the patched 4.x line uses MIT.
    "filelock": "MIT OR Unlicense",
    "fsspec": "BSD-3-Clause",
    "gcsfs": "BSD-3-Clause",
    "gitpython": "BSD-3-Clause",
    "gliclass": "Apache-2.0",
    "gliner": "Apache-2.0",
    "gliformer": "Apache-2.0",
    "gliner2": "Apache-2.0",
    "grpcio": "Apache-2.0",
    "grpcio-health-checking": "Apache-2.0",
    "griffe": "ISC",
    "h2": "MIT",
    "hanlp": "Apache-2.0",
    "haystack-ai": "Apache-2.0",
    "hnswlib": "Apache-2.0",
    "huggingface-hub": "Apache-2.0",
    "httpx": "BSD-3-Clause",
    "indic-nlp-library": "MIT",
    "jieba": "MIT",
    "jinja2": "BSD-3-Clause",
    "jsonschema": "MIT",
    "kopf": "MIT",
    "langchain-core": "MIT",
    "langgraph": "MIT",
    "langgraph-sdk": "MIT",
    "llama-index-core": "MIT",
    "markdown-it-py": "MIT",
    "mako": "MIT",
    "mcp": "MIT",
    "medspacy": "MIT",
    "mkdocs": "BSD-2-Clause",
    "mkdocs-git-revision-date-localized-plugin": "MIT",
    "mkdocs-llmstxt": "ISC",
    "mkdocs-material": "MIT",
    "mkdocs-minify-plugin": "MIT",
    "mkdocs-static-i18n": "MIT",
    "mkdocstrings": "ISC",
    "mlx": "MIT",
    "mlx-lm": "MIT",
    "mlx-whisper": "MIT",
    "mlx-vlm": "MIT",
    "nbformat": "BSD-3-Clause",
    "nncf": "Apache-2.0",
    "multidict": "Apache-2.0",
    "numpy": "BSD-3-Clause",
    "oauthlib": "BSD-3-Clause",
    "onnx": "Apache-2.0",
    "onnxruntime": "MIT",
    "pkuseg": "MIT",
    "onnxscript": "MIT",
    "opencc": "Apache-2.0",
    "opentelemetry-api": "Apache-2.0",
    "opentelemetry-exporter-otlp-proto-http": "Apache-2.0",
    "opentelemetry-sdk": "Apache-2.0",
    "openpyxl": "MIT",
    "openvino": "Apache-2.0",
    "paddleocr": "Apache-2.0",
    "pandas": "BSD-3-Clause",
    "pdfplumber": "MIT",
    "pg8000": "BSD-3-Clause",
    "philter-ucsf": "BSD-3-Clause",
    "piexif": "MIT",
    "pillow": "HPND",
    "pikepdf": "MPL-2.0",
    "polars": "MIT",
    "prefect": "Apache-2.0",
    "presidio-analyzer": "MIT",
    "pyarrow": "Apache-2.0",
    # Reviewed against pyasn1/pyasn1 v0.6.5 LICENSE.rst (two-clause BSD).
    "pyasn1": "BSD-2-Clause",
    "pycld2": "Apache-2.0",
    "protobuf": "BSD-3-Clause",
    "pymongo": "Apache-2.0",
    "pydicom": "MIT",
    "pydeid": "MIT",
    "pypinyin": "MIT",
    "pyyaml": "MIT",
    "pymdown-extensions": "MIT",
    "pysbd": "MIT",
    "pyspark": "Apache-2.0",
    "tomli": "MIT",
    "python-doctr": "Apache-2.0",
    "pytesseract": "Apache-2.0",
    "python-docx": "MIT",
    "python-pptx": "MIT",
    "quickumls": "MIT",
    "rapidfuzz": "MIT",
    "ray": "Apache-2.0",
    "rich": "MIT",
    "s3fs": "BSD-3-Clause",
    "safetensors": "Apache-2.0",
    "scrubadub": "Apache-2.0",
    "scikit-learn": "BSD-3-Clause",
    "scispacy": "Apache-2.0",
    "semver": "BSD-3-Clause",
    "setuptools": "MIT",
    "snowflake-snowpark-python": "Apache-2.0",
    "spacy": "MIT",
    "sqlalchemy": "MIT",
    "strawberry-graphql": "MIT",
    "tiktoken": "MIT",
    "tinytag": "MIT",
    "tokenizers": "Apache-2.0",
    "torch": "BSD-3-Clause",
    "transformers": "Apache-2.0",
    "typer": "MIT",
    "uvicorn": "BSD-3-Clause",
    "yasbd-lib": "MPL-2.0",
}

NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")
RESTRICTED_VOCAB_DATA_MARKERS = (
    "cpt",
    "mrconso",
    "mrrel",
    "mrsty",
    "sct2",
    "snomed",
    "umls",
)
RESTRICTED_VOCAB_DATA_SUFFIXES = frozenset(
    {
        ".arrow",
        ".bz2",
        ".csv",
        ".db",
        ".gz",
        ".json",
        ".jsonl",
        ".parquet",
        ".rrf",
        ".sqlite",
        ".sqlite3",
        ".tsv",
        ".txt",
        ".xml",
        ".xz",
        ".zip",
    }
)


# Read only a bounded prefix, regardless of the filename or media type. The
# extra byte distinguishes a complete small fixture from a truncated prefix.
VOCAB_PREFIX_BYTES = 64 * 1024
REVIEWED_SYNTHETIC_VOCAB_DIGESTS: Mapping[str, str] = {}
# All checked-in Docker recipes use the repository as their build context.
# Keep generated environments and build output out of the working-tree scan;
# the explicitly supplied release archives are audited separately.
VOCAB_SCAN_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".hypothesis",
        ".build",
        "node_modules",
    }
)
VOCAB_SCAN_EXCLUDED_ROOTS = frozenset(
    {"dist", "build", "site", "docs/site", "tmp", "vulnerability-reports"}
)
RF2_HEADER = b"id\teffectiveTime\tactive\tmoduleId"
RESTRICTED_RRF_SAB_PREFIXES = ("SNOMEDCT", "CPT", "CPT4", "UMLS")
CPT_CODE_HEADER_FIELDS = frozenset({"CPT", "CPT4", "CPT_CODE", "CPT4_CODE", "CPTCODE"})
CPT_DESCRIPTION_HEADER_FIELDS = frozenset(
    {
        "DESCRIPTION",
        "DESCRIPTOR",
        "SHORT_DESCRIPTION",
        "LONG_DESCRIPTION",
        "MEDIUM_DESCRIPTION",
        "SHORT_DESCRIPTOR",
        "LONG_DESCRIPTOR",
        "MEDIUM_DESCRIPTOR",
        "SHORT_DESC",
        "LONG_DESC",
        "MEDIUM_DESC",
    }
)


@dataclass(frozen=True)
class RequirementEntry:
    """A direct requirement declared in project metadata."""

    group: str
    requirement: str
    name: str


@dataclass(frozen=True)
class LicenseAuditResult:
    """License policy decision for one direct requirement."""

    entry: RequirementEntry
    license_text: str
    allowed: bool
    reason: str


def normalize_name(name: str) -> str:
    """Normalize package names according to PEP 503."""

    return re.sub(r"[-_.]+", "-", name).lower()


def dependency_name(requirement: str) -> str:
    """Extract the distribution name from a PEP 508 requirement string."""

    match = NAME_RE.match(requirement)
    if not match:
        raise ValueError(
            f"Cannot parse dependency name from requirement: {requirement!r}"
        )
    return normalize_name(match.group(1))


def iter_installable_requirements(
    pyproject: Mapping[str, object],
) -> list[RequirementEntry]:
    """Return direct non-dev dependencies from project metadata."""

    project = pyproject.get("project", {})
    if not isinstance(project, dict):
        raise ValueError("pyproject.toml is missing a [project] table")

    entries: list[RequirementEntry] = []

    dependencies = project.get("dependencies", [])
    if dependencies:
        if not isinstance(dependencies, list):
            raise ValueError("[project].dependencies must be a list")
        entries.extend(
            RequirementEntry(
                "default", str(requirement), dependency_name(str(requirement))
            )
            for requirement in dependencies
        )

    optional_dependencies = project.get("optional-dependencies", {})
    if optional_dependencies:
        if not isinstance(optional_dependencies, dict):
            raise ValueError("[project.optional-dependencies] must be a table")
        for group, requirements in sorted(optional_dependencies.items()):
            if normalize_name(str(group)) in EXCLUDED_OPTIONAL_GROUPS:
                continue
            if not isinstance(requirements, list):
                raise ValueError(
                    f"[project.optional-dependencies].{group} must be a list"
                )
            entries.extend(
                RequirementEntry(
                    str(group), str(requirement), dependency_name(str(requirement))
                )
                for requirement in requirements
            )

    return entries


def read_pyproject(path: Path) -> dict[str, object]:
    """Load a pyproject file as TOML."""

    with path.open("rb") as handle:
        return tomllib.load(handle)


def installed_license_text(name: str) -> str | None:
    """Resolve license text from installed distribution metadata, when available."""

    try:
        distribution = importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None

    package_metadata = distribution.metadata
    candidates: list[str] = []

    for field in ("License-Expression", "License"):
        value = package_metadata.get(field)
        if value:
            candidates.append(value)

    for classifier in package_metadata.get_all("Classifier") or []:
        if classifier.startswith("License ::"):
            candidates.append(classifier)

    return " ; ".join(candidates) if candidates else None


def resolve_license(
    name: str,
    reviewed_licenses: Mapping[str, str] = REVIEWED_LICENSES,
) -> str:
    """Resolve a direct dependency license from review data or package metadata."""

    normalized = normalize_name(name)
    if normalized in reviewed_licenses:
        return reviewed_licenses[normalized]
    return installed_license_text(normalized) or ""


def contains_marker(license_text: str, markers: Sequence[str]) -> bool:
    """Return true when license text includes one of the normalized markers."""

    normalized = license_text.upper().replace("_", "-")
    return any(marker in normalized for marker in markers)


def is_allowed_license(name: str, license_text: str) -> tuple[bool, str]:
    """Classify license text against the permissive-only policy."""

    normalized_name = normalize_name(name)
    if not license_text:
        return False, "license could not be resolved; add a reviewed license entry"

    has_disallowed = contains_marker(license_text, DISALLOWED_LICENSE_MARKERS)
    has_allowed = contains_marker(license_text, ALLOWED_LICENSE_MARKERS)
    is_bridge_exception = normalized_name in GPL_BRIDGE_EXCEPTIONS

    if is_bridge_exception and has_disallowed and "ELASTIC" not in license_text.upper():
        return (
            True,
            f"allowed only as bridge exception: {GPL_BRIDGE_EXCEPTIONS[normalized_name]}",
        )

    if has_disallowed:
        return False, "license is not allowed for bundled or in-process dependencies"

    if has_allowed:
        return True, "permissive license"

    return False, "license is outside the MIT/Apache-2.0/BSD/ISC allowlist"


def audit_pyproject(
    pyproject_path: Path = DEFAULT_PYPROJECT,
    reviewed_licenses: Mapping[str, str] = REVIEWED_LICENSES,
) -> list[LicenseAuditResult]:
    """Audit direct installable dependencies declared by a pyproject file."""

    pyproject = read_pyproject(pyproject_path)
    results: list[LicenseAuditResult] = []

    for entry in iter_installable_requirements(pyproject):
        license_text = resolve_license(entry.name, reviewed_licenses)
        allowed, reason = is_allowed_license(entry.name, license_text)
        results.append(LicenseAuditResult(entry, license_text, allowed, reason))

    return results


def _restricted_vocab_name(name: str) -> bool:
    normalized = name.lower().replace("\\", "/")
    return Path(normalized).suffix in RESTRICTED_VOCAB_DATA_SUFFIXES and any(
        marker in normalized for marker in RESTRICTED_VOCAB_DATA_MARKERS
    )


def _restricted_vocab_signature(prefix: bytes) -> bool:
    """Recognize RF2, restricted MRCONSO sources and CPT descriptor tables."""
    # These are text record formats. Do not decode binary payloads or report
    # their contents. A UTF-8 BOM and CRLF do not change the classification.
    lines = prefix.removeprefix(b"\xef\xbb\xbf").splitlines()
    first = next((line.strip() for line in lines if line.strip()), b"")
    if first == RF2_HEADER or first.startswith(RF2_HEADER + b"\t"):
        return True

    for line in lines:
        if line.count(b"|") not in (17, 18):
            continue
        fields = line.split(b"|")
        if len(fields) == 19 and fields[-1] == b"":
            fields.pop()
        if len(fields) != 18:
            continue
        sab = fields[11].decode("ascii", errors="ignore").strip().upper()
        if any(
            sab == source or sab.startswith(source + "_")
            for source in RESTRICTED_RRF_SAB_PREFIXES
        ):
            return True

    # Require a CPT-specific column and a descriptor column. Generic
    # numeric-code/description tables (e.g. postal or public vocabulary
    # lists) are not evidence of CPT data.
    header = {
        re.sub(r"[ -]+", "_", field.strip(' "').upper())
        for field in re.split(r"[\t,|]", first.decode("utf-8", errors="ignore"))
    }
    if header & CPT_CODE_HEADER_FIELDS and header & CPT_DESCRIPTION_HEADER_FIELDS:
        return True

    # Recognize headerless descriptor exports too, without guessing from a
    # single generic numeric code. Repeated aligned 28/48-character fields
    # are characteristic of the fixed-field format; a repeated delimited
    # five-character code layout that includes a CPT-style F/T/U suffix is
    # characteristic of the tab/pipe format.
    records = 0
    suffixed = False
    fixed_widths: dict[int, int] = {}
    for line in lines:
        match = re.fullmatch(rb"(\d{4}[\dFTU])[\t| ]+([^\t|]+)", line)
        if match and re.search(rb"[A-Za-z]", match[2]):
            records += 1
            suffixed |= match[1].endswith((b"F", b"T", b"U"))
            # Fixed records have uniform field widths, including padding.
            if line[5:6] == b" " and len(line) in (5 + 1 + 28, 5 + 1 + 48):
                width = len(line)
                fixed_widths[width] = fixed_widths.get(width, 0) + 1
        else:
            records = 0
            suffixed = False
            fixed_widths.clear()
        if records >= 3 and (
            suffixed or any(count >= 3 for count in fixed_widths.values())
        ):
            return True
    return False


def _restricted_vocab_entry(name: str, handle: BinaryIO) -> bool:
    prefix = handle.read(VOCAB_PREFIX_BYTES + 1)
    restricted = _restricted_vocab_name(name) or _restricted_vocab_signature(prefix)
    if not restricted:
        return False
    # Hash a complete small file only, never an arbitrary prefix of a larger
    # payload. The exact reviewed bytes may travel between a checkout and an
    # archive, but an appended or modified record must be reviewed again.
    return not (
        len(prefix) <= VOCAB_PREFIX_BYTES
        and hashlib.sha256(prefix).hexdigest() in REVIEWED_SYNTHETIC_VOCAB_DIGESTS
    )


def _raise_vocab_scan_error(error: OSError) -> None:
    raise error


def _iter_vocab_files(project_root: Path) -> Iterator[Path]:
    # The root Docker build context also contains files outside openmed,
    # tests/fixtures, docs and examples, so scan the checkout as a whole.
    # Do not follow links to files/directories outside the checkout.
    for directory, dirs, files in os.walk(
        project_root, followlinks=False, onerror=_raise_vocab_scan_error
    ):
        current = Path(directory)
        dirs[:] = sorted(
            name
            for name in dirs
            if name not in VOCAB_SCAN_EXCLUDED_DIRS
            and not name.startswith(".venv")
            and (current / name).relative_to(project_root).as_posix()
            not in VOCAB_SCAN_EXCLUDED_ROOTS
        )
        for name in sorted(files):
            path = current / name
            if path.is_symlink() or path.is_file():
                yield path


def audit_restricted_vocab_data(project_root: Path = ROOT) -> list[Path]:
    """Return checkout files that look like restricted vocabulary dumps."""
    findings: list[Path] = []
    for path in _iter_vocab_files(project_root):
        relative = path.relative_to(project_root)
        if path.is_symlink():
            # Retain the name check without opening a link outside the
            # checkout. A regular target in the checkout is scanned itself.
            if _restricted_vocab_name(relative.as_posix()):
                findings.append(relative)
            continue
        with path.open("rb") as handle:
            if _restricted_vocab_entry(relative.as_posix(), handle):
                findings.append(relative)
    return sorted(findings)


def audit_restricted_vocab_wheel(wheel_path: Path) -> list[str]:
    """Return restricted vocabulary data entries found in a built wheel."""
    if not wheel_path.is_file():
        raise FileNotFoundError(f"wheel does not exist: {wheel_path}")
    findings: list[str] = []
    with zipfile.ZipFile(wheel_path) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            with archive.open(entry) as handle:
                if _restricted_vocab_entry(entry.filename, handle):
                    findings.append(entry.filename)
    return sorted(findings)


def audit_restricted_vocab_sdist(sdist_path: Path) -> list[str]:
    """Return restricted vocabulary data entries found in a built sdist."""
    if not sdist_path.is_file():
        raise FileNotFoundError(f"sdist does not exist: {sdist_path}")
    findings: list[str] = []
    with tarfile.open(sdist_path, mode="r|*") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            handle = archive.extractfile(entry)
            if handle is None:
                raise ValueError("could not read source distribution archive entry")
            with handle:
                if _restricted_vocab_entry(entry.name, handle):
                    findings.append(entry.name)
    return sorted(findings)


def audit_bundled_license_notices(project_root: Path = ROOT) -> list[str]:
    """Return failures for bundled resources whose required notices are incomplete."""

    findings: list[str] = []
    rules_path = project_root / ICU_RULES_PATH
    license_path = project_root / ICU_LICENSE_PATH
    root_notice_path = project_root / "NOTICE"

    if not rules_path.is_file():
        return [f"missing bundled ICU rules: {ICU_RULES_PATH}"]
    if not license_path.is_file():
        findings.append(f"missing bundled ICU license: {ICU_LICENSE_PATH}")
    if not root_notice_path.is_file():
        findings.append("missing root NOTICE")

    try:
        rules = json.loads(rules_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        findings.append(f"invalid bundled ICU rules metadata: {exc}")
        rules = {}

    source = rules.get("source")
    if (
        rules.get("license") != "ICU"
        or rules.get("license_file") != ICU_LICENSE_PATH.name
        or not isinstance(source, dict)
        or source.get("repository") != ICU_SOURCE_REPOSITORY
        or source.get("revision") != ICU_SOURCE_REVISION
        or source.get("path") != ICU_SOURCE_PATH
        or source.get("copyright") != ICU_SOURCE_COPYRIGHT
        or source.get("retrieved") != ICU_SOURCE_RETRIEVED
        or not source.get("modifications")
    ):
        findings.append("bundled Indic rules lack immutable ICU provenance")

    if license_path.is_file():
        license_text = license_path.read_text(encoding="utf-8")
        if any(marker not in license_text for marker in ICU_LICENSE_MARKERS):
            findings.append("bundled ICU license notice is incomplete")

    if root_notice_path.is_file():
        root_notice = root_notice_path.read_text(encoding="utf-8")
        required_notice_markers = (
            "ICU (International Components for Unicode) grapheme-break rules",
            ICU_SOURCE_REVISION,
            "Source-file copyright: Copyright (C) 2002-2016",
            str(ICU_LICENSE_PATH).replace("\\", "/"),
        )
        if any(marker not in root_notice for marker in required_notice_markers):
            findings.append("root NOTICE does not attribute the bundled ICU rules")

    return findings


def print_results(results: Sequence[LicenseAuditResult]) -> None:
    """Print a compact human-readable audit summary."""

    failures = [result for result in results if not result.allowed]

    if failures:
        print("License policy failed:", file=sys.stderr)
        for result in failures:
            print(
                f"- {result.entry.group}:{result.entry.name} "
                f"({result.license_text or 'unknown'}): {result.reason}",
                file=sys.stderr,
            )
        return

    print("License policy passed")
    for result in results:
        print(f"- {result.entry.group}:{result.entry.name}: {result.license_text}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Check direct non-dev dependency licenses against OpenMed policy."
    )
    parser.add_argument(
        "--pyproject",
        type=Path,
        default=DEFAULT_PYPROJECT,
        help="Path to pyproject.toml to audit.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=ROOT,
        help="Project root to scan for restricted bundled vocabulary data.",
    )
    parser.add_argument(
        "--wheel",
        action="append",
        type=Path,
        default=[],
        help="Built wheel to scan for UMLS, SNOMED CT, or CPT data entries.",
    )
    parser.add_argument(
        "--sdist",
        action="append",
        type=Path,
        default=[],
        help="Built source distribution to scan for restricted vocabulary data.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the dependency license audit."""

    args = parse_args(argv)
    results = audit_pyproject(args.pyproject)
    print_results(results)
    restricted_data = audit_restricted_vocab_data(args.project_root)
    if restricted_data:
        print("Restricted vocabulary data policy failed:", file=sys.stderr)
        for path in restricted_data:
            print(f"- {path}", file=sys.stderr)
    restricted_wheel_data: list[tuple[Path, str]] = []
    for wheel in args.wheel:
        restricted_wheel_data.extend(
            (wheel, entry) for entry in audit_restricted_vocab_wheel(wheel)
        )
    if restricted_wheel_data:
        print("Restricted vocabulary wheel policy failed:", file=sys.stderr)
        for wheel, entry in restricted_wheel_data:
            print(f"- {wheel}: {entry}", file=sys.stderr)
    restricted_sdist_data: list[tuple[Path, str]] = []
    for sdist in args.sdist:
        restricted_sdist_data.extend(
            (sdist, entry) for entry in audit_restricted_vocab_sdist(sdist)
        )
    if restricted_sdist_data:
        print("Restricted vocabulary sdist policy failed:", file=sys.stderr)
        for sdist, entry in restricted_sdist_data:
            print(f"- {sdist}: {entry}", file=sys.stderr)
    bundled_notice_failures = audit_bundled_license_notices(args.project_root)
    if bundled_notice_failures:
        print("Bundled license notice policy failed:", file=sys.stderr)
        for finding in bundled_notice_failures:
            print(f"- {finding}", file=sys.stderr)
    return (
        1
        if any(not result.allowed for result in results)
        or restricted_data
        or restricted_wheel_data
        or restricted_sdist_data
        or bundled_notice_failures
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())

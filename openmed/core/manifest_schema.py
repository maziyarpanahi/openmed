"""Schema validation for the canonical OpenMed model manifest."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .intended_use import RegulatoryTier, load_intended_use_registry

MANIFEST_PATH = Path(__file__).resolve().parents[2] / "models.jsonl"

REQUIRED_FIELDS = frozenset(
    {
        "repo_id",
        "family",
        "task",
        "languages",
        "tier",
        "param_count",
        "architecture",
        "base_model",
        "formats",
        "canonical_labels",
        "benchmark",
        "arxiv",
        "license",
        "reproducibility_hash",
        "released",
    }
)
OPTIONAL_ENRICHMENT_FIELDS = frozenset(
    {
        "disk_mb",
        "download_sizes",
        "download_mb",
        "latency_ms",
        "peak_ram_mb",
        "private_learning",
        "recommended_tier",
        "regulatory_tier",
        "capability",
        "script_coverage",
        "script_eval",
        "training_data_licenses",
        "training_provenance",
    }
)
OPTIONAL_ANDROID_FIELDS = frozenset(
    {
        "execution_providers",
        "min_sdk",
        "nnapi_compatible",
        "tokenizer_assets",
    }
)
MANIFEST_FIELDS = REQUIRED_FIELDS | OPTIONAL_ENRICHMENT_FIELDS | OPTIONAL_ANDROID_FIELDS
BENCHMARK_FIELDS = frozenset({"dataset", "micro_f1", "recall"})
BENCHMARK_SUITE_FIELDS = frozenset(
    {"suite", "dataset", "micro_f1", "recall", "leakage"}
)
TRAINING_PROVENANCE_REQUIRED_FIELDS = frozenset(
    {
        "base_model_revision",
        "data_manifest_hash",
        "env_lock_digest",
        "git_sha",
        "recipe_config_hash",
        "reproducibility_hash",
        "rng_seeds",
    }
)
TRAINING_PROVENANCE_OPTIONAL_FIELDS = frozenset(
    {
        "base_model",
        "checkpoint_id",
        "path",
        "private_learning",
        "repo_id",
        "schema_version",
    }
)
PRIVATE_LEARNING_FIELDS = frozenset(
    {"promotion_decision_digest", "round_lineage_digest", "stability"}
)
PRIVATE_LEARNING_STABILITY_LEVELS = ("experimental",)
TRAINING_PROVENANCE_FIELDS = (
    TRAINING_PROVENANCE_REQUIRED_FIELDS | TRAINING_PROVENANCE_OPTIONAL_FIELDS
)
TRAINING_DATA_LICENSE_REQUIRED_FIELDS = frozenset(
    {"name", "license", "redistributable", "role"}
)
TRAINING_DATA_LICENSE_ROLES = ("train", "eval")

ALLOWED_TIERS = ("Tiny", "Small", "Base", "Medium", "Large", "XLarge")
ALLOWED_FORMATS = (
    "pytorch",
    "mlx-fp",
    "mlx-8bit",
    "mlx-4bit",
    "mlx-2bit",
    "onnx",
    "onnx-android",
    "onnx-int8",
    "ort-android",
    "transformersjs",
    "webgpu",
    "int8",
    "int4",
    "awq",
    "gptq",
    "gguf",
    "unknown",
)
ALLOWED_LICENSES = (
    "apache-2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "cc-by-3.0",
    "cc-by-4.0",
    "cc0-1.0",
    "isc",
    "mit",
    "unlicense",
    "other",
)
ALLOWED_RECOMMENDED_TIERS = ("phone", "laptop", "workstation", "server")
SCRIPT_COVERAGE_TARGETS = (
    "han_simplified",
    "han_traditional",
    "devanagari",
    "bengali",
    "tamil",
    "telugu",
    "kannada",
    "malayalam",
    "gujarati",
    "gurmukhi",
    "odia",
)
SCRIPT_COVERAGE_FIELDS = frozenset(
    {"unk_rate", "byte_fallback_rate", "tokens_per_grapheme", "verdict"}
)
SCRIPT_COVERAGE_VERDICTS = ("supported", "unsupported", "unclaimed")
SCRIPT_COVERAGE_UNK_THRESHOLD = 0.01
DOWNLOAD_SIZE_FORMATS = ("safetensors", "mlx", "coreml", "onnx")
SCRIPT_EVAL_FIELDS = frozenset({"dataset", "recall", "leakage_floor"})
LANGUAGE_SCRIPT_TARGETS: Mapping[str, tuple[str, ...]] = {
    "zh": ("han_simplified", "han_traditional"),
    "zh-cn": ("han_simplified",),
    "zh-hans": ("han_simplified",),
    "zh-hant": ("han_traditional",),
    "zh-hk": ("han_traditional",),
    "zh-tw": ("han_traditional",),
    "ja": ("han_simplified", "han_traditional"),
    "hi": ("devanagari",),
    "mr": ("devanagari",),
    "ne": ("devanagari",),
    "bn": ("bengali",),
    "as": ("bengali",),
    "ta": ("tamil",),
    "te": ("telugu",),
    "kn": ("kannada",),
    "ml": ("malayalam",),
    "gu": ("gujarati",),
    "pa": ("gurmukhi",),
    "or": ("odia",),
    "od": ("odia",),
}

REPRODUCIBILITY_HASH_RE = re.compile(r"sha256:[0-9a-f]{64}$")
RELEASED_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class ManifestViolation:
    """A schema violation found on a manifest line."""

    line_number: int
    message: str

    def __str__(self) -> str:
        return f"line {self.line_number}: {self.message}"


@dataclass(frozen=True)
class ManifestValidationResult:
    """Validation result for a model manifest."""

    path: Path
    row_count: int
    violations: tuple[ManifestViolation, ...]

    @property
    def ok(self) -> bool:
        """Return whether the manifest passed schema validation."""
        return not self.violations


def validate_manifest_file(
    path: str | Path = MANIFEST_PATH,
) -> ManifestValidationResult:
    """Validate every JSONL row in *path* against the manifest schema."""
    manifest_path = Path(path)
    row_count = 0
    violations: list[ManifestViolation] = []

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            row_count += 1
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                violations.append(
                    ManifestViolation(
                        line_number,
                        f"invalid JSON: {exc.msg}",
                    )
                )
                continue

            violations.extend(validate_manifest_row(row, line_number))

    return ManifestValidationResult(
        path=manifest_path,
        row_count=row_count,
        violations=tuple(violations),
    )


def validate_intended_use_fields(
    row: Mapping[str, Any], line_number: int
) -> list[ManifestViolation]:
    """Check optional wire codes without supplying defaults for absent fields."""
    violations = []
    if "regulatory_tier" in row:
        try:
            RegulatoryTier(row["regulatory_tier"])
        except (TypeError, ValueError):
            violations.append(
                ManifestViolation(line_number, "regulatory_tier must be a known tier")
            )
    if "capability" in row:
        code = row["capability"]
        if (
            not isinstance(code, str)
            or code not in load_intended_use_registry().declarations
        ):
            violations.append(
                ManifestViolation(
                    line_number, "capability must be a known capability code"
                )
            )
    return violations


def validate_manifest_row(row: Any, line_number: int) -> list[ManifestViolation]:
    """Return schema violations for one decoded manifest row."""
    violations: list[ManifestViolation] = []
    if not isinstance(row, dict):
        return [
            ManifestViolation(
                line_number,
                "row must be a JSON object",
            )
        ]

    violations.extend(validate_intended_use_fields(row, line_number))
    fields = set(row)
    for field in sorted(REQUIRED_FIELDS - fields):
        violations.append(
            ManifestViolation(line_number, f"missing required key: {field}")
        )
    for field in sorted(fields - MANIFEST_FIELDS):
        violations.append(ManifestViolation(line_number, f"unexpected key: {field}"))

    if row.get("family") == "PII" and "script_coverage" not in row:
        violations.append(
            ManifestViolation(
                line_number,
                "PII entry missing required key: script_coverage",
            )
        )

    _validate_non_empty_string(violations, line_number, row, "family")
    _validate_non_empty_string(violations, line_number, row, "task")
    _validate_optional_string(violations, line_number, row, "architecture")
    _validate_optional_string(violations, line_number, row, "base_model")
    _validate_optional_string(violations, line_number, row, "arxiv")

    if "repo_id" in row:
        value = row["repo_id"]
        if not isinstance(value, str) or not value.startswith("OpenMed/"):
            violations.append(
                ManifestViolation(
                    line_number,
                    "repo_id must be a string starting with 'OpenMed/'",
                )
            )

    if "languages" in row:
        _validate_string_list(violations, line_number, row["languages"], "languages")

    if "tier" in row:
        value = row["tier"]
        if value is not None and not isinstance(value, str):
            violations.append(
                ManifestViolation(line_number, "tier must be a string or null")
            )
        elif value is not None and value not in ALLOWED_TIERS:
            violations.append(
                ManifestViolation(
                    line_number,
                    f"tier must be one of: {_allowed(ALLOWED_TIERS, allow_null=True)}",
                )
            )

    if "param_count" in row:
        value = row["param_count"]
        if value is not None and (type(value) is not int or value <= 0):
            violations.append(
                ManifestViolation(
                    line_number,
                    "param_count must be a positive integer or null",
                )
            )

    if "formats" in row:
        value = row["formats"]
        if not isinstance(value, list):
            violations.append(ManifestViolation(line_number, "formats must be a list"))
        elif not value:
            violations.append(
                ManifestViolation(line_number, "formats must not be empty")
            )
        else:
            for index, format_name in enumerate(value):
                if not isinstance(format_name, str):
                    violations.append(
                        ManifestViolation(
                            line_number,
                            f"formats[{index}] must be a string",
                        )
                    )
                elif format_name not in ALLOWED_FORMATS:
                    violations.append(
                        ManifestViolation(
                            line_number,
                            f"formats must contain only: {_allowed(ALLOWED_FORMATS)}",
                        )
                    )

    if "canonical_labels" in row:
        _validate_string_list(
            violations,
            line_number,
            row["canonical_labels"],
            "canonical_labels",
        )

    if "benchmark" in row:
        _validate_benchmark(violations, line_number, row["benchmark"])

    if "license" in row:
        value = row["license"]
        if value is not None and not isinstance(value, str):
            violations.append(
                ManifestViolation(line_number, "license must be a string or null")
            )
        elif value is not None and value not in ALLOWED_LICENSES:
            violations.append(
                ManifestViolation(
                    line_number,
                    "license must be one of: "
                    f"{_allowed(ALLOWED_LICENSES, allow_null=True)}",
                )
            )

    if "reproducibility_hash" in row:
        value = row["reproducibility_hash"]
        if not isinstance(value, str) or not REPRODUCIBILITY_HASH_RE.fullmatch(value):
            violations.append(
                ManifestViolation(
                    line_number,
                    "reproducibility_hash must match "
                    "sha256:<64 lowercase hex characters>",
                )
            )

    if "released" in row:
        value = row["released"]
        if value is not None and not isinstance(value, str):
            violations.append(
                ManifestViolation(line_number, "released must be a string or null")
            )
        elif value is not None and not RELEASED_DATE_RE.fullmatch(value):
            violations.append(
                ManifestViolation(line_number, "released must match YYYY-MM-DD")
            )

    if "latency_ms" in row:
        _validate_number_map(violations, line_number, row["latency_ms"], "latency_ms")

    if "peak_ram_mb" in row:
        _validate_number_map(violations, line_number, row["peak_ram_mb"], "peak_ram_mb")

    for field in ("download_mb", "disk_mb"):
        if field not in row:
            continue
        value = row[field]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or value <= 0
        ):
            violations.append(
                ManifestViolation(
                    line_number,
                    f"{field} must be a positive number",
                )
            )

    if "recommended_tier" in row:
        value = row["recommended_tier"]
        if value is not None and not isinstance(value, str):
            violations.append(
                ManifestViolation(
                    line_number,
                    "recommended_tier must be a string or null",
                )
            )
        elif value is not None and value not in ALLOWED_RECOMMENDED_TIERS:
            violations.append(
                ManifestViolation(
                    line_number,
                    "recommended_tier must be one of: "
                    f"{_allowed(ALLOWED_RECOMMENDED_TIERS, allow_null=True)}",
                )
            )

    if "script_coverage" in row:
        _validate_script_coverage(
            violations,
            line_number,
            row["script_coverage"],
            row.get("languages"),
        )

    if "script_eval" in row:
        _validate_script_eval(
            violations,
            line_number,
            row["script_eval"],
            row.get("languages"),
        )

    if "download_sizes" in row:
        _validate_download_sizes(
            violations,
            line_number,
            row["download_sizes"],
        )

    if "training_provenance" in row:
        _validate_training_provenance(
            violations,
            line_number,
            row["training_provenance"],
            row.get("reproducibility_hash"),
        )

    if "private_learning" in row:
        _validate_private_learning(
            violations,
            line_number,
            row["private_learning"],
            field="private_learning",
            require_decision=True,
        )
        provenance = row.get("training_provenance")
        if (
            isinstance(provenance, Mapping)
            and "private_learning" in provenance
            and provenance["private_learning"] != row["private_learning"]
        ):
            violations.append(
                ManifestViolation(
                    line_number,
                    "private_learning must match training_provenance.private_learning",
                )
            )

    if "training_data_licenses" in row:
        _validate_training_data_licenses(
            violations,
            line_number,
            row["training_data_licenses"],
        )

    if "nnapi_compatible" in row and not isinstance(row["nnapi_compatible"], bool):
        violations.append(
            ManifestViolation(line_number, "nnapi_compatible must be a boolean")
        )

    if "min_sdk" in row:
        value = row["min_sdk"]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            violations.append(
                ManifestViolation(line_number, "min_sdk must be a positive integer")
            )

    for field in ("execution_providers", "tokenizer_assets"):
        if field in row:
            _validate_non_empty_string_list(
                violations,
                line_number,
                row[field],
                field,
            )

    return violations


def format_manifest_validation(result: ManifestValidationResult) -> list[str]:
    """Format a validation result for CLI output."""
    if result.ok:
        return [f"{result.path}: OK ({result.row_count} rows checked)"]
    return [str(violation) for violation in result.violations]


def _validate_non_empty_string(
    violations: list[ManifestViolation],
    line_number: int,
    row: Mapping[str, Any],
    field: str,
) -> None:
    if field not in row:
        return
    value = row[field]
    if not isinstance(value, str) or not value:
        violations.append(
            ManifestViolation(line_number, f"{field} must be a non-empty string")
        )


def _validate_optional_string(
    violations: list[ManifestViolation],
    line_number: int,
    row: Mapping[str, Any],
    field: str,
) -> None:
    if field not in row:
        return
    value = row[field]
    if value is not None and not isinstance(value, str):
        violations.append(
            ManifestViolation(line_number, f"{field} must be a string or null")
        )


def _validate_string_list(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    field: str,
) -> None:
    if not isinstance(value, list):
        violations.append(ManifestViolation(line_number, f"{field} must be a list"))
        return

    for index, item in enumerate(value):
        if not isinstance(item, str):
            violations.append(
                ManifestViolation(line_number, f"{field}[{index}] must be a string")
            )


def _validate_non_empty_string_list(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    field: str,
) -> None:
    if not isinstance(value, list) or not value:
        violations.append(
            ManifestViolation(line_number, f"{field} must be a non-empty list")
        )
        return

    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            violations.append(
                ManifestViolation(
                    line_number,
                    f"{field}[{index}] must be a non-empty string",
                )
            )


def _validate_script_coverage(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    languages: Any,
) -> None:
    if not isinstance(value, Mapping):
        violations.append(
            ManifestViolation(line_number, "script_coverage must be an object")
        )
        return

    scripts = set(value)
    expected_scripts = set(SCRIPT_COVERAGE_TARGETS)
    for script in sorted(expected_scripts - scripts):
        violations.append(
            ManifestViolation(
                line_number,
                f"script_coverage missing required script: {script}",
            )
        )
    for script in sorted(scripts - expected_scripts):
        violations.append(
            ManifestViolation(
                line_number,
                f"script_coverage has unexpected script: {script}",
            )
        )

    claimed_scripts = _claimed_scripts(languages)
    for script in SCRIPT_COVERAGE_TARGETS:
        if script not in value:
            continue
        metrics = value[script]
        field = f"script_coverage.{script}"
        if not isinstance(metrics, Mapping):
            violations.append(
                ManifestViolation(line_number, f"{field} must be an object")
            )
            continue

        metric_fields = set(metrics)
        for key in sorted(SCRIPT_COVERAGE_FIELDS - metric_fields):
            violations.append(
                ManifestViolation(line_number, f"{field} missing required key: {key}")
            )
        for key in sorted(metric_fields - SCRIPT_COVERAGE_FIELDS):
            violations.append(
                ManifestViolation(line_number, f"{field} has unexpected key: {key}")
            )

        unk_rate = _coverage_number(
            violations,
            line_number,
            metrics.get("unk_rate"),
            f"{field}.unk_rate",
            minimum=0.0,
            maximum=1.0,
        )
        _coverage_number(
            violations,
            line_number,
            metrics.get("byte_fallback_rate"),
            f"{field}.byte_fallback_rate",
            minimum=0.0,
            maximum=1.0,
        )
        _coverage_number(
            violations,
            line_number,
            metrics.get("tokens_per_grapheme"),
            f"{field}.tokens_per_grapheme",
            minimum=0.0,
        )

        verdict = metrics.get("verdict")
        if verdict not in SCRIPT_COVERAGE_VERDICTS:
            violations.append(
                ManifestViolation(
                    line_number,
                    f"{field}.verdict must be one of: "
                    f"{_allowed(SCRIPT_COVERAGE_VERDICTS)}",
                )
            )
        elif unk_rate is not None:
            expected_verdict = "unclaimed"
            if script in claimed_scripts:
                expected_verdict = (
                    "unsupported"
                    if unk_rate > SCRIPT_COVERAGE_UNK_THRESHOLD
                    else "supported"
                )
            if verdict != expected_verdict:
                violations.append(
                    ManifestViolation(
                        line_number,
                        f"{field}.verdict must be {expected_verdict} for the "
                        "declared languages and UNK rate",
                    )
                )


def _claimed_scripts(languages: Any) -> set[str]:
    if not isinstance(languages, list):
        return set()
    claimed: set[str] = set()
    for language in languages:
        if not isinstance(language, str):
            continue
        normalized = language.lower().replace("_", "-")
        claimed.update(LANGUAGE_SCRIPT_TARGETS.get(normalized, ()))
    return claimed


def _validate_script_eval(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    languages: Any,
) -> None:
    if not isinstance(value, Mapping):
        violations.append(
            ManifestViolation(line_number, "script_eval must be an object")
        )
        return

    scripts = set(value)
    expected_scripts = set(SCRIPT_COVERAGE_TARGETS)
    claimed_scripts = _claimed_scripts(languages)
    for script in sorted(claimed_scripts - scripts):
        violations.append(
            ManifestViolation(
                line_number,
                f"script_eval missing claimed script: {script}",
            )
        )
    for script in sorted(scripts - expected_scripts):
        violations.append(
            ManifestViolation(
                line_number,
                f"script_eval has unexpected script: {script}",
            )
        )

    for script in SCRIPT_COVERAGE_TARGETS:
        if script not in value:
            continue
        metrics = value[script]
        field = f"script_eval.{script}"
        if not isinstance(metrics, Mapping):
            violations.append(
                ManifestViolation(line_number, f"{field} must be an object")
            )
            continue

        metric_fields = set(metrics)
        for key in sorted(SCRIPT_EVAL_FIELDS - metric_fields):
            violations.append(
                ManifestViolation(line_number, f"{field} missing required key: {key}")
            )
        for key in sorted(metric_fields - SCRIPT_EVAL_FIELDS):
            violations.append(
                ManifestViolation(line_number, f"{field} has unexpected key: {key}")
            )

        dataset = metrics.get("dataset")
        if dataset is not None and (not isinstance(dataset, str) or not dataset):
            violations.append(
                ManifestViolation(
                    line_number,
                    f"{field}.dataset must be a non-empty string or null",
                )
            )
        for metric_name in ("recall", "leakage_floor"):
            metric = metrics.get(metric_name)
            if metric is None:
                continue
            if (
                not _is_number(metric)
                or not math.isfinite(float(metric))
                or not 0.0 <= float(metric) <= 1.0
            ):
                violations.append(
                    ManifestViolation(
                        line_number,
                        f"{field}.{metric_name} must be a number between 0 and 1 "
                        "or null",
                    )
                )


def _validate_download_sizes(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
) -> None:
    if not isinstance(value, Mapping):
        violations.append(
            ManifestViolation(line_number, "download_sizes must be an object")
        )
        return

    formats = set(value)
    expected_formats = set(DOWNLOAD_SIZE_FORMATS)
    for format_name in sorted(expected_formats - formats):
        violations.append(
            ManifestViolation(
                line_number,
                f"download_sizes missing required format: {format_name}",
            )
        )
    for format_name in sorted(formats - expected_formats):
        violations.append(
            ManifestViolation(
                line_number,
                f"download_sizes has unexpected format: {format_name}",
            )
        )

    for format_name in DOWNLOAD_SIZE_FORMATS:
        if format_name not in value or value[format_name] is None:
            continue
        size = value[format_name]
        if not _is_number(size) or not math.isfinite(float(size)) or float(size) <= 0.0:
            violations.append(
                ManifestViolation(
                    line_number,
                    f"download_sizes.{format_name} must be a positive number or null",
                )
            )


def _coverage_number(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    field: str,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        violations.append(ManifestViolation(line_number, f"{field} must be a number"))
        return None
    number = float(value)
    if number < minimum or (maximum is not None and number > maximum):
        upper = f" and {maximum:g}" if maximum is not None else " or greater"
        violations.append(
            ManifestViolation(
                line_number,
                f"{field} must be between {minimum:g}{upper}",
            )
        )
        return None
    return number


def _validate_benchmark(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
) -> None:
    if isinstance(value, list):
        for index, suite in enumerate(value):
            _validate_benchmark_suite(violations, line_number, suite, index)
        return

    if not isinstance(value, Mapping):
        violations.append(
            ManifestViolation(
                line_number,
                "benchmark must be an object or suite list",
            )
        )
        return

    fields = set(value)
    for field in sorted(BENCHMARK_FIELDS - fields):
        violations.append(
            ManifestViolation(line_number, f"benchmark missing required key: {field}")
        )
    if "dataset" in value and value["dataset"] is not None:
        if not isinstance(value["dataset"], str):
            violations.append(
                ManifestViolation(
                    line_number,
                    "benchmark.dataset must be a string or null",
                )
            )
    for metric in ("micro_f1", "recall", "leakage"):
        _validate_metric(
            violations, line_number, value.get(metric), f"benchmark.{metric}"
        )


def _validate_benchmark_suite(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    index: int,
) -> None:
    if not isinstance(value, Mapping):
        violations.append(
            ManifestViolation(
                line_number,
                f"benchmark[{index}] must be an object",
            )
        )
        return

    fields = set(value)
    for field in sorted(BENCHMARK_SUITE_FIELDS - fields):
        violations.append(
            ManifestViolation(
                line_number,
                f"benchmark[{index}] missing required key: {field}",
            )
        )

    suite = value.get("suite")
    if not isinstance(suite, str) or not suite:
        violations.append(
            ManifestViolation(
                line_number,
                f"benchmark[{index}].suite must be a non-empty string",
            )
        )

    dataset = value.get("dataset")
    if dataset is not None and not isinstance(dataset, str):
        violations.append(
            ManifestViolation(
                line_number,
                f"benchmark[{index}].dataset must be a string or null",
            )
        )

    for metric in ("micro_f1", "recall", "leakage"):
        _validate_metric(
            violations,
            line_number,
            value.get(metric),
            f"benchmark[{index}].{metric}",
        )


def _validate_number_map(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    field: str,
) -> None:
    if not isinstance(value, Mapping):
        violations.append(
            ManifestViolation(line_number, f"{field} must be a per-device object")
        )
        return

    for device, measurement in value.items():
        if not isinstance(device, str) or not device:
            violations.append(
                ManifestViolation(
                    line_number,
                    f"{field} device names must be non-empty strings",
                )
            )
        if not _is_number(measurement) or float(measurement) < 0:
            violations.append(
                ManifestViolation(
                    line_number,
                    f"{field}.{device} must be a non-negative number",
                )
            )


def _validate_training_provenance(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    row_reproducibility_hash: Any,
) -> None:
    if not isinstance(value, Mapping):
        violations.append(
            ManifestViolation(line_number, "training_provenance must be an object")
        )
        return

    fields = set(value)
    for field in sorted(TRAINING_PROVENANCE_REQUIRED_FIELDS - fields):
        violations.append(
            ManifestViolation(
                line_number,
                f"training_provenance missing required key: {field}",
            )
        )
    for field in sorted(fields - TRAINING_PROVENANCE_FIELDS):
        violations.append(
            ManifestViolation(
                line_number,
                f"training_provenance unexpected key: {field}",
            )
        )

    for field in (
        "data_manifest_hash",
        "env_lock_digest",
        "recipe_config_hash",
        "reproducibility_hash",
    ):
        if field not in value:
            continue
        digest = value[field]
        if not isinstance(digest, str) or not REPRODUCIBILITY_HASH_RE.fullmatch(digest):
            violations.append(
                ManifestViolation(
                    line_number,
                    f"training_provenance.{field} must match "
                    "sha256:<64 lowercase hex characters>",
                )
            )

    for field in (
        "base_model",
        "base_model_revision",
        "checkpoint_id",
        "git_sha",
        "path",
        "repo_id",
        "schema_version",
    ):
        if field in value and (
            not isinstance(value[field], str) or not value[field].strip()
        ):
            violations.append(
                ManifestViolation(
                    line_number,
                    f"training_provenance.{field} must be a non-empty string",
                )
            )

    seeds = value.get("rng_seeds")
    if "rng_seeds" in value:
        if not isinstance(seeds, Mapping) or not seeds:
            violations.append(
                ManifestViolation(
                    line_number,
                    "training_provenance.rng_seeds must be a non-empty object",
                )
            )
        else:
            for key, seed in seeds.items():
                if not isinstance(key, str) or not key:
                    violations.append(
                        ManifestViolation(
                            line_number,
                            "training_provenance.rng_seeds keys must be "
                            "non-empty strings",
                        )
                    )
                if isinstance(seed, bool) or not isinstance(seed, int):
                    violations.append(
                        ManifestViolation(
                            line_number,
                            f"training_provenance.rng_seeds.{key} must be an integer",
                        )
                    )

    if "private_learning" in value:
        _validate_private_learning(
            violations,
            line_number,
            value["private_learning"],
            field="training_provenance.private_learning",
            require_decision=False,
        )

    provenance_hash = value.get("reproducibility_hash")
    if (
        isinstance(provenance_hash, str)
        and isinstance(row_reproducibility_hash, str)
        and provenance_hash != row_reproducibility_hash
    ):
        violations.append(
            ManifestViolation(
                line_number,
                "training_provenance.reproducibility_hash must match "
                "reproducibility_hash",
            )
        )


def _validate_private_learning(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    *,
    field: str,
    require_decision: bool,
) -> None:
    """Validate a ``private_learning`` provenance block.

    A published manifest row must name its promotion decision; training
    provenance may still have ``promotion_decision_digest: null``.
    """

    if not isinstance(value, Mapping):
        violations.append(ManifestViolation(line_number, f"{field} must be an object"))
        return
    keys = set(value)
    for key in sorted(PRIVATE_LEARNING_FIELDS - keys):
        violations.append(
            ManifestViolation(line_number, f"{field} missing required key: {key}")
        )
    for key in sorted(keys - PRIVATE_LEARNING_FIELDS):
        violations.append(
            ManifestViolation(line_number, f"{field} unexpected key: {key}")
        )
    if "stability" in value and value["stability"] not in (
        PRIVATE_LEARNING_STABILITY_LEVELS
    ):
        violations.append(
            ManifestViolation(
                line_number,
                f"{field}.stability must be one of "
                f"{_allowed(PRIVATE_LEARNING_STABILITY_LEVELS)}",
            )
        )
    for key in ("round_lineage_digest", "promotion_decision_digest"):
        if key not in value:
            continue
        digest = value[key]
        if digest is None and key == "promotion_decision_digest":
            if require_decision:
                violations.append(
                    ManifestViolation(
                        line_number, f"{field}.{key} is required for a release row"
                    )
                )
            continue
        if not isinstance(digest, str) or not REPRODUCIBILITY_HASH_RE.fullmatch(digest):
            violations.append(
                ManifestViolation(
                    line_number,
                    f"{field}.{key} must match sha256:<64 lowercase hex characters>",
                )
            )


def _validate_training_data_licenses(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
) -> None:
    if not isinstance(value, list):
        violations.append(
            ManifestViolation(line_number, "training_data_licenses must be a list")
        )
        return

    for index, entry in enumerate(value):
        field = f"training_data_licenses[{index}]"
        if not isinstance(entry, Mapping):
            violations.append(
                ManifestViolation(line_number, f"{field} must be an object")
            )
            continue

        fields = set(entry)
        for key in sorted(TRAINING_DATA_LICENSE_REQUIRED_FIELDS - fields):
            violations.append(
                ManifestViolation(line_number, f"{field} missing required key: {key}")
            )
        for key in sorted(fields - TRAINING_DATA_LICENSE_REQUIRED_FIELDS):
            violations.append(
                ManifestViolation(line_number, f"{field} has unexpected key: {key}")
            )

        for key in ("name", "license"):
            if key in entry and (
                not isinstance(entry[key], str) or not entry[key].strip()
            ):
                violations.append(
                    ManifestViolation(
                        line_number, f"{field}.{key} must be a non-empty string"
                    )
                )

        if "redistributable" in entry and not isinstance(
            entry["redistributable"], bool
        ):
            violations.append(
                ManifestViolation(
                    line_number, f"{field}.redistributable must be a boolean"
                )
            )

        if "role" in entry and entry["role"] not in TRAINING_DATA_LICENSE_ROLES:
            violations.append(
                ManifestViolation(
                    line_number,
                    f"{field}.role must be one of: "
                    f"{_allowed(TRAINING_DATA_LICENSE_ROLES)}",
                )
            )


def _validate_metric(
    violations: list[ManifestViolation],
    line_number: int,
    value: Any,
    field: str,
) -> None:
    if value is not None and not _is_number(value):
        violations.append(
            ManifestViolation(line_number, f"{field} must be a number or null")
        )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _allowed(values: tuple[str, ...], *, allow_null: bool = False) -> str:
    allowed = list(values)
    if allow_null:
        allowed.append("null")
    if len(allowed) == 1:
        return allowed[0]
    return f"{', '.join(allowed[:-1])}, or {allowed[-1]}"

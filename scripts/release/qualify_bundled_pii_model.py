#!/usr/bin/env python3
"""Qualify a small English PII model for the slim ``openmed[pii]`` install.

The slim install should de-identify on first run without a download, so its
default model has to be small enough to ship, permissively licensed, trained
only on unrestricted data, and safe on direct identifiers. This script turns
those requirements into reproducible evidence:

- artifact sizes for the FP32 and INT8 ONNX graphs, with the tokenizer and
  runtime metadata included, compared with PyPI's default per-file limit;
- license and training-data provenance checks against the committed candidate
  list (``pii_bundled_model_candidates.json``), including a model-card license
  cross-check and pinned graph digests;
- direct-identifier recall, critical leakage, span integrity and the per-label
  INT8 recall delta on committed synthetic PII fixtures.

Recall is measured in two views. The ``model`` view scores raw ONNX Runtime
predictions from :class:`openmed.onnx.inference.OnnxModel`; the INT8 delta gate
uses it. The ``pipeline`` view scores the spans that ``openmed.deidentify``
masks through the ONNX backend, with smart merging and the safety sweep on;
the recall floor and the critical-leak gate use it, because that is what a
slim-install user gets. Recall is label-agnostic character coverage: a gold
identifier counts as recalled when every non-whitespace character sits inside
some predicted span, whatever label that span carries.

Artifacts are read from local directories; measurement runs with outbound
sockets blocked, so nothing is fetched after the download step. Candidates that
were not downloaded can still be size-checked from a saved Hugging Face API
listing (``--size-metadata``); their recall is reported as not measured.

The JSON report holds sizes, digests, counts, rates and reason codes only:
never fixture text, predicted values or local paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REPORT_SCHEMA_VERSION = "openmed.release.pii_bundled_model_qualification.v1"
CANDIDATES_SCHEMA_VERSION = 1
DEFAULT_CANDIDATES_FILE = Path(__file__).with_name("pii_bundled_model_candidates.json")
DEFAULT_SUITES = (
    ROOT / "openmed" / "eval" / "fixtures" / "export_qualification_phi.jsonl",
    ROOT
    / "openmed"
    / "eval"
    / "fixtures"
    / "export_qualification_privacy_filter.jsonl",
)
# Warehouse rejects uploads above 100 MiB unless a project limit was raised.
PYPI_DEFAULT_FILE_LIMIT_BYTES = 100 * 1024 * 1024
# Keep 10% of the per-file limit for wheel metadata, license files and growth.
BUNDLE_HEADROOM = 0.10
VARIANT_FILES: Mapping[str, str] = {"fp32": "model.onnx", "int8": "model_int8.onnx"}
VARIANTS = tuple(VARIANT_FILES)
# Files the ONNX runtime path reads next to the graph, when present.
RUNTIME_FILES = (
    "config.json",
    "id2label.json",
    "openmed-onnx.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
CARD_FILE = "README.md"
VIEW_MODEL = "model"
VIEW_PIPELINE = "pipeline"
VIEWS = (VIEW_MODEL, VIEW_PIPELINE)
DEFAULT_THRESHOLD = 0.7
ALLOWED_MODEL_LICENSES = frozenset(
    {"apache-2.0", "bsd-2-clause", "bsd-3-clause", "mit"}
)
ALLOWED_DATA_LICENSES = ALLOWED_MODEL_LICENSES | {"cc-by-4.0", "cc0-1.0"}
# Training data whose identifier contains one of these markers is DUA-gated or
# credentialed clinical data and must never ship in a bundled model.
RESTRICTED_DATA_MARKERS = ("dua", "eicu", "i2b2", "mimic", "n2c2", "physionet")

Spans = list[dict[str, Any]]
Predictor = Callable[[str, str, str], Spans]


class QualificationError(ValueError):
    """Raised when qualification inputs are malformed.

    Messages name the field and a structural reason, never a value.
    """


@dataclass(frozen=True)
class Criteria:
    """Thresholds a candidate must meet to become the bundled default."""

    bundle_variant: str = "int8"
    pypi_file_limit_bytes: int = PYPI_DEFAULT_FILE_LIMIT_BYTES
    max_bundle_bytes: int = int(PYPI_DEFAULT_FILE_LIMIT_BYTES * (1 - BUNDLE_HEADROOM))
    min_direct_identifier_recall: float = 0.95
    max_critical_leaks: int = 0
    max_int8_recall_delta: float = 0.005
    threshold: float = DEFAULT_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        """Return the criteria as a JSON-ready mapping."""
        return {
            "bundle_variant": self.bundle_variant,
            "pypi_file_limit_bytes": self.pypi_file_limit_bytes,
            "max_bundle_bytes": self.max_bundle_bytes,
            "min_direct_identifier_recall": self.min_direct_identifier_recall,
            "max_critical_leaks": self.max_critical_leaks,
            "max_int8_recall_delta": self.max_int8_recall_delta,
            "threshold": self.threshold,
            "allowed_model_licenses": sorted(ALLOWED_MODEL_LICENSES),
            "allowed_training_data_licenses": sorted(ALLOWED_DATA_LICENSES),
            "restricted_training_data_markers": list(RESTRICTED_DATA_MARKERS),
        }


@dataclass(frozen=True)
class CandidateSpec:
    """Committed provenance for one candidate model artifact."""

    repo_id: str
    revision: str
    license: str
    source_model: Mapping[str, Any]
    base_model: Mapping[str, Any]
    training_data: tuple[Mapping[str, Any], ...]
    graph_sha256: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> CandidateSpec:
        """Validate and build a candidate from the committed JSON entry."""
        for key in ("repo_id", "revision", "license"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise QualificationError(f"candidate field {key!r} is missing")
        for key in ("source_model", "base_model"):
            value = data.get(key)
            if not isinstance(value, Mapping) or not value.get("license"):
                raise QualificationError(f"candidate field {key!r} is incomplete")
        datasets = data.get("training_data")
        if not isinstance(datasets, list) or not datasets:
            raise QualificationError("candidate field 'training_data' is missing")
        for entry in datasets:
            if not isinstance(entry, Mapping) or not entry.get("id"):
                raise QualificationError("training_data entry is incomplete")
        graph_sha256 = data.get("graph_sha256") or {}
        if not isinstance(graph_sha256, Mapping) or not all(
            variant in VARIANTS for variant in graph_sha256
        ):
            raise QualificationError("candidate field 'graph_sha256' is invalid")
        return cls(
            repo_id=data["repo_id"],
            revision=data["revision"],
            license=str(data["license"]).lower(),
            source_model=dict(data["source_model"]),
            base_model=dict(data["base_model"]),
            training_data=tuple(dict(entry) for entry in datasets),
            graph_sha256={str(k): str(v) for k, v in graph_sha256.items()},
        )


def load_candidate_specs(path: str | Path) -> dict[str, CandidateSpec]:
    """Load the committed candidate provenance file keyed by repository id."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema_version") != CANDIDATES_SCHEMA_VERSION
    ):
        raise QualificationError("candidate file schema_version is unsupported")
    entries = payload.get("candidates")
    if not isinstance(entries, list) or not entries:
        raise QualificationError("candidate file lists no candidates")
    specs = [CandidateSpec.from_mapping(entry) for entry in entries]
    by_id = {spec.repo_id: spec for spec in specs}
    if len(by_id) != len(specs):
        raise QualificationError("candidate file repeats a repo_id")
    return by_id


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def card_metadata(text: str) -> dict[str, str]:
    """Return flat ``key: value`` pairs from a model card's YAML front matter."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    metadata: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" in line and not line.startswith((" ", "-", "\t")):
            key, _, value = line.partition(":")
            if value.strip():
                metadata[key.strip()] = value.strip().strip("'\"")
    return metadata


def local_file_sizes(artifact_dir: Path) -> dict[str, int]:
    """Return sizes of the graph, runtime and card files present locally."""
    names = (*VARIANT_FILES.values(), *RUNTIME_FILES, CARD_FILE)
    return {
        name: (artifact_dir / name).stat().st_size
        for name in names
        if (artifact_dir / name).is_file()
    }


def hub_file_sizes(listing: Mapping[str, Any]) -> dict[str, int]:
    """Return file sizes from a saved Hugging Face model API listing.

    The listing is the JSON body of ``/api/models/<repo>?blobs=true``.
    """
    siblings = listing.get("siblings")
    if not isinstance(siblings, list):
        raise QualificationError("size metadata has no siblings list")
    wanted = {*VARIANT_FILES.values(), *RUNTIME_FILES, CARD_FILE}
    sizes: dict[str, int] = {}
    for sibling in siblings:
        if not isinstance(sibling, Mapping):
            continue
        name = sibling.get("rfilename")
        size = sibling.get("size")
        if name in wanted and isinstance(size, int) and size >= 0:
            sizes[str(name)] = size
    return sizes


def size_rows(sizes: Mapping[str, int], criteria: Criteria) -> dict[str, Any]:
    """Return per-variant bundle sizes and their fit against the size limits."""
    runtime = {name: sizes[name] for name in RUNTIME_FILES if name in sizes}
    tokenizer_bytes = sum(
        size
        for name, size in runtime.items()
        if name.startswith(("tokenizer", "vocab", "special"))
    )
    runtime_bytes = sum(runtime.values())
    variants: dict[str, Any] = {}
    for variant, filename in VARIANT_FILES.items():
        if filename not in sizes:
            variants[variant] = {"status": "missing"}
            continue
        bundle = sizes[filename] + runtime_bytes
        variants[variant] = {
            "status": "measured",
            "graph_file": filename,
            "graph_bytes": sizes[filename],
            "bundle_bytes": bundle,
            "fits_pypi_default_limit": bundle <= criteria.pypi_file_limit_bytes,
            "within_bundle_budget": bundle <= criteria.max_bundle_bytes,
        }
    return {
        "runtime_files": sorted(runtime),
        "runtime_bytes": runtime_bytes,
        "tokenizer_bytes": tokenizer_bytes,
        "variants": variants,
    }


def provenance_findings(
    spec: CandidateSpec, card: Mapping[str, str] | None
) -> tuple[dict[str, Any], list[str]]:
    """Check licenses and training data; return evidence and reason codes."""
    reasons: list[str] = []
    if spec.license not in ALLOWED_MODEL_LICENSES:
        reasons.append("license_not_allowed")
    card_license = (card or {}).get("license")
    if card is not None:
        if card_license is None:
            reasons.append("card_license_missing")
        elif card_license.lower() != spec.license:
            reasons.append("card_license_mismatch")
    for role in ("source_model", "base_model"):
        license_id = str(getattr(spec, role).get("license", "")).lower()
        if license_id not in ALLOWED_MODEL_LICENSES:
            reasons.append(f"{role}_license_not_allowed")
    datasets = []
    for entry in spec.training_data:
        dataset_id = str(entry["id"])
        license_id = str(entry.get("license", "")).lower()
        restricted = any(
            marker in dataset_id.lower() for marker in RESTRICTED_DATA_MARKERS
        )
        gated = bool(entry.get("gated", False))
        if restricted:
            reasons.append("training_data_restricted")
        if gated:
            reasons.append("training_data_gated")
        if license_id not in ALLOWED_DATA_LICENSES:
            reasons.append("training_data_license_not_allowed")
        datasets.append(
            {
                "id": dataset_id,
                "license": license_id,
                "gated": gated,
                "synthetic": bool(entry.get("synthetic", False)),
                "restricted": restricted,
            }
        )
    evidence = {
        "license": spec.license,
        "card_license": card_license.lower() if card_license else None,
        "source_model": {
            key: spec.source_model.get(key)
            for key in ("repo_id", "revision", "license")
        },
        "base_model": {
            key: spec.base_model.get(key) for key in ("repo_id", "revision", "license")
        },
        "training_data": datasets,
    }
    return evidence, sorted(set(reasons))


def load_suites(
    paths: Sequence[Path], language: str
) -> tuple[list[Any], dict[str, Any]]:
    """Load benchmark fixtures for *language* and describe the suite by digest."""
    from openmed.eval.harness import load_fixtures

    fixtures: list[Any] = []
    suites = []
    for path in paths:
        loaded = [
            fixture
            for fixture in load_fixtures(path)
            if fixture.language == language and fixture.gold_spans
        ]
        fixtures.extend(loaded)
        suites.append(
            {"name": path.name, "sha256": sha256_file(path), "fixtures": len(loaded)}
        )
    ids = [str(fixture.fixture_id) for fixture in fixtures]
    if len(set(ids)) != len(ids):
        raise QualificationError("suite fixture ids are not unique across suites")
    if not fixtures:
        raise QualificationError("suites contain no fixtures for the language")
    return fixtures, {"language": language, "suites": suites, "fixtures": len(fixtures)}


def gold_label_classes(fixtures: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Return canonical gold labels with their policy class and span counts."""
    from openmed.core.labels import normalize_label, policy_label_for, risk_level_for

    labels: dict[str, dict[str, Any]] = {}
    for fixture in fixtures:
        for span in fixture.gold_spans:
            label = normalize_label(span.label, fixture.language)
            entry = labels.setdefault(
                label,
                {
                    "policy_label": policy_label_for(label, fixture.language),
                    "risk_level": risk_level_for(label, fixture.language),
                    "gold_spans": 0,
                },
            )
            entry["gold_spans"] += 1
    return dict(sorted(labels.items()))


def coverage_by_label(
    fixtures: Sequence[Any], spans_by_fixture: Mapping[str, Spans]
) -> dict[str, dict[str, Any]]:
    """Return label-agnostic character coverage of each canonical gold label."""
    from openmed.core.labels import normalize_label

    totals: Counter[str] = Counter()
    covered: Counter[str] = Counter()
    for fixture in fixtures:
        positions: set[int] = set()
        for span in spans_by_fixture.get(str(fixture.fixture_id), ()):
            positions.update(range(int(span["start"]), int(span["end"])))
        for span in fixture.gold_spans:
            label = normalize_label(span.label, fixture.language)
            chars = [
                index
                for index in range(span.start, span.end)
                if not fixture.text[index].isspace()
            ]
            totals[label] += len(chars)
            covered[label] += sum(1 for index in chars if index in positions)
    return {
        label: {
            "gold_chars": totals[label],
            "covered_chars": covered[label],
            "recall": round(covered[label] / totals[label], 6)
            if totals[label]
            else 1.0,
        }
        for label in sorted(totals)
    }


def score_view(
    fixtures: Sequence[Any],
    spans_by_fixture: Mapping[str, Spans],
    direct_labels: Sequence[str],
) -> dict[str, Any]:
    """Return value-free recall, leakage and integrity evidence for one view."""
    from openmed.eval.export_qualification import critical_leaks, span_integrity

    coverage = coverage_by_label(fixtures, spans_by_fixture)
    leaks = critical_leaks(fixtures, spans_by_fixture)
    direct = [coverage[label]["recall"] for label in direct_labels if label in coverage]
    total_gold = sum(coverage[label]["gold_chars"] for label in direct_labels)
    total_covered = sum(coverage[label]["covered_chars"] for label in direct_labels)
    return {
        "per_label": coverage,
        "direct_identifier_recall": {
            "micro": round(total_covered / total_gold, 6) if total_gold else 1.0,
            "min_label": min(direct) if direct else 1.0,
        },
        "critical_leaks": len(leaks),
        "critical_leaks_by_label": dict(
            sorted(Counter(leak[3] for leak in leaks).items())
        ),
        "span_integrity": span_integrity(fixtures, spans_by_fixture),
        "predicted_spans": sum(len(spans) for spans in spans_by_fixture.values()),
    }


def int8_delta(
    model_scores: Mapping[str, Mapping[str, Any]],
    direct_labels: Sequence[str],
    criteria: Criteria,
) -> dict[str, Any]:
    """Return the per-label INT8 recall delta against the FP32 parent."""
    from openmed.eval.quant_delta import evaluate_quant_recall_delta

    parent = {
        label: row["recall"] for label, row in model_scores["fp32"]["per_label"].items()
    }
    candidate = {
        label: row["recall"] for label, row in model_scores["int8"]["per_label"].items()
    }
    result = evaluate_quant_recall_delta(
        format_name="onnx-int8",
        candidate_recall=candidate,
        parent_recall=parent,
        labels=list(direct_labels),
    )
    per_label = {
        label: round(float(value), 6)
        for label, value in sorted(result.per_label_delta.items())
    }
    max_delta = max(per_label.values()) if per_label else 0.0
    return {
        "metric": "label_agnostic_character_recall",
        "view": VIEW_MODEL,
        "limit": criteria.max_int8_recall_delta,
        "per_label": per_label,
        "max_delta": max_delta,
        "passed": max_delta <= criteria.max_int8_recall_delta,
    }


def measure_recall(
    fixtures: Sequence[Any],
    predictor: Predictor,
    criteria: Criteria,
    *,
    variants: Iterable[str] = VARIANTS,
) -> dict[str, Any]:
    """Run every view and variant and return the scored evidence."""
    from openmed.core.labels import DIRECT_IDENTIFIER

    classes = gold_label_classes(fixtures)
    direct_labels = [
        label
        for label, entry in classes.items()
        if entry["policy_label"] == DIRECT_IDENTIFIER
    ]
    scores: dict[str, dict[str, Any]] = {view: {} for view in VIEWS}
    for view in VIEWS:
        for variant in variants:
            spans = {
                str(fixture.fixture_id): _clean_spans(
                    predictor(view, variant, fixture.text), len(fixture.text)
                )
                for fixture in fixtures
            }
            scores[view][variant] = score_view(fixtures, spans, direct_labels)
    evidence: dict[str, Any] = {
        "gold_labels": classes,
        "direct_identifier_labels": direct_labels,
        "views": scores,
    }
    if all(variant in scores[VIEW_MODEL] for variant in ("fp32", "int8")):
        evidence["int8_recall_delta"] = int8_delta(
            scores[VIEW_MODEL], direct_labels, criteria
        )
    return evidence


def _clean_spans(spans: Iterable[Mapping[str, Any]], length: int) -> Spans:
    cleaned: Spans = []
    for span in spans:
        start, end = int(span["start"]), int(span["end"])
        if 0 <= start < end <= length:
            cleaned.append(
                {"label": str(span.get("label") or ""), "start": start, "end": end}
            )
    return cleaned


def recall_reasons(evidence: Mapping[str, Any] | None, criteria: Criteria) -> list[str]:
    """Return recall gate reason codes for the bundled variant."""
    if evidence is None:
        return ["recall_not_measured"]
    reasons: list[str] = []
    pipeline = evidence["views"][VIEW_PIPELINE].get(criteria.bundle_variant)
    if pipeline is None:
        return ["recall_not_measured"]
    if (
        pipeline["direct_identifier_recall"]["min_label"]
        < criteria.min_direct_identifier_recall
    ):
        reasons.append("direct_identifier_recall_below_floor")
    if pipeline["critical_leaks"] > criteria.max_critical_leaks:
        reasons.append("critical_leak")
    if pipeline["span_integrity"]["violations"]:
        reasons.append("span_integrity_violation")
    delta = evidence.get("int8_recall_delta")
    if criteria.bundle_variant == "int8":
        if delta is None:
            reasons.append("int8_recall_delta_not_measured")
        elif not delta["passed"]:
            reasons.append("int8_recall_delta_exceeded")
    return reasons


def qualify_candidate(
    spec: CandidateSpec,
    criteria: Criteria,
    *,
    artifact_dir: Path | None = None,
    size_metadata: Mapping[str, Any] | None = None,
    fixtures: Sequence[Any] | None = None,
    predictor: Predictor | None = None,
) -> dict[str, Any]:
    """Return the qualification record for one candidate.

    Pass ``artifact_dir`` for a downloaded artifact (sizes, digests, card and
    recall), or ``size_metadata`` for a size-only check from a saved Hub API
    listing.
    """
    reasons: list[str] = []
    digests: dict[str, str] = {}
    card: dict[str, str] | None = None
    if artifact_dir is not None:
        sizes = local_file_sizes(artifact_dir)
        for variant, filename in VARIANT_FILES.items():
            if filename not in sizes:
                continue
            digests[filename] = sha256_file(artifact_dir / filename)
            expected = spec.graph_sha256.get(variant)
            if expected and digests[filename] != expected:
                reasons.append("artifact_digest_mismatch")
        for name in RUNTIME_FILES:
            if name in sizes:
                digests[name] = sha256_file(artifact_dir / name)
        if (artifact_dir / CARD_FILE).is_file():
            card = card_metadata((artifact_dir / CARD_FILE).read_text(encoding="utf-8"))
        source = "local_artifact"
    elif size_metadata is not None:
        sizes = hub_file_sizes(size_metadata)
        listed_sha = size_metadata.get("sha")
        if listed_sha and listed_sha != spec.revision:
            reasons.append("size_metadata_revision_mismatch")
        source = "hub_listing"
    else:
        raise QualificationError(
            "candidate needs an artifact directory or size metadata"
        )

    size = size_rows(sizes, criteria)
    bundle = size["variants"].get(criteria.bundle_variant, {})
    if bundle.get("status") != "measured":
        reasons.append("bundle_variant_missing")
    elif not bundle["within_bundle_budget"]:
        reasons.append("bundle_over_size_budget")
    if not any(name.startswith("tokenizer") for name in size["runtime_files"]):
        reasons.append("tokenizer_missing")

    provenance, provenance_reasons = provenance_findings(spec, card)
    reasons.extend(provenance_reasons)

    recall: dict[str, Any] | None = None
    if artifact_dir is not None and fixtures is not None and predictor is not None:
        variants = [
            variant
            for variant in VARIANTS
            if size["variants"][variant].get("status") == "measured"
        ]
        recall = measure_recall(fixtures, predictor, criteria, variants=variants)
    reasons.extend(recall_reasons(recall, criteria))

    unique = sorted(set(reasons))
    return {
        "repo_id": spec.repo_id,
        "revision": spec.revision,
        "measurement_source": source,
        "sizes": size,
        "digests": dict(sorted(digests.items())),
        "provenance": provenance,
        "recall": recall,
        "recall_status": "measured" if recall is not None else "not_measured",
        "qualified": not unique,
        "reasons": unique,
    }


def decide(
    candidates: Sequence[Mapping[str, Any]], criteria: Criteria
) -> dict[str, Any]:
    """Pick the smallest qualified candidate and its distribution route."""
    qualified = [candidate for candidate in candidates if candidate["qualified"]]
    if not qualified:
        return {
            "chosen": None,
            "variant": None,
            "distribution": None,
            "bundle_bytes": None,
        }
    chosen = min(
        qualified,
        key=lambda candidate: candidate["sizes"]["variants"][criteria.bundle_variant][
            "bundle_bytes"
        ],
    )
    row = chosen["sizes"]["variants"][criteria.bundle_variant]
    return {
        "chosen": chosen["repo_id"],
        "revision": chosen["revision"],
        "variant": criteria.bundle_variant,
        "bundle_bytes": row["bundle_bytes"],
        "distribution": (
            "companion_wheel"
            if row["fits_pypi_default_limit"]
            else "first_run_download"
        ),
    }


def build_report(
    candidates: Sequence[Mapping[str, Any]],
    criteria: Criteria,
    suite: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Assemble the value-free qualification report."""
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "criteria": criteria.to_dict(),
        "suite": suite,
        "views": {
            VIEW_MODEL: "OnnxModel predictions at the threshold",
            VIEW_PIPELINE: "openmed.deidentify masked spans via the ONNX backend",
        },
        "candidates": list(candidates),
        "decision": decide(candidates, criteria),
    }


def onnx_predictor(artifact_dir: Path, threshold: float) -> Predictor:
    """Return a predictor that runs the local artifact through ONNX Runtime.

    Models load lazily, once per view and variant, from local files only.
    """
    models: dict[tuple[str, str], Any] = {}

    def predict(view: str, variant: str, text: str) -> Spans:
        key = (view, variant)
        if view == VIEW_MODEL:
            if key not in models:
                from openmed.onnx.inference import OnnxModel

                models[key] = OnnxModel(artifact_dir, variant=variant)
            from openmed.core.labels import normalize_label

            return [
                {
                    "label": normalize_label(entity.label),
                    "start": entity.start,
                    "end": entity.end,
                }
                for entity in models[key].predict(text, threshold=threshold)
            ]
        if key not in models:
            from openmed.core.config import OpenMedConfig
            from openmed.core.models import ModelLoader

            config = OpenMedConfig(
                backend="onnx", onnx_variant=variant, local_only=True
            )
            models[key] = (config, ModelLoader(config))
        config, loader = models[key]
        import openmed

        result = openmed.deidentify(
            text,
            method="mask",
            model_name=str(artifact_dir),
            confidence_threshold=threshold,
            config=config,
            loader=loader,
        )
        return [
            {"label": entity.label, "start": entity.start, "end": entity.end}
            for entity in result.pii_entities
            if entity.start is not None and entity.end is not None
        ]

    return predict


def _pair(value: str, flag: str) -> tuple[str, Path]:
    repo_id, sep, path = value.partition("=")
    if not sep or not repo_id or not path:
        raise QualificationError(f"{flag} expects REPO_ID=PATH")
    return repo_id, Path(path).expanduser()


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run the qualification described by parsed CLI arguments."""
    from openmed.core.offline import network_blocked_if_offline

    criteria = Criteria(threshold=args.threshold)
    specs = load_candidate_specs(args.candidates_file)
    local = dict(_pair(value, "--candidate") for value in args.candidate)
    listed = dict(_pair(value, "--size-metadata") for value in args.size_metadata)
    unknown = (set(local) | set(listed)) - set(specs)
    if unknown:
        raise QualificationError("candidate is not in the committed candidate file")
    if not local and not listed:
        raise QualificationError("pass at least one --candidate or --size-metadata")

    suite = None
    fixtures = None
    if local:
        fixtures, suite = load_suites([Path(p) for p in args.suite], args.language)
    records = []
    # Measurement never needs the network: every input is already local.
    with network_blocked_if_offline(local_only=True):
        for repo_id in sorted(set(local) | set(listed)):
            spec = specs[repo_id]
            if repo_id in local:
                artifact_dir = local[repo_id]
                if not artifact_dir.is_dir():
                    raise QualificationError("candidate artifact directory is missing")
                records.append(
                    qualify_candidate(
                        spec,
                        criteria,
                        artifact_dir=artifact_dir,
                        fixtures=fixtures,
                        predictor=onnx_predictor(artifact_dir, criteria.threshold),
                    )
                )
            else:
                listing = json.loads(listed[repo_id].read_text(encoding="utf-8"))
                records.append(qualify_candidate(spec, criteria, size_metadata=listing))
    return build_report(records, criteria, suite)


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="REPO_ID=DIR",
        help="Downloaded artifact directory to measure fully.",
    )
    parser.add_argument(
        "--size-metadata",
        action="append",
        default=[],
        metavar="REPO_ID=JSON",
        help="Saved /api/models/<repo>?blobs=true listing for a size-only check.",
    )
    parser.add_argument(
        "--candidates-file",
        type=Path,
        default=DEFAULT_CANDIDATES_FILE,
        help="Committed candidate provenance JSON.",
    )
    parser.add_argument(
        "--suite",
        action="append",
        default=None,
        help="Synthetic fixture suite (JSON or JSONL); repeatable.",
    )
    parser.add_argument(
        "--language", default="en", help="Fixture language (default: en)."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Entity confidence threshold (default: 0.7, as openmed.deidentify).",
    )
    parser.add_argument("--output", type=Path, help="Write the JSON report here.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; exit 0 when a candidate is chosen."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.suite is None:
        args.suite = [str(path) for path in DEFAULT_SUITES]
    if not 0.0 <= args.threshold <= 1.0 or math.isnan(args.threshold):
        parser.error("--threshold must be between 0 and 1")
    try:
        report = run(args)
    except QualificationError as exc:
        print(f"qualification input error: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["decision"]["chosen"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

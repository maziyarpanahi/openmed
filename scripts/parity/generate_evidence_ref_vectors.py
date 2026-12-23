#!/usr/bin/env python3
"""Generate or check the shared EvidenceRef vectors for the native kits.

``tests/fixtures/parity/evidence_ref_v1.json`` lets OpenMedKit for Swift and
the Android kit read, validate and write span evidence exactly as
:class:`openmed.core.schemas.evidence_ref.EvidenceRef` does:

* ``valid``: canonical RFC 8785 JSON of references of both kinds. A kit must
  decode each one and encode it back to the same bytes, and report the same
  ``ref_digest``.
* ``invalid``: JSON text that Python refuses, with the reason code and field
  that :class:`~openmed.core.schemas.evidence_ref.EvidenceRefError` reports.
* ``text_locators``: synthetic text, a ``[start, end)`` range of Unicode
  scalar offsets and the expected ``text_span`` reference, whose digest is the
  keyed ``hmac-sha256`` text hash of the covered text under the published
  test-only key (``openmed.core.schemas.span.hmac_text_hash``).
* ``legacy_spans``: stored 4.x span records whose ``evidence`` is the
  free-form mapping. A kit must still decode them, reading the evidence as an
  empty list with the ``legacy_mapping`` decoding note.

Every value is synthetic and the Python reference produces every reference,
reason code and digest, so regeneration is byte-stable. ``--check`` (the
default) fails with value-free reason codes when the committed fixture is
stale; ``--write`` regenerates it.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmed.core.portable_bundle import MAX_SAFE_INTEGER  # noqa: E402
from openmed.core.schemas.evidence_ref import (  # noqa: E402
    EvidenceRef,
    EvidenceRefError,
)
from openmed.core.schemas.span import hmac_text_hash  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "parity" / "evidence_ref_v1.json"
UPDATE_COMMAND = "python scripts/parity/generate_evidence_ref_vectors.py --write"
SCHEMA = "openmed.evidence_ref_vectors"
VERSION = 1
LEGACY_NOTE = "legacy_mapping"

# Published, synthetic HMAC material for the text locators. It exists only so
# independent kits can reproduce the digests; never key real text with it.
TEST_KEY_ID = "test-only"
TEST_MATERIAL = "OpenMed evidence vectors v1: test only, never production"


def _sha256(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("utf-8")).hexdigest()


def _hmac(label: str) -> str:
    return hmac_text_hash(label, TEST_MATERIAL)


def _valid_refs() -> list[tuple[str, EvidenceRef]]:
    return [
        (
            "digest_minimal",
            EvidenceRef.for_digest("round_manifest", _sha256("synthetic manifest")),
        ),
        (
            "digest_all_members",
            EvidenceRef.for_digest(
                "round_manifest",
                _sha256("synthetic manifest with members"),
                media_type="application/json",
                evidence_schema="openmed.training.federated_round.v1",
                locator="art_SyntheticLocator0001",
            ),
        ),
        (
            "digest_keyed",
            EvidenceRef.for_digest("model_card", _hmac("synthetic model card")),
        ),
        (
            "text_span_minimal",
            EvidenceRef.for_text_span(_hmac("synthetic covered text"), 4, 13),
        ),
        (
            "text_span_with_locator",
            EvidenceRef.for_text_span(
                _hmac("synthetic page text"),
                0,
                1,
                evidence_type="page_text",
                locator="doc_SyntheticDocument01",
            ),
        ),
        (
            "text_span_max_offsets",
            EvidenceRef.for_text_span(
                _sha256("synthetic long artifact"),
                MAX_SAFE_INTEGER - 1,
                MAX_SAFE_INTEGER,
            ),
        ),
    ]


def _base_text_span() -> dict[str, Any]:
    return EvidenceRef.for_text_span(_hmac("synthetic base"), 2, 9).to_dict()


def _base_digest() -> dict[str, Any]:
    return EvidenceRef.for_digest(
        "round_manifest", _sha256("synthetic base"), media_type="application/json"
    ).to_dict()


def _edit(base: dict[str, Any], change: Callable[[dict[str, Any]], None]) -> str:
    document = copy.deepcopy(base)
    change(document)
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def _set(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        document[key] = value

    return change


def _drop(key: str) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        document.pop(key)

    return change


def _invalid_texts() -> list[tuple[str, str]]:
    span = _base_text_span()
    digest = _base_digest()
    canonical = json.dumps(span, sort_keys=True, separators=(",", ":"))
    return [
        ("not_json", "{"),
        ("not_object", "[]"),
        ("duplicate_member", canonical[:-1] + ',"kind":"text_span"}'),
        ("float_offset", canonical.replace('"start":2', '"start":2.0')),
        ("unknown_member", _edit(span, _set("text", "SYNTHETIC-SURFACE-TEXT"))),
        ("missing_digest", _edit(span, _drop("digest"))),
        ("missing_schema_version", _edit(span, _drop("schema_version"))),
        ("null_media_type", _edit(span, _set("media_type", None))),
        ("schema_version_2", _edit(span, _set("schema_version", 2))),
        ("schema_version_boolean", _edit(span, _set("schema_version", True))),
        ("kind_unknown", _edit(span, _set("kind", "page_box"))),
        ("kind_not_string", _edit(span, _set("kind", 1))),
        ("evidence_type_uppercase", _edit(span, _set("evidence_type", "Text"))),
        ("evidence_type_non_ascii", _edit(span, _set("evidence_type", "téxt"))),
        (
            "digest_uppercase_hex",
            _edit(span, _set("digest", "sha256:" + "A" * 64)),
        ),
        ("digest_unknown_algorithm", _edit(span, _set("digest", "md5:" + "0" * 32))),
        ("media_type_uppercase", _edit(digest, _set("media_type", "Application/JSON"))),
        ("evidence_schema_invalid", _edit(span, _set("evidence_schema", "Openmed"))),
        ("locator_path", _edit(span, _set("locator", "/synthetic/path/file.json"))),
        (
            "locator_url",
            _edit(span, _set("locator", "https://example.invalid/synthetic")),
        ),
        (
            "digest_with_location",
            _edit(digest, _set("location", {"start": 0, "end": 1})),
        ),
        ("text_span_without_location", _edit(span, _drop("location"))),
        ("location_empty_range", _edit(span, _set("location", {"start": 5, "end": 5}))),
        (
            "location_negative_start",
            _edit(span, _set("location", {"start": -1, "end": 3})),
        ),
        (
            "location_extra_member",
            _edit(span, _set("location", {"start": 0, "end": 1, "page": 1})),
        ),
        ("location_not_object", _edit(span, _set("location", [0, 1]))),
        (
            "location_beyond_safe_integer",
            _edit(span, _set("location", {"start": 0, "end": MAX_SAFE_INTEGER + 1})),
        ),
        (
            "location_boolean_start",
            _edit(span, _set("location", {"start": False, "end": 1})),
        ),
    ]


#: Synthetic texts and the scalar range each locator covers.
_TEXT_LOCATORS: tuple[tuple[str, str, int, int, str, str | None], ...] = (
    ("ascii_name", "Patient Quorble Zyxwick seen today.", 8, 23, "text", None),
    (
        "astral_prefix",
        "Note \U0001fa7a for Zyx Quorble, MRN SYN-0042.",
        11,
        22,
        "text",
        None,
    ),
    (
        "combining_marks",
        "Seen by Renée Quorble on rounds.",
        8,
        14,
        "text",
        "doc_SyntheticDocument01",
    ),
    ("whole_text", "SYN-0042", 0, 8, "identifier_text", None),
)


def _legacy_span(evidence: dict[str, Any], doc_id: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "doc_id": doc_id,
        "start": 8,
        "end": 23,
        "text_hash": _hmac("synthetic legacy span"),
        "entity_type": "full_name",
        "canonical_label": "FIRST_NAME",
        "policy_label": "DIRECT_IDENTIFIER",
        "regulatory_tags": ["hipaa:names"],
        "score": 0.97,
        "detector": "synthetic-detector",
        "evidence": evidence,
        "action": "mask",
        "replacement": "[FIRST_NAME]",
        "reversible_id": None,
        "section": None,
        "metadata": {"source": "synthetic"},
    }


def _legacy_spans() -> list[tuple[str, dict[str, Any]]]:
    typed = EvidenceRef.for_text_span(_hmac("synthetic legacy span"), 8, 23)
    return [
        ("empty_mapping", _legacy_span({}, "synthetic-legacy-001")),
        (
            "detector_rationale",
            _legacy_span(
                {
                    "rule": "synthetic_rule",
                    "patterns_version": "synthetic-1",
                    "custom_recognizer": False,
                    "structure_valid": True,
                    "validator": "synthetic_validator",
                    "sources": ["synthetic-detector"],
                    "threshold": 0.5,
                },
                "synthetic-legacy-002",
            ),
        ),
        (
            "typed_refs_member",
            _legacy_span(
                {"refs": [typed.to_dict()], "rule": "synthetic_rule"},
                "synthetic-legacy-003",
            ),
        ),
        (
            "nested_values",
            _legacy_span(
                {"window": [4, 24], "nested": {"weight": 0.5, "note": None}},
                "synthetic-legacy-004",
            ),
        ),
    ]


def _reason(text: str) -> tuple[str, str | None]:
    try:
        EvidenceRef.from_json(text)
    except EvidenceRefError as error:
        return error.reason_code, error.field
    raise AssertionError("invalid vector parsed")


def build() -> dict[str, Any]:
    """Return the fixture document."""
    valid = [
        {"id": case_id, "json": ref.to_json(), "ref_digest": ref.ref_digest}
        for case_id, ref in _valid_refs()
    ]
    invalid = []
    for case_id, text in _invalid_texts():
        reason, field = _reason(text)
        invalid.append(
            {"id": case_id, "json": text, "reason_code": reason, "field": field}
        )
    locators = []
    for case_id, text, start, end, evidence_type, locator in _TEXT_LOCATORS:
        ref = EvidenceRef.for_text_span(
            _hmac(text[start:end]),
            start,
            end,
            evidence_type=evidence_type,
            locator=locator,
        )
        locators.append(
            {
                "id": case_id,
                "text": text,
                "start": start,
                "end": end,
                "evidence_type": evidence_type,
                "locator": locator,
                "expected": ref.to_json(),
            }
        )
    legacy = [
        {
            "id": case_id,
            "span": span,
            "expected_evidence": [],
            "expected_note": LEGACY_NOTE,
        }
        for case_id, span in _legacy_spans()
    ]
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "synthetic_only": True,
        "description": (
            "Synthetic EvidenceRef vectors for the native kits. Every reference, "
            "reason code and digest is produced by "
            "openmed.core.schemas.evidence_ref.EvidenceRef. Regenerate with "
            f"{UPDATE_COMMAND}."
        ),
        "reference": "openmed.core.schemas.evidence_ref.EvidenceRef",
        "test_keys": [
            {
                "key_id": TEST_KEY_ID,
                "test_only": True,
                "encoding": "utf-8",
                "material": TEST_MATERIAL,
                "note": "Published test material. Never key real text with it.",
            }
        ],
        "offset_unit": "unicode_scalar",
        "text_digest": (
            "hmac-sha256 of the covered text encoded as UTF-8, keyed with the "
            "test key material encoded as UTF-8"
        ),
        "legacy_reading": (
            "A span whose evidence is a JSON object (the 4.x free-form mapping) "
            "decodes with an empty evidence list and the legacy_mapping note."
        ),
        "valid": valid,
        "invalid": invalid,
        "text_locators": locators,
        "legacy_spans": legacy,
    }


def render() -> str:
    """Return the fixture text."""
    return json.dumps(build(), indent=2, ensure_ascii=True) + "\n"


def check(path: Path = FIXTURE) -> list[str]:
    """Compare the committed fixture with a fresh render.

    Returns:
        ``fixture_missing`` or ``fixture_stale`` codes; empty when current.
    """
    if not path.is_file():
        return [f"fixture_missing path={path.name}"]
    if path.read_text(encoding="utf-8") != render():
        return [f"fixture_stale path={path.name}"]
    return []


def main(argv: Sequence[str] | None = None) -> int:
    """Run the generator; ``--check`` is the default."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="fail when stale")
    mode.add_argument("--write", action="store_true", help="regenerate in place")
    parser.add_argument("--fixture", default=str(FIXTURE), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    path = Path(args.fixture)
    if args.write:
        path.write_text(render(), encoding="utf-8")
        return 0
    problems = check(path)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"refresh with: {UPDATE_COMMAND}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate or check the shared de-identification receipt vectors for the kits.

OpenMedKit for Swift and the Android kit attach a value-free
:class:`openmed.core.schemas.policy_receipt.PolicyReceipt` to every
de-identification result. ``tests/fixtures/parity/deidentification_receipt_v1.json``
pins the receipt bytes a kit must produce, and the bytes it must accept or
refuse, with the Python envelope as the reference:

* ``profile``: the kit receipt profile. It follows the Python result receipt
  (``receipt_type`` ``deidentification``, ``decision`` ``completed``,
  ``source_schema`` ``openmed.deidentification_result.v1``, counts by
  canonical label and action, ``mapping_returned``, keyed ``input_text`` and
  ``output_text`` digests only when a receipt key is configured) and adds the
  optional ``model`` and ``bundle`` artifact digests and model labels a kit
  knows from its model catalog.
* ``policy_cases``: synthetic text and detections run through the shared
  portable policy engine (:func:`openmed.core.portable_policy.decide`). The
  receipt names the portable profile, its document schema version and its
  digest.
* ``method_cases``: method-based results (``mask`` or ``remove``) whose
  detector labels the kit normalizes through the portable taxonomy.
* ``verification``: receipts and the reason code the kit verifier reports.
* ``invalid``: receipt JSON that Python refuses, with the reason code and
  field that :class:`~openmed.core.schemas.policy_receipt.PolicyReceiptError`
  reports.

Every value is synthetic. The keys are published test-only material, so the
signatures and keyed content digests are reproducible; never key real text
with them. ``--check`` (the default) fails with value-free reason codes when
the committed fixture is stale; ``--write`` regenerates it.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmed.core.portable_policy import (  # noqa: E402
    PortableDetection,
    decide,
    load_portable_policy,
)
from openmed.core.schemas.policy_receipt import (  # noqa: E402
    PolicyReceipt,
    PolicyReceiptError,
    ReceiptPolicy,
    verify_policy_receipt,
)

FIXTURE = ROOT / "tests" / "fixtures" / "parity" / "deidentification_receipt_v1.json"
PORTABLE_VECTORS = (
    ROOT / "tests" / "fixtures" / "parity" / "portable_policy_vectors.json"
)
UPDATE_COMMAND = (
    "python scripts/parity/generate_deidentification_receipt_vectors.py --write"
)
SCHEMA = "openmed.deidentification_receipt_vectors"
VERSION = 1

RECEIPT_TYPE = "deidentification"
DECISION = "completed"
SOURCE_SCHEMA = "openmed.deidentification_result.v1"
DEFAULT_KEY_ID = "default"
UNMAPPED_LABEL = "unmapped"
OTHER_ACTION = "other"
LOCAL_MODEL_LABEL = "local"
CUSTOM_POLICY_ID = "custom"
CONTENT_DIGEST_CONTEXT = "openmed.policy_receipt.content_digest.v1"

# Published, synthetic HMAC material. It exists only so independent kits can
# reproduce the signatures and keyed digests; never key real text with it.
TEST_KEY_ID = "test-only"
TEST_MATERIAL = "OpenMed receipt vectors v1: test only, never production"
OTHER_KEY_ID = "test-only-other"
OTHER_MATERIAL = "OpenMed receipt vectors v1: a second test key"
TEST_KEYS = {TEST_KEY_ID: TEST_MATERIAL, OTHER_KEY_ID: OTHER_MATERIAL}

# A planted, obviously synthetic identifier: it must never reach a receipt.
SENTINEL = "Quorble Zyxwick"
SENTINEL_MRN = "MRN-PLANTED-0042"

_TOKEN_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_LABEL_RE = re.compile(r"[a-z0-9][a-z0-9_.:+-]{0,127}")
_KEY_SEGMENT_RE = re.compile(r"[A-Za-z0-9_]{1,64}")
_POLICY_ID_RE = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
_REVISION_RE = re.compile(r"[0-9a-f]{7,64}")
_HUB_ID_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?"
)

# Portable decision cases replayed through the receipt profile, with the
# receipt options each one uses.
POLICY_CASES = (
    ("threshold_label_floor_edges", "unsigned"),
    ("unknown_label_masked_by_default_profile", "signed"),
    ("identifier_aliases", "signed_model"),
    ("profile_keep_versus_mask", "unsigned_model"),
    ("high_recall_union_keeps_strongest_action", "signed"),
    ("overlap_specificity_wins_union_extent", "unsigned"),
    ("replace_without_key_uses_placeholder", "signed_model"),
    ("empty_input", "signed"),
)


def _sha256(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("utf-8")).hexdigest()


def _options() -> list[dict[str, Any]]:
    return [
        {"id": "unsigned"},
        {"id": "signed", "key_id": TEST_KEY_ID, "issued_at": "2026-01-02T03:04:05Z"},
        {
            "id": "signed_model",
            "key_id": TEST_KEY_ID,
            "issued_at": "2026-01-02T03:04:05Z",
            "model_id": "OpenMed/Synthetic-PII-Test-v1",
            "model_format": "mlx",
            "model_revision": "0123456789abcdef0123456789abcdef01234567",
            "model_digest": _sha256("synthetic model weights"),
            "bundle_digest": _sha256("synthetic model bundle"),
        },
        {
            # Path-like ids become ``local``; malformed labels are dropped.
            "id": "unsigned_model",
            "model_id": "synthetic/../weights",
            "model_format": "Not A Label",
            "model_revision": "not-hex",
        },
    ]


def model_label(model_id: Any) -> str | None:
    """Return the value-free ``model.id`` label for a model identifier."""
    if not isinstance(model_id, str) or not model_id:
        return None
    if _HUB_ID_RE.fullmatch(model_id) is None or ".." in model_id:
        return LOCAL_MODEL_LABEL
    label = model_id.lower().replace("/", ":")
    return label if _LABEL_RE.fullmatch(label) else LOCAL_MODEL_LABEL


def content_digest(key: bytes, name: str, content: str) -> str:
    """Return the keyed ``hmac-sha256`` digest a signed receipt records."""
    context = CONTENT_DIGEST_CONTEXT.encode("ascii") + b"\x00" + name.encode("ascii")
    derived = hmac.new(key, context, hashlib.sha256).digest()
    value = hmac.new(derived, content.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"hmac-sha256:{value}"


def kit_receipt(
    *,
    original_text: str,
    deidentified_text: str,
    spans: Sequence[tuple[str, str]],
    taxonomy_labels: frozenset[str],
    method: str | None,
    policy: Mapping[str, Any] | None,
    options: Mapping[str, Any],
) -> PolicyReceipt:
    """Build the kit receipt for one result.

    Args:
        original_text: Input text, read only for a keyed digest.
        deidentified_text: Output text, read only for a keyed digest.
        spans: ``(canonical_label, action)`` of every result span.
        taxonomy_labels: Portable canonical labels; others count as
            ``unmapped``.
        method: Method label, or ``None`` for policy results.
        policy: ``name``, ``schema_version`` and ``digest`` of the portable
            profile, or ``None``.
        options: One entry of the fixture's ``options`` table.

    Returns:
        The receipt, signed when the options name a key.
    """
    counts: dict[str, int] = {"entities": len(spans)}
    for canonical, action in spans:
        label = (
            canonical
            if canonical in taxonomy_labels and _KEY_SEGMENT_RE.fullmatch(canonical)
            else UNMAPPED_LABEL
        )
        counts[f"entities.{label}"] = counts.get(f"entities.{label}", 0) + 1
        token = action if _TOKEN_RE.fullmatch(action) else OTHER_ACTION
        counts[f"actions.{token}"] = counts.get(f"actions.{token}", 0) + 1
    labels: dict[str, str] = {}
    if method is not None and _LABEL_RE.fullmatch(method):
        labels["method"] = method
    model = model_label(options.get("model_id"))
    if model is not None:
        labels["model.id"] = model
    model_format = options.get("model_format")
    if isinstance(model_format, str) and _LABEL_RE.fullmatch(model_format):
        labels["model.format"] = model_format
    revision = options.get("model_revision")
    if isinstance(revision, str) and _REVISION_RE.fullmatch(revision):
        labels["model.revision"] = revision
    digests: dict[str, str] = {}
    for name in ("model", "bundle"):
        if f"{name}_digest" in options:
            digests[name] = options[f"{name}_digest"]
    key_id = options.get("key_id")
    key = TEST_KEYS[key_id].encode("utf-8") if key_id is not None else None
    if key is not None:
        digests["input_text"] = content_digest(key, "input_text", original_text)
        digests["output_text"] = content_digest(key, "output_text", deidentified_text)
    receipt_policy = None
    if policy is not None:
        name = policy["name"]
        version = str(policy["schema_version"])
        receipt_policy = ReceiptPolicy(
            policy_id=name if _POLICY_ID_RE.fullmatch(name) else CUSTOM_POLICY_ID,
            version=version if _VERSION_RE.fullmatch(version) else None,
            digest=policy["digest"],
        )
    receipt = PolicyReceipt(
        receipt_type=RECEIPT_TYPE,
        decision=DECISION,
        source_schema=SOURCE_SCHEMA,
        policy=receipt_policy,
        counts=counts,
        digests=digests,
        labels=labels,
        flags={"mapping_returned": False},
        issued_at=options.get("issued_at"),
    )
    return receipt if key is None else receipt.sign(key, key_id=key_id)


def _profile() -> dict[str, Any]:
    return {
        "receipt_type": RECEIPT_TYPE,
        "decision": DECISION,
        "source_schema": SOURCE_SCHEMA,
        "default_key_id": DEFAULT_KEY_ID,
        "counts": (
            "entities = number of result spans; entities.<canonical label> per "
            "span, or entities.unmapped when the label is not a portable "
            "taxonomy label; actions.<action> per span, or actions.other when "
            "the action is not a token"
        ),
        "labels": (
            "method (method results only); model.id, model.format and "
            "model.revision from the receipt options. model.id lowercases a "
            "hub-style id and maps '/' to ':'; a path-like or malformed id "
            "becomes 'local'. A malformed format or revision is dropped"
        ),
        "flags": "mapping_returned = false",
        "digests": (
            "model and bundle from the receipt options; input_text and "
            "output_text only when a receipt key is configured"
        ),
        "policy": (
            "policy results only: policy_id = portable profile name, version = "
            "profile document schema_version, digest = profile digest"
        ),
        "content_digest": (
            "hmac-sha256 of the UTF-8 text keyed with HMAC-SHA256(receipt key, "
            f"'{CONTENT_DIGEST_CONTEXT}' + 0x00 + digest name)"
        ),
        "issued_at": "caller-supplied in the receipt options; kits never read a clock",
        "signature": "HMAC-SHA256 over the unsigned canonical bytes when a key is set",
    }


def _policy_cases(options: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    portable = json.loads(PORTABLE_VECTORS.read_text(encoding="utf-8"))
    by_id = {case["id"]: case for case in portable["decision_cases"]}
    cases = []
    for case_id, option_id in POLICY_CASES:
        source = by_id[case_id]
        if source.get("overrides") or source.get("surrogate_key_id"):
            raise SystemExit(f"case_not_plain id={case_id}")
        policy = load_portable_policy(source["profile"])
        detections = [
            PortableDetection(
                label=item["label"],
                start=item["start"],
                end=item["end"],
                confidence_ppm=item["confidence_ppm"],
                source=item.get("source", "model"),
                validated=item.get("validated", True),
            )
            for item in source["detections"]
        ]
        outcome = decide(policy, source["text"], detections)
        result = outcome.result
        if result.deidentified_text != source["expected"]["deidentified_text"]:
            raise SystemExit(f"portable_output_mismatch id={case_id}")
        receipt = kit_receipt(
            original_text=source["text"],
            deidentified_text=result.deidentified_text,
            spans=[(span.canonical_label, span.action) for span in result.spans],
            taxonomy_labels=frozenset(policy.taxonomy.labels),
            method=None,
            policy={
                "name": policy.name,
                "schema_version": policy.document["schema_version"],
                "digest": policy.digest,
            },
            options=options[option_id],
        )
        cases.append(
            {
                "id": case_id,
                "profile": source["profile"],
                "text": source["text"],
                "detections": source["detections"],
                "options": option_id,
                "expected_deidentified_text": result.deidentified_text,
                "receipt_json": receipt.to_json(),
                "receipt_digest": receipt.receipt_digest,
            }
        )
    return cases


def _method_inputs() -> list[dict[str, Any]]:
    note = f"Patient {SENTINEL} has record {SENTINEL_MRN}."
    return [
        {
            "id": "mask_two_identifiers",
            "original_text": note,
            "deidentified_text": "Patient [full_name] has record [medical_record_number].",
            "method": "mask",
            "entities": [
                {"label": "full_name", "start": 8, "end": 23},
                {"label": "medical_record_number", "start": 35, "end": 51},
            ],
            "options": "signed_model",
        },
        {
            "id": "remove_unknown_label",
            "original_text": note,
            "deidentified_text": "Patient  has record .",
            "method": "remove",
            "entities": [
                {"label": "synthetic_unknown_kind", "start": 8, "end": 23},
                {"label": "mrn", "start": 35, "end": 51},
            ],
            "options": "signed",
        },
        {
            "id": "mask_no_entities",
            "original_text": "Synthetic note without identifiers.",
            "deidentified_text": "Synthetic note without identifiers.",
            "method": "mask",
            "entities": [],
            "options": "unsigned",
        },
        {
            "id": "mask_local_model",
            "original_text": note,
            "deidentified_text": "Patient [full_name] has record [medical_record_number].",
            "method": "mask",
            "entities": [
                {"label": "full_name", "start": 8, "end": 23},
                {"label": "medical_record_number", "start": 35, "end": 51},
            ],
            "options": "unsigned_model",
        },
    ]


def _method_cases(options: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    taxonomy = load_portable_policy("hipaa_safe_harbor").taxonomy
    labels = frozenset(taxonomy.labels)
    cases = []
    for item in _method_inputs():
        receipt = kit_receipt(
            original_text=item["original_text"],
            deidentified_text=item["deidentified_text"],
            spans=[
                (taxonomy.normalize(entity["label"])[0], item["method"])
                for entity in item["entities"]
            ],
            taxonomy_labels=labels,
            method=item["method"],
            policy=None,
            options=options[item["options"]],
        )
        cases.append(
            {
                **item,
                "receipt_json": receipt.to_json(),
                "receipt_digest": receipt.receipt_digest,
            }
        )
    return cases


def _base(method_cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    signed = next(case for case in method_cases if case["id"] == "mask_two_identifiers")
    return json.loads(signed["receipt_json"])


def _text(document: Any) -> str:
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def _edit(base: Mapping[str, Any], change: Callable[[dict[str, Any]], None]) -> str:
    document = copy.deepcopy(dict(base))
    change(document)
    return _text(document)


def _set(path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        *parents, leaf = path.split("/")
        target = document
        for parent in parents:
            target = target[parent]
        target[leaf] = value

    return change


def _drop(path: str) -> Callable[[dict[str, Any]], None]:
    def change(document: dict[str, Any]) -> None:
        *parents, leaf = path.split("/")
        target = document
        for parent in parents:
            target = target[parent]
        del target[leaf]

    return change


def _invalid_texts(base: Mapping[str, Any]) -> list[tuple[str, str]]:
    many = {f"entities.k{index}": 1 for index in range(257)}
    text_span = {
        "digest": "hmac-sha256:" + "a" * 64,
        "evidence_type": "text",
        "kind": "text_span",
        "location": {"end": 4, "start": 0},
        "schema_version": 1,
    }
    digest_ref = {
        "digest": "sha256:" + "b" * 64,
        "evidence_type": "round_manifest",
        "kind": "digest",
        "schema_version": 1,
    }
    cases: list[tuple[str, str]] = [
        ("not_an_object", "[]"),
        ("not_json", "{"),
        ("float_member", _text(base).replace('"entities":2', '"entities":2.0', 1)),
        ("duplicate_key", '{"decision":"completed",' + _text(base)[1:]),
        ("unknown_member", _edit(base, _set("note", "x"))),
        ("missing_flags", _edit(base, _drop("flags"))),
        ("missing_signature", _edit(base, _drop("signature"))),
        ("policy_not_object", _edit(base, _set("policy", "hipaa_safe_harbor"))),
        (
            "policy_unknown_member",
            _edit(
                base,
                _set(
                    "policy",
                    {"digest": None, "name": "x", "policy_id": "x", "version": None},
                ),
            ),
        ),
        (
            "policy_missing_version",
            _edit(base, _set("policy", {"digest": None, "policy_id": "x"})),
        ),
        (
            "policy_bad_id",
            _edit(
                base,
                _set("policy", {"digest": None, "policy_id": "Bad", "version": None}),
            ),
        ),
        (
            "policy_bad_digest",
            _edit(
                base,
                _set(
                    "policy",
                    {"digest": "sha256:xyz", "policy_id": "x", "version": None},
                ),
            ),
        ),
        (
            "policy_bad_version",
            _edit(
                base,
                _set("policy", {"digest": None, "policy_id": "x", "version": "-1"}),
            ),
        ),
        ("counts_not_object", _edit(base, _set("counts", [1]))),
        ("count_negative", _edit(base, _set("counts/entities", -1))),
        ("count_bool", _edit(base, _set("counts/entities", True))),
        ("count_unsafe", _edit(base, _set("counts/entities", 2**53))),
        ("count_key_invalid", _edit(base, _set("counts/Entities", 1))),
        ("too_many_counts", _edit(base, _set("counts", many))),
        ("band_invalid", _edit(base, _set("count_bands", {"entities": "GE 10"}))),
        ("digest_invalid", _edit(base, _set("digests/model", "md5:abc"))),
        ("label_invalid", _edit(base, _set("labels/method", "Mask"))),
        ("flag_not_bool", _edit(base, _set("flags/mapping_returned", 0))),
        ("reason_codes_not_list", _edit(base, _set("reason_codes", "ok"))),
        ("reason_code_invalid", _edit(base, _set("reason_codes", ["Bad Code"]))),
        ("reason_codes_unsorted", _edit(base, _set("reason_codes", ["b", "a"]))),
        ("reason_codes_duplicated", _edit(base, _set("reason_codes", ["a", "a"]))),
        ("evidence_not_list", _edit(base, _set("evidence", {}))),
        ("evidence_item_invalid", _edit(base, _set("evidence", [{"kind": "digest"}]))),
        (
            "evidence_not_canonical",
            _edit(base, _set("evidence", [text_span, digest_ref])),
        ),
        ("issued_at_invalid", _edit(base, _set("issued_at", "2026-01-02 03:04:05"))),
        ("schema_version_two", _edit(base, _set("schema_version", 2))),
        ("schema_version_bool", _edit(base, _set("schema_version", True))),
        ("receipt_type_invalid", _edit(base, _set("receipt_type", "De-Id"))),
        ("decision_invalid", _edit(base, _set("decision", "Completed"))),
        ("source_schema_invalid", _edit(base, _set("source_schema", "Bad Schema"))),
        ("signature_not_object", _edit(base, _set("signature", "abc"))),
        (
            "signature_missing_value",
            _edit(base, _drop("signature/value")),
        ),
        ("signature_algorithm", _edit(base, _set("signature/algorithm", "HMAC-MD5"))),
        ("signature_key_id_invalid", _edit(base, _set("signature/key_id", "-bad"))),
        ("signature_value_invalid", _edit(base, _set("signature/value", "ABC"))),
    ]
    return cases


def _reason(text: str) -> tuple[str, str | None]:
    try:
        PolicyReceipt.from_json(text)
    except PolicyReceiptError as error:
        return error.reason_code, error.field
    raise SystemExit("invalid_case_accepted")


def _verification(base: Mapping[str, Any]) -> list[dict[str, Any]]:
    signed = _text(base)
    unsigned = _edit(base, _set("signature", None))
    tampered = _edit(base, _set("counts/entities", 3))
    cases = [
        ("signed_verifies", signed, TEST_KEY_ID, None),
        ("signed_verifies_with_key_id", signed, TEST_KEY_ID, TEST_KEY_ID),
        ("unsigned_is_unsigned", unsigned, TEST_KEY_ID, None),
        ("tampered_count", tampered, TEST_KEY_ID, None),
        ("wrong_key", signed, OTHER_KEY_ID, None),
        ("key_id_mismatch", signed, TEST_KEY_ID, OTHER_KEY_ID),
        (
            "algorithm_unsupported",
            _edit(base, _set("signature/algorithm", "HMAC-SHA512")),
            TEST_KEY_ID,
            None,
        ),
        (
            "invalid_receipt",
            _edit(base, _set("labels/method", "Mask")),
            TEST_KEY_ID,
            None,
        ),
    ]
    rows = []
    for case_id, text, key_id, expected_key_id in cases:
        outcome = verify_policy_receipt(text, TEST_KEYS[key_id], key_id=expected_key_id)
        rows.append(
            {
                "id": case_id,
                "json": text,
                "key": key_id,
                "expected_key_id": expected_key_id,
                "reason_code": outcome.reason_code,
                "valid": outcome.valid,
                "receipt_digest": outcome.receipt_digest,
            }
        )
    return rows


def build() -> dict[str, Any]:
    """Return the fixture document."""
    options = {item["id"]: item for item in _options()}
    method_cases = _method_cases(options)
    base = _base(method_cases)
    invalid = []
    for case_id, text in _invalid_texts(base):
        reason, field = _reason(text)
        invalid.append(
            {"id": case_id, "json": text, "reason_code": reason, "field": field}
        )
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "synthetic_only": True,
        "description": (
            "Kit de-identification receipts: the bytes a kit builds for a "
            "result, receipts it must verify, and receipts it must refuse. "
            f"Regenerate with {UPDATE_COMMAND}."
        ),
        "profile": _profile(),
        "test_keys": [
            {
                "key_id": key_id,
                "material": material,
                "encoding": "utf-8",
                "test_only": True,
            }
            for key_id, material in TEST_KEYS.items()
        ],
        "planted_identifiers": [SENTINEL, SENTINEL_MRN],
        "options": list(options.values()),
        "policy_cases": _policy_cases(options),
        "method_cases": method_cases,
        "verification": _verification(base),
        "invalid": invalid,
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

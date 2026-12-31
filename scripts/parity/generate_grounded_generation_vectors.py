#!/usr/bin/env python3
"""Generate or check the shared grounded-generation envelope vectors.

``tests/fixtures/parity/grounded_generation_v1.json`` lets the OpenMedKit
Swift and Kotlin parsers read a grounded-generation envelope exactly as
:meth:`openmed.clinical.grounded_generation.GroundedGeneration.from_json`
does. Every value in it is produced by the Python reference:

``valid``
    Envelope JSON text, the canonical JSON the parsed envelope re-encodes to,
    its digest and the parsed fields a kit must expose, including each text
    evidence span as Unicode scalar, UTF-16 and UTF-8 offsets and the covered
    synthetic source text. Cases with a ``build`` block can also be rebuilt
    from their synthetic source text and claim text with the kit builders.
``invalid``
    Envelope JSON text with exactly one defect and the reason code Python
    raises for it: duplicate keys, unknown fields, out-of-range offsets,
    foreign references, notice and tier mismatches and so on.
``span_builds``
    Text-span evidence built from a synthetic source text and Unicode scalar
    offsets, with the expected reference digest and UTF-16 range, or the
    reason code for offsets past the source.

All source and claim text is synthetic and contains no identifiers. The
envelope JSON itself never carries claim or source text.

``--check`` (the default) fails with value-free reason codes when the committed
fixture is stale. ``--write`` regenerates it; review the diff and rerun the
Swift and Kotlin parser tests afterwards.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openmed.clinical.grounded_generation import (  # noqa: E402
    GROUNDED_GENERATION_ERROR_CODES,
    GROUNDED_GENERATION_SCHEMA_VERSION,
    MAX_CLAIMS,
    MAX_EVIDENCE_PER_CLAIM,
    SUPPORT_STATES,
    VERIFICATION_MODES,
    WITHHELD_REASONS,
    GroundedClaim,
    GroundedGeneration,
    GroundedGenerationError,
    GroundingSource,
    image_region_evidence,
    text_span_evidence,
)
from openmed.core.disclaimer import notice_catalog  # noqa: E402
from openmed.core.intended_use import RegulatoryTier  # noqa: E402
from openmed.core.portable_bundle import MAX_SAFE_INTEGER  # noqa: E402
from openmed.multimodal.abstention import (  # noqa: E402
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
)

FIXTURE = ROOT / "tests" / "fixtures" / "parity" / "grounded_generation_v1.json"
UPDATE_COMMAND = "python scripts/parity/generate_grounded_generation_vectors.py --write"
SCHEMA = "openmed.grounded_generation_vectors"
VERSION = 1

# Synthetic source texts. They mix ASCII, combining marks, CJK, Devanagari,
# Arabic and characters outside the Basic Multilingual Plane, so UTF-16 and
# UTF-8 offsets differ from Unicode scalar offsets.
ASCII_SOURCE = (
    "Synthetic note: denies fever. Mild dry cough for three days. "
    "Started amoxicillin 500 mg twice daily."
)
NON_BMP_SOURCE = (
    "Mood \U0001f642 stable. Rash \U00020bb7 on forearm. "
    "Score \U0001d400\U0001d401 rose; cough \u54b3\u55fd eased."
)
MIXED_SCRIPT_SOURCE = (
    "Cafe\u0301 visit: \u092c\u0941\u0916\u093e\u0930 (fever) and "
    "\u062d\u0645\u0649 noted; \U0001f469\u200d\U0001f469\u200d\U0001f467 "
    "household \U0001f1fa\U0001f1f3 aware."
)
IMAGE_DIGEST = "sha256:" + hashlib.sha256(b"synthetic-image-v1").hexdigest()
OTHER_DIGEST = "sha256:" + hashlib.sha256(b"another-synthetic-artifact").hexdigest()


def _find(text: str, fragment: str) -> tuple[int, int]:
    start = text.index(fragment)
    return start, start + len(fragment)


def _notice(notice_id: str | None):
    return None if notice_id is None else notice_catalog()[notice_id]


def _build(spec: Mapping[str, Any]) -> GroundedGeneration:
    """Build an envelope from a kit-facing ``build`` block."""

    source_spec = spec["source"]
    if source_spec["kind"] == "text":
        text = source_spec["text"]
        source = GroundingSource.for_text(text)
    else:
        text = None
        source = GroundingSource.for_image(
            source_spec["digest"],
            width=source_spec["width"],
            height=source_spec["height"],
            media_type=source_spec["media_type"],
        )
    claims = []
    for claim in spec["claims"]:
        if text is not None:
            evidence = tuple(
                text_span_evidence(text, start, end, source=source)
                for start, end in claim["spans"]
            )
        else:
            evidence = tuple(
                image_region_evidence(source, box) for box in claim["boxes"]
            )
        claims.append(
            GroundedClaim(
                text=claim["text"],
                evidence=evidence,
                support=claim["support"],
                claim_class=claim["claim_class"],
            )
        )
    abstention = spec["abstention"]
    return GroundedGeneration(
        capability=spec["capability"],
        regulatory_tier=RegulatoryTier(spec["regulatory_tier"]),
        source=source,
        claims=tuple(claims),
        withheld=spec["withheld"],
        abstention=None
        if abstention is None
        else AbstentionRecord(
            stage=AbstentionStage(abstention["stage"]),
            reason=AbstentionReason(abstention["reason"]),
        ),
        verification=spec["verification"],
        notice=_notice(spec["notice_id"]),
    )


def _builds() -> dict[str, dict[str, Any]]:
    """Kit-facing build blocks, keyed by valid case id."""

    fever = _find(ASCII_SOURCE, "denies fever")
    cough = _find(ASCII_SOURCE, "Mild dry cough for three days")
    drug = _find(ASCII_SOURCE, "amoxicillin")
    dose = _find(ASCII_SOURCE, "500 mg twice daily")
    mood = _find(NON_BMP_SOURCE, "\U0001f642 stable")
    rash = _find(NON_BMP_SOURCE, "\U00020bb7 on forearm")
    score = _find(NON_BMP_SOURCE, "\U0001d400\U0001d401")
    cjk = _find(NON_BMP_SOURCE, "\u54b3\u55fd eased")
    cafe = _find(MIXED_SCRIPT_SOURCE, "Cafe\u0301")
    hindi = _find(MIXED_SCRIPT_SOURCE, "\u092c\u0941\u0916\u093e\u0930")
    arabic = _find(MIXED_SCRIPT_SOURCE, "\u062d\u0645\u0649")
    family = _find(MIXED_SCRIPT_SOURCE, "\U0001f469\u200d\U0001f469\u200d\U0001f467")
    flag = _find(MIXED_SCRIPT_SOURCE, "\U0001f1fa\U0001f1f3 aware")

    def text_claim(text, *spans, support="unverified", claim_class=None):
        return {
            "claim_class": claim_class,
            "spans": [list(span) for span in spans],
            "support": support,
            "text": text,
        }

    def image_claim(text, *boxes, support="unverified"):
        return {
            "boxes": [list(box) for box in boxes],
            "claim_class": None,
            "support": support,
            "text": text,
        }

    def block(source, claims, **overrides):
        spec = {
            "abstention": None,
            "capability": "brief",
            "claims": claims,
            "notice_id": None,
            "regulatory_tier": "assistive_review",
            "source": source,
            "verification": "none",
            "withheld": {},
        }
        spec.update(overrides)
        return spec

    ascii_source = {"kind": "text", "text": ASCII_SOURCE}
    image_source = {
        "digest": IMAGE_DIGEST,
        "height": 480,
        "kind": "image",
        "media_type": "image/png",
        "width": 640,
    }
    return {
        "text-two-claims-unverified": block(
            ascii_source,
            [
                text_claim("The note says fever is denied.", fever),
                text_claim("A dry cough has lasted three days.", cough),
            ],
        ),
        "text-local-nli-supported-with-withheld": block(
            ascii_source,
            [
                text_claim(
                    "Amoxicillin 500 mg is taken twice daily.",
                    drug,
                    dose,
                    support="supported",
                    claim_class="medication",
                ),
            ],
            verification="local_nli",
            withheld={"contradicted": 1, "uncited": 2},
        ),
        "text-non-bmp-offsets": block(
            {"kind": "text", "text": NON_BMP_SOURCE},
            [
                text_claim("Mood is recorded as stable.", mood),
                text_claim("A forearm rash is noted.", rash),
                text_claim("The score rose and the cough eased.", score, cjk),
            ],
            capability="generate_text",
            notice_id="openmed.maple",
        ),
        "text-mixed-script-offsets": block(
            {"kind": "text", "text": MIXED_SCRIPT_SOURCE},
            [
                text_claim("A visit is recorded.", cafe, claim_class="encounter"),
                text_claim("Fever is noted in two scripts.", hindi, arabic),
                text_claim("The household is aware.", family, flag),
            ],
            capability="generate_text",
        ),
        "text-abstained-insufficient-evidence": block(
            ascii_source,
            [],
            withheld={"uncited": 1},
            abstention={
                "reason": "insufficient_evidence",
                "stage": "post_process",
            },
        ),
        "text-abstained-legacy-reason": block(
            ascii_source,
            [],
            capability="summarize",
            regulatory_tier="informational",
            abstention={"reason": "low_quality", "stage": "inference"},
        ),
        "text-empty-source-abstained": block(
            {"kind": "text", "text": ""},
            [],
            withheld={"quote_not_found": 3},
            abstention={"reason": "unsupported_claim", "stage": "inference"},
        ),
        "image-region-claim": block(
            image_source,
            [
                image_claim(
                    "A bandage is visible on the left forearm.",
                    (10, 20, 110, 220),
                    (300, 40, 640, 480),
                ),
            ],
            capability="visual_qa",
            regulatory_tier="restricted",
            notice_id="openmed.multimodal.visual_description.v1",
        ),
        "image-abstained": block(
            image_source,
            [],
            capability="visual_qa",
            regulatory_tier="restricted",
            withheld={"uncited": 1},
            abstention={
                "reason": "insufficient_evidence",
                "stage": "post_process",
            },
        ),
    }


def _dump(document: Any) -> str:
    return json.dumps(
        document, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    )


def _reordered(value: Any) -> Any:
    """Reverse every object's key order so parsers cannot rely on order."""

    if isinstance(value, dict):
        return {key: _reordered(value[key]) for key in sorted(value, reverse=True)}
    if isinstance(value, list):
        return [_reordered(item) for item in value]
    return value


def _offsets(text: str, start: int, end: int) -> dict[str, Any]:
    def utf16(offset: int) -> int:
        return len(text[:offset].encode("utf-16-le")) // 2

    def utf8(offset: int) -> int:
        return len(text[:offset].encode("utf-8"))

    return {
        "text": text[start:end],
        "utf16_end": utf16(end),
        "utf16_start": utf16(start),
        "utf8_end": utf8(end),
        "utf8_start": utf8(start),
    }


def _expected(envelope: GroundedGeneration, source_text: str | None) -> dict[str, Any]:
    claims = []
    for claim in envelope.claims:
        evidence = []
        for item in claim.evidence:
            ref = item.ref
            row: dict[str, Any] = {"kind": ref.kind}
            if item.box is not None:
                row["box"] = list(item.box)
            else:
                row["start"] = item.start
                row["end"] = item.end
                if source_text is not None:
                    row.update(_offsets(source_text, item.start, item.end))
            evidence.append(row)
        claims.append(
            {
                "claim_class": claim.claim_class,
                "claim_digest": claim.claim_digest,
                "evidence": evidence,
                "support": claim.support,
            }
        )
    abstention = envelope.abstention
    assert envelope.notice is not None
    return {
        "abstention": None if abstention is None else abstention.to_dict(),
        "capability": envelope.capability,
        "claim_count": len(envelope.claims),
        "claims": claims,
        "notice_id": envelope.notice.notice_id,
        "regulatory_tier": envelope.regulatory_tier.value,
        "released": envelope.released,
        "source_kind": envelope.source.kind,
        "source_length": envelope.source.length,
        "verification": envelope.verification,
        "withheld": dict(envelope.withheld),
        "withheld_total": envelope.withheld_total,
    }


def _valid_case(
    case_id: str,
    input_json: str,
    *,
    source_text: str | None = None,
    build: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    envelope = GroundedGeneration.from_json(input_json)
    if build is not None:
        rebuilt = _build(build)
        if rebuilt.to_json() != envelope.to_json():
            raise AssertionError(f"build_mismatch case={case_id}")
    return {
        "build": None if build is None else dict(build),
        "canonical_json": envelope.to_json(),
        "envelope_digest": envelope.envelope_digest,
        "expected": _expected(envelope, source_text),
        "id": case_id,
        "input_json": input_json,
        "source_text": source_text,
    }


def _valid_cases(builds: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    cases = []
    for case_id, spec in builds.items():
        envelope = _build(spec)
        source = spec["source"]
        text = source.get("text") if source["kind"] == "text" else None
        input_json = envelope.to_json()
        if case_id == "text-non-bmp-offsets":
            # Pretty-printed with every object's keys reversed: the canonical
            # form must not depend on the input layout.
            input_json = json.dumps(_reordered(envelope.to_dict()), indent=2)
        cases.append(_valid_case(case_id, input_json, source_text=text, build=spec))

    base = _build(builds["text-two-claims-unverified"]).to_dict()

    duplicated = copy.deepcopy(base)
    first = duplicated["claims"][0]["evidence"][0]
    duplicated["claims"][0]["evidence"] = [first, copy.deepcopy(first), first]
    cases.append(
        _valid_case(
            "text-duplicate-evidence-collapsed",
            _dump(duplicated),
            source_text=ASCII_SOURCE,
        )
    )

    optional = copy.deepcopy(base)
    ref = optional["claims"][1]["evidence"][0]["ref"]
    ref["digest"] = "hmac-sha256:" + hashlib.sha256(b"keyed-span-v1").hexdigest()
    ref["evidence_schema"] = "openmed.synthetic_note.v1"
    ref["media_type"] = "text/plain"
    cases.append(
        _valid_case(
            "text-ref-optional-members",
            _dump(optional),
            source_text=ASCII_SOURCE,
        )
    )

    large = copy.deepcopy(base)
    large["source"]["length"] = MAX_SAFE_INTEGER
    span = large["claims"][0]["evidence"][0]["ref"]["location"]
    span["start"], span["end"] = MAX_SAFE_INTEGER - 1, MAX_SAFE_INTEGER
    large["claims"] = large["claims"][:1]
    cases.append(_valid_case("text-max-safe-integer-offsets", _dump(large)))
    return cases


def _mutation(base: Mapping[str, Any], edit: Callable[[dict[str, Any]], Any]) -> str:
    document = copy.deepcopy(dict(base))
    edit(document)
    return _dump(document)


def _invalid_cases(builds: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    # One claim with one span keeps every mutated document small.
    text = _build(builds["text-two-claims-unverified"]).to_dict()
    text["claims"] = text["claims"][:1]
    nli = _build(builds["text-local-nli-supported-with-withheld"]).to_dict()
    image = _build(builds["image-region-claim"]).to_dict()
    abstained = _build(builds["text-abstained-insufficient-evidence"]).to_dict()
    compact = _dump(text)
    length = text["source"]["length"]
    informational = notice_catalog()["openmed.informational"]

    def ref(document: dict[str, Any], claim: int = 0, item: int = 0) -> dict[str, Any]:
        return document["claims"][claim]["evidence"][item]["ref"]

    def setter(path: Sequence[Any], value: Any) -> Callable[[dict[str, Any]], None]:
        def edit(document: dict[str, Any]) -> None:
            target: Any = document
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value

        return edit

    def remover(path: Sequence[Any]) -> Callable[[dict[str, Any]], None]:
        def edit(document: dict[str, Any]) -> None:
            target: Any = document
            for key in path[:-1]:
                target = target[key]
            del target[path[-1]]

        return edit

    def distinct_evidence(document: dict[str, Any]) -> None:
        template = document["claims"][0]["evidence"][0]
        items = []
        for start in range(MAX_EVIDENCE_PER_CLAIM + 1):
            item = copy.deepcopy(template)
            item["ref"]["location"] = {"end": start + 1, "start": start}
            items.append(item)
        document["claims"][0]["evidence"] = items

    span = ("claims", 0, "evidence", 0, "ref", "location")
    raw: list[tuple[str, str, str]] = [
        ("json-syntax-error", compact[:-1], "record_invalid"),
        ("json-top-level-array", "[" + compact + "]", "record_invalid"),
        ("json-trailing-data", compact + " {}", "record_invalid"),
        (
            "json-duplicate-top-level-key",
            '{"capability":"summarize",' + compact[1:],
            "record_invalid",
        ),
        (
            "json-duplicate-nested-key",
            compact.replace('"location":{', '"location":{"end":2,', 1),
            "record_invalid",
        ),
        (
            "json-float-number",
            compact.replace(f'"length":{length}', f'"length":{length}.0', 1),
            "record_invalid",
        ),
        (
            "json-exponent-number",
            compact.replace('"schema_version":1}', '"schema_version":1e0}', 1),
            "record_invalid",
        ),
        (
            "json-nan-constant",
            compact.replace(f'"length":{length}', '"length":NaN', 1),
            "record_invalid",
        ),
    ]
    mutations: list[tuple[str, Mapping[str, Any], Callable[..., Any], str]] = [
        ("top-unknown-field", text, setter(["extra"], 1), "field_unknown"),
        (
            "top-missing-regulatory-tier",
            text,
            remover(["regulatory_tier"]),
            "field_missing",
        ),
        (
            "top-null-regulatory-tier",
            text,
            setter(["regulatory_tier"], None),
            "field_null",
        ),
        ("top-missing-withheld", text, remover(["withheld"]), "field_missing"),
        ("claims-not-array", text, setter(["claims"], {}), "claims_invalid"),
        (
            "claims-over-limit",
            text,
            setter(["claims"], [{} for _ in range(MAX_CLAIMS + 1)]),
            "claim_limit_exceeded",
        ),
        (
            "withheld-missing-reason",
            text,
            remover(["withheld", "uncited"]),
            "withheld_invalid",
        ),
        (
            "withheld-unknown-reason",
            text,
            setter(["withheld", "hallucinated"], 0),
            "withheld_invalid",
        ),
        (
            "withheld-negative-count",
            text,
            setter(["withheld", "uncited"], -1),
            "withheld_invalid",
        ),
        (
            "withheld-boolean-count",
            text,
            setter(["withheld", "uncited"], True),
            "withheld_invalid",
        ),
        (
            "abstention-not-object",
            abstained,
            setter(["abstention"], "insufficient_evidence"),
            "abstention_invalid",
        ),
        (
            "abstention-generative-reason-at-preflight",
            abstained,
            setter(["abstention", "stage"], "preflight"),
            "abstention_invalid",
        ),
        (
            "abstention-version-mismatch",
            abstained,
            setter(["abstention", "schema_version"], 1),
            "abstention_invalid",
        ),
        (
            "abstention-version-newer",
            abstained,
            setter(["abstention", "schema_version"], 4),
            "abstention_invalid",
        ),
        (
            "abstention-extra-field",
            abstained,
            setter(["abstention", "detail"], "stopped"),
            "abstention_invalid",
        ),
        (
            "tier-not-string",
            text,
            setter(["regulatory_tier"], 3),
            "regulatory_tier_invalid",
        ),
        (
            "tier-unknown",
            text,
            setter(["regulatory_tier"], "unknown"),
            "regulatory_tier_invalid",
        ),
        ("source-not-object", text, setter(["source"], []), "source_invalid"),
        (
            "source-unknown-field",
            text,
            setter(["source", "width"], 10),
            "field_unknown",
        ),
        (
            "source-missing-length",
            text,
            remover(["source", "length"]),
            "field_missing",
        ),
        (
            "source-kind-unsupported",
            image,
            setter(["source", "kind"], "audio"),
            "source_invalid",
        ),
        (
            "source-digest-invalid",
            text,
            setter(["source", "digest"], "sha256:ABC"),
            "source_invalid",
        ),
        (
            "source-length-negative",
            text,
            setter(["source", "length"], -1),
            "source_invalid",
        ),
        (
            "source-length-above-max-safe-integer",
            text,
            setter(["source", "length"], MAX_SAFE_INTEGER + 1),
            "source_invalid",
        ),
        (
            "source-length-beyond-int64",
            text,
            setter(["source", "length"], 10**20),
            "source_invalid",
        ),
        (
            "source-length-boolean",
            text,
            setter(["source", "length"], True),
            "source_invalid",
        ),
        (
            "image-media-type-unsupported",
            image,
            setter(["source", "media_type"], "image/gif"),
            "source_invalid",
        ),
        (
            "image-width-zero",
            image,
            setter(["source", "width"], 0),
            "source_invalid",
        ),
        ("claim-not-object", text, setter(["claims", 0], []), "claim_invalid"),
        (
            "claim-carries-text",
            text,
            setter(["claims", 0, "text"], "The note says fever is denied."),
            "field_unknown",
        ),
        (
            "claim-digest-invalid",
            text,
            setter(["claims", 0, "claim_digest"], "sha256:00"),
            "claim_invalid",
        ),
        (
            "claim-class-invalid",
            text,
            setter(["claims", 0, "claim_class"], "Medication"),
            "claim_invalid",
        ),
        (
            "claim-evidence-not-array",
            text,
            setter(["claims", 0, "evidence"], {}),
            "evidence_invalid",
        ),
        (
            "claim-evidence-empty",
            text,
            setter(["claims", 0, "evidence"], []),
            "claim_unbound",
        ),
        (
            "claim-evidence-over-limit",
            text,
            distinct_evidence,
            "evidence_limit_exceeded",
        ),
        (
            "claim-support-unknown",
            text,
            setter(["claims", 0, "support"], "maybe"),
            "support_invalid",
        ),
        (
            "claim-support-mismatch",
            text,
            setter(["claims", 0, "support"], "supported"),
            "support_invalid",
        ),
        (
            "claim-support-contradicted-released",
            nli,
            setter(["claims", 0, "support"], "contradicted"),
            "support_invalid",
        ),
        (
            "evidence-not-object",
            text,
            setter(["claims", 0, "evidence", 0], "ref"),
            "evidence_invalid",
        ),
        (
            "evidence-unknown-field",
            text,
            setter(["claims", 0, "evidence", 0, "score"], 1),
            "field_unknown",
        ),
        (
            "evidence-ref-unknown-field",
            text,
            lambda d: ref(d).update({"text": "denies fever"}),
            "evidence_invalid",
        ),
        (
            "evidence-ref-digest-invalid",
            text,
            lambda d: ref(d).update({"digest": "md5:00"}),
            "evidence_invalid",
        ),
        (
            "evidence-ref-locator-missing",
            text,
            lambda d: ref(d).pop("locator"),
            "evidence_invalid",
        ),
        (
            "evidence-ref-locator-null",
            text,
            lambda d: ref(d).update({"locator": None}),
            "evidence_invalid",
        ),
        (
            "evidence-start-not-before-end",
            text,
            setter(
                [*span, "start"],
                text["claims"][0]["evidence"][0]["ref"]["location"]["end"],
            ),
            "evidence_invalid",
        ),
        (
            "evidence-start-negative",
            text,
            setter([*span, "start"], -1),
            "evidence_invalid",
        ),
        (
            "evidence-end-above-max-safe-integer",
            text,
            setter([*span, "end"], MAX_SAFE_INTEGER + 1),
            "evidence_invalid",
        ),
        (
            "evidence-location-extra-member",
            text,
            setter([*span, "page"], 1),
            "evidence_invalid",
        ),
        (
            "evidence-type-mismatch",
            text,
            lambda d: ref(d).update({"evidence_type": "image"}),
            "evidence_invalid",
        ),
        (
            "evidence-box-on-text-span",
            text,
            setter(["claims", 0, "evidence", 0, "box"], [0, 0, 1, 1]),
            "evidence_invalid",
        ),
        (
            "evidence-image-box-missing",
            image,
            remover(["claims", 0, "evidence", 0, "box"]),
            "evidence_invalid",
        ),
        (
            "evidence-image-box-degenerate",
            image,
            setter(["claims", 0, "evidence", 0, "box"], [10, 20, 10, 220]),
            "evidence_invalid",
        ),
        (
            "evidence-image-box-not-array",
            image,
            setter(["claims", 0, "evidence", 0, "box"], {"x0": 1}),
            "evidence_invalid",
        ),
        (
            "offset-beyond-source-length",
            text,
            setter([*span, "end"], length + 1),
            "reference_out_of_bounds",
        ),
        (
            "evidence-foreign-locator",
            text,
            lambda d: ref(d).update(
                {"locator": "src_" + OTHER_DIGEST.removeprefix("sha256:")}
            ),
            "reference_foreign_source",
        ),
        (
            "evidence-kind-mismatch-text-source",
            text,
            setter(
                ["claims", 0, "evidence", 0],
                {
                    "box": [0, 0, 1, 1],
                    "ref": {
                        **{
                            k: v
                            for k, v in image["claims"][0]["evidence"][0]["ref"].items()
                            if k != "locator"
                        },
                        "locator": text["claims"][0]["evidence"][0]["ref"]["locator"],
                    },
                },
            ),
            "reference_kind_mismatch",
        ),
        (
            "evidence-kind-mismatch-image-source",
            image,
            setter(
                ["claims", 0, "evidence", 0],
                {
                    "ref": {
                        **text["claims"][0]["evidence"][0]["ref"],
                        "locator": image["claims"][0]["evidence"][0]["ref"]["locator"],
                    }
                },
            ),
            "reference_kind_mismatch",
        ),
        (
            "image-ref-digest-foreign",
            image,
            lambda d: ref(d).update({"digest": OTHER_DIGEST}),
            "reference_foreign_source",
        ),
        (
            "image-box-beyond-width",
            image,
            setter(["claims", 0, "evidence", 0, "box"], [10, 20, 641, 220]),
            "reference_out_of_bounds",
        ),
        (
            "notice-not-object",
            text,
            setter(["notice"], "openmed.clinical"),
            "notice_invalid",
        ),
        (
            "notice-unknown-id",
            text,
            setter(["notice", "notice_id"], "openmed.unpublished"),
            "notice_invalid",
        ),
        (
            "notice-digest-mismatch",
            text,
            setter(["notice", "version_digest"], OTHER_DIGEST),
            "notice_invalid",
        ),
        (
            "notice-tier-mismatch",
            text,
            setter(
                ["notice"],
                {
                    "notice_id": informational.notice_id,
                    "version_digest": informational.version_digest,
                },
            ),
            "notice_invalid",
        ),
        (
            "notice-unknown-field",
            text,
            setter(["notice", "text"], "For review."),
            "field_unknown",
        ),
        (
            "review-required-false",
            text,
            setter(["review_required"], False),
            "review_required",
        ),
        (
            "review-required-integer",
            text,
            setter(["review_required"], 1),
            "review_required",
        ),
        (
            "schema-version-unsupported",
            text,
            setter(["schema_version"], 2),
            "schema_version_unsupported",
        ),
        (
            "capability-invalid",
            text,
            setter(["capability"], "Brief Summary"),
            "capability_invalid",
        ),
        (
            "verification-unknown",
            text,
            setter(["verification"], "remote_nli"),
            "verification_invalid",
        ),
        (
            "claims-empty-without-abstention",
            text,
            setter(["claims"], []),
            "abstention_required",
        ),
        (
            "claims-with-abstention",
            text,
            setter(["abstention"], abstained["abstention"]),
            "abstention_with_claims",
        ),
    ]
    cases = [
        {"code": code, "id": case_id, "input_json": body} for case_id, body, code in raw
    ]
    for case_id, base, edit, code in mutations:
        cases.append({"code": code, "id": case_id, "input_json": _mutation(base, edit)})
    for case in cases:
        try:
            GroundedGeneration.from_json(case["input_json"])
        except GroundedGenerationError as error:
            if error.reason_code != case["code"]:
                raise AssertionError(
                    f"code_mismatch case={case['id']} python={error.reason_code}"
                ) from None
        else:
            raise AssertionError(f"accepted case={case['id']}")
    return cases


def _span_builds() -> list[dict[str, Any]]:
    rows: list[tuple[str, str, int, int]] = [
        ("ascii", ASCII_SOURCE, *_find(ASCII_SOURCE, "denies fever")),
        ("after-emoji", NON_BMP_SOURCE, *_find(NON_BMP_SOURCE, "stable")),
        ("covers-emoji", NON_BMP_SOURCE, *_find(NON_BMP_SOURCE, "\U0001f642")),
        (
            "covers-cjk-extension-b",
            NON_BMP_SOURCE,
            *_find(NON_BMP_SOURCE, "\U00020bb7"),
        ),
        (
            "math-alphanumerics",
            NON_BMP_SOURCE,
            *_find(NON_BMP_SOURCE, "\U0001d400\U0001d401 rose"),
        ),
        ("combining-mark", MIXED_SCRIPT_SOURCE, *_find(MIXED_SCRIPT_SOURCE, "e\u0301")),
        (
            "zwj-sequence",
            MIXED_SCRIPT_SOURCE,
            *_find(MIXED_SCRIPT_SOURCE, "\U0001f469\u200d\U0001f469\u200d\U0001f467"),
        ),
        (
            "regional-indicators",
            MIXED_SCRIPT_SOURCE,
            *_find(MIXED_SCRIPT_SOURCE, "\U0001f1fa\U0001f1f3"),
        ),
        ("whole-source", NON_BMP_SOURCE, 0, len(NON_BMP_SOURCE)),
    ]
    out_of_bounds: list[tuple[str, str, int, int]] = [
        ("end-past-scalar-length", "\U0001f642\U0001f642", 0, 3),
        ("end-past-length-by-one", NON_BMP_SOURCE, 0, len(NON_BMP_SOURCE) + 1),
        ("start-not-before-end", ASCII_SOURCE, 5, 5),
        ("start-negative", ASCII_SOURCE, -1, 4),
        ("empty-source", "", 0, 1),
    ]
    cases = []
    for case_id, source, start, end in rows:
        evidence = text_span_evidence(source, start, end)
        cases.append(
            {
                "end": end,
                "expected": {
                    "digest": evidence.ref.digest,
                    "locator": evidence.ref.locator,
                    "ref_json": evidence.ref.to_json(),
                    "source_digest": GroundingSource.for_text(source).digest,
                    "source_length": len(source),
                    **_offsets(source, start, end),
                },
                "id": case_id,
                "source_text": source,
                "start": start,
            }
        )
    for case_id, source, start, end in out_of_bounds:
        try:
            text_span_evidence(source, start, end)
        except GroundedGenerationError as error:
            code = error.reason_code
        else:
            raise AssertionError(f"accepted span case={case_id}")
        cases.append(
            {
                "code": code,
                "end": end,
                "id": case_id,
                "source_text": source,
                "start": start,
            }
        )
    return cases


def build_document() -> dict[str, Any]:
    """Return the complete vector document."""

    builds = _builds()
    return {
        "envelope_schema_version": GROUNDED_GENERATION_SCHEMA_VERSION,
        "error_codes": sorted(GROUNDED_GENERATION_ERROR_CODES),
        "invalid": _invalid_cases(builds),
        "limits": {
            "max_claims": MAX_CLAIMS,
            "max_evidence_per_claim": MAX_EVIDENCE_PER_CLAIM,
            "max_safe_integer": MAX_SAFE_INTEGER,
        },
        "offset_unit": "unicode_scalar",
        "schema": SCHEMA,
        "span_builds": _span_builds(),
        "support_states": list(SUPPORT_STATES),
        "synthetic_only": True,
        "update_command": UPDATE_COMMAND,
        "valid": _valid_cases(builds),
        "verification_modes": list(VERIFICATION_MODES),
        "version": VERSION,
        "withheld_reasons": list(WITHHELD_REASONS),
    }


def render() -> str:
    """Return the fixture text exactly as committed."""

    return (
        json.dumps(build_document(), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )


def check(path: Path = FIXTURE) -> list[str]:
    """Return value-free problems with the committed fixture."""

    if not path.is_file():
        return ["fixture_missing"]
    if path.read_text(encoding="utf-8") != render():
        return ["fixture_stale"]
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

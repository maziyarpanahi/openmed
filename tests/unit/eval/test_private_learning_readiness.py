"""Tests for the v4.2 private-learning readiness gate (#5306, #5311)."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from openmed.core.schemas import load_schema, packaged_schema_paths
from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.eval.suites import private_learning_readiness as gate
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

EVIDENCE_KEY = b"synthetic-evidence-key-0123456789abcdef"
PACKET_KEY = b"synthetic-packet-key-0123456789abcdefgh"
COMMIT = "c" * 40
OTHER_COMMIT = "d" * 40
EVALUATED_AT = "2026-11-29T12:00:00Z"
GENERATED_AT = "2026-11-28T12:00:00Z"
SCHEMA = "openmed.eval.synthetic_evidence.v1"
GA_IDS = ("protocol_profile", "dp_utility_study", "sealed_site_evaluation")
EXIT_GATES = (
    "multi_node_chaos",
    "forbidden_data_audit",
    "aggregation_encoding_properties",
    "noise_sampling_properties",
    "metadata_parser_properties",
)


def _evidence_digest(item_id: str) -> str:
    return "sha256:" + hashlib.sha256(f"synthetic:{item_id}".encode()).hexdigest()


def _manifest(
    catalog: gate.ReleaseCatalog = gate.V4_2_CATALOG,
    *,
    ga_open: bool = True,
) -> dict[str, Any]:
    items = []
    for spec in catalog.items:
        open_item = spec.ga_only and ga_open
        items.append(
            {
                **spec.contract(),
                "item_id": spec.item_id,
                "required_evidence": (
                    None
                    if open_item
                    else gate.evidence_ref_for_item(
                        spec.item_id, _evidence_digest(spec.item_id), SCHEMA
                    ).to_dict()
                ),
            }
        )
    return {
        "items": items,
        "moved_work": [],
        "policy": {"max_evidence_age_seconds": 30 * 24 * 3600},
        "release": {"git_commit": COMMIT, "release_id": catalog.release_id},
        "schema_version": gate.MANIFEST_SCHEMA_VERSION,
    }


def _entry(
    item_id: str,
    *,
    evidence_digest: str | None = None,
    evidence_schema_version: str = SCHEMA,
    **overrides: Any,
) -> dict[str, Any]:
    ref = gate.evidence_ref_for_item(
        item_id, evidence_digest or _evidence_digest(item_id), evidence_schema_version
    )
    entry = {
        "evidence": ref.to_dict(),
        "generated_at": GENERATED_AT,
        "item_id": item_id,
        "schema_version": gate.EVIDENCE_SCHEMA_VERSION,
        "source_commit": COMMIT,
        "status": gate.PASSED,
    }
    entry.update(overrides)
    return gate.sign_private_learning_readiness_evidence(entry, EVIDENCE_KEY)


def _evidence(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _entry(item["item_id"])
        for item in manifest["items"]
        if item["required_evidence"] is not None
    ]


def _evaluate(
    manifest: dict[str, Any],
    evidence: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "source_commit": COMMIT,
        "evaluated_at": EVALUATED_AT,
        "evidence_key": EVIDENCE_KEY,
        "packet_key": PACKET_KEY,
    }
    arguments.update(kwargs)
    return gate.evaluate_private_learning_readiness(
        manifest, _evidence(manifest) if evidence is None else evidence, **arguments
    )


def _item(packet: dict[str, Any], item_id: str) -> dict[str, Any]:
    (row,) = [item for item in packet["items"] if item["item_id"] == item_id]
    return row


def _moved_row(work_ref: str, priority: str, privacy: bool) -> dict[str, Any]:
    return {
        "priority": priority,
        "privacy_invariant": privacy,
        "rationale_code": "deferred_by_scope_policy",
        "rationale_digest": "sha256:" + "e" * 64,
        "target_milestone": "v4.3",
        "work_ref": work_ref,
    }


def _without(manifest: dict[str, Any], item_id: str) -> dict[str, Any]:
    changed = copy.deepcopy(manifest)
    changed["items"] = [item for item in changed["items"] if item["item_id"] != item_id]
    return changed


# --- catalog ---------------------------------------------------------------


def test_v42_catalog_marks_the_outside_party_gates_ga_only() -> None:
    catalog = gate.V4_2_CATALOG

    assert {item.item_id for item in catalog.ga_items} == set(GA_IDS)
    assert {item.source_ref for item in catalog.ga_items} == {
        "gh-2876",
        "gh-3209",
        "gh-3212",
    }
    assert all(item.ga_target == "v7.0" for item in catalog.ga_items)
    ids = {item.item_id for item in catalog.items}
    assert "language_cohort" not in ids
    assert "synthetic_release_controls" not in ids
    exit_gates = {item.item_id for item in catalog.items if item.exit_gate}
    assert exit_gates == set(EXIT_GATES)
    assert {catalog.spec_for(ref).item_id for ref in ("gh-3211", "gh-3013")} == {
        "multi_node_chaos",
        "forbidden_data_audit",
    }


@pytest.mark.parametrize(
    "spec",
    [
        {"ga_only": True},
        {"ga_target": "v7.0"},
        {"ga_only": True, "ga_target": "v7.0", "exit_gate": True},
        {"ga_only": True, "ga_target": "seven"},
    ],
)
def test_item_spec_rejects_inconsistent_ga_contracts(spec: dict[str, Any]) -> None:
    with pytest.raises(gate.PrivateLearningReadinessError) as caught:
        gate.ReleaseItemSpec("synthetic_item", gate.P0, False, **spec)
    assert str(caught.value) == "catalog_invalid"


def test_catalog_rejects_a_ga_target_that_is_not_later() -> None:
    with pytest.raises(gate.PrivateLearningReadinessError):
        gate.ReleaseCatalog(
            "v4.2",
            (
                gate.ReleaseItemSpec(
                    "x", gate.P0, False, ga_only=True, ga_target="v4.2"
                ),
            ),
        )


# --- the tag/GA split ------------------------------------------------------


def test_experimental_tag_is_ready_while_ga_items_stay_open() -> None:
    packet = _evaluate(_manifest())

    assert packet["tag_decision"] == gate.READY
    assert packet["ga_decision"] == gate.BLOCKED
    assert packet["stability_label"] == gate.STABILITY_EXPERIMENTAL
    assert packet["release_authority"] == gate.RELEASE_AUTHORITY_NOT_GRANTED
    assert packet["reason_codes"] == []
    for item_id in GA_IDS:
        row = _item(packet, item_id)
        assert row["status"] == gate.OPEN
        assert row["reason_codes"] == ["ga_evidence_open"]
        assert row["ga_only"] is True and row["ga_target"] == "v7.0"
    assert [row["item_id"] for row in packet["items"]] == [
        item.item_id for item in gate.V4_2_CATALOG.items
    ]
    assert gate.verify_private_learning_readiness_packet(packet, PACKET_KEY)


def test_ga_is_ready_only_when_every_ga_item_passes() -> None:
    packet = _evaluate(_manifest(ga_open=False))

    assert packet["tag_decision"] == gate.READY
    assert packet["ga_decision"] == gate.READY
    assert packet["stability_label"] == gate.STABILITY_GA_CANDIDATE
    assert packet["release_authority"] == gate.RELEASE_AUTHORITY_NOT_GRANTED


def test_failed_ga_evidence_blocks_ga_but_not_the_tag() -> None:
    manifest = _manifest(ga_open=False)
    evidence = [
        _entry(entry["item_id"], status=gate.FAILED)
        if entry["item_id"] == "dp_utility_study"
        else entry
        for entry in _evidence(manifest)
    ]

    packet = _evaluate(manifest, evidence)

    assert packet["tag_decision"] == gate.READY
    assert packet["ga_decision"] == gate.BLOCKED
    assert packet["stability_label"] == gate.STABILITY_EXPERIMENTAL
    assert _item(packet, "dp_utility_study")["reason_codes"] == ["evidence_failed"]


@pytest.mark.parametrize("ga_item", GA_IDS)
def test_omitting_a_ga_item_fails_with_a_stable_code(ga_item: str) -> None:
    packet = _evaluate(_without(_manifest(), ga_item))

    assert packet["tag_decision"] == gate.BLOCKED
    assert packet["ga_decision"] == gate.BLOCKED
    assert "ga_item_omitted" in packet["reason_codes"]
    row = _item(packet, ga_item)
    assert row["status"] == gate.FAILED
    assert row["reason_codes"] == ["ga_item_omitted"]


@pytest.mark.parametrize(
    ("ga_item", "work_ref"),
    [
        ("protocol_profile", "gh-3209"),
        ("sealed_site_evaluation", "sealed_site_evaluation"),
    ],
)
def test_moving_a_ga_item_fails_with_a_stable_code(ga_item: str, work_ref: str) -> None:
    manifest = _without(_manifest(), ga_item)
    spec = gate.V4_2_CATALOG.spec_for(ga_item)
    manifest["moved_work"] = [
        _moved_row(work_ref, spec.priority, spec.privacy_invariant)
    ]

    packet = _evaluate(manifest)

    assert packet["tag_decision"] == gate.BLOCKED
    assert {"moved_work_refused", "ga_item_omitted"} <= set(packet["reason_codes"])
    (row,) = packet["moved_work"]
    assert row["accepted"] is False
    assert "moved_ga_item_refused" in row["reason_codes"]


def test_moving_a_still_declared_ga_item_is_refused() -> None:
    manifest = _manifest()
    manifest["moved_work"] = [_moved_row("gh-3212", gate.P0, True)]

    packet = _evaluate(manifest)

    (row,) = packet["moved_work"]
    assert {"moved_ga_item_refused", "moved_item_still_declared"} <= set(
        row["reason_codes"]
    )
    assert packet["tag_decision"] == gate.BLOCKED


@pytest.mark.parametrize("exit_gate", EXIT_GATES)
def test_failing_an_exit_gate_blocks_the_tag_whatever_the_ga_status(
    exit_gate: str,
) -> None:
    manifest = _manifest(ga_open=False)
    evidence = [
        _entry(entry["item_id"], status=gate.FAILED)
        if entry["item_id"] == exit_gate
        else entry
        for entry in _evidence(manifest)
    ]

    packet = _evaluate(manifest, evidence)

    assert packet["tag_decision"] == gate.BLOCKED
    assert packet["ga_decision"] == gate.BLOCKED
    assert all(_item(packet, item)["status"] == gate.PASSED for item in GA_IDS)
    assert _item(packet, exit_gate)["reason_codes"] == ["evidence_failed"]


@pytest.mark.parametrize("exit_gate", EXIT_GATES)
def test_exit_gates_can_never_be_moved(exit_gate: str) -> None:
    spec = gate.V4_2_CATALOG.spec_for(exit_gate)
    manifest = _without(_manifest(), exit_gate)
    manifest["moved_work"] = [
        _moved_row(spec.source_ref, spec.priority, spec.privacy_invariant)
    ]

    packet = _evaluate(manifest)

    (row,) = packet["moved_work"]
    assert "moved_exit_gate_refused" in row["reason_codes"]
    assert packet["tag_decision"] == gate.BLOCKED


def test_moving_ordinary_p1_work_with_rationale_keeps_the_tag_ready() -> None:
    manifest = _without(_manifest(), "compatibility_matrix")
    manifest["moved_work"] = [_moved_row("gh-3215", gate.P1, False)]

    packet = _evaluate(manifest)

    (row,) = packet["moved_work"]
    assert row["accepted"] is True and row["reason_codes"] == []
    assert "compatibility_matrix" not in {item["item_id"] for item in packet["items"]}
    assert packet["tag_decision"] == gate.READY


def test_moving_a_p0_item_is_refused() -> None:
    manifest = _without(_manifest(), "release_notes")
    manifest["moved_work"] = [_moved_row("release_notes", gate.P0, False)]

    packet = _evaluate(manifest)

    (row,) = packet["moved_work"]
    assert row["reason_codes"] == ["moved_p0_refused"]
    assert _item(packet, "release_notes")["reason_codes"] == ["item_undeclared"]
    assert packet["tag_decision"] == gate.BLOCKED


# --- a catalog without GA items behaves as a single decision ---------------

_PLAIN_CATALOG = gate.ReleaseCatalog(
    "v3.9",
    (
        gate.ReleaseItemSpec("scope_closed", gate.P0, False),
        gate.ReleaseItemSpec("privacy_evidence", gate.P0, True),
        gate.ReleaseItemSpec("compatibility", gate.P1, False, "gh-9001"),
    ),
)


@pytest.mark.parametrize("fail", [None, "privacy_evidence"])
def test_catalog_without_ga_items_has_one_decision(fail: str | None) -> None:
    manifest = _manifest(_PLAIN_CATALOG)
    evidence = [
        _entry(entry["item_id"], status=gate.FAILED)
        if entry["item_id"] == fail
        else entry
        for entry in _evidence(manifest)
    ]

    packet = _evaluate(manifest, evidence, catalogs={"v3.9": _PLAIN_CATALOG})

    expected = gate.BLOCKED if fail else gate.READY
    assert packet["tag_decision"] == packet["ga_decision"] == expected
    assert packet["stability_label"] == (
        gate.STABILITY_EXPERIMENTAL if fail else gate.STABILITY_GA_CANDIDATE
    )


# --- evidence negative cases -------------------------------------------------


def _tamper(entry: dict[str, Any]) -> dict[str, Any]:
    changed = dict(entry)
    changed["status"] = gate.PASSED if entry["status"] == gate.FAILED else gate.FAILED
    return changed


def _unsigned(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if key != "signature"}


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda entries, target: [e for e in entries if e["item_id"] != target], "evidence_missing"),
        (lambda entries, target: [_tamper(e) if e["item_id"] == target else e for e in entries], "evidence_signature_invalid"),
        (lambda entries, target: [_unsigned(e) if e["item_id"] == target else e for e in entries], "evidence_unsigned"),
        (lambda entries, target: [_entry(target, generated_at="2025-01-01T00:00:00Z") if e["item_id"] == target else e for e in entries], "evidence_stale"),
        (lambda entries, target: [_entry(target, generated_at="2026-12-01T00:00:00Z") if e["item_id"] == target else e for e in entries], "evidence_from_future"),
        (lambda entries, target: [_entry(target, source_commit=OTHER_COMMIT) if e["item_id"] == target else e for e in entries], "evidence_commit_mismatch"),
        (lambda entries, target: [_entry(target, evidence_digest="sha256:" + "f" * 64) if e["item_id"] == target else e for e in entries], "evidence_digest_mismatch"),
        (lambda entries, target: [_entry(target, evidence_schema_version="openmed.eval.other.v1") if e["item_id"] == target else e for e in entries], "evidence_schema_mismatch"),
        (lambda entries, target: entries + [_entry(target)], "evidence_duplicate"),
    ],
)  # fmt: skip
def test_each_evidence_failure_has_a_stable_reason(mutate, reason: str) -> None:
    manifest = _manifest()
    target = "site_lifecycle"

    packet = _evaluate(manifest, mutate(_evidence(manifest), target))

    assert _item(packet, target)["reason_codes"] == [reason]
    assert _item(packet, target)["status"] == gate.FAILED
    assert packet["tag_decision"] == gate.BLOCKED


def test_a_malformed_entry_fails_alone_instead_of_raising() -> None:
    manifest = _manifest()
    target = "site_lifecycle"
    entries = [
        {**entry, "status": [gate.PASSED]} if entry["item_id"] == target else entry
        for entry in _evidence(manifest)
    ]

    packet = _evaluate(manifest, entries)

    assert _item(packet, target)["reason_codes"] == ["evidence_invalid"]
    assert packet["tag_decision"] == gate.BLOCKED


def test_a_non_string_release_id_is_a_manifest_error() -> None:
    manifest = _manifest()
    manifest["release"]["release_id"] = [manifest["release"]["release_id"]]

    with pytest.raises(gate.PrivateLearningReadinessError) as caught:
        _evaluate(manifest, [])
    assert str(caught.value) == "manifest_invalid"


def test_wrong_release_commit_blocks_both_decisions() -> None:
    packet = _evaluate(_manifest(ga_open=False), source_commit=OTHER_COMMIT)

    assert packet["reason_codes"] == ["release_commit_mismatch"]
    assert packet["tag_decision"] == packet["ga_decision"] == gate.BLOCKED


def test_unexpected_and_reordered_items_are_release_failures() -> None:
    manifest = _manifest()
    reordered = copy.deepcopy(manifest)
    reordered["items"] = list(reversed(reordered["items"]))
    assert "manifest_item_order_invalid" in _evaluate(reordered)["reason_codes"]

    extra = _evidence(manifest) + [_entry("compatibility_matrix_extra")]
    packet = _evaluate(manifest, extra)
    assert "evidence_unexpected_item" in packet["reason_codes"]


# --- packet integrity and determinism ----------------------------------------


def test_packet_is_deterministic_across_evidence_order() -> None:
    manifest = _manifest()
    evidence = _evidence(manifest)

    first = _evaluate(manifest, evidence)
    second = _evaluate(manifest, list(reversed(evidence)))

    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_packet_verification_reason_codes() -> None:
    packet = _evaluate(_manifest())

    tampered = copy.deepcopy(packet)
    tampered["tag_decision"] = gate.BLOCKED
    assert (
        gate.verify_private_learning_readiness_packet(tampered, PACKET_KEY).reason_code
        == gate.PACKET_DIGEST_MISMATCH
    )
    other = gate.verify_private_learning_readiness_packet(packet, b"o" * 32)
    assert other.reason_code == gate.PACKET_SIGNATURE_INVALID
    unsigned = copy.deepcopy(packet)
    unsigned["receipt"]["signature"] = None
    assert (
        gate.verify_private_learning_readiness_packet(unsigned, PACKET_KEY).reason_code
        == gate.PACKET_UNSIGNED
    )
    assert not gate.verify_private_learning_readiness_packet({"x": 1}, PACKET_KEY)


@pytest.mark.parametrize("key", [b"", b"short", "text-key-not-bytes" * 4])
def test_keys_are_caller_supplied_and_long_enough(key: Any) -> None:
    with pytest.raises(gate.PrivateLearningReadinessError):
        _evaluate(_manifest(), evidence_key=key)
    with pytest.raises(gate.PrivateLearningReadinessError):
        gate.sign_private_learning_readiness_evidence(
            _unsigned(_entry("site_lifecycle")), key
        )


def test_packet_and_errors_are_value_free() -> None:
    markers = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]
    packet_text = json.dumps(_evaluate(_manifest()), sort_keys=True)
    assert all(marker not in packet_text for marker in markers)

    for case in FORBIDDEN_FIELD_CASES:
        manifest = _manifest()
        manifest["items"][0][case.field] = case.value
        with pytest.raises(gate.PrivateLearningReadinessError) as caught:
            _evaluate(manifest)
        assert str(caught.value) == "manifest_invalid"
        entry = _unsigned(_entry("site_lifecycle"))
        entry[case.field] = case.value
        with pytest.raises(gate.PrivateLearningReadinessError) as signing:
            gate.sign_private_learning_readiness_evidence(entry, EVIDENCE_KEY)
        assert str(signing.value) == "evidence_invalid"


# --- EvidenceRef inputs and the PolicyReceipt decision (#5311) ---------------


def test_every_manifest_item_and_entry_carries_a_valid_evidence_ref() -> None:
    validator = Draft202012Validator(load_schema("evidence_ref"))
    manifest = _manifest(ga_open=False)

    refs = [item["required_evidence"] for item in manifest["items"]]
    refs += [entry["evidence"] for entry in _evidence(manifest)]

    assert len(refs) == 2 * len(gate.V4_2_CATALOG.items)
    for ref in refs:
        assert list(validator.iter_errors(ref)) == []
        assert ref["kind"] == "digest"
        assert ref["evidence_schema"] == SCHEMA
    packet = _evaluate(manifest)
    for item in packet["items"]:
        assert list(validator.iter_errors(item["required_evidence"])) == []


def test_ready_packet_decision_is_a_signed_policy_receipt() -> None:
    packet = _evaluate(_manifest())

    assert gate.verify_private_learning_readiness_packet(packet, PACKET_KEY)
    receipt = gate.packet_receipt(packet)
    schema_errors = Draft202012Validator(load_schema("policy_receipt")).iter_errors(
        packet["receipt"]
    )
    assert list(schema_errors) == []
    assert receipt.receipt_type == gate.RECEIPT_TYPE
    assert receipt.decision == "ready"
    assert receipt.labels["source_commit"] == COMMIT
    assert receipt.labels["tag_decision"] == "ready"
    assert receipt.labels["ga_decision"] == "blocked"
    assert receipt.labels["stability_label"] == gate.STABILITY_EXPERIMENTAL
    assert receipt.labels["release_authority"] == gate.RELEASE_AUTHORITY_NOT_GRANTED
    assert receipt.flags == {"release_authority_granted": False}
    assert receipt.policy is not None
    assert receipt.policy.version == "v4.2"
    assert receipt.policy.digest == packet["catalog_digest"]
    assert receipt.issued_at == EVALUATED_AT
    assert receipt.signature is not None
    assert receipt.signature.key_id == gate.DEFAULT_PACKET_KEY_ID
    assert receipt.counts["items_open"] == len(GA_IDS)
    assert {ref.evidence_type for ref in receipt.evidence} == {
        item.item_id for item in gate.V4_2_CATALOG.items if not item.ga_only
    }
    assert receipt.verify(PACKET_KEY).valid


def test_receipt_and_view_must_agree() -> None:
    packet = _evaluate(_manifest())

    view = copy.deepcopy(packet)
    view["items"][0]["status"] = gate.FAILED
    assert (
        gate.verify_private_learning_readiness_packet(view, PACKET_KEY).reason_code
        == gate.PACKET_DIGEST_MISMATCH
    )
    receipt = copy.deepcopy(packet)
    receipt["receipt"]["labels"]["tag_decision"] = "blocked"
    assert (
        gate.verify_private_learning_readiness_packet(receipt, PACKET_KEY).reason_code
        == gate.PACKET_SIGNATURE_INVALID
    )
    broken = copy.deepcopy(packet)
    broken["receipt"]["extra"] = 1
    assert (
        gate.verify_private_learning_readiness_packet(broken, PACKET_KEY).reason_code
        == gate.PACKET_INVALID
    )


@pytest.mark.parametrize(
    "member", ["tag_decision", "ga_decision", "stability_label", "release"]
)
@pytest.mark.parametrize("value", [5, None, ["READY"]])
def test_a_malformed_view_member_is_reported_not_raised(
    member: str, value: object
) -> None:
    packet = _evaluate(_manifest())
    packet[member] = value

    result = gate.verify_private_learning_readiness_packet(packet, PACKET_KEY)

    assert not result
    assert result.reason_code in {gate.PACKET_INVALID, gate.PACKET_DIGEST_MISMATCH}


def test_blocked_packet_receipt_records_the_reason_codes() -> None:
    manifest = _manifest()
    evidence = [e for e in _evidence(manifest) if e["item_id"] != "multi_node_chaos"]

    packet = _evaluate(manifest, evidence)
    receipt = gate.packet_receipt(packet)

    assert receipt.decision == "blocked"
    assert "evidence_missing" in receipt.reason_codes
    assert gate.verify_private_learning_readiness_packet(packet, PACKET_KEY)


@pytest.mark.parametrize(
    "ref",
    [
        EvidenceRef.for_text_span("sha256:" + "a" * 64, 0, 4).to_dict(),
        EvidenceRef.for_digest("site_lifecycle", "hmac-sha256:" + "a" * 64).to_dict(),
        EvidenceRef.for_digest("site_lifecycle", "sha256:" + "a" * 64).to_dict(),
        {"digest": "sha256:" + "a" * 64},
    ],
)
def test_manifest_requires_digest_kind_refs_with_a_schema(ref: dict[str, Any]) -> None:
    manifest = _manifest()
    for item in manifest["items"]:
        if item["item_id"] == "site_lifecycle":
            item["required_evidence"] = ref

    with pytest.raises(gate.PrivateLearningReadinessError) as caught:
        _evaluate(manifest)
    assert str(caught.value) == "manifest_invalid"


def test_a_reference_to_other_evidence_is_a_digest_mismatch() -> None:
    manifest = _manifest()
    target = "site_lifecycle"
    other = gate.evidence_ref_for_item(
        "promotion_gate", _evidence_digest(target), SCHEMA
    )
    evidence = []
    for entry in _evidence(manifest):
        if entry["item_id"] == target:
            unsigned = _unsigned(entry)
            unsigned["evidence"] = other.to_dict()
            entry = gate.sign_private_learning_readiness_evidence(
                unsigned, EVIDENCE_KEY
            )
        evidence.append(entry)

    packet = _evaluate(manifest, evidence)

    assert _item(packet, target)["reason_codes"] == ["evidence_digest_mismatch"]


def test_gate_registers_no_evidence_or_receipt_schema_of_its_own() -> None:
    assert [
        path for path in packaged_schema_paths() if "private_learning" in path
    ] == []
    assert [path for path in packaged_schema_paths() if "readiness" in path] == []


def test_v1_manifest_upgrades_to_the_same_decision() -> None:
    v2 = _manifest()
    v1 = copy.deepcopy(v2)
    v1["schema_version"] = gate.MANIFEST_SCHEMA_VERSION_V1
    for item in v1["items"]:
        ref = item.pop("required_evidence")
        item["required_evidence_digest"] = None if ref is None else ref["digest"]
        item["required_schema_version"] = (
            None if ref is None else ref["evidence_schema"]
        )

    upgraded = gate.upgrade_manifest_v1(v1)

    assert upgraded == v2
    assert _evaluate(upgraded) == _evaluate(v2)
    with pytest.raises(gate.PrivateLearningReadinessError):
        _evaluate(v1, _evidence(v2))
    with pytest.raises(gate.PrivateLearningReadinessError):
        gate.upgrade_manifest_v1(v2)

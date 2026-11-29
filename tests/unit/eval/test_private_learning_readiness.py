"""Tests for the v4.2 private-learning tag/GA readiness gate (#5306)."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import pytest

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
                "required_evidence_digest": (
                    None if open_item else _evidence_digest(spec.item_id)
                ),
                "required_schema_version": None if open_item else SCHEMA,
            }
        )
    return {
        "items": items,
        "moved_work": [],
        "policy": {"max_evidence_age_seconds": 30 * 24 * 3600},
        "release": {"git_commit": COMMIT, "release_id": catalog.release_id},
        "schema_version": gate.MANIFEST_SCHEMA_VERSION,
    }


def _entry(item_id: str, **overrides: Any) -> dict[str, Any]:
    entry = {
        "evidence_digest": _evidence_digest(item_id),
        "evidence_schema_version": SCHEMA,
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
        if item["required_evidence_digest"] is not None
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
    unsigned = {**packet, "signature": None}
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

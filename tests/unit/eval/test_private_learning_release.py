"""Tests for the private-learning release gate (#3852, #5306, #5311)."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from openmed.core.errors import LegacyRootedError, OpenMedError
from openmed.core.schemas import load_schema, packaged_schema_paths
from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.eval.suites import private_learning_release as gate
from openmed.utils.stability import read_module_stability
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
    "accountant_composition_properties",
    "noise_sampling_properties",
    "metadata_parser_properties",
)
V33 = gate.V3_3_CATALOG
V42 = gate.V4_2_CATALOG
STABILITY_DECLARATION = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}


def _evidence_digest(item_id: str) -> str:
    return "sha256:" + hashlib.sha256(f"synthetic:{item_id}".encode()).hexdigest()


def _manifest(
    catalog: gate.ReleaseCatalog = V42,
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
                "non_compensable": True,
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
        "schema_version": gate.PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION,
    }


def _entry(
    item_id: str,
    *,
    evidence_digest: str | None = None,
    evidence_schema_version: str = SCHEMA,
    key: bytes = EVIDENCE_KEY,
    **overrides: Any,
) -> dict[str, Any]:
    ref = gate.evidence_ref_for_item(
        item_id, evidence_digest or _evidence_digest(item_id), evidence_schema_version
    )
    entry = {
        "evidence": ref.to_dict(),
        "generated_at": GENERATED_AT,
        "item_id": item_id,
        "schema_version": gate.PRIVATE_LEARNING_RELEASE_EVIDENCE_SCHEMA_VERSION,
        "source_commit": COMMIT,
        "status": gate.PASSED,
    }
    entry.update(overrides)
    return gate.sign_private_learning_evidence(entry, key)


def _evidence(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _entry(item["item_id"])
        for item in manifest["items"]
        if item["required_evidence"] is not None
    ]


def _evaluate(
    manifest: dict[str, Any],
    evidence: list[Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "source_commit": COMMIT,
        "evaluated_at": EVALUATED_AT,
        "evidence_key": EVIDENCE_KEY,
        "packet_key": PACKET_KEY,
    }
    arguments.update(kwargs)
    return gate.evaluate_private_learning_release(
        manifest, _evidence(manifest) if evidence is None else evidence, **arguments
    )


def _item(packet: dict[str, Any], item_id: str) -> dict[str, Any]:
    (row,) = [item for item in packet["items"] if item["item_id"] == item_id]
    return row


def _moved_row(
    work_ref: str,
    priority: str,
    privacy: bool,
    /,
    **overrides: Any,
) -> dict[str, Any]:
    row = {
        "priority": priority,
        "privacy_invariant": privacy,
        "rationale_code": "deferred_by_scope_policy",
        "rationale_digest": "sha256:" + "e" * 64,
        "target_milestone": "v4.3",
        "work_ref": work_ref,
    }
    row.update(overrides)
    return row


def _without(manifest: dict[str, Any], item_id: str) -> dict[str, Any]:
    changed = copy.deepcopy(manifest)
    changed["items"] = [item for item in changed["items"] if item["item_id"] != item_id]
    return changed


def _unsigned(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if key != "signature"}


def _assert_only_item_fails(
    packet: dict[str, Any], item_id: str, codes: set[str]
) -> None:
    assert packet["tag_decision"] == gate.BLOCKED
    assert packet["reason_codes"] == []
    for row in packet["items"]:
        if row["item_id"] == item_id:
            assert row["status"] == gate.FAILED
            assert set(row["reason_codes"]) == codes
        elif not row["ga_only"]:
            assert row["status"] == gate.PASSED, row["item_id"]


# --- one gate, its marker and its catalogs ---------------------------------


def test_the_gate_is_the_only_private_learning_release_gate() -> None:
    assert (
        importlib.util.find_spec("openmed.eval.suites.private_learning_readiness")
        is None
    )
    assert set(gate.PRIVATE_LEARNING_RELEASE_CATALOGS) == {"v3.3", "v4.2"}
    assert gate.PRIVATE_LEARNING_RELEASE_CATALOGS["v3.3"] is V33
    assert gate.PRIVATE_LEARNING_RELEASE_CATALOGS["v4.2"] is V42


def test_module_declares_the_private_learning_stability_marker() -> None:
    path = Path(gate.__file__)

    assert read_module_stability(path) == STABILITY_DECLARATION
    assert {item.ga_target for item in V42.ga_items} == {
        STABILITY_DECLARATION["ga_target"]
    }


def test_v42_catalog_marks_the_outside_party_gates_ga_only() -> None:
    assert {item.item_id for item in V42.ga_items} == set(GA_IDS)
    assert {item.source_ref for item in V42.ga_items} == {
        "gh-2876",
        "gh-3209",
        "gh-3212",
    }
    assert all(item.ga_target == "7.0" for item in V42.ga_items)
    ids = {item.item_id for item in V42.items}
    assert "language_cohort" not in ids
    assert "synthetic_release_controls" not in ids
    exit_gates = {item.item_id for item in V42.items if item.exit_gate}
    assert exit_gates == set(EXIT_GATES)
    assert {V42.spec_for(ref).item_id for ref in ("gh-3211", "gh-3013")} == {
        "multi_node_chaos",
        "forbidden_data_audit",
    }


def test_accountant_property_tests_are_their_own_exit_gate() -> None:
    accountant = V42.spec_for("gh-5313")
    encoding = V42.spec_for("gh-3689")

    assert accountant is not None and encoding is not None
    assert accountant.item_id == "accountant_composition_properties"
    assert accountant.exit_gate is True and accountant.privacy_invariant is True
    # #3689 is the fixed-point encoding codec, not the privacy accountant.
    assert encoding.item_id == "aggregation_encoding_properties"
    assert accountant is not encoding


def test_v33_catalog_has_no_ga_items_or_exit_gates() -> None:
    assert len(V33.items) == 20
    assert V33.ga_items == ()
    assert not any(item.exit_gate for item in V33.items)
    assert {"language_cohort", "synthetic_release_controls"} <= {
        item.item_id for item in V33.items
    }


@pytest.mark.parametrize(
    "spec",
    [
        {"ga_only": True},
        {"ga_target": "7.0"},
        {"ga_only": True, "ga_target": "7.0", "exit_gate": True},
        {"ga_only": True, "ga_target": "seven"},
        # The milestone spelling is refused: GA targets match the marker.
        {"ga_only": True, "ga_target": "v7.0"},
    ],
)
def test_item_spec_rejects_inconsistent_ga_contracts(spec: dict[str, Any]) -> None:
    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        gate.ReleaseItemSpec("synthetic_item", gate.P0, False, **spec)
    assert str(caught.value) == "catalog_invalid"


def test_catalog_rejects_a_ga_target_that_is_not_later() -> None:
    with pytest.raises(gate.PrivateLearningReleaseError):
        gate.ReleaseCatalog(
            "v4.2",
            (gate.ReleaseItemSpec("x", gate.P0, False, ga_only=True, ga_target="4.2"),),
        )


def test_catalogs_argument_must_map_release_ids_to_their_catalogs() -> None:
    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        _evaluate(_manifest(), catalogs={"v4.2": V33})
    assert str(caught.value) == "catalog_invalid"
    with pytest.raises(gate.PrivateLearningReleaseError):
        _evaluate(_manifest(), catalogs={"v4.2": "not-a-catalog"})


_PLAIN_CATALOG = gate.ReleaseCatalog(
    "v3.9",
    (
        gate.ReleaseItemSpec("scope_closed", gate.P0, False),
        gate.ReleaseItemSpec("privacy_evidence", gate.P0, True),
        gate.ReleaseItemSpec("compatibility", gate.P1, False, "gh-9001"),
    ),
)


@pytest.mark.parametrize("fail", [None, "privacy_evidence"])
def test_an_injected_catalog_without_ga_items_has_one_decision(
    fail: str | None,
) -> None:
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
    assert packet["release"]["release_id"] == "v3.9"
    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        _evaluate(manifest, evidence)
    assert str(caught.value) == "release_unsupported"


# --- the tag/GA split (v4.2) -------------------------------------------------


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
        assert row["ga_only"] is True and row["ga_target"] == "7.0"
    assert [row["item_id"] for row in packet["items"]] == [
        item.item_id for item in V42.items
    ]
    assert gate.verify_private_learning_release_packet(packet, PACKET_KEY)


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
    spec = V42.spec_for(ga_item)
    manifest["moved_work"] = [
        _moved_row(work_ref, spec.priority, spec.privacy_invariant)
    ]

    packet = _evaluate(manifest)

    assert packet["tag_decision"] == gate.BLOCKED
    assert {"moved_work_refused", "ga_item_omitted"} <= set(packet["reason_codes"])
    (row,) = packet["moved_work"]
    assert row["accepted"] is False
    assert "moved_ga_item_refused" in row["reason_codes"]
    assert _item(packet, ga_item)["reason_codes"] == [
        "ga_item_omitted",
        "item_move_refused",
    ]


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
    spec = V42.spec_for(exit_gate)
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
    assert _item(packet, "release_notes")["reason_codes"] == [
        "item_move_refused",
        "item_undeclared",
    ]
    assert packet["tag_decision"] == gate.BLOCKED


# --- the v3.3 catalog evaluates as before ------------------------------------


def _v33_move(**overrides: Any) -> dict[str, Any]:
    return _moved_row(
        "compatibility_matrix",
        gate.P1,
        False,
        **{
            "rationale_code": "blocked_by_external_dependency",
            "target_milestone": "v4.2",
            **overrides,
        },
    )


def _v33_case(name: str) -> tuple[dict[str, Any], list[Any]]:
    manifest = _manifest(V33)
    evidence = _evidence(manifest)
    if name == "complete":
        pass
    elif name == "missing":
        evidence = evidence[1:]
    elif name == "failed":
        evidence[0] = _entry("mvp_scope_closed", status=gate.FAILED)
    elif name == "moved_p1":
        manifest = _without(manifest, "compatibility_matrix")
        manifest["moved_work"] = [_v33_move()]
        evidence = _evidence(manifest)
    elif name == "moved_p0":
        manifest = _without(manifest, "release_notes")
        manifest["moved_work"] = [_v33_move(work_ref="release_notes", priority="P0")]
        evidence = _evidence(manifest)
    elif name == "moved_without_rationale":
        manifest = _without(manifest, "compatibility_matrix")
        manifest["moved_work"] = [_v33_move(rationale_digest=None)]
        evidence = _evidence(manifest)
    elif name == "compensable":
        manifest["items"][0]["non_compensable"] = False
    return manifest, evidence


@pytest.mark.parametrize(
    ("case", "decision"),
    [
        ("complete", gate.READY),
        ("missing", gate.BLOCKED),
        ("failed", gate.BLOCKED),
        ("moved_p1", gate.READY),
        ("moved_p0", gate.BLOCKED),
        ("moved_without_rationale", gate.BLOCKED),
        ("compensable", gate.BLOCKED),
    ],
)
def test_v33_catalog_has_one_decision_equal_to_its_old_decision(
    case: str, decision: str
) -> None:
    manifest, evidence = _v33_case(case)

    packet = _evaluate(manifest, evidence)

    assert packet["tag_decision"] == packet["ga_decision"] == decision
    assert packet["stability_label"] == (
        gate.STABILITY_GA_CANDIDATE
        if decision == gate.READY
        else gate.STABILITY_EXPERIMENTAL
    )
    assert gate.verify_private_learning_release_packet(packet, PACKET_KEY)


def test_complete_v33_packet_lists_every_item_and_no_score() -> None:
    packet = _evaluate(_manifest(V33))

    assert [row["item_id"] for row in packet["items"]] == [
        spec.item_id for spec in V33.items
    ]
    assert all(row["status"] == gate.PASSED for row in packet["items"])
    assert not {"score", "pass_rate", "overall_score"} & set(packet)
    for row in packet["items"]:
        assert set(row) == {
            "entry_digest",
            "exit_gate",
            "ga_only",
            "ga_target",
            "item_id",
            "priority",
            "privacy_invariant",
            "reason_codes",
            "required_evidence",
            "status",
        }


@pytest.mark.parametrize(
    "item_id",
    ["mvp_scope_closed", "security_privacy_evidence"],
)
def test_v33_moving_p0_or_privacy_invariant_item_cannot_remove_it(item_id: str) -> None:
    spec = V33.spec_for(item_id)
    manifest = _without(_manifest(V33), item_id)
    manifest["moved_work"] = [
        _v33_move(
            work_ref=item_id,
            priority=spec.priority,
            privacy_invariant=spec.privacy_invariant,
        )
    ]

    packet = _evaluate(manifest)

    (moved,) = packet["moved_work"]
    expected = {"moved_p0_refused"}
    if spec.privacy_invariant:
        expected.add("moved_privacy_invariant_refused")
    assert set(moved["reason_codes"]) == expected
    assert packet["tag_decision"] == gate.BLOCKED
    row = _item(packet, item_id)
    assert row["status"] == gate.FAILED
    assert set(row["reason_codes"]) == {"item_move_refused", "item_undeclared"}


def test_v33_moving_p0_by_declaring_it_p1_is_refused() -> None:
    manifest = _without(_manifest(V33), "release_notes")
    manifest["moved_work"] = [_v33_move(work_ref="release_notes")]

    packet = _evaluate(manifest)

    (moved,) = packet["moved_work"]
    assert set(moved["reason_codes"]) == {"moved_contract_mismatch", "moved_p0_refused"}
    assert _item(packet, "release_notes")["status"] == gate.FAILED


def test_v33_workstream_p0_or_privacy_invariant_moves_are_refused() -> None:
    manifest = _manifest(V33)
    manifest["moved_work"] = [
        _v33_move(work_ref="gh-2821", priority="P0"),
        _v33_move(work_ref="gh-3875", priority="P2", privacy_invariant=True),
    ]

    packet = _evaluate(manifest)

    rows = {row["work_ref"]: row for row in packet["moved_work"]}
    assert rows["gh-2821"]["reason_codes"] == ["moved_p0_refused"]
    assert rows["gh-3875"]["reason_codes"] == ["moved_privacy_invariant_refused"]
    assert packet["tag_decision"] == gate.BLOCKED


def test_moves_need_a_rationale_and_a_later_milestone() -> None:
    manifest = _without(_manifest(V33), "compatibility_matrix")
    manifest["moved_work"] = [
        _v33_move(rationale_code="because", target_milestone="v3.3")
    ]

    packet = _evaluate(manifest)

    (moved,) = packet["moved_work"]
    assert moved["reason_codes"] == [
        "moved_rationale_invalid",
        "moved_target_not_later",
    ]
    assert moved["rationale_code"] is None
    row = _item(packet, "compatibility_matrix")
    assert set(row["reason_codes"]) == {"item_move_refused", "item_undeclared"}


@pytest.mark.parametrize("missing", ["rationale_code", "rationale_digest"])
def test_moved_work_requires_recorded_rationale(missing: str) -> None:
    manifest = _without(_manifest(V33), "compatibility_matrix")
    manifest["moved_work"] = [_v33_move(**{missing: None})]

    packet = _evaluate(manifest)

    (moved,) = packet["moved_work"]
    assert moved["accepted"] is False
    assert moved["reason_codes"] == ["moved_rationale_missing"]
    assert "moved_work_refused" in packet["reason_codes"]


def test_moved_item_still_declared_and_duplicate_moves_are_refused() -> None:
    manifest = _manifest(V33)
    manifest["moved_work"] = [_v33_move(), _v33_move()]

    packet = _evaluate(manifest)

    assert len(packet["moved_work"]) == 2
    for row in packet["moved_work"]:
        assert set(row["reason_codes"]) == {
            "moved_duplicate",
            "moved_item_still_declared",
        }
    assert _item(packet, "compatibility_matrix")["status"] == gate.PASSED
    assert packet["tag_decision"] == gate.BLOCKED


# --- manifest items: non-compensable, declared once, in catalog order ---------


@pytest.mark.parametrize("catalog", [V33, V42], ids=["v3.3", "v4.2"])
def test_a_compensable_or_downgraded_item_fails_alone(
    catalog: gate.ReleaseCatalog,
) -> None:
    manifest = _manifest(catalog)
    for row in manifest["items"]:
        if row["item_id"] == "security_privacy_evidence":
            row["privacy_invariant"] = False
            row["priority"] = gate.P2
            row["non_compensable"] = False

    packet = _evaluate(manifest)

    _assert_only_item_fails(
        packet,
        "security_privacy_evidence",
        {"item_contract_mismatch", "item_compensable"},
    )


def test_a_repeated_declaration_fails_the_item_and_the_release() -> None:
    manifest = _manifest(V33)
    evidence = _evidence(manifest)
    duplicate = copy.deepcopy(manifest["items"][-1])
    unknown = {**copy.deepcopy(manifest["items"][-1]), "item_id": "unknown_item"}
    manifest["items"] = [*manifest["items"], duplicate, unknown]

    packet = _evaluate(manifest, evidence)

    assert set(packet["reason_codes"]) == {
        "manifest_item_duplicate",
        "manifest_item_unknown",
    }
    assert _item(packet, duplicate["item_id"])["reason_codes"] == [
        "item_declared_twice"
    ]
    assert packet["tag_decision"] == gate.BLOCKED


def test_unexpected_and_reordered_items_are_release_failures() -> None:
    manifest = _manifest()
    reordered = copy.deepcopy(manifest)
    reordered["items"] = list(reversed(reordered["items"]))
    assert "manifest_item_order_invalid" in _evaluate(reordered)["reason_codes"]

    extra = _evidence(manifest) + [_entry("compatibility_matrix_extra")]
    packet = _evaluate(manifest, extra)
    assert "evidence_unexpected_item" in packet["reason_codes"]


def test_an_undeclared_item_cannot_be_dropped_from_the_manifest() -> None:
    manifest = _without(_manifest(V33), "release_notes")
    evidence = [e for e in _evidence(_manifest(V33)) if e["item_id"] != "release_notes"]

    packet = _evaluate(manifest, evidence)

    _assert_only_item_fails(packet, "release_notes", {"item_undeclared"})
    # Evidence for an undeclared item has no declared reference to match.
    stray = _evaluate(manifest, [*evidence, _entry("release_notes")])
    assert stray["reason_codes"] == ["evidence_unexpected_item"]


# --- evidence negative cases -------------------------------------------------


def _tamper(entry: dict[str, Any]) -> dict[str, Any]:
    changed = copy.deepcopy(entry)
    changed["status"] = gate.PASSED if entry["status"] == gate.FAILED else gate.FAILED
    return changed


def _tamper_digest(entry: dict[str, Any]) -> dict[str, Any]:
    changed = copy.deepcopy(entry)
    changed["evidence"]["digest"] = "sha256:" + "f" * 64
    return changed


def _foreign(target: str) -> dict[str, Any]:
    return _entry(target, key=b"f" * 40)


@pytest.mark.parametrize("catalog", [V33, V42], ids=["v3.3", "v4.2"])
@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda entries, target: [e for e in entries if e["item_id"] != target], "evidence_missing"),
        (lambda entries, target: [_tamper(e) if e["item_id"] == target else e for e in entries], "evidence_signature_invalid"),
        (lambda entries, target: [_tamper_digest(e) if e["item_id"] == target else e for e in entries], "evidence_signature_invalid"),
        (lambda entries, target: [_foreign(target) if e["item_id"] == target else e for e in entries], "evidence_signature_invalid"),
        (lambda entries, target: [_unsigned(e) if e["item_id"] == target else e for e in entries], "evidence_unsigned"),
        (lambda entries, target: [{**e, "signature": None} if e["item_id"] == target else e for e in entries], "evidence_unsigned"),
        (lambda entries, target: [_entry(target, generated_at="2025-01-01T00:00:00Z") if e["item_id"] == target else e for e in entries], "evidence_stale"),
        (lambda entries, target: [_entry(target, generated_at="2026-12-01T00:00:00Z") if e["item_id"] == target else e for e in entries], "evidence_from_future"),
        (lambda entries, target: [_entry(target, source_commit=OTHER_COMMIT) if e["item_id"] == target else e for e in entries], "evidence_commit_mismatch"),
        (lambda entries, target: [_entry(target, evidence_digest="sha256:" + "f" * 64) if e["item_id"] == target else e for e in entries], "evidence_digest_mismatch"),
        (lambda entries, target: [_entry(target, evidence_schema_version="openmed.eval.other.v1") if e["item_id"] == target else e for e in entries], "evidence_schema_mismatch"),
        (lambda entries, target: [_entry(target, status=gate.FAILED) if e["item_id"] == target else e for e in entries], "evidence_failed"),
        (lambda entries, target: [{**e, "status": "mostly_passed"} if e["item_id"] == target else e for e in entries], "evidence_invalid"),
        (lambda entries, target: [{**e, "status": [gate.PASSED]} if e["item_id"] == target else e for e in entries], "evidence_invalid"),
        (lambda entries, target: entries + [_entry(target)], "evidence_duplicate"),
    ],
)  # fmt: skip
def test_each_evidence_failure_fails_only_its_item_with_a_stable_reason(
    mutate, reason: str, catalog: gate.ReleaseCatalog
) -> None:
    manifest = _manifest(catalog)
    target = "site_lifecycle"

    packet = _evaluate(manifest, mutate(_evidence(manifest), target))

    _assert_only_item_fails(packet, target, {reason})


def test_multiple_failures_are_reported_together_without_masking() -> None:
    manifest = _manifest(V33)
    evidence = [
        _entry(
            e["item_id"],
            status=gate.FAILED,
            source_commit=OTHER_COMMIT,
            generated_at="2026-10-01T00:00:00Z",
        )
        if e["item_id"] == "mvp_scope_closed"
        else e
        for e in _evidence(manifest)
        if e["item_id"] != "protocol_profile"
    ]

    packet = _evaluate(manifest, evidence)

    assert set(_item(packet, "mvp_scope_closed")["reason_codes"]) == {
        "evidence_commit_mismatch",
        "evidence_failed",
        "evidence_stale",
    }
    assert _item(packet, "protocol_profile")["reason_codes"] == ["evidence_missing"]
    assert [row["item_id"] for row in packet["items"] if row["status"] == "failed"] == [
        "mvp_scope_closed",
        "protocol_profile",
    ]


def test_unknown_or_unattributable_entries_block_at_release_level() -> None:
    manifest = _manifest(V33)
    unknown = {**_entry("mvp_scope_closed"), "item_id": "not_a_catalog_item"}

    packet = _evaluate(manifest, [*_evidence(manifest), unknown, "not-an-object"])

    assert packet["tag_decision"] == gate.BLOCKED
    assert packet["reason_codes"] == ["evidence_invalid", "evidence_unexpected_item"]
    assert all(row["status"] == gate.PASSED for row in packet["items"])


def test_a_non_string_release_id_is_a_manifest_error() -> None:
    manifest = _manifest()
    manifest["release"]["release_id"] = [manifest["release"]["release_id"]]

    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        _evaluate(manifest, [])
    assert str(caught.value) == "manifest_invalid"


def test_wrong_release_commit_blocks_and_records_both_commits() -> None:
    packet = _evaluate(_manifest(ga_open=False), source_commit=OTHER_COMMIT)

    assert packet["reason_codes"] == ["release_commit_mismatch"]
    assert packet["tag_decision"] == packet["ga_decision"] == gate.BLOCKED
    assert packet["source_commit"] == OTHER_COMMIT
    assert packet["release"]["git_commit"] == COMMIT
    receipt = gate.packet_receipt(packet)
    assert receipt.labels["source_commit"] == OTHER_COMMIT
    assert receipt.labels["manifest_commit"] == COMMIT
    assert gate.verify_private_learning_release_packet(packet, PACKET_KEY)


def test_the_injected_evaluation_time_bounds_evidence_age() -> None:
    packet = _evaluate(_manifest(V33), evaluated_at="2026-11-27T12:00:00Z")

    assert packet["release"]["evaluated_at"] == "2026-11-27T12:00:00Z"
    assert all(
        row["reason_codes"] == ["evidence_from_future"] for row in packet["items"]
    )


# --- packet integrity, storage and determinism -------------------------------


def test_packet_is_deterministic_across_evidence_order() -> None:
    manifest = _manifest()
    evidence = _evidence(manifest)

    first = _evaluate(manifest, evidence)
    second = _evaluate(manifest, list(reversed(evidence)))

    assert gate.packet_to_json(first) == gate.packet_to_json(second)


def test_packet_round_trips_through_json_and_disk_offline(tmp_path: Path) -> None:
    packet = _evaluate(_manifest())
    path = tmp_path / "packet.json"
    path.write_text(gate.packet_to_json(packet), encoding="utf-8")

    restored = gate.packet_from_json(path.read_text("utf-8"))

    assert restored == packet
    assert gate.packet_to_json(restored) == path.read_text("utf-8")
    assert gate.verify_private_learning_release_packet(restored, PACKET_KEY)


@pytest.mark.parametrize(
    "text",
    [
        '{"tag_decision": "READY", "tag_decision": "BLOCKED"}',
        '{"x": NaN}',
        '{"x": 1.5}',
        "[]",
        "not json",
        b"\xff\xfe",
    ],
)
def test_packet_json_refuses_duplicates_floats_and_non_objects(text: Any) -> None:
    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        gate.packet_from_json(text)
    assert str(caught.value) == "packet_invalid"


def test_a_duplicated_packet_key_is_refused_before_verification() -> None:
    text = gate.packet_to_json(_evaluate(_manifest(V33)))
    duplicated = text[:-1] + ',"tag_decision":"READY"}'

    with pytest.raises(gate.PrivateLearningReleaseError, match="^packet_invalid$"):
        gate.packet_from_json(duplicated)


def test_packet_verification_reason_codes() -> None:
    packet = _evaluate(_manifest())

    tampered = copy.deepcopy(packet)
    tampered["tag_decision"] = gate.BLOCKED
    assert (
        gate.verify_private_learning_release_packet(tampered, PACKET_KEY).reason_code
        == gate.PACKET_DIGEST_MISMATCH
    )
    other = gate.verify_private_learning_release_packet(packet, b"o" * 32)
    assert other.reason_code == gate.PACKET_SIGNATURE_INVALID
    unsigned = copy.deepcopy(packet)
    unsigned["receipt"]["signature"] = None
    assert (
        gate.verify_private_learning_release_packet(unsigned, PACKET_KEY).reason_code
        == gate.PACKET_UNSIGNED
    )
    assert not gate.verify_private_learning_release_packet({"x": 1}, PACKET_KEY)
    with pytest.raises(gate.PrivateLearningReleaseError, match="^packet_key_invalid$"):
        gate.verify_private_learning_release_packet(packet, b"short")


def test_a_blocked_packet_cannot_be_flipped_to_ready() -> None:
    manifest = _manifest(V33)
    packet = _evaluate(manifest, _evidence(manifest)[1:])
    forged = copy.deepcopy(packet)
    forged["items"][0]["status"] = gate.PASSED
    forged["items"][0]["reason_codes"] = []
    forged["items"][0]["entry_digest"] = "sha256:" + "a" * 64
    forged["tag_decision"] = forged["ga_decision"] = gate.READY

    assert packet["tag_decision"] == gate.BLOCKED
    result = gate.verify_private_learning_release_packet(forged, PACKET_KEY)
    assert result.reason_code == gate.PACKET_DIGEST_MISMATCH


def test_reordered_packet_items_fail_verification() -> None:
    packet = _evaluate(_manifest(V33))
    packet["items"][0], packet["items"][1] = packet["items"][1], packet["items"][0]

    assert not gate.verify_private_learning_release_packet(packet, PACKET_KEY)


@pytest.mark.parametrize("member", ["source_commit", "release"])
def test_editing_the_recorded_commits_fails_verification(member: str) -> None:
    packet = _evaluate(_manifest())
    if member == "source_commit":
        packet["source_commit"] = OTHER_COMMIT
    else:
        packet["release"]["git_commit"] = OTHER_COMMIT

    result = gate.verify_private_learning_release_packet(packet, PACKET_KEY)

    assert result.reason_code == gate.PACKET_DIGEST_MISMATCH


@pytest.mark.parametrize("key", [b"", b"short", "text-key-not-bytes" * 4])
def test_keys_are_caller_supplied_and_long_enough(key: Any) -> None:
    with pytest.raises(gate.PrivateLearningReleaseError) as evidence_error:
        _evaluate(_manifest(), evidence_key=key)
    assert str(evidence_error.value) == "evidence_key_invalid"
    with pytest.raises(gate.PrivateLearningReleaseError) as packet_error:
        _evaluate(_manifest(), packet_key=key)
    assert str(packet_error.value) == "packet_key_invalid"
    with pytest.raises(gate.PrivateLearningReleaseError):
        gate.sign_private_learning_evidence(_unsigned(_entry("site_lifecycle")), key)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"source_commit": "HEAD"},
        {"source_commit": "A" * 40},
        {"evaluated_at": "2026-11-29T12:00:00"},
        {"evaluated_at": "2026-02-30T12:00:00Z"},
    ],
)
def test_evaluation_inputs_use_a_fixed_code(kwargs: dict[str, Any]) -> None:
    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        _evaluate(_manifest(), **kwargs)
    assert str(caught.value) == "evaluation_input_invalid"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(schema_version="openmed.eval.other.v1"),
        lambda m: m["release"].update(git_commit="main"),
        lambda m: m["policy"].update(max_evidence_age_seconds=0),
        lambda m: m["policy"].update(max_evidence_age_seconds=True),
        lambda m: m["items"][0].update(non_compensable="yes"),
        lambda m: m["items"][0].pop("non_compensable"),
        lambda m: m["items"][0].update(ga_target="v7.0"),
        lambda m: m["items"][0]["required_evidence"].update(digest="sha256:abc"),
        lambda m: m["moved_work"].append(_moved_row("gh-3877", "P2", False, target_milestone="later")),
        # A moved work reference is a gh-N reference or a catalog item id.
        lambda m: m["moved_work"].append(_moved_row("not_a_catalog_item", "P2", False)),
        lambda m: m.update(extra=1),
        lambda m: m.pop("moved_work"),
    ],
)  # fmt: skip
def test_structurally_invalid_manifest_raises_manifest_invalid(mutate) -> None:
    manifest = _manifest()
    mutate(manifest)

    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        _evaluate(manifest, [])
    assert str(caught.value) == "manifest_invalid"


def test_a_release_without_a_catalog_is_unsupported() -> None:
    manifest = _manifest()
    manifest["release"]["release_id"] = "v9.9"

    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        _evaluate(manifest, [])
    assert str(caught.value) == "release_unsupported"


def test_sign_evidence_rejects_short_keys_and_unknown_fields() -> None:
    entry = _unsigned(_entry("site_lifecycle"))

    with pytest.raises(
        gate.PrivateLearningReleaseError, match="^evidence_key_invalid$"
    ):
        gate.sign_private_learning_evidence(entry, b"short")
    with pytest.raises(gate.PrivateLearningReleaseError, match="^evidence_invalid$"):
        gate.sign_private_learning_evidence({**entry, "site_id": "x"}, EVIDENCE_KEY)


def test_error_is_rooted_in_the_openmed_hierarchy() -> None:
    error = gate.PrivateLearningReleaseError("manifest_invalid")

    assert isinstance(error, ValueError)
    assert isinstance(error, LegacyRootedError)
    assert isinstance(error, OpenMedError)
    assert error.args == ("manifest_invalid",)
    assert str(error) == "manifest_invalid"


# --- value-free packets and errors -------------------------------------------

_SENTINELS = (
    "SENTINEL-PATIENT-Jane-Roe",
    "SENTINEL-SITE-General-Hospital",
    "/Users/sentinel/private/evidence.json",
    "C:\\sentinel\\private",
    "MRN-5550199",
)
_ALLOWED_STRING = re.compile(
    r"(?:sha256:[0-9a-f]{64}|[0-9a-f]{40}|[0-9a-f]{64}"
    r"|[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"
    r"|v[0-9]+\.[0-9]+|[0-9]+\.[0-9]+|P[0-2]|gh-[0-9]{1,7}|READY|BLOCKED"
    r"|HMAC-SHA256|private-learning-release"
    r"|[a-z0-9_]+(?:\.[a-z0-9_]+)*)"
)


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _assert_value_free(text: str) -> None:
    for marker in (
        *_SENTINELS,
        *(case.marker for case in FORBIDDEN_FIELD_CASES if case.marker),
        EVIDENCE_KEY.decode(),
        PACKET_KEY.decode(),
        EVIDENCE_KEY.hex(),
        PACKET_KEY.hex(),
        "/Users/",
        "/home/",
    ):
        assert marker not in text


def test_sentinel_scan_finds_no_phi_site_identity_keys_or_paths() -> None:
    manifest = _manifest()
    evidence = _evidence(manifest)
    for index, case in enumerate(FORBIDDEN_FIELD_CASES):
        row = copy.deepcopy(evidence[index % len(evidence)])
        row[case.field] = case.value
        evidence.append(row)
    sentinel_ref = copy.deepcopy(_entry("site_lifecycle"))
    sentinel_ref["evidence"]["evidence_schema"] = _SENTINELS[1]
    evidence.extend(
        [
            {**_entry("site_lifecycle"), "item_id": _SENTINELS[0]},
            sentinel_ref,
            {**_entry("site_lifecycle"), "generated_at": _SENTINELS[2]},
            {"site_name": _SENTINELS[1], "path": _SENTINELS[3]},
        ]
    )
    manifest["moved_work"].append(
        _moved_row("gh-3878", "P2", False, rationale_code="unregistered_rationale")
    )

    packet = _evaluate(manifest, evidence)

    text = gate.packet_to_json(packet)
    _assert_value_free(text)
    assert "unregistered_rationale" not in text
    for value in _strings(json.loads(text)):
        assert _ALLOWED_STRING.fullmatch(value), "unexpected packet string"
    assert set(packet["reason_codes"]) <= gate.RELEASE_REASON_CODES
    for row in packet["items"]:
        assert set(row["reason_codes"]) <= gate.ITEM_REASON_CODES
    for row in packet["moved_work"]:
        assert set(row["reason_codes"]) <= gate.MOVED_REASON_CODES
    assert gate.verify_private_learning_release_packet(packet, PACKET_KEY)


@pytest.mark.parametrize("case", FORBIDDEN_FIELD_CASES, ids=lambda case: case.field)
def test_identifying_fields_are_rejected_without_echo(case) -> None:
    manifest = _manifest()
    manifest["items"][0][case.field] = case.value
    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        _evaluate(manifest)
    assert str(caught.value) == "manifest_invalid"
    _assert_value_free(repr(caught.value))
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None

    entry = _unsigned(_entry("site_lifecycle"))
    entry[case.field] = case.value
    with pytest.raises(gate.PrivateLearningReleaseError) as signing:
        gate.sign_private_learning_evidence(entry, EVIDENCE_KEY)
    assert str(signing.value) == "evidence_invalid"


def test_free_text_work_refs_are_rejected_without_echo() -> None:
    manifest = _manifest()
    manifest["moved_work"] = [_moved_row(_SENTINELS[1], "P2", False)]

    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        _evaluate(manifest)

    assert str(caught.value) == "manifest_invalid"
    _assert_value_free(repr(caught.value))


# --- EvidenceRef inputs and the PolicyReceipt decision (#5311) ---------------


def test_every_manifest_item_and_entry_carries_a_valid_evidence_ref() -> None:
    validator = Draft202012Validator(load_schema("evidence_ref"))
    manifest = _manifest(ga_open=False)

    refs = [item["required_evidence"] for item in manifest["items"]]
    refs += [entry["evidence"] for entry in _evidence(manifest)]

    assert len(refs) == 2 * len(V42.items)
    for ref in refs:
        assert list(validator.iter_errors(ref)) == []
        assert ref["kind"] == "digest"
        assert ref["evidence_schema"] == SCHEMA
    packet = _evaluate(manifest)
    for item in packet["items"]:
        assert list(validator.iter_errors(item["required_evidence"])) == []


def test_ready_packet_decision_is_a_signed_policy_receipt() -> None:
    packet = _evaluate(_manifest())

    assert gate.verify_private_learning_release_packet(packet, PACKET_KEY)
    receipt = gate.packet_receipt(packet)
    schema_errors = Draft202012Validator(load_schema("policy_receipt")).iter_errors(
        packet["receipt"]
    )
    assert list(schema_errors) == []
    assert receipt.receipt_type == gate.RECEIPT_TYPE
    assert receipt.decision == "ready"
    assert receipt.labels["source_commit"] == COMMIT
    assert receipt.labels["manifest_commit"] == COMMIT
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
        item.item_id for item in V42.items if not item.ga_only
    }
    assert receipt.verify(PACKET_KEY).valid


def test_receipt_and_view_must_agree() -> None:
    packet = _evaluate(_manifest())

    view = copy.deepcopy(packet)
    view["items"][0]["status"] = gate.FAILED
    assert (
        gate.verify_private_learning_release_packet(view, PACKET_KEY).reason_code
        == gate.PACKET_DIGEST_MISMATCH
    )
    receipt = copy.deepcopy(packet)
    receipt["receipt"]["labels"]["tag_decision"] = "blocked"
    assert (
        gate.verify_private_learning_release_packet(receipt, PACKET_KEY).reason_code
        == gate.PACKET_SIGNATURE_INVALID
    )
    broken = copy.deepcopy(packet)
    broken["receipt"]["extra"] = 1
    assert (
        gate.verify_private_learning_release_packet(broken, PACKET_KEY).reason_code
        == gate.PACKET_INVALID
    )


@pytest.mark.parametrize(
    "member",
    ["tag_decision", "ga_decision", "stability_label", "release", "source_commit"],
)
@pytest.mark.parametrize("value", [5, None, ["READY"]])
def test_a_malformed_view_member_is_reported_not_raised(
    member: str, value: object
) -> None:
    packet = _evaluate(_manifest())
    packet[member] = value

    result = gate.verify_private_learning_release_packet(packet, PACKET_KEY)

    assert not result
    assert result.reason_code in {gate.PACKET_INVALID, gate.PACKET_DIGEST_MISMATCH}


def test_blocked_packet_receipt_records_the_reason_codes() -> None:
    manifest = _manifest()
    evidence = [e for e in _evidence(manifest) if e["item_id"] != "multi_node_chaos"]

    packet = _evaluate(manifest, evidence)
    receipt = gate.packet_receipt(packet)

    assert receipt.decision == "blocked"
    assert "evidence_missing" in receipt.reason_codes
    assert gate.verify_private_learning_release_packet(packet, PACKET_KEY)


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

    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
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
            entry = gate.sign_private_learning_evidence(unsigned, EVIDENCE_KEY)
        evidence.append(entry)

    packet = _evaluate(manifest, evidence)

    assert _item(packet, target)["reason_codes"] == ["evidence_digest_mismatch"]


def test_gate_registers_no_evidence_or_receipt_schema_of_its_own() -> None:
    assert [
        path for path in packaged_schema_paths() if "private_learning" in path
    ] == []
    assert [path for path in packaged_schema_paths() if "release_gate" in path] == []


# --- manifests written before EvidenceRef (v1, #3852) -------------------------


def _v1_manifest(catalog: gate.ReleaseCatalog = V33) -> dict[str, Any]:
    v1 = copy.deepcopy(_manifest(catalog, ga_open=False))
    v1["schema_version"] = gate.PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION_V1
    for item in v1["items"]:
        ref = item.pop("required_evidence")
        for name in ("exit_gate", "ga_only", "ga_target"):
            item.pop(name)
        item["required_evidence_digest"] = ref["digest"]
        item["required_schema_version"] = ref["evidence_schema"]
    return v1


def test_v1_manifest_upgrades_to_the_same_decision() -> None:
    v2 = _manifest(V33)
    v1 = _v1_manifest()
    assert v1["schema_version"] == "openmed.eval.private_learning_release_manifest.v1"

    upgraded = gate.upgrade_manifest_v1(v1)

    assert upgraded == v2
    assert _evaluate(upgraded) == _evaluate(v2)
    with pytest.raises(gate.PrivateLearningReleaseError):
        _evaluate(v1, _evidence(v2))
    with pytest.raises(gate.PrivateLearningReleaseError):
        gate.upgrade_manifest_v1(v2)


def test_v1_upgrade_keeps_a_compensable_declaration_visible() -> None:
    v1 = _v1_manifest()
    v1["items"][0]["non_compensable"] = False

    packet = _evaluate(gate.upgrade_manifest_v1(v1))

    _assert_only_item_fails(packet, "mvp_scope_closed", {"item_compensable"})


def test_a_v1_manifest_cannot_satisfy_v42_exit_gates() -> None:
    packet = _evaluate(gate.upgrade_manifest_v1(_v1_manifest(V42)))

    for item_id in EXIT_GATES:
        assert "item_contract_mismatch" in _item(packet, item_id)["reason_codes"]
    assert packet["tag_decision"] == gate.BLOCKED


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.update(schema_version="openmed.eval.private_learning_readiness_manifest.v1"),
        lambda m: m.update(items={}),
        lambda m: m["items"][0].update(site_id="placeholder-site-id"),
        lambda m: m["items"][0].update(required_evidence_digest=None),
        lambda m: m["items"][0].update(required_schema_version="free text"),
        lambda m: m["items"][0].update(item_id=["mvp_scope_closed"]),
        lambda m: m.pop("policy"),
    ],
)  # fmt: skip
def test_malformed_v1_manifests_do_not_upgrade(mutate) -> None:
    v1 = _v1_manifest()
    mutate(v1)

    with pytest.raises(gate.PrivateLearningReleaseError) as caught:
        gate.upgrade_manifest_v1(v1)
    assert str(caught.value) == "manifest_invalid"
    _assert_value_free(repr(caught.value))

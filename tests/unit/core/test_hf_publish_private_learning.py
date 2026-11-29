"""Offline tests for the private-learning Hub publication gate."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import pytest

from openmed.core import hf_publish
from openmed.core.hf_publish import (
    PRIVATE_LEARNING_REFUSAL_CODES,
    HfPublishError,
    PrivateModelPromotionDecisionRecord,
    artifact_sha256,
    private_learning_candidate_digest,
    publish_artifact,
    publish_model_card,
    require_private_learning_promotion,
)
from openmed.core.manifest_schema import validate_manifest_row
from openmed.core.model_card import (
    PRIVATE_LEARNING_MODEL_CARD_DISCLOSURE,
    render_model_card,
)
from openmed.core.repro_hash import (
    ReproducibilityVerificationError,
    build_private_learning_provenance,
    build_training_provenance,
    load_training_provenance,
    private_learning_provenance,
    verify_reproducibility,
    write_training_provenance,
)
from openmed.eval.release_gates import RELEASABLE, GateCheck, GateReport
from tests.fixtures.private_model_promotion import (
    AUTHORITY_KEY,
    OTHER_AUTHORITY_KEY,
    promote_decision,
)

LINEAGE = "sha256:" + "1" * 64
DECISION = "sha256:" + "d" * 64
OTHER = "sha256:" + "e" * 64
GATE_SIGNING_KEY = "unit-private-learning-key"
SOURCE_MODEL = "OpenMed/OpenMed-NER-Disease-Tiny-44M"
REPO_ID = "OpenMed/OpenMed-NER-Disease-Tiny-44M-v1-mlx"


class PromotionOutcome(str, Enum):
    """Stand-in with the same values as the #2880 outcome enum."""

    PROMOTE = "promote"
    HOLD = "hold"
    REJECT = "reject"


@dataclass(frozen=True)
class Decision:
    """Self-built record carrying the #2880 decision attribute names."""

    decision_id: str
    candidate_digest: str
    outcome: Any
    reason_codes: tuple[str, ...] = ()


class RecordingAuthority:
    """Decision-authority verifier that records every signature check."""

    def __init__(self, key: Any = AUTHORITY_KEY, error: Exception | None = None):
        self.key = key
        self.error = error
        self.calls: list[bytes] = []

    def verify(self, payload: bytes, signature: Any) -> bool:
        self.calls.append(payload)
        if self.error is not None:
            raise self.error
        return self.key.verify(payload, signature)


class RepositoryNotFoundError(Exception):
    pass


class FakeApi:
    """Hub client double that records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.cards: list[str] = []

    def repo_info(self, **kwargs: Any) -> object:
        self.calls.append(("repo_info", kwargs))
        raise RepositoryNotFoundError("not found")

    def create_repo(self, **kwargs: Any) -> None:
        self.calls.append(("create_repo", kwargs))

    def upload_folder(self, **kwargs: Any) -> None:
        self.calls.append(("upload_folder", kwargs))
        self.cards.append(
            (Path(kwargs["folder_path"]) / "README.md").read_text(encoding="utf-8")
        )

    def upload_file(self, **kwargs: Any) -> None:
        self.calls.append(("upload_file", kwargs))
        self.cards.append(kwargs["path_or_fileobj"].decode("utf-8"))


@pytest.fixture(autouse=True)
def _token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_WRITE_TOKEN", "synthetic-token")
    monkeypatch.setattr(
        hf_publish,
        "_load_hf_api",
        lambda: pytest.fail("the real Hub client must never be loaded"),
    )


def _artifact(tmp_path: Path, block: dict[str, Any] | None = None) -> Path:
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "config.json").write_text(
        json.dumps(
            {
                "_mlx_task": "token-classification",
                "_mlx_model_type": "deberta-v2",
                "id2label": {"0": "O", "1": "B-PERSON", "2": "I-DATE"},
            }
        ),
        encoding="utf-8",
    )
    (artifact / "weights.safetensors").write_bytes(b"synthetic-weights")
    write_training_provenance(artifact, _provenance(block))
    return artifact


def _provenance(block: dict[str, Any] | None) -> dict[str, Any]:
    return build_training_provenance(
        rng_seeds={"python": 123},
        data_manifest_hash="sha256:" + "2" * 64,
        recipe_config_hash="sha256:" + "3" * 64,
        env_lock_digest="sha256:" + "4" * 64,
        base_model=SOURCE_MODEL,
        base_model_revision="main",
        git_sha="abc123",
        repo_id=REPO_ID,
        private_learning=block,
    )


def _block(decision: str | None = DECISION) -> dict[str, Any]:
    return build_private_learning_provenance(
        round_lineage_digest=LINEAGE, promotion_decision_digest=decision
    )


def _decision(artifact: Path, **overrides: Any) -> Decision:
    fields: dict[str, Any] = {
        "decision_id": DECISION,
        "candidate_digest": private_learning_candidate_digest(artifact),
        "outcome": PromotionOutcome.PROMOTE,
        "reason_codes": (),
    }
    fields.update(overrides)
    return Decision(**fields)


def _promoted(
    tmp_path: Path, *, signer: Any = AUTHORITY_KEY, lineage: str = LINEAGE
) -> tuple[Path, Any]:
    """Return a checkpoint bound to a real #2880 decision about it."""

    artifact = _artifact(tmp_path, _block(decision=None))
    decision = promote_decision(
        private_learning_candidate_digest(artifact),
        signer=signer,
        lineage_digest=lineage,
    )
    write_training_provenance(artifact, _provenance(_block(decision.decision_id)))
    return artifact, decision


def _publish(artifact: Path, api: FakeApi, **kwargs: Any) -> Any:
    return publish_artifact(
        artifact_dir=artifact,
        source_model_id=SOURCE_MODEL,
        format_name="mlx-fp",
        api=api,
        released="2026-11-29",
        git_sha="abc123",
        **kwargs,
    )


def _snapshot(path: Path) -> dict[str, bytes]:
    return {
        item.relative_to(path).as_posix(): item.read_bytes()
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def _refusal(caught: pytest.ExceptionInfo[HfPublishError]) -> str:
    message = str(caught.value)
    prefix = "private-learning checkpoint publication refused: "
    assert message.startswith(prefix)
    code = message.removeprefix(prefix)
    assert code in PRIVATE_LEARNING_REFUSAL_CODES
    for value in (DECISION, OTHER, LINEAGE, "synthetic", "/"):
        assert value not in code
    return code


# Refusals ---------------------------------------------------------------------


def test_block_without_decision_fails_before_any_hub_call(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, _block())
    before = _snapshot(artifact)
    manifest = tmp_path / "models.jsonl"
    api = FakeApi()

    with pytest.raises(HfPublishError) as caught:
        _publish(artifact, api, manifest_path=manifest)

    assert _refusal(caught) == "private_learning_decision_required"
    assert api.calls == []
    assert _snapshot(artifact) == before
    assert not manifest.exists()


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"decision_id": OTHER}, "private_learning_decision_mismatch"),
        ({"candidate_digest": OTHER}, "private_learning_candidate_mismatch"),
        ({"outcome": PromotionOutcome.HOLD}, "private_learning_not_promoted"),
        ({"outcome": "reject"}, "private_learning_not_promoted"),
        ({"outcome": "PROMOTE"}, "private_learning_not_promoted"),
        ({"decision_id": "not-a-digest"}, "private_learning_decision_invalid"),
        ({"reason_codes": ["valid"]}, "private_learning_decision_invalid"),
    ],
)
def test_unacceptable_decisions_are_refused_before_any_hub_call(
    tmp_path: Path, overrides: dict[str, Any], code: str
) -> None:
    artifact = _artifact(tmp_path, _block())
    api = FakeApi()
    authority = RecordingAuthority()

    with pytest.raises(HfPublishError) as caught:
        _publish(
            artifact,
            api,
            promotion_decision=_decision(artifact, **overrides),
            promotion_authority=authority,
        )

    assert _refusal(caught) == code
    assert api.calls == []
    assert authority.calls == []


def test_an_unsigned_self_consistent_promote_record_is_refused(
    tmp_path: Path,
) -> None:
    # The record is the real gate's output with a correct decision_id; only
    # the authority's signature is missing, so it proves nothing about who
    # decided. It must never publish.
    artifact, decision = _promoted(tmp_path, signer=None)
    api = FakeApi()
    authority = RecordingAuthority()

    with pytest.raises(HfPublishError) as caught:
        _publish(
            artifact, api, promotion_decision=decision, promotion_authority=authority
        )

    assert decision.signature is None
    assert _refusal(caught) == "private_learning_decision_unverified"
    assert api.calls == []
    assert authority.calls == []


def test_a_decision_that_never_saw_the_published_lineage_is_refused(
    tmp_path: Path,
) -> None:
    # A real, signed decision whose checkpoint-lineage evidence is another
    # lineage than the one the provenance (and so the card) records.
    artifact, decision = _promoted(tmp_path, lineage=OTHER)
    api = FakeApi()

    with pytest.raises(HfPublishError) as caught:
        _publish(
            artifact,
            api,
            promotion_decision=decision,
            promotion_authority=AUTHORITY_KEY,
        )

    assert LINEAGE not in decision.evidence_digests
    assert _refusal(caught) == "private_learning_lineage_unbound"
    assert api.calls == []


@pytest.mark.parametrize(
    "case",
    ["no_authority", "foreign_signature", "tampered", "self_built", "failing"],
)
def test_decisions_without_the_authority_signature_are_refused(
    tmp_path: Path, case: str
) -> None:
    artifact, decision = _promoted(tmp_path)
    authority: Any = AUTHORITY_KEY
    if case == "no_authority":
        authority = None
    elif case == "foreign_signature":
        authority = OTHER_AUTHORITY_KEY
    elif case == "tampered":
        # Same decision_id and signature, different content.
        decision = dataclasses.replace(
            decision,
            evidence_digests=tuple(sorted({*decision.evidence_digests, OTHER})),
        )
    elif case == "self_built":
        decision = _decision(artifact, decision_id=decision.decision_id)
    else:
        authority = RecordingAuthority(error=RuntimeError("synthetic failure"))
    api = FakeApi()

    with pytest.raises(HfPublishError) as caught:
        _publish(
            artifact, api, promotion_decision=decision, promotion_authority=authority
        )

    assert _refusal(caught) == "private_learning_decision_unverified"
    assert "synthetic failure" not in str(caught.value)
    assert api.calls == []


def test_a_decision_without_the_record_attributes_is_invalid(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, _block())

    with pytest.raises(HfPublishError) as caught:
        require_private_learning_promotion(
            artifact,
            promotion_decision={"decision_id": DECISION},  # type: ignore[arg-type]
            promotion_authority=AUTHORITY_KEY,
        )

    assert _refusal(caught) == "private_learning_decision_invalid"


def test_a_block_without_a_decision_digest_is_unbound(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, _block(decision=None))
    api = FakeApi()

    with pytest.raises(HfPublishError) as caught:
        _publish(
            artifact,
            api,
            promotion_decision=_decision(artifact),
            promotion_authority=AUTHORITY_KEY,
        )

    assert _refusal(caught) == "private_learning_decision_unbound"
    assert api.calls == []


@pytest.mark.parametrize(
    "block",
    [
        {"round_lineage_digest": LINEAGE, "stability": "experimental"},
        {
            "round_lineage_digest": LINEAGE,
            "stability": "stable",
            "promotion_decision_digest": DECISION,
        },
        {
            "round_lineage_digest": "synthetic-lineage",
            "stability": "experimental",
            "promotion_decision_digest": DECISION,
        },
        "experimental",
    ],
)
def test_malformed_blocks_are_refused(tmp_path: Path, block: Any) -> None:
    artifact = _artifact(tmp_path)
    provenance = json.loads((artifact / "training_provenance.json").read_text())
    provenance["private_learning"] = block
    (artifact / "training_provenance.json").write_text(json.dumps(provenance))
    api = FakeApi()

    with pytest.raises(HfPublishError) as caught:
        _publish(artifact, api)

    assert _refusal(caught) == "private_learning_provenance_invalid"
    assert api.calls == []


def test_unparseable_provenance_naming_the_block_fails_closed(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    (artifact / "training_provenance.json").write_text('{"private_learning": ')

    with pytest.raises(HfPublishError) as caught:
        _publish(artifact, FakeApi())

    assert _refusal(caught) == "private_learning_provenance_invalid"


def test_a_json_escaped_block_key_is_still_detected(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, _block())
    path = artifact / "training_provenance.json"
    escaped = json.dumps(json.loads(path.read_text(encoding="utf-8"))).replace(
        '"private_learning"', '"private\\u005flearning"'
    )
    path.write_text(escaped, encoding="utf-8")
    assert "private_learning" not in path.read_text(encoding="utf-8")
    api = FakeApi()

    with pytest.raises(HfPublishError) as caught:
        _publish(artifact, api)

    assert _refusal(caught) == "private_learning_decision_required"
    assert api.calls == []


def test_conflicting_blocks_are_refused(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, _block())
    explicit = write_training_provenance(
        tmp_path / "explicit", _provenance(_block(decision=OTHER))
    )

    with pytest.raises(HfPublishError) as caught:
        require_private_learning_promotion(
            artifact,
            training_provenance_path=explicit,
            promotion_decision=_decision(artifact),
            promotion_authority=AUTHORITY_KEY,
        )

    assert _refusal(caught) == "private_learning_provenance_invalid"


def test_an_explicit_provenance_path_is_detected(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    explicit = write_training_provenance(tmp_path / "explicit", _provenance(_block()))

    with pytest.raises(HfPublishError) as caught:
        _publish(artifact, FakeApi(), training_provenance_path=explicit)

    assert _refusal(caught) == "private_learning_decision_required"


# Accepted publication -------------------------------------------------------------


def test_matching_verified_decision_publishes_with_the_disclosure(
    tmp_path: Path,
) -> None:
    from openmed.eval.private_model_promotion import (
        promotion_decision_signing_payload,
    )

    artifact, decision = _promoted(tmp_path)
    manifest = tmp_path / "models.jsonl"
    api = FakeApi()
    authority = RecordingAuthority()

    result = _publish(
        artifact,
        api,
        manifest_path=manifest,
        promotion_decision=decision,
        promotion_authority=authority,
    )

    assert [name for name, _ in api.calls] == [
        "repo_info",
        "create_repo",
        "upload_folder",
    ]
    assert decision.candidate_digest == private_learning_candidate_digest(artifact)
    assert LINEAGE in decision.evidence_digests
    assert authority.calls == [promotion_decision_signing_payload(decision.decision_id)]
    assert result.manifest_row["private_learning"] == _block(decision.decision_id)
    card = api.cards[0]
    assert PRIVATE_LEARNING_MODEL_CARD_DISCLOSURE in card
    assert "## Private Learning" in card
    assert f"| Promotion decision digest | `{decision.decision_id}` |" in card
    assert f"| Round lineage digest | `{LINEAGE}` |" in card
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert rows == [result.manifest_row]
    assert validate_manifest_row(rows[0], line_number=1) == []


def test_the_real_decision_satisfies_the_record_protocol(tmp_path: Path) -> None:
    artifact, decision = _promoted(tmp_path)
    record: PrivateModelPromotionDecisionRecord = decision

    block = require_private_learning_promotion(
        artifact, promotion_decision=record, promotion_authority=AUTHORITY_KEY
    )

    assert block == _block(decision.decision_id)


def test_verified_gate_report_card_carries_the_disclosure(tmp_path: Path) -> None:
    artifact, decision = _promoted(tmp_path)
    api = FakeApi()

    result = _publish(
        artifact,
        api,
        gate_report_path=_write_json(tmp_path / "gate.json", _gate_report()),
        gate_signing_key=GATE_SIGNING_KEY,
        training_provenance_path=artifact / "training_provenance.json",
        promotion_decision=decision,
        promotion_authority=AUTHORITY_KEY,
    )

    assert result.skipped is False
    assert PRIVATE_LEARNING_MODEL_CARD_DISCLOSURE in api.cards[0]
    assert (artifact / "model-datasheet.json").exists()


def test_the_candidate_digest_ignores_cards_and_provenance(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, _block(decision=None))
    before = private_learning_candidate_digest(artifact)

    write_training_provenance(artifact, _provenance(_block()))
    (artifact / "README.md").write_text("synthetic card")

    assert private_learning_candidate_digest(artifact) == before
    (artifact / "weights.safetensors").write_bytes(b"other-weights")
    assert private_learning_candidate_digest(artifact) != before


def test_the_candidate_digest_is_the_shared_canonical_definition(
    tmp_path: Path,
) -> None:
    from openmed.training.federated.candidate_digest import candidate_digest

    artifact = _artifact(tmp_path, _block())
    before = private_learning_candidate_digest(artifact)
    assert before == candidate_digest(artifact)
    # Without the provenance file it is the ordinary artifact digest.
    (artifact / "training_provenance.json").unlink()
    assert candidate_digest(artifact) == artifact_sha256(artifact) == before


def test_an_unhashable_checkpoint_is_refused_before_any_hub_call(
    tmp_path: Path,
) -> None:
    artifact = _artifact(tmp_path, _block())
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside the checkpoint")
    try:
        (artifact / "linked.bin").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not permitted here")
    api = FakeApi()

    with pytest.raises(HfPublishError) as caught:
        _publish(
            artifact,
            api,
            promotion_decision=Decision(DECISION, OTHER, PromotionOutcome.PROMOTE),
            promotion_authority=AUTHORITY_KEY,
        )
    assert _refusal(caught) == "private_learning_candidate_invalid"
    assert api.calls == []
    with pytest.raises(HfPublishError) as caught:
        private_learning_candidate_digest(tmp_path / "missing")
    assert _refusal(caught) == "private_learning_candidate_invalid"


# Unchanged behaviour without the block --------------------------------------------


def _legacy_artifact_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        relative = item.relative_to(path).as_posix()
        if relative in {"README.md", "model-datasheet.json"}:
            continue
        digest.update(relative.encode("utf-8") + b"\0" + item.read_bytes() + b"\0")
    return f"sha256:{digest.hexdigest()}"


def test_checkpoints_without_the_block_publish_as_before(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    manifest = tmp_path / "models.jsonl"
    api = FakeApi()

    result = _publish(artifact, api, manifest_path=manifest)

    assert "private_learning" not in result.manifest_row
    assert "## Private Learning" not in api.cards[0]
    assert api.cards[0] == render_model_card(result.manifest_row)
    assert artifact_sha256(artifact) == _legacy_artifact_sha256(artifact)
    assert validate_manifest_row(result.manifest_row, line_number=1) == []


def test_a_decision_is_ignored_for_checkpoints_without_the_block(
    tmp_path: Path,
) -> None:
    artifact = _artifact(tmp_path)
    authority = RecordingAuthority()

    assert (
        require_private_learning_promotion(
            artifact,
            promotion_decision=_decision(artifact),
            promotion_authority=authority,
        )
        is None
    )
    assert authority.calls == []


# Provenance, manifest schema and model card ---------------------------------------


def test_the_block_is_recorded_outside_the_reproducibility_hash(tmp_path: Path) -> None:
    plain = _provenance(None)
    marked = _provenance(_block())

    assert marked["reproducibility_hash"] == plain["reproducibility_hash"]
    path = write_training_provenance(tmp_path, marked)
    loaded = load_training_provenance(path)
    assert loaded["private_learning"] == _block()
    assert private_learning_provenance(loaded) == _block()
    assert private_learning_provenance(plain) is None
    assert verify_reproducibility(path) == plain["reproducibility_hash"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"stability": "stable"},
        {"round_lineage_digest": "SYNTHETIC-PRIVATE-CANARY"},
        {"promotion_decision_digest": "SYNTHETIC-PRIVATE-CANARY"},
    ],
)
def test_malformed_blocks_fail_value_free(overrides: dict[str, Any]) -> None:
    fields = {
        "round_lineage_digest": LINEAGE,
        "promotion_decision_digest": DECISION,
        "stability": "experimental",
        **overrides,
    }

    with pytest.raises(ReproducibilityVerificationError) as caught:
        build_private_learning_provenance(**fields)

    assert "SYNTHETIC-PRIVATE-CANARY" not in str(caught.value)


def _row(**extra: Any) -> dict[str, Any]:
    row = {
        "repo_id": REPO_ID,
        "family": "NER",
        "task": "token-classification",
        "languages": ["en"],
        "tier": "Tiny",
        "param_count": 44_000_000,
        "architecture": "deberta-v2",
        "base_model": SOURCE_MODEL,
        "formats": ["mlx-fp"],
        "canonical_labels": ["PERSON"],
        "benchmark": {"dataset": None, "micro_f1": None, "recall": None},
        "arxiv": "2508.01630",
        "license": "apache-2.0",
        "reproducibility_hash": "sha256:" + "5" * 64,
        "released": "2026-11-29",
    }
    row.update(extra)
    return row


def test_manifest_schema_validates_the_block() -> None:
    assert validate_manifest_row(_row(private_learning=_block()), 1) == []

    messages = [
        item.message
        for item in validate_manifest_row(
            _row(private_learning=_block(decision=None)), 1
        )
    ]
    assert messages == [
        "private_learning.promotion_decision_digest is required for a release row"
    ]
    messages = [
        item.message
        for item in validate_manifest_row(
            _row(private_learning={**_block(), "stability": "stable", "extra": 1}), 1
        )
    ]
    assert "private_learning unexpected key: extra" in messages
    assert any("private_learning.stability" in message for message in messages)


def test_manifest_schema_accepts_an_undecided_provenance_block() -> None:
    provenance = _provenance(_block(decision=None))
    row = _row(
        training_provenance=provenance,
        reproducibility_hash=provenance["reproducibility_hash"],
    )
    assert validate_manifest_row(row, 1) == []

    row["private_learning"] = _block()
    messages = [item.message for item in validate_manifest_row(row, 1)]
    assert messages == [
        "private_learning must match training_provenance.private_learning"
    ]


def test_cards_without_the_block_are_unchanged() -> None:
    plain = render_model_card(_row())
    marked = render_model_card(_row(private_learning=_block()))

    assert "## Private Learning" not in plain
    assert marked.startswith(plain.rstrip("\n"))
    assert PRIVATE_LEARNING_MODEL_CARD_DISCLOSURE in marked


def test_android_cards_carry_the_disclosure() -> None:
    row = _row(
        repo_id="OpenMed/OpenMed-NER-Disease-Tiny-44M-v1-onnx-android",
        formats=["onnx-android"],
        private_learning=_block(),
    )

    card = render_model_card(row)

    assert PRIVATE_LEARNING_MODEL_CARD_DISCLOSURE in card
    assert card.index("## Private Learning") < card.index("## Citation")


def test_card_refresh_keeps_the_disclosure_without_a_gate() -> None:
    api = FakeApi()

    publish_model_card(_row(private_learning=_block()), token="t", api=api)

    assert PRIVATE_LEARNING_MODEL_CARD_DISCLOSURE in api.cards[0]


# Helpers ----------------------------------------------------------------------


def _gate_report() -> dict[str, object]:
    report = GateReport(
        repo_id=REPO_ID,
        family="NER",
        tier="Tiny",
        param_count=44_000_000,
        format="mlx-fp",
        per_label_recall={"PERSON": 0.995, "DATE": 0.992},
        per_label_precision={"PERSON": 0.994, "DATE": 0.991},
        critical_leakage_count=0,
        residual_leakage_rate=0.0,
        quant_recall_delta=0.0,
        p50_ms=32.0,
        p95_ms=81.0,
        ram_mb=128.0,
        eval_set_hash="sha256:eval",
        leakage_fixture_hash="sha256:leakage",
        decision=RELEASABLE,
        gate_results=(
            GateCheck(
                "G5",
                True,
                reason="ok",
                details={
                    "tier": "tiny",
                    "budget": {"ram_mb": 350.0, "p50_ms": 60.0, "p95_ms": 150.0},
                    "violations": {},
                },
            ),
        ),
        policy="hipaa_safe_harbor",
        threshold_profile="strict",
        target_leakage_rate=0.005,
    ).sign(GATE_SIGNING_KEY)
    return report.to_dict()


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def test_the_protocol_names_the_promotion_record_attributes() -> None:
    names = {
        name
        for name in vars(PrivateModelPromotionDecisionRecord)
        if not name.startswith("_")
    }

    assert names == {"candidate_digest", "decision_id", "outcome", "reason_codes"}


def test_the_gate_runs_before_the_hub_token_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_WRITE_TOKEN", raising=False)
    artifact = _artifact(tmp_path, _block())

    with pytest.raises(HfPublishError) as caught:
        _publish(artifact, FakeApi())

    assert _refusal(caught) == "private_learning_decision_required"

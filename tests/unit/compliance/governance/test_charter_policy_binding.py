"""The real federation charter binds compiled training-use policies.

``compile_training_use_policy`` reads a charter through its
``TrainingCharter`` protocol. A :class:`CharterHistory` has no single
digest, so callers bind each round to ``history.active(round_index)``. These
tests use the real charter types instead of a test double.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from openmed.compliance.governance.federation_charter import (
    CharterHistory,
    FederationCharter,
)
from openmed.compliance.governance.training_use_policy import (
    DerivativeArtifact,
    TrainingCharter,
    TrainingStage,
    TrainingUsePolicyError,
    TrainingUseRequest,
    TrainingUseTerms,
    compile_training_use_policy,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

_V1 = FederationCharter(
    version=1,
    effective_round=0,
    permitted_tasks=("deid", "triage"),
    permitted_roles=("participant", "reviewer"),
    decision_quorum=2,
    minimum_reviewers=1,
    epsilon_ceiling=Decimal("2"),
    delta_ceiling=Decimal("0.00001"),
    incident_response="hold_pending_review",
    appeals="independent_review",
    termination="erase_round_artifacts",
    maximum_round=40,
)
_V2 = replace(_V1, version=2, effective_round=10, permitted_tasks=("deid",))
HISTORY = CharterHistory((_V1, _V2))


def _terms() -> TrainingUseTerms:
    return TrainingUseTerms(
        policy_id="site-terms.v1",
        version=1,
        data_use_tags=(),
        permitted_stages=tuple(TrainingStage),
        permitted_tasks=("deid", "triage", "ner"),
        permitted_model_families=("clinical-encoder",),
        permitted_artifacts=(DerivativeArtifact.ADAPTER,),
        max_retention_days=30,
        effective_round=0,
        expires_round=40,
        source_terms_digest=None,
    )


def _request(round_index: int, task: str = "deid") -> TrainingUseRequest:
    return TrainingUseRequest(
        stage=TrainingStage.TRAINING,
        task=task,
        model_family="clinical-encoder",
        round_index=round_index,
        charter_digest=HISTORY.active(round_index).digest,
    )


def test_every_active_charter_satisfies_the_policy_protocol() -> None:
    for round_index in (0, 9, 10, 40):
        assert isinstance(HISTORY.active(round_index), TrainingCharter)
    assert HISTORY.active(9) is _V1
    assert HISTORY.active(10) is _V2


def test_policy_bound_to_the_active_charter_narrows_tasks() -> None:
    policy = compile_training_use_policy(_terms(), charter=HISTORY.active(5))

    assert policy.charter_digest == _V1.digest
    assert policy.permitted_tasks == ("deid", "triage")
    assert policy.unchartered_tasks == ("ner",)
    assert policy.preflight(_request(5)).allowed
    assert policy.preflight(_request(5, task="triage")).allowed
    assert policy.preflight(_request(5, task="ner")).reason_codes == (
        "task_not_chartered",
    )


def test_amended_rounds_need_a_policy_compiled_under_the_amendment() -> None:
    stale = compile_training_use_policy(_terms(), charter=HISTORY.active(5))
    current = compile_training_use_policy(_terms(), charter=HISTORY.active(10))

    assert stale.preflight(_request(12)).reason_codes == ("charter_mismatch",)
    assert current.preflight(_request(12)).allowed
    assert current.preflight(_request(12, task="triage")).reason_codes == (
        "task_not_chartered",
    )


def test_the_history_itself_is_not_a_charter() -> None:
    # Negative control: a history has no single digest, so it is refused.
    assert not isinstance(HISTORY, TrainingCharter)
    with pytest.raises(TrainingUsePolicyError) as caught:
        compile_training_use_policy(_terms(), charter=HISTORY)  # type: ignore[arg-type]
    assert caught.value.code == "invalid_charter"


def test_charter_digest_round_trips_through_the_stored_history() -> None:
    restored = CharterHistory.from_dict(HISTORY.to_dict())
    policy = compile_training_use_policy(_terms(), charter=restored.active(10))

    assert policy.charter_digest == _V2.digest
    assert policy.preflight(_request(10)).allowed

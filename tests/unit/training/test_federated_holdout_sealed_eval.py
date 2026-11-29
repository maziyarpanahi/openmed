"""A committed site holdout split drives sealed site evaluation.

``SiteHoldoutSplit.sealed_holdout`` turns the split plus site-local examples
into the ``SealedHoldout`` the sealed evaluation client reads, and the
client's signed result cites the commitment the holdout ledger verifies.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import pytest

from openmed.eval.sealed_federated_client import (
    HmacSealedKey,
    SealedCharterTerms,
    SealedEvaluationError,
    SealedEvaluationRefusal,
    SealedEvaluationRequest,
    SealedFederatedClient,
    SealedHoldout,
    SealedMetricSpec,
    sealed_model_signing_payload,
)
from openmed.training.federated_holdout_split import (
    FederatedHoldoutLedger,
    FederatedHoldoutSplitError,
    HoldoutRotationReason,
    HoldoutSplitPartition,
    HoldoutSplitReasonCode,
    build_site_holdout_split,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
)

_SECRET = b"synthetic-site-secret-0123456789abcdef"
_FEDERATION = "fed-synthetic-2026"
_SITE = "site-a"
_MARKER = "Placeholder-Patient-Alpha"
_MODEL = "sha256:" + "1" * 64
_CHARTER = "sha256:" + "3" * 64
_SCORER = "sha256:" + "4" * 64
_ENVIRONMENT = "sha256:" + "5" * 64
_EVALUATOR = "sha256:" + "6" * 64
_NONCE = "sha256:" + "7" * 64
_METRIC = "direct_identifier_recall"
_COORDINATOR_KEY = HmacSealedKey(
    key_id="coordinator-key-1", key=b"unit-coordinator-key-material"
)
_SITE_KEY = HmacSealedKey(key_id="site-key-1", key=b"unit-site-key-material-01")


@dataclass(frozen=True)
class _Note:
    patient_key: str
    text: str


def _notes() -> tuple[_Note, ...]:
    return tuple(
        _Note(f"SYNTH-PATIENT-{index:04d}", f"{_MARKER}-{index}-{note}")
        for index in range(80)
        for note in range(3)
    )


def _split():
    return build_site_holdout_split(
        [note.patient_key for note in _notes()],
        site_secret=_SECRET,
        federation_id=_FEDERATION,
        holdout_fraction=0.25,
    )


@dataclass
class _Model:
    artifact_digest: str = _MODEL
    seen: int = 0

    def predict(self, case: object) -> object:
        self.seen += 1
        return case


@dataclass(frozen=True)
class _Scorer:
    scorer_digest: str = _SCORER

    def score(self, case: object, prediction: object) -> dict[str, float | None]:
        return {_METRIC: 1.0}


@dataclass(frozen=True)
class _Environment:
    lock_digest: str = _ENVIRONMENT


def _client(holdout: SealedHoldout, model: _Model) -> SealedFederatedClient:
    return SealedFederatedClient(
        model=model,
        holdout=holdout,
        scorer=_Scorer(),
        charter=SealedCharterTerms(
            charter_digest=_CHARTER, allowed_metric_ids=frozenset({_METRIC})
        ),
        model_verifier=_COORDINATOR_KEY,
        signer=_SITE_KEY,
        evaluator_digest=_EVALUATOR,
        environment=_Environment(),
    )


def _request(commitment_digest: str) -> SealedEvaluationRequest:
    return SealedEvaluationRequest(
        request_nonce=_NONCE,
        model_digest=_MODEL,
        model_signature=_COORDINATOR_KEY.sign(sealed_model_signing_payload(_MODEL)),
        holdout_commitment_digest=commitment_digest,
        charter_digest=_CHARTER,
        scorer_digest=_SCORER,
        metrics=(SealedMetricSpec(_METRIC),),
        expected_environment_digest=_ENVIRONMENT,
    )


def test_sealed_holdout_yields_only_committed_holdout_patients() -> None:
    split = _split()
    holdout = split.sealed_holdout(_notes(), patient_key_of=lambda n: n.patient_key)

    assert isinstance(holdout, SealedHoldout)
    assert holdout.commitment_digest == split.commitment_digest
    cases = tuple(holdout.iter_cases())
    _, expected = split.partition_examples(
        _notes(), patient_key_of=lambda n: n.patient_key
    )
    assert cases == expected
    assert cases and len(cases) < len(_notes())
    assert all(
        split.partition_of(note.patient_key) is HoldoutSplitPartition.HOLDOUT
        for note in cases
    )
    assert tuple(holdout.iter_cases()) == cases


def test_sealed_holdout_hides_cases_and_refuses_pickling() -> None:
    holdout = _split().sealed_holdout(_notes(), patient_key_of=lambda n: n.patient_key)

    assert _MARKER not in repr(holdout)
    assert "SYNTH-PATIENT" not in str(holdout)
    with pytest.raises(TypeError):
        pickle.dumps(holdout)


def test_an_unassigned_patient_is_refused_before_evaluation() -> None:
    notes = (*_notes(), _Note("SYNTH-PATIENT-UNSEEN", f"{_MARKER}-unseen"))

    with pytest.raises(FederatedHoldoutSplitError) as caught:
        _split().sealed_holdout(notes, patient_key_of=lambda n: n.patient_key)
    assert caught.value.code is HoldoutSplitReasonCode.UNASSIGNED_PATIENT
    assert _MARKER not in str(caught.value)


def test_sealed_result_cites_the_commitment_the_ledger_verifies() -> None:
    split = _split()
    ledger = FederatedHoldoutLedger(_FEDERATION)
    ledger.register(_SITE, split.export_evidence())
    holdout = split.sealed_holdout(_notes(), patient_key_of=lambda n: n.patient_key)
    model = _Model()

    result = _client(holdout, model).evaluate(_request(split.commitment_digest))

    assert model.seen == len(tuple(holdout.iter_cases()))
    assert result.holdout_commitment_digest == split.commitment_digest
    assert ledger.verify_evaluation_evidence(_SITE, result.to_dict()).valid
    assert _MARKER not in result.to_json()

    ledger.record_rotation(_SITE, HoldoutRotationReason.COHORT_REFRESH)
    rotated = ledger.verify_evaluation_evidence(_SITE, result.to_dict())
    assert not rotated.valid
    assert rotated.reason_codes == ("holdout_commitment_rotated",)


def test_a_request_for_another_commitment_is_refused_at_the_site() -> None:
    holdout = _split().sealed_holdout(_notes(), patient_key_of=lambda n: n.patient_key)
    model = _Model()

    with pytest.raises(SealedEvaluationError) as caught:
        _client(holdout, model).evaluate(_request("sha256:" + "9" * 64))
    assert caught.value.code is SealedEvaluationRefusal.HOLDOUT_COMMITMENT_MISMATCH
    assert model.seen == 0

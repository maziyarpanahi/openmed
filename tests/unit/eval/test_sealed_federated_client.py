"""Sealed evaluation at an independent site releases only signed aggregates."""

from __future__ import annotations

import copy
import json
import socket
from dataclasses import dataclass, field, replace
from typing import Any

import pytest

from openmed.eval.sealed_federated_client import (
    REASON_INVALID_RESULT,
    REASON_METRIC_SET_MISMATCH,
    REASON_REQUEST_MISMATCH,
    REASON_RESULT_DIGEST_MISMATCH,
    REASON_SIGNATURE_INVALID,
    REASON_UNTRUSTED_EVALUATOR,
    REASON_VALID,
    DeterministicLaplaceNoise,
    HmacSealedKey,
    InMemorySealedRequestLedger,
    SealedCaseScorer,
    SealedCharterTerms,
    SealedEvaluationError,
    SealedEvaluationFormatError,
    SealedEvaluationRefusal,
    SealedEvaluationRequest,
    SealedEvaluationResult,
    SealedFederatedClient,
    SealedHoldout,
    SealedMetricSpec,
    SealedModel,
    sealed_model_signing_payload,
    verify_sealed_evaluation_result,
)
from openmed.training.federated_metrics import (
    FederatedMetricKind,
    FederatedParticipantCountBand,
    FederatedPrivacyMechanism,
    FederatedUncertaintyMethod,
)
from tests.fixtures.private_learning_forbidden import (
    FORBIDDEN_FIELD_CASES,
    ForbiddenFieldCase,
)

MODEL = "sha256:" + "1" * 64
HOLDOUT = "sha256:" + "2" * 64
CHARTER = "sha256:" + "3" * 64
SCORER = "sha256:" + "4" * 64
ENVIRONMENT = "sha256:" + "5" * 64
EVALUATOR = "sha256:" + "6" * 64
NONCE = "sha256:" + "7" * 64
OTHER = "sha256:" + "8" * 64

RECALL = "direct_identifier_recall"
RECALL_DE = "direct_identifier_recall.lang-de"
LENGTH = "redacted_length_ratio"

# Synthetic sentinel surface that must never appear in released artifacts.
MARKER = "Placeholder-Patient-Alpha"

COORDINATOR_KEY = HmacSealedKey(
    key_id="coordinator-key-1", key=b"unit-coordinator-key-material"
)
SITE_KEY = HmacSealedKey(key_id="site-key-1", key=b"unit-site-key-material-01")


@dataclass(frozen=True)
class Case:
    """A synthetic site-local case; it never leaves the site."""

    text: str
    identifiers: tuple[str, ...]
    language: str = "en"


@dataclass
class Model:
    artifact_digest: str = MODEL
    calls: int = 0
    missed: frozenset[str] = frozenset({"MRN-0002"})

    def predict(self, case: object) -> object:
        self.calls += 1
        assert isinstance(case, Case)
        return tuple(item for item in case.identifiers if item not in self.missed)


@dataclass
class Holdout:
    cases: tuple[Case, ...]
    commitment_digest: str = HOLDOUT

    def iter_cases(self):
        return iter(self.cases)


@dataclass
class Scorer:
    scorer_digest: str = SCORER

    def score(self, case: object, prediction: object) -> dict[str, float | None]:
        assert isinstance(case, Case)
        found = set(prediction)  # type: ignore[arg-type]
        recall = len(found & set(case.identifiers)) / len(case.identifiers)
        return {
            LENGTH: 1.25,
            RECALL: recall,
            RECALL_DE: recall if case.language == "de" else None,
        }


@dataclass(frozen=True)
class Environment:
    lock_digest: str = ENVIRONMENT


@dataclass
class Retention:
    rows: list[tuple[object, object]] = field(default_factory=list)

    def retain(self, case: object, prediction: object, scores: Any) -> None:
        self.rows.append((case, prediction))


def _cases(english: int = 9, german: int = 3) -> tuple[Case, ...]:
    cases = []
    for index in range(english + german):
        language = "de" if index >= english else "en"
        identifiers = (f"MRN-000{index % 3}", f"{MARKER}-{index}")
        cases.append(Case(f"{MARKER}-{index} seen today.", identifiers, language))
    return tuple(cases)


METRICS = (
    SealedMetricSpec(RECALL),
    SealedMetricSpec(RECALL_DE),
    SealedMetricSpec(
        LENGTH,
        metric_kind=FederatedMetricKind.BOUNDED_MEAN,
        lower_bound=0.0,
        upper_bound=2.0,
    ),
)


def _request(**overrides: Any) -> SealedEvaluationRequest:
    model_digest = overrides.pop("model_digest", MODEL)
    values: dict[str, Any] = {
        "request_nonce": NONCE,
        "model_digest": model_digest,
        "model_signature": COORDINATOR_KEY.sign(
            sealed_model_signing_payload(model_digest)
        ),
        "holdout_commitment_digest": HOLDOUT,
        "charter_digest": CHARTER,
        "scorer_digest": SCORER,
        "metrics": METRICS,
        "expected_environment_digest": ENVIRONMENT,
    }
    values.update(overrides)
    return SealedEvaluationRequest(**values)


def _client(**overrides: Any) -> SealedFederatedClient:
    values: dict[str, Any] = {
        "model": Model(),
        "holdout": Holdout(_cases()),
        "scorer": Scorer(),
        "charter": SealedCharterTerms(
            charter_digest=CHARTER,
            allowed_metric_ids=frozenset({RECALL, RECALL_DE, LENGTH}),
        ),
        "model_verifier": COORDINATOR_KEY,
        "signer": SITE_KEY,
        "evaluator_digest": EVALUATOR,
        "environment": Environment(),
    }
    values.update(overrides)
    return SealedFederatedClient(**values)


def _refusal(client: SealedFederatedClient, request: SealedEvaluationRequest):
    with pytest.raises(SealedEvaluationError) as error:
        client.evaluate(request)
    return error.value


def _released_text(result: SealedEvaluationResult) -> str:
    return result.to_json()


def test_protocols_match_the_synthetic_site_components() -> None:
    assert isinstance(Model(), SealedModel)
    assert isinstance(Holdout(()), SealedHoldout)
    assert isinstance(Scorer(), SealedCaseScorer)


def test_sealed_run_releases_signed_value_free_aggregates() -> None:
    model = Model()
    retention = Retention()
    result = _client(model=model, local_retention=retention).evaluate(_request())

    assert model.calls == 12
    assert len(retention.rows) == 12
    assert result.metric_ids == (RECALL, RECALL_DE, LENGTH)
    assert result.case_count_band is (
        FederatedParticipantCountBand.DOUBLE_TO_UNDER_FOURFOLD
    )
    recall = result.metric(RECALL)
    assert recall.aggregate_value == 0.833
    assert recall.uncertainty_method is FederatedUncertaintyMethod.CONFIDENCE_INTERVAL
    assert recall.uncertainty_lower_bound <= 0.833 <= recall.uncertainty_upper_bound
    assert recall.uncertainty_upper_bound == 1.0
    assert recall.confidence_level == 0.95
    assert recall.privacy_mechanism is FederatedPrivacyMechanism.THRESHOLD_ONLY
    assert result.metric(LENGTH).aggregate_value == 1.25
    assert result.environment_lock_digest == ENVIRONMENT
    assert result.evaluator_digest == EVALUATOR

    verification = verify_sealed_evaluation_result(
        result,
        verifier=SITE_KEY,
        request=_request(),
        trusted_evaluator_digests={EVALUATOR},
    )
    assert verification.valid is True
    assert verification.reason_codes == (REASON_VALID,)

    text = _released_text(result)
    assert MARKER not in text
    assert "MRN-" not in text
    assert '"12"' not in text and ": 12" not in text
    for forbidden in ("site_id", "patient_count", "examples", "local_metrics"):
        assert forbidden not in text


def test_sub_threshold_slice_is_suppressed_without_a_value() -> None:
    result = _client().evaluate(_request())
    german = result.metric(RECALL_DE)

    assert german.participant_count_band is FederatedParticipantCountBand.SUPPRESSED
    assert german.aggregate_value is None
    assert german.uncertainty_method is FederatedUncertaintyMethod.SUPPRESSED
    assert german.uncertainty_lower_bound is None


def test_interval_width_depends_on_the_band_and_not_the_exact_count() -> None:
    small = _client(holdout=Holdout(_cases(english=12, german=0))).evaluate(_request())
    large = _client(holdout=Holdout(_cases(english=18, german=0))).evaluate(_request())

    for metric_id in (RECALL, LENGTH):
        assert small.metric(metric_id).to_dict() == large.metric(metric_id).to_dict()
    assert small.case_count_band is large.case_count_band


def test_release_is_byte_stable_for_identical_inputs() -> None:
    first = _client().evaluate(_request())
    second = _client().evaluate(_request())

    assert first.to_json() == second.to_json()
    assert SealedEvaluationResult.from_json(first.to_json()) == first


@pytest.mark.parametrize(
    ("overrides", "client_overrides", "code"),
    [
        (
            {"charter_digest": OTHER},
            {},
            SealedEvaluationRefusal.CHARTER_MISMATCH,
        ),
        (
            {"metrics": (*METRICS, SealedMetricSpec("unchartered_metric"))},
            {},
            SealedEvaluationRefusal.METRIC_NOT_CHARTERED,
        ),
        (
            {"minimum_group_size": 3},
            {},
            SealedEvaluationRefusal.MINIMUM_GROUP_BELOW_CHARTER,
        ),
        (
            {"model_signature": SITE_KEY.sign(sealed_model_signing_payload(MODEL))},
            {},
            SealedEvaluationRefusal.MODEL_SIGNATURE_INVALID,
        ),
        (
            {},
            {"model": Model(artifact_digest=OTHER)},
            SealedEvaluationRefusal.MODEL_DIGEST_MISMATCH,
        ),
        (
            {},
            {"holdout": Holdout(_cases(), commitment_digest=OTHER)},
            SealedEvaluationRefusal.HOLDOUT_COMMITMENT_MISMATCH,
        ),
        (
            {},
            {"scorer": Scorer(scorer_digest=OTHER)},
            SealedEvaluationRefusal.SCORER_MISMATCH,
        ),
        (
            {"expected_environment_digest": OTHER},
            {},
            SealedEvaluationRefusal.ENVIRONMENT_MISMATCH,
        ),
        (
            {},
            {"holdout": Holdout(())},
            SealedEvaluationRefusal.EMPTY_HOLDOUT,
        ),
    ],
)
def test_preconditions_refuse_before_any_case_is_released(
    overrides: dict[str, Any],
    client_overrides: dict[str, Any],
    code: SealedEvaluationRefusal,
) -> None:
    model = client_overrides.pop("model", Model())
    client = _client(model=model, **client_overrides)

    error = _refusal(client, _request(**overrides))

    assert error.code is code
    assert str(error) == f"sealed evaluation refused: {code.value}"
    if code is not SealedEvaluationRefusal.EMPTY_HOLDOUT:
        assert model.calls == 0


def test_signature_over_a_different_model_digest_is_refused() -> None:
    request = _request(
        model_signature=COORDINATOR_KEY.sign(sealed_model_signing_payload(OTHER))
    )
    error = _refusal(_client(), request)
    assert error.code is SealedEvaluationRefusal.MODEL_SIGNATURE_INVALID


class EgressModel(Model):
    def __init__(self, *, swallow: bool) -> None:
        super().__init__()
        self.swallow = swallow

    def predict(self, case: object) -> object:
        try:
            socket.create_connection(("192.0.2.1", 443), timeout=0.01)
        except OSError:
            if not self.swallow:
                raise
        return super().predict(case)


@pytest.mark.parametrize("swallow", [False, True])
def test_network_egress_attempt_refuses_even_when_swallowed(swallow: bool) -> None:
    originals = (socket.create_connection, socket.getaddrinfo, socket.socket.connect)

    error = _refusal(_client(model=EgressModel(swallow=swallow)), _request())

    assert error.code is SealedEvaluationRefusal.NETWORK_EGRESS_ATTEMPTED
    assert (
        socket.create_connection,
        socket.getaddrinfo,
        socket.socket.connect,
    ) == originals


class FailingModel(Model):
    def predict(self, case: object) -> object:
        raise RuntimeError(f"cannot parse {MARKER}")


class FailingScorer(Scorer):
    def score(self, case: object, prediction: object) -> dict[str, float | None]:
        raise ValueError(f"bad case {MARKER}")


class FailingHoldout(Holdout):
    def iter_cases(self):
        raise OSError(f"/placeholder/path/{MARKER}")


class FailingRetention(Retention):
    def retain(self, case: object, prediction: object, scores: Any) -> None:
        raise OSError(f"disk full for {MARKER}")


@pytest.mark.parametrize(
    ("client_overrides", "code"),
    [
        ({"model": FailingModel()}, SealedEvaluationRefusal.MODEL_EXECUTION_FAILED),
        ({"scorer": FailingScorer()}, SealedEvaluationRefusal.SCORER_FAILED),
        ({"holdout": FailingHoldout(())}, SealedEvaluationRefusal.HOLDOUT_READ_FAILED),
        (
            {"local_retention": FailingRetention()},
            SealedEvaluationRefusal.LOCAL_RETENTION_FAILED,
        ),
    ],
)
def test_site_exceptions_never_leave_the_site(
    client_overrides: dict[str, Any], code: SealedEvaluationRefusal
) -> None:
    error = _refusal(_client(**client_overrides), _request())

    assert error.code is code
    assert MARKER not in str(error)
    assert error.__cause__ is None
    assert error.__suppress_context__ is True


class BadScorer(Scorer):
    def __init__(self, scores: dict[str, Any]) -> None:
        super().__init__()
        self.scores = scores

    def score(self, case: object, prediction: object) -> dict[str, Any]:
        return self.scores


@pytest.mark.parametrize(
    "scores",
    [
        {RECALL: 1.7, RECALL_DE: None, LENGTH: 1.0},
        {RECALL: float("nan"), RECALL_DE: None, LENGTH: 1.0},
        {RECALL: True, RECALL_DE: None, LENGTH: 1.0},
        {RECALL: MARKER, RECALL_DE: None, LENGTH: 1.0},
        {RECALL: 1.0, LENGTH: 1.0},
        {RECALL: 1.0, RECALL_DE: None, LENGTH: 1.0, "patient_count": 7},
    ],
)
def test_invalid_observations_are_refused_without_echoing_them(
    scores: dict[str, Any],
) -> None:
    error = _refusal(_client(scorer=BadScorer(scores)), _request())

    assert error.code is SealedEvaluationRefusal.INVALID_OBSERVATION
    assert MARKER not in str(error)
    assert "patient_count" not in str(error)


def test_replayed_request_and_exhausted_budget_are_refused() -> None:
    ledger = InMemorySealedRequestLedger(max_requests=2)
    client = _client(ledger=ledger)

    client.evaluate(_request())
    assert _refusal(client, _request()).code is (
        SealedEvaluationRefusal.REQUEST_REPLAYED
    )
    client.evaluate(_request(request_nonce=OTHER))
    assert ledger.remaining == 0
    assert _refusal(client, _request(request_nonce="sha256:" + "9" * 64)).code is (
        SealedEvaluationRefusal.QUERY_BUDGET_EXHAUSTED
    )


def test_refused_precondition_does_not_spend_the_query_budget() -> None:
    ledger = InMemorySealedRequestLedger(max_requests=1)
    client = _client(ledger=ledger)

    _refusal(client, _request(charter_digest=OTHER))

    assert ledger.remaining == 1


def test_deterministic_noise_widens_the_interval_and_is_repeatable() -> None:
    def noise() -> DeterministicLaplaceNoise:
        return DeterministicLaplaceNoise(seed=b"unit-site-noise-seed", epsilon=1.0)

    plain = _client().evaluate(_request()).metric(RECALL)
    first = _client(noise=noise()).evaluate(_request())
    second = _client(noise=noise()).evaluate(_request())
    noisy = first.metric(RECALL)

    assert first.to_json() == second.to_json()
    assert noisy.privacy_mechanism is FederatedPrivacyMechanism.LAPLACE
    assert noisy.uncertainty_lower_bound <= noisy.aggregate_value
    assert noisy.aggregate_value <= noisy.uncertainty_upper_bound
    plain_width = plain.uncertainty_upper_bound - plain.uncertainty_lower_bound
    noisy_width = noisy.uncertainty_upper_bound - noisy.uncertainty_lower_bound
    assert noisy_width >= plain_width
    assert "seed" not in repr(noise())
    other = _client(noise=noise()).evaluate(_request(request_nonce=OTHER))
    assert other.metric(LENGTH).aggregate_value != first.metric(LENGTH).aggregate_value


def test_verification_detects_tampering_and_wrong_bindings() -> None:
    result = _client().evaluate(_request())

    tampered = result.to_dict()
    tampered["metrics"][0]["aggregate_value"] = 0.999
    assert verify_sealed_evaluation_result(
        tampered, verifier=SITE_KEY
    ).reason_codes == (REASON_RESULT_DIGEST_MISMATCH,)

    forged = replace(result, signature=COORDINATOR_KEY.sign(b"other"))
    assert verify_sealed_evaluation_result(forged, verifier=SITE_KEY).reason_codes == (
        REASON_SIGNATURE_INVALID,
    )

    other_request = _request(request_nonce=OTHER, metrics=METRICS[:1])
    assert verify_sealed_evaluation_result(
        result, verifier=SITE_KEY, request=other_request
    ).reason_codes == (REASON_METRIC_SET_MISMATCH, REASON_REQUEST_MISMATCH)

    assert verify_sealed_evaluation_result(
        result, verifier=SITE_KEY, trusted_evaluator_digests={OTHER}
    ).reason_codes == (REASON_UNTRUSTED_EVALUATOR,)

    assert verify_sealed_evaluation_result(
        {"metrics": []}, verifier=SITE_KEY
    ).reason_codes == (REASON_INVALID_RESULT,)


def test_verifier_exceptions_fail_closed() -> None:
    class BrokenVerifier:
        def verify(self, payload: bytes, signature: object) -> bool:
            raise RuntimeError("keystore offline")

    result = _client().evaluate(_request())
    verification = verify_sealed_evaluation_result(result, verifier=BrokenVerifier())
    assert verification.valid is False
    assert verification.to_dict()["reason_codes"] == [REASON_SIGNATURE_INVALID]


@pytest.mark.parametrize(
    "case", FORBIDDEN_FIELD_CASES, ids=[c.reason_code for c in FORBIDDEN_FIELD_CASES]
)
def test_result_parser_rejects_each_forbidden_field(case: ForbiddenFieldCase) -> None:
    payload = _client().evaluate(_request()).to_dict()
    original = copy.deepcopy(payload)
    payload[case.field] = copy.deepcopy(case.value)

    with pytest.raises(SealedEvaluationFormatError) as error:
        SealedEvaluationResult.from_dict(payload)

    assert str(error.value) == "invalid sealed result fields"
    if case.marker is not None:
        assert case.marker not in str(error.value)
    del payload[case.field]
    assert payload == original
    assert SealedEvaluationResult.from_dict(payload).to_dict() == original


@pytest.mark.parametrize(
    "case", FORBIDDEN_FIELD_CASES, ids=[c.reason_code for c in FORBIDDEN_FIELD_CASES]
)
def test_request_parser_rejects_each_forbidden_field(case: ForbiddenFieldCase) -> None:
    payload = _request().to_dict()
    payload[case.field] = copy.deepcopy(case.value)

    with pytest.raises(SealedEvaluationFormatError) as error:
        SealedEvaluationRequest.from_dict(payload)

    assert str(error.value) == "invalid sealed request fields"
    if case.marker is not None:
        assert case.marker not in str(error.value)


def test_request_round_trips_with_a_stable_digest() -> None:
    request = _request()
    parsed = SealedEvaluationRequest.from_dict(json.loads(request.to_json()))

    assert parsed == request
    assert parsed.request_digest == request.request_digest
    reordered = _request(metrics=tuple(reversed(METRICS)))
    assert reordered.request_digest == request.request_digest


@pytest.mark.parametrize(
    "overrides",
    [
        {"metrics": ()},
        {"metrics": (SealedMetricSpec(RECALL), SealedMetricSpec(RECALL))},
        {"confidence_level": 1.0},
        {"release_decimals": 6},
        {"minimum_group_size": 1},
        {"request_nonce": "nonce"},
    ],
)
def test_malformed_requests_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(SealedEvaluationFormatError):
        _request(**overrides)


def test_count_metrics_and_unbounded_rates_are_not_sealed_metrics() -> None:
    with pytest.raises(SealedEvaluationFormatError):
        SealedMetricSpec("case_total", metric_kind=FederatedMetricKind.COUNT)
    with pytest.raises(SealedEvaluationFormatError):
        SealedMetricSpec(RECALL, upper_bound=2.0)


def test_key_material_is_not_rendered() -> None:
    assert "unit-site-key-material" not in repr(SITE_KEY)
    with pytest.raises(SealedEvaluationFormatError):
        HmacSealedKey(key_id="site-key-1", key=b"short")


def test_public_errors_are_rooted_and_keep_codes_and_messages() -> None:
    import pickle

    from openmed.core.errors import OpenMedError
    from openmed.eval.sealed_federated_client import SealedNetworkEgressError

    refusal = SealedEvaluationError(SealedEvaluationRefusal.CHARTER_MISMATCH)
    egress = SealedNetworkEgressError()
    for error in (refusal, SealedEvaluationFormatError("invalid"), egress):
        assert isinstance(error, OpenMedError)
    assert isinstance(refusal, ValueError)
    assert isinstance(egress, ConnectionRefusedError)
    restored = pickle.loads(pickle.dumps(refusal))
    assert restored.code is SealedEvaluationRefusal.CHARTER_MISMATCH
    assert str(restored) == "sealed evaluation refused: charter_mismatch"
    assert str(pickle.loads(pickle.dumps(egress))) == str(egress)

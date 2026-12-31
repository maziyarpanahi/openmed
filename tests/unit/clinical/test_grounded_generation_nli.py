"""Local NLI stage of the grounded-generation envelope builder (#5024)."""

from __future__ import annotations

import json
import socket

import pytest

from openmed.clinical.brief import build_clinical_brief
from openmed.clinical.grounded_generation import (
    DEFAULT_MAX_PREMISE_CHARACTERS,
    ClaimDraft,
    GroundedGenerationError,
    GroundingSource,
    LocalNLIVerifier,
    build_grounded_generation,
    grounded_from_brief_generation,
    grounded_from_maple_result,
    image_region_evidence,
    text_span_evidence,
)
from openmed.clinical.nli import HEURISTIC_NLI_BACKEND
from openmed.clinical.nli_backends import NLIContextLimitError
from openmed.clinical.nli_gate import NLIThresholds
from openmed.core.offline import HF_OFFLINE_ENV_VARS, OfflineModeError
from openmed.mlx.maple import parse_maple_task_response
from openmed.multimodal.abstention import AbstentionReason, AbstentionStage
from tests.unit.clinical.test_brief import fixture_context
from tests.unit.clinical.test_brief_bindings import (
    PARAPHRASES,
    SyntheticBoundGenerator,
)
from tests.unit.clinical.test_grounded_generation import (
    SENTINEL,
    _assert_value_free,
)

SOURCE = (
    "Synthetic note. Aspirin is taken daily. Hiking is enjoyed. "
    "Warfarin was stopped last week."
)
SUPPORTED = "Aspirin is taken daily."
CONTRADICTED = f"{SENTINEL} still takes warfarin."
NEUTRAL = "Hiking is enjoyed on weekends."

ENTAIL = {"entailment": 0.97, "contradiction": 0.02, "neutral": 0.01}
CONTRADICT = {"entailment": 0.01, "contradiction": 0.97, "neutral": 0.02}
UNSURE = {"entailment": 0.40, "contradiction": 0.20, "neutral": 0.40}


@pytest.fixture(autouse=True)
def _restore_offline_flags(monkeypatch):
    # The NLI stage sets the Hub offline flags; restore them after each test.
    for name in HF_OFFLINE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


class FakeScoresBackend:
    """Synthetic calibrated backend keyed by hypothesis."""

    def __init__(self, decisions=None, thresholds=None):
        self.decisions = dict(decisions or {})
        self.calls: list[tuple[str, str]] = []
        if thresholds is not None:
            self.thresholds = thresholds

    def predict_scores(self, premise, hypothesis):
        self.calls.append((premise, hypothesis))
        return self.decisions.get(hypothesis, ENTAIL)


def _span(text: str):
    start = SOURCE.index(text)
    return text_span_evidence(SOURCE, start, start + len(text))


def _drafts():
    return (
        ClaimDraft(text=SUPPORTED, evidence=(_span("Aspirin is taken daily."),)),
        ClaimDraft(
            text=CONTRADICTED, evidence=(_span("Warfarin was stopped last week."),)
        ),
        ClaimDraft(text=NEUTRAL, evidence=(_span("Hiking is enjoyed."),)),
    )


def _build(drafts=None, **extra):
    return build_grounded_generation(
        GroundingSource.for_text(SOURCE),
        _drafts() if drafts is None else drafts,
        capability="generate_text",
        regulatory_tier="assistive_review",
        source_text=SOURCE,
        **extra,
    )


def _verifier(backend=None, **extra):
    values = {"deidentified": True}
    values.update(extra)
    return LocalNLIVerifier(backend=backend or FakeScoresBackend(), **values)


def test_contradicted_claim_is_withheld_and_counted():
    backend = FakeScoresBackend({CONTRADICTED: CONTRADICT, NEUTRAL: UNSURE})

    envelope = _build(verifier=_verifier(backend))

    assert [claim.text for claim in envelope.claims] == [SUPPORTED]
    assert envelope.claims[0].support == "supported"
    assert envelope.verification == "local_nli"
    assert envelope.withheld["contradicted"] == 1
    assert envelope.withheld["unresolved"] == 1
    assert envelope.withheld_total == 2
    assert envelope.review_required is True
    assert [hypothesis for _, hypothesis in backend.calls] == [
        SUPPORTED,
        CONTRADICTED,
        NEUTRAL,
    ]
    payload = _assert_value_free(envelope, SENTINEL, CONTRADICTED, SOURCE)
    assert payload["verification"] == "local_nli"
    assert payload["claims"][0]["support"] == "supported"


def test_without_backend_claims_stay_unverified_and_under_review():
    envelope = _build()

    assert [claim.support for claim in envelope.claims] == ["unverified"] * 3
    assert envelope.verification == "none"
    assert envelope.review_required is True
    payload = _assert_value_free(envelope, SENTINEL)
    assert payload["verification"] == "none"
    assert payload["review_required"] is True


def test_every_claim_failing_nli_abstains_with_unsupported_claim():
    backend = FakeScoresBackend(
        {SUPPORTED: UNSURE, CONTRADICTED: CONTRADICT, NEUTRAL: UNSURE}
    )

    envelope = _build(verifier=_verifier(backend))

    assert envelope.claims == ()
    assert envelope.abstention.reason is AbstentionReason.UNSUPPORTED_CLAIM
    assert envelope.abstention.stage is AbstentionStage.POST_PROCESS
    assert envelope.verification == "local_nli"
    assert envelope.withheld["contradicted"] == 1
    assert envelope.withheld["unresolved"] == 2
    payload = _assert_value_free(envelope, SENTINEL)
    assert payload["abstention"]["reason"] == "unsupported_claim"

    uncited = _build((ClaimDraft(text=SUPPORTED),), verifier=_verifier(backend))
    assert uncited.abstention.reason is AbstentionReason.INSUFFICIENT_EVIDENCE


def test_premise_is_the_minimal_window_over_the_cited_spans():
    backend = FakeScoresBackend()
    draft = ClaimDraft(
        text=SUPPORTED,
        evidence=(_span("Hiking is enjoyed."), _span("Aspirin is taken daily.")),
    )

    envelope = _build((draft,), verifier=_verifier(backend))

    start = SOURCE.index("Aspirin")
    end = SOURCE.index("Hiking is enjoyed.") + len("Hiking is enjoyed.")
    assert backend.calls == [(SOURCE[start:end], SUPPORTED)]
    assert envelope.claims[0].support == "supported"


def test_premise_windows_respect_the_existing_ceiling():
    backend = FakeScoresBackend()
    wide = ClaimDraft(
        text=SUPPORTED,
        evidence=(
            _span("Aspirin is taken daily."),
            _span("Warfarin was stopped last week."),
        ),
    )
    narrow = ClaimDraft(text=SUPPORTED, evidence=(_span("Aspirin is taken daily."),))
    ceiling = len("Aspirin is taken daily.")

    envelope = _build(
        (wide, narrow), verifier=_verifier(backend, max_premise_characters=ceiling)
    )

    assert len(envelope.claims) == 1
    assert envelope.withheld["unresolved"] == 1
    assert backend.calls == [("Aspirin is taken daily.", SUPPORTED)]
    assert DEFAULT_MAX_PREMISE_CHARACTERS >= 1


def test_premise_windows_refuse_source_not_marked_deidentified():
    backend = FakeScoresBackend()

    envelope = _build(verifier=_verifier(backend, deidentified=False))

    assert envelope.claims == () and backend.calls == []
    assert envelope.withheld["unresolved"] == 3
    assert envelope.abstention.reason is AbstentionReason.UNSUPPORTED_CLAIM


def test_backend_thresholds_drive_the_gate():
    borderline = {"entailment": 0.70, "contradiction": 0.10, "neutral": 0.20}
    loose = NLIThresholds(entailment=0.60, contradiction=0.60, margin=0.05)
    drafts = _drafts()[:1]

    strict = _build(
        drafts, verifier=_verifier(FakeScoresBackend({SUPPORTED: borderline}))
    )
    relaxed = _build(
        drafts,
        verifier=_verifier(FakeScoresBackend({SUPPORTED: borderline}, loose)),
    )
    explicit = _build(
        drafts,
        verifier=_verifier(
            FakeScoresBackend({SUPPORTED: borderline}), thresholds=loose
        ),
    )

    assert strict.claims == () and strict.withheld["unresolved"] == 1
    assert relaxed.claims[0].support == "supported"
    assert explicit.claims[0].support == "supported"


def test_label_score_and_callable_backends_go_through_the_gate():
    heuristic = _build(_drafts()[:1], verifier=_verifier(HEURISTIC_NLI_BACKEND))
    assert heuristic.claims[0].support == "supported"

    def contradicts(premise, hypothesis):
        return {"label": "contradiction", "score": 0.99}

    called = _build(_drafts()[:1], verifier=_verifier(contradicts))
    assert called.claims == () and called.withheld["contradicted"] == 1


def test_context_limit_is_unresolved_and_other_failures_are_value_free():
    class TooLong:
        def predict_scores(self, premise, hypothesis):
            raise NLIContextLimitError("pair exceeds context")

    class Broken:
        def predict_scores(self, premise, hypothesis):
            raise RuntimeError(f"backend failed on {hypothesis}")

    class Garbled:
        def predict_scores(self, premise, hypothesis):
            return {"label": hypothesis, "score": 2.0}

    limited = _build(verifier=_verifier(TooLong()))
    assert limited.claims == () and limited.withheld["unresolved"] == 3

    for backend, field_name in ((Broken(), "backend"), (Garbled(), "scores")):
        with pytest.raises(GroundedGenerationError) as caught:
            _build(verifier=_verifier(backend))
        assert caught.value.reason_code == "verification_failed"
        assert caught.value.field == field_name
        assert str(caught.value) == f"{field_name}: verification_failed"
        assert caught.value.__suppress_context__ or caught.value.__context__ is None


def test_backend_call_runs_with_network_blocked():
    seen = []

    class Probe:
        def predict_scores(self, premise, hypothesis):
            try:
                socket.create_connection(("127.0.0.1", 9), timeout=0.01)
            except OfflineModeError:
                seen.append("blocked")
            except OSError:
                seen.append("not_blocked")
            return ENTAIL

    envelope = _build(_drafts()[:1], verifier=_verifier(Probe()))

    assert seen == ["blocked"]
    assert envelope.claims[0].support == "supported"


def test_verifier_inputs_are_validated_value_free():
    with pytest.raises(GroundedGenerationError, match="backend: verification_invalid"):
        LocalNLIVerifier(backend="local", deidentified=True)
    with pytest.raises(GroundedGenerationError, match="backend: verification_invalid"):
        LocalNLIVerifier(backend=object(), deidentified=True)
    with pytest.raises(GroundedGenerationError, match="deidentified"):
        LocalNLIVerifier(backend=FakeScoresBackend(), deidentified="yes")
    with pytest.raises(GroundedGenerationError, match="max_premise_characters"):
        _verifier(max_premise_characters=0)
    with pytest.raises(GroundedGenerationError, match="thresholds"):
        _verifier(thresholds={"entailment": 2.0})
    with pytest.raises(GroundedGenerationError, match="verifier: verification_invalid"):
        _build(verifier="local")
    with pytest.raises(GroundedGenerationError, match="reference_mismatch"):
        build_grounded_generation(
            GroundingSource.for_text(SOURCE),
            _drafts(),
            capability="generate_text",
            regulatory_tier="assistive_review",
            verifier=_verifier(),
        )
    image = GroundingSource.for_image(
        "c" * 64, width=8, height=6, media_type="image/png"
    )
    with pytest.raises(GroundedGenerationError, match="source: verification_invalid"):
        build_grounded_generation(
            image,
            (
                ClaimDraft(
                    text=SUPPORTED,
                    evidence=(image_region_evidence(image, (0, 0, 8, 6)),),
                ),
            ),
            capability="visual_qa",
            regulatory_tier="restricted",
            verifier=_verifier(),
        )
    assert "FakeScoresBackend" not in repr(_verifier())


def test_maple_and_brief_adapters_accept_a_verifier():
    maple = parse_maple_task_response(
        "summarize",
        json.dumps(
            {
                "answer": f"{SUPPORTED} {CONTRADICTED}",
                "uncertainties": [],
                "evidence": [{"text": "Aspirin is taken daily."}],
            }
        ),
        SOURCE,
    )
    backend = FakeScoresBackend({CONTRADICTED: CONTRADICT})

    envelope = grounded_from_maple_result(maple, SOURCE, verifier=_verifier(backend))

    assert [claim.text for claim in envelope.claims] == [SUPPORTED]
    assert envelope.withheld["contradicted"] == 1
    assert envelope.verification == "local_nli"
    _assert_value_free(envelope, SENTINEL)

    result, context = fixture_context()
    generator = SyntheticBoundGenerator()
    build_clinical_brief(result, context=context, model=generator)
    brief_backend = FakeScoresBackend({PARAPHRASES[0]: CONTRADICT})
    brief = grounded_from_brief_generation(
        generator.output,
        generator.seen,
        result.deidentified_text,
        verifier=_verifier(brief_backend),
    )
    assert [claim.text for claim in brief.claims] == list(PARAPHRASES[1:])
    assert brief.withheld["contradicted"] == 1
    assert all(claim.support == "supported" for claim in brief.claims)

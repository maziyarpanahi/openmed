"""Versioned documentation-completeness question sets: load, lint, run, guard.

Every note, review reference and scorer here is synthetic. The bundled set
records no clinician review, so tests supply a synthetic review record bound
to the computed digest.
"""

from __future__ import annotations

import copy
import json
import re
import socket
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from openmed.clinical.decision_support import (
    CLINICAL_DECISION_SUPPORT_DISCLAIMER,
    GuardedSuggestion,
)
from openmed.eval.decision_qualification import (
    DecisionQualificationPolicy,
    qualify_decision_backend,
)
from openmed.structured.decision import (
    DEFAULT_CALIBRATION_ID,
    DEFAULT_CALIBRATION_PROFILE,
    DecisionCalibrationProfile,
    DecisionMode,
    DecisionQuestion,
    DecisionRequest,
    DecisionState,
    EncoderDecisionBackend,
    decide,
    decision_request_schema,
)
from openmed.structured.decision_question_sets import (
    CLINICAL_DOCUMENTATION_SET,
    QUESTION_SET_CALIBRATION_METHOD,
    ClinicianReviewRecord,
    DecisionQuestionSet,
    QuestionSetError,
    documentation_checks,
    lint_question_wording,
    load_question_set,
    load_wording_terms,
    question_set_content_digest,
    read_question_set_digest,
    run_question_set,
)

pytestmark = pytest.mark.usefixtures("acknowledged_clinician_review")

BUNDLED = files("openmed.structured").joinpath(
    "data", "question_sets", f"{CLINICAL_DOCUMENTATION_SET}.json"
)
REVIEW_REF = "synthetic-review-0001"
LENIENT = DecisionQualificationPolicy(min_examples_per_option=2)
NOTE_SENTINEL = "Synthetic sentinel clinic note"


def _review(digest: str) -> ClinicianReviewRecord:
    return ClinicianReviewRecord(
        reviewed_digest=digest, review_ref=REVIEW_REF, reviewed_on="2026-12-31"
    )


def reviewed_set() -> DecisionQuestionSet:
    return load_question_set(clinician_review=_review(read_question_set_digest()))


def _bundled_payload() -> dict[str, Any]:
    return json.loads(BUNDLED.read_text(encoding="utf-8"))


def _write(tmp_path: Path, payload: dict[str, Any], *, redigest: bool = True) -> Path:
    payload = copy.deepcopy(payload)
    if redigest:
        payload["content_digest"] = question_set_content_digest(payload)
    path = tmp_path / "question_set.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def phrase_scorer(text: str, options: tuple[str, ...], mode: DecisionMode):
    """Pick the option whose exact phrase appears in the synthetic note."""
    lowered = text.casefold()
    hits = [option for option in options if option.casefold() in lowered]
    if len(hits) != 1:
        return [1 / len(options)] * len(options)
    rest = 0.08 / (len(options) - 1)
    return [0.92 if option in hits else rest for option in options]


def phrase_backend() -> EncoderDecisionBackend:
    return EncoderDecisionBackend(
        backend_id="synthetic.documentation_encoder.v1",
        model_id="synthetic/documentation-encoder",
        revision="0.0.0",
        license_id="Apache-2.0",
        scorer=phrase_scorer,
    )


def synthetic_note(question_set: DecisionQuestionSet, answers: dict[str, str]) -> str:
    phrases = [answers[item] for item in question_set.question_ids if item in answers]
    return f"{NOTE_SENTINEL}. " + ". ".join(phrases) + "."


def write_splits(
    tmp_path: Path, question_set: DecisionQuestionSet
) -> tuple[Path, Path]:
    paths = []
    for split in ("development", "evaluation"):
        lines = []
        for index in range(12):
            expected = {
                question.question_id: question.options[
                    (index + position) % len(question.options)
                ]
                for position, question in enumerate(question_set.questions)
            }
            text = synthetic_note(question_set, expected).replace(
                NOTE_SENTINEL, f"Synthetic {split} note {index}"
            )
            lines.append(json.dumps({"input_text": text, "expected": expected}))
        path = tmp_path / f"{split}.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths.append(path)
    return paths[0], paths[1]


def qualified_profile(
    tmp_path: Path, question_set: DecisionQuestionSet
) -> DecisionCalibrationProfile:
    development, evaluation = write_splits(tmp_path, question_set)
    report = qualify_decision_backend(
        phrase_backend(),
        development=development,
        evaluation=evaluation,
        calibration_id="site.documentation",
        policy=LENIENT,
        question_set=question_set,
    )
    assert report.qualified, report.to_dict()["reasons"]
    (profile,) = report.profiles().values()
    return profile


def test_bundled_set_records_no_review_and_refuses_to_load_without_one() -> None:
    assert _bundled_payload()["clinician_review"] is None

    with pytest.raises(QuestionSetError) as excinfo:
        load_question_set()
    assert excinfo.value.code == "clinician_review_missing"


def test_set_loads_offline_and_validates_as_a_schema_1_1_question_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    question_set = reviewed_set()
    request = question_set.build_request(
        NOTE_SENTINEL, calibration_id="site.documentation"
    )

    Draft202012Validator(decision_request_schema()).validate(request.to_dict())
    assert request.contract_version == "1.1.0"
    assert request.mode is DecisionMode.QUESTION_SET
    assert question_set.set_id == "openmed.clinical_documentation"
    assert question_set.version == "1.0.0"
    assert question_set.content_digest == _bundled_payload()["content_digest"]
    assert 6 <= len(question_set.questions) <= 8
    assert {item.mode for item in question_set.questions} == {DecisionMode.FIXED_CHOICE}
    assert question_set.clinician_review.review_ref == REVIEW_REF
    intended_use = question_set.intended_use
    assert intended_use.regulatory_tier.value == "assistive_review"
    assert {"diagnosis", "treatment_selection", "autonomous_action"} <= set(
        intended_use.excluded_uses
    )
    assert intended_use.autonomous_clinical_action is False
    metadata = question_set.safe_metadata()
    assert metadata["question_ids"] == list(question_set.question_ids)
    assert metadata["content_digest"].startswith("sha256:")


def test_allergy_options_describe_documentation_state_only() -> None:
    question_set = reviewed_set()
    by_id = {item.question_id: item for item in question_set.questions}

    assert by_id["allergy_list"].options == (
        "allergy list documented",
        "no known allergies documented",
        "allergy list not documented",
    )
    assert by_id["smoking_status"].options == (
        "smoking status stated",
        "smoking status not stated",
    )
    assert by_id["follow_up_plan"].options == (
        "follow-up plan stated",
        "follow-up plan not stated",
    )
    assert all(item.instructions is None for item in question_set.questions)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p["questions"][0]["options"].__setitem__(0, "allergy list noted"),
        lambda p: p["questions"][2]["options"].reverse(),
        lambda p: p["questions"][1].__setitem__("question_id", "medications"),
        lambda p: p.__setitem__("title", "Clinical note documentation review"),
        lambda p: p.__setitem__("version", "1.0.1"),
        lambda p: p["intended_use"].__setitem__("summary", "Note completeness review"),
    ],
    ids=["option", "order", "question-id", "title", "version", "intended-use"],
)
def test_any_wording_change_changes_the_digest_and_voids_the_review(
    tmp_path: Path, mutate: Any
) -> None:
    original = _bundled_payload()
    changed = copy.deepcopy(original)
    mutate(changed)

    assert question_set_content_digest(changed) != original["content_digest"]
    stale = _write(tmp_path, changed, redigest=False)
    with pytest.raises(QuestionSetError, match="content_digest_mismatch"):
        load_question_set(stale, clinician_review=_review(original["content_digest"]))
    redigested = _write(tmp_path, changed)
    with pytest.raises(QuestionSetError, match="clinician_review_mismatch"):
        load_question_set(
            redigested, clinician_review=_review(original["content_digest"])
        )


def test_a_review_recorded_in_the_file_loads_without_a_caller_record(
    tmp_path: Path,
) -> None:
    payload = _bundled_payload()
    payload["clinician_review"] = _review(payload["content_digest"]).to_dict()
    path = _write(tmp_path, payload)

    question_set = load_question_set(path)

    assert question_set.clinician_review.reviewed_digest == payload["content_digest"]
    # A second record for another digest is refused, not silently ignored.
    with pytest.raises(QuestionSetError, match="clinician_review_mismatch"):
        load_question_set(path, clinician_review=_review("sha256:" + "0" * 64))


@pytest.mark.parametrize(
    "review",
    [
        {"reviewed_digest": "sha256:abc", "review_ref": REVIEW_REF},
        {
            "reviewed_digest": "sha256:" + "0" * 64,
            "review_ref": "Dr Synthetic Person",
            "reviewed_on": "2026-12-31",
            "reviewer_role": "clinician",
        },
        {
            "reviewed_digest": "sha256:" + "0" * 64,
            "review_ref": REVIEW_REF,
            "reviewed_on": "2026-13-45",
            "reviewer_role": "clinician",
        },
        {
            "reviewed_digest": "sha256:" + "0" * 64,
            "review_ref": REVIEW_REF,
            "reviewed_on": "2026-12-31",
            "reviewer_role": "engineer",
        },
    ],
    ids=["missing-fields", "named-person", "bad-date", "not-clinician"],
)
def test_malformed_review_records_are_refused(review: dict[str, str]) -> None:
    with pytest.raises(QuestionSetError, match="invalid_clinician_review"):
        load_question_set(clinician_review=review)


def test_bundled_wording_passes_the_versioned_lint() -> None:
    terms = load_wording_terms()

    assert terms.terms_id == "openmed.decision_wording_terms"
    assert terms.version == "1.0.0"
    assert terms.digest.startswith("sha256:")
    assert lint_question_wording(reviewed_set().questions, terms=terms) == ()


def test_lint_fails_on_a_question_that_asks_whether_the_patient_has_a_condition() -> (
    None
):
    question = DecisionQuestion(
        question_id="hypertension",
        mode=DecisionMode.BOOLEAN_CHOICE,
        options=("yes", "no"),
        instructions="Does the patient have hypertension?",
    )

    findings = lint_question_wording([question])

    assert findings
    assert {item.category for item in findings} == {"diagnostic"}
    assert {item.field for item in findings} == {"instructions"}
    assert "does the patient have" in {item.term for item in findings}
    rendered = json.dumps([item.to_dict() for item in findings])
    assert "hypertension?" not in rendered


@pytest.mark.parametrize(
    ("options", "category"),
    [
        (("condition present", "condition absent"), "diagnostic"),
        (("start therapy", "no change"), "directive"),
        (("pressure above 140", "pressure below 140"), "digit"),
        (("Positive-for marker", "other"), "diagnostic"),
    ],
    ids=["condition", "directive", "value", "punctuated"],
)
def test_lint_rejects_findings_directives_and_values(
    tmp_path: Path, options: tuple[str, str], category: str
) -> None:
    question = DecisionQuestion(
        question_id="synthetic_check", mode=DecisionMode.FIXED_CHOICE, options=options
    )
    assert category in {item.category for item in lint_question_wording([question])}

    payload = _bundled_payload()
    payload["questions"].append(question.to_dict())
    path = _write(tmp_path, payload)
    digest = read_question_set_digest(path)
    with pytest.raises(QuestionSetError, match="wording_lint_failed"):
        load_question_set(path, clinician_review=_review(digest))


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (
            lambda p: p["intended_use"].__setitem__("regulatory_tier", "restricted"),
            "invalid_intended_use",
        ),
        (
            lambda p: p["intended_use"].__setitem__("excluded_uses", ["diagnosis"]),
            "invalid_intended_use",
        ),
        (
            lambda p: p["questions"][0].__setitem__("mode", "multi_label"),
            "invalid_question_set",
        ),
        (lambda p: p.__setitem__("questions", []), "invalid_question_set"),
        (lambda p: p.__setitem__("unexpected", True), "invalid_question_set"),
        (
            lambda p: p.__setitem__("decision_schema_version", "1.0.0"),
            "invalid_question_set",
        ),
    ],
    ids=["tier", "exclusions", "mode", "empty", "unknown-field", "schema-version"],
)
def test_malformed_sets_fail_closed(tmp_path: Path, mutate: Any, code: str) -> None:
    payload = _bundled_payload()
    mutate(payload)
    path = _write(tmp_path, payload)

    with pytest.raises(QuestionSetError) as excinfo:
        load_question_set(
            path, clinician_review=_review(read_question_set_digest(path))
        )
    assert excinfo.value.code == code


def test_unknown_sources_are_refused_without_echoing_them() -> None:
    for source in ("clinical_documentation_v9", "/nonexistent/synthetic.json", 7):
        with pytest.raises(QuestionSetError) as excinfo:
            load_question_set(source)
        assert excinfo.value.code == "question_set_unavailable"
        assert "nonexistent" not in str(excinfo.value)


class _SpyBackend:
    def __init__(self) -> None:
        self.inner = phrase_backend()
        self.identity = self.inner.identity
        self.calls = 0

    def score(self, request: Any) -> Any:
        self.calls += 1
        return self.inner.score(request)


def test_running_with_the_synthetic_default_profile_is_refused() -> None:
    backend = _SpyBackend()

    with pytest.raises(QuestionSetError) as excinfo:
        run_question_set(
            reviewed_set(),
            NOTE_SENTINEL,
            backend=backend,
            calibration_profile=DEFAULT_CALIBRATION_PROFILE,
        )
    assert excinfo.value.code == "default_calibration_refused"
    assert DEFAULT_CALIBRATION_PROFILE.calibration_id == DEFAULT_CALIBRATION_ID
    assert backend.calls == 0


def test_a_profile_qualified_on_another_digest_is_refused(tmp_path: Path) -> None:
    question_set = reviewed_set()
    profile = qualified_profile(tmp_path, question_set)
    other = DecisionCalibrationProfile(
        **{**profile.to_dict(), "in_domain_digest": "sha256:" + "1" * 64}
    )
    unqualified = DecisionCalibrationProfile(
        **{**profile.to_dict(), "method": "development_max_coverage"}
    )
    backend = _SpyBackend()

    for candidate in (other, unqualified, None):
        with pytest.raises(QuestionSetError) as excinfo:
            run_question_set(
                question_set,
                NOTE_SENTINEL,
                backend=backend,
                calibration_profile=candidate,
            )
        assert excinfo.value.code == "calibration_not_qualified_for_set"
    assert backend.calls == 0


def test_answered_questions_become_guarded_suggestions_and_abstentions_none(
    tmp_path: Path,
) -> None:
    question_set = reviewed_set()
    profile = qualified_profile(tmp_path, question_set)
    assert profile.in_domain_digest == question_set.content_digest
    assert profile.method == QUESTION_SET_CALIBRATION_METHOD
    answers = {
        "allergy_list": "no known allergies documented",
        "medication_list": "medication list documented",
        "smoking_status": "smoking status not stated",
        "reason_for_visit": "reason for visit stated",
        "follow_up_plan": "follow-up plan stated",
    }
    note = synthetic_note(question_set, answers)

    result = run_question_set(
        question_set, note, backend=phrase_backend(), calibration_profile=profile
    )
    checks = documentation_checks(
        result,
        source_span={"start": 0, "end": len(note), "text": note},
        question_set=question_set,
    )

    states = {item.question_id: item.state for item in result.questions}
    assert states["alcohol_use"] is DecisionState.ABSTAINED
    assert states["vital_signs"] is DecisionState.ABSTAINED
    assert len(checks.suggestions) == len(answers)
    for suggestion in checks.suggestions:
        assert isinstance(suggestion, GuardedSuggestion)
        assert suggestion.disclaimer == CLINICAL_DECISION_SUPPORT_DISCLAIMER
        assert suggestion.autonomous_decision is False
        assert suggestion.requires_clinician_review is True
        assert [span.to_dict() for span in suggestion.source_spans] == [
            {"start": 0, "end": len(note), "label": "question_set_input", "text": None}
        ]
        question_id = suggestion.suggestion["question_id"]
        assert suggestion.suggestion["documentation_state"] == answers[question_id]
        assert suggestion.provenance["set_digest"] == question_set.content_digest
    assert [item["question_id"] for item in checks.needs_review] == [
        "alcohol_use",
        "vital_signs",
    ]
    assert {item["state"] for item in checks.needs_review} == {"abstained"}
    rendered = json.dumps(checks.to_dict())
    assert NOTE_SENTINEL not in rendered
    assert checks.to_dict()["autonomous_action"] is False


def test_failed_questions_are_listed_for_review(tmp_path: Path) -> None:
    question_set = reviewed_set()
    profile = qualified_profile(tmp_path, question_set)

    def broken(text: str, options: tuple[str, ...], mode: DecisionMode):
        raise RuntimeError("synthetic backend outage")

    backend = EncoderDecisionBackend(
        backend_id="synthetic.broken.v1",
        model_id="synthetic/broken",
        revision="0.0.0",
        license_id="Apache-2.0",
        scorer=broken,
    )
    result = run_question_set(
        question_set, NOTE_SENTINEL, backend=backend, calibration_profile=profile
    )
    checks = documentation_checks(result, source_span={"start": 0, "end": 5})

    assert checks.suggestions == ()
    assert [item["question_id"] for item in checks.needs_review] == list(
        question_set.question_ids
    )


def test_documentation_checks_accept_only_matching_question_set_results(
    tmp_path: Path,
) -> None:
    question_set = reviewed_set()
    full = decide(
        question_set.build_request(
            NOTE_SENTINEL, calibration_id=DEFAULT_CALIBRATION_ID
        ),
        backend=phrase_backend(),
    )
    single = decide(
        DecisionRequest(
            mode=DecisionMode.FIXED_CHOICE,
            input_text=NOTE_SENTINEL,
            options=("allergy list documented", "allergy list not documented"),
        ),
        backend=phrase_backend(),
    )
    for candidate in (object(), single):
        with pytest.raises(QuestionSetError, match="invalid_result"):
            documentation_checks(candidate, source_span={"start": 0, "end": 1})

    payload = _bundled_payload()
    payload["questions"] = payload["questions"][:6]
    path = _write(tmp_path, payload)
    smaller = load_question_set(
        path, clinician_review=_review(read_question_set_digest(path))
    )
    with pytest.raises(QuestionSetError, match="result_set_mismatch"):
        documentation_checks(
            full, source_span={"start": 0, "end": 1}, question_set=smaller
        )


def test_no_calibration_profile_ships_with_the_question_sets() -> None:
    directory = files("openmed.structured").joinpath("data", "question_sets")
    names = sorted(item.name for item in directory.iterdir() if item.is_file())

    assert names == ["clinical_documentation_v1.json", "wording_terms_v1.json"]
    for name in names:
        text = directory.joinpath(name).read_text(encoding="utf-8")
        assert "minimum_confidence" not in text
        assert not re.search(r"calibration_id", text)

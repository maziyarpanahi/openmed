"""Versioned, clinician-reviewed question sets for fixed-option decision backends.

A question set is a data file holding a schema 1.1 ``question_set`` definition:
named ``fixed_choice`` questions whose options describe documentation state
only, an intended-use record, a content digest and a recorded clinician review
of exactly that digest. The bundled ``clinical_documentation_v1`` set asks
whether a note documents items such as the allergy list, smoking status and a
follow-up plan. It never asks about a finding, diagnosis or value.

Rules enforced here:

- A set loads only when its recorded clinician review covers its content
  digest, and only when its wording passes the versioned diagnostic and
  directive term lint.
- A set runs only with a calibration profile qualified against its content
  digest (see :func:`openmed.eval.decision_qualification.qualify_decision_backend`
  with ``question_set=``). The synthetic default profile is refused.
- :func:`documentation_checks` wraps each answered question in a
  :class:`~openmed.clinical.decision_support.GuardedSuggestion` and lists every
  other question for review. It never edits a note, files a query or triggers
  an order, and no calibration profile ships with a set.

Errors carry fixed codes only. Nothing here reads the network.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any, Final

from openmed.core.intended_use import IntendedUse, IntendedUseError, RegulatoryTier
from openmed.core.portable_bundle_calibration import questions_scope_digest

from .decision import (
    DEFAULT_CALIBRATION_ID,
    DecisionAccessPolicy,
    DecisionBackend,
    DecisionCalibrationProfile,
    DecisionError,
    DecisionMode,
    DecisionQuestion,
    DecisionRequest,
    DecisionResult,
    DecisionState,
    decide,
)

QUESTION_SET_FORMAT: Final = "openmed.decision_question_set"
QUESTION_SET_FORMAT_VERSION: Final = "1.0.0"
QUESTION_SET_DECISION_SCHEMA_VERSION: Final = "1.1.0"
QUESTION_SET_CALIBRATION_METHOD: Final = "question_set_development_max_coverage"
CLINICAL_DOCUMENTATION_SET: Final = "clinical_documentation_v1"
BUNDLED_QUESTION_SETS: Final = (CLINICAL_DOCUMENTATION_SET,)
WORDING_TERMS_FORMAT: Final = "openmed.decision_wording_terms"
WORDING_TERMS_FILE: Final = "wording_terms_v1.json"
MAX_QUESTION_SET_BYTES: Final = 256 * 1024
QUESTION_SET_MODES: Final = (DecisionMode.FIXED_CHOICE, DecisionMode.BOOLEAN_CHOICE)
_REQUIRED_EXCLUDED_USES: Final = frozenset(
    {"autonomous_action", "diagnosis", "treatment_selection"}
)
_SET_FIELDS: Final = frozenset(
    {
        "format",
        "format_version",
        "set_id",
        "version",
        "title",
        "decision_schema_version",
        "intended_use",
        "questions",
        "content_digest",
        "clinician_review",
    }
)
_UNDIGESTED_FIELDS: Final = frozenset({"content_digest", "clinician_review"})
_REVIEW_FIELDS: Final = frozenset(
    {"reviewed_digest", "review_ref", "reviewed_on", "reviewer_role"}
)
_SET_ID_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+$")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_REVIEW_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TITLE_RE = re.compile(r"^[A-Za-z][A-Za-z ,'-]{0,119}$")
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


class QuestionSetError(DecisionError):
    """A question set was refused.

    Attributes:
        code: Fixed, value-free reason code.
    """

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ClinicianReviewRecord:
    """A recorded clinician review of one exact question-set digest.

    Attributes:
        reviewed_digest: Content digest the clinician reviewed.
        review_ref: Opaque reference to the review in the reviewer's own
            records. It must not name a person.
        reviewed_on: ISO date of the review.
        reviewer_role: Always ``clinician``.
    """

    reviewed_digest: str
    review_ref: str
    reviewed_on: str
    reviewer_role: str = "clinician"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.reviewed_digest, str)
            or _DIGEST_RE.fullmatch(self.reviewed_digest) is None
        ):
            raise QuestionSetError("invalid_clinician_review")
        if (
            not isinstance(self.review_ref, str)
            or _REVIEW_REF_RE.fullmatch(self.review_ref) is None
        ):
            raise QuestionSetError("invalid_clinician_review")
        if not isinstance(self.reviewed_on, str) or not _DATE_RE.fullmatch(
            self.reviewed_on
        ):
            raise QuestionSetError("invalid_clinician_review")
        try:
            _dt.date.fromisoformat(self.reviewed_on)
        except ValueError:
            raise QuestionSetError("invalid_clinician_review") from None
        if self.reviewer_role != "clinician":
            raise QuestionSetError("invalid_clinician_review")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ClinicianReviewRecord":
        """Parse a strict review mapping.

        Args:
            payload: Mapping with ``reviewed_digest``, ``review_ref``,
                ``reviewed_on`` and ``reviewer_role``.

        Returns:
            The validated record.

        Raises:
            QuestionSetError: ``invalid_clinician_review`` for any other shape.
        """

        if not isinstance(payload, Mapping) or set(payload) != _REVIEW_FIELDS:
            raise QuestionSetError("invalid_clinician_review")
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, str]:
        """Return the record as a plain mapping."""

        return {
            "reviewed_digest": self.reviewed_digest,
            "review_ref": self.review_ref,
            "reviewed_on": self.reviewed_on,
            "reviewer_role": self.reviewer_role,
        }


@dataclass(frozen=True)
class WordingTerms:
    """Versioned diagnostic and directive terms question wording must avoid.

    Attributes:
        terms_id: Identifier of the term list.
        version: Semantic version of the term list.
        diagnostic_terms: Words and phrases that name or ask about a finding.
        directive_terms: Words and phrases that direct a clinical action.
        forbid_digits: Whether wording may not contain digits (values).
        digest: SHA-256 digest of the canonical term list.
    """

    terms_id: str
    version: str
    diagnostic_terms: tuple[str, ...] = field(repr=False)
    directive_terms: tuple[str, ...] = field(repr=False)
    forbid_digits: bool = True
    digest: str = ""


@dataclass(frozen=True)
class WordingFinding:
    """One lint finding: where a forbidden term appeared, never the wording.

    Attributes:
        question_id: Question the finding belongs to.
        field: ``question_id``, ``options``, ``option_descriptions`` or
            ``instructions``.
        index: Position within ``options`` or ``option_descriptions``.
        category: ``diagnostic``, ``directive`` or ``digit``.
        term: The matched entry from the term list (``None`` for digits).
    """

    question_id: str
    field: str
    index: int | None
    category: str
    term: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return the finding as a plain mapping."""

        return {
            "question_id": self.question_id,
            "field": self.field,
            "index": self.index,
            "category": self.category,
            "term": self.term,
        }


@dataclass(frozen=True)
class DecisionQuestionSet:
    """A loaded, reviewed and linted question set.

    Attributes:
        set_id: Stable identifier, for example ``openmed.clinical_documentation``.
        version: Semantic version of the set.
        title: Short human-readable title.
        content_digest: SHA-256 digest of every field except the digest and
            the review record.
        intended_use: The set's intended-use declaration.
        questions: Schema 1.1 questions in scoring order.
        clinician_review: The review that covers ``content_digest``.
        wording_terms_digest: Digest of the term list the set passed.
    """

    set_id: str
    version: str
    title: str
    content_digest: str
    intended_use: IntendedUse = field(repr=False)
    questions: tuple[DecisionQuestion, ...] = field(repr=False)
    clinician_review: ClinicianReviewRecord = field(repr=False)
    wording_terms_digest: str = field(repr=False, default="")

    @property
    def question_ids(self) -> tuple[str, ...]:
        """Return question identifiers in scoring order."""

        return tuple(item.question_id for item in self.questions)

    @property
    def questions_scope_digest(self) -> str:
        """Return the ``questions`` scope digest used by signed bundles."""

        return questions_scope_digest([item.to_dict() for item in self.questions])

    def build_request(
        self,
        input_text: str,
        *,
        calibration_id: str,
        namespace: str = "default",
        purpose: str = "care_review",
        timeout_ms: int = 5000,
    ) -> DecisionRequest:
        """Build the schema 1.1 ``question_set`` request for one input.

        Args:
            input_text: Note text to check. It is never stored.
            calibration_id: Calibration profile identifier.
            namespace: Access-policy namespace.
            purpose: Access-policy purpose.
            timeout_ms: Backend budget for the whole set.

        Returns:
            A validated decision request.
        """

        return DecisionRequest(
            mode=DecisionMode.QUESTION_SET,
            input_text=input_text,
            namespace=namespace,
            purpose=purpose,
            calibration_id=calibration_id,
            timeout_ms=timeout_ms,
            schema_version=QUESTION_SET_DECISION_SCHEMA_VERSION,
            questions=self.questions,
        )

    def safe_metadata(self) -> dict[str, Any]:
        """Return identifiers, counts and digests only."""

        return {
            "set_id": self.set_id,
            "version": self.version,
            "content_digest": self.content_digest,
            "questions_scope_digest": self.questions_scope_digest,
            "question_count": len(self.questions),
            "question_ids": list(self.question_ids),
            "intended_use_digest": self.intended_use.digest(),
            "regulatory_tier": self.intended_use.regulatory_tier.value,
            "clinician_review_ref": self.clinician_review.review_ref,
            "wording_terms_digest": self.wording_terms_digest,
        }


@dataclass(frozen=True)
class DocumentationChecks:
    """Guarded answers and the questions a reviewer must look at.

    Attributes:
        suggestions: One guarded suggestion per answered question.
        needs_review: ``question_id``, ``state`` and ``code`` for every
            question that abstained, failed or was not answered.
        autonomous_action: Always ``False``.
    """

    suggestions: tuple[Any, ...]
    needs_review: tuple[Mapping[str, Any], ...]
    autonomous_action: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the checks as plain JSON-ready values."""

        return {
            "suggestions": [item.to_dict() for item in self.suggestions],
            "needs_review": [dict(item) for item in self.needs_review],
            "autonomous_action": self.autonomous_action,
        }


def load_wording_terms(path: str | Path | None = None) -> WordingTerms:
    """Load the versioned diagnostic and directive term list.

    Args:
        path: Term-list file; the bundled ``wording_terms_v1.json`` when
            ``None``.

    Returns:
        The validated term list.

    Raises:
        QuestionSetError: ``invalid_wording_terms`` for a malformed list.
    """

    payload = _read_json(path, WORDING_TERMS_FILE, code="invalid_wording_terms")
    expected = {
        "format",
        "terms_id",
        "version",
        "forbid_digits",
        "diagnostic_terms",
        "directive_terms",
    }
    if (
        set(payload) != expected
        or payload["format"] != WORDING_TERMS_FORMAT
        or not isinstance(payload["terms_id"], str)
        or _SET_ID_RE.fullmatch(payload["terms_id"]) is None
        or not isinstance(payload["version"], str)
        or _VERSION_RE.fullmatch(payload["version"]) is None
        or type(payload["forbid_digits"]) is not bool
    ):
        raise QuestionSetError("invalid_wording_terms")
    lists = []
    for name in ("diagnostic_terms", "directive_terms"):
        terms = payload[name]
        if (
            not isinstance(terms, list)
            or not terms
            or not all(isinstance(item, str) and item.strip() for item in terms)
        ):
            raise QuestionSetError("invalid_wording_terms")
        normalized = tuple(" ".join(_words(item)) for item in terms)
        if any(not item for item in normalized) or len(set(normalized)) != len(
            normalized
        ):
            raise QuestionSetError("invalid_wording_terms")
        lists.append(normalized)
    return WordingTerms(
        terms_id=payload["terms_id"],
        version=payload["version"],
        diagnostic_terms=lists[0],
        directive_terms=lists[1],
        forbid_digits=payload["forbid_digits"],
        digest=_digest(payload),
    )


def lint_question_wording(
    questions: Sequence[DecisionQuestion],
    *,
    terms: WordingTerms | None = None,
) -> tuple[WordingFinding, ...]:
    """Find diagnostic, directive or numeric wording in question definitions.

    Words are compared after Unicode normalization and case folding, on whole
    word boundaries; underscores, hyphens and punctuation separate words.

    Args:
        questions: Questions to lint.
        terms: Term list; the bundled list when ``None``.

    Returns:
        Findings in question order. An empty tuple means the wording passed.
    """

    terms = terms or load_wording_terms()
    findings: list[WordingFinding] = []
    for question in questions:
        if not isinstance(question, DecisionQuestion):
            raise TypeError("questions must be DecisionQuestion values")
        parts: list[tuple[str, int | None, str]] = [
            ("question_id", None, question.question_id)
        ]
        parts.extend(
            ("options", index, option) for index, option in enumerate(question.options)
        )
        parts.extend(
            ("option_descriptions", index, description)
            for index, description in enumerate(question.option_descriptions or ())
            if description is not None
        )
        if question.instructions is not None:
            parts.append(("instructions", None, question.instructions))
        for name, index, text in parts:
            words = f" {' '.join(_words(text))} "
            for category, entries in (
                ("diagnostic", terms.diagnostic_terms),
                ("directive", terms.directive_terms),
            ):
                for term in entries:
                    if f" {term} " in words:
                        findings.append(
                            WordingFinding(
                                question.question_id, name, index, category, term
                            )
                        )
            if terms.forbid_digits and any(char.isdigit() for char in text):
                findings.append(
                    WordingFinding(question.question_id, name, index, "digit", None)
                )
    return tuple(findings)


def question_set_content_digest(payload: Mapping[str, Any]) -> str:
    """Return the content digest a clinician review must cover.

    The digest covers every field of the set file except ``content_digest``
    and ``clinician_review``, so any wording, option, intended-use or version
    change produces a new digest.

    Args:
        payload: Parsed question-set file.

    Returns:
        ``sha256:`` digest of the canonical JSON.
    """

    if not isinstance(payload, Mapping):
        raise QuestionSetError("invalid_question_set")
    return _digest(
        {key: value for key, value in payload.items() if key not in _UNDIGESTED_FIELDS}
    )


def load_question_set(
    source: str | Path = CLINICAL_DOCUMENTATION_SET,
    *,
    clinician_review: ClinicianReviewRecord | Mapping[str, Any] | None = None,
    terms: WordingTerms | None = None,
) -> DecisionQuestionSet:
    """Load a question set offline and verify its review, digest and wording.

    Args:
        source: A bundled set name such as ``clinical_documentation_v1``, or
            the path of a set file.
        clinician_review: A review record kept outside the file, for example
            by the deploying site. Used when the file records none; when both
            exist, both must cover the computed digest.
        terms: Wording term list; the bundled list when ``None``.

    Returns:
        The loaded set.

    Raises:
        QuestionSetError: ``question_set_unavailable``,
            ``invalid_question_set``, ``content_digest_mismatch``,
            ``invalid_intended_use``, ``invalid_clinician_review``,
            ``clinician_review_missing``, ``clinician_review_mismatch`` or
            ``wording_lint_failed``.
    """

    if isinstance(source, str) and source in BUNDLED_QUESTION_SETS:
        payload = _read_json(None, f"{source}.json", code="question_set_unavailable")
    elif isinstance(source, (str, Path)) and (
        isinstance(source, Path) or source.endswith(".json")
    ):
        payload = _read_json(Path(source), None, code="question_set_unavailable")
    else:
        raise QuestionSetError("question_set_unavailable")
    if (
        set(payload) != _SET_FIELDS
        or payload["format"] != QUESTION_SET_FORMAT
        or payload["format_version"] != QUESTION_SET_FORMAT_VERSION
        or payload["decision_schema_version"] != QUESTION_SET_DECISION_SCHEMA_VERSION
        or not isinstance(payload["set_id"], str)
        or _SET_ID_RE.fullmatch(payload["set_id"]) is None
        or not isinstance(payload["version"], str)
        or _VERSION_RE.fullmatch(payload["version"]) is None
        or not isinstance(payload["title"], str)
        or _TITLE_RE.fullmatch(payload["title"]) is None
        or not isinstance(payload["content_digest"], str)
    ):
        raise QuestionSetError("invalid_question_set")
    digest = question_set_content_digest(payload)
    if payload["content_digest"] != digest:
        raise QuestionSetError("content_digest_mismatch")
    intended_use = _intended_use(payload["intended_use"])
    questions = _questions(payload["questions"])
    reviews = []
    if payload["clinician_review"] is not None:
        reviews.append(ClinicianReviewRecord.from_dict(payload["clinician_review"]))
    if clinician_review is not None:
        reviews.append(
            clinician_review
            if isinstance(clinician_review, ClinicianReviewRecord)
            else ClinicianReviewRecord.from_dict(clinician_review)
        )
    if not reviews:
        raise QuestionSetError("clinician_review_missing")
    if any(review.reviewed_digest != digest for review in reviews):
        raise QuestionSetError("clinician_review_mismatch")
    terms = terms or load_wording_terms()
    if lint_question_wording(questions, terms=terms):
        raise QuestionSetError("wording_lint_failed")
    return DecisionQuestionSet(
        set_id=payload["set_id"],
        version=payload["version"],
        title=payload["title"],
        content_digest=digest,
        intended_use=intended_use,
        questions=questions,
        clinician_review=reviews[0],
        wording_terms_digest=terms.digest,
    )


def read_question_set_digest(
    source: str | Path = CLINICAL_DOCUMENTATION_SET,
) -> str:
    """Return the content digest of a set file without loading it.

    Reviewers use this to record which exact definition they reviewed. It
    does not check the review, the intended use or the wording.

    Args:
        source: A bundled set name or the path of a set file.

    Returns:
        The computed ``sha256:`` content digest.
    """

    if isinstance(source, str) and source in BUNDLED_QUESTION_SETS:
        payload = _read_json(None, f"{source}.json", code="question_set_unavailable")
    else:
        payload = _read_json(Path(source), None, code="question_set_unavailable")
    return question_set_content_digest(payload)


def require_set_calibration(
    question_set: DecisionQuestionSet,
    profile: Any,
) -> DecisionCalibrationProfile:
    """Check that a calibration profile was qualified for this exact set.

    A set-qualified profile records the set's content digest as its
    ``in_domain_digest`` and uses
    :data:`QUESTION_SET_CALIBRATION_METHOD`.

    Args:
        question_set: The loaded set.
        profile: Candidate calibration profile.

    Returns:
        The profile, unchanged.

    Raises:
        QuestionSetError: ``default_calibration_refused`` for the synthetic
            default profile, ``calibration_not_qualified_for_set`` for any
            profile qualified on another digest or by another method.
    """

    if not isinstance(question_set, DecisionQuestionSet):
        raise TypeError("question_set must be a DecisionQuestionSet")
    if not isinstance(profile, DecisionCalibrationProfile):
        raise QuestionSetError("calibration_not_qualified_for_set")
    if profile.calibration_id == DEFAULT_CALIBRATION_ID:
        raise QuestionSetError("default_calibration_refused")
    if (
        profile.in_domain_digest != question_set.content_digest
        or profile.method != QUESTION_SET_CALIBRATION_METHOD
    ):
        raise QuestionSetError("calibration_not_qualified_for_set")
    return profile


def run_question_set(
    question_set: DecisionQuestionSet,
    input_text: str,
    *,
    backend: DecisionBackend,
    calibration_profile: DecisionCalibrationProfile,
    policy: DecisionAccessPolicy | None = None,
    namespace: str = "default",
    purpose: str = "care_review",
    timeout_ms: int = 5000,
) -> DecisionResult:
    """Score a set with a profile qualified on its digest.

    Args:
        question_set: The loaded set.
        input_text: Note text to check. It is never stored.
        backend: Explicit local decision backend.
        calibration_profile: Profile from a question-set qualification of
            this set's digest.
        policy: Access policy for :func:`decide`.
        namespace: Access-policy namespace.
        purpose: Access-policy purpose.
        timeout_ms: Backend budget for the whole set.

    Returns:
        The question-set decision result. Every question keeps its own state.

    Raises:
        QuestionSetError: From :func:`require_set_calibration`.
    """

    profile = require_set_calibration(question_set, calibration_profile)
    request = question_set.build_request(
        input_text,
        calibration_id=profile.calibration_id,
        namespace=namespace,
        purpose=purpose,
        timeout_ms=timeout_ms,
    )
    return decide(
        request,
        backend=backend,
        policy=policy,
        calibration_profiles={profile.calibration_id: profile},
    )


def documentation_checks(
    result: DecisionResult,
    *,
    source_span: Any,
    question_set: DecisionQuestionSet | None = None,
) -> DocumentationChecks:
    """Wrap answered questions as guarded suggestions; list the rest for review.

    Each successful question becomes a
    :class:`~openmed.clinical.decision_support.GuardedSuggestion` built by
    :func:`~openmed.clinical.decision_support.build_guarded_suggestion`. It
    carries the mandatory disclaimer, ``autonomous_decision`` false, the
    question's confidence and ``source_span`` reduced to its offsets.
    Abstained, failed and other questions produce no suggestion; they are
    listed in ``needs_review``. Nothing edits a note, files a query or
    triggers an order.

    Args:
        result: A ``question_set`` decision result.
        source_span: Offsets of the note text the set was run over, as a
            ``SourceSpan``, a mapping or any object with ``start`` and
            ``end``. Any excerpt it carries is dropped.
        question_set: When given, the result must cover exactly its
            questions, and suggestions record its identifier and digest.

    Returns:
        The guarded suggestions and the questions left for review.

    Raises:
        QuestionSetError: ``invalid_result`` for a result that is not a
            question set, or ``result_set_mismatch`` when it does not match
            ``question_set``.
    """

    from openmed.clinical.decision_support import SourceSpan, build_guarded_suggestion

    if not isinstance(result, DecisionResult) or (
        result.mode is not DecisionMode.QUESTION_SET
    ):
        raise QuestionSetError("invalid_result")
    span = SourceSpan.from_obj(source_span)
    span = SourceSpan(start=span.start, end=span.end, label="question_set_input")
    if question_set is not None:
        if not isinstance(question_set, DecisionQuestionSet):
            raise TypeError("question_set must be a DecisionQuestionSet")
        if tuple(item.question_id for item in result.questions) != (
            question_set.question_ids
        ):
            raise QuestionSetError("result_set_mismatch")
    provenance: dict[str, Any] = {
        "producer": "openmed.structured.decision_question_sets",
        "backend_id": result.backend.get("backend_id"),
        "calibration_id": result.calibration.get("calibration_id"),
    }
    if question_set is not None:
        provenance.update(
            set_id=question_set.set_id,
            set_version=question_set.version,
            set_digest=question_set.content_digest,
        )
    suggestions = []
    needs_review = []
    for item in result.questions:
        if item.state is DecisionState.SUCCESS and item.choice is not None:
            suggestions.append(
                build_guarded_suggestion(
                    {
                        "question_id": item.question_id,
                        "documentation_state": item.choice,
                    },
                    [span],
                    float(item.confidence if item.confidence is not None else 0.0),
                    provenance=provenance,
                )
            )
        else:
            needs_review.append(
                {
                    "question_id": item.question_id,
                    "state": item.state.value,
                    "code": item.code,
                }
            )
    return DocumentationChecks(
        suggestions=tuple(suggestions), needs_review=tuple(needs_review)
    )


def _intended_use(payload: Any) -> IntendedUse:
    try:
        intended_use = IntendedUse.from_dict(payload)
    except (IntendedUseError, TypeError):
        raise QuestionSetError("invalid_intended_use") from None
    if (
        intended_use.regulatory_tier is not RegulatoryTier.ASSISTIVE_REVIEW
        or not _REQUIRED_EXCLUDED_USES <= set(intended_use.excluded_uses)
        or intended_use.human_oversight != "clinician_review"
    ):
        raise QuestionSetError("invalid_intended_use")
    return intended_use


def _questions(payload: Any) -> tuple[DecisionQuestion, ...]:
    if not isinstance(payload, list) or not payload:
        raise QuestionSetError("invalid_question_set")
    try:
        questions = tuple(DecisionQuestion.from_dict(item) for item in payload)
        # Validate the whole set against the schema 1.1 request contract.
        DecisionRequest(
            mode=DecisionMode.QUESTION_SET,
            input_text="question set validation",
            schema_version=QUESTION_SET_DECISION_SCHEMA_VERSION,
            questions=questions,
        )
    except (DecisionError, TypeError, ValueError):
        raise QuestionSetError("invalid_question_set") from None
    if any(item.mode not in QUESTION_SET_MODES for item in questions):
        raise QuestionSetError("invalid_question_set")
    return questions


def _read_json(path: Path | None, bundled: str | None, *, code: str) -> dict:
    try:
        if path is None:
            resource = files("openmed.structured").joinpath(
                "data", "question_sets", str(bundled)
            )
            data = resource.read_bytes()
        else:
            with path.open("rb") as handle:
                data = handle.read(MAX_QUESTION_SET_BYTES + 1)
    except (OSError, TypeError, ValueError):
        raise QuestionSetError(code) from None
    if len(data) > MAX_QUESTION_SET_BYTES:
        raise QuestionSetError(code)
    try:
        payload = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_keys)
    except (UnicodeDecodeError, ValueError):
        raise QuestionSetError(code) from None
    if type(payload) is not dict:
        raise QuestionSetError(code)
    return payload


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError("duplicate key")
        payload[key] = value
    return payload


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(unicodedata.normalize("NFKC", text).casefold())


def _digest(value: Any) -> str:
    canonical = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


__all__ = [
    "BUNDLED_QUESTION_SETS",
    "CLINICAL_DOCUMENTATION_SET",
    "MAX_QUESTION_SET_BYTES",
    "QUESTION_SET_CALIBRATION_METHOD",
    "QUESTION_SET_DECISION_SCHEMA_VERSION",
    "QUESTION_SET_FORMAT",
    "QUESTION_SET_FORMAT_VERSION",
    "QUESTION_SET_MODES",
    "WORDING_TERMS_FORMAT",
    "ClinicianReviewRecord",
    "DecisionQuestionSet",
    "DocumentationChecks",
    "QuestionSetError",
    "WordingFinding",
    "WordingTerms",
    "documentation_checks",
    "lint_question_wording",
    "load_question_set",
    "load_wording_terms",
    "question_set_content_digest",
    "read_question_set_digest",
    "require_set_calibration",
    "run_question_set",
]

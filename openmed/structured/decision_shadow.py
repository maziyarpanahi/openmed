"""Shadow a challenger decision backend beside the serving champion.

:class:`ShadowDecisionRunner` decides every request with the champion backend
and returns that result unchanged. On the same request it also scores a
challenger backend, inside its own timeout and on its own thread, and records a
value-free paired outcome: both states and codes, chosen option indices,
calibrated scores, the confidence delta, agreement and both backend
identities. Records never carry the input, option or level text, instructions
or descriptions; questions are named by their identifier and a definition
digest, and the request by a keyed digest.

Challenger errors, timeouts and latency never change the champion's response.
A challenger that raises, returns a malformed output or overruns its budget is
recorded with a controlled failure code. Shadowing is evidence for a later
offline comparison only: it never promotes a backend and never triggers a
clinical action.
"""

from __future__ import annotations

import contextvars
import hashlib
import hmac
import json
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final

from .decision import (
    DEFAULT_QUESTION_ID,
    MAX_TIMEOUT_MS,
    MIN_TIMEOUT_MS,
    DecisionAccessPolicy,
    DecisionBackend,
    DecisionCalibrationProfile,
    DecisionError,
    DecisionMode,
    DecisionQuestion,
    DecisionQuestionResult,
    DecisionRequest,
    DecisionResult,
    DecisionState,
    decide,
)

DECISION_SHADOW_SCHEMA_VERSION: Final = "1.0.0"
DECISION_SHADOW_RECORD_TYPE: Final = "openmed.decision_shadow_pair"
DEFAULT_SCALAR_TOLERANCE: Final = 0.05
MAX_IN_FLIGHT_CHALLENGERS: Final = 64
SHADOW_TIMEOUT_CODE: Final = "shadow_timeout"
SHADOW_ERROR_CODE: Final = "shadow_error"
SHADOW_BUSY_CODE: Final = "shadow_busy"
_REQUEST_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_MIN_DIGEST_KEY_BYTES: Final = 16
_UNSET: Final = object()


class DecisionShadowOutcome(str, Enum):
    """How the challenger side of one shadowed request ended.

    ``compared`` means the challenger returned a result that is not a backend
    failure, so agreement is defined. Every other outcome carries a controlled
    failure code and no agreement.
    """

    COMPARED = "compared"
    CHALLENGER_FAILED = "challenger_failed"
    CHALLENGER_TIMEOUT = "challenger_timeout"
    CHALLENGER_ERROR = "challenger_error"
    CHALLENGER_BUSY = "challenger_busy"


_COUNTER_NAMES: Final = (
    "shadowed",
    "agreed",
    "disagreed",
    DecisionShadowOutcome.CHALLENGER_FAILED.value,
    DecisionShadowOutcome.CHALLENGER_TIMEOUT.value,
    DecisionShadowOutcome.CHALLENGER_ERROR.value,
    DecisionShadowOutcome.CHALLENGER_BUSY.value,
    "sink_errors",
)


@dataclass(frozen=True, slots=True)
class DecisionShadowSide:
    """One backend's value-free outcome for one question.

    Attributes:
        state: Calibrated decision state.
        code: Controlled code for a non-success state.
        chosen_indices: Indices of the chosen options, in result order.
        ranking_indices: Indices of every option, best first.
        option_scores: Calibrated option scores, in option order.
        level_scores: Level scores of a levelled ``scalar_score`` question.
        confidence: Reported confidence.
        margin: Reported margin between the top two options.
        scalar_score: Reported scalar score.
        expected_level: Reported expected level index.
    """

    state: DecisionState
    code: str | None
    chosen_indices: tuple[int, ...] = ()
    ranking_indices: tuple[int, ...] = ()
    option_scores: tuple[float, ...] = ()
    level_scores: tuple[float, ...] = ()
    confidence: float | None = None
    margin: float | None = None
    scalar_score: float | None = None
    expected_level: float | None = None

    @classmethod
    def from_question_result(
        cls,
        result: DecisionQuestionResult,
        question: DecisionQuestion,
    ) -> "DecisionShadowSide":
        """Project a question result onto option indices.

        Args:
            result: The calibrated result for ``question``.
            question: The question definition whose options were scored.

        Returns:
            The side with option text replaced by option indices.

        Raises:
            DecisionError: If a choice is not one of the question's options.
        """

        positions = {option: index for index, option in enumerate(question.options)}
        try:
            chosen = tuple(positions[item] for item in result.choices)
            ranking = tuple(positions[item] for item in result.ranking)
        except KeyError:
            raise DecisionError("shadow choice is not a declared option") from None
        return cls(
            state=result.state,
            code=result.code,
            chosen_indices=chosen,
            ranking_indices=ranking,
            option_scores=tuple(float(item["score"]) for item in result.option_scores),
            level_scores=tuple(float(item["score"]) for item in result.level_scores),
            confidence=result.confidence,
            margin=result.margin,
            scalar_score=result.scalar_score,
            expected_level=result.expected_level,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the side as plain JSON-ready values."""

        return {
            "state": self.state.value,
            "code": self.code,
            "chosen_indices": list(self.chosen_indices),
            "ranking_indices": list(self.ranking_indices),
            "option_scores": list(self.option_scores),
            "level_scores": list(self.level_scores),
            "confidence": self.confidence,
            "margin": self.margin,
            "scalar_score": self.scalar_score,
            "expected_level": self.expected_level,
        }


@dataclass(frozen=True, slots=True)
class DecisionShadowQuestion:
    """Paired champion and challenger outcome for one question.

    Attributes:
        question_id: Question identifier from the request.
        mode: Question decision mode.
        definition_digest: Digest of the question definition, as in
            :meth:`DecisionQuestion.safe_metadata`.
        option_count: Number of declared options.
        level_count: Number of declared levels.
        champion: The champion's side.
        challenger: The challenger's side, or ``None`` when it produced no
            result.
        agreement: Whether both sides reached the same state and selection;
            ``None`` without a challenger result.
        confidence_delta: Challenger confidence minus champion confidence when
            both report one.
    """

    question_id: str
    mode: DecisionMode
    definition_digest: str
    option_count: int
    level_count: int
    champion: DecisionShadowSide
    challenger: DecisionShadowSide | None
    agreement: bool | None
    confidence_delta: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return the paired question as plain JSON-ready values."""

        return {
            "question_id": self.question_id,
            "mode": self.mode.value,
            "definition_digest": self.definition_digest,
            "option_count": self.option_count,
            "level_count": self.level_count,
            "champion": self.champion.to_dict(),
            "challenger": (
                None if self.challenger is None else self.challenger.to_dict()
            ),
            "agreement": self.agreement,
            "confidence_delta": self.confidence_delta,
        }


@dataclass(frozen=True, slots=True)
class DecisionShadowRecord:
    """Value-free paired outcome for one shadowed request.

    Attributes:
        pair_id: Random identifier of this pair.
        request_ref: Optional caller-supplied opaque reference, such as a
            request id, used to join the pair to a later review label.
        request_digest: Keyed HMAC-SHA256 digest of the canonical request.
        mode: Request decision mode.
        request_schema_version: Decision contract version of the request.
        calibration_id: Calibration profile identifier of the request.
        champion_backend: Champion backend identity.
        challenger_backend: Challenger backend identity.
        outcome: How the challenger side ended.
        failure_code: Controlled code for every outcome except ``compared``.
        agreement: Whether every question agreed; ``None`` without a
            challenger result.
        questions: Paired outcomes, one per question, in request order.
    """

    pair_id: str
    request_ref: str | None
    request_digest: str
    mode: DecisionMode
    request_schema_version: str
    calibration_id: str
    champion_backend: Mapping[str, Any]
    challenger_backend: Mapping[str, Any]
    outcome: DecisionShadowOutcome
    failure_code: str | None
    agreement: bool | None
    questions: tuple[DecisionShadowQuestion, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain JSON-ready values.

        The mapping holds states, codes, indices, scores, counts, digests and
        backend provenance only.
        """

        return {
            "record_type": DECISION_SHADOW_RECORD_TYPE,
            "schema_version": DECISION_SHADOW_SCHEMA_VERSION,
            "pair_id": self.pair_id,
            "request_ref": self.request_ref,
            "request_digest": self.request_digest,
            "mode": self.mode.value,
            "request_schema_version": self.request_schema_version,
            "calibration_id": self.calibration_id,
            "champion_backend": dict(self.champion_backend),
            "challenger_backend": dict(self.challenger_backend),
            "outcome": self.outcome.value,
            "failure_code": self.failure_code,
            "agreement": self.agreement,
            "questions": [item.to_dict() for item in self.questions],
            "contains_source_text": False,
            "contains_option_text": False,
        }


@dataclass(frozen=True, slots=True)
class DecisionShadowComparison:
    """The champion's unchanged result plus its value-free paired record.

    ``challenger_result`` keeps the challenger's full result in memory only,
    for a caller that labels pairs after review. Neither result is part of the
    record.
    """

    result: DecisionResult = field(repr=False)
    record: DecisionShadowRecord
    challenger_result: DecisionResult | None = field(default=None, repr=False)


ShadowSink = Callable[[DecisionShadowRecord], Any]


class ShadowDecisionRunner:
    """Decide with a champion backend while scoring a challenger in shadow.

    The champion is decided exactly as :func:`decide` would decide it, and its
    result, or its exception, reaches the caller unchanged. The challenger is
    decided on the same request on a separate thread that inherits the
    caller's context, so it sees the same clinician-review scope.

    At most ``max_in_flight`` challengers run at once. A challenger that
    overruns its timeout keeps its slot until it returns, so a hung
    challenger turns later requests into ``challenger_busy`` records instead
    of piling up threads.

    Args:
        champion: Serving backend; the deterministic backend when ``None``.
        challenger: Candidate backend scored in shadow.
        policy: Access policy for the champion.
        calibration_profiles: Calibration profiles for the champion.
        challenger_policy: Access policy for the challenger; defaults to
            ``policy``.
        challenger_calibration_profiles: Calibration profiles for the
            challenger; defaults to ``calibration_profiles``.
        timeout_ms: Challenger budget in milliseconds, measured from the
            start of the request; defaults to the request's ``timeout_ms``.
        max_in_flight: Most challengers running at once.
        scalar_tolerance: Largest scalar-score difference counted as agreement
            for ``scalar_score`` questions.
        digest_key: Key for request digests, at least 16 bytes; a random
            per-runner key when ``None``, so digests are linkable only within
            one runner.
        sink: Optional callable that receives every record. Its errors are
            counted and never reach the caller.
        clock: Monotonic clock in seconds, for deadlines.

    Raises:
        TypeError: If a backend does not implement ``DecisionBackend``.
        DecisionError: If an option is out of bounds.
    """

    def __init__(
        self,
        champion: DecisionBackend | None,
        challenger: DecisionBackend,
        *,
        policy: DecisionAccessPolicy | None = None,
        calibration_profiles: Mapping[str, DecisionCalibrationProfile] | None = None,
        challenger_policy: DecisionAccessPolicy | None = None,
        challenger_calibration_profiles: (
            Mapping[str, DecisionCalibrationProfile] | None
        ) = None,
        timeout_ms: int | None = None,
        max_in_flight: int = 1,
        scalar_tolerance: float = DEFAULT_SCALAR_TOLERANCE,
        digest_key: bytes | None = None,
        sink: ShadowSink | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if champion is not None and not isinstance(champion, DecisionBackend):
            raise TypeError("champion must implement the DecisionBackend protocol")
        if not isinstance(challenger, DecisionBackend):
            raise TypeError("challenger must implement the DecisionBackend protocol")
        if challenger is champion:
            raise DecisionError("challenger must be a different backend")
        if timeout_ms is not None and (
            type(timeout_ms) is not int
            or not MIN_TIMEOUT_MS <= timeout_ms <= MAX_TIMEOUT_MS
        ):
            raise DecisionError(
                f"timeout_ms must be between {MIN_TIMEOUT_MS} and {MAX_TIMEOUT_MS}"
            )
        if (
            type(max_in_flight) is not int
            or not 1 <= max_in_flight <= MAX_IN_FLIGHT_CHALLENGERS
        ):
            raise DecisionError(
                f"max_in_flight must be between 1 and {MAX_IN_FLIGHT_CHALLENGERS}"
            )
        if (
            isinstance(scalar_tolerance, bool)
            or not isinstance(scalar_tolerance, int | float)
            or not math.isfinite(scalar_tolerance)
            or not 0.0 <= scalar_tolerance <= 1.0
        ):
            raise DecisionError("scalar_tolerance must be between 0 and 1")
        if digest_key is None:
            digest_key = os.urandom(32)
        if not isinstance(digest_key, bytes) or len(digest_key) < _MIN_DIGEST_KEY_BYTES:
            raise DecisionError("digest_key must be at least 16 bytes")
        if sink is not None and not callable(sink):
            raise TypeError("sink must be callable")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._champion = champion
        self._challenger = challenger
        self._policy = policy
        self._profiles = calibration_profiles
        self._challenger_policy = (
            policy if challenger_policy is None else challenger_policy
        )
        self._challenger_profiles = (
            calibration_profiles
            if challenger_calibration_profiles is None
            else challenger_calibration_profiles
        )
        self._timeout_ms = timeout_ms
        self._scalar_tolerance = float(scalar_tolerance)
        self._digest_key = digest_key
        self._sink = sink
        self._clock = clock
        self._slots = threading.BoundedSemaphore(max_in_flight)
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(_COUNTER_NAMES, 0)

    @property
    def challenger(self) -> DecisionBackend:
        """Return the challenger backend."""

        return self._challenger

    def decide(self, request: DecisionRequest | Mapping[str, Any]) -> DecisionResult:
        """Return the champion's result after shadowing the challenger.

        Args:
            request: A request or a request mapping.

        Returns:
            Exactly the result :func:`decide` returns for the champion.
        """

        return self.compare(request).result

    def compare(
        self,
        request: DecisionRequest | Mapping[str, Any],
        *,
        request_ref: str | None = None,
    ) -> DecisionShadowComparison:
        """Decide with the champion and pair it with the challenger.

        The challenger starts first and runs while the champion is decided.
        The call then waits for the challenger until the challenger budget,
        measured from the start of the call, runs out.

        Args:
            request: A request or a request mapping.
            request_ref: Optional opaque reference of 1 to 128 ASCII letters,
                digits, ``_``, ``.``, ``:`` or ``-``.

        Returns:
            The champion's unchanged result, the paired record and the
            in-memory challenger result.

        Raises:
            DecisionError: If the request or ``request_ref`` is invalid.
            TypeError: As :func:`decide` raises for the champion.
        """

        normalized = _normalized(request)
        _checked_request_ref(request_ref)
        started = self._clock()
        pending = self._start(normalized)
        result = decide(
            normalized,
            backend=self._champion,
            policy=self._policy,
            calibration_profiles=self._profiles,
        )
        return self._finish(normalized, result, pending, started, request_ref)

    def shadow(
        self,
        request: DecisionRequest | Mapping[str, Any],
        champion_result: DecisionResult,
        *,
        request_ref: str | None = None,
        challenger_policy: Any = _UNSET,
        challenger_calibration_profiles: Any = _UNSET,
    ) -> DecisionShadowComparison:
        """Score only the challenger for a champion result decided elsewhere.

        Used off the response path, for example by a service queue worker,
        after the champion's result has already been returned.

        Args:
            request: The request the champion decided.
            champion_result: The champion's result for ``request``.
            request_ref: Optional opaque reference, as for :meth:`compare`.
            challenger_policy: Access policy for this call's challenger, for
                hosts whose configuration changes after the runner is built.
                Omit to use the runner's challenger policy; ``None`` selects
                the default policy, as in :func:`decide`.
            challenger_calibration_profiles: Calibration profiles for this
                call's challenger. Omit to use the runner's; ``None`` selects
                the bundled default, as in :func:`decide`.

        Returns:
            ``champion_result`` unchanged, the paired record and the in-memory
            challenger result.

        Raises:
            DecisionError: If the request or ``request_ref`` is invalid, or
                ``champion_result`` does not answer ``request``.
            TypeError: If ``champion_result`` is not a ``DecisionResult``.
        """

        normalized = _normalized(request)
        _checked_request_ref(request_ref)
        if not isinstance(champion_result, DecisionResult):
            raise TypeError("champion_result must be a DecisionResult")
        if champion_result.mode is not normalized.mode:
            raise DecisionError("champion_result does not answer the request")
        policy = (
            self._challenger_policy
            if challenger_policy is _UNSET
            else challenger_policy
        )
        if policy is not None and not isinstance(policy, DecisionAccessPolicy):
            raise TypeError("challenger_policy must be a DecisionAccessPolicy")
        profiles = (
            self._challenger_profiles
            if challenger_calibration_profiles is _UNSET
            else challenger_calibration_profiles
        )
        started = self._clock()
        pending = self._start(normalized, policy=policy, profiles=profiles)
        return self._finish(normalized, champion_result, pending, started, request_ref)

    def snapshot(self) -> dict[str, int]:
        """Return detached cumulative counts; no text, index or score values."""

        with self._lock:
            return dict(self._counts)

    def _start(
        self,
        request: DecisionRequest,
        *,
        policy: Any = _UNSET,
        profiles: Any = _UNSET,
    ) -> Future | None:
        if policy is _UNSET:
            policy = self._challenger_policy
        if profiles is _UNSET:
            profiles = self._challenger_profiles
        if not self._slots.acquire(blocking=False):
            return None
        future: Future = Future()
        context = contextvars.copy_context()

        def work() -> None:
            try:
                outcome: tuple[str, Any] = (
                    "result",
                    context.run(
                        decide,
                        request,
                        backend=self._challenger,
                        policy=policy,
                        calibration_profiles=profiles,
                    ),
                )
            except BaseException:
                # Never let challenger exceptions reach threading.excepthook,
                # logs or the caller; only the fixed error code is kept.
                outcome = ("error", None)
            finally:
                self._slots.release()
            future.set_result(outcome)

        try:
            threading.Thread(
                target=work,
                name="openmed-decision-shadow",
                daemon=True,
            ).start()
        except Exception:
            self._slots.release()
            future.set_result(("error", None))
        return future

    def _finish(
        self,
        request: DecisionRequest,
        result: DecisionResult,
        pending: Future | None,
        started: float,
        request_ref: str | None,
    ) -> DecisionShadowComparison:
        challenger_result: DecisionResult | None = None
        failure_code: str | None
        if pending is None:
            outcome, failure_code = (
                DecisionShadowOutcome.CHALLENGER_BUSY,
                SHADOW_BUSY_CODE,
            )
        else:
            budget_ms = (
                request.timeout_ms if self._timeout_ms is None else self._timeout_ms
            )
            remaining = budget_ms / 1000.0 - (self._clock() - started)
            try:
                kind, value = pending.result(timeout=max(0.0, remaining))
            except TimeoutError:
                kind, value = "timeout", None
            if kind == "result" and isinstance(value, DecisionResult):
                challenger_result = value
                if value.state is DecisionState.FAILURE:
                    outcome, failure_code = (
                        DecisionShadowOutcome.CHALLENGER_FAILED,
                        value.code,
                    )
                else:
                    outcome, failure_code = DecisionShadowOutcome.COMPARED, None
            elif kind == "timeout":
                outcome, failure_code = (
                    DecisionShadowOutcome.CHALLENGER_TIMEOUT,
                    SHADOW_TIMEOUT_CODE,
                )
            else:
                outcome, failure_code = (
                    DecisionShadowOutcome.CHALLENGER_ERROR,
                    SHADOW_ERROR_CODE,
                )
        try:
            record = self._record(
                request,
                result,
                challenger_result,
                outcome,
                failure_code,
                request_ref,
            )
        except (DecisionError, TypeError, ValueError, KeyError):
            # A challenger result that cannot be paired is a challenger error,
            # never a change to the champion's response.
            challenger_result = None
            record = self._record(
                request,
                result,
                None,
                DecisionShadowOutcome.CHALLENGER_ERROR,
                SHADOW_ERROR_CODE,
                request_ref,
            )
        self._count(record)
        if self._sink is not None:
            try:
                self._sink(record)
            except Exception:
                self._increment("sink_errors")
        return DecisionShadowComparison(
            result=result,
            record=record,
            challenger_result=challenger_result,
        )

    def _record(
        self,
        request: DecisionRequest,
        champion: DecisionResult,
        challenger: DecisionResult | None,
        outcome: DecisionShadowOutcome,
        failure_code: str | None,
        request_ref: str | None,
    ) -> DecisionShadowRecord:
        questions = request.as_questions()
        question_id = request.question_id or DEFAULT_QUESTION_ID
        champion_results = champion.question_results(question_id)
        challenger_results = (
            None if challenger is None else challenger.question_results(question_id)
        )
        if len(champion_results) != len(questions) or (
            challenger_results is not None and len(challenger_results) != len(questions)
        ):
            raise DecisionError("shadow results do not answer the request")
        paired = []
        for position, question in enumerate(questions):
            champion_side = DecisionShadowSide.from_question_result(
                champion_results[position], question
            )
            challenger_side = (
                None
                if challenger_results is None
                else DecisionShadowSide.from_question_result(
                    challenger_results[position], question
                )
            )
            metadata = question.safe_metadata()
            paired.append(
                DecisionShadowQuestion(
                    question_id=question.question_id,
                    mode=question.mode,
                    definition_digest=metadata["definition_digest"],
                    option_count=len(question.options),
                    level_count=len(question.levels),
                    champion=champion_side,
                    challenger=challenger_side,
                    agreement=(
                        None
                        if challenger_side is None or outcome is not _COMPARED
                        else _agrees(
                            question.mode,
                            champion_side,
                            challenger_side,
                            self._scalar_tolerance,
                        )
                    ),
                    confidence_delta=_confidence_delta(champion_side, challenger_side),
                )
            )
        agreement = (
            None if outcome is not _COMPARED else all(item.agreement for item in paired)
        )
        return DecisionShadowRecord(
            pair_id=uuid.uuid4().hex,
            request_ref=request_ref,
            request_digest=_request_digest(request, self._digest_key),
            mode=request.mode,
            request_schema_version=request.contract_version,
            calibration_id=request.calibration_id,
            champion_backend=dict(champion.backend),
            challenger_backend=self._challenger.identity.to_dict(),
            outcome=outcome,
            failure_code=failure_code,
            agreement=agreement,
            questions=tuple(paired),
        )

    def _count(self, record: DecisionShadowRecord) -> None:
        with self._lock:
            self._counts["shadowed"] += 1
            if record.outcome is _COMPARED:
                self._counts["agreed" if record.agreement else "disagreed"] += 1
            else:
                self._counts[record.outcome.value] += 1

    def _increment(self, name: str) -> None:
        with self._lock:
            self._counts[name] += 1


_COMPARED: Final = DecisionShadowOutcome.COMPARED


def _normalized(request: DecisionRequest | Mapping[str, Any]) -> DecisionRequest:
    if isinstance(request, DecisionRequest):
        return request
    return DecisionRequest.from_dict(request)


def _checked_request_ref(value: str | None) -> None:
    if value is not None and (
        not isinstance(value, str) or _REQUEST_REF_RE.fullmatch(value) is None
    ):
        raise DecisionError("request_ref must be an opaque reference")


def _agrees(
    mode: DecisionMode,
    champion: DecisionShadowSide,
    challenger: DecisionShadowSide,
    tolerance: float,
) -> bool:
    if champion.state is not challenger.state:
        return False
    if mode is DecisionMode.SCALAR_SCORE:
        if champion.scalar_score is None or challenger.scalar_score is None:
            return champion.scalar_score is None and challenger.scalar_score is None
        return abs(champion.scalar_score - challenger.scalar_score) <= tolerance
    return champion.chosen_indices == challenger.chosen_indices


def _confidence_delta(
    champion: DecisionShadowSide,
    challenger: DecisionShadowSide | None,
) -> float | None:
    if (
        challenger is None
        or champion.confidence is None
        or challenger.confidence is None
    ):
        return None
    return challenger.confidence - champion.confidence


def _request_digest(request: DecisionRequest, key: bytes) -> str:
    payload = request.to_dict()
    if request.media:
        # Media bytes are already bound by their own SHA-256 digests.
        payload["media"] = [item.safe_metadata() for item in request.media]
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return "hmac-sha256:" + hmac.new(key, canonical, hashlib.sha256).hexdigest()


__all__ = [
    "DECISION_SHADOW_RECORD_TYPE",
    "DECISION_SHADOW_SCHEMA_VERSION",
    "DEFAULT_SCALAR_TOLERANCE",
    "MAX_IN_FLIGHT_CHALLENGERS",
    "SHADOW_BUSY_CODE",
    "SHADOW_ERROR_CODE",
    "SHADOW_TIMEOUT_CODE",
    "DecisionShadowComparison",
    "DecisionShadowOutcome",
    "DecisionShadowQuestion",
    "DecisionShadowRecord",
    "DecisionShadowSide",
    "ShadowDecisionRunner",
    "ShadowSink",
]

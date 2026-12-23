"""Champion-challenger verdicts for fixed-option decision backends.

A champion and a challenger decision backend are compared on the same labelled
cases, each at its own frozen calibration profile. The result is a ``PROMOTE``,
``HOLD`` or ``REJECT`` verdict inside a deterministic comparison record.

Overall accuracy is reported and never read by the verdict. A challenger that
is worse than the champion on confident errors, selective risk or backend
errors, beyond the declared tolerance, is rejected however accurate it is.

Records hold counts, metrics, controlled codes and SHA-256 digests. They never
hold input text, option values, model names or file paths. A verdict attests
only to the supplied cases and policy. It is not clinical validation, and this
module never changes which backend is in use.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

from openmed.core.clinician_mode import ClinicianModeError, require_clinician_mode
from openmed.eval.champion_challenger import (
    HIGHER_IS_BETTER,
    HOLD,
    LOWER_IS_BETTER,
    PROMOTE,
    REGRESSION,
    REJECT,
    TIE,
    WIN,
)
from openmed.eval.decision_qualification import (
    QUALIFIABLE_DECISION_MODES,
    _canonical,
    _digest,
    _normalize,
)
from openmed.eval.metrics import expected_calibration_error, reliability_bins
from openmed.structured.decision import (
    DECISION_SCHEMA_VERSION,
    DecisionBackend,
    DecisionBackendIdentity,
    DecisionCalibrationExample,
    DecisionCalibrationProfile,
    DecisionError,
    DecisionMode,
    DecisionRequest,
    DecisionResult,
    DecisionState,
    decide,
)

DECISION_PROMOTION_SCHEMA_VERSION: Final = "1.0.0"
CONFIDENT_ERROR_THRESHOLD: Final = 0.9
CALIBRATION_BINS: Final = 10
_DIGITS: Final = 12
_BLOCKING_METRICS: Final = frozenset(
    {"confident_error_rate", "selective_risk", "error_rate"}
)


class DecisionPromotionError(DecisionError):
    """Value-free comparison failure carrying a controlled reason code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class DecisionPromotionPolicy:
    """Caller-declared support floor and tolerances, not clinical norms.

    A tolerance is the largest absolute difference that counts as a tie. The
    defaults allow no regression at all.

    Attributes:
        min_examples_per_option: Minimum cases whose expected choices include
            each declared option, counted per decision mode. Below it the
            verdict is ``HOLD``.
        confident_error_tolerance: Tolerance for the confident-error rate.
        selective_risk_tolerance: Tolerance for the error rate on answered
            cases.
        abstention_tolerance: Tolerance for the abstention rate.
        calibration_tolerance: Tolerance for the expected calibration error
            and the Brier score.
        option_recall_tolerance: Tolerance for the recall of each option.
    """

    min_examples_per_option: int = 20
    confident_error_tolerance: float = 0.0
    selective_risk_tolerance: float = 0.0
    abstention_tolerance: float = 0.0
    calibration_tolerance: float = 0.0
    option_recall_tolerance: float = 0.0

    def __post_init__(self) -> None:
        if (
            type(self.min_examples_per_option) is not int
            or self.min_examples_per_option < 1
        ):
            raise DecisionPromotionError("invalid_policy")
        for name in (
            "confident_error_tolerance",
            "selective_risk_tolerance",
            "abstention_tolerance",
            "calibration_tolerance",
            "option_recall_tolerance",
        ):
            value = getattr(self, name)
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise DecisionPromotionError("invalid_policy")
            # 0 and 0.0 must produce the same record bytes.
            object.__setattr__(self, name, float(value))


@dataclass(frozen=True)
class LabelledDecisionPair:
    """Champion and challenger results for one labelled case.

    Attributes:
        expected_choices: Correct choices for the case.
        champion: Result of the backend in use.
        challenger: Result of the candidate backend on the same request.
        case_digest: Optional digest that identifies the case. When present
            it is used to refuse duplicates, which would inflate support.
        options: Options the request declared. Needed only when both results
            failed, because a failed result does not list them. Without them
            such a case leaves the declared options unknown, and the verdict
            is ``HOLD``.
    """

    expected_choices: tuple[str, ...] = field(repr=False)
    champion: DecisionResult = field(repr=False)
    challenger: DecisionResult = field(repr=False)
    case_digest: str | None = field(default=None, repr=False)
    options: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        champion, challenger = self.champion, self.challenger
        if not isinstance(champion, DecisionResult) or not isinstance(
            challenger, DecisionResult
        ):
            raise DecisionPromotionError("invalid_pair")
        for name in ("expected_choices", "options"):
            values = getattr(self, name)
            if (
                isinstance(values, str)
                or not isinstance(values, Sequence)
                or not all(isinstance(item, str) for item in values)
            ):
                raise DecisionPromotionError("invalid_pair")
            object.__setattr__(self, name, tuple(values))
        expected = self.expected_choices
        if champion.mode is not challenger.mode:
            raise DecisionPromotionError("pair_mismatch")
        if champion.mode not in QUALIFIABLE_DECISION_MODES:
            raise DecisionPromotionError("unsupported_mode")
        if (
            not expected
            or len(set(expected)) != len(expected)
            or (champion.mode is not DecisionMode.MULTI_LABEL and len(expected) != 1)
            or not (self.case_digest is None or isinstance(self.case_digest, str))
        ):
            raise DecisionPromotionError("invalid_pair")
        declared = {
            options
            for options in (self.options, _options(champion), _options(challenger))
            if options
        }
        if len(declared) > 1:
            raise DecisionPromotionError("pair_mismatch")
        if not all(set(expected) <= set(options) for options in declared):
            raise DecisionPromotionError("invalid_pair")
        for result in (champion, challenger):
            if result.state is DecisionState.DENIED:
                # An access refusal says nothing about the backend.
                raise DecisionPromotionError("denied_result")
            if result.state is DecisionState.SUCCESS and result.confidence is None:
                raise DecisionPromotionError("invalid_pair")


@dataclass(frozen=True, slots=True)
class DecisionPromotionVerdict:
    """Immutable value-free comparison record and its verdict."""

    _payload: str = field(repr=False)

    @property
    def digest(self) -> str:
        """Return the SHA-256 digest bound to the whole record payload."""
        return _digest(self._payload)

    @property
    def verdict(self) -> str:
        """Return ``PROMOTE``, ``HOLD`` or ``REJECT``."""
        return str(json.loads(self._payload)["verdict"])

    @property
    def promoted(self) -> bool:
        """Return whether the challenger met every promotion rule."""
        return self.verdict == PROMOTE

    @property
    def reasons(self) -> tuple[str, ...]:
        """Return the controlled reason codes behind the verdict."""
        return tuple(json.loads(self._payload)["reasons"])

    def to_dict(self) -> dict[str, Any]:
        """Return a defensive copy including the record digest."""
        return {**json.loads(self._payload), "record_digest": self.digest}

    def to_json(self) -> str:
        """Serialize the record as canonical JSON."""
        return _canonical(self.to_dict())

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> DecisionPromotionVerdict:
        """Rebuild a verdict from a stored record and check its digest.

        The digest detects accidental or partial edits. It is not a keyed
        signature and does not prove who wrote the record.

        Args:
            record: Mapping produced by :meth:`to_dict` or read from a file
                written by :func:`write_decision_comparison`.

        Returns:
            The verdict, with the same digest as the original.

        Raises:
            DecisionPromotionError: With ``invalid_record`` for a malformed
                record or ``record_digest_mismatch`` when it was changed.
        """
        if not isinstance(record, Mapping):
            raise DecisionPromotionError("invalid_record")
        body = {key: value for key, value in record.items() if key != "record_digest"}
        if (
            body.get("schema_version") != DECISION_PROMOTION_SCHEMA_VERSION
            or body.get("verdict") not in (PROMOTE, HOLD, REJECT)
            or not isinstance(body.get("reasons"), list)
        ):
            raise DecisionPromotionError("invalid_record")
        try:
            verdict = cls(_canonical(body))
        except (TypeError, ValueError):
            raise DecisionPromotionError("invalid_record") from None
        if record.get("record_digest") != verdict.digest:
            raise DecisionPromotionError("record_digest_mismatch")
        return verdict


def compare_decision_backends(
    examples: Iterable[DecisionCalibrationExample],
    *,
    champion: DecisionBackend,
    challenger: DecisionBackend,
    champion_profiles: Mapping[str, DecisionCalibrationProfile],
    challenger_profiles: Mapping[str, DecisionCalibrationProfile],
    policy: DecisionPromotionPolicy = DecisionPromotionPolicy(),
) -> DecisionPromotionVerdict:
    """Score labelled examples with both backends and compare the results.

    Each backend scores each example once. Its thresholds come from its own
    frozen profiles, for example
    :meth:`~openmed.eval.decision_qualification.DecisionQualificationReport.profiles`,
    and are never adjusted here.

    Args:
        examples: Labelled examples that were not used to fit either profile.
        champion: Backend in use.
        challenger: Candidate backend.
        champion_profiles: Champion profiles keyed by calibration ID.
        challenger_profiles: Challenger profiles keyed by the same IDs.
        policy: Support floor and tolerances.

    Returns:
        The verdict and its comparison record.

    Raises:
        DecisionPromotionError: If the inputs are invalid, or with
            ``clinician_mode_required`` outside an acknowledged clinician
            review scope. The error carries only a controlled code.
    """
    for backend in (champion, challenger):
        if not isinstance(backend, DecisionBackend) or not isinstance(
            getattr(backend, "identity", None), DecisionBackendIdentity
        ):
            raise DecisionPromotionError("backend_invalid")
    try:
        require_clinician_mode("decisions")
    except ClinicianModeError:
        raise DecisionPromotionError("clinician_mode_required") from None
    cases = tuple(examples)
    # Check every case first, so no backend runs on an invalid comparison.
    for example in cases:
        if not isinstance(example, DecisionCalibrationExample):
            raise DecisionPromotionError("invalid_example")
        if example.request.mode not in QUALIFIABLE_DECISION_MODES:
            raise DecisionPromotionError("unsupported_mode")
        for profiles in (champion_profiles, challenger_profiles):
            if example.request.calibration_id not in profiles:
                raise DecisionPromotionError("calibration_unavailable")
    digests = [_case_digest(example.request) for example in cases]
    if len(set(digests)) != len(digests):
        raise DecisionPromotionError("duplicate_case")
    pairs = [
        LabelledDecisionPair(
            expected_choices=example.expected_choices,
            champion=decide(
                example.request,
                backend=champion,
                calibration_profiles=champion_profiles,
            ),
            challenger=decide(
                example.request,
                backend=challenger,
                calibration_profiles=challenger_profiles,
            ),
            case_digest=digest,
            options=example.request.options,
        )
        for example, digest in zip(cases, digests, strict=True)
    ]
    return compare_decision_pairs(pairs, policy=policy)


def compare_decision_pairs(
    pairs: Iterable[LabelledDecisionPair],
    *,
    policy: DecisionPromotionPolicy = DecisionPromotionPolicy(),
) -> DecisionPromotionVerdict:
    """Compare recorded champion and challenger results on labelled cases.

    Metrics are computed per decision mode, so a regression in one mode cannot
    be averaged away by another. The record does not depend on the order of
    the pairs.

    Args:
        pairs: Labelled pairs, such as shadow results labelled after review.
            All champion results must come from one backend, and all
            challenger results from one backend.
        policy: Support floor and tolerances.

    Returns:
        The verdict and its comparison record.

    Raises:
        DecisionPromotionError: If the pairs or the policy are invalid. The
            error carries only a controlled code.
    """
    if not isinstance(policy, DecisionPromotionPolicy):
        raise DecisionPromotionError("invalid_policy")
    cases = tuple(pairs)
    if not cases:
        raise DecisionPromotionError("empty_comparison")
    if not all(isinstance(pair, LabelledDecisionPair) for pair in cases):
        raise DecisionPromotionError("invalid_pair")
    known = [pair.case_digest for pair in cases if pair.case_digest is not None]
    if len(set(known)) != len(known):
        raise DecisionPromotionError("duplicate_case")

    ledger: list[dict[str, Any]] = []
    evidence_gaps: list[str] = []
    modes: dict[str, Any] = {}
    for mode in QUALIFIABLE_DECISION_MODES:
        group = [pair for pair in cases if pair.champion.mode is mode]
        if not group:
            continue
        support = _support(group)
        if not all(_declared(pair) for pair in group):
            evidence_gaps.append(f"unknown_options_{mode.value}")
        champion = _metrics(group, [pair.champion for pair in group], support)
        challenger = _metrics(group, [pair.challenger for pair in group], support)
        if min(support.values()) < policy.min_examples_per_option:
            evidence_gaps.append(f"insufficient_option_support_{mode.value}")
        if not champion["answered"] or not challenger["answered"]:
            evidence_gaps.append(f"no_answered_cases_{mode.value}")
        ledger.extend(_ledger(mode.value, champion, challenger, policy))
        modes[mode.value] = {
            "cases": len(group),
            "champion": champion,
            "challenger": challenger,
            "options": [
                {
                    "option_digest": _digest(option),
                    "examples": count,
                    "sufficient": count >= policy.min_examples_per_option,
                }
                for option, count in sorted(
                    support.items(), key=lambda item: _digest(item[0])
                )
            ],
        }

    verdict, reasons = _verdict(ledger, evidence_gaps)
    payload = {
        "schema_version": DECISION_PROMOTION_SCHEMA_VERSION,
        "decision_schema_version": DECISION_SCHEMA_VERSION,
        "verdict": verdict,
        "reasons": reasons,
        "human_review_required": True,
        "autonomous_action": False,
        "contains_source_text": False,
        "champion": _provenance([pair.champion for pair in cases]),
        "challenger": _provenance([pair.challenger for pair in cases]),
        "policy": {
            **asdict(policy),
            "confident_error_threshold": CONFIDENT_ERROR_THRESHOLD,
            "calibration_bins": CALIBRATION_BINS,
        },
        "evidence": {"cases": len(cases), "digest": _evidence_digest(cases)},
        "modes": modes,
        "ledger": ledger,
    }
    return DecisionPromotionVerdict(_canonical(payload))


def write_decision_comparison(
    verdict: DecisionPromotionVerdict, path: str | Path
) -> Path:
    """Write the comparison record to ``path`` as byte-stable JSON.

    Args:
        verdict: Verdict to persist.
        path: Destination file. Missing parent directories are created.

    Returns:
        The path of the written record.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((verdict.to_json() + "\n").encode("utf-8"))
    return target


def _options(result: DecisionResult) -> tuple[str, ...]:
    return tuple(str(item["option"]) for item in result.option_scores)


def _declared(pair: LabelledDecisionPair) -> tuple[str, ...]:
    return pair.options or _options(pair.champion) or _options(pair.challenger)


def _case_digest(request: DecisionRequest) -> str:
    """Identify a case by everything that can change its correct answer.

    Identifiers, timeouts and access fields are left out, so a copy that
    differs only in those is still a duplicate.
    """
    descriptions = request.option_descriptions or (None,) * len(request.options)
    return _digest(
        _canonical(
            [
                request.mode.value,
                request.input_format.value,
                _normalize(request.input_text),
                _normalize(request.instructions or ""),
                sorted(
                    [_normalize(option), _normalize(description or "")]
                    for option, description in zip(
                        request.options, descriptions, strict=True
                    )
                ),
                [item.sha256 for item in request.media],
            ]
        )
    )


def _support(group: Sequence[LabelledDecisionPair]) -> Counter[str]:
    support: Counter[str] = Counter()
    for pair in group:
        for option in _declared(pair):
            support[_normalize(option)] += 0
        support.update({_normalize(choice) for choice in pair.expected_choices})
    return support


def _metrics(
    group: Sequence[LabelledDecisionPair],
    results: Sequence[DecisionResult],
    support: Mapping[str, int],
) -> dict[str, Any]:
    scored: list[tuple[float, bool]] = []
    recalled: Counter[str] = Counter()
    for pair, result in zip(group, results, strict=True):
        if result.state is not DecisionState.SUCCESS or result.confidence is None:
            continue
        # Correctness matches evaluate_decision_calibration: the selected set
        # must equal the expected set.
        scored.append(
            (
                float(result.confidence),
                set(result.choices) == set(pair.expected_choices),
            )
        )
        recalled.update(
            {_normalize(choice) for choice in result.choices}
            & {_normalize(choice) for choice in pair.expected_choices}
        )
    # Sorting makes the floating-point sums independent of the input order.
    scored.sort()
    total, answered = len(group), len(scored)
    abstained = sum(result.state is DecisionState.ABSTAINED for result in results)
    correct = sum(hit for _, hit in scored)
    confident_errors = sum(
        not hit and confidence >= CONFIDENT_ERROR_THRESHOLD
        for confidence, hit in scored
    )
    calibration = brier = accuracy = risk = None
    if answered:
        accuracy = _round(correct / answered)
        risk = _round((answered - correct) / answered)
        calibration = _round(
            expected_calibration_error(reliability_bins(scored, CALIBRATION_BINS))
        )
        brier = _round(
            math.fsum((confidence - hit) ** 2 for confidence, hit in scored) / answered
        )
    return {
        "answered": answered,
        "abstained": abstained,
        "errors": total - answered - abstained,
        "correct": correct,
        "confident_errors": confident_errors,
        "coverage": _round(answered / total),
        "accuracy": _round(correct / total),
        "selective_accuracy": accuracy,
        "selective_risk": risk,
        "confident_error_rate": _round(confident_errors / total),
        "abstention_rate": _round(abstained / total),
        "error_rate": _round((total - answered - abstained) / total),
        "expected_calibration_error": calibration,
        "brier_score": brier,
        "option_recall": {
            _digest(option): _round(recalled[option] / count) if count else None
            for option, count in support.items()
        },
    }


def _ledger(
    mode: str,
    champion: Mapping[str, Any],
    challenger: Mapping[str, Any],
    policy: DecisionPromotionPolicy,
) -> list[dict[str, Any]]:
    entries = [
        _entry(mode, metric, champion[metric], challenger[metric], tolerance)
        for metric, tolerance in (
            ("confident_error_rate", policy.confident_error_tolerance),
            ("selective_risk", policy.selective_risk_tolerance),
            ("error_rate", 0.0),
            ("abstention_rate", policy.abstention_tolerance),
            ("expected_calibration_error", policy.calibration_tolerance),
            ("brier_score", policy.calibration_tolerance),
        )
        if champion[metric] is not None and challenger[metric] is not None
    ]
    for option, recall in sorted(champion["option_recall"].items()):
        if recall is not None:
            entries.append(
                {
                    **_entry(
                        mode,
                        "option_recall",
                        recall,
                        challenger["option_recall"][option],
                        policy.option_recall_tolerance,
                    ),
                    "option_digest": option,
                }
            )
    return entries


def _entry(
    mode: str, metric: str, champion: float, challenger: float, tolerance: float
) -> dict[str, Any]:
    higher = metric == "option_recall"
    delta = _round(challenger - champion)
    gain = delta if higher else -delta
    if abs(gain) <= tolerance:
        outcome = TIE
    else:
        outcome = WIN if gain > 0 else REGRESSION
    return {
        "mode": mode,
        "metric": metric,
        "direction": HIGHER_IS_BETTER if higher else LOWER_IS_BETTER,
        "champion": champion,
        "challenger": challenger,
        "delta": delta,
        "tolerance": tolerance,
        "outcome": outcome,
        "blocking": outcome == REGRESSION and metric in _BLOCKING_METRICS,
    }


def _verdict(
    ledger: Sequence[Mapping[str, Any]], evidence_gaps: Sequence[str]
) -> tuple[str, list[str]]:
    regressions = [entry for entry in ledger if entry["outcome"] == REGRESSION]
    codes = [f"regression_{entry['metric']}_{entry['mode']}" for entry in regressions]
    # Several options of one mode can regress; report the code once.
    reasons = [*evidence_gaps, *dict.fromkeys(codes)]
    if evidence_gaps:
        return HOLD, reasons
    if any(entry["blocking"] for entry in regressions):
        return REJECT, reasons
    if regressions:
        return HOLD, reasons
    if not any(entry["outcome"] == WIN for entry in ledger):
        return HOLD, ["no_improvement"]
    return PROMOTE, ["improved_without_regression"]


def _provenance(results: Sequence[DecisionResult]) -> dict[str, Any]:
    backends: set[str] = set()
    calibrations: dict[str, set[str]] = {}
    for result in results:
        rendered = result.to_dict()
        backends.add(_digest(_canonical(rendered["backend"])))
        calibrations.setdefault(result.mode.value, set()).add(
            _digest(_canonical(rendered["calibration"]))
        )
    if len(backends) != 1:
        raise DecisionPromotionError("mixed_backends")
    if any(len(digests) != 1 for digests in calibrations.values()):
        raise DecisionPromotionError("mixed_calibration")
    return {
        "backend_digest": backends.pop(),
        "calibration_digests": {
            mode: digests.pop() for mode, digests in calibrations.items()
        },
    }


def _evidence_digest(cases: Sequence[LabelledDecisionPair]) -> str:
    return _digest(
        _canonical(
            sorted(
                _canonical(
                    [
                        pair.case_digest,
                        pair.champion.mode.value,
                        sorted(pair.expected_choices),
                        list(_declared(pair)),
                        *(
                            [
                                result.state.value,
                                result.code,
                                list(result.choices),
                                result.confidence,
                            ]
                            for result in (pair.champion, pair.challenger)
                        ),
                    ]
                )
                for pair in cases
            )
        )
    )


def _round(value: float) -> float:
    # Drops representation noise, so a difference equal to a tolerance ties.
    # Adding zero turns -0.0 into 0.0.
    return round(value, _DIGITS) + 0.0


__all__ = [
    "CALIBRATION_BINS",
    "CONFIDENT_ERROR_THRESHOLD",
    "DECISION_PROMOTION_SCHEMA_VERSION",
    "HOLD",
    "PROMOTE",
    "REJECT",
    "DecisionPromotionError",
    "DecisionPromotionPolicy",
    "DecisionPromotionVerdict",
    "LabelledDecisionPair",
    "compare_decision_backends",
    "compare_decision_pairs",
    "write_decision_comparison",
]

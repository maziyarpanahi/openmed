"""Offline, backend-neutral audio event candidates; never a clinical decision."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, ClassVar, Final, Protocol

from openmed.core.errors import InputError
from openmed.multimodal.audio_windows import (
    MAX_AUDIO_DURATION_MS,
    MAX_AUDIO_WINDOW_COUNT,
    AudioWindowError,
    AudioWindowPlan,
    plan_audio_windows,
)
from openmed.multimodal.notices import NOTICE_CATALOG, MultimodalNotice, NoticeKind

AUDIO_EVENTS_SCHEMA_VERSION: Final = "openmed.multimodal.audio_events.v1"
AUDIO_EVENT_NOTICE_ID: Final = NOTICE_CATALOG[NoticeKind.MEASUREMENT].identifier
_MAX_LABELS = 64
_MAX_WINDOW_SAMPLES = 1_000_000
_TOKEN = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class AudioEventError(InputError):
    """Controlled failure; the reason never includes audio or provider values."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _token(value: Any) -> bool:
    return type(value) is str and _TOKEN.fullmatch(value) is not None


def _integer(value: Any, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _score(value: Any) -> bool:
    return type(value) in (float, int) and 0 <= value <= 1 and math.isfinite(value)


def _digest(value: Any) -> bool:
    return type(value) is str and _DIGEST.fullmatch(value) is not None


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _object(value: Any, fields: set[str]) -> Mapping[str, Any]:
    if type(value) is not dict or set(value) != fields:
        raise AudioEventError("audio_event_fields_invalid")
    return value


@dataclass(frozen=True, slots=True)
class AudioEventDeclaration:
    """Static local-provider contract; declarations do not enforce a sandbox.

    Labels are controlled lowercase tokens. Rates and windows use one mono
    sample clock; every whole-millisecond boundary used must be sample-aligned.
    """

    provider_id: str
    labels: tuple[str, ...]
    sample_rate_hz: int
    window_ms: int
    hop_ms: int
    requires_network: bool

    def __post_init__(self) -> None:
        if self.requires_network is not False:
            raise AudioEventError("audio_event_provider_not_local")
        if not _token(self.provider_id):
            raise AudioEventError("audio_event_provider_id_invalid")
        if (
            type(self.labels) is not tuple
            or not 1 <= len(self.labels) <= _MAX_LABELS
            or not all(_token(label) for label in self.labels)
            or len(set(self.labels)) != len(self.labels)
        ):
            raise AudioEventError("audio_event_labels_invalid")
        if not (
            _integer(self.sample_rate_hz, 1_000, 192_000)
            and _integer(self.window_ms, 1, 3_600_000)
            and _integer(self.hop_ms, 1, self.window_ms)
            and self.window_ms * self.sample_rate_hz <= _MAX_WINDOW_SAMPLES * 1_000
            and self.window_ms * self.sample_rate_hz % 1_000 == 0
            and self.hop_ms * self.sample_rate_hz % 1_000 == 0
        ):
            raise AudioEventError("audio_event_window_parameters_invalid")
        object.__setattr__(self, "labels", tuple(sorted(self.labels)))

    def to_dict(self) -> dict[str, Any]:
        """Return declaration metadata, not model resources or endpoints."""
        self.__post_init__()
        return {
            "provider_id": self.provider_id,
            "labels": list(self.labels),
            "sample_rate_hz": self.sample_rate_hz,
            "window_ms": self.window_ms,
            "hop_ms": self.hop_ms,
            "requires_network": False,
        }

    @classmethod
    def from_dict(cls, data: Any) -> AudioEventDeclaration:
        """Read the exact declaration fields without repairing invalid values."""
        data = _object(
            data,
            {
                "provider_id",
                "labels",
                "sample_rate_hz",
                "window_ms",
                "hop_ms",
                "requires_network",
            },
        )
        if type(data["labels"]) is not list:
            raise AudioEventError("audio_event_labels_invalid")
        return cls(
            provider_id=data["provider_id"],
            labels=tuple(data["labels"]),
            sample_rate_hz=data["sample_rate_hz"],
            window_ms=data["window_ms"],
            hop_ms=data["hop_ms"],
            requires_network=data["requires_network"],
        )

    @property
    def digest(self) -> str:
        """Return the canonical declaration SHA-256, independent of label order."""
        return "sha256:" + hashlib.sha256(_json(self.to_dict()).encode()).hexdigest()


def register_audio_event_declarations(
    declarations: Iterable[AudioEventDeclaration],
) -> tuple[AudioEventDeclaration, ...]:
    """Validate a caller-owned provider catalog and return a stable enumeration.

    Registering declarations does not import, configure or start providers.
    Duplicate identifiers are errors, including identical declarations.
    """
    registered: dict[str, AudioEventDeclaration] = {}
    for declaration in declarations:
        if type(declaration) is not AudioEventDeclaration:
            raise AudioEventError("audio_event_declaration_invalid")
        declaration.__post_init__()
        if declaration.provider_id in registered:
            raise AudioEventError("audio_event_provider_duplicate")
        registered[declaration.provider_id] = declaration
    return tuple(registered[key] for key in sorted(registered))


class AudioEventAbstention(str, Enum):
    """Only explicit, value-free abstentions can leave the backend."""

    LOW_QUALITY = "low_quality"
    UNCERTAIN = "uncertain"
    PROVIDER_UNAVAILABLE = "provider_unavailable"


class AudioEventClassifier(Protocol):
    """Caller-supplied local classifier of bounded, normalized mono frames.

    Backends must not retain, log or transfer samples; callers must validate
    those operational properties independently. Returning an empty mapping
    means no labels, distinct from an explicit abstention.
    """

    @property
    def declaration(self) -> AudioEventDeclaration:
        """Describe the classifier's static capabilities."""
        ...

    def classify(
        self, samples: tuple[float, ...]
    ) -> Mapping[str, float] | AudioEventAbstention:
        """Return declared label scores or a controlled abstention."""
        ...


class _ReviewOnly:
    """Fixed review metadata for all protected output types."""

    __slots__ = ()
    review_notice: ClassVar[MultimodalNotice] = NOTICE_CATALOG[NoticeKind.MEASUREMENT]

    @property
    def notice_id(self) -> str:
        return AUDIO_EVENT_NOTICE_ID

    @property
    def review_required(self) -> bool:
        return True


def _validate_review_flags(data: Mapping[str, Any]) -> None:
    if (
        data["notice_id"] != AUDIO_EVENT_NOTICE_ID
        or data["review_required"] is not True
    ):
        raise AudioEventError("audio_event_safety_fields_invalid")


@dataclass(frozen=True, slots=True)
class AudioEventWindow(_ReviewOnly):
    """One half-open source window with normalized label scores or abstention."""

    window_index: int
    onset_ms: int
    offset_ms: int
    label_scores: Mapping[str, float]
    abstention: AudioEventAbstention | None = None

    def __post_init__(self) -> None:
        if not (
            _integer(self.window_index, 0, MAX_AUDIO_WINDOW_COUNT - 1)
            and _integer(self.onset_ms, 0, MAX_AUDIO_DURATION_MS - 1)
            and _integer(self.offset_ms, self.onset_ms + 1, MAX_AUDIO_DURATION_MS)
        ):
            raise AudioEventError("audio_event_window_bounds_invalid")
        if (
            not isinstance(self.label_scores, Mapping)
            or len(self.label_scores) > _MAX_LABELS
            or not all(_token(label) for label in self.label_scores)
        ):
            raise AudioEventError("audio_event_labels_invalid")
        if not all(_score(value) for value in self.label_scores.values()):
            raise AudioEventError("audio_event_score_invalid")
        if self.abstention is not None and (
            type(self.abstention) is not AudioEventAbstention or self.label_scores
        ):
            raise AudioEventError("audio_event_abstention_invalid")
        scores = dict(sorted(self.label_scores.items()))
        object.__setattr__(
            self,
            "label_scores",
            MappingProxyType({k: float(v) for k, v in scores.items()}),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return protected classification metadata; does not contain PCM."""
        return {
            "notice_id": self.notice_id,
            "review_required": self.review_required,
            "window_index": self.window_index,
            "onset_ms": self.onset_ms,
            "offset_ms": self.offset_ms,
            "label_scores": dict(self.label_scores),
            "abstention": self.abstention.value
            if self.abstention is not None
            else None,
        }

    @classmethod
    def from_dict(cls, data: Any) -> AudioEventWindow:
        """Read strict, content-free per-window metadata."""
        fields = _object(
            data,
            {
                "notice_id",
                "review_required",
                "window_index",
                "onset_ms",
                "offset_ms",
                "label_scores",
                "abstention",
            },
        )
        _validate_review_flags(fields)
        if type(fields["label_scores"]) is not dict:
            raise AudioEventError("audio_event_labels_invalid")
        raw = fields["abstention"]
        if raw is not None and (
            type(raw) is not str
            or raw not in {reason.value for reason in AudioEventAbstention}
        ):
            raise AudioEventError("audio_event_abstention_invalid")
        return cls(
            window_index=fields["window_index"],
            onset_ms=fields["onset_ms"],
            offset_ms=fields["offset_ms"],
            label_scores=fields["label_scores"],
            abstention=AudioEventAbstention(raw) if raw is not None else None,
        )


@dataclass(frozen=True, slots=True)
class AudioEvent(_ReviewOnly):
    """Candidate label over consecutive qualifying windows; not exact onset truth."""

    label: str
    onset_ms: int
    offset_ms: int
    window_count: int
    max_score: float

    def __post_init__(self) -> None:
        if not (
            _token(self.label)
            and _integer(self.onset_ms, 0, MAX_AUDIO_DURATION_MS - 1)
            and _integer(self.offset_ms, self.onset_ms + 1, MAX_AUDIO_DURATION_MS)
            and _integer(self.window_count, 1, MAX_AUDIO_WINDOW_COUNT)
            and _score(self.max_score)
        ):
            raise AudioEventError("audio_event_candidate_invalid")
        object.__setattr__(self, "max_score", float(self.max_score))

    @classmethod
    def from_dict(cls, data: Any) -> AudioEvent:
        """Read strict candidate metadata."""
        fields = _object(
            data,
            {
                "notice_id",
                "review_required",
                "label",
                "onset_ms",
                "offset_ms",
                "window_count",
                "max_score",
            },
        )
        _validate_review_flags(fields)
        return cls(
            **{
                k: v
                for k, v in fields.items()
                if k not in {"notice_id", "review_required"}
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the candidate's label, interval and aggregated score."""
        return {
            "notice_id": self.notice_id,
            "review_required": self.review_required,
            "label": self.label,
            "onset_ms": self.onset_ms,
            "offset_ms": self.offset_ms,
            "window_count": self.window_count,
            "max_score": self.max_score,
        }


def _plan(declaration: AudioEventDeclaration, duration_ms: int) -> AudioWindowPlan:
    try:
        return plan_audio_windows(
            duration_ms,
            window_ms=declaration.window_ms,
            overlap_ms=declaration.window_ms - declaration.hop_ms,
        )
    except AudioWindowError:
        raise AudioEventError("audio_event_duration_invalid") from None


def _merge(
    windows: tuple[AudioEventWindow, ...], minimum_score: float
) -> tuple[AudioEvent, ...]:
    active: dict[str, AudioEvent] = {}
    events: list[AudioEvent] = []
    for window in windows:
        qualified = {
            label: score
            for label, score in window.label_scores.items()
            if score >= minimum_score
        }
        for label in tuple(active):
            if label not in qualified:
                events.append(active.pop(label))
        for label, score in qualified.items():
            previous = active.get(label)
            if previous is not None and previous.offset_ms >= window.onset_ms:
                active[label] = AudioEvent(
                    label,
                    previous.onset_ms,
                    window.offset_ms,
                    previous.window_count + 1,
                    max(previous.max_score, score),
                )
            else:
                if previous is not None:
                    events.append(previous)
                active[label] = AudioEvent(
                    label, window.onset_ms, window.offset_ms, 1, score
                )
    events.extend(active.values())
    return tuple(sorted(events, key=lambda e: (e.onset_ms, e.offset_ms, e.label)))


@dataclass(frozen=True, slots=True)
class AudioEventResult(_ReviewOnly):
    """Protected per-window metadata with a mandatory review and provenance binding."""

    declaration: AudioEventDeclaration
    source_digest: str
    duration_ms: int
    minimum_score: float
    windows: tuple[AudioEventWindow, ...]

    def __post_init__(self) -> None:
        if type(self.declaration) is not AudioEventDeclaration:
            raise AudioEventError("audio_event_declaration_invalid")
        self.declaration.__post_init__()
        if not _digest(self.source_digest):
            raise AudioEventError("audio_event_source_digest_invalid")
        if not _score(self.minimum_score) or self.minimum_score == 0:
            raise AudioEventError("audio_event_threshold_invalid")
        plan = _plan(self.declaration, self.duration_ms)
        if (
            self.duration_ms * self.declaration.sample_rate_hz % 1_000
            or type(self.windows) is not tuple
            or len(self.windows) != plan.window_count
        ):
            raise AudioEventError("audio_event_window_bounds_invalid")
        for expected, window in zip(plan.windows, self.windows, strict=True):
            if type(window) is not AudioEventWindow or (
                window.window_index,
                window.onset_ms,
                window.offset_ms,
            ) != (expected.window_index, expected.start_ms, expected.end_ms):
                raise AudioEventError("audio_event_window_bounds_invalid")
            if set(window.label_scores).difference(self.declaration.labels):
                raise AudioEventError("audio_event_undeclared_label")
        object.__setattr__(self, "minimum_score", float(self.minimum_score))

    @property
    def events(self) -> tuple[AudioEvent, ...]:
        """Merge consecutive qualifying overlapping/touching windows per label."""
        return _merge(self.windows, self.minimum_score)

    def to_dict(self) -> dict[str, Any]:
        """Serialize protected result metadata with no audio or input paths."""
        return {
            "schema_version": AUDIO_EVENTS_SCHEMA_VERSION,
            "notice_id": self.notice_id,
            "review_required": self.review_required,
            "declaration": self.declaration.to_dict(),
            "provenance": {
                "source_digest": self.source_digest,
                "declaration_digest": self.declaration.digest,
            },
            "duration_ms": self.duration_ms,
            "minimum_score": self.minimum_score,
            "windows": [window.to_dict() for window in self.windows],
            "events": [event.to_dict() for event in self.events],
        }

    def to_json(self) -> str:
        """Return deterministic JSON; do not log protected result metadata."""
        return _json(self.to_dict())

    @classmethod
    def from_dict(cls, data: Any) -> AudioEventResult:
        """Reject altered safety flags, provenance, window plans and derived events."""
        data = _object(
            data,
            {
                "schema_version",
                "notice_id",
                "review_required",
                "declaration",
                "provenance",
                "duration_ms",
                "minimum_score",
                "windows",
                "events",
            },
        )
        if (
            data["schema_version"] != AUDIO_EVENTS_SCHEMA_VERSION
            or data["notice_id"] != AUDIO_EVENT_NOTICE_ID
            or data["review_required"] is not True
        ):
            raise AudioEventError("audio_event_safety_fields_invalid")
        declaration = AudioEventDeclaration.from_dict(data["declaration"])
        provenance = _object(
            data["provenance"], {"source_digest", "declaration_digest"}
        )
        if provenance["declaration_digest"] != declaration.digest:
            raise AudioEventError("audio_event_declaration_digest_mismatch")
        windows = data["windows"]
        if type(windows) is not list or len(windows) > MAX_AUDIO_WINDOW_COUNT:
            raise AudioEventError("audio_event_window_bounds_invalid")
        result = cls(
            declaration,
            provenance["source_digest"],
            data["duration_ms"],
            data["minimum_score"],
            tuple(AudioEventWindow.from_dict(w) for w in windows),
        )
        events = data["events"]
        if (
            type(events) is not list
            or len(events) > MAX_AUDIO_WINDOW_COUNT * _MAX_LABELS
            or tuple(AudioEvent.from_dict(event) for event in events) != result.events
        ):
            raise AudioEventError("audio_event_derived_events_invalid")
        return result

    def report(self) -> dict[str, Any]:
        """Return aggregate event counts and abstention codes; never window scores."""
        labels = Counter(event.label for event in self.events)
        abstentions = Counter(
            window.abstention.value
            for window in self.windows
            if window.abstention is not None
        )
        return {
            "schema_version": AUDIO_EVENTS_SCHEMA_VERSION,
            "notice_id": self.notice_id,
            "review_required": True,
            "provenance": {
                "source_digest": self.source_digest,
                "declaration_digest": self.declaration.digest,
            },
            "label_counts": dict(sorted(labels.items())),
            "abstention_counts": dict(sorted(abstentions.items())),
        }


def _declaration(classifier: AudioEventClassifier) -> AudioEventDeclaration:
    try:
        declaration: AudioEventDeclaration | None = classifier.declaration
    except Exception:
        declaration = None
    if type(declaration) is not AudioEventDeclaration:
        raise AudioEventError("audio_event_declaration_invalid")
    declaration.__post_init__()
    return declaration


def _classify(
    classifier: AudioEventClassifier,
    samples: tuple[float, ...],
    declaration: AudioEventDeclaration,
) -> Mapping[str, float] | AudioEventAbstention:
    if _declaration(classifier) != declaration:
        raise AudioEventError("audio_event_declaration_changed")
    too_many = False
    try:
        response: Mapping[str, float] | AudioEventAbstention | None = (
            classifier.classify(samples)
        )
        if isinstance(response, Mapping):
            too_many = len(response) > _MAX_LABELS
            if not too_many:
                response = dict(response)
    except Exception:
        # Fail outside the handler to avoid retaining a backend exception/value.
        response = None
    if response is None:
        raise AudioEventError("audio_event_provider_failure")
    if too_many:
        raise AudioEventError("audio_event_labels_invalid")
    if _declaration(classifier) != declaration:
        raise AudioEventError("audio_event_declaration_changed")
    if type(response) is AudioEventAbstention:
        return response
    if type(response) is not dict:
        raise AudioEventError("audio_event_response_invalid")
    if not all(
        type(label) is str and label in declaration.labels for label in response
    ):
        raise AudioEventError("audio_event_undeclared_label")
    if not all(_score(score) for score in response.values()):
        raise AudioEventError("audio_event_score_invalid")
    return response


def classify_audio_events(
    classifier: AudioEventClassifier,
    samples: tuple[float, ...],
    *,
    sample_rate_hz: int,
    source_digest: str,
    minimum_score: float,
) -> AudioEventResult:
    """Classify caller-owned, normalized mono PCM with a local declared backend.

    The source digest is caller-supplied provenance, not authentication. The
    caller chooses a score threshold for candidate grouping, not diagnosis.
    Input length and all planned boundaries must represent whole milliseconds
    exactly. Neither the result nor the report retains any sample values.
    """
    declaration = _declaration(classifier)
    if not _integer(
        sample_rate_hz, declaration.sample_rate_hz, declaration.sample_rate_hz
    ):
        raise AudioEventError("audio_event_sample_rate_mismatch")
    if not _digest(source_digest):
        raise AudioEventError("audio_event_source_digest_invalid")
    if not _score(minimum_score) or minimum_score == 0:
        raise AudioEventError("audio_event_threshold_invalid")
    if type(samples) is not tuple or len(samples) * 1_000 % sample_rate_hz:
        raise AudioEventError("audio_event_pcm_invalid")
    duration_ms = len(samples) * 1_000 // sample_rate_hz
    plan = _plan(declaration, duration_ms)
    if not all(
        type(sample) in (int, float) and -1 <= sample <= 1 and math.isfinite(sample)
        for sample in samples
    ):
        raise AudioEventError("audio_event_pcm_invalid")
    windows: list[AudioEventWindow] = []
    for window in plan.windows:
        start = window.start_ms * sample_rate_hz // 1_000
        stop = window.end_ms * sample_rate_hz // 1_000
        response = _classify(classifier, samples[start:stop], declaration)
        if isinstance(response, AudioEventAbstention):
            scores: Mapping[str, float] = {}
            abstention = response
        else:
            scores = response
            abstention = None
        windows.append(
            AudioEventWindow(
                window.window_index, window.start_ms, window.end_ms, scores, abstention
            )
        )
    return AudioEventResult(
        declaration, source_digest, duration_ms, minimum_score, tuple(windows)
    )

"""One-pass redaction of PII and secrets with a single merged span set.

:func:`redact` runs the PII de-identification pipeline and the deterministic
secret detector (:mod:`openmed.core.secrets`) over the same input, reconciles
their spans into one non-overlapping set, and rebuilds the output from the
original text in a single pass. Callers get one redacted string, one list of
offsets into the input, and one set of counts instead of two passes with two
offset systems.

Overlap resolution is deterministic. Inside the PII pass, the pipeline's own
resolver (:func:`openmed.core.quality_gates.resolve_overlapping_entities`)
still decides between model and sweep spans. Across detectors, a secret finding
wins over a PII span with a credential label (``API_KEY``, ``PASSWORD``,
``PIN`` and similar); otherwise the longer span wins, then the secret detector,
then the higher confidence, the earliest start and the input order. The winner
decides the label, source and replacement of the merged span, and the merged
span covers every character that either detector flagged, so a losing span
never leaves part of a credential or identifier in clear.

Only value-free metadata leaves this module: labels, offsets, detector names,
replacement lengths and counts. :attr:`RedactionResult.report` never contains
source text or replacement text.

Example:
    >>> from openmed.core.redact import redact
    >>> result = redact("token=" + "hf_" + "A" * 24, pii=False)
    >>> result.text
    'token=[ACCESS_TOKEN]'
    >>> result.report["secret_counts"]
    {'access_token': 1}
"""

from __future__ import annotations

import math
import operator
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Final, Sequence

from .errors import InferenceError, InputError
from .secrets import SecretFinding, detect_secrets

PII_SOURCE: Final = "pii"
"""Source name for spans produced by the PII de-identification pipeline."""

SECRETS_SOURCE: Final = "secrets"
"""Source name for spans produced by :mod:`openmed.core.secrets`."""

REDACTION_METHODS: Final[tuple[str, ...]] = (
    "mask",
    "aadhaar_mask",
    "remove",
    "replace",
    "hash",
    "shift_dates",
    "format_preserve",
)
"""Methods accepted by :func:`redact`; they match :func:`openmed.deidentify`."""

_SOURCE_RANKS: Final = {SECRETS_SOURCE: 0, PII_SOURCE: 1}
_SAFE_LABEL: Final = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_UNKNOWN_LABEL: Final = "UNKNOWN"

# Canonical PII labels that name credential material. A secret finding that
# overlaps one of these wins regardless of span length.
_CREDENTIAL_CANONICAL_LABELS: Final = frozenset({"API_KEY", "PASSWORD", "PIN"})
# Raw model labels outside the canonical taxonomy that also name credentials.
_CREDENTIAL_RAW_LABELS: Final = frozenset(
    {
        "ACCESS_KEY",
        "ACCESS_TOKEN",
        "API_KEY",
        "API_TOKEN",
        "AUTH_TOKEN",
        "BEARER_TOKEN",
        "CLIENT_SECRET",
        "CREDENTIAL",
        "CREDENTIALS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PIN",
        "PRIVATE_KEY",
        "SECRET",
        "SECRET_KEY",
        "TOKEN",
    }
)


@dataclass(frozen=True, slots=True)
class RedactionSpan:
    """One merged, value-free redaction span.

    Attributes:
        label: Label of the winning detection. PII spans keep the detector's
            label; secret spans use the upper-cased secret category, such as
            ``ACCESS_TOKEN`` or ``PRIVATE_KEY``.
        start: Inclusive start offset into the input text.
        end: Exclusive end offset into the input text.
        source: Detector that won the span: ``"pii"`` or ``"secrets"``.
        replacement_length: Length of the text written in place of the span.
    """

    label: str
    start: int
    end: int
    source: str
    replacement_length: int

    def to_dict(self) -> dict[str, Any]:
        """Return the span's safe fields as a JSON-ready mapping."""
        return {
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "source": self.source,
            "replacement_length": self.replacement_length,
        }


@dataclass(frozen=True)
class RedactionResult:
    """Redacted text plus a merged, value-free span set.

    Attributes:
        text: The redacted text. It is the only field that carries content, and
            it is excluded from :attr:`report` and from ``repr()``.
        spans: Non-overlapping merged spans in input order, with offsets into
            the original input text.
        method: Redaction method that was applied.
        detectors: Detectors that ran, in a fixed order.
        overlaps_resolved: Number of detections absorbed into another span by
            cross-detector overlap resolution.
    """

    text: str
    spans: tuple[RedactionSpan, ...]
    method: str
    detectors: tuple[str, ...]
    overlaps_resolved: int = 0

    @property
    def redacted_text(self) -> str:
        """Return the redacted text; an alias of :attr:`text`."""
        return self.text

    @property
    def label_counts(self) -> dict[str, int]:
        """Return merged span counts by label, sorted by label."""
        return dict(sorted(Counter(span.label for span in self.spans).items()))

    @property
    def source_counts(self) -> dict[str, int]:
        """Return merged span counts by winning detector."""
        counts = Counter(span.source for span in self.spans)
        return {source: counts.get(source, 0) for source in self.detectors}

    @property
    def secret_counts(self) -> dict[str, int]:
        """Return secret span counts by secret category, sorted by category."""
        return dict(
            sorted(
                Counter(
                    span.label.lower()
                    for span in self.spans
                    if span.source == SECRETS_SOURCE
                ).items()
            )
        )

    @property
    def report(self) -> dict[str, Any]:
        """Return a value-free summary without source or replacement text."""
        return {
            "method": self.method,
            "detectors": list(self.detectors),
            "total_spans": len(self.spans),
            "label_counts": self.label_counts,
            "source_counts": self.source_counts,
            "secret_counts": self.secret_counts,
            "overlaps_resolved": self.overlaps_resolved,
            "spans": [span.to_dict() for span in self.spans],
        }

    def __repr__(self) -> str:
        """Return a representation that omits the redacted text."""
        return (
            f"RedactionResult(method={self.method!r}, "
            f"detectors={self.detectors!r}, total_spans={len(self.spans)}, "
            f"label_counts={self.label_counts!r})"
        )


@dataclass(frozen=True, slots=True)
class _Candidate:
    """A detection before cross-detector overlap resolution."""

    start: int
    end: int
    label: str
    source: str
    replacement: str
    credential: bool
    redacts: bool
    confidence: float
    order: int


def redact(
    text: str,
    *,
    pii: bool = True,
    secrets: bool = True,
    method: str = "mask",
    model_name: str | None = None,
    confidence_threshold: float = 0.7,
    lang: str = "en",
    policy: str | None = None,
    use_safety_sweep: bool = True,
    keep_year: bool = False,
    consistent: bool = False,
    seed: int | None = None,
    locale: str | None = None,
    config: Any | None = None,
    loader: Any | None = None,
    deidentify_fn: Callable[..., Any] | None = None,
    secret_findings: Sequence[SecretFinding] | None = None,
) -> RedactionResult:
    """Redact PII and secrets in one call with a single merged span set.

    The PII pass uses :func:`openmed.deidentify` and the secret pass uses
    :func:`openmed.core.secrets.detect_secrets`. Their spans are reconciled
    into one non-overlapping set and the output is rebuilt from ``text`` in a
    single pass, so every reported offset refers to the original input.

    Overlaps across detectors resolve deterministically: a secret finding wins
    over a PII span with a credential label (for example ``API_KEY`` or
    ``PASSWORD``); otherwise the longer span wins, then the secret detector,
    then the higher confidence and the earlier start. The merged span covers
    every character that either detector flagged.

    PII spans use the replacement the PII pipeline produced for ``method``.
    Secret spans are always masked with a category placeholder such as
    ``[ACCESS_TOKEN]``, or removed with ``method="remove"``: a surrogate
    credential is never useful and a hash of a credential would let anyone
    holding a guess confirm it.

    With ``pii=False`` no model is loaded and no network access is needed; the
    secret detector is local and deterministic. The PII pass is also skipped
    for empty or whitespace-only input.

    Args:
        text: Input text to redact.
        pii: Run the PII de-identification pipeline.
        secrets: Run the deterministic secret detector.
        method: Redaction method for PII spans, as for
            :func:`openmed.deidentify`.
        model_name: PII model or local model path. ``None`` uses the
            pipeline default.
        confidence_threshold: Minimum PII model confidence.
        lang: Language hint for PII detection and replacement.
        policy: Optional privacy policy profile name.
        use_safety_sweep: Run the deterministic structured-identifier sweep in
            the PII pass.
        keep_year: Keep the year in dates where the method allows it.
        consistent: Reuse one surrogate per source value within the call.
        seed: Optional deterministic seed for replacements and date shifting.
        locale: Optional Faker locale for replacement methods.
        config: Optional :class:`openmed.OpenMedConfig` override.
        loader: Optional shared model loader to reuse warmed pipelines.
        deidentify_fn: Optional callable with the :func:`openmed.deidentify`
            signature used instead of the default PII pipeline, for example a
            pre-warmed pipeline or a test double.
        secret_findings: Optional precomputed secret findings with offsets into
            ``text``, used instead of running the detector. A caller that splits
            a document into units can scan the whole document once, so
            multi-line secrets such as private-key blocks stay covered, and pass
            each unit its clipped findings. Ignored when ``secrets`` is false.

    Returns:
        A :class:`RedactionResult` with the redacted text, the merged spans and
        value-free counts.

    Raises:
        InputError: If ``text`` is not a string, ``method`` is unsupported,
            both detectors are disabled, or ``secret_findings`` holds an item
            that is not a :class:`~openmed.core.secrets.SecretFinding` inside
            ``text``.
        InferenceError: If the PII pass returns offsets that do not fit the
            input, so the text cannot be redacted safely.

    Example:
        >>> import openmed
        >>> result = openmed.redact(
        ...     "Authorization: Bearer " + "A" * 24,
        ...     pii=False,
        ... )
        >>> result.text
        'Authorization: Bearer [AUTHORIZATION_HEADER]'
        >>> [span.source for span in result.spans]
        ['secrets']
    """
    if not isinstance(text, str):
        raise InputError("Redaction input must be a string.")
    if method not in REDACTION_METHODS:
        raise InputError(
            "Unsupported redaction method.",
            details={"supported_methods": list(REDACTION_METHODS)},
        )
    if not pii and not secrets:
        raise InputError("Enable at least one detector: pii or secrets.")

    detectors = tuple(
        source
        for source, enabled in ((PII_SOURCE, pii), (SECRETS_SOURCE, secrets))
        if enabled
    )
    candidates: list[_Candidate] = []
    if pii and text.strip():
        candidates.extend(
            _pii_candidates(
                text,
                method=method,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                lang=lang,
                policy=policy,
                use_safety_sweep=use_safety_sweep,
                keep_year=keep_year,
                consistent=consistent,
                seed=seed,
                locale=locale,
                config=config,
                loader=loader,
                deidentify_fn=deidentify_fn,
            )
        )
    if secrets:
        if secret_findings is None:
            findings: Sequence[SecretFinding] = detect_secrets(text)
        else:
            findings = _checked_findings(text, secret_findings)
        candidates.extend(
            _secret_candidates(
                text,
                findings,
                method=method,
                order_offset=len(candidates),
            )
        )

    merged, overlaps_resolved = _merge_candidates(candidates)
    return RedactionResult(
        text=_apply(text, merged),
        spans=tuple(
            RedactionSpan(
                label=candidate.label,
                start=candidate.start,
                end=candidate.end,
                source=candidate.source,
                replacement_length=len(candidate.replacement),
            )
            for candidate in merged
        ),
        method=method,
        detectors=detectors,
        overlaps_resolved=overlaps_resolved,
    )


def _pii_candidates(
    text: str,
    *,
    method: str,
    model_name: str | None,
    confidence_threshold: float,
    lang: str,
    policy: str | None,
    use_safety_sweep: bool,
    keep_year: bool,
    consistent: bool,
    seed: int | None,
    locale: str | None,
    config: Any | None,
    loader: Any | None,
    deidentify_fn: Callable[..., Any] | None,
) -> list[_Candidate]:
    """Run the PII pass and convert its entities to source-offset candidates."""
    if deidentify_fn is None:
        from . import pii as pii_module

        deidentify_fn = pii_module.deidentify

    options: dict[str, Any] = {
        "method": method,
        "confidence_threshold": confidence_threshold,
        "keep_year": keep_year,
        "config": config,
        "policy": policy,
        "lang": lang,
        "use_safety_sweep": use_safety_sweep,
        "consistent": consistent,
        "seed": seed,
        "locale": locale,
    }
    if model_name is not None:
        options["model_name"] = model_name
    if loader is not None:
        options["loader"] = loader
    result = deidentify_fn(text, **options)

    shift = _source_shift(text, getattr(result, "original_text", None))
    candidates: list[_Candidate] = []
    for order, entity in enumerate(getattr(result, "pii_entities", ()) or ()):
        start = _offset(getattr(entity, "start", None))
        end = _offset(getattr(entity, "end", None))
        if start is None or end is None:
            raise InferenceError("The PII pass returned a span without offsets.")
        start += shift
        end += shift
        if start < 0 or end < start or end > len(text):
            raise InferenceError(
                "The PII pass returned a span outside the input.",
                details={"input_length": len(text)},
            )
        if start == end:
            continue
        raw_label = getattr(entity, "label", None)
        label = _safe_label(raw_label)
        replacement = getattr(entity, "redacted_text", None)
        if not isinstance(replacement, str):
            replacement = "" if method == "remove" else f"[{label}]"
        candidates.append(
            _Candidate(
                start=start,
                end=end,
                label=label,
                source=PII_SOURCE,
                replacement=replacement,
                credential=_is_credential_label(
                    raw_label,
                    getattr(entity, "canonical_label", None),
                ),
                redacts=replacement != text[start:end],
                confidence=_confidence(getattr(entity, "confidence", None)),
                order=order,
            )
        )
    return candidates


def _secret_candidates(
    text: str,
    findings: Sequence[SecretFinding],
    *,
    method: str,
    order_offset: int,
) -> list[_Candidate]:
    """Convert raw-value-free secret findings to masked candidates."""
    candidates: list[_Candidate] = []
    for index, finding in enumerate(findings):
        start, end = finding.offset
        if end > len(text):
            raise InferenceError(
                "The secret pass returned a span outside the input.",
                details={"input_length": len(text)},
            )
        label = finding.category.upper()
        candidates.append(
            _Candidate(
                start=start,
                end=end,
                label=label,
                source=SECRETS_SOURCE,
                replacement="" if method == "remove" else f"[{label}]",
                credential=True,
                redacts=True,
                confidence=1.0,
                order=order_offset + index,
            )
        )
    return candidates


def _checked_findings(
    text: str,
    findings: Sequence[SecretFinding],
) -> list[SecretFinding]:
    """Validate caller-supplied findings before they drive redaction."""
    checked = list(findings)
    for finding in checked:
        if not isinstance(finding, SecretFinding):
            raise InputError("Secret findings must be SecretFinding records.")
        if finding.end > len(text):
            raise InputError(
                "A secret finding lies outside the input.",
                details={"input_length": len(text)},
            )
    return checked


def _merge_candidates(
    candidates: Sequence[_Candidate],
) -> tuple[list[_Candidate], int]:
    """Collapse overlapping candidates into one span per overlap cluster."""
    ordered = sorted(candidates, key=lambda item: (item.start, item.end, item.order))
    clusters: list[list[_Candidate]] = []
    cluster_end = -1
    for candidate in ordered:
        if clusters and candidate.start < cluster_end:
            clusters[-1].append(candidate)
            cluster_end = max(cluster_end, candidate.end)
            continue
        clusters.append([candidate])
        cluster_end = candidate.end

    merged: list[_Candidate] = []
    absorbed = 0
    for cluster in clusters:
        if len(cluster) == 1:
            merged.append(cluster[0])
            continue
        absorbed += len(cluster) - 1
        winner = _cluster_winner(cluster)
        merged.append(
            _Candidate(
                start=min(item.start for item in cluster),
                end=max(item.end for item in cluster),
                label=winner.label,
                source=winner.source,
                replacement=winner.replacement,
                credential=winner.credential,
                redacts=winner.redacts,
                confidence=winner.confidence,
                order=winner.order,
            )
        )
    return merged, absorbed


def _cluster_winner(cluster: Sequence[_Candidate]) -> _Candidate:
    """Pick the detection that names an overlap cluster."""
    secret_spans = [item for item in cluster if item.source == SECRETS_SOURCE]
    credential_pii = any(
        item.source == PII_SOURCE and item.credential for item in cluster
    )
    pool = secret_spans if secret_spans and credential_pii else list(cluster)
    return min(
        pool,
        key=lambda item: (
            # A span whose replacement equals its source never names a cluster
            # that also holds a secret, or the secret would stay in clear.
            bool(secret_spans) and not item.redacts,
            -(item.end - item.start),
            _SOURCE_RANKS.get(item.source, len(_SOURCE_RANKS)),
            -item.confidence,
            item.start,
            item.order,
        ),
    )


def _apply(text: str, spans: Sequence[_Candidate]) -> str:
    """Rebuild the output from the source text and the merged spans."""
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for span in spans:
        parts.append(text[cursor : span.start])
        parts.append(span.replacement)
        cursor = span.end
    parts.append(text[cursor:])

    # Match the PII pipeline: drop bidi controls orphaned by a replacement.
    from .rtl_render import strip_unbalanced_bidi_controls

    return strip_unbalanced_bidi_controls("".join(parts))


def _source_shift(text: str, original: Any) -> int:
    """Return the offset of the PII pass's text inside the caller's text."""
    if not isinstance(original, str) or original == text:
        return 0
    if original == text.strip():
        return len(text) - len(text.lstrip())
    raise InferenceError(
        "The PII pass returned text that does not match the input.",
        details={"input_length": len(text)},
    )


def _is_credential_label(raw_label: Any, canonical_label: Any) -> bool:
    """Return whether a PII label names credential material."""
    if isinstance(canonical_label, str) and canonical_label:
        canonical = canonical_label
    else:
        from .labels import normalize_label

        canonical = normalize_label(str(raw_label or ""))
    if canonical in _CREDENTIAL_CANONICAL_LABELS:
        return True
    raw = re.sub(r"[^A-Z0-9]+", "_", str(raw_label or "").upper()).strip("_")
    raw = re.sub(r"^[BIES]_", "", raw)
    return raw in _CREDENTIAL_RAW_LABELS


def _safe_label(value: Any) -> str:
    label = str(value or _UNKNOWN_LABEL)
    return label if _SAFE_LABEL.fullmatch(label) else _UNKNOWN_LABEL


def _offset(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


def _confidence(value: Any) -> float:
    if isinstance(value, bool):
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return parsed if math.isfinite(parsed) else 0.0


__all__ = [
    "PII_SOURCE",
    "REDACTION_METHODS",
    "RedactionResult",
    "RedactionSpan",
    "SECRETS_SOURCE",
    "redact",
]

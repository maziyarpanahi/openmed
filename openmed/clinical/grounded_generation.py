"""One grounded-generation envelope for every generative capability.

A :class:`GroundedGeneration` envelope carries the generated claims that may
be released, each bound to one or more evidence references inside a single
source artifact, together with withheld-claim counts by fixed reason, an
optional shared abstention record, the declared regulatory tier, the notice
for that tier and ``review_required=True``. Gates and kits can then treat
summaries, extraction and visual answers alike.

Evidence references are :class:`~openmed.core.schemas.evidence_ref.EvidenceRef`
records wrapped in :class:`GroundedEvidence`:

* text sources use ``text_span`` references whose ``location`` holds
  ``[start, end)`` Unicode scalar offsets into the source and whose ``digest``
  is the SHA-256 of the covered source text;
* image sources use ``digest`` references to the whole image plus a
  ``box`` of half-open pixel coordinates, because ``EvidenceRef`` schema
  version 1 has no image-region kind.

Every reference also carries the source's opaque ``locator``
(``src_<hex of the source SHA-256>``), so a reference into another document
is detectable without the text.

Claim text is protected in-memory output. :meth:`GroundedGeneration.to_json`
emits offsets, digests, counts and controlled codes only and never claim or
source text; :meth:`GroundedGeneration.from_json` parses that value-free form
back into an envelope whose claims carry ``text=None``. Errors carry a stable
reason code and, for known fields, the field name, never an input value.

The envelope works over plain claim and evidence types, so it needs no
generative runtime protocol. It makes no network call, loads no model and
never triggers a clinical action.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from openmed.core.decoding.quotes import (
    QUOTE_AMBIGUOUS,
    QUOTE_NOT_FOUND,
    QuoteResolutionCode,
    resolve_quote_span,
)
from openmed.core.disclaimer import OpenMedDisclaimer, multimodal_disclaimers
from openmed.core.disclaimer import notice_catalog as _notice_catalog
from openmed.core.errors import LegacyRootedError
from openmed.core.intended_use import (
    IntendedUseError,
    RegulatoryTier,
    load_intended_use_registry,
)
from openmed.core.portable_bundle import MAX_SAFE_INTEGER, canonical_json_bytes
from openmed.core.schemas.evidence_ref import (
    EVIDENCE_REF_KIND_DIGEST,
    EVIDENCE_REF_KIND_TEXT_SPAN,
    EvidenceRef,
    EvidenceRefError,
    canonical_digest,
    sha256_digest,
    strict_json_object,
)
from openmed.multimodal.abstention import (
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
    AbstentionValidationError,
)

if TYPE_CHECKING:
    from openmed.clinical.summarize_backends import (
        BriefGenerationEvidence,
        BriefGenerationResult,
    )
    from openmed.mlx.maple import MapleTaskResult
    from openmed.multimodal.vision.providers.base import VLMRequest, VLMResult

__all__ = [
    "GROUNDED_GENERATION_ERROR_CODES",
    "GROUNDED_GENERATION_SCHEMA_NAME",
    "GROUNDED_GENERATION_SCHEMA_VERSION",
    "MAX_CLAIMS",
    "MAX_EVIDENCE_PER_CLAIM",
    "QUOTE_AMBIGUOUS",
    "QUOTE_NOT_FOUND",
    "QUOTE_RESOLUTION_CODES",
    "QUOTE_WITHHELD_REASONS",
    "RELEASED_SUPPORT_STATES",
    "SOURCE_KINDS",
    "SUPPORT_STATES",
    "VERIFICATION_MODES",
    "WITHHELD_REASONS",
    "GroundedClaim",
    "GroundedEvidence",
    "GroundedGeneration",
    "GroundedGenerationError",
    "GroundingSource",
    "grounded_from_brief_generation",
    "grounded_from_maple_result",
    "grounded_from_vlm_result",
    "image_region_evidence",
    "locator_for_digest",
    "resolve_quoted_evidence",
    "text_span_evidence",
]

GROUNDED_GENERATION_SCHEMA_NAME: Final = "grounded_generation"
GROUNDED_GENERATION_SCHEMA_VERSION: Final = 1

SOURCE_KIND_TEXT: Final = "text"
SOURCE_KIND_IMAGE: Final = "image"
SOURCE_KINDS: Final = (SOURCE_KIND_TEXT, SOURCE_KIND_IMAGE)
"""Kinds of source artifact a claim may cite."""

TEXT_EVIDENCE_TYPE: Final = "text"
IMAGE_EVIDENCE_TYPE: Final = "image"

SUPPORT_STATES: Final = ("unverified", "supported", "contradicted", "unresolved")
"""Claim support states.

``unverified`` means no entailment check ran; ``supported``, ``contradicted``
and ``unresolved`` are outcomes of an optional local NLI check.
"""

RELEASED_SUPPORT_STATES: Final = ("unverified", "supported")
"""Support states a released claim may carry."""

VERIFICATION_MODES: Final = ("none", "local_nli")
"""How released claims were checked: ``none`` or a caller-supplied local NLI."""

_VERIFICATION_SUPPORT: Final = MappingProxyType(
    {"none": "unverified", "local_nli": "supported"}
)

WITHHELD_REASONS: Final = (
    "contradicted",
    "foreign_source",
    "quote_ambiguous",
    "quote_not_found",
    "uncited",
    "unresolved",
)
"""Closed set of reasons a generated claim is withheld, in serialized order.

``uncited``: the claim carries no evidence reference. ``foreign_source``: a
reference points into another artifact. ``quote_ambiguous`` and
``quote_not_found``: model-quoted evidence did not resolve to exactly one
source location. ``contradicted`` and ``unresolved``: the local NLI check did
not find the cited spans entail the claim.
"""

QUOTE_RESOLUTION_CODES: Final = (QUOTE_AMBIGUOUS, QUOTE_NOT_FOUND)
"""Fixed codes :func:`resolve_quoted_evidence` returns instead of a reference."""

QUOTE_WITHHELD_REASONS: Final = MappingProxyType(
    {QUOTE_AMBIGUOUS: "quote_ambiguous", QUOTE_NOT_FOUND: "quote_not_found"}
)
"""Withheld-claim reason for each quote resolution code."""

MAX_CLAIMS: Final = 256
MAX_EVIDENCE_PER_CLAIM: Final = 64
_MAX_CLAIM_CHARS: Final = 65_536
_MAX_IMAGE_EDGE: Final = 65_536

GROUNDED_GENERATION_ERROR_CODES: Final = frozenset(
    {
        "abstention_invalid",
        "abstention_required",
        "abstention_with_claims",
        "adapter_input_invalid",
        "capability_invalid",
        "claim_digest_mismatch",
        "claim_invalid",
        "claim_limit_exceeded",
        "claim_text_invalid",
        "claim_unbound",
        "claims_invalid",
        "envelope_invalid",
        "evidence_invalid",
        "evidence_limit_exceeded",
        "field_missing",
        "field_null",
        "field_unknown",
        "notice_invalid",
        "record_invalid",
        "reference_foreign_source",
        "reference_kind_mismatch",
        "reference_mismatch",
        "reference_out_of_bounds",
        "reference_unknown",
        "regulatory_tier_invalid",
        "regulatory_tier_missing",
        "request_mismatch",
        "review_required",
        "schema_version_unsupported",
        "source_invalid",
        "support_invalid",
        "task_not_supported",
        "verification_invalid",
        "withheld_invalid",
    }
)
"""Closed set of stable :attr:`GroundedGenerationError.reason_code` values."""

_TOKEN_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")
_CAPABILITY_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}(?:\.[a-z][a-z0-9_]{0,63})?")
_SHA256_RE: Final = re.compile(r"sha256:[0-9a-f]{64}")
_HEX_RE: Final = re.compile(r"[0-9a-f]{64}")
_MEDIA_TYPES: Final = frozenset({"image/jpeg", "image/png", "image/webp"})


class GroundedGenerationError(ValueError, LegacyRootedError):
    """Value-free failure to build or parse a grounded-generation envelope.

    Attributes:
        reason_code: Stable code from :data:`GROUNDED_GENERATION_ERROR_CODES`;
            an unknown code falls back to ``envelope_invalid``.
        field: Name of the offending known field, or ``None``.
    """

    def __init__(
        self, reason_code: str = "envelope_invalid", field: str | None = None
    ) -> None:
        code = (
            reason_code
            if type(reason_code) is str
            and reason_code in GROUNDED_GENERATION_ERROR_CODES
            else "envelope_invalid"
        )
        self.reason_code = code
        self.field = field if type(field) is str else None
        super().__init__(code if self.field is None else f"{self.field}: {code}")


@dataclass(frozen=True, slots=True)
class GroundingSource:
    """Value-free descriptor of the one artifact an envelope's claims may cite.

    Build instances with :meth:`for_text` or :meth:`for_image`. The source
    content itself is never stored.

    Attributes:
        kind: ``text`` or ``image``.
        digest: ``sha256:<hex>`` of the UTF-8 text or of the encoded image.
        length: Text length in Unicode scalars; ``None`` for images.
        width: Image width in pixels; ``None`` for text.
        height: Image height in pixels; ``None`` for text.
        media_type: Encoded image media type; ``None`` for text.
    """

    kind: str
    digest: str
    length: int | None = None
    width: int | None = None
    height: int | None = None
    media_type: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            raise GroundedGenerationError("source_invalid", "kind")
        if type(self.digest) is not str or not _SHA256_RE.fullmatch(self.digest):
            raise GroundedGenerationError("source_invalid", "digest")
        if self.kind == SOURCE_KIND_TEXT:
            if not _is_int(self.length, 0, MAX_SAFE_INTEGER):
                raise GroundedGenerationError("source_invalid", "length")
            if (self.width, self.height, self.media_type) != (None, None, None):
                raise GroundedGenerationError("source_invalid")
            return
        if self.length is not None:
            raise GroundedGenerationError("source_invalid", "length")
        for name in ("width", "height"):
            if not _is_int(getattr(self, name), 1, _MAX_IMAGE_EDGE):
                raise GroundedGenerationError("source_invalid", name)
        if self.media_type not in _MEDIA_TYPES:
            raise GroundedGenerationError("source_invalid", "media_type")

    @classmethod
    def for_text(cls, text: str) -> GroundingSource:
        """Describe a text source by its digest and Unicode scalar length.

        Args:
            text: The exact source text the claims cite. It is hashed and
                measured, never stored.

        Returns:
            A ``text`` source descriptor.
        """

        return cls(SOURCE_KIND_TEXT, _text_digest(text, "source_invalid"), len(text))

    @classmethod
    def for_image(
        cls, digest: str, *, width: int, height: int, media_type: str
    ) -> GroundingSource:
        """Describe an encoded image source.

        Args:
            digest: SHA-256 of the encoded bytes, bare hex or ``sha256:<hex>``.
            width: Declared width in pixels.
            height: Declared height in pixels.
            media_type: ``image/png``, ``image/jpeg`` or ``image/webp``.

        Returns:
            An ``image`` source descriptor.
        """

        if type(digest) is str and _HEX_RE.fullmatch(digest):
            digest = f"sha256:{digest}"
        return cls(
            SOURCE_KIND_IMAGE,
            digest,
            width=width,
            height=height,
            media_type=media_type,
        )

    @property
    def locator(self) -> str:
        """Opaque locator every evidence reference into this source carries."""

        return locator_for_digest(self.digest)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON object; members that do not apply are omitted."""

        payload: dict[str, Any] = {"digest": self.digest, "kind": self.kind}
        if self.kind == SOURCE_KIND_TEXT:
            payload["length"] = self.length
        else:
            payload.update(
                {
                    "height": self.height,
                    "media_type": self.media_type,
                    "width": self.width,
                }
            )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GroundingSource:
        """Parse one strict source mapping."""

        if not isinstance(payload, Mapping):
            raise GroundedGenerationError("source_invalid", "source")
        kind = payload.get("kind")
        expected = (
            {"digest", "kind", "length"}
            if kind == SOURCE_KIND_TEXT
            else {"digest", "height", "kind", "media_type", "width"}
        )
        _require_keys(payload, expected, frozenset())
        return cls(
            kind=kind,
            digest=payload["digest"],
            length=payload.get("length"),
            width=payload.get("width"),
            height=payload.get("height"),
            media_type=payload.get("media_type"),
        )


def locator_for_digest(digest: str) -> str:
    """Return the opaque ``src_<hex>`` locator for a ``sha256:`` source digest.

    Args:
        digest: ``sha256:<hex>`` digest of a source artifact.

    Returns:
        The locator text-span and image references into that source carry.
    """

    if type(digest) is not str or not _SHA256_RE.fullmatch(digest):
        raise GroundedGenerationError("source_invalid", "digest")
    return f"src_{digest.removeprefix('sha256:')}"


@dataclass(frozen=True, slots=True)
class GroundedEvidence:
    """One evidence reference a claim cites.

    Attributes:
        ref: Text-span reference (``kind="text_span"``) for text sources, or a
            whole-image ``digest`` reference for image sources.
        box: ``(x0, y0, x1, y1)`` half-open pixel rectangle for image
            references; ``None`` for text spans.
    """

    ref: EvidenceRef
    box: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        if type(self.ref) is not EvidenceRef or self.ref.locator is None:
            raise GroundedGenerationError("evidence_invalid", "ref")
        if self.ref.kind == EVIDENCE_REF_KIND_TEXT_SPAN:
            if self.ref.evidence_type != TEXT_EVIDENCE_TYPE or self.box is not None:
                raise GroundedGenerationError("evidence_invalid")
            return
        if self.ref.evidence_type != IMAGE_EVIDENCE_TYPE:
            raise GroundedGenerationError("evidence_invalid", "ref")
        box = self.box
        if (
            not isinstance(box, (tuple, list))
            or len(box) != 4
            or not all(_is_int(value, 0, _MAX_IMAGE_EDGE) for value in box)
            or not (box[0] < box[2] and box[1] < box[3])
        ):
            raise GroundedGenerationError("evidence_invalid", "box")
        object.__setattr__(self, "box", tuple(box))

    @property
    def start(self) -> int | None:
        """Inclusive source offset of a text span, else ``None``."""

        location = self.ref.location
        return None if location is None else location["start"]

    @property
    def end(self) -> int | None:
        """Exclusive source offset of a text span, else ``None``."""

        location = self.ref.location
        return None if location is None else location["end"]

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON object: ``ref`` and, for images, ``box``."""

        payload: dict[str, Any] = {"ref": self.ref.to_dict()}
        if self.box is not None:
            payload["box"] = list(self.box)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GroundedEvidence:
        """Parse one strict evidence mapping."""

        if not isinstance(payload, Mapping):
            raise GroundedGenerationError("evidence_invalid", "evidence")
        _require_keys(payload, {"ref"}, frozenset({"box"}))
        try:
            ref = EvidenceRef.from_dict(payload["ref"])
        except EvidenceRefError:
            raise GroundedGenerationError("evidence_invalid", "ref") from None
        box = payload.get("box")
        if box is not None and not isinstance(box, list):
            raise GroundedGenerationError("evidence_invalid", "box")
        return cls(ref=ref, box=None if box is None else tuple(box))


def text_span_evidence(
    source_text: str,
    start: int,
    end: int,
    *,
    source: GroundingSource | None = None,
) -> GroundedEvidence:
    """Reference ``source_text[start:end]`` without keeping its text.

    Args:
        source_text: The exact source text.
        start: Inclusive Unicode scalar offset.
        end: Exclusive Unicode scalar offset, greater than ``start``.
        source: Descriptor of ``source_text`` when the caller already built
            one; computed otherwise.

    Returns:
        Evidence whose reference digest is the SHA-256 of the covered text.

    Raises:
        GroundedGenerationError: ``reference_out_of_bounds`` for offsets
            outside the source, ``reference_mismatch`` when ``source`` does
            not describe ``source_text``.
    """

    if type(source_text) is not str:
        raise GroundedGenerationError("source_invalid", "source_text")
    if source is None:
        source = GroundingSource.for_text(source_text)
    elif (
        type(source) is not GroundingSource
        or source.kind != SOURCE_KIND_TEXT
        or source.length != len(source_text)
    ):
        raise GroundedGenerationError("reference_mismatch", "source")
    if not (
        _is_int(start, 0, MAX_SAFE_INTEGER)
        and _is_int(end, 1, MAX_SAFE_INTEGER)
        and start < end <= len(source_text)
    ):
        raise GroundedGenerationError("reference_out_of_bounds", "location")
    covered = _text_digest(source_text[start:end], "evidence_invalid")
    return GroundedEvidence(
        EvidenceRef.for_text_span(
            covered,
            start,
            end,
            evidence_type=TEXT_EVIDENCE_TYPE,
            locator=source.locator,
        )
    )


def image_region_evidence(
    source: GroundingSource, box: Sequence[int]
) -> GroundedEvidence:
    """Reference a pixel rectangle of an image source.

    Args:
        source: An ``image`` source descriptor.
        box: ``(x0, y0, x1, y1)`` half-open pixel coordinates.

    Returns:
        Evidence holding a whole-image digest reference and the box.
    """

    if type(source) is not GroundingSource or source.kind != SOURCE_KIND_IMAGE:
        raise GroundedGenerationError("reference_kind_mismatch", "source")
    evidence = GroundedEvidence(
        EvidenceRef.for_digest(
            IMAGE_EVIDENCE_TYPE,
            source.digest,
            media_type=source.media_type,
            locator=source.locator,
        ),
        tuple(box) if isinstance(box, (tuple, list)) else box,  # type: ignore[arg-type]
    )
    _check_evidence(evidence, source)
    return evidence


def resolve_quoted_evidence(
    source: str,
    quote: str,
    *,
    hint: int | None = None,
    exclude: Iterable[tuple[int, int]] = (),
) -> EvidenceRef | QuoteResolutionCode:
    """Resolve model-quoted evidence text to an exact source reference.

    The quote is matched exactly first and then under Unicode NFC
    normalization only, never fuzzily. Offsets always index the original,
    unnormalized ``source`` and are snapped outward to extended grapheme
    cluster boundaries, so combining marks and emoji sequences are never
    split. When the quote occurs more than once, ``hint`` picks the occurrence
    whose start is nearest; without a hint, or on an equal-distance tie, the
    result is ``"ambiguous"``. A quote that does not occur is ``"not_found"``.
    The quote and source text are never stored or echoed.

    Args:
        source: Exact source text the model quoted from.
        quote: Text the model copied.
        hint: Optional Unicode scalar offset used only to break ties.
        exclude: Half-open ranges already claimed; occurrences overlapping
            them are ignored.

    Returns:
        A ``text_span`` :class:`EvidenceRef` carrying the source locator and
        the SHA-256 of the covered text, or a code from
        :data:`QUOTE_RESOLUTION_CODES`. :data:`QUOTE_WITHHELD_REASONS` maps
        each code to its withheld-claim reason.

    Raises:
        GroundedGenerationError: ``source_invalid`` when ``source`` or
            ``quote`` is not a string or ``hint`` is not a non-negative int.
    """

    try:
        resolved = resolve_quote_span(source, quote, hint=hint, exclude=exclude)
    except TypeError:
        raise GroundedGenerationError("source_invalid", "quote") from None
    if isinstance(resolved, str):
        return resolved
    return text_span_evidence(source, *resolved).ref


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundedClaim:
    """One generated claim bound to evidence in the envelope's source.

    Attributes:
        text: Protected claim text, excluded from ``repr`` and from
            :meth:`to_dict`. ``None`` only for claims parsed from the
            value-free JSON form.
        evidence: One or more evidence references; duplicates are dropped
            in first-seen order.
        support: A state from :data:`SUPPORT_STATES`.
        claim_class: Optional controlled token naming the schema field or
            evidence class the claim fills, for example ``medication``.
        claim_digest: ``sha256:<hex>`` of the UTF-8 claim text; computed when
            ``text`` is given and checked when both are given.
    """

    text: str | None = field(repr=False)
    evidence: tuple[GroundedEvidence, ...]
    support: str = "unverified"
    claim_class: str | None = None
    claim_digest: str | None = None

    def __post_init__(self) -> None:
        if self.text is not None:
            if (
                type(self.text) is not str
                or not self.text.strip()
                or len(self.text) > _MAX_CLAIM_CHARS
            ):
                raise GroundedGenerationError("claim_text_invalid", "text")
            digest = _text_digest(self.text, "claim_text_invalid")
            if self.claim_digest is not None and self.claim_digest != digest:
                raise GroundedGenerationError("claim_digest_mismatch", "claim_digest")
            object.__setattr__(self, "claim_digest", digest)
        elif type(self.claim_digest) is not str or not _SHA256_RE.fullmatch(
            self.claim_digest
        ):
            raise GroundedGenerationError("claim_invalid", "claim_digest")
        if not isinstance(self.evidence, (tuple, list)):
            raise GroundedGenerationError("evidence_invalid", "evidence")
        unique: dict[GroundedEvidence, None] = {}
        for item in self.evidence:
            if type(item) is not GroundedEvidence:
                raise GroundedGenerationError("evidence_invalid", "evidence")
            unique.setdefault(item, None)
        if not unique:
            raise GroundedGenerationError("claim_unbound", "evidence")
        if len(unique) > MAX_EVIDENCE_PER_CLAIM:
            raise GroundedGenerationError("evidence_limit_exceeded", "evidence")
        object.__setattr__(self, "evidence", tuple(unique))
        if self.support not in SUPPORT_STATES:
            raise GroundedGenerationError("support_invalid", "support")
        if self.claim_class is not None and not _token(self.claim_class):
            raise GroundedGenerationError("claim_invalid", "claim_class")

    def to_dict(self) -> dict[str, Any]:
        """Return the value-free JSON object; the claim text is never included."""

        payload: dict[str, Any] = {
            "claim_digest": self.claim_digest,
            "evidence": [item.to_dict() for item in self.evidence],
            "support": self.support,
        }
        if self.claim_class is not None:
            payload["claim_class"] = self.claim_class
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GroundedClaim:
        """Parse one strict value-free claim mapping (``text`` is ``None``)."""

        if not isinstance(payload, Mapping):
            raise GroundedGenerationError("claim_invalid", "claims")
        _require_keys(
            payload,
            {"claim_digest", "evidence", "support"},
            frozenset({"claim_class"}),
        )
        evidence = payload["evidence"]
        if not isinstance(evidence, list):
            raise GroundedGenerationError("evidence_invalid", "evidence")
        return cls(
            text=None,
            evidence=tuple(GroundedEvidence.from_dict(item) for item in evidence),
            support=payload["support"],
            claim_class=payload.get("claim_class"),
            claim_digest=payload["claim_digest"],
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundedGeneration:
    """Released generated claims bound to evidence, or an abstention.

    Construction validates every invariant: each released claim cites at
    least one in-bounds reference into ``source`` and none into another
    artifact; released claims carry the support state of ``verification``;
    an envelope releases claims or abstains, never both and never neither;
    ``regulatory_tier`` is required and ``notice`` must be the published
    notice for that tier; ``review_required`` is always true.

    Attributes:
        capability: Controlled capability code, for example ``brief``,
            ``generate_text`` or ``visual_qa``.
        regulatory_tier: Declared tier of the capability. Required.
        source: The one artifact claims may cite.
        claims: Released claims, at most :data:`MAX_CLAIMS`.
        withheld: Withheld-claim counts by reason; normalized to every reason
            in :data:`WITHHELD_REASONS`, zero-filled.
        abstention: Shared abstention record, required when no claim is
            released and forbidden otherwise.
        verification: ``none`` (released claims are ``unverified``) or
            ``local_nli`` (released claims are ``supported``).
        notice: Published notice; defaults to the tier's notice.
        review_required: Always ``True``.
        schema_version: Envelope schema version, ``1``.
    """

    capability: str
    regulatory_tier: RegulatoryTier
    source: GroundingSource
    claims: tuple[GroundedClaim, ...] = ()
    withheld: Mapping[str, int] = field(default_factory=dict, hash=False)
    abstention: AbstentionRecord | None = None
    verification: str = "none"
    notice: OpenMedDisclaimer | None = None
    review_required: bool = True
    schema_version: int = GROUNDED_GENERATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or (
            self.schema_version != GROUNDED_GENERATION_SCHEMA_VERSION
        ):
            raise GroundedGenerationError(
                "schema_version_unsupported", "schema_version"
            )
        if type(self.capability) is not str or not _CAPABILITY_RE.fullmatch(
            self.capability
        ):
            raise GroundedGenerationError("capability_invalid", "capability")
        object.__setattr__(self, "regulatory_tier", _tier(self.regulatory_tier))
        object.__setattr__(
            self, "notice", _resolve_notice(self.notice, self.regulatory_tier)
        )
        if self.review_required is not True:
            raise GroundedGenerationError("review_required", "review_required")
        if self.verification not in VERIFICATION_MODES:
            raise GroundedGenerationError("verification_invalid", "verification")
        if type(self.source) is not GroundingSource:
            raise GroundedGenerationError("source_invalid", "source")
        if not isinstance(self.claims, (tuple, list)):
            raise GroundedGenerationError("claims_invalid", "claims")
        claims = tuple(self.claims)
        if len(claims) > MAX_CLAIMS:
            raise GroundedGenerationError("claim_limit_exceeded", "claims")
        released_state = _VERIFICATION_SUPPORT[self.verification]
        for claim in claims:
            if type(claim) is not GroundedClaim:
                raise GroundedGenerationError("claims_invalid", "claims")
            if claim.support != released_state:
                raise GroundedGenerationError("support_invalid", "support")
            for evidence in claim.evidence:
                _check_evidence(evidence, self.source)
        object.__setattr__(self, "claims", claims)
        object.__setattr__(self, "withheld", _normalize_withheld(self.withheld))
        if self.abstention is not None:
            if type(self.abstention) is not AbstentionRecord:
                raise GroundedGenerationError("abstention_invalid", "abstention")
            if claims:
                raise GroundedGenerationError("abstention_with_claims", "abstention")
        elif not claims:
            raise GroundedGenerationError("abstention_required", "abstention")

    @property
    def released(self) -> bool:
        """Whether the envelope releases at least one claim."""

        return bool(self.claims)

    @property
    def withheld_total(self) -> int:
        """Total number of withheld claims across every reason."""

        return sum(self.withheld.values())

    @property
    def envelope_digest(self) -> str:
        """SHA-256 of the canonical value-free JSON form."""

        return canonical_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return the value-free JSON object.

        The object holds offsets, digests, counts and controlled codes only;
        it never contains claim text or source text. ``abstention`` is omitted
        when no abstention applies.
        """

        notice = self.notice
        assert notice is not None
        payload: dict[str, Any] = {
            "capability": self.capability,
            "claims": [claim.to_dict() for claim in self.claims],
            "notice": {
                "notice_id": notice.notice_id,
                "version_digest": notice.version_digest,
            },
            "regulatory_tier": self.regulatory_tier.value,
            "review_required": True,
            "schema_version": self.schema_version,
            "source": self.source.to_dict(),
            "verification": self.verification,
            "withheld": dict(self.withheld),
        }
        if self.abstention is not None:
            payload["abstention"] = self.abstention.to_dict()
        return payload

    def to_json(self) -> str:
        """Return RFC 8785 canonical JSON text of :meth:`to_dict`."""

        return canonical_json_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GroundedGeneration:
        """Parse the strict value-free form; parsed claims carry ``text=None``.

        Raises:
            GroundedGenerationError: The mapping has an unknown, missing or
                ``null`` member, or a member fails validation.
        """

        if not isinstance(payload, Mapping):
            raise GroundedGenerationError("record_invalid")
        _require_keys(
            payload,
            {
                "capability",
                "claims",
                "notice",
                "regulatory_tier",
                "review_required",
                "schema_version",
                "source",
                "verification",
                "withheld",
            },
            frozenset({"abstention"}),
        )
        claims = payload["claims"]
        if not isinstance(claims, list):
            raise GroundedGenerationError("claims_invalid", "claims")
        if len(claims) > MAX_CLAIMS:
            raise GroundedGenerationError("claim_limit_exceeded", "claims")
        withheld = payload["withheld"]
        if not isinstance(withheld, Mapping) or set(withheld) != set(WITHHELD_REASONS):
            raise GroundedGenerationError("withheld_invalid", "withheld")
        abstention = payload.get("abstention")
        if abstention is not None:
            try:
                abstention = AbstentionRecord.from_dict(abstention)
            except AbstentionValidationError:
                raise GroundedGenerationError(
                    "abstention_invalid", "abstention"
                ) from None
        tier = payload["regulatory_tier"]
        if type(tier) is not str:
            raise GroundedGenerationError("regulatory_tier_invalid", "regulatory_tier")
        return cls(
            capability=payload["capability"],
            regulatory_tier=_tier(tier),
            source=GroundingSource.from_dict(payload["source"]),
            claims=tuple(GroundedClaim.from_dict(item) for item in claims),
            withheld=withheld,
            abstention=abstention,
            verification=payload["verification"],
            notice=_notice_from_dict(payload["notice"]),
            review_required=payload["review_required"],
            schema_version=payload["schema_version"],
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> GroundedGeneration:
        """Parse strict JSON, refusing duplicate keys and non-integer numbers."""

        return cls.from_dict(strict_json_object(text, error=GroundedGenerationError))


def grounded_from_brief_generation(
    result: BriefGenerationResult,
    evidence: Sequence[BriefGenerationEvidence],
    source_text: str,
    *,
    capability: str = "brief",
    regulatory_tier: RegulatoryTier | str | None = None,
) -> GroundedGeneration:
    """Build an envelope from a bound brief generation result.

    Each brief claim's single reference id resolves to the reviewed evidence
    span the composer handed to the generator. The brief's public API is
    unchanged; this adapter only reads it.

    Args:
        result: A v1 :class:`BriefGenerationResult`; it must render.
        evidence: The :class:`BriefGenerationEvidence` records the generator
            received, with offsets into ``source_text``.
        source_text: The de-identified source text the evidence indexes.
        capability: Capability code; ``brief`` by default.
        regulatory_tier: Override for the tier declared for ``capability``
            in the intended-use registry.

    Returns:
        An envelope releasing every brief claim as ``unverified``.

    Raises:
        GroundedGenerationError: ``adapter_input_invalid`` for a malformed
            result, ``reference_unknown`` for a claim citing an id not in
            ``evidence``, ``reference_mismatch`` when an evidence record's
            text differs from the source at its offsets, and
            ``reference_out_of_bounds`` for offsets past the source.
    """

    from openmed.clinical.summarize_backends import (
        BriefGenerationEvidence,
        BriefGenerationResult,
        LocalSummarizerError,
    )

    if type(result) is not BriefGenerationResult:
        raise GroundedGenerationError("adapter_input_invalid", "result")
    try:
        result.render()
    except LocalSummarizerError:
        raise GroundedGenerationError("adapter_input_invalid", "result") from None
    source = GroundingSource.for_text(source_text)
    spans: dict[str, GroundedEvidence] = {}
    for record in _sequence(evidence, "evidence"):
        if type(record) is not BriefGenerationEvidence:
            raise GroundedGenerationError("adapter_input_invalid", "evidence")
        item = text_span_evidence(source_text, record.start, record.end, source=source)
        if source_text[record.start : record.end] != record.text:
            raise GroundedGenerationError("reference_mismatch", "evidence")
        if spans.setdefault(record.reference_id, item) != item:
            raise GroundedGenerationError("adapter_input_invalid", "evidence")
    claims = []
    for claim in result.claims:
        reference = spans.get(claim.reference_ids[0])
        if reference is None:
            raise GroundedGenerationError("reference_unknown", "reference_ids")
        claims.append(GroundedClaim(text=claim.text, evidence=(reference,)))
    return GroundedGeneration(
        capability=capability,
        regulatory_tier=_declared_tier(capability, regulatory_tier),
        source=source,
        claims=tuple(claims),
    )


def grounded_from_maple_result(
    result: MapleTaskResult,
    source_text: str,
    *,
    capability: str = "generate_text",
    regulatory_tier: RegulatoryTier | str | None = None,
) -> GroundedGeneration:
    """Build an envelope from a validated Maple task result.

    ``summarize`` and ``reasoning`` results release their answer as one claim
    citing every evidence span; an answer without evidence is withheld as
    ``uncited`` and the envelope abstains with ``insufficient_evidence``.
    ``entities`` results release one claim per entity span, classed by its
    lower-case label and citing its own span. ``pii`` and ``relations``
    results are refused: identifiers are not claims, and relations are not
    carried by schema version 1. Maple's ``uncertainties`` are model text and
    are not carried. The notice is the published Maple notice.

    Args:
        result: A :class:`MapleTaskResult` parsed against ``source_text``.
        source_text: The exact source text the result's spans index.
        capability: Capability code; ``generate_text`` by default.
        regulatory_tier: Override for the declared tier of ``capability``.

    Returns:
        A releasing or abstaining envelope.
    """

    from openmed.mlx.maple import MapleTask, MapleTaskResult

    if type(result) is not MapleTaskResult:
        raise GroundedGenerationError("adapter_input_invalid", "result")
    tier = _declared_tier(capability, regulatory_tier)
    notice = _notice_catalog().get("openmed.maple")
    if notice is None or notice.tier is not tier:
        notice = None
    source = GroundingSource.for_text(source_text)
    if result.task in (MapleTask.SUMMARIZE, MapleTask.REASONING):
        if type(result.answer) is not str or not result.answer.strip():
            raise GroundedGenerationError("adapter_input_invalid", "answer")
        evidence = tuple(
            text_span_evidence(source_text, span.start, span.end, source=source)
            for span in result.evidence
        )
        if not evidence:
            return _abstain(capability, tier, source, {"uncited": 1}, notice=notice)
        claims: tuple[GroundedClaim, ...] = (
            GroundedClaim(text=result.answer, evidence=evidence),
        )
    elif result.task is MapleTask.ENTITIES:
        claims = tuple(
            GroundedClaim(
                text=source_text[span.start : span.end],
                evidence=(
                    text_span_evidence(
                        source_text, span.start, span.end, source=source
                    ),
                ),
                claim_class=span.label.lower().replace("/", "_").replace("-", "_"),
            )
            for span in result.entities
        )
        if not claims:
            return _abstain(capability, tier, source, {}, notice=notice)
    else:
        raise GroundedGenerationError("task_not_supported", "task")
    return GroundedGeneration(
        capability=capability,
        regulatory_tier=tier,
        source=source,
        claims=claims,
        notice=notice,
    )


def grounded_from_vlm_result(
    result: VLMResult,
    request: VLMRequest,
    *,
    capability: str = "visual_qa",
    regulatory_tier: RegulatoryTier | str | None = None,
) -> GroundedGeneration:
    """Build an envelope from a validated edge-VLM result.

    A provider abstention is carried through unchanged. Otherwise the draft
    is released as one claim citing every linked image region; a draft with
    no region link is withheld as ``uncited`` and the envelope abstains with
    ``insufficient_evidence``. The notice is the published visual-description
    notice. ``VLMResult``'s public API is unchanged.

    Args:
        result: A :class:`VLMResult` for ``request``.
        request: The request the result answers; it supplies the image
            digest, geometry and media type.
        capability: Capability code; ``visual_qa`` by default.
        regulatory_tier: Override for the declared tier of ``capability``.

    Returns:
        A releasing or abstaining envelope.

    Raises:
        GroundedGenerationError: ``request_mismatch`` when ``result`` answers
            another request, ``reference_foreign_source`` for a region of
            another image, ``reference_out_of_bounds`` for a region outside
            the image.
    """

    from openmed.multimodal.notices import NoticeKind
    from openmed.multimodal.vision.providers.base import VLMRequest, VLMResult

    if type(result) is not VLMResult or type(request) is not VLMRequest:
        raise GroundedGenerationError("adapter_input_invalid", "result")
    if result.request_digest != request.digest:
        raise GroundedGenerationError("request_mismatch", "request_digest")
    tier = _declared_tier(capability, regulatory_tier)
    notice = multimodal_disclaimers()[NoticeKind.VISUAL_DESCRIPTION]
    if notice.tier is not tier:
        notice = None
    image = request.image
    source = GroundingSource.for_image(
        image.digest,
        width=image.width,
        height=image.height,
        media_type=image.media_type,
    )
    if result.abstention is not None:
        return GroundedGeneration(
            capability=capability,
            regulatory_tier=tier,
            source=source,
            abstention=result.abstention,
            notice=notice,
        )
    evidence = []
    for link in result.evidence:
        region = link.region
        if region.image_digest != image.digest:
            raise GroundedGenerationError("reference_foreign_source", "region")
        evidence.append(
            image_region_evidence(source, (region.x0, region.y0, region.x1, region.y1))
        )
    if not evidence:
        return _abstain(capability, tier, source, {"uncited": 1}, notice=notice)
    return GroundedGeneration(
        capability=capability,
        regulatory_tier=tier,
        source=source,
        claims=(GroundedClaim(text=result.text, evidence=tuple(evidence)),),
        notice=notice,
    )


def _abstain(
    capability: str,
    tier: RegulatoryTier,
    source: GroundingSource,
    withheld: Mapping[str, int],
    *,
    notice: OpenMedDisclaimer | None = None,
) -> GroundedGeneration:
    return GroundedGeneration(
        capability=capability,
        regulatory_tier=tier,
        source=source,
        withheld=withheld,
        abstention=AbstentionRecord(
            stage=AbstentionStage.POST_PROCESS,
            reason=AbstentionReason.INSUFFICIENT_EVIDENCE,
        ),
        notice=notice,
    )


def _check_evidence(evidence: GroundedEvidence, source: GroundingSource) -> None:
    ref = evidence.ref
    if ref.locator != source.locator:
        raise GroundedGenerationError("reference_foreign_source", "locator")
    if source.kind == SOURCE_KIND_TEXT:
        if ref.kind != EVIDENCE_REF_KIND_TEXT_SPAN:
            raise GroundedGenerationError("reference_kind_mismatch", "kind")
        assert ref.location is not None and source.length is not None
        if ref.location["end"] > source.length:
            raise GroundedGenerationError("reference_out_of_bounds", "location")
        return
    if ref.kind != EVIDENCE_REF_KIND_DIGEST:
        raise GroundedGenerationError("reference_kind_mismatch", "kind")
    if ref.digest != source.digest:
        raise GroundedGenerationError("reference_foreign_source", "digest")
    box = evidence.box
    assert box is not None and source.width is not None and source.height is not None
    if box[2] > source.width or box[3] > source.height:
        raise GroundedGenerationError("reference_out_of_bounds", "box")


def _declared_tier(
    capability: str, override: RegulatoryTier | str | None
) -> RegulatoryTier:
    if override is not None:
        return _tier(override)
    try:
        return load_intended_use_registry().resolve(capability).regulatory_tier
    except (IntendedUseError, TypeError):
        raise GroundedGenerationError(
            "regulatory_tier_missing", "regulatory_tier"
        ) from None


def _tier(value: object) -> RegulatoryTier:
    if value is None:
        raise GroundedGenerationError("regulatory_tier_missing", "regulatory_tier")
    try:
        return RegulatoryTier(value)
    except (TypeError, ValueError):
        raise GroundedGenerationError(
            "regulatory_tier_invalid", "regulatory_tier"
        ) from None


def _resolve_notice(
    notice: OpenMedDisclaimer | None, tier: RegulatoryTier
) -> OpenMedDisclaimer:
    if notice is None:
        return OpenMedDisclaimer.for_tier(tier)
    if (
        type(notice) is not OpenMedDisclaimer
        or _notice_catalog().get(notice.notice_id) != notice
        or notice.tier is not tier
    ):
        raise GroundedGenerationError("notice_invalid", "notice")
    return notice


def _notice_from_dict(payload: object) -> OpenMedDisclaimer:
    if not isinstance(payload, Mapping):
        raise GroundedGenerationError("notice_invalid", "notice")
    _require_keys(payload, {"notice_id", "version_digest"}, frozenset())
    notice = _notice_catalog().get(payload["notice_id"])
    if notice is None or notice.version_digest != payload["version_digest"]:
        raise GroundedGenerationError("notice_invalid", "notice")
    return notice


def _normalize_withheld(value: object) -> Mapping[str, int]:
    if not isinstance(value, Mapping):
        raise GroundedGenerationError("withheld_invalid", "withheld")
    counts = dict.fromkeys(WITHHELD_REASONS, 0)
    for reason, count in value.items():
        if reason not in counts or not _is_int(count, 0, MAX_SAFE_INTEGER):
            raise GroundedGenerationError("withheld_invalid", "withheld")
        counts[reason] = count
    return MappingProxyType(counts)


def _require_keys(
    payload: Mapping[str, Any], required: set[str], optional: frozenset[str]
) -> None:
    for key in payload:
        if type(key) is not str or key not in required | optional:
            raise GroundedGenerationError("field_unknown")
    for name in sorted(required):
        if name not in payload:
            raise GroundedGenerationError("field_missing", name)
    for name in sorted(optional | required):
        if name in payload and payload[name] is None:
            raise GroundedGenerationError("field_null", name)


def _sequence(value: object, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise GroundedGenerationError("adapter_input_invalid", name)
    return tuple(value)


def _text_digest(text: object, code: str) -> str:
    if type(text) is not str:
        raise GroundedGenerationError(code)
    try:
        return sha256_digest(text.encode("utf-8"))
    except UnicodeEncodeError:
        # The exception would retain the offending text; drop it.
        pass
    raise GroundedGenerationError(code)


def _is_int(value: object, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _token(value: object) -> bool:
    return type(value) is str and _TOKEN_RE.fullmatch(value) is not None

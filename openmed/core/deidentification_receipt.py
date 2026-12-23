"""Value-free policy receipts for de-identification results.

OpenMed 5.0 attaches a :class:`~openmed.core.schemas.policy_receipt.PolicyReceipt`
to every :class:`~openmed.core.pii.DeidentificationResult`. The receipt states
which policy, model revision and detector set produced the output, how many
spans each canonical label contributed and which actions ran, so a downstream
system can show how a document was redacted without seeing it.

A receipt is value-free. It holds the method, the language code, the policy id,
version and digest, a model label, detector flags and span counts. It never
holds source text, replacements, surrogates, mapping values, identifiers,
scores or local model paths. A model loaded from a local path is recorded as
``local``.

When the caller supplies a receipt key, the receipt also holds keyed
``input_text`` and ``output_text`` digests (see :func:`receipt_content_digest`)
and is signed with HMAC-SHA256, so
:func:`~openmed.core.schemas.policy_receipt.verify_policy_receipt` accepts it.
Without a key the receipt is still attached, carries no content digests and
has ``"signature": null``. OpenMed ships no key.

Service surfaces (REST, gRPC, MCP) re-key the result receipt with their own
signing key and response time through :func:`reissue_deidentification_receipt`,
so every surface returns the same receipt body for the same input.

PII extraction redacts nothing, so it has no result receipt of its own.
:func:`build_pii_extraction_receipt` gives surfaces that return extraction
results (the MCP ``openmed_extract_pii`` tool) a receipt of the same envelope
that records the model, language and span counts by canonical label.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections.abc import Iterable, Mapping
from typing import Any, Final, Optional

from .errors import ConfigurationError
from .labels import CANONICAL_LABELS, normalize_label
from .schemas.policy_receipt import PolicyReceipt, ReceiptPolicy

DEIDENTIFICATION_RECEIPT_TYPE: Final = "deidentification"
DEIDENTIFICATION_RESULT_SCHEMA: Final = "openmed.deidentification_result.v1"
PII_EXTRACTION_RECEIPT_TYPE: Final = "pii_extraction"
PII_EXTRACTION_RESULT_SCHEMA: Final = "openmed.pii_extraction_result.v1"
RECEIPT_COMPLETED: Final = "completed"
DEFAULT_RECEIPT_KEY_ID: Final = "default"
INPUT_TEXT_DIGEST: Final = "input_text"
OUTPUT_TEXT_DIGEST: Final = "output_text"
CONTENT_DIGEST_NAMES: Final = (INPUT_TEXT_DIGEST, OUTPUT_TEXT_DIGEST)
LOCAL_MODEL_LABEL: Final = "local"
UNMAPPED_LABEL: Final = "unmapped"
CUSTOM_POLICY_ID: Final = "custom"

# Domain separation for keyed content digests: the signing key never MACs
# content directly, so a content digest can never equal a receipt signature.
_CONTENT_DIGEST_CONTEXT: Final = b"openmed.policy_receipt.content_digest.v1"
_TOKEN_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")
_LABEL_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.:+-]{0,127}")
_POLICY_ID_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_VERSION_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")
_KEY_ID_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_REVISION_RE: Final = re.compile(r"[0-9a-f]{7,64}")
_HUB_ID_RE: Final = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?"
)
_KEY_SEGMENT_RE: Final = re.compile(r"[^A-Za-z0-9_]+")


def receipt_content_digest(secret: bytes | str, name: str, content: str) -> str:
    """Return the keyed digest a signed receipt records for ``content``.

    The digest is ``hmac-sha256:`` of ``content`` encoded as UTF-8, keyed
    with ``HMAC-SHA256(secret, "openmed.policy_receipt.content_digest.v1" +
    0x00 + name)``. A holder of the receipt key recomputes it to check that a
    receipt belongs to a given input or output; without the key the digest
    reveals nothing about the text.

    Args:
        secret: The receipt signing key.
        name: Digest name in the receipt, for example ``input_text``.
        content: The text the digest covers.

    Returns:
        The ``hmac-sha256:<hex>`` digest.
    """

    hasher = content_digest_hasher(secret, name)
    hasher.update(content.encode("utf-8"))
    return f"hmac-sha256:{hasher.hexdigest()}"


def content_digest_hasher(secret: bytes | str, name: str) -> "hmac.HMAC":
    """Return an incremental hasher for :func:`receipt_content_digest`.

    Streaming surfaces feed each emitted UTF-8 fragment to ``update()`` and
    format ``"hmac-sha256:" + hexdigest()`` at the end, so they never buffer
    the whole text to digest it.

    Args:
        secret: The receipt signing key.
        name: Digest name in the receipt, for example ``output_text``.

    Returns:
        An HMAC-SHA256 object keyed for ``name``.
    """

    material = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
    key = hmac.new(
        material,
        _CONTENT_DIGEST_CONTEXT + b"\x00" + name.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return hmac.new(key, digestmod=hashlib.sha256)


def resolve_receipt_key(
    key: bytes | str | None,
    key_id: str = DEFAULT_RECEIPT_KEY_ID,
) -> tuple[Optional[bytes], str]:
    """Validate a caller-supplied receipt key and key id.

    Args:
        key: HMAC key bytes or text, or ``None`` for unsigned receipts.
        key_id: Non-secret identifier recorded next to the signature.

    Returns:
        The key as bytes (or ``None``) and the key id.

    Raises:
        ConfigurationError: The key is empty or not text or bytes, or the key
            id is malformed. The message names the argument, never the value.
    """

    if not isinstance(key_id, str) or _KEY_ID_RE.fullmatch(key_id) is None:
        raise ConfigurationError(
            "receipt_key_id must be 1-128 letters, digits, '.', '_', ':' or '-' "
            "starting with a letter or digit.",
            details={"argument": "receipt_key_id"},
        )
    if key is None:
        return None, key_id
    if isinstance(key, str):
        material = key.encode("utf-8")
    elif isinstance(key, (bytes, bytearray)):
        material = bytes(key)
    else:
        raise ConfigurationError(
            "receipt_key must be text or bytes. Pass the receipt signing key or "
            "omit it for unsigned receipts.",
            details={"argument": "receipt_key"},
        )
    if not material:
        raise ConfigurationError(
            "receipt_key must be non-empty. Pass the receipt signing key or omit "
            "it for unsigned receipts.",
            details={"argument": "receipt_key"},
        )
    return material, key_id


def receipt_policy(policy: Any) -> Optional[ReceiptPolicy]:
    """Return the receipt ``policy`` member for a policy profile.

    The version is the profile's ``metadata.profile_version`` when it declares
    one and its schema version otherwise. The digest is the ``sha256:`` digest
    of the canonical JSON of the resolved profile, so any change to the
    profile's actions or settings changes it.

    Args:
        policy: A :class:`~openmed.core.policy.PolicyProfile`, a policy name,
            or ``None`` when no policy profile was applied.

    Returns:
        The receipt policy, or ``None`` for ``None``.
    """

    if policy is None:
        return None
    from .audit import stable_hash
    from .policy import PolicyProfile, load_policy

    profile = policy if isinstance(policy, PolicyProfile) else load_policy(policy)
    declared = (profile.metadata or {}).get("profile_version")
    version = (
        declared
        if isinstance(declared, str) and _VERSION_RE.fullmatch(declared)
        else str(profile.schema_version)
    )
    name = profile.name if isinstance(profile.name, str) else ""
    return ReceiptPolicy(
        policy_id=name if _POLICY_ID_RE.fullmatch(name) else CUSTOM_POLICY_ID,
        version=version if _VERSION_RE.fullmatch(version) else None,
        digest=stable_hash(profile.to_dict()),
    )


def receipt_model_label(model_id: Any) -> Optional[str]:
    """Return the value-free receipt label for a model identifier.

    A Hugging Face style id (``org/name``) or a registry key becomes a
    lowercase label with ``/`` replaced by ``:``. Anything that names a local
    path, or does not fit the label grammar, becomes ``local``.

    Args:
        model_id: The model identifier the detector ran.

    Returns:
        The label, or ``None`` when no model id is known.
    """

    if not isinstance(model_id, str) or not model_id:
        return None
    if (
        _HUB_ID_RE.fullmatch(model_id) is None
        or ".." in model_id
        or os.path.exists(model_id)
    ):
        return LOCAL_MODEL_LABEL
    label = model_id.lower().replace("/", ":")
    return label if _LABEL_RE.fullmatch(label) else LOCAL_MODEL_LABEL


def build_deidentification_receipt(
    *,
    original_text: str,
    deidentified_text: str,
    entities: Iterable[Any] = (),
    method: Any,
    policy: Any = None,
    detectors: Iterable[Any] = (),
    language: Any = None,
    mapping_returned: bool = False,
    key: bytes | str | None = None,
    key_id: str = DEFAULT_RECEIPT_KEY_ID,
    issued_at: Optional[str] = None,
) -> PolicyReceipt:
    """Build the value-free receipt for one de-identification result.

    Args:
        original_text: The input text, used only for a keyed digest.
        deidentified_text: The output text, used only for a keyed digest.
        entities: The redacted spans. Only ``canonical_label`` and
            ``action`` are read.
        method: The de-identification method that ran.
        policy: The applied policy profile or name, or ``None``.
        detectors: Detector provenance records with ``source``, ``model_id``,
            ``model_format``, ``commit`` and ``metadata`` attributes.
        language: The language code the text was processed as.
        mapping_returned: Whether a re-identification mapping was produced.
        key: Optional receipt signing key. When given, the receipt gets keyed
            content digests and an HMAC-SHA256 signature.
        key_id: Non-secret identifier recorded next to the signature.
        issued_at: Optional ``YYYY-MM-DDTHH:MM:SSZ`` issue time. The library
            never reads a clock for it, so the same input, policy and key give
            the same receipt.

    Returns:
        The receipt, signed when ``key`` is given.

    Raises:
        ConfigurationError: The key or key id is malformed.
    """

    material, resolved_key_id = resolve_receipt_key(key, key_id)
    entity_list = list(entities)
    counts: dict[str, int] = {"entities": len(entity_list)}
    for entity in entity_list:
        label = _entity_attribute(entity, "canonical_label")
        if not isinstance(label, str) or label not in CANONICAL_LABELS:
            label = UNMAPPED_LABEL
        _increment(counts, f"entities.{label}")
        action = _entity_attribute(entity, "action")
        if isinstance(action, str) and action:
            token = action if _TOKEN_RE.fullmatch(action) else "other"
            _increment(counts, f"actions.{token}")

    labels: dict[str, str] = {}
    if isinstance(method, str) and _LABEL_RE.fullmatch(method):
        labels["method"] = method
    if isinstance(language, str) and _LABEL_RE.fullmatch(language.lower()):
        labels["language"] = language.lower()
    flags: dict[str, bool] = {"mapping_returned": bool(mapping_returned)}
    for detector in detectors:
        source = getattr(detector, "source", None)
        if not isinstance(source, str) or not source:
            continue
        segment = _KEY_SEGMENT_RE.sub("_", source).strip("_")[:64] or "other"
        flags[f"detector.{segment}"] = True
        if source == "ml":
            _model_labels(labels, detector)
        metadata = getattr(detector, "metadata", None)
        patterns_version = (
            metadata.get("patterns_version") if isinstance(metadata, Mapping) else None
        )
        if isinstance(patterns_version, str) and _LABEL_RE.fullmatch(patterns_version):
            labels[f"detector.{segment}.patterns_version"] = patterns_version

    receipt = PolicyReceipt(
        receipt_type=DEIDENTIFICATION_RECEIPT_TYPE,
        decision=RECEIPT_COMPLETED,
        source_schema=DEIDENTIFICATION_RESULT_SCHEMA,
        policy=receipt_policy(policy),
        counts=counts,
        labels=labels,
        flags=flags,
        issued_at=issued_at,
    )
    return _keyed(receipt, original_text, deidentified_text, material, resolved_key_id)


def build_pii_extraction_receipt(
    *,
    entities: Iterable[Any] = (),
    model_name: Optional[str] = None,
    model_revision: Optional[str] = None,
    language: Optional[str] = None,
    original_text: Optional[str] = None,
    key: bytes | str | None = None,
    key_id: str = DEFAULT_RECEIPT_KEY_ID,
    issued_at: Optional[str] = None,
) -> PolicyReceipt:
    """Build the value-free receipt for one PII extraction result.

    Each entity's ``canonical_label``, or else its ``label`` normalized with
    :func:`~openmed.core.labels.normalize_label`, is counted; a label outside
    the canonical taxonomy counts as ``unmapped``. Entity text and scores are
    never read.

    Args:
        entities: The extracted spans, as objects or mappings.
        model_name: The model that ran; a local path is recorded as ``local``.
        model_revision: Optional model commit, recorded when it is a hex
            revision.
        language: The language code the text was processed as.
        original_text: The input text, used only for a keyed digest when
            ``key`` is given.
        key: Optional receipt signing key.
        key_id: Non-secret identifier recorded next to the signature.
        issued_at: Optional ``YYYY-MM-DDTHH:MM:SSZ`` issue time.

    Returns:
        The receipt, signed when ``key`` is given.

    Raises:
        ConfigurationError: The key or key id is malformed.
    """

    from .audit import DetectorInfo
    from .pii import _model_format

    material, resolved_key_id = resolve_receipt_key(key, key_id)
    lang = language.lower() if isinstance(language, str) else "en"
    entity_list = list(entities)
    counts: dict[str, int] = {"entities": len(entity_list)}
    for entity in entity_list:
        label = _entity_attribute(entity, "canonical_label")
        if not isinstance(label, str) or label not in CANONICAL_LABELS:
            raw = _entity_attribute(entity, "label")
            label = normalize_label(raw, lang) if isinstance(raw, str) else None
        if not isinstance(label, str) or label not in CANONICAL_LABELS:
            label = UNMAPPED_LABEL
        _increment(counts, f"entities.{label}")

    labels: dict[str, str] = {}
    if isinstance(language, str) and _LABEL_RE.fullmatch(lang):
        labels["language"] = lang
    flags: dict[str, bool] = {}
    if isinstance(model_name, str) and model_name:
        _model_labels(
            labels,
            DetectorInfo(
                source="ml",
                model_id=model_name,
                model_format=_model_format(model_name),
                commit=model_revision,
            ),
        )
        flags["detector.ml"] = True
    receipt = PolicyReceipt(
        receipt_type=PII_EXTRACTION_RECEIPT_TYPE,
        decision=RECEIPT_COMPLETED,
        source_schema=PII_EXTRACTION_RESULT_SCHEMA,
        counts=counts,
        labels=labels,
        flags=flags,
        issued_at=issued_at,
    )
    return _keyed(receipt, original_text, None, material, resolved_key_id)


def reissue_deidentification_receipt(
    receipt: PolicyReceipt | Mapping[str, Any],
    *,
    original_text: str,
    deidentified_text: str,
    key: bytes | str | None = None,
    key_id: str = DEFAULT_RECEIPT_KEY_ID,
    issued_at: Optional[str] = None,
    mapping_returned: Optional[bool] = None,
) -> PolicyReceipt:
    """Re-key a result receipt for a surface that holds its own signing key.

    The content digests and signature of ``receipt`` are dropped, then keyed
    digests are recomputed with ``key`` and the receipt is signed with it.
    Every other member is kept, so the body matches the library receipt for
    the same input.

    Args:
        receipt: The result receipt or its JSON object.
        original_text: The input text, used only for a keyed digest.
        deidentified_text: The output text, used only for a keyed digest.
        key: The surface's receipt signing key, or ``None`` for unsigned.
        key_id: Non-secret identifier recorded next to the signature.
        issued_at: ``YYYY-MM-DDTHH:MM:SSZ`` issue time, or ``None``.
        mapping_returned: Overrides the ``mapping_returned`` flag when the
            surface returns or withholds the mapping itself.

    Returns:
        The re-keyed receipt.

    Raises:
        ConfigurationError: The key or key id is malformed.
        PolicyReceiptError: ``receipt`` is not a valid receipt.
    """

    material, resolved_key_id = resolve_receipt_key(key, key_id)
    parsed = (
        receipt
        if isinstance(receipt, PolicyReceipt)
        else PolicyReceipt.from_dict(receipt)
    )
    flags = dict(parsed.flags)
    if mapping_returned is not None:
        flags["mapping_returned"] = bool(mapping_returned)
    base = PolicyReceipt(
        receipt_type=parsed.receipt_type,
        decision=parsed.decision,
        source_schema=parsed.source_schema,
        policy=parsed.policy,
        reason_codes=parsed.reason_codes,
        counts=parsed.counts,
        count_bands=parsed.count_bands,
        digests={
            name: value
            for name, value in parsed.digests.items()
            if name not in CONTENT_DIGEST_NAMES
        },
        labels=parsed.labels,
        flags=flags,
        evidence=parsed.evidence,
        issued_at=issued_at,
    )
    return _keyed(base, original_text, deidentified_text, material, resolved_key_id)


def refresh_deidentification_receipt(
    result: Any,
    *,
    key: bytes | str | None = None,
    key_id: str = DEFAULT_RECEIPT_KEY_ID,
) -> PolicyReceipt:
    """Rebuild a result's receipt after the result changed in place.

    Span counts, the method label, the mapping flag and the keyed content
    digests are recomputed from ``result``; the policy, model, language and
    detector members of its current receipt are kept.

    Args:
        result: A de-identification result whose ``receipt`` is stale.
        key: Optional receipt signing key.
        key_id: Non-secret identifier recorded next to the signature.

    Returns:
        The refreshed receipt. ``result`` is not changed.

    Raises:
        ConfigurationError: The key or key id is malformed.
    """

    material, resolved_key_id = resolve_receipt_key(key, key_id)
    fresh = build_deidentification_receipt(
        original_text=result.original_text,
        deidentified_text=result.deidentified_text,
        entities=result.pii_entities,
        method=result.method,
        mapping_returned=bool(getattr(result, "mapping", None)),
    )
    previous = getattr(result, "receipt", None)
    labels = dict(previous.labels) if previous is not None else {}
    labels.pop("method", None)
    labels.update(fresh.labels)
    flags = dict(previous.flags) if previous is not None else {}
    flags.update(fresh.flags)
    merged = PolicyReceipt(
        receipt_type=fresh.receipt_type,
        decision=fresh.decision,
        source_schema=fresh.source_schema,
        policy=previous.policy if previous is not None else None,
        counts=fresh.counts,
        labels=labels,
        flags=flags,
        issued_at=previous.issued_at if previous is not None else None,
    )
    return _keyed(
        merged,
        result.original_text,
        result.deidentified_text,
        material,
        resolved_key_id,
    )


def _keyed(
    receipt: PolicyReceipt,
    original_text: Optional[str],
    deidentified_text: Optional[str],
    key: Optional[bytes],
    key_id: str,
) -> PolicyReceipt:
    if key is None:
        return receipt
    digests = dict(receipt.digests)
    if isinstance(original_text, str):
        digests[INPUT_TEXT_DIGEST] = receipt_content_digest(
            key, INPUT_TEXT_DIGEST, original_text
        )
    if isinstance(deidentified_text, str):
        digests[OUTPUT_TEXT_DIGEST] = receipt_content_digest(
            key, OUTPUT_TEXT_DIGEST, deidentified_text
        )
    keyed = PolicyReceipt(
        receipt_type=receipt.receipt_type,
        decision=receipt.decision,
        source_schema=receipt.source_schema,
        policy=receipt.policy,
        reason_codes=receipt.reason_codes,
        counts=receipt.counts,
        count_bands=receipt.count_bands,
        digests=digests,
        labels=receipt.labels,
        flags=receipt.flags,
        evidence=receipt.evidence,
        issued_at=receipt.issued_at,
    )
    return keyed.sign(key, key_id=key_id)


def _model_labels(labels: dict[str, str], detector: Any) -> None:
    model = receipt_model_label(getattr(detector, "model_id", None))
    if model is not None:
        labels["model.id"] = model
    model_format = getattr(detector, "model_format", None)
    if isinstance(model_format, str) and _LABEL_RE.fullmatch(model_format):
        labels["model.format"] = model_format
    commit = getattr(detector, "commit", None)
    if isinstance(commit, str) and _REVISION_RE.fullmatch(commit):
        labels["model.revision"] = commit


def _entity_attribute(entity: Any, name: str) -> Any:
    if isinstance(entity, Mapping):
        return entity.get(name)
    return getattr(entity, name, None)


def _increment(counts: dict[str, int], key: str) -> None:
    counts[key] = counts.get(key, 0) + 1


__all__ = [
    "CONTENT_DIGEST_NAMES",
    "CUSTOM_POLICY_ID",
    "DEFAULT_RECEIPT_KEY_ID",
    "DEIDENTIFICATION_RECEIPT_TYPE",
    "DEIDENTIFICATION_RESULT_SCHEMA",
    "INPUT_TEXT_DIGEST",
    "LOCAL_MODEL_LABEL",
    "OUTPUT_TEXT_DIGEST",
    "PII_EXTRACTION_RECEIPT_TYPE",
    "PII_EXTRACTION_RESULT_SCHEMA",
    "RECEIPT_COMPLETED",
    "UNMAPPED_LABEL",
    "build_deidentification_receipt",
    "build_pii_extraction_receipt",
    "content_digest_hasher",
    "receipt_content_digest",
    "receipt_model_label",
    "receipt_policy",
    "refresh_deidentification_receipt",
    "reissue_deidentification_receipt",
    "resolve_receipt_key",
]

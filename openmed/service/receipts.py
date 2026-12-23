"""Policy receipts on REST de-identification and decision responses.

OpenMed 5.0 attaches a :class:`~openmed.core.schemas.policy_receipt.PolicyReceipt`
to every ``POST /pii/deidentify`` and ``POST /v1/decisions`` response
(platform contract item P5). De-identification responses carry one by default:
the ``POST /pii/deidentify`` body has a ``receipt`` member and the
``POST /pii/deidentify/stream`` NDJSON stream ends with one ``receipt`` event.
The 4.3 opt-in (the RFC 7240 preference ``Prefer: return=receipt`` or the
``include_receipt=true`` query flag) is accepted there as a no-op. Decision
responses keep the 4.3 opt-in: a request opts in with the same preference or
flag, and responses that do not opt in keep their 4.x body and announce the
change with ``Deprecation`` and ``Link`` headers.

A receipt is signed with HMAC-SHA256 when the operator configures a receipt
signing key, kept apart from webhook keys:

* ``OPENMED_SERVICE_RECEIPT_SIGNING_KEYRING_FILE`` names a rotating keyring
  file in the format of :mod:`openmed.service.signing_keys`; or
* ``OPENMED_SERVICE_RECEIPT_SIGNING_SECRET`` or
  ``OPENMED_SERVICE_RECEIPT_SIGNING_SECRET_FILE`` holds one shared secret,
  named by ``OPENMED_SERVICE_RECEIPT_SIGNING_KEY_ID`` or by an id derived
  from the secret.

Without a key the receipt is unsigned (``"signature": null``) and carries no
content digests, so ``verify_policy_receipt`` reports ``receipt_unsigned``.

Receipts are value-free. A de-identification receipt is the library result
receipt (:mod:`openmed.core.deidentification_receipt`) re-keyed with the
service key: the policy id, version and digest, the method, language, model and
detectors, span counts by canonical label and, when signed, keyed digests of
the input and output text (see :func:`receipt_content_digest`). A decision
receipt holds the result state and reason codes, mode, backend kind and schema
version, the access and review flags and the number of options. Neither holds
source text, replacements, identifiers or scores.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, Final, Optional

from openmed.core.deidentification_receipt import (
    DEFAULT_RECEIPT_KEY_ID,
    DEIDENTIFICATION_RESULT_SCHEMA,
    INPUT_TEXT_DIGEST,
    OUTPUT_TEXT_DIGEST,
    build_deidentification_receipt,
    reissue_deidentification_receipt,
)
from openmed.core.deidentification_receipt import (
    receipt_content_digest as core_receipt_content_digest,
)
from openmed.core.schemas.policy_receipt import PolicyReceipt, ReceiptPolicy

from .signing_keys import SigningKey, SigningKeyResolver, keyring_resolver_from_env

RECEIPT_PREFERENCE: Final = "return=receipt"
RECEIPT_QUERY_PARAMETER: Final = "include_receipt"
RECEIPT_MEMBER: Final = "receipt"

RECEIPT_SIGNING_KEYRING_FILE_ENV_VAR: Final = (
    "OPENMED_SERVICE_RECEIPT_SIGNING_KEYRING_FILE"
)
RECEIPT_SIGNING_SECRET_ENV_VAR: Final = "OPENMED_SERVICE_RECEIPT_SIGNING_SECRET"
RECEIPT_SIGNING_SECRET_FILE_ENV_VAR: Final = (
    "OPENMED_SERVICE_RECEIPT_SIGNING_SECRET_FILE"
)
RECEIPT_SIGNING_KEY_ID_ENV_VAR: Final = "OPENMED_SERVICE_RECEIPT_SIGNING_KEY_ID"

DEIDENTIFICATION_RECEIPT_TYPE: Final = "deidentification"
# REST de-identification receipts are library result receipts, so they name
# the result schema rather than a service-specific one.
DEIDENTIFICATION_SOURCE_SCHEMA: Final = DEIDENTIFICATION_RESULT_SCHEMA
DEIDENTIFICATION_STREAM_SOURCE_SCHEMA: Final = "openmed.deidentification_stream.v1"
DECISION_RECEIPT_TYPE: Final = "decision"
DECISION_SOURCE_SCHEMA: Final = "openmed.decision_result"
RECEIPT_COMPLETED: Final = "completed"
RECEIPT_FAILED: Final = "failed"
RECEIPT_EVENT_TYPE: Final = "receipt"

_TOKEN_RE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")
_LABEL_RE: Final = re.compile(r"[a-z0-9][a-z0-9_.:+-]{0,127}")
_POLICY_ID_RE: Final = re.compile(r"[a-z][a-z0-9_.-]{0,127}")
_POLICY_VERSION_RE: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")


def prefers_receipt(prefer_headers: Iterable[str]) -> bool:
    """Return whether RFC 7240 ``Prefer`` headers ask for ``return=receipt``.

    Preference names and token values compare case-insensitively and a value
    may be quoted. Only the first ``return`` preference counts, as RFC 7240
    section 2 requires when a preference repeats; its parameters are ignored.

    Args:
        prefer_headers: Every ``Prefer`` header value of the request.

    Returns:
        ``True`` when the first ``return`` preference is ``receipt``.
    """

    for header in prefer_headers:
        for preference in header.split(","):
            name, _, value = preference.split(";", 1)[0].partition("=")
            if name.strip().lower() != "return":
                continue
            return value.strip().strip('"').strip().lower() == "receipt"
    return False


def receipt_signing_keyring_from_env(
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[SigningKeyResolver]:
    """Build the receipt signing-key resolver from the environment.

    Args:
        environ: Environment to read; defaults to :data:`os.environ`.

    Returns:
        A resolver, or ``None`` when no receipt signing key is configured.

    Raises:
        SigningKeyError: If more than one key source is set, a key id is given
            with a keyring file, or the keyring file is incomplete.
    """

    return keyring_resolver_from_env(
        environ,
        keyring_file_var=RECEIPT_SIGNING_KEYRING_FILE_ENV_VAR,
        secret_var=RECEIPT_SIGNING_SECRET_ENV_VAR,
        secret_file_var=RECEIPT_SIGNING_SECRET_FILE_ENV_VAR,
        key_id_var=RECEIPT_SIGNING_KEY_ID_ENV_VAR,
    )


def receipt_content_digest(secret: bytes, name: str, content: str) -> str:
    """Return the keyed digest a signed receipt records for ``content``.

    The digest is ``hmac-sha256:`` of ``content`` encoded as UTF-8, keyed
    with ``HMAC-SHA256(secret, "openmed.policy_receipt.content_digest.v1" +
    0x00 + name)``. A holder of the receipt key recomputes it to check that a
    receipt belongs to a given input or output; without the key the digest
    reveals nothing about the text. The library computes the same digest for
    de-identification results
    (:func:`openmed.core.deidentification_receipt.receipt_content_digest`).

    Args:
        secret: The receipt signing secret.
        name: Digest name in the receipt, for example ``input_text``.
        content: The text the digest covers.

    Returns:
        The ``hmac-sha256:<hex>`` digest.
    """

    return core_receipt_content_digest(secret, name, content)


def receipt_issued_at(now: float) -> str:
    """Format a Unix time as the receipt ``issued_at`` UTC timestamp."""

    return datetime.fromtimestamp(int(now), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def deidentification_receipt(
    response: Mapping[str, Any],
    *,
    input_text: str,
    method: str,
    policy: Optional[str],
    issued_at: str,
    signing_key: Optional[SigningKey] = None,
) -> PolicyReceipt:
    """Build the receipt for one ``/pii/deidentify`` response.

    The library result receipt in the body's ``receipt`` member is re-keyed
    with the service key and response time, so the REST receipt matches the
    Python receipt for the same input. A body without one (for example from an
    embedding application's own runtime) gets a receipt derived from its
    entities, method and policy.

    Args:
        response: The response body, with or without the library receipt.
        input_text: The request text, used only for a keyed digest.
        method: The de-identification method that ran.
        policy: Canonical policy name, when the request named one.
        issued_at: ``YYYY-MM-DDTHH:MM:SSZ`` issue time.
        signing_key: Active receipt key, or ``None`` for an unsigned receipt.

    Returns:
        The receipt, signed when ``signing_key`` is given.
    """

    secret, key_id = _key_material(signing_key)
    output_text = response.get("deidentified_text")
    output = output_text if isinstance(output_text, str) else None
    mapping_returned = "mapping" in response
    library = response.get(RECEIPT_MEMBER)
    if isinstance(library, Mapping):
        try:
            return reissue_deidentification_receipt(
                library,
                original_text=input_text,
                deidentified_text=output,
                key=secret,
                key_id=key_id,
                issued_at=issued_at,
                mapping_returned=mapping_returned,
            )
        except (KeyError, TypeError, ValueError):
            # A malformed embedded receipt is rebuilt from the body instead.
            pass
    entities = response.get("pii_entities")
    return build_deidentification_receipt(
        original_text=input_text,
        deidentified_text=output,
        entities=entities if isinstance(entities, list) else (),
        method=method,
        policy=policy
        if policy is not None and _POLICY_ID_RE.fullmatch(policy)
        else None,
        mapping_returned=mapping_returned,
        key=secret,
        key_id=key_id,
        issued_at=issued_at,
    )


def stream_deidentification_receipt(
    *,
    input_text: str,
    output_digest: Optional[str],
    spans: Iterable[Any],
    completed: bool,
    failure_code: Optional[str],
    chunks: int,
    method: str,
    policy: Any,
    language: Optional[str],
    model_name: Optional[str],
    use_safety_sweep: bool,
    mapping_returned: bool,
    issued_at: str,
    signing_key: Optional[SigningKey] = None,
) -> PolicyReceipt:
    """Build the closing receipt of one ``/pii/deidentify/stream`` response.

    Counts cover completed documents only: a stream that ended with an error
    records ``documents: 0`` and no span counts, the error code as its reason
    code and ``failed`` as its decision.

    Args:
        input_text: The request text, used only for a keyed digest.
        output_digest: Keyed ``output_text`` digest of the emitted redacted
            text, or ``None`` when unsigned or not completed.
        spans: Final spans of the completed document.
        completed: Whether the final event was emitted.
        failure_code: Error code of the in-band error event, if any.
        chunks: Number of ``chunk`` events emitted.
        method: The effective de-identification method.
        policy: The applied policy profile, or ``None``.
        language: The request language code.
        model_name: The model the stream ran.
        use_safety_sweep: Whether the safety sweep ran.
        mapping_returned: Whether the final event carried a mapping.
        issued_at: ``YYYY-MM-DDTHH:MM:SSZ`` issue time.
        signing_key: Active receipt key, or ``None`` for an unsigned receipt.

    Returns:
        The receipt, signed when ``signing_key`` is given.
    """

    from openmed.core.audit import DetectorInfo
    from openmed.core.pii import _model_format
    from openmed.core.safety_sweep import SAFETY_SWEEP_PATTERNS_VERSION

    detectors = []
    if model_name:
        detectors.append(
            DetectorInfo(
                source="ml", model_id=model_name, model_format=_model_format(model_name)
            )
        )
    if use_safety_sweep:
        detectors.append(
            DetectorInfo(
                source="safety_sweep",
                model_id="safety_sweep",
                model_format="rules",
                metadata={"patterns_version": SAFETY_SWEEP_PATTERNS_VERSION},
            )
        )
    body = build_deidentification_receipt(
        original_text=input_text,
        deidentified_text="",
        entities=list(spans) if completed else (),
        method=method,
        policy=policy,
        detectors=detectors,
        language=language,
        mapping_returned=mapping_returned and completed,
    )
    secret, key_id = _key_material(signing_key)
    digests: dict[str, str] = {}
    if secret is not None:
        digests[INPUT_TEXT_DIGEST] = core_receipt_content_digest(
            secret, INPUT_TEXT_DIGEST, input_text
        )
        if completed and output_digest is not None:
            digests[OUTPUT_TEXT_DIGEST] = output_digest
    receipt = PolicyReceipt(
        receipt_type=DEIDENTIFICATION_RECEIPT_TYPE,
        decision=RECEIPT_COMPLETED if completed else RECEIPT_FAILED,
        source_schema=DEIDENTIFICATION_STREAM_SOURCE_SCHEMA,
        policy=body.policy,
        reason_codes=(
            (failure_code,)
            if failure_code is not None and _TOKEN_RE.fullmatch(failure_code)
            else ()
        ),
        counts={
            **body.counts,
            "chunks": max(int(chunks), 0),
            "documents": 1 if completed else 0,
        },
        digests=digests,
        labels=body.labels,
        flags=body.flags,
        issued_at=issued_at,
    )
    if secret is None:
        return receipt
    return receipt.sign(secret, key_id=key_id)


def _key_material(signing_key: Optional[SigningKey]) -> tuple[Optional[bytes], str]:
    if signing_key is None or signing_key.secret is None:
        return None, DEFAULT_RECEIPT_KEY_ID
    return signing_key.secret, signing_key.key_id


def decision_receipt(
    result: Mapping[str, Any],
    *,
    issued_at: str,
    signing_key: Optional[SigningKey] = None,
) -> PolicyReceipt:
    """Build the receipt for one ``/v1/decisions`` response.

    Args:
        result: The OpenMed decision result, or an OpenAI-compatible response
            that embeds it under ``openmed``.
        issued_at: ``YYYY-MM-DDTHH:MM:SSZ`` issue time.
        signing_key: Active receipt key, or ``None`` for an unsigned receipt.

    Returns:
        The receipt, signed when ``signing_key`` is given.
    """

    embedded = result.get("openmed")
    body = embedded if isinstance(embedded, Mapping) else result
    state = body.get("state")
    labels: dict[str, str] = {}
    for name in ("mode", "schema_version"):
        value = body.get(name)
        if isinstance(value, str) and _LABEL_RE.fullmatch(value):
            labels[name] = value
    backend = body.get("backend")
    if isinstance(backend, Mapping):
        kind = backend.get("kind")
        if isinstance(kind, str) and _LABEL_RE.fullmatch(kind):
            labels["backend_kind"] = kind
    flags: dict[str, bool] = {}
    autonomous_action = body.get("autonomous_action")
    if isinstance(autonomous_action, bool):
        flags["autonomous_action"] = autonomous_action
    access = body.get("access")
    policy = None
    if isinstance(access, Mapping):
        allowed = access.get("allowed")
        if isinstance(allowed, bool):
            flags["access_allowed"] = allowed
        namespace = access.get("namespace")
        version = access.get("policy_version")
        if isinstance(namespace, str) and _POLICY_ID_RE.fullmatch(namespace):
            policy = ReceiptPolicy(
                policy_id=namespace,
                version=(
                    version
                    if isinstance(version, str)
                    and _POLICY_VERSION_RE.fullmatch(version)
                    else None
                ),
            )
    review = body.get("review")
    flags["review_required"] = (
        isinstance(review, Mapping) and review.get("required") is True
    )
    reasons = review.get("reasons") if isinstance(review, Mapping) else None
    code = body.get("code")
    reason_codes = [
        value
        for value in [code, *(reasons if isinstance(reasons, list) else [])]
        if isinstance(value, str) and _TOKEN_RE.fullmatch(value)
    ]
    counts: dict[str, int] = {}
    scores = body.get("option_scores")
    if isinstance(scores, list):
        counts["options"] = len(scores)
    receipt = PolicyReceipt(
        receipt_type=DECISION_RECEIPT_TYPE,
        decision=(
            state
            if isinstance(state, str) and _TOKEN_RE.fullmatch(state)
            else "unknown"
        ),
        source_schema=DECISION_SOURCE_SCHEMA,
        policy=policy,
        reason_codes=tuple(reason_codes),
        counts=counts,
        labels=labels,
        flags=flags,
        issued_at=issued_at,
    )
    return _sign(receipt, signing_key)


def _sign(receipt: PolicyReceipt, signing_key: Optional[SigningKey]) -> PolicyReceipt:
    if signing_key is None or signing_key.secret is None:
        return receipt
    return receipt.sign(signing_key.secret, key_id=signing_key.key_id)


__all__ = [
    "DECISION_RECEIPT_TYPE",
    "DECISION_SOURCE_SCHEMA",
    "DEIDENTIFICATION_RECEIPT_TYPE",
    "DEIDENTIFICATION_SOURCE_SCHEMA",
    "DEIDENTIFICATION_STREAM_SOURCE_SCHEMA",
    "RECEIPT_COMPLETED",
    "RECEIPT_EVENT_TYPE",
    "RECEIPT_FAILED",
    "RECEIPT_MEMBER",
    "RECEIPT_PREFERENCE",
    "RECEIPT_QUERY_PARAMETER",
    "RECEIPT_SIGNING_KEYRING_FILE_ENV_VAR",
    "RECEIPT_SIGNING_KEY_ID_ENV_VAR",
    "RECEIPT_SIGNING_SECRET_ENV_VAR",
    "RECEIPT_SIGNING_SECRET_FILE_ENV_VAR",
    "decision_receipt",
    "deidentification_receipt",
    "prefers_receipt",
    "receipt_content_digest",
    "receipt_issued_at",
    "receipt_signing_keyring_from_env",
    "stream_deidentification_receipt",
]

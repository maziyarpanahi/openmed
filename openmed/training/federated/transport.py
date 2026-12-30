"""Signed, replay-protected federated envelopes over an injected transport.

Every message between enrolled participants travels as a
:class:`FederatedEnvelope` signed with the sender's ephemeral round key from
its :class:`~openmed.training.federated.identity.FederatedRoundCredential`.
The envelope binds the round, the protocol version and profile digest, the
sender and recipient pseudonyms, a message type, a per-sender sequence, a
random nonce, a validity window and the payload digest. Its canonical bytes
are identical whether they cross a network or an air gap.

A :class:`FederatedEnvelopeVerifier` runs at each receiver. It admits round
credentials against its identity-ledger copy and then rejects, before any
payload reaches update acceptance, envelopes that are malformed, for another
round or recipient, from an unknown, revoked, offboarded, rotated-out or
expired participant, downgraded to another protocol version or profile,
replayed, not yet valid, expired, or badly signed. Sites run a verifier for
the coordinator too, so authentication is mutual and does not depend on the
channel.

OpenMed ships no network transport, opens no socket and has no TLS stack.
:class:`FederatedTransport` is the injected interface: use
:class:`LoopbackTransport` in a single process or in tests,
:class:`AirGapTransport` to exchange files through operator-carried media,
or supply your own implementation that binds the bytes to a channel you
operate. Every rejection raises :class:`FederatedTransportError` with a code
from :data:`FEDERATED_TRANSPORT_ERROR_CODES` and a value-free message.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NoReturn, Protocol, runtime_checkable

from openmed.training.federated.identity import (
    FEDERATED_IDENTITY_ERROR_CODES,
    MAX_FEDERATED_CLOCK_SKEW_SECONDS,
    FederatedIdentityError,
    FederatedIdentityLedger,
    FederatedKeyPair,
    FederatedParticipantRole,
    FederatedRoundCredential,
    is_round_pseudonym,
    verify_round_credential,
)
from openmed.training.federated.protocol import (
    SUPPORTED_FEDERATED_PROTOCOL_VERSIONS,
    FederatedProtocolProfile,
)
from openmed.utils.stability import experimental

# Windows opens descriptors in text mode unless O_BINARY is set, which would
# turn every written newline into CRLF; POSIX has no such flag.
_O_BINARY: Final = getattr(os, "O_BINARY", 0)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_ENVELOPE_SCHEMA_VERSION: Final = "openmed.training.federated.envelope.v1"
FEDERATED_BROADCAST_RECIPIENT: Final = "broadcast"
"""Recipient value for coordinator messages addressed to every participant."""

MAX_FEDERATED_ENVELOPE_SECONDS: Final = 24 * 60 * 60
"""Longest validity window of one envelope."""

DEFAULT_FEDERATED_MAX_PAYLOAD_BYTES: Final = 64 * 1024 * 1024
"""Default largest payload a verifier or air-gap transport reads."""

FEDERATED_TRANSPORT_ERROR_CODES: Final = FEDERATED_IDENTITY_ERROR_CODES | frozenset(
    {
        "invalid_envelope",
        "envelope_too_large",
        "unsupported_protocol_version",
        "wrong_recipient",
        "unauthorized_broadcast",
        "payload_digest_mismatch",
        "message_not_yet_valid",
        "expired_message",
        "replayed_message",
        "duplicate_round_credential",
        "transport_unavailable",
    }
)
"""Closed set of stable rejection codes, including the identity codes."""

_ENVELOPE_DOMAIN: Final = b"openmed.training.federated.envelope.v1\0"
_PAYLOAD_DOMAIN: Final = b"openmed.training.federated.envelope_payload.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_SIGNATURE_HEX: Final = re.compile(r"[0-9a-f]{128}\Z")
_NONCE_HEX: Final = re.compile(r"[0-9a-f]{32}\Z")
_MESSAGE_TYPE: Final = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_AIR_GAP_NAME: Final = re.compile(r"[0-9]{12}-[0-9a-f]{16}\.omenv\Z")
_MAX_SEQUENCE: Final = 2**40
_ENVELOPE_OVERHEAD_BYTES: Final = 16 * 1024
_FIELDS: Final = frozenset(
    {
        "schema_version",
        "protocol_version",
        "protocol_profile_digest",
        "round_id",
        "sender",
        "recipient",
        "message_type",
        "sequence",
        "nonce",
        "issued_at",
        "expires_at",
        "payload_digest",
        "payload",
        "signature",
    }
)


class FederatedTransportError(FederatedIdentityError):
    """Raised for a rejected envelope or transport failure, value-free.

    Attributes:
        code: Stable rejection code from :data:`FEDERATED_TRANSPORT_ERROR_CODES`.
    """


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedTransportError(code, message)


def _payload_digest(payload: bytes) -> str:
    return "sha256:" + hashlib.sha256(_PAYLOAD_DOMAIN + payload).hexdigest()


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _is_participant(value: object) -> bool:
    return is_round_pseudonym(value)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedEnvelope:
    """A signed message between two round participants.

    Build envelopes with :func:`seal_envelope`. The signature covers every
    field except ``payload`` itself, which is bound through
    ``payload_digest``; :attr:`digest` therefore identifies an envelope
    without hashing its payload.

    Args:
        protocol_version: Protocol version of the round.
        protocol_profile_digest: Profile digest of the round.
        round_id: ``sha256:`` reference of the round.
        sender: Sender's ``rp-`` round pseudonym.
        recipient: Recipient's ``rp-`` round pseudonym, or
            :data:`FEDERATED_BROADCAST_RECIPIENT` for coordinator broadcasts.
        message_type: Lower-case token such as ``masked_update``.
        sequence: Per-sender sequence number, unique within the round.
        nonce: 32 lowercase hex characters, unique within the round.
        issued_at: UTC seconds at which the envelope was sealed.
        expires_at: UTC seconds after which the envelope is rejected.
        payload_digest: Domain-separated ``sha256:`` digest of ``payload``.
        payload: Opaque payload bytes, such as a masked update.
        signature: Ed25519 signature of the sender's round key.
        schema_version: Exact supported envelope schema identifier.

    Raises:
        FederatedTransportError: With ``invalid_envelope`` when malformed.
    """

    protocol_version: str
    protocol_profile_digest: str
    round_id: str
    sender: str
    recipient: str
    message_type: str
    sequence: int
    nonce: str
    issued_at: int
    expires_at: int
    payload_digest: str
    payload: bytes = field(repr=False)
    signature: str
    schema_version: str = FEDERATED_ENVELOPE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_ENVELOPE_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported envelope schema")
        if (
            type(self.protocol_version) is not str
            or not 1 <= len(self.protocol_version) <= 16
            or not self.protocol_version.isascii()
        ):
            _fail("invalid_envelope", "invalid protocol version")
        for value in (self.protocol_profile_digest, self.round_id, self.payload_digest):
            if type(value) is not str or _DIGEST.fullmatch(value) is None:
                _fail("invalid_envelope", "invalid digest reference")
        if not _is_participant(self.sender):
            _fail("invalid_envelope", "invalid sender")
        if self.recipient != FEDERATED_BROADCAST_RECIPIENT and not _is_participant(
            self.recipient
        ):
            _fail("invalid_envelope", "invalid recipient")
        if self.recipient == self.sender:
            _fail("invalid_envelope", "sender and recipient must differ")
        if (
            type(self.message_type) is not str
            or _MESSAGE_TYPE.fullmatch(self.message_type) is None
        ):
            _fail("invalid_envelope", "invalid message type")
        if type(self.sequence) is not int or not 0 <= self.sequence < _MAX_SEQUENCE:
            _fail("invalid_envelope", "invalid sequence")
        if type(self.nonce) is not str or _NONCE_HEX.fullmatch(self.nonce) is None:
            _fail("invalid_envelope", "invalid nonce")
        for value in (self.issued_at, self.expires_at):
            if type(value) is not int or not 0 <= value < _MAX_SEQUENCE:
                _fail("invalid_envelope", "invalid timestamp")
        if not (
            self.issued_at
            < self.expires_at
            <= self.issued_at + MAX_FEDERATED_ENVELOPE_SECONDS
        ):
            _fail("invalid_envelope", "invalid validity window")
        if type(self.payload) is not bytes:
            _fail("invalid_envelope", "payload must be bytes")
        if (
            type(self.signature) is not str
            or _SIGNATURE_HEX.fullmatch(self.signature) is None
        ):
            _fail("invalid_envelope", "invalid signature encoding")

    def signed_body(self) -> dict[str, Any]:
        """Return the mapping the signature covers."""

        return {
            "schema_version": self.schema_version,
            "protocol_version": self.protocol_version,
            "protocol_profile_digest": self.protocol_profile_digest,
            "round_id": self.round_id,
            "sender": self.sender,
            "recipient": self.recipient,
            "message_type": self.message_type,
            "sequence": self.sequence,
            "nonce": self.nonce,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "payload_digest": self.payload_digest,
        }

    @property
    def digest(self) -> str:
        """Return the ``sha256:`` reference of the signed body and signature."""

        body = self.signed_body()
        body["signature"] = self.signature
        return (
            "sha256:" + hashlib.sha256(_ENVELOPE_DOMAIN + _canonical(body)).hexdigest()
        )

    def to_bytes(self) -> bytes:
        """Return the canonical wire bytes used by every transport."""

        body = self.signed_body()
        body["signature"] = self.signature
        body["payload"] = base64.b64encode(self.payload).decode("ascii")
        return _canonical(body)

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_bytes(
        cls,
        message: bytes,
        *,
        max_payload_bytes: int = DEFAULT_FEDERATED_MAX_PAYLOAD_BYTES,
    ) -> FederatedEnvelope:
        """Parse canonical wire bytes; any other encoding is rejected.

        Raises:
            FederatedTransportError: With ``envelope_too_large``,
                ``invalid_envelope`` or ``unsupported_schema``.
        """

        limit = _payload_limit(max_payload_bytes)
        if type(message) is not bytes:
            _fail("invalid_envelope", "envelope must be bytes")
        if len(message) > _wire_limit(limit):
            _fail("envelope_too_large", "envelope exceeds the size limit")
        try:
            decoded = json.loads(
                message.decode("ascii"),
                object_pairs_hook=_strict_object,
                parse_float=_reject_number,
                parse_constant=_reject_number,
            )
        except FederatedTransportError:
            raise
        except (ValueError, RecursionError):
            raise FederatedTransportError(
                "invalid_envelope", "invalid envelope encoding"
            ) from None
        if (
            type(decoded) is not dict
            or decoded.keys() != _FIELDS
            or type(decoded["payload"]) is not str
        ):
            _fail("invalid_envelope", "invalid envelope fields")
        try:
            payload = base64.b64decode(decoded["payload"], validate=True)
        except (binascii.Error, ValueError):
            raise FederatedTransportError(
                "invalid_envelope", "invalid payload encoding"
            ) from None
        if len(payload) > limit:
            _fail("envelope_too_large", "payload exceeds the size limit")
        decoded["payload"] = payload
        envelope = cls(**decoded)
        if envelope.to_bytes() != message:
            _fail("invalid_envelope", "envelope is not canonically encoded")
        return envelope


def _payload_limit(value: object) -> int:
    if type(value) is not int or not 1 <= value <= 2**31:
        _fail("invalid_envelope", "invalid payload size limit")
    return value


def _wire_limit(payload_limit: int) -> int:
    return 4 * ((payload_limit + 2) // 3) + _ENVELOPE_OVERHEAD_BYTES


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_envelope", "duplicate envelope fields")
        result[key] = value
    return result


def _reject_number(value: str) -> NoReturn:
    _fail("invalid_envelope", "unexpected envelope number")


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def seal_envelope(
    round_keys: FederatedKeyPair,
    credential: FederatedRoundCredential,
    *,
    recipient: str,
    message_type: str,
    payload: bytes,
    sequence: int,
    issued_at: int,
    valid_for: int,
    nonce: str | None = None,
) -> FederatedEnvelope:
    """Sign a payload for one recipient with the sender's round key.

    Args:
        round_keys: The sender's private round keys from
            :func:`~openmed.training.federated.identity.issue_round_credential`.
        credential: The sender's round credential.
        recipient: Recipient pseudonym, or the broadcast recipient (only a
            coordinator may broadcast).
        message_type: Lower-case message type token.
        payload: Opaque payload bytes.
        sequence: Per-sender sequence number, unique within the round.
        issued_at: UTC seconds of sealing.
        valid_for: Validity window in seconds.
        nonce: Optional fixed nonce for reproducible tests; random otherwise.

    Raises:
        FederatedTransportError: With ``invalid_envelope`` when the keys do
            not match the credential or a field is malformed, or
            ``key_destroyed`` after the round keys were destroyed.
    """

    if type(round_keys) is not FederatedKeyPair:
        raise TypeError("round_keys must be FederatedKeyPair")
    if type(credential) is not FederatedRoundCredential:
        raise TypeError("credential must be FederatedRoundCredential")
    if round_keys.public_keys != credential.round_keys:
        _fail("invalid_envelope", "round keys do not match the credential")
    if type(payload) is not bytes:
        _fail("invalid_envelope", "payload must be bytes")
    if type(valid_for) is not int or not 1 <= valid_for <= (
        MAX_FEDERATED_ENVELOPE_SECONDS
    ):
        _fail("invalid_envelope", "invalid validity window")
    if type(issued_at) is not int:
        _fail("invalid_envelope", "invalid timestamp")
    if nonce is None:
        nonce = secrets.token_hex(16)
    fields: dict[str, Any] = {
        "protocol_version": credential.protocol_version,
        "protocol_profile_digest": credential.protocol_profile_digest,
        "round_id": credential.round_id,
        "sender": credential.pseudonym,
        "recipient": recipient,
        "message_type": message_type,
        "sequence": sequence,
        "nonce": nonce,
        "issued_at": issued_at,
        "expires_at": issued_at + valid_for,
        "payload_digest": _payload_digest(payload),
        "payload": payload,
    }
    unsigned = FederatedEnvelope(signature="0" * 128, **fields)
    try:
        signature = round_keys.sign(_ENVELOPE_DOMAIN, unsigned.signed_body())
    except FederatedIdentityError as error:
        raise FederatedTransportError(error.code, str(error)) from None
    return FederatedEnvelope(signature=signature, **fields)


@dataclass(frozen=True, slots=True)
class FederatedAcceptedMessage:
    """A verified message, ready for the receiver's own acceptance logic.

    Attributes:
        sender: Sender's round pseudonym; the only sender reference to keep
            with update metadata.
        sender_role: Sender's enrolled role.
        message_type: Message type token.
        sequence: Sender's sequence number.
        envelope_digest: :attr:`FederatedEnvelope.digest` of the envelope.
        payload_digest: Digest of the payload.
        payload: Verified payload bytes.
    """

    sender: str
    sender_role: FederatedParticipantRole
    message_type: str
    sequence: int
    envelope_digest: str
    payload_digest: str
    payload: bytes = field(repr=False)


class FederatedEnvelopeVerifier:
    """Per-receiver, per-round admission and envelope verification.

    Args:
        ledger: The receiver's verified identity-ledger copy. Append
            revocation, rotation and offboarding records to it as they
            arrive; every later envelope is checked against it.
        round_id: ``sha256:`` reference of the round, such as the verified
            round manifest digest.
        profile: The round's pinned protocol profile.
        local_pseudonym: The receiver's own round pseudonym.
        clock: Callable returning UTC seconds; defaults to the system clock.
        max_clock_skew: Tolerated skew in seconds.
        max_payload_bytes: Largest payload accepted.
    """

    def __init__(
        self,
        *,
        ledger: FederatedIdentityLedger,
        round_id: str,
        profile: FederatedProtocolProfile,
        local_pseudonym: str,
        clock: Callable[[], int] | None = None,
        max_clock_skew: int = 60,
        max_payload_bytes: int = DEFAULT_FEDERATED_MAX_PAYLOAD_BYTES,
    ) -> None:
        if type(ledger) is not FederatedIdentityLedger:
            raise TypeError("ledger must be FederatedIdentityLedger")
        if type(profile) is not FederatedProtocolProfile:
            raise TypeError("profile must be FederatedProtocolProfile")
        if type(round_id) is not str or _DIGEST.fullmatch(round_id) is None:
            _fail("invalid_envelope", "invalid round reference")
        if not _is_participant(local_pseudonym):
            _fail("invalid_envelope", "invalid local pseudonym")
        if (
            type(max_clock_skew) is not int
            or not 0 <= max_clock_skew <= MAX_FEDERATED_CLOCK_SKEW_SECONDS
        ):
            _fail("invalid_lifetime", "invalid clock skew")
        self._ledger = ledger
        self._round_id = round_id
        self._profile = profile
        self._profile_digest = profile.digest
        self._local = local_pseudonym
        self._clock = clock if clock is not None else _system_clock
        self._skew = max_clock_skew
        self._payload_limit = _payload_limit(max_payload_bytes)
        self._credentials: dict[str, FederatedRoundCredential] = {}
        self._enrollments: dict[str, str] = {}
        self._nonces: set[str] = set()
        self._sequences: set[tuple[str, int]] = set()

    @property
    def participants(self) -> tuple[str, ...]:
        """Return the admitted round pseudonyms in sorted order."""

        return tuple(sorted(self._credentials))

    def role_of(self, pseudonym: str) -> FederatedParticipantRole:
        """Return the role of an admitted pseudonym.

        Raises:
            FederatedTransportError: With ``unknown_participant``.
        """

        credential = self._credentials.get(pseudonym)
        if credential is None:
            _fail("unknown_participant", "sender was not admitted")
        return credential.role

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def admit(self, credential: FederatedRoundCredential) -> str:
        """Verify a round credential and admit its pseudonym for this round.

        Re-admitting the identical credential is a no-op, so retries are
        safe. One enrollment gets one pseudonym per round.

        Returns:
            The admitted round pseudonym.

        Raises:
            FederatedTransportError: With ``duplicate_round_credential`` or
                any :func:`~openmed.training.federated.identity.verify_round_credential`
                code.
        """

        try:
            verify_round_credential(
                credential,
                ledger=self._ledger,
                round_id=self._round_id,
                profile=self._profile,
                at=self._clock(),
                max_clock_skew=self._skew,
            )
        except FederatedTransportError:
            raise
        except FederatedIdentityError as error:
            raise FederatedTransportError(error.code, str(error)) from None
        pseudonym = credential.pseudonym
        existing = self._credentials.get(pseudonym)
        if existing is not None:
            if existing.digest != credential.digest:
                _fail("duplicate_round_credential", "pseudonym already admitted")
            return pseudonym
        if credential.enrollment_id in self._enrollments or pseudonym == self._local:
            _fail("duplicate_round_credential", "enrollment already admitted")
        self._credentials[pseudonym] = credential
        self._enrollments[credential.enrollment_id] = pseudonym
        return pseudonym

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def accept(self, message: bytes) -> FederatedAcceptedMessage:
        """Verify one wire message and return it, or raise before acceptance.

        Checks run in a fixed order: encoding, schema, protocol version and
        profile, round, recipient, sender admission, broadcast authority,
        signature, payload digest, the sender's current ledger status,
        credential expiry, the validity window, and finally replay. A message
        is recorded as seen only after every other check passed.

        Raises:
            FederatedTransportError: With a code from
                :data:`FEDERATED_TRANSPORT_ERROR_CODES`.
        """

        envelope = FederatedEnvelope.from_bytes(
            message, max_payload_bytes=self._payload_limit
        )
        if envelope.protocol_version not in SUPPORTED_FEDERATED_PROTOCOL_VERSIONS:
            _fail("unsupported_protocol_version", "protocol version not supported")
        if envelope.protocol_version != self._profile.protocol_version or (
            not hmac.compare_digest(
                envelope.protocol_profile_digest, self._profile_digest
            )
        ):
            _fail("downgrade_attempt", "envelope is not for the round's profile")
        if envelope.round_id != self._round_id:
            _fail("wrong_round", "envelope is for another round")
        broadcast = envelope.recipient == FEDERATED_BROADCAST_RECIPIENT
        if not broadcast and envelope.recipient != self._local:
            _fail("wrong_recipient", "envelope is for another recipient")
        credential = self._credentials.get(envelope.sender)
        if credential is None:
            _fail("unknown_participant", "sender was not admitted")
        if broadcast and credential.role is not FederatedParticipantRole.COORDINATOR:
            _fail("unauthorized_broadcast", "only a coordinator may broadcast")
        if not _verify(credential, envelope):
            _fail("invalid_signature", "envelope signature is invalid")
        if not hmac.compare_digest(
            _payload_digest(envelope.payload), envelope.payload_digest
        ):
            _fail("payload_digest_mismatch", "payload does not match its digest")
        now = self._clock()
        try:
            self._ledger.require_active(
                credential.enrollment_id, key_id=credential.site_key_id, at=now
            )
        except FederatedIdentityError as error:
            raise FederatedTransportError(error.code, str(error)) from None
        if now > credential.not_after + self._skew:
            _fail("expired_credential", "sender credential expired")
        if envelope.issued_at > now + self._skew:
            _fail("message_not_yet_valid", "envelope is not yet valid")
        if now > envelope.expires_at + self._skew:
            _fail("expired_message", "envelope expired")
        sequence_key = (envelope.sender, envelope.sequence)
        if envelope.nonce in self._nonces or sequence_key in self._sequences:
            _fail("replayed_message", "envelope was already accepted")
        self._nonces.add(envelope.nonce)
        self._sequences.add(sequence_key)
        return FederatedAcceptedMessage(
            sender=envelope.sender,
            sender_role=credential.role,
            message_type=envelope.message_type,
            sequence=envelope.sequence,
            envelope_digest=envelope.digest,
            payload_digest=envelope.payload_digest,
            payload=envelope.payload,
        )


def _verify(credential: FederatedRoundCredential, envelope: FederatedEnvelope) -> bool:
    return credential.round_keys.verify(
        _ENVELOPE_DOMAIN, envelope.signed_body(), envelope.signature
    )


def _system_clock() -> int:
    return int(time.time())


@runtime_checkable
class FederatedTransport(Protocol):
    """Injected byte transport between two participants.

    Implementations move opaque canonical envelope bytes and nothing else;
    authentication, replay and expiry checks are done by
    :class:`FederatedEnvelopeVerifier`, independent of the channel. OpenMed
    provides no networked implementation: bind one to a channel you operate
    when you need it.
    """

    def send(self, message: bytes) -> None:
        """Deliver one message to the peer."""

    def receive(self) -> bytes | None:
        """Return the next message, or ``None`` when none is waiting."""


class LoopbackTransport:
    """In-process FIFO transport; create connected endpoints with :meth:`pair`.

    Use it in tests and single-process simulations. It never touches the
    network or the file system.
    """

    __slots__ = ("_inbox", "_peer")

    def __init__(self) -> None:
        self._inbox: deque[bytes] = deque()
        self._peer: LoopbackTransport | None = None

    @classmethod
    def pair(cls) -> tuple[LoopbackTransport, LoopbackTransport]:
        """Return two endpoints connected to each other."""

        first, second = cls(), cls()
        first._peer, second._peer = second, first
        return first, second

    def send(self, message: bytes) -> None:
        """Queue ``message`` for the peer endpoint."""

        if type(message) is not bytes:
            _fail("invalid_envelope", "message must be bytes")
        if self._peer is None:
            _fail("transport_unavailable", "endpoint is not connected")
        self._peer._inbox.append(message)

    def receive(self) -> bytes | None:
        """Return the oldest queued message, or ``None``."""

        return self._inbox.popleft() if self._inbox else None


class AirGapTransport:
    """Exchange envelopes as files on operator-carried media; no network.

    ``send`` writes each message atomically to ``outbox`` as
    ``<counter>-<digest prefix>.omenv`` with owner-only permissions.
    ``receive`` returns files from ``inbox`` in name order, once each per
    transport instance; replays across instances are rejected by the
    verifier. Files hold canonical envelopes, identical to what a network
    transport would carry. Moving files between sites is the operator's job.

    Args:
        outbox: Existing directory this endpoint writes to.
        inbox: Existing directory this endpoint reads from.
        max_payload_bytes: Largest payload a received file may carry.

    Raises:
        FederatedTransportError: With ``transport_unavailable`` when a
            directory does not exist.
    """

    __slots__ = ("_consumed", "_counter", "_inbox", "_limit", "_outbox")

    def __init__(
        self,
        *,
        outbox: Path,
        inbox: Path,
        max_payload_bytes: int = DEFAULT_FEDERATED_MAX_PAYLOAD_BYTES,
    ) -> None:
        self._outbox = Path(outbox)
        self._inbox = Path(inbox)
        if not self._outbox.is_dir() or not self._inbox.is_dir():
            _fail("transport_unavailable", "air-gap directory does not exist")
        self._limit = _wire_limit(_payload_limit(max_payload_bytes))
        existing = [
            int(path.name[:12])
            for path in self._outbox.iterdir()
            if _AIR_GAP_NAME.fullmatch(path.name)
        ]
        self._counter = max(existing, default=-1) + 1
        self._consumed: set[str] = set()

    def send(self, message: bytes) -> None:
        """Write ``message`` atomically to the outbox."""

        if type(message) is not bytes:
            _fail("invalid_envelope", "message must be bytes")
        prefix = hashlib.sha256(message).hexdigest()[:16]
        name = f"{self._counter:012d}-{prefix}.omenv"
        target = self._outbox / name
        partial = self._outbox / f".{name}.partial"
        descriptor = os.open(
            partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(message)
            os.replace(partial, target)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        self._counter += 1

    def receive(self) -> bytes | None:
        """Return the next unread inbox file, or ``None``.

        Raises:
            FederatedTransportError: With ``envelope_too_large`` for a file
                beyond the size limit.
        """

        names = sorted(
            path.name
            for path in self._inbox.iterdir()
            if _AIR_GAP_NAME.fullmatch(path.name) and path.name not in self._consumed
        )
        if not names:
            return None
        name = names[0]
        self._consumed.add(name)
        path = self._inbox / name
        if path.stat().st_size > self._limit:
            _fail("envelope_too_large", "air-gap file exceeds the size limit")
        return path.read_bytes()


__all__ = [
    "DEFAULT_FEDERATED_MAX_PAYLOAD_BYTES",
    "FEDERATED_BROADCAST_RECIPIENT",
    "FEDERATED_ENVELOPE_SCHEMA_VERSION",
    "FEDERATED_TRANSPORT_ERROR_CODES",
    "MAX_FEDERATED_ENVELOPE_SECONDS",
    "AirGapTransport",
    "FederatedAcceptedMessage",
    "FederatedEnvelope",
    "FederatedEnvelopeVerifier",
    "FederatedTransport",
    "FederatedTransportError",
    "LoopbackTransport",
    "seal_envelope",
]

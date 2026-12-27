"""Pseudonymous federated site identity with a signed, append-only key ledger.

Every participant holds a local :class:`FederatedKeyPair`: an Ed25519 key for
signing and an X25519 key for key agreement. Private keys never leave the
object: OpenMed does not serialize, log or pickle them, and
:meth:`FederatedKeyPair.destroy` drops them once a key is rotated out or a
site is offboarded.

An operator-controlled :class:`FederatedIdentityAuthority` enrolls a
participant from a request the participant signed with its new key (proof of
possession). The enrollment record binds the participant's public keys to the
digests of its :class:`~openmed.training.federated.capabilities.FederatedClientCapabilities`
envelope and of the :class:`~openmed.training.federated.protocol.FederatedProtocolProfile`
it supports. Rotation (signed by the old and the new key), renegotiation of
capabilities or profile, revocation and offboarding are further signed records
in the same hash-chained :class:`FederatedIdentityLedger`. The ledger is
append-only, keeps every retired public key as audit evidence, and never lets
a key be enrolled twice.

No record names an institution. The ledger knows a participant only by an
opaque ``enr-`` enrollment identifier; the mapping to a real site stays with
the operator, outside OpenMed. For each round a participant derives fresh
ephemeral round keys and signs a :class:`FederatedRoundCredential` with its
enrolled key. Model-update metadata carries only the credential's round
pseudonym, which is unlinkable across rounds without the credential.

Every rejection raises :class:`FederatedIdentityError` with a stable ``code``
from :data:`FEDERATED_IDENTITY_ERROR_CODES` and a message that never contains
keys, signatures, identifiers or other submitted values. The ``cryptography``
package is imported only when a key is used; without it, operations raise
``cryptography_unavailable`` and name the ``openmed[federated]`` extra.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import SimpleNamespace
from typing import Any, Final, NoReturn, TypeVar

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.capabilities import (
    FederatedCapabilityError,
    FederatedClientCapabilities,
    require_profile_support,
)
from openmed.training.federated.protocol import FederatedProtocolProfile
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_IDENTITY_REQUEST_SCHEMA_VERSION: Final = (
    "openmed.training.federated.identity_request.v1"
)
FEDERATED_IDENTITY_RECORD_SCHEMA_VERSION: Final = (
    "openmed.training.federated.identity_record.v1"
)
FEDERATED_IDENTITY_LEDGER_SCHEMA_VERSION: Final = (
    "openmed.training.federated.identity_ledger.v1"
)
FEDERATED_ROUND_CREDENTIAL_SCHEMA_VERSION: Final = (
    "openmed.training.federated.round_credential.v1"
)
MAX_FEDERATED_ENROLLMENT_SECONDS: Final = 400 * 24 * 60 * 60
"""Longest lifetime one enrollment, rotation or renegotiation record grants."""

MAX_FEDERATED_ROUND_CREDENTIAL_SECONDS: Final = 31 * 24 * 60 * 60
"""Longest lifetime of one round credential."""

MAX_FEDERATED_CLOCK_SKEW_SECONDS: Final = 15 * 60
"""Largest clock skew a verifier may tolerate."""

FEDERATED_IDENTITY_ERROR_CODES: Final = frozenset(
    {
        "cryptography_unavailable",
        "invalid_key",
        "invalid_seed",
        "key_destroyed",
        "invalid_json",
        "unsupported_schema",
        "invalid_request",
        "invalid_record",
        "invalid_ledger",
        "invalid_credential",
        "invalid_signature",
        "invalid_lifetime",
        "capabilities_mismatch",
        "profile_mismatch",
        "profile_not_supported",
        "role_mismatch",
        "key_reuse",
        "replayed_request",
        "out_of_order_record",
        "unknown_participant",
        "retired_key",
        "revoked_participant",
        "offboarded_participant",
        "expired_enrollment",
        "participant_terminated",
        "wrong_round",
        "downgrade_attempt",
        "profile_not_enrolled",
        "credential_not_yet_valid",
        "expired_credential",
    }
)
"""Closed set of stable rejection codes."""

_REQUEST_DOMAIN: Final = b"openmed.training.federated.identity_request.v1\0"
_RECORD_DOMAIN: Final = b"openmed.training.federated.identity_record.v1\0"
_GENESIS_DOMAIN: Final = b"openmed.training.federated.identity_genesis.v1\0"
_CREDENTIAL_DOMAIN: Final = b"openmed.training.federated.round_credential.v1\0"
_KEY_ID_DOMAIN: Final = b"openmed.training.federated.public_keys.v1\0"
_ENROLLMENT_DOMAIN: Final = b"openmed.training.federated.enrollment_id.v1\0"
_PSEUDONYM_DOMAIN: Final = b"openmed.training.federated.round_pseudonym.v1\0"
_AGREEMENT_DOMAIN: Final = b"openmed.training.federated.key_agreement.v1\0"

_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_KEY_HEX: Final = re.compile(r"[0-9a-f]{64}\Z")
_SIGNATURE_HEX: Final = re.compile(r"[0-9a-f]{128}\Z")
_NONCE_HEX: Final = re.compile(r"[0-9a-f]{32}\Z")
_ENROLLMENT_ID: Final = re.compile(r"enr-[0-9a-f]{32}\Z")
_PSEUDONYM: Final = re.compile(r"rp-[0-9a-f]{32}\Z")
_MAX_JSON_CHARACTERS: Final = 4 * 1024 * 1024
_MAX_TIMESTAMP: Final = 2**40


class FederatedIdentityError(ValueError, LegacyRootedError):
    """Raised for an identity failure without echoing submitted values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable rejection code from :data:`FEDERATED_IDENTITY_ERROR_CODES`
            or, for transport failures, from the transport's code set.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


class FederatedParticipantRole(str, Enum):
    """Roles a ledger can enroll."""

    SITE = "site"
    COORDINATOR = "coordinator"

    def __str__(self) -> str:
        return self.value


class FederatedIdentityEvent(str, Enum):
    """Kinds of ledger record, in the order a participant can go through them."""

    ENROLL = "enroll"
    RENEGOTIATE = "renegotiate"
    ROTATE = "rotate"
    REVOKE = "revoke"
    OFFBOARD = "offboard"

    def __str__(self) -> str:
        return self.value


class FederatedRevocationReason(str, Enum):
    """Coded reasons for a revocation; free text is never recorded."""

    KEY_COMPROMISE = "key_compromise"
    POLICY_VIOLATION = "policy_violation"
    OPERATOR_REQUEST = "operator_request"

    def __str__(self) -> str:
        return self.value


class FederatedParticipantStatus(str, Enum):
    """Lifecycle status of one enrollment."""

    ACTIVE = "active"
    REVOKED = "revoked"
    OFFBOARDED = "offboarded"

    def __str__(self) -> str:
        return self.value


_REQUEST_EVENTS: Final = frozenset(
    {
        FederatedIdentityEvent.ENROLL,
        FederatedIdentityEvent.RENEGOTIATE,
        FederatedIdentityEvent.ROTATE,
    }
)


def _fail(code: str, message: str) -> NoReturn:
    raise FederatedIdentityError(code, message)


def _load_cryptography() -> SimpleNamespace:
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    except ImportError:
        raise FederatedIdentityError(
            "cryptography_unavailable",
            "federated site identity requires the cryptography package; "
            'install "openmed[federated]"',
        ) from None
    return SimpleNamespace(
        InvalidSignature=InvalidSignature,
        hashes=hashes,
        serialization=serialization,
        ed25519=ed25519,
        x25519=x25519,
        HKDF=HKDF,
    )


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _digest(domain: bytes, payload: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(domain + _canonical(payload)).hexdigest()


def _verify_signature(
    signing_key: str, domain: bytes, body: Mapping[str, Any], signature: str
) -> bool:
    crypto = _load_cryptography()
    try:
        public = crypto.ed25519.Ed25519PublicKey.from_public_bytes(
            bytes.fromhex(signing_key)
        )
        public.verify(bytes.fromhex(signature), domain + _canonical(body))
    except (crypto.InvalidSignature, ValueError):
        return False
    return True


@dataclass(frozen=True, slots=True)
class FederatedPublicKeys:
    """The public half of a :class:`FederatedKeyPair`.

    Args:
        signing_key: Raw Ed25519 public key as 64 lowercase hex characters.
        agreement_key: Raw X25519 public key as 64 lowercase hex characters.

    Raises:
        FederatedIdentityError: With ``invalid_key`` for a malformed key.
    """

    signing_key: str
    agreement_key: str

    def __post_init__(self) -> None:
        for value in (self.signing_key, self.agreement_key):
            if type(value) is not str or _KEY_HEX.fullmatch(value) is None:
                _fail("invalid_key", "invalid public key encoding")
        if self.signing_key == self.agreement_key:
            _fail("invalid_key", "signing and agreement keys must differ")

    @property
    def key_id(self) -> str:
        """Return the domain-separated ``sha256:`` reference of both keys."""

        return _digest(_KEY_ID_DOMAIN, self.to_dict())

    def verify(self, domain: bytes, body: Mapping[str, Any], signature: str) -> bool:
        """Return whether ``signature`` is this signing key's over ``body``.

        Args:
            domain: Domain-separation prefix the signer used.
            body: JSON-compatible mapping that was signed.
            signature: Ed25519 signature as 128 lowercase hex characters.
        """

        if type(signature) is not str or _SIGNATURE_HEX.fullmatch(signature) is None:
            return False
        return _verify_signature(self.signing_key, domain, body, signature)

    def to_dict(self) -> dict[str, str]:
        """Return a fresh mapping of the public keys."""

        return {"signing_key": self.signing_key, "agreement_key": self.agreement_key}

    @classmethod
    def from_dict(cls, payload: object) -> FederatedPublicKeys:
        """Validate a mapping with exactly the two public key fields."""

        if (
            type(payload) is not dict
            or any(type(key) is not str for key in payload)
            or payload.keys() != {"signing_key", "agreement_key"}
        ):
            _fail("invalid_key", "invalid public key fields")
        return cls(payload["signing_key"], payload["agreement_key"])


class FederatedKeyPair:
    """Local Ed25519 signing and X25519 agreement keys of one participant.

    The private keys stay inside this object. It has no serialization,
    representation or pickling path that reveals them; :meth:`export_seeds`
    exists only to hand the seeds to the operator's own key custody.

    Use :meth:`generate` for fresh keys or :meth:`from_seeds` to restore keys
    from local custody.
    """

    __slots__ = ("_agreement", "_public", "_signing")

    def __init__(self, signing: object, agreement: object) -> None:
        crypto = _load_cryptography()
        if not isinstance(signing, crypto.ed25519.Ed25519PrivateKey) or not (
            isinstance(agreement, crypto.x25519.X25519PrivateKey)
        ):
            _fail("invalid_key", "invalid private key types")
        raw = crypto.serialization.Encoding.Raw
        public_format = crypto.serialization.PublicFormat.Raw
        self._signing: Any = signing
        self._agreement: Any = agreement
        self._public = FederatedPublicKeys(
            signing.public_key().public_bytes(raw, public_format).hex(),
            agreement.public_key().public_bytes(raw, public_format).hex(),
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def generate(cls) -> FederatedKeyPair:
        """Return a key pair generated from the operating system's CSPRNG."""

        crypto = _load_cryptography()
        return cls(
            crypto.ed25519.Ed25519PrivateKey.generate(),
            crypto.x25519.X25519PrivateKey.generate(),
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_seeds(cls, signing_seed: bytes, agreement_seed: bytes) -> FederatedKeyPair:
        """Restore a key pair from two distinct 32-byte private seeds.

        Raises:
            FederatedIdentityError: With ``invalid_seed`` for malformed seeds.
        """

        if (
            type(signing_seed) is not bytes
            or type(agreement_seed) is not bytes
            or len(signing_seed) != 32
            or len(agreement_seed) != 32
            or hmac.compare_digest(signing_seed, agreement_seed)
        ):
            _fail("invalid_seed", "seeds must be two distinct 32-byte values")
        crypto = _load_cryptography()
        return cls(
            crypto.ed25519.Ed25519PrivateKey.from_private_bytes(signing_seed),
            crypto.x25519.X25519PrivateKey.from_private_bytes(agreement_seed),
        )

    @property
    def public_keys(self) -> FederatedPublicKeys:
        """Return the public keys; available even after :meth:`destroy`."""

        return self._public

    @property
    def destroyed(self) -> bool:
        """Return whether the private keys were dropped."""

        return self._signing is None

    def sign(self, domain: bytes, body: Mapping[str, Any]) -> str:
        """Sign the canonical JSON of ``body`` under a domain separator.

        Args:
            domain: Domain-separation prefix that names the record type.
            body: JSON-compatible mapping to sign.

        Returns:
            The Ed25519 signature as 128 lowercase hex characters.

        Raises:
            FederatedIdentityError: With ``key_destroyed`` after :meth:`destroy`.
        """

        if self._signing is None:
            _fail("key_destroyed", "key pair was destroyed")
        if type(domain) is not bytes or not domain.endswith(b"\0"):
            _fail("invalid_request", "invalid signing domain")
        return self._signing.sign(domain + _canonical(body)).hex()

    def agree(
        self, peer: FederatedPublicKeys, *, info: bytes, length: int = 32
    ) -> bytes:
        """Derive a shared key with ``peer`` by X25519 and HKDF-SHA256.

        Both sides derive the same bytes. ``info`` binds the key to its use,
        for example a round identifier and a channel label; the salt is the
        ordered pair of key identifiers.

        Raises:
            FederatedIdentityError: With ``key_destroyed`` after :meth:`destroy`
                or ``invalid_key`` for a degenerate peer key.
        """

        if self._agreement is None:
            _fail("key_destroyed", "key pair was destroyed")
        if type(peer) is not FederatedPublicKeys:
            _fail("invalid_key", "peer must be FederatedPublicKeys")
        if type(info) is not bytes or not info or type(length) is not int:
            _fail("invalid_request", "invalid key agreement parameters")
        if not 16 <= length <= 64:
            _fail("invalid_request", "invalid key agreement length")
        crypto = _load_cryptography()
        try:
            shared = self._agreement.exchange(
                crypto.x25519.X25519PublicKey.from_public_bytes(
                    bytes.fromhex(peer.agreement_key)
                )
            )
        except ValueError:
            raise FederatedIdentityError(
                "invalid_key", "key agreement failed"
            ) from None
        salt = "".join(sorted((self._public.key_id, peer.key_id))).encode("ascii")
        return crypto.HKDF(
            algorithm=crypto.hashes.SHA256(),
            length=length,
            salt=hashlib.sha256(salt).digest(),
            info=_AGREEMENT_DOMAIN + info,
        ).derive(shared)

    def export_seeds(self) -> tuple[bytes, bytes]:
        """Return the two private seeds for the operator's own key custody.

        Never log, print or store the result outside a key custody system.

        Raises:
            FederatedIdentityError: With ``key_destroyed`` after :meth:`destroy`.
        """

        if self._signing is None or self._agreement is None:
            _fail("key_destroyed", "key pair was destroyed")
        crypto = _load_cryptography()
        raw = crypto.serialization.Encoding.Raw
        private_format = crypto.serialization.PrivateFormat.Raw
        none = crypto.serialization.NoEncryption()
        return (
            self._signing.private_bytes(raw, private_format, none),
            self._agreement.private_bytes(raw, private_format, none),
        )

    def destroy(self) -> None:
        """Drop the private keys; later signing or agreement fails.

        This releases OpenMed's references only. Python cannot guarantee that
        no copy remains in memory, so treat destruction as best effort and
        rely on revocation in the ledger for security.
        """

        self._signing = None
        self._agreement = None

    def __repr__(self) -> str:
        state = "destroyed" if self.destroyed else "active"
        return f"FederatedKeyPair(<{state}>)"

    def __reduce__(self) -> NoReturn:
        raise TypeError("FederatedKeyPair cannot be serialized")

    def __copy__(self) -> NoReturn:
        raise TypeError("FederatedKeyPair cannot be copied")

    def __deepcopy__(self, memo: object) -> NoReturn:
        raise TypeError("FederatedKeyPair cannot be copied")


def _optional_digest(value: object, code: str) -> str | None:
    if value is None:
        return None
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail(code, "invalid digest reference")
    return value


def _require_digest(value: object, code: str) -> str:
    if value is None:
        _fail(code, "missing digest reference")
    return _optional_digest(value, code)  # type: ignore[return-value]


def _timestamp(value: object, code: str) -> int:
    if type(value) is not int or not 0 <= value < _MAX_TIMESTAMP:
        _fail(code, "invalid timestamp")
    return value


def _lifetime(value: object, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        _fail("invalid_lifetime", "invalid lifetime")
    return value


_Member = TypeVar("_Member", bound=Enum)


def _member(value: object, kind: type[_Member], code: str) -> _Member:
    if type(value) is kind:
        return value  # type: ignore[return-value]
    known = {member.value: member for member in kind}
    if type(value) is not str or value not in known:
        _fail(code, "unknown enumerated value")
    return known[value]


def _require_fields(
    payload: object, expected: frozenset[str], code: str
) -> dict[str, Any]:
    if (
        type(payload) is not dict
        or any(type(key) is not str for key in payload)
        or payload.keys() != expected
    ):
        _fail(code, "invalid fields")
    return payload


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate fields")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    _fail("invalid_json", "non-finite number")


def _reject_float(value: str) -> NoReturn:
    _fail("invalid_json", "unexpected fractional number")


def _loads(payload: object) -> Any:
    if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
        _fail("invalid_json", "invalid JSON")
    try:
        return json.loads(
            payload,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
            parse_float=_reject_float,
        )
    except FederatedIdentityError:
        raise
    except (ValueError, RecursionError):
        raise FederatedIdentityError("invalid_json", "invalid JSON") from None


def _dumps(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _nonce(value: str | None) -> str:
    if value is None:
        return secrets.token_hex(16)
    if type(value) is not str or _NONCE_HEX.fullmatch(value) is None:
        _fail("invalid_request", "nonce must be 32 lowercase hex characters")
    return value


def _system_clock() -> int:
    return int(time.time())


_REQUEST_FIELDS: Final = frozenset(
    {
        "schema_version",
        "event",
        "role",
        "enrollment_id",
        "public_keys",
        "previous_key_id",
        "capabilities_digest",
        "protocol_profile_digest",
        "nonce",
        "signatures",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedIdentityRequest:
    """A participant-signed request to enroll, rotate or renegotiate.

    Build requests with :func:`request_enrollment`, :func:`request_rotation`
    or :func:`request_renegotiation`; they sign with the right keys.

    Args:
        event: ``enroll``, ``rotate`` or ``renegotiate``.
        role: Role of the participant.
        enrollment_id: Existing enrollment; ``None`` when enrolling.
        public_keys: Keys being enrolled or rotated in; for renegotiation, the
            current keys.
        previous_key_id: Key identifier being rotated out (rotation only).
        capabilities_digest: Capability envelope digest; required for sites
            when enrolling or renegotiating, ``None`` otherwise.
        protocol_profile_digest: Protocol profile digest; required when
            enrolling or renegotiating, ``None`` for rotation.
        nonce: 32 lowercase hex characters that make the request unique.
        signatures: One signature by ``public_keys``, or for rotation the
            signature of the old key followed by that of the new key.
        schema_version: Exact supported request schema identifier.

    Raises:
        FederatedIdentityError: With ``invalid_request`` for a malformed or
            inconsistent request. Signatures are checked by the ledger.
    """

    event: FederatedIdentityEvent
    role: FederatedParticipantRole
    enrollment_id: str | None
    public_keys: FederatedPublicKeys
    previous_key_id: str | None
    capabilities_digest: str | None
    protocol_profile_digest: str | None
    nonce: str
    signatures: tuple[str, ...]
    schema_version: str = FEDERATED_IDENTITY_REQUEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_IDENTITY_REQUEST_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported identity request schema")
        event = _member(self.event, FederatedIdentityEvent, "invalid_request")
        role = _member(self.role, FederatedParticipantRole, "invalid_request")
        if event not in _REQUEST_EVENTS:
            _fail("invalid_request", "event cannot be requested by a participant")
        if type(self.public_keys) is not FederatedPublicKeys:
            _fail("invalid_request", "invalid public keys")
        if type(self.nonce) is not str or _NONCE_HEX.fullmatch(self.nonce) is None:
            _fail("invalid_request", "invalid nonce")
        enrolling = event is FederatedIdentityEvent.ENROLL
        rotating = event is FederatedIdentityEvent.ROTATE
        if enrolling != (self.enrollment_id is None):
            _fail("invalid_request", "enrollment identifier presence is invalid")
        if self.enrollment_id is not None and (
            type(self.enrollment_id) is not str
            or _ENROLLMENT_ID.fullmatch(self.enrollment_id) is None
        ):
            _fail("invalid_request", "invalid enrollment identifier")
        if rotating:
            _require_digest(self.previous_key_id, "invalid_request")
            if self.previous_key_id == self.public_keys.key_id:
                _fail("invalid_request", "rotation must change the keys")
            if (
                self.capabilities_digest is not None
                or self.protocol_profile_digest is not None
            ):
                _fail("invalid_request", "rotation cannot change bound digests")
        else:
            if self.previous_key_id is not None:
                _fail("invalid_request", "only rotation names a previous key")
            _require_digest(self.protocol_profile_digest, "invalid_request")
            if role is FederatedParticipantRole.SITE:
                _require_digest(self.capabilities_digest, "invalid_request")
            elif self.capabilities_digest is not None:
                _fail("invalid_request", "a coordinator has no capability envelope")
        expected = 2 if rotating else 1
        signatures = self.signatures
        if (
            type(signatures) is not tuple
            or len(signatures) != expected
            or any(
                type(item) is not str or _SIGNATURE_HEX.fullmatch(item) is None
                for item in signatures
            )
        ):
            _fail("invalid_request", "invalid request signatures")
        object.__setattr__(self, "event", event)
        object.__setattr__(self, "role", role)

    def signed_body(self) -> dict[str, Any]:
        """Return the mapping the signatures cover (every field but them)."""

        body = self.to_dict()
        del body["signatures"]
        return body

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the request."""

        return _digest(_REQUEST_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "event": self.event.value,
            "role": self.role.value,
            "enrollment_id": self.enrollment_id,
            "public_keys": self.public_keys.to_dict(),
            "previous_key_id": self.previous_key_id,
            "capabilities_digest": self.capabilities_digest,
            "protocol_profile_digest": self.protocol_profile_digest,
            "nonce": self.nonce,
            "signatures": list(self.signatures),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FederatedIdentityRequest:
        """Validate a JSON-style mapping with exactly the request fields."""

        data = _require_fields(payload, _REQUEST_FIELDS, "invalid_request")
        if type(data["signatures"]) is not list:
            _fail("invalid_request", "invalid request signatures")
        return cls(
            schema_version=data["schema_version"],
            event=_member(data["event"], FederatedIdentityEvent, "invalid_request"),
            role=_member(data["role"], FederatedParticipantRole, "invalid_request"),
            enrollment_id=data["enrollment_id"],
            public_keys=FederatedPublicKeys.from_dict(data["public_keys"]),
            previous_key_id=data["previous_key_id"],
            capabilities_digest=_optional_digest(
                data["capabilities_digest"], "invalid_request"
            ),
            protocol_profile_digest=_optional_digest(
                data["protocol_profile_digest"], "invalid_request"
            ),
            nonce=data["nonce"],
            signatures=tuple(data["signatures"]),
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedIdentityRequest:
        """Parse bounded JSON, rejecting duplicate keys and fractional numbers."""

        return cls.from_dict(_loads(payload))


def _bound_digests(
    profile: FederatedProtocolProfile,
    capabilities: FederatedClientCapabilities | None,
    role: FederatedParticipantRole,
) -> tuple[str | None, str]:
    if type(profile) is not FederatedProtocolProfile:
        raise TypeError("profile must be FederatedProtocolProfile")
    if role is FederatedParticipantRole.COORDINATOR:
        if capabilities is not None:
            _fail("role_mismatch", "a coordinator has no capability envelope")
        return None, profile.digest
    if type(capabilities) is not FederatedClientCapabilities:
        raise TypeError("capabilities must be FederatedClientCapabilities")
    try:
        require_profile_support(capabilities, profile)
    except FederatedCapabilityError:
        _fail("profile_not_supported", "capabilities do not support the profile")
    return capabilities.digest, profile.digest


def _require_keys(keys: object) -> FederatedKeyPair:
    if type(keys) is not FederatedKeyPair:
        raise TypeError("keys must be FederatedKeyPair")
    if keys.destroyed:
        _fail("key_destroyed", "key pair was destroyed")
    return keys


def _signed_request(
    signers: tuple[FederatedKeyPair, ...], **fields: Any
) -> FederatedIdentityRequest:
    placeholder = FederatedIdentityRequest(
        signatures=("0" * 128,) * len(signers), **fields
    )
    body = placeholder.signed_body()
    signatures = tuple(signer.sign(_REQUEST_DOMAIN, body) for signer in signers)
    return FederatedIdentityRequest(signatures=signatures, **fields)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def request_enrollment(
    keys: FederatedKeyPair,
    *,
    profile: FederatedProtocolProfile,
    capabilities: FederatedClientCapabilities | None = None,
    role: FederatedParticipantRole = FederatedParticipantRole.SITE,
    nonce: str | None = None,
) -> FederatedIdentityRequest:
    """Build an enrollment request signed by the participant's new keys.

    A site binds its capability envelope; a coordinator has none. The site
    checks locally that its capabilities support the profile before asking.

    Args:
        keys: The participant's freshly generated local keys.
        profile: Protocol profile the participant agrees to run under.
        capabilities: The site's capability envelope; ``None`` for a
            coordinator.
        role: Role being requested.
        nonce: Optional fixed nonce for reproducible tests; random otherwise.

    Raises:
        FederatedIdentityError: With ``profile_not_supported``,
            ``role_mismatch`` or ``key_destroyed``.
    """

    keys = _require_keys(keys)
    role = _member(role, FederatedParticipantRole, "invalid_request")
    capabilities_digest, profile_digest = _bound_digests(profile, capabilities, role)
    return _signed_request(
        (keys,),
        event=FederatedIdentityEvent.ENROLL,
        role=role,
        enrollment_id=None,
        public_keys=keys.public_keys,
        previous_key_id=None,
        capabilities_digest=capabilities_digest,
        protocol_profile_digest=profile_digest,
        nonce=_nonce(nonce),
    )


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def request_rotation(
    current: FederatedKeyPair,
    replacement: FederatedKeyPair,
    *,
    enrollment_id: str,
    role: FederatedParticipantRole = FederatedParticipantRole.SITE,
    nonce: str | None = None,
) -> FederatedIdentityRequest:
    """Build a rotation request signed by both the current and the new keys.

    After the authority records the rotation, destroy ``current``: the ledger
    rejects anything it signs from then on.

    Raises:
        FederatedIdentityError: With ``key_destroyed`` or ``invalid_request``.
    """

    current = _require_keys(current)
    replacement = _require_keys(replacement)
    return _signed_request(
        (current, replacement),
        event=FederatedIdentityEvent.ROTATE,
        role=_member(role, FederatedParticipantRole, "invalid_request"),
        enrollment_id=enrollment_id,
        public_keys=replacement.public_keys,
        previous_key_id=current.public_keys.key_id,
        capabilities_digest=None,
        protocol_profile_digest=None,
        nonce=_nonce(nonce),
    )


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def request_renegotiation(
    keys: FederatedKeyPair,
    *,
    enrollment_id: str,
    profile: FederatedProtocolProfile,
    capabilities: FederatedClientCapabilities | None = None,
    role: FederatedParticipantRole = FederatedParticipantRole.SITE,
    nonce: str | None = None,
) -> FederatedIdentityRequest:
    """Build a request that rebinds an enrollment to a new profile or envelope.

    Raises:
        FederatedIdentityError: With ``profile_not_supported``,
            ``role_mismatch`` or ``key_destroyed``.
    """

    keys = _require_keys(keys)
    role = _member(role, FederatedParticipantRole, "invalid_request")
    capabilities_digest, profile_digest = _bound_digests(profile, capabilities, role)
    return _signed_request(
        (keys,),
        event=FederatedIdentityEvent.RENEGOTIATE,
        role=role,
        enrollment_id=enrollment_id,
        public_keys=keys.public_keys,
        previous_key_id=None,
        capabilities_digest=capabilities_digest,
        protocol_profile_digest=profile_digest,
        nonce=_nonce(nonce),
    )


_RECORD_FIELDS: Final = frozenset(
    {
        "schema_version",
        "sequence",
        "previous_digest",
        "event",
        "enrollment_id",
        "role",
        "request",
        "reason",
        "issued_at",
        "not_after",
        "authority_key_id",
        "signature",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedIdentityRecord:
    """One authority-signed, hash-chained entry of the identity ledger.

    Records are created by :class:`FederatedIdentityAuthority` and verified by
    :meth:`FederatedIdentityLedger.append`. They carry public keys, digests,
    coded reasons and integer UTC timestamps only.

    Args:
        sequence: Zero-based position in the ledger.
        previous_digest: Digest of the preceding record, or the ledger's
            genesis digest for the first record.
        event: Lifecycle event the record applies.
        enrollment_id: Opaque ``enr-`` identifier of the enrollment.
        role: Role of the enrolled participant.
        request: Participant-signed request for enroll, rotate and
            renegotiate; ``None`` for revoke and offboard.
        reason: Coded reason, required for revoke and ``None`` otherwise.
        issued_at: UTC seconds at which the authority issued the record.
        not_after: UTC seconds after which the enrollment expires; ``None``
            for revoke and offboard.
        authority_key_id: Key identifier of the signing authority.
        signature: Authority signature over every other field.
        schema_version: Exact supported record schema identifier.

    Raises:
        FederatedIdentityError: With ``invalid_record`` for a malformed record.
    """

    sequence: int
    previous_digest: str
    event: FederatedIdentityEvent
    enrollment_id: str
    role: FederatedParticipantRole
    request: FederatedIdentityRequest | None
    reason: FederatedRevocationReason | None
    issued_at: int
    not_after: int | None
    authority_key_id: str
    signature: str
    schema_version: str = FEDERATED_IDENTITY_RECORD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_IDENTITY_RECORD_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported identity record schema")
        if type(self.sequence) is not int or not 0 <= self.sequence < _MAX_TIMESTAMP:
            _fail("invalid_record", "invalid record sequence")
        _require_digest(self.previous_digest, "invalid_record")
        _require_digest(self.authority_key_id, "invalid_record")
        event = _member(self.event, FederatedIdentityEvent, "invalid_record")
        role = _member(self.role, FederatedParticipantRole, "invalid_record")
        if (
            type(self.enrollment_id) is not str
            or _ENROLLMENT_ID.fullmatch(self.enrollment_id) is None
        ):
            _fail("invalid_record", "invalid enrollment identifier")
        issued_at = _timestamp(self.issued_at, "invalid_record")
        if event in _REQUEST_EVENTS:
            request = self.request
            if (
                type(request) is not FederatedIdentityRequest
                or request.event is not event
                or request.role is not role
            ):
                _fail("invalid_record", "record request does not match the event")
            if self.reason is not None:
                _fail("invalid_record", "only revocation carries a reason")
            not_after = _timestamp(self.not_after, "invalid_record")
            if (
                not issued_at
                < not_after
                <= issued_at + (MAX_FEDERATED_ENROLLMENT_SECONDS)
            ):
                _fail("invalid_record", "invalid enrollment lifetime")
        else:
            if self.request is not None or self.not_after is not None:
                _fail("invalid_record", "revocation records carry no request")
            if event is FederatedIdentityEvent.REVOKE:
                object.__setattr__(
                    self,
                    "reason",
                    _member(self.reason, FederatedRevocationReason, "invalid_record"),
                )
            elif self.reason is not None:
                _fail("invalid_record", "only revocation carries a reason")
        if (
            type(self.signature) is not str
            or _SIGNATURE_HEX.fullmatch(self.signature) is None
        ):
            _fail("invalid_record", "invalid record signature encoding")
        object.__setattr__(self, "event", event)
        object.__setattr__(self, "role", role)

    def signed_body(self) -> dict[str, Any]:
        """Return the mapping the authority signature covers."""

        body = self.to_dict()
        del body["signature"]
        return body

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the record."""

        return _digest(_RECORD_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "sequence": self.sequence,
            "previous_digest": self.previous_digest,
            "event": self.event.value,
            "enrollment_id": self.enrollment_id,
            "role": self.role.value,
            "request": None if self.request is None else self.request.to_dict(),
            "reason": None if self.reason is None else self.reason.value,
            "issued_at": self.issued_at,
            "not_after": self.not_after,
            "authority_key_id": self.authority_key_id,
            "signature": self.signature,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FederatedIdentityRecord:
        """Validate a JSON-style mapping with exactly the record fields."""

        data = _require_fields(payload, _RECORD_FIELDS, "invalid_record")
        request = data["request"]
        return cls(
            schema_version=data["schema_version"],
            sequence=data["sequence"],
            previous_digest=data["previous_digest"],
            event=_member(data["event"], FederatedIdentityEvent, "invalid_record"),
            enrollment_id=data["enrollment_id"],
            role=_member(data["role"], FederatedParticipantRole, "invalid_record"),
            request=None
            if request is None
            else FederatedIdentityRequest.from_dict(request),
            reason=None
            if data["reason"] is None
            else _member(data["reason"], FederatedRevocationReason, "invalid_record"),
            issued_at=data["issued_at"],
            not_after=data["not_after"],
            authority_key_id=data["authority_key_id"],
            signature=data["signature"],
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedIdentityRecord:
        """Parse bounded JSON, rejecting duplicate keys and fractional numbers."""

        return cls.from_dict(_loads(payload))


@dataclass(frozen=True, slots=True)
class FederatedParticipantState:
    """A read-only snapshot of one enrollment, derived from the ledger.

    Attributes:
        enrollment_id: Opaque ``enr-`` identifier.
        role: Enrolled role.
        status: ``active``, ``revoked`` or ``offboarded``.
        public_keys: Current keys; ``None`` once revoked or offboarded.
        capabilities_digest: Bound capability envelope digest, if a site.
        protocol_profile_digest: Bound protocol profile digest.
        not_after: UTC seconds after which the enrollment expires.
        retired_key_ids: Key identifiers rotated out, oldest first.
        last_sequence: Sequence of the latest record for the enrollment.
    """

    enrollment_id: str
    role: FederatedParticipantRole
    status: FederatedParticipantStatus
    public_keys: FederatedPublicKeys | None
    capabilities_digest: str | None
    protocol_profile_digest: str
    not_after: int
    retired_key_ids: tuple[str, ...]
    last_sequence: int


@dataclass(slots=True)
class _State:
    role: FederatedParticipantRole
    status: FederatedParticipantStatus
    public_keys: FederatedPublicKeys | None
    capabilities_digest: str | None
    protocol_profile_digest: str
    not_after: int
    retired: list[str] = field(default_factory=list)
    last_sequence: int = 0


_STATUS_CODES: Final = {
    FederatedParticipantStatus.REVOKED: (
        "revoked_participant",
        "participant was revoked",
    ),
    FederatedParticipantStatus.OFFBOARDED: (
        "offboarded_participant",
        "participant was offboarded",
    ),
}


def _enrollment_id(authority_key_id: str, request_digest: str) -> str:
    material = (authority_key_id + request_digest).encode("ascii")
    return "enr-" + hashlib.sha256(_ENROLLMENT_DOMAIN + material).hexdigest()[:32]


class FederatedIdentityLedger:
    """An append-only, hash-chained, authority-signed identity ledger.

    The ledger trusts exactly one authority key, pinned at construction.
    :meth:`append` accepts a record only if the authority signed it, it
    extends the chain, its participant signatures are valid, and the lifecycle
    transition is allowed. Revoked and offboarded enrollments are terminal; a
    key, once enrolled, can never be enrolled again, and a request can be used
    once. Retired public keys stay in the ledger, so every earlier record
    keeps verifying after rotation or offboarding.

    Coordinators and sites each keep a verified copy and append the records
    the authority distributes, over a network transport or as files carried
    across an air gap: the records are self-authenticating either way.

    Args:
        authority: Public keys of the trusted authority.
        records: Records to replay into the ledger, each fully verified.
    """

    def __init__(
        self,
        authority: FederatedPublicKeys,
        records: Iterable[FederatedIdentityRecord] = (),
    ) -> None:
        if type(authority) is not FederatedPublicKeys:
            raise TypeError("authority must be FederatedPublicKeys")
        self._authority = authority
        self._authority_key_id = authority.key_id
        self._genesis = _digest(
            _GENESIS_DOMAIN, {"authority_key_id": self._authority_key_id}
        )
        self._records: list[FederatedIdentityRecord] = []
        self._states: dict[str, _State] = {}
        self._keys: dict[str, tuple[str, FederatedPublicKeys]] = {}
        self._signing_keys: set[str] = {authority.signing_key}
        self._agreement_keys: set[str] = {authority.agreement_key}
        self._requests: set[str] = set()
        for record in records:
            self.append(record)

    @property
    def authority(self) -> FederatedPublicKeys:
        """Return the pinned authority public keys."""

        return self._authority

    @property
    def records(self) -> tuple[FederatedIdentityRecord, ...]:
        """Return every record in ledger order."""

        return tuple(self._records)

    @property
    def head_digest(self) -> str:
        """Return the digest the next record must reference."""

        return self._records[-1].digest if self._records else self._genesis

    def __len__(self) -> int:
        return len(self._records)

    def append(self, record: FederatedIdentityRecord) -> None:
        """Verify ``record`` and append it, or raise without changing state.

        Raises:
            FederatedIdentityError: With ``out_of_order_record``,
                ``invalid_signature``, ``replayed_request``, ``key_reuse``,
                ``unknown_participant``, ``participant_terminated``,
                ``role_mismatch``, ``retired_key`` or ``invalid_record``.
        """

        if type(record) is not FederatedIdentityRecord:
            raise TypeError("record must be FederatedIdentityRecord")
        if (
            record.sequence != len(self._records)
            or record.previous_digest != self.head_digest
            or (self._records and record.issued_at < self._records[-1].issued_at)
        ):
            _fail("out_of_order_record", "record does not extend the ledger")
        if record.authority_key_id != self._authority_key_id or not _verify_signature(
            self._authority.signing_key,
            _RECORD_DOMAIN,
            record.signed_body(),
            record.signature,
        ):
            _fail("invalid_signature", "record is not signed by the authority")
        request = record.request
        if request is not None and request.digest in self._requests:
            _fail("replayed_request", "request was already recorded")
        event = record.event
        if event is FederatedIdentityEvent.ENROLL:
            self._check_enroll(record)
        else:
            self._check_transition(record)
        self._apply(record)

    def _check_enroll(self, record: FederatedIdentityRecord) -> None:
        request = record.request
        assert request is not None
        if record.enrollment_id in self._states or record.enrollment_id != (
            _enrollment_id(self._authority_key_id, request.digest)
        ):
            _fail("invalid_record", "invalid enrollment identifier")
        self._check_new_keys(request.public_keys)
        if not _verify_signature(
            request.public_keys.signing_key,
            _REQUEST_DOMAIN,
            request.signed_body(),
            request.signatures[0],
        ):
            _fail("invalid_signature", "request is not signed by the new keys")

    def _check_transition(self, record: FederatedIdentityRecord) -> None:
        state = self._states.get(record.enrollment_id)
        if state is None:
            _fail("unknown_participant", "enrollment is not in the ledger")
        if state.status is not FederatedParticipantStatus.ACTIVE:
            _fail("participant_terminated", "enrollment is no longer active")
        if record.role is not state.role:
            _fail("role_mismatch", "record role differs from the enrollment")
        request = record.request
        if request is None:
            return
        if request.enrollment_id != record.enrollment_id:
            _fail("invalid_record", "request names another enrollment")
        if record.issued_at > state.not_after:
            _fail("expired_enrollment", "enrollment expired; enroll again")
        current = state.public_keys
        assert current is not None
        if record.event is FederatedIdentityEvent.ROTATE:
            if request.previous_key_id != current.key_id:
                code = (
                    "retired_key"
                    if request.previous_key_id in state.retired
                    else "invalid_record"
                )
                _fail(code, "rotation does not start from the current key")
            self._check_new_keys(request.public_keys)
            body = request.signed_body()
            old_ok = _verify_signature(
                current.signing_key, _REQUEST_DOMAIN, body, request.signatures[0]
            )
            new_ok = _verify_signature(
                request.public_keys.signing_key,
                _REQUEST_DOMAIN,
                body,
                request.signatures[1],
            )
            if not (old_ok and new_ok):
                _fail("invalid_signature", "rotation needs the old and new keys")
            return
        if request.public_keys != current:
            code = (
                "retired_key"
                if request.public_keys.key_id in state.retired
                else "invalid_record"
            )
            _fail(code, "renegotiation must use the current keys")
        if not _verify_signature(
            current.signing_key,
            _REQUEST_DOMAIN,
            request.signed_body(),
            request.signatures[0],
        ):
            _fail("invalid_signature", "request is not signed by the current keys")

    def _check_new_keys(self, keys: FederatedPublicKeys) -> None:
        if keys.signing_key in self._signing_keys or (
            keys.agreement_key in self._agreement_keys
        ):
            _fail("key_reuse", "a key may be enrolled only once")

    def _apply(self, record: FederatedIdentityRecord) -> None:
        request = record.request
        event = record.event
        if event is FederatedIdentityEvent.ENROLL:
            assert request is not None and record.not_after is not None
            assert request.protocol_profile_digest is not None
            self._states[record.enrollment_id] = _State(
                role=record.role,
                status=FederatedParticipantStatus.ACTIVE,
                public_keys=request.public_keys,
                capabilities_digest=request.capabilities_digest,
                protocol_profile_digest=request.protocol_profile_digest,
                not_after=record.not_after,
                last_sequence=record.sequence,
            )
            self._remember_keys(record.enrollment_id, request.public_keys)
        else:
            state = self._states[record.enrollment_id]
            if event is FederatedIdentityEvent.ROTATE:
                assert request is not None and record.not_after is not None
                assert state.public_keys is not None
                state.retired.append(state.public_keys.key_id)
                state.public_keys = request.public_keys
                state.not_after = record.not_after
                self._remember_keys(record.enrollment_id, request.public_keys)
            elif event is FederatedIdentityEvent.RENEGOTIATE:
                assert request is not None and record.not_after is not None
                assert request.protocol_profile_digest is not None
                state.capabilities_digest = request.capabilities_digest
                state.protocol_profile_digest = request.protocol_profile_digest
                state.not_after = record.not_after
            else:
                assert state.public_keys is not None
                state.retired.append(state.public_keys.key_id)
                state.public_keys = None
                state.status = (
                    FederatedParticipantStatus.REVOKED
                    if event is FederatedIdentityEvent.REVOKE
                    else FederatedParticipantStatus.OFFBOARDED
                )
            state.last_sequence = record.sequence
        if request is not None:
            self._requests.add(request.digest)
        self._records.append(record)

    def _remember_keys(self, enrollment_id: str, keys: FederatedPublicKeys) -> None:
        self._keys[keys.key_id] = (enrollment_id, keys)
        self._signing_keys.add(keys.signing_key)
        self._agreement_keys.add(keys.agreement_key)

    def participant(self, enrollment_id: str) -> FederatedParticipantState:
        """Return the current state of one enrollment.

        Raises:
            FederatedIdentityError: With ``unknown_participant``.
        """

        state = self._states.get(enrollment_id) if type(enrollment_id) is str else None
        if state is None:
            _fail("unknown_participant", "enrollment is not in the ledger")
        return FederatedParticipantState(
            enrollment_id=enrollment_id,
            role=state.role,
            status=state.status,
            public_keys=state.public_keys,
            capabilities_digest=state.capabilities_digest,
            protocol_profile_digest=state.protocol_profile_digest,
            not_after=state.not_after,
            retired_key_ids=tuple(state.retired),
            last_sequence=state.last_sequence,
        )

    def public_keys_for(self, key_id: str) -> tuple[str, FederatedPublicKeys]:
        """Return the enrollment and public keys a key identifier was issued to.

        Retired keys stay resolvable so old signatures remain auditable; use
        :meth:`require_active` before trusting a key.

        Raises:
            FederatedIdentityError: With ``unknown_participant``.
        """

        entry = self._keys.get(key_id) if type(key_id) is str else None
        if entry is None:
            _fail("unknown_participant", "key is not in the ledger")
        return entry

    def require_active(
        self, enrollment_id: str, *, key_id: str, at: int
    ) -> FederatedParticipantState:
        """Return the enrollment if ``key_id`` is its current key at ``at``.

        Raises:
            FederatedIdentityError: With ``unknown_participant``,
                ``revoked_participant``, ``offboarded_participant``,
                ``retired_key`` or ``expired_enrollment``.
        """

        state = self.participant(enrollment_id)
        terminal = _STATUS_CODES.get(state.status)
        if terminal is not None:
            _fail(*terminal)
        assert state.public_keys is not None
        if key_id != state.public_keys.key_id:
            if key_id in state.retired_key_ids:
                _fail("retired_key", "key was rotated out")
            _fail("unknown_participant", "key does not belong to the enrollment")
        if _timestamp(at, "invalid_credential") > state.not_after:
            _fail("expired_enrollment", "enrollment expired")
        return state

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping with every record."""

        return {
            "schema_version": FEDERATED_IDENTITY_LEDGER_SCHEMA_VERSION,
            "authority": self._authority.to_dict(),
            "records": [record.to_dict() for record in self._records],
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(
        cls, payload: str, *, authority: FederatedPublicKeys
    ) -> FederatedIdentityLedger:
        """Rebuild a ledger from JSON, verifying every record.

        Args:
            payload: Ledger JSON from :meth:`to_json`.
            authority: Independently pinned authority keys; the embedded keys
                must match them.

        Raises:
            FederatedIdentityError: With ``invalid_ledger`` when the embedded
                authority differs, or any :meth:`append` code.
        """

        data = _require_fields(
            _loads(payload),
            frozenset({"schema_version", "authority", "records"}),
            "invalid_ledger",
        )
        if data["schema_version"] != FEDERATED_IDENTITY_LEDGER_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported identity ledger schema")
        embedded = FederatedPublicKeys.from_dict(data["authority"])
        if type(authority) is not FederatedPublicKeys or embedded != authority:
            _fail("invalid_ledger", "ledger authority is not the pinned authority")
        if type(data["records"]) is not list:
            _fail("invalid_ledger", "invalid ledger records")
        return cls(
            authority,
            (FederatedIdentityRecord.from_dict(item) for item in data["records"]),
        )


class FederatedIdentityAuthority:
    """Operator-controlled authority that signs ledger records.

    The authority is the identity and audit role: it holds its own key and the
    ledger, and it is not the coordinator. Coordinators and sites only verify
    its records.

    Args:
        keys: The authority's local key pair.
        clock: Callable returning UTC seconds; defaults to the system clock.
        ledger: Existing ledger to continue; must pin these keys.
    """

    def __init__(
        self,
        keys: FederatedKeyPair,
        *,
        clock: Callable[[], int] | None = None,
        ledger: FederatedIdentityLedger | None = None,
    ) -> None:
        self._keys = _require_keys(keys)
        self._clock = _system_clock if clock is None else clock
        if ledger is None:
            ledger = FederatedIdentityLedger(keys.public_keys)
        elif type(ledger) is not FederatedIdentityLedger or (
            ledger.authority != keys.public_keys
        ):
            _fail("invalid_ledger", "ledger pins another authority")
        self._ledger = ledger

    @property
    def public_keys(self) -> FederatedPublicKeys:
        """Return the authority's public keys, to pin in every ledger copy."""

        return self._keys.public_keys

    @property
    def ledger(self) -> FederatedIdentityLedger:
        """Return the authority's own ledger."""

        return self._ledger

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def enroll(
        self,
        request: FederatedIdentityRequest,
        *,
        profile: FederatedProtocolProfile,
        capabilities: FederatedClientCapabilities | None = None,
        valid_for: int,
    ) -> FederatedIdentityRecord:
        """Enroll a participant after checking its request and bound digests.

        Args:
            request: Enrollment request from :func:`request_enrollment`.
            profile: Profile the request must be bound to.
            capabilities: The site's capability envelope; ``None`` for a
                coordinator.
            valid_for: Enrollment lifetime in seconds.

        Raises:
            FederatedIdentityError: With ``capabilities_mismatch``,
                ``profile_mismatch``, ``profile_not_supported``, or any
                :meth:`FederatedIdentityLedger.append` code.
        """

        request = self._request(request, FederatedIdentityEvent.ENROLL)
        self._check_bound(request, profile, capabilities)
        enrollment_id = _enrollment_id(self.public_keys.key_id, request.digest)
        return self._issue(
            FederatedIdentityEvent.ENROLL,
            enrollment_id,
            request.role,
            request=request,
            valid_for=valid_for,
        )

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def rotate(
        self, request: FederatedIdentityRequest, *, valid_for: int
    ) -> FederatedIdentityRecord:
        """Record a key rotation signed by the old and the new keys.

        Raises:
            FederatedIdentityError: Any :meth:`FederatedIdentityLedger.append`
                code.
        """

        request = self._request(request, FederatedIdentityEvent.ROTATE)
        assert request.enrollment_id is not None
        return self._issue(
            FederatedIdentityEvent.ROTATE,
            request.enrollment_id,
            request.role,
            request=request,
            valid_for=valid_for,
        )

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def renegotiate(
        self,
        request: FederatedIdentityRequest,
        *,
        profile: FederatedProtocolProfile,
        capabilities: FederatedClientCapabilities | None = None,
        valid_for: int,
    ) -> FederatedIdentityRecord:
        """Rebind an enrollment to a new protocol profile or capability envelope.

        Raises:
            FederatedIdentityError: As :meth:`enroll`.
        """

        request = self._request(request, FederatedIdentityEvent.RENEGOTIATE)
        self._check_bound(request, profile, capabilities)
        assert request.enrollment_id is not None
        return self._issue(
            FederatedIdentityEvent.RENEGOTIATE,
            request.enrollment_id,
            request.role,
            request=request,
            valid_for=valid_for,
        )

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def revoke(
        self, enrollment_id: str, *, reason: FederatedRevocationReason
    ) -> FederatedIdentityRecord:
        """Revoke an enrollment; every later message from it is rejected.

        Raises:
            FederatedIdentityError: With ``unknown_participant`` or
                ``participant_terminated``.
        """

        state = self._ledger.participant(enrollment_id)
        return self._issue(
            FederatedIdentityEvent.REVOKE,
            enrollment_id,
            state.role,
            reason=_member(reason, FederatedRevocationReason, "invalid_record"),
        )

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def offboard(self, enrollment_id: str) -> FederatedIdentityRecord:
        """Offboard an enrollment; its keys stay only as audit evidence.

        Raises:
            FederatedIdentityError: With ``unknown_participant`` or
                ``participant_terminated``.
        """

        state = self._ledger.participant(enrollment_id)
        return self._issue(FederatedIdentityEvent.OFFBOARD, enrollment_id, state.role)

    def _request(
        self, request: object, event: FederatedIdentityEvent
    ) -> FederatedIdentityRequest:
        if type(request) is not FederatedIdentityRequest:
            raise TypeError("request must be FederatedIdentityRequest")
        if request.event is not event:
            _fail("invalid_request", "request is for another event")
        return request

    def _check_bound(
        self,
        request: FederatedIdentityRequest,
        profile: FederatedProtocolProfile,
        capabilities: FederatedClientCapabilities | None,
    ) -> None:
        capabilities_digest, profile_digest = _bound_digests(
            profile, capabilities, request.role
        )
        if not hmac.compare_digest(
            profile_digest, request.protocol_profile_digest or ""
        ):
            _fail("profile_mismatch", "request is bound to another profile")
        if capabilities_digest != request.capabilities_digest:
            _fail("capabilities_mismatch", "request is bound to other capabilities")

    def _issue(
        self,
        event: FederatedIdentityEvent,
        enrollment_id: str,
        role: FederatedParticipantRole,
        *,
        request: FederatedIdentityRequest | None = None,
        reason: FederatedRevocationReason | None = None,
        valid_for: int | None = None,
    ) -> FederatedIdentityRecord:
        issued_at = _timestamp(self._clock(), "invalid_record")
        not_after = None
        if valid_for is not None:
            not_after = issued_at + _lifetime(
                valid_for, MAX_FEDERATED_ENROLLMENT_SECONDS
            )
        fields: dict[str, Any] = {
            "sequence": len(self._ledger),
            "previous_digest": self._ledger.head_digest,
            "event": event,
            "enrollment_id": enrollment_id,
            "role": role,
            "request": request,
            "reason": reason,
            "issued_at": issued_at,
            "not_after": not_after,
            "authority_key_id": self.public_keys.key_id,
        }
        unsigned = FederatedIdentityRecord(signature="0" * 128, **fields)
        signature = self._keys.sign(_RECORD_DOMAIN, unsigned.signed_body())
        record = FederatedIdentityRecord(signature=signature, **fields)
        self._ledger.append(record)
        return record


_CREDENTIAL_FIELDS: Final = frozenset(
    {
        "schema_version",
        "round_id",
        "enrollment_id",
        "role",
        "site_key_id",
        "round_keys",
        "protocol_version",
        "protocol_profile_digest",
        "capabilities_digest",
        "issued_at",
        "not_after",
        "signature",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedRoundCredential:
    """Binds a participant's ephemeral round keys to its enrolled key.

    Build one with :func:`issue_round_credential`. Receivers check it with
    :func:`verify_round_credential` before accepting any message signed by the
    round keys. Model-update metadata should carry only :attr:`pseudonym`.

    Args:
        round_id: ``sha256:`` reference of the round, such as its manifest
            digest.
        enrollment_id: Enrollment of the signer.
        role: Role of the signer.
        site_key_id: Key identifier of the enrolled key that signed.
        round_keys: Ephemeral public keys used only in this round.
        protocol_version: Protocol version of the round.
        protocol_profile_digest: Profile digest of the round.
        capabilities_digest: The site's bound capability digest, or ``None``
            for a coordinator.
        issued_at: UTC seconds at which the credential was issued.
        not_after: UTC seconds after which the credential expires.
        signature: Signature by the enrolled key over every other field.
        schema_version: Exact supported credential schema identifier.

    Raises:
        FederatedIdentityError: With ``invalid_credential`` when malformed.
    """

    round_id: str
    enrollment_id: str
    role: FederatedParticipantRole
    site_key_id: str
    round_keys: FederatedPublicKeys
    protocol_version: str
    protocol_profile_digest: str
    capabilities_digest: str | None
    issued_at: int
    not_after: int
    signature: str
    schema_version: str = FEDERATED_ROUND_CREDENTIAL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEDERATED_ROUND_CREDENTIAL_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported round credential schema")
        _require_digest(self.round_id, "invalid_credential")
        _require_digest(self.site_key_id, "invalid_credential")
        _require_digest(self.protocol_profile_digest, "invalid_credential")
        _optional_digest(self.capabilities_digest, "invalid_credential")
        role = _member(self.role, FederatedParticipantRole, "invalid_credential")
        if (role is FederatedParticipantRole.SITE) == (
            self.capabilities_digest is None
        ):
            _fail("invalid_credential", "capability digest presence is invalid")
        if (
            type(self.enrollment_id) is not str
            or _ENROLLMENT_ID.fullmatch(self.enrollment_id) is None
        ):
            _fail("invalid_credential", "invalid enrollment identifier")
        if type(self.round_keys) is not FederatedPublicKeys:
            _fail("invalid_credential", "invalid round keys")
        if self.round_keys.key_id == self.site_key_id:
            _fail("invalid_credential", "round keys must be ephemeral")
        if (
            type(self.protocol_version) is not str
            or not 1 <= len(self.protocol_version) <= 16
            or not self.protocol_version.isascii()
        ):
            _fail("invalid_credential", "invalid protocol version")
        issued_at = _timestamp(self.issued_at, "invalid_credential")
        not_after = _timestamp(self.not_after, "invalid_credential")
        if (
            not issued_at
            < not_after
            <= issued_at + (MAX_FEDERATED_ROUND_CREDENTIAL_SECONDS)
        ):
            _fail("invalid_credential", "invalid credential lifetime")
        if (
            type(self.signature) is not str
            or _SIGNATURE_HEX.fullmatch(self.signature) is None
        ):
            _fail("invalid_credential", "invalid credential signature encoding")
        object.__setattr__(self, "role", role)

    @property
    def pseudonym(self) -> str:
        """Return the ``rp-`` round pseudonym for update metadata and envelopes.

        The pseudonym covers the enrolled key that signed the credential as
        well as the round keys, so a participant that copies another's public
        round keys into its own credential gets a different pseudonym and can
        neither block nor claim the other participant's messages.
        """

        material = (self.round_id + self.site_key_id + self.round_keys.key_id).encode(
            "ascii"
        )
        return "rp-" + hashlib.sha256(_PSEUDONYM_DOMAIN + material).hexdigest()[:32]

    def signed_body(self) -> dict[str, Any]:
        """Return the mapping the signature covers."""

        body = self.to_dict()
        del body["signature"]
        return body

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the credential."""

        return _digest(_CREDENTIAL_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "round_id": self.round_id,
            "enrollment_id": self.enrollment_id,
            "role": self.role.value,
            "site_key_id": self.site_key_id,
            "round_keys": self.round_keys.to_dict(),
            "protocol_version": self.protocol_version,
            "protocol_profile_digest": self.protocol_profile_digest,
            "capabilities_digest": self.capabilities_digest,
            "issued_at": self.issued_at,
            "not_after": self.not_after,
            "signature": self.signature,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> FederatedRoundCredential:
        """Validate a JSON-style mapping with exactly the credential fields."""

        data = _require_fields(payload, _CREDENTIAL_FIELDS, "invalid_credential")
        return cls(
            schema_version=data["schema_version"],
            round_id=data["round_id"],
            enrollment_id=data["enrollment_id"],
            role=_member(data["role"], FederatedParticipantRole, "invalid_credential"),
            site_key_id=data["site_key_id"],
            round_keys=FederatedPublicKeys.from_dict(data["round_keys"]),
            protocol_version=data["protocol_version"],
            protocol_profile_digest=data["protocol_profile_digest"],
            capabilities_digest=data["capabilities_digest"],
            issued_at=data["issued_at"],
            not_after=data["not_after"],
            signature=data["signature"],
        )

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> FederatedRoundCredential:
        """Parse bounded JSON, rejecting duplicate keys and fractional numbers."""

        return cls.from_dict(_loads(payload))


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def issue_round_credential(
    keys: FederatedKeyPair,
    *,
    enrollment_id: str,
    round_id: str,
    profile: FederatedProtocolProfile,
    issued_at: int,
    valid_for: int,
    capabilities: FederatedClientCapabilities | None = None,
    role: FederatedParticipantRole = FederatedParticipantRole.SITE,
    round_keys: FederatedKeyPair | None = None,
) -> tuple[FederatedKeyPair, FederatedRoundCredential]:
    """Create ephemeral round keys and a credential signed by the enrolled keys.

    Args:
        keys: The participant's current enrolled keys.
        enrollment_id: The participant's enrollment.
        round_id: ``sha256:`` reference of the round.
        profile: Protocol profile of the round.
        issued_at: UTC seconds of issue.
        valid_for: Credential lifetime in seconds.
        capabilities: The site's capability envelope; ``None`` for a
            coordinator.
        role: Role of the participant.
        round_keys: Pre-generated ephemeral keys, for reproducible tests;
            fresh keys otherwise.

    Returns:
        The private round keys, to destroy after the round, and the credential.

    Raises:
        FederatedIdentityError: With ``key_destroyed``, ``invalid_lifetime``,
            ``profile_not_supported`` or ``invalid_credential``.
    """

    keys = _require_keys(keys)
    role = _member(role, FederatedParticipantRole, "invalid_credential")
    capabilities_digest, profile_digest = _bound_digests(profile, capabilities, role)
    if round_keys is None:
        round_keys = FederatedKeyPair.generate()
    round_keys = _require_keys(round_keys)
    issued_at = _timestamp(issued_at, "invalid_credential")
    fields: dict[str, Any] = {
        "round_id": round_id,
        "enrollment_id": enrollment_id,
        "role": role,
        "site_key_id": keys.public_keys.key_id,
        "round_keys": round_keys.public_keys,
        "protocol_version": profile.protocol_version,
        "protocol_profile_digest": profile_digest,
        "capabilities_digest": capabilities_digest,
        "issued_at": issued_at,
        "not_after": issued_at
        + _lifetime(valid_for, MAX_FEDERATED_ROUND_CREDENTIAL_SECONDS),
    }
    unsigned = FederatedRoundCredential(signature="0" * 128, **fields)
    signature = keys.sign(_CREDENTIAL_DOMAIN, unsigned.signed_body())
    return round_keys, FederatedRoundCredential(signature=signature, **fields)


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def verify_round_credential(
    credential: FederatedRoundCredential,
    *,
    ledger: FederatedIdentityLedger,
    round_id: str,
    profile: FederatedProtocolProfile,
    at: int,
    max_clock_skew: int = 0,
) -> FederatedParticipantState:
    """Check a round credential against the ledger and the round's profile.

    The signature is checked before any lifecycle status is reported, so an
    unauthenticated caller cannot probe the ledger.

    Args:
        credential: Credential presented by a participant.
        ledger: The receiver's verified ledger copy.
        round_id: The receiver's round reference.
        profile: The round's pinned protocol profile.
        at: The receiver's current UTC seconds.
        max_clock_skew: Tolerated skew in seconds, at most
            :data:`MAX_FEDERATED_CLOCK_SKEW_SECONDS`.

    Returns:
        The signer's enrollment state.

    Raises:
        FederatedIdentityError: With ``wrong_round``, ``downgrade_attempt``,
            ``unknown_participant``, ``invalid_signature``, ``role_mismatch``,
            ``revoked_participant``, ``offboarded_participant``,
            ``retired_key``, ``expired_enrollment``, ``profile_not_enrolled``,
            ``capabilities_mismatch``, ``credential_not_yet_valid`` or
            ``expired_credential``.
    """

    if type(credential) is not FederatedRoundCredential:
        raise TypeError("credential must be FederatedRoundCredential")
    if type(ledger) is not FederatedIdentityLedger:
        raise TypeError("ledger must be FederatedIdentityLedger")
    if type(profile) is not FederatedProtocolProfile:
        raise TypeError("profile must be FederatedProtocolProfile")
    skew = _skew(max_clock_skew)
    now = _timestamp(at, "invalid_credential")
    if credential.round_id != round_id:
        _fail("wrong_round", "credential is for another round")
    if credential.protocol_version != profile.protocol_version or (
        not hmac.compare_digest(credential.protocol_profile_digest, profile.digest)
    ):
        _fail("downgrade_attempt", "credential is not for the round's profile")
    enrollment_id, signer = ledger.public_keys_for(credential.site_key_id)
    if enrollment_id != credential.enrollment_id:
        _fail("unknown_participant", "key does not belong to the enrollment")
    if not _verify_signature(
        signer.signing_key,
        _CREDENTIAL_DOMAIN,
        credential.signed_body(),
        credential.signature,
    ):
        _fail("invalid_signature", "credential signature is invalid")
    state = ledger.require_active(enrollment_id, key_id=credential.site_key_id, at=now)
    if state.role is not credential.role:
        _fail("role_mismatch", "credential role differs from the enrollment")
    if state.protocol_profile_digest != credential.protocol_profile_digest:
        _fail("profile_not_enrolled", "enrollment is bound to another profile")
    if state.capabilities_digest != credential.capabilities_digest:
        _fail("capabilities_mismatch", "credential capabilities differ")
    if credential.issued_at > now + skew:
        _fail("credential_not_yet_valid", "credential is not yet valid")
    if now > credential.not_after + skew:
        _fail("expired_credential", "credential expired")
    return state


def _skew(value: object) -> int:
    if type(value) is not int or not 0 <= value <= MAX_FEDERATED_CLOCK_SKEW_SECONDS:
        _fail("invalid_lifetime", "invalid clock skew")
    return value


def is_round_pseudonym(value: object) -> bool:
    """Return whether ``value`` has the ``rp-`` round pseudonym shape."""

    return type(value) is str and _PSEUDONYM.fullmatch(value) is not None


__all__ = [
    "FEDERATED_IDENTITY_ERROR_CODES",
    "FEDERATED_IDENTITY_LEDGER_SCHEMA_VERSION",
    "FEDERATED_IDENTITY_RECORD_SCHEMA_VERSION",
    "FEDERATED_IDENTITY_REQUEST_SCHEMA_VERSION",
    "FEDERATED_ROUND_CREDENTIAL_SCHEMA_VERSION",
    "MAX_FEDERATED_CLOCK_SKEW_SECONDS",
    "MAX_FEDERATED_ENROLLMENT_SECONDS",
    "MAX_FEDERATED_ROUND_CREDENTIAL_SECONDS",
    "FederatedIdentityAuthority",
    "FederatedIdentityError",
    "FederatedIdentityEvent",
    "FederatedIdentityLedger",
    "FederatedIdentityRecord",
    "FederatedIdentityRequest",
    "FederatedKeyPair",
    "FederatedParticipantRole",
    "FederatedParticipantState",
    "FederatedParticipantStatus",
    "FederatedPublicKeys",
    "FederatedRevocationReason",
    "FederatedRoundCredential",
    "is_round_pseudonym",
    "issue_round_credential",
    "request_enrollment",
    "request_renegotiation",
    "request_rotation",
    "verify_round_credential",
]

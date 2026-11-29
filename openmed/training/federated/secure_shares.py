"""Pairwise masked secure-aggregation shares over a declared integer ring.

This module implements the masking core of the Bonawitz et al. (2017)
secure-aggregation protocol for bounded integer adapter tensors, in the
honest-but-curious coordinator model. Each client adds to its update a
self-mask and, for every other roster member, a pairwise mask; the pairwise
masks cancel in the sum and the self-masks are removed only after the
coordinator has fixed the survivor set. The coordinator therefore sees one
uniformly masked vector per client and learns only the aggregate, and only
once the declared quorum is reached.

Arithmetic is modulo ``2**modulus_bits`` (the ring declared in
:class:`SecureAggregationParameters`). Inputs are ring residues already
produced by a fixed-point codec; this module neither encodes nor decodes
floating-point values and returns the aggregate as residues. Pairwise seeds
come from X25519 key agreement and HKDF-SHA256, masks from the ChaCha20
keystream, all from the ``cryptography`` package, imported only when a key is
used. Without it, operations raise ``cryptography_unavailable`` naming the
``openmed[federated]`` extra.

Messages are authenticated by the transport that carries them: every
coordinator method takes the ``sender`` pseudonym the caller's verified
transport reported, for example
:attr:`openmed.training.federated.transport.FederatedAcceptedMessage.sender`
when stacked on site identity, and rejects a message whose claimed participant
differs. Masked updates bind the parameters and roster digests, so a message
from another round or roster is rejected. Recovering from a client that drops
out after the roster is fixed is a separate, opt-in step; without it the
coordinator aborts instead of revealing anything.

Ephemeral material (masking keys, self-mask seeds, received masked updates)
is erased after it has been used, as far as Python allows: OpenMed drops its
references and zeroes the buffers it owns, but cannot guarantee that no copy
remains in memory. Every rejection raises :class:`SecureAggregationError` with
a stable ``code`` and a message that never contains values, seeds, keys or
participant identifiers.
"""

from __future__ import annotations

import array
import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import SimpleNamespace
from typing import Any, Final, NoReturn

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

SECURE_AGGREGATION_PARAMETERS_SCHEMA_VERSION: Final = (
    "openmed.training.federated.secure_aggregation_parameters.v1"
)
MASKING_KEY_ADVERTISEMENT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.masking_key_advertisement.v1"
)
MASKING_ROSTER_SCHEMA_VERSION: Final = "openmed.training.federated.masking_roster.v1"
MASKED_UPDATE_SCHEMA_VERSION: Final = "openmed.training.federated.masked_update.v1"
UNMASK_REQUEST_SCHEMA_VERSION: Final = "openmed.training.federated.unmask_request.v1"
SELF_MASK_REVEAL_SCHEMA_VERSION: Final = (
    "openmed.training.federated.self_mask_reveal.v1"
)
SECURE_AGGREGATE_SCHEMA_VERSION: Final = (
    "openmed.training.federated.secure_aggregate.v1"
)

MIN_SECURE_AGGREGATION_MODULUS_BITS: Final = 16
MAX_SECURE_AGGREGATION_MODULUS_BITS: Final = 128
MAX_SECURE_AGGREGATION_VECTOR_LENGTH: Final = 1 << 26
MAX_SECURE_AGGREGATION_PARTICIPANTS: Final = 100_000

SECURE_AGGREGATION_ERROR_CODES: Final = frozenset(
    {
        "cryptography_unavailable",
        "invalid_parameters",
        "unsupported_schema",
        "invalid_json",
        "invalid_message",
        "invalid_participant",
        "invalid_seed",
        "invalid_update",
        "parameters_mismatch",
        "roster_mismatch",
        "request_mismatch",
        "sender_mismatch",
        "unknown_participant",
        "duplicate_participant",
        "duplicate_key",
        "duplicate_message",
        "roster_closed",
        "roster_not_closed",
        "quorum_not_reached",
        "too_many_participants",
        "not_a_survivor",
        "dropout_recovery_required",
        "reveal_mismatch",
        "recovery_mismatch",
        "invalid_state",
        "material_erased",
        "round_finalized",
        "round_aborted",
    }
)
"""Closed set of stable rejection codes."""

_PARAMETERS_DOMAIN: Final = b"openmed.training.federated.secure_aggregation.v1\0"
_ADVERTISEMENT_DOMAIN: Final = b"openmed.training.federated.masking_key.v1\0"
_ROSTER_DOMAIN: Final = b"openmed.training.federated.masking_roster.v1\0"
_UPDATE_DOMAIN: Final = b"openmed.training.federated.masked_update.v1\0"
_REQUEST_DOMAIN: Final = b"openmed.training.federated.unmask_request.v1\0"
_REVEAL_DOMAIN: Final = b"openmed.training.federated.self_mask_reveal.v1\0"
_AGGREGATE_DOMAIN: Final = b"openmed.training.federated.secure_aggregate.v1\0"
_PAIRWISE_DOMAIN: Final = b"openmed.training.federated.pairwise_mask.v1\0"
_SELF_MASK_DOMAIN: Final = b"openmed.training.federated.self_mask.v1\0"
_COMMITMENT_DOMAIN: Final = b"openmed.training.federated.self_mask_commitment.v1\0"

_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_KEY_HEX: Final = re.compile(r"[0-9a-f]{64}\Z")
_PARTICIPANT: Final = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_MAX_JSON_CHARACTERS: Final = 4 * 1024 * 1024
_ZERO_NONCE: Final = bytes(16)
_ARRAY_CODES: Final = {2: "H", 4: "I", 8: "Q"}


class SecureAggregationError(ValueError, LegacyRootedError):
    """Raised for a secure-aggregation failure without echoing values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable rejection code from :data:`SECURE_AGGREGATION_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


class SecureAggregationSuite(str, Enum):
    """Closed set of key-agreement, key-derivation and mask-generator suites."""

    X25519_HKDF_SHA256_CHACHA20 = "x25519-hkdf-sha256-chacha20"

    def __str__(self) -> str:
        return self.value


def _fail(code: str, message: str) -> NoReturn:
    raise SecureAggregationError(code, message)


def _load_cryptography() -> SimpleNamespace:
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import x25519
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    except ImportError:
        raise SecureAggregationError(
            "cryptography_unavailable",
            "secure aggregation requires the cryptography package; "
            'install "openmed[federated]"',
        ) from None
    return SimpleNamespace(
        hashes=hashes,
        serialization=serialization,
        x25519=x25519,
        Cipher=Cipher,
        algorithms=algorithms,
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


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail("invalid_json", "duplicate fields")
        result[key] = value
    return result


def _reject_number(value: str) -> NoReturn:
    _fail("invalid_json", "unexpected fractional number")


def _loads(payload: object) -> Any:
    if type(payload) is not str or len(payload) > _MAX_JSON_CHARACTERS:
        _fail("invalid_json", "invalid JSON")
    try:
        return json.loads(
            payload,
            object_pairs_hook=_strict_object,
            parse_float=_reject_number,
            parse_constant=_reject_number,
        )
    except SecureAggregationError:
        raise
    except (ValueError, RecursionError):
        raise SecureAggregationError("invalid_json", "invalid JSON") from None


def _dumps(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _require_fields(
    payload: object, expected: frozenset[str], code: str = "invalid_message"
) -> dict[str, Any]:
    if (
        type(payload) is not dict
        or any(type(key) is not str for key in payload)
        or payload.keys() != expected
    ):
        _fail(code, "invalid fields")
    return payload


def _require_digest(value: object, code: str = "invalid_message") -> str:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail(code, "invalid digest reference")
    return value


def _require_participant(value: object) -> str:
    if type(value) is not str or _PARTICIPANT.fullmatch(value) is None:
        _fail("invalid_participant", "invalid participant identifier")
    return value


def _require_key(value: object) -> str:
    if type(value) is not str or _KEY_HEX.fullmatch(value) is None:
        _fail("invalid_message", "invalid public key encoding")
    return value


def _bounded_int(value: object, minimum: int, maximum: int, code: str) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        _fail(code, "integer out of range")
    return value


def _sorted_participants(values: object) -> tuple[str, ...]:
    if type(values) not in (tuple, list):
        _fail("invalid_message", "participants must be a list")
    items = tuple(_require_participant(item) for item in values)  # type: ignore[union-attr]
    if len(set(items)) != len(items):
        _fail("duplicate_participant", "participant listed twice")
    return tuple(sorted(items))


_PARAMETER_FIELDS: Final = frozenset(
    {
        "schema_version",
        "round_id",
        "suite",
        "modulus_bits",
        "vector_length",
        "threshold",
        "max_participants",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class SecureAggregationParameters:
    """Round parameters every participant masks and aggregates under.

    The ring is the integers modulo :attr:`modulus` ``= 2**modulus_bits``.
    Inputs are residues in ``[0, modulus)``: a fixed-point codec maps signed
    values to residues (two's complement style) and must choose a scale and
    ``modulus_bits`` so that ``max_participants`` times its largest absolute
    encoded value stays below ``modulus // 2``; this module does not check
    that bound. The aggregate is the sum of the survivors' inputs modulo
    :attr:`modulus`.

    Args:
        round_id: ``sha256:`` reference of the round, normally the verified
            round manifest digest.
        modulus_bits: Ring size in bits, a multiple of 8 from 16 to 128.
        vector_length: Ring elements per update.
        threshold: Smallest survivor set for which the aggregate may be
            revealed, at least 2.
        max_participants: Largest roster, at least ``threshold``.
        suite: Key agreement, key derivation and mask generator.
        schema_version: Exact supported parameters schema identifier.

    Raises:
        SecureAggregationError: With ``invalid_parameters`` when malformed.
    """

    round_id: str
    modulus_bits: int
    vector_length: int
    threshold: int
    max_participants: int
    suite: SecureAggregationSuite = SecureAggregationSuite.X25519_HKDF_SHA256_CHACHA20
    schema_version: str = SECURE_AGGREGATION_PARAMETERS_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SECURE_AGGREGATION_PARAMETERS_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported parameters schema")
        _require_digest(self.round_id, "invalid_parameters")
        if type(self.suite) is not SecureAggregationSuite:
            known = {member.value: member for member in SecureAggregationSuite}
            if type(self.suite) is not str or self.suite not in known:
                _fail("invalid_parameters", "unknown secure-aggregation suite")
            object.__setattr__(self, "suite", known[self.suite])
        bits = _bounded_int(
            self.modulus_bits,
            MIN_SECURE_AGGREGATION_MODULUS_BITS,
            MAX_SECURE_AGGREGATION_MODULUS_BITS,
            "invalid_parameters",
        )
        if bits % 8:
            _fail("invalid_parameters", "modulus bits must be a multiple of 8")
        _bounded_int(
            self.vector_length,
            1,
            MAX_SECURE_AGGREGATION_VECTOR_LENGTH,
            "invalid_parameters",
        )
        _bounded_int(
            self.max_participants,
            2,
            MAX_SECURE_AGGREGATION_PARTICIPANTS,
            "invalid_parameters",
        )
        _bounded_int(self.threshold, 2, self.max_participants, "invalid_parameters")

    @property
    def modulus(self) -> int:
        """Return the ring modulus ``2**modulus_bits``."""

        return 1 << self.modulus_bits

    @property
    def element_bytes(self) -> int:
        """Return the bytes per ring element in the packed encodings."""

        return self.modulus_bits // 8

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the parameters."""

        return _digest(_PARAMETERS_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "round_id": self.round_id,
            "suite": self.suite.value,
            "modulus_bits": self.modulus_bits,
            "vector_length": self.vector_length,
            "threshold": self.threshold,
            "max_participants": self.max_participants,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_dict(cls, payload: object) -> SecureAggregationParameters:
        """Validate a JSON-style mapping with exactly the parameter fields."""

        data = _require_fields(payload, _PARAMETER_FIELDS, "invalid_parameters")
        return cls(**data)

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> SecureAggregationParameters:
        """Parse bounded JSON, rejecting duplicate keys and fractional numbers."""

        return cls.from_dict(_loads(payload))

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_round_manifest(
        cls,
        manifest: FederatedRoundManifest,
        *,
        modulus_bits: int,
        threshold: int | None = None,
    ) -> SecureAggregationParameters:
        """Derive parameters from a verified round manifest.

        The round reference is the manifest digest, the vector length is the
        manifest's total adapter element count, the threshold defaults to the
        cohort's minimum participants, and the roster is capped at its maximum
        participants.

        Args:
            manifest: Round manifest verified against a trusted digest.
            modulus_bits: Ring size chosen with the fixed-point codec.
            threshold: Optional stricter quorum, at least the cohort minimum.

        Raises:
            SecureAggregationError: With ``invalid_parameters``.
        """

        if type(manifest) is not FederatedRoundManifest:
            raise TypeError("manifest must be FederatedRoundManifest")
        cohort = manifest.cohort
        if threshold is None:
            threshold = cohort.minimum_participants
        elif type(threshold) is not int or threshold < cohort.minimum_participants:
            _fail("invalid_parameters", "threshold is below the cohort quorum")
        return cls(
            round_id=manifest.digest,
            modulus_bits=modulus_bits,
            vector_length=sum(
                parameter.element_count
                for parameter in manifest.update_policy.parameters
            ),
            threshold=threshold,
            max_participants=cohort.maximum_participants,
        )


def _pack(values: Sequence[int], width: int) -> bytes:
    code = _ARRAY_CODES.get(width)
    if code is not None and array.array(code).itemsize == width:
        packed = array.array(code, values)
        if sys.byteorder == "big":
            packed.byteswap()
        return packed.tobytes()
    return b"".join(value.to_bytes(width, "little") for value in values)


def _unpack(data: bytes, width: int) -> list[int]:
    code = _ARRAY_CODES.get(width)
    if code is not None and array.array(code).itemsize == width:
        unpacked = array.array(code)
        unpacked.frombytes(data)
        if sys.byteorder == "big":
            unpacked.byteswap()
        return unpacked.tolist()
    return [
        int.from_bytes(data[offset : offset + width], "little")
        for offset in range(0, len(data), width)
    ]


def _encode_values(values: Sequence[int], modulus_bits: int) -> str:
    return base64.b64encode(_pack(values, modulus_bits // 8)).decode("ascii")


def _decode_values(
    encoded: object, parameters: SecureAggregationParameters
) -> tuple[int, ...]:
    if type(encoded) is not str:
        _fail("invalid_message", "invalid packed values")
    expected = parameters.vector_length * parameters.element_bytes
    if len(encoded) > 4 * ((expected + 2) // 3):
        _fail("invalid_message", "packed values exceed the declared length")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise SecureAggregationError(
            "invalid_message", "invalid packed values"
        ) from None
    if len(data) != expected or base64.b64encode(data).decode("ascii") != encoded:
        _fail("invalid_message", "packed values do not match the declared length")
    return tuple(_unpack(data, parameters.element_bytes))


def _require_ring_vector(
    values: object, parameters: SecureAggregationParameters
) -> list[int]:
    if hasattr(values, "tolist") and type(values) not in (list, tuple):
        values = values.tolist()  # type: ignore[union-attr]
    if type(values) not in (list, tuple):
        _fail("invalid_update", "update must be a sequence of integers")
    items = list(values)  # type: ignore[call-overload]
    modulus = parameters.modulus
    if len(items) != parameters.vector_length or any(
        type(item) is not int or not 0 <= item < modulus for item in items
    ):
        _fail("invalid_update", "update is not a vector of ring residues")
    return items


def _keystream_vector(key: bytes, parameters: SecureAggregationParameters) -> list[int]:
    crypto = _load_cryptography()
    length = parameters.vector_length * parameters.element_bytes
    encryptor = crypto.Cipher(
        crypto.algorithms.ChaCha20(key, _ZERO_NONCE), mode=None
    ).encryptor()
    return _unpack(encryptor.update(bytes(length)), parameters.element_bytes)


def _hkdf(ikm: bytes, *, salt: bytes, info: bytes) -> bytes:
    crypto = _load_cryptography()
    return crypto.HKDF(
        algorithm=crypto.hashes.SHA256(), length=32, salt=salt, info=info
    ).derive(ikm)


def _pairwise_key(
    private_key: Any,
    peer_key: str,
    first: str,
    second: str,
    parameters: SecureAggregationParameters,
    roster_digest: str,
) -> bytes:
    crypto = _load_cryptography()
    try:
        shared = private_key.exchange(
            crypto.x25519.X25519PublicKey.from_public_bytes(bytes.fromhex(peer_key))
        )
    except ValueError:
        raise SecureAggregationError(
            "invalid_message", "key agreement failed"
        ) from None
    low, high = sorted((first, second))
    salt = hashlib.sha256(
        _PAIRWISE_DOMAIN + (parameters.digest + roster_digest).encode("ascii")
    ).digest()
    info = _PAIRWISE_DOMAIN + low.encode("ascii") + b"\0" + high.encode("ascii")
    return _hkdf(shared, salt=salt, info=info)


def _self_mask_key(seed: bytes, parameters: SecureAggregationParameters) -> bytes:
    salt = hashlib.sha256(
        _SELF_MASK_DOMAIN + parameters.digest.encode("ascii")
    ).digest()
    return _hkdf(seed, salt=salt, info=_SELF_MASK_DOMAIN)


def _self_mask_commitment(
    seed: bytes, participant_id: str, parameters: SecureAggregationParameters
) -> str:
    material = parameters.digest.encode("ascii") + participant_id.encode("ascii")
    return "sha256:" + hashlib.sha256(_COMMITMENT_DOMAIN + material + seed).hexdigest()


def _private_from_seed(seed: bytes) -> tuple[Any, str]:
    crypto = _load_cryptography()
    private = crypto.x25519.X25519PrivateKey.from_private_bytes(seed)
    public = private.public_key().public_bytes(
        crypto.serialization.Encoding.Raw, crypto.serialization.PublicFormat.Raw
    )
    return private, public.hex()


def _require_seed(value: object) -> bytearray:
    if type(value) not in (bytes, bytearray) or len(value) != 32:  # type: ignore[arg-type]
        _fail("invalid_seed", "seed must be 32 bytes")
    return bytearray(value)  # type: ignore[arg-type]


def _wipe(buffer: bytearray | None) -> None:
    if buffer is not None:
        buffer[:] = bytes(len(buffer))


_ADVERTISEMENT_FIELDS: Final = frozenset(
    {"schema_version", "parameters_digest", "participant_id", "masking_key"}
)


@dataclass(frozen=True, slots=True, kw_only=True)
class MaskingKeyAdvertisement:
    """A client's ephemeral X25519 masking public key for one round.

    Args:
        parameters_digest: Digest of the round's secure-aggregation parameters.
        participant_id: The client's round pseudonym.
        masking_key: Raw X25519 public key as 64 lowercase hex characters.
        schema_version: Exact supported schema identifier.
    """

    parameters_digest: str
    participant_id: str
    masking_key: str
    schema_version: str = MASKING_KEY_ADVERTISEMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MASKING_KEY_ADVERTISEMENT_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported advertisement schema")
        _require_digest(self.parameters_digest)
        _require_participant(self.participant_id)
        _require_key(self.masking_key)

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference."""

        return _digest(_ADVERTISEMENT_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "parameters_digest": self.parameters_digest,
            "participant_id": self.participant_id,
            "masking_key": self.masking_key,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> MaskingKeyAdvertisement:
        """Parse bounded JSON with exactly the advertisement fields."""

        return cls(**_require_fields(_loads(payload), _ADVERTISEMENT_FIELDS))


_ROSTER_FIELDS: Final = frozenset(
    {"schema_version", "parameters_digest", "participants", "masking_keys"}
)


@dataclass(frozen=True, slots=True, kw_only=True)
class MaskingRoster:
    """The closed set of clients and masking keys a round masks over.

    Args:
        parameters_digest: Digest of the round's parameters.
        participants: Sorted, unique participant pseudonyms.
        masking_keys: Masking public keys in participant order.
        schema_version: Exact supported schema identifier.

    Raises:
        SecureAggregationError: With ``invalid_message``,
            ``duplicate_participant`` or ``duplicate_key``.
    """

    parameters_digest: str
    participants: tuple[str, ...]
    masking_keys: tuple[str, ...]
    schema_version: str = MASKING_ROSTER_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MASKING_ROSTER_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported roster schema")
        _require_digest(self.parameters_digest)
        participants = _sorted_participants(self.participants)
        if participants != tuple(self.participants):
            _fail("invalid_message", "roster participants must be sorted")
        keys = self.masking_keys
        if type(keys) is not tuple or len(keys) != len(participants):
            _fail("invalid_message", "roster keys do not match participants")
        for key in keys:
            _require_key(key)
        if len(set(keys)) != len(keys):
            _fail("duplicate_key", "masking key listed twice")

    def key_of(self, participant_id: str) -> str:
        """Return a member's masking public key.

        Raises:
            SecureAggregationError: With ``unknown_participant``.
        """

        try:
            index = self.participants.index(participant_id)
        except ValueError:
            raise SecureAggregationError(
                "unknown_participant", "participant is not on the roster"
            ) from None
        return self.masking_keys[index]

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference."""

        return _digest(_ROSTER_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "parameters_digest": self.parameters_digest,
            "participants": list(self.participants),
            "masking_keys": list(self.masking_keys),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> MaskingRoster:
        """Parse bounded JSON with exactly the roster fields."""

        data = _require_fields(_loads(payload), _ROSTER_FIELDS)
        for name in ("participants", "masking_keys"):
            if type(data[name]) is not list:
                _fail("invalid_message", "roster lists are required")
            data[name] = tuple(data[name])
        return cls(**data)


_UPDATE_FIELDS: Final = frozenset(
    {
        "schema_version",
        "parameters_digest",
        "roster_digest",
        "participant_id",
        "self_mask_commitment",
        "modulus_bits",
        "values",
    }
)


def _require_residues(values: object, modulus_bits: object) -> None:
    if (
        type(modulus_bits) is not int
        or not MIN_SECURE_AGGREGATION_MODULUS_BITS
        <= modulus_bits
        <= MAX_SECURE_AGGREGATION_MODULUS_BITS
        or modulus_bits % 8
    ):
        _fail("invalid_message", "invalid modulus bits")
    modulus = 1 << modulus_bits
    if (
        type(values) is not tuple
        or not values
        or any(type(value) is not int or not 0 <= value < modulus for value in values)
    ):
        _fail("invalid_message", "values must be ring residues")


@dataclass(frozen=True, slots=True, kw_only=True)
class MaskedUpdate:
    """One client's masked update: uniformly random to anyone but the sum.

    Args:
        parameters_digest: Digest of the round's parameters.
        roster_digest: Digest of the roster the masks were computed over.
        participant_id: The client's round pseudonym.
        self_mask_commitment: Commitment to the client's self-mask seed, which
            the coordinator checks the later reveal against.
        modulus_bits: Ring size in bits, equal to the parameters'.
        values: Masked ring residues, ``vector_length`` of them.
        schema_version: Exact supported schema identifier.
    """

    parameters_digest: str
    roster_digest: str
    participant_id: str
    self_mask_commitment: str
    modulus_bits: int
    values: tuple[int, ...] = field(repr=False)
    schema_version: str = MASKED_UPDATE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MASKED_UPDATE_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported masked update schema")
        _require_digest(self.parameters_digest)
        _require_digest(self.roster_digest)
        _require_digest(self.self_mask_commitment)
        _require_participant(self.participant_id)
        _require_residues(self.values, self.modulus_bits)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical mapping, with values packed little-endian."""

        return {
            "schema_version": self.schema_version,
            "parameters_digest": self.parameters_digest,
            "roster_digest": self.roster_digest,
            "participant_id": self.participant_id,
            "self_mask_commitment": self.self_mask_commitment,
            "modulus_bits": self.modulus_bits,
            "values": _encode_values(self.values, self.modulus_bits),
        }

    def to_bytes(self) -> bytes:
        """Return the canonical encoding that :attr:`digest` hashes.

        Values are packed as ``modulus_bits // 8`` little-endian bytes each
        and base64-encoded inside compact, key-sorted ASCII JSON.
        """

        return _canonical(self.to_dict())

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` digest of the encoding."""

        return "sha256:" + hashlib.sha256(_UPDATE_DOMAIN + self.to_bytes()).hexdigest()

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_bytes(
        cls, payload: bytes, *, parameters: SecureAggregationParameters
    ) -> MaskedUpdate:
        """Parse the canonical encoding; any other encoding is rejected.

        Raises:
            SecureAggregationError: With ``invalid_json``, ``invalid_message``
                or ``parameters_mismatch``.
        """

        if type(payload) is not bytes:
            _fail("invalid_message", "masked update must be bytes")
        limit = 4 * parameters.vector_length * parameters.element_bytes + 4096
        if len(payload) > limit:
            _fail("invalid_message", "masked update exceeds the declared length")
        try:
            text = payload.decode("ascii")
        except UnicodeDecodeError:
            raise SecureAggregationError("invalid_json", "invalid JSON") from None
        try:
            decoded = json.loads(
                text,
                object_pairs_hook=_strict_object,
                parse_float=_reject_number,
                parse_constant=_reject_number,
            )
        except SecureAggregationError:
            raise
        except (ValueError, RecursionError):
            raise SecureAggregationError("invalid_json", "invalid JSON") from None
        data = _require_fields(decoded, _UPDATE_FIELDS)
        _check_parameters(_require_digest(data["parameters_digest"]), parameters)
        if data["modulus_bits"] != parameters.modulus_bits:
            _fail("parameters_mismatch", "masked update uses another ring")
        data["values"] = _decode_values(data["values"], parameters)
        update = cls(**data)
        if update.to_bytes() != payload:
            _fail("invalid_message", "masked update is not canonically encoded")
        return update


_REQUEST_FIELDS: Final = frozenset(
    {"schema_version", "parameters_digest", "roster_digest", "survivors", "dropped"}
)


@dataclass(frozen=True, slots=True, kw_only=True)
class UnmaskRequest:
    """The coordinator's fixed survivor set for the unmasking step.

    ``survivors`` submitted a masked update; ``dropped`` are the other roster
    members. A client answers only if it is a survivor and the survivor set
    meets the threshold. Recovering ``dropped`` members' pairwise masks needs
    the separate dropout-recovery step.

    Args:
        parameters_digest: Digest of the round's parameters.
        roster_digest: Digest of the roster.
        survivors: Sorted pseudonyms whose masked update was received.
        dropped: Sorted roster pseudonyms whose update was not received.
        schema_version: Exact supported schema identifier.
    """

    parameters_digest: str
    roster_digest: str
    survivors: tuple[str, ...]
    dropped: tuple[str, ...]
    schema_version: str = UNMASK_REQUEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != UNMASK_REQUEST_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported unmask request schema")
        _require_digest(self.parameters_digest)
        _require_digest(self.roster_digest)
        survivors = _sorted_participants(self.survivors)
        dropped = _sorted_participants(self.dropped)
        if survivors != tuple(self.survivors) or dropped != tuple(self.dropped):
            _fail("invalid_message", "survivor lists must be sorted")
        if not survivors or set(survivors) & set(dropped):
            _fail("invalid_message", "survivors and dropped must be disjoint")

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference."""

        return _digest(_REQUEST_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "parameters_digest": self.parameters_digest,
            "roster_digest": self.roster_digest,
            "survivors": list(self.survivors),
            "dropped": list(self.dropped),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> UnmaskRequest:
        """Parse bounded JSON with exactly the request fields."""

        data = _require_fields(_loads(payload), _REQUEST_FIELDS)
        for name in ("survivors", "dropped"):
            if type(data[name]) is not list:
                _fail("invalid_message", "survivor lists are required")
            data[name] = tuple(data[name])
        return cls(**data)


_REVEAL_FIELDS: Final = frozenset(
    {"schema_version", "request_digest", "participant_id", "self_mask_seed"}
)


@dataclass(frozen=True, slots=True, kw_only=True)
class SelfMaskReveal:
    """A survivor's self-mask seed, released for one unmask request.

    Args:
        request_digest: Digest of the unmask request being answered.
        participant_id: The survivor's round pseudonym.
        self_mask_seed: The 32-byte self-mask seed as lowercase hex.
        schema_version: Exact supported schema identifier.
    """

    request_digest: str
    participant_id: str
    self_mask_seed: str = field(repr=False)
    schema_version: str = SELF_MASK_REVEAL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SELF_MASK_REVEAL_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported reveal schema")
        _require_digest(self.request_digest)
        _require_participant(self.participant_id)
        _require_key(self.self_mask_seed)

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "request_digest": self.request_digest,
            "participant_id": self.participant_id,
            "self_mask_seed": self.self_mask_seed,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> SelfMaskReveal:
        """Parse bounded JSON with exactly the reveal fields."""

        return cls(**_require_fields(_loads(payload), _REVEAL_FIELDS))


@dataclass(frozen=True, slots=True)
class SecureAggregate:
    """The revealed sum of the survivors' inputs, modulo the ring.

    Attributes:
        parameters_digest: Digest of the round's parameters.
        roster_digest: Digest of the roster.
        survivors: Sorted pseudonyms whose inputs the sum contains.
        recovered: Sorted dropped pseudonyms whose pairwise masks were
            reconstructed; empty without dropout recovery.
        modulus_bits: Ring size in bits.
        values: Aggregate ring residues; decode them with the round's codec.
    """

    parameters_digest: str
    roster_digest: str
    survivors: tuple[str, ...]
    recovered: tuple[str, ...]
    modulus_bits: int
    values: tuple[int, ...] = field(repr=False)

    def __post_init__(self) -> None:
        _require_digest(self.parameters_digest)
        _require_digest(self.roster_digest)
        if _sorted_participants(self.survivors) != self.survivors or (
            _sorted_participants(self.recovered) != self.recovered
        ):
            _fail("invalid_message", "aggregate participants must be sorted")
        _require_residues(self.values, self.modulus_bits)

    @property
    def contributor_count(self) -> int:
        """Return how many inputs the aggregate sums."""

        return len(self.survivors)

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical mapping, with values packed little-endian."""

        return {
            "schema_version": SECURE_AGGREGATE_SCHEMA_VERSION,
            "parameters_digest": self.parameters_digest,
            "roster_digest": self.roster_digest,
            "survivors": list(self.survivors),
            "recovered": list(self.recovered),
            "modulus_bits": self.modulus_bits,
            "values": _encode_values(self.values, self.modulus_bits),
        }

    def to_bytes(self) -> bytes:
        """Return the canonical encoding that :attr:`digest` hashes."""

        return _canonical(self.to_dict())

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` digest of the aggregate."""

        return (
            "sha256:" + hashlib.sha256(_AGGREGATE_DOMAIN + self.to_bytes()).hexdigest()
        )


def _check_update(
    update: MaskedUpdate, parameters: SecureAggregationParameters
) -> None:
    _check_parameters(update.parameters_digest, parameters)
    if (
        update.modulus_bits != parameters.modulus_bits
        or len(update.values) != parameters.vector_length
    ):
        _fail("parameters_mismatch", "masked update has another ring or length")


def _check_parameters(digest: str, parameters: SecureAggregationParameters) -> None:
    if type(parameters) is not SecureAggregationParameters:
        raise TypeError("parameters must be SecureAggregationParameters")
    if not hmac.compare_digest(digest, parameters.digest):
        _fail("parameters_mismatch", "message is for other parameters")


def _check_roster(
    roster: MaskingRoster, parameters: SecureAggregationParameters
) -> None:
    if type(roster) is not MaskingRoster:
        raise TypeError("roster must be MaskingRoster")
    _check_parameters(roster.parameters_digest, parameters)
    if len(roster.participants) < parameters.threshold:
        _fail("quorum_not_reached", "roster is smaller than the threshold")
    if len(roster.participants) > parameters.max_participants:
        _fail("too_many_participants", "roster exceeds the participant limit")


def _check_request(
    request: UnmaskRequest,
    roster: MaskingRoster,
    parameters: SecureAggregationParameters,
) -> None:
    if type(request) is not UnmaskRequest:
        raise TypeError("request must be UnmaskRequest")
    _check_parameters(request.parameters_digest, parameters)
    if request.roster_digest != roster.digest:
        _fail("roster_mismatch", "request is for another roster")
    if set(request.survivors) | set(request.dropped) != set(roster.participants):
        _fail("request_mismatch", "request does not partition the roster")
    if len(request.survivors) < parameters.threshold:
        _fail("quorum_not_reached", "survivors are fewer than the threshold")


class _ClientState(str, Enum):
    ADVERTISED = "advertised"
    MASKED = "masked"
    REVEALED = "revealed"
    ERASED = "erased"


class SecureAggregationClient:
    """One client's ephemeral masking material for one round.

    Create a fresh client per round. It advertises an ephemeral X25519
    masking key, masks exactly one update over the closed roster, and reveals
    its self-mask seed at most once, and only for a request that lists it as
    a survivor and meets the threshold. The masking key is erased once the
    update is masked and the self-mask seed once it is revealed.

    Args:
        parameters: The round's parameters.
        participant_id: The client's authenticated round pseudonym.
        masking_seed: X25519 private seed, for reproducible tests only; a
            fresh random key is generated when omitted.
        self_mask_seed: Self-mask seed, for reproducible tests only; random
            when omitted.

    Raises:
        SecureAggregationError: With ``invalid_participant`` or
            ``invalid_seed``.
    """

    def __init__(
        self,
        parameters: SecureAggregationParameters,
        participant_id: str,
        *,
        masking_seed: bytes | None = None,
        self_mask_seed: bytes | None = None,
    ) -> None:
        if type(parameters) is not SecureAggregationParameters:
            raise TypeError("parameters must be SecureAggregationParameters")
        self._parameters = parameters
        self._participant = _require_participant(participant_id)
        self._masking_seed: bytearray | None = _require_seed(
            secrets.token_bytes(32) if masking_seed is None else masking_seed
        )
        _, public = _private_from_seed(bytes(self._masking_seed))
        self._self_mask: bytearray | None = _require_seed(
            secrets.token_bytes(32) if self_mask_seed is None else self_mask_seed
        )
        self._advertisement = MaskingKeyAdvertisement(
            parameters_digest=parameters.digest,
            participant_id=self._participant,
            masking_key=public,
        )
        self._state = _ClientState.ADVERTISED
        self._roster: MaskingRoster | None = None

    @property
    def participant_id(self) -> str:
        """Return the client's round pseudonym."""

        return self._participant

    @property
    def advertisement(self) -> MaskingKeyAdvertisement:
        """Return the masking-key advertisement to send to the coordinator."""

        return self._advertisement

    @property
    def erased(self) -> bool:
        """Return whether all ephemeral material was erased."""

        return self._state is _ClientState.ERASED

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def mask(self, values: Sequence[int], roster: MaskingRoster) -> MaskedUpdate:
        """Mask an encoded update over the closed roster.

        Args:
            values: ``vector_length`` ring residues from the fixed-point codec.
            roster: The roster the coordinator closed.

        Returns:
            The masked update to send to the coordinator.

        Raises:
            SecureAggregationError: With ``invalid_state``, ``invalid_update``,
                ``parameters_mismatch``, ``roster_mismatch``,
                ``quorum_not_reached`` or ``too_many_participants``.
        """

        if self._state is _ClientState.ERASED:
            _fail("material_erased", "masking material was erased")
        if self._state is not _ClientState.ADVERTISED:
            _fail("invalid_state", "update was already masked")
        parameters = self._parameters
        _check_roster(roster, parameters)
        try:
            own_key = roster.key_of(self._participant)
        except SecureAggregationError:
            _fail("roster_mismatch", "client is not on the roster")
        if own_key != self._advertisement.masking_key:
            _fail("roster_mismatch", "roster carries another masking key")
        inputs = _require_ring_vector(values, parameters)
        if self._masking_seed is None or self._self_mask is None:
            _fail("material_erased", "masking material was erased")
        masking_key, _ = _private_from_seed(bytes(self._masking_seed))
        seed = bytes(self._self_mask)
        modulus = parameters.modulus
        masked = _add(
            inputs,
            _keystream_vector(_self_mask_key(seed, parameters), parameters),
            modulus,
        )
        roster_digest = roster.digest
        for peer, peer_key in zip(roster.participants, roster.masking_keys):
            if peer == self._participant:
                continue
            key = _pairwise_key(
                masking_key,
                peer_key,
                self._participant,
                peer,
                parameters,
                roster_digest,
            )
            mask = _keystream_vector(key, parameters)
            if self._participant < peer:
                masked = _add(masked, mask, modulus)
            else:
                masked = _subtract(masked, mask, modulus)
        _wipe(self._masking_seed)
        self._masking_seed = None
        self._roster = roster
        self._state = _ClientState.MASKED
        return MaskedUpdate(
            parameters_digest=parameters.digest,
            roster_digest=roster_digest,
            participant_id=self._participant,
            self_mask_commitment=_self_mask_commitment(
                seed, self._participant, parameters
            ),
            modulus_bits=parameters.modulus_bits,
            values=tuple(masked),
        )

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def reveal(self, request: UnmaskRequest) -> SelfMaskReveal:
        """Release the self-mask seed for a request that keeps this client.

        Raises:
            SecureAggregationError: With ``invalid_state``, ``material_erased``,
                ``roster_mismatch``, ``request_mismatch``,
                ``quorum_not_reached``, ``not_a_survivor`` or
                ``dropout_recovery_required`` when other members dropped.
        """

        if self._state is _ClientState.ERASED or self._self_mask is None:
            _fail("material_erased", "masking material was erased")
        if self._state is not _ClientState.MASKED:
            _fail("invalid_state", "nothing to reveal yet")
        assert self._roster is not None
        _check_request(request, self._roster, self._parameters)
        if self._participant not in request.survivors:
            _fail("not_a_survivor", "client is not in the survivor set")
        if request.dropped:
            _fail(
                "dropout_recovery_required",
                "dropped members need the dropout-recovery step",
            )
        return self._release(request)

    def _release(self, request: UnmaskRequest) -> SelfMaskReveal:
        assert self._self_mask is not None
        reveal = SelfMaskReveal(
            request_digest=request.digest,
            participant_id=self._participant,
            self_mask_seed=bytes(self._self_mask).hex(),
        )
        _wipe(self._self_mask)
        self._self_mask = None
        self._state = _ClientState.REVEALED
        return reveal

    def erase(self) -> None:
        """Erase the masking key and self-mask seed without revealing them."""

        _wipe(self._masking_seed)
        self._masking_seed = None
        _wipe(self._self_mask)
        self._self_mask = None
        self._state = _ClientState.ERASED

    def __repr__(self) -> str:
        return f"SecureAggregationClient(<{self._state.value}>)"

    def __reduce__(self) -> NoReturn:
        raise TypeError("SecureAggregationClient cannot be serialized")

    def __copy__(self) -> NoReturn:
        raise TypeError("SecureAggregationClient cannot be copied")

    def __deepcopy__(self, memo: object) -> NoReturn:
        raise TypeError("SecureAggregationClient cannot be copied")


def _add(first: list[int], second: list[int], modulus: int) -> list[int]:
    mask = modulus - 1
    return [(a + b) & mask for a, b in zip(first, second)]


def _subtract(first: list[int], second: list[int], modulus: int) -> list[int]:
    mask = modulus - 1
    return [(a - b) & mask for a, b in zip(first, second)]


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def unmask_aggregate(
    parameters: SecureAggregationParameters,
    roster: MaskingRoster,
    masked_updates: Iterable[MaskedUpdate],
    *,
    self_mask_seeds: Mapping[str, bytes],
    dropped_masking_seeds: Mapping[str, bytes] | None = None,
) -> SecureAggregate:
    """Remove every mask from the survivors' updates and return their sum.

    The survivors are exactly the participants of ``masked_updates``. Each
    needs its self-mask seed, checked against the commitment in its update.
    Every other roster member must appear in ``dropped_masking_seeds`` with
    its reconstructed X25519 masking seed, checked against its advertised key;
    the plain coordinator passes none, so the sum is revealed only when every
    roster member survived.

    Args:
        parameters: The round's parameters.
        roster: The closed roster.
        masked_updates: One masked update per survivor.
        self_mask_seeds: Survivor pseudonym to 32-byte self-mask seed.
        dropped_masking_seeds: Dropped pseudonym to reconstructed 32-byte
            masking seed, from the dropout-recovery step.

    Raises:
        SecureAggregationError: With ``quorum_not_reached``,
            ``roster_mismatch``, ``duplicate_message``, ``reveal_mismatch``,
            ``recovery_mismatch`` or ``dropout_recovery_required``.
    """

    _check_roster(roster, parameters)
    dropped_seeds = dict(dropped_masking_seeds or {})
    updates: dict[str, MaskedUpdate] = {}
    for update in masked_updates:
        if type(update) is not MaskedUpdate:
            raise TypeError("masked_updates must hold MaskedUpdate values")
        _check_update(update, parameters)
        if update.roster_digest != roster.digest:
            _fail("roster_mismatch", "update is for another roster")
        if update.participant_id in updates:
            _fail("duplicate_message", "participant submitted twice")
        roster.key_of(update.participant_id)
        updates[update.participant_id] = update
    survivors = tuple(sorted(updates))
    dropped = tuple(
        participant for participant in roster.participants if participant not in updates
    )
    if len(survivors) < parameters.threshold:
        _fail("quorum_not_reached", "survivors are fewer than the threshold")
    if set(self_mask_seeds) != set(survivors):
        _fail("reveal_mismatch", "self-mask seeds do not match the survivors")
    if set(dropped_seeds) != set(dropped):
        _fail(
            "dropout_recovery_required",
            "every dropped member needs a recovered masking seed",
        )
    modulus = parameters.modulus
    total = [0] * parameters.vector_length
    for participant in survivors:
        update = updates[participant]
        seed = self_mask_seeds[participant]
        if (
            type(seed) is not bytes
            or len(seed) != 32
            or not hmac.compare_digest(
                _self_mask_commitment(seed, participant, parameters),
                update.self_mask_commitment,
            )
        ):
            _fail("reveal_mismatch", "self-mask seed does not match its commitment")
        total = _add(total, list(update.values), modulus)
        total = _subtract(
            total,
            _keystream_vector(_self_mask_key(seed, parameters), parameters),
            modulus,
        )
    roster_digest = roster.digest
    for participant in dropped:
        seed = dropped_seeds[participant]
        if type(seed) is not bytes or len(seed) != 32:
            _fail("recovery_mismatch", "recovered seed must be 32 bytes")
        private, public = _private_from_seed(seed)
        if not hmac.compare_digest(public, roster.key_of(participant)):
            _fail("recovery_mismatch", "recovered seed does not match the roster")
        for survivor in survivors:
            key = _pairwise_key(
                private,
                roster.key_of(survivor),
                participant,
                survivor,
                parameters,
                roster_digest,
            )
            mask = _keystream_vector(key, parameters)
            # The survivor added +mask when it sorts before the dropped member.
            if survivor < participant:
                total = _subtract(total, mask, modulus)
            else:
                total = _add(total, mask, modulus)
    return SecureAggregate(
        parameters_digest=parameters.digest,
        roster_digest=roster_digest,
        survivors=survivors,
        recovered=dropped,
        modulus_bits=parameters.modulus_bits,
        values=tuple(total),
    )


class _CoordinatorState(str, Enum):
    COLLECTING_KEYS = "collecting_keys"
    COLLECTING_UPDATES = "collecting_updates"
    UNMASKING = "unmasking"
    FINALIZED = "finalized"
    ABORTED = "aborted"


class SecureAggregationCoordinator:
    """Collects masked updates and reveals only their sum.

    The coordinator never holds a client's unmasked update. It closes the
    roster once at least ``threshold`` keys arrived, accepts one masked update
    per roster member, issues one unmask request for the members that
    submitted, and reveals the aggregate only when that survivor set meets the
    threshold and every survivor's self-mask seed matches its commitment.
    Without dropout recovery it refuses to finalize while any roster member is
    missing. After :meth:`finalize` or :meth:`abort` it erases every received
    update and seed.

    Args:
        parameters: The round's parameters.
    """

    def __init__(self, parameters: SecureAggregationParameters) -> None:
        if type(parameters) is not SecureAggregationParameters:
            raise TypeError("parameters must be SecureAggregationParameters")
        self._parameters = parameters
        self._advertisements: dict[str, MaskingKeyAdvertisement] = {}
        self._roster: MaskingRoster | None = None
        self._updates: dict[str, MaskedUpdate] = {}
        self._request: UnmaskRequest | None = None
        self._seeds: dict[str, bytes] = {}
        self._state = _CoordinatorState.COLLECTING_KEYS

    @property
    def parameters(self) -> SecureAggregationParameters:
        """Return the round's parameters."""

        return self._parameters

    @property
    def roster(self) -> MaskingRoster:
        """Return the closed roster.

        Raises:
            SecureAggregationError: With ``roster_not_closed``.
        """

        if self._roster is None:
            _fail("roster_not_closed", "roster is not closed yet")
        return self._roster

    @property
    def state(self) -> str:
        """Return the coordinator's phase as a stable token."""

        return self._state.value

    def _require(self, state: _CoordinatorState) -> None:
        if self._state is _CoordinatorState.FINALIZED:
            _fail("round_finalized", "round was finalized")
        if self._state is _CoordinatorState.ABORTED:
            _fail("round_aborted", "round was aborted")
        if self._state is not state:
            _fail("invalid_state", "message does not fit the current phase")

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def add_advertisement(
        self, advertisement: MaskingKeyAdvertisement, *, sender: str
    ) -> None:
        """Record a client's masking key, sent by authenticated ``sender``.

        Raises:
            SecureAggregationError: With ``sender_mismatch``,
                ``parameters_mismatch``, ``duplicate_participant``,
                ``duplicate_key``, ``too_many_participants`` or
                ``roster_closed``.
        """

        if type(advertisement) is not MaskingKeyAdvertisement:
            raise TypeError("advertisement must be MaskingKeyAdvertisement")
        if self._state is _CoordinatorState.COLLECTING_UPDATES:
            _fail("roster_closed", "roster is already closed")
        self._require(_CoordinatorState.COLLECTING_KEYS)
        if sender != advertisement.participant_id:
            _fail("sender_mismatch", "sender differs from the participant")
        _check_parameters(advertisement.parameters_digest, self._parameters)
        if advertisement.participant_id in self._advertisements:
            _fail("duplicate_participant", "participant already advertised")
        if any(
            existing.masking_key == advertisement.masking_key
            for existing in self._advertisements.values()
        ):
            _fail("duplicate_key", "masking key already advertised")
        if len(self._advertisements) >= self._parameters.max_participants:
            _fail("too_many_participants", "roster is full")
        self._advertisements[advertisement.participant_id] = advertisement

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def close_roster(self) -> MaskingRoster:
        """Close the roster; it needs at least ``threshold`` members.

        Raises:
            SecureAggregationError: With ``quorum_not_reached``.
        """

        self._require(_CoordinatorState.COLLECTING_KEYS)
        if len(self._advertisements) < self._parameters.threshold:
            _fail("quorum_not_reached", "fewer advertisements than the threshold")
        participants = tuple(sorted(self._advertisements))
        self._roster = MaskingRoster(
            parameters_digest=self._parameters.digest,
            participants=participants,
            masking_keys=tuple(
                self._advertisements[participant].masking_key
                for participant in participants
            ),
        )
        self._state = _CoordinatorState.COLLECTING_UPDATES
        return self._roster

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def add_masked_update(self, update: MaskedUpdate, *, sender: str) -> None:
        """Record one roster member's masked update.

        Raises:
            SecureAggregationError: With ``sender_mismatch``,
                ``parameters_mismatch``, ``roster_mismatch``,
                ``unknown_participant``, ``duplicate_message`` or
                ``invalid_message``.
        """

        if type(update) is not MaskedUpdate:
            raise TypeError("update must be MaskedUpdate")
        self._require(_CoordinatorState.COLLECTING_UPDATES)
        if sender != update.participant_id:
            _fail("sender_mismatch", "sender differs from the participant")
        _check_update(update, self._parameters)
        roster = self.roster
        if update.roster_digest != roster.digest:
            _fail("roster_mismatch", "update is for another roster")
        roster.key_of(update.participant_id)
        if update.participant_id in self._updates:
            _fail("duplicate_message", "participant already submitted")
        self._updates[update.participant_id] = update

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def unmask_request(self) -> UnmaskRequest:
        """Fix the survivor set and return the request to send to survivors.

        Raises:
            SecureAggregationError: With ``quorum_not_reached`` when fewer
                than ``threshold`` members submitted; abort the round then.
        """

        if self._state is _CoordinatorState.UNMASKING and self._request is not None:
            return self._request
        self._require(_CoordinatorState.COLLECTING_UPDATES)
        roster = self.roster
        survivors = tuple(sorted(self._updates))
        if len(survivors) < self._parameters.threshold:
            _fail("quorum_not_reached", "fewer updates than the threshold")
        self._request = UnmaskRequest(
            parameters_digest=self._parameters.digest,
            roster_digest=roster.digest,
            survivors=survivors,
            dropped=tuple(
                participant
                for participant in roster.participants
                if participant not in self._updates
            ),
        )
        self._state = _CoordinatorState.UNMASKING
        return self._request

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def add_reveal(self, reveal: SelfMaskReveal, *, sender: str) -> None:
        """Record a survivor's self-mask seed.

        Raises:
            SecureAggregationError: With ``sender_mismatch``,
                ``request_mismatch``, ``not_a_survivor``,
                ``duplicate_message`` or ``reveal_mismatch``.
        """

        if type(reveal) is not SelfMaskReveal:
            raise TypeError("reveal must be SelfMaskReveal")
        self._require(_CoordinatorState.UNMASKING)
        assert self._request is not None
        if sender != reveal.participant_id:
            _fail("sender_mismatch", "sender differs from the participant")
        if reveal.request_digest != self._request.digest:
            _fail("request_mismatch", "reveal answers another request")
        if reveal.participant_id not in self._request.survivors:
            _fail("not_a_survivor", "participant is not a survivor")
        if reveal.participant_id in self._seeds:
            _fail("duplicate_message", "participant already revealed")
        seed = bytes.fromhex(reveal.self_mask_seed)
        update = self._updates[reveal.participant_id]
        if not hmac.compare_digest(
            _self_mask_commitment(seed, reveal.participant_id, self._parameters),
            update.self_mask_commitment,
        ):
            _fail("reveal_mismatch", "self-mask seed does not match its commitment")
        self._seeds[reveal.participant_id] = seed

    @property
    def masked_updates(self) -> tuple[MaskedUpdate, ...]:
        """Return the received masked updates in participant order."""

        return tuple(self._updates[name] for name in sorted(self._updates))

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def finalize(self) -> SecureAggregate:
        """Reveal the aggregate and erase every received update and seed.

        Raises:
            SecureAggregationError: With ``dropout_recovery_required`` when a
                roster member dropped, or ``reveal_mismatch`` while a
                survivor's seed is missing. The round stays open on error.
        """

        self._require(_CoordinatorState.UNMASKING)
        assert self._request is not None
        if self._request.dropped:
            _fail(
                "dropout_recovery_required",
                "dropped members need the dropout-recovery step",
            )
        return self._finalize({})

    def _finalize(self, dropped_seeds: Mapping[str, bytes]) -> SecureAggregate:
        aggregate = unmask_aggregate(
            self._parameters,
            self.roster,
            self.masked_updates,
            self_mask_seeds=self._seeds,
            dropped_masking_seeds=dropped_seeds,
        )
        self._erase()
        self._state = _CoordinatorState.FINALIZED
        return aggregate

    def abort(self) -> None:
        """Abort the round and erase everything received; nothing is revealed."""

        self._erase()
        self._state = _CoordinatorState.ABORTED

    def _erase(self) -> None:
        self._updates.clear()
        self._seeds.clear()

    def __repr__(self) -> str:
        return f"SecureAggregationCoordinator(<{self._state.value}>)"


__all__ = [
    "MASKED_UPDATE_SCHEMA_VERSION",
    "MASKING_KEY_ADVERTISEMENT_SCHEMA_VERSION",
    "MASKING_ROSTER_SCHEMA_VERSION",
    "MAX_SECURE_AGGREGATION_MODULUS_BITS",
    "MAX_SECURE_AGGREGATION_PARTICIPANTS",
    "MAX_SECURE_AGGREGATION_VECTOR_LENGTH",
    "MIN_SECURE_AGGREGATION_MODULUS_BITS",
    "SECURE_AGGREGATE_SCHEMA_VERSION",
    "SECURE_AGGREGATION_ERROR_CODES",
    "SECURE_AGGREGATION_PARAMETERS_SCHEMA_VERSION",
    "SELF_MASK_REVEAL_SCHEMA_VERSION",
    "UNMASK_REQUEST_SCHEMA_VERSION",
    "MaskedUpdate",
    "MaskingKeyAdvertisement",
    "MaskingRoster",
    "SecureAggregate",
    "SecureAggregationClient",
    "SecureAggregationCoordinator",
    "SecureAggregationError",
    "SecureAggregationParameters",
    "SecureAggregationSuite",
    "SelfMaskReveal",
    "UnmaskRequest",
    "unmask_aggregate",
]

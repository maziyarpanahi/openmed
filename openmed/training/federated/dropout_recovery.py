"""Recover pairwise masked secure aggregation from client dropout.

This module adds the secret-sharing round of the Bonawitz et al. (2017)
protocol to :mod:`openmed.training.federated.secure_shares`. After the first
roster closes, every client splits its masking seed and its self-mask seed
into Shamir shares with the round's threshold and sends one share pair,
encrypted and authenticated with ChaCha20-Poly1305 under an X25519 share key,
to every other roster member through the coordinator. Clients that completed
sharing form the masking roster.

When some of them drop out before submitting, the coordinator fixes the
survivor set and each survivor answers with, for every survivor, its share of
that survivor's self-mask seed and, for every dropped member, its share of
that member's masking seed, never both for the same member. From
``threshold`` answers the coordinator reconstructs exactly those seeds,
cancels the dropped members' pairwise masks, removes the survivors'
self-masks and reveals only the aggregate. A survivor that goes silent after
submitting is covered too, because its self-mask seed is reconstructed from
the others' shares.

Two invariants keep a dropped member's update hidden even if it arrives late:
a client answers at most one unmask request, and the threshold must exceed
half of the sharing roster, so no coordinator can collect ``threshold``
shares of both seeds of one member. Whenever quorum, threshold or
reconstruction checks fail, the coordinator reveals nothing and, on an
inconsistent reconstruction, aborts and erases what it received.

Shamir sharing runs over the prime field of order ``2**521 - 1``
(:data:`SHAMIR_PRIME`). It is a textbook information-theoretic scheme with no
implementation in ``cryptography``; like the rest of private learning it has
not been independently reviewed. Every rejection raises
:class:`DropoutRecoveryError` with a stable ``code`` and a value-free message.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Final, NoReturn

from openmed.training.federated.secure_shares import (
    SECURE_AGGREGATION_ERROR_CODES,
    MaskedUpdate,
    MaskingKeyAdvertisement,
    MaskingRoster,
    SecureAggregate,
    SecureAggregationClient,
    SecureAggregationCoordinator,
    SecureAggregationError,
    SecureAggregationParameters,
    SelfMaskReveal,
    UnmaskRequest,
    _check_request,
    _ClientState,
    _CoordinatorState,
    _private_from_seed,
    _require_seed,
    _self_mask_commitment,
    _wipe,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

SHARE_KEY_ADVERTISEMENT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.share_key_advertisement.v1"
)
RECOVERY_ROSTER_SCHEMA_VERSION: Final = "openmed.training.federated.recovery_roster.v1"
ENCRYPTED_SHARE_SCHEMA_VERSION: Final = "openmed.training.federated.encrypted_share.v1"
RECOVERY_SHARE_REVEAL_SCHEMA_VERSION: Final = (
    "openmed.training.federated.recovery_share_reveal.v1"
)

SHAMIR_PRIME: Final = (1 << 521) - 1
"""Order of the prime field for Shamir shares (a Mersenne prime)."""

DROPOUT_RECOVERY_ERROR_CODES: Final = SECURE_AGGREGATION_ERROR_CODES | frozenset(
    {
        "threshold_too_low",
        "invalid_share",
        "share_decryption_failed",
        "sharing_incomplete",
        "insufficient_shares",
        "conflicting_request",
        "double_reveal",
    }
)
"""Closed set of stable rejection codes, including the secure-aggregation codes."""

_SHARE_DOMAIN: Final = b"openmed.training.federated.shamir_share.v1\0"
_CHANNEL_DOMAIN: Final = b"openmed.training.federated.share_channel.v1\0"
_ROSTER_DOMAIN: Final = b"openmed.training.federated.recovery_roster.v1\0"
_REVEAL_DOMAIN: Final = b"openmed.training.federated.recovery_share_reveal.v1\0"
_COEFFICIENT_DOMAIN: Final = b"openmed.training.federated.shamir_coefficient.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_KEY_HEX: Final = re.compile(r"[0-9a-f]{64}\Z")
_PARTICIPANT: Final = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_SHARE_BYTES: Final = 66
_SHARE_HEX: Final = re.compile(r"[0-9a-f]{132}\Z")
_ZERO_NONCE: Final = bytes(12)
_MAX_JSON_CHARACTERS: Final = 16 * 1024 * 1024
_SELF_MASK: Final = "self_mask"
_MASKING: Final = "masking"


class DropoutRecoveryError(SecureAggregationError):
    """Raised for a dropout-recovery failure without echoing values.

    It is a :class:`SecureAggregationError`, so a ``ValueError`` rooted under
    ``OpenMedError``.

    Attributes:
        code: Stable rejection code from :data:`DROPOUT_RECOVERY_ERROR_CODES`.
    """


def _fail(code: str, message: str) -> NoReturn:
    raise DropoutRecoveryError(code, message)


def _load_cryptography() -> SimpleNamespace:
    try:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import x25519
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    except ImportError:
        raise DropoutRecoveryError(
            "cryptography_unavailable",
            "dropout recovery requires the cryptography package; "
            'install "openmed[federated]"',
        ) from None
    return SimpleNamespace(
        InvalidTag=InvalidTag,
        hashes=hashes,
        x25519=x25519,
        ChaCha20Poly1305=ChaCha20Poly1305,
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
        raise DropoutRecoveryError("invalid_json", "invalid JSON") from None


def _dumps(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _require_fields(payload: object, expected: frozenset[str]) -> dict[str, Any]:
    if (
        type(payload) is not dict
        or any(type(key) is not str for key in payload)
        or payload.keys() != expected
    ):
        _fail("invalid_message", "invalid fields")
    return payload


def _require_digest(value: object) -> str:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail("invalid_message", "invalid digest reference")
    return value


def _require_participant(value: object) -> str:
    if type(value) is not str or _PARTICIPANT.fullmatch(value) is None:
        _fail("invalid_participant", "invalid participant identifier")
    return value


def _require_key(value: object) -> str:
    if type(value) is not str or _KEY_HEX.fullmatch(value) is None:
        _fail("invalid_message", "invalid public key encoding")
    return value


def _check_parameters(digest: str, parameters: SecureAggregationParameters) -> None:
    if type(parameters) is not SecureAggregationParameters:
        raise TypeError("parameters must be SecureAggregationParameters")
    if not hmac.compare_digest(digest, parameters.digest):
        _fail("parameters_mismatch", "message is for other parameters")


def _check_recovery_threshold(
    parameters: SecureAggregationParameters, roster_size: int
) -> None:
    if 2 * parameters.threshold <= roster_size:
        _fail(
            "threshold_too_low",
            "dropout recovery needs a threshold above half the roster",
        )


# Shamir secret sharing over GF(2**521 - 1).


def _coefficients(
    secret: int, threshold: int, randomness: Callable[[], int]
) -> list[int]:
    return [secret] + [randomness() for _ in range(threshold - 1)]


def _evaluate(coefficients: Sequence[int], x: int) -> int:
    result = 0
    for coefficient in reversed(coefficients):
        result = (result * x + coefficient) % SHAMIR_PRIME
    return result


def _interpolate_at(points: Sequence[tuple[int, int]], at: int) -> int:
    total = 0
    for index, (x_i, y_i) in enumerate(points):
        numerator, denominator = 1, 1
        for other, (x_j, _) in enumerate(points):
            if other != index:
                numerator = numerator * (at - x_j) % SHAMIR_PRIME
                denominator = denominator * (x_i - x_j) % SHAMIR_PRIME
        total = (total + y_i * numerator * pow(denominator, -1, SHAMIR_PRIME)) % (
            SHAMIR_PRIME
        )
    return total


def _system_randomness() -> int:
    return secrets.randbelow(SHAMIR_PRIME)


def _seeded_randomness(seed: bytes, label: bytes) -> Callable[[], int]:
    counter = [0]

    def draw() -> int:
        counter[0] += 1
        material = _COEFFICIENT_DOMAIN + seed + label + counter[0].to_bytes(8, "big")
        return int.from_bytes(hashlib.shake_256(material).digest(96), "big") % (
            SHAMIR_PRIME
        )

    return draw


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def split_secret(
    secret: bytes,
    *,
    threshold: int,
    holders: Sequence[int],
    randomness: Callable[[], int] | None = None,
) -> dict[int, int]:
    """Split a 32-byte secret into Shamir shares over :data:`SHAMIR_PRIME`.

    Any ``threshold`` shares reconstruct the secret; fewer reveal nothing
    about it.

    Args:
        secret: The 32-byte secret.
        threshold: Shares needed to reconstruct, from 2 to ``len(holders)``.
        holders: Distinct, positive x coordinates, one per share holder.
        randomness: Source of uniform field elements for the polynomial
            coefficients; the operating system's CSPRNG by default. Pass a
            seeded source only in reproducible tests.

    Returns:
        Each holder's x coordinate mapped to its share.

    Raises:
        DropoutRecoveryError: With ``invalid_seed`` or ``invalid_share``.
    """

    if type(secret) is not bytes or len(secret) != 32:
        _fail("invalid_seed", "secret must be 32 bytes")
    points = tuple(holders)
    if (
        not points
        or any(type(x) is not int or not 0 < x < SHAMIR_PRIME for x in points)
        or len(set(points)) != len(points)
    ):
        _fail("invalid_share", "holders must be distinct positive coordinates")
    if type(threshold) is not int or not 2 <= threshold <= len(points):
        _fail("invalid_share", "invalid sharing threshold")
    draw = _system_randomness if randomness is None else randomness
    coefficients = _coefficients(int.from_bytes(secret, "big"), threshold, draw)
    shares = {x: _evaluate(coefficients, x) for x in points}
    coefficients.clear()
    return shares


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def reconstruct_secret(shares: Mapping[int, int], *, threshold: int) -> bytes:
    """Reconstruct a 32-byte secret from at least ``threshold`` Shamir shares.

    The first ``threshold`` shares (by x coordinate) define the polynomial;
    every further share must lie on it.

    Raises:
        DropoutRecoveryError: With ``insufficient_shares`` or
            ``recovery_mismatch`` for inconsistent shares or an out-of-range
            secret.
    """

    if type(threshold) is not int or threshold < 2:
        _fail("invalid_share", "invalid sharing threshold")
    points = sorted(shares.items())
    if len(points) < threshold:
        _fail("insufficient_shares", "fewer shares than the threshold")
    if any(
        type(x) is not int
        or type(y) is not int
        or not 0 < x < SHAMIR_PRIME
        or not 0 <= y < SHAMIR_PRIME
        for x, y in points
    ):
        _fail("invalid_share", "invalid share")
    basis = points[:threshold]
    for x, y in points[threshold:]:
        if _interpolate_at(basis, x) != y:
            _fail("recovery_mismatch", "shares are inconsistent")
    secret = _interpolate_at(basis, 0)
    if secret >> 256:
        _fail("recovery_mismatch", "reconstructed secret is out of range")
    return secret.to_bytes(32, "big")


def _share_hex(value: int) -> str:
    return value.to_bytes(_SHARE_BYTES, "big").hex()


def _share_int(value: object) -> int:
    if type(value) is not str or _SHARE_HEX.fullmatch(value) is None:
        _fail("invalid_share", "invalid share encoding")
    number = int(value, 16)
    if number >= SHAMIR_PRIME:
        _fail("invalid_share", "share is outside the field")
    return number


_ADVERTISEMENT_FIELDS: Final = frozenset(
    {"schema_version", "parameters_digest", "participant_id", "share_key"}
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ShareKeyAdvertisement:
    """A client's ephemeral X25519 key for receiving encrypted shares.

    Args:
        parameters_digest: Digest of the round's parameters.
        participant_id: The client's round pseudonym.
        share_key: Raw X25519 public key as 64 lowercase hex characters.
        schema_version: Exact supported schema identifier.
    """

    parameters_digest: str
    participant_id: str
    share_key: str
    schema_version: str = SHARE_KEY_ADVERTISEMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SHARE_KEY_ADVERTISEMENT_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported advertisement schema")
        _require_digest(self.parameters_digest)
        _require_participant(self.participant_id)
        _require_key(self.share_key)

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "parameters_digest": self.parameters_digest,
            "participant_id": self.participant_id,
            "share_key": self.share_key,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> ShareKeyAdvertisement:
        """Parse bounded JSON with exactly the advertisement fields."""

        return cls(**_require_fields(_loads(payload), _ADVERTISEMENT_FIELDS))


_ROSTER_FIELDS: Final = frozenset(
    {
        "schema_version",
        "parameters_digest",
        "participants",
        "masking_keys",
        "share_keys",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class RecoveryRoster:
    """The sharing roster: members, masking keys and share keys.

    A member's Shamir x coordinate is its one-based position in
    ``participants``.

    Args:
        parameters_digest: Digest of the round's parameters.
        participants: Sorted, unique participant pseudonyms.
        masking_keys: Masking public keys in participant order.
        share_keys: Share public keys in participant order.
        schema_version: Exact supported schema identifier.
    """

    parameters_digest: str
    participants: tuple[str, ...]
    masking_keys: tuple[str, ...]
    share_keys: tuple[str, ...]
    schema_version: str = RECOVERY_ROSTER_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RECOVERY_ROSTER_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported roster schema")
        _require_digest(self.parameters_digest)
        participants = self.participants
        if (
            type(participants) is not tuple
            or not participants
            or tuple(sorted(set(participants))) != participants
        ):
            _fail("invalid_message", "roster participants must be sorted and unique")
        for participant in participants:
            _require_participant(participant)
        for keys in (self.masking_keys, self.share_keys):
            if type(keys) is not tuple or len(keys) != len(participants):
                _fail("invalid_message", "roster keys do not match participants")
            for key in keys:
                _require_key(key)
        every = self.masking_keys + self.share_keys
        if len(set(every)) != len(every):
            _fail("duplicate_key", "a key is listed twice")

    def index_of(self, participant_id: str) -> int:
        """Return a member's one-based Shamir x coordinate.

        Raises:
            DropoutRecoveryError: With ``unknown_participant``.
        """

        try:
            return self.participants.index(participant_id) + 1
        except ValueError:
            raise DropoutRecoveryError(
                "unknown_participant", "participant is not on the roster"
            ) from None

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
            "share_keys": list(self.share_keys),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> RecoveryRoster:
        """Parse bounded JSON with exactly the roster fields."""

        data = _require_fields(_loads(payload), _ROSTER_FIELDS)
        for name in ("participants", "masking_keys", "share_keys"):
            if type(data[name]) is not list:
                _fail("invalid_message", "roster lists are required")
            data[name] = tuple(data[name])
        return cls(**data)


_ENCRYPTED_FIELDS: Final = frozenset(
    {
        "schema_version",
        "parameters_digest",
        "roster_digest",
        "sender",
        "recipient",
        "ciphertext",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class EncryptedShare:
    """One sender's share pair for one recipient, sealed with ChaCha20-Poly1305.

    The coordinator only relays it; the header is authenticated as associated
    data, and only the recipient can decrypt it.

    Args:
        parameters_digest: Digest of the round's parameters.
        roster_digest: Digest of the sharing roster.
        sender: Sender's round pseudonym.
        recipient: Recipient's round pseudonym.
        ciphertext: Base64 ciphertext with its authentication tag.
        schema_version: Exact supported schema identifier.
    """

    parameters_digest: str
    roster_digest: str
    sender: str
    recipient: str
    ciphertext: str = field(repr=False)
    schema_version: str = ENCRYPTED_SHARE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ENCRYPTED_SHARE_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported encrypted share schema")
        _require_digest(self.parameters_digest)
        _require_digest(self.roster_digest)
        _require_participant(self.sender)
        _require_participant(self.recipient)
        if self.sender == self.recipient:
            _fail("invalid_share", "a share cannot be sent to its sender")
        if type(self.ciphertext) is not str or not 0 < len(self.ciphertext) <= 4096:
            _fail("invalid_share", "invalid ciphertext")

    def associated_data(self) -> bytes:
        """Return the authenticated header bytes."""

        return _canonical(
            {
                "schema_version": self.schema_version,
                "parameters_digest": self.parameters_digest,
                "roster_digest": self.roster_digest,
                "sender": self.sender,
                "recipient": self.recipient,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "parameters_digest": self.parameters_digest,
            "roster_digest": self.roster_digest,
            "sender": self.sender,
            "recipient": self.recipient,
            "ciphertext": self.ciphertext,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> EncryptedShare:
        """Parse bounded JSON with exactly the encrypted-share fields."""

        return cls(**_require_fields(_loads(payload), _ENCRYPTED_FIELDS))


_REVEAL_FIELDS: Final = frozenset(
    {
        "schema_version",
        "request_digest",
        "participant_id",
        "self_mask_shares",
        "masking_shares",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class RecoveryShareReveal:
    """A survivor's answer to one unmask request.

    For every survivor it carries this client's share of that survivor's
    self-mask seed; for every dropped member, its share of that member's
    masking seed. Never both for one member.

    Args:
        request_digest: Digest of the unmask request being answered.
        participant_id: The answering survivor's pseudonym.
        self_mask_shares: Sorted ``(owner, share hex)`` pairs for survivors.
        masking_shares: Sorted ``(owner, share hex)`` pairs for dropped
            members.
        schema_version: Exact supported schema identifier.
    """

    request_digest: str
    participant_id: str
    self_mask_shares: tuple[tuple[str, str], ...] = field(repr=False)
    masking_shares: tuple[tuple[str, str], ...] = field(repr=False)
    schema_version: str = RECOVERY_SHARE_REVEAL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RECOVERY_SHARE_REVEAL_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported reveal schema")
        _require_digest(self.request_digest)
        _require_participant(self.participant_id)
        owners: list[str] = []
        for pairs in (self.self_mask_shares, self.masking_shares):
            if type(pairs) is not tuple:
                _fail("invalid_share", "shares must be pairs")
            for pair in pairs:
                if type(pair) is not tuple or len(pair) != 2:
                    _fail("invalid_share", "shares must be pairs")
                owners.append(_require_participant(pair[0]))
                _share_int(pair[1])
            if [owner for owner, _ in pairs] != sorted(owner for owner, _ in pairs):
                _fail("invalid_share", "shares must be sorted by owner")
        if len(set(owners)) != len(owners):
            _fail("double_reveal", "a member appears in both share lists")

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference."""

        return _digest(_REVEAL_DOMAIN, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "request_digest": self.request_digest,
            "participant_id": self.participant_id,
            "self_mask_shares": [list(pair) for pair in self.self_mask_shares],
            "masking_shares": [list(pair) for pair in self.masking_shares],
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> RecoveryShareReveal:
        """Parse bounded JSON with exactly the reveal fields."""

        data = _require_fields(_loads(payload), _REVEAL_FIELDS)
        for name in ("self_mask_shares", "masking_shares"):
            pairs = data[name]
            if type(pairs) is not list or any(
                type(pair) is not list or len(pair) != 2 for pair in pairs
            ):
                _fail("invalid_share", "shares must be pairs")
            data[name] = tuple(tuple(pair) for pair in pairs)
        return cls(**data)


def _channel_key(
    private_key: Any,
    peer_key: str,
    sender: str,
    recipient: str,
    parameters: SecureAggregationParameters,
    roster_digest: str,
) -> bytes:
    crypto = _load_cryptography()
    try:
        shared = private_key.exchange(
            crypto.x25519.X25519PublicKey.from_public_bytes(bytes.fromhex(peer_key))
        )
    except ValueError:
        raise DropoutRecoveryError(
            "share_decryption_failed", "share key agreement failed"
        ) from None
    salt = hashlib.sha256(
        _CHANNEL_DOMAIN + (parameters.digest + roster_digest).encode("ascii")
    ).digest()
    info = _CHANNEL_DOMAIN + sender.encode("ascii") + b"\0" + recipient.encode("ascii")
    return crypto.HKDF(
        algorithm=crypto.hashes.SHA256(), length=32, salt=salt, info=info
    ).derive(shared)


def _check_recovery_roster(
    roster: object, parameters: SecureAggregationParameters
) -> RecoveryRoster:
    if type(roster) is not RecoveryRoster:
        raise TypeError("roster must be RecoveryRoster")
    _check_parameters(roster.parameters_digest, parameters)
    size = len(roster.participants)
    if size < parameters.threshold:
        _fail("quorum_not_reached", "roster is smaller than the threshold")
    if size > parameters.max_participants:
        _fail("too_many_participants", "roster exceeds the participant limit")
    _check_recovery_threshold(parameters, size)
    return roster


class RecoverableSecureAggregationClient(SecureAggregationClient):
    """A secure-aggregation client that can be recovered after dropouts.

    In addition to the masking key it advertises an ephemeral X25519 share
    key. After the sharing roster closes it Shamir-splits its masking seed
    and self-mask seed, sends one encrypted share pair to every other member,
    and keeps the share pairs it receives. It masks only over a masking
    roster whose every member sent it shares, and answers at most one unmask
    request, with shares only; it never reveals its own seeds directly.

    Args:
        parameters: The round's parameters.
        participant_id: The client's authenticated round pseudonym.
        masking_seed: X25519 masking seed, for reproducible tests only.
        self_mask_seed: Self-mask seed, for reproducible tests only.
        share_seed: X25519 share-key seed, for reproducible tests only.
        coefficient_seed: Seed for the Shamir polynomial coefficients, for
            reproducible tests only; the CSPRNG is used when omitted.
    """

    def __init__(
        self,
        parameters: SecureAggregationParameters,
        participant_id: str,
        *,
        masking_seed: bytes | None = None,
        self_mask_seed: bytes | None = None,
        share_seed: bytes | None = None,
        coefficient_seed: bytes | None = None,
    ) -> None:
        super().__init__(
            parameters,
            participant_id,
            masking_seed=masking_seed,
            self_mask_seed=self_mask_seed,
        )
        self._share_seed: bytearray | None = _require_seed(
            secrets.token_bytes(32) if share_seed is None else share_seed
        )
        _, public = _private_from_seed(bytes(self._share_seed))
        self._coefficient_seed = (
            None if coefficient_seed is None else bytes(_require_seed(coefficient_seed))
        )
        self._share_advertisement = ShareKeyAdvertisement(
            parameters_digest=parameters.digest,
            participant_id=self.participant_id,
            share_key=public,
        )
        self._sharing_roster: RecoveryRoster | None = None
        self._held: dict[str, tuple[int, int]] = {}
        self._answer: RecoveryShareReveal | None = None
        self._answered_request: UnmaskRequest | None = None

    @property
    def share_advertisement(self) -> ShareKeyAdvertisement:
        """Return the share-key advertisement to send to the coordinator."""

        return self._share_advertisement

    def _randomness(self, label: bytes) -> Callable[[], int] | None:
        if self._coefficient_seed is None:
            return None
        return _seeded_randomness(self._coefficient_seed, label)

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def share_secrets(self, roster: RecoveryRoster) -> tuple[EncryptedShare, ...]:
        """Split both seeds and seal one share pair for every other member.

        Returns:
            One encrypted share per other roster member, to relay through the
            coordinator.

        Raises:
            DropoutRecoveryError: With ``invalid_state``, ``roster_mismatch``,
                ``threshold_too_low``, ``quorum_not_reached`` or
                ``material_erased``.
        """

        if self._state is _ClientState.ERASED:
            _fail("material_erased", "masking material was erased")
        if (
            self._state is not _ClientState.ADVERTISED
            or self._sharing_roster is not None
        ):
            _fail("invalid_state", "secrets were already shared")
        parameters = self._parameters
        roster = _check_recovery_roster(roster, parameters)
        me = self.participant_id
        try:
            position = roster.index_of(me) - 1
        except DropoutRecoveryError:
            _fail("roster_mismatch", "client is not on the roster")
        if (
            roster.masking_keys[position] != self.advertisement.masking_key
            or roster.share_keys[position] != self._share_advertisement.share_key
        ):
            _fail("roster_mismatch", "roster carries other keys for this client")
        if self._masking_seed is None or self._self_mask is None:
            _fail("material_erased", "masking material was erased")
        if self._share_seed is None:
            _fail("material_erased", "share key was erased")
        holders = tuple(range(1, len(roster.participants) + 1))
        masking = split_secret(
            bytes(self._masking_seed),
            threshold=parameters.threshold,
            holders=holders,
            randomness=self._randomness(b"masking"),
        )
        self_mask = split_secret(
            bytes(self._self_mask),
            threshold=parameters.threshold,
            holders=holders,
            randomness=self._randomness(b"self_mask"),
        )
        crypto = _load_cryptography()
        share_key, _ = _private_from_seed(bytes(self._share_seed))
        roster_digest = roster.digest
        sealed = []
        for index, (peer, peer_key) in enumerate(
            zip(roster.participants, roster.share_keys), start=1
        ):
            if peer == me:
                self._held[me] = (masking[index], self_mask[index])
                continue
            header = EncryptedShare(
                parameters_digest=parameters.digest,
                roster_digest=roster_digest,
                sender=me,
                recipient=peer,
                ciphertext="-",
            )
            plaintext = _canonical(
                {
                    "x": index,
                    "masking_share": _share_hex(masking[index]),
                    "self_mask_share": _share_hex(self_mask[index]),
                }
            )
            key = _channel_key(share_key, peer_key, me, peer, parameters, roster_digest)
            ciphertext = crypto.ChaCha20Poly1305(key).encrypt(
                _ZERO_NONCE, plaintext, header.associated_data()
            )
            sealed.append(
                EncryptedShare(
                    parameters_digest=parameters.digest,
                    roster_digest=roster_digest,
                    sender=me,
                    recipient=peer,
                    ciphertext=base64.b64encode(ciphertext).decode("ascii"),
                )
            )
        masking.clear()
        self_mask.clear()
        self._sharing_roster = roster
        return tuple(sealed)

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def receive_shares(self, shares: Iterable[EncryptedShare]) -> None:
        """Decrypt and keep the share pairs other members sent this client.

        Raises:
            DropoutRecoveryError: With ``invalid_state``, ``roster_mismatch``,
                ``invalid_share``, ``unknown_participant``,
                ``duplicate_message`` or ``share_decryption_failed``.
        """

        roster = self._sharing_roster
        if roster is None:
            _fail("invalid_state", "share secrets before receiving shares")
        if self._state is not _ClientState.ADVERTISED or self._share_seed is None:
            _fail("invalid_state", "shares can only be received before masking")
        parameters = self._parameters
        crypto = _load_cryptography()
        share_key, _ = _private_from_seed(bytes(self._share_seed))
        me = self.participant_id
        own_index = roster.index_of(me)
        for share in shares:
            if type(share) is not EncryptedShare:
                raise TypeError("shares must hold EncryptedShare values")
            _check_parameters(share.parameters_digest, parameters)
            if share.roster_digest != roster.digest:
                _fail("roster_mismatch", "share is for another roster")
            if share.recipient != me:
                _fail("invalid_share", "share is addressed to another member")
            sender_index = roster.index_of(share.sender)
            if share.sender in self._held:
                _fail("duplicate_message", "sender already shared")
            key = _channel_key(
                share_key,
                roster.share_keys[sender_index - 1],
                share.sender,
                me,
                parameters,
                roster.digest,
            )
            try:
                plaintext = crypto.ChaCha20Poly1305(key).decrypt(
                    _ZERO_NONCE,
                    base64.b64decode(share.ciphertext, validate=True),
                    share.associated_data(),
                )
            except (crypto.InvalidTag, binascii.Error, ValueError):
                raise DropoutRecoveryError(
                    "share_decryption_failed", "share failed authentication"
                ) from None
            data = _require_fields(
                _loads(plaintext.decode("ascii")),
                frozenset({"x", "masking_share", "self_mask_share"}),
            )
            if type(data["x"]) is not int or data["x"] != own_index:
                _fail("invalid_share", "share is for another coordinate")
            self._held[share.sender] = (
                _share_int(data["masking_share"]),
                _share_int(data["self_mask_share"]),
            )

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def mask(self, values: Sequence[int], roster: MaskingRoster) -> MaskedUpdate:
        """Mask an encoded update over the masking roster.

        The masking roster must be a subset of the sharing roster with the
        same masking keys, and this client must hold shares from every member
        of it.

        Raises:
            DropoutRecoveryError: With ``invalid_state``, ``roster_mismatch``
                or ``sharing_incomplete``, plus the base client's codes.
        """

        sharing = self._sharing_roster
        if sharing is None:
            _fail("invalid_state", "share secrets before masking")
        if type(roster) is not MaskingRoster:
            raise TypeError("roster must be MaskingRoster")
        if self.participant_id not in roster.participants:
            _fail("roster_mismatch", "client is not on the masking roster")
        for participant, key in zip(roster.participants, roster.masking_keys):
            try:
                index = sharing.index_of(participant)
            except DropoutRecoveryError:
                _fail("roster_mismatch", "masking roster is not a sharing subset")
            if sharing.masking_keys[index - 1] != key:
                _fail("roster_mismatch", "masking roster carries another key")
            if participant not in self._held:
                _fail("sharing_incomplete", "no shares held for a roster member")
        update = super().mask(values, roster)
        if self._share_seed is not None:
            _wipe(self._share_seed)
            self._share_seed = None
        return update

    def reveal(self, request: UnmaskRequest) -> SelfMaskReveal:
        """Refuse a direct self-mask reveal; recovery rounds reveal shares.

        Raises:
            DropoutRecoveryError: Always, with ``invalid_state``.
        """

        _fail("invalid_state", "use reveal_shares in a recovery round")

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def reveal_shares(self, request: UnmaskRequest) -> RecoveryShareReveal:
        """Answer one unmask request with exactly the shares it needs.

        Survivors' self-mask shares and dropped members' masking shares are
        released, never both for one member, and only for the first request
        answered; repeating that request returns the same answer.

        Raises:
            DropoutRecoveryError: With ``double_reveal`` when a later request
                would reveal the other seed of a member, ``conflicting_request``
                for any other later request, ``not_a_survivor``,
                ``quorum_not_reached``, ``request_mismatch``,
                ``roster_mismatch``, ``invalid_state`` or ``material_erased``.
        """

        if type(request) is not UnmaskRequest:
            raise TypeError("request must be UnmaskRequest")
        if self._answer is not None:
            previous = self._answered_request
            assert previous is not None
            if request.digest == previous.digest:
                return self._answer
            if set(request.survivors) & set(previous.dropped) or (
                set(request.dropped) & set(previous.survivors)
            ):
                _fail("double_reveal", "request would reveal another seed")
            _fail("conflicting_request", "client already answered a request")
        if self._state is _ClientState.ERASED:
            _fail("material_erased", "masking material was erased")
        if self._state is not _ClientState.MASKED or self._roster is None:
            _fail("invalid_state", "nothing to reveal yet")
        _check_request(request, self._roster, self._parameters)
        if self.participant_id not in request.survivors:
            _fail("not_a_survivor", "client is not in the survivor set")
        answer = RecoveryShareReveal(
            request_digest=request.digest,
            participant_id=self.participant_id,
            self_mask_shares=tuple(
                (owner, _share_hex(self._held[owner][1])) for owner in request.survivors
            ),
            masking_shares=tuple(
                (owner, _share_hex(self._held[owner][0])) for owner in request.dropped
            ),
        )
        self._held.clear()
        _wipe(self._self_mask)
        self._self_mask = None
        self._answer = answer
        self._answered_request = request
        self._state = _ClientState.REVEALED
        return answer

    def erase(self) -> None:
        """Erase every seed and held share without revealing anything."""

        super().erase()
        _wipe(self._share_seed)
        self._share_seed = None
        self._held.clear()

    def __repr__(self) -> str:
        return f"RecoverableSecureAggregationClient(<{self._state.value}>)"


class DropoutRecoveryCoordinator(SecureAggregationCoordinator):
    """A coordinator that finalizes despite dropouts, within the threshold.

    Phases: collect masking and share keys, close the sharing roster, relay
    encrypted shares, close the masking roster (the members that sent shares
    to every other member), collect masked updates, issue one unmask request,
    collect share reveals from survivors, and finalize from at least
    ``threshold`` of them. It reconstructs only the survivors' self-mask
    seeds and the dropped members' masking seeds, never both for one member.

    Args:
        parameters: The round's parameters. The threshold must exceed half of
            the sharing roster.
    """

    def __init__(self, parameters: SecureAggregationParameters) -> None:
        super().__init__(parameters)
        self._share_keys: dict[str, ShareKeyAdvertisement] = {}
        self._sharing_roster: RecoveryRoster | None = None
        self._relayed: dict[tuple[str, str], EncryptedShare] = {}
        self._share_reveals: dict[str, RecoveryShareReveal] = {}

    @property
    def sharing_roster(self) -> RecoveryRoster:
        """Return the closed sharing roster.

        Raises:
            DropoutRecoveryError: With ``roster_not_closed``.
        """

        if self._sharing_roster is None:
            _fail("roster_not_closed", "sharing roster is not closed yet")
        return self._sharing_roster

    def add_advertisement(
        self, advertisement: MaskingKeyAdvertisement, *, sender: str
    ) -> None:
        """Record a masking key while the sharing roster is open."""

        if self._sharing_roster is not None:
            _fail("roster_closed", "sharing roster is already closed")
        super().add_advertisement(advertisement, sender=sender)

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def add_share_advertisement(
        self, advertisement: ShareKeyAdvertisement, *, sender: str
    ) -> None:
        """Record a share key, sent by authenticated ``sender``.

        Raises:
            DropoutRecoveryError: With ``sender_mismatch``,
                ``parameters_mismatch``, ``duplicate_participant``,
                ``duplicate_key`` or ``roster_closed``.
        """

        if type(advertisement) is not ShareKeyAdvertisement:
            raise TypeError("advertisement must be ShareKeyAdvertisement")
        if self._sharing_roster is not None:
            _fail("roster_closed", "sharing roster is already closed")
        self._require(_CoordinatorState.COLLECTING_KEYS)
        if sender != advertisement.participant_id:
            _fail("sender_mismatch", "sender differs from the participant")
        _check_parameters(advertisement.parameters_digest, self._parameters)
        if advertisement.participant_id in self._share_keys:
            _fail("duplicate_participant", "participant already advertised")
        if any(
            existing.share_key == advertisement.share_key
            for existing in self._share_keys.values()
        ):
            _fail("duplicate_key", "share key already advertised")
        self._share_keys[advertisement.participant_id] = advertisement

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def close_sharing_roster(self) -> RecoveryRoster:
        """Close the sharing roster over members that advertised both keys.

        Raises:
            DropoutRecoveryError: With ``quorum_not_reached`` or
                ``threshold_too_low``.
        """

        self._require(_CoordinatorState.COLLECTING_KEYS)
        if self._sharing_roster is not None:
            return self._sharing_roster
        members = tuple(sorted(set(self._advertisements) & set(self._share_keys)))
        if len(members) < self._parameters.threshold:
            _fail("quorum_not_reached", "fewer members than the threshold")
        _check_recovery_threshold(self._parameters, len(members))
        self._sharing_roster = RecoveryRoster(
            parameters_digest=self._parameters.digest,
            participants=members,
            masking_keys=tuple(
                self._advertisements[member].masking_key for member in members
            ),
            share_keys=tuple(self._share_keys[member].share_key for member in members),
        )
        return self._sharing_roster

    def close_roster(self) -> MaskingRoster:
        """Refuse the plain roster close; recovery rounds close two rosters.

        Raises:
            DropoutRecoveryError: Always, with ``invalid_state``.
        """

        _fail("invalid_state", "use close_sharing_roster and close_masking_roster")

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def add_encrypted_share(self, share: EncryptedShare, *, sender: str) -> None:
        """Accept one encrypted share for relaying.

        Raises:
            DropoutRecoveryError: With ``sender_mismatch``, ``roster_mismatch``,
                ``unknown_participant`` or ``duplicate_message``.
        """

        if type(share) is not EncryptedShare:
            raise TypeError("share must be EncryptedShare")
        self._require(_CoordinatorState.COLLECTING_KEYS)
        roster = self.sharing_roster
        if sender != share.sender:
            _fail("sender_mismatch", "sender differs from the participant")
        _check_parameters(share.parameters_digest, self._parameters)
        if share.roster_digest != roster.digest:
            _fail("roster_mismatch", "share is for another roster")
        roster.index_of(share.sender)
        roster.index_of(share.recipient)
        if (share.sender, share.recipient) in self._relayed:
            _fail("duplicate_message", "share already relayed")
        self._relayed[(share.sender, share.recipient)] = share

    def shares_for(self, recipient: str) -> tuple[EncryptedShare, ...]:
        """Return the encrypted shares addressed to ``recipient``, by sender."""

        return tuple(
            self._relayed[key] for key in sorted(self._relayed) if key[1] == recipient
        )

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def close_masking_roster(self) -> MaskingRoster:
        """Close the masking roster over members that shared with every member.

        Shares are relayed to masking-roster members only; members outside it
        are excluded from the round.

        Raises:
            DropoutRecoveryError: With ``quorum_not_reached``.
        """

        self._require(_CoordinatorState.COLLECTING_KEYS)
        roster = self.sharing_roster
        others = set(roster.participants)
        complete = tuple(
            member
            for member in roster.participants
            if all((member, peer) in self._relayed for peer in others if peer != member)
        )
        if len(complete) < self._parameters.threshold:
            _fail("quorum_not_reached", "fewer complete sharers than the threshold")
        for member in list(self._advertisements):
            if member not in complete:
                del self._advertisements[member]
        return super().close_roster()

    def add_reveal(self, reveal: SelfMaskReveal, *, sender: str) -> None:
        """Refuse direct self-mask reveals; recovery rounds reveal shares.

        Raises:
            DropoutRecoveryError: Always, with ``invalid_state``.
        """

        _fail("invalid_state", "use add_share_reveal in a recovery round")

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def add_share_reveal(self, reveal: RecoveryShareReveal, *, sender: str) -> None:
        """Record a survivor's share reveal for the issued request.

        Raises:
            DropoutRecoveryError: With ``sender_mismatch``,
                ``request_mismatch``, ``not_a_survivor``,
                ``duplicate_message`` or ``invalid_share``.
        """

        if type(reveal) is not RecoveryShareReveal:
            raise TypeError("reveal must be RecoveryShareReveal")
        self._require(_CoordinatorState.UNMASKING)
        request = self._request
        assert request is not None
        if sender != reveal.participant_id:
            _fail("sender_mismatch", "sender differs from the participant")
        if reveal.request_digest != request.digest:
            _fail("request_mismatch", "reveal answers another request")
        if reveal.participant_id not in request.survivors:
            _fail("not_a_survivor", "participant is not a survivor")
        if reveal.participant_id in self._share_reveals:
            _fail("duplicate_message", "participant already revealed")
        if tuple(owner for owner, _ in reveal.self_mask_shares) != request.survivors:
            _fail("invalid_share", "self-mask shares do not match the survivors")
        if tuple(owner for owner, _ in reveal.masking_shares) != request.dropped:
            _fail("invalid_share", "masking shares do not match the dropped")
        self._share_reveals[reveal.participant_id] = reveal

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def finalize(self) -> SecureAggregate:
        """Reconstruct the needed seeds and reveal only the aggregate.

        Raises:
            DropoutRecoveryError: With ``insufficient_shares`` while fewer
                than ``threshold`` survivors answered (the round stays open),
                or ``recovery_mismatch`` for inconsistent shares or seeds, in
                which case the round is aborted and nothing is revealed.
        """

        self._require(_CoordinatorState.UNMASKING)
        request = self._request
        assert request is not None
        threshold = self._parameters.threshold
        if len(self._share_reveals) < threshold:
            _fail("insufficient_shares", "fewer share reveals than the threshold")
        sharing = self.sharing_roster
        x_of = {
            participant: sharing.index_of(participant)
            for participant in self._share_reveals
        }
        try:
            self_mask_seeds = {
                owner: reconstruct_secret(
                    {
                        x_of[holder]: _share_int(dict(reveal.self_mask_shares)[owner])
                        for holder, reveal in self._share_reveals.items()
                    },
                    threshold=threshold,
                )
                for owner in request.survivors
            }
            masking_seeds = {
                owner: reconstruct_secret(
                    {
                        x_of[holder]: _share_int(dict(reveal.masking_shares)[owner])
                        for holder, reveal in self._share_reveals.items()
                    },
                    threshold=threshold,
                )
                for owner in request.dropped
            }
            for owner, seed in self_mask_seeds.items():
                if not hmac.compare_digest(
                    _self_mask_commitment(seed, owner, self._parameters),
                    self._updates[owner].self_mask_commitment,
                ):
                    _fail("recovery_mismatch", "reconstructed seed does not match")
            self._seeds = self_mask_seeds
            return self._finalize(masking_seeds)
        except SecureAggregationError as error:
            if error.code in {"recovery_mismatch", "reveal_mismatch"}:
                self.abort()
                raise DropoutRecoveryError(
                    "recovery_mismatch", "recovery failed; round aborted"
                ) from None
            raise

    def _erase(self) -> None:
        super()._erase()
        self._relayed.clear()
        self._share_reveals.clear()

    def __repr__(self) -> str:
        return f"DropoutRecoveryCoordinator(<{self._state.value}>)"


__all__ = [
    "DROPOUT_RECOVERY_ERROR_CODES",
    "ENCRYPTED_SHARE_SCHEMA_VERSION",
    "RECOVERY_ROSTER_SCHEMA_VERSION",
    "RECOVERY_SHARE_REVEAL_SCHEMA_VERSION",
    "SHAMIR_PRIME",
    "SHARE_KEY_ADVERTISEMENT_SCHEMA_VERSION",
    "DropoutRecoveryCoordinator",
    "DropoutRecoveryError",
    "EncryptedShare",
    "RecoverableSecureAggregationClient",
    "RecoveryRoster",
    "RecoveryShareReveal",
    "ShareKeyAdvertisement",
    "reconstruct_secret",
    "split_secret",
]

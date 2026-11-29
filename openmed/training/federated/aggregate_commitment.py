"""Merkle commitments and value-free receipts for federated aggregates.

The coordinator commits to the masked updates it accepted for one secure
aggregate: each accepted update becomes a leaf holding a blinded participant
key and the update's canonical digest, the leaves are sorted by key into an
RFC 9162 style Merkle tree, and :class:`AggregateCommitment` binds the tree
root to the round's secure-aggregation parameters, the roster and the
aggregate digest.

A participant checks an :class:`AggregateInclusionReceipt` against the
published commitment to confirm its own update is in the accepted set, or an
:class:`AggregateExclusionReceipt` to confirm it is not (for example after a
dropout). Receipts contain blinded keys, digests, tree positions and hashes
only: no tensor values, no pseudonyms and no site identity. An auditor that
holds every accepted update digest recomputes the whole commitment with
:func:`verify_aggregate_commitment`, which also proves the leaves are sorted,
the property exclusion receipts rely on.

Everything here uses ``hashlib`` only. Every rejection raises
:class:`AggregateCommitmentError` with a stable ``code`` and a value-free
message.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Final, NoReturn

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.secure_shares import (
    MaskedUpdate,
    MaskingRoster,
    SecureAggregate,
    SecureAggregationParameters,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

AGGREGATE_COMMITMENT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.aggregate_commitment.v1"
)
AGGREGATE_INCLUSION_RECEIPT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.aggregate_inclusion_receipt.v1"
)
AGGREGATE_EXCLUSION_RECEIPT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.aggregate_exclusion_receipt.v1"
)
MAX_AGGREGATE_COMMITMENT_LEAVES: Final = 100_000

AGGREGATE_COMMITMENT_ERROR_CODES: Final = frozenset(
    {
        "invalid_commitment",
        "invalid_receipt",
        "invalid_json",
        "unsupported_schema",
        "parameters_mismatch",
        "roster_mismatch",
        "aggregate_mismatch",
        "unknown_participant",
        "duplicate_participant",
        "participant_included",
        "participant_not_included",
        "commitment_mismatch",
        "leaf_mismatch",
        "invalid_proof",
    }
)
"""Closed set of stable rejection codes."""

_COMMITMENT_DOMAIN: Final = b"openmed.training.federated.aggregate_commitment.v1\0"
_KEY_DOMAIN: Final = b"openmed.training.federated.commitment_key.v1\0"
_LEAF_PREFIX: Final = b"openmed.training.federated.merkle_leaf.v1\0\x00"
_NODE_PREFIX: Final = b"openmed.training.federated.merkle_node.v1\0\x01"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_HASH_HEX: Final = re.compile(r"[0-9a-f]{64}\Z")
_PARTICIPANT: Final = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_MAX_PATH: Final = 64
_MAX_JSON_CHARACTERS: Final = 256 * 1024


class AggregateCommitmentError(ValueError, LegacyRootedError):
    """Raised for an invalid commitment or receipt without echoing values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable rejection code from
            :data:`AGGREGATE_COMMITMENT_ERROR_CODES`.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code, str(self)))


def _fail(code: str, message: str) -> NoReturn:
    raise AggregateCommitmentError(code, message)


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _dumps(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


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
    except AggregateCommitmentError:
        raise
    except (ValueError, RecursionError):
        raise AggregateCommitmentError("invalid_json", "invalid JSON") from None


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


def _require_digest(value: object, code: str) -> str:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail(code, "invalid digest reference")
    return value


def _require_hash(value: object, code: str) -> str:
    if type(value) is not str or _HASH_HEX.fullmatch(value) is None:
        _fail(code, "invalid hash encoding")
    return value


def _require_count(value: object, minimum: int, code: str) -> int:
    if (
        type(value) is not int
        or not minimum <= value <= MAX_AGGREGATE_COMMITMENT_LEAVES
    ):
        _fail(code, "count out of range")
    return value


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def blinded_participant_key(participant_id: str, *, roster_digest: str) -> str:
    """Return the leaf key that stands in for a participant in one roster.

    The key is a domain-separated SHA-256 of the roster digest and the
    participant's round pseudonym, as 64 lowercase hex characters.

    Raises:
        AggregateCommitmentError: With ``unknown_participant`` for a malformed
            pseudonym or ``invalid_commitment`` for a malformed digest.
    """

    if (
        type(participant_id) is not str
        or _PARTICIPANT.fullmatch(participant_id) is None
    ):
        _fail("unknown_participant", "invalid participant identifier")
    _require_digest(roster_digest, "invalid_commitment")
    material = (roster_digest + "\0" + participant_id).encode("ascii")
    return hashlib.sha256(_KEY_DOMAIN + material).hexdigest()


def _leaf_hash(key: str, update_digest: str) -> bytes:
    return hashlib.sha256(
        _LEAF_PREFIX + bytes.fromhex(key) + bytes.fromhex(update_digest[7:])
    ).digest()


def _node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_PREFIX + left + right).digest()


def _split(size: int) -> int:
    split = 1
    while split * 2 < size:
        split *= 2
    return split


def _root(leaves: list[bytes]) -> bytes:
    if len(leaves) == 1:
        return leaves[0]
    split = _split(len(leaves))
    return _node_hash(_root(leaves[:split]), _root(leaves[split:]))


def _path(index: int, leaves: list[bytes]) -> list[bytes]:
    if len(leaves) == 1:
        return []
    split = _split(len(leaves))
    if index < split:
        return _path(index, leaves[:split]) + [_root(leaves[split:])]
    return _path(index - split, leaves[split:]) + [_root(leaves[:split])]


def _verify_path(
    index: int, size: int, leaf: bytes, path: Iterable[bytes], root: bytes
) -> bool:
    if not 0 <= index < size:
        return False
    fn, sn, result = index, size - 1, leaf
    for sibling in path:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            result = _node_hash(sibling, result)
            if not fn & 1:
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            result = _node_hash(result, sibling)
        fn >>= 1
        sn >>= 1
    return sn == 0 and hmac.compare_digest(result, root)


_COMMITMENT_FIELDS: Final = frozenset(
    {
        "schema_version",
        "parameters_digest",
        "roster_digest",
        "aggregate_digest",
        "roster_size",
        "accepted_count",
        "merkle_root",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class AggregateCommitment:
    """The published commitment to one aggregate and its accepted updates.

    Args:
        parameters_digest: Digest of the round's secure-aggregation parameters.
        roster_digest: Digest of the masking roster.
        aggregate_digest: :attr:`SecureAggregate.digest` of the revealed sum.
        roster_size: Members on the roster.
        accepted_count: Accepted updates, the Merkle tree size.
        merkle_root: ``sha256:`` root of the sorted Merkle tree.
        schema_version: Exact supported schema identifier.

    Raises:
        AggregateCommitmentError: With ``invalid_commitment`` when malformed.
    """

    parameters_digest: str
    roster_digest: str
    aggregate_digest: str
    roster_size: int
    accepted_count: int
    merkle_root: str
    schema_version: str = AGGREGATE_COMMITMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != AGGREGATE_COMMITMENT_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported commitment schema")
        for value in (
            self.parameters_digest,
            self.roster_digest,
            self.aggregate_digest,
            self.merkle_root,
        ):
            _require_digest(value, "invalid_commitment")
        roster_size = _require_count(self.roster_size, 1, "invalid_commitment")
        accepted = _require_count(self.accepted_count, 1, "invalid_commitment")
        if accepted > roster_size:
            _fail("invalid_commitment", "more accepted updates than members")

    @property
    def excluded_count(self) -> int:
        """Return how many roster members have no accepted update."""

        return self.roster_size - self.accepted_count

    @property
    def digest(self) -> str:
        """Return the domain-separated ``sha256:`` reference of the commitment."""

        return (
            "sha256:"
            + hashlib.sha256(
                _COMMITMENT_DOMAIN + _canonical(self.to_dict())
            ).hexdigest()
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "parameters_digest": self.parameters_digest,
            "roster_digest": self.roster_digest,
            "aggregate_digest": self.aggregate_digest,
            "roster_size": self.roster_size,
            "accepted_count": self.accepted_count,
            "merkle_root": self.merkle_root,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> AggregateCommitment:
        """Parse bounded JSON with exactly the commitment fields."""

        return cls(
            **_require_fields(_loads(payload), _COMMITMENT_FIELDS, "invalid_commitment")
        )


_PROOF_FIELDS: Final = frozenset({"index", "key", "update_digest", "path"})


@dataclass(frozen=True, slots=True, kw_only=True)
class MerkleLeafProof:
    """One leaf of the commitment tree and its audit path.

    Args:
        index: Zero-based leaf position.
        key: Blinded participant key as 64 lowercase hex characters.
        update_digest: ``sha256:`` digest of the accepted masked update.
        path: Sibling hashes from the leaf up, as lowercase hex.
    """

    index: int
    key: str
    update_digest: str
    path: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.index) is not int or not 0 <= self.index < (
            MAX_AGGREGATE_COMMITMENT_LEAVES
        ):
            _fail("invalid_receipt", "invalid leaf index")
        _require_hash(self.key, "invalid_receipt")
        _require_digest(self.update_digest, "invalid_receipt")
        if type(self.path) is not tuple or len(self.path) > _MAX_PATH:
            _fail("invalid_receipt", "invalid audit path")
        for item in self.path:
            _require_hash(item, "invalid_receipt")

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping."""

        return {
            "index": self.index,
            "key": self.key,
            "update_digest": self.update_digest,
            "path": list(self.path),
        }

    @classmethod
    def from_dict(cls, payload: object) -> MerkleLeafProof:
        """Validate a mapping with exactly the proof fields."""

        data = _require_fields(payload, _PROOF_FIELDS, "invalid_receipt")
        if type(data["path"]) is not list:
            _fail("invalid_receipt", "invalid audit path")
        return cls(
            index=data["index"],
            key=data["key"],
            update_digest=data["update_digest"],
            path=tuple(data["path"]),
        )

    def verify(self, commitment: AggregateCommitment) -> bool:
        """Return whether the leaf and its path reproduce the commitment root."""

        return _verify_path(
            self.index,
            commitment.accepted_count,
            _leaf_hash(self.key, self.update_digest),
            (bytes.fromhex(item) for item in self.path),
            bytes.fromhex(commitment.merkle_root[7:]),
        )


_INCLUSION_FIELDS: Final = frozenset({"schema_version", "commitment_digest", "leaf"})


@dataclass(frozen=True, slots=True, kw_only=True)
class AggregateInclusionReceipt:
    """Proof that one participant's accepted update is in the commitment.

    Args:
        commitment_digest: :attr:`AggregateCommitment.digest` it refers to.
        leaf: The participant's leaf and audit path.
        schema_version: Exact supported schema identifier.
    """

    commitment_digest: str
    leaf: MerkleLeafProof
    schema_version: str = AGGREGATE_INCLUSION_RECEIPT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != AGGREGATE_INCLUSION_RECEIPT_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported receipt schema")
        _require_digest(self.commitment_digest, "invalid_receipt")
        if type(self.leaf) is not MerkleLeafProof:
            _fail("invalid_receipt", "invalid leaf proof")

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "commitment_digest": self.commitment_digest,
            "leaf": self.leaf.to_dict(),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> AggregateInclusionReceipt:
        """Parse bounded JSON with exactly the receipt fields."""

        data = _require_fields(_loads(payload), _INCLUSION_FIELDS, "invalid_receipt")
        return cls(
            schema_version=data["schema_version"],
            commitment_digest=data["commitment_digest"],
            leaf=MerkleLeafProof.from_dict(data["leaf"]),
        )


_EXCLUSION_FIELDS: Final = frozenset(
    {"schema_version", "commitment_digest", "key", "left", "right"}
)


@dataclass(frozen=True, slots=True, kw_only=True)
class AggregateExclusionReceipt:
    """Proof that a participant has no accepted update in the commitment.

    The leaves are sorted by blinded key, so the two adjacent leaves around
    the participant's key, or the one leaf at the edge of the tree, prove
    that no leaf carries that key.

    Args:
        commitment_digest: :attr:`AggregateCommitment.digest` it refers to.
        key: The participant's blinded key.
        left: Adjacent leaf with the next smaller key, if any.
        right: Adjacent leaf with the next larger key, if any.
        schema_version: Exact supported schema identifier.
    """

    commitment_digest: str
    key: str
    left: MerkleLeafProof | None
    right: MerkleLeafProof | None
    schema_version: str = AGGREGATE_EXCLUSION_RECEIPT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != AGGREGATE_EXCLUSION_RECEIPT_SCHEMA_VERSION:
            _fail("unsupported_schema", "unsupported receipt schema")
        _require_digest(self.commitment_digest, "invalid_receipt")
        _require_hash(self.key, "invalid_receipt")
        if self.left is None and self.right is None:
            _fail("invalid_receipt", "an exclusion receipt needs a neighbour")
        for neighbour in (self.left, self.right):
            if neighbour is not None and type(neighbour) is not MerkleLeafProof:
                _fail("invalid_receipt", "invalid neighbour proof")

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned mapping."""

        return {
            "schema_version": self.schema_version,
            "commitment_digest": self.commitment_digest,
            "key": self.key,
            "left": None if self.left is None else self.left.to_dict(),
            "right": None if self.right is None else self.right.to_dict(),
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return _dumps(self.to_dict())

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def from_json(cls, payload: str) -> AggregateExclusionReceipt:
        """Parse bounded JSON with exactly the receipt fields."""

        data = _require_fields(_loads(payload), _EXCLUSION_FIELDS, "invalid_receipt")
        return cls(
            schema_version=data["schema_version"],
            commitment_digest=data["commitment_digest"],
            key=data["key"],
            left=None
            if data["left"] is None
            else MerkleLeafProof.from_dict(data["left"]),
            right=None
            if data["right"] is None
            else MerkleLeafProof.from_dict(data["right"]),
        )


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def accepted_update_digests(updates: Iterable[MaskedUpdate]) -> dict[str, str]:
    """Map each accepted masked update's participant to its digest.

    Capture this from the coordinator before it finalizes and erases the
    updates.

    Raises:
        AggregateCommitmentError: With ``duplicate_participant``.
    """

    digests: dict[str, str] = {}
    for update in updates:
        if type(update) is not MaskedUpdate:
            raise TypeError("updates must hold MaskedUpdate values")
        if update.participant_id in digests:
            _fail("duplicate_participant", "participant listed twice")
        digests[update.participant_id] = update.digest
    return digests


class AggregateCommitmentTree:
    """The coordinator-side Merkle tree behind one :class:`AggregateCommitment`.

    Build it with :meth:`build` once the aggregate is revealed. It keeps only
    blinded keys and update digests, and issues receipts for any roster
    member.
    """

    __slots__ = ("_commitment", "_keys", "_leaves", "_records", "_roster_digest")

    def __init__(
        self,
        commitment: AggregateCommitment,
        records: list[tuple[str, str]],
        roster_digest: str,
    ) -> None:
        self._commitment = commitment
        self._records = records
        self._keys = [key for key, _ in records]
        self._leaves = [_leaf_hash(key, digest) for key, digest in records]
        self._roster_digest = roster_digest

    @classmethod
    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def build(
        cls,
        *,
        parameters: SecureAggregationParameters,
        roster: MaskingRoster,
        accepted: Mapping[str, str],
        aggregate: SecureAggregate,
    ) -> AggregateCommitmentTree:
        """Commit to the accepted update digests behind ``aggregate``.

        Args:
            parameters: The round's parameters.
            roster: The masking roster.
            accepted: Participant pseudonym to masked-update digest, for
                exactly the aggregate's survivors.
            aggregate: The revealed aggregate.

        Raises:
            AggregateCommitmentError: With ``parameters_mismatch``,
                ``roster_mismatch``, ``aggregate_mismatch``,
                ``unknown_participant`` or ``invalid_commitment``.
        """

        if type(parameters) is not SecureAggregationParameters:
            raise TypeError("parameters must be SecureAggregationParameters")
        if type(roster) is not MaskingRoster:
            raise TypeError("roster must be MaskingRoster")
        if type(aggregate) is not SecureAggregate:
            raise TypeError("aggregate must be SecureAggregate")
        if not (
            hmac.compare_digest(roster.parameters_digest, parameters.digest)
            and hmac.compare_digest(aggregate.parameters_digest, parameters.digest)
        ):
            _fail("parameters_mismatch", "records use other parameters")
        if aggregate.roster_digest != roster.digest:
            _fail("roster_mismatch", "aggregate is for another roster")
        if not isinstance(accepted, Mapping):
            raise TypeError("accepted must be a mapping")
        members = set(roster.participants)
        if any(participant not in members for participant in accepted):
            _fail("unknown_participant", "accepted update from a non-member")
        if tuple(sorted(accepted)) != aggregate.survivors:
            _fail("aggregate_mismatch", "accepted updates differ from the survivors")
        roster_digest = roster.digest
        records = sorted(
            (
                blinded_participant_key(participant, roster_digest=roster_digest),
                _require_digest(digest, "invalid_commitment"),
            )
            for participant, digest in accepted.items()
        )
        root = _root([_leaf_hash(key, digest) for key, digest in records])
        commitment = AggregateCommitment(
            parameters_digest=parameters.digest,
            roster_digest=roster_digest,
            aggregate_digest=aggregate.digest,
            roster_size=len(roster.participants),
            accepted_count=len(records),
            merkle_root="sha256:" + root.hex(),
        )
        return cls(commitment, records, roster_digest)

    @property
    def commitment(self) -> AggregateCommitment:
        """Return the commitment to publish."""

        return self._commitment

    def _proof(self, index: int) -> MerkleLeafProof:
        key, digest = self._records[index]
        return MerkleLeafProof(
            index=index,
            key=key,
            update_digest=digest,
            path=tuple(item.hex() for item in _path(index, self._leaves)),
        )

    def inclusion_receipt(self, participant_id: str) -> AggregateInclusionReceipt:
        """Return the inclusion receipt for an accepted participant.

        Raises:
            AggregateCommitmentError: With ``participant_not_included``.
        """

        key = blinded_participant_key(participant_id, roster_digest=self._roster_digest)
        if key not in self._keys:
            _fail("participant_not_included", "participant has no accepted update")
        return AggregateInclusionReceipt(
            commitment_digest=self._commitment.digest,
            leaf=self._proof(self._keys.index(key)),
        )

    def exclusion_receipt(self, participant_id: str) -> AggregateExclusionReceipt:
        """Return the exclusion receipt for a participant without an update.

        Raises:
            AggregateCommitmentError: With ``participant_included``.
        """

        key = blinded_participant_key(participant_id, roster_digest=self._roster_digest)
        if key in self._keys:
            _fail("participant_included", "participant has an accepted update")
        position = sum(1 for existing in self._keys if existing < key)
        return AggregateExclusionReceipt(
            commitment_digest=self._commitment.digest,
            key=key,
            left=self._proof(position - 1) if position > 0 else None,
            right=self._proof(position) if position < len(self._keys) else None,
        )


def _check_commitment(commitment: object, receipt_digest: str) -> AggregateCommitment:
    if type(commitment) is not AggregateCommitment:
        raise TypeError("commitment must be AggregateCommitment")
    if not hmac.compare_digest(receipt_digest, commitment.digest):
        _fail("commitment_mismatch", "receipt refers to another commitment")
    return commitment


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def verify_inclusion_receipt(
    receipt: AggregateInclusionReceipt,
    *,
    commitment: AggregateCommitment,
    participant_id: str,
    update_digest: str,
) -> None:
    """Check that ``update_digest`` is a participant's accepted leaf.

    Args:
        receipt: Receipt from the coordinator.
        commitment: The published commitment.
        participant_id: The verifying participant's own pseudonym.
        update_digest: Digest of the masked update the participant sent.

    Raises:
        AggregateCommitmentError: With ``commitment_mismatch``,
            ``leaf_mismatch`` or ``invalid_proof``.
    """

    if type(receipt) is not AggregateInclusionReceipt:
        raise TypeError("receipt must be AggregateInclusionReceipt")
    commitment = _check_commitment(commitment, receipt.commitment_digest)
    key = blinded_participant_key(
        participant_id, roster_digest=commitment.roster_digest
    )
    leaf = receipt.leaf
    if leaf.key != key or not hmac.compare_digest(leaf.update_digest, update_digest):
        _fail("leaf_mismatch", "receipt is for another leaf")
    if not leaf.verify(commitment):
        _fail("invalid_proof", "audit path does not reproduce the root")


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def verify_exclusion_receipt(
    receipt: AggregateExclusionReceipt,
    *,
    commitment: AggregateCommitment,
    participant_id: str,
) -> None:
    """Check that a participant has no leaf in the commitment.

    Relies on the leaves being sorted by key, which
    :func:`verify_aggregate_commitment` proves for an auditor.

    Raises:
        AggregateCommitmentError: With ``commitment_mismatch``,
            ``leaf_mismatch`` or ``invalid_proof``.
    """

    if type(receipt) is not AggregateExclusionReceipt:
        raise TypeError("receipt must be AggregateExclusionReceipt")
    commitment = _check_commitment(commitment, receipt.commitment_digest)
    key = blinded_participant_key(
        participant_id, roster_digest=commitment.roster_digest
    )
    if receipt.key != key:
        _fail("leaf_mismatch", "receipt is for another participant")
    left, right = receipt.left, receipt.right
    size = commitment.accepted_count
    for neighbour in (left, right):
        if neighbour is not None and not neighbour.verify(commitment):
            _fail("invalid_proof", "audit path does not reproduce the root")
    if left is not None and not left.key < key:
        _fail("invalid_proof", "left neighbour does not precede the key")
    if right is not None and not key < right.key:
        _fail("invalid_proof", "right neighbour does not follow the key")
    if left is None:
        adjacent = right is not None and right.index == 0
    elif right is None:
        adjacent = left.index == size - 1
    else:
        adjacent = right.index == left.index + 1
    if not adjacent:
        _fail("invalid_proof", "neighbours are not adjacent")


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
def verify_aggregate_commitment(
    commitment: AggregateCommitment,
    *,
    parameters: SecureAggregationParameters,
    roster: MaskingRoster,
    accepted: Mapping[str, str],
    aggregate: SecureAggregate,
) -> None:
    """Recompute a commitment from every accepted update digest.

    An auditor with the parameters, the roster, the accepted update digests
    and the aggregate checks that the published commitment binds exactly
    those, with sorted leaves.

    Raises:
        AggregateCommitmentError: With ``commitment_mismatch`` or any
            :meth:`AggregateCommitmentTree.build` code.
    """

    if type(commitment) is not AggregateCommitment:
        raise TypeError("commitment must be AggregateCommitment")
    rebuilt = AggregateCommitmentTree.build(
        parameters=parameters, roster=roster, accepted=accepted, aggregate=aggregate
    ).commitment
    if not hmac.compare_digest(rebuilt.digest, commitment.digest):
        _fail("commitment_mismatch", "commitment does not match the records")


__all__ = [
    "AGGREGATE_COMMITMENT_ERROR_CODES",
    "AGGREGATE_COMMITMENT_SCHEMA_VERSION",
    "AGGREGATE_EXCLUSION_RECEIPT_SCHEMA_VERSION",
    "AGGREGATE_INCLUSION_RECEIPT_SCHEMA_VERSION",
    "MAX_AGGREGATE_COMMITMENT_LEAVES",
    "AggregateCommitment",
    "AggregateCommitmentError",
    "AggregateCommitmentTree",
    "AggregateExclusionReceipt",
    "AggregateInclusionReceipt",
    "MerkleLeafProof",
    "accepted_update_digests",
    "blinded_participant_key",
    "verify_aggregate_commitment",
    "verify_exclusion_receipt",
    "verify_inclusion_receipt",
]

"""Encrypted local checkpoints that resume only the exact training attempt.

A site that is interrupted during local federated training can resume from
its last checkpoint instead of starting over. The private state that makes
this possible (adapter weights in progress, optimizer moments, training RNG)
never leaves the site: it is sealed by an injected
:class:`FederatedCheckpointCipher`, kept by an injected
:class:`FederatedCheckpointStore`, and never enters the outbound update.

Every checkpoint is bound to the base model, the round manifest, the
data-use policy, the local dataset snapshot, the optimizer and training plan,
the privacy accountant and the private seed. The binding sits in a
digest-only header that the cipher authenticates, so a checkpoint from an
incompatible round, model, policy, dataset, plan or accountant is refused
with a specific code and is never restored.

Release attempts are tracked for differential privacy. Before noise is
drawn for an update, the checkpoint records a pending release and the
:class:`FederatedPrivacyAccountant` is charged. A resumed attempt that finds
a pending release cannot know whether that update left the site, so it
either aborts or, when configured to, charges the pending release
conservatively and releases again under a new index with fresh noise.
Noise randomness is never checkpointed.

The checkpoint never stores example text: the trainer records step counts
and the backend's opaque state only.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Final, Protocol

from openmed.training.federated.capabilities import FederatedTrainingBackend
from openmed.training.federated.local_trainer import (
    FederatedAdapterTrainingSession,
    FederatedLocalTrainingPlan,
    FederatedUpdateTransformContext,
    _fail,
    _guarded,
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

FEDERATED_LOCAL_CHECKPOINT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.local_checkpoint.v1"
)
MAX_FEDERATED_CHECKPOINT_HEADER_BYTES: Final = 64 * 1024

_MAGIC: Final = b"OMFLCKP1"
_OPTIMIZER_DOMAIN: Final = b"openmed.training.federated.local_checkpoint.optimizer.v1\0"
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_ATTEMPT_REF: Final = re.compile(r"[0-9a-f]{64}\Z")
_COMMITMENT: Final = re.compile(r"[0-9a-f]{64}\Z")
_SLOT: Final = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_HEADER_FIELDS: Final = frozenset(
    {
        "schema_version",
        "model_digest",
        "round_manifest_digest",
        "data_policy_digest",
        "dataset_digest",
        "optimizer_digest",
        "accountant_identity",
    }
)
_STATE_FIELDS: Final = frozenset(
    {
        "schema_version",
        "attempt_ref",
        "seed_commitment",
        "phase",
        "completed_steps",
        "release_index",
    }
)
_BINDING_CHECKS: Final = (
    ("model_digest", "checkpoint_model_mismatch"),
    ("round_manifest_digest", "checkpoint_round_mismatch"),
    ("data_policy_digest", "checkpoint_policy_mismatch"),
    ("dataset_digest", "checkpoint_dataset_mismatch"),
    ("optimizer_digest", "checkpoint_optimizer_mismatch"),
    ("accountant_identity", "checkpoint_accountant_mismatch"),
)
_AES_KEY_SIZES: Final = frozenset({16, 24, 32})
_AES_NONCE_BYTES: Final = 12
_AES_TAG_BYTES: Final = 16


class FederatedCheckpointPhase(str, Enum):
    """Where an attempt stood when its checkpoint was written."""

    TRAINING = "training"
    RELEASE_PENDING = "release_pending"

    def __str__(self) -> str:
        return self.value


class FederatedUnknownExpenditurePolicy(str, Enum):
    """What a resumed attempt does when a noised release may have left."""

    ABORT = "abort"
    ACCOUNT_CONSERVATIVELY = "account_conservatively"

    def __str__(self) -> str:
        return self.value


class FederatedCheckpointCipher(Protocol):
    """Authenticated encryption with associated data, holding its own key.

    :class:`AesGcmCheckpointCipher` is the reference implementation. A site
    may inject one backed by a platform keystore instead.
    """

    def seal(self, plaintext: bytes, *, associated_data: bytes) -> bytes:
        """Encrypt and authenticate ``plaintext`` bound to ``associated_data``."""

    def open(self, ciphertext: bytes, *, associated_data: bytes) -> bytes:
        """Return the plaintext, or raise if authentication fails."""


class FederatedCheckpointStore(Protocol):
    """Local storage for sealed checkpoints, addressed by an opaque slot."""

    def load(self, slot: str) -> bytes | None:
        """Return the stored checkpoint, or ``None`` when the slot is empty."""

    def save(self, slot: str, payload: bytes) -> None:
        """Replace the slot's checkpoint atomically."""

    def discard(self, slot: str) -> None:
        """Remove the slot's checkpoint if present."""


class FederatedPrivacyAccountant(Protocol):
    """Privacy ledger charged before any noised update is released.

    The Renyi accountant (#2826) supplies the real implementation.
    """

    @property
    def identity(self) -> str:
        """Return a ``sha256:`` reference for the accountant and its ledger."""

    def charge_release(
        self,
        attempt_ref: str,
        *,
        release_index: int,
        context: FederatedUpdateTransformContext,
    ) -> None:
        """Charge one release before its noise is drawn, or raise to refuse.

        Charging the same ``attempt_ref`` and ``release_index`` twice must
        count once, because a resumed attempt re-charges a pending release.
        """


class FederatedResumableTrainingSession(FederatedAdapterTrainingSession, Protocol):
    """A training session whose private state can be checkpointed locally."""

    @property
    def completed_steps(self) -> int:
        """Return the optimizer steps this session's state reflects."""

    def export_private_state(self) -> bytes:
        """Return opaque optimizer, adapter and RNG state with no example data."""

    def restore_private_state(self, state: bytes) -> None:
        """Restore state previously returned by :meth:`export_private_state`."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedCheckpointBinding:
    """Digest-only identities a checkpoint is bound to.

    Attributes:
        model_digest: Base-model digest.
        round_manifest_digest: Round manifest digest.
        data_policy_digest: Digest of the training-use policy in force.
        dataset_digest: Digest of the local dataset snapshot.
        optimizer_digest: Digest of the optimizer settings, LoRA shape,
            backend kind and planned schedule, without the seed.
        accountant_identity: Accountant identity, or ``None`` without one.
        schema_version: Checkpoint schema identifier.
    """

    model_digest: str
    round_manifest_digest: str
    data_policy_digest: str
    dataset_digest: str
    optimizer_digest: str
    accountant_identity: str | None
    schema_version: str = FEDERATED_LOCAL_CHECKPOINT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh mapping of the binding."""

        return {
            "schema_version": self.schema_version,
            "model_digest": self.model_digest,
            "round_manifest_digest": self.round_manifest_digest,
            "data_policy_digest": self.data_policy_digest,
            "dataset_digest": self.dataset_digest,
            "optimizer_digest": self.optimizer_digest,
            "accountant_identity": self.accountant_identity,
        }

    def canonical_bytes(self) -> bytes:
        """Return the compact, sorted JSON header the cipher authenticates."""

        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )


class AesGcmCheckpointCipher:
    """AES-GCM checkpoint cipher from the ``cryptography`` package.

    ``cryptography`` is imported on first use, so the module works without
    it until a checkpoint is sealed. Every seal uses a fresh random 96-bit
    nonce. The key is never included in ``repr``.

    Args:
        key: 16, 24 or 32 secret bytes from the site's key provider.

    Raises:
        ValueError: If the key has the wrong type or length.
    """

    __slots__ = ("_key",)

    def __init__(self, key: bytes) -> None:
        if type(key) is not bytes or len(key) not in _AES_KEY_SIZES:
            raise ValueError("checkpoint key must be 16, 24 or 32 bytes")
        self._key = key

    def __repr__(self) -> str:
        return "AesGcmCheckpointCipher(key=<redacted>)"

    def seal(self, plaintext: bytes, *, associated_data: bytes) -> bytes:
        """Return ``nonce || ciphertext || tag``."""

        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        nonce = secrets.token_bytes(_AES_NONCE_BYTES)
        return nonce + AESGCM(self._key).encrypt(nonce, plaintext, associated_data)

    def open(self, ciphertext: bytes, *, associated_data: bytes) -> bytes:
        """Return the plaintext; raise ``ValueError`` if it does not verify."""

        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        if type(ciphertext) is not bytes or len(ciphertext) < (
            _AES_NONCE_BYTES + _AES_TAG_BYTES
        ):
            raise ValueError("checkpoint ciphertext is malformed")
        nonce, body = ciphertext[:_AES_NONCE_BYTES], ciphertext[_AES_NONCE_BYTES:]
        try:
            return AESGCM(self._key).decrypt(nonce, body, associated_data)
        except InvalidTag:
            pass
        raise ValueError("checkpoint ciphertext does not verify")


class LocalDirectoryCheckpointStore:
    """Checkpoint store in one local directory, written atomically.

    Each slot is one ``<slot>.ckpt`` file with owner-only permissions. A save
    writes a temporary file, flushes it to disk and renames it over the old
    checkpoint, so an interrupted save leaves the previous checkpoint intact.

    Args:
        directory: Local directory; created with owner-only permissions if
            missing.
    """

    __slots__ = ("_directory",)

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self._directory = Path(directory)

    def __repr__(self) -> str:
        return "LocalDirectoryCheckpointStore(<local directory>)"

    def load(self, slot: str) -> bytes | None:
        """Return the slot's checkpoint bytes, or ``None``."""

        try:
            return self._path(slot).read_bytes()
        except FileNotFoundError:
            return None

    def save(self, slot: str, payload: bytes) -> None:
        """Atomically replace the slot's checkpoint."""

        if type(payload) is not bytes:
            raise TypeError("checkpoint payload must be bytes")
        target = self._path(slot)
        self._directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self._directory / f".{slot}.{secrets.token_hex(8)}.tmp"
        descriptor = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        _fsync_directory(self._directory)

    def discard(self, slot: str) -> None:
        """Remove the slot's checkpoint if present."""

        self._path(slot).unlink(missing_ok=True)
        if self._directory.is_dir():
            _fsync_directory(self._directory)

    def _path(self, slot: str) -> Path:
        _require_slot(slot)
        return self._directory / f"{slot}.ckpt"


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class FederatedTrainingCheckpointer:
    """Checkpoint policy for resumable local federated training.

    Pass it to
    :class:`~openmed.training.federated.local_trainer.FederatedLocalAdapterTrainer`.
    The trainer resumes a compatible checkpoint in :attr:`slot`, refuses an
    incompatible one, and saves after every ``checkpoint_every_steps`` steps
    and before each release. Call :meth:`discard` once the update has been
    submitted, or to abandon an attempt deliberately.

    Args:
        store: Local checkpoint store.
        cipher: Authenticated cipher holding the checkpoint key.
        data_policy_digest: ``sha256:`` reference of the training-use policy
            in force for this site.
        dataset_digest: ``sha256:`` reference of the local dataset snapshot.
            It never leaves the site.
        accountant: Privacy accountant; required when the round adds noise.
        slot: Store slot, lower-case letters, digits, ``_`` and ``-``.
        checkpoint_every_steps: Steps between progress checkpoints.
        unknown_expenditure: What to do when a resumed attempt finds a
            pending noised release.

    Raises:
        FederatedLocalTrainingError: With ``invalid_checkpointer``.
    """

    def __init__(
        self,
        *,
        store: FederatedCheckpointStore,
        cipher: FederatedCheckpointCipher,
        data_policy_digest: str,
        dataset_digest: str,
        accountant: FederatedPrivacyAccountant | None = None,
        slot: str = "default",
        checkpoint_every_steps: int = 1,
        unknown_expenditure: FederatedUnknownExpenditurePolicy = (
            FederatedUnknownExpenditurePolicy.ABORT
        ),
    ) -> None:
        if not all(
            callable(getattr(store, name, None)) for name in ("load", "save", "discard")
        ):
            _fail("invalid_checkpointer", "store does not implement the protocol")
        if not all(callable(getattr(cipher, name, None)) for name in ("seal", "open")):
            _fail("invalid_checkpointer", "cipher does not implement the protocol")
        if accountant is not None and not callable(
            getattr(accountant, "charge_release", None)
        ):
            _fail("invalid_checkpointer", "accountant does not implement the protocol")
        for value in (data_policy_digest, dataset_digest):
            if type(value) is not str or _DIGEST.fullmatch(value) is None:
                _fail("invalid_checkpointer", "invalid checkpoint binding digest")
        if type(slot) is not str or _SLOT.fullmatch(slot) is None:
            _fail("invalid_checkpointer", "invalid checkpoint slot")
        if type(checkpoint_every_steps) is not int or checkpoint_every_steps < 1:
            _fail("invalid_checkpointer", "invalid checkpoint interval")
        if type(unknown_expenditure) is not FederatedUnknownExpenditurePolicy:
            _fail("invalid_checkpointer", "invalid unknown-expenditure policy")
        self._store = store
        self._cipher = cipher
        self._data_policy_digest = data_policy_digest
        self._dataset_digest = dataset_digest
        self._accountant = accountant
        self._slot = slot
        self._every = checkpoint_every_steps
        self._unknown_expenditure = unknown_expenditure

    def __repr__(self) -> str:
        return f"FederatedTrainingCheckpointer(slot={self._slot!r})"

    @property
    def slot(self) -> str:
        """Return the store slot this checkpointer uses."""

        return self._slot

    def discard(self) -> None:
        """Remove the slot's checkpoint.

        Raises:
            FederatedLocalTrainingError: With ``checkpoint_store_failed``.
        """

        _guarded(lambda: self._store.discard(self._slot), "checkpoint_store_failed")

    def open_attempt(
        self,
        *,
        plan: FederatedLocalTrainingPlan,
        backend_kind: FederatedTrainingBackend,
        seed_commitment: str,
        uses_noise: bool,
    ) -> FederatedTrainingAttempt:
        """Resume the compatible attempt in the slot or start a fresh one.

        The trainer calls this after the round contract is verified and
        before it opens a training session.

        Args:
            plan: The verified training plan.
            backend_kind: Backend kind that will run.
            seed_commitment: Keyed commitment to the private training seed.
            uses_noise: Whether the round adds differential-privacy noise.

        Raises:
            FederatedLocalTrainingError: With ``missing_privacy_accountant``,
                a ``checkpoint_*_mismatch`` code, ``checkpoint_unreadable``,
                ``checkpoint_store_failed`` or ``privacy_expenditure_unknown``.
        """

        if uses_noise and self._accountant is None:
            _fail("missing_privacy_accountant", "a noised round needs an accountant")
        accountant_identity = None
        if self._accountant is not None:
            accountant_identity = _guarded(
                lambda: self._accountant.identity, "invalid_checkpointer"
            )
            if (
                type(accountant_identity) is not str
                or _DIGEST.fullmatch(accountant_identity) is None
            ):
                _fail("invalid_checkpointer", "invalid accountant identity")
        binding = FederatedCheckpointBinding(
            model_digest=plan.model_digest,
            round_manifest_digest=plan.round_manifest_digest,
            data_policy_digest=self._data_policy_digest,
            dataset_digest=self._dataset_digest,
            optimizer_digest=_optimizer_digest(plan, backend_kind),
            accountant_identity=accountant_identity,
        )
        attempt = FederatedTrainingAttempt(
            checkpointer=self,
            binding=binding,
            seed_commitment=seed_commitment,
            planned_steps=plan.planned_steps,
            uses_noise=uses_noise,
        )
        stored = _guarded(
            lambda: self._store.load(self._slot), "checkpoint_store_failed"
        )
        if stored is None:
            return attempt
        state, session_state = self._read(stored, binding, plan.planned_steps)
        if not hmac.compare_digest(state["seed_commitment"], seed_commitment):
            _fail("checkpoint_seed_mismatch", "checkpoint seed does not match")
        pending = state["release_index"]
        if (
            pending is not None
            and uses_noise
            and self._unknown_expenditure is FederatedUnknownExpenditurePolicy.ABORT
        ):
            _fail(
                "privacy_expenditure_unknown",
                "a pending noised release may have left the site",
            )
        attempt._resume(
            attempt_ref=state["attempt_ref"],
            completed_steps=state["completed_steps"],
            session_state=session_state,
            pending_release_index=pending,
        )
        return attempt

    def _read(
        self, stored: object, binding: FederatedCheckpointBinding, planned_steps: int
    ) -> tuple[dict[str, Any], bytes]:
        header = _split_envelope(stored)
        if header is None:
            _fail("checkpoint_unreadable", "the checkpoint could not be read")
        header_bytes, sealed = header
        recorded = _parse_json(header_bytes, _HEADER_FIELDS)
        expected = binding.to_dict()
        if recorded["schema_version"] != expected["schema_version"]:
            _fail("checkpoint_unreadable", "the checkpoint could not be read")
        for name, code in _BINDING_CHECKS:
            if recorded[name] != expected[name]:
                _fail(code, "the checkpoint belongs to a different attempt")
        plaintext = _guarded(
            lambda: self._cipher.open(
                sealed, associated_data=_MAGIC + binding.canonical_bytes()
            ),
            "checkpoint_unreadable",
        )
        if type(plaintext) is not bytes or len(plaintext) < 4:
            _fail("checkpoint_unreadable", "the checkpoint could not be read")
        size = int.from_bytes(plaintext[:4], "big")
        if size > MAX_FEDERATED_CHECKPOINT_HEADER_BYTES or 4 + size > len(plaintext):
            _fail("checkpoint_unreadable", "the checkpoint could not be read")
        state = _parse_json(plaintext[4 : 4 + size], _STATE_FIELDS)
        completed = state["completed_steps"]
        pending = state["release_index"]
        if (
            state["schema_version"] != FEDERATED_LOCAL_CHECKPOINT_SCHEMA_VERSION
            or type(state["attempt_ref"]) is not str
            or _ATTEMPT_REF.fullmatch(state["attempt_ref"]) is None
            or type(state["seed_commitment"]) is not str
            or _COMMITMENT.fullmatch(state["seed_commitment"]) is None
            or state["phase"] not in {item.value for item in FederatedCheckpointPhase}
            or (pending is None) != (state["phase"] == "training")
            or (pending is not None and (type(pending) is not int or pending < 0))
        ):
            _fail("checkpoint_unreadable", "the checkpoint could not be read")
        if type(completed) is not int or not 0 <= completed <= planned_steps:
            _fail("checkpoint_step_mismatch", "checkpoint steps do not fit the plan")
        if pending is not None and completed != planned_steps:
            _fail("checkpoint_step_mismatch", "checkpoint steps do not fit the plan")
        return state, plaintext[4 + size :]

    def _write(
        self,
        binding: FederatedCheckpointBinding,
        state: dict[str, Any],
        session_state: bytes,
    ) -> None:
        header = binding.canonical_bytes()
        body = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("ascii")
        plaintext = len(body).to_bytes(4, "big") + body + session_state
        sealed = _guarded(
            lambda: self._cipher.seal(plaintext, associated_data=_MAGIC + header),
            "checkpoint_store_failed",
        )
        if type(sealed) is not bytes:
            _fail("checkpoint_store_failed", "the checkpoint could not be written")
        envelope = _MAGIC + len(header).to_bytes(4, "big") + header + sealed
        _guarded(
            lambda: self._store.save(self._slot, envelope), "checkpoint_store_failed"
        )

    def _charge(
        self,
        attempt_ref: str,
        release_index: int,
        context: FederatedUpdateTransformContext,
    ) -> None:
        accountant = self._accountant
        _guarded(
            lambda: accountant.charge_release(
                attempt_ref, release_index=release_index, context=context
            ),
            "privacy_charge_refused",
        )


@dataclass(slots=True, kw_only=True)
class FederatedTrainingAttempt:
    """One training attempt, fresh or resumed, as the trainer drives it.

    Attributes:
        binding: Identities the attempt's checkpoints are bound to.
        attempt_ref: Random local reference for the attempt; it never leaves
            the site.
        completed_steps: Steps already reflected by :attr:`session_state`.
        session_state: Restored private session state, or ``None``.
        resumed_from_step: Steps restored from a checkpoint, or ``None``.
        pending_release_index: Release index found pending on resume.
    """

    checkpointer: FederatedTrainingCheckpointer = field(repr=False)
    binding: FederatedCheckpointBinding
    seed_commitment: str = field(repr=False)
    planned_steps: int
    uses_noise: bool
    attempt_ref: str = field(default_factory=lambda: secrets.token_hex(32), repr=False)
    completed_steps: int = 0
    session_state: bytes | None = field(default=None, repr=False)
    resumed_from_step: int | None = None
    pending_release_index: int | None = None

    def _resume(
        self,
        *,
        attempt_ref: str,
        completed_steps: int,
        session_state: bytes,
        pending_release_index: int | None,
    ) -> None:
        self.attempt_ref = attempt_ref
        self.completed_steps = completed_steps
        self.session_state = session_state
        self.resumed_from_step = completed_steps
        self.pending_release_index = pending_release_index

    def should_checkpoint(self, step: int) -> bool:
        """Return whether to save progress after ``step`` completed steps."""

        return step < self.planned_steps and step % self.checkpointer._every == 0

    def save_progress(self, completed_steps: int, session_state: bytes) -> None:
        """Save a training-phase checkpoint after ``completed_steps`` steps."""

        self._save(
            FederatedCheckpointPhase.TRAINING, completed_steps, None, session_state
        )

    def prepare_release(
        self,
        final_state: bytes | None,
        context_for: Callable[[int], FederatedUpdateTransformContext],
    ) -> int:
        """Record and charge a new release before any noise is drawn.

        A pending release found on resume is charged again first, because it
        may have left the site. The new release then gets the next index, is
        checkpointed as pending, and is charged before the caller runs the
        update transforms.

        Returns:
            The release index for the update transforms.
        """

        if type(final_state) is not bytes:
            _fail(
                "backend_not_resumable", "the training session cannot be checkpointed"
            )
        pending = self.pending_release_index
        if pending is not None and self.uses_noise:
            self.checkpointer._charge(self.attempt_ref, pending, context_for(pending))
        release_index = 0 if pending is None else pending + 1
        self._save(
            FederatedCheckpointPhase.RELEASE_PENDING,
            self.planned_steps,
            release_index,
            final_state,
        )
        self.pending_release_index = release_index
        if self.uses_noise:
            self.checkpointer._charge(
                self.attempt_ref, release_index, context_for(release_index)
            )
        return release_index

    def _save(
        self,
        phase: FederatedCheckpointPhase,
        completed_steps: int,
        release_index: int | None,
        session_state: bytes,
    ) -> None:
        self.checkpointer._write(
            self.binding,
            {
                "schema_version": FEDERATED_LOCAL_CHECKPOINT_SCHEMA_VERSION,
                "attempt_ref": self.attempt_ref,
                "seed_commitment": self.seed_commitment,
                "phase": phase.value,
                "completed_steps": completed_steps,
                "release_index": release_index,
            },
            session_state,
        )


def _optimizer_digest(
    plan: FederatedLocalTrainingPlan, backend_kind: FederatedTrainingBackend
) -> str:
    identity = {
        "optimizer": plan.optimizer.to_dict(),
        "adapter": plan.adapter.to_dict(),
        "backend": backend_kind.value,
        "parameters": [item.to_dict() for item in plan.parameters],
        "epochs": plan.schedule.epochs,
        "batch_size": plan.schedule.batch_size,
        "learning_rate": plan.schedule.learning_rate,
        "example_count": plan.example_count,
        "planned_steps": plan.planned_steps,
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(_OPTIMIZER_DOMAIN + canonical.encode("ascii"))
    return "sha256:" + digest.hexdigest()


def _split_envelope(stored: object) -> tuple[bytes, bytes] | None:
    if type(stored) is not bytes or not stored.startswith(_MAGIC):
        return None
    offset = len(_MAGIC)
    if len(stored) < offset + 4:
        return None
    size = int.from_bytes(stored[offset : offset + 4], "big")
    start = offset + 4
    if size > MAX_FEDERATED_CHECKPOINT_HEADER_BYTES or start + size > len(stored):
        return None
    return stored[start : start + size], stored[start + size :]


def _parse_json(raw: bytes, fields: frozenset[str]) -> dict[str, Any]:
    decoded: object = None
    try:
        decoded = json.loads(raw.decode("ascii"), object_pairs_hook=_strict_object)
    except (ValueError, RecursionError):
        decoded = None
    if type(decoded) is not dict or decoded.keys() != fields:
        _fail("checkpoint_unreadable", "the checkpoint could not be read")
    return decoded


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate checkpoint field")
        result[key] = value
    return result


def _require_slot(slot: object) -> None:
    if type(slot) is not str or _SLOT.fullmatch(slot) is None:
        raise ValueError("invalid checkpoint slot")


def _fsync_directory(directory: Path) -> None:
    if os.name != "posix":
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = [
    "FEDERATED_LOCAL_CHECKPOINT_SCHEMA_VERSION",
    "MAX_FEDERATED_CHECKPOINT_HEADER_BYTES",
    "AesGcmCheckpointCipher",
    "FederatedCheckpointBinding",
    "FederatedCheckpointCipher",
    "FederatedCheckpointPhase",
    "FederatedCheckpointStore",
    "FederatedPrivacyAccountant",
    "FederatedResumableTrainingSession",
    "FederatedTrainingAttempt",
    "FederatedTrainingCheckpointer",
    "FederatedUnknownExpenditurePolicy",
]

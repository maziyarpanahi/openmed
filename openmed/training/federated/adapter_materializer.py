"""Apply accepted federated adapters to local model generations atomically.

After a federated round, the coordinator publishes an aggregate adapter and
a promotion decision says whether to accept it. This module installs an
accepted adapter on one site, against the exact local base model, without
ever leaving the site without a usable model.

:class:`FederatedAdapterMaterializer` applies an adapter only when the
promotion decision's outcome is ``promote`` and its candidate digest matches
the canonical candidate digest of the staged adapter, so a stale approval
cannot activate different bytes. The adapter is staged under the canonical
name ``adapter_model.safetensors``, and its candidate digest is
:func:`~openmed.training.federated.candidate_digest.adapter_candidate_digest`:
the same digest the Hub publication gate computes for a checkpoint that holds
this adapter. It requires the round manifest's base-model digest to match the
local base model, decodes the adapter with an injected reader, and screens
every tensor against the round's parameter allowlist. It then writes a new,
inactive generation directory (write to a staging directory, flush, rename
into place), runs the site's local checks on it, and finally swaps the
``ACTIVE`` pointer with one atomic rename. A wrong base, a tensor mismatch, a
partial write or an interrupted activation leaves the previous generation
active. The previous generation is kept for :meth:`rollback`.

Applying the same accepted adapter again is idempotent. Receipts and
generation records hold digests, generation identifiers, counts and codes
only, never tensor values or paths. Materialization never uploads or
registers a model, and success does not make a model clinically qualified.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Final, NoReturn, Protocol

from openmed.core.errors import LegacyRootedError
from openmed.training.federated.candidate_digest import (
    CANDIDATE_ADAPTER_FILENAME,
    adapter_candidate_digest,
    candidate_digest,
)
from openmed.training.federated.round_manifest import FederatedRoundManifest
from openmed.training.federated.update_allowlist import FederatedUpdateAllowlist
from openmed.training.federated_update_metadata import FederatedParameterMetadata
from openmed.utils.stability import experimental

# Windows opens descriptors in text mode unless O_BINARY is set, which would
# turn every written newline into CRLF; POSIX has no such flag.
_O_BINARY: Final = getattr(os, "O_BINARY", 0)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

FEDERATED_GENERATION_SCHEMA_VERSION: Final = (
    "openmed.training.federated.model_generation.v1"
)
FEDERATED_MATERIALIZATION_RECEIPT_SCHEMA_VERSION: Final = (
    "openmed.training.federated.materialization_receipt.v1"
)
FEDERATED_MATERIALIZATION_DISCLAIMER: Final = (
    "Materializing an accepted adapter installs it on this site only. It does "
    "not upload or register the model, and it does not make the model "
    "clinically qualified; outputs still require validation by qualified users."
)

FEDERATED_MATERIALIZATION_ERROR_CODES: Final = frozenset(
    {
        "invalid_materializer",
        "invalid_request",
        "invalid_decision",
        "decision_not_promoted",
        "candidate_digest_mismatch",
        "base_model_mismatch",
        "adapter_unreadable",
        "adapter_quarantined",
        "generation_write_failed",
        "generation_corrupt",
        "local_check_failed",
        "local_check_error",
        "activation_failed",
        "no_active_generation",
        "no_previous_generation",
        "network_egress_attempted",
    }
)
"""Closed set of stable rejection codes."""

_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}\Z")
_GENERATION_ID: Final = re.compile(r"[0-9a-f]{64}\Z")
_REASON: Final = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_GENERATION_DOMAIN: Final = b"openmed.training.federated.model_generation.v1\0"
_ACTIVE: Final = "ACTIVE"
_RECORD: Final = "generation.json"
_GENERATIONS: Final = "generations"
_STAGING: Final = ".staging"
_LOCK: Final = ".lock"
_MAX_RECORD_BYTES: Final = 64 * 1024
_RECORD_FIELDS: Final = frozenset(
    {
        "schema_version",
        "generation_id",
        "base_model_digest",
        "round_manifest_digest",
        "candidate_digest",
        "decision_id",
        "adapter_filename",
        "parameter_count",
        "total_elements",
        "clinically_qualified",
    }
)
_POINTER_FIELDS: Final = frozenset(
    {"schema_version", "generation_id", "previous_generation_id"}
)


class FederatedAdapterMaterializationError(ValueError, LegacyRootedError):
    """Raised when an adapter is not applied, without echoing private values.

    It is a :class:`ValueError` rooted under ``OpenMedError``.

    Attributes:
        code: Stable code from :data:`FEDERATED_MATERIALIZATION_ERROR_CODES`.
        reasons: Sorted quarantine or local-check reason codes, if any.
    """

    def __init__(self, code: str, message: str, *, reasons: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.code = code
        self.reasons = tuple(reasons)

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild_error, (type(self), self.code, str(self), self.reasons))


class FederatedMaterializationOutcome(str, Enum):
    """What an apply or rollback call did."""

    ACTIVATED = "activated"
    ALREADY_ACTIVE = "already_active"
    ROLLED_BACK = "rolled_back"

    def __str__(self) -> str:
        return self.value


class FederatedPromotionDecision(Protocol):
    """The promotion decision fields this module reads.

    The attribute names match ``PrivateModelPromotionDecision`` from
    :mod:`openmed.eval.private_model_promotion`. Verify the decision with
    that module before passing it here; this module checks only the outcome
    and the candidate digest.
    """

    @property
    def decision_id(self) -> str:
        """Return the decision's ``sha256:`` identifier."""

    @property
    def candidate_digest(self) -> str:
        """Return the canonical candidate digest of the accepted adapter."""

    @property
    def outcome(self) -> str:
        """Return ``promote``, ``hold`` or ``reject``."""

    @property
    def reason_codes(self) -> tuple[str, ...]:
        """Return the decision's reason codes."""


class FederatedAdapterReader(Protocol):
    """Decode the adapter file bytes into tensors for allowlist screening.

    The bytes are staged verbatim as ``adapter_model.safetensors``. The local
    adapter trainer's ``decode_adapter_delta()`` has this signature and reads
    its canonical safetensors file. An aggregate received in the canonical
    update encoding is converted first:
    ``encode_adapter_delta(decode_adapter_update(update, parameters=...))``.
    """

    def __call__(
        self, payload: bytes, *, parameters: Sequence[FederatedParameterMetadata]
    ) -> Mapping[str, object]:
        """Return a mapping from parameter name to tensor."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedModelGeneration:
    """One verified local model generation.

    Attributes:
        generation_id: Hex identifier derived from the base model, round and
            candidate digests.
        base_model_digest: Local base-model digest.
        round_manifest_digest: Round the adapter was trained in.
        candidate_digest: Canonical candidate digest of the staged adapter.
        decision_id: Promotion decision that accepted it.
        parameter_count: Allowlisted parameters in the adapter.
        total_elements: Total adapter elements.
        adapter_path: Local path of the adapter file; never serialized.
    """

    generation_id: str
    base_model_digest: str
    round_manifest_digest: str
    candidate_digest: str
    decision_id: str
    parameter_count: int
    total_elements: int
    adapter_path: Path = field(repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a value-free mapping without the local path."""

        return {
            "schema_version": FEDERATED_GENERATION_SCHEMA_VERSION,
            "generation_id": self.generation_id,
            "base_model_digest": self.base_model_digest,
            "round_manifest_digest": self.round_manifest_digest,
            "candidate_digest": self.candidate_digest,
            "decision_id": self.decision_id,
            "adapter_filename": self.adapter_path.name,
            "parameter_count": self.parameter_count,
            "total_elements": self.total_elements,
            "clinically_qualified": False,
        }


class FederatedGenerationCheck(Protocol):
    """A required local check run on a generation before it is activated.

    A check may load the base model with the adapter from
    :attr:`FederatedModelGeneration.adapter_path` and run local smoke tests.
    It runs with network egress blocked.
    """

    def __call__(self, generation: FederatedModelGeneration) -> Sequence[str]:
        """Return failure reason codes; an empty sequence passes."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FederatedMaterializationReceipt:
    """Content-free record of an apply or rollback.

    Attributes:
        outcome: What the call did.
        generation_id: Generation now active.
        previous_generation_id: Generation kept for rollback, if any.
        candidate_digest: Adapter digest of the active generation.
        decision_id: Decision that accepted the adapter in this call, or for a
            rollback the decision recorded with the reactivated generation.
        base_model_digest: Local base-model digest.
        round_manifest_digest: Round of the active generation.
        checks_passed: Local checks that passed before activation.
        schema_version: Receipt schema identifier.
    """

    outcome: FederatedMaterializationOutcome
    generation_id: str
    previous_generation_id: str | None
    candidate_digest: str
    decision_id: str
    base_model_digest: str
    round_manifest_digest: str
    checks_passed: int
    schema_version: str = FEDERATED_MATERIALIZATION_RECEIPT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, versioned, value-free mapping."""

        return {
            "schema_version": self.schema_version,
            "outcome": self.outcome.value,
            "generation_id": self.generation_id,
            "previous_generation_id": self.previous_generation_id,
            "candidate_digest": self.candidate_digest,
            "decision_id": self.decision_id,
            "base_model_digest": self.base_model_digest,
            "round_manifest_digest": self.round_manifest_digest,
            "checks_passed": self.checks_passed,
            "clinically_qualified": False,
            "uploaded": False,
        }

    def to_json(self) -> str:
        """Return byte-stable JSON with sorted keys and a trailing newline."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class FederatedAdapterMaterializer:
    """Install accepted federated adapters as local model generations.

    Args:
        root: Local directory that holds the generations and the ``ACTIVE``
            pointer for one base model.
        base_model_digest: ``sha256:`` digest of the locally installed base
            model.
        reader: Decoder for adapter bytes.
        checks: Required local checks, run in order before activation.
        network_guard: Factory for a context manager that blocks network
            egress while the reader and checks run. Defaults to
            ``block_network_egress`` from :mod:`openmed.training.recipe`.

    Raises:
        FederatedAdapterMaterializationError: With ``invalid_materializer``.
    """

    def __init__(
        self,
        *,
        root: str | os.PathLike[str],
        base_model_digest: str,
        reader: FederatedAdapterReader,
        checks: Sequence[FederatedGenerationCheck] = (),
        network_guard: Callable[[], AbstractContextManager[object]] | None = None,
    ) -> None:
        if type(base_model_digest) is not str or not _DIGEST.fullmatch(
            base_model_digest
        ):
            _fail("invalid_materializer", "invalid base model digest")
        if not callable(reader):
            _fail("invalid_materializer", "reader must be callable")
        if isinstance(checks, (str, bytes)) or not isinstance(checks, Sequence):
            _fail("invalid_materializer", "checks must be a sequence")
        if not all(callable(check) for check in checks):
            _fail("invalid_materializer", "every check must be callable")
        if network_guard is not None and not callable(network_guard):
            _fail("invalid_materializer", "network guard must be callable")
        self._root = Path(root)
        self._base_model_digest = base_model_digest
        self._reader = reader
        self._checks = tuple(checks)
        self._filename = CANDIDATE_ADAPTER_FILENAME
        self._network_guard = network_guard or _default_network_guard

    def __repr__(self) -> str:
        return "FederatedAdapterMaterializer(<local root>)"

    def apply(
        self,
        adapter_payload: bytes,
        *,
        manifest: FederatedRoundManifest,
        decision: FederatedPromotionDecision,
    ) -> FederatedMaterializationReceipt:
        """Install an accepted adapter and make it the active generation.

        Args:
            adapter_payload: Exact adapter file bytes the decision accepted;
                its ``adapter_candidate_digest`` must be the decision's
                candidate digest.
            manifest: Round manifest, verified with ``verify_round_manifest``.
            decision: Verified promotion decision for the adapter.

        Returns:
            A receipt with ``activated`` or ``already_active``.

        Raises:
            FederatedAdapterMaterializationError: With a stable code; the
                previous generation stays active.
        """

        if type(adapter_payload) is not bytes or not adapter_payload:
            _fail("invalid_request", "adapter payload must be non-empty bytes")
        if type(manifest) is not FederatedRoundManifest:
            _fail("invalid_request", "manifest must be FederatedRoundManifest")
        decision_id, accepted_digest = _accepted(decision)
        payload_digest = adapter_candidate_digest(adapter_payload)
        if not hmac.compare_digest(payload_digest, accepted_digest):
            _fail("candidate_digest_mismatch", "decision accepted different bytes")
        if not hmac.compare_digest(
            manifest.update_policy.model_digest, self._base_model_digest
        ):
            _fail("base_model_mismatch", "adapter targets a different base model")
        parameters = manifest.update_policy.parameters
        self._screen(adapter_payload, manifest)
        generation_id = _generation_id(
            self._base_model_digest, manifest.digest, accepted_digest
        )
        record = {
            "schema_version": FEDERATED_GENERATION_SCHEMA_VERSION,
            "generation_id": generation_id,
            "base_model_digest": self._base_model_digest,
            "round_manifest_digest": manifest.digest,
            "candidate_digest": accepted_digest,
            "decision_id": decision_id,
            "adapter_filename": self._filename,
            "parameter_count": len(parameters),
            "total_elements": sum(item.element_count for item in parameters),
            "clinically_qualified": False,
        }
        with self._locked():
            self._sweep_staging()
            pointer = self._read_pointer()
            previous = None if pointer is None else pointer["generation_id"]
            referenced = (
                set()
                if pointer is None
                else {pointer["generation_id"], pointer["previous_generation_id"]}
            )
            if previous == generation_id:
                previous = pointer["previous_generation_id"]
                active = self._existing(generation_id)
                if active is not None:
                    return self._receipt(
                        FederatedMaterializationOutcome.ALREADY_ACTIVE,
                        active,
                        previous,
                        0,
                        decision_id=decision_id,
                    )
            generation = self._existing(generation_id)
            if generation is None:
                generation = self._stage(generation_id, record, adapter_payload)
            passed = self._run_checks(
                generation, remove=generation_id not in referenced
            )
            self._write_pointer(generation_id, previous)
        return self._receipt(
            FederatedMaterializationOutcome.ACTIVATED,
            generation,
            previous,
            passed,
            decision_id=decision_id,
        )

    def active_generation(self) -> FederatedModelGeneration:
        """Return the verified active generation.

        Raises:
            FederatedAdapterMaterializationError: With
                ``no_active_generation`` or ``generation_corrupt``.
        """

        pointer = self._read_pointer()
        if pointer is None:
            _fail("no_active_generation", "no generation has been activated")
        return self._verify(pointer["generation_id"])

    def rollback(self) -> FederatedMaterializationReceipt:
        """Reactivate the previous generation and keep the current one.

        Raises:
            FederatedAdapterMaterializationError: With
                ``no_active_generation``, ``no_previous_generation``,
                ``generation_corrupt`` or ``activation_failed``.
        """

        with self._locked():
            pointer = self._read_pointer()
            if pointer is None:
                _fail("no_active_generation", "no generation has been activated")
            previous = pointer["previous_generation_id"]
            if previous is None:
                _fail("no_previous_generation", "no previous generation is kept")
            generation = self._verify(previous)
            self._write_pointer(previous, pointer["generation_id"])
        return self._receipt(
            FederatedMaterializationOutcome.ROLLED_BACK,
            generation,
            pointer["generation_id"],
            0,
        )

    def _screen(self, payload: bytes, manifest: FederatedRoundManifest) -> None:
        parameters = manifest.update_policy.parameters
        with self._network_guard():
            tensors = _guarded(
                lambda: self._reader(payload, parameters=parameters),
                "adapter_unreadable",
            )
        if not isinstance(tensors, Mapping):
            _fail("adapter_unreadable", "the adapter could not be read")
        screening = FederatedUpdateAllowlist.from_manifest(manifest).screen(tensors)
        if not screening.accepted:
            _fail(
                "adapter_quarantined",
                "the adapter does not match the parameter allowlist",
                reasons=[reason.value for reason in screening.reasons],
            )

    def _existing(self, generation_id: str) -> FederatedModelGeneration | None:
        # The identifier binds the base model, round and adapter digest, so a
        # verified directory with this identifier holds the same adapter.
        directory = self._generations / generation_id
        if not directory.exists():
            return None
        try:
            return self._verify(generation_id)
        except FederatedAdapterMaterializationError:
            pass
        # A damaged leftover is moved aside and rebuilt.
        self._discard_directory(directory)
        return None

    def _stage(
        self, generation_id: str, record: dict[str, Any], payload: bytes
    ) -> FederatedModelGeneration:
        staging = self._root / _STAGING / secrets.token_hex(16)
        target = self._generations / generation_id

        def write() -> bool:
            staging.mkdir(mode=0o700, parents=True)
            _write_durable(staging / self._filename, payload)
            _write_durable(staging / _RECORD, _canonical(record))
            _fsync_directory(staging)
            self._generations.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.replace(staging, target)
            _fsync_directory(self._generations)
            return True

        if not _filesystem(write):
            shutil.rmtree(staging, ignore_errors=True)
            _fail("generation_write_failed", "the generation could not be written")
        return self._verify(generation_id)

    def _run_checks(self, generation: FederatedModelGeneration, *, remove: bool) -> int:
        passed = 0
        for check in self._checks:
            with self._network_guard():
                reasons = _guarded(lambda: check(generation), "local_check_error")
            codes = _reason_codes(reasons)
            if codes:
                if remove:
                    self._discard_directory(
                        self._generations / generation.generation_id
                    )
                _fail(
                    "local_check_failed",
                    "a required local check failed",
                    reasons=codes,
                )
            passed += 1
        return passed

    def _verify(self, generation_id: str) -> FederatedModelGeneration:
        directory = self._generations / generation_id
        raw = _filesystem((directory / _RECORD).read_bytes)
        if raw is None:
            _fail("generation_corrupt", "the generation is missing or damaged")
        record = _parse_record(raw, _RECORD_FIELDS)
        if (
            record["schema_version"] != FEDERATED_GENERATION_SCHEMA_VERSION
            or record["generation_id"] != generation_id
            or record["base_model_digest"] != self._base_model_digest
            or record["adapter_filename"] != self._filename
            or record["clinically_qualified"] is not False
            or not all(
                type(record[name]) is str and _DIGEST.fullmatch(record[name])
                for name in ("round_manifest_digest", "candidate_digest", "decision_id")
            )
            or not all(
                type(record[name]) is int and record[name] >= 1
                for name in ("parameter_count", "total_elements")
            )
        ):
            _fail("generation_corrupt", "the generation is missing or damaged")
        if generation_id != _generation_id(
            record["base_model_digest"],
            record["round_manifest_digest"],
            record["candidate_digest"],
        ):
            _fail("generation_corrupt", "the generation is missing or damaged")
        adapter = directory / self._filename
        digest = _staged_digest(adapter)
        if digest is None or not hmac.compare_digest(
            digest, record["candidate_digest"]
        ):
            _fail("generation_corrupt", "the generation is missing or damaged")
        return FederatedModelGeneration(
            generation_id=generation_id,
            base_model_digest=record["base_model_digest"],
            round_manifest_digest=record["round_manifest_digest"],
            candidate_digest=record["candidate_digest"],
            decision_id=record["decision_id"],
            parameter_count=record["parameter_count"],
            total_elements=record["total_elements"],
            adapter_path=adapter,
        )

    def _read_pointer(self) -> dict[str, Any] | None:
        path = self._root / _ACTIVE
        exists = _filesystem(path.exists)
        if exists is False:
            return None
        raw = _filesystem(path.read_bytes) if exists else None
        if raw is None:
            _fail("generation_corrupt", "the active pointer is unreadable")
        pointer = _parse_record(raw, _POINTER_FIELDS)
        previous = pointer["previous_generation_id"]
        if (
            pointer["schema_version"] != FEDERATED_GENERATION_SCHEMA_VERSION
            or type(pointer["generation_id"]) is not str
            or not _GENERATION_ID.fullmatch(pointer["generation_id"])
            or (
                previous is not None
                and (
                    type(previous) is not str or not _GENERATION_ID.fullmatch(previous)
                )
            )
        ):
            _fail("generation_corrupt", "the active pointer is unreadable")
        return pointer

    def _write_pointer(self, generation_id: str, previous: str | None) -> None:
        if previous == generation_id:
            previous = None
        pointer = {
            "schema_version": FEDERATED_GENERATION_SCHEMA_VERSION,
            "generation_id": generation_id,
            "previous_generation_id": previous,
        }
        temporary = self._root / f".{_ACTIVE}.{secrets.token_hex(8)}.tmp"

        def write() -> bool:
            _write_durable(temporary, _canonical(pointer))
            os.replace(temporary, self._root / _ACTIVE)
            _fsync_directory(self._root)
            return True

        if not _filesystem(write):
            _filesystem(lambda: temporary.unlink(missing_ok=True))
            _fail("activation_failed", "the generation could not be activated")

    def _receipt(
        self,
        outcome: FederatedMaterializationOutcome,
        generation: FederatedModelGeneration,
        previous: str | None,
        passed: int,
        *,
        decision_id: str | None = None,
    ) -> FederatedMaterializationReceipt:
        return FederatedMaterializationReceipt(
            outcome=outcome,
            generation_id=generation.generation_id,
            previous_generation_id=previous,
            candidate_digest=generation.candidate_digest,
            decision_id=decision_id or generation.decision_id,
            base_model_digest=generation.base_model_digest,
            round_manifest_digest=generation.round_manifest_digest,
            checks_passed=passed,
        )

    @property
    def _generations(self) -> Path:
        return self._root / _GENERATIONS

    def _sweep_staging(self) -> None:
        staging = self._root / _STAGING
        if staging.is_dir():
            for leftover in staging.iterdir():
                shutil.rmtree(leftover, ignore_errors=True)
        for leftover in self._root.glob(f".{_ACTIVE}.*.tmp"):
            leftover.unlink(missing_ok=True)

    def _discard_directory(self, directory: Path) -> None:
        aside = self._root / _STAGING / secrets.token_hex(16)

        def move() -> bool:
            aside.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.replace(directory, aside)
            return True

        if not _filesystem(move):
            _fail("generation_write_failed", "the generation could not be replaced")
        shutil.rmtree(aside, ignore_errors=True)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        def open_lock() -> Any:
            self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
            return open(self._root / _LOCK, "a+b")

        handle = _filesystem(open_lock)
        if handle is None:
            _fail("generation_write_failed", "the generation root is not writable")
        try:
            try:
                import fcntl
            except ImportError:  # pragma: no cover - non-POSIX platforms
                fcntl = None  # type: ignore[assignment]
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            handle.close()


def _accepted(decision: object) -> tuple[str, str]:
    values = _guarded(
        lambda: (
            decision.decision_id,  # type: ignore[attr-defined]
            decision.candidate_digest,  # type: ignore[attr-defined]
            decision.outcome,  # type: ignore[attr-defined]
        ),
        "invalid_decision",
    )
    decision_id, accepted_digest, outcome = values
    if not all(
        type(value) is str and _DIGEST.fullmatch(value)
        for value in (decision_id, accepted_digest)
    ) or not isinstance(outcome, str):
        _fail("invalid_decision", "the promotion decision is malformed")
    if outcome != "promote":
        _fail("decision_not_promoted", "the promotion decision did not promote")
    return decision_id, accepted_digest


def _reason_codes(reasons: object) -> tuple[str, ...]:
    if isinstance(reasons, (str, bytes)) or not isinstance(reasons, Sequence):
        _fail("local_check_error", "a local check returned an invalid result")
    if not all(type(item) is str and _REASON.fullmatch(item) for item in reasons):
        _fail("local_check_error", "a local check returned an invalid result")
    return tuple(sorted(set(reasons)))


_FAILURE_MESSAGES: Final[Mapping[str, str]] = {
    "adapter_unreadable": "the adapter could not be read",
    "invalid_decision": "the promotion decision is malformed",
    "local_check_error": "a local check could not run",
    "network_egress_attempted": "materialization attempted network egress",
}


def _guarded(call: Callable[[], Any], code: str) -> Any:
    # Reader, check and decision errors can carry arbitrary text, so none is
    # propagated or chained; the replacement is raised after the except block.
    failure = code
    try:
        return call()
    except Exception as error:
        if _is_egress_error(error):
            failure = "network_egress_attempted"
    _fail(failure, _FAILURE_MESSAGES[failure])


def _filesystem(call: Callable[[], Any]) -> Any:
    # OSError messages carry local paths, so they are dropped, not chained.
    try:
        return call()
    except OSError:
        return None


def _default_network_guard() -> AbstractContextManager[object]:
    from openmed.training.recipe import block_network_egress

    return block_network_egress()


def _is_egress_error(error: BaseException) -> bool:
    from openmed.training.recipe import NetworkEgressBlockedError

    return isinstance(error, NetworkEgressBlockedError)


def _generation_id(base: str, manifest: str, candidate: str) -> str:
    canonical = json.dumps([base, manifest, candidate], separators=(",", ":"))
    return hashlib.sha256(_GENERATION_DOMAIN + canonical.encode("ascii")).hexdigest()


def _staged_digest(adapter: Path) -> str | None:
    # The staged adapter is hashed as a checkpoint holding only that file, so
    # the generation record next to it never enters the candidate digest.
    try:
        return candidate_digest(adapter)
    except ValueError:
        return None


def _canonical(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("ascii")


def _parse_record(raw: bytes, fields: frozenset[str]) -> dict[str, Any]:
    decoded: object = None
    if len(raw) <= _MAX_RECORD_BYTES:
        try:
            decoded = json.loads(raw.decode("ascii"), object_pairs_hook=_strict_object)
        except (ValueError, RecursionError):
            decoded = None
    if type(decoded) is not dict or decoded.keys() != fields:
        _fail("generation_corrupt", "the generation is missing or damaged")
    return decoded


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate generation field")
        result[key] = value
    return result


def _write_durable(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(directory: Path) -> None:
    if os.name != "posix":
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rebuild_error(
    kind: type[FederatedAdapterMaterializationError],
    code: str,
    message: str,
    reasons: tuple[str, ...],
) -> FederatedAdapterMaterializationError:
    return kind(code, message, reasons=reasons)


def _fail(code: str, message: str, *, reasons: Sequence[str] = ()) -> NoReturn:
    raise FederatedAdapterMaterializationError(code, message, reasons=reasons)


__all__ = [
    "FEDERATED_GENERATION_SCHEMA_VERSION",
    "FEDERATED_MATERIALIZATION_DISCLAIMER",
    "FEDERATED_MATERIALIZATION_ERROR_CODES",
    "FEDERATED_MATERIALIZATION_RECEIPT_SCHEMA_VERSION",
    "FederatedAdapterMaterializationError",
    "FederatedAdapterMaterializer",
    "FederatedAdapterReader",
    "FederatedGenerationCheck",
    "FederatedMaterializationOutcome",
    "FederatedMaterializationReceipt",
    "FederatedModelGeneration",
    "FederatedPromotionDecision",
]

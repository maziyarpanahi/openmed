"""Deterministic shadow -> canary -> stable rollout state machine.

A challenger model runs in ``SHADOW``, is promoted to ``CANARY`` only when its
release gate is ``RELEASABLE``, and reaches ``STABLE`` only after passing again
on the canary set. The machine is keyed by ``(family, tier, format)`` so every
model surface rolls out independently, and its whole state is reconstructable
from the committed ``gates/rollout_state.json`` document plus the gate reports
passed to :meth:`RolloutStateMachine.advance`.

The machine is pure and offline: it never calls a live model registry or the
Hugging Face Hub. It stores, per key, the current phase, the timestamp the
phase was entered, and two opaque *rollout target* pointers -- the challenger
version being rolled out (``target``) and the last version that reached
``STABLE`` (``last_green``). During ``CANARY``, ``target`` is the distinct
canary pointer while ``last_green`` remains the ``latest`` pointer.

Rollout-target boundary
-----------------------
A rollout target is treated as an opaque version pointer -- a short string such
as ``"v3"`` -- supplied by the caller. The machine deliberately does not import
or depend on any registry / lineage record schema (for example the SemVer and
pointer-store work tracked separately under OM-047): any pointer store that can
name the version under rollout as a string satisfies this contract. Keeping the
public surface the finite-state machine, not a registry schema, lets the
eventual registry own the pointer format without reshaping this module.

Rollback splits into two layers that stay separate. The *transition* is the
coordinator's: it consumes an already-scored
:class:`~openmed.eval.release_gates.GateReport`, invokes a caller-supplied local
pointer flip, and only then records ``ROLLED_BACK``. The *decision* -- whether a
monitored metric crossed its gate tolerance at all -- is :func:`decide_rollback`,
which scores the candidate against the committed last-green baseline and returns
``HOLD`` / ``ADVANCE`` / ``ROLLBACK`` with a PHI-free audit record. It computes
and never mutates: the thresholds themselves still belong to the release-gate
layer, and the pointer flip still belongs to the coordinator.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from openmed.core.audit import manifest_hash, stable_hash
from openmed.core.baseline import (
    BASELINE_PATH,
    baseline_key,
    get_baseline,
    load_baseline_store,
)
from openmed.eval import harness
from openmed.eval.history import (
    HIGHER_IS_BETTER,
    REGRESSION,
    BenchmarkHistoryDiff,
    diff_against_baseline,
)
from openmed.eval.release_gates import (
    _G1_G2_LABELS,
    G7_RECALL_DROP_LIMIT,
    QUARANTINED,
    RELEASABLE,
    GateReport,
)
from openmed.eval.report import BenchmarkReport
from openmed.eval.shadow_compare import shadow_comparison_digest

ROLLOUT_STATE_SCHEMA_VERSION = 1
ROLLOUT_AUDIT_SCHEMA_VERSION = 1
ROLLOUT_STATE_PATH = (
    Path(__file__).resolve().parents[2] / "gates" / "rollout_state.json"
)

PHASE_SHADOW = "shadow"
PHASE_CANARY = "canary"
PHASE_STABLE = "stable"
PHASE_ROLLED_BACK = "rolled_back"

#: Every phase the machine can occupy, in forward-promotion order.
PHASES: tuple[str, ...] = (PHASE_SHADOW, PHASE_CANARY, PHASE_STABLE, PHASE_ROLLED_BACK)

#: Adjacent forward promotion for each phase (missing => no forward step).
_FORWARD_PHASE: Mapping[str, str] = {
    PHASE_SHADOW: PHASE_CANARY,
    PHASE_CANARY: PHASE_STABLE,
}

#: The complete set of legal ``(from_phase, to_phase)`` transitions. Any pair
#: outside this set -- a skip such as ``shadow -> stable`` or a rollback from a
#: phase with nothing live -- is rejected before the state is touched.
LEGAL_TRANSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        (PHASE_SHADOW, PHASE_CANARY),
        (PHASE_CANARY, PHASE_STABLE),
        (PHASE_CANARY, PHASE_ROLLED_BACK),
        (PHASE_STABLE, PHASE_ROLLED_BACK),
    }
)

#: Phases whose entry is guarded by a ``RELEASABLE`` gate report.
_GATE_GUARDED_PHASES: frozenset[str] = frozenset({PHASE_CANARY, PHASE_STABLE})
_REQUIRED_PHASE_GATES: tuple[str, ...] = (
    "G1a",
    "G1b",
    "G2",
    "G3",
    "G4",
    "G5",
    "G6",
    "G7",
    "G8",
)

#: Maximum dwell window per phase, in seconds. ``None`` means the phase never
#: expires (a shipped ``STABLE`` surface and a ``ROLLED_BACK`` surface both
#: rest until a new challenger is seeded).
DEFAULT_DWELL_WINDOWS: Mapping[str, int | None] = {
    PHASE_SHADOW: 7 * 24 * 60 * 60,
    PHASE_CANARY: 3 * 24 * 60 * 60,
    PHASE_STABLE: None,
    PHASE_ROLLED_BACK: None,
}


class RolloutError(Exception):
    """Base class for every rollout state-machine error."""


class IllegalTransitionError(RolloutError):
    """Raised when a requested phase transition is not legal."""


class GateNotReleasableError(RolloutError):
    """Raised when a guarded promotion lacks a ``RELEASABLE`` gate report."""


class RolloutStateError(RolloutError):
    """Raised when persisted state or a gate report is malformed."""


class ShadowHoldReason(str, Enum):
    """Value-free reasons a caller's shadow policy cannot authorize promotion."""

    MISSING = "shadow_evidence_missing"
    MISSED_DIRECT = "shadow_missed_direct_identifiers"
    ACTIVE_ONLY = "shadow_active_only_exceeded"


@dataclass(frozen=True)
class ShadowThresholds:
    """Host-selected upper bounds on missed direct identifiers and active-only spans."""

    max_missed_direct_identifiers: int
    max_active_only: int | None = None

    def __post_init__(self):
        if (
            type(self.max_missed_direct_identifiers) is not int
            or self.max_missed_direct_identifiers < 0
        ):
            raise ValueError("invalid_shadow_threshold")
        if self.max_active_only is not None and (
            type(self.max_active_only) is not int or self.max_active_only < 0
        ):
            raise ValueError("invalid_shadow_threshold")


def _shadow_check(
    thresholds: ShadowThresholds | None, comparison: dict | None
) -> tuple[ShadowHoldReason | None, str | None]:
    digest = None if comparison is None else shadow_comparison_digest(comparison)
    if thresholds is None:
        return None, digest
    if comparison is None or not comparison["by_canonical_label"]:
        return ShadowHoldReason.MISSING, digest
    if (
        comparison["missed_direct_identifiers"]
        > thresholds.max_missed_direct_identifiers
    ):
        return ShadowHoldReason.MISSED_DIRECT, digest
    active_only = sum(
        row["active_only"] for row in comparison["by_policy_label"].values()
    )
    if (
        thresholds.max_active_only is not None
        and active_only > thresholds.max_active_only
    ):
        return ShadowHoldReason.ACTIVE_ONLY, digest
    return None, digest


Clock = Callable[[], datetime]
PointerAction = Callable[["PhaseState", GateReport], str]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _coerce_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _format_ts(moment: datetime) -> str:
    return _coerce_utc(moment).isoformat()


def _parse_ts(value: Any) -> datetime:
    if isinstance(value, datetime):
        return _coerce_utc(value)
    try:
        return _coerce_utc(datetime.fromisoformat(str(value)))
    except (TypeError, ValueError) as exc:
        raise RolloutStateError(f"invalid rollout timestamp: {value!r}") from exc


@dataclass(frozen=True)
class PhaseState:
    """Immutable rollout state for one ``(family, tier, format)`` key."""

    family: str
    tier: str
    format: str
    phase: str
    entered_at: datetime
    target: str | None = None
    last_green: str | None = None

    @property
    def key(self) -> str:
        """Return the canonical ``family::tier::format`` store key."""

        return baseline_key(self.family, self.tier, self.format)

    @property
    def canary_pointer(self) -> str | None:
        """Return the canary pointer while this key is in ``CANARY``."""

        return self.target if self.phase == PHASE_CANARY else None

    @property
    def latest_pointer(self) -> str | None:
        """Return the shipping pointer without consulting a live registry."""

        if self.phase == PHASE_STABLE:
            return self.target
        return self.last_green

    def to_dict(self) -> dict[str, Any]:
        """Return the stable JSON-compatible payload for this entry."""

        return {
            "key": self.key,
            "family": self.family,
            "tier": self.tier,
            "format": self.format,
            "phase": self.phase,
            "entered_at": _format_ts(self.entered_at),
            "target": self.target,
            "last_green": self.last_green,
            "pointers": {
                "canary": self.canary_pointer,
                "latest": self.latest_pointer,
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PhaseState":
        """Restore a phase entry from its JSON-compatible payload."""

        phase = str(data.get("phase", ""))
        if phase not in PHASES:
            raise RolloutStateError(f"unknown rollout phase: {phase!r}")
        state = cls(
            family=str(data.get("family", "")),
            tier=str(data.get("tier", "")),
            format=str(data.get("format", "")),
            phase=phase,
            entered_at=_parse_ts(data.get("entered_at")),
            target=(None if data.get("target") is None else str(data["target"])),
            last_green=(
                None if data.get("last_green") is None else str(data["last_green"])
            ),
        )
        pointers = data.get("pointers")
        if pointers is not None:
            if not isinstance(pointers, Mapping):
                raise RolloutStateError("rollout entry 'pointers' must be an object")
            expected = {
                "canary": state.canary_pointer,
                "latest": state.latest_pointer,
            }
            if dict(pointers) != expected:
                raise RolloutStateError(
                    f"rollout pointers do not match phase targets for {state.key}"
                )
        return state


@dataclass(frozen=True)
class RolloutAuditRecord:
    """PHI-free evidence for one gate outcome or phase transition."""

    family: str
    tier: str
    format: str
    from_phase: str
    to_phase: str
    recorded_at: datetime
    gate_status: str
    outcome: str
    pointer_name: str | None = None
    pointer_target: str | None = None
    gate_report_hash: str | None = None
    baseline_key: str | None = None
    rollback_latency_seconds: float | None = None
    schema_version: int = ROLLOUT_AUDIT_SCHEMA_VERSION
    shadow_record_digest: str | None = None

    @property
    def key(self) -> str:
        """Return the canonical rollout key."""

        return baseline_key(self.family, self.tier, self.format)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic, JSON-compatible audit record."""

        return {
            **(
                {"shadow_record_digest": self.shadow_record_digest}
                if self.shadow_record_digest is not None
                else {}
            ),
            "baseline_key": self.baseline_key,
            "family": self.family,
            "format": self.format,
            "from_phase": self.from_phase,
            "gate_report_hash": self.gate_report_hash,
            "gate_status": self.gate_status,
            "key": self.key,
            "outcome": self.outcome,
            "pointer_name": self.pointer_name,
            "pointer_target": self.pointer_target,
            "recorded_at": _format_ts(self.recorded_at),
            "rollback_latency_seconds": self.rollback_latency_seconds,
            "schema_version": self.schema_version,
            "tier": self.tier,
            "to_phase": self.to_phase,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RolloutAuditRecord":
        """Restore and validate one persisted audit record."""

        version = int(data.get("schema_version", ROLLOUT_AUDIT_SCHEMA_VERSION))
        if version != ROLLOUT_AUDIT_SCHEMA_VERSION:
            raise RolloutStateError(
                f"unsupported rollout audit schema_version: {version!r}"
            )
        from_phase = str(data.get("from_phase", ""))
        to_phase = str(data.get("to_phase", ""))
        for phase in (from_phase, to_phase):
            if phase not in PHASES:
                raise RolloutStateError(f"unknown rollout audit phase: {phase!r}")
        gate_status = str(data.get("gate_status", ""))
        if gate_status not in {"green", "red"}:
            raise RolloutStateError(
                f"unknown rollout audit gate status: {gate_status!r}"
            )
        outcome = str(data.get("outcome", ""))
        if not outcome:
            raise RolloutStateError("rollout audit outcome must be non-empty")
        pointer_name = data.get("pointer_name")
        if pointer_name not in {None, "canary", "latest"}:
            raise RolloutStateError(f"unknown rollout audit pointer: {pointer_name!r}")
        latency = data.get("rollback_latency_seconds")
        parsed_latency = None if latency is None else float(latency)
        if parsed_latency is not None and (
            not math.isfinite(parsed_latency) or parsed_latency < 0.0
        ):
            raise RolloutStateError(
                "rollout audit latency must be finite and non-negative"
            )
        digest = data.get("shadow_record_digest")
        if digest is not None and (
            not isinstance(digest, str)
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest)
        ):
            raise RolloutStateError("invalid_shadow_digest")
        record = cls(
            shadow_record_digest=digest,
            family=str(data.get("family", "")),
            tier=str(data.get("tier", "")),
            format=str(data.get("format", "")),
            from_phase=from_phase,
            to_phase=to_phase,
            recorded_at=_parse_ts(data.get("recorded_at")),
            gate_status=gate_status,
            outcome=outcome,
            pointer_name=(None if pointer_name is None else str(pointer_name)),
            pointer_target=(
                None
                if data.get("pointer_target") is None
                else str(data["pointer_target"])
            ),
            gate_report_hash=(
                None
                if data.get("gate_report_hash") is None
                else str(data["gate_report_hash"])
            ),
            baseline_key=(
                None if data.get("baseline_key") is None else str(data["baseline_key"])
            ),
            rollback_latency_seconds=parsed_latency,
            schema_version=version,
        )
        stored_key = data.get("key")
        if stored_key is not None and str(stored_key) != record.key:
            raise RolloutStateError(
                f"rollout audit key mismatch: {stored_key!r} != {record.key!r}"
            )
        if record.baseline_key is not None and record.baseline_key != record.key:
            raise RolloutStateError(
                f"rollout audit baseline key mismatch for {record.key}"
            )
        return record


@dataclass(frozen=True)
class ShadowSuiteComparison:
    """Offline champion/challenger evidence over one shared fixture suite."""

    suite: str
    fixture_path: Path
    fixture_hash: str
    champion_report: BenchmarkReport
    challenger_report: BenchmarkReport
    champion_diff: BenchmarkHistoryDiff
    challenger_diff: BenchmarkHistoryDiff

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic audit payload without fixture plaintext."""

        return {
            "challenger_diff": self.challenger_diff.to_dict(),
            "challenger_report_hash": stable_hash(self.challenger_report.to_dict()),
            "champion_diff": self.champion_diff.to_dict(),
            "champion_report_hash": stable_hash(self.champion_report.to_dict()),
            "fixture_hash": self.fixture_hash,
            "suite": self.suite,
        }


@dataclass(frozen=True)
class GateApplication:
    """Result of applying one scored phase gate to a rollout key."""

    action: str
    state: PhaseState
    audit_record: RolloutAuditRecord


def run_shadow_comparison(
    fixture_paths: Mapping[str, str | Path],
    *,
    champion_model: str,
    challenger_model: str,
    family: str,
    tier: str,
    format: str,
    baseline_path: str | Path,
    runner: harness.ModelRunner | None = None,
    device: str = "cpu",
    generated_at: str | None = None,
) -> tuple[ShadowSuiteComparison, ...]:
    """Run champion and challenger on identical golden and SHIELD fixtures.

    Both models are evaluated by :func:`openmed.eval.harness.run_suite` using
    the same path, runner, device, and generated timestamp for each suite. Each
    metric report is then diffed against the committed last-green baseline.
    The returned payload contains only metrics and hashes, never fixture text.
    """

    required_suites = {"golden", "shield"}
    normalized_paths = {
        str(suite).strip().lower(): Path(path) for suite, path in fixture_paths.items()
    }
    missing = required_suites - set(normalized_paths)
    if missing:
        raise RolloutStateError(
            "shadow comparison requires fixture paths for: "
            + ", ".join(sorted(missing))
        )

    metadata = {"family": family, "tier": tier, "format": format}
    baseline_store = load_baseline_store(baseline_path)
    baseline_entry = get_baseline(family, tier, format, store=baseline_store)
    if baseline_entry is None:
        raise RolloutStateError(
            f"no committed baseline for {baseline_key(family, tier, format)}"
        )
    comparisons: list[ShadowSuiteComparison] = []
    for suite in ("golden", "shield"):
        fixture_path = normalized_paths[suite]
        if not fixture_path.is_file():
            raise RolloutStateError(f"shadow fixture does not exist: {fixture_path}")
        champion_report = harness.run_suite(
            fixture_path,
            suite=suite,
            model_name=champion_model,
            device=device,
            runner=runner,
            generated_at=generated_at,
            metadata=metadata,
        )
        challenger_report = harness.run_suite(
            fixture_path,
            suite=suite,
            model_name=challenger_model,
            device=device,
            runner=runner,
            generated_at=generated_at,
            metadata=metadata,
        )
        if not isinstance(champion_report, BenchmarkReport) or not isinstance(
            challenger_report, BenchmarkReport
        ):
            raise RolloutStateError("shadow rollout only supports benchmark suites")
        suite_baseline = baseline_entry
        baseline_metrics = baseline_entry.get("metrics")
        if suite == "shield" and isinstance(baseline_metrics, Mapping):
            shield_metrics = baseline_metrics.get("public_shield")
            if isinstance(shield_metrics, Mapping):
                suite_baseline = {**baseline_entry, "metrics": shield_metrics}
        comparisons.append(
            ShadowSuiteComparison(
                suite=suite,
                fixture_path=fixture_path,
                fixture_hash=manifest_hash(fixture_path),
                champion_report=champion_report,
                challenger_report=challenger_report,
                champion_diff=diff_against_baseline(
                    champion_report,
                    suite_baseline,
                    rank_limit=None,
                ),
                challenger_diff=diff_against_baseline(
                    challenger_report,
                    suite_baseline,
                    rank_limit=None,
                ),
            )
        )
    return tuple(comparisons)


def _write_text_atomic(path: Path, text: str) -> Path:
    """Write *text* to *path* through a same-directory temporary file.

    A crash or full disk mid-write must never leave a truncated document at
    *path*: the payload lands in a temporary sibling, is flushed and fsynced,
    then moved into place with :func:`os.replace`. The temporary file is
    removed when anything fails.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            dir=path.parent,
            encoding="utf-8",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return path


@dataclass
class RolloutStateMachine:
    """Guarded shadow/canary/stable state machine over rollout keys."""

    entries: dict[str, PhaseState] = field(default_factory=dict)
    dwell_windows: Mapping[str, int | None] = field(
        default_factory=lambda: dict(DEFAULT_DWELL_WINDOWS)
    )
    clock: Clock = _utcnow
    audit_records: list[RolloutAuditRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.dwell_windows = dict(self.dwell_windows)

    # -- queries ---------------------------------------------------------

    def phase_state(self, family: str, tier: str, format: str) -> PhaseState | None:
        """Return the recorded :class:`PhaseState` for a key, or ``None``."""

        return self.entries.get(baseline_key(family, tier, format))

    def current_phase(self, family: str, tier: str, format: str) -> str:
        """Return the current phase, defaulting to ``SHADOW`` when unseeded."""

        state = self.phase_state(family, tier, format)
        return state.phase if state is not None else PHASE_SHADOW

    def dwell_expired(
        self,
        family: str,
        tier: str,
        format: str,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Return whether the current phase has outlived its dwell window.

        Phases with no configured window (``STABLE``, ``ROLLED_BACK``) and
        unseeded keys never report as expired.
        """

        state = self.phase_state(family, tier, format)
        if state is None:
            return False
        window = self.dwell_windows.get(state.phase)
        if window is None:
            return False
        moment = _coerce_utc(now) if now is not None else _coerce_utc(self.clock())
        elapsed = (moment - _coerce_utc(state.entered_at)).total_seconds()
        return elapsed > float(window)

    def mean_rollback_latency_seconds(self) -> float | None:
        """Return the mean recorded detection-to-pointer-flip latency."""

        latencies = [
            record.rollback_latency_seconds
            for record in self.audit_records
            if record.rollback_latency_seconds is not None
        ]
        if not latencies:
            return None
        return sum(latencies) / len(latencies)

    def record_audit(self, record: RolloutAuditRecord) -> RolloutAuditRecord:
        """Append a validated PHI-free audit record."""

        if record.key not in self.entries:
            raise RolloutStateError(
                f"cannot audit an unseeded rollout key: {record.key}"
            )
        self.audit_records.append(record)
        return record

    # -- mutations -------------------------------------------------------

    def seed(
        self,
        family: str,
        tier: str,
        format: str,
        *,
        target: str | None = None,
        last_green: str | None = None,
        now: datetime | None = None,
    ) -> PhaseState:
        """Register a challenger in ``SHADOW`` and return its state.

        ``last_green`` is the shipping ``latest`` pointer while the challenger
        remains shadowed. When omitted, an existing key's prior stable target
        is preserved so seeding a new challenger cannot erase rollback state.
        """

        moment = _coerce_utc(now) if now is not None else _coerce_utc(self.clock())
        previous = self.phase_state(family, tier, format)
        preserved_green = last_green
        if preserved_green is None and previous is not None:
            preserved_green = previous.last_green
            if preserved_green is None and previous.phase == PHASE_STABLE:
                preserved_green = previous.target
        state = PhaseState(
            family=family,
            tier=tier,
            format=format,
            phase=PHASE_SHADOW,
            entered_at=moment,
            target=target,
            last_green=preserved_green,
        )
        self.entries[state.key] = state
        return state

    def advance(
        self,
        family: str,
        tier: str,
        format: str,
        gate_report: GateReport,
        *,
        target: str | None = None,
        shadow_comparison: dict | None = None,
        shadow_thresholds: ShadowThresholds | None = None,
        now: datetime | None = None,
    ) -> PhaseState:
        """Promote a key to the next phase, guarded by ``gate_report``.

        The next phase is the adjacent forward step (``SHADOW -> CANARY`` or
        ``CANARY -> STABLE``). The promotion is refused unless
        ``gate_report.decision`` is ``RELEASABLE`` and the report's coordinates
        match the key. Advancing a key that has no forward step (``STABLE`` or
        ``ROLLED_BACK``) raises :class:`IllegalTransitionError`; an unseeded key
        raises :class:`RolloutStateError` rather than creating implicit state.
        """

        from_phase = self.current_phase(family, tier, format)
        to_phase = _FORWARD_PHASE.get(from_phase)
        if to_phase is None:
            raise IllegalTransitionError(
                f"cannot advance {baseline_key(family, tier, format)} from "
                f"terminal phase {from_phase!r}"
            )
        reason, digest = _shadow_check(shadow_thresholds, shadow_comparison)
        if reason:
            self._require_releasable(family, tier, format, gate_report)
            current = self.entries[baseline_key(family, tier, format)]
            self.record_audit(
                RolloutAuditRecord(
                    family=family,
                    tier=tier,
                    format=format,
                    from_phase=from_phase,
                    to_phase=from_phase,
                    recorded_at=_coerce_utc(now or self.clock()),
                    gate_status="red",
                    outcome=reason.value,
                    gate_report_hash=gate_report.repro_hash,
                    baseline_key=current.key,
                    shadow_record_digest=digest,
                )
            )
            return current
        return self.transition(
            family,
            tier,
            format,
            to_phase,
            gate_report=gate_report,
            target=target,
            shadow_record_digest=digest,
            now=now,
        )

    def rollback(
        self,
        family: str,
        tier: str,
        format: str,
        *,
        gate_report: GateReport | None = None,
        detected_at: datetime | None = None,
        pointer_flipped_at: datetime | None = None,
        outcome: str = "rolled_back",
        shadow_record_digest: str | None = None,
        now: datetime | None = None,
    ) -> PhaseState:
        """Roll a live ``CANARY`` or ``STABLE`` key back to its last green target.

        Rollback is unguarded by a gate report -- it is the failure path -- but
        it is still only legal from a phase with something live. The rolled-back
        state's ``target`` reverts to ``last_green``.
        """

        return self.transition(
            family,
            tier,
            format,
            PHASE_ROLLED_BACK,
            gate_report=gate_report,
            detected_at=detected_at,
            pointer_flipped_at=pointer_flipped_at,
            outcome=outcome,
            shadow_record_digest=shadow_record_digest,
            now=now,
        )

    def transition(
        self,
        family: str,
        tier: str,
        format: str,
        to_phase: str,
        *,
        gate_report: GateReport | None = None,
        target: str | None = None,
        detected_at: datetime | None = None,
        pointer_flipped_at: datetime | None = None,
        outcome: str | None = None,
        now: datetime | None = None,
        shadow_record_digest: str | None = None,
    ) -> PhaseState:
        """Apply a single validated transition and return the new state.

        This is the core all mutations funnel through. It validates the
        ``(from_phase, to_phase)`` pair against :data:`LEGAL_TRANSITIONS`, then
        the gate guard, and only then replaces the stored entry -- so a rejected
        transition leaves the persisted state unchanged.
        """

        if shadow_record_digest is not None and (
            not isinstance(shadow_record_digest, str)
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", shadow_record_digest)
        ):
            raise RolloutStateError("invalid_shadow_digest")
        if to_phase not in PHASES:
            raise RolloutStateError(f"unknown target phase: {to_phase!r}")

        key = baseline_key(family, tier, format)
        current = self.entries.get(key)
        if current is None:
            raise RolloutStateError(
                f"rollout key must be seeded before transition: {key}"
            )
        from_phase = current.phase

        if (from_phase, to_phase) not in LEGAL_TRANSITIONS:
            raise IllegalTransitionError(
                f"illegal transition {from_phase!r} -> {to_phase!r} for {key}"
            )

        if to_phase in _GATE_GUARDED_PHASES:
            self._require_releasable(family, tier, format, gate_report)

        moment = _coerce_utc(now) if now is not None else _coerce_utc(self.clock())
        carried_target = (
            target
            if target is not None
            else (current.target if current is not None else None)
        )
        last_green = current.last_green if current is not None else None

        if to_phase == PHASE_STABLE:
            last_green = carried_target
        elif to_phase == PHASE_ROLLED_BACK:
            carried_target = last_green

        new_state = PhaseState(
            family=family,
            tier=tier,
            format=format,
            phase=to_phase,
            entered_at=moment,
            target=carried_target,
            last_green=last_green,
        )
        self.entries[key] = new_state
        pointer_name = "canary" if to_phase == PHASE_CANARY else "latest"
        pointer_target = (
            new_state.canary_pointer
            if pointer_name == "canary"
            else new_state.latest_pointer
        )
        latency: float | None = None
        if detected_at is not None and pointer_flipped_at is not None:
            latency = max(
                0.0,
                (
                    _coerce_utc(pointer_flipped_at) - _coerce_utc(detected_at)
                ).total_seconds(),
            )
        gate_status = (
            "green"
            if gate_report is not None
            and gate_report.decision == RELEASABLE
            and outcome not in tuple(reason.value for reason in ShadowHoldReason)
            else "red"
        )
        self.audit_records.append(
            RolloutAuditRecord(
                family=family,
                tier=tier,
                format=format,
                from_phase=from_phase,
                to_phase=to_phase,
                recorded_at=moment,
                gate_status=gate_status,
                outcome=outcome or f"{from_phase}_to_{to_phase}",
                pointer_name=pointer_name,
                pointer_target=pointer_target,
                gate_report_hash=(
                    gate_report.repro_hash if gate_report is not None else None
                ),
                baseline_key=key,
                rollback_latency_seconds=latency,
                shadow_record_digest=shadow_record_digest,
            )
        )
        return new_state

    def _require_releasable(
        self,
        family: str,
        tier: str,
        format: str,
        gate_report: GateReport | None,
    ) -> None:
        if gate_report is None:
            raise GateNotReleasableError(
                "a gate report is required to promote "
                f"{baseline_key(family, tier, format)}"
            )
        report_key = baseline_key(
            gate_report.family, gate_report.tier, gate_report.format
        )
        if report_key != baseline_key(family, tier, format):
            raise RolloutStateError(
                "gate report coordinates "
                f"{report_key} do not match rollout key "
                f"{baseline_key(family, tier, format)}"
            )
        if gate_report.decision != RELEASABLE:
            raise GateNotReleasableError(
                f"gate decision is {gate_report.decision!r}, expected {RELEASABLE!r}"
            )

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return the stable JSON-compatible document for the whole machine."""

        return {
            "schema_version": ROLLOUT_STATE_SCHEMA_VERSION,
            "audit": [record.to_dict() for record in self.audit_records],
            "entries": {
                key: state.to_dict() for key, state in sorted(self.entries.items())
            },
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        dwell_windows: Mapping[str, int | None] | None = None,
        clock: Clock | None = None,
    ) -> "RolloutStateMachine":
        """Restore a machine from its JSON-compatible document."""

        version = data.get("schema_version")
        if version != ROLLOUT_STATE_SCHEMA_VERSION:
            raise RolloutStateError(
                f"unsupported rollout state schema_version: {version!r}"
            )
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, Mapping):
            raise RolloutStateError("rollout state 'entries' must be an object")
        entries: dict[str, PhaseState] = {}
        for stored_key, payload in raw_entries.items():
            if not isinstance(payload, Mapping):
                raise RolloutStateError(
                    f"rollout entry {stored_key!r} must be an object"
                )
            state = PhaseState.from_dict(payload)
            if str(stored_key) != state.key:
                raise RolloutStateError(
                    f"rollout entry key mismatch: {stored_key!r} != {state.key!r}"
                )
            entries[state.key] = state
        raw_audit = data.get("audit", [])
        if not isinstance(raw_audit, Sequence) or isinstance(
            raw_audit, (str, bytes, bytearray)
        ):
            raise RolloutStateError("rollout state 'audit' must be an array")
        audit_records = []
        for payload in raw_audit:
            if not isinstance(payload, Mapping):
                raise RolloutStateError("rollout audit entries must be objects")
            record = RolloutAuditRecord.from_dict(payload)
            if record.key not in entries:
                raise RolloutStateError(
                    f"rollout audit references missing key: {record.key}"
                )
            audit_records.append(record)
        machine = cls(
            entries=entries,
            audit_records=audit_records,
            dwell_windows=dict(dwell_windows or DEFAULT_DWELL_WINDOWS),
            clock=clock or _utcnow,
        )
        return machine

    def to_json(self) -> str:
        """Return the machine's canonical, sorted JSON document."""

        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def load(
        cls,
        path: str | Path = ROLLOUT_STATE_PATH,
        *,
        dwell_windows: Mapping[str, int | None] | None = None,
        clock: Clock | None = None,
    ) -> "RolloutStateMachine":
        """Load and validate a committed rollout state document."""

        state_path = Path(path)
        with state_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, Mapping):
            raise RolloutStateError(f"{state_path} must contain a JSON object")
        return cls.from_dict(payload, dwell_windows=dwell_windows, clock=clock)

    def save(self, path: str | Path = ROLLOUT_STATE_PATH) -> Path:
        """Write the machine to ``path`` with deterministic formatting."""

        return _write_text_atomic(Path(path), self.to_json())

    def copy(self) -> "RolloutStateMachine":
        """Return a deep copy of the machine, sharing the clock callable."""

        return RolloutStateMachine(
            entries={key: replace(state) for key, state in self.entries.items()},
            audit_records=[replace(record) for record in self.audit_records],
            dwell_windows=copy.deepcopy(dict(self.dwell_windows)),
            clock=self.clock,
        )

    def audit_to_dict(self) -> dict[str, Any]:
        """Return the reconstructable rollout audit document."""

        return {
            "mean_rollback_latency_seconds": self.mean_rollback_latency_seconds(),
            "records": [record.to_dict() for record in self.audit_records],
            "schema_version": ROLLOUT_AUDIT_SCHEMA_VERSION,
            "state_hash": stable_hash(self.to_dict()),
        }

    def save_audit(self, path: str | Path) -> Path:
        """Write rollout audit evidence with deterministic formatting."""

        return _write_text_atomic(
            Path(path),
            json.dumps(self.audit_to_dict(), indent=2, sort_keys=True) + "\n",
        )


@dataclass
class RolloutCoordinator:
    """Apply already-scored phase gates and execute local pointer actions.

    The coordinator does not calculate regression tolerances. It trusts only a
    self-consistent :class:`GateReport` produced by ``ReleaseGate`` and treats
    every non-``RELEASABLE`` canary result as fail-closed. Pointer mutations are
    injected callbacks so tests and read-only replay remain fully offline.
    """

    machine: RolloutStateMachine
    canary_action: PointerAction | None = None
    stable_action: PointerAction | None = None
    rollback_action: PointerAction | None = None

    def apply_gate(
        self,
        family: str,
        tier: str,
        format: str,
        gate_report: GateReport,
        *,
        now: datetime | None = None,
        shadow_thresholds: ShadowThresholds | None = None,
        shadow_comparison: dict | None = None,
    ) -> GateApplication:
        """Apply one phase gate, promoting or rolling back atomically."""

        state = self.machine.phase_state(family, tier, format)
        if state is None:
            raise RolloutStateError(
                f"rollout key must be seeded before applying a gate: "
                f"{baseline_key(family, tier, format)}"
            )
        self._require_report(state, gate_report)
        detected_at = (
            _coerce_utc(now) if now is not None else _coerce_utc(self.machine.clock())
        )
        expired = self.machine.dwell_expired(
            family,
            tier,
            format,
            now=detected_at,
        )

        reason, digest = _shadow_check(shadow_thresholds, shadow_comparison)
        hold_shadow = state.phase == PHASE_SHADOW and (
            gate_report.decision != RELEASABLE or expired or reason
        )
        hold_canary = (
            state.phase == PHASE_CANARY
            and reason == ShadowHoldReason.MISSING
            and gate_report.decision == RELEASABLE
            and not expired
        )
        if hold_shadow or hold_canary:
            outcome = (
                reason.value
                if reason
                else (
                    "shadow_dwell_expired" if expired else "shadow_gate_not_releasable"
                )
            )
            record = RolloutAuditRecord(
                family=family,
                tier=tier,
                format=format,
                from_phase=state.phase,
                to_phase=state.phase,
                recorded_at=detected_at,
                gate_status="red",
                outcome=outcome,
                pointer_name="latest",
                pointer_target=state.latest_pointer,
                gate_report_hash=gate_report.repro_hash,
                baseline_key=state.key,
                shadow_record_digest=digest,
            )
            self.machine.record_audit(record)
            return GateApplication(action="hold", state=state, audit_record=record)

        if state.phase == PHASE_SHADOW:
            self._require_rollout_targets(state)
            if self.canary_action is not None:
                pointer_target = self.canary_action(state, gate_report)
                self._require_pointer_target(
                    pointer_target,
                    state.target,
                    pointer_name="canary",
                )
            advanced = self.machine.transition(
                family,
                tier,
                format,
                PHASE_CANARY,
                gate_report=gate_report,
                shadow_record_digest=digest,
                now=detected_at,
            )
            return GateApplication(
                action="canary",
                state=advanced,
                audit_record=self.machine.audit_records[-1],
            )

        if state.phase == PHASE_CANARY:
            if gate_report.decision != RELEASABLE or expired or reason:
                return self._rollback(
                    state,
                    gate_report,
                    detected_at=detected_at,
                    expired=expired,
                    # A failed gate is the primary cause; the digest still binds
                    # any shadow evidence supplied with it.
                    shadow_reason=reason
                    if gate_report.decision == RELEASABLE
                    else None,
                    shadow_digest=digest,
                )

            self._require_rollout_targets(state)
            if self.stable_action is None:
                raise RolloutStateError(
                    "a stable pointer action is required before CANARY -> STABLE"
                )
            pointer_target = self.stable_action(state, gate_report)
            self._require_pointer_target(
                pointer_target,
                state.target,
                pointer_name="latest",
            )
            advanced = self.machine.transition(
                family,
                tier,
                format,
                PHASE_STABLE,
                gate_report=gate_report,
                shadow_record_digest=digest,
                now=detected_at,
            )
            return GateApplication(
                action="stable",
                state=advanced,
                audit_record=self.machine.audit_records[-1],
            )

        raise IllegalTransitionError(
            f"cannot apply a phase gate in terminal phase {state.phase!r}"
        )

    def _rollback(
        self,
        state: PhaseState,
        gate_report: GateReport,
        *,
        detected_at: datetime,
        expired: bool,
        shadow_reason: ShadowHoldReason | None = None,
        shadow_digest: str | None = None,
    ) -> GateApplication:
        if self.rollback_action is None:
            raise RolloutStateError(
                "a rollback pointer action is required for a failed canary gate"
            )
        self._require_rollout_targets(state)
        pointer_target = self.rollback_action(state, gate_report)
        self._require_pointer_target(
            pointer_target,
            state.last_green,
            pointer_name="latest",
        )
        pointer_flipped_at = _coerce_utc(self.machine.clock())
        window = self.machine.dwell_windows.get(PHASE_CANARY)
        latency = max(
            0.0,
            (pointer_flipped_at - detected_at).total_seconds(),
        )
        within_window = window is None or latency <= float(window)
        if expired:
            outcome = "canary_dwell_expired_rollback"
        elif shadow_reason is not None:
            outcome = shadow_reason.value
        elif within_window:
            outcome = "canary_gate_regression_rollback"
        else:
            outcome = "canary_gate_regression_rollback_late"
        rolled_back = self.machine.rollback(
            state.family,
            state.tier,
            state.format,
            gate_report=gate_report,
            detected_at=detected_at,
            pointer_flipped_at=pointer_flipped_at,
            outcome=outcome,
            now=pointer_flipped_at,
            shadow_record_digest=shadow_digest,
        )
        return GateApplication(
            action="rolled_back" if within_window else "rolled_back_late",
            state=rolled_back,
            audit_record=self.machine.audit_records[-1],
        )

    @staticmethod
    def _require_report(state: PhaseState, gate_report: GateReport) -> None:
        report_key = baseline_key(
            gate_report.family,
            gate_report.tier,
            gate_report.format,
        )
        if report_key != state.key:
            raise RolloutStateError(
                f"gate report coordinates {report_key} do not match {state.key}"
            )
        if gate_report.decision not in {RELEASABLE, QUARANTINED}:
            raise RolloutStateError(f"unknown gate decision: {gate_report.decision!r}")
        if gate_report.recompute_repro_hash() != gate_report.repro_hash:
            raise RolloutStateError("gate report reproducibility hash is invalid")
        if gate_report.decision == RELEASABLE:
            phase_gates = {
                check.gate: check.passed for check in gate_report.gate_results
            }
            missing_or_failed = [
                gate
                for gate in _REQUIRED_PHASE_GATES
                if phase_gates.get(gate) is not True
            ]
            if missing_or_failed:
                raise RolloutStateError(
                    "releasable phase report lacks passing checks for: "
                    + ", ".join(missing_or_failed)
                )

    @staticmethod
    def _require_rollout_targets(state: PhaseState) -> None:
        if not state.target:
            raise RolloutStateError(f"rollout target is missing for {state.key}")
        if not state.last_green:
            raise RolloutStateError(f"last-green target is missing for {state.key}")

    @staticmethod
    def _require_pointer_target(
        actual: str,
        expected: str | None,
        *,
        pointer_name: str,
    ) -> None:
        if not actual or actual != expected:
            raise RolloutStateError(
                f"{pointer_name} pointer action returned {actual!r}, "
                f"expected {expected!r}"
            )


# -- gate-regression decision ------------------------------------------------
#
# The policy layer that scores a candidate against the committed last-green
# baseline and says whether the rollout should hold, advance, or roll back.
# It is pure: it reads committed state and returns a verdict, and never flips a
# pointer or mutates the machine. ``RolloutCoordinator`` is what acts on it.

ROLLBACK_AUDIT_SCHEMA_VERSION = 1

#: Rollback decisions. Named ``DECISION_*`` because bare ``HOLD`` is already
#: taken in ``openmed.eval`` by the champion/challenger promotion verdicts,
#: which are a different judgement on a different comparison.
DECISION_HOLD = "HOLD"
DECISION_ADVANCE = "ADVANCE"
DECISION_ROLLBACK = "ROLLBACK"

#: Every decision :func:`decide_rollback` can return.
ROLLBACK_DECISIONS: tuple[str, ...] = (
    DECISION_ADVANCE,
    DECISION_HOLD,
    DECISION_ROLLBACK,
)

#: Labels whose recall is monitored for rollback. Sourced from the release-gate
#: definition so this and G7 never drift.
MONITORED_RECALL_LABELS = _G1_G2_LABELS

#: Metric names carried into the baseline diff.
RECALL_METRIC_PREFIX = "per_label_recall"
LEAKAGE_METRIC = "residual_leakage_rate"

#: Leakage has no tolerance band: G7 treats *any* residual-leakage increase over
#: baseline as a violation, so the rollback decision uses the same zero
#: tolerance rather than inventing a second, looser rule.
LEAKAGE_REGRESSION_TOLERANCE = 0.0


class MissingLastGreenError(RolloutStateError):
    """Raised when a rollback is decided but no last-green target is committed."""


@dataclass(frozen=True)
class MetricRegression:
    """One monitored metric that regressed past its tolerance."""

    metric: str
    baseline: float
    current: float
    #: Regression magnitude in the *worsening* direction, always positive here.
    drop: float
    tolerance: float
    direction: str

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-ready payload."""

        return {
            "baseline": self.baseline,
            "current": self.current,
            "direction": self.direction,
            "drop": self.drop,
            "metric": self.metric,
            "tolerance": self.tolerance,
        }


@dataclass(frozen=True)
class RollbackAuditRecord:
    """PHI-free evidence for one rollback decision.

    Carries metric names, numeric deltas, store keys and hashes only. Label
    names are gate categories such as ``SSN``; no span text, offset or document
    content is recorded.
    """

    decision: str
    key: str
    repo_id: str
    report_hash: str
    baseline_key: str | None
    target: str | None
    regressions: tuple[MetricRegression, ...] = ()
    compared_metrics: tuple[str, ...] = ()
    schema_version: int = ROLLBACK_AUDIT_SCHEMA_VERSION
    shadow_record_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-ready payload."""

        return {
            **(
                {"shadow_record_digest": self.shadow_record_digest}
                if self.shadow_record_digest is not None
                else {}
            ),
            "baseline_key": self.baseline_key,
            "compared_metrics": list(self.compared_metrics),
            "decision": self.decision,
            "key": self.key,
            "regressions": [row.to_dict() for row in self.regressions],
            "repo_id": self.repo_id,
            "report_hash": self.report_hash,
            "schema_version": self.schema_version,
            "target": self.target,
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Return the record's canonical, sorted JSON document."""

        return json.dumps(self.to_dict(), indent=indent, sort_keys=True) + "\n"


@dataclass(frozen=True)
class RollbackDecision:
    """Verdict for one candidate, plus the evidence it was derived from."""

    decision: str
    target: str | None
    reasons: tuple[str, ...]
    audit_record: RollbackAuditRecord
    diff: BenchmarkHistoryDiff

    @property
    def rolled_back(self) -> bool:
        """Return whether the candidate must be repointed to last-green."""

        return self.decision == DECISION_ROLLBACK

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-ready payload."""

        return {
            "audit_record": self.audit_record.to_dict(),
            "decision": self.decision,
            "diff": self.diff.to_dict(),
            "reasons": list(self.reasons),
            "target": self.target,
        }


def decide_rollback(
    current_report: GateReport,
    baseline: Any = None,
    rollout_state: "RolloutStateMachine | PhaseState | None" = None,
    *,
    baseline_path: str | Path = BASELINE_PATH,
    shadow_thresholds: ShadowThresholds | None = None,
    shadow_comparison: dict | None = None,
) -> RollbackDecision:
    """Decide whether a candidate holds, advances, or rolls back.

    The decision is pure and offline: it is reconstructable from *current_report*
    plus the committed baseline and rollout state, with no live API call and no
    mutation of either store. It computes the verdict and its audit record; the
    actual pointer flip belongs to :class:`RolloutCoordinator`.

    ``ROLLBACK`` wins over everything -- a candidate that regresses a monitored
    metric past tolerance never advances, even when its own gate is
    ``RELEASABLE``. ``ADVANCE`` requires a ``RELEASABLE`` decision; anything
    else holds.

    *baseline* accepts anything :func:`~openmed.eval.history.diff_against_baseline`
    resolves -- a baseline store, a single entry, a metrics payload, or a JSON
    path. When omitted the committed store at *baseline_path* is read and keyed
    by the report's own ``family::tier::format``.

    *rollout_state* is a :class:`RolloutStateMachine` (keyed by the report's own
    coordinates) or an already-resolved :class:`PhaseState`. It supplies the
    rollback target: ``last_green`` is read from committed state and returned
    verbatim, never parsed out of a repo name.

    Only metrics present in *both* the report and the baseline are compared. A
    baseline entry that tracks a different metric surface yields ``HOLD`` rather
    than a false clean bill. ``compared_metrics`` on the audit record names
    exactly what was scored, so a no-op comparison is visible in the evidence
    and can never authorize an advance.

    Raises:
        RolloutStateError: if the report's reproducibility hash does not
            recompute, or its decision is not a known gate decision.
        MissingLastGreenError: if a rollback is decided for a key with no
            committed ``last_green`` target.
        ~openmed.core.baseline.BaselineMiss: if the committed baseline has no
            entry for the report's key. A regression cannot be scored without a
            last-green baseline, so this refuses rather than advancing.
    """

    report_key = baseline_key(
        current_report.family,
        current_report.tier,
        current_report.format,
    )
    if current_report.decision not in {RELEASABLE, QUARANTINED}:
        raise RolloutStateError(f"unknown gate decision: {current_report.decision!r}")
    # Recompute rather than trust the stored hash: a report whose evidence has
    # been edited under a stale hash must not be able to authorise an advance.
    report_hash = current_report.recompute_repro_hash()
    if report_hash != current_report.repro_hash:
        raise RolloutStateError("gate report reproducibility hash is invalid")

    state = _resolve_phase_state(rollout_state, current_report, report_key)
    diff = diff_against_baseline(
        _monitored_metrics_payload(current_report),
        baseline,
        baseline_path=baseline_path,
        rank_limit=None,
    )
    regressions = _monitored_regressions(diff)
    compared = tuple(sorted(diff.metrics))

    shadow_reason, shadow_digest = _shadow_check(shadow_thresholds, shadow_comparison)
    reasons: list[str] = []
    target: str | None = None
    if regressions:
        decision = DECISION_ROLLBACK
        target = _require_last_green(state, report_key)
        for row in regressions:
            reasons.append(
                f"{row.metric} regressed by {row.drop:.6g} "
                f"(baseline={row.baseline:.6g} current={row.current:.6g}) "
                f"beyond tolerance {row.tolerance:.6g}"
            )
    elif shadow_reason:
        if (
            shadow_reason != ShadowHoldReason.MISSING
            and state
            and state.phase in (PHASE_CANARY, PHASE_STABLE)
        ):
            decision = DECISION_ROLLBACK
            target = _require_last_green(state, report_key)
        else:
            decision = DECISION_HOLD
        reasons.append(shadow_reason.value)
    elif not compared:
        decision = DECISION_HOLD
        reasons.append(
            "no monitored metrics overlap the current report and baseline; "
            "refusing to advance"
        )
    elif current_report.decision == RELEASABLE:
        decision = DECISION_ADVANCE
        reasons.append(
            f"no monitored regression across {len(compared)} metric(s) and the "
            f"phase gate is {RELEASABLE}"
        )
    else:
        decision = DECISION_HOLD
        reasons.append(
            f"no monitored regression, but the phase gate is "
            f"{current_report.decision!r} rather than {RELEASABLE}"
        )

    audit_record = RollbackAuditRecord(
        decision=decision,
        key=report_key,
        repo_id=current_report.repo_id,
        report_hash=report_hash,
        baseline_key=diff.baseline_key,
        target=target,
        regressions=tuple(regressions),
        compared_metrics=compared,
        shadow_record_digest=shadow_digest,
    )
    return RollbackDecision(
        decision=decision,
        target=target,
        reasons=tuple(reasons),
        audit_record=audit_record,
        diff=diff,
    )


def _monitored_metrics_payload(report: GateReport) -> dict[str, Any]:
    """Return the report's monitored metrics in baseline-diff shape.

    Only the monitored axes are carried, so the diff -- and every audit record
    derived from it -- stays scoped to per-label recall and residual leakage.
    """

    return {
        "family": report.family,
        "tier": report.tier,
        "format": report.format,
        "metrics": {
            RECALL_METRIC_PREFIX: {
                label: float(value)
                for label, value in sorted(report.per_label_recall.items())
                if label in MONITORED_RECALL_LABELS
            },
            LEAKAGE_METRIC: float(report.residual_leakage_rate),
        },
    }


def _monitored_regressions(
    diff: BenchmarkHistoryDiff,
) -> list[MetricRegression]:
    """Return every monitored metric that regressed past its tolerance."""

    rows: list[MetricRegression] = []
    for metric in sorted(diff.metrics):
        delta = diff.metrics[metric]
        if delta.verdict != REGRESSION:
            continue
        if metric.startswith(f"{RECALL_METRIC_PREFIX}."):
            tolerance = G7_RECALL_DROP_LIMIT
        elif metric == LEAKAGE_METRIC:
            tolerance = LEAKAGE_REGRESSION_TOLERANCE
        else:
            continue
        drop = (
            delta.baseline - delta.current
            if delta.direction == HIGHER_IS_BETTER
            else delta.current - delta.baseline
        )
        if drop > tolerance:
            rows.append(
                MetricRegression(
                    metric=metric,
                    baseline=delta.baseline,
                    current=delta.current,
                    drop=drop,
                    tolerance=tolerance,
                    direction=delta.direction,
                )
            )
    return rows


def _resolve_phase_state(
    rollout_state: "RolloutStateMachine | PhaseState | None",
    report: GateReport,
    report_key: str,
) -> PhaseState | None:
    if rollout_state is None:
        return None
    if isinstance(rollout_state, PhaseState):
        if rollout_state.key != report_key:
            raise RolloutStateError(
                f"gate report coordinates {report_key} do not match {rollout_state.key}"
            )
        return rollout_state
    if isinstance(rollout_state, RolloutStateMachine):
        return rollout_state.phase_state(report.family, report.tier, report.format)
    raise TypeError(
        "rollout_state must be a RolloutStateMachine, a PhaseState, or None"
    )


def _require_last_green(state: PhaseState | None, report_key: str) -> str:
    if state is None:
        raise MissingLastGreenError(
            f"rollback requires a seeded rollout key: {report_key}"
        )
    if not state.last_green:
        raise MissingLastGreenError(f"last-green target is missing for {report_key}")
    return state.last_green


__all__ = [
    "DECISION_ADVANCE",
    "DECISION_HOLD",
    "DECISION_ROLLBACK",
    "DEFAULT_DWELL_WINDOWS",
    "LEAKAGE_METRIC",
    "LEAKAGE_REGRESSION_TOLERANCE",
    "LEGAL_TRANSITIONS",
    "MONITORED_RECALL_LABELS",
    "PHASES",
    "PHASE_CANARY",
    "PHASE_ROLLED_BACK",
    "PHASE_SHADOW",
    "PHASE_STABLE",
    "RECALL_METRIC_PREFIX",
    "ROLLBACK_AUDIT_SCHEMA_VERSION",
    "ROLLBACK_DECISIONS",
    "ROLLOUT_AUDIT_SCHEMA_VERSION",
    "ROLLOUT_STATE_PATH",
    "ROLLOUT_STATE_SCHEMA_VERSION",
    "GateNotReleasableError",
    "GateApplication",
    "IllegalTransitionError",
    "MetricRegression",
    "MissingLastGreenError",
    "PhaseState",
    "RollbackAuditRecord",
    "RollbackDecision",
    "RolloutAuditRecord",
    "RolloutCoordinator",
    "RolloutError",
    "RolloutStateError",
    "RolloutStateMachine",
    "ShadowSuiteComparison",
    "ShadowThresholds",
    "ShadowHoldReason",
    "decide_rollback",
    "run_shadow_comparison",
]

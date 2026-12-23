"""Optional, in-memory counts of closed-vocabulary human-factors use errors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from threading import Lock

from openmed.core.intended_use import RegulatoryTier, load_intended_use_registry
from openmed.core.no_phi_telemetry import (
    MAX_COUNTER_VALUE,
    MAX_SNAPSHOT_SAMPLES,
    _use_error_sink,
)


class UseErrorCode(StrEnum):
    """Stable event codes shared by safety primitives and kit integrations."""

    ACKNOWLEDGEMENT_SKIPPED = "acknowledgement_skipped"
    RESTRICTED_CAPABILITY_REFUSED = "restricted_capability_refused"
    EXPORT_BEFORE_REVIEW = "export_before_review"


class UseErrorRecorder:
    """Aggregate counts in memory with no event log, persistence or transport."""

    def __init__(self) -> None:
        self._counts: Counter[tuple[str, str, str]] = Counter()
        self._lock = Lock()

    def record(
        self, code: UseErrorCode | str, capability: str, tier: RegulatoryTier | str
    ) -> None:
        """Record one event using only registered codes and a known tier.

        Args:
            code: A closed :class:`UseErrorCode` value.
            capability: A registered capability code or entry point, or the
                generic ``clinician_mode`` or ``notice`` check.
            tier: The regulatory tier. For a registered capability it must
                equal the declared tier.

        Raises:
            ValueError: With a controlled code when a dimension is unknown, the
                tier contradicts the registry or a bound is reached. The
                message never echoes the rejected value.
        """
        try:
            code = UseErrorCode(code)
            tier = RegulatoryTier(tier)
        except (TypeError, ValueError):
            raise ValueError("unknown_use_error_dimension") from None
        registry = load_intended_use_registry()
        if type(capability) is not str:
            raise ValueError("unknown_use_error_capability")
        capability = registry.entry_points.get(capability, capability)
        declaration = registry.declarations.get(capability)
        if declaration is None and capability not in {"clinician_mode", "notice"}:
            raise ValueError("unknown_use_error_capability")
        if declaration is not None and declaration.regulatory_tier != tier:
            raise ValueError("use_error_tier_mismatch")
        key = (code.value, capability, tier.value)
        with self._lock:
            if key not in self._counts and len(self._counts) >= MAX_SNAPSHOT_SAMPLES:
                raise ValueError("use_error_dimension_limit")
            if self._counts[key] >= MAX_COUNTER_VALUE:
                raise ValueError("use_error_counter_limit")
            self._counts[key] += 1

    @contextmanager
    def capture(self) -> Iterator[UseErrorRecorder]:
        """Count primitive refusals in this context until the block exits.

        Yields:
            This recorder. Events reported by safety primitives in this
            context, and in contexts copied from it, are counted until exit.
        """
        active = True

        def record(code: str, capability: str, tier: str) -> None:
            if not active:
                return
            try:
                self.record(code, capability, tier)
            except ValueError:
                # Counting is best-effort: an unregistered host capability or
                # a bound must never replace the primitive's own refusal code.
                return

        token = _use_error_sink.set(record)
        try:
            yield self
        finally:
            active = False
            _use_error_sink.reset(token)

    def snapshot(self) -> dict:
        """Return a detached, sorted snapshot with counts and bounded dimensions.

        Returns:
            ``schema_version`` and a list of ``code``, ``capability``, ``tier``
            and ``count`` entries; no timestamps, identifiers or content.
        """
        with self._lock:
            return {
                "schema_version": 1,
                "counts": [
                    {
                        "code": code,
                        "capability": capability,
                        "tier": tier,
                        "count": count,
                    }
                    for (code, capability, tier), count in sorted(self._counts.items())
                ],
            }

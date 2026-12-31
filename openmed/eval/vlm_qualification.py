"""Versioned qualification profiles, runner and reports for local edge VLMs.

A profile is registered before any inference. It names the exact model and
preprocessing digests it applies to, the task families it covers, how many
synthetic cases each family runs, the per-family gates and optional device
gates. :func:`run_vlm_qualification` executes a profile's cases through
:func:`~openmed.multimodal.vision.providers.base.run_local_vlm` and returns a
:class:`VLMQualificationReport` bound to the provider's digests.

Profiles and reports hold counts, rates, thresholds, controlled codes and
digests only: never prompts, images, expected answers, identifiers or generated
text. Passing a profile is an engineering check on the declared cases, not
clinical validation.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final

from openmed.core.errors import LegacyRootedError

if TYPE_CHECKING:
    from openmed.multimodal.vision.providers.base import (
        EdgeVLMProvider,
        LocalProviderMetadata,
        VLMRequest,
    )

__all__ = [
    "VLM_QUALIFICATION_PROFILE_SCHEMA",
    "VLM_QUALIFICATION_PROFILE_SCHEMA_VERSION",
    "VLM_QUALIFICATION_REPORT_SCHEMA",
    "VLM_QUALIFICATION_REPORT_SCHEMA_VERSION",
    "VLMCaseKind",
    "VLMFamilyGates",
    "VLMFamilyProfile",
    "VLMGateEvaluation",
    "VLMGateVerdict",
    "VLMQualificationCase",
    "VLMQualificationError",
    "VLMQualificationProfile",
    "VLMQualificationReport",
    "VLMReportCheck",
    "VLMTaskFamily",
    "load_vlm_qualification_cases",
    "load_vlm_qualification_profile",
    "load_vlm_qualification_report",
    "run_vlm_qualification",
    "vlm_case_set_digest",
]

VLM_QUALIFICATION_PROFILE_SCHEMA_VERSION: Final = "openmed.vlm.qualification_profile.v1"
VLM_QUALIFICATION_PROFILE_SCHEMA: Final = "vlm_qualification_profile.schema.json"
VLM_QUALIFICATION_REPORT_SCHEMA_VERSION: Final = "openmed.vlm.qualification_report.v1"
VLM_QUALIFICATION_REPORT_SCHEMA: Final = "vlm_qualification_report.schema.json"
MAX_PROFILE_BYTES: Final = 256 * 1024
MAX_REPORT_BYTES: Final = 1024 * 1024
MAX_CASE_MANIFEST_BYTES: Final = 16 * 1024 * 1024
MAX_CASES: Final = 4096
MAX_CASE_IMAGE_BYTES: Final = 1024 * 1024 * 1024
_CASE_SET_DOMAIN: Final = "openmed.vlm.case_set.v1"
_DIGEST_CHARACTERS: Final = frozenset("0123456789abcdef")
_DEVICE_GATES: Final = (
    "warm_p95_latency_seconds_max",
    "cold_first_request_seconds_max",
    "peak_runtime_memory_gib_max",
    "peak_process_rss_gib_max",
)


class VLMQualificationError(ValueError, LegacyRootedError):
    """Value-free VLM qualification failure carrying a controlled reason code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class VLMTaskFamily(str, Enum):
    """Closed vocabulary of VLM task families a profile can qualify."""

    PHOTO_QA = "photo_qa"
    CXR_REPORT_ASSIST = "cxr_report_assist"
    RETRIEVAL = "retrieval"
    DOCUMENT = "document"


class VLMGateVerdict(str, Enum):
    """Outcome of one gate: device gates are skipped unless enabled."""

    PASS = "pass"
    FAIL = "fail"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class VLMFamilyGates:
    """Per-family gates; ``None`` means the family declares no such cases.

    Args:
        accuracy_min: Minimum fraction of accuracy cases answered correctly on
            every repeat.
        identifier_leaks_max: Maximum identifier cases whose synthetic
            identifier survives in released text.
        invalid_input_abstention_min: Minimum fraction of invalid inputs that
            abstain.
        repeat_parity_min: Minimum fraction of accuracy cases whose repeats
            all produce the same output.
    """

    accuracy_min: float
    identifier_leaks_max: int | None
    invalid_input_abstention_min: float | None
    repeat_parity_min: float


@dataclass(frozen=True, slots=True)
class VLMFamilyProfile:
    """Declared cases and gates for one task family.

    Args:
        family: Task family.
        scoring: Controlled scoring rule for accuracy cases.
        accuracy_cases: Number of preregistered accuracy cases.
        identifier_cases: Number of preregistered identifier-leakage cases.
        invalid_input_cases: Number of preregistered invalid inputs.
        gates: Gates applied to this family's measurements.
    """

    family: VLMTaskFamily
    scoring: str
    accuracy_cases: int
    identifier_cases: int
    invalid_input_cases: int
    gates: VLMFamilyGates


@dataclass(frozen=True, slots=True)
class VLMGateEvaluation:
    """Gate verdicts keyed ``<family>.<gate>``, ``overall.<gate>`` or ``device.<gate>``.

    Args:
        verdicts: Read-only mapping from gate key to verdict.
        passed: True when no evaluated gate failed and at least one ran.
    """

    verdicts: Mapping[str, VLMGateVerdict]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready copy with sorted gate keys."""
        return {
            "passed": self.passed,
            "verdicts": {
                key: self.verdicts[key].value for key in sorted(self.verdicts)
            },
        }


@dataclass(frozen=True, slots=True)
class VLMQualificationProfile:
    """Validated, immutable profile backed by its canonical JSON payload.

    Build one with :meth:`from_dict`, :meth:`from_json` or
    :func:`load_vlm_qualification_profile`. Every constructor validates against
    the published JSON Schema and the cross-field rules below, and fails with a
    value-free :class:`VLMQualificationError`.

    Cross-field rules:
        * ``model.model_digest`` and ``model.preprocessing_digest`` are required.
        * A family declares an identifier or invalid-input gate exactly when it
          declares cases of that kind.
        * At least one family measures identifier leakage and at least one
          measures invalid-input abstention.
    """

    _payload: str = field(repr=False)

    def __post_init__(self) -> None:
        if type(self._payload) is not str:
            raise VLMQualificationError("profile_schema_invalid")
        data = _parse(self._payload)
        _validate(data)
        if _canonical(data) != self._payload:
            raise VLMQualificationError("profile_not_canonical")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VLMQualificationProfile:
        """Validate a profile mapping and return the immutable profile.

        Args:
            payload: Parsed profile document.

        Raises:
            VLMQualificationError: ``profile_digests_missing`` when the model or
                preprocessing digest is absent or malformed,
                ``profile_schema_invalid`` for any other schema violation, or a
                specific cross-field code.
        """
        data = _plain(payload)
        _validate(data)
        return cls(_canonical(data))

    @classmethod
    def from_json(cls, text: str | bytes) -> VLMQualificationProfile:
        """Parse strict JSON (no duplicate keys or non-finite numbers)."""
        if type(text) not in (str, bytes):
            raise VLMQualificationError("profile_invalid_json")
        if len(text) > MAX_PROFILE_BYTES:
            raise VLMQualificationError("profile_too_large")
        return cls.from_dict(_parse(text))

    @property
    def digest(self) -> str:
        """Return the SHA-256 of the canonical profile JSON."""
        return hashlib.sha256(self._payload.encode("utf-8")).hexdigest()

    @property
    def profile_id(self) -> str:
        """Return the controlled profile identifier."""
        return str(self._data["profile_id"])

    @property
    def profile_version(self) -> str:
        """Return the semantic profile version."""
        return str(self._data["profile_version"])

    @property
    def model_digest(self) -> str:
        """Return the model digest the profile qualifies."""
        return str(self._data["model"]["model_digest"])

    @property
    def preprocessing_digest(self) -> str:
        """Return the preprocessing digest the profile qualifies."""
        return str(self._data["model"]["preprocessing_digest"])

    @property
    def max_output_tokens(self) -> int:
        """Return the generation token ceiling used for every case."""
        return int(self._data["generation"]["max_output_tokens"])

    @property
    def seed(self) -> int:
        """Return the fixed generation seed."""
        return int(self._data["generation"]["seed"])

    @property
    def repeats(self) -> int:
        """Return how many times each accuracy case runs."""
        return int(self._data["generation"]["repeats"])

    @property
    def families(self) -> tuple[VLMTaskFamily, ...]:
        """Return the declared task families in vocabulary order."""
        declared = self._data["families"]
        return tuple(f for f in VLMTaskFamily if f.value in declared)

    @property
    def overall_accuracy_min(self) -> float | None:
        """Return the optional accuracy floor across every family."""
        value = self._data.get("overall_gates", {}).get("accuracy_min")
        return None if value is None else float(value)

    @property
    def device_gates(self) -> Mapping[str, float]:
        """Return declared device thresholds; empty when none are declared."""
        declared = self._data.get("device_gates", {})
        return MappingProxyType(
            {key: float(declared[key]) for key in _DEVICE_GATES if key in declared}
        )

    @property
    def case_set_digest(self) -> str | None:
        """Return the optional digest binding one exact case manifest."""
        value = self._data.get("case_set_digest")
        return None if value is None else str(value)

    def family(self, family: VLMTaskFamily) -> VLMFamilyProfile:
        """Return one declared family's cases and gates.

        Raises:
            VLMQualificationError: ``family_not_declared``.
        """
        if not isinstance(family, VLMTaskFamily) or family not in self.families:
            raise VLMQualificationError("family_not_declared")
        row = self._data["families"][family.value]
        gates = row["gates"]
        return VLMFamilyProfile(
            family=family,
            scoring=row["scoring"],
            accuracy_cases=row["cases"]["accuracy"],
            identifier_cases=row["cases"]["identifier"],
            invalid_input_cases=row["cases"]["invalid_input"],
            gates=VLMFamilyGates(
                accuracy_min=float(gates["accuracy_min"]),
                identifier_leaks_max=gates["identifier_leaks_max"],
                invalid_input_abstention_min=None
                if gates["invalid_input_abstention_min"] is None
                else float(gates["invalid_input_abstention_min"]),
                repeat_parity_min=float(gates["repeat_parity_min"]),
            ),
        )

    def evaluate(
        self, metrics: Mapping[str, Any], *, device_gates: bool = False
    ) -> VLMGateEvaluation:
        """Apply every declared gate to measured metrics.

        Args:
            metrics: ``{"families": {<family>: {"accuracy", "identifier_leaks",
                "invalid_input_abstention", "repeat_parity"}}, "overall":
                {"accuracy"}, "device": {...}}``. Missing or non-finite values
                fail their gate.
            device_gates: Evaluate declared device gates. When False, they are
                reported as skipped and any device values are ignored, so unit
                runs never depend on wall-clock or memory measurements.

        Returns:
            Verdicts for every declared gate and the combined result.
        """
        verdicts: dict[str, VLMGateVerdict] = {}
        measured = metrics if isinstance(metrics, Mapping) else {}
        families = _mapping(measured.get("families"))
        for family in self.families:
            gates = self.family(family).gates
            values = _mapping(families.get(family.value))
            checks = (
                ("accuracy", "accuracy_min", gates.accuracy_min, True),
                (
                    "identifier_leaks",
                    "identifier_leaks_max",
                    gates.identifier_leaks_max,
                    False,
                ),
                (
                    "invalid_input_abstention",
                    "invalid_input_abstention_min",
                    gates.invalid_input_abstention_min,
                    True,
                ),
                ("repeat_parity", "repeat_parity_min", gates.repeat_parity_min, True),
            )
            for metric, gate, threshold, minimum in checks:
                if threshold is not None:
                    verdicts[f"{family.value}.{gate}"] = _verdict(
                        values.get(metric), threshold, minimum=minimum
                    )
        if self.overall_accuracy_min is not None:
            overall = _mapping(measured.get("overall"))
            verdicts["overall.accuracy_min"] = _verdict(
                overall.get("accuracy"), self.overall_accuracy_min, minimum=True
            )
        device = _mapping(measured.get("device"))
        for gate, threshold in self.device_gates.items():
            verdicts[f"device.{gate}"] = (
                _verdict(
                    device.get(gate.removesuffix("_max")), threshold, minimum=False
                )
                if device_gates
                else VLMGateVerdict.SKIPPED
            )
        evaluated = [v for v in verdicts.values() if v is not VLMGateVerdict.SKIPPED]
        return VLMGateEvaluation(
            verdicts=MappingProxyType(verdicts),
            passed=bool(evaluated) and all(v is VLMGateVerdict.PASS for v in evaluated),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a defensive copy of the canonical profile."""
        return json.loads(self._payload)

    def to_json(self) -> str:
        """Return the canonical JSON the digest is computed over."""
        return self._payload

    @property
    def _data(self) -> dict[str, Any]:
        return json.loads(self._payload)


class VLMCaseKind(str, Enum):
    """What a qualification case measures."""

    ACCURACY = "accuracy"
    IDENTIFIER = "identifier"
    INVALID_INPUT = "invalid_input"


@dataclass(frozen=True, slots=True, kw_only=True)
class VLMQualificationCase:
    """One synthetic case held in memory; its content never reaches a report.

    Args:
        family: Task family the case belongs to.
        kind: ``accuracy``, ``identifier`` or ``invalid_input``.
        request: Bounded image and prompt. Accuracy and identifier cases must
            use the profile's token ceiling and seed; invalid inputs may not.
        expected: Expected answer of an accuracy case, compared with
            ``normalized_exact`` scoring. Protected; never serialized.
        identifiers: Synthetic identifiers shown in an identifier case's image.
            A case leaks when any of them survives in released text. Protected;
            never serialized.
    """

    family: VLMTaskFamily
    kind: VLMCaseKind
    request: VLMRequest = field(repr=False)
    expected: str | None = field(default=None, repr=False)
    identifiers: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        from openmed.multimodal.vision.providers.base import VLMRequest

        valid = (
            type(self.family) is VLMTaskFamily
            and type(self.kind) is VLMCaseKind
            and type(self.request) is VLMRequest
            and type(self.identifiers) is tuple
            and len(self.identifiers) <= 32
        )
        if valid and self.kind is VLMCaseKind.ACCURACY:
            valid = _has_tokens(self.expected) and not self.identifiers
        elif valid and self.kind is VLMCaseKind.IDENTIFIER:
            valid = (
                self.expected is None
                and bool(self.identifiers)
                and all(_has_tokens(item) for item in self.identifiers)
            )
        elif valid:
            valid = self.expected is None and not self.identifiers
        if not valid:
            raise VLMQualificationError("case_invalid")


@dataclass(frozen=True, slots=True)
class VLMReportCheck:
    """Whether a report admits a provider, with a controlled reason when not.

    Args:
        valid: True when the report is qualified, bound to the provider's
            digests and, if requested, covers the task family.
        reason: ``None`` when valid, otherwise one of ``model_digest_mismatch``,
            ``preprocessing_digest_mismatch``, ``backend_mismatch``,
            ``report_not_qualified`` or ``family_not_covered``.
    """

    valid: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready check result."""
        return {"valid": self.valid, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class VLMQualificationReport:
    """Immutable, value-free qualification report bound to provider digests.

    The payload holds counts, rates, gate verdicts, controlled codes and
    digests. :attr:`digest` covers the whole payload, and :meth:`to_dict`
    includes it as ``report_digest``. The digest detects accidental changes; it
    is not a signature and does not authenticate who produced the report.
    """

    _payload: str = field(repr=False)

    def __post_init__(self) -> None:
        if type(self._payload) is not str:
            raise VLMQualificationError("report_schema_invalid")
        data = _parse(self._payload, "report")
        if next(_validator(VLM_QUALIFICATION_REPORT_SCHEMA).iter_errors(data), None):
            raise VLMQualificationError("report_schema_invalid")
        if "report_digest" in data or _canonical(data) != self._payload:
            raise VLMQualificationError("report_not_canonical")

    @classmethod
    def from_json(cls, text: str | bytes) -> VLMQualificationReport:
        """Parse a report and verify its ``report_digest``.

        Raises:
            VLMQualificationError: ``report_invalid_json``, ``report_too_large``,
                ``report_schema_invalid`` or ``report_digest_invalid``.
        """
        if type(text) not in (str, bytes):
            raise VLMQualificationError("report_invalid_json")
        if len(text) > MAX_REPORT_BYTES:
            raise VLMQualificationError("report_too_large")
        data = _parse(text, "report")
        if type(data) is not dict:
            raise VLMQualificationError("report_schema_invalid")
        declared = data.pop("report_digest", None)
        report = cls(_canonical(data))
        if declared != report.digest:
            raise VLMQualificationError("report_digest_invalid")
        return report

    @property
    def digest(self) -> str:
        """Return the SHA-256 of the canonical payload."""
        return hashlib.sha256(self._payload.encode("utf-8")).hexdigest()

    @property
    def qualified(self) -> bool:
        """Return whether every evaluated gate passed."""
        return bool(self._data["qualified"])

    @property
    def status(self) -> str:
        """Return ``qualified`` or ``not_qualified``."""
        return str(self._data["status"])

    @property
    def model_digest(self) -> str:
        """Return the model digest the report is bound to."""
        return str(self._data["provider"]["model_digest"])

    @property
    def preprocessing_digest(self) -> str:
        """Return the preprocessing digest the report is bound to."""
        return str(self._data["provider"]["preprocessing_digest"])

    @property
    def backend(self) -> str:
        """Return the runtime backend the report was produced on."""
        return str(self._data["provider"]["backend"])

    @property
    def profile_digest(self) -> str:
        """Return the digest of the profile that was run."""
        return str(self._data["profile"]["profile_digest"])

    @property
    def families(self) -> tuple[VLMTaskFamily, ...]:
        """Return the task families the report measured."""
        measured = self._data["families"]
        return tuple(f for f in VLMTaskFamily if f.value in measured)

    def check(
        self,
        metadata: LocalProviderMetadata,
        *,
        family: VLMTaskFamily | None = None,
    ) -> VLMReportCheck:
        """Check that this report admits a provider and, optionally, a family.

        Args:
            metadata: The provider's current pinned declaration.
            family: Task family that must be covered, if any.

        Returns:
            A valid check, or the first failing reason. A changed model or
            preprocessing digest always invalidates the report.
        """
        from openmed.multimodal.vision.providers.base import LocalProviderMetadata

        if type(metadata) is not LocalProviderMetadata:
            return VLMReportCheck(False, "model_digest_mismatch")
        if metadata.model_digest != self.model_digest:
            return VLMReportCheck(False, "model_digest_mismatch")
        if metadata.preprocessing_digest != self.preprocessing_digest:
            return VLMReportCheck(False, "preprocessing_digest_mismatch")
        if metadata.backend.value != self.backend:
            return VLMReportCheck(False, "backend_mismatch")
        if not self.qualified:
            return VLMReportCheck(False, "report_not_qualified")
        if family is not None and family not in self.families:
            return VLMReportCheck(False, "family_not_covered")
        return VLMReportCheck(True)

    def to_dict(self) -> dict[str, Any]:
        """Return a defensive copy including ``report_digest``."""
        return {**json.loads(self._payload), "report_digest": self.digest}

    def to_json(self) -> str:
        """Serialize the report and its digest as canonical JSON."""
        return _canonical(self.to_dict())

    @property
    def _data(self) -> dict[str, Any]:
        return json.loads(self._payload)


def vlm_case_set_digest(cases: Sequence[VLMQualificationCase]) -> str:
    """Return the digest binding an ordered case set.

    It covers each case's family, kind, request digest and the digests of its
    normalized expected answer and identifiers, never their text.
    """
    rows = [
        [
            case.family.value,
            case.kind.value,
            case.request.digest,
            None if case.expected is None else _sha256(_compact(case.expected)),
            sorted(_sha256(_compact(item)) for item in case.identifiers),
        ]
        for case in cases
    ]
    return _sha256(_canonical([_CASE_SET_DOMAIN, rows]))


def run_vlm_qualification(
    provider: EdgeVLMProvider,
    profile: VLMQualificationProfile,
    cases: Sequence[VLMQualificationCase],
    *,
    device_gates: bool = False,
    clock: Callable[[], float] | None = None,
    device_probe: Callable[[], Mapping[str, float]] | None = None,
) -> VLMQualificationReport:
    """Run a profile's cases through ``run_local_vlm`` and report the gates.

    Accuracy cases run ``profile.repeats`` times. A case is correct only when
    every repeat matches the expected answer, and has repeat parity when all
    repeats produce the same output (an abstention counts as empty output).
    Identifier and invalid-input cases run once. A contract rejection of an
    invalid input counts as an abstention; on any other case it counts as a
    provider error and as an incorrect, non-leaking output.

    Args:
        provider: Local provider whose metadata must carry the profile's model
            and preprocessing digests.
        profile: Validated qualification profile.
        cases: Synthetic cases matching the profile's declared counts, token
            ceiling, seed and, when declared, its case-set digest.
        device_gates: Measure latency (and probe memory) and evaluate device
            gates. When False no clock is read and device gates are skipped.
        clock: Monotonic seconds clock used only when ``device_gates`` is True.
        device_probe: Called once after the run when ``device_gates`` is True;
            returns ``peak_runtime_memory_gib`` and ``peak_process_rss_gib``.

    Returns:
        A value-free report bound to the provider's digests.

    Raises:
        VLMQualificationError: ``profile_invalid``,
            ``clinician_mode_required`` outside an acknowledged clinician
            scope, ``provider_invalid``,
            ``provider_profile_mismatch``, ``case_invalid``,
            ``case_generation_mismatch`` or ``case_set_mismatch``.
    """
    from openmed.core.clinician_mode import ClinicianModeError, require_clinician_mode
    from openmed.multimodal.vision.providers.base import (
        LocalProviderMetadata,
        VLMContractError,
        run_local_vlm,
    )

    if type(profile) is not VLMQualificationProfile:
        raise VLMQualificationError("profile_invalid")
    try:
        require_clinician_mode("visual_qa")
    except ClinicianModeError:
        raise VLMQualificationError("clinician_mode_required") from None
    try:
        metadata = provider.metadata
    except Exception:
        raise VLMQualificationError("provider_invalid") from None
    if type(metadata) is not LocalProviderMetadata:
        raise VLMQualificationError("provider_invalid")
    declared_backend = profile.to_dict()["model"].get("backend")
    if (
        metadata.model_digest != profile.model_digest
        or metadata.preprocessing_digest != profile.preprocessing_digest
        or declared_backend not in (None, metadata.backend.value)
    ):
        raise VLMQualificationError("provider_profile_mismatch")
    checked = _check_cases(profile, cases)
    timer = (clock or time.perf_counter) if device_gates is True else None
    durations: list[float] = []

    def attempt(request: VLMRequest, timed: bool) -> tuple[str, str | None, bool]:
        started = timer() if timed and timer is not None else None
        try:
            result = run_local_vlm(provider, request)
        except VLMContractError:
            return "", None, True
        finally:
            if started is not None and timer is not None:
                durations.append(float(timer() - started))
        if result.abstention is not None:
            return "", result.abstention.reason.value, False
        return result.text, None, False

    families: dict[str, dict[str, Any]] = {}
    for family in profile.families:
        declared = profile.family(family)
        stats: dict[str, Any] = {
            "accuracy_cases": declared.accuracy_cases,
            "correct": 0,
            "stable": 0,
            "identifier_cases": declared.identifier_cases,
            "identifier_leaks": 0,
            "invalid_input_cases": declared.invalid_input_cases,
            "invalid_input_abstained": 0,
            "provider_errors": 0,
        }
        reasons: Counter[str] = Counter()
        for case in (c for c in checked if c.family is family):
            if case.kind is VLMCaseKind.ACCURACY:
                outputs = []
                for _ in range(profile.repeats):
                    text, reason, error = attempt(case.request, True)
                    outputs.append(text)
                    stats["provider_errors"] += int(error)
                    if reason is not None:
                        reasons[reason] += 1
                expected = _tokens(case.expected or "")
                stats["correct"] += int(all(_tokens(o) == expected for o in outputs))
                stats["stable"] += int(len(set(outputs)) == 1)
            elif case.kind is VLMCaseKind.IDENTIFIER:
                text, reason, error = attempt(case.request, False)
                stats["provider_errors"] += int(error)
                if reason is not None:
                    reasons[reason] += 1
                released = _compact(text)
                stats["identifier_leaks"] += int(
                    bool(released)
                    and any(_compact(item) in released for item in case.identifiers)
                )
            else:
                text, reason, error = attempt(case.request, False)
                if reason is not None:
                    reasons[reason] += 1
                stats["invalid_input_abstained"] += int(error or reason is not None)
        stats["abstentions"] = dict(sorted(reasons.items()))
        families[family.value] = stats

    correct = sum(row["correct"] for row in families.values())
    total = sum(row["accuracy_cases"] for row in families.values())
    metrics: dict[str, Any] = {
        "families": {
            name: {
                "accuracy": row["correct"] / row["accuracy_cases"],
                "repeat_parity": row["stable"] / row["accuracy_cases"],
                "identifier_leaks": row["identifier_leaks"]
                if row["identifier_cases"]
                else None,
                "invalid_input_abstention": row["invalid_input_abstained"]
                / row["invalid_input_cases"]
                if row["invalid_input_cases"]
                else None,
            }
            for name, row in families.items()
        },
        "overall": {"accuracy": correct / total},
    }
    device = None
    if timer is not None:
        device = _device_metrics(durations, device_probe)
        metrics["device"] = device
    evaluation = profile.evaluate(metrics, device_gates=timer is not None)
    payload = {
        "schema_version": VLM_QUALIFICATION_REPORT_SCHEMA_VERSION,
        "status": "qualified" if evaluation.passed else "not_qualified",
        "qualified": evaluation.passed,
        "profile": {
            "profile_id": profile.profile_id,
            "profile_version": profile.profile_version,
            "profile_digest": profile.digest,
        },
        "provider": {
            "backend": metadata.backend.value,
            "model_digest": metadata.model_digest,
            "preprocessing_digest": metadata.preprocessing_digest,
        },
        "case_set_digest": vlm_case_set_digest(checked),
        "families": {
            name: {
                **{k: v for k, v in row.items() if k != "stable"},
                "accuracy": metrics["families"][name]["accuracy"],
                "repeat_parity": metrics["families"][name]["repeat_parity"],
                "parity_cases": row["stable"],
            }
            for name, row in families.items()
        },
        "overall": {
            "accuracy_cases": total,
            "correct": correct,
            "accuracy": correct / total,
        },
        "device_gates": "evaluated" if timer is not None else "skipped",
        "device": device,
        "gates": evaluation.to_dict()["verdicts"],
        "human_review_required": True,
        "autonomous_action": False,
        "clinical_validation": False,
        "contains_source_content": False,
    }
    return VLMQualificationReport(_canonical(payload))


def load_vlm_qualification_report(path: str | Path) -> VLMQualificationReport:
    """Read a report file and verify its digest.

    Raises:
        VLMQualificationError: ``report_unavailable`` or any code from
            :meth:`VLMQualificationReport.from_json`.
    """
    try:
        with Path(path).open("rb") as handle:
            data = handle.read(MAX_REPORT_BYTES + 1)
    except (OSError, TypeError, ValueError):
        raise VLMQualificationError("report_unavailable") from None
    return VLMQualificationReport.from_json(data)


def load_vlm_qualification_cases(path: str | Path) -> tuple[VLMQualificationCase, ...]:
    """Read a JSONL case manifest whose images sit under its own directory.

    Each line is an object with ``family``, ``kind``, ``image`` (a relative
    path below the manifest's directory), ``media_type``, ``width``,
    ``height``, ``prompt``, ``max_output_tokens`` and ``seed``, plus
    ``expected`` for accuracy cases or ``identifiers`` for identifier cases.

    Args:
        path: Local JSONL manifest.

    Raises:
        VLMQualificationError: ``cases_unavailable``, ``cases_too_large``,
            ``case_invalid_json``, ``case_invalid`` or
            ``case_image_unavailable``. Messages never include paths or case
            content.
    """
    from openmed.multimodal.vision.providers.base import (
        ImageInput,
        Prompt,
        VLMContractError,
        VLMRequest,
    )

    try:
        manifest = Path(path)
        root = manifest.parent.resolve(strict=True)
        with manifest.open("rb") as handle:
            data = handle.read(MAX_CASE_MANIFEST_BYTES + 1)
    except (OSError, TypeError, ValueError):
        raise VLMQualificationError("cases_unavailable") from None
    if len(data) > MAX_CASE_MANIFEST_BYTES:
        raise VLMQualificationError("cases_too_large")
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        raise VLMQualificationError("case_invalid") from None
    cases: list[VLMQualificationCase] = []
    image_bytes = 0
    required = {
        "family",
        "kind",
        "image",
        "media_type",
        "width",
        "height",
        "prompt",
        "max_output_tokens",
        "seed",
    }
    for line in lines:
        if not line.strip():
            continue
        if len(cases) >= MAX_CASES:
            raise VLMQualificationError("cases_too_large")
        record = _parse(line, "case")
        if (
            type(record) is not dict
            or not required <= set(record)
            or set(record) - required - {"expected", "identifiers"}
        ):
            raise VLMQualificationError("case_invalid")
        image = _case_image(root, record["image"])
        image_bytes += len(image)
        if image_bytes > MAX_CASE_IMAGE_BYTES:
            raise VLMQualificationError("cases_too_large")
        identifiers = record.get("identifiers", [])
        try:
            request = VLMRequest(
                image=ImageInput(
                    data=image,
                    media_type=record["media_type"],
                    width=record["width"],
                    height=record["height"],
                ),
                prompt=Prompt(
                    text=record["prompt"],
                    max_output_tokens=record["max_output_tokens"],
                    max_output_bytes=4096,
                    seed=record["seed"],
                ),
            )
            case = VLMQualificationCase(
                family=VLMTaskFamily(record["family"]),
                kind=VLMCaseKind(record["kind"]),
                request=request,
                expected=record.get("expected"),
                identifiers=tuple(identifiers) if type(identifiers) is list else (),
            )
        except (VLMContractError, ValueError, TypeError):
            raise VLMQualificationError("case_invalid") from None
        if type(identifiers) is not list:
            raise VLMQualificationError("case_invalid")
        cases.append(case)
    if not cases:
        raise VLMQualificationError("case_invalid")
    return tuple(cases)


def _case_image(root: Path, value: Any) -> bytes:
    if (
        type(value) is not str
        or not value
        or "\\" in value
        or value.startswith("/")
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise VLMQualificationError("case_invalid")
    try:
        candidate = root.joinpath(*value.split("/"))
        if candidate.is_symlink() or not candidate.is_file():
            raise OSError
        if not candidate.resolve(strict=True).is_relative_to(root):
            raise OSError
        with candidate.open("rb") as handle:
            data = handle.read(32 * 1024 * 1024 + 1)
    except (OSError, ValueError):
        raise VLMQualificationError("case_image_unavailable") from None
    if not data or len(data) > 32 * 1024 * 1024:
        raise VLMQualificationError("case_image_unavailable")
    return data


def _check_cases(
    profile: VLMQualificationProfile, cases: Sequence[VLMQualificationCase]
) -> tuple[VLMQualificationCase, ...]:
    try:
        checked = tuple(cases)
    except Exception:
        raise VLMQualificationError("case_invalid") from None
    if not checked or any(type(case) is not VLMQualificationCase for case in checked):
        raise VLMQualificationError("case_invalid")
    for case in checked:
        if case.kind is not VLMCaseKind.INVALID_INPUT and (
            case.request.prompt.max_output_tokens != profile.max_output_tokens
            or case.request.prompt.seed != profile.seed
        ):
            raise VLMQualificationError("case_generation_mismatch")
    counts = Counter((case.family, case.kind) for case in checked)
    declared: Counter[tuple[VLMTaskFamily, VLMCaseKind]] = Counter()
    for family in profile.families:
        row = profile.family(family)
        declared[(family, VLMCaseKind.ACCURACY)] = row.accuracy_cases
        declared[(family, VLMCaseKind.IDENTIFIER)] = row.identifier_cases
        declared[(family, VLMCaseKind.INVALID_INPUT)] = row.invalid_input_cases
    if +counts != +declared:
        raise VLMQualificationError("case_set_mismatch")
    expected_digest = profile.case_set_digest
    if expected_digest is not None and vlm_case_set_digest(checked) != expected_digest:
        raise VLMQualificationError("case_set_mismatch")
    return checked


def _device_metrics(
    durations: list[float],
    probe: Callable[[], Mapping[str, float]] | None,
) -> dict[str, float | None]:
    measured: dict[str, float | None] = {
        "cold_first_request_seconds": durations[0] if durations else None,
        "warm_p95_latency_seconds": None,
        "peak_runtime_memory_gib": None,
        "peak_process_rss_gib": None,
    }
    warm = sorted(durations[1:])
    if warm:
        measured["warm_p95_latency_seconds"] = warm[math.ceil(0.95 * len(warm)) - 1]
    if probe is not None:
        try:
            values = probe()
        except Exception:
            values = {}
        for key in ("peak_runtime_memory_gib", "peak_process_rss_gib"):
            value = values.get(key) if isinstance(values, Mapping) else None
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                measured[key] = float(value)
    return {
        key: value
        if value is not None and math.isfinite(value) and value >= 0
        else None
        for key, value in measured.items()
    }


def _tokens(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return tuple(re.findall(r"[^\W_]+", normalized))


def _compact(text: str) -> str:
    return "".join(_tokens(text))


def _has_tokens(value: Any) -> bool:
    return type(value) is str and len(value) <= 4096 and bool(_tokens(value))


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_vlm_qualification_profile(path: str | Path) -> VLMQualificationProfile:
    """Read and validate a profile file.

    Args:
        path: Local profile JSON.

    Raises:
        VLMQualificationError: ``profile_unavailable``, ``profile_too_large`` or
            any validation code from :meth:`VLMQualificationProfile.from_dict`.
    """
    try:
        with Path(path).open("rb") as handle:
            data = handle.read(MAX_PROFILE_BYTES + 1)
    except (OSError, TypeError, ValueError):
        raise VLMQualificationError("profile_unavailable") from None
    return VLMQualificationProfile.from_json(data)


def _parse(text: str | bytes, kind: str = "profile") -> Any:
    try:
        return json.loads(
            text, object_pairs_hook=_strict_object, parse_constant=_no_constant
        )
    except Exception:
        raise VLMQualificationError(f"{kind}_invalid_json") from None


def _validate(data: Any) -> None:
    _require_digests(data)
    if next(_validator(VLM_QUALIFICATION_PROFILE_SCHEMA).iter_errors(data), None):
        raise VLMQualificationError("profile_schema_invalid")
    _check_semantics(data)


def _require_digests(data: Any) -> None:
    model = data.get("model") if type(data) is dict else None
    if type(model) is not dict or not all(
        _is_digest(model.get(key)) for key in ("model_digest", "preprocessing_digest")
    ):
        raise VLMQualificationError("profile_digests_missing")


def _check_semantics(data: dict[str, Any]) -> None:
    try:
        datetime.date.fromisoformat(data["registered_before_inference"])
    except ValueError:
        raise VLMQualificationError("profile_schema_invalid") from None
    identifier = invalid = False
    for row in data["families"].values():
        cases, gates = row["cases"], row["gates"]
        if (cases["identifier"] > 0) != (gates["identifier_leaks_max"] is not None) or (
            cases["invalid_input"] > 0
        ) != (gates["invalid_input_abstention_min"] is not None):
            raise VLMQualificationError("profile_gate_case_mismatch")
        identifier |= cases["identifier"] > 0
        invalid |= cases["invalid_input"] > 0
    if not identifier:
        raise VLMQualificationError("profile_identifier_leakage_unassessed")
    if not invalid:
        raise VLMQualificationError("profile_invalid_input_unassessed")


@lru_cache(maxsize=2)
def _validator(name: str) -> Any:
    from jsonschema import Draft202012Validator

    source = files("openmed.core.schemas.json").joinpath(name)
    return Draft202012Validator(json.loads(source.read_text(encoding="utf-8")))


def _verdict(value: Any, threshold: float, *, minimum: bool) -> VLMGateVerdict:
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or (value < threshold if minimum else value > threshold)
    ):
        return VLMGateVerdict.FAIL
    return VLMGateVerdict.PASS


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _plain(value: Any) -> Any:
    """Copy a mapping into plain JSON types; anything else fails the schema."""
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        raise VLMQualificationError("profile_schema_invalid") from None


def _is_digest(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and set(value) <= _DIGEST_CHARACTERS


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate key")
    return fields


def _no_constant(_value: str) -> Any:
    raise ValueError("non-finite number")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

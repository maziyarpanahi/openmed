"""Versioned qualification profiles for local edge vision-language providers.

A profile is registered before any inference. It names the exact model and
preprocessing digests it applies to, the task families it covers, how many
synthetic cases each family runs, the per-family gates and optional device
gates. Profiles hold counts, thresholds, controlled codes and digests only:
never prompts, images, expected answers or identifiers. A profile qualifies
nothing on its own, and passing one is not clinical validation.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from openmed.core.errors import LegacyRootedError

__all__ = [
    "VLM_QUALIFICATION_PROFILE_SCHEMA",
    "VLM_QUALIFICATION_PROFILE_SCHEMA_VERSION",
    "VLMFamilyGates",
    "VLMFamilyProfile",
    "VLMGateEvaluation",
    "VLMGateVerdict",
    "VLMQualificationError",
    "VLMQualificationProfile",
    "VLMTaskFamily",
    "load_vlm_qualification_profile",
]

VLM_QUALIFICATION_PROFILE_SCHEMA_VERSION: Final = "openmed.vlm.qualification_profile.v1"
VLM_QUALIFICATION_PROFILE_SCHEMA: Final = "vlm_qualification_profile.schema.json"
MAX_PROFILE_BYTES: Final = 256 * 1024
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


def _parse(text: str | bytes) -> Any:
    try:
        return json.loads(
            text, object_pairs_hook=_strict_object, parse_constant=_no_constant
        )
    except VLMQualificationError:
        raise
    except Exception:
        raise VLMQualificationError("profile_invalid_json") from None


def _validate(data: Any) -> None:
    _require_digests(data)
    if next(_validator().iter_errors(data), None) is not None:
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


@lru_cache(maxsize=1)
def _validator() -> Any:
    from jsonschema import Draft202012Validator

    source = files("openmed.core.schemas.json").joinpath(
        VLM_QUALIFICATION_PROFILE_SCHEMA
    )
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
        raise VLMQualificationError("profile_invalid_json")
    return fields


def _no_constant(_value: str) -> Any:
    raise VLMQualificationError("profile_invalid_json")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

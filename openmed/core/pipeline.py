"""Staged privacy de-identification pipeline runtime."""

from __future__ import annotations

import copy
import importlib
import inspect
import logging
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import (
    Any,
    Callable,
    Iterator,
    Literal,
    Mapping,
    Optional,
    Sequence,
    cast,
)

from openmed.compliance.data_use import DataUseAction, DataUsePolicy, DataUseTag
from openmed.utils import deprecation as _deprecation
from openmed.utils.profiling import Timer

from .budget import RequestBudget, coerce_budget
from .custom_recognizer import (
    CUSTOM_DENY_DETECTOR,
    build_transliterated_name_recognizer,
    coerce_custom_recognizer,
)
from .errors import ConfigurationError, InputError, InternalError
from .labels import hipaa_class_for, normalize_label, policy_label_for
from .language_router import DocumentLanguageDecision, LanguageRouter
from .pii_entity_merger import PII_PATTERNS, PIIPattern
from .schemas.span import ACTION_KEEP, OpenMedSpan, _resolve_hmac_secret, hmac_text_hash
from .telemetry import PIPELINE_STAGE_NAMES, PipelineTelemetry, StageTelemetry

# Keep this runtime alias aligned with ``pii.DeidentificationMethod``. Importing
# ``pii`` here would eagerly load the heavier public de-identification module,
# which otherwise imports ``Pipeline`` only when ``deidentify`` is called.
DeidentificationMethod = Literal[
    "mask",
    "aadhaar_mask",
    "remove",
    "replace",
    "hash",
    "shift_dates",
    "format_preserve",
]

STAGE_NAMES: tuple[str, ...] = PIPELINE_STAGE_NAMES

# None requests a private key per pipeline instance; never use a public key.
DEFAULT_HASH_SECRET = None

logger = logging.getLogger(__name__)

_PIPELINE_TO_PLUGIN_STAGE = {
    STAGE_NAMES[3]: "deterministic",
    STAGE_NAMES[4]: "fast_pii",
    STAGE_NAMES[5]: "clinical_phi",
}
_RAW_SURFACE_METADATA_KEYS = frozenset(
    {
        "matched_text",
        "normalized_text",
        "original_text",
        "raw_text",
        "span_text",
        "surface",
        "text",
        "value",
    }
)


@dataclass(frozen=True)
class OffsetMap:
    """Bidirectional character offset map from source to normalized text."""

    original_to_normalized: tuple[int | None, ...]
    normalized_to_original: tuple[int, ...]
    normalized_to_original_span: tuple[tuple[int, int], ...]

    def original_index_to_normalized(self, index: int) -> int | None:
        return self.original_to_normalized[index]

    def normalized_index_to_original(self, index: int) -> int:
        return self.normalized_to_original[index]

    def original_span_to_normalized(self, start: int, end: int) -> tuple[int, int]:
        mapped = [
            value
            for value in self.original_to_normalized[start:end]
            if value is not None
        ]
        if not mapped:
            cursor = min(max(start, 0), len(self.original_to_normalized))
            while cursor < len(self.original_to_normalized):
                value = self.original_to_normalized[cursor]
                if value is not None:
                    return value, value
                cursor += 1
            return len(self.normalized_to_original), len(self.normalized_to_original)
        return min(mapped), max(mapped) + 1

    def normalized_span_to_original_offsets(
        self, start: int, end: int
    ) -> tuple[int, int]:
        if start == end:
            if start >= len(self.normalized_to_original_span):
                terminal = (
                    self.normalized_to_original_span[-1][1]
                    if self.normalized_to_original_span
                    else 0
                )
                return terminal, terminal
            original = self.normalized_to_original_span[start][0]
            return original, original

        spans = self.normalized_to_original_span[start:end]
        if not spans:
            return 0, 0
        return min(span[0] for span in spans), max(span[1] for span in spans)


@dataclass(frozen=True)
class NormalizedDocument:
    original_text: str
    normalized_text: str
    offset_map: OffsetMap
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LanguageRoute:
    lang: str
    script: str
    model_name: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    decision: DocumentLanguageDecision | None = None


@dataclass(frozen=True)
class PipelineStageResult:
    stage: int
    name: str
    spans: tuple[OpenMedSpan, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineContext:
    doc_id: str
    original_text: str
    normalized_text: str
    offset_map: OffsetMap
    route: LanguageRoute
    token_language_tags: tuple[Any, ...] = ()
    section_metadata: Mapping[str, Any] = field(default_factory=dict)
    locale: str | None = None
    data_use_tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class PipelineResult:
    original_text: str
    normalized_text: str
    offset_map: OffsetMap
    route: LanguageRoute
    spans: tuple[OpenMedSpan, ...]
    stage_results: tuple[PipelineStageResult, ...]
    redacted_text: str
    audit_record: Mapping[str, Any]
    deidentification_result: Any = None
    stage_durations_ms: Mapping[str, float] = field(default_factory=dict)
    cascade_duration_ms: float | None = None
    data_use_tags: tuple[str, ...] = ()
    data_use_decision: Mapping[str, Any] = field(default_factory=dict)

    def stage(self, name: str) -> PipelineStageResult:
        for result in self.stage_results:
            if result.name == name:
                return result
        raise ConfigurationError(
            "The requested pipeline stage is unavailable. Pass a name from "
            "Pipeline.stage_names.",
            details={"supported_stages": list(STAGE_NAMES)},
        )

    def stage_duration_ms(self, name: str) -> float:
        """Return the measured wall-clock duration of ``name`` in milliseconds.

        Durations are latency-only measurements: they never carry document text
        and are safe for transient metrics or logs. They cover only work
        explicitly attributed to that stage, not cross-stage orchestration or
        audit serialization. They are deliberately kept off the reproducible
        audit record because wall-clock time is non-deterministic.

        In cascade mode, the router spans detection stages 4--6 and its total
        duration is therefore reported separately as ``cascade_duration_ms``;
        it is not charged to any one stage.
        """
        if name not in self.stage_durations_ms:
            raise ConfigurationError(
                "No duration was recorded for the requested pipeline stage. "
                "Pass a completed stage name from stage_durations_ms.",
                details={"recorded_stages": sorted(self.stage_durations_ms)},
            )
        return self.stage_durations_ms[name]

    def explain(self) -> Any:
        """Return a reviewer-facing trace report for this pipeline result."""

        from .explain import explain

        return explain(self)


SpanHook = Callable[[Sequence[OpenMedSpan], PipelineContext], Sequence[OpenMedSpan]]
ModelDetector = Callable[..., Any]


class Pipeline:
    """Orchestrate the ten-stage privacy detection pipeline.

    Complexity for long inputs
    --------------------------
    Let ``n`` be the note length in characters and ``m`` the number of
    candidate spans (typically ``m << n`` for clinical notes).

    * Stage 1 (normalize) builds three character-indexed offset maps, so it is
      ``O(n)`` in time and memory. Encoding repair (optional ``ftfy``) runs per
      segment only when a real repairer is active; when it is unavailable the
      per-segment call is skipped so stage 1 stays ``O(n)`` without a
      per-character Python-call overhead.
    * Stages 4 and 9 (deterministic detectors / safety sweep) scan the text
      once per regex pattern, i.e. ``O(P * n)`` for a fixed pattern set ``P``
      -- linear in ``n``.
    * Stage 7 (arbitration) sorts and sweeps candidates in ``O(m log m)``.

    The pipeline is therefore expected to scale roughly linearly with note
    length. ``run`` measures explicitly attributed per-stage wall-clock work
    (see :meth:`PipelineResult.stage_duration_ms`). Cross-stage setup, span
    remapping, and audit serialization are excluded. When a cascade router is
    configured, its shared detector/router work spans stages 4--6 and is
    reported separately as :attr:`PipelineResult.cascade_duration_ms`; those
    stage keys measure only their cascade-output projection and registered-hook
    work. The latency-scaling regression tests in
    ``tests/unit/core/test_pipeline_latency.py`` guard against a regression that
    reintroduces super-linear behaviour.
    """

    stage_names = STAGE_NAMES

    def __init__(
        self,
        *,
        model_name: Optional[str] = None,
        confidence_threshold: float = 0.7,
        config: Any = None,
        use_smart_merging: bool = True,
        lang: str = "en",
        normalize_accents: Optional[bool] = None,
        use_safety_sweep: bool = True,
        preserve_whitespace: bool = False,
        convert_zawgyi: bool = True,
        loader: Any = None,
        privacy_filter_pipeline: Any = None,
        model_detector: ModelDetector | None = None,
        clinical_model_detector: ModelDetector | None = None,
        cascade_router: Any = None,
        language_router: LanguageRouter | None = None,
        arbitration: SpanHook | None = None,
        arbitration_mode: str | None = None,
        strict_no_leak: bool = False,
        policy_profile: str | None = None,
        policy: Any = None,
        data_use_policy: DataUsePolicy | None = None,
        threshold_matrix: Mapping[str, Any] | None = None,
        calibration_thresholds_path: str | None = None,
        calibration_thresholds: Mapping[str, Any] | Any | None = None,
        score_calibrator: Any = None,
        arbitration_label_floors: Mapping[str, float] | None = None,
        high_recall_label_floors: Mapping[str, float] | None = None,
        policy_actions: SpanHook | None = None,
        section_detector: Callable[..., Mapping[str, Any]] | None = None,
        custom_recognizer: Any = None,
        indian_multi_id: bool | None = None,
        code_mixed: bool = False,
        token_language_tags: Sequence[Any] | None = None,
        lid_model: Any = None,
        transliterated_name_config: Any = None,
        merge_adjacent_spans: bool = False,
        hmac_secret: str | bytes | None = DEFAULT_HASH_SECRET,
        telemetry: PipelineTelemetry | None = None,
        telemetry_enabled: bool | None = None,
    ) -> None:
        from . import pii
        from .policy import load_policy

        resolved_policy = load_policy(policy) if policy is not None else None
        if resolved_policy is not None:
            policy_profile = policy_profile or resolved_policy.threshold_profile
            arbitration_mode = resolved_policy.arbitration_mode
            strict_no_leak = strict_no_leak or resolved_policy.strict_no_leak
            use_safety_sweep = (
                use_safety_sweep or resolved_policy.safety_sweep_mandatory
            )

        self.policy = resolved_policy
        if config is None:
            from .config import get_config

            config = get_config()
        configured_pii_model = getattr(config, "pii_model", None)
        if configured_pii_model and model_name in {None, pii._DEFAULT_EN_MODEL}:
            model_name = configured_pii_model
        self.data_use_policy = data_use_policy
        self.model_name = model_name or pii._DEFAULT_EN_MODEL
        self.confidence_threshold = confidence_threshold
        self.config = config
        self.use_smart_merging = use_smart_merging
        self.merge_adjacent_spans = bool(merge_adjacent_spans)
        self.lang = lang
        self.normalize_accents = normalize_accents
        self.use_safety_sweep = use_safety_sweep
        self.preserve_whitespace = bool(preserve_whitespace)
        self.convert_zawgyi = bool(convert_zawgyi)
        self.loader = loader
        self.privacy_filter_pipeline = privacy_filter_pipeline
        self.model_detector = model_detector
        self.clinical_model_detector = clinical_model_detector
        self.cascade_router = cascade_router
        self.language_router = language_router
        if self.language_router is None and lang == "auto":
            self.language_router = LanguageRouter()
        self.arbitration = arbitration
        self.arbitration_mode = arbitration_mode
        self.strict_no_leak = strict_no_leak
        self.policy_profile = policy_profile
        self.threshold_matrix = threshold_matrix
        self.calibration_thresholds = _load_calibration_thresholds(
            calibration_thresholds=calibration_thresholds,
            calibration_thresholds_path=calibration_thresholds_path,
        )
        self.score_calibrator = score_calibrator
        self.arbitration_label_floors = arbitration_label_floors
        self.high_recall_label_floors = high_recall_label_floors
        self.policy_actions = policy_actions
        self.section_detector = section_detector
        self.custom_recognizer = coerce_custom_recognizer(custom_recognizer)
        self.indian_multi_id = indian_multi_id
        self.code_mixed = bool(code_mixed)
        if not self.code_mixed and token_language_tags is not None:
            raise ConfigurationError(
                "token_language_tags requires code_mixed=True. Enable code-mixed "
                "processing or omit token_language_tags.",
                details={"argument": "token_language_tags"},
            )
        if not self.code_mixed and lid_model is not None:
            raise ConfigurationError(
                "lid_model requires code_mixed=True. Enable code-mixed processing "
                "or omit lid_model.",
                details={"argument": "lid_model"},
            )
        self.token_language_tags = (
            tuple(token_language_tags) if token_language_tags is not None else None
        )
        self.lid_model = lid_model
        self.transliterated_name_recognizer = (
            build_transliterated_name_recognizer(transliterated_name_config)
            if self.code_mixed
            else None
        )
        self.hmac_secret = _resolve_hmac_secret(hmac_secret)
        if telemetry is not None and telemetry_enabled is not None:
            raise ValueError("Pass either telemetry or telemetry_enabled, not both")
        if telemetry is not None and not isinstance(telemetry, PipelineTelemetry):
            raise TypeError("telemetry must be a PipelineTelemetry instance")
        if telemetry is None:
            telemetry = (
                PipelineTelemetry.from_env()
                if telemetry_enabled is None
                else PipelineTelemetry(enabled=telemetry_enabled)
            )
        self.telemetry = telemetry
        from .clinical_protect import protection_options_from_config

        self.clinical_protect_options = protection_options_from_config(config)

    @_deprecation.deprecated_parameter(
        "shift_dates",
        since="4.3",
        remove_in="5.0",
        replacement='method="shift_dates"',
    )
    def run(
        self,
        text: str,
        *,
        method: str = "mask",
        keep_year: bool = False,
        shift_dates: Optional[bool] = None,
        date_shift_days: Optional[int] = None,
        patient_key: Optional[str | bytes] = None,
        date_shift_max_days: Optional[int] = None,
        date_shift_secret: Optional[str | bytes] = None,
        keep_mapping: bool = False,
        consistent: bool = False,
        seed: Optional[int] = None,
        locale: Optional[str] = None,
        surrogate_vault: Any = None,
        doc_id: str | None = None,
        audit: bool = False,
        explain: bool = False,
        data_use_tags: Sequence[DataUseTag | str] | DataUseTag | str = (),
        data_use_action: DataUseAction | str = "process",
        budget: Optional[RequestBudget] = None,
    ) -> PipelineResult:
        resolved_budget = coerce_budget(budget)
        budget_clock = resolved_budget.start() if resolved_budget is not None else None
        if budget_clock is not None:
            budget_clock.check_input_length(
                len(text),
                checkpoint="pipeline.input_guard",
            )
            budget_clock.check("pipeline.start")

        from openmed.compliance.data_use import (
            DEFAULT_DATA_USE_POLICY,
            DataUseAction,
            DataUsePolicy,
        )

        resolved_data_use_policy = self.data_use_policy or DEFAULT_DATA_USE_POLICY
        if not isinstance(resolved_data_use_policy, DataUsePolicy):
            raise ConfigurationError(
                "data_use_policy must be a DataUsePolicy. Pass a configured "
                "DataUsePolicy instance or omit the option.",
                details={"argument": "data_use_policy"},
            )
        attempted_data_use_actions: list[DataUseAction | str] = [data_use_action]
        if surrogate_vault is not None:
            attempted_data_use_actions.append(DataUseAction.SURROGATE_VAULT)
        data_use_evaluation = resolved_data_use_policy.enforce(
            data_use_tags,
            attempted_data_use_actions,
        )
        resolved_data_use_tags = tuple(tag.value for tag in data_use_evaluation.tags)
        serialized_data_use_decision = data_use_evaluation.to_dict()

        from . import pii

        effective_method = pii._resolve_deidentification_method(
            cast("DeidentificationMethod", method),
            shift_dates,
            date_shift_days,
            patient_key=patient_key,
            date_shift_max_days=date_shift_max_days,
            date_shift_secret=date_shift_secret,
        )
        stage_durations_ms: dict[str, float] = {
            stage_name: 0.0 for stage_name in STAGE_NAMES
        }
        cascade_duration_ms: float | None = None
        original_text = text if self.preserve_whitespace else text.strip()
        with _stage_timer(
            stage_durations_ms,
            STAGE_NAMES[0],
            telemetry=self.telemetry,
            stage_index=1,
        ) as stage_telemetry:
            normalized = self.stage1_normalize(original_text)
            if stage_telemetry.active:
                stage_telemetry.set_input_length(len(original_text))
        if budget_clock is not None:
            budget_clock.check("pipeline.stage1_normalize")
        _reject_unconverted_legacy_text(normalized)
        with _stage_timer(
            stage_durations_ms,
            STAGE_NAMES[1],
            telemetry=self.telemetry,
            stage_index=2,
        ):
            route = self.stage2_language_script(normalized.normalized_text)
        token_language_tags = self._normalize_code_mixed_tags(normalized)
        if budget_clock is not None:
            budget_clock.check("pipeline.stage2_language_script")
        resolved_doc_id = doc_id or hmac_text_hash(
            normalized.normalized_text,
            self.hmac_secret,
        )
        with _stage_timer(
            stage_durations_ms,
            STAGE_NAMES[2],
            telemetry=self.telemetry,
            stage_index=3,
        ):
            section_metadata = _remap_section_metadata_to_normalized(
                self.stage3_doc_type_section(
                    normalized.original_text,
                    language=route.lang,
                ),
                normalized,
            )
        if budget_clock is not None:
            budget_clock.check("pipeline.stage3_doc_type_section")
        context = PipelineContext(
            doc_id=resolved_doc_id,
            original_text=normalized.original_text,
            normalized_text=normalized.normalized_text,
            offset_map=normalized.offset_map,
            route=route,
            token_language_tags=token_language_tags,
            section_metadata=section_metadata,
            locale=locale,
            data_use_tags=resolved_data_use_tags,
        )

        stage_results: list[PipelineStageResult] = [
            PipelineStageResult(
                1,
                STAGE_NAMES[0],
                metadata=normalized.metadata,
            ),
            PipelineStageResult(
                2,
                STAGE_NAMES[1],
                metadata={
                    "lang": route.lang,
                    "script": route.script,
                    "model_name": route.model_name,
                    **dict(route.metadata),
                    **(
                        {
                            "code_mixed": {
                                "enabled": True,
                                "mode": "hinglish",
                                "token_tags": [
                                    {
                                        "start": tag.start,
                                        "end": tag.end,
                                        "label": tag.label,
                                    }
                                    for tag in token_language_tags
                                ],
                            }
                        }
                        if self.code_mixed
                        else {}
                    ),
                },
            ),
            PipelineStageResult(
                3,
                STAGE_NAMES[2],
                metadata=section_metadata,
            ),
        ]

        cascade_driven = self.cascade_router is not None
        if cascade_driven:
            cascade_timer = Timer().start()
            cascade_result = self.cascade_router.run(
                normalized.normalized_text,
                context=context,
                strict_no_leak=self.strict_no_leak,
                language=route.lang,
                policy_profile=self.policy_profile,
            )
            cascade_duration_ms = cascade_timer.stop()
            if budget_clock is not None:
                budget_clock.check("pipeline.cascade_router")

            with _stage_timer(
                stage_durations_ms,
                STAGE_NAMES[3],
                telemetry=self.telemetry,
                stage_index=4,
            ) as stage_telemetry:
                deterministic_spans = _cascade_stage_spans(cascade_result, {"R0"})
                deterministic_spans = (
                    *deterministic_spans,
                    *self._registered_detector_spans(
                        normalized.normalized_text,
                        context,
                        pipeline_stage=STAGE_NAMES[3],
                    ),
                )
                deterministic_spans = _stamp_span_sections(
                    deterministic_spans,
                    context.section_metadata,
                )
                cascade_metadata = {
                    "cascade_mode": cascade_result.mode,
                    "routes": [
                        {
                            "route": stage.route,
                            "name": stage.name,
                            "reason": stage.reason,
                            "span_count": len(stage.spans),
                        }
                        for stage in cascade_result.stage_results
                    ],
                    "timing_scope": (
                        "R0 output projection and registered hooks only; shared "
                        "cascade router time is reported separately"
                    ),
                }
                stage_results.append(
                    PipelineStageResult(
                        4,
                        STAGE_NAMES[3],
                        spans=deterministic_spans,
                        metadata=cascade_metadata,
                    )
                )
                _record_telemetry_spans(stage_telemetry, deterministic_spans)
            if budget_clock is not None:
                budget_clock.check("pipeline.stage4_deterministic_detectors")

            with _stage_timer(
                stage_durations_ms,
                STAGE_NAMES[4],
                telemetry=self.telemetry,
                stage_index=5,
            ) as stage_telemetry:
                model_spans = _cascade_stage_spans(cascade_result, {"R1", "R2"})
                model_spans = (
                    *model_spans,
                    *self._registered_detector_spans(
                        normalized.normalized_text,
                        context,
                        pipeline_stage=STAGE_NAMES[4],
                    ),
                )
                model_spans = _stamp_span_sections(
                    model_spans,
                    context.section_metadata,
                )
                stage_results.append(
                    PipelineStageResult(
                        5,
                        STAGE_NAMES[4],
                        spans=model_spans,
                        metadata={
                            "timing_scope": (
                                "R1/R2 output projection and registered hooks only; "
                                "shared cascade router time is reported separately"
                            )
                        },
                    )
                )
                _record_telemetry_spans(stage_telemetry, model_spans)
            if budget_clock is not None:
                budget_clock.check("pipeline.stage5_fast_pii_model")

            with _stage_timer(
                stage_durations_ms,
                STAGE_NAMES[5],
                telemetry=self.telemetry,
                stage_index=6,
            ) as stage_telemetry:
                clinical_spans = _cascade_stage_spans(cascade_result, {"R3", "R4"})
                clinical_spans = (
                    *clinical_spans,
                    *self._registered_detector_spans(
                        normalized.normalized_text,
                        context,
                        pipeline_stage=STAGE_NAMES[5],
                    ),
                )
                clinical_spans = _stamp_span_sections(
                    clinical_spans,
                    context.section_metadata,
                )
                stage_results.append(
                    PipelineStageResult(
                        6,
                        STAGE_NAMES[5],
                        spans=clinical_spans,
                        metadata={
                            "timing_scope": (
                                "R3/R4 output projection and registered hooks only; "
                                "shared cascade router time is reported separately"
                            )
                        },
                    )
                )
                _record_telemetry_spans(stage_telemetry, clinical_spans)
            if budget_clock is not None:
                budget_clock.check("pipeline.stage6_clinical_phi_model")

            pii_result = _prediction_result_from_spans(
                normalized.normalized_text,
                cascade_result.spans,
                model_name="cascade",
            )
        else:
            with _stage_timer(
                stage_durations_ms,
                STAGE_NAMES[3],
                telemetry=self.telemetry,
                stage_index=4,
            ) as stage_telemetry:
                deterministic_spans = self.stage4_deterministic_detectors(
                    normalized.normalized_text,
                    context,
                )
                _record_telemetry_spans(stage_telemetry, deterministic_spans)
            if budget_clock is not None:
                budget_clock.check("pipeline.stage4_deterministic_detectors")
            deterministic_spans = _stamp_span_sections(
                deterministic_spans,
                context.section_metadata,
            )
            stage_results.append(
                PipelineStageResult(4, STAGE_NAMES[3], spans=deterministic_spans)
            )

            with _stage_timer(
                stage_durations_ms,
                STAGE_NAMES[4],
                telemetry=self.telemetry,
                stage_index=5,
            ) as stage_telemetry:
                pii_result = self.stage5_fast_pii_model(
                    normalized.normalized_text,
                    route,
                    locale=context.locale,
                    token_language_tags=context.token_language_tags,
                )
                self._apply_calibration_thresholds(pii_result, route)
                model_spans = self._entities_to_spans(
                    getattr(pii_result, "entities", ()),
                    normalized.normalized_text,
                    context,
                    default_detector=(
                        f"model:{getattr(pii_result, 'model_name', route.model_name)}"
                    ),
                    stage=STAGE_NAMES[4],
                )
                model_spans = (
                    *model_spans,
                    *self._registered_detector_spans(
                        normalized.normalized_text,
                        context,
                        pipeline_stage=STAGE_NAMES[4],
                    ),
                )
                _record_telemetry_spans(stage_telemetry, model_spans)
            if budget_clock is not None:
                budget_clock.check("pipeline.stage5_fast_pii_model")
            model_spans = _stamp_span_sections(model_spans, context.section_metadata)
            stage_results.append(
                PipelineStageResult(5, STAGE_NAMES[4], spans=model_spans)
            )

            with _stage_timer(
                stage_durations_ms,
                STAGE_NAMES[5],
                telemetry=self.telemetry,
                stage_index=6,
            ) as stage_telemetry:
                clinical_spans = self.stage6_clinical_phi_model(
                    normalized.normalized_text,
                    context,
                )
                _record_telemetry_spans(stage_telemetry, clinical_spans)
            if budget_clock is not None:
                budget_clock.check("pipeline.stage6_clinical_phi_model")
            clinical_spans = _stamp_span_sections(
                clinical_spans,
                context.section_metadata,
            )
            stage_results.append(
                PipelineStageResult(6, STAGE_NAMES[5], spans=clinical_spans)
            )

        arbitration_candidates = (*deterministic_spans, *model_spans, *clinical_spans)
        with _stage_timer(
            stage_durations_ms,
            STAGE_NAMES[6],
            telemetry=self.telemetry,
            stage_index=7,
        ) as stage_telemetry:
            merged_spans = self.stage7_arbitration(
                arbitration_candidates,
                context,
            )
            _record_telemetry_spans(stage_telemetry, merged_spans)
        arbitration_trace_metadata = (
            _arbitration_trace_metadata(
                arbitration_candidates,
                merged_spans,
                mode=self.arbitration_mode,
                strict_no_leak=self.strict_no_leak,
                language=route.lang,
                policy_profile=self.policy_profile,
                label_floors=self.arbitration_label_floors,
                high_recall_label_floors=self.high_recall_label_floors,
                threshold_matrix=self.threshold_matrix,
            )
            if explain and self.arbitration is None
            else None
        )
        merged_spans, allow_metadata = self._suppress_custom_allowed_spans(
            normalized.normalized_text,
            merged_spans,
        )
        merged_spans, clinical_protection_metadata = self._protect_clinical_spans(
            normalized.normalized_text,
            merged_spans,
            context,
        )
        merged_spans = _stamp_span_sections(merged_spans, context.section_metadata)
        arbitration_metadata = {
            **dict(allow_metadata),
            **dict(clinical_protection_metadata),
        }
        if arbitration_trace_metadata is not None:
            arbitration_metadata["arbitration_trace"] = arbitration_trace_metadata
        if cascade_driven:
            pii_result = _prediction_result_from_spans(
                normalized.normalized_text,
                merged_spans,
                model_name="cascade",
            )
        else:
            pii._apply_clinical_protection_to_result(
                normalized.normalized_text,
                pii_result,
                options=self.clinical_protect_options,
                lang=route.lang,
            )
        if budget_clock is not None:
            budget_clock.check("pipeline.stage7_arbitration")
        stage_results.append(
            PipelineStageResult(
                7,
                STAGE_NAMES[6],
                spans=merged_spans,
                metadata=arbitration_metadata,
            )
        )

        with _stage_timer(
            stage_durations_ms,
            STAGE_NAMES[7],
            telemetry=self.telemetry,
            stage_index=8,
        ) as stage_telemetry:
            policy_spans = self.stage8_policy_actions(
                merged_spans,
                context,
                explain=explain,
            )
            _record_telemetry_spans(stage_telemetry, policy_spans)
        policy_spans = _stamp_span_sections(policy_spans, context.section_metadata)
        stage_results.append(PipelineStageResult(8, STAGE_NAMES[7], spans=policy_spans))

        if self.policy is not None:
            previous_metadata = dict(getattr(pii_result, "metadata", None) or {})
            pii_result = _prediction_result_from_spans(
                normalized.normalized_text,
                [span for span in policy_spans if span.action != ACTION_KEEP],
                model_name=f"policy:{self.policy.name}",
            )
            _attach_policy_metadata(pii_result, self.policy)
            if "calibration_thresholds" in previous_metadata:
                metadata = dict(getattr(pii_result, "metadata", None) or {})
                metadata["calibration_thresholds"] = previous_metadata[
                    "calibration_thresholds"
                ]
                pii_result.metadata = metadata
        else:
            from .detector_plugins import INDIAN_MULTI_ID_ENTITY_TYPES

            pii._suppress_custom_allowed_entities(
                normalized.normalized_text,
                pii_result,
                self.custom_recognizer,
            )
            pii_result = _append_span_predictions(
                pii_result,
                normalized.normalized_text,
                [
                    span
                    for span in policy_spans
                    if span.action != ACTION_KEEP
                    and (
                        str(span.detector or "").startswith(
                            ("builtin:", "plugin:", "custom:")
                        )
                        or span.entity_type in INDIAN_MULTI_ID_ENTITY_TYPES
                    )
                ],
            )
        if budget_clock is not None:
            budget_clock.check("pipeline.stage8_policy_actions")

        with _stage_timer(
            stage_durations_ms,
            STAGE_NAMES[8],
            telemetry=self.telemetry,
            stage_index=9,
        ) as stage_telemetry:
            sweep_spans, sweep_metadata = self.stage9_safety_sweep(
                normalized.normalized_text,
                pii_result,
                context,
            )
            _record_telemetry_spans(stage_telemetry, sweep_spans)
        if budget_clock is not None:
            budget_clock.check("pipeline.stage9_safety_sweep")
        stage_results.append(
            PipelineStageResult(
                9,
                STAGE_NAMES[8],
                spans=sweep_spans,
                metadata=sweep_metadata,
            )
        )

        effective_keep_mapping = keep_mapping or bool(
            self.policy is not None and self.policy.keep_mapping
        )
        emission_pii_result = _remap_pii_result_to_original(
            pii_result,
            normalized,
            self.hmac_secret,
        )
        if surrogate_vault is not None and bool(
            getattr(
                self.config,
                "transliteration_aware_name_matching",
                False,
            )
        ):
            normalizer = getattr(surrogate_vault, "indic_name_normalizer", None)
            surrogate_vault.configure_name_matching(
                enabled=True,
                similarity_threshold=float(
                    getattr(
                        self.config,
                        "indic_name_similarity_threshold",
                        0.80,
                    )
                ),
                transliterator=getattr(normalizer, "transliterator", None),
            )
        if budget_clock is not None:
            budget_clock.check("pipeline.stage10_emit")
        final_spans = (
            sweep_spans if self.policy is not None else (sweep_spans or policy_spans)
        )
        final_spans = _stamp_span_sections(final_spans, context.section_metadata)
        with _stage_timer(
            stage_durations_ms,
            STAGE_NAMES[9],
            telemetry=self.telemetry,
            stage_index=10,
        ) as stage_telemetry:
            deidentified = self.stage10_emit(
                normalized.original_text,
                emission_pii_result,
                effective_method=effective_method,
                keep_year=keep_year,
                date_shift_days=date_shift_days,
                patient_key=patient_key,
                date_shift_max_days=date_shift_max_days,
                date_shift_secret=date_shift_secret,
                keep_mapping=effective_keep_mapping,
                lang=route.lang,
                consistent=consistent,
                seed=seed,
                locale=locale,
                surrogate_vault=surrogate_vault,
                model_name=route.model_name,
                confidence_threshold=self.confidence_threshold,
                normalize_accents=self.normalize_accents,
                use_smart_merging=self.use_smart_merging,
                use_safety_sweep=self.use_safety_sweep,
                reversible_ids=bool(
                    self.policy is not None and self.policy.reversible_id
                ),
                policy_name=self.policy.name if self.policy is not None else None,
                policy=(
                    self.policy.name if self.policy is not None else "hipaa_safe_harbor"
                ),
                audit=audit,
                config=self.config,
                merge_adjacent_spans=(
                    self.merge_adjacent_spans and self.use_smart_merging
                ),
            )
            _record_telemetry_spans(stage_telemetry, final_spans)
            if stage_telemetry.active:
                stage_telemetry.set_redacted_length(len(deidentified.deidentified_text))
        if budget_clock is not None:
            budget_clock.check("pipeline.stage10_emit_complete")
        emission_spans = _remap_spans_to_original(
            final_spans,
            normalized,
            self.hmac_secret,
        )
        stage_results.append(
            PipelineStageResult(
                10,
                STAGE_NAMES[9],
                spans=emission_spans,
                metadata={
                    "redacted_text_hash": hmac_text_hash(
                        deidentified.deidentified_text,
                        self.hmac_secret,
                    ),
                    "audit_stage_count": 10,
                },
            )
        )
        if resolved_data_use_tags:
            deidentified.metadata = {
                **(deidentified.metadata or {}),
                "data_use": copy.deepcopy(serialized_data_use_decision),
            }
        audit_record = self._audit_record(
            context,
            stage_results,
            emission_spans,
            redacted_text=deidentified.deidentified_text,
            data_use_decision=(
                serialized_data_use_decision if resolved_data_use_tags else None
            ),
        )
        if budget_clock is not None:
            budget_clock.check("pipeline.complete")

        return PipelineResult(
            original_text=normalized.original_text,
            normalized_text=normalized.normalized_text,
            offset_map=normalized.offset_map,
            route=route,
            spans=emission_spans,
            stage_results=tuple(stage_results),
            redacted_text=deidentified.deidentified_text,
            audit_record=audit_record,
            deidentification_result=deidentified,
            stage_durations_ms=dict(stage_durations_ms),
            cascade_duration_ms=cascade_duration_ms,
            data_use_tags=resolved_data_use_tags,
            data_use_decision=serialized_data_use_decision,
        )

    def _normalize_code_mixed_tags(
        self,
        document: NormalizedDocument,
    ) -> tuple[Any, ...]:
        if not self.code_mixed:
            return ()

        from .pii_i18n import CodeMixedTokenTag, normalize_code_mixed_token_tags

        raw_tags = self.token_language_tags
        if raw_tags is None:
            from .lang_id_codemix import identify_token_languages

            raw_tags = identify_token_languages(
                document.original_text,
                model=self.lid_model,
            )
        source_tags = normalize_code_mixed_token_tags(
            document.original_text,
            raw_tags,
        )
        normalized_tags = []
        for tag in source_tags:
            start, end = document.offset_map.original_span_to_normalized(
                tag.start,
                tag.end,
            )
            if start >= end:
                raise InputError(
                    "A token language tag normalized to an empty span. Check the "
                    "tag offsets against the original text before retrying.",
                    details={"start": tag.start, "end": tag.end},
                )
            normalized_tags.append(CodeMixedTokenTag(start, end, tag.label))
        return tuple(normalized_tags)

    def stage1_normalize(self, text: str) -> NormalizedDocument:
        from ..processing.legacy_encoding import (
            _changed_source_units,
            convert_legacy_encoding,
        )

        legacy_conversion = convert_legacy_encoding(
            text,
            convert_zawgyi=self.convert_zawgyi,
        )
        legacy_text = legacy_conversion.text
        if legacy_conversion.encoding == "unicode":
            legacy_origins = tuple((index, index + 1) for index in range(len(text)))
        else:
            # Auto-detected ISCII reaches this API as a Latin-1 surrogate
            # string, so original byte and source-character offsets coincide.
            # Zawgyi converted from a ``str`` is indexed by code point.
            legacy_origins = legacy_conversion.offset_map.converted_to_original_spans

        repair_encoding, encoding_repair_metadata = _encoding_repairer()
        # Encoding repair is an optional (ftfy) capability. When it is
        # unavailable the repairer is the identity function, so calling it once
        # per segment is pure overhead: on a long note stage 1 would make one
        # no-op wrapper call per character. Detect the identity case once and
        # skip the per-segment repair call, keeping stage 1 near-linear in note
        # length without changing the normalized output.
        repair_active = repair_encoding is not _identity_text
        normalized_parts: list[str] = []
        original_to_normalized: list[int | None] = [None] * len(text)
        normalized_to_original: list[int] = []
        normalized_to_original_span: list[tuple[int, int]] = []
        normalized_length = 0

        for start, end, segment, is_whitespace in _iter_normalization_segments(
            legacy_text
        ):
            normalized_start = normalized_length
            if is_whitespace:
                normalized_segment = " "
            elif repair_active:
                normalized_segment = unicodedata.normalize(
                    "NFC",
                    repair_encoding(segment),
                )
            else:
                normalized_segment = unicodedata.normalize("NFC", segment)

            if not normalized_segment:
                continue

            source_spans = legacy_origins[start:end]
            source_start = min(span[0] for span in source_spans)
            source_end = max(span[1] for span in source_spans)
            for index in range(source_start, source_end):
                original_to_normalized[index] = normalized_start

            normalized_parts.append(normalized_segment)
            normalized_length += len(normalized_segment)
            for _ in normalized_segment:
                normalized_to_original.append(source_start)
                normalized_to_original_span.append((source_start, source_end))

        normalized_text = "".join(normalized_parts)
        offset_map = OffsetMap(
            original_to_normalized=tuple(original_to_normalized),
            normalized_to_original=tuple(normalized_to_original),
            normalized_to_original_span=tuple(normalized_to_original_span),
        )
        if legacy_conversion.encoding == "iscii":
            converted_bytes = sum(ord(char) >= 0x80 for char in text)
        elif legacy_conversion.encoding == "zawgyi":
            converted_bytes = _changed_source_units(text, legacy_conversion)
        else:
            converted_bytes = 0
        legacy_metadata: dict[str, Any] = {
            "encoding": legacy_conversion.encoding,
            "changed": legacy_conversion.changed,
            "converted_bytes": converted_bytes,
        }
        if legacy_conversion.zawgyi is not None:
            # Decision codes and counts only; never source text.
            legacy_metadata["reason"] = legacy_conversion.reason
            legacy_metadata["zawgyi"] = legacy_conversion.zawgyi.to_metadata()
        document = NormalizedDocument(
            original_text=text,
            normalized_text=normalized_text,
            offset_map=offset_map,
            metadata={
                "unicode_normalization": "NFC",
                "whitespace_collapsed": normalized_text != text,
                "original_length": len(text),
                "normalized_length": len(normalized_text),
                "encoding_repair": encoding_repair_metadata,
                "legacy_encoding": legacy_metadata,
            },
        )
        target_script = getattr(self.config, "chinese_target_script", None)
        if target_script is None:
            return document
        return _normalize_chinese_document(document, target_script)

    def stage2_language_script(self, text: str) -> LanguageRoute:
        from . import pii
        from .model_registry import get_default_pii_model
        from .pii_i18n import (
            INDIC_NER_LANGUAGES,
            NATIONAL_ID_ONLY_LANGUAGES,
            SUPPORTED_LANGUAGES,
            USER_SUPPLIED_MODEL_LANGUAGES,
            USER_SUPPLIED_PII_MODEL,
        )
        from .script_detect import detect_script

        if self.lang == "auto":
            router = self.language_router or LanguageRouter()
            decision = router.route(text)
            unsupported = [
                run.script
                for run in decision.runs
                if run.reason == "unsupported_script"
                and any(char.isalpha() for char in text[run.start : run.end])
            ]
            if unsupported and router.fallback_pack is None:
                raise InputError(
                    "Automatic routing encountered an unsupported script. "
                    "Configure an explicit LanguageRouter fallback_pack to proceed.",
                    details={
                        "reason": "unsupported_script",
                        "scripts": sorted(set(unsupported)),
                    },
                )
            lang = decision.language
            script = decision.dominant_script
            model_name = pii._resolve_effective_pii_model(self.model_name, lang)
            available_default_model: str | None = decision.dominant_pack.default_model
            if available_default_model == USER_SUPPLIED_PII_MODEL:
                # User-supplied-model route packs ship no weights; report no
                # default model, as the explicit-language path below does.
                available_default_model = None
            return LanguageRoute(
                lang=lang,
                script=script,
                model_name=model_name,
                decision=decision,
                metadata={
                    "available_default_model": available_default_model,
                    "dominant_pack": decision.dominant_pack.code,
                    "routing_confidence": decision.confidence,
                    "lid_backend": decision.lid_backend,
                    "runs": [_language_run_metadata(run) for run in decision.runs],
                    "run_overrides": [
                        _language_run_metadata(run) for run in decision.overrides
                    ],
                },
            )

        script = detect_script(text)
        lang = self.lang
        # Mirror ``pii._resolve_effective_pii_model`` so an explicit language the
        # core accepts is never rejected one stage earlier.
        accepted_languages = (
            SUPPORTED_LANGUAGES
            | INDIC_NER_LANGUAGES
            | NATIONAL_ID_ONLY_LANGUAGES
            | USER_SUPPLIED_MODEL_LANGUAGES
        )
        if lang not in accepted_languages:
            raise InputError(
                "The requested language is unsupported. Pass a registered "
                "language code or register a user-supplied model.",
                details={"supported_languages": sorted(accepted_languages)},
            )
        model_name = pii._resolve_effective_pii_model(self.model_name, lang)
        return LanguageRoute(
            lang=lang,
            script=script,
            model_name=model_name,
            # ``get_default_pii_model`` resolves registry placeholders to
            # ``None``, so a language with no bundled weights never reports a
            # sentinel string as an available model.
            metadata={"available_default_model": get_default_pii_model(lang)},
        )

    def stage3_doc_type_section(
        self,
        text: str,
        *,
        language: str | None = None,
    ) -> Mapping[str, Any]:
        if self.section_detector is not None:
            return dict(_call_section_detector(self.section_detector, text, language))

        try:
            sections = importlib.import_module("openmed.clinical.sections")
        except ImportError as exc:
            return {
                "section_hook": "unavailable",
                "sections": (),
                "section_detection": _section_detection_unavailable_metadata(exc),
            }

        if hasattr(sections, "detect_sections"):
            return {
                "document_type": sections.classify_document(text),
                "section_hook": "detect_sections",
                "sections": sections.detect_sections(text, language=language),
                "section_detection": {
                    "feature": "clinical section detection",
                    "available": True,
                    "skipped": False,
                    "dependency": "openmed.clinical.sections",
                    "language": language,
                },
            }
        return {
            "section_hook": "unavailable",
            "sections": (),
            "section_detection": {
                "feature": "clinical section detection",
                "available": False,
                "skipped": True,
                "dependency": "openmed.clinical.sections.detect_sections",
                "reason": "detect_sections hook is not registered",
            },
        }

    def stage4_deterministic_detectors(
        self,
        text: str,
        context: PipelineContext,
    ) -> tuple[OpenMedSpan, ...]:
        from .safety_sweep import safety_sweep

        entities = safety_sweep(
            text,
            [],
            lang=context.route.lang,
            patterns=self._deterministic_patterns(text, context),
        )
        custom_spans = self._custom_deny_spans(text, context)
        registered_spans = self._registered_detector_spans(
            text,
            context,
            pipeline_stage=STAGE_NAMES[3],
        )
        registered_spans = tuple(
            span
            for span in registered_spans
            if not (
                span.detector == "builtin:indian_multi_id"
                and any(
                    span.start < custom.end and span.end > custom.start
                    for custom in custom_spans
                )
            )
        )
        rule_spans = self._entities_to_spans(
            entities,
            text,
            context,
            default_detector="rules:regex",
            stage=STAGE_NAMES[3],
        )
        from .detector_plugins import INDIAN_MULTI_ID_ENTITY_TYPES

        rule_spans = tuple(
            span
            for span in rule_spans
            if not (
                span.entity_type in INDIAN_MULTI_ID_ENTITY_TYPES
                and any(
                    span.start < custom.end and span.end > custom.start
                    for custom in custom_spans
                )
            )
        )
        return (
            rule_spans
            + custom_spans
            + self._transliterated_name_spans(text, context)
            + registered_spans
        )

    def stage5_fast_pii_model(
        self,
        text: str,
        route: LanguageRoute,
        *,
        locale: str | None = None,
        token_language_tags: Sequence[Any] = (),
    ) -> Any:
        code_mixed_kwargs = (
            {
                "code_mixed": True,
                "token_language_tags": token_language_tags,
                "transliterated_name_config": self.transliterated_name_recognizer,
            }
            if self.code_mixed
            else {}
        )
        if self.model_detector is not None:
            return self.model_detector(
                text,
                model_name=route.model_name,
                confidence_threshold=self.confidence_threshold,
                config=self.config,
                use_smart_merging=self.use_smart_merging,
                lang=route.lang,
                locale=locale,
                normalize_accents=self.normalize_accents,
                loader=self.loader,
                **code_mixed_kwargs,
            )

        from . import pii

        if self.code_mixed:
            return pii.extract_pii(
                text,
                self.model_name,
                self.confidence_threshold,
                self.config,
                self.use_smart_merging,
                lang=route.lang,
                locale=locale,
                normalize_accents=self.normalize_accents,
                preserve_whitespace=self.preserve_whitespace,
                loader=self.loader,
                abdm=self._indian_multi_id_enabled_for(
                    lang=route.lang,
                    locale=locale,
                ),
                code_mixed=True,
                token_language_tags=token_language_tags,
                transliterated_name_config=self.transliterated_name_recognizer,
            )
        return pii.extract_pii(
            text,
            route.model_name,
            self.confidence_threshold,
            self.config,
            self.use_smart_merging,
            lang=route.lang,
            locale=locale,
            normalize_accents=self.normalize_accents,
            preserve_whitespace=self.preserve_whitespace,
            loader=self.loader,
            abdm=self._indian_multi_id_enabled_for(
                lang=route.lang,
                locale=locale,
            ),
            batch_size=getattr(self.config, "batch_size", None),
            num_workers=getattr(self.config, "num_workers", None),
        )

    def stage6_clinical_phi_model(
        self,
        text: str,
        context: PipelineContext,
    ) -> tuple[OpenMedSpan, ...]:
        if self.clinical_model_detector is None:
            return ()

        result = self.clinical_model_detector(text, context=context)
        return self._entities_to_spans(
            getattr(result, "entities", ()),
            text,
            context,
            default_detector=f"model:{getattr(result, 'model_name', 'clinical_phi')}",
            stage=STAGE_NAMES[5],
        ) + self._registered_detector_spans(
            text,
            context,
            pipeline_stage=STAGE_NAMES[5],
        )

    def _apply_calibration_thresholds(
        self,
        pii_result: Any,
        route: LanguageRoute,
    ) -> None:
        if self.calibration_thresholds is None:
            return

        result_model = str(getattr(pii_result, "model_name", None) or route.model_name)
        active = self.calibration_thresholds.active_for(
            model_id=result_model,
            language=route.lang,
        )
        defense = self.calibration_thresholds.membership_defense_policy
        retained = []
        filtered = 0
        for entity in getattr(pii_result, "entities", ()):
            label = normalize_label(str(getattr(entity, "label", "") or ""), route.lang)
            threshold = self.calibration_thresholds.lookup(
                label,
                route.lang,
                model_id=result_model,
                default=self.confidence_threshold,
            )
            active[label] = threshold
            metadata = dict(getattr(entity, "metadata", None) or {})
            metadata["calibration_threshold"] = {
                "threshold": threshold,
                "source": self.calibration_thresholds.source_path or "inline",
                "schema_version": self.calibration_thresholds.schema_version,
                "model_id": result_model,
                "language": route.lang,
            }
            raw_confidence = float(getattr(entity, "confidence", 0.0) or 0.0)
            defended_confidence = defense.apply_score(raw_confidence)
            if defense.enabled:
                metadata["membership_defense"] = {
                    "enabled": True,
                    "raw_confidence": raw_confidence,
                    "defended_confidence": defended_confidence,
                    "clip_min": defense.clip_min,
                    "clip_max": defense.clip_max,
                    "temperature": defense.temperature,
                    "smoothing": defense.smoothing,
                }
                entity.confidence = defended_confidence
            entity.metadata = metadata
            if defended_confidence >= threshold:
                retained.append(entity)
            else:
                filtered += 1

        pii_result.entities = retained
        if hasattr(pii_result, "num_entities"):
            pii_result.num_entities = len(retained)
        metadata = dict(getattr(pii_result, "metadata", None) or {})
        metadata["calibration_thresholds"] = {
            "active": active,
            "filtered_entities": filtered,
            "source": self.calibration_thresholds.source_path or "inline",
            "schema_version": self.calibration_thresholds.schema_version,
            "model_id": result_model,
            "suite": self.calibration_thresholds.suite,
            "membership_defense": defense.to_dict(),
        }
        pii_result.metadata = metadata

    def stage7_arbitration(
        self,
        spans: Sequence[OpenMedSpan],
        context: PipelineContext,
    ) -> tuple[OpenMedSpan, ...]:
        if self.arbitration is not None:
            return tuple(self.arbitration(spans, context))
        from .arbitration import arbitrate

        return arbitrate(
            spans,
            mode=self.arbitration_mode,
            strict_no_leak=self.strict_no_leak,
            language=context.route.lang,
            policy_profile=self.policy_profile,
            calibrator=self.score_calibrator,
            label_floors=self.arbitration_label_floors,
            high_recall_label_floors=self.high_recall_label_floors,
            threshold_matrix=self.threshold_matrix,
        )

    def stage8_policy_actions(
        self,
        spans: Sequence[OpenMedSpan],
        context: PipelineContext,
        *,
        explain: bool = False,
    ) -> tuple[OpenMedSpan, ...]:
        if self.policy_actions is not None:
            return tuple(self.policy_actions(spans, context))
        if self.policy is not None:
            return tuple(
                _apply_policy_action(span, self.policy, language=context.route.lang)
                for span in spans
            )
        return tuple(
            _apply_threshold_action(
                span,
                language=context.route.lang,
                policy_profile=self.policy_profile,
                strict_no_leak=self.strict_no_leak,
                matrix=self.threshold_matrix,
                explain=explain,
            )
            for span in spans
        )

    def stage9_safety_sweep(
        self,
        text: str,
        pii_result: Any,
        context: PipelineContext,
    ) -> tuple[tuple[OpenMedSpan, ...], Mapping[str, Any]]:
        before = _redacted_char_count(getattr(pii_result, "entities", ()))
        spans_added = 0
        if self.use_safety_sweep:
            from . import pii

            pii_result, spans_added = pii._apply_safety_sweep_to_result(
                text,
                pii_result,
                lang=context.route.lang,
                locale=context.locale,
                patterns=(
                    self._deterministic_patterns(text, context)
                    if self.code_mixed
                    else None
                ),
            )
        after = _redacted_char_count(getattr(pii_result, "entities", ()))
        if after < before:
            raise InternalError(
                "The safety sweep reduced the redacted character count. Stop "
                "processing and report this invariant failure.",
                details={"before": before, "after": after},
            )
        if self.custom_recognizer is not None:
            from . import pii

            pii._suppress_custom_allowed_entities(
                text,
                pii_result,
                self.custom_recognizer,
            )

        pii_result, adjacent_merges = self._merge_adjacent_fragments(
            text,
            pii_result,
            context,
        )

        if self.policy is not None:
            _stamp_policy_actions_on_entities(
                pii_result,
                self.policy,
                language=context.route.lang,
            )

        spans = self._entities_to_spans(
            getattr(pii_result, "entities", ()),
            text,
            context,
            default_detector=(
                f"model:{getattr(pii_result, 'model_name', context.route.model_name)}"
            ),
            stage=STAGE_NAMES[8],
        )
        if self.policy is not None:
            spans = tuple(
                _apply_policy_action(
                    span,
                    self.policy,
                    language=context.route.lang,
                )
                for span in spans
            )
        metadata: dict[str, Any] = {
            "enabled": self.use_safety_sweep,
            "spans_added": spans_added,
            "redacted_chars_before": before,
            "redacted_chars_after": after,
            "custom_allow_spans": (
                len(self.custom_recognizer.allow_matches(text))
                if self.custom_recognizer is not None
                else 0
            ),
        }
        if adjacent_merges is not None:
            metadata["adjacent_span_merges"] = adjacent_merges
        return spans, metadata

    def _merge_adjacent_fragments(
        self,
        text: str,
        pii_result: Any,
        context: PipelineContext,
    ) -> tuple[Any, int | None]:
        """Join adjacent same-family fragments of the final entity set.

        Opt-in through ``merge_adjacent_spans``; the count is ``None`` when
        the option is off. The step runs after every detector and the safety
        sweep, on the entities that are about to be redacted. So thresholds
        and arbitration never act on a merged span, and the merge cannot
        change which fragments are redacted.

        ``text`` is the normalized text, where stage 1 turned every
        whitespace run into one space. The gap between two fragments is
        therefore read from the original text through the offset map, so a
        line break or a long gap in the source still stops the merge. The
        merged entity stays in normalized offsets like every other entity
        of this stage.
        """
        if not (self.merge_adjacent_spans and self.use_smart_merging):
            return pii_result, None

        from . import pii

        can_join: Callable[[str, str], bool] | None = None
        if self.policy is not None:
            policy = self.policy
            lang = context.route.lang

            def same_policy_action(left_label: str, right_label: str) -> bool:
                # A merged span takes one policy action. Only join fragments
                # that the policy already treats alike.
                return policy.action_for(left_label, lang=lang) == policy.action_for(
                    right_label, lang=lang
                )

            can_join = same_policy_action

        return pii._merge_adjacent_spans_in_result(
            text,
            pii_result,
            source_text=context.original_text,
            to_source_offsets=context.offset_map.normalized_span_to_original_offsets,
            can_join=can_join,
        )

    def _protect_clinical_spans(
        self,
        text: str,
        spans: Sequence[OpenMedSpan],
        context: PipelineContext,
    ) -> tuple[tuple[OpenMedSpan, ...], Mapping[str, Any]]:
        from .clinical_protect import filter_protected_spans

        result = filter_protected_spans(
            spans,
            text,
            lang=context.route.lang,
            **self.clinical_protect_options,
        )
        metadata = dict(result.metadata["clinical_protection"])
        metadata["enabled"] = bool(self.clinical_protect_options.get("enabled", True))
        return tuple(result.spans), {"clinical_protection": metadata}

    def stage10_emit(
        self,
        text: str,
        pii_result: Any,
        *,
        effective_method: DeidentificationMethod,
        keep_year: bool,
        date_shift_days: Optional[int],
        patient_key: Optional[str | bytes],
        date_shift_max_days: Optional[int],
        date_shift_secret: Optional[str | bytes],
        keep_mapping: bool,
        lang: str,
        consistent: bool,
        seed: Optional[int],
        locale: Optional[str],
        surrogate_vault: Any = None,
        model_name: str,
        confidence_threshold: float,
        normalize_accents: Optional[bool],
        use_smart_merging: bool,
        use_safety_sweep: bool,
        reversible_ids: bool = False,
        policy_name: Optional[str] = None,
        policy: str = "hipaa_safe_harbor",
        audit: bool = False,
        config: Any = None,
        merge_adjacent_spans: bool = False,
    ) -> Any:
        from . import pii

        return pii._build_deidentification_result(
            text,
            pii_result,
            effective_method=effective_method,
            keep_year=keep_year,
            date_shift_days=date_shift_days,
            patient_key=patient_key,
            date_shift_max_days=date_shift_max_days,
            date_shift_secret=date_shift_secret,
            keep_mapping=keep_mapping,
            lang=lang,
            consistent=consistent,
            seed=seed,
            locale=locale,
            surrogate_vault=surrogate_vault,
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            normalize_accents=normalize_accents,
            use_smart_merging=use_smart_merging,
            use_safety_sweep=use_safety_sweep,
            reversible_ids=reversible_ids,
            policy_name=policy_name,
            policy=policy,
            audit=audit,
            config=config,
            merge_adjacent_spans=merge_adjacent_spans,
        )

    def _entities_to_spans(
        self,
        entities: Sequence[Any],
        text: str,
        context: PipelineContext,
        *,
        default_detector: str,
        stage: str,
    ) -> tuple[OpenMedSpan, ...]:
        spans: list[OpenMedSpan] = []
        for entity in entities:
            bounds = _entity_bounds(entity, text)
            if bounds is None:
                continue
            start, end = bounds
            surface = text[start:end]
            label = str(getattr(entity, "label", "") or "")
            canonical = normalize_label(label, lang=context.route.lang)
            detector = _detector_for_entity(entity, default_detector)
            metadata = dict(getattr(entity, "metadata", None) or {})
            metadata.setdefault("pipeline_stage", stage)
            hipaa_class = hipaa_class_for(canonical, lang=context.route.lang)
            spans.append(
                OpenMedSpan(
                    doc_id=context.doc_id,
                    start=start,
                    end=end,
                    text_hash=hmac_text_hash(surface, self.hmac_secret),
                    entity_type=label or canonical,
                    canonical_label=canonical,
                    policy_label=policy_label_for(canonical, lang=context.route.lang),
                    regulatory_tags=(hipaa_class,) if hipaa_class is not None else (),
                    score=float(getattr(entity, "confidence", 0.0) or 0.0),
                    detector=detector,
                    evidence=_evidence_for_entity(entity),
                    section=_section_for_span(start, end, context.section_metadata),
                    metadata=metadata,
                )
            )
        return tuple(spans)

    def _registered_detector_spans(
        self,
        text: str,
        context: PipelineContext,
        *,
        pipeline_stage: str,
    ) -> tuple[OpenMedSpan, ...]:
        from .detector_plugins import (
            INDIAN_MULTI_ID_DETECTOR,
            detector_provenance,
            iter_detectors,
        )

        plugin_stage = _PIPELINE_TO_PLUGIN_STAGE[pipeline_stage]
        spans: list[OpenMedSpan] = []
        for spec in iter_detectors(plugin_stage, context.route.lang):
            if (
                spec.name == INDIAN_MULTI_ID_DETECTOR
                and not self._indian_multi_id_enabled(context)
            ):
                continue
            try:
                detected = _call_detector_plugin(spec, text, context)
            except Exception as exc:
                logger.warning(
                    "OpenMed detector plugin %s failed in %s stage: %s",
                    spec.name,
                    plugin_stage,
                    exc.__class__.__name__,
                )
                continue

            for span in detected or ():
                if not isinstance(span, OpenMedSpan):
                    logger.warning(
                        "OpenMed detector plugin %s returned a non-span record",
                        spec.name,
                    )
                    continue
                if span.start < 0 or span.end <= span.start or span.end > len(text):
                    logger.warning(
                        "OpenMed detector plugin %s returned invalid offsets",
                        spec.name,
                    )
                    continue

                surface = text[span.start : span.end]
                canonical = normalize_label(span.canonical_label, context.route.lang)
                metadata = _sanitize_plugin_mapping(span.metadata, surface)
                metadata.setdefault("pipeline_stage", pipeline_stage)
                metadata.setdefault("plugin_detector", spec.name)
                evidence = _sanitize_plugin_mapping(span.evidence, surface)
                hipaa_class = hipaa_class_for(canonical, lang=context.route.lang)
                spans.append(
                    replace(
                        span,
                        doc_id=context.doc_id,
                        text_hash=hmac_text_hash(surface, self.hmac_secret),
                        entity_type=span.entity_type or canonical,
                        canonical_label=canonical,
                        policy_label=policy_label_for(
                            canonical,
                            lang=context.route.lang,
                        ),
                        regulatory_tags=(hipaa_class,)
                        if hipaa_class is not None
                        else (),
                        detector=detector_provenance(spec),
                        evidence=evidence,
                        section=span.section
                        or _section_for_span(
                            span.start,
                            span.end,
                            context.section_metadata,
                        ),
                        metadata=metadata,
                    )
                )
        return tuple(spans)

    def _custom_deny_spans(
        self,
        text: str,
        context: PipelineContext,
    ) -> tuple[OpenMedSpan, ...]:
        if self.custom_recognizer is None:
            return ()
        entities = self.custom_recognizer.detect_entities(
            text,
            hmac_secret=self.hmac_secret,
        )
        return self._entities_to_spans(
            entities,
            text,
            context,
            default_detector=CUSTOM_DENY_DETECTOR,
            stage=STAGE_NAMES[3],
        )

    def _deterministic_patterns(
        self,
        text: str,
        context: PipelineContext,
    ) -> list[PIIPattern]:
        if not self.code_mixed:
            return _deterministic_patterns(
                context.route.lang,
                locale=context.locale,
                include_indian_multi_id=self._indian_multi_id_enabled(context),
            )
        from .pii_i18n import get_patterns_for_code_mixed_tags

        return get_patterns_for_code_mixed_tags(
            text,
            context.token_language_tags,
            base_lang=context.route.lang,
            locale=context.locale,
            include_indian_multi_id=self._indian_multi_id_enabled(context),
        )

    def _indian_multi_id_enabled(self, context: PipelineContext) -> bool:
        """Resolve explicit or India-route activation for the built-in pack."""

        return self._indian_multi_id_enabled_for(
            lang=context.route.lang,
            locale=context.locale,
        )

    def _indian_multi_id_enabled_for(
        self,
        *,
        lang: str,
        locale: str | None,
    ) -> bool:
        """Resolve the multi-ID pack without retaining request text."""

        if self.indian_multi_id is not None:
            return self.indian_multi_id
        from .custom_recognizer import abdm_mode_enabled

        return abdm_mode_enabled(
            None,
            policy=self.policy,
            lang=lang,
            locale=locale,
        )

    def _transliterated_name_spans(
        self,
        text: str,
        context: PipelineContext,
    ) -> tuple[OpenMedSpan, ...]:
        recognizer = self.transliterated_name_recognizer
        if recognizer is None:
            return ()
        from .pii_i18n import code_mixed_route_active

        if not code_mixed_route_active(text, context.token_language_tags):
            return ()
        spans = recognizer.detect_spans(
            text,
            doc_id=context.doc_id,
            hmac_secret=self.hmac_secret,
            lang=context.route.lang,
        )
        return tuple(
            replace(
                span,
                detector="custom:hinglish-name",
                metadata={
                    **dict(span.metadata),
                    "pipeline_stage": STAGE_NAMES[3],
                    "code_mixed": {
                        "mode": "hinglish",
                        "source_script": "Latin",
                    },
                },
            )
            for span in spans
        )

    def _suppress_custom_allowed_spans(
        self,
        text: str,
        spans: Sequence[OpenMedSpan],
    ) -> tuple[tuple[OpenMedSpan, ...], Mapping[str, Any]]:
        if self.custom_recognizer is None:
            return tuple(spans), {}
        filtered, suppressed = self.custom_recognizer.suppress_spans(text, spans)
        return filtered, {
            "custom_allow_spans": len(self.custom_recognizer.allow_matches(text)),
            "custom_allow_suppressed_spans": suppressed,
        }

    def _audit_record(
        self,
        context: PipelineContext,
        stage_results: Sequence[PipelineStageResult],
        final_spans: Sequence[OpenMedSpan],
        *,
        redacted_text: str,
        data_use_decision: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        # The audit record is reproducible: it carries only offsets, hashes,
        # counts, and provenance -- never wall-clock timings, which are
        # non-deterministic. Per-stage and shared cascade latency live only on
        # ``PipelineResult.stage_durations_ms`` and ``cascade_duration_ms``.
        record = {
            "doc_id": context.doc_id,
            "language": context.route.lang,
            "script": context.route.script,
            "model_name": context.route.model_name,
            "input_text_hash": hmac_text_hash(
                context.normalized_text, self.hmac_secret
            ),
            "redacted_text_hash": hmac_text_hash(redacted_text, self.hmac_secret),
            "normalized_length": len(context.normalized_text),
            "redacted_length": len(redacted_text),
            "span_count": len(final_spans),
            "stages": [
                {
                    "stage": result.stage,
                    "name": result.name,
                    "span_count": len(result.spans),
                    "metadata": dict(result.metadata),
                }
                for result in stage_results
            ],
        }
        if self.policy is not None:
            record["policy"] = {
                "name": self.policy.name,
                "schema_version": self.policy.schema_version,
                "arbitration_mode": self.policy.arbitration_mode,
                "threshold_profile": self.policy.threshold_profile,
            }
        if data_use_decision is not None:
            record["data_use"] = copy.deepcopy(dict(data_use_decision))
        return record


@contextmanager
def _stage_timer(
    durations_ms: dict[str, float],
    stage_name: str,
    *,
    telemetry: PipelineTelemetry,
    stage_index: int,
) -> Iterator[StageTelemetry]:
    """Record the wall-clock duration of a pipeline stage in milliseconds.

    The recorded value is a latency measurement only; it carries no document
    text and may be used for transient metrics or logs. It is deliberately not
    persisted in the reproducible pipeline audit record. The shared
    :class:`~openmed.utils.profiling.Timer` measurement also finishes the
    optional telemetry span and histogram, avoiding a duplicate timing clock.
    """
    timer = Timer().start()
    with telemetry.stage_span(stage_index, stage_name) as recorder:
        try:
            yield recorder
        finally:
            elapsed_ms = timer.stop()
            durations_ms[stage_name] = durations_ms.get(stage_name, 0.0) + elapsed_ms
            recorder.finish(elapsed_ms)


def _record_telemetry_spans(
    recorder: StageTelemetry,
    spans: Sequence[OpenMedSpan],
) -> None:
    """Attach aggregate, canonical output signals to one stage recorder."""
    if not recorder.active:
        return
    recorder.set_span_count(len(spans))
    recorder.set_entity_count(len(spans))
    recorder.set_labels(tuple(span.canonical_label for span in spans))
    if spans:
        recorder.set_offset_range(
            min(span.start for span in spans),
            max(span.end for span in spans),
        )


def _iter_normalization_segments(text: str):
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            start = index
            index += 1
            while index < len(text) and text[index].isspace():
                index += 1
            yield start, index, text[start:index], True
            continue

        start = index
        index += 1
        while index < len(text) and unicodedata.combining(text[index]):
            index += 1
        yield start, index, text[start:index], False


def _identity_text(text: str) -> str:
    return text


def _reject_unconverted_legacy_text(document: NormalizedDocument) -> None:
    """Refuse to route text whose suspected legacy encoding was left as-is."""

    from ..processing.legacy_encoding import LEGACY_ENCODING_UNCONVERTED

    legacy = document.metadata.get("legacy_encoding") or {}
    if legacy.get("reason") != LEGACY_ENCODING_UNCONVERTED:
        return
    zawgyi = legacy.get("zawgyi") or {}
    raise InputError(
        "Zawgyi-encoded Burmese was detected but Zawgyi conversion is disabled. "
        "Enable convert_zawgyi or convert the text to Unicode before routing.",
        details={
            "reason": LEGACY_ENCODING_UNCONVERTED,
            "suspected_encoding": "zawgyi",
            "confidence": zawgyi.get("confidence"),
            "myanmar_chars": zawgyi.get("myanmar_chars"),
        },
    )


def _normalize_chinese_document(
    document: NormalizedDocument,
    target_script: str,
) -> NormalizedDocument:
    """Compose optional OpenCC conversion into a stage-one source map."""

    from ..processing.zh_normalize import normalize_chinese_variants

    conversion = normalize_chinese_variants(
        document.normalized_text,
        target_script,
    )
    base_spans = document.offset_map.normalized_to_original_span
    composed_spans: list[tuple[int, int]] = []
    for source_start, source_end in conversion.char_origins:
        if source_start < source_end:
            spans = base_spans[source_start:source_end]
            composed_spans.append(
                (
                    min(span[0] for span in spans),
                    max(span[1] for span in spans),
                )
            )
        else:
            anchor = (
                base_spans[source_start][0]
                if source_start < len(base_spans)
                else len(document.original_text)
            )
            composed_spans.append((anchor, anchor))

    original_to_normalized: list[int | None] = [None] * len(document.original_text)
    for normalized_index, (original_start, original_end) in enumerate(composed_spans):
        for original_index in range(original_start, original_end):
            if original_to_normalized[original_index] is None:
                original_to_normalized[original_index] = normalized_index

    offset_map = OffsetMap(
        original_to_normalized=tuple(original_to_normalized),
        normalized_to_original=tuple(span[0] for span in composed_spans),
        normalized_to_original_span=tuple(composed_spans),
    )
    metadata = dict(document.metadata)
    metadata["normalized_length"] = len(conversion.text)
    metadata["chinese_variant_normalization"] = {
        "changed": conversion.changed,
        "config": conversion.config.value,
        "enabled": True,
        "opencc_available": conversion.opencc_available,
        "target_script": target_script,
    }
    return NormalizedDocument(
        original_text=document.original_text,
        normalized_text=conversion.text,
        offset_map=offset_map,
        metadata=metadata,
    )


def _encoding_repairer() -> tuple[Callable[[str], str], Mapping[str, Any]]:
    from .pii import _optional_dependency_status

    try:
        from ftfy import fix_text
    except ImportError as exc:
        return _identity_text, _optional_dependency_status(
            package="ftfy",
            feature="encoding repair",
            available=False,
            skipped=True,
            reason=f"missing optional dependency: {exc.name or 'ftfy'}",
        )
    return fix_text, _optional_dependency_status(
        package="ftfy",
        feature="encoding repair",
        available=True,
        skipped=False,
    )


def _repair_encoding_segment(
    segment: str,
    *,
    repair_encoding: Callable[[str], str] | None = None,
) -> str:
    if repair_encoding is None:
        repair_encoding, _ = _encoding_repairer()
    return repair_encoding(segment)


def _section_detection_unavailable_metadata(exc: ImportError) -> dict[str, Any]:
    dependency = exc.name or "openmed.clinical.sections"
    return {
        "feature": "clinical section detection",
        "available": False,
        "skipped": True,
        "dependency": dependency,
        "reason": f"missing optional capability: {dependency}",
    }


def _call_section_detector(
    detector: Callable[..., Mapping[str, Any]],
    text: str,
    language: str | None,
) -> Mapping[str, Any]:
    if language is None:
        return detector(text)
    try:
        signature = inspect.signature(detector)
    except (TypeError, ValueError):
        return detector(text)
    accepts_language = "language" in signature.parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_language:
        return detector(text, language=language)
    return detector(text)


def _remap_section_metadata_to_normalized(
    section_metadata: Mapping[str, Any],
    document: NormalizedDocument,
) -> Mapping[str, Any]:
    sections = section_metadata.get("sections")
    if not sections:
        return section_metadata
    try:
        section_iter = iter(sections)
    except TypeError:
        return section_metadata
    remapped_sections = tuple(
        _remap_section_to_normalized(section, document.offset_map)
        for section in section_iter
    )
    return {**dict(section_metadata), "sections": remapped_sections}


def _remap_section_to_normalized(section: Any, offset_map: OffsetMap) -> Any:
    if isinstance(section, Mapping):
        data = dict(section)
    else:
        label = _section_label(section)
        section_start = getattr(section, "start", None)
        section_end = getattr(section, "end", None)
        if (
            label is None
            or not isinstance(section_start, int)
            or not isinstance(section_end, int)
        ):
            return section
        data = {"label": label, "start": section_start, "end": section_end}

    start = data.get("start")
    end = data.get("end")
    if isinstance(start, int) and isinstance(end, int):
        data["start"], data["end"] = offset_map.original_span_to_normalized(start, end)

    header_start = data.get("header_start")
    header_end = data.get("header_end")
    if isinstance(header_start, int) and isinstance(header_end, int):
        data["header_start"], data["header_end"] = (
            offset_map.original_span_to_normalized(header_start, header_end)
        )

    content_start = data.get("content_start")
    if isinstance(content_start, int):
        data["content_start"] = offset_map.original_span_to_normalized(
            content_start,
            content_start,
        )[0]
    return data


def _language_run_metadata(run: Any) -> dict[str, object]:
    """Return PHI-free, offset-only metadata for one language run."""

    return {
        "start": run.start,
        "end": run.end,
        "script": run.script,
        "language": run.language,
        "confidence": run.confidence,
        "source": run.source,
        "reason": run.reason,
    }


def _deterministic_patterns(
    lang: str,
    locale: str | None = None,
    *,
    include_indian_multi_id: bool = True,
) -> list[PIIPattern]:
    from .anonymizer.providers import clinical_ids

    luhn_mrn = PIIPattern(
        r"\b(?:MRN|mrn)[:\s#-]*(?:\d[\s-]?){13,19}\b",
        "medical_record_number",
        priority=20,
        base_score=0.95,
        context_words=["mrn", "medical record", "patient id", "record number"],
        context_boost=0.05,
        validator=clinical_ids.validate_luhn,
    )
    if lang == "en":
        from .pii_i18n import _numeric_date_pattern

        if locale is None:
            return [luhn_mrn, *PII_PATTERNS, _numeric_date_pattern(lang)]

        from .pii_i18n import LOCALE_PII_PATTERNS

        locale_key = locale.strip().replace("-", "_").casefold()
        locale_patterns = LOCALE_PII_PATTERNS.get(locale_key, [])
        if not include_indian_multi_id:
            from .pii_i18n import INDIAN_MULTI_ID_PII_PATTERNS

            indian_pattern_ids = {
                id(pattern) for pattern in INDIAN_MULTI_ID_PII_PATTERNS
            }
            locale_patterns = [
                pattern
                for pattern in locale_patterns
                if id(pattern) not in indian_pattern_ids
            ]
        return [
            luhn_mrn,
            *PII_PATTERNS,
            *locale_patterns,
            _numeric_date_pattern(locale or lang),
        ]

    from .pii_i18n import get_patterns_for_language

    return [
        luhn_mrn,
        *get_patterns_for_language(
            lang,
            locale=locale,
            include_indian_multi_id=include_indian_multi_id,
        ),
    ]


def _entity_bounds(entity: Any, text: str) -> tuple[int, int] | None:
    start = getattr(entity, "start", None)
    end = getattr(entity, "end", None)
    if (
        isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start <= end <= len(text)
    ):
        return start, end

    surface = str(getattr(entity, "text", "") or "")
    if not surface:
        return None
    found = text.find(surface)
    if found < 0:
        return None
    return found, found + len(surface)


def _detector_for_entity(entity: Any, default_detector: str) -> str:
    metadata = dict(getattr(entity, "metadata", None) or {})
    detector = metadata.get("detector") or metadata.get("source")
    if detector and str(detector).startswith(
        ("rules:", "model:", "builtin:", "plugin:", "custom:")
    ):
        return str(detector)

    sweep = metadata.get("safety_sweep") if isinstance(metadata, Mapping) else None
    pattern = str((sweep or {}).get("pattern", ""))
    label = str(getattr(entity, "label", "") or "")
    if label == "medical_record_number" and "13,19" in pattern:
        return "rules:mrn_luhn"
    if label == "medical_record_number":
        return "rules:mrn_regex"
    if label in {"credit_debit_card", "credit_card"}:
        return "rules:luhn"
    if label == "npi":
        return "rules:npi_luhn"
    if label == "iban":
        return "rules:iban_mod97"
    if label == "ssn":
        return "rules:ssn"
    if detector == "safety_sweep":
        return "rules:regex"
    return default_detector


def _evidence_for_entity(entity: Any) -> Mapping[str, Any]:
    metadata = dict(getattr(entity, "metadata", None) or {})
    evidence: dict[str, Any] = {}
    if "safety_sweep" in metadata:
        evidence["rule"] = metadata["safety_sweep"]
    if "patterns_version" in metadata:
        evidence["patterns_version"] = metadata["patterns_version"]
    if "custom_recognizer" in metadata:
        evidence["custom_recognizer"] = metadata["custom_recognizer"]
    return evidence


def _section_for_span(
    start: int,
    _end: int,
    section_metadata: Mapping[str, Any],
) -> str | None:
    """Return the section whose [start, end) range contains the span start."""
    return _section_label_for_start(start, _section_ranges(section_metadata))


def _stamp_span_sections(
    spans: Sequence[OpenMedSpan],
    section_metadata: Mapping[str, Any],
) -> tuple[OpenMedSpan, ...]:
    section_ranges = _section_ranges(section_metadata)
    if not section_ranges:
        return tuple(spans)

    stamped: list[OpenMedSpan] = []
    for span in spans:
        section = _section_label_for_start(span.start, section_ranges)
        if span.section == section:
            stamped.append(span)
        else:
            stamped.append(replace(span, section=section))
    return tuple(stamped)


def _section_ranges(
    section_metadata: Mapping[str, Any],
) -> tuple[tuple[int, int, str], ...]:
    sections = section_metadata.get("sections")
    if not sections:
        return ()
    try:
        section_iter = iter(sections)
    except TypeError:
        return ()

    ranges: list[tuple[int, int, str]] = []
    for section in section_iter:
        if isinstance(section, Mapping):
            section_start = section.get("start")
            section_end = section.get("end")
            section_label = _section_label(section)
        else:
            section_start = getattr(section, "start", None)
            section_end = getattr(section, "end", None)
            section_label = _section_label(section)
        if not (
            isinstance(section_start, int)
            and isinstance(section_end, int)
            and section_start < section_end
            and section_label is not None
        ):
            continue
        if section_label == "unsectioned":
            continue
        ranges.append((section_start, section_end, section_label))
    return tuple(sorted(ranges, key=lambda item: (item[0], item[1], item[2])))


def _section_label(section: Any) -> str | None:
    for field_name in (
        "label",
        "name",
        "section",
        "section_label",
        "section_name",
        "title",
    ):
        if isinstance(section, Mapping):
            value = section.get(field_name)
        else:
            value = getattr(section, field_name, None)
        if value is not None:
            label = str(value).strip()
            if label:
                return label
    return None


def _section_label_for_start(
    start: int,
    section_ranges: Sequence[tuple[int, int, str]],
) -> str | None:
    for section_start, section_end, label in section_ranges:
        if section_start <= start < section_end:
            return label
    return None


def _redacted_char_count(entities: Sequence[Any]) -> int:
    intervals: list[tuple[int, int]] = []
    for entity in entities:
        start = getattr(entity, "start", None)
        end = getattr(entity, "end", None)
        if isinstance(start, int) and isinstance(end, int) and start < end:
            intervals.append((start, end))
    if not intervals:
        return 0

    intervals.sort()
    total = 0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
            continue
        total += current_end - current_start
        current_start, current_end = start, end
    total += current_end - current_start
    return total


def _arbitration_trace_metadata(
    candidates: Sequence[OpenMedSpan],
    winners: Sequence[OpenMedSpan],
    *,
    mode: str | None,
    strict_no_leak: bool,
    language: str,
    policy_profile: str | None,
    label_floors: Mapping[str, float] | None,
    high_recall_label_floors: Mapping[str, float] | None,
    threshold_matrix: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    from .arbitration import (
        DEFAULT_BALANCED_FLOOR,
        DEFAULT_HIGH_RECALL_FLOOR,
        MODE_HIGH_RECALL_UNION,
        arbitration_mode,
    )

    selected_mode = arbitration_mode(strict_no_leak=strict_no_leak, mode=mode)
    resolved_profile = _arbitration_profile(
        selected_mode,
        strict_no_leak=strict_no_leak,
        policy_profile=policy_profile,
    )
    if selected_mode == MODE_HIGH_RECALL_UNION:
        default_floor = DEFAULT_HIGH_RECALL_FLOOR
        floors = high_recall_label_floors
        floor_source = "custom_high_recall_label_floors"
    else:
        default_floor = DEFAULT_BALANCED_FLOOR
        floors = label_floors
        floor_source = "custom_label_floors"

    winner_identities = {_span_identity(span) for span in winners}
    losers_by_winner: dict[tuple[int, int, str], list[Mapping[str, Any]]] = {}
    pending_decisions: list[dict[str, Any]] = []

    for candidate in candidates:
        span_ref = _span_trace_ref(candidate)
        threshold = _arbitration_threshold_trace(
            candidate,
            language=language,
            policy_profile=resolved_profile,
            floors=floors,
            floor_source=floor_source,
            default_floor=default_floor,
            matrix=threshold_matrix,
        )
        if _span_identity(candidate) in winner_identities:
            decision: dict[str, Any] = {
                "span": span_ref,
                "outcome": "winner",
                "rule": "selected",
                "reason": "retained",
                "threshold": threshold,
            }
            pending_decisions.append(decision)
            continue

        winning_span = _overlapping_winner(candidate, winners)
        if winning_span is None:
            decision = {
                "span": span_ref,
                "outcome": "loser",
                "rule": "score_below_keep_floor",
                "reason": "below_keep_floor",
                "winning_span": None,
                "threshold": threshold,
            }
        else:
            winner_ref = _span_trace_ref(winning_span)
            decision = {
                "span": span_ref,
                "outcome": "loser",
                "rule": _arbitration_tie_break_rule(winning_span, candidate),
                "reason": "overlap",
                "winning_span": winner_ref,
                "threshold": threshold,
            }
            losers_by_winner.setdefault(
                _span_trace_key(winning_span),
                [],
            ).append(span_ref)
        pending_decisions.append(decision)

    decisions: list[Mapping[str, Any]] = []
    for decision in pending_decisions:
        if decision["outcome"] == "winner":
            span_ref = decision["span"]
            decision["losing_spans"] = tuple(
                losers_by_winner.get(
                    (span_ref["start"], span_ref["end"], span_ref["text_hash"]),
                    (),
                )
            )
        decisions.append(decision)

    return {
        "mode": selected_mode,
        "policy_profile": resolved_profile,
        "language": language,
        "candidate_count": len(candidates),
        "winner_count": len(winners),
        "decisions": tuple(decisions),
    }


def _arbitration_profile(
    mode: str,
    *,
    strict_no_leak: bool,
    policy_profile: str | None,
) -> str:
    from .arbitration import MODE_HIGH_RECALL_UNION

    if policy_profile is not None:
        return policy_profile
    if strict_no_leak or mode == MODE_HIGH_RECALL_UNION:
        return "strict_no_leak"
    return "balanced"


def _arbitration_threshold_trace(
    span: OpenMedSpan,
    *,
    language: str,
    policy_profile: str,
    floors: Mapping[str, float] | None,
    floor_source: str,
    default_floor: float,
    matrix: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    if floors is not None:
        keep_floor = float(
            floors.get(
                span.canonical_label,
                floors.get(span.entity_type, default_floor),
            )
        )
        return {
            "keep_floor": keep_floor,
            "policy_profile": policy_profile,
            "source": floor_source,
            "canonical_label": span.canonical_label,
            "language": language,
        }

    try:
        from .thresholds import lookup_threshold

        return lookup_threshold(
            span.canonical_label,
            language,
            policy_profile,
            matrix=matrix,
        )
    except Exception:
        return {
            "keep_floor": default_floor,
            "policy_profile": policy_profile,
            "source": "default_floor",
            "canonical_label": span.canonical_label,
            "language": language,
        }


def _overlapping_winner(
    candidate: OpenMedSpan,
    winners: Sequence[OpenMedSpan],
) -> OpenMedSpan | None:
    overlaps = [winner for winner in winners if _spans_overlap(candidate, winner)]
    if not overlaps:
        return None
    return max(overlaps, key=lambda winner: _overlap_width(candidate, winner))


def _spans_overlap(left: OpenMedSpan, right: OpenMedSpan) -> bool:
    return left.start < right.end and right.start < left.end


def _overlap_width(left: OpenMedSpan, right: OpenMedSpan) -> int:
    return max(0, min(left.end, right.end) - max(left.start, right.start))


def _arbitration_tie_break_rule(
    winner: OpenMedSpan,
    loser: OpenMedSpan,
) -> str:
    from .arbitration import specificity_rank

    winner_is_rules = bool(winner.detector and winner.detector.startswith("rules:"))
    loser_is_rules = bool(loser.detector and loser.detector.startswith("rules:"))
    if winner_is_rules != loser_is_rules:
        return "rules_detector_precedence"
    if specificity_rank(winner.canonical_label) != specificity_rank(
        loser.canonical_label
    ):
        return "label_specificity"
    if (winner.end - winner.start) != (loser.end - loser.start):
        return "span_length"
    if float(winner.score or 0.0) != float(loser.score or 0.0):
        return "score"
    if winner.start != loser.start:
        return "earlier_start"
    return "detector_name"


def _span_identity(span: OpenMedSpan) -> tuple[int, int, str, str, str | None, float]:
    return (
        span.start,
        span.end,
        span.text_hash,
        span.canonical_label,
        span.detector,
        float(span.score or 0.0),
    )


def _span_trace_key(span: OpenMedSpan) -> tuple[int, int, str]:
    return (span.start, span.end, span.text_hash)


def _span_trace_ref(span: OpenMedSpan) -> Mapping[str, Any]:
    return {
        "start": span.start,
        "end": span.end,
        "text_hash": span.text_hash,
        "entity_type": span.entity_type,
        "canonical_label": span.canonical_label,
        "policy_label": span.policy_label,
        "detector": span.detector,
        "score": span.score,
    }


def _cascade_stage_spans(
    cascade_result: Any, routes: set[str]
) -> tuple[OpenMedSpan, ...]:
    spans: list[OpenMedSpan] = []
    for stage in getattr(cascade_result, "stage_results", ()):
        if getattr(stage, "route", None) in routes:
            spans.extend(getattr(stage, "spans", ()) or ())
    return tuple(spans)


def _prediction_result_from_spans(
    text: str,
    spans: Sequence[OpenMedSpan],
    *,
    model_name: str,
) -> Any:
    from datetime import datetime

    from ..processing.outputs import EntityPrediction, PredictionResult

    return PredictionResult(
        text=text,
        entities=[
            EntityPrediction(
                text=text[span.start : span.end],
                label=span.entity_type or span.canonical_label,
                start=span.start,
                end=span.end,
                confidence=float(span.score or 0.0),
                metadata={
                    **dict(span.metadata),
                    "detector": span.detector,
                    "canonical_label": span.canonical_label,
                },
            )
            for span in spans
        ],
        model_name=model_name,
        timestamp=datetime.now().isoformat(),
    )


def _append_span_predictions(
    pii_result: Any,
    text: str,
    spans: Sequence[OpenMedSpan],
) -> Any:
    if not spans:
        return pii_result

    existing_entities = list(getattr(pii_result, "entities", ()) or ())
    existing_keys: set[tuple[int, int, str]] = set()
    for entity in existing_entities:
        bounds = _entity_bounds(entity, text)
        if bounds is None:
            continue
        label = str(getattr(entity, "label", "") or "")
        existing_keys.add((*bounds, normalize_label(label)))

    new_spans = [
        span
        for span in spans
        if (span.start, span.end, span.canonical_label) not in existing_keys
    ]
    if not new_spans:
        return pii_result

    span_result = _prediction_result_from_spans(
        text,
        new_spans,
        model_name=str(getattr(pii_result, "model_name", "plugins") or "plugins"),
    )
    combined = copy.copy(pii_result)
    combined.entities = [
        *existing_entities,
        *span_result.entities,
    ]
    if hasattr(combined, "num_entities"):
        combined.num_entities = len(combined.entities)
    metadata = dict(getattr(pii_result, "metadata", None) or {})
    metadata["plugin_detector_spans"] = len(new_spans)
    combined.metadata = metadata
    return combined


def _remap_pii_result_to_original(
    pii_result: Any,
    document: NormalizedDocument,
    hmac_secret: str | bytes,
) -> Any:
    """Clone a normalized-text PII result with entities mapped to original text."""
    remapped_result = copy.copy(pii_result)
    remapped_entities = []
    for entity in getattr(pii_result, "entities", ()):
        remapped = _remap_entity_to_original(entity, document, hmac_secret)
        if remapped is not None:
            remapped_entities.append(remapped)
    remapped_result.entities = remapped_entities
    if hasattr(remapped_result, "text"):
        remapped_result.text = document.original_text
    if hasattr(remapped_result, "num_entities"):
        remapped_result.num_entities = len(remapped_entities)
    return remapped_result


def _remap_entity_to_original(
    entity: Any,
    document: NormalizedDocument,
    hmac_secret: str | bytes,
) -> Any | None:
    bounds = _entity_bounds(entity, document.normalized_text)
    if bounds is None:
        return None

    normalized_start, normalized_end = bounds
    original_start, original_end = (
        document.offset_map.normalized_span_to_original_offsets(
            normalized_start,
            normalized_end,
        )
    )
    original_surface = document.original_text[original_start:original_end]

    remapped = copy.copy(entity)
    remapped.start = original_start
    remapped.end = original_end
    remapped.text = original_surface

    metadata = dict(getattr(entity, "metadata", None) or {})
    normalized_surface = document.normalized_text[normalized_start:normalized_end]
    metadata.pop("normalized_text", None)
    metadata.setdefault(
        "normalized_text_hash",
        hmac_text_hash(normalized_surface, hmac_secret),
    )
    metadata.setdefault("normalized_start", normalized_start)
    metadata.setdefault("normalized_end", normalized_end)
    remapped.metadata = metadata
    return remapped


def _remap_spans_to_original(
    spans: Sequence[OpenMedSpan],
    document: NormalizedDocument,
    hmac_secret: str | bytes,
) -> tuple[OpenMedSpan, ...]:
    remapped_spans = []
    for span in spans:
        original_start, original_end = (
            document.offset_map.normalized_span_to_original_offsets(
                span.start,
                span.end,
            )
        )
        original_surface = document.original_text[original_start:original_end]
        normalized_surface = document.normalized_text[span.start : span.end]
        metadata = dict(span.metadata)
        metadata.pop("normalized_text", None)
        metadata.setdefault("normalized_start", span.start)
        metadata.setdefault("normalized_end", span.end)
        metadata.setdefault(
            "normalized_text_hash",
            hmac_text_hash(normalized_surface, hmac_secret),
        )
        remapped_spans.append(
            replace(
                span,
                start=original_start,
                end=original_end,
                text_hash=hmac_text_hash(original_surface, hmac_secret),
                metadata=metadata,
            )
        )
    return tuple(remapped_spans)


def _load_calibration_thresholds(
    *,
    calibration_thresholds: Mapping[str, Any] | Any | None,
    calibration_thresholds_path: str | None,
) -> Any | None:
    if calibration_thresholds is not None:
        from openmed.eval.calibrate import coerce_calibration_thresholds

        return coerce_calibration_thresholds(calibration_thresholds)
    if calibration_thresholds_path is None:
        return None

    from openmed.eval.calibrate import load_calibration_thresholds

    return load_calibration_thresholds(calibration_thresholds_path)


def _attach_policy_metadata(pii_result: Any, policy: Any) -> None:
    metadata = dict(getattr(pii_result, "metadata", None) or {})
    metadata["policy"] = {
        "name": policy.name,
        "schema_version": policy.schema_version,
        "arbitration_mode": policy.arbitration_mode,
        "threshold_profile": policy.threshold_profile,
        "keep_mapping": policy.keep_mapping,
        "reversible_id": policy.reversible_id,
    }
    pii_result.metadata = metadata


def _stamp_policy_actions_on_entities(
    pii_result: Any,
    policy: Any,
    *,
    language: str,
) -> None:
    """Attach policy actions to entities added after the policy stage."""

    for entity in getattr(pii_result, "entities", ()):
        canonical = normalize_label(str(getattr(entity, "label", "")), lang=language)
        metadata = dict(getattr(entity, "metadata", None) or {})
        metadata["policy_action"] = {
            "policy": policy.name,
            "schema_version": policy.schema_version,
            "action": policy.action_for(canonical, lang=language),
            "source": "policy_profile",
        }
        entity.metadata = metadata


def _call_detector_plugin(spec: Any, text: str, context: PipelineContext) -> Any:
    kwargs = {
        "context": context,
        "lang": context.route.lang,
        "language": context.route.lang,
        "stage": spec.stage,
    }
    try:
        signature = inspect.signature(spec.detect)
    except (TypeError, ValueError):
        return spec.detect(text, **kwargs)

    parameters = signature.parameters
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return spec.detect(text, **kwargs)

    accepted = {name: value for name, value in kwargs.items() if name in parameters}
    return spec.detect(text, **accepted)


def _sanitize_plugin_mapping(
    mapping: Mapping[str, Any],
    surface: str,
) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in dict(mapping).items():
        normalized_key = str(key).strip().lower()
        if normalized_key in _RAW_SURFACE_METADATA_KEYS:
            continue
        sanitized_value = _sanitize_plugin_value(value, surface)
        if sanitized_value is not _SKIP_PLUGIN_VALUE:
            sanitized[str(key)] = sanitized_value
    return sanitized


_SKIP_PLUGIN_VALUE = object()


def _sanitize_plugin_value(value: Any, surface: str) -> Any:
    if isinstance(value, str):
        return _SKIP_PLUGIN_VALUE if value == surface else value
    if isinstance(value, Mapping):
        return _sanitize_plugin_mapping(value, surface)
    if isinstance(value, list):
        return [
            item
            for item in (_sanitize_plugin_value(item, surface) for item in value)
            if item is not _SKIP_PLUGIN_VALUE
        ]
    if isinstance(value, tuple):
        return tuple(
            item
            for item in (_sanitize_plugin_value(item, surface) for item in value)
            if item is not _SKIP_PLUGIN_VALUE
        )
    return value


def _apply_policy_action(
    span: OpenMedSpan,
    policy: Any,
    *,
    language: str,
) -> OpenMedSpan:
    action = policy.action_for(span.canonical_label, lang=language)
    metadata = dict(span.metadata)
    metadata["policy_action"] = {
        "policy": policy.name,
        "schema_version": policy.schema_version,
        "action": action,
        "source": "policy_profile",
    }
    if span.action == action:
        return replace(span, metadata=metadata)
    return replace(span, action=action, metadata=metadata)


def _apply_threshold_action(
    span: OpenMedSpan,
    *,
    language: str,
    policy_profile: str | None,
    strict_no_leak: bool,
    matrix: Mapping[str, Any] | None,
    explain: bool = False,
) -> OpenMedSpan:
    from .thresholds import lookup_threshold

    profile = policy_profile or ("strict_no_leak" if strict_no_leak else "balanced")
    threshold = lookup_threshold(
        span.canonical_label,
        language,
        profile,
        matrix=matrix,
    )
    action = str(threshold["action"])
    if span.action == action and not explain:
        return span

    metadata = dict(span.metadata)
    threshold_action = {
        "policy_profile": threshold["policy_profile"],
        "source": threshold["source"],
        "schema_version": threshold["schema_version"],
    }
    if explain:
        threshold_action.update(
            {
                "keep_floor": threshold["keep_floor"],
                "escalate_below": threshold["escalate_below"],
                "action": action,
                "canonical_label": threshold["canonical_label"],
                "language": threshold["language"],
            }
        )
    metadata["threshold_action"] = threshold_action
    return replace(span, action=action, metadata=metadata)


__all__ = [
    "LanguageRoute",
    "NormalizedDocument",
    "OffsetMap",
    "Pipeline",
    "PipelineContext",
    "PipelineResult",
    "PipelineStageResult",
    "STAGE_NAMES",
]

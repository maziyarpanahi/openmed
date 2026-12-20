"""Benchmark suite registry for the OpenMed eval harness."""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from openmed.eval.comparators import (
    ComparatorAdapter,
    ComparatorMatrixReport,
    ComparatorMatrixRow,
    ComparatorUnavailable,
    run_comparator_matrix,
)
from openmed.eval.datasets.biomedical_ner import (
    BIOMEDICAL_NER,
    biomedical_ner_suite_metadata,
    load_biomedical_ner_fixtures,
    run_biomedical_ner_benchmark,
)
from openmed.eval.datasets.cblue import (
    CBLUE_PATH_ENV,
    CBLUE_TASKS,
    CHIP_CDN,
    IMCS_V2_NER,
)
from openmed.eval.datasets.cmeee import (
    CMEEE,
    CMEEE_PATH_ENV,
    cmeee_suite_metadata,
    configured_cmeee_path,
    load_cmeee_fixtures,
)
from openmed.eval.datasets.drugprot import (
    DRUGPROT,
    drugprot_suite_metadata,
    load_drugprot_fixtures,
)
from openmed.eval.datasets.i2b2 import (
    BIORED,
    I2B2,
    I2B2_PATH_ENV,
    I2B2_YEAR_ENV,
    N2C2_2018,
    N2C2_2022,
    dua_relation_suite_metadata,
    i2b2_suite_metadata,
    load_biored_relation_fixtures,
    load_i2b2_deid,
    load_n2c2_2018_relation_fixtures,
    load_n2c2_2022_relation_fixtures,
)
from openmed.eval.datasets.masakhaner import (
    MASAKHANER,
    load_masakhaner_fixtures,
    masakhaner_suite_metadata,
    run_masakhaner_benchmark,
)
from openmed.eval.datasets.multilingual_ner import (
    MULTILINGUAL_NER,
    load_multilingual_ner_fixtures,
    multilingual_ner_suite_metadata,
)
from openmed.eval.datasets.n2c2_2018 import (
    N2C2,
    N2C2_PATH_ENV,
    load_n2c2_2018_deid,
    n2c2_suite_metadata,
)
from openmed.eval.datasets.naamapadam import (
    NAAMAPADAM_PATH_ENV,
    configured_naamapadam_path,
)
from openmed.eval.datasets.naamapadam import (
    load_naamapadam_fixtures as load_naamapadam_corpus_fixtures,
)
from openmed.eval.datasets.naamapadam import (
    naamapadam_suite_metadata as naamapadam_corpus_suite_metadata,
)
from openmed.eval.domain_coverage import (
    CLINICAL_DOMAIN_COVERAGE,
    domain_coverage_metadata,
    run_domain_coverage,
)
from openmed.eval.golden import load_benchmark_fixtures
from openmed.eval.harness import BenchmarkFixture, ModelRunner, run_benchmark
from openmed.eval.report import BenchmarkReport
from openmed.eval.suites.candidate_ranking import (
    CANDIDATE_RANKING,
    build_candidate_ranking_gold,
    candidate_ranking_metadata,
    evaluate_candidate_ranking,
    run_candidate_ranking,
)
from openmed.eval.suites.cblue_coverage import (
    CBLUE_TASK_COVERAGE,
    CblueProvenanceError,
    CblueProvenanceFinding,
    CblueTaskCoverage,
    cblue_task_coverage_metadata,
    load_cblue_task_coverage_fixtures,
    run_cblue_task_coverage,
    run_synthetic_cblue_task_coverage_smoke,
)
from openmed.eval.suites.chart_abstraction import (
    AbstractionFieldType,
    AbstractionMetric,
    AbstractionScores,
    ChartAbstractionBenchmarkReport,
    ChartAbstractionGoldField,
    ChartAbstractionPrediction,
    run_chart_abstraction_benchmark,
    synthetic_chart_abstraction_gold,
)
from openmed.eval.suites.chinese_clinical_ner import (
    CHINESE_CLINICAL_NER,
    CHINESE_CLINICAL_NER_MODEL_DIR_ENV,
    ChineseClinicalNerAdapter,
    ChineseClinicalNerAssetUnavailable,
    ChineseClinicalNerContractError,
    ChineseClinicalNerLeakageError,
    ChineseLocalModelAsset,
    PhiTokenLeakageFinding,
    chinese_clinical_ner_metadata,
    chinese_local_model_asset_skip_reason,
    load_chinese_clinical_ner_fixtures,
    resolve_chinese_local_model_asset,
    run_chinese_clinical_ner_conformance,
    run_chinese_clinical_ner_suite,
    run_synthetic_chinese_clinical_ner_smoke,
)
from openmed.eval.suites.chinese_terminology import (
    ChineseTerminologyLeakageReport,
    evaluate_chinese_terminology_leakage,
)
from openmed.eval.suites.code_mixed_routing import (
    CODE_MIXED_ROUTING,
    code_mixed_routing_metadata,
    evaluate_code_mixed_routing,
    load_code_mixed_fixtures,
    load_code_mixed_routing_fixtures,
    run_code_mixed_routing,
)
from openmed.eval.suites.composite_normalization import (
    COMPOSITE_NORMALIZATION,
    build_composite_normalization_gold,
    composite_normalization_metadata,
    evaluate_composite_normalization,
    run_composite_normalization,
)
from openmed.eval.suites.cross_lingual_grounding import (
    CROSS_LINGUAL_GROUNDING,
    CROSS_LINGUAL_LANGUAGES,
    NON_ENGLISH_LANGUAGES,
    NON_ENGLISH_TOP1_FLOOR,
    CrossLingualGroundingCase,
    CrossLingualGroundingReport,
    assert_cross_lingual_grounding_gate,
    build_fixture_grounder,
    cross_lingual_grounding_metadata,
    load_cross_lingual_grounding_fixtures,
    run_cross_lingual_grounding,
    scan_restricted_corpus_markers,
)
from openmed.eval.suites.drug_safety import (
    DRUG_SAFETY_SUITE_VERSION,
    DrugSafetyBenchmarkCase,
    DrugSafetyBenchmarkReport,
    run_drug_safety_benchmark,
)
from openmed.eval.suites.grounding_index_recall import (
    evaluate_grounding_index_recall,
    grounding_index_recall_metadata,
    load_grounding_index_fixtures,
    run_grounding_index_recall,
)
from openmed.eval.suites.india_clinical_leakage import (
    INDIA_CLINICAL_DIRECT_IDENTIFIER_TYPES,
    INDIA_CLINICAL_MUST_DETECT_TYPES,
    INDIA_CLINICAL_PHI_LEAKAGE,
    INDIA_CLINICAL_PHI_POLICY,
    MUST_DETECT_IDENTIFIER_MISSED,
    RESIDUAL_IDENTIFIER_SURVIVED,
    IndiaClinicalLabelVerdict,
    IndiaClinicalLeakageFinding,
    IndiaClinicalLeakageResult,
    assert_india_clinical_leakage_gate,
    deidentify_india_clinical_record,
    evaluate_india_clinical_leakage,
    india_clinical_leakage_metadata,
    run_india_clinical_leakage_gate,
)
from openmed.eval.suites.india_health_ids import (
    INDIA_HEALTH_ID_LEAKAGE,
    assert_india_health_id_leakage_gate,
    india_health_id_metadata,
    load_india_health_id_fixtures,
    run_india_health_id_leakage_gate,
)
from openmed.eval.suites.india_surrogate_consistency import (
    ALIAS_SURFACE_SURVIVED,
    DEFAULT_NAME_MATCHING,
    IDENTIFIER_LINKAGE_LANGUAGE_SCOPED,
    IDENTIFIER_SURROGATE_COLLIDED,
    IDENTIFIER_SURROGATE_INVALID,
    IDENTIFIER_SURROGATE_UNSTABLE,
    IDENTITY_SPLIT_ACROSS_SCRIPTS,
    INDIA_CLINICAL_SUITE,
    INDIA_SURROGATE_CONSISTENCY,
    LANGUAGE_SCOPED_IDENTIFIER_KEYS,
    LINKED_IDENTIFIER_TYPES,
    NEGATIVE_IDENTIFIER_COLLISION,
    NEGATIVE_IDENTIFIER_COUNT,
    NEGATIVE_IDENTIFIER_INVALID,
    NONDETERMINISTIC_RUN,
    SUPPORTED_NAME_MATCHING_MODES,
    SURROGATE_NOT_REUSED,
    SURROGATE_NOT_STABLE,
    SURROGATE_SCRIPT_MISMATCH,
    TRANSLITERATION_AWARE_NAME_MATCHING,
    UNKNOWN_MATCHING_MODE,
    IndiaClinicalSuiteReport,
    IndiaIdentifierLinkageVerdict,
    IndiaSurrogateConsistencyResult,
    IndiaSurrogateDivergence,
    IndiaSurrogateIdentityVerdict,
    assert_india_surrogate_consistency_gate,
    evaluate_india_surrogate_consistency,
    india_clinical_suite_metadata,
    india_surrogate_consistency_metadata,
    load_india_surrogate_consistency_fixtures,
    run_india_clinical_suite_report,
    run_india_surrogate_consistency_gate,
    validate_name_matching_mode,
)
from openmed.eval.suites.indian_ids import (
    INDIAN_MULTI_ID,
    evaluate_indian_id_recognizer,
    indian_id_suite_metadata,
    load_indian_id_fixtures,
    run_indian_id_evaluation,
)
from openmed.eval.suites.indic_encoder import (
    INDIC_ENCODER_RECALL_DELTA,
    IndicRecallDeltaReport,
    SyntheticIndicFixture,
    run_indic_encoder_recall_delta,
)
from openmed.eval.suites.indic_name_consistency import (
    INDIC_NAME_CONSISTENCY,
    evaluate_indic_name_consistency,
    indic_name_consistency_metadata,
    load_indic_name_fixtures,
)
from openmed.eval.suites.journey_specialist import (
    PROMOTION_DECISIONS,
    JourneySpecialistEvaluationError,
    SpecialistHoldoutReport,
    SpecialistPrediction,
    SpecialistPromotionPolicy,
    SpecialistRunCompletion,
    build_journey_specialist_model_pack_entry,
    evaluate_journey_specialist_holdout,
    finalize_journey_specialist_run,
    render_journey_specialist_model_card,
)
from openmed.eval.suites.multilingual_phi import (
    MULTILINGUAL_PHI,
    MULTILINGUAL_PHI_FIXTURE_FLOOR,
    load_multilingual_phi_fixtures,
    multilingual_phi_suite_metadata,
    run_multilingual_phi_benchmark,
    score_multilingual_phi,
)
from openmed.eval.suites.multimodal_dicom import (
    MULTIMODAL_DICOM,
    generate_synthetic_dicom_corpus,
    load_multimodal_dicom_fixtures,
    multimodal_dicom_metadata,
    run_multimodal_dicom,
)
from openmed.eval.suites.naamapadam import (
    NAAMAPADAM,
    load_naamapadam_fixtures,
    naamapadam_suite_metadata,
    run_naamapadam,
)
from openmed.eval.suites.omop_quality import (
    FrozenOmopQualityFixture,
    load_frozen_omop_quality_fixture,
)
from openmed.eval.suites.openmed_synth import (
    OPENMED_SYNTH,
    OPENMED_SYNTH_DATASET_CARD,
    OPENMED_SYNTH_DEFAULT_CORPUS_SIZE,
    OPENMED_SYNTH_DEFAULT_SEED,
    OPENMED_SYNTH_REFERENCE_MODEL,
    load_openmed_synth_fixtures,
    openmed_synth_reference_runner,
    openmed_synth_suite_metadata,
    run_openmed_synth_benchmark,
)
from openmed.eval.suites.policy_compliance import (
    POLICY_COMPLIANCE,
    load_policy_compliance_fixtures,
    policy_compliance_metadata,
)
from openmed.eval.suites.radiology_relations import (
    RADIOLOGY_ENTITY_RELATION,
    RADIOLOGY_MEDICAL_DEVICE_DISCLAIMER,
    build_radiology_entity_relation_report,
    radiology_entity_relation_suite_metadata,
    run_synthetic_radiology_entity_relation_eval,
    score_radiology_entity_relation_fixtures,
)
from openmed.eval.suites.relations import (
    DEFAULT_MULTILINGUAL_RELATION_GOLD_PATHS,
    RELATIONS,
    RelationFixture,
    RelationTrap,
    load_multilingual_relation_fixtures,
    load_relation_fixtures,
    relation_suite_metadata,
    relation_trap_summary,
    score_relation_fixtures,
)
from openmed.eval.suites.sdoh_extraction import (
    SDOH_EXTRACTION,
    load_sdoh_extraction_fixtures,
    run_sdoh_extraction_benchmark,
    run_shac_sdoh_benchmark,
    sdoh_extraction_metadata,
)
from openmed.eval.suites.shield import (
    SHIELD,
    load_shield_fixtures,
    run_clinical_phi_shield_benchmark,
    shield_suite_metadata,
)
from openmed.eval.suites.temporal_consistency import (
    SCORED_AXES as TEMPORAL_CONSISTENCY_AXES,
)
from openmed.eval.suites.temporal_consistency import (
    TEMPORAL_CONSISTENCY,
    TEMPORAL_CONSISTENCY_FIXTURE_PATH,
    TEMPORAL_CONSISTENCY_SCHEMA_VERSION,
    AxisAccuracy,
    TemporalConsistencyFixture,
    TemporalConsistencyResult,
    evaluate_temporal_consistency,
    load_temporal_consistency_fixtures,
    run_temporal_consistency_suite,
    score_temporal_consistency,
    temporal_consistency_metadata,
)
from openmed.eval.suites.temporal_tlinks import (
    TEMPORAL_TLINK_FIXTURE_PATH,
    TEMPORAL_TLINK_FIXTURE_SCHEMA_VERSION,
    TemporalFixtureCandidate,
    TemporalFixtureSpan,
    TemporalTLinkEvaluationResult,
    TemporalTLinkFixture,
    assert_temporal_tlink_gate,
    decode_temporal_tlink_fixture,
    evaluate_temporal_tlink_fixtures,
    load_temporal_tlink_fixtures,
)
from openmed.eval.suites.trial_eligibility import (
    TRIAL_ELIGIBILITY_SUITE_VERSION,
    TrialEligibilityBenchmarkCase,
    TrialEligibilityBenchmarkReport,
    run_trial_eligibility_benchmark,
)

GOLDEN = "golden"
GROUNDING_CALIBRATION = "grounding_calibration"
PROMOTION_ONLY_RELATION_SUITES: tuple[str, ...] = (
    BIORED,
    N2C2_2018,
    N2C2_2022,
)

DEFAULT_SUITES: tuple[str, ...] = (
    GOLDEN,
    OPENMED_SYNTH,
    I2B2,
    N2C2,
    SHIELD,
    DRUGPROT,
    POLICY_COMPLIANCE,
    BIOMEDICAL_NER,
    MULTILINGUAL_NER,
    MASAKHANER,
    CMEEE,
    NAAMAPADAM,
    CHINESE_CLINICAL_NER,
    CBLUE_TASK_COVERAGE,
    MULTIMODAL_DICOM,
    CODE_MIXED_ROUTING,
    INDIA_HEALTH_ID_LEAKAGE,
    INDIAN_MULTI_ID,
    INDIC_NAME_CONSISTENCY,
    INDIA_CLINICAL_PHI_LEAKAGE,
    INDIA_SURROGATE_CONSISTENCY,
    TEMPORAL_CONSISTENCY,
)
SUPPORTED_SUITES: tuple[str, ...] = (
    DEFAULT_SUITES
    + PROMOTION_ONLY_RELATION_SUITES
    + (
        GROUNDING_CALIBRATION,
        CLINICAL_DOMAIN_COVERAGE,
        SDOH_EXTRACTION,
        MULTILINGUAL_PHI,
    )
)
REGISTERED_EVAL_SUITES: tuple[str, ...] = SUPPORTED_SUITES


def validate_suite_name(name: str) -> str:
    """Return *name* if it is one of the scaffolded benchmark suites."""
    if name not in REGISTERED_EVAL_SUITES:
        allowed = ", ".join(REGISTERED_EVAL_SUITES)
        raise ValueError(
            f"unknown benchmark suite {name!r}; expected one of: {allowed}"
        )
    return name


def load_suite_fixtures(name: str, **kwargs: Any) -> list[Any]:
    """Load benchmark fixtures for a named suite."""
    suite = validate_suite_name(name)
    if suite == SDOH_EXTRACTION:
        return load_sdoh_extraction_fixtures(kwargs.get("path"))
    if suite == CLINICAL_DOMAIN_COVERAGE:
        raise ValueError(
            "clinical domain coverage is an aggregate gate; "
            "call run_domain_coverage instead of loading model fixtures"
        )
    if suite == GOLDEN:
        return load_benchmark_fixtures(kwargs.get("path"))
    if suite == OPENMED_SYNTH:
        return load_openmed_synth_fixtures(
            seed=kwargs.get("seed", OPENMED_SYNTH_DEFAULT_SEED),
            corpus_size=kwargs.get(
                "corpus_size",
                kwargs.get("size", OPENMED_SYNTH_DEFAULT_CORPUS_SIZE),
            ),
        )
    if suite == MULTILINGUAL_PHI:
        return load_multilingual_phi_fixtures(
            i18n_path=kwargs.get("path"),
            seed=kwargs.get("seed", OPENMED_SYNTH_DEFAULT_SEED),
            corpus_size=kwargs.get(
                "corpus_size",
                kwargs.get("size", OPENMED_SYNTH_DEFAULT_CORPUS_SIZE),
            ),
        )
    if suite == GROUNDING_CALIBRATION:
        from openmed.eval.suites.grounding_calibration import load_grounding_gold

        path = kwargs.get("path", kwargs.get("gold_path"))
        if path is None:
            raise ValueError("grounding calibration suite requires path or gold_path")
        return list(load_grounding_gold(path))
    if suite == I2B2:
        return load_i2b2_deid(
            path=kwargs.get("path"),
            year=kwargs.get("year", kwargs.get("corpus_year")),
        )
    if suite == BIORED:
        return load_biored_relation_fixtures(kwargs.get("path"))
    if suite == N2C2_2018:
        return load_n2c2_2018_relation_fixtures(kwargs.get("path"))
    if suite == N2C2_2022:
        return load_n2c2_2022_relation_fixtures(kwargs.get("path"))
    if suite == N2C2:
        return load_n2c2_2018_deid(path=kwargs.get("path"))
    if suite == SHIELD:
        return load_shield_fixtures(**kwargs)
    if suite == DRUGPROT:
        return load_drugprot_fixtures(**kwargs)
    if suite == POLICY_COMPLIANCE:
        return load_policy_compliance_fixtures(**kwargs)
    if suite == BIOMEDICAL_NER:
        return load_biomedical_ner_fixtures(**kwargs)
    if suite == MULTILINGUAL_NER:
        paths = kwargs.pop("paths", kwargs.pop("path", None))
        return load_multilingual_ner_fixtures(paths=paths, **kwargs)
    if suite == MASAKHANER:
        paths = kwargs.pop("paths", kwargs.pop("path", None))
        return load_masakhaner_fixtures(paths=paths, **kwargs)
    if suite == CMEEE:
        path = kwargs.pop("path", None)
        if configured_cmeee_path(path) is None:
            _warn_skipped_suite(CMEEE, CMEEE_PATH_ENV)
            return []
        return load_cmeee_fixtures(path=path, **kwargs)
    if suite == NAAMAPADAM:
        path = kwargs.pop("path", None)
        if configured_naamapadam_path(path) is None:
            _warn_skipped_suite(NAAMAPADAM, NAAMAPADAM_PATH_ENV)
            return []
        return load_naamapadam_corpus_fixtures(path=path, **kwargs)
    if suite == CHINESE_CLINICAL_NER:
        return load_chinese_clinical_ner_fixtures(kwargs.get("path"))
    if suite == CBLUE_TASK_COVERAGE:
        return load_cblue_task_coverage_fixtures(
            _cblue_task_paths(kwargs.get("paths", kwargs.get("path"))),
            tasks=kwargs.get("tasks", CBLUE_TASKS),
        )
    if suite == MULTIMODAL_DICOM:
        return load_multimodal_dicom_fixtures(**kwargs)
    if suite == CODE_MIXED_ROUTING:
        return load_code_mixed_fixtures(kwargs.get("path"))
    if suite == INDIA_HEALTH_ID_LEAKAGE:
        return load_india_health_id_fixtures(**kwargs)
    if suite == INDIAN_MULTI_ID:
        return load_indian_id_fixtures(kwargs.get("path"))
    if suite == INDIC_NAME_CONSISTENCY:
        return load_indic_name_fixtures(kwargs.get("path"))
    if suite in {INDIA_CLINICAL_PHI_LEAKAGE, INDIA_SURROGATE_CONSISTENCY}:
        return load_india_surrogate_consistency_fixtures(
            kwargs.get("manifest_path"),
            kwargs.get("fixture_path", kwargs.get("path")),
        )
    if suite == TEMPORAL_CONSISTENCY:
        return list(load_temporal_consistency_fixtures(kwargs.get("path")))
    raise ValueError(f"benchmark suite {suite!r} does not have a concrete loader yet")


_TASK_FALLBACKS = {
    GOLDEN: "clinical_deidentification",
    OPENMED_SYNTH: "clinical_deidentification",
    MULTILINGUAL_PHI: "clinical_deidentification",
    I2B2: "clinical_deidentification",
    N2C2: "clinical_deidentification",
    SHIELD: "clinical_deidentification",
    POLICY_COMPLIANCE: "privacy_policy_compliance",
    MULTIMODAL_DICOM: "dicom_deidentification",
    CODE_MIXED_ROUTING: "code_mixed_privacy_routing",
    INDIA_HEALTH_ID_LEAKAGE: "health_identifier_leakage",
    INDIAN_MULTI_ID: "multi_identifier_detection",
    INDIC_NAME_CONSISTENCY: "name_surrogate_consistency",
    INDIA_CLINICAL_PHI_LEAKAGE: "clinical_deidentification",
    INDIA_SURROGATE_CONSISTENCY: "identifier_surrogate_consistency",
    TEMPORAL_CONSISTENCY: "temporal_assertion_consistency",
    GROUNDING_CALIBRATION: "grounding_calibration",
    CLINICAL_DOMAIN_COVERAGE: "clinical_domain_coverage",
}


def suite_metadata(name: str, **kwargs: Any) -> dict[str, Any]:
    """Return registry metadata with an explicit, non-placeholder task."""
    suite = validate_suite_name(name)
    metadata = _suite_metadata(suite, **kwargs)
    if not metadata.get("task"):
        metadata["task"] = _TASK_FALLBACKS[suite]
    return metadata


def _suite_metadata(name: str, **kwargs: Any) -> dict[str, Any]:
    """Return suite-specific report metadata."""
    suite = validate_suite_name(name)
    if suite == SDOH_EXTRACTION:
        return sdoh_extraction_metadata()
    if suite == CLINICAL_DOMAIN_COVERAGE:
        return domain_coverage_metadata()
    if suite == I2B2:
        metadata = i2b2_suite_metadata()
        metadata["path_config"] = kwargs.get("path_config", I2B2_PATH_ENV)
        metadata["year_config"] = kwargs.get("year_config", I2B2_YEAR_ENV)
        return metadata
    if suite in PROMOTION_ONLY_RELATION_SUITES:
        return dua_relation_suite_metadata(suite)
    if suite == N2C2:
        metadata = n2c2_suite_metadata()
        metadata["path_config"] = kwargs.get("path_config", N2C2_PATH_ENV)
        return metadata
    if suite == SHIELD:
        return shield_suite_metadata(**kwargs)
    if suite == DRUGPROT:
        return drugprot_suite_metadata(**kwargs)
    if suite == POLICY_COMPLIANCE:
        return policy_compliance_metadata(**kwargs)
    if suite == BIOMEDICAL_NER:
        return biomedical_ner_suite_metadata(**kwargs)
    if suite == GROUNDING_CALIBRATION:
        from openmed.eval.suites.grounding_calibration import (
            grounding_calibration_metadata,
        )

        return grounding_calibration_metadata(**kwargs)
    if suite == OPENMED_SYNTH:
        return openmed_synth_suite_metadata(
            seed=kwargs.get("seed", OPENMED_SYNTH_DEFAULT_SEED),
            corpus_size=kwargs.get(
                "corpus_size",
                kwargs.get("size", OPENMED_SYNTH_DEFAULT_CORPUS_SIZE),
            ),
        )
    if suite == MULTILINGUAL_NER:
        return multilingual_ner_suite_metadata(**kwargs)
    if suite == MULTILINGUAL_PHI:
        return multilingual_phi_suite_metadata(
            i18n_path=kwargs.get("path"),
            seed=kwargs.get("seed", OPENMED_SYNTH_DEFAULT_SEED),
            corpus_size=kwargs.get(
                "corpus_size",
                kwargs.get("size", OPENMED_SYNTH_DEFAULT_CORPUS_SIZE),
            ),
        )
    if suite == MASAKHANER:
        return masakhaner_suite_metadata(**kwargs)
    if suite == CMEEE:
        return cmeee_suite_metadata(path=kwargs.get("path"))
    if suite == NAAMAPADAM:
        return naamapadam_corpus_suite_metadata(path=kwargs.get("path"))
    if suite == CHINESE_CLINICAL_NER:
        return chinese_clinical_ner_metadata()
    if suite == CBLUE_TASK_COVERAGE:
        return cblue_task_coverage_metadata(
            _cblue_task_paths(kwargs.get("paths", kwargs.get("path"))),
            tasks=kwargs.get("tasks", CBLUE_TASKS),
        )
    if suite == MULTIMODAL_DICOM:
        return multimodal_dicom_metadata(**kwargs)
    if suite == CODE_MIXED_ROUTING:
        return code_mixed_routing_metadata(fixture_path=kwargs.get("fixture_path"))
    if suite == INDIA_HEALTH_ID_LEAKAGE:
        return india_health_id_metadata(**kwargs)
    if suite == INDIAN_MULTI_ID:
        return indian_id_suite_metadata(**kwargs)
    if suite == INDIC_NAME_CONSISTENCY:
        return indic_name_consistency_metadata(**kwargs)
    if suite == INDIA_CLINICAL_PHI_LEAKAGE:
        return india_clinical_leakage_metadata(**kwargs)
    if suite == INDIA_SURROGATE_CONSISTENCY:
        return india_surrogate_consistency_metadata(**kwargs)
    if suite == TEMPORAL_CONSISTENCY:
        return temporal_consistency_metadata()
    return {"suite": suite}


def run_script_ner_benchmark(
    name: str,
    *,
    model_name: str,
    device: str = "cpu",
    runner: ModelRunner | None = None,
    load_kwargs: Mapping[str, Any] | None = None,
    generated_at: str | None = None,
) -> BenchmarkReport:
    """Run a CMeEE or Naamapadam suite with micro-F1 per writing script."""

    suite = validate_suite_name(name)
    if suite not in {CMEEE, NAAMAPADAM}:
        raise ValueError("script-aware NER reporting supports cmeee and naamapadam")
    loader_options = dict(load_kwargs or {})
    fixtures = load_suite_fixtures(suite, **loader_options)
    metadata = suite_metadata(suite, path=loader_options.get("path"))
    if not fixtures:
        skip_reason = str(metadata["availability"]["reason"])
        return BenchmarkReport(
            suite=suite,
            model_name=model_name,
            device=device,
            fixture_count=0,
            generated_at=generated_at,
            metrics={
                "micro_f1_by_script": {},
                "skip_reason": skip_reason,
                "skipped": True,
            },
            metadata=metadata,
        )

    overall = run_benchmark(
        fixtures,
        suite=suite,
        model_name=model_name,
        device=device,
        runner=runner,
        generated_at=generated_at,
        metadata=metadata,
    )
    grouped: dict[str, list[BenchmarkFixture]] = {}
    for fixture in fixtures:
        script = str(fixture.metadata.get("script") or "Unknown")
        grouped.setdefault(script, []).append(fixture)
    micro_f1_by_script: dict[str, float] = {}
    for script, script_fixtures in sorted(grouped.items()):
        script_report = run_benchmark(
            script_fixtures,
            suite=suite,
            model_name=model_name,
            device=device,
            runner=runner,
            generated_at=generated_at,
            metadata={**metadata, "script": script},
        )
        micro_f1_by_script[script] = float(script_report.metrics["exact_span_f1"]["f1"])
    metrics = dict(overall.metrics)
    metrics.update(
        {
            "micro_f1": float(overall.metrics["exact_span_f1"]["f1"]),
            "micro_f1_by_script": micro_f1_by_script,
            "skipped": False,
        }
    )
    return replace(overall, metrics=metrics)


def _cblue_task_paths(paths: Any) -> dict[str, Any] | None:
    """Normalize CBLUE loader paths into a per-task mapping.

    A mapping is passed through, a single root path is expanded into one
    ``<root>/<task>`` entry per supported task, and ``None`` keeps the bundled
    synthetic smoke fixtures in play so the suite stays runnable offline.
    """

    if paths is None:
        return None
    if isinstance(paths, Mapping):
        return {str(task): path for task, path in paths.items()}
    root = Path(paths)
    return {task: root / task for task in CBLUE_TASKS}


def _warn_skipped_suite(suite: str, path_env: str) -> None:
    warnings.warn(
        f"Skipping {suite}: {path_env} is not set and no explicit path was provided",
        UserWarning,
        stacklevel=2,
    )


__all__ = [
    "AbstractionFieldType",
    "AbstractionMetric",
    "AbstractionScores",
    "ChartAbstractionBenchmarkReport",
    "ChartAbstractionGoldField",
    "ChartAbstractionPrediction",
    "run_chart_abstraction_benchmark",
    "synthetic_chart_abstraction_gold",
    "SDOH_EXTRACTION",
    "load_sdoh_extraction_fixtures",
    "run_sdoh_extraction_benchmark",
    "run_shac_sdoh_benchmark",
    "sdoh_extraction_metadata",
    "DRUG_SAFETY_SUITE_VERSION",
    "DrugSafetyBenchmarkCase",
    "DrugSafetyBenchmarkReport",
    "run_drug_safety_benchmark",
    "TRIAL_ELIGIBILITY_SUITE_VERSION",
    "TrialEligibilityBenchmarkCase",
    "TrialEligibilityBenchmarkReport",
    "run_trial_eligibility_benchmark",
    "PROMOTION_DECISIONS",
    "JourneySpecialistEvaluationError",
    "SpecialistHoldoutReport",
    "SpecialistPrediction",
    "SpecialistPromotionPolicy",
    "SpecialistRunCompletion",
    "build_journey_specialist_model_pack_entry",
    "evaluate_journey_specialist_holdout",
    "finalize_journey_specialist_run",
    "render_journey_specialist_model_card",
    "FrozenOmopQualityFixture",
    "load_frozen_omop_quality_fixture",
    "BIORED",
    "GOLDEN",
    "OPENMED_SYNTH",
    "OPENMED_SYNTH_DATASET_CARD",
    "OPENMED_SYNTH_DEFAULT_CORPUS_SIZE",
    "OPENMED_SYNTH_DEFAULT_SEED",
    "OPENMED_SYNTH_REFERENCE_MODEL",
    "GROUNDING_CALIBRATION",
    "I2B2",
    "N2C2",
    "N2C2_2018",
    "N2C2_2022",
    "SHIELD",
    "DRUGPROT",
    "POLICY_COMPLIANCE",
    "PROMOTION_ONLY_RELATION_SUITES",
    "BIOMEDICAL_NER",
    "MULTILINGUAL_NER",
    "MULTILINGUAL_PHI",
    "MULTILINGUAL_PHI_FIXTURE_FLOOR",
    "MASAKHANER",
    "CMEEE",
    "NAAMAPADAM",
    "CHINESE_CLINICAL_NER",
    "CBLUE_PATH_ENV",
    "CBLUE_TASKS",
    "CBLUE_TASK_COVERAGE",
    "CHIP_CDN",
    "IMCS_V2_NER",
    "MULTIMODAL_DICOM",
    "CODE_MIXED_ROUTING",
    "INDIA_HEALTH_ID_LEAKAGE",
    "INDIAN_MULTI_ID",
    "INDIC_NAME_CONSISTENCY",
    "INDIA_SURROGATE_CONSISTENCY",
    "TEMPORAL_CONSISTENCY",
    "TEMPORAL_CONSISTENCY_AXES",
    "TEMPORAL_CONSISTENCY_FIXTURE_PATH",
    "TEMPORAL_CONSISTENCY_SCHEMA_VERSION",
    "AxisAccuracy",
    "TemporalConsistencyFixture",
    "TemporalConsistencyResult",
    "INDIA_CLINICAL_SUITE",
    "INDIC_ENCODER_RECALL_DELTA",
    "RELATIONS",
    "RADIOLOGY_ENTITY_RELATION",
    "RADIOLOGY_MEDICAL_DEVICE_DISCLAIMER",
    "DEFAULT_MULTILINGUAL_RELATION_GOLD_PATHS",
    "RelationFixture",
    "RelationTrap",
    "TEMPORAL_TLINK_FIXTURE_PATH",
    "TEMPORAL_TLINK_FIXTURE_SCHEMA_VERSION",
    "TemporalFixtureCandidate",
    "TemporalFixtureSpan",
    "TemporalTLinkEvaluationResult",
    "TemporalTLinkFixture",
    "ComparatorAdapter",
    "ComparatorMatrixReport",
    "ComparatorMatrixRow",
    "ComparatorUnavailable",
    "ChineseTerminologyLeakageReport",
    "IndicRecallDeltaReport",
    "SyntheticIndicFixture",
    "CROSS_LINGUAL_GROUNDING",
    "CROSS_LINGUAL_LANGUAGES",
    "NON_ENGLISH_LANGUAGES",
    "NON_ENGLISH_TOP1_FLOOR",
    "CrossLingualGroundingCase",
    "CrossLingualGroundingReport",
    "assert_cross_lingual_grounding_gate",
    "build_fixture_grounder",
    "cross_lingual_grounding_metadata",
    "load_cross_lingual_grounding_fixtures",
    "run_cross_lingual_grounding",
    "scan_restricted_corpus_markers",
    "DEFAULT_SUITES",
    "SUPPORTED_SUITES",
    "REGISTERED_EVAL_SUITES",
    "CLINICAL_DOMAIN_COVERAGE",
    "validate_suite_name",
    "load_benchmark_fixtures",
    "load_suite_fixtures",
    "suite_metadata",
    "load_openmed_synth_fixtures",
    "openmed_synth_reference_runner",
    "openmed_synth_suite_metadata",
    "run_openmed_synth_benchmark",
    "run_domain_coverage",
    "run_comparator_matrix",
    "run_indic_encoder_recall_delta",
    "evaluate_chinese_terminology_leakage",
    "run_script_ner_benchmark",
    "load_i2b2_deid",
    "load_biored_relation_fixtures",
    "load_n2c2_2018_relation_fixtures",
    "load_n2c2_2022_relation_fixtures",
    "i2b2_suite_metadata",
    "dua_relation_suite_metadata",
    "load_n2c2_2018_deid",
    "n2c2_suite_metadata",
    "biomedical_ner_suite_metadata",
    "multilingual_ner_suite_metadata",
    "multilingual_phi_suite_metadata",
    "masakhaner_suite_metadata",
    "CHINESE_CLINICAL_NER_MODEL_DIR_ENV",
    "ChineseClinicalNerAdapter",
    "ChineseClinicalNerAssetUnavailable",
    "ChineseClinicalNerContractError",
    "ChineseClinicalNerLeakageError",
    "ChineseLocalModelAsset",
    "PhiTokenLeakageFinding",
    "chinese_clinical_ner_metadata",
    "chinese_local_model_asset_skip_reason",
    "load_chinese_clinical_ner_fixtures",
    "resolve_chinese_local_model_asset",
    "run_chinese_clinical_ner_conformance",
    "run_chinese_clinical_ner_suite",
    "run_synthetic_chinese_clinical_ner_smoke",
    "CblueProvenanceError",
    "CblueProvenanceFinding",
    "CblueTaskCoverage",
    "cblue_task_coverage_metadata",
    "load_cblue_task_coverage_fixtures",
    "run_cblue_task_coverage",
    "run_synthetic_cblue_task_coverage_smoke",
    "load_drugprot_fixtures",
    "load_biomedical_ner_fixtures",
    "load_multilingual_ner_fixtures",
    "load_multilingual_phi_fixtures",
    "load_masakhaner_fixtures",
    "drugprot_suite_metadata",
    "load_shield_fixtures",
    "run_clinical_phi_shield_benchmark",
    "shield_suite_metadata",
    "load_policy_compliance_fixtures",
    "policy_compliance_metadata",
    "load_relation_fixtures",
    "load_multilingual_relation_fixtures",
    "relation_suite_metadata",
    "relation_trap_summary",
    "score_relation_fixtures",
    "assert_temporal_tlink_gate",
    "decode_temporal_tlink_fixture",
    "evaluate_temporal_tlink_fixtures",
    "load_temporal_tlink_fixtures",
    "build_radiology_entity_relation_report",
    "radiology_entity_relation_suite_metadata",
    "run_synthetic_radiology_entity_relation_eval",
    "score_radiology_entity_relation_fixtures",
    "run_biomedical_ner_benchmark",
    "run_masakhaner_benchmark",
    "run_multilingual_phi_benchmark",
    "score_multilingual_phi",
    "load_naamapadam_fixtures",
    "naamapadam_suite_metadata",
    "run_naamapadam",
    "load_multimodal_dicom_fixtures",
    "multimodal_dicom_metadata",
    "run_multimodal_dicom",
    "generate_synthetic_dicom_corpus",
    "evaluate_code_mixed_routing",
    "load_code_mixed_fixtures",
    "load_code_mixed_routing_fixtures",
    "code_mixed_routing_metadata",
    "run_code_mixed_routing",
    "evaluate_grounding_index_recall",
    "grounding_index_recall_metadata",
    "load_grounding_index_fixtures",
    "run_grounding_index_recall",
    "CANDIDATE_RANKING",
    "build_candidate_ranking_gold",
    "candidate_ranking_metadata",
    "evaluate_candidate_ranking",
    "run_candidate_ranking",
    "assert_india_health_id_leakage_gate",
    "india_health_id_metadata",
    "load_india_health_id_fixtures",
    "run_india_health_id_leakage_gate",
    "INDIA_CLINICAL_DIRECT_IDENTIFIER_TYPES",
    "INDIA_CLINICAL_MUST_DETECT_TYPES",
    "INDIA_CLINICAL_PHI_LEAKAGE",
    "INDIA_CLINICAL_PHI_POLICY",
    "MUST_DETECT_IDENTIFIER_MISSED",
    "RESIDUAL_IDENTIFIER_SURVIVED",
    "IndiaClinicalLabelVerdict",
    "IndiaClinicalLeakageFinding",
    "IndiaClinicalLeakageResult",
    "assert_india_clinical_leakage_gate",
    "deidentify_india_clinical_record",
    "evaluate_india_clinical_leakage",
    "india_clinical_leakage_metadata",
    "run_india_clinical_leakage_gate",
    "evaluate_indian_id_recognizer",
    "indian_id_suite_metadata",
    "load_indian_id_fixtures",
    "run_indian_id_evaluation",
    "load_indic_name_fixtures",
    "indic_name_consistency_metadata",
    "evaluate_indic_name_consistency",
    "ALIAS_SURFACE_SURVIVED",
    "DEFAULT_NAME_MATCHING",
    "IDENTIFIER_SURROGATE_COLLIDED",
    "IDENTIFIER_SURROGATE_INVALID",
    "IDENTIFIER_LINKAGE_LANGUAGE_SCOPED",
    "IDENTIFIER_SURROGATE_UNSTABLE",
    "LANGUAGE_SCOPED_IDENTIFIER_KEYS",
    "IDENTITY_SPLIT_ACROSS_SCRIPTS",
    "LINKED_IDENTIFIER_TYPES",
    "NEGATIVE_IDENTIFIER_COLLISION",
    "NEGATIVE_IDENTIFIER_COUNT",
    "NEGATIVE_IDENTIFIER_INVALID",
    "NONDETERMINISTIC_RUN",
    "SUPPORTED_NAME_MATCHING_MODES",
    "SURROGATE_NOT_REUSED",
    "SURROGATE_NOT_STABLE",
    "SURROGATE_SCRIPT_MISMATCH",
    "TRANSLITERATION_AWARE_NAME_MATCHING",
    "UNKNOWN_MATCHING_MODE",
    "IndiaClinicalSuiteReport",
    "IndiaIdentifierLinkageVerdict",
    "IndiaSurrogateConsistencyResult",
    "IndiaSurrogateDivergence",
    "IndiaSurrogateIdentityVerdict",
    "assert_india_surrogate_consistency_gate",
    "evaluate_india_surrogate_consistency",
    "india_clinical_suite_metadata",
    "india_surrogate_consistency_metadata",
    "load_india_surrogate_consistency_fixtures",
    "run_india_clinical_suite_report",
    "run_india_surrogate_consistency_gate",
    "evaluate_temporal_consistency",
    "load_temporal_consistency_fixtures",
    "run_temporal_consistency_suite",
    "score_temporal_consistency",
    "temporal_consistency_metadata",
    "validate_name_matching_mode",
]

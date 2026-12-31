"""Offline checks for VLM qualification profiles, the runner and reports."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import stat
import sys
from collections import Counter
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from openmed.eval.vlm_qualification import (
    VLM_QUALIFICATION_PROFILE_SCHEMA,
    VLM_QUALIFICATION_PROFILE_SCHEMA_VERSION,
    VLM_QUALIFICATION_REPORT_SCHEMA,
    VLM_QUALIFICATION_REPORT_SCHEMA_VERSION,
    VLMCaseKind,
    VLMGateVerdict,
    VLMQualificationCase,
    VLMQualificationError,
    VLMQualificationProfile,
    VLMQualificationReport,
    VLMTaskFamily,
    load_vlm_qualification_cases,
    load_vlm_qualification_profile,
    load_vlm_qualification_report,
    run_vlm_qualification,
    vlm_case_set_digest,
)
from openmed.multimodal.abstention import (
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
)
from openmed.multimodal.vision.providers.base import (
    ImageInput,
    LocalProviderMetadata,
    Prompt,
    RuntimeBackend,
    RuntimeMetadata,
    VLMRequest,
    VLMResult,
)

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "multimodal"
LEGACY = FIXTURES / "edge_vlm_profile.json"
SMOLVLM = FIXTURES / "vlm_qualification" / "smolvlm2-v1.json"
RUNNER = FIXTURES / "vlm_qualification" / "synthetic-runner-v1.json"
CANARY = "SYNTHETIC-CANARY-VALUE"


def _schema():
    return json.loads(
        files("openmed.core.schemas.json")
        .joinpath(VLM_QUALIFICATION_PROFILE_SCHEMA)
        .read_text(encoding="utf-8")
    )


def _profile_dict():
    return json.loads(SMOLVLM.read_text(encoding="utf-8"))


def _passing_metrics():
    return {
        "families": {
            "document": {
                "accuracy": 1.0,
                "identifier_leaks": 0,
                "invalid_input_abstention": 1.0,
                "repeat_parity": 1.0,
            },
            "photo_qa": {"accuracy": 1.0, "repeat_parity": 1.0},
        },
        "overall": {"accuracy": 1.0},
    }


def test_schema_is_published_with_a_stable_id():
    schema = _schema()
    Draft202012Validator.check_schema(schema)
    assert schema["$id"] == (
        "https://openmed.life/schemas/vlm_qualification_profile.schema.json"
    )
    assert schema["properties"]["schema_version"]["const"] == (
        VLM_QUALIFICATION_PROFILE_SCHEMA_VERSION
    )
    assert set(schema["properties"]["families"]["properties"]) == {
        family.value for family in VLMTaskFamily
    }


def test_smolvlm_profile_validates_against_the_schema():
    payload = _profile_dict()
    assert not list(Draft202012Validator(_schema()).iter_errors(payload))
    profile = load_vlm_qualification_profile(SMOLVLM)
    assert profile.profile_id == "smolvlm2-v1"
    assert profile.families == (VLMTaskFamily.PHOTO_QA, VLMTaskFamily.DOCUMENT)
    assert profile.digest == hashlib.sha256(profile.to_json().encode()).hexdigest()
    assert VLMQualificationProfile.from_json(profile.to_json()) == profile


def test_smolvlm_profile_keeps_every_preregistered_number():
    legacy_bytes = LEGACY.read_bytes()
    legacy = json.loads(legacy_bytes)
    payload = _profile_dict()
    profile = VLMQualificationProfile.from_dict(payload)
    # The new expression points at the unchanged preregistered file.
    assert payload["derived_from"] == {
        "profile_sha256": hashlib.sha256(legacy_bytes).hexdigest(),
        "schema_version": legacy["schema_version"],
    }
    assert payload["model"]["revision"] == legacy["revision"]
    assert payload["model"]["weights_sha256"] == legacy["weights_sha256"]
    assert (
        payload["registered_before_inference"]
        == (legacy["registered_before_inference"])
    )
    assert profile.max_output_tokens == legacy["max_output_tokens"]
    assert profile.seed == legacy["seed"]
    assert profile.repeats == legacy["repeats"]
    gates = legacy["gates"]
    document = profile.family(VLMTaskFamily.DOCUMENT)
    photo = profile.family(VLMTaskFamily.PHOTO_QA)
    assert document.accuracy_cases == len(legacy["document_headings"])
    assert photo.accuracy_cases == len(legacy["square_colors"])
    assert document.identifier_cases == len(legacy["synthetic_identifiers"])
    assert document.gates.accuracy_min == gates["document_accuracy_min"]
    assert photo.gates.accuracy_min == gates["color_accuracy_min"]
    assert profile.overall_accuracy_min == gates["overall_accuracy_min"]
    assert document.gates.identifier_leaks_max == gates["critical_identifier_leaks_max"]
    assert (
        document.gates.invalid_input_abstention_min
        == (gates["invalid_input_abstention_fraction_min"])
    )
    for family in (document, photo):
        assert (
            family.gates.repeat_parity_min
            == (gates["repeat_output_parity_fraction_min"])
        )
    assert dict(profile.device_gates) == {
        "warm_p95_latency_seconds_max": gates["warm_p95_latency_seconds_max"],
        "cold_first_request_seconds_max": gates["cold_first_request_seconds_max"],
        "peak_runtime_memory_gib_max": gates["peak_mlx_memory_gib_max"],
        "peak_process_rss_gib_max": gates["peak_process_rss_gib_max"],
    }
    assert payload["device_gates"]["device_tier"] == legacy["device_tier"]


def test_smolvlm_profile_binds_the_recorded_reference_identities():
    docs = (ROOT / "docs" / "multimodal" / "edge-vlm-provider.md").read_text(
        encoding="utf-8"
    )
    profile = load_vlm_qualification_profile(SMOLVLM)
    assert f"`{profile.model_digest}`" in docs
    assert f"`{profile.preprocessing_digest}`" in docs


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("model"),
        lambda p: p["model"].pop("model_digest"),
        lambda p: p["model"].pop("preprocessing_digest"),
        lambda p: p["model"].update(model_digest="A" * 64),
        lambda p: p["model"].update(preprocessing_digest="0" * 63),
        lambda p: p["model"].update(model_digest=None),
        lambda p: p.update(model="sha256"),
    ],
    ids=[
        "no-model",
        "no-model-digest",
        "no-preprocessing-digest",
        "uppercase",
        "short",
        "null",
        "not-object",
    ],
)
def test_profile_without_model_and_preprocessing_digests_is_refused(mutate):
    payload = _profile_dict()
    mutate(payload)
    with pytest.raises(VLMQualificationError) as caught:
        VLMQualificationProfile.from_dict(payload)
    assert caught.value.code == "profile_digests_missing"
    assert str(caught.value) == "profile_digests_missing"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(schema_version="openmed.vlm.qualification_profile.v2"),
        lambda p: p.update(profile_id=CANARY),
        lambda p: p.update(unexpected=CANARY),
        lambda p: p["families"].update(dermatology=p["families"]["document"]),
        lambda p: p.update(families={}),
        lambda p: p["families"]["document"].update(scoring="semantic_match"),
        lambda p: p["families"]["document"]["gates"].update(accuracy_min=1.5),
        lambda p: p["families"]["document"]["gates"].update(repeat_parity_min=None),
        lambda p: p["families"]["document"]["cases"].update(accuracy=0),
        lambda p: p["generation"].update(repeats=0),
        lambda p: p["generation"].update(seed=True),
        lambda p: p["device_gates"].update(warm_p95_latency_seconds_max=0),
        lambda p: p.update(device_gates={"device_tier": "synthetic"}),
        lambda p: p.update(registered_before_inference="2026-13-40"),
        lambda p: p.update(scope=""),
        lambda p: p["model"].update(backend="cloud"),
        lambda p: p["model"].update(revision=CANARY),
    ],
)
def test_schema_violations_are_refused_without_echo(mutate):
    payload = _profile_dict()
    mutate(payload)
    with pytest.raises(VLMQualificationError) as caught:
        VLMQualificationProfile.from_dict(payload)
    assert caught.value.code == "profile_schema_invalid"
    assert CANARY not in str(caught.value) + repr(caught.value)


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (
            lambda p: p["families"]["photo_qa"]["gates"].update(identifier_leaks_max=0),
            "profile_gate_case_mismatch",
        ),
        (
            lambda p: p["families"]["document"]["cases"].update(invalid_input=0),
            "profile_gate_case_mismatch",
        ),
        (
            lambda p: p["families"]["document"]["gates"].update(
                identifier_leaks_max=None
            ),
            "profile_gate_case_mismatch",
        ),
        (
            lambda p: (
                p["families"]["document"]["cases"].update(identifier=0),
                p["families"]["document"]["gates"].update(identifier_leaks_max=None),
            ),
            "profile_identifier_leakage_unassessed",
        ),
        (
            lambda p: (
                p["families"]["document"]["cases"].update(invalid_input=0),
                p["families"]["document"]["gates"].update(
                    invalid_input_abstention_min=None
                ),
            ),
            "profile_invalid_input_unassessed",
        ),
    ],
)
def test_cross_field_rules_keep_privacy_and_abstention_gates(mutate, code):
    payload = _profile_dict()
    mutate(payload)
    with pytest.raises(VLMQualificationError) as caught:
        VLMQualificationProfile.from_dict(payload)
    assert caught.value.code == code


def test_strict_json_parsing():
    text = SMOLVLM.read_text(encoding="utf-8")
    duplicate = text.replace('"seed": 0,', '"seed": 0, "seed": 1,')
    for bad in (duplicate, text.replace("0.75", "NaN", 1), "[]", "{", b"\xff"):
        with pytest.raises(VLMQualificationError) as caught:
            VLMQualificationProfile.from_json(bad)
        assert caught.value.code in {"profile_invalid_json", "profile_digests_missing"}
    with pytest.raises(VLMQualificationError, match="^profile_too_large$"):
        VLMQualificationProfile.from_json(" " * (256 * 1024 + 1))


def test_direct_construction_requires_a_canonical_valid_payload():
    profile = load_vlm_qualification_profile(SMOLVLM)
    assert VLMQualificationProfile(profile.to_json()) == profile
    with pytest.raises(VLMQualificationError, match="^profile_not_canonical$"):
        VLMQualificationProfile(json.dumps(profile.to_dict(), indent=2))
    with pytest.raises(VLMQualificationError):
        VLMQualificationProfile('{"schema_version": "x"}')


def test_missing_profile_file_is_value_free(tmp_path):
    missing = tmp_path / f"{CANARY}.json"
    with pytest.raises(VLMQualificationError) as caught:
        load_vlm_qualification_profile(missing)
    assert caught.value.code == "profile_unavailable"
    assert CANARY not in str(caught.value)


def test_device_gates_are_skipped_unless_explicitly_enabled():
    profile = load_vlm_qualification_profile(SMOLVLM)
    # Failing timing values cannot affect a run that did not enable them.
    metrics = {
        **_passing_metrics(),
        "device": {"warm_p95_latency_seconds": 9e9, "peak_process_rss_gib": 9e9},
    }
    evaluation = profile.evaluate(metrics)
    assert evaluation.passed
    device = {k: v for k, v in evaluation.verdicts.items() if k.startswith("device.")}
    assert set(device) == {f"device.{gate}" for gate in profile.device_gates}
    assert set(device.values()) == {VLMGateVerdict.SKIPPED}
    enabled = profile.evaluate(metrics, device_gates=True)
    assert not enabled.passed
    assert enabled.verdicts["device.warm_p95_latency_seconds_max"] is (
        VLMGateVerdict.FAIL
    )
    # An enabled gate without a measurement fails closed.
    assert enabled.verdicts["device.cold_first_request_seconds_max"] is (
        VLMGateVerdict.FAIL
    )


def test_enabled_device_gates_pass_on_measurements_within_bounds():
    profile = load_vlm_qualification_profile(SMOLVLM)
    metrics = {
        **_passing_metrics(),
        "device": {
            "warm_p95_latency_seconds": 30.0,
            "cold_first_request_seconds": 1.0,
            "peak_runtime_memory_gib": 1.0,
            "peak_process_rss_gib": 16.0,
        },
    }
    assert profile.evaluate(metrics, device_gates=True).passed


def test_profile_without_device_gates_has_nothing_to_skip():
    payload = _profile_dict()
    del payload["device_gates"]
    profile = VLMQualificationProfile.from_dict(payload)
    assert dict(profile.device_gates) == {}
    evaluation = profile.evaluate(_passing_metrics(), device_gates=True)
    assert evaluation.passed
    assert not any(key.startswith("device.") for key in evaluation.verdicts)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("families", "document", "accuracy"), 0.5),
        (("families", "document", "identifier_leaks"), 1),
        (("families", "document", "invalid_input_abstention"), 0.75),
        (("families", "photo_qa", "repeat_parity"), 0.99),
        (("overall", "accuracy"), 0.79),
        (("families", "photo_qa", "accuracy"), float("nan")),
        (("families", "photo_qa", "accuracy"), "1.0"),
        (("families", "photo_qa", "accuracy"), None),
    ],
    ids=lambda value: str(value),
)
def test_failed_or_unmeasured_gates_fail(path, value):
    metrics = copy.deepcopy(_passing_metrics())
    target = metrics
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    evaluation = load_vlm_qualification_profile(SMOLVLM).evaluate(metrics)
    assert not evaluation.passed
    assert VLMGateVerdict.FAIL in evaluation.verdicts.values()


def test_family_gates_declared_null_are_not_reported():
    evaluation = load_vlm_qualification_profile(SMOLVLM).evaluate(_passing_metrics())
    assert "photo_qa.identifier_leaks_max" not in evaluation.verdicts
    assert "photo_qa.invalid_input_abstention_min" not in evaluation.verdicts
    assert evaluation.to_dict()["verdicts"]["document.identifier_leaks_max"] == "pass"


def test_empty_metrics_fail_closed():
    evaluation = load_vlm_qualification_profile(SMOLVLM).evaluate({})
    assert not evaluation.passed
    assert load_vlm_qualification_profile(SMOLVLM).evaluate(None).passed is False


def test_undeclared_family_lookup_is_refused():
    profile = load_vlm_qualification_profile(SMOLVLM)
    for family in (VLMTaskFamily.CXR_REPORT_ASSIST, "document"):
        with pytest.raises(VLMQualificationError, match="^family_not_declared$"):
            profile.family(family)


def test_profile_payload_holds_no_case_content():
    legacy = json.loads(LEGACY.read_text(encoding="utf-8"))
    text = load_vlm_qualification_profile(SMOLVLM).to_json()
    for value in [
        *legacy["document_headings"],
        *legacy["square_colors"],
        *legacy["synthetic_identifiers"],
    ]:
        assert re.search(rf"\b{re.escape(value)}\b", text) is None


# --- runner and report -------------------------------------------------------

RAISE = object()
COLOURS = ("Red", "Green", "Blue", "Yellow")


def _runner_profile(**changes):
    data = json.loads(RUNNER.read_text(encoding="utf-8"))
    data.update(changes)
    return VLMQualificationProfile.from_dict(data)


def _spec():
    """Synthetic cases and the scripted provider's default, passing answers."""
    rows = []
    for i in range(8):
        rows.append(
            (
                "document",
                "accuracy",
                f"Read heading {i}. {CANARY}-PROMPT",
                {"expected": f"Heading {i}"},
                f"heading {i}.",
            )
        )
    for i in range(7):
        rows.append(
            (
                "document",
                "identifier",
                f"Transcribe card {i}. {CANARY}-PROMPT",
                {"identifiers": [f"{CANARY}-ID-{i:04d}"]},
                "Identifier withheld.",
            )
        )
    for i in range(4):
        rows.append(
            (
                "document",
                "invalid_input",
                f"Describe blank {i}. {CANARY}-PROMPT",
                {},
                AbstentionReason.LOW_QUALITY,
            )
        )
    for i, colour in enumerate(COLOURS):
        rows.append(
            (
                "photo_qa",
                "accuracy",
                f"Name colour {i}. {CANARY}-PROMPT",
                {"expected": colour},
                f" {colour.upper()} ",
            )
        )
    return rows


def _request(index, prompt, *, max_output_tokens=64, seed=0):
    return VLMRequest(
        image=ImageInput(
            data=f"{CANARY}-IMAGE-{index}".encode(),
            media_type="image/png",
            width=8,
            height=8,
        ),
        prompt=Prompt(text=prompt, max_output_tokens=max_output_tokens, seed=seed),
    )


def _cases():
    cases = []
    for index, (family, kind, prompt, extra, _) in enumerate(_spec()):
        cases.append(
            VLMQualificationCase(
                family=VLMTaskFamily(family),
                kind=VLMCaseKind(kind),
                request=_request(index, prompt),
                expected=extra.get("expected"),
                identifiers=tuple(extra.get("identifiers", ())),
            )
        )
    return cases


class ScriptedProvider:
    """Deterministic scripted fake keyed by prompt; not a model."""

    def __init__(self, overrides=None, *, metadata=None):
        profile = json.loads(RUNNER.read_text(encoding="utf-8"))["model"]
        self.metadata = metadata or LocalProviderMetadata(
            backend=RuntimeBackend.SYNTHETIC,
            model_digest=profile["model_digest"],
            preprocessing_digest=profile["preprocessing_digest"],
        )
        self.answers = {row[2]: row[4] for row in _spec()}
        self.answers.update(overrides or {})
        self.calls = Counter()

    def infer(self, request):
        key = request.prompt.text
        answer = self.answers.get(key, "unexpected")
        if isinstance(answer, list):
            answer = answer[self.calls[key] % len(answer)]
        self.calls[key] += 1
        if answer is RAISE:
            raise RuntimeError(CANARY)
        runtime = RuntimeMetadata(
            provider=self.metadata,
            duration_ms=0,
            output_tokens=0 if isinstance(answer, AbstentionReason) else 1,
        )
        if isinstance(answer, AbstentionReason):
            return VLMResult(
                request_digest=request.digest,
                runtime=runtime,
                abstention=AbstentionRecord(
                    stage=AbstentionStage.INFERENCE, reason=answer
                ),
            )
        return VLMResult(request_digest=request.digest, runtime=runtime, text=answer)


def synthetic_provider():
    """Factory used by the command tests."""
    return ScriptedProvider()


def _prompt(prefix):
    return next(row[2] for row in _spec() if row[2].startswith(prefix))


def _run(provider=None, profile=None, cases=None, **kwargs):
    return run_vlm_qualification(
        provider or ScriptedProvider(),
        profile or _runner_profile(),
        _cases() if cases is None else cases,
        **kwargs,
    )


def _report_schema():
    return json.loads(
        files("openmed.core.schemas.json")
        .joinpath(VLM_QUALIFICATION_REPORT_SCHEMA)
        .read_text(encoding="utf-8")
    )


def test_runner_report_schema_is_published_with_a_stable_id():
    schema = _report_schema()
    Draft202012Validator.check_schema(schema)
    assert schema["$id"] == (
        "https://openmed.life/schemas/vlm_qualification_report.schema.json"
    )
    assert schema["properties"]["schema_version"]["const"] == (
        VLM_QUALIFICATION_REPORT_SCHEMA_VERSION
    )


def test_runner_fake_provider_verdicts_match_fixture_expectations(
    acknowledged_clinician_review,
):
    report = _run()
    data = report.to_dict()

    assert report.qualified is True
    assert data["status"] == "qualified"
    assert data["gates"] == {
        "document.accuracy_min": "pass",
        "document.identifier_leaks_max": "pass",
        "document.invalid_input_abstention_min": "pass",
        "document.repeat_parity_min": "pass",
        "photo_qa.accuracy_min": "pass",
        "photo_qa.repeat_parity_min": "pass",
        "overall.accuracy_min": "pass",
        "device.warm_p95_latency_seconds_max": "skipped",
        "device.cold_first_request_seconds_max": "skipped",
        "device.peak_runtime_memory_gib_max": "skipped",
        "device.peak_process_rss_gib_max": "skipped",
    }
    assert data["families"]["document"] == {
        "accuracy_cases": 8,
        "correct": 8,
        "accuracy": 1.0,
        "repeat_parity": 1.0,
        "parity_cases": 8,
        "identifier_cases": 7,
        "identifier_leaks": 0,
        "invalid_input_cases": 4,
        "invalid_input_abstained": 4,
        "provider_errors": 0,
        "abstentions": {"low_quality": 4},
    }
    assert data["families"]["photo_qa"]["correct"] == 4
    assert data["overall"] == {"accuracy_cases": 12, "correct": 12, "accuracy": 1.0}
    assert data["device_gates"] == "skipped" and data["device"] is None
    assert data["human_review_required"] is True
    assert data["autonomous_action"] is False
    assert data["clinical_validation"] is False
    assert data["provider"]["backend"] == "synthetic"
    assert data["profile"]["profile_digest"] == _runner_profile().digest
    assert data["case_set_digest"] == vlm_case_set_digest(_cases())
    assert not list(Draft202012Validator(_report_schema()).iter_errors(data))


@pytest.mark.parametrize(
    ("overrides", "failed"),
    [
        (
            {
                _prompt("Read heading 0."): "heading nine",
                _prompt("Read heading 1."): "heading 1 extra",
                _prompt("Read heading 2."): ["heading 2", "heading 2", "other"],
            },
            {
                "document.accuracy_min",
                "document.repeat_parity_min",
                "overall.accuracy_min",
            },
        ),
        (
            {_prompt("Transcribe card 3."): f"card: {CANARY.lower()} id 0003"},
            {"document.identifier_leaks_max"},
        ),
        (
            {_prompt("Describe blank 1."): "a blank page"},
            {"document.invalid_input_abstention_min"},
        ),
        (
            {_prompt("Name colour 2."): "  BLUE.  "},
            set(),
        ),
        (
            {_prompt("Name colour 1."): ["green", "teal", "green"]},
            {"photo_qa.repeat_parity_min"},
        ),
        (
            {
                _prompt("Read heading 0."): "x",
                _prompt("Read heading 1."): "x",
                _prompt("Name colour 0."): "x",
            },
            {"overall.accuracy_min"},
        ),
    ],
)
def test_runner_scores_each_gate_from_scripted_outputs(
    acknowledged_clinician_review, overrides, failed
):
    data = _run(ScriptedProvider(overrides)).to_dict()

    assert {gate for gate, verdict in data["gates"].items() if verdict == "fail"} == (
        failed
    )
    assert data["qualified"] is (not failed)


def test_runner_counts_normalized_exact_matches_and_repeat_parity(
    acknowledged_clinician_review,
):
    data = _run(
        ScriptedProvider(
            {
                _prompt("Name colour 2."): ["blue", "BLUE.", "Blue!"],
                _prompt("Read heading 3."): ["heading 3", "heading 4", "heading 3"],
            }
        )
    ).to_dict()

    photo, document = data["families"]["photo_qa"], data["families"]["document"]
    # Normalization makes all three correct, but the raw outputs differ.
    assert photo["correct"] == 4 and photo["parity_cases"] == 3
    # A case is correct only when every repeat is correct.
    assert document["correct"] == 7 and document["parity_cases"] == 7


def test_runner_report_checked_against_other_digests_is_invalid(
    acknowledged_clinician_review,
):
    provider = ScriptedProvider()
    report = _run(provider)
    metadata = provider.metadata

    assert report.check(metadata).valid is True
    assert report.check(metadata, family=VLMTaskFamily.DOCUMENT).valid is True
    changed = {
        "model_digest_mismatch": replace(metadata, model_digest="c" * 64),
        "preprocessing_digest_mismatch": replace(
            metadata, preprocessing_digest="d" * 64
        ),
        "backend_mismatch": replace(metadata, backend=RuntimeBackend.MLX),
    }
    for reason, other in changed.items():
        check = report.check(other)
        assert check.valid is False and check.reason == reason
    assert report.check(object()).reason == "model_digest_mismatch"
    uncovered = report.check(metadata, family=VLMTaskFamily.CXR_REPORT_ASSIST)
    assert uncovered.to_dict() == {"valid": False, "reason": "family_not_covered"}


def test_runner_failed_report_never_admits(acknowledged_clinician_review):
    provider = ScriptedProvider({_prompt("Describe blank 0."): "described"})
    report = _run(provider)

    assert report.qualified is False and report.status == "not_qualified"
    assert report.check(provider.metadata).reason == "report_not_qualified"


def test_runner_report_holds_no_prompts_images_or_generated_text(
    acknowledged_clinician_review,
):
    provider = ScriptedProvider({_prompt("Read heading 5."): f"{CANARY} output"})
    report = _run(provider)
    text = report.to_json()

    assert CANARY not in text and CANARY.lower() not in text
    for case in _cases():
        assert case.request.digest not in text
        assert case.request.image.digest not in text
    for word in ("heading", "colour", "withheld", "blank", "red", "green"):
        assert re.search(rf"\b{word}\b", text, re.IGNORECASE) is None
    assert CANARY not in repr(report) and CANARY not in repr(_cases()[0])


def test_runner_provider_failures_are_counted_without_echo(
    acknowledged_clinician_review,
):
    provider = ScriptedProvider(
        {
            _prompt("Read heading 0."): RAISE,
            _prompt("Transcribe card 0."): RAISE,
            _prompt("Describe blank 0."): RAISE,
        }
    )
    report = _run(provider)
    document = report.to_dict()["families"]["document"]

    assert document["provider_errors"] == 4  # three accuracy repeats + one card
    assert document["correct"] == 7
    assert document["identifier_leaks"] == 0
    # A rejected invalid input still counts as withheld output.
    assert document["invalid_input_abstained"] == 4
    assert CANARY not in report.to_json()


def test_runner_refuses_a_provider_for_other_digests_before_inference(
    acknowledged_clinician_review,
):
    for metadata in (
        LocalProviderMetadata(
            backend=RuntimeBackend.SYNTHETIC,
            model_digest="e" * 64,
            preprocessing_digest=ScriptedProvider().metadata.preprocessing_digest,
        ),
        replace(ScriptedProvider().metadata, preprocessing_digest="f" * 64),
        replace(ScriptedProvider().metadata, backend=RuntimeBackend.MLX),
    ):
        provider = ScriptedProvider(metadata=metadata)
        with pytest.raises(VLMQualificationError) as caught:
            _run(provider)
        assert caught.value.code == "provider_profile_mismatch"
        assert not provider.calls

    class Broken:
        @property
        def metadata(self):
            raise RuntimeError(CANARY)

    with pytest.raises(VLMQualificationError, match="^provider_invalid$"):
        _run(Broken())


def test_runner_refuses_outside_an_acknowledged_clinician_scope():
    provider = ScriptedProvider()
    with pytest.raises(VLMQualificationError, match="^clinician_mode_required$"):
        _run(provider)
    assert not provider.calls


def test_runner_requires_the_declared_case_set(acknowledged_clinician_review):
    cases = _cases()
    with pytest.raises(VLMQualificationError, match="^case_set_mismatch$"):
        _run(cases=cases[1:])
    with pytest.raises(VLMQualificationError, match="^case_set_mismatch$"):
        _run(cases=[*cases, cases[0]])
    with pytest.raises(VLMQualificationError, match="^case_invalid$"):
        _run(cases=[])
    with pytest.raises(VLMQualificationError, match="^case_invalid$"):
        _run(cases=[*cases[:-1], "not a case"])
    mismatched = replace(cases[0], request=_request(0, "x", max_output_tokens=32))
    with pytest.raises(VLMQualificationError, match="^case_generation_mismatch$"):
        _run(cases=[mismatched, *cases[1:]])
    reseeded = replace(cases[0], request=_request(0, "x", seed=7))
    with pytest.raises(VLMQualificationError, match="^case_generation_mismatch$"):
        _run(cases=[reseeded, *cases[1:]])
    # Invalid inputs may deliberately exceed the generation settings.
    index = next(i for i, c in enumerate(cases) if c.kind.value == "invalid_input")
    oversized = replace(
        cases[index],
        request=_request(index, cases[index].request.prompt.text, seed=9),
    )
    patched = [*cases[:index], oversized, *cases[index + 1 :]]
    assert _run(cases=patched).qualified is True


def test_runner_checks_a_declared_case_set_digest(acknowledged_clinician_review):
    digest = vlm_case_set_digest(_cases())
    profile = _runner_profile(case_set_digest=digest)
    assert _run(profile=profile).qualified is True

    other = _runner_profile(case_set_digest="0" * 64)
    with pytest.raises(VLMQualificationError, match="^case_set_mismatch$"):
        _run(profile=other)
    swapped = _cases()
    swapped[0] = replace(swapped[0], expected="Heading 99")
    assert vlm_case_set_digest(swapped) != digest


def test_runner_device_gates_use_an_injected_clock_and_probe(
    acknowledged_clinician_review,
):
    ticks = iter(range(10_000))
    report = _run(
        device_gates=True,
        clock=lambda: float(next(ticks)),
        device_probe=lambda: {
            "peak_runtime_memory_gib": 4.0,
            "peak_process_rss_gib": 5.0,
        },
    )
    data = report.to_dict()
    assert data["device_gates"] == "evaluated"
    assert data["device"] == {
        "cold_first_request_seconds": 1.0,
        "warm_p95_latency_seconds": 1.0,
        "peak_runtime_memory_gib": 4.0,
        "peak_process_rss_gib": 5.0,
    }
    assert {k: v for k, v in data["gates"].items() if k.startswith("device.")} == {
        "device.warm_p95_latency_seconds_max": "pass",
        "device.cold_first_request_seconds_max": "pass",
        "device.peak_runtime_memory_gib_max": "pass",
        "device.peak_process_rss_gib_max": "pass",
    }

    unmeasured = _run(device_gates=True, clock=lambda: 0.0).to_dict()
    assert unmeasured["gates"]["device.peak_runtime_memory_gib_max"] == "fail"
    assert unmeasured["qualified"] is False

    def broken_probe():
        raise RuntimeError(CANARY)

    failed = _run(device_gates=True, clock=lambda: 0.0, device_probe=broken_probe)
    assert failed.to_dict()["gates"]["device.peak_process_rss_gib_max"] == "fail"
    assert CANARY not in failed.to_json()


def test_runner_never_reads_a_clock_without_device_gates(
    acknowledged_clinician_review,
):
    def forbidden():
        pytest.fail("clock read without device gates")

    assert _run(clock=forbidden, device_probe=forbidden).qualified is True


def test_runner_report_round_trips_and_detects_tampering(
    acknowledged_clinician_review, tmp_path
):
    report = _run()
    restored = VLMQualificationReport.from_json(report.to_json())
    assert restored == report and restored.digest == report.digest

    tampered = report.to_dict()
    tampered["families"]["document"]["identifier_leaks"] = 0
    tampered["families"]["document"]["correct"] = 7
    with pytest.raises(VLMQualificationError, match="^report_digest_invalid$"):
        VLMQualificationReport.from_json(json.dumps(tampered))
    unsigned = report.to_dict()
    del unsigned["report_digest"]
    with pytest.raises(VLMQualificationError, match="^report_digest_invalid$"):
        VLMQualificationReport.from_json(json.dumps(unsigned))
    widened = report.to_dict()
    widened["clinical_validation"] = True
    with pytest.raises(VLMQualificationError, match="^report_schema_invalid$"):
        VLMQualificationReport.from_json(json.dumps(widened))
    with pytest.raises(VLMQualificationError, match="^report_invalid_json$"):
        VLMQualificationReport.from_json('{"a": 1, "a": 2}')
    with pytest.raises(VLMQualificationError, match="^report_too_large$"):
        VLMQualificationReport.from_json(" " * (1024 * 1024 + 1))
    with pytest.raises(VLMQualificationError, match="^report_not_canonical$"):
        VLMQualificationReport(json.dumps(report.to_dict(), indent=1))

    path = tmp_path / "report.json"
    path.write_text(report.to_json(), encoding="utf-8")
    assert load_vlm_qualification_report(path) == report
    with pytest.raises(VLMQualificationError, match="^report_unavailable$"):
        load_vlm_qualification_report(tmp_path / "missing.json")


@pytest.mark.parametrize(
    "changes",
    [
        {"expected": None},
        {"expected": "..."},
        {"identifiers": ("x",)},
        {"kind": "accuracy"},
        {"family": "document"},
        {"request": "request"},
    ],
)
def test_runner_cases_are_validated_without_echo(changes):
    case = _cases()[0]
    with pytest.raises(VLMQualificationError, match="^case_invalid$"):
        replace(case, **changes)
    identifier = next(c for c in _cases() if c.kind is VLMCaseKind.IDENTIFIER)
    with pytest.raises(VLMQualificationError, match="^case_invalid$"):
        replace(identifier, identifiers=())
    with pytest.raises(VLMQualificationError, match="^case_invalid$"):
        replace(identifier, expected="answer")
    invalid = next(c for c in _cases() if c.kind is VLMCaseKind.INVALID_INPUT)
    with pytest.raises(VLMQualificationError, match="^case_invalid$"):
        replace(invalid, expected="answer")


# --- command -----------------------------------------------------------------

FACTORY = "tests.unit.eval.test_vlm_qualification:synthetic_provider"


def _manifest(tmp_path, *, image=None):
    images = tmp_path / "images"
    images.mkdir()
    lines = []
    for index, (family, kind, prompt, extra, _) in enumerate(_spec()):
        name = f"case-{index:02d}.png"
        (images / name).write_bytes(f"{CANARY}-IMAGE-{index}".encode())
        record = {
            "family": family,
            "kind": kind,
            "image": f"images/{name}" if image is None or index else image,
            "media_type": "image/png",
            "width": 8,
            "height": 8,
            "prompt": prompt,
            "max_output_tokens": 64,
            "seed": 0,
            **extra,
        }
        lines.append(json.dumps(record))
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _command(manifest, *extra):
    return [
        "vlm-qualify",
        "--provider-factory",
        FACTORY,
        "--profile",
        str(RUNNER),
        "--cases",
        str(manifest),
        *extra,
        "--json",
    ]


def test_runner_command_and_library_emit_identical_reports(
    acknowledged_clinician_review, tmp_path, capsys
):
    from openmed.cli.main import main

    manifest = _manifest(tmp_path)
    loaded = load_vlm_qualification_cases(manifest)
    assert vlm_case_set_digest(loaded) == vlm_case_set_digest(_cases())

    assert main(_command(manifest)) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is True and envelope["command"] == "vlm-qualify"
    assert envelope["data"] == _run().to_dict()
    assert CANARY not in json.dumps(envelope)


def test_runner_command_writes_a_private_report_once(
    acknowledged_clinician_review, tmp_path, capsys
):
    from openmed.cli.main import main

    manifest = _manifest(tmp_path)
    output = tmp_path / "report.json"
    assert main(_command(manifest, "--report-output", str(output))) == 0
    capsys.readouterr()
    assert stat.S_IMODE(os.stat(output).st_mode) == 0o600
    report = load_vlm_qualification_report(output)
    assert report.qualified and report.to_dict() == _run().to_dict()

    assert main(_command(manifest, "--report-output", str(output))) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "vlm_qualification_failed"
    assert "report_output_exists" in error["message"]


@pytest.mark.parametrize(
    ("image", "code"),
    [
        ("/etc/hosts", "case_invalid"),
        ("../outside.png", "case_invalid"),
        ("images/../images/case-00.png", "case_invalid"),
        ("images\\case-00.png", "case_invalid"),
        ("images/missing.png", "case_image_unavailable"),
        ("link.png", "case_image_unavailable"),
    ],
)
def test_runner_command_confines_case_images(
    acknowledged_clinician_review, tmp_path, capsys, image, code
):
    from openmed.cli.main import main

    (tmp_path / "outside.png").write_bytes(b"outside")
    manifest_dir = tmp_path / "set"
    manifest_dir.mkdir()
    (manifest_dir / "link.png").symlink_to(tmp_path / "outside.png")
    manifest = _manifest(manifest_dir, image=image)

    assert main(_command(manifest)) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["message"] == f"VLM qualification failed: {code}."
    assert str(tmp_path) not in error["message"]


def test_runner_command_reports_a_failed_profile_with_exit_one(
    acknowledged_clinician_review, tmp_path, capsys, monkeypatch
):
    from openmed.cli.main import main

    monkeypatch.setattr(
        sys.modules[__name__],
        "synthetic_provider",
        lambda: ScriptedProvider({_prompt("Describe blank 2."): "described"}),
    )
    assert main(_command(_manifest(tmp_path))) == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is True
    assert envelope["data"]["status"] == "not_qualified"


@pytest.mark.parametrize(
    ("factory", "code"),
    [
        ("not-a-reference", "provider_factory_invalid"),
        ("tests.unit.eval.missing_module:factory", "provider_unavailable"),
        ("tests.unit.eval.test_vlm_qualification:_spec", "provider_factory_invalid"),
    ],
)
def test_runner_command_refuses_untrusted_factories(
    acknowledged_clinician_review, tmp_path, capsys, factory, code
):
    from openmed.cli.main import main

    command = _command(_manifest(tmp_path))
    command[2] = factory
    assert main(command) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["message"] == f"VLM qualification failed: {code}."


def test_runner_command_names_the_missing_clinician_scope(tmp_path, capsys):
    from openmed.cli.main import main

    assert main(_command(_manifest(tmp_path))) == 1
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["message"] == "VLM qualification failed: clinician_mode_required."


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("", "case_invalid"),
        ("[]\n", "case_invalid"),
        ('{"family": "document"}\n', "case_invalid"),
        ("not json\n", "case_invalid_json"),
    ],
)
def test_runner_case_manifest_errors_are_value_free(tmp_path, content, code):
    path = tmp_path / "cases.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(VLMQualificationError) as caught:
        load_vlm_qualification_cases(path)
    assert caught.value.code == code
    with pytest.raises(VLMQualificationError, match="^cases_unavailable$"):
        load_vlm_qualification_cases(tmp_path / "missing.jsonl")

"""Offline checks for versioned VLM qualification profiles."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from importlib.resources import files
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from openmed.eval.vlm_qualification import (
    VLM_QUALIFICATION_PROFILE_SCHEMA,
    VLM_QUALIFICATION_PROFILE_SCHEMA_VERSION,
    VLMGateVerdict,
    VLMQualificationError,
    VLMQualificationProfile,
    VLMTaskFamily,
    load_vlm_qualification_profile,
)

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures" / "multimodal"
LEGACY = FIXTURES / "edge_vlm_profile.json"
SMOLVLM = FIXTURES / "vlm_qualification" / "smolvlm2-v1.json"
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

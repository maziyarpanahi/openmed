"""Offline synthetic audio-event contract checks."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from openmed.core.errors import InputError
from openmed.multimodal.audio_events import (
    AUDIO_EVENT_NOTICE_ID,
    AUDIO_EVENTS_SCHEMA_VERSION,
    AudioEventAbstention,
    AudioEventDeclaration,
    AudioEventError,
    AudioEventResult,
    classify_audio_events,
    register_audio_event_declarations,
)

SOURCE_DIGEST = "sha256:" + "1" * 64
SENTINEL = 0.123456789
DECLARATION = AudioEventDeclaration(
    "synthetic.control", ("event_b", "event_a"), 1000, 8, 4, False
)


class Classifier:
    """In-memory synthetic fixture, records sizes not samples."""

    def __init__(self, outputs, declaration=DECLARATION):
        self.declaration = declaration
        self.outputs = iter(outputs)
        self.sample_counts = []

    def classify(self, samples):
        self.sample_counts.append(len(samples))
        output = next(self.outputs)
        if isinstance(output, Exception):
            raise output
        return output


def run(classifier, sample_count=21, **kwargs):
    options = {
        "sample_rate_hz": classifier.declaration.sample_rate_hz,
        "source_digest": SOURCE_DIGEST,
        "minimum_score": 0.5,
        **kwargs,
    }
    return classify_audio_events(classifier, (SENTINEL,) * sample_count, **options)


def fixture_result():
    classifier = Classifier(
        [
            {"event_a": 0.9, "event_b": 0.2},
            {"event_b": 0.8, "event_a": 0.7},
            AudioEventAbstention.UNCERTAIN,
            {"event_a": 0.8},
            {"event_a": 0.9, "event_b": 0.8},
        ]
    )
    return run(classifier), classifier.sample_counts


def test_local_planning_merging_abstention_and_report():
    result, lengths = fixture_result()
    assert lengths == [8, 8, 8, 8, 5]
    assert [(w.window_index, w.onset_ms, w.offset_ms) for w in result.windows] == [
        (0, 0, 8),
        (1, 4, 12),
        (2, 8, 16),
        (3, 12, 20),
        (4, 16, 21),
    ]
    assert [
        (e.label, e.onset_ms, e.offset_ms, e.window_count, e.max_score)
        for e in result.events
    ] == [
        ("event_a", 0, 12, 2, 0.9),
        ("event_b", 4, 12, 1, 0.8),
        ("event_a", 12, 21, 2, 0.9),
        ("event_b", 16, 21, 1, 0.8),
    ]
    assert result.notice_id == AUDIO_EVENT_NOTICE_ID
    assert result.review_required is True
    report = result.report()
    assert report["label_counts"] == {"event_a": 2, "event_b": 2}
    assert report["abstention_counts"] == {"uncertain": 1}
    assert report["provenance"] == {
        "source_digest": SOURCE_DIGEST,
        "declaration_digest": DECLARATION.digest,
    }
    assert set(report) == {
        "schema_version",
        "notice_id",
        "review_required",
        "provenance",
        "label_counts",
        "abstention_counts",
    }
    assert "0.123456789" not in result.to_json()
    assert "0.123456789" not in json.dumps(report)


def test_registry_and_shared_wire_fixture_round_trip_byte_identical():
    expected = Path("tests/fixtures/parity/audio_events_v1.json").read_bytes()
    fixture = json.loads(expected)
    declarations = register_audio_event_declarations(
        AudioEventDeclaration.from_dict(d) for d in fixture["declarations"]
    )
    result = AudioEventResult.from_dict(fixture["result"])
    fresh, _ = fixture_result()
    assert result.to_dict() == fresh.to_dict()
    payload = {
        "schema_version": AUDIO_EVENTS_SCHEMA_VERSION,
        "declarations": [d.to_dict() for d in declarations],
        "result": result.to_dict(),
        "report": result.report(),
    }
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    assert encoded == expected


def test_declaration_is_immutable_and_catalog_sorted_without_providers():
    assert DECLARATION.labels == ("event_a", "event_b")
    assert (
        replace(DECLARATION, labels=("event_b", "event_a")).digest == DECLARATION.digest
    )
    other = replace(DECLARATION, provider_id="a.control")
    assert register_audio_event_declarations([DECLARATION, other]) == (
        other,
        DECLARATION,
    )
    with pytest.raises(AudioEventError, match="audio_event_provider_duplicate"):
        register_audio_event_declarations([DECLARATION, DECLARATION])


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"requires_network": True}, "audio_event_provider_not_local"),
        ({"requires_network": 0}, "audio_event_provider_not_local"),
        ({"provider_id": "/private/path"}, "audio_event_provider_id_invalid"),
        ({"labels": ("event_a", "event_a")}, "audio_event_labels_invalid"),
        ({"labels": ()}, "audio_event_labels_invalid"),
        ({"labels": ("event_a", "\nprivate")}, "audio_event_labels_invalid"),
        ({"sample_rate_hz": True}, "audio_event_window_parameters_invalid"),
        ({"hop_ms": 9}, "audio_event_window_parameters_invalid"),
        ({"sample_rate_hz": 44100}, "audio_event_window_parameters_invalid"),
        (
            {"window_ms": 5000, "sample_rate_hz": 192000, "hop_ms": 5001},
            "audio_event_window_parameters_invalid",
        ),
    ],
)
def test_invalid_declarations_are_refused(changes, reason):
    with pytest.raises(AudioEventError, match=f"^{reason}$"):
        replace(DECLARATION, **changes)


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        ({"unknown-secret": 0.5}, "audio_event_undeclared_label"),
        ({"event_a": float("nan")}, "audio_event_score_invalid"),
        ({"event_a": float("inf")}, "audio_event_score_invalid"),
        ({"event_a": -0.01}, "audio_event_score_invalid"),
        ({"event_a": 1.01}, "audio_event_score_invalid"),
        ({"event_a": True}, "audio_event_score_invalid"),
        ({"event_a": "0.123456789"}, "audio_event_score_invalid"),
        ("0.123456789", "audio_event_response_invalid"),
        (RuntimeError("raw PCM: 0.123456789"), "audio_event_provider_failure"),
    ],
)
def test_invalid_classifier_output_is_refused_without_values(response, reason, caplog):
    classifier = Classifier([response])
    with pytest.raises(AudioEventError, match=f"^{reason}$") as caught:
        run(classifier)
    assert isinstance(caught.value, InputError)
    assert not caught.value.__context__
    assert "0.123456789" not in repr(caught.value)
    assert "0.123456789" not in json.dumps(caught.value.to_dict())
    assert "unknown-secret" not in str(caught.value)
    assert not caplog.records
    assert classifier.sample_counts == [8]


def test_provider_cannot_change_declaration_mid_call():
    class ChangingClassifier(Classifier):
        def classify(self, samples):
            self.declaration = replace(self.declaration, provider_id="changed")
            return {"event_a": 0.9}

    with pytest.raises(AudioEventError, match="audio_event_declaration_changed"):
        run(ChangingClassifier([]))


def test_abstention_not_bridged_even_when_positive_windows_overlap():
    declaration = replace(DECLARATION, hop_ms=1)
    classifier = Classifier(
        [{"event_a": 0.9}, AudioEventAbstention.LOW_QUALITY, {"event_a": 0.9}],
        declaration,
    )
    result = run(classifier, sample_count=10)
    assert [(e.onset_ms, e.offset_ms) for e in result.events] == [(0, 8), (2, 10)]
    assert result.report()["abstention_counts"] == {"low_quality": 1}


def test_empty_input_and_no_event_are_not_abstentions():
    classifier = Classifier([])
    result = run(classifier, sample_count=0)
    assert not result.windows and not result.events
    assert not classifier.sample_counts
    classifier = Classifier([{}, {"event_a": 0.4}])
    result = run(classifier, sample_count=9)
    assert not result.events and not result.report()["abstention_counts"]


def test_44100_sample_boundaries_and_short_tail():
    dec = replace(DECLARATION, sample_rate_hz=44100, window_ms=20, hop_ms=10)
    classifier = Classifier([{}, {}], dec)
    result = run(classifier, sample_count=1323)
    assert [(w.onset_ms, w.offset_ms) for w in result.windows] == [(0, 20), (10, 30)]
    assert classifier.sample_counts == [882, 882]
    with pytest.raises(AudioEventError, match="audio_event_pcm_invalid"):
        run(Classifier([], dec), sample_count=1)


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"sample_rate_hz": 8000}, "audio_event_sample_rate_mismatch"),
        ({"minimum_score": float("nan")}, "audio_event_threshold_invalid"),
        ({"minimum_score": 0}, "audio_event_threshold_invalid"),
        ({"source_digest": "/private/audio.wav"}, "audio_event_source_digest_invalid"),
    ],
)
def test_invalid_input_metadata_refused_before_inference(kwargs, reason):
    classifier = Classifier([])
    with pytest.raises(AudioEventError, match=reason):
        run(classifier, **kwargs)
    assert not classifier.sample_counts


def test_invalid_pcm_rejected_before_inference():
    classifier = Classifier([])
    with pytest.raises(AudioEventError, match="audio_event_pcm_invalid"):
        classify_audio_events(
            classifier,
            (SENTINEL, float("nan")),
            sample_rate_hz=1000,
            source_digest=SOURCE_DIGEST,
            minimum_score=0.5,
        )
    assert not classifier.sample_counts


@pytest.mark.parametrize("field", ["notice_id", "review_required", "schema_version"])
def test_wire_result_fails_on_safety_tampering(field):
    result, _ = fixture_result()
    data = result.to_dict()
    data[field] = None
    with pytest.raises(AudioEventError, match="audio_event_safety_fields_invalid"):
        AudioEventResult.from_dict(data)


def test_wire_result_rejects_unknowns_and_tampered_metadata():
    result, _ = fixture_result()
    data = result.to_dict()
    data["raw_audio"] = [SENTINEL]
    with pytest.raises(AudioEventError, match="audio_event_fields_invalid"):
        AudioEventResult.from_dict(data)
    data = result.to_dict()
    data["declaration"]["provider_id"] = "other"
    with pytest.raises(
        AudioEventError, match="audio_event_declaration_digest_mismatch"
    ):
        AudioEventResult.from_dict(data)
    data = result.to_dict()
    data["events"][0]["offset_ms"] = 11
    with pytest.raises(AudioEventError, match="audio_event_derived_events_invalid"):
        AudioEventResult.from_dict(data)
    data = result.to_dict()
    data["windows"][0]["offset_ms"] = 7
    with pytest.raises(AudioEventError, match="audio_event_window_bounds_invalid"):
        AudioEventResult.from_dict(data)
    data = result.to_dict()
    data["windows"][0]["label_scores"]["undeclared"] = 0.8
    with pytest.raises(AudioEventError, match="audio_event_undeclared_label"):
        AudioEventResult.from_dict(data)
    with pytest.raises(TypeError):
        result.windows[0].label_scores["event_a"] = 0.1


def test_network_declaration_refused_before_inference_even_if_bypassed_frozen():
    declaration = replace(DECLARATION)
    object.__setattr__(declaration, "requires_network", True)
    classifier = Classifier([], declaration)
    with pytest.raises(AudioEventError, match="audio_event_provider_not_local"):
        run(classifier)
    assert not classifier.sample_counts
    with pytest.raises(AudioEventError, match="audio_event_provider_not_local"):
        register_audio_event_declarations([declaration])
    with pytest.raises(AudioEventError, match="audio_event_provider_not_local"):
        declaration.to_dict()


@pytest.mark.parametrize("collection", ["windows", "events"])
def test_nested_review_flags_cannot_be_removed_or_disabled(collection):
    result, _ = fixture_result()
    data = result.to_dict()
    data[collection][0]["review_required"] = False
    with pytest.raises(AudioEventError, match="audio_event_safety_fields_invalid"):
        AudioEventResult.from_dict(data)
    data = result.to_dict()
    del data[collection][0]["notice_id"]
    with pytest.raises(AudioEventError, match="audio_event_fields_invalid"):
        AudioEventResult.from_dict(data)

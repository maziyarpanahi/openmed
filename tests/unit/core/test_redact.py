"""Focused tests for one-pass PII and secret redaction."""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from typing import Any

import pytest

import openmed
from openmed.core.errors import InferenceError, InputError
from openmed.core.pii import DeidentificationResult, PIIEntity
from openmed.core.redact import (
    PII_SOURCE,
    SECRETS_SOURCE,
    RedactionResult,
    RedactionSpan,
    redact,
)

SYNTHETIC_NAME = "Synthetic Rowan"
SYNTHETIC_EMAIL = "rowan@example.invalid"
# Split prefixes keep repository secret scanners quiet; the values are fake.
SYNTHETIC_TOKEN = "gh" + "p_" + "Z" * 36
SYNTHETIC_KEY = "s" + "k-" + "Q" * 32


def _entity(
    text: str,
    surface: str,
    label: str,
    replacement: str | None = None,
    *,
    occurrence: int = 0,
    confidence: float = 0.99,
) -> PIIEntity:
    start = text.index(surface)
    for _ in range(occurrence):
        start = text.index(surface, start + 1)
    return PIIEntity(
        text=surface,
        label=label,
        confidence=confidence,
        start=start,
        end=start + len(surface),
        entity_type=label,
        original_text=surface,
        redacted_text=f"[{label}]" if replacement is None else replacement,
    )


def _result(text: str, entities: list[PIIEntity]) -> DeidentificationResult:
    redacted = text
    for entity in sorted(entities, key=lambda item: item.start, reverse=True):
        redacted = (
            redacted[: entity.start]
            + str(entity.redacted_text)
            + redacted[entity.end :]
        )
    return DeidentificationResult(
        original_text=text,
        deidentified_text=redacted,
        pii_entities=entities,
        method="mask",
        timestamp=datetime(2026, 1, 1),
    )


class _FakeDeidentify:
    """Inject fixed PII spans and record the options each call receives."""

    def __init__(self, spans: list[tuple[str, str]]) -> None:
        self.spans = spans
        self.calls: list[dict[str, Any]] = []

    def __call__(self, text: str, **kwargs: Any) -> DeidentificationResult:
        self.calls.append(dict(kwargs))
        entities = [
            _entity(text, surface, label)
            for surface, label in self.spans
            if surface in text
        ]
        return _result(text, entities)


def _fail_model_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("a model must not be loaded")

    monkeypatch.setattr("openmed.core.pii.deidentify", fail)
    monkeypatch.setattr("openmed.core.pii.extract_pii", fail)
    monkeypatch.setattr("openmed.core.pipeline.Pipeline", fail)
    monkeypatch.setattr("openmed.core.models.ModelLoader", fail)


def test_mixed_text_redacts_name_email_and_token_in_one_call() -> None:
    text = (
        f"Contact {SYNTHETIC_NAME} at {SYNTHETIC_EMAIL} "
        f"using GITHUB={SYNTHETIC_TOKEN} today."
    )
    fake = _FakeDeidentify([(SYNTHETIC_NAME, "NAME"), (SYNTHETIC_EMAIL, "EMAIL")])

    result = redact(text, deidentify_fn=fake)

    assert result.text == (
        "Contact [NAME] at [EMAIL] using GITHUB=[ACCESS_TOKEN] today."
    )
    assert len(result.spans) == 3
    assert [span.label for span in result.spans] == ["NAME", "EMAIL", "ACCESS_TOKEN"]
    assert [span.source for span in result.spans] == [
        PII_SOURCE,
        PII_SOURCE,
        SECRETS_SOURCE,
    ]
    for span, surface in zip(
        result.spans,
        (SYNTHETIC_NAME, SYNTHETIC_EMAIL, SYNTHETIC_TOKEN),
        strict=True,
    ):
        assert text[span.start : span.end] == surface
    assert result.label_counts == {"ACCESS_TOKEN": 1, "EMAIL": 1, "NAME": 1}
    assert result.source_counts == {PII_SOURCE: 2, SECRETS_SOURCE: 1}
    assert result.secret_counts == {"access_token": 1}
    assert result.detectors == (PII_SOURCE, SECRETS_SOURCE)
    assert result.overlaps_resolved == 0
    assert len(fake.calls) == 1


def test_overlapping_model_api_key_and_secret_finding_merge_to_one_span() -> None:
    text = f"Use key {SYNTHETIC_KEY} for the sandbox."
    key_start = text.index(SYNTHETIC_KEY)
    # The model span starts inside the key and runs past it, so it is longer
    # than the secret finding; the credential rule must still pick the secret.
    model_surface = text[key_start + 3 : text.index(" sandbox")]
    fake = _FakeDeidentify([(model_surface, "API_KEY")])

    result = redact(text, deidentify_fn=fake)

    (span,) = result.spans
    assert span.label == "API_KEY"
    assert span.source == SECRETS_SOURCE
    assert span.start == key_start
    assert span.end == key_start + len(model_surface) + 3
    assert result.text == "Use key [API_KEY] sandbox."
    assert result.overlaps_resolved == 1
    assert result.secret_counts == {"api_key": 1}


def test_secret_label_wins_over_model_credential_label_with_different_name() -> None:
    text = f"token {SYNTHETIC_TOKEN} end"
    fake = _FakeDeidentify([(SYNTHETIC_TOKEN, "PASSWORD")])

    result = redact(text, deidentify_fn=fake)

    (span,) = result.spans
    assert (span.label, span.source) == ("ACCESS_TOKEN", SECRETS_SOURCE)
    assert result.text == "token [ACCESS_TOKEN] end"


def test_longer_non_credential_span_wins_and_covers_the_secret() -> None:
    url = f"https://example.invalid/hook?auth={SYNTHETIC_TOKEN}"
    text = f"Callback {url} registered."
    fake = _FakeDeidentify([(url, "URL")])

    result = redact(text, deidentify_fn=fake)

    (span,) = result.spans
    assert (span.label, span.source) == ("URL", PII_SOURCE)
    assert result.text == "Callback [URL] registered."
    assert SYNTHETIC_TOKEN not in result.text


def test_partial_overlap_never_leaves_secret_characters_in_clear() -> None:
    text = f"note {SYNTHETIC_NAME} {SYNTHETIC_TOKEN} done"
    # A longer non-credential model span swallows the name and the first part
    # of the token; the merged span must still cover the token's tail.
    model_surface = f"{SYNTHETIC_NAME} {SYNTHETIC_TOKEN[:30]}"
    fake = _FakeDeidentify([(model_surface, "NAME")])
    token_start = text.index(SYNTHETIC_TOKEN)

    result = redact(text, deidentify_fn=fake)

    (span,) = result.spans
    assert (span.label, span.source) == ("NAME", PII_SOURCE)
    assert span.start == text.index(SYNTHETIC_NAME)
    assert span.end == token_start + len(SYNTHETIC_TOKEN)
    assert result.text == "note [NAME] done"
    assert result.overlaps_resolved == 1


def test_pii_false_loads_no_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _fail_model_loading(monkeypatch)
    text = f"{SYNTHETIC_NAME} pasted Authorization: Bearer {SYNTHETIC_KEY}"

    result = redact(text, pii=False)

    assert result.detectors == (SECRETS_SOURCE,)
    assert result.text == (
        f"{SYNTHETIC_NAME} pasted Authorization: Bearer [AUTHORIZATION_HEADER]"
    )
    assert result.source_counts == {SECRETS_SOURCE: 1}


def test_top_level_export_is_lazy_and_routes_to_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fail_model_loading(monkeypatch)

    assert openmed.redact is redact
    assert openmed.RedactionResult is RedactionResult
    assert openmed.RedactionSpan is RedactionSpan
    assert "redact" in openmed.__all__
    result = openmed.redact(f"KEY={SYNTHETIC_KEY}", pii=False)
    assert result.text == "KEY=[API_KEY]"


def test_report_and_repr_contain_no_source_or_replacement_text() -> None:
    text = (
        f"{SYNTHETIC_NAME} wrote {SYNTHETIC_EMAIL} with "
        f"API_KEY={SYNTHETIC_KEY} and {SYNTHETIC_TOKEN}"
    )
    fake = _FakeDeidentify([(SYNTHETIC_NAME, "NAME"), (SYNTHETIC_EMAIL, "EMAIL")])

    result = redact(text, method="replace", deidentify_fn=fake)

    serialized = json.dumps(result.report, sort_keys=True) + repr(result)
    for value in (SYNTHETIC_NAME, SYNTHETIC_EMAIL, SYNTHETIC_KEY, SYNTHETIC_TOKEN):
        assert value not in serialized
        assert value not in result.text
    assert "[API_KEY]" not in serialized
    assert set(result.report) == {
        "method",
        "detectors",
        "total_spans",
        "label_counts",
        "source_counts",
        "secret_counts",
        "overlaps_resolved",
        "spans",
    }
    assert set(result.report["spans"][0]) == {
        "label",
        "start",
        "end",
        "source",
        "replacement_length",
    }
    assert result.report["secret_counts"] == {"access_token": 1, "api_key": 1}


def test_secret_spans_are_masked_for_surrogate_methods_and_removed_on_remove(
    subtests,
) -> None:
    text = f"API_KEY={SYNTHETIC_KEY}"
    for method, expected in [
        ("mask", "API_KEY=[API_KEY]"),
        ("replace", "API_KEY=[API_KEY]"),
        ("hash", "API_KEY=[API_KEY]"),
        ("format_preserve", "API_KEY=[API_KEY]"),
        ("shift_dates", "API_KEY=[API_KEY]"),
        ("remove", "API_KEY="),
    ]:
        with subtests.test(method=method):
            result = redact(text, pii=False, method=method)

            assert result.text == expected
            assert result.spans[0].replacement_length == len(expected) - 8


def test_pii_options_are_forwarded_to_the_pipeline() -> None:
    fake = _FakeDeidentify([])

    redact(
        f"{SYNTHETIC_NAME} visited",
        secrets=False,
        method="replace",
        model_name="local/model",
        confidence_threshold=0.5,
        lang="fr",
        policy="strict_no_leak",
        use_safety_sweep=False,
        keep_year=True,
        consistent=True,
        seed=7,
        locale="fr_FR",
        deidentify_fn=fake,
    )

    (call,) = fake.calls
    assert call["method"] == "replace"
    assert call["model_name"] == "local/model"
    assert call["confidence_threshold"] == 0.5
    assert call["lang"] == "fr"
    assert call["policy"] == "strict_no_leak"
    assert call["use_safety_sweep"] is False
    assert call["keep_year"] is True
    assert call["consistent"] is True
    assert call["seed"] == 7
    assert call["locale"] == "fr_FR"
    assert "loader" not in call


def test_secrets_false_reports_only_pii_spans() -> None:
    text = f"{SYNTHETIC_NAME} API_KEY={SYNTHETIC_KEY}"
    fake = _FakeDeidentify([(SYNTHETIC_NAME, "NAME")])

    result = redact(text, secrets=False, deidentify_fn=fake)

    assert result.text == f"[NAME] API_KEY={SYNTHETIC_KEY}"
    assert result.detectors == (PII_SOURCE,)
    assert result.secret_counts == {}


def test_stripped_pipeline_offsets_are_mapped_back_to_the_input() -> None:
    text = f"  \n{SYNTHETIC_NAME} API_KEY={SYNTHETIC_KEY}\n"

    def stripping_deidentify(source: str, **_kwargs: Any) -> DeidentificationResult:
        stripped = source.strip()
        return _result(stripped, [_entity(stripped, SYNTHETIC_NAME, "NAME")])

    result = redact(text, deidentify_fn=stripping_deidentify)

    assert result.text == "  \n[NAME] API_KEY=[API_KEY]\n"
    assert text[result.spans[0].start : result.spans[0].end] == SYNTHETIC_NAME


def test_blank_text_skips_the_pii_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    _fail_model_loading(monkeypatch)

    result = redact("   \n")

    assert result.text == "   \n"
    assert result.spans == ()


def test_text_without_findings_is_returned_unchanged() -> None:
    text = "Synthetic visit note without identifiers."

    result = redact(text, deidentify_fn=_FakeDeidentify([]))

    assert result.text == text
    assert result.report["total_spans"] == 0


def test_invalid_inputs_raise_value_free_errors(subtests) -> None:
    cases: list[tuple[str, dict[str, Any], Any]] = [
        ("non-string", {}, b"bytes"),
        ("method", {"method": "unsupported"}, SYNTHETIC_NAME),
        ("no-detector", {"pii": False, "secrets": False}, SYNTHETIC_NAME),
    ]
    for name, kwargs, value in cases:
        with subtests.test(case=name):
            with pytest.raises(InputError) as error:
                redact(value, **kwargs)

            assert SYNTHETIC_NAME not in str(error.value)


def test_out_of_range_pii_offsets_fail_closed() -> None:
    text = f"{SYNTHETIC_NAME} visited"

    def broken_deidentify(source: str, **_kwargs: Any) -> DeidentificationResult:
        entity = _entity(source, SYNTHETIC_NAME, "NAME")
        entity.end = len(source) + 5
        return dataclasses.replace(_result(source, []), pii_entities=[entity])

    with pytest.raises(InferenceError) as error:
        redact(text, deidentify_fn=broken_deidentify)

    assert SYNTHETIC_NAME not in str(error.value)


def test_mismatched_pipeline_text_fails_closed() -> None:
    def rewriting_deidentify(source: str, **_kwargs: Any) -> DeidentificationResult:
        return _result("different text", [])

    with pytest.raises(InferenceError):
        redact(f"{SYNTHETIC_NAME} visited", deidentify_fn=rewriting_deidentify)


def test_non_redacting_pii_span_never_shadows_a_secret() -> None:
    text = f"value {SYNTHETIC_TOKEN} end"
    # Longer than the token, so only the non-redacting guard keeps the secret
    # detector in charge of the merged span.
    surface = f"value {SYNTHETIC_TOKEN} en"

    def keeping_deidentify(source: str, **_kwargs: Any) -> DeidentificationResult:
        entity = _entity(source, surface, "DATE", replacement=surface)
        return _result(source, [entity])

    result = redact(text, deidentify_fn=keeping_deidentify)

    (span,) = result.spans
    assert (span.label, span.source) == ("ACCESS_TOKEN", SECRETS_SOURCE)
    assert result.text == "[ACCESS_TOKEN]d"


def test_default_pii_pass_routes_through_deidentify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = f"{SYNTHETIC_NAME} set API_KEY={SYNTHETIC_KEY}"
    pipeline_options: list[dict[str, Any]] = []

    class FakePipeline:
        def __init__(self, **kwargs: Any) -> None:
            pipeline_options.append(kwargs)

        def run(self, source: str, **_kwargs: Any) -> Any:
            fixture = _result(source, [_entity(source, SYNTHETIC_NAME, "NAME")])
            return type("Run", (), {"deidentification_result": fixture})()

    monkeypatch.setattr("openmed.core.pipeline.Pipeline", FakePipeline)

    result = openmed.redact(text, model_name="local/model", lang="en")

    assert result.text == "[NAME] set API_KEY=[API_KEY]"
    assert [span.source for span in result.spans] == [PII_SOURCE, SECRETS_SOURCE]
    assert pipeline_options[0]["model_name"] == "local/model"


def test_precomputed_secret_findings_replace_the_detector_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openmed.core.secrets import SecretFinding

    def fail(_text: str) -> None:
        raise AssertionError("the detector must not run")

    monkeypatch.setattr("openmed.core.redact.detect_secrets", fail)
    text = "body-of-a-multiline-key"
    finding = SecretFinding(
        category="private_key",
        offset=(0, len(text)),
        fingerprint="sha256:" + "0" * 64,
    )

    result = redact(text, pii=False, secret_findings=[finding])

    assert result.text == "[PRIVATE_KEY]"
    assert result.secret_counts == {"private_key": 1}


def test_invalid_precomputed_secret_findings_are_rejected(subtests) -> None:
    from openmed.core.secrets import SecretFinding

    outside = SecretFinding(
        category="api_key",
        offset=(0, 50),
        fingerprint="sha256:" + "0" * 64,
    )
    for name, findings in [("type", [object()]), ("range", [outside])]:
        with subtests.test(case=name):
            with pytest.raises(InputError):
                redact(SYNTHETIC_NAME, pii=False, secret_findings=findings)

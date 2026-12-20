"""Opt-in adjacent fragment merging through the de-identification pipeline.

Only the model call is faked. The fake tags surfaces in the text that it is
given, which is the normalized text of pipeline stage 1. Every assertion on
offsets below is about the caller's source text, so these tests go through the
real whitespace normalization and the real offset map.
"""

import asyncio
from dataclasses import replace
from datetime import datetime
from unittest.mock import patch

import pytest

from openmed import adeidentify, deidentify, extract_pii, reidentify
from openmed.core.cascade import CascadeRouter
from openmed.core.pii import (
    _build_deidentification_result,
    _merge_adjacent_spans_in_result,
)
from openmed.core.pipeline import Pipeline
from openmed.core.policy import load_policy
from openmed.core.schemas.span import OpenMedSpan, hmac_text_hash
from openmed.processing.outputs import EntityPrediction, PredictionResult

FIRST, LAST = "first_name", "last_name"
STREET = "street_address"

NAME_TEXT = "Seen by Maria J. Delgado-Ruiz today."
NAME_LABELS = [("Maria", FIRST), ("Delgado-Ruiz", LAST)]

NOTE = (
    "Seen by Maria J. Delgado-Ruiz today.\n"
    "Attending: Omar Haddad\n"
    "Nora Lindqvist, RN. Discussed with Ravi Menon. Lena Fischer will call.\n"
    "Lives at 1180 Harbor View Rd\n"
    "Apt 4B."
)
NOTE_LABELS = [
    ("Maria", FIRST),
    ("Delgado-Ruiz", LAST),
    ("Omar", FIRST),
    ("Haddad", LAST),
    ("Nora", FIRST),
    ("Lindqvist", LAST),
    ("Ravi", FIRST),
    ("Menon", LAST),
    ("Lena", FIRST),
    ("Fischer", LAST),
    ("1180 Harbor View Rd", STREET),
    ("Apt 4B", STREET),
]


def _fragment_model(labelled_surfaces):
    """Return a fake ``analyze_text`` that tags each ``(surface, label)`` in order."""

    def analyze(text, **_kwargs):
        entities = []
        cursor = 0
        for surface, label in labelled_surfaces:
            start = text.index(surface, cursor)
            cursor = start + len(surface)
            entities.append(
                EntityPrediction(
                    text=surface, label=label, start=start, end=cursor, confidence=0.95
                )
            )
        return PredictionResult(
            text=text,
            entities=entities,
            model_name="test",
            timestamp=datetime.now().isoformat(),
        )

    return analyze


def _deidentify(text, labelled_surfaces, **kwargs):
    with patch("openmed.analyze_text", side_effect=_fragment_model(labelled_surfaces)):
        return deidentify(text, **kwargs)


def _extract(text, labelled_surfaces, **kwargs):
    with patch("openmed.analyze_text", side_effect=_fragment_model(labelled_surfaces)):
        return extract_pii(text, **kwargs)


def _run(text, labelled_surfaces, *, run_kwargs=None, **pipeline_kwargs):
    with patch("openmed.analyze_text", side_effect=_fragment_model(labelled_surfaces)):
        return Pipeline(**pipeline_kwargs).run(text, **(run_kwargs or {}))


def _surfaces(result):
    """Return ``(source surface, label)`` per entity, read at its offsets."""
    return [
        (result.original_text[entity.start : entity.end], entity.label)
        for entity in result.pii_entities
    ]


def _redacted_offsets(result):
    return {
        offset
        for entity in result.pii_entities
        for offset in range(entity.start, entity.end)
    }


# ---------------------------------------------------------------------------
# Default: off
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected_text"),
    [
        (
            {},
            "Seen by [FIRST_NAME] J. [LAST_NAME] today.\n"
            "Attending: [FIRST_NAME] [LAST_NAME]\n"
            "[FIRST_NAME] [LAST_NAME], RN. Discussed with [FIRST_NAME] [LAST_NAME]. "
            "[FIRST_NAME] [LAST_NAME] will call.\n"
            "Lives at [STREET_ADDRESS]\n"
            "[STREET_ADDRESS].",
        ),
        (
            {"method": "remove"},
            "Seen by  J.  today.\n"
            "Attending:  \n"
            " , RN. Discussed with  .   will call.\n"
            "Lives at \n"
            ".",
        ),
        (
            {"policy": "research_limited_dataset"},
            "Seen by [FIRST_NAME] J. [LAST_NAME] today.\n"
            "Attending: [FIRST_NAME] [LAST_NAME]\n"
            "[FIRST_NAME] [LAST_NAME], RN. Discussed with [FIRST_NAME] [LAST_NAME]. "
            "[FIRST_NAME] [LAST_NAME] will call.\n"
            "Lives at [STREET_ADDRESS]\n"
            "[STREET_ADDRESS].",
        ),
    ],
)
def test_default_output_keeps_every_fragment_apart(kwargs, expected_text):
    """Without the option the output is the fragment output of ``master``."""
    default = _deidentify(NOTE, NOTE_LABELS, **kwargs)
    explicit = _deidentify(NOTE, NOTE_LABELS, merge_adjacent_spans=False, **kwargs)

    assert default.deidentified_text == expected_text
    assert explicit.deidentified_text == expected_text
    assert _surfaces(default) == NOTE_LABELS
    assert all(
        "adjacent_span_merge" not in (entity.metadata or {})
        for entity in default.pii_entities
    )


def test_default_replace_draws_one_surrogate_per_fragment():
    default = _deidentify(NAME_TEXT, NAME_LABELS, method="replace", seed=7)
    explicit = _deidentify(
        NAME_TEXT, NAME_LABELS, method="replace", seed=7, merge_adjacent_spans=False
    )

    first, last = default.pii_entities
    assert default.deidentified_text == (
        f"Seen by {first.redacted_text} J. {last.redacted_text} today."
    )
    assert explicit.deidentified_text == default.deidentified_text


def test_default_run_does_not_record_the_merge_step():
    result = _run(NAME_TEXT, NAME_LABELS)
    report = _deidentify(NAME_TEXT, NAME_LABELS, audit=True)

    assert "adjacent_span_merges" not in result.stage("safety_sweep").metadata
    assert "merge_adjacent_spans" not in report.resolved_profile


# ---------------------------------------------------------------------------
# On: the whole identifier is redacted as one span
# ---------------------------------------------------------------------------


def test_mask_gives_one_placeholder_and_covers_the_middle_initial():
    result = _deidentify(NAME_TEXT, NAME_LABELS, merge_adjacent_spans=True)

    assert result.deidentified_text == "Seen by [PERSON] today."
    assert "J." not in result.deidentified_text
    (entity,) = result.pii_entities
    assert (entity.start, entity.end) == (8, 29)
    assert entity.text == "Maria J. Delgado-Ruiz"
    assert NAME_TEXT[entity.start : entity.end] == entity.text
    assert entity.metadata["adjacent_span_merge"] == {"family": "name", "fragments": 2}


def test_mask_placeholder_names_a_joined_first_and_last_name_as_a_person():
    mixed = _deidentify(NAME_TEXT, NAME_LABELS, merge_adjacent_spans=True)

    # The entity keeps a label the model emitted; only the placeholder names
    # the whole name, like the ``replace`` surrogate does.
    (entity,) = mixed.pii_entities
    assert entity.label in {FIRST, LAST}
    assert entity.redacted_text == "[PERSON]"

    # Fragments with one label keep that label's placeholder.
    same_label = _deidentify(
        "Seen by Delgado Ruiz today.",
        [("Delgado", LAST), ("Ruiz", LAST)],
        merge_adjacent_spans=True,
    )
    assert same_label.deidentified_text == "Seen by [LAST_NAME] today."

    address = _deidentify(
        "Lives at 1180 Harbor View Rd Apt 4B today.",
        [("1180 Harbor View Rd", STREET), ("Apt 4B", STREET)],
        merge_adjacent_spans=True,
    )
    assert address.deidentified_text == "Lives at [STREET_ADDRESS] today."


def test_replace_draws_one_surrogate_for_the_whole_name():
    text = "Seen by Maria J. Delgado-Ruiz today. Maria J. Delgado-Ruiz signed."
    labels = NAME_LABELS * 2

    first_run = _deidentify(
        text, labels, method="replace", seed=11, merge_adjacent_spans=True
    )
    second_run = _deidentify(
        text, labels, method="replace", seed=11, merge_adjacent_spans=True
    )

    first, second = first_run.pii_entities
    assert first.text == second.text == "Maria J. Delgado-Ruiz"
    # One surrogate per name, and the same one for the repeated name.
    assert first.redacted_text == second.redacted_text
    assert first_run.deidentified_text == (
        f"Seen by {first.redacted_text} today. {first.redacted_text} signed."
    )
    for leaked in ("Maria", "J.", "Delgado", "Ruiz"):
        assert leaked not in first_run.deidentified_text
    assert second_run.deidentified_text == first_run.deidentified_text


def test_replace_asks_for_a_person_surrogate_for_a_merged_name():
    """A joined ``first_name`` + ``last_name`` is replaced as one person name."""
    requested = []

    def surrogate(_self, original, label, **_kwargs):
        requested.append((original, label))
        return f"<{label}>"

    text = (
        "Seen by Maria J. Delgado-Ruiz at 1180 Harbor View Rd, Apt 4B "
        "in Springfield, IL 62704. Signed: Okafor-Lind"
    )
    labels = [
        *NAME_LABELS,
        ("1180 Harbor View Rd", STREET),
        ("Apt 4B", STREET),
        ("Springfield", "city"),
        ("IL", "state"),
        ("62704", "postcode"),
        ("Okafor", LAST),
        ("Lind", LAST),
    ]
    with patch("openmed.core.anonymizer.Anonymizer.surrogate", surrogate):
        result = _deidentify(text, labels, method="replace", merge_adjacent_spans=True)

    assert requested == [
        # Redaction runs from the end of the text to its start.
        # Two fragments with one label keep the surrogate of that label.
        ("Okafor-Lind", LAST),
        ("Springfield, IL 62704", "OTHER"),
        ("1180 Harbor View Rd, Apt 4B", STREET),
        ("Maria J. Delgado-Ruiz", "PERSON"),
    ]
    assert result.deidentified_text == (
        "Seen by <PERSON> at <street_address> in <OTHER>. Signed: <last_name>"
    )


@pytest.mark.parametrize("line_break", ["\n", "\r\n", "\n\n", "\N{LINE SEPARATOR}"])
def test_two_names_on_two_lines_stay_two_spans(line_break):
    text = f"Attending: Omar Haddad{line_break}Nora Lindqvist, RN"
    labels = [("Omar", FIRST), ("Haddad", LAST), ("Nora", FIRST), ("Lindqvist", LAST)]

    result = _deidentify(text, labels, merge_adjacent_spans=True)

    assert _surfaces(result) == [("Omar Haddad", LAST), ("Nora Lindqvist", LAST)]
    # The line break is kept and nothing between the two names is redacted.
    assert result.deidentified_text == f"Attending: [PERSON]{line_break}[PERSON], RN"
    first, second = result.pii_entities
    assert text[first.end : second.start] == line_break


def test_two_names_across_a_sentence_end_stay_two_spans():
    text = "Discussed with Ravi Menon. Lena Fischer will call."
    labels = [("Ravi", FIRST), ("Menon", LAST), ("Lena", FIRST), ("Fischer", LAST)]

    result = _deidentify(text, labels, merge_adjacent_spans=True)

    assert _surfaces(result) == [("Ravi Menon", LAST), ("Lena Fischer", LAST)]
    assert result.deidentified_text == "Discussed with [PERSON]. [PERSON] will call."


def test_address_continued_on_the_next_line_stays_two_spans():
    labels = [("1180 Harbor View Rd", STREET), ("Apt 4B", STREET)]

    one_line = _deidentify(
        "Lives at 1180 Harbor View Rd, Apt 4B now.", labels, merge_adjacent_spans=True
    )
    two_lines = _deidentify(
        "Lives at 1180 Harbor View Rd\nApt 4B now.", labels, merge_adjacent_spans=True
    )

    assert _surfaces(one_line) == [("1180 Harbor View Rd, Apt 4B", STREET)]
    assert _surfaces(two_lines) == labels
    assert two_lines.deidentified_text == (
        "Lives at [STREET_ADDRESS]\n[STREET_ADDRESS] now."
    )


@pytest.mark.parametrize("gap", ["      ", "\t\t\t\t\t", " \t  \t "])
def test_long_whitespace_gap_in_the_source_is_not_bridged(gap):
    """Stage 1 collapses the gap to one space; the merge still sees the source."""
    text = f"Seen by Maria{gap}Delgado today."
    labels = [("Maria", FIRST), ("Delgado", LAST)]

    result = _run(text, labels, merge_adjacent_spans=True)

    assert result.normalized_text == "Seen by Maria Delgado today."
    assert result.redacted_text == f"Seen by [FIRST_NAME]{gap}[LAST_NAME] today."
    assert result.stage("safety_sweep").metadata["adjacent_span_merges"] == 0


def test_option_needs_smart_merging():
    result = _deidentify(
        NAME_TEXT, NAME_LABELS, use_smart_merging=False, merge_adjacent_spans=True
    )

    assert _surfaces(result) == NAME_LABELS


def test_whole_note():
    result = _deidentify(NOTE, NOTE_LABELS, merge_adjacent_spans=True)

    assert result.original_text == NOTE
    assert _surfaces(result) == [
        ("Maria J. Delgado-Ruiz", LAST),
        ("Omar Haddad", LAST),
        ("Nora Lindqvist", LAST),
        ("Ravi Menon", LAST),
        ("Lena Fischer", LAST),
        ("1180 Harbor View Rd", STREET),
        ("Apt 4B", STREET),
    ]
    assert result.deidentified_text == (
        "Seen by [PERSON] today.\n"
        "Attending: [PERSON]\n"
        "[PERSON], RN. Discussed with [PERSON]. [PERSON] will call.\n"
        "Lives at [STREET_ADDRESS]\n"
        "[STREET_ADDRESS]."
    )


# ---------------------------------------------------------------------------
# On: mapping, span metadata and audit
# ---------------------------------------------------------------------------


def test_mapping_has_one_entry_for_the_merged_name():
    fragments = _deidentify(NAME_TEXT, NAME_LABELS, keep_mapping=True)
    merged = _deidentify(
        NAME_TEXT, NAME_LABELS, keep_mapping=True, merge_adjacent_spans=True
    )

    assert fragments.mapping == {
        "[FIRST_NAME]": "Maria",
        "[LAST_NAME]": "Delgado-Ruiz",
    }
    assert merged.mapping == {"[PERSON]": "Maria J. Delgado-Ruiz"}
    assert reidentify(merged.deidentified_text, merged.mapping) == NAME_TEXT


def test_reversible_policy_gives_the_merged_name_one_reversible_id():
    result = _deidentify(
        NAME_TEXT, NAME_LABELS, policy="uk_ico_anonymisation", merge_adjacent_spans=True
    )

    (entity,) = result.pii_entities
    assert entity.text == "Maria J. Delgado-Ruiz"
    assert entity.reversible_id.startswith("rev_")
    assert list(result.mapping.values()) == ["Maria J. Delgado-Ruiz"]
    assert reidentify(result.deidentified_text, result.mapping) == NAME_TEXT


def test_merged_span_maps_back_to_the_source_range_with_its_provenance():
    # Leading and doubled whitespace make source and normalized offsets differ.
    text = "  Seen  by   Maria J. Delgado-Ruiz today."
    secret = "adjacent-merge-test-secret"

    result = _run(text, NAME_LABELS, merge_adjacent_spans=True, hmac_secret=secret)

    source = result.original_text
    assert source == text.strip()
    (span,) = result.spans
    assert source[span.start : span.end] == "Maria J. Delgado-Ruiz"
    assert span.text_hash == hmac_text_hash("Maria J. Delgado-Ruiz", secret)
    assert span.metadata["adjacent_span_merge"] == {"family": "name", "fragments": 2}
    normalized_surface = result.normalized_text[
        span.metadata["normalized_start"] : span.metadata["normalized_end"]
    ]
    assert normalized_surface == "Maria J. Delgado-Ruiz"
    assert span.metadata["normalized_start"] != span.start

    # Detection, arbitration and policy stages still hold the fragments. The
    # merge is the last step before emission.
    assert len(result.stage("fast_pii_model").spans) == 2
    assert len(result.stage("policy_actions").spans) == 2
    assert result.stage("safety_sweep").metadata["adjacent_span_merges"] == 1
    assert result.stage("emit").spans == result.spans

    (entity,) = result.deidentification_result.pii_entities
    assert (entity.start, entity.end) == (span.start, span.end)
    assert source[entity.start : entity.end] == entity.text


def test_audit_report_records_the_option_and_the_provenance_without_text():
    report = _deidentify(NAME_TEXT, NAME_LABELS, audit=True, merge_adjacent_spans=True)

    assert report.resolved_profile["merge_adjacent_spans"] is True
    (span,) = report.spans
    assert (span.start, span.end) == (8, 29)
    assert span.evidence["metadata"]["adjacent_span_merge"] == {
        "family": "name",
        "fragments": 2,
    }
    serialized = report.to_json()
    for surface in ("Maria", "Delgado", "Ruiz"):
        assert surface not in serialized


# ---------------------------------------------------------------------------
# On: policy, overlap and other detectors
# ---------------------------------------------------------------------------


def test_fragments_with_different_policy_actions_are_not_joined():
    """A merged span takes one action, so the policy must already agree."""
    bundled = load_policy("gdpr_pseudonymization")
    assert bundled.action_for("FIRST_NAME") == bundled.action_for("LAST_NAME")
    split = replace(
        bundled,
        actions={**bundled.actions, "FIRST_NAME": "mask", "LAST_NAME": "hash"},
    )

    joined = _run(NAME_TEXT, NAME_LABELS, policy=bundled, merge_adjacent_spans=True)
    apart = _run(NAME_TEXT, NAME_LABELS, policy=split, merge_adjacent_spans=True)

    assert len(joined.deidentification_result.pii_entities) == 1
    first, last = apart.deidentification_result.pii_entities
    assert (first.text, first.action) == ("Maria", "mask")
    assert (last.text, last.action) == ("Delgado-Ruiz", "hash")
    assert apart.stage("safety_sweep").metadata["adjacent_span_merges"] == 0


def test_fragment_that_another_detector_wins_is_not_joined():
    """A custom deny term takes the second fragment; nothing is exposed."""
    text = "Seen by Maria Delgado today."
    labels = [("Maria", FIRST), ("Delgado", LAST)]
    recognizer = {"deny_terms": [{"term": "Delgado", "label": "SSN"}]}

    off = _deidentify(text, labels, custom_recognizer=recognizer)
    on = _deidentify(
        text, labels, custom_recognizer=recognizer, merge_adjacent_spans=True
    )

    assert _redacted_offsets(off) == set(range(8, 21)) - {13}
    assert _redacted_offsets(on) == _redacted_offsets(off)
    assert "Maria" not in on.deidentified_text
    assert "Delgado" not in on.deidentified_text


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"method": "replace", "seed": 3},
        {"policy": "hipaa_safe_harbor"},
        {"policy": "clinical_preserve"},
        {"policy": "gdpr_pseudonymization"},
        {"use_safety_sweep": False},
    ],
)
def test_option_only_adds_the_text_between_joined_fragments(kwargs):
    """Everything redacted without the option is still redacted with it."""
    text = NOTE + "\nEmail omar@example.org or call 555-010-9999."

    off = _deidentify(text, NOTE_LABELS, **kwargs)
    on = _deidentify(text, NOTE_LABELS, merge_adjacent_spans=True, **kwargs)

    added = _redacted_offsets(on) - _redacted_offsets(off)
    assert _redacted_offsets(off) <= _redacted_offsets(on)
    gaps = {
        offset
        for entity in on.pii_entities
        if "adjacent_span_merge" in (entity.metadata or {})
        for offset in range(entity.start, entity.end)
    } - _redacted_offsets(off)
    assert added == gaps
    assert "".join(text[offset] for offset in sorted(added)) == " J.     "


def test_custom_model_detector_needs_no_change():
    seen_kwargs = []
    model = _fragment_model(NAME_LABELS)

    def model_detector(text, **kwargs):
        seen_kwargs.append(kwargs)
        return model(text)

    result = Pipeline(model_detector=model_detector, merge_adjacent_spans=True).run(
        NAME_TEXT
    )

    assert "merge_adjacent_spans" not in seen_kwargs[0]
    assert result.redacted_text == "Seen by [PERSON] today."


def test_spans_from_a_cascade_router_are_joined_by_the_same_step():
    text = (
        "Seen by Maria J. Delgado-Ruiz today.\nAttending: Omar Haddad\nNora Lindqvist"
    )
    surfaces = [
        ("Maria", "FIRST_NAME"),
        ("Delgado-Ruiz", "LAST_NAME"),
        ("Omar", "FIRST_NAME"),
        ("Haddad", "LAST_NAME"),
        ("Nora", "FIRST_NAME"),
        ("Lindqvist", "LAST_NAME"),
    ]

    def tiny_detector(normalized_text, **_kwargs):
        spans = []
        cursor = 0
        for surface, label in surfaces:
            start = normalized_text.index(surface, cursor)
            cursor = start + len(surface)
            spans.append(
                OpenMedSpan(
                    doc_id="doc-1",
                    start=start,
                    end=cursor,
                    text_hash=hmac_text_hash(surface, "test-secret"),
                    entity_type=label,
                    canonical_label=label,
                    score=0.95,
                    detector="model:tiny",
                )
            )
        return spans

    def run(**kwargs):
        router = CascadeRouter(
            rules_detector=lambda _text, **_kwargs: [], tiny_detector=tiny_detector
        )
        return Pipeline(cascade_router=router, **kwargs).run(text)

    fragments = run()
    merged = run(merge_adjacent_spans=True)

    assert len(fragments.spans) == 6
    assert [text[span.start : span.end] for span in merged.spans] == [
        "Maria J. Delgado-Ruiz",
        "Omar Haddad",
        "Nora Lindqvist",
    ]
    assert merged.redacted_text == (
        "Seen by [PERSON] today.\nAttending: [PERSON]\n[PERSON]"
    )


def test_async_wrapper_passes_the_option_on():
    async def run(**kwargs):
        return await adeidentify(NAME_TEXT, **kwargs)

    with patch("openmed.analyze_text", side_effect=_fragment_model(NAME_LABELS)):
        fragments = asyncio.run(run())
    with patch("openmed.analyze_text", side_effect=_fragment_model(NAME_LABELS)):
        merged = asyncio.run(run(merge_adjacent_spans=True))

    assert fragments.deidentified_text == "Seen by [FIRST_NAME] J. [LAST_NAME] today."
    assert merged.deidentified_text == "Seen by [PERSON] today."


# ---------------------------------------------------------------------------
# One rule, two entry points
# ---------------------------------------------------------------------------

_TWO_NAMES = [("Omar", FIRST), ("Haddad", LAST), ("Nora", FIRST), ("Lindqvist", LAST)]
_NAME = [("Maria", FIRST), ("Delgado", LAST)]
_TWO_FIRST_NAMES = [("John", FIRST), ("Mary", FIRST)]

PARITY_CASES = [
    # (id, text, fragments, extra keyword arguments, expected surfaces)
    ("single space", "Seen by Maria Delgado today.", _NAME, {}, ["Maria Delgado"]),
    ("three spaces", "Seen by Maria   Delgado today.", _NAME, {}, ["Maria   Delgado"]),
    (
        "six spaces",
        "Seen by Maria      Delgado today.",
        _NAME,
        {},
        ["Maria", "Delgado"],
    ),
    ("tab", "Seen by Maria\tDelgado today.", _NAME, {}, ["Maria\tDelgado"]),
    (
        "tab run",
        "Seen by Maria\t\t\t\t\tDelgado today.",
        _NAME,
        {},
        ["Maria", "Delgado"],
    ),
    (
        "line feed",
        "Attending: Omar Haddad\nNora Lindqvist, RN",
        _TWO_NAMES,
        {},
        ["Omar Haddad", "Nora Lindqvist"],
    ),
    (
        "carriage return and line feed",
        "Attending: Omar Haddad\r\nNora Lindqvist, RN",
        _TWO_NAMES,
        {},
        ["Omar Haddad", "Nora Lindqvist"],
    ),
    (
        "blank line",
        "Attending: Omar Haddad\n\nNora Lindqvist, RN",
        _TWO_NAMES,
        {},
        ["Omar Haddad", "Nora Lindqvist"],
    ),
    (
        "line separator",
        "Attending: Omar Haddad\N{LINE SEPARATOR}Nora Lindqvist, RN",
        _TWO_NAMES,
        {},
        ["Omar Haddad", "Nora Lindqvist"],
    ),
    (
        "full stop",
        "Seen by John. Mary came later.",
        _TWO_FIRST_NAMES,
        {},
        ["John", "Mary"],
    ),
    (
        "question mark",
        "Is this John? Mary came later.",
        _TWO_FIRST_NAMES,
        {},
        ["John", "Mary"],
    ),
    (
        "exclamation mark",
        "Call John! Mary came later.",
        _TWO_FIRST_NAMES,
        {},
        ["John", "Mary"],
    ),
    (
        "ellipsis",
        "Seen by John\N{HORIZONTAL ELLIPSIS} Mary came later.",
        _TWO_FIRST_NAMES,
        {},
        ["John", "Mary"],
    ),
    (
        "cjk full stop",
        "Seen by John\N{IDEOGRAPHIC FULL STOP}Mary came later.",
        _TWO_FIRST_NAMES,
        {},
        ["John", "Mary"],
    ),
    (
        "fullwidth exclamation mark",
        "Call John\N{FULLWIDTH EXCLAMATION MARK}Mary came later.",
        _TWO_FIRST_NAMES,
        {},
        ["John", "Mary"],
    ),
    (
        "danda",
        "Seen by John\N{DEVANAGARI DANDA} Mary came later.",
        _TWO_FIRST_NAMES,
        {},
        ["John", "Mary"],
    ),
    (
        "zero width space in the gap",
        "Seen by Maria\N{ZERO WIDTH SPACE} Delgado today.",
        _NAME,
        {},
        ["Maria", "Delgado"],
    ),
    (
        "initial",
        "Seen by Maria J. Delgado-Ruiz today.",
        NAME_LABELS,
        {},
        ["Maria J. Delgado-Ruiz"],
    ),
    (
        "comma",
        "Name: Delgado, Maria (inpatient)",
        [("Delgado", LAST), ("Maria", FIRST)],
        {},
        ["Delgado, Maria"],
    ),
    (
        "hyphenated name",
        "Seen by Delgado-Ruiz today.",
        [("Delgado", LAST), ("Ruiz", LAST)],
        {},
        ["Delgado-Ruiz"],
    ),
    (
        "address on one line",
        "Lives at 1180 Harbor View Rd, Apt 4B now.",
        [("1180 Harbor View Rd", STREET), ("Apt 4B", STREET)],
        {},
        ["1180 Harbor View Rd, Apt 4B"],
    ),
    (
        "address continued on the next line",
        "Lives at 1180 Harbor View Rd\nApt 4B now.",
        [("1180 Harbor View Rd", STREET), ("Apt 4B", STREET)],
        {},
        ["1180 Harbor View Rd", "Apt 4B"],
    ),
    (
        "city, state and postcode",
        "Moved to Springfield, IL 62704 last year.",
        [("Springfield", "city"), ("IL", "state"), ("62704", "postcode")],
        {},
        ["Springfield, IL 62704"],
    ),
    (
        "accents",
        "Vista por María López hoy.",
        [("Maria", FIRST), ("Lopez", LAST)],
        {"lang": "es"},
        ["María López"],
    ),
]


@pytest.mark.parametrize(
    ("text", "labelled_surfaces", "kwargs", "expected"),
    [case[1:] for case in PARITY_CASES],
    ids=[case[0] for case in PARITY_CASES],
)
def test_extract_pii_and_deidentify_make_the_same_merge_decisions(
    text, labelled_surfaces, kwargs, expected
):
    extracted = _extract(text, labelled_surfaces, merge_adjacent_spans=True, **kwargs)
    deidentified = _deidentify(
        text, labelled_surfaces, merge_adjacent_spans=True, **kwargs
    )

    from_extract = [(e.start, e.end, e.label) for e in extracted.entities]
    from_deidentify = [(e.start, e.end, e.label) for e in deidentified.pii_entities]
    assert from_extract == from_deidentify
    assert [text[start:end] for start, end, _label in from_deidentify] == expected
    assert deidentified.original_text == text


# ---------------------------------------------------------------------------
# The shared result-level step
# ---------------------------------------------------------------------------


def _entity(text, surface, label, confidence=0.9, metadata=None):
    start = text.index(surface)
    return EntityPrediction(
        text=surface,
        label=label,
        start=start,
        end=start + len(surface),
        confidence=confidence,
        metadata=metadata,
    )


def test_result_merge_keeps_order_and_untouched_entities():
    text = "Call 555-010-9999. Seen by Maria Delgado on 03/14/2024."
    date = _entity(text, "03/14/2024", "date")
    phone = _entity(text, "555-010-9999", "phone_number")
    last = _entity(
        text, "Delgado", LAST, 0.99, {"calibration_threshold": {"threshold": 0.4}}
    )
    first = _entity(
        text,
        "Maria",
        FIRST,
        0.80,
        {"span_valid": True, "normalized_start": 3, "calibration_threshold": {}},
    )
    # Deliberately not in offset order.
    result = PredictionResult(
        text=text,
        entities=[date, last, phone, first],
        model_name="test",
        timestamp=datetime.now().isoformat(),
    )

    merged_result, merged_count = _merge_adjacent_spans_in_result(text, result)

    assert merged_count == 1
    assert merged_result is result
    # The merged span takes the place of its first fragment in offset order,
    # which is "Maria": the last entry of the input list.
    assert result.entities[0] is date
    assert result.entities[1] is phone
    merged = result.entities[2]
    assert len(result.entities) == 3
    assert (merged.text, merged.label, merged.confidence) == (
        "Maria Delgado",
        LAST,
        0.99,
    )
    # Label-bound metadata comes from the fragment whose label is kept.
    assert merged.metadata["calibration_threshold"] == {"threshold": 0.4}
    assert merged.metadata["adjacent_span_merge"] == {"family": "name", "fragments": 2}
    assert merged.metadata["semantic_merge"] == {
        "source_labels": [FIRST, LAST],
        "mixed_label_union": True,
    }
    assert merged.metadata["detector_sources"] == ["ml"]
    assert "normalized_start" not in merged.metadata
    assert "span_valid" not in merged.metadata


def test_result_merge_leaves_a_result_without_a_pair_alone():
    text = "Seen by Maria today. Delgado came later."
    entities = [_entity(text, "Maria", FIRST), _entity(text, "Delgado", LAST)]
    result = PredictionResult(
        text=text,
        entities=list(entities),
        model_name="test",
        timestamp=datetime.now().isoformat(),
    )

    merged_result, merged_count = _merge_adjacent_spans_in_result(text, result)

    assert merged_count == 0
    assert merged_result is result
    assert all(kept is given for kept, given in zip(result.entities, entities))


def test_result_merge_leaves_overlapping_spans_to_overlap_resolution():
    """A fragment that overlaps another span is not joined.

    Emission keeps one span of every overlapping set and drops the others
    whole. A merged span that lost there would take its first fragment with
    it, and that fragment would stay in the output.
    """
    text = "Seen by Maria Delgado today."
    entities = [
        _entity(text, "Maria", FIRST, 0.95),
        _entity(text, "Delgado", LAST, 0.95),
        _entity(text, "Delgado today", "ssn", 0.99),
    ]
    result = PredictionResult(
        text=text,
        entities=list(entities),
        model_name="test",
        timestamp=datetime.now().isoformat(),
    )

    merged_result, merged_count = _merge_adjacent_spans_in_result(text, result)
    surfaces_after_merge = [entity.text for entity in merged_result.entities]
    emitted = _build_deidentification_result(
        text,
        merged_result,
        effective_method="mask",
        keep_year=False,
        date_shift_days=None,
        keep_mapping=False,
        lang="en",
        consistent=False,
        seed=None,
        locale=None,
    )

    assert emitted.deidentified_text == "Seen by [FIRST_NAME] [SSN]."
    assert merged_count == 0
    assert surfaces_after_merge == ["Maria", "Delgado", "Delgado today"]

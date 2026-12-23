from __future__ import annotations

from dataclasses import dataclass

import pytest

from openmed.interop import get_adapter, quickumls, scispacy_linker


@dataclass
class StubExtensions:
    kb_ents: list[tuple[str, float]]


@dataclass
class StubSpan:
    text: str
    start_char: int
    end_char: int
    _: StubExtensions


@dataclass
class StubDoc:
    ents: list[StubSpan]


def test_registry_loads_umls_adapters_lazily():
    assert get_adapter("scispacy-linker") is scispacy_linker
    assert get_adapter("quickumls") is quickumls


def test_scispacy_cui_and_score_propagate_to_canonical_span_codes():
    linked = StubDoc(
        ents=[
            StubSpan(
                text="diabetes mellitus",
                start_char=12,
                end_char=29,
                _=StubExtensions(kb_ents=[("C0011849", 0.97), ("C0011860", 0.82)]),
            )
        ]
    )

    assert scispacy_linker.to_canonical(linked) == [
        {
            "text": "diabetes mellitus",
            "start": 12,
            "end": 29,
            "codes": [
                {"system": "UMLS", "code": "C0011849", "score": 0.97},
                {"system": "UMLS", "code": "C0011860", "score": 0.82},
            ],
        }
    ]


def test_scispacy_mapping_stub_is_supported_without_importing_dependency():
    linked = {
        "entities": [
            {
                "text": "metformin",
                "start": 0,
                "end": 9,
                "kb_ents": [{"concept_id": "C0025598", "score": 0.91}],
            }
        ]
    }

    assert scispacy_linker.to_canonical(linked)[0]["codes"] == [
        {"system": "UMLS", "code": "C0025598", "score": 0.91}
    ]


def test_scispacy_missing_linker_resource_is_actionable():
    span_without_linker = {"text": "diabetes", "start": 0, "end": 8}

    with pytest.raises(
        scispacy_linker.ScispaCyLinkerResourceError,
        match=r"user-supplied licensed UMLS resources",
    ):
        scispacy_linker.to_canonical([span_without_linker])


def test_scispacy_runtime_import_is_guarded(monkeypatch):
    def missing_dependency(name: str):
        raise ImportError(name)

    monkeypatch.setattr(scispacy_linker, "_import_module", missing_dependency)

    with pytest.raises(ImportError, match=r"openmed\[scispacy\]"):
        scispacy_linker.link_to_canonical("diabetes", nlp=lambda text: text)


def test_quickumls_maps_nested_candidates_to_same_code_fields():
    matches = [
        [
            {
                "start": 4,
                "end": 12,
                "ngram": "diabetes",
                "term": "Diabetes mellitus",
                "cui": "C0011849",
                "similarity": 0.96,
            },
            {
                "start": 4,
                "end": 12,
                "ngram": "diabetes",
                "term": "Diabetes",
                "cui": "C0011860",
                "similarity": 0.84,
            },
        ]
    ]

    assert quickumls.to_canonical(matches) == [
        {
            "text": "diabetes",
            "start": 4,
            "end": 12,
            "codes": [
                {"system": "UMLS", "code": "C0011849", "score": 0.96},
                {"system": "UMLS", "code": "C0011860", "score": 0.84},
            ],
        }
    ]


def test_quickumls_configured_matcher_needs_no_resource_import():
    class StubMatcher:
        def match(self, text: str, *, best_match: bool, ignore_syntax: bool):
            assert text == "metformin"
            assert best_match is True
            assert ignore_syntax is False
            return [
                {
                    "start": 0,
                    "end": 9,
                    "term": "metformin",
                    "cui": "C0025598",
                    "similarity": 0.93,
                }
            ]

    result = quickumls.match_to_canonical("metformin", matcher=StubMatcher())

    assert result[0]["codes"] == [{"system": "UMLS", "code": "C0025598", "score": 0.93}]


def test_quickumls_missing_user_resource_is_actionable():
    with pytest.raises(
        quickumls.QuickUMLSResourceError,
        match=r"user-supplied QuickUMLS data directory",
    ):
        quickumls.match_to_canonical("diabetes")


def test_scispacy_min_score_filters_candidates_and_keeps_empty_spans():
    linked = {
        "entities": [
            {
                "text": "condition",
                "start": 0,
                "end": 9,
                "kb_ents": [
                    {"concept_id": "C0000001", "score": 0.6},
                    {"concept_id": "C0000002", "score": 0.9},
                    {"concept_id": "C0000003", "score": 0.8},
                ],
            },
            {
                "text": "other",
                "start": 10,
                "end": 15,
                "kb_ents": [("C0000004", 0.5)],
            },
        ]
    }

    assert scispacy_linker.to_canonical(linked, min_score=0.8) == [
        {
            "text": "condition",
            "start": 0,
            "end": 9,
            "codes": [
                {"system": "UMLS", "code": "C0000002", "score": 0.9},
                {"system": "UMLS", "code": "C0000003", "score": 0.8},
            ],
        },
        {
            "text": "other",
            "start": 10,
            "end": 15,
            "codes": [],
        },
    ]


def test_scispacy_top_k_sorts_descending_with_stable_ties():
    linked = {
        "entities": [
            {
                "text": "condition",
                "start": 0,
                "end": 9,
                "kb_ents": [
                    ("C0000001", 0.7),
                    ("C0000002", 0.9),
                    ("C0000003", 0.9),
                    ("C0000004", 0.8),
                ],
            }
        ]
    }

    assert scispacy_linker.to_canonical(linked, top_k=1)[0]["codes"] == [
        {"system": "UMLS", "code": "C0000002", "score": 0.9}
    ]
    assert scispacy_linker.to_canonical(linked, top_k=2)[0]["codes"] == [
        {"system": "UMLS", "code": "C0000002", "score": 0.9},
        {"system": "UMLS", "code": "C0000003", "score": 0.9},
    ]
    assert scispacy_linker.to_canonical(linked, min_score=0.85, top_k=1)[0]["codes"] == [
        {"system": "UMLS", "code": "C0000002", "score": 0.9}
    ]


def test_scispacy_no_options_preserves_original_order():
    linked = {
        "entities": [
            {
                "text": "condition",
                "start": 0,
                "end": 9,
                "kb_ents": [("C0000001", 0.6), ("C0000002", 0.9)],
            }
        ]
    }

    assert scispacy_linker.to_canonical(linked)[0]["codes"] == [
        {"system": "UMLS", "code": "C0000001", "score": 0.6},
        {"system": "UMLS", "code": "C0000002", "score": 0.9},
    ]


@pytest.mark.parametrize("bad_min_score", [-0.01, 1.01, float("nan"), True])
def test_scispacy_invalid_min_score_raises_value_error(bad_min_score):
    with pytest.raises(ValueError, match=r"min_score"):
        scispacy_linker.to_canonical([], min_score=bad_min_score)


@pytest.mark.parametrize("bad_top_k", [0, -2, 1.5, False])
def test_scispacy_invalid_top_k_raises_value_error(bad_top_k):
    with pytest.raises(ValueError, match=r"top_k"):
        scispacy_linker.to_canonical([], top_k=bad_top_k)


def test_scispacy_link_to_canonical_forwards_filters(monkeypatch):
    monkeypatch.setattr(scispacy_linker, "_import_module", lambda name: object())

    def fake_nlp(text: str):
        assert text == "sample"
        return {
            "entities": [
                {
                    "text": "sample",
                    "start": 0,
                    "end": 6,
                    "kb_ents": [
                        ("C0000001", 0.5),
                        ("C0000002", 0.95),
                        ("C0000003", 0.85),
                    ],
                }
            ]
        }

    result = scispacy_linker.link_to_canonical(
        "sample",
        nlp=fake_nlp,
        min_score=0.8,
        top_k=1,
    )

    assert result == [
        {
            "text": "sample",
            "start": 0,
            "end": 6,
            "codes": [{"system": "UMLS", "code": "C0000002", "score": 0.95}],
        }
    ]


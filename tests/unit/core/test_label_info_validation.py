"""Input validation for ``build_label_info`` id2label maps."""

from __future__ import annotations

import pytest

from openmed.core.decoding import TokenLabelInfo, build_label_info
from openmed.core.errors import InputError

_BIOES = {
    0: "O",
    1: "B-NAME",
    2: "I-NAME",
    3: "E-NAME",
    4: "S-NAME",
    5: "B-DATE",
    6: "I-DATE",
    7: "E-DATE",
    8: "S-DATE",
}


def _reason(id2label: dict) -> InputError:
    with pytest.raises(InputError) as excinfo:
        build_label_info(id2label)
    error = excinfo.value
    assert isinstance(error, ValueError)
    assert error.details["argument"] == "id2label"
    return error


def test_gap_in_ids_is_rejected_and_names_first_missing_id() -> None:
    error = _reason({0: "O", 2: "B-NAME"})
    assert error.details["reason"] == "missing_id"
    assert error.details["missing_id"] == 1
    assert "missing label 1" in str(error)
    assert "B-NAME" not in str(error)


def test_ids_starting_at_one_are_rejected() -> None:
    error = _reason({1: "O", 2: "S-NAME"})
    assert error.details["reason"] == "missing_id"
    assert error.details["missing_id"] == 0


def test_negative_id_is_rejected_as_missing() -> None:
    error = _reason({-1: "O", 0: "S-NAME"})
    assert error.details["reason"] == "missing_id"
    assert error.details["missing_id"] == 1


def test_empty_map_is_rejected() -> None:
    assert _reason({}).details["reason"] == "empty"


@pytest.mark.parametrize("bad_key", ["1", 1.0, True, None])
def test_non_integer_id_is_rejected(bad_key: object) -> None:
    id2label = {0: "O", bad_key: "S-SECRETLABEL"}
    error = _reason(id2label)
    assert error.details["reason"] == "non_integer_id"
    assert "SECRETLABEL" not in str(error)


def test_bool_key_alone_is_not_an_integer_id() -> None:
    # ``False == 0`` must not let a bool stand in for class id 0.
    assert _reason({False: "O"}).details["reason"] == "non_integer_id"


@pytest.mark.parametrize("bad_label", [None, 1, b"S-NAME", ("S-NAME",)])
def test_non_string_label_is_rejected(bad_label: object) -> None:
    error = _reason({0: "O", 1: bad_label})
    assert error.details["reason"] == "non_string_label"


def test_contiguous_bioes_map_builds_the_same_tables_as_before() -> None:
    expected = TokenLabelInfo([_BIOES[index] for index in sorted(_BIOES)])
    shuffled = {index: _BIOES[index] for index in reversed(range(len(_BIOES)))}
    for id2label in (_BIOES, shuffled):
        info = build_label_info(id2label)
        assert info.span_label_lookup == expected.span_label_lookup
        assert info.token_to_span_label == expected.token_to_span_label
        assert info.token_boundary_tags == expected.token_boundary_tags
        assert info.span_class_names == expected.span_class_names
        assert info.background_token_label == expected.background_token_label
        assert info.background_span_label == expected.background_span_label

"""Tests for the opt-in Unicode and native-digit detection normalizer."""

from __future__ import annotations

import json
import unicodedata
from types import SimpleNamespace

import pytest

from openmed.core import text_normalize
from openmed.core.errors import InputError
from openmed.core.pii_i18n import validate_egyptian_national_id
from openmed.core.text_normalize import (
    normalize_digits,
    normalize_for_detection,
    normalize_unicode,
    normalize_unicode_with_offsets,
)


def test_normalize_digits_folds_requested_native_digit_sets(subtests):
    for native, ascii in [
        ("٠١٢٣٤٥٦٧٨٩", "0123456789"),  # Arabic-Indic
        ("۰۱۲۳۴۵۶۷۸۹", "0123456789"),  # Persian/Eastern Arabic-Indic
        ("०१२३४५६७८९", "0123456789"),  # Devanagari
        ("౦౧౨౩౪౫౬౭౮౯", "0123456789"),  # Telugu
        ("০১২৩৪৫৬৭৮৯", "0123456789"),  # Bengali
        ("๐๑๒๓๔๕๖๗๘๙", "0123456789"),  # Thai
        ("０１２３４５６７８９", "0123456789"),  # Fullwidth
    ]:
        with subtests.test(native=native, ascii=ascii):
            assert normalize_digits(native) == ascii


def test_normalize_digits_leaves_letters_and_other_text_untouched():
    text = "Patient أحمد Telugu తెలుగు ABC xyz"

    assert normalize_digits(text) == text


def test_normalize_unicode_folds_fullwidth_latin_and_ligatures():
    assert normalize_unicode("ＯｐｅｎＭｅｄ ﬁ") == "OpenMed fi"


def test_unicode_offset_map_expansion_round_trips_exact_ligature_span():
    original = "prefix ﬁle suffix"

    normalized, offset_map = normalize_for_detection(original)

    assert normalized == "prefix file suffix"
    normalized_start = normalized.index("file")
    normalized_end = normalized_start + len("file")
    original_start, original_end = offset_map.to_original_span(
        normalized_start,
        normalized_end,
    )

    assert original[original_start:original_end] == "ﬁle"
    ligature_start = original.index("ﬁ")
    assert offset_map[normalized_start : normalized_start + 2] == (
        ligature_start,
        ligature_start,
    )


def test_unicode_offset_map_handles_composition_without_offset_drift():
    original = "before e\u0301 after"

    normalized, offset_map = normalize_unicode_with_offsets(original)

    assert normalized == "before é after"
    normalized_start = normalized.index("é")
    source_start = original.index("e\u0301")
    assert offset_map.to_original_span(normalized_start, normalized_start + 1) == (
        source_start,
        source_start + 2,
    )


def test_detection_normalization_folds_digits_and_preserves_their_offsets():
    original = "رقم: ۱۲۳۴۵۶"

    normalized, offset_map = normalize_for_detection(original)

    assert normalized == "رقم: 123456"
    start = normalized.index("123456")
    end = start + 6
    assert offset_map.to_original_span(start, end) == (
        original.index("۱"),
        len(original),
    )


def test_normalized_arabic_national_id_passes_existing_validator():
    ascii_id = "29801011234567"
    native_id = "٢٩٨٠١٠١١٢٣٤٥٦٧"

    assert validate_egyptian_national_id(ascii_id)
    assert validate_egyptian_national_id(normalize_digits(native_id))


def test_invalid_text_types_fail_clearly():
    with pytest.raises(TypeError, match="text must be a string"):
        normalize_digits(None)
    with pytest.raises(TypeError, match="text must be a string"):
        normalize_unicode_with_offsets(None)


# Argument validation (#6039). The synthetic marker stands in for submitted
# text so the tests can check that no error repeats it.
_TEXT_MARKER = "SYNTHETIC-NOTE-7731 Jane Roe"
_ALLOWED_FORMS = ["NFC", "NFD", "NFKC", "NFKD"]
_FORM_FUNCTIONS = [
    pytest.param(lambda text, form: normalize_unicode(text, form), id="unicode"),
    pytest.param(
        lambda text, form: normalize_unicode_with_offsets(text, form),
        id="unicode_with_offsets",
    ),
    pytest.param(
        lambda text, form: normalize_for_detection(text, form=form),
        id="for_detection",
    ),
]
_TEXT_FUNCTIONS = [
    pytest.param(normalize_digits, id="digits"),
    pytest.param(normalize_unicode, id="unicode"),
    pytest.param(normalize_unicode_with_offsets, id="unicode_with_offsets"),
    pytest.param(normalize_for_detection, id="for_detection"),
]


def _assert_does_not_repeat(error: InputError, marker: str) -> None:
    assert marker not in str(error)
    assert marker not in repr(error.args)
    assert marker not in repr(error.to_dict())


@pytest.mark.parametrize("call", _FORM_FUNCTIONS)
@pytest.mark.parametrize("form", ["nfkc", "nfc", "NFX", "", " NFKC", None, 1, b"NFKC"])
def test_bad_form_raises_input_error_naming_form(call, form):
    with pytest.raises(InputError) as caught:
        call(_TEXT_MARKER, form)

    error = caught.value
    assert error.code == "input_error"
    assert error.details == {"argument": "form", "allowed": _ALLOWED_FORMS}
    assert "form" in str(error)
    _assert_does_not_repeat(error, _TEXT_MARKER)


@pytest.mark.parametrize("call", _FORM_FUNCTIONS)
def test_bad_form_still_matches_builtin_handlers(call):
    # unicodedata raised ValueError for an unknown form and TypeError for None.
    with pytest.raises(ValueError):
        call("x", "nfkc")
    with pytest.raises(TypeError):
        call("x", None)


@pytest.mark.parametrize("call", _FORM_FUNCTIONS)
def test_bad_form_message_does_not_repeat_the_form_value(call):
    form = "nfkc " + _TEXT_MARKER

    with pytest.raises(InputError) as caught:
        call("x", form)

    _assert_does_not_repeat(caught.value, _TEXT_MARKER)


@pytest.mark.parametrize("function", _TEXT_FUNCTIONS)
@pytest.mark.parametrize(
    "text",
    [None, 123, _TEXT_MARKER.encode(), [_TEXT_MARKER], bytearray(b"abc")],
    ids=["none", "int", "bytes", "list", "bytearray"],
)
def test_non_string_text_raises_input_error_naming_text(function, text):
    with pytest.raises(InputError) as caught:
        function(text)

    error = caught.value
    assert isinstance(error, TypeError)
    assert error.code == "input_error"
    assert error.details == {"argument": "text", "expected": "str"}
    assert str(error).startswith("text must be a string")
    _assert_does_not_repeat(error, _TEXT_MARKER)


@pytest.mark.parametrize("call", _FORM_FUNCTIONS)
def test_text_is_checked_before_form(call):
    with pytest.raises(InputError) as caught:
        call(None, "nfkc")

    assert caught.value.details["argument"] == "text"


@pytest.mark.parametrize("call", _FORM_FUNCTIONS)
def test_arguments_are_validated_before_any_normalization(call, monkeypatch):
    def fail(*_args):
        raise AssertionError("normalization ran before argument validation")

    monkeypatch.setattr(text_normalize, "unicodedata", SimpleNamespace(normalize=fail))

    with pytest.raises(InputError):
        call(_TEXT_MARKER, "nfkc")
    with pytest.raises(InputError):
        call(None, "NFKC")


@pytest.mark.parametrize("form", _ALLOWED_FORMS)
def test_every_allowed_form_keeps_its_result(form):
    text = "ＡＢ ﬁ e\u0301 ٣"
    expected = unicodedata.normalize(form, text)

    assert normalize_unicode(text, form) == expected
    assert normalize_unicode_with_offsets(text, form)[0] == expected
    assert normalize_for_detection(text, form=form)[0] == normalize_digits(expected)


@pytest.mark.parametrize(
    ("call", "details"),
    [
        pytest.param(
            lambda: normalize_for_detection(_TEXT_MARKER, form="nfkc"),
            {"argument": "form", "allowed": _ALLOWED_FORMS},
            id="form",
        ),
        pytest.param(
            lambda: normalize_unicode_with_offsets(_TEXT_MARKER.encode()),
            {"argument": "text", "expected": "str"},
            id="text",
        ),
    ],
)
def test_rest_and_mcp_adapters_map_the_errors_to_input_error(call, details):
    from openmed.mcp.server import mcp_error_payload
    from openmed.service.app import _openmed_error_response

    with pytest.raises(InputError) as caught:
        call()
    error = caught.value

    response = _openmed_error_response(error)
    rest_body = json.loads(response.body)
    assert response.status_code == 400
    assert rest_body["error"]["code"] == "input_error"
    assert rest_body["error"]["details"] == details

    mcp_body = mcp_error_payload(error)
    assert mcp_body["error"]["code"] == "input_error"
    assert mcp_body["error"]["details"] == details

    assert _TEXT_MARKER not in response.body.decode()
    assert _TEXT_MARKER not in json.dumps(mcp_body)

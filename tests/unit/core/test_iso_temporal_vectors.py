"""Portable examples for the explicit ISO calendar and clock grammar."""

import json
from pathlib import Path

import pytest

from openmed.core.iso_temporal import parse_iso_date, parse_iso_datetime, parse_iso_time

VECTORS = json.loads(
    (Path(__file__).parents[2] / "fixtures/core/iso_temporal_v1.json").read_text(
        encoding="utf-8"
    )
)
PARSERS = {
    "date": parse_iso_date,
    "datetime": parse_iso_datetime,
    "time": parse_iso_time,
}


@pytest.mark.parametrize(
    "kind,case", [(kind, case) for kind in PARSERS for case in VECTORS[kind]["valid"]]
)
def test_iso_fields(kind, case):
    """Compare calendar and clock fields without converting to UTC."""
    result = PARSERS[kind](case["input"])
    fields = {}
    if kind != "time":
        fields.update(year=result.year, month=result.month, day=result.day)
    if kind != "date":
        offset = result.utcoffset()
        fields.update(
            hour=result.hour,
            minute=result.minute,
            second=result.second,
            microsecond=result.microsecond,
            offset_minutes=None if offset is None else offset.total_seconds() // 60,
        )
    assert fields == case["expected"]


@pytest.mark.parametrize(
    "kind,value",
    [(kind, value) for kind in PARSERS for value in VECTORS[kind]["invalid"]],
)
def test_iso_rejection(kind, value):
    """Rejected values must never be echoed in diagnostics."""
    with pytest.raises(ValueError) as exc:
        PARSERS[kind](value)
    assert str(exc.value) == "invalid_iso_temporal"
    assert str(value) not in str(exc.value)

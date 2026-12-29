"""Verify the public calendar example using only its synthetic dates."""

import json

from examples.calendar_date_shift import main
from openmed.core.calendars import SOLAR_HIJRI, calendar_codes, get_calendar


def test_calendar_date_shift_example(capsys):
    report = main()
    assert json.loads(capsys.readouterr().out) == report
    assert set(report["calendars"]) == set(calendar_codes())
    for bounds in report["calendars"].values():
        assert bounds["min_year"] < bounds["max_year"]
    rows = report["results"]
    assert all(row["calendar"] in report["calendars"] for row in rows)
    assert {r["calendar"] for r in rows if r["reason"] == "shifted"} == {
        "solar_hijri",
        "ethiopian",
        "thai_buddhist",
        "bikram_sambat",
        "hijri",
    }
    assert [(r["reason"], r["shifted"]) for r in rows[-2:]] == [
        ("invalid_date", None),
        ("out_of_range", None),
    ]

    calendar = get_calendar(SOLAR_HIJRI)
    first, second = [
        row for row in rows if row["calendar"] == SOLAR_HIJRI and row["shifted"]
    ]
    assert first["shifted"] != first["source"]
    for field in ("source", "shifted"):
        start = calendar.to_day_number(*map(int, first[field].split("/")))
        end = calendar.to_day_number(*map(int, second[field].split("/")))
        assert end - start == 7

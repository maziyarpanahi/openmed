"""The doctor reports registered calendars and their year ranges."""

from __future__ import annotations

import json

import pytest

from openmed.cli.main import main as cli_main
from openmed.core import calendars, doctor
from openmed.core.calendars import GregorianCalendar

_BUILT_IN = (
    "bikram_sambat",
    "ethiopian",
    "gregorian",
    "hijri",
    "solar_hijri",
    "thai_buddhist",
)


def _calendar_check() -> dict:
    checks: list[dict] = []
    doctor._check_calendars(checks)
    assert len(checks) == 1
    return checks[0]


def _ranges() -> list[str]:
    return [
        f"{code} {calendars.get_calendar(code).min_year}-"
        f"{calendars.get_calendar(code).max_year}"
        for code in calendars.calendar_codes()
    ]


class _SyntheticCalendar(GregorianCalendar):
    code = "synthetic_lab"
    min_year = 1900
    max_year = 2100


def test_default_registry_passes_with_six_sorted_codes_and_ranges() -> None:
    check = _calendar_check()

    assert check["name"] == "calendars"
    assert check["status"] == "PASS"
    assert "hint" not in check
    assert calendars.calendar_codes() == _BUILT_IN
    assert check["details"] == ", ".join(_ranges())
    assert check["details"].startswith("bikram_sambat ")
    assert "gregorian 1-9999" in check["details"]


def test_missing_built_in_calendar_warns_with_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(calendars._REGISTRY, "hijri")

    check = _calendar_check()

    assert check["status"] == "WARN"
    assert not any(part.startswith("hijri ") for part in check["details"].split(", "))
    assert "hijri" in check["hint"]
    assert check["details"] == ", ".join(_ranges())


def test_custom_converter_is_listed_and_still_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(calendars._REGISTRY, "synthetic_lab", _SyntheticCalendar())

    check = _calendar_check()

    assert check["status"] == "PASS"
    assert "synthetic_lab 1900-2100" in check["details"]
    assert check["details"].split(", ").index("synthetic_lab 1900-2100") == 5


def test_unreadable_registry_warns_without_echoing_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken() -> tuple[str, ...]:
        raise RuntimeError("SYNTHETIC_PRIVATE_DETAIL /home/private/table.json")

    monkeypatch.setattr(calendars, "calendar_codes", broken)

    check = _calendar_check()

    assert check["status"] == "WARN"
    assert check["hint"]
    assert "SYNTHETIC_PRIVATE" not in json.dumps(check)
    assert "/home" not in json.dumps(check)


def test_details_contain_no_file_system_paths() -> None:
    check = _calendar_check()
    rendered = json.dumps(check)

    assert "/" not in check["details"]
    assert "\\" not in check["details"]
    assert ".json" not in rendered


def test_doctor_json_includes_calendar_check(capsys: pytest.CaptureFixture) -> None:
    cli_main(["doctor", "--json"])
    payload = json.loads(capsys.readouterr().out)
    checks = payload.get("checks") or payload["data"]["checks"]

    calendar_checks = [check for check in checks if check["name"] == "calendars"]
    assert len(calendar_checks) == 1
    assert calendar_checks[0]["status"] == "PASS"
    assert calendar_checks[0]["details"] == ", ".join(_ranges())


def test_missing_calendar_does_not_change_doctor_exit_status(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    baseline = cli_main(["doctor", "--json"])
    capsys.readouterr()
    monkeypatch.delitem(calendars._REGISTRY, "bikram_sambat")

    assert cli_main(["doctor", "--json"]) == baseline
    payload = json.loads(capsys.readouterr().out)
    checks = payload.get("checks") or payload["data"]["checks"]
    check = next(check for check in checks if check["name"] == "calendars")
    assert check["status"] == "WARN"


def test_human_output_prints_calendar_line(capsys: pytest.CaptureFixture) -> None:
    cli_main(["doctor"])
    lines = capsys.readouterr().out.splitlines()

    assert f"PASS calendars: {', '.join(_ranges())}" in lines

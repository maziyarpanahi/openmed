"""Unicode data version reporting in ``openmed doctor``."""

from __future__ import annotations

import json
import unicodedata

from openmed.core import doctor


def test_check_unicode_data_reports_patched_version(monkeypatch):
    monkeypatch.setattr(unicodedata, "unidata_version", "99.0.0")

    checks: list[dict] = []
    doctor._check_unicode_data(checks)

    assert checks == [
        {
            "name": "unicode_data",
            "status": "PASS",
            "details": "Unicode 99.0.0",
            "unicode_version": "99.0.0",
        }
    ]


def test_run_diagnostics_includes_unicode_data_version(monkeypatch):
    monkeypatch.setattr(unicodedata, "unidata_version", "98.7.6")

    checks = doctor.run_diagnostics()
    unicode_check = next(check for check in checks if check["name"] == "unicode_data")

    assert unicode_check["status"] == "PASS"
    assert unicode_check["unicode_version"] == "98.7.6"
    assert "98.7.6" in unicode_check["details"]
    payload = json.loads(json.dumps({"checks": checks}))
    serialized = next(
        check for check in payload["checks"] if check["name"] == "unicode_data"
    )
    assert serialized["unicode_version"] == "98.7.6"

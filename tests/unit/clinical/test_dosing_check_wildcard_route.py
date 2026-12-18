import importlib.util
import sys
import types
from pathlib import Path


def _load_dosing_check():
    root = Path(__file__).resolve().parents[3]
    for name, rel in [
        ("openmed", "openmed"),
        ("openmed.core", "openmed/core"),
        ("openmed.clinical", "openmed/clinical"),
        ("openmed.clinical.lexicons", "openmed/clinical/lexicons"),
        ("openmed.clinical.grounding", "openmed/clinical/grounding"),
    ]:
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(root / rel)]
            sys.modules[name] = pkg

    spec = importlib.util.spec_from_file_location(
        "openmed.clinical.dosing_check",
        root / "openmed" / "clinical" / "dosing_check.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["openmed.clinical.dosing_check"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_check_dose_ranges_matches_wildcard_route_when_dose_route_is_missing():
    mod = _load_dosing_check()

    reference_ranges = [
        {"drug": "metformin", "route": "*", "low": 500, "high": 2000, "unit": "mg"},
    ]
    doses = [
        {"drug": "metformin", "value": 3000, "unit": "mg"},
        {"drug": "metformin", "value": 1000, "unit": "mg"},
    ]

    findings = mod.check_dose_ranges(doses, reference_ranges)
    assert len(findings) == 1
    assert findings[0].suggestion["kind"] == "dose_range_flag"
    assert findings[0].suggestion["status"] == "above_range"
    assert findings[0].suggestion["drug"] == "metformin"

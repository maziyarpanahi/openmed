"""Check both console formats without using identifier values."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/parity/report_validator_coverage.py"


def _run(*args):
    return subprocess.check_output(
        [sys.executable, str(SCRIPT), *args], cwd=ROOT, text=True, timeout=60
    )


def test_json_partitions_public_names():
    fixture = ROOT / "tests/fixtures/parity/identifier_validators_v1.json"
    references = {
        case["reference"]
        for case in json.loads(fixture.read_text(encoding="utf-8"))["cases"]
    }
    report = json.loads(_run("--json"))
    assert len(references) == 11
    assert set(report["with_shared_vectors"]) == references
    uncovered = set(report["uncovered"])
    assert uncovered.isdisjoint(references)
    assert len(uncovered | references) == report["total"]
    assert report["with_generator"]
    assert set(report["with_generator"]) <= uncovered | references
    for key in ("with_shared_vectors", "with_generator", "uncovered"):
        assert all(
            name.isidentifier() for value in report[key] for name in value.split(".")
        )
        assert all(".validate_" in value for value in report[key])


def test_markdown_distinguishes_reexports_from_fixture_references():
    rows = _run().splitlines()[2:]
    names = [row.split("|")[1].strip() for row in rows]
    assert len(names) == len(set(names))
    assert sum(row.split("|")[2].strip() == "yes" for row in rows) == 11
    alias = next(row for row in rows if "pii_i18n.validate_canadian_sin " in row)
    assert alias.split("|")[2].strip() == "no"
    assert (
        alias.split("|")[4].strip() == "openmed.core.anonymizer.providers.clinical_ids"
    )

"""Per-release k checks for the synthetic successive-release fixture."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from openmed.risk import kanon_report

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "risk"
    / "successive_releases_v1.jsonl"
)


def _load() -> tuple[dict, dict[str, list[dict]]]:
    rows = [
        json.loads(line)
        for line in FIXTURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meta = rows[0]
    assert meta["kind"] == "meta"
    releases: dict[str, list[dict]] = {}
    for row in rows[1:]:
        assert row["kind"] == "record"
        assert row["synthetic"] is True
        releases.setdefault(row["release"], []).append(row)
    return meta, releases


def test_fixture_is_synthetic_with_two_releases_of_20_to_40_rows() -> None:
    meta, releases = _load()

    assert meta["version"] == 1
    assert meta["synthetic"] is True
    assert sorted(releases) == ["release_1", "release_2"]
    for rows in releases.values():
        assert 20 <= len(rows) <= 40


@pytest.mark.parametrize("release", ["release_1", "release_2"])
def test_each_release_alone_meets_its_committed_k(release: str) -> None:
    meta, releases = _load()

    report = kanon_report(
        releases[release], quasi_identifiers=meta["quasi_identifiers"]
    )

    assert report["k"] == meta["expected"]["k"][release]


def _joined_classes(releases: dict[str, list[dict]], meta: dict) -> dict[str, tuple]:
    unit = meta["privacy_unit_column"]
    joined: dict[str, list] = {}
    for name in sorted(releases):
        for row in releases[name]:
            cells = tuple(row[column] for column in meta["quasi_identifiers"])
            joined.setdefault(row[unit], []).append(cells)
    return {key: tuple(cells) for key, cells in joined.items()}


def test_joined_releases_isolate_the_committed_units() -> None:
    meta, releases = _load()
    joined = _joined_classes(releases, meta)
    expected = meta["expected"]["intersection"]

    assert all(len(cells) == len(releases) for cells in joined.values())
    columns = [
        f"{name}.{column}"
        for name in sorted(releases)
        for column in meta["quasi_identifiers"]
    ]
    report = kanon_report(
        [
            dict(zip(columns, (value for cell in cells for value in cell), strict=True))
            for cells in joined.values()
        ],
        quasi_identifiers=columns,
    )
    sizes = Counter(joined.values())
    isolated = sorted(key for key, cells in joined.items() if sizes[cells] == 1)

    assert report["k"] == expected["k"]
    assert isolated == expected["isolated_privacy_unit_ids"]


def test_composition_engine_reports_the_committed_intersection() -> None:
    composition = pytest.importorskip("openmed.risk.release_composition")
    meta, releases = _load()
    unit = meta["privacy_unit_column"]

    def tables(key: Callable[[str], str]) -> list:
        return [
            composition.ReleasedTable(
                rows=[{**row, unit: key(row[unit])} for row in releases[name]],
                quasi_identifiers=meta["quasi_identifiers"],
                unit_column=unit,
            )
            for name in sorted(releases)
        ]

    def keyed(value: str) -> str:
        digest = hmac.new(b"synthetic-fixture-key", value.encode(), hashlib.sha256)
        return f"hmac-sha256:{digest.hexdigest()}"

    result = composition.assess_release_composition(tables(keyed), target_k=2)
    expected = meta["expected"]

    assert result.composed_k == expected["intersection"]["k"]
    assert result.single_release_k == tuple(
        expected["k"][name] for name in sorted(releases)
    )
    assert result.units_below_target == len(
        expected["intersection"]["isolated_privacy_unit_ids"]
    )
    assert result.drop_pairs == ((1, 2),)
    assert result.evidence.prior_release_overlap_assessed is True

    # The committed ids are readable labels, not keyed tokens, so the engine
    # refuses to link them rather than reporting a pass.
    unkeyed = composition.assess_release_composition(tables(str), target_k=2)
    assert unkeyed.reason == "missing_linking_key"
    assert unkeyed.composed_k is None

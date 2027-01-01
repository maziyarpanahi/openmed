"""Tests for the archived-report public leaderboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from openmed.__about__ import __version__
from openmed.core.model_registry import load_manifest_rows
from openmed.eval.leaderboard import (
    LeaderboardError,
    load_leaderboard_rows,
    write_leaderboard,
)
from openmed.eval.report import BenchmarkReport

ROOT = Path(__file__).resolve().parents[3]
PUBLIC_LEADERBOARD = ROOT / "docs" / "eval" / "benchmark-leaderboard"
PAGES_WORKFLOW = ROOT / ".github" / "workflows" / "pages.yml"


def _write_report(
    path: Path,
    *,
    model_name: str,
    suite: str = "privacy",
    family: str = "PII",
    leakage: float = 0.0,
    recall: float = 1.0,
    f1: float = 1.0,
    release_tag: str = "v2.0.0",
    run_date: str = "2026-07-17T12:00:00Z",
    repro_character: str = "a",
    intervals: dict[str, dict[str, float | bool]] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    intervals = intervals or {}
    span_metrics = {"f1": f1, "recall": recall}
    leakage_metrics = {"overall": leakage}
    if "leakage" in intervals:
        leakage_metrics["confidence_interval"] = intervals["leakage"]
    if "recall" in intervals:
        span_metrics["recall_confidence_interval"] = intervals["recall"]
    if "f1" in intervals:
        span_metrics["confidence_interval"] = intervals["f1"]
    BenchmarkReport(
        suite=suite,
        model_name=model_name,
        device="cpu",
        fixture_count=3,
        generated_at=run_date,
        metrics={
            "exact_span_f1": span_metrics,
            "leakage": leakage_metrics,
        },
        metadata={
            "family": family,
            "release_tag": release_tag,
            "reproducibility_hash": "sha256:" + repro_character * 64,
            "synthetic": True,
        },
    ).write_json(path)


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(item for item in directory.rglob("*") if item.is_file())
    }


def test_leaderboard_groups_overlapping_leakage_intervals(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    for name, leakage, low, high in [
        ("model-a", 0.02, 0.01, 0.03),
        ("model-b", 0.03, 0.02, 0.04),
        ("model-c", 0.20, 0.18, 0.24),
    ]:
        _write_report(
            reports / f"{name}.json",
            model_name=name,
            leakage=leakage,
            recall=0.8,
            intervals={
                "leakage": {"lower": low, "upper": high, "alpha": 0.05},
                "recall": {"lower": 0.75, "upper": 0.85, "alpha": 0.05},
            },
        )
    _write_report(
        reports / "model-d.json",
        model_name="model-d",
        leakage=0.25,
        intervals={"f1": {"lower": 0.70, "upper": 0.90}},
    )
    artifacts = write_leaderboard(reports, tmp_path / "output")
    payload = json.loads(artifacts.json_path.read_text(encoding="utf-8"))
    assert [row["rank"] for row in payload["rows"]] == [1, 1, 3, 4]
    assert [row["rank"] for row in payload["suites"][0]["families"][0]["rows"]] == [
        1,
        1,
        3,
        4,
    ]
    assert payload["rows"][0]["leakage_interval"] == {
        "lower": 0.01,
        "upper": 0.03,
        "alpha": 0.05,
    }
    assert payload["rows"][0]["recall_interval"] == {
        "lower": 0.75,
        "upper": 0.85,
        "alpha": 0.05,
    }
    assert payload["rows"][3]["recall_interval"] is None

    html = artifacts.html_path.read_text(encoding="utf-8")
    assert html.count('<td class="numeric">1</td>') == 2
    assert "1.0000%–3.0000%" in html
    assert "75.0000%–85.0000%" in html
    assert "interval not reported" in html


def test_unusable_or_different_confidence_levels_do_not_merge_ranks(
    tmp_path: Path,
) -> None:
    reports = tmp_path / "reports"
    for i, interval in enumerate(
        [
            {"lower": 0.01, "upper": 0.07, "alpha": 0.05},
            {"lower": 0.01, "upper": 0.07, "alpha": 0.10},
            {"lower": 0.04, "upper": 0.04, "degenerate": True},
            {"lower": 0.09, "upper": 0.01},
        ],
        start=2,
    ):
        _write_report(
            reports / f"model-{i}.json",
            model_name=f"model-{i}",
            leakage=i / 100,
            intervals={"leakage": interval},
        )
    artifacts = write_leaderboard(reports, tmp_path / "output")
    rows = json.loads(artifacts.json_path.read_text(encoding="utf-8"))["rows"]
    assert [row["rank"] for row in rows] == [1, 2, 3, 4]
    assert all(row["leakage_interval"] is None for row in rows[2:])


def test_renderer_sorts_leakage_first_then_recall(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _write_report(
        reports / "high-f1.json",
        model_name="high-f1",
        leakage=0.2,
        recall=0.99,
        f1=0.99,
    )
    _write_report(
        reports / "low-recall.json",
        model_name="low-recall",
        leakage=0.1,
        recall=0.8,
        f1=0.95,
        repro_character="b",
    )
    _write_report(
        reports / "high-recall.json",
        model_name="high-recall",
        leakage=0.1,
        recall=0.9,
        f1=0.4,
        repro_character="c",
    )

    rows = load_leaderboard_rows(reports)

    assert [row.model_name for row in rows] == [
        "high-recall",
        "low-recall",
        "high-f1",
    ]
    assert [(row.leakage, row.recall) for row in rows] == [
        (0.1, 0.9),
        (0.1, 0.8),
        (0.2, 0.99),
    ]


def test_renderer_ignores_non_report_json_in_mixed_archive(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _write_report(reports / "valid.report.json", model_name="valid")
    (reports / "baseline.json").write_text(
        '{"schema_version": 1, "throughput": 12.5}\n',
        encoding="utf-8",
    )

    rows = load_leaderboard_rows(reports)

    assert [row.model_name for row in rows] == ["valid"]


def test_renderer_emits_grouped_html_json_and_downloads(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _write_report(
        reports / "nested" / "privacy.json",
        model_name="privacy-model",
        suite="privacy",
        family="PII",
    )
    _write_report(
        reports / "utility.json",
        model_name="utility-model",
        suite="utility",
        family="NER",
        leakage=0.02,
        recall=0.91,
        f1=0.9,
        release_tag="v2.0.1",
        run_date="2026-07-18T08:30:00Z",
        repro_character="d",
    )

    output = tmp_path / "output"
    artifacts = write_leaderboard(reports, output)
    payload = json.loads(artifacts.json_path.read_text(encoding="utf-8"))
    rendered = artifacts.html_path.read_text(encoding="utf-8")

    assert payload["schema_version"] == 1
    assert payload["sort"] == ["leakage:asc", "recall:desc"]
    assert [suite["name"] for suite in payload["suites"]] == [
        "privacy",
        "utility",
    ]
    assert payload["rows"][0]["release_tag"] == "v2.0.0"
    assert payload["rows"][0]["run_date"] == "2026-07-17"
    assert payload["rows"][0]["reproducibility_hash"] == "sha256:" + "a" * 64
    assert 'role="tab"' in rendered
    assert 'tabindex="0"' in rendered
    assert "event.key === 'ArrowRight'" in rendered
    assert "event.key === 'Home'" in rendered
    assert 'role="search"' in rendered
    assert 'for="leaderboard-filter"' in rendered
    assert 'id="leaderboard-filter" type="search"' in rendered
    assert 'aria-controls="leaderboard-results"' in rendered
    assert 'id="leaderboard-filter-status"' in rendered
    assert 'role="status"' in rendered
    assert 'aria-live="polite"' in rendered
    assert "Showing 2 of 2 benchmark rows." in rendered
    assert 'aria-label="privacy, 1 benchmark row"' in rendered
    assert 'aria-label="utility, 1 benchmark row"' in rendered
    assert rendered.count("<tr data-leaderboard-row") == 2
    assert rendered.count("<section data-leaderboard-group") == 2
    assert "filter.addEventListener('input', applyFilter)" in rendered
    assert "row.hidden = !matches" in rendered
    assert "group.hidden = !group.querySelector" in rendered
    assert "filterRegion.hidden = false" in rendered
    assert "fetch(" not in rendered
    assert "XMLHttpRequest" not in rendered
    assert ">PII</h2>" in rendered
    assert ">NER</h2>" in rendered
    assert 'href="reports/nested/privacy.json" download' in rendered
    assert 'href="leaderboard.json" download' in rendered
    assert 'scope="col"' in rendered
    assert 'scope="row"' in rendered
    assert '<caption class="om-sr-only">' in rendered
    assert "../../stylesheets/openmed-system.css" in rendered
    assert "../../stylesheets/openmed-standalone.css" in rendered
    assert 'rel="canonical"' in rendered
    assert 'property="og:title"' in rendered
    assert 'name="twitter:card"' in rendered
    assert "<style>" not in rendered
    assert (output / "reports" / "nested" / "privacy.json").is_file()
    assert (output / "reports" / "utility.json").is_file()


def test_renderer_filter_index_is_deterministic_and_escaped(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _write_report(
        reports / "nested" / "filter.json",
        model_name='OpenMed/<script data-name="unsafe"> & model',
        suite="privacy",
        family="PII & NER",
        leakage=0.0125,
        recall=0.9875,
        f1=0.95,
    )

    artifacts = write_leaderboard(reports, tmp_path / "output")
    rendered = artifacts.html_path.read_text(encoding="utf-8")

    assert (
        'data-search="privacy PII &amp; NER '
        "OpenMed/&lt;script data-name=&quot;unsafe&quot;&gt; &amp; model cpu "
        "1.2500% 98.7500% 95.0000% v2.0.0 2026-07-17 "
        f'sha256:{"a" * 64} nested/filter.json"'
    ) in rendered
    assert 'data-search="privacy PII & NER' not in rendered
    assert '<script data-name="unsafe">' not in rendered


def test_rerendering_same_archive_is_byte_identical(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _write_report(
        reports / "z.json",
        model_name="z-model",
        leakage=0.03,
        recall=0.9,
        f1=0.88,
    )
    _write_report(
        reports / "a.json",
        model_name="a-model",
        leakage=0.01,
        recall=0.92,
        f1=0.9,
        repro_character="b",
    )
    output = tmp_path / "output"

    write_leaderboard(reports, output)
    first = _snapshot(output)
    write_leaderboard(reports, output)
    second = _snapshot(output)

    assert first == second


def test_manifest_and_release_fallback_stamp_legacy_report(tmp_path: Path) -> None:
    report_path = tmp_path / "reports" / "legacy.json"
    report_path.parent.mkdir()
    BenchmarkReport(
        suite="privacy",
        model_name="OpenMed/legacy",
        device="cpu",
        fixture_count=1,
        generated_at="2026-07-17T01:02:03Z",
        metrics={
            "exact_span_f1": {"f1": 0.9, "recall": 0.92},
            "leakage": {"overall": 0.01},
        },
        metadata={"synthetic": True},
    ).write_json(report_path)
    manifest = [
        {
            "repo_id": "OpenMed/legacy",
            "family": "PII",
            "reproducibility_hash": "sha256:" + "e" * 64,
        }
    ]

    rows = load_leaderboard_rows(
        report_path.parent,
        manifest_rows=manifest,
        release_tag="v2.0.0",
    )

    assert rows[0].model_family == "PII"
    assert rows[0].release_tag == "v2.0.0"
    assert rows[0].run_date == "2026-07-17"
    assert rows[0].reproducibility_hash == "sha256:" + "e" * 64


def test_renderer_fails_closed_when_ranking_evidence_is_missing(
    tmp_path: Path,
) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    BenchmarkReport(
        suite="privacy",
        model_name="incomplete",
        device="cpu",
        fixture_count=1,
        generated_at="2026-07-17T00:00:00Z",
        metrics={"exact_span_f1": {"f1": 0.9, "recall": 0.9}},
        metadata={
            "family": "PII",
            "release_tag": "v2.0.0",
            "reproducibility_hash": "sha256:" + "a" * 64,
            "synthetic": True,
        },
    ).write_json(reports / "incomplete.json")

    with pytest.raises(LeaderboardError, match="missing leakage"):
        load_leaderboard_rows(reports)


def test_renderer_rejects_report_without_explicit_synthetic_provenance(
    tmp_path: Path,
) -> None:
    reports = tmp_path / "reports"
    _write_report(reports / "unmarked.json", model_name="unmarked")
    payload = json.loads((reports / "unmarked.json").read_text(encoding="utf-8"))
    del payload["metadata"]["synthetic"]
    (reports / "unmarked.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(LeaderboardError, match="explicitly marked as synthetic"):
        load_leaderboard_rows(reports)


def test_renderer_rejects_invalid_run_dates(subtests, tmp_path) -> None:
    case_root = tmp_path
    for run_date in ["2026-07-17 trailing text", "2026-13-01", 20260717]:
        with subtests.test(run_date=run_date):
            tmp_path = case_root / str(len(list(case_root.iterdir())))
            tmp_path.mkdir()
            reports = tmp_path / "reports"
            _write_report(reports / "invalid-date.json", model_name="invalid-date")
            payload = json.loads(
                (reports / "invalid-date.json").read_text(encoding="utf-8")
            )
            payload["generated_at"] = run_date
            (reports / "invalid-date.json").write_text(
                json.dumps(payload),
                encoding="utf-8",
            )

            with pytest.raises(LeaderboardError, match="generated_at|run date"):
                load_leaderboard_rows(reports)


def test_renderer_escapes_report_metadata_in_html(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    _write_report(
        reports / "unsafe.json",
        model_name="<script>alert(1)</script>",
        family="PII & NER",
    )

    artifacts = write_leaderboard(reports, tmp_path / "output")
    rendered = artifacts.html_path.read_text(encoding="utf-8")

    assert "<script>alert(1)</script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "PII &amp; NER" in rendered


def test_committed_public_leaderboard_does_not_drift(tmp_path: Path) -> None:
    generated = tmp_path / "generated"
    write_leaderboard(
        ROOT / "docs" / "benchmarks",
        generated,
        manifest_rows=load_manifest_rows(ROOT / "models.jsonl"),
        release_tag=f"v{__version__}",
    )

    assert _snapshot(generated) == _snapshot(PUBLIC_LEADERBOARD)


def test_pages_workflow_builds_prs_and_deploys_only_master() -> None:
    workflow_text = PAGES_WORKFLOW.read_text(encoding="utf-8")
    workflow = yaml.load(
        workflow_text,
        Loader=yaml.BaseLoader,
    )
    push = workflow["on"]["push"]
    pull_request = workflow["on"]["pull_request"]
    build = workflow["jobs"]["build"]
    deploy = workflow["jobs"]["deploy"]
    stage_step = next(
        step
        for step in build["steps"]
        if step.get("name") == "Stage and verify the exact Pages artifact"
    )

    assert push["branches"] == ["master"]
    assert "tags" not in push
    assert pull_request["branches"] == ["master", "release/v*"]
    assert "docs/**" in pull_request["paths"]
    assert 'tags: ["v*"]' not in workflow_text
    assert (
        "github.event.pull_request.number || 'deploy'"
        in workflow["concurrency"]["group"]
    )
    assert deploy["needs"] == "build"
    assert deploy["if"] == "github.event_name != 'pull_request'"
    assert "scripts/docs/stage_pages.py" in stage_step["run"]
    assert '--release-tag "$GITHUB_REF_NAME"' in stage_step["run"]


def test_credentialed_table_verifies_before_writing(tmp_path, monkeypatch):
    from openmed.core.portable_bundle import ed25519_public_key
    from openmed.eval.g1a_certification import certify_g1a
    from openmed.eval.report import write_leaderboard as write_markdown

    directory = tmp_path / "credentialed"
    directory.mkdir()
    key = bytes(range(32))
    trusted = tmp_path / "key"
    trusted.write_bytes(ed25519_public_key(key))
    monkeypatch.setenv("OPENMED_G1A_PUBLIC_KEY_FILE", str(trusted))
    aggregate = {
        "model_id": "example/test",
        "year": 2014,
        "corpus": "synthetic",
        "revision_digest": "1" * 64,
        "dataset_digest": "2" * 64,
        "minimum_gold_spans": 5,
        "by_label": {
            "PERSON": {
                "status": "reported",
                "tp": 999,
                "fp": 0,
                "precision": {"rate": 1},
                "fn": 1,
                "recall": {"rate": 0.999},
            },
            "SSN": {"status": "suppressed"},
        },
    }
    report = certify_g1a(aggregate, model_id="example/test", private_key=key)
    source = directory / "review.json"
    source.write_text(json.dumps(report))
    output = write_markdown(tmp_path, manifest_rows=[])
    original = output.read_text()
    assert "`example/test` | synthetic | 2014 | 99.900000% | NOT_CERTIFIED" in original
    assert "Not assessed" in original and "SSN" in original
    assert "Clinical validation is outside this scope." in original
    assert write_markdown(tmp_path, manifest_rows=[]).read_text() == original
    for invalid in (report["certification"], {**report, "signature": "0" * 128}):
        source.write_text(json.dumps(invalid))
        with pytest.raises(LeaderboardError):
            write_markdown(tmp_path, manifest_rows=[])
        assert output.read_text() == original

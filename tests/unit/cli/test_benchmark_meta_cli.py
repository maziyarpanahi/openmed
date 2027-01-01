"""Offline, content-free suite inspection and aggregate report comparison."""

from __future__ import annotations

import json
import socket

import pytest

from openmed.cli import main_module
from openmed.eval.report import BenchmarkReport
from openmed.eval.suites import DEFAULT_SUITES, REGISTERED_EVAL_SUITES, suite_metadata


def test_list_all_suites_offline(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("suite inspection must not open network connections")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    assert main_module.main(["benchmark", "list-suites", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["data"]["suites"]
    assert [r["suite"] for r in rows] == list(REGISTERED_EVAL_SUITES)
    assert all(r["task"] and r["license"] and r["access"] for r in rows)
    for row in rows:
        assert "fixture_path" not in json.dumps(row)
    by_name = {r["suite"]: r for r in rows}
    assert by_name["n2c2"]["access"] == "local-dua-required"
    assert by_name["i2b2"]["access"] == "local-dua-required"
    assert by_name["golden"]["access"] == "public-synthetic"


def list_suites(capsys, *options):
    assert main_module.main(["benchmark", "list-suites", *options, "--json"]) == 0
    return json.loads(capsys.readouterr().out)["data"]


def test_list_suites_without_filters_is_unchanged(capsys):
    data = list_suites(capsys)
    assert [r["suite"] for r in data["suites"]] == list(REGISTERED_EVAL_SUITES)
    assert data["count"] == len(REGISTERED_EVAL_SUITES)
    assert data["filters"] == {}


@pytest.mark.parametrize(
    "access",
    ["public-synthetic", "local-dua-required", "user-supplied", "public-sample"],
)
def test_list_suites_filters_by_access(access, capsys):
    every_row = list_suites(capsys)["suites"]
    data = list_suites(capsys, "--access", access)
    assert data["suites"]
    assert data["suites"] == [r for r in every_row if r["access"].startswith(access)]
    assert data["count"] == len(data["suites"])
    assert data["filters"] == {"access": access}


def test_list_suites_filters_by_exact_task(capsys):
    every_row = list_suites(capsys)["suites"]
    data = list_suites(capsys, "--task", "clinical_ner")
    assert data["suites"]
    assert data["suites"] == [r for r in every_row if r["task"] == "clinical_ner"]
    assert data["count"] == len(data["suites"])
    assert data["filters"] == {"task": "clinical_ner"}


def test_list_suites_combines_filters(capsys):
    access = ["--access", "public-synthetic"]
    task = ["--task", "clinical_deidentification"]
    by_access = list_suites(capsys, *access)
    by_task = list_suites(capsys, *task)
    both = list_suites(capsys, *access, *task)
    assert both["suites"] == [r for r in by_access["suites"] if r in by_task["suites"]]
    assert 0 < both["count"] < min(by_access["count"], by_task["count"])
    assert both["filters"] == {**by_access["filters"], **by_task["filters"]}


@pytest.mark.parametrize("task", ["", "clinical_deid", "no-such-task"])
def test_list_suites_without_match_is_empty_success(task, capsys):
    data = list_suites(capsys, "--task", task)
    assert data == {"suites": [], "count": 0, "filters": {"task": task}}
    assert main_module.main(["benchmark", "list-suites", "--task", task]) == 0
    assert capsys.readouterr().out == "No suites match the given filters.\n"


def test_list_suites_rejects_unknown_access(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main_module.main(["benchmark", "list-suites", "--access", "unknown"])
    assert exc_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--access", "public-synthetic"],
        ["--task", "clinical_ner"],
        ["--access", "public-synthetic", "--task", "clinical_deidentification"],
    ],
    ids=["unfiltered", "access", "task", "access-and-task"],
)
def test_list_suites_human_output_matches_json(options, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("suite inspection must not open network connections")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    expected = [r["suite"] for r in list_suites(capsys, *options)["suites"]]
    assert expected
    assert main_module.main(["benchmark", "list-suites", *options]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(" | ")[0] for line in lines] == expected


def test_list_suites_combined_filters_without_match(capsys):
    options = ["--access", "public-synthetic", "--task", "no-such-task"]
    data = list_suites(capsys, *options)
    assert data["suites"] == []
    assert data["count"] == 0
    assert main_module.main(["benchmark", "list-suites", *options]) == 0
    assert capsys.readouterr().out == "No suites match the given filters.\n"
    options = ["--access", "public-synthetic", "--task", "clinical_deidentification"]
    expected = [r["suite"] for r in list_suites(capsys, *options)["suites"]]
    assert main_module.main(["benchmark", "list-suites", *options]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(" | ")[0] for line in lines] == expected


def test_default_suite_task_is_explicit(subtests):
    for suite in DEFAULT_SUITES:
        with subtests.test(suite=suite):
            assert suite_metadata(suite)["task"] not in (None, "", "unknown")


def test_describe_n2c2_retains_current_adapter_map(capsys):
    assert main_module.main(["benchmark", "describe", "n2c2", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)["data"]
    assert row["task"] == "clinical_deidentification"
    assert row["categories"]["label_mapping"]["MEDICALRECORD"] == "ID_NUM"
    assert "DUA" in row["license"]["license_id"]
    assert "credentialed" in row["requirements"]["access"]


def test_unknown_suite_does_not_echo_private_input(capsys):
    assert main_module.main(["benchmark", "describe", "CaseySecret", "--json"]) == 2
    output = capsys.readouterr().out
    assert "CaseySecret" not in output
    assert json.loads(output)["error"]["code"] == "invalid_suite"


def write_report(path, metrics, *, suite="golden", count=2):
    return BenchmarkReport(
        suite=suite,
        model_name="CaseySecret",
        device="private-host",
        fixture_count=count,
        metrics=metrics,
        metadata={"raw_note": "CaseySecret"},
    ).write_json(path)


def test_compare_deltas_and_regression(tmp_path, capsys):
    a = write_report(
        tmp_path / "a.json",
        {"leakage": {"overall": 0.0}, "exact_span_f1": {"recall": 0.9, "f1": 0.8}},
    )
    b = write_report(
        tmp_path / "b.json",
        {"leakage": {"overall": 0.1}, "exact_span_f1": {"recall": 1.0, "f1": 0.7}},
    )
    assert main_module.main(["benchmark", "compare", str(a), str(b), "--json"]) == 0
    output = capsys.readouterr().out
    assert "CaseySecret" not in output and "private-host" not in output
    result = json.loads(output)["data"]
    assert result["verdict"] == "regression"
    assert result["regression_count"] == 2
    metrics = {r["metric"]: r for r in result["metrics"]}
    assert metrics["leakage.overall"]["delta"] == pytest.approx(0.1)
    assert metrics["exact_span_f1.recall"]["status"] == "improved"
    assert metrics["exact_span_f1.f1"]["delta"] == pytest.approx(-0.1)
    assert (
        main_module.main(
            ["benchmark", "compare", str(a), str(b), "--fail-on-regression"]
        )
        == 1
    )
    assert "Verdict: regression" in capsys.readouterr().out


def test_missing_evidence_is_not_zero_or_green(tmp_path, capsys):
    a = write_report(tmp_path / "a.json", {"recall": 1.0, "f1": 1.0})
    b = write_report(tmp_path / "b.json", {"f1": 1.0})
    assert (
        main_module.main(
            ["benchmark", "compare", str(a), str(b), "--json", "--fail-on-regression"]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)["data"]
    assert result["verdict"] == "incomplete"
    row = next(row for row in result["metrics"] if row["metric"] == "recall")
    assert row["candidate"] is None and row["delta"] is None


def test_equal_report_deterministic(tmp_path, capsys):
    a = write_report(tmp_path / "a.json", {"recall": 1.0, "f1": 1.0, "leakage": 0.0})
    args = ["benchmark", "compare", str(a), str(a), "--json", "--fail-on-regression"]
    assert main_module.main(args) == 0
    first = capsys.readouterr().out
    assert main_module.main(args) == 0
    assert capsys.readouterr().out == first
    assert json.loads(first)["data"]["verdict"] == "no-regression"


def test_invalid_metric_fails_safely(subtests, tmp_path, capsys):
    case_root = tmp_path
    for value in [True, "CaseySecret", None, -0.1, 1.1, float("nan"), float("inf")]:
        with subtests.test(value=value):
            tmp_path = case_root / str(len(list(case_root.iterdir())))
            tmp_path.mkdir()
            capsys.readouterr()
            a = write_report(tmp_path / "a.json", {"f1": value})
            assert (
                main_module.main(["benchmark", "compare", str(a), str(a), "--json"])
                == 2
            )
            output = capsys.readouterr().out
            assert "CaseySecret" not in output
            assert json.loads(output)["error"]["code"] == "invalid_reports"


def test_mismatched_or_empty_reports_rejected(subtests, tmp_path, capsys):
    case_root = tmp_path
    for suite, count in [("shield", 2), ("golden", 3), ("golden", 0)]:
        with subtests.test(suite=suite, count=count):
            tmp_path = case_root / str(len(list(case_root.iterdir())))
            tmp_path.mkdir()
            capsys.readouterr()
            a = write_report(tmp_path / "a.json", {"f1": 1.0})
            b = write_report(tmp_path / "b.json", {"f1": 1.0}, suite=suite, count=count)
            assert (
                main_module.main(["benchmark", "compare", str(a), str(b), "--json"])
                == 2
            )
            assert not json.loads(capsys.readouterr().out)["ok"]


@pytest.mark.parametrize(
    "data",
    ["{CaseySecret", "[]", "{}", '{"metrics": 1}', "x" * (8 * 1024**2 + 1)],
    ids=["invalid-json", "wrong-root", "empty-object", "invalid-metrics", "oversized"],
)
def test_malformed_or_oversized_file_rejected(data, tmp_path, capsys, request):
    # Pytest exports node IDs in PYTEST_CURRENT_TEST. Keep payloads out of
    # identifiers so the 8 MiB case fits Windows' environment-variable limit.
    assert len(request.node.nodeid) < 256
    path = tmp_path / "CaseySecret.json"
    path.write_text(data)
    assert (
        main_module.main(["benchmark", "compare", str(path), str(path), "--json"]) == 2
    )
    assert "CaseySecret" not in capsys.readouterr().out

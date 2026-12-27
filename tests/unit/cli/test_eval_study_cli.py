"""Offline tests for ``openmed eval study`` using injected synthetic runners."""

from __future__ import annotations

import importlib
import json
import shutil
from pathlib import Path

import pytest

from openmed.cli import eval_study
from openmed.clinical.validation import StudyConfig, run_validation_study
from openmed.clinical.validation.study import _DEFAULT_SIGNING_KEY
from openmed.core.offline import HF_OFFLINE_ENV_VARS

cli_main = importlib.import_module("openmed.cli.main")

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "tests" / "fixtures" / "clinical" / "validation_sample.jsonl"
SECRET = "RUNNER-SECRET-PATIENT"
# Synthetic identifiers from the sample that must never reach CLI output.
PHI_TOKENS = ("Alice Morgan", "Robert Chen", "4471203", "555-0142", "2021-03-14")


def _perfect_runner(fixture, model_name, device):
    return [
        {
            "start": span.start,
            "end": span.end,
            "label": span.label,
            "text": fixture.text[span.start : span.end],
        }
        for span in fixture.gold_spans
    ]


def _leaky_runner(fixture, model_name, device):
    """Miss every PHONE span, which breaks the primary recall criterion."""

    return [
        span
        for span in _perfect_runner(fixture, model_name, device)
        if span["label"] != "PHONE"
    ]


class _Recorder:
    def __init__(self, runner):
        self.runner = runner
        self.calls = 0

    def __call__(self, fixture, model_name, device):
        self.calls += 1
        return self.runner(fixture, model_name, device)


@pytest.fixture(autouse=True)
def _restore_hf_offline_flags(monkeypatch):
    # The command sets process-wide Hub offline flags; restore them per test.
    for name in HF_OFFLINE_ENV_VARS:
        monkeypatch.setenv(name, "0")


def _config_payload(**overrides):
    payload = {
        "dataset_path": str(SAMPLE),
        "model_name": "synthetic-model",
        "dataset_id": "synthetic-clinical-validation-sample",
        "data_revision": "git:testrev",
        "study_id": "cli-study",
    }
    payload.update(overrides)
    return payload


def _write_config(tmp_path, payload=None, *, raw=None):
    path = tmp_path / "study.json"
    path.write_text(
        raw if raw is not None else json.dumps(payload or _config_payload()),
        encoding="utf-8",
    )
    return path


def _run(monkeypatch, tmp_path, runner, *extra, config=None):
    config_path = config if config is not None else _write_config(tmp_path)
    monkeypatch.setattr(eval_study, "default_runner", lambda: runner)
    output = tmp_path / "out" / "report.json"
    argv = [
        "eval",
        "study",
        "--config",
        str(config_path),
        "--output",
        str(output),
        *extra,
    ]
    return cli_main.main(argv), output


def _assert_private(captured, tmp_path):
    combined = captured.out + captured.err
    assert str(tmp_path) not in combined
    assert str(ROOT) not in combined
    assert SECRET not in combined
    for token in PHI_TOKENS:
        assert token not in combined


def _expected_report(runner, key):
    config = StudyConfig.from_mapping(_config_payload())
    return run_validation_study(config, runner=runner, signing_key=key)


def test_accepted_study_writes_report_signed_with_caller_key(
    monkeypatch, tmp_path, capsys
):
    key_file = tmp_path / "signing.key"
    key_file.write_bytes(b"synthetic-study-key\n")

    code, output = _run(
        monkeypatch,
        tmp_path,
        _perfect_runner,
        "--signing-key-file",
        str(key_file),
        "--json",
    )

    assert code == 0
    expected = _expected_report(_perfect_runner, b"synthetic-study-key")
    assert expected.verify(b"synthetic-study-key")
    assert output.read_text(encoding="utf-8") == expected.to_json() + "\n"
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["accepted"] is True
    assert report["signature"]["algorithm"] == "HMAC-SHA256"

    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert envelope["ok"] is True
    assert envelope["command"] == "eval study"
    assert envelope["outcome"] == "completed"
    data = envelope["data"]
    assert data["accepted"] is True
    assert data["signing_key"] == "caller"
    assert data["output_written"] is True
    assert data["fixture_count"] == 8
    assert data["repro_hash"] == report["repro_hash"]
    assert data["signature"] == {
        "algorithm": "HMAC-SHA256",
        "key_id": "clinical-validation",
    }
    _assert_private(captured, tmp_path)


def test_default_key_signs_report_and_human_output_says_so(
    monkeypatch, tmp_path, capsys
):
    code, output = _run(monkeypatch, tmp_path, _perfect_runner)

    assert code == 0
    expected = _expected_report(_perfect_runner, None)
    assert expected.verify(_DEFAULT_SIGNING_KEY)
    assert output.read_text(encoding="utf-8") == expected.to_json() + "\n"
    captured = capsys.readouterr()
    assert "'cli-study': accepted (8 fixtures)" in captured.out
    assert "built-in local key" in captured.out
    assert "not a medical device" in captured.out
    _assert_private(captured, tmp_path)


def test_injected_runner_through_run_from_args(tmp_path, capsys):
    config = _write_config(tmp_path)
    output = tmp_path / "report.json"
    args = cli_main.build_parser().parse_args(
        ["eval", "study", "--config", str(config), "--output", str(output)]
    )
    runner = _Recorder(_perfect_runner)

    assert eval_study.run_from_args(args, runner=runner) == 0
    assert runner.calls == 8
    assert json.loads(output.read_text(encoding="utf-8"))["accepted"] is True


@pytest.mark.parametrize("json_flag", [True, False])
def test_not_accepted_study_exits_1_and_still_writes_report(
    monkeypatch, tmp_path, capsys, json_flag
):
    extra = ("--json",) if json_flag else ()
    code, output = _run(monkeypatch, tmp_path, _leaky_runner, *extra)

    assert code == 1
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["accepted"] is False
    assert _expected_report(_leaky_runner, None).verify(_DEFAULT_SIGNING_KEY)
    captured = capsys.readouterr()
    if json_flag:
        envelope = json.loads(captured.out)
        assert envelope["ok"] is True
        assert envelope["outcome"] == "check_failed"
        assert envelope["data"]["accepted"] is False
        failed = {
            result["metric"]
            for result in envelope["data"]["acceptance"]
            if result["primary"] and not result["passed"]
        }
        assert failed == {"leakage_rate", "recall"}
    else:
        assert "not accepted" in captured.out
        assert "Failed primary criteria: leakage_rate, recall." in captured.out
    _assert_private(captured, tmp_path)


@pytest.mark.parametrize(
    "raw",
    [
        "{not json",
        "[]",
        json.dumps({"model_name": "m"}),
        json.dumps(_config_payload(dataset_id="")),
        json.dumps(_config_payload(subgroup_axes="group")),
        json.dumps(_config_payload(subgroup_axes=["group", 3])),
        json.dumps(_config_payload(threshold_overrides=[0.5])),
        json.dumps(_config_payload(threshold_overrides={"accuracy": 0.5})),
        json.dumps(_config_payload(threshold_overrides={"recall": "0.5"})),
        json.dumps(_config_payload(threshold_overrides={"recall": True})),
        json.dumps(_config_payload(threshold_overrides={"recall": {"treshold": 0.5}})),
        json.dumps(
            _config_payload(threshold_overrides={"recall": {"direction": "around"}})
        ),
        json.dumps(
            _config_payload(threshold_overrides={"recall": {"primary": "false"}})
        ),
        json.dumps(_config_payload())[:-1]
        + ', "threshold_overrides": {"recall": NaN}}',
        json.dumps(_config_payload())[:-1]
        + ', "threshold_overrides": {"recall": 1e999}}',
    ],
    ids=[
        "not-json",
        "not-object",
        "missing-fields",
        "empty-required-field",
        "axes-string",
        "axes-non-string",
        "overrides-list",
        "unknown-metric",
        "threshold-string",
        "threshold-bool",
        "unknown-override-field",
        "bad-direction",
        "primary-string",
        "nan-literal",
        "infinite-threshold",
    ],
)
def test_invalid_config_exits_2_with_stable_code(monkeypatch, tmp_path, capsys, raw):
    runner = _Recorder(_perfect_runner)
    config = _write_config(tmp_path, raw=raw)

    code, output = _run(monkeypatch, tmp_path, runner, "--json", config=config)

    assert code == 2
    assert runner.calls == 0
    assert not output.exists()
    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "invalid_study_config"
    _assert_private(captured, tmp_path)


def test_missing_required_fields_are_named_without_values(
    monkeypatch, tmp_path, capsys
):
    config = _write_config(tmp_path, {"dataset_path": SECRET, "model_name": SECRET})

    code, _ = _run(monkeypatch, tmp_path, _perfect_runner, "--json", config=config)

    assert code == 2
    message = json.loads(capsys.readouterr().out)["error"]["message"]
    assert message == (
        "Study config is missing required fields: dataset_id, data_revision."
    )


def test_missing_config_file_exits_2(monkeypatch, tmp_path, capsys):
    config = tmp_path / "absent.json"

    code, output = _run(monkeypatch, tmp_path, _perfect_runner, "--json", config=config)

    assert code == 2
    assert not output.exists()
    captured = capsys.readouterr()
    assert json.loads(captured.out)["error"]["code"] == "study_config_missing"
    _assert_private(captured, tmp_path)


@pytest.mark.parametrize(
    "dataset,error_code",
    [
        (None, "study_dataset_missing"),
        ('{"kind": "meta"}\n', "invalid_study_dataset"),
        ("not json\n", "invalid_study_dataset"),
        ("[1, 2]\n", "invalid_study_dataset"),
    ],
    ids=["missing", "only-meta-row", "not-json", "row-not-object"],
)
def test_unusable_dataset_exits_2(monkeypatch, tmp_path, capsys, dataset, error_code):
    dataset_path = tmp_path / "labeled.jsonl"
    if dataset is not None:
        dataset_path.write_text(dataset, encoding="utf-8")
    config = _write_config(tmp_path, _config_payload(dataset_path=str(dataset_path)))
    runner = _Recorder(_perfect_runner)

    code, output = _run(monkeypatch, tmp_path, runner, "--json", config=config)

    assert code == 2
    assert runner.calls == 0
    assert not output.exists()
    captured = capsys.readouterr()
    assert json.loads(captured.out)["error"]["code"] == error_code
    _assert_private(captured, tmp_path)


def test_relative_dataset_path_resolves_against_config_directory(
    monkeypatch, tmp_path, capsys
):
    study_dir = tmp_path / "study"
    study_dir.mkdir()
    shutil.copy(SAMPLE, study_dir / "labeled.jsonl")
    config = study_dir / "study.json"
    config.write_text(
        json.dumps(_config_payload(dataset_path="labeled.jsonl")), encoding="utf-8"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    code, output = _run(monkeypatch, tmp_path, _perfect_runner, config=config)

    assert code == 0
    assert json.loads(output.read_text(encoding="utf-8"))["accepted"] is True


@pytest.mark.parametrize(
    "content,error_code",
    [
        (None, "signing_key_unreadable"),
        (b"\n", "invalid_signing_key"),
        (b"k" * 4097, "invalid_signing_key"),
    ],
    ids=["missing", "empty", "too-large"],
)
def test_unusable_signing_key_exits_2(
    monkeypatch, tmp_path, capsys, content, error_code
):
    key_file = tmp_path / "signing.key"
    if content is not None:
        key_file.write_bytes(content)
    runner = _Recorder(_perfect_runner)

    code, output = _run(
        monkeypatch,
        tmp_path,
        runner,
        "--signing-key-file",
        str(key_file),
        "--json",
    )

    assert code == 2
    assert runner.calls == 0
    assert not output.exists()
    captured = capsys.readouterr()
    assert json.loads(captured.out)["error"]["code"] == error_code
    _assert_private(captured, tmp_path)


def test_runner_failure_is_a_content_free_study_failure(monkeypatch, tmp_path, capsys):
    def failing_runner(fixture, model_name, device):
        raise RuntimeError(f"{SECRET} {fixture.text}")

    code, output = _run(monkeypatch, tmp_path, failing_runner, "--json")

    assert code == 1
    assert not output.exists()
    captured = capsys.readouterr()
    error = json.loads(captured.out)["error"]
    assert error == {
        "code": "study_failed",
        "message": "Validation study could not complete.",
    }
    _assert_private(captured, tmp_path)


def test_runner_network_access_is_blocked(monkeypatch, tmp_path, capsys):
    import socket

    def connecting_runner(fixture, model_name, device):
        socket.create_connection(("example.invalid", 443))
        return []

    code, output = _run(monkeypatch, tmp_path, connecting_runner, "--json")

    assert code == 1
    assert not output.exists()
    captured = capsys.readouterr()
    assert json.loads(captured.out)["error"]["code"] == "offline_unavailable"
    assert "example.invalid" not in captured.out + captured.err


def test_unwritable_output_exits_1(monkeypatch, tmp_path, capsys):
    blocker = tmp_path / "out"
    blocker.write_text("not a directory", encoding="utf-8")

    code, _ = _run(monkeypatch, tmp_path, _perfect_runner, "--json")

    assert code == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["error"]["code"] == "output_unwritable"
    _assert_private(captured, tmp_path)

"""Offline regression gate for the CLI machine-readable contract."""

from __future__ import annotations

import argparse
import json
import re
import socket
from datetime import datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path

import pytest

from openmed.cli import main as cli_main
from openmed.cli import main_module
from openmed.cli.contract import (
    CONTRACT_FIXTURES,
    OFFLINE_ERROR_CODE,
    OFFLINE_ERROR_MESSAGE,
    PRIVACY_POLICY_ERROR_CODE,
    PRIVACY_POLICY_ERROR_MESSAGE,
    PRIVATE_LEARNING_COMMAND_PATHS,
    PRIVATE_LEARNING_COMMAND_REGISTRARS,
    PRIVATE_LEARNING_CONTRACT_FIXTURES,
    SUCCESS_FIXTURE,
    VALIDATION_ERROR_CODE,
    VALIDATION_ERROR_MESSAGE,
    CliContractFixture,
    render_contract_fixture,
)
from openmed.core.offline import OfflineModeError


def test_contract_fixture_set_covers_required_outcomes() -> None:
    assert [fixture.name for fixture in CONTRACT_FIXTURES] == [
        "success",
        "validation",
        "offline",
        "privacy_policy",
        "brief_needs_review",
        "brief_refused",
        "brief_failed",
        "doctor_check_failed",
        "fhir_check_failed",
        "training_round_plan_completed",
        "training_round_plan_check_failed",
        "training_round_inspect_completed",
        "training_round_run_client_completed",
        "training_round_run_client_interrupted",
        "training_round_advance_completed",
        "training_round_hold_completed",
        "training_round_abort_completed",
        "training_round_evidence_completed",
        "federated_input_unreadable",
        "federated_lifecycle_invalid",
        "federated_schedule_invalid",
        "federated_update_policy_invalid",
        "federated_update_invalid",
        "federated_timestamp_invalid",
        "federated_status_invalid",
        "federated_approval_required",
        "federated_approval_mismatch",
        "federated_round_terminal",
        "federated_transition_invalid",
        "federated_promotion_unavailable",
        "federated_phase_mismatch",
        "federated_manifest_stale",
        "federated_adapter_unavailable",
        "federated_budget_exhausted",
        "federated_client_unavailable",
        "federated_coordinator_unavailable",
        "federated_evidence_unavailable",
        "federated_service_failed",
        "federated_service_result_invalid",
        "federated_output_exists",
        "federated_output_unwritable",
    ]


@pytest.mark.parametrize(
    "fixture",
    CONTRACT_FIXTURES,
    ids=lambda fixture: fixture.name,
)
def test_contract_fixture_has_stable_envelope_and_exit_code(fixture) -> None:
    result = render_contract_fixture(fixture)

    assert result.exit_code == fixture.expected_exit_code
    assert result.payload == fixture.expected_payload
    assert set(result.payload) - {"outcome"} == {"ok", "command", "data"} or set(
        result.payload
    ) - {"outcome"} == {
        "ok",
        "command",
        "error",
    }

    if fixture.data is not None:
        assert result.payload["ok"] is True
        if fixture.name == "success":
            assert set(result.payload["data"]) == {"count", "models"}
    else:
        assert result.payload["ok"] is False
        assert set(result.payload["error"]) == {"code", "message"}


def test_negative_completed_outcomes_and_legacy_shape_are_pinned():
    results = {
        fixture.name: render_contract_fixture(fixture) for fixture in CONTRACT_FIXTURES
    }
    assert "outcome" not in results["success"].payload
    for name, code, outcome, ok in (
        ("brief_needs_review", 0, "completed", True),
        ("brief_refused", 1, "refused", True),
        ("brief_failed", 1, "failed", False),
        ("doctor_check_failed", 1, "check_failed", True),
        ("fhir_check_failed", 1, "check_failed", True),
    ):
        assert results[name].exit_code == code
        assert results[name].payload["outcome"] == outcome
        assert results[name].payload["ok"] is ok


@pytest.mark.parametrize("status", ["needs_review", "refused", "failed"])
def test_real_brief_handler_matches_outcome_fixture(
    monkeypatch, tmp_path, capsys, status
):
    from openmed.cli import brief

    fixture_name = {
        "needs_review": "brief_needs_review",
        "refused": "brief_refused",
        "failed": "brief_failed",
    }[status]
    fixture = next(item for item in CONTRACT_FIXTURES if item.name == fixture_name)

    def response(*args, **kwargs):
        if status == "failed":
            raise RuntimeError("SYNTHETIC_PRIVATE_EXCEPTION")
        return {**fixture.data, "summary": ""}

    monkeypatch.setattr(brief, "brief_response", response)
    source = tmp_path / "source.txt"
    source.write_text("Synthetic note", encoding="utf-8")
    code = cli_main(
        [
            "brief",
            str(source),
            "--model",
            "extractive",
            "--summary-output",
            str(tmp_path / "summary.txt"),
            "--review-output",
            str(tmp_path / "review.json"),
            "--json",
        ]
    )
    stdout = capsys.readouterr().out
    assert code == fixture.expected_exit_code
    assert json.loads(stdout) == fixture.expected_payload
    assert "SYNTHETIC_PRIVATE_EXCEPTION" not in stdout


def test_doctor_envelope_matches_exit_status(subtests, capsys):
    for failed in [False, True]:
        with subtests.test(failed=failed):
            capsys.readouterr()
            with pytest.MonkeyPatch.context() as monkeypatch:
                import openmed.core.doctor as doctor

                monkeypatch.setattr(
                    doctor,
                    "run_diagnostics",
                    lambda: [
                        {
                            "name": "synthetic_check",
                            "status": "FAIL" if failed else "PASS",
                            "details": "synthetic",
                        }
                    ],
                )
                assert cli_main(["doctor", "--json"]) == int(failed)
                assert json.loads(capsys.readouterr().out)["outcome"] == (
                    "check_failed" if failed else "completed"
                )


def test_fhir_envelope_matches_exit_status(subtests, capsys, tmp_path):
    case_root = tmp_path
    for failed in [False, True]:
        with subtests.test(failed=failed):
            tmp_path = case_root / str(len(list(case_root.iterdir())))
            tmp_path.mkdir()
            capsys.readouterr()
            with pytest.MonkeyPatch.context() as monkeypatch:
                from openmed.clinical.exporters import fhir

                monkeypatch.setattr(
                    fhir,
                    "validate_exchange",
                    lambda *args, **kwargs: {
                        "resourceType": "OperationOutcome",
                        "issue": [{"severity": "error"}] if failed else [],
                    },
                )
                source = tmp_path / "synthetic.json"
                source.write_text("{}", encoding="utf-8")
                assert cli_main(
                    ["fhir", "validate", "--input", str(source), "--json"]
                ) == int(failed)
                assert json.loads(capsys.readouterr().out)["outcome"] == (
                    "check_failed" if failed else "completed"
                )


def test_failure_categories_and_exit_codes_are_pinned() -> None:
    results = {
        fixture.name: render_contract_fixture(fixture) for fixture in CONTRACT_FIXTURES
    }

    assert results["validation"].exit_code == 2
    assert results["validation"].payload["error"]["code"] == VALIDATION_ERROR_CODE
    assert results["offline"].exit_code == 1
    assert results["offline"].payload["error"]["code"] == OFFLINE_ERROR_CODE
    assert results["privacy_policy"].exit_code == 1
    assert (
        results["privacy_policy"].payload["error"]["code"] == PRIVACY_POLICY_ERROR_CODE
    )


def test_contract_rendering_is_deterministic() -> None:
    for fixture in CONTRACT_FIXTURES:
        first = render_contract_fixture(fixture)
        second = render_contract_fixture(fixture)
        assert first.exit_code == second.exit_code
        assert first.json_text == second.json_text


def test_success_fixture_snapshots_input_and_returns_a_deep_json_copy() -> None:
    source_data = {"nested": {"items": []}}
    fixture = CliContractFixture(
        name="nested_success",
        command="models list",
        expected_exit_code=0,
        data=source_data,
    )

    source_data["nested"]["items"].append("source mutation")
    payload = fixture.expected_payload
    payload["data"]["nested"]["items"].append("caller mutation")

    assert fixture.expected_payload["data"] == {"nested": {"items": []}}
    assert render_contract_fixture(fixture).payload["data"] == {"nested": {"items": []}}


def test_models_list_success_matches_contract(monkeypatch, capsys) -> None:
    monkeypatch.setattr(main_module, "_load_and_apply_config", lambda _args: object())
    monkeypatch.setattr(
        main_module,
        "_lazy_api",
        lambda: (None, None, lambda **_kwargs: [], None),
    )

    exit_code = cli_main(["models", "list", "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == SUCCESS_FIXTURE.expected_exit_code
    assert payload == SUCCESS_FIXTURE.expected_payload
    assert captured.err == ""


def test_contract_payloads_are_value_free() -> None:
    raw_value = "synthetic-sensitive-value"
    forbidden_keys = {"input", "text", "raw", "path", "exception", "traceback"}

    for fixture in CONTRACT_FIXTURES:
        result = render_contract_fixture(fixture)
        serialized = json.dumps(result.payload, sort_keys=True)
        assert raw_value not in serialized

        keys = set(result.payload)
        if "data" in result.payload:
            keys.update(result.payload["data"])
        if "error" in result.payload:
            keys.update(result.payload["error"])
        assert not any(key.lower() in forbidden_keys for key in keys)


def test_contract_rendering_does_not_open_network_sockets(monkeypatch) -> None:
    def unexpected_network_call(*_args, **_kwargs):
        raise AssertionError("CLI contract fixtures must remain offline")

    monkeypatch.setattr(socket.socket, "connect", unexpected_network_call)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected_network_call)
    monkeypatch.setattr(socket, "create_connection", unexpected_network_call)

    for fixture in CONTRACT_FIXTURES:
        render_contract_fixture(fixture)


def test_models_pull_offline_failure_matches_contract(monkeypatch, capsys) -> None:
    import openmed.core.hf_hub as hf_hub

    rejected_model = "synthetic-sensitive-model-id"

    def fail_prefetch(*_args, **_kwargs):
        raise OfflineModeError(f"uncached model: {rejected_model}")

    monkeypatch.setattr(hf_hub, "prefetch_model", fail_prefetch)

    exit_code = cli_main(["models", "pull", rejected_model, "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 1
    assert payload == {
        "ok": False,
        "command": "models pull",
        "error": {
            "code": OFFLINE_ERROR_CODE,
            "message": OFFLINE_ERROR_MESSAGE,
        },
    }
    assert captured.err == ""
    assert rejected_model not in captured.out


def test_models_pull_success_emits_one_value_free_json_document(
    monkeypatch, capsys
) -> None:
    import openmed.core.hf_hub as hf_hub
    from openmed.core.hf_hub import DownloadProgress

    rejected_model = "synthetic-sensitive-model-id"
    local_path = "/synthetic/private/cache/snapshot"

    def finish_prefetch(*_args, progress_callback, **_kwargs):
        progress_callback(
            DownloadProgress(
                filename="weights.safetensors",
                bytes_done=10,
                bytes_total=10,
                files_done=1,
                files_total=1,
            )
        )
        return local_path

    monkeypatch.setattr(hf_hub, "prefetch_model", finish_prefetch)

    exit_code = cli_main(["models", "pull", rejected_model, "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 0
    assert payload == {
        "ok": True,
        "command": "models pull",
        "data": {"status": "ready"},
    }
    assert captured.err == ""
    assert "weights.safetensors" not in captured.out
    assert rejected_model not in captured.out
    assert local_path not in captured.out


def test_models_pull_generic_failure_is_value_free_in_json(monkeypatch, capsys) -> None:
    import openmed.core.hf_hub as hf_hub

    sensitive_detail = "/synthetic/private/cache/credential-value"

    def fail_prefetch(*_args, **_kwargs):
        raise RuntimeError(sensitive_detail)

    monkeypatch.setattr(hf_hub, "prefetch_model", fail_prefetch)

    exit_code = cli_main(["models", "pull", "synthetic-model", "--json"])
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 1
    assert payload == {
        "ok": False,
        "command": "models pull",
        "error": {
            "code": "model_pull_failed",
            "message": "Failed to pull the requested model.",
        },
    }
    assert sensitive_detail not in captured.out
    assert captured.err == ""


def test_risk_discover_validation_failure_matches_contract(
    monkeypatch, capsys, tmp_path
) -> None:
    import openmed.structured as structured
    from openmed.structured import DiscoveryConfigurationError

    rejected_value = "synthetic-sensitive-column"

    def fail_scan(*_args, **_kwargs):
        raise DiscoveryConfigurationError(rejected_value)

    monkeypatch.setattr(main_module, "_preflight_structured_paths", lambda **_: None)
    monkeypatch.setattr(structured, "scan_table", fail_scan)

    exit_code = cli_main(
        [
            "risk",
            "discover",
            str(tmp_path / "input.csv"),
            "--output",
            str(tmp_path / "report.json"),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 2
    assert payload == {
        "ok": False,
        "command": "risk discover",
        "error": {
            "code": VALIDATION_ERROR_CODE,
            "message": VALIDATION_ERROR_MESSAGE,
        },
    }
    assert captured.err == ""
    assert rejected_value not in captured.out


def test_risk_assess_policy_failure_matches_value_free_contract(
    monkeypatch, capsys, tmp_path
) -> None:
    import openmed.risk as risk
    import openmed.structured as structured

    class FailedAssessment:
        meets_policy = False

        @staticmethod
        def to_json() -> str:
            return "{}"

    rejected_path = tmp_path / "synthetic-sensitive-output.json"
    monkeypatch.setattr(
        main_module, "_validated_release_policy", lambda _args: object()
    )
    monkeypatch.setattr(main_module, "_preflight_structured_paths", lambda **_: None)
    monkeypatch.setattr(
        main_module, "_temporary_sibling_path", lambda _path: tmp_path / "staged.json"
    )
    monkeypatch.setattr(main_module, "_write_safe_text", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        main_module, "_publish_release_outputs", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(main_module, "_unlink_path", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(structured, "read_table", lambda _path: [])
    monkeypatch.setattr(
        risk, "assess_release", lambda _records, _policy: FailedAssessment()
    )

    exit_code = cli_main(
        [
            "risk",
            "assess",
            str(tmp_path / "input.csv"),
            "--output",
            str(rejected_path),
            "--k",
            "2",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert exit_code == 1
    assert payload == {
        "ok": False,
        "command": "risk assess",
        "error": {
            "code": PRIVACY_POLICY_ERROR_CODE,
            "message": PRIVACY_POLICY_ERROR_MESSAGE,
        },
    }
    assert captured.err == ""
    assert str(rejected_path) not in captured.out


def test_interrupted_brief_has_refused_envelope_and_no_output_files(
    subtests, tmp_path, capsys
):
    case_root = tmp_path
    for reason in ["cancelled", "deadline_exceeded"]:
        with subtests.test(reason=reason):
            tmp_path = case_root / str(len(list(case_root.iterdir())))
            tmp_path.mkdir()
            capsys.readouterr()
            with pytest.MonkeyPatch.context() as monkeypatch:
                from openmed.cli import brief

                response = {
                    "status": "refused",
                    "refusal_reason": reason,
                    "summary_characters": 0,
                    "digest": "sha256:" + "0" * 64,
                    "summary": "",
                }
                monkeypatch.setattr(
                    brief, "brief_response", lambda *a, **k: dict(response)
                )
                source = tmp_path / "source.txt"
                source.write_text("Synthetic note", encoding="utf-8")
                summary = tmp_path / "summary.txt"
                review = tmp_path / "review.json"
                result = cli_main(
                    [
                        "brief",
                        str(source),
                        "--model",
                        "extractive",
                        "--summary-output",
                        str(summary),
                        "--review-output",
                        str(review),
                        "--json",
                    ]
                )
                envelope = json.loads(capsys.readouterr().out)
                assert result == 1
                assert envelope == {
                    "ok": True,
                    "command": "brief",
                    "outcome": "refused",
                    "data": {
                        key: response[key]
                        for key in (
                            "status",
                            "refusal_reason",
                            "summary_characters",
                            "digest",
                        )
                    },
                }
                assert not summary.exists() and not review.exists()


# Private-learning commands ---------------------------------------------------

_PL_BASE = datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc)
_PL_DAY = timedelta(days=1)
_PL_IN_ENROLLMENT = "2026-09-01T12:00:00Z"
_PL_IN_SUBMISSION = "2026-09-02T12:00:00Z"
_PL_AFTER_FINISH = "2026-09-06T08:00:00Z"
_PL_MODEL = "sha256:" + "a" * 64
_PL_PARAMETERS = [{"name": "encoder.weight", "shape": [2, 3], "dtype": "float32"}]


class _PrivateLearningPort:
    """Synthetic client, coordinator and evidence service."""

    def __init__(self, *, reason="ready", result=None, error=None):
        self.reason, self.result, self.error = reason, result, error

    def preflight(self, request):
        from openmed.cli.training_rounds import RoundPreflight

        return RoundPreflight(self.reason)

    def _answer(self, request):
        if self.error is not None:
            raise self.error
        return self.result

    run = transition = _answer

    def export(self, request):
        request.output.write_text("{}", encoding="utf-8")
        return self.result


def _pl_write(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


def _pl_schedule(root: Path) -> str:
    from openmed.training.federated_schedule import FederatedRoundSchedule

    schedule = FederatedRoundSchedule(
        enrollment_starts_at=_PL_BASE,
        update_submission_starts_at=_PL_BASE + _PL_DAY,
        aggregation_starts_at=_PL_BASE + 2 * _PL_DAY,
        evaluation_starts_at=_PL_BASE + 3 * _PL_DAY,
        finishes_at=_PL_BASE + 4 * _PL_DAY,
    )
    return _pl_write(root / "schedule.json", schedule.to_json())


def _pl_lifecycle(root: Path, state: str) -> str:
    from openmed.training.federated_round import (
        FederatedRoundLifecycle,
        FederatedRoundState,
    )

    record = FederatedRoundLifecycle(state=FederatedRoundState(state))
    return _pl_write(root / "round.json", record.to_json())


def _pl_digest(state: str) -> str:
    from openmed.cli.training_rounds import _lifecycle_digest
    from openmed.training.federated_round import (
        FederatedRoundLifecycle,
        FederatedRoundState,
    )

    return _lifecycle_digest(FederatedRoundLifecycle(state=FederatedRoundState(state)))


def _pl_client(root: Path, *, at: str = _PL_IN_SUBMISSION, **policy) -> list[str]:
    update = {
        "schema_version": "openmed.training.federated_update_metadata.v1",
        "model_digest": _PL_MODEL,
        "adapter_format": "dense",
        "parameters": _PL_PARAMETERS,
        "total_elements": 6,
        "update_digest": "sha256:" + "b" * 64,
        "clipped": True,
    }
    policy_document = {"model_digest": _PL_MODEL, "parameters": _PL_PARAMETERS}
    policy_document.update(policy)
    return [
        "run-client",
        "--lifecycle",
        _pl_lifecycle(root, "collecting"),
        "--schedule",
        _pl_schedule(root),
        "--update-policy",
        _pl_write(root / "policy.json", json.dumps(policy_document)),
        "--update-metadata",
        _pl_write(root / "update.json", json.dumps(update)),
        "--approve-lifecycle",
        _pl_digest("collecting"),
        "--at",
        at,
    ]


def _pl_advance(
    root: Path, state: str, target: str, *, at: str = _PL_IN_SUBMISSION
) -> list[str]:
    path = _pl_lifecycle(root, state)
    return [
        "advance-coordinator",
        "--lifecycle",
        path,
        "--schedule",
        _pl_schedule(root),
        "--to",
        target,
        "--output",
        path,
        "--approve-lifecycle",
        _pl_digest(state),
        "--at",
        at,
    ]


def _pl_operator(
    root: Path, command: str, state: str, *, approval: str | None = ""
) -> list[str]:
    path = _pl_lifecycle(root, state)
    reason = "quality_review_required" if command == "hold" else "operator_cancelled"
    argv = [command, "--lifecycle", path, "--output", path, "--reason", reason]
    if approval is not None:
        argv += ["--approve-lifecycle", approval or _pl_digest(state)]
    return argv


def _pl_services(**ports):
    from openmed.cli.training_rounds import FederatedRoundServices

    return FederatedRoundServices(**ports)


def _pl_result(outcome: str, state: str, **fields):
    from openmed.cli.training_rounds import RoundOperationResult, RoundOutcome
    from openmed.training.federated_round import FederatedRoundState

    return RoundOperationResult(
        RoundOutcome(outcome), FederatedRoundState(state), **fields
    )


def _pl_evidence(root: Path, state: str) -> list[str]:
    return [
        "evidence",
        "--lifecycle",
        _pl_lifecycle(root, state),
        "--output",
        str(root / "evidence.json"),
    ]


def _pl_scenario(name: str, root: Path):
    """Return the leaf argv and injected services reproducing one fixture."""

    port = _PrivateLearningPort
    if name == "training_round_plan_completed":
        return [
            "plan",
            "--schedule",
            _pl_schedule(root),
            "--at",
            _PL_IN_ENROLLMENT,
        ], None
    if name == "training_round_plan_check_failed":
        return [
            "plan",
            "--schedule",
            _pl_schedule(root),
            "--at",
            _PL_AFTER_FINISH,
        ], None
    if name == "training_round_inspect_completed":
        return [
            "inspect",
            "--lifecycle",
            _pl_lifecycle(root, "collecting"),
            "--schedule",
            _pl_schedule(root),
            "--at",
            _PL_IN_SUBMISSION,
        ], None
    if name == "training_round_run_client_completed":
        result = _pl_result("completed", "collecting")
        return _pl_client(root), _pl_services(client=port(result=result))
    if name == "training_round_run_client_interrupted":
        return _pl_client(root), _pl_services(client=port(error=KeyboardInterrupt()))
    if name == "training_round_advance_completed":
        result = _pl_result("completed", "aggregating")
        return (
            _pl_advance(root, "collecting", "aggregating"),
            _pl_services(coordinator=port(result=result)),
        )
    if name == "training_round_hold_completed":
        return _pl_operator(root, "hold", "evaluating"), None
    if name == "training_round_abort_completed":
        return _pl_operator(root, "abort", "collecting"), None
    if name == "training_round_evidence_completed":
        from openmed.cli.training_rounds import RoundEvidenceResult

        result = RoundEvidenceResult("sha256:" + "c" * 64, signed=True)
        return _pl_evidence(root, "aborted"), _pl_services(evidence=port(result=result))
    plan = ["plan", "--schedule", _pl_schedule(root), "--at", _PL_IN_ENROLLMENT]
    scenarios = {
        "federated_input_unreadable": lambda: (
            ["inspect", "--lifecycle", str(root / "missing.json")],
            None,
        ),
        "federated_lifecycle_invalid": lambda: (
            ["inspect", "--lifecycle", _pl_write(root / "round.json", "{}")],
            None,
        ),
        "federated_schedule_invalid": lambda: (
            ["plan", "--schedule", _pl_write(root / "schedule.json", "[]")],
            None,
        ),
        "federated_update_policy_invalid": lambda: (
            _pl_client(root, adapter_format="sparse"),
            None,
        ),
        "federated_update_invalid": lambda: (
            _pl_client(root, model_digest="sha256:" + "d" * 64),
            None,
        ),
        "federated_timestamp_invalid": lambda: (
            ["plan", "--schedule", _pl_schedule(root), "--at", "2026-09-01"],
            None,
        ),
        "federated_status_invalid": lambda: (
            [
                "inspect",
                "--lifecycle",
                _pl_lifecycle(root, "collecting"),
                "--participants",
                "8",
            ],
            None,
        ),
        "federated_approval_required": lambda: (
            _pl_operator(root, "hold", "evaluating", approval=None),
            None,
        ),
        "federated_approval_mismatch": lambda: (
            _pl_operator(root, "abort", "collecting", approval=_pl_digest("planned")),
            None,
        ),
        "federated_round_terminal": lambda: (
            _pl_operator(root, "abort", "promoted"),
            None,
        ),
        "federated_transition_invalid": lambda: (
            _pl_operator(root, "hold", "collecting"),
            None,
        ),
        "federated_promotion_unavailable": lambda: (
            _pl_advance(root, "evaluating", "promoted"),
            None,
        ),
        "federated_phase_mismatch": lambda: (
            _pl_client(root, at=_PL_IN_ENROLLMENT),
            None,
        ),
        "federated_manifest_stale": lambda: (
            _pl_advance(root, "planned", "preflight", at=_PL_AFTER_FINISH),
            None,
        ),
        "federated_adapter_unavailable": lambda: (
            _pl_client(root),
            _pl_services(client=port(reason="adapter_unavailable")),
        ),
        "federated_budget_exhausted": lambda: (
            _pl_client(root),
            _pl_services(client=port(reason="budget_exhausted")),
        ),
        "federated_client_unavailable": lambda: (_pl_client(root), None),
        "federated_coordinator_unavailable": lambda: (
            _pl_advance(root, "planned", "preflight"),
            None,
        ),
        "federated_evidence_unavailable": lambda: (
            _pl_evidence(root, "promoted"),
            None,
        ),
        "federated_service_failed": lambda: (
            _pl_client(root),
            _pl_services(client=port(error=RuntimeError("SYNTHETIC_PRIVATE"))),
        ),
        "federated_service_result_invalid": lambda: (
            _pl_client(root),
            _pl_services(
                client=port(
                    result=_pl_result("completed", "collecting", published=True)
                )
            ),
        ),
        "federated_output_exists": lambda: (
            [*plan, "--output", _pl_schedule(root)],
            None,
        ),
        "federated_output_unwritable": lambda: (
            [*plan, "--output", str(root / "missing" / "round.json")],
            None,
        ),
    }
    return scenarios[name]()


@pytest.mark.parametrize(
    "fixture", PRIVATE_LEARNING_CONTRACT_FIXTURES, ids=lambda fixture: fixture.name
)
def test_private_learning_fixture_matches_the_real_command(
    fixture, tmp_path, capsys, monkeypatch
) -> None:
    from openmed.cli.training_rounds import run_training_round_cli

    def unexpected_network_call(*_args, **_kwargs):
        raise AssertionError("private-learning commands must remain offline")

    monkeypatch.setattr(socket.socket, "connect", unexpected_network_call)
    monkeypatch.setattr(socket, "create_connection", unexpected_network_call)
    argv, services = _pl_scenario(fixture.name, tmp_path)
    if services is None:
        exit_code = cli_main(["training", "round", *argv, "--json"])
    else:
        exit_code = run_training_round_cli([*argv, "--json"], services=services)
    captured = capsys.readouterr()

    assert exit_code == fixture.expected_exit_code
    assert json.loads(captured.out) == fixture.expected_payload
    assert captured.err == ""
    assert str(tmp_path) not in captured.out
    assert "SYNTHETIC_PRIVATE" not in captured.out


def test_private_learning_error_fixtures_pin_every_command_error_code() -> None:
    from openmed.cli.training_rounds import ROUND_ERRORS

    pinned = {
        fixture.error_code: (fixture.error_message, fixture.expected_exit_code)
        for fixture in PRIVATE_LEARNING_CONTRACT_FIXTURES
        if fixture.error_code is not None
    }

    assert pinned == dict(ROUND_ERRORS)


def test_every_private_learning_command_has_success_and_failure_fixtures() -> None:
    by_command: dict[str, set[bool]] = {}
    for fixture in PRIVATE_LEARNING_CONTRACT_FIXTURES:
        by_command.setdefault(fixture.command, set()).add(
            fixture.expected_exit_code == 0
        )

    assert set(by_command) == set(PRIVATE_LEARNING_COMMAND_PATHS)
    assert all(outcomes == {True, False} for outcomes in by_command.values())


def test_private_learning_fixture_data_is_metadata_only() -> None:
    digest = re.compile(r"sha256:[0-9a-f]{64}")
    forbidden = {"path", "participant_count", "patient_count", "site_id", "value"}

    def walk(value, key=None):
        if isinstance(value, dict):
            for child_key, child in value.items():
                assert child_key not in forbidden
                walk(child, child_key)
        elif isinstance(value, list):
            for child in value:
                walk(child, key)
        elif isinstance(value, bool) or value is None:
            return
        elif isinstance(value, int):
            assert key == "egress_count" and value == 0
        else:
            assert isinstance(value, str)
            assert "/" not in value and "\\" not in value
            assert value.startswith("sha256:") is bool(digest.fullmatch(value))

    for fixture in PRIVATE_LEARNING_CONTRACT_FIXTURES:
        if fixture.data is not None:
            walk(fixture.data)


def _leaves_without_own_json(parser: argparse.ArgumentParser, prefix: str = ""):
    """Return ``(path, has_json)`` for each leaf below ``parser``."""

    leaves = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                leaves.extend(_leaves_without_own_json(child, f"{prefix} {name}"))
    if not leaves and prefix:
        has_json = any(
            "--json" in action.option_strings and action.dest == "json_output"
            for action in parser._actions
        )
        leaves.append((prefix.strip(), has_json))
    return leaves


def _registered_leaves(registrar) -> list[tuple[str, bool]]:
    parser = argparse.ArgumentParser(prog="openmed")
    registrar(parser.add_subparsers(dest="command"))
    return _leaves_without_own_json(parser)


def test_private_learning_leaves_register_json_themselves() -> None:
    leaves: list[tuple[str, bool]] = []
    for reference in PRIVATE_LEARNING_COMMAND_REGISTRARS:
        module_name, attribute = reference.split(":")
        leaves.extend(
            _registered_leaves(getattr(import_module(module_name), attribute))
        )

    assert [path for path, _ in leaves] == list(PRIVATE_LEARNING_COMMAND_PATHS)
    assert [path for path, has_json in leaves if not has_json] == []


def test_a_private_learning_leaf_without_json_is_detected() -> None:
    from openmed.cli.training_rounds import add_training_round_commands

    def registrar(subparsers):
        round_parser = add_training_round_commands(subparsers)
        for action in round_parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                action.add_parser("synthetic-leaf", help="Synthetic leaf.")

    missing = [path for path, has_json in _registered_leaves(registrar) if not has_json]

    assert missing == ["training round synthetic-leaf"]


def test_every_training_round_leaf_in_the_cli_is_pinned() -> None:
    # The contract pins the ``training round`` subtree. Other leaves in the
    # shared ``training`` group, such as ``training self-check``, are not
    # round commands and are not pinned here.
    from openmed.cli.main import build_parser

    def subcommands(parser: argparse.ArgumentParser) -> dict:
        return next(
            action.choices
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )

    round_parser = subcommands(subcommands(build_parser())["training"])["round"]
    paths = [
        path for path, _ in _leaves_without_own_json(round_parser, "training round")
    ]

    assert sorted(paths) == sorted(PRIVATE_LEARNING_COMMAND_PATHS)

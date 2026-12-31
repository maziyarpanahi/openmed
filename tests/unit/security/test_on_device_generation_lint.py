"""On-device generation lint: Apple Foundation Models code has no cloud path."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "security" / "check_on_device_generation.py"
FIXTURES = ROOT / "tests" / "fixtures" / "on_device_generation"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))["cases"]
WORKFLOWS = ROOT / ".github" / "workflows"
LINT_COMMAND = "scripts/security/check_on_device_generation.py --check"


def _load_lint() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_on_device_generation", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


lint = _load_lint()


def _place(root: Path, fixture: str, relative: str) -> Path:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIXTURES / fixture, target)
    return target


def _findings(root: Path) -> list[list[object]]:
    return [[finding.code, finding.line] for finding in lint.scan(root)]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_fixture_findings(case: dict, tmp_path: Path) -> None:
    _place(tmp_path, case["fixture"], case["path"])

    findings = lint.scan(tmp_path)

    assert {finding.path for finding in findings} <= {case["path"]}
    assert sorted(_findings(tmp_path)) == sorted(case["expected"])


def test_foundation_models_with_urlsession_fails_with_fixed_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    relative = (
        "swift/OpenMedKit/Sources/OpenMedKit/OpenMedFoundationModelsRuntime.swift"
    )
    _place(tmp_path, "swift_fm_urlsession.swift.txt", relative)

    status = lint.main(["--check", "--root", str(tmp_path)])

    output = capsys.readouterr().out.splitlines()
    assert status == 1
    assert output == [
        f"on_device_network_client {relative}:10",
        f"on_device_network_client {relative}:11",
    ]


def test_import_outside_allowlist_fails(tmp_path: Path) -> None:
    relative = "swift/OpenMedKit/Sources/OpenMedKit/SyntheticSummaryHelper.swift"
    _place(tmp_path, "swift_fm_outside_allowlist.swift.txt", relative)

    assert lint.is_allowlisted(relative) is False
    assert _findings(tmp_path) == [["on_device_import_not_allowlisted", 2]]


@pytest.mark.parametrize(
    ("relative", "expected"),
    [
        (
            "swift/OpenMedKit/Sources/OpenMedKit/OpenMedFoundationModelsRuntime.swift",
            True,
        ),
        (
            "swift/OpenMedKit/Sources/OpenMedKit/"
            "OpenMedFoundationModelsAvailability.swift",
            True,
        ),
        ("swift/OpenMedKit/Sources/OpenMedKit/OpenMedMapleMLX.swift", False),
        (
            "swift/OpenMedKit/Sources/OpenMedKit/Nested/"
            "OpenMedFoundationModelsRuntime.swift",
            False,
        ),
        (
            "swift/OpenMedKit/Sources/OpenMedIntents/"
            "OpenMedFoundationModelsRuntime.swift",
            False,
        ),
    ],
    ids=["runtime", "availability", "maple", "nested", "other-target"],
)
def test_allowlist_is_one_directory_and_name_prefix(
    relative: str, expected: bool
) -> None:
    assert lint.is_allowlisted(relative) is expected


def test_output_is_value_free(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _place(
        tmp_path,
        "swift_fm_private_cloud.swift.txt",
        "swift/OpenMedKit/Sources/OpenMedKit/OpenMedFoundationModelsOptions.swift",
    )
    _place(
        tmp_path,
        "python_fm_remote_fallback.py.txt",
        "openmed/clinical/synthetic_apple_bridge.py",
    )

    assert lint.main(["--root", str(tmp_path)]) == 1

    output = capsys.readouterr().out
    for value in (
        "usePrivateCloudCompute",
        "cloudFallbackEnabled",
        "example.invalid",
        "https",
        "requests",
        "fallback_server",
    ):
        assert value not in output
    for line in output.splitlines():
        code, location = line.split(" ")
        assert code in lint.FAILURE_CODES
        path, number = location.rsplit(":", 1)
        assert number.isdigit()
        assert not Path(path).is_absolute()


def test_root_package_targets_are_scanned_but_test_targets_are_not(
    tmp_path: Path,
) -> None:
    _place(tmp_path, "root_package.swift.txt", "Package.swift")
    _place(
        tmp_path,
        "swift_fm_outside_allowlist.swift.txt",
        "custom/Sources/SyntheticKit/Helper.swift",
    )
    _place(
        tmp_path,
        "swift_test_import.swift.txt",
        "custom/Tests/SyntheticKitTests/SyntheticFoundationModelsTests.swift",
    )

    assert lint.root_package_source_paths(tmp_path) == ["custom/Sources/SyntheticKit"]
    findings = lint.scan(tmp_path)
    assert [(item.path, item.code) for item in findings] == [
        ("custom/Sources/SyntheticKit/Helper.swift", "on_device_import_not_allowlisted")
    ]


def test_build_outputs_are_skipped(tmp_path: Path) -> None:
    _place(
        tmp_path,
        "kotlin_fm_remote_fallback.kt.txt",
        "android/openmedkit/build/src/main/kotlin/Generated.kt",
    )
    _place(
        tmp_path,
        "typescript_fm_remote_fallback.ts.txt",
        "js/openmedkit-web/src/node_modules/pkg/index.ts",
    )

    assert lint.scan(tmp_path) == []


def test_undecodable_source_fails_closed(tmp_path: Path) -> None:
    target = tmp_path / "openmed" / "broken.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"\xff\xfe\x00 not utf-8")

    assert _findings(tmp_path) == [["on_device_source_unreadable", 0]]


def test_invalid_arguments_are_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert lint.main(["--unknown"]) == 2
    assert lint.main(["--root"]) == 2
    assert "on_device_arguments_invalid" in capsys.readouterr().err


def test_current_tree_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert lint.main(["--check"]) == 0
    assert capsys.readouterr().out.strip() == lint.SUCCESS_MESSAGE


def _load_workflow(name: str) -> dict:
    return yaml.load(
        (WORKFLOWS / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader
    )


def _lint_steps(job: dict) -> list[dict]:
    return [step for step in job["steps"] if LINT_COMMAND in step.get("run", "")]


@pytest.mark.parametrize(
    ("workflow", "job"),
    [("ci.yml", "lint"), ("swift-test.yml", "build-and-test")],
    ids=["ci-lint", "swift-build-and-test"],
)
def test_workflows_run_the_lint_and_fail_the_job(workflow: str, job: str) -> None:
    definition = _load_workflow(workflow)["jobs"][job]

    steps = _lint_steps(definition)

    assert len(steps) == 1
    assert steps[0].get("continue-on-error", "false") == "false"
    assert definition.get("continue-on-error", "false") == "false"
    assert "|| true" not in steps[0]["run"]


def test_swift_workflow_triggers_on_lint_changes() -> None:
    triggers = _load_workflow("swift-test.yml")["on"]

    for event in ("push", "pull_request"):
        assert (
            "scripts/security/check_on_device_generation.py"
            in (triggers[event]["paths"])
        )


def test_local_lint_entry_points_run_the_lint() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    hooks = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    local_hooks = [
        hook
        for repo in hooks["repos"]
        if repo["repo"] == "local"
        for hook in repo["hooks"]
    ]

    assert makefile.count(LINT_COMMAND) == 2
    assert any(LINT_COMMAND in hook["entry"] for hook in local_hooks)

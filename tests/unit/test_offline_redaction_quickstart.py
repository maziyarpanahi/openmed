"""The offline redaction quickstart runs as written on the slim install.

The page's shell blocks are parsed rather than copied, so a command or sample
file edited in the docs is the one these tests run. The model directory the
page downloads is replaced by the tiny synthetic ONNX fixture.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from openmed.cli import main as cli_main
from openmed.cli.main import build_parser
from openmed.core.secrets import detect_secrets
from scripts.i18n.check_readme_drift import split_h2_sections

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "offline-redaction-quickstart.md"
TINY_PII = ROOT / "tests" / "fixtures" / "onnx" / "tiny_pii"
COMPANION_MANIFEST = ROOT / "packaging" / "pii-model-en" / "manifest.json"
DOCUMENTED_MODEL_DIR = "./pii-model-en"
FENCE = re.compile(r"^```(\w+)\n(.*?)^```$", re.M | re.S)
HEREDOC = re.compile(r"^cat > (\S+) <<'EOF'\n(.*?)^EOF$", re.M | re.S)


def _blocks() -> list[tuple[str, str]]:
    return FENCE.findall(PAGE.read_text(encoding="utf-8"))


def _bash() -> list[str]:
    return [body for lang, body in _blocks() if lang == "bash"]


def _sample_files() -> dict[str, str]:
    files: dict[str, str] = {}
    for body in _bash():
        files.update(HEREDOC.findall(body))
    return files


def _commands(program: str) -> list[list[str]]:
    """Every documented command line for ``program``, joined and split."""
    commands = []
    for body in _bash():
        for line in body.replace("\\\n", " ").splitlines():
            stage = line.split("|")[-1].strip()
            if stage.startswith(program + " "):
                commands.append(shlex.split(stage))
    return commands


def _expected_output(path: str) -> str:
    """The text block shown after the shell block that ends with ``cat path``."""
    blocks = _blocks()
    for index, (lang, body) in enumerate(blocks):
        if lang == "bash" and body.rstrip().endswith(f"cat {path}"):
            next_lang, next_body = blocks[index + 1]
            assert next_lang == "text"
            return next_body
    raise AssertionError(f"no documented output for {path}")


def _redact_argv(match: str, *, without: str | None = None) -> list[str]:
    commands = [
        argv
        for argv in _commands("openmed")
        if match in argv and (without is None or without not in argv)
    ]
    assert len(commands) == 1
    return commands[0][1:]


def _write_samples(directory: Path) -> None:
    for name, content in _sample_files().items():
        (directory / name).write_text(content, encoding="utf-8")


def _subprocess_env(tmp_path: Path) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("HF_", "OPENMED_"))
    }
    env.update(
        HF_HOME=str(tmp_path / "hf-home"),
        HF_HUB_OFFLINE="1",
        OPENMED_CACHE_DIR=str(tmp_path / "openmed-cache"),
        PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH")))),
    )
    return env


def test_page_is_linked_from_the_quickstart_index_readme_and_publication():
    quickstarts = (ROOT / "docs" / "quickstarts.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quick_start = next(
        section.content
        for section in split_h2_sections(readme)
        if section.heading == "Quick start"
    )
    publication = yaml.safe_load(
        (ROOT / "docs" / "brand" / "system" / "publication.yml").read_text(
            encoding="utf-8"
        )
    )

    assert "](offline-redaction-quickstart.md)" in quickstarts
    assert "](docs/offline-redaction-quickstart.md)" in quick_start
    link_only = publication["classification"]["link_only"]
    assert "offline-redaction-quickstart.md" in link_only


def test_every_documented_redact_command_parses():
    commands = _commands("openmed")
    assert len(commands) == 4
    parser = build_parser()
    for argv in commands:
        args = parser.parse_args(argv[1:])
        assert args.command in {"redact", "redact-files"}
        assert callable(args.handler)


def test_download_step_pins_the_companion_model_files():
    manifest = json.loads(COMPANION_MANIFEST.read_text(encoding="utf-8"))
    (download,) = _commands("hf")

    assert download[:3] == ["hf", "download", manifest["model"]["repo_id"]]
    revision = download[download.index("--revision") + 1]
    assert revision == manifest["model"]["revision"]
    assert download[download.index("--local-dir") + 1] == "pii-model-en"
    documented_files = download[3 : download.index("--revision")]
    packaged = {entry["path"] for entry in manifest["files"]} - {"README.md"}
    assert set(documented_files) == packaged


def test_examples_hold_only_an_obviously_fake_credential():
    findings = 0
    for body in _bash():
        for finding in detect_secrets(body):
            start, end = finding.to_dict()["offset"]
            findings += 1
            # A single repeated character cannot be mistaken for a live token.
            assert len(set(body[start:end])) == 1, f"credential at offset {start}"
    assert findings >= 2


def test_secrets_only_step_matches_the_documented_output(tmp_path, monkeypatch):
    _write_samples(tmp_path)
    monkeypatch.chdir(tmp_path)

    code = cli_main(_redact_argv("app.redacted.log", without="--report"))

    assert code == 0
    assert (tmp_path / "app.redacted.log").read_text(encoding="utf-8") == (
        _expected_output("app.redacted.log")
    )


def test_check_gate_exits_one_when_found_and_zero_when_clean(tmp_path, monkeypatch):
    _write_samples(tmp_path)
    monkeypatch.chdir(tmp_path)
    report_argv = _redact_argv("app.report.json")
    (gate,) = _commands("python")
    assert gate[1] == "-c"

    assert cli_main(report_argv) == 0
    found = subprocess.run(
        [sys.executable, "-c", gate[2]], cwd=tmp_path, check=False, timeout=60
    )
    (tmp_path / "app.log").write_text("GET /v1/notes status=200\n", encoding="utf-8")
    assert cli_main(report_argv) == 0
    clean = subprocess.run(
        [sys.executable, "-c", gate[2]], cwd=tmp_path, check=False, timeout=60
    )

    assert (found.returncode, clean.returncode) == (1, 0)


@pytest.mark.skipif(os.name == "nt", reason="/dev/stdin is POSIX only")
def test_piped_text_is_redacted_through_dev_stdin(tmp_path):
    _write_samples(tmp_path)
    argv = _redact_argv("/dev/stdin")

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from openmed.cli import main; sys.exit(main(sys.argv[1:]))",
            *argv,
        ],
        cwd=tmp_path,
        env=_subprocess_env(tmp_path),
        input=_sample_files()["app.log"],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )

    assert completed.returncode == 0, completed.stderr[-2000:]
    output = argv[argv.index("/dev/stdin") + 1]
    assert (tmp_path / output).read_text(encoding="utf-8") == (
        _expected_output("app.redacted.log")
    )


_PII_STEP_WITHOUT_TORCH = r"""
import json
import socket
import sys

HEAVY = ("torch", "transformers")
for name in HEAVY:
    sys.modules[name] = None

attempts = []


def refuse(*args, **kwargs):
    attempts.append(1)
    raise OSError("network_forbidden")


socket.create_connection = refuse
socket.socket.connect = refuse

from openmed.cli import main

code = main(sys.argv[1:])
loaded = sorted(
    name
    for name in sys.modules
    if name.split(".")[0] in HEAVY and sys.modules[name] is not None
)
print(json.dumps({"exit_code": code, "heavy": loaded, "attempts": len(attempts)}))
"""


def test_pii_step_runs_offline_without_torch(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    _write_samples(tmp_path)
    argv = _redact_argv(DOCUMENTED_MODEL_DIR)
    argv[argv.index(DOCUMENTED_MODEL_DIR)] = str(TINY_PII)

    completed = subprocess.run(
        [sys.executable, "-c", _PII_STEP_WITHOUT_TORCH, *argv],
        cwd=tmp_path,
        env=_subprocess_env(tmp_path),
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )

    assert completed.returncode == 0, completed.stderr[-2000:]
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload == {"exit_code": 0, "heavy": [], "attempts": 0}
    redacted = (tmp_path / "ticket.redacted.txt").read_text(encoding="utf-8")
    # The tiny fixture knows the name and email vocabulary; the phone number
    # is left to the real model, which the page's shown output reflects.
    for identifier in ("Avery", "Quill", "avery.quill@example.org", "2026-03-14"):
        assert identifier not in redacted
    assert "AAAAAAAA" not in redacted
    assert "Bearer [AUTHORIZATION_HEADER]" in redacted
    assert redacted.count("\n") == _sample_files()["ticket.txt"].count("\n")

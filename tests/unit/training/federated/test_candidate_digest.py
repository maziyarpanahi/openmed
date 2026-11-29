"""Offline tests for the canonical private-learning candidate digest."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from openmed.training.federated.candidate_digest import (
    CANDIDATE_ADAPTER_FILENAME,
    CANDIDATE_DIGEST_EXCLUDED_FILES,
    CANDIDATE_DIGEST_REFUSAL_CODES,
    adapter_candidate_digest,
    candidate_digest,
    candidate_digest_of_files,
)

ADAPTER = b"synthetic adapter bytes"


def _framed(*files: tuple[str, bytes]) -> str:
    hasher = hashlib.sha256()
    for name, content in files:
        hasher.update(name.encode("utf-8") + b"\0" + content + b"\0")
    return "sha256:" + hasher.hexdigest()


def _checkpoint(root: Path, files: dict[str, bytes]) -> Path:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


def _refused(call) -> str:
    with pytest.raises(ValueError) as caught:
        call()
    message = str(caught.value)
    prefix = "candidate digest refused: "
    assert message.startswith(prefix)
    code = message.removeprefix(prefix)
    assert code in CANDIDATE_DIGEST_REFUSAL_CODES
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ or caught.value.__context__ is None
    return code


def test_the_framing_is_path_nul_bytes_nul_per_file() -> None:
    assert adapter_candidate_digest(ADAPTER) == _framed(
        (CANDIDATE_ADAPTER_FILENAME, ADAPTER)
    )
    files = {"b.json": b"{}", "a/x.bin": b"1", "a.bin": b"2"}
    # Components compare as strings: ("a", "x.bin") sorts before ("a.bin",).
    assert candidate_digest_of_files(files) == _framed(
        ("a/x.bin", b"1"), ("a.bin", b"2"), ("b.json", b"{}")
    )


def test_a_file_and_a_directory_holding_only_it_share_the_digest(
    tmp_path: Path,
) -> None:
    checkpoint = _checkpoint(tmp_path / "ckpt", {CANDIDATE_ADAPTER_FILENAME: ADAPTER})

    expected = adapter_candidate_digest(ADAPTER)
    assert candidate_digest(checkpoint) == expected
    assert candidate_digest(checkpoint / CANDIDATE_ADAPTER_FILENAME) == expected
    assert candidate_digest(str(checkpoint)) == expected


def test_disk_and_in_memory_digests_agree_for_nested_trees(tmp_path: Path) -> None:
    files = {
        CANDIDATE_ADAPTER_FILENAME: ADAPTER,
        "adapter_config.json": b'{"r": 8}',
        "a/x.bin": b"1",
        "a.bin": b"2",
        "a/b/c.bin": b"3",
    }
    checkpoint = _checkpoint(tmp_path / "ckpt", files)

    assert candidate_digest(checkpoint) == candidate_digest_of_files(files)
    reordered = dict(reversed(list(files.items())))
    assert candidate_digest_of_files(reordered) == candidate_digest_of_files(files)


def test_cards_datasheets_and_provenance_never_change_the_candidate(
    tmp_path: Path,
) -> None:
    checkpoint = _checkpoint(tmp_path / "ckpt", {CANDIDATE_ADAPTER_FILENAME: ADAPTER})
    before = candidate_digest(checkpoint)

    for name in CANDIDATE_DIGEST_EXCLUDED_FILES:
        (checkpoint / name).write_bytes(b"rendered after the decision")
    assert candidate_digest(checkpoint) == before
    assert (
        candidate_digest_of_files(
            {
                CANDIDATE_ADAPTER_FILENAME: ADAPTER,
                **{name: b"x" for name in CANDIDATE_DIGEST_EXCLUDED_FILES},
            }
        )
        == before
    )

    # Only the top-level names are excluded, and every other byte counts.
    (checkpoint / "docs").mkdir()
    (checkpoint / "docs" / "README.md").write_bytes(b"nested")
    assert candidate_digest(checkpoint) != before
    (checkpoint / "docs" / "README.md").unlink()
    (checkpoint / CANDIDATE_ADAPTER_FILENAME).write_bytes(ADAPTER + b"!")
    assert candidate_digest(checkpoint) != before


def test_the_excluded_names_match_the_files_that_record_the_decision() -> None:
    from openmed.core.repro_hash import TRAINING_PROVENANCE_FILENAME
    from openmed.eval.model_card_builder import MODEL_DATASHEET_FILENAME

    assert CANDIDATE_DIGEST_EXCLUDED_FILES == {
        "README.md",
        MODEL_DATASHEET_FILENAME,
        TRAINING_PROVENANCE_FILENAME,
    }


def test_it_equals_the_artifact_digest_without_the_excluded_files(
    tmp_path: Path,
) -> None:
    from openmed.core.hf_publish import artifact_sha256

    checkpoint = _checkpoint(
        tmp_path / "ckpt",
        {"config.json": b"{}", "weights.safetensors": b"w", "sub/extra.bin": b"e"},
    )
    assert candidate_digest(checkpoint) == artifact_sha256(checkpoint)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
def test_symbolic_links_are_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside the checkpoint")
    linked_file = _checkpoint(tmp_path / "file", {CANDIDATE_ADAPTER_FILENAME: ADAPTER})
    try:
        (linked_file / "extra.bin").symlink_to(outside)
    except OSError:
        pytest.skip("symbolic links are not permitted here")
    assert _refused(lambda: candidate_digest(linked_file)) == "candidate_symlink"

    linked_dir = _checkpoint(tmp_path / "dir", {CANDIDATE_ADAPTER_FILENAME: ADAPTER})
    (linked_dir / "nested").symlink_to(tmp_path / "file", target_is_directory=True)
    assert _refused(lambda: candidate_digest(linked_dir)) == "candidate_symlink"

    (tmp_path / "root-link").symlink_to(linked_file, target_is_directory=True)
    assert (
        _refused(lambda: candidate_digest(tmp_path / "root-link"))
        == "candidate_symlink"
    )


def test_missing_and_empty_checkpoints_are_refused_without_paths(
    tmp_path: Path,
) -> None:
    secret = tmp_path / "private-site-path"
    code = _refused(lambda: candidate_digest(secret))
    assert code == "candidate_unreadable"

    empty = tmp_path / "empty"
    empty.mkdir()
    assert _refused(lambda: candidate_digest(empty)) == "candidate_empty"
    _checkpoint(empty, {"README.md": b"card", "training_provenance.json": b"{}"})
    assert _refused(lambda: candidate_digest(empty)) == "candidate_empty"
    assert _refused(lambda: candidate_digest(empty / "README.md")) == "candidate_empty"
    assert _refused(lambda: candidate_digest_of_files({})) == "candidate_empty"


@pytest.mark.parametrize(
    ("files", "code"),
    [
        ({"../escape.bin": b"x"}, "candidate_invalid_name"),
        ({"/absolute.bin": b"x"}, "candidate_invalid_name"),
        ({"a//b.bin": b"x"}, "candidate_invalid_name"),
        ({"a/./b.bin": b"x"}, "candidate_invalid_name"),
        ({"trailing/": b"x"}, "candidate_invalid_name"),
        ({"": b"x"}, "candidate_invalid_name"),
        ({"windows\\path.bin": b"x"}, "candidate_invalid_name"),
        ({"nul\0.bin": b"x"}, "candidate_invalid_name"),
        ({"\udcff.bin": b"x"}, "candidate_invalid_name"),
        ({"a.bin": "not bytes"}, "invalid_candidate_files"),
        ({1: b"x"}, "invalid_candidate_files"),
        ([("a.bin", b"x")], "invalid_candidate_files"),
    ],
)
def test_malformed_in_memory_checkpoints_are_refused(files, code) -> None:
    assert _refused(lambda: candidate_digest_of_files(files)) == code


def test_adapter_digest_requires_bytes() -> None:
    assert (
        _refused(lambda: adapter_candidate_digest(bytearray(ADAPTER)))
        == "invalid_candidate_files"
    )


def test_the_helper_imports_only_the_standard_library() -> None:
    script = (
        "import sys\n"
        "import openmed.training.federated.candidate_digest\n"
        "heavy = ('numpy', 'torch', 'transformers', 'cryptography', 'openmed.core')\n"
        "print(','.join(name for name in heavy if name in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == ""

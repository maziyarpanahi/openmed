"""The one canonical digest of the checkpoint a promotion decision is about.

A private-model promotion decision
(:mod:`openmed.eval.private_model_promotion`) names its candidate by
``candidate_digest``. Several places compare that digest with local bytes:
the Hub publication gate (:func:`openmed.core.hf_publish.require_private_learning_promotion`),
adapter materialization on a site
(:mod:`openmed.training.federated.adapter_materializer`) and the sealed sites
that evaluate the candidate. They must compute it the same way, so this module
is its only definition.

The candidate digest is a tree digest of the checkpoint::

    sha256( for each file, in order: path || 0x00 || file bytes || 0x00 )

* ``path`` is the file's path relative to the checkpoint directory, with
  ``/`` separators, UTF-8 encoded. A single file is hashed under its own name,
  so a directory that holds only ``adapter_model.safetensors`` and that file
  have the same digest.
* Files are ordered by their path components, compared as strings.
* The top-level model card (``README.md``), datasheet
  (``model-datasheet.json``) and training provenance
  (``training_provenance.json``) are left out. The card and datasheet are
  rendered after the decision, and the provenance records the decision's
  digest, so none of them may change the candidate the decision is about.
* Symbolic links and other non-regular files are refused, as is a checkpoint
  with nothing left to hash.

This is the framing of :func:`openmed.core.hf_publish.artifact_sha256`, so for
a checkpoint without the three excluded files both digests are equal.

The module uses only the standard library and performs no network access.
Refusals raise :class:`ValueError` with a fixed message that names one code
from :data:`CANDIDATE_DIGEST_REFUSAL_CODES` and never a path or file content.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Mapping
from typing import Any, Final, NoReturn

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

CANDIDATE_ADAPTER_FILENAME: Final = "adapter_model.safetensors"
"""Canonical file name of a federated adapter inside a candidate checkpoint."""

CANDIDATE_DIGEST_EXCLUDED_FILES: Final = frozenset(
    {"README.md", "model-datasheet.json", "training_provenance.json"}
)
"""Top-level files that never change the candidate digest."""

CANDIDATE_DIGEST_REFUSAL_CODES: Final = frozenset(
    {
        "candidate_empty",
        "candidate_invalid_name",
        "candidate_special_file",
        "candidate_symlink",
        "candidate_unreadable",
        "invalid_candidate_files",
    }
)
"""Codes named by the fixed message of a refused candidate digest."""

_CHUNK: Final = 1 << 20


def candidate_digest(path: str | os.PathLike[str]) -> str:
    """Return the candidate digest of a checkpoint file or directory.

    Args:
        path: The checkpoint directory, or a single checkpoint file.

    Returns:
        ``sha256:`` followed by 64 lowercase hexadecimal digits.

    Raises:
        ValueError: If the path is missing or unreadable, holds a symbolic
            link, a non-regular file or an undecodable name, or has no file
            left after the exclusions.
    """

    root = os.fspath(path)
    try:
        info = os.lstat(root)
    except (OSError, ValueError):
        _refuse("candidate_unreadable")
    if stat.S_ISLNK(info.st_mode):
        _refuse("candidate_symlink")
    if stat.S_ISREG(info.st_mode):
        files = [((os.path.basename(root),), root)]
    elif stat.S_ISDIR(info.st_mode):
        files = _scan(root)
    else:
        _refuse("candidate_special_file")
    hasher = hashlib.sha256()
    hashed = 0
    for parts, source in sorted(files):
        if _excluded(parts):
            continue
        hasher.update(_encoded_path(parts))
        hasher.update(b"\0")
        _update_from_file(hasher, source)
        hasher.update(b"\0")
        hashed += 1
    if not hashed:
        _refuse("candidate_empty")
    return "sha256:" + hasher.hexdigest()


def candidate_digest_of_files(files: Mapping[str, bytes]) -> str:
    """Return the candidate digest of a checkpoint given as in-memory files.

    The result equals :func:`candidate_digest` of a directory that holds
    exactly these files, so a candidate can be named before it is written.

    Args:
        files: Mapping from relative ``/``-separated path to file bytes.

    Returns:
        ``sha256:`` followed by 64 lowercase hexadecimal digits.

    Raises:
        ValueError: If a path is absolute, empty, has empty, ``.`` or ``..``
            components, contains a backslash or NUL, a value is not bytes, or
            no file is left after the exclusions.
    """

    if not isinstance(files, Mapping):
        _refuse("invalid_candidate_files")
    entries = []
    for name, content in files.items():
        if type(name) is not str or type(content) is not bytes:
            _refuse("invalid_candidate_files")
        parts = tuple(name.split("/"))
        if (
            "\\" in name
            or "\0" in name
            or any(part in ("", ".", "..") for part in parts)
        ):
            _refuse("candidate_invalid_name")
        entries.append((parts, content))
    hasher = hashlib.sha256()
    hashed = 0
    for parts, content in sorted(entries):
        if _excluded(parts):
            continue
        hasher.update(_encoded_path(parts))
        hasher.update(b"\0")
        hasher.update(content)
        hasher.update(b"\0")
        hashed += 1
    if not hashed:
        _refuse("candidate_empty")
    return "sha256:" + hasher.hexdigest()


def adapter_candidate_digest(adapter: bytes) -> str:
    """Return the candidate digest of a checkpoint holding only an adapter.

    The adapter is named :data:`CANDIDATE_ADAPTER_FILENAME`, the name under
    which adapter materialization stages it and a published adapter
    checkpoint stores it.

    Args:
        adapter: The adapter file bytes.

    Returns:
        ``sha256:`` followed by 64 lowercase hexadecimal digits.

    Raises:
        ValueError: If ``adapter`` is not bytes.
    """

    return candidate_digest_of_files({CANDIDATE_ADAPTER_FILENAME: adapter})


def _scan(root: str) -> list[tuple[tuple[str, ...], str]]:
    found: list[tuple[tuple[str, ...], str]] = []
    pending: list[tuple[tuple[str, ...], str]] = [((), root)]
    try:
        while pending:
            prefix, directory = pending.pop()
            with os.scandir(directory) as entries:
                for entry in entries:
                    parts = (*prefix, entry.name)
                    if entry.is_symlink():
                        _refuse("candidate_symlink")
                    if entry.is_dir(follow_symlinks=False):
                        pending.append((parts, entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        found.append((parts, entry.path))
                    else:
                        _refuse("candidate_special_file")
    except OSError:
        _refuse("candidate_unreadable")
    return found


def _update_from_file(hasher: Any, source: str) -> None:
    try:
        with open(source, "rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK), b""):
                hasher.update(chunk)
    except OSError:
        _refuse("candidate_unreadable")


def _excluded(parts: tuple[str, ...]) -> bool:
    return len(parts) == 1 and parts[0] in CANDIDATE_DIGEST_EXCLUDED_FILES


def _encoded_path(parts: tuple[str, ...]) -> bytes:
    try:
        return "/".join(parts).encode("utf-8")
    except UnicodeEncodeError:
        _refuse("candidate_invalid_name")


def _refuse(code: str) -> NoReturn:
    raise ValueError(f"candidate digest refused: {code}") from None


__all__ = [
    "CANDIDATE_ADAPTER_FILENAME",
    "CANDIDATE_DIGEST_EXCLUDED_FILES",
    "CANDIDATE_DIGEST_REFUSAL_CODES",
    "adapter_candidate_digest",
    "candidate_digest",
    "candidate_digest_of_files",
]

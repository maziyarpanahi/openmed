"""Run offline clinical NER evaluation with aggregate-only output."""

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from examples._spacy_scores import (
    FLAGS,
    score_attributes,
    score_document,
    summarize_counts,
)

__all__ = [
    "load_fixture",
    "score_document",
    "summarize_counts",
    "score_attributes",
    "run_evaluation",
    "main",
]
FIXTURE = (
    Path(__file__).resolve().parents[1] / "tests/fixtures/clinical/spacy_ner.jsonl"
)
GRID = (0, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90)


def load_fixture(path=FIXTURE):
    """Load synthetic notes with explicit context flags and disjoint templates."""
    rows = []
    ids = set()
    templates = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        split, key, family = row["split"], row["id"], row["template"]
        if (
            not isinstance(key, str)
            or not key
            or key in ids
            or split not in {"dev", "heldout", "stress"}
            or templates.setdefault(family, split) != split
            or not isinstance(row["text"], str)
            or not row["text"].strip()
            or not isinstance(row["mentions"], list)
        ):
            raise ValueError("Invalid synthetic document.")
        ids.add(key)
        end = 0
        for m in row["mentions"]:
            if not (
                type(m["start"]) is int
                and type(m["end"]) is int
                and end <= m["start"] < m["end"] <= len(row["text"])
                and isinstance(m["label"], str)
                and m["label"].strip()
                and all(type(m[f]) is bool or m[f] is None for f in FLAGS)
            ):
                raise ValueError("Invalid synthetic annotation.")
            end = m["end"]
        rows.append(row)
    if set(templates.values()) != {"dev", "heldout", "stress"}:
        raise ValueError("Missing synthetic split.")
    return rows


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("Invalid evaluation options.")


def _threshold(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise ValueError("Invalid cutoff.")
    return number


def _parse(argv):
    from examples._spacy_operating_points import validate_model

    parser = _Parser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model-dir", type=Path)
    group.add_argument("--model-name")
    parser.add_argument("--reference-threshold", type=_threshold)
    parser.add_argument("--thresholds", type=_threshold, nargs="+")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--ncbi-test", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.ncbi_test and (args.fixture or args.thresholds is not None):
        raise ValueError("External mode uses one operating point.")
    validate_model(args)
    return args


def _publish(path, data):
    if path is None:
        print(data)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent) as file:
        file.write((data + "\n").encode())
        file.flush()
        os.link(file.name, path)


def run_evaluation(args, rows, digest):
    """Evaluate one model in a dedicated offline process."""
    from openmed.core.config import OpenMedConfig, get_config, set_config
    from openmed.core.errors import ConfigurationError
    from openmed.core.offline import is_local_only

    previous = get_config()
    if not is_local_only(previous):
        raise ConfigurationError("Enable offline mode.")
    from examples._spacy_evaluation import evaluate

    try:
        if args.model_dir:
            config = OpenMedConfig(
                backend="onnx",
                device="cpu",
                local_only=True,
                onnx_variant="int8",
                onnx_intra_op_num_threads=2,
            )
            if (
                config.backend,
                config.device,
                config.onnx_variant,
                config.local_only,
            ) != ("onnx", "cpu", "int8", True):
                raise ConfigurationError("Check local INT8 settings.")
            set_config(config)
            if not (args.model_dir / "model_int8.onnx").is_file():
                raise RuntimeError("Missing checkpoint.")
        return evaluate(args, rows, digest)
    finally:
        set_config(previous)


def main(argv=None):
    """Return 2 for invalid input, 1 for incomplete execution, or 0 on success."""
    from openmed.core.errors import ConfigurationError

    try:
        args = _parse(argv)
        path = args.ncbi_test or args.fixture or FIXTURE
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if args.ncbi_test:
            from examples._spacy_ncbi import load_test

            rows = load_test(path)
        else:
            rows = load_fixture(path)
            args.thresholds = args.thresholds or GRID
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Input changed.")
    except (ValueError, KeyError, OSError, TypeError):
        print(
            "Invalid inputs. Choose a model, supply a local cutoff, and keep --ncbi-test separate from --fixture and --thresholds.",
            file=sys.stderr,
        )
        return 2
    except Exception:
        print("Input verification failed.", file=sys.stderr)
        return 1
    try:
        level = logging.root.manager.disable
        try:
            logging.disable(logging.CRITICAL)
            with (
                open(os.devnull, "w") as sink,
                redirect_stdout(sink),
                redirect_stderr(sink),
            ):
                result = run_evaluation(args, rows, digest)
        finally:
            logging.disable(level)
        _publish(args.output, json.dumps(result, allow_nan=False, sort_keys=True))
    except ConfigurationError:
        print("Check model, cutoff and offline configuration.", file=sys.stderr)
        return 2
    except Exception:
        print("Offline evaluation failed. No complete result.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

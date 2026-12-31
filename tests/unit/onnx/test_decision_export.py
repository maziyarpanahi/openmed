"""Decision ONNX export: parity on synthetic fixtures, manifest and refusals.

Unit tests replace the PyTorch module, the exporter and the ONNX Runtime
session with a tiny pure-Python cross-encoder, so they run offline without the
``onnx`` extra. The real export runs only under ``@pytest.mark.integration``.
"""

from __future__ import annotations

import contextvars
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest

from openmed.onnx.decision_export import (
    DECISION_ONNX_FILENAME,
    DECISION_ONNX_FORMAT,
    DECISION_ONNX_MANIFEST_FILENAME,
    DECISION_ONNX_OUTPUT_NAME,
    DecisionExportError,
    DecisionGraphAdapter,
    check_decision_parity,
    decision_graph_backend,
    export_decision_onnx,
    synthetic_decision_parity_fixtures,
)
from openmed.structured.decision import (
    DecisionBackendKind,
    DecisionMode,
    DecisionRequest,
)

pytestmark = pytest.mark.usefixtures("acknowledged_clinician_review")

IDENTITY = {
    "backend_id": "synthetic.cross_encoder.v1",
    "model_id": "synthetic/cross-encoder",
    "revision": "1.0.0",
    "license_id": "Apache-2.0",
}
CLS, SEP, PAD = 1, 2, 0


def _token(word: str) -> int:
    return 3 + int(hashlib.sha256(word.encode("utf-8")).hexdigest()[:6], 16) % 4093


def _words(text: str) -> list[str]:
    return [
        item.strip(".,:;").lower() for item in text.replace("_", " ").split() if item
    ]


def _encode(text: str, options: tuple[str, ...], mode: DecisionMode) -> dict[str, Any]:
    rows = [
        [CLS, *(_token(word) for word in _words(option)), SEP]
        + [_token(word) for word in _words(text)]
        for option in options
    ]
    width = max(len(row) for row in rows)
    return {
        "input_ids": [row + [PAD] * (width - len(row)) for row in rows],
        "attention_mask": [[1] * len(row) + [0] * (width - len(row)) for row in rows],
    }


def _logits(feed: Any, weights: dict[str, float]) -> list[list[float]]:
    out = []
    for ids, mask in zip(feed["input_ids"], feed["attention_mask"], strict=True):
        tokens = [token for token, keep in zip(ids, mask, strict=True) if keep]
        split = tokens.index(SEP)
        option, text = set(tokens[1:split]), set(tokens[split + 1 :])
        overlap = len(option & text)
        out.append([weights["scale"] * overlap + weights["bias"]])
    return out


def _postprocess(
    logits: list[list[float]], options: tuple[str, ...], mode: DecisionMode
) -> list[float]:
    values = [row[0] for row in logits]
    if mode is DecisionMode.MULTI_LABEL:
        return [1.0 / (1.0 + math.exp(-value)) for value in values]
    top = max(values)
    exps = [math.exp(value - top) for value in values]
    total = sum(exps)
    return [item / total for item in exps]


ADAPTER = DecisionGraphAdapter(
    kind=DecisionBackendKind.CROSS_ENCODER,
    encode=_encode,
    postprocess=_postprocess,
)


class _TinyModel:
    """Pure-Python stand-in for a local cross-encoder module."""

    def __init__(self) -> None:
        self.weights = {"scale": 4.0, "bias": -2.0}

    def __call__(self, feed: Any) -> list[list[float]]:
        return _logits(feed, self.weights)


def _fake_exporter(model: _TinyModel, feed: Any, path: Path, **kwargs: Any) -> None:
    assert kwargs["input_names"] == ("input_ids", "attention_mask")
    assert kwargs["output_names"] == (DECISION_ONNX_OUTPUT_NAME,)
    assert kwargs["dynamic_axes"]["input_ids"] == {0: "batch", 1: "sequence"}
    assert set(feed) == {"input_ids", "attention_mask"}
    path.write_text(json.dumps({"weights": model.weights}), encoding="utf-8")


def _session(path: Path, input_names: tuple[str, ...]) -> Any:
    weights = json.loads(path.read_text(encoding="utf-8"))["weights"]
    return lambda feed: _logits(feed, weights)


def _export(tmp_path: Path, **kwargs: Any):
    model = _TinyModel()
    kwargs.setdefault("reference_runner", model)
    kwargs.setdefault("exporter", _fake_exporter)
    kwargs.setdefault("session_factory", _session)
    return export_decision_onnx(model, ADAPTER, tmp_path / "out", **IDENTITY, **kwargs)


def _remaining(directory: Path) -> list[str]:
    return (
        sorted(item.name for item in directory.iterdir()) if directory.exists() else []
    )


def test_parity_passes_and_the_manifest_records_digests_and_counts(
    tmp_path: Path,
) -> None:
    result = _export(tmp_path)
    fixtures = synthetic_decision_parity_fixtures()
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))

    assert result.graph_path.name == DECISION_ONNX_FILENAME
    assert _remaining(tmp_path / "out") == sorted(
        [DECISION_ONNX_FILENAME, DECISION_ONNX_MANIFEST_FILENAME]
    )
    assert manifest == dict(result.manifest)
    assert manifest["format"] == DECISION_ONNX_FORMAT
    graph_bytes = result.graph_path.read_bytes()
    assert manifest["files"] == [
        {
            "path": DECISION_ONNX_FILENAME,
            "sha256": hashlib.sha256(graph_bytes).hexdigest(),
            "bytes": len(graph_bytes),
        }
    ]
    assert manifest["fixtures"]["count"] == len(fixtures)
    assert manifest["fixtures"]["digest"].startswith("sha256:")
    assert set(manifest["fixtures"]["modes"]) == {
        "fixed_choice",
        "boolean_choice",
        "ordered_preference",
        "multi_label",
        "scalar_score",
    }
    parity = manifest["parity"]
    assert parity["passed"] is True
    assert parity["examples"] == len(fixtures)
    assert parity["state_matches"] == parity["questions"] == len(fixtures)
    assert parity["choice_matches"] == parity["score_matches"] == len(fixtures)
    assert parity["max_abs_score_delta"] == 0.0
    assert parity["mismatched_examples"] == []
    assert manifest["graph"]["input_names"] == ["input_ids", "attention_mask"]
    assert manifest["graph"]["output_names"] == [DECISION_ONNX_OUTPUT_NAME]
    assert manifest["backend"]["kind"] == "cross_encoder"
    assert manifest["backend"]["runtime"] == "onnxruntime"
    assert manifest["contains_source_text"] is False
    rendered = json.dumps(manifest)
    for request in fixtures:
        assert request.input_text not in rendered
        for option in request.options or request.levels:
            assert f'"{option}"' not in rendered


def test_bundled_fixtures_are_mostly_decided_not_abstained() -> None:
    from openmed.structured.decision import DecisionState, decide

    model = _TinyModel()
    backend = decision_graph_backend(ADAPTER, model, runtime="torch", **IDENTITY)
    fixtures = synthetic_decision_parity_fixtures()
    states = [decide(request, backend=backend).state for request in fixtures]
    report = check_decision_parity(fixtures, backend, backend)

    assert report.passed
    assert report.max_abs_score_delta == 0.0
    assert states.count(DecisionState.SUCCESS) >= len(fixtures) - 1


def test_fake_export_whose_outputs_change_one_decision_state_is_refused(
    tmp_path: Path,
) -> None:
    fixtures = synthetic_decision_parity_fixtures()
    target = _encode(fixtures[1].input_text, fixtures[1].options, fixtures[1].mode)

    def drifting_session(path: Path, input_names: tuple[str, ...]) -> Any:
        honest = _session(path, input_names)

        def run(feed: Any) -> list[list[float]]:
            logits = honest(feed)
            if feed == target:
                # Swap the two options' logits: the chosen option changes.
                return list(reversed(logits))
            return logits

        return run

    with pytest.raises(DecisionExportError) as excinfo:
        _export(tmp_path, session_factory=drifting_session)

    error = excinfo.value
    assert error.code == "decision_parity_failed"
    assert str(error) == "decision_parity_failed"
    assert error.report is not None
    assert error.report.passed is False
    assert error.report.mismatched_examples == (1,)
    assert error.report.choice_matches == error.report.questions - 1
    assert _remaining(tmp_path / "out") == []


def test_fake_export_that_flips_one_state_to_abstained_is_refused(
    tmp_path: Path,
) -> None:
    fixtures = synthetic_decision_parity_fixtures()
    target = _encode(fixtures[0].input_text, fixtures[0].options, fixtures[0].mode)

    def flat_session(path: Path, input_names: tuple[str, ...]) -> Any:
        honest = _session(path, input_names)
        return lambda feed: (
            [[0.0]] * len(feed["input_ids"]) if feed == target else (honest(feed))
        )

    with pytest.raises(DecisionExportError) as excinfo:
        _export(tmp_path, session_factory=flat_session)

    report = excinfo.value.report
    assert report.state_matches == report.questions - 1
    assert report.mismatched_examples == (0,)
    assert _remaining(tmp_path / "out") == []


def test_scores_outside_the_tolerance_are_refused_even_with_the_same_states(
    tmp_path: Path,
) -> None:
    def nudged_session(path: Path, input_names: tuple[str, ...]) -> Any:
        honest = _session(path, input_names)
        return lambda feed: [
            [row[0] + 0.01 * index] for index, row in enumerate(honest(feed))
        ]

    with pytest.raises(DecisionExportError) as excinfo:
        _export(tmp_path, session_factory=nudged_session)
    report = excinfo.value.report
    assert report.state_matches == report.questions
    assert report.choice_matches == report.questions
    assert report.score_matches < report.questions
    assert 0 < report.max_abs_score_delta < 0.05

    accepted = _export(
        tmp_path / "loose", session_factory=nudged_session, tolerance=0.05
    )
    assert accepted.report.passed
    assert accepted.manifest["parity"]["tolerance"] == 0.05


def test_existing_outputs_are_never_overwritten(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / DECISION_ONNX_FILENAME).write_bytes(b"existing graph")

    with pytest.raises(DecisionExportError, match="output_exists"):
        _export(tmp_path)
    assert (out / DECISION_ONNX_FILENAME).read_bytes() == b"existing graph"
    assert _remaining(out) == [DECISION_ONNX_FILENAME]


def test_exporter_failures_are_value_free_and_leave_nothing(tmp_path: Path) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("synthetic private exporter detail")

    with pytest.raises(DecisionExportError) as excinfo:
        _export(tmp_path, exporter=broken)

    assert excinfo.value.code == "export_failed"
    assert "private" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert _remaining(tmp_path / "out") == []


def test_exporter_that_writes_nothing_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DecisionExportError, match="export_failed"):
        _export(tmp_path, exporter=lambda *args, **kwargs: None)
    assert _remaining(tmp_path / "out") == []


def test_session_contract_mismatch_propagates_and_cleans_up(tmp_path: Path) -> None:
    def mismatched(path: Path, input_names: tuple[str, ...]) -> Any:
        raise DecisionExportError("io_contract_mismatch")

    with pytest.raises(DecisionExportError, match="io_contract_mismatch"):
        _export(tmp_path, session_factory=mismatched)
    assert _remaining(tmp_path / "out") == []


def test_session_failures_are_value_free(tmp_path: Path) -> None:
    def unloadable(path: Path, input_names: tuple[str, ...]) -> Any:
        raise RuntimeError(f"cannot load {path}")

    with pytest.raises(DecisionExportError) as excinfo:
        _export(tmp_path, session_factory=unloadable)
    assert excinfo.value.code == "session_failed"
    assert str(tmp_path) not in str(excinfo.value)
    assert not (tmp_path / "out").exists()


def test_malformed_candidate_outputs_fail_parity(tmp_path: Path) -> None:
    def malformed(path: Path, input_names: tuple[str, ...]) -> Any:
        return lambda feed: [["not-a-number"]] * len(feed["input_ids"])

    with pytest.raises(DecisionExportError) as excinfo:
        _export(tmp_path, session_factory=malformed)
    assert excinfo.value.code == "decision_parity_failed"
    assert excinfo.value.report.state_matches == 0


def test_a_failing_reference_cannot_pass_vacuously(tmp_path: Path) -> None:
    def broken_reference(feed: Any) -> Any:
        raise RuntimeError("reference unavailable")

    with pytest.raises(DecisionExportError, match="reference_not_scored"):
        _export(tmp_path, reference_runner=broken_reference)
    assert _remaining(tmp_path / "out") == []


def test_parity_requires_an_acknowledged_clinician_scope() -> None:
    backend = decision_graph_backend(ADAPTER, _TinyModel(), runtime="torch", **IDENTITY)

    with pytest.raises(DecisionExportError, match="clinician_mode_required"):
        contextvars.Context().run(
            check_decision_parity,
            synthetic_decision_parity_fixtures(),
            backend,
            backend,
        )


def test_ordered_preference_rankings_must_match_beyond_near_ties(
    tmp_path: Path,
) -> None:
    request = DecisionRequest.from_dict(
        {
            "mode": "ordered_preference",
            "input_text": "Synthetic parity note: urgent review, routine follow up.",
            "options": ["urgent review", "routine", "deferred"],
        }
    )

    def reordered(path: Path, input_names: tuple[str, ...]) -> Any:
        honest = _session(path, input_names)

        def run(feed: Any) -> list[list[float]]:
            logits = honest(feed)
            # Keep the top option but swap the clearly separated second and
            # third options.
            return [logits[0], logits[2], logits[1]]

        return run

    with pytest.raises(DecisionExportError) as excinfo:
        _export(tmp_path, fixtures=[request], session_factory=reordered)
    assert excinfo.value.report.choice_matches == 0
    assert excinfo.value.report.state_matches == 1


def test_custom_fixtures_and_question_sets_are_compared_per_question(
    tmp_path: Path,
) -> None:
    question_set = DecisionRequest.from_dict(
        {
            "mode": "question_set",
            "input_text": "Synthetic parity note: the follow-up visit is scheduled.",
            "questions": [
                {
                    "question_id": "visit",
                    "mode": "fixed_choice",
                    "options": ["scheduled", "cancelled"],
                },
                {
                    "question_id": "labels",
                    "mode": "multi_label",
                    "options": ["follow_up", "billing"],
                },
            ],
        }
    )

    result = _export(tmp_path, fixtures=[question_set])

    assert result.report.examples == 1
    assert result.report.questions == 2
    assert result.manifest["fixtures"]["modes"] == ["question_set"]


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"fixtures": []}, "invalid_fixtures"),
        ({"fixtures": "not fixtures"}, "invalid_fixtures"),
        ({"fixtures": [{"mode": "fixed_choice"}]}, "invalid_fixtures"),
        ({"tolerance": float("nan")}, "invalid_tolerance"),
        ({"tolerance": 0.9}, "invalid_tolerance"),
        ({"opset": 7}, "invalid_opset"),
    ],
    ids=[
        "empty",
        "string",
        "mapping",
        "nan-tolerance",
        "wide-tolerance",
        "old-opset",
    ],
)
def test_invalid_arguments_fail_closed(
    tmp_path: Path, kwargs: dict[str, Any], code: str
) -> None:
    with pytest.raises(DecisionExportError, match=code):
        _export(tmp_path, **kwargs)
    assert _remaining(tmp_path / "out") == []


def test_adapters_declare_fixed_input_names_and_an_encoder_kind() -> None:
    with pytest.raises(DecisionExportError, match="unsupported_backend_kind"):
        DecisionGraphAdapter(
            kind=DecisionBackendKind.SPECIALIST,
            encode=_encode,
            postprocess=_postprocess,
        )
    for names in (
        ("input_ids",),
        ("attention_mask", "input_ids"),
        ("input_ids", "attention_mask", "pixel_values"),
        ("input_ids", "input_ids", "attention_mask"),
    ):
        with pytest.raises(DecisionExportError, match="invalid_input_names"):
            DecisionGraphAdapter(
                kind=DecisionBackendKind.ENCODER,
                encode=_encode,
                postprocess=_postprocess,
                input_names=names,
            )
    adapter = DecisionGraphAdapter(
        kind="encoder",
        encode=_encode,
        postprocess=_postprocess,
        input_names=("input_ids", "attention_mask", "token_type_ids"),
    )
    assert adapter.kind is DecisionBackendKind.ENCODER


def test_missing_optional_dependencies_raise_the_shared_error(tmp_path: Path) -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is installed; the missing-extra path is not reachable")
    from openmed.core.capabilities import MissingOptionalDependencyError

    with pytest.raises(MissingOptionalDependencyError):
        export_decision_onnx(object(), ADAPTER, tmp_path / "out", **IDENTITY)
    assert _remaining(tmp_path / "out") == []


@pytest.mark.integration
def test_real_tiny_cross_encoder_exports_with_decision_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    class TinyCrossEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            generator = torch.Generator().manual_seed(5042)
            self.embedding = torch.nn.Embedding(4096, 8)
            with torch.no_grad():
                self.embedding.weight.copy_(
                    torch.randn(4096, 8, generator=generator) * 0.5
                )
            self.head = torch.nn.Linear(8, 1)

        def forward(self, input_ids, attention_mask):  # noqa: D401
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (self.embedding(input_ids) * mask).sum(1) / mask.sum(1)
            return self.head(pooled)

    model = TinyCrossEncoder().eval()
    result = export_decision_onnx(
        model, ADAPTER, tmp_path / "out", tolerance=1e-3, **IDENTITY
    )

    assert result.report.passed
    assert result.graph_path.is_file()
    assert result.manifest["parity"]["examples"] == len(
        synthetic_decision_parity_fixtures()
    )

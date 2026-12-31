"""Export encoder and cross-encoder decision backends to ONNX with parity checks.

A caller supplies a local PyTorch module that maps fixed input tensors to
``logits`` and a :class:`DecisionGraphAdapter` that turns one decision request
into those tensors and the logits back into option scores. The export:

1. traces the module to ONNX with fixed input names (``input_ids``,
   ``attention_mask`` and, optionally, ``token_type_ids``), one ``logits``
   output and dynamic batch and sequence axes, into a private staging
   directory;
2. opens the graph on ``CPUExecutionProvider`` and checks its tensor names;
3. decides every synthetic parity fixture twice with
   :func:`openmed.structured.decision.decide`, once through the PyTorch
   reference and once through the ONNX graph, and requires the same state and
   choices for every example and calibrated scores within a declared
   tolerance;
4. only then moves the graph into the output directory and writes
   ``openmed-decision-onnx.json`` with file digests, the fixture digest and a
   parity summary.

A graph that fails parity is deleted and nothing is written. Errors and the
manifest carry fixed codes, counts, digests and backend provenance only, never
fixture text or option values. ``onnx``, ``onnxruntime`` and ``torch`` are
imported lazily from the ``onnx`` extra; loading never touches the network.
On-device decision runtimes are out of scope here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from openmed.core.capabilities import raise_missing_backend
from openmed.core.clinician_mode import ClinicianModeError, require_clinician_mode
from openmed.structured.decision import (
    DEFAULT_QUESTION_ID,
    CallableDecisionBackend,
    DecisionAccessPolicy,
    DecisionBackendIdentity,
    DecisionBackendKind,
    DecisionCalibrationProfile,
    DecisionError,
    DecisionMode,
    DecisionQuestionResult,
    DecisionRequest,
    DecisionResult,
    DecisionState,
    decide,
)

DECISION_ONNX_FORMAT: Final = "openmed.decision_onnx"
DECISION_ONNX_SCHEMA_VERSION: Final = "1.0.0"
DECISION_ONNX_FILENAME: Final = "decision.onnx"
DECISION_ONNX_MANIFEST_FILENAME: Final = "openmed-decision-onnx.json"
DECISION_ONNX_OPSET: Final = 18
DECISION_ONNX_OUTPUT_NAME: Final = "logits"
DECISION_ONNX_REQUIRED_INPUTS: Final = ("input_ids", "attention_mask")
DECISION_ONNX_OPTIONAL_INPUTS: Final = ("token_type_ids",)
DEFAULT_DECISION_PARITY_TOLERANCE: Final = 1e-4
MAX_DECISION_PARITY_FIXTURES: Final = 256
REFERENCE_RUNTIME: Final = "torch"
ONNX_RUNTIME: Final = "onnxruntime"
_EXPORTABLE_KINDS: Final = frozenset(
    {DecisionBackendKind.ENCODER, DecisionBackendKind.CROSS_ENCODER}
)
_SCORED_STATES: Final = frozenset(
    {DecisionState.SUCCESS, DecisionState.ABSTAINED, DecisionState.PARTIAL}
)
_INPUT_ORDER: Final = (*DECISION_ONNX_REQUIRED_INPUTS, *DECISION_ONNX_OPTIONAL_INPUTS)

Feed = Mapping[str, Sequence[Sequence[int]]]
Logits = list[list[float]]
GraphRunner = Callable[[Feed], Any]
GraphExporter = Callable[..., None]
SessionFactory = Callable[[Path, tuple[str, ...]], GraphRunner]


class DecisionExportError(DecisionError):
    """A decision ONNX export was refused.

    Attributes:
        code: Fixed, value-free reason code.
        report: Parity report when parity was evaluated, else ``None``.
    """

    def __init__(self, code: str, report: "DecisionParityReport | None" = None):
        super().__init__(code)
        self.code = code
        self.report = report


@dataclass(frozen=True)
class DecisionGraphAdapter:
    """Pre- and post-processing around an exported decision graph.

    Attributes:
        kind: ``encoder`` or ``cross_encoder``.
        encode: ``encode(input_text, options, mode)`` returns integer tensors
            as nested lists, keyed by ``input_names``. For levelled
            ``scalar_score`` questions ``options`` holds the levels.
        postprocess: ``postprocess(logits, options, mode)`` maps the graph's
            ``logits`` (nested lists, one row per batch item) to option scores
            in ``[0, 1]``, or to any value a decision scorer may return.
        input_names: Graph inputs in order: ``input_ids``, ``attention_mask``
            and optionally ``token_type_ids``.
    """

    kind: DecisionBackendKind
    encode: Callable[[str, tuple[str, ...], DecisionMode], Feed] = field(repr=False)
    postprocess: Callable[[Logits, tuple[str, ...], DecisionMode], Any] = field(
        repr=False
    )
    input_names: tuple[str, ...] = DECISION_ONNX_REQUIRED_INPUTS

    def __post_init__(self) -> None:
        kind = DecisionBackendKind(self.kind)
        if kind not in _EXPORTABLE_KINDS:
            raise DecisionExportError("unsupported_backend_kind")
        if not callable(self.encode) or not callable(self.postprocess):
            raise TypeError("encode and postprocess must be callable")
        names = tuple(self.input_names)
        expected = tuple(name for name in _INPUT_ORDER if name in names)
        if (
            len(names) != len(set(names))
            or names != expected
            or not set(DECISION_ONNX_REQUIRED_INPUTS) <= set(names)
        ):
            raise DecisionExportError("invalid_input_names")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "input_names", names)


@dataclass(frozen=True)
class DecisionParityReport:
    """Value-free comparison of reference and ONNX decisions.

    Attributes:
        examples: Number of fixtures decided.
        questions: Number of questions compared.
        state_matches: Questions whose states match.
        choice_matches: Questions whose choices match, and for
            ``ordered_preference`` whose ranking matches apart from near-ties.
        score_matches: Questions whose calibrated scores agree within
            ``tolerance``.
        max_abs_score_delta: Largest absolute score difference observed;
            infinite when a score is present on one side only.
        tolerance: Declared score tolerance.
        mismatched_examples: Zero-based indices of fixtures with any mismatch.
    """

    examples: int
    questions: int
    state_matches: int
    choice_matches: int
    score_matches: int
    max_abs_score_delta: float
    tolerance: float
    mismatched_examples: tuple[int, ...]

    @property
    def passed(self) -> bool:
        """Return whether every question matched."""

        return (
            self.examples > 0
            and self.state_matches == self.questions
            and self.choice_matches == self.questions
            and self.score_matches == self.questions
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the report as plain JSON-ready values."""

        delta = self.max_abs_score_delta
        return {
            "examples": self.examples,
            "questions": self.questions,
            "state_matches": self.state_matches,
            "choice_matches": self.choice_matches,
            "score_matches": self.score_matches,
            "max_abs_score_delta": delta if math.isfinite(delta) else None,
            "tolerance": self.tolerance,
            "mismatched_examples": list(self.mismatched_examples),
            "passed": self.passed,
        }


@dataclass(frozen=True)
class DecisionExportResult:
    """Paths and evidence of a decision export that passed parity."""

    graph_path: Path
    manifest_path: Path
    manifest: Mapping[str, Any]
    report: DecisionParityReport


def synthetic_decision_parity_fixtures() -> tuple[DecisionRequest, ...]:
    """Return the bundled synthetic parity fixtures.

    The requests cover every option mode and levelled ``scalar_score``. Their
    text is synthetic and carries no clinical finding.

    Returns:
        Bounded decision requests without instructions or descriptions.
    """

    text = (
        "Synthetic parity note: the follow-up visit is scheduled and the "
        "review queue entry is marked routine."
    )
    other = "Synthetic parity note: the review queue entry is marked urgent."
    return (
        DecisionRequest(
            mode=DecisionMode.FIXED_CHOICE,
            input_text=text,
            options=("routine", "urgent", "deferred"),
        ),
        DecisionRequest(
            mode=DecisionMode.FIXED_CHOICE,
            input_text=other,
            options=("routine", "urgent"),
        ),
        DecisionRequest(
            mode=DecisionMode.BOOLEAN_CHOICE,
            input_text=text,
            options=("scheduled", "cancelled"),
        ),
        DecisionRequest(
            mode=DecisionMode.ORDERED_PREFERENCE,
            input_text=other,
            options=("urgent", "routine", "deferred"),
        ),
        DecisionRequest(
            mode=DecisionMode.MULTI_LABEL,
            input_text=text,
            options=("follow_up", "review_queue", "billing"),
        ),
        DecisionRequest(
            mode=DecisionMode.SCALAR_SCORE,
            input_text=other,
            levels=("low", "medium", "high"),
        ),
    )


def decision_graph_backend(
    adapter: DecisionGraphAdapter,
    runner: GraphRunner,
    *,
    backend_id: str,
    model_id: str,
    revision: str,
    license_id: str,
    runtime: str,
) -> CallableDecisionBackend:
    """Wrap a graph runner as a local decision backend.

    Args:
        adapter: Pre- and post-processing for the graph.
        runner: ``runner(feed)`` returns the ``logits`` rows for one request.
        backend_id: Backend identifier.
        model_id: Model identifier.
        revision: Model revision.
        license_id: Model license identifier.
        runtime: Runtime label, such as ``torch`` or ``onnxruntime``.

    Returns:
        A backend that :func:`decide` can score.
    """

    if not isinstance(adapter, DecisionGraphAdapter):
        raise TypeError("adapter must be a DecisionGraphAdapter")
    if not callable(runner):
        raise TypeError("runner must be callable")
    identity = DecisionBackendIdentity(
        backend_id=backend_id,
        kind=adapter.kind,
        runtime=runtime,
        model_id=model_id,
        revision=revision,
        license_id=license_id,
    )

    def scorer(input_text: str, options: tuple[str, ...], mode: DecisionMode) -> Any:
        feed = _checked_feed(adapter.encode(input_text, options, mode), adapter)
        return adapter.postprocess(_checked_logits(runner(feed)), options, mode)

    return CallableDecisionBackend(identity=identity, scorer=scorer)


def check_decision_parity(
    fixtures: Sequence[DecisionRequest],
    reference: Any,
    candidate: Any,
    *,
    tolerance: float = DEFAULT_DECISION_PARITY_TOLERANCE,
    policy: DecisionAccessPolicy | None = None,
    calibration_profiles: Mapping[str, DecisionCalibrationProfile] | None = None,
) -> DecisionParityReport:
    """Decide every fixture with both backends and compare the decisions.

    Args:
        fixtures: Synthetic decision requests.
        reference: The source backend.
        candidate: The exported backend.
        tolerance: Largest absolute difference allowed between calibrated
            scores (option and level scores, confidence, margin and scalar).
        policy: Access policy for both backends.
        calibration_profiles: Calibration profiles for both backends.

    Returns:
        The parity report.

    Raises:
        DecisionExportError: ``clinician_mode_required`` outside an
            acknowledged clinician review scope, ``invalid_fixtures`` or
            ``invalid_tolerance`` for bad arguments, and
            ``reference_not_scored`` when the reference itself fails, is
            denied or is unsupported on a fixture, so parity cannot pass
            vacuously.
    """

    try:
        require_clinician_mode("decisions")
    except ClinicianModeError:
        raise DecisionExportError("clinician_mode_required") from None
    cases = _checked_fixtures(fixtures)
    tolerance = _checked_tolerance(tolerance)
    questions = state_matches = choice_matches = score_matches = 0
    max_delta = 0.0
    mismatched: list[int] = []
    for index, request in enumerate(cases):
        expected = decide(
            request,
            backend=reference,
            policy=policy,
            calibration_profiles=calibration_profiles,
        )
        if expected.state not in _SCORED_STATES:
            raise DecisionExportError("reference_not_scored")
        observed = decide(
            request,
            backend=candidate,
            policy=policy,
            calibration_profiles=calibration_profiles,
        )
        example_ok = True
        pairs = _question_pairs(request, expected, observed)
        for left, right in pairs:
            questions += 1
            same_state = left.state is right.state and left.code == right.code
            same_choice = (
                left.choice == right.choice
                and left.choices == right.choices
                and _same_ranking(left, right, tolerance)
            )
            delta = _score_delta(left, right)
            max_delta = max(max_delta, delta)
            within = delta <= tolerance
            state_matches += same_state
            choice_matches += same_choice
            score_matches += within
            example_ok = example_ok and same_state and same_choice and within
        if not example_ok:
            mismatched.append(index)
    return DecisionParityReport(
        examples=len(cases),
        questions=questions,
        state_matches=state_matches,
        choice_matches=choice_matches,
        score_matches=score_matches,
        max_abs_score_delta=max_delta,
        tolerance=tolerance,
        mismatched_examples=tuple(mismatched),
    )


def export_decision_onnx(
    model: Any,
    adapter: DecisionGraphAdapter,
    output_dir: str | Path,
    *,
    backend_id: str,
    model_id: str,
    revision: str,
    license_id: str,
    fixtures: Sequence[DecisionRequest] | None = None,
    tolerance: float = DEFAULT_DECISION_PARITY_TOLERANCE,
    opset: int = DECISION_ONNX_OPSET,
    policy: DecisionAccessPolicy | None = None,
    calibration_profiles: Mapping[str, DecisionCalibrationProfile] | None = None,
    reference_runner: GraphRunner | None = None,
    exporter: GraphExporter | None = None,
    session_factory: SessionFactory | None = None,
) -> DecisionExportResult:
    """Export a caller-supplied decision model and keep it only on parity.

    Args:
        model: Local PyTorch module whose ``forward`` takes the adapter's
            input tensors by name and returns ``logits``.
        adapter: Pre- and post-processing around the graph.
        output_dir: Directory for ``decision.onnx`` and the manifest. Neither
            file may exist yet.
        backend_id: Backend identifier recorded in the manifest.
        model_id: Model identifier recorded in the manifest.
        revision: Model revision recorded in the manifest.
        license_id: License of the separately acquired weights.
        fixtures: Synthetic parity requests; the bundled
            :func:`synthetic_decision_parity_fixtures` when ``None``.
        tolerance: Largest allowed calibrated-score difference.
        opset: ONNX opset for the export.
        policy: Access policy for parity decisions.
        calibration_profiles: Calibration profiles for parity decisions.
        reference_runner: Runs the source model on one feed; by default the
            module under ``torch.no_grad()``.
        exporter: ``exporter(model, feed, path, input_names=, output_names=,
            dynamic_axes=, opset=)`` writes the graph; by default
            ``torch.onnx.export`` followed by the ONNX checker.
        session_factory: ``session_factory(path, input_names)`` returns a
            runner for the exported graph; by default an ONNX Runtime CPU
            session whose tensor names are checked.

    Returns:
        The graph and manifest paths, the manifest and the parity report.

    Raises:
        DecisionExportError: ``output_exists``, ``export_failed``,
            ``io_contract_mismatch``, ``decision_parity_failed`` (with the
            report attached) or any code from :func:`check_decision_parity`.
            Nothing is left in ``output_dir`` on failure.
        MissingOptionalDependencyError: When a default step needs the ``onnx``
            extra and it is not installed.
    """

    if not isinstance(adapter, DecisionGraphAdapter):
        raise TypeError("adapter must be a DecisionGraphAdapter")
    if type(opset) is not int or not 13 <= opset <= 23:
        raise DecisionExportError("invalid_opset")
    tolerance = _checked_tolerance(tolerance)
    cases = _checked_fixtures(
        synthetic_decision_parity_fixtures() if fixtures is None else fixtures
    )
    try:
        require_clinician_mode("decisions")
    except ClinicianModeError:
        raise DecisionExportError("clinician_mode_required") from None
    identity = {
        "backend_id": backend_id,
        "model_id": model_id,
        "revision": revision,
        "license_id": license_id,
    }
    reference = decision_graph_backend(
        adapter,
        reference_runner or _torch_runner(model, adapter.input_names),
        runtime=REFERENCE_RUNTIME,
        **identity,
    )
    destination = Path(output_dir)
    graph_path = destination / DECISION_ONNX_FILENAME
    manifest_path = destination / DECISION_ONNX_MANIFEST_FILENAME
    created = not destination.exists()
    destination.mkdir(parents=True, exist_ok=True)
    if graph_path.exists() or manifest_path.exists():
        raise DecisionExportError("output_exists")
    staging = destination / f".decision-export-{uuid.uuid4().hex}"
    staging.mkdir()
    succeeded = False
    try:
        staged_graph = staging / DECISION_ONNX_FILENAME
        first = cases[0]
        sample = _checked_feed(
            adapter.encode(first.input_text, first.options or first.levels, first.mode)
            if first.mode is not DecisionMode.QUESTION_SET
            else _first_question_feed(adapter, first),
            adapter,
        )
        try:
            (exporter or _torch_exporter)(
                model,
                sample,
                staged_graph,
                input_names=adapter.input_names,
                output_names=(DECISION_ONNX_OUTPUT_NAME,),
                dynamic_axes=_dynamic_axes(adapter.input_names),
                opset=opset,
            )
        except (DecisionExportError, ImportError):
            raise
        except Exception:
            raise DecisionExportError("export_failed") from None
        if not staged_graph.is_file():
            raise DecisionExportError("export_failed")
        try:
            runner = (session_factory or _onnxruntime_session)(
                staged_graph, adapter.input_names
            )
        except (DecisionExportError, ImportError):
            raise
        except Exception:
            # Runtime messages can name the staging path; keep only a code.
            raise DecisionExportError("session_failed") from None
        candidate = decision_graph_backend(
            adapter, runner, runtime=ONNX_RUNTIME, **identity
        )
        report = check_decision_parity(
            cases,
            reference,
            candidate,
            tolerance=tolerance,
            policy=policy,
            calibration_profiles=calibration_profiles,
        )
        if not report.passed:
            raise DecisionExportError("decision_parity_failed", report)
        files = sorted(item for item in staging.iterdir() if item.is_file())
        if any((destination / item.name).exists() for item in files):
            raise DecisionExportError("output_exists")
        digests = [_file_digest(item) for item in files]
        manifest = _manifest(
            adapter=adapter,
            identity=identity,
            opset=opset,
            files=digests,
            fixtures=cases,
            report=report,
        )
        for item in files:
            os.replace(item, destination / item.name)
        try:
            with manifest_path.open("x", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
                handle.write("\n")
        except Exception:
            for item in files:
                (destination / item.name).unlink(missing_ok=True)
            raise
        succeeded = True
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if created and not succeeded:
            try:
                destination.rmdir()
            except OSError:
                pass
    return DecisionExportResult(
        graph_path=graph_path,
        manifest_path=manifest_path,
        manifest=manifest,
        report=report,
    )


def _checked_fixtures(
    fixtures: Sequence[DecisionRequest],
) -> tuple[DecisionRequest, ...]:
    if isinstance(fixtures, (str, bytes)) or not isinstance(fixtures, Sequence):
        raise DecisionExportError("invalid_fixtures")
    cases = tuple(fixtures)
    if not 1 <= len(cases) <= MAX_DECISION_PARITY_FIXTURES or not all(
        isinstance(item, DecisionRequest) for item in cases
    ):
        raise DecisionExportError("invalid_fixtures")
    return cases


def _checked_tolerance(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not 0.0 <= value <= 0.5
    ):
        raise DecisionExportError("invalid_tolerance")
    return float(value)


def _checked_feed(feed: Any, adapter: DecisionGraphAdapter) -> dict[str, list]:
    if not isinstance(feed, Mapping) or set(feed) != set(adapter.input_names):
        raise DecisionExportError("io_contract_mismatch")
    checked: dict[str, list] = {}
    width: int | None = None
    rows: int | None = None
    for name in adapter.input_names:
        value = feed[name]
        matrix = value.tolist() if hasattr(value, "tolist") else value
        if (
            isinstance(matrix, (str, bytes))
            or not isinstance(matrix, Sequence)
            or not matrix
        ):
            raise DecisionExportError("io_contract_mismatch")
        normalized = []
        for row in matrix:
            if (
                isinstance(row, (str, bytes))
                or not isinstance(row, Sequence)
                or not row
            ):
                raise DecisionExportError("io_contract_mismatch")
            if not all(type(item) is int for item in row):
                raise DecisionExportError("io_contract_mismatch")
            normalized.append(list(row))
        lengths = {len(row) for row in normalized}
        if len(lengths) != 1:
            raise DecisionExportError("io_contract_mismatch")
        if rows is None:
            rows, width = len(normalized), lengths.pop()
        elif rows != len(normalized) or width != lengths.pop():
            raise DecisionExportError("io_contract_mismatch")
        checked[name] = normalized
    return checked


def _checked_logits(value: Any) -> Logits:
    matrix = value.tolist() if hasattr(value, "tolist") else value
    if isinstance(matrix, (str, bytes)) or not isinstance(matrix, Sequence):
        raise DecisionExportError("io_contract_mismatch")
    rows: Logits = []
    for row in matrix:
        if isinstance(row, (int, float)) and not isinstance(row, bool):
            row = [row]
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise DecisionExportError("io_contract_mismatch")
        floats = []
        for item in row:
            if isinstance(item, bool) or not isinstance(item, int | float):
                raise DecisionExportError("io_contract_mismatch")
            if not math.isfinite(item):
                raise DecisionExportError("io_contract_mismatch")
            floats.append(float(item))
        rows.append(floats)
    if not rows:
        raise DecisionExportError("io_contract_mismatch")
    return rows


def _first_question_feed(adapter: DecisionGraphAdapter, request: DecisionRequest):
    question = request.questions[0]
    return adapter.encode(
        request.input_text, question.options or question.levels, question.mode
    )


def _question_pairs(
    request: DecisionRequest,
    expected: DecisionResult,
    observed: DecisionResult,
) -> list[tuple[DecisionQuestionResult, DecisionQuestionResult]]:
    question_id = request.question_id or DEFAULT_QUESTION_ID
    left = expected.question_results(question_id)
    right = observed.question_results(question_id)
    if len(left) != len(right):
        raise DecisionExportError("decision_parity_failed")
    return list(zip(left, right, strict=True))


def _same_ranking(
    left: DecisionQuestionResult,
    right: DecisionQuestionResult,
    tolerance: float,
) -> bool:
    """Compare ``ordered_preference`` rankings, allowing reordered near-ties.

    Other modes decide by their choices only, so their rankings are not
    compared. A candidate ranking matches when it never places an option above
    one the reference scored more than ``tolerance`` higher.
    """

    if (
        left.mode is not DecisionMode.ORDERED_PREFERENCE
        or left.ranking == right.ranking
    ):
        return True
    if sorted(left.ranking) != sorted(right.ranking):
        return False
    reference = {item["option"]: float(item["score"]) for item in left.option_scores}
    return all(
        reference[upper] >= reference[lower] - tolerance
        for upper, lower in zip(right.ranking, right.ranking[1:], strict=False)
    )


def _score_delta(left: DecisionQuestionResult, right: DecisionQuestionResult) -> float:
    pairs: list[tuple[float | None, float | None]] = [
        (left.confidence, right.confidence),
        (left.margin, right.margin),
        (left.scalar_score, right.scalar_score),
        (left.expected_level, right.expected_level),
    ]
    for name in ("option_scores", "level_scores"):
        one, two = getattr(left, name), getattr(right, name)
        if len(one) != len(two):
            return math.inf
        pairs.extend(
            (float(a["score"]), float(b["score"]))
            for a, b in zip(one, two, strict=True)
        )
    delta = 0.0
    for a, b in pairs:
        if a is None and b is None:
            continue
        if a is None or b is None:
            return math.inf
        delta = max(delta, abs(float(a) - float(b)))
    return delta


def _dynamic_axes(input_names: tuple[str, ...]) -> dict[str, dict[int, str]]:
    axes: dict[str, dict[int, str]] = {
        name: {0: "batch", 1: "sequence"} for name in input_names
    }
    axes[DECISION_ONNX_OUTPUT_NAME] = {0: "batch"}
    return axes


def _file_digest(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    return {"path": path.name, "sha256": digest.hexdigest(), "bytes": size}


def _fixture_digest(fixtures: Sequence[DecisionRequest]) -> str:
    canonical = json.dumps(
        [item.to_dict() for item in fixtures],
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


def _manifest(
    *,
    adapter: DecisionGraphAdapter,
    identity: Mapping[str, str],
    opset: int,
    files: Sequence[Mapping[str, Any]],
    fixtures: Sequence[DecisionRequest],
    report: DecisionParityReport,
) -> dict[str, Any]:
    modes = sorted({item.mode.value for item in fixtures})
    return {
        "format": DECISION_ONNX_FORMAT,
        "schema_version": DECISION_ONNX_SCHEMA_VERSION,
        "backend": {
            **identity,
            "kind": adapter.kind.value,
            "reference_runtime": REFERENCE_RUNTIME,
            "runtime": ONNX_RUNTIME,
        },
        "graph": {
            "filename": DECISION_ONNX_FILENAME,
            "opset": opset,
            "input_names": list(adapter.input_names),
            "output_names": [DECISION_ONNX_OUTPUT_NAME],
            "dynamic_axes": ["batch", "sequence"],
            "execution_provider": "CPUExecutionProvider",
        },
        "files": [dict(item) for item in files],
        "fixtures": {
            "count": len(fixtures),
            "modes": modes,
            "digest": _fixture_digest(fixtures),
        },
        "parity": report.to_dict(),
        "contains_source_text": False,
        "clinical_use": "requires_human_review",
    }


def _torch_runner(model: Any, input_names: tuple[str, ...]) -> GraphRunner:
    try:
        import torch
    except ImportError as exc:
        raise_missing_backend(
            "onnx", feature="Running a decision model reference", cause=exc
        )

    def run(feed: Feed) -> Any:
        tensors = {
            name: torch.tensor(feed[name], dtype=torch.long) for name in input_names
        }
        with torch.no_grad():
            output = model(**tensors)
        logits = getattr(output, "logits", output)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        return logits.detach().cpu().float().tolist()

    return run


def _torch_exporter(
    model: Any,
    feed: Feed,
    path: Path,
    *,
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    dynamic_axes: Mapping[str, Mapping[int, str]],
    opset: int,
) -> None:
    try:
        import torch
    except ImportError as exc:
        raise_missing_backend(
            "onnx", feature="Exporting decision models to ONNX", cause=exc
        )
    from openmed.onnx.convert import _check_onnx_model, _consolidate_external_onnx_data

    example = tuple(torch.tensor(feed[name], dtype=torch.long) for name in input_names)
    with torch.no_grad():
        torch.onnx.export(
            model,
            example,
            str(path),
            input_names=list(input_names),
            output_names=list(output_names),
            dynamic_axes={key: dict(value) for key, value in dynamic_axes.items()},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    _consolidate_external_onnx_data(path)
    _check_onnx_model(path)


def _onnxruntime_session(path: Path, input_names: tuple[str, ...]) -> GraphRunner:
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError as exc:
        raise_missing_backend(
            "onnx", feature="Checking decision ONNX parity", cause=exc
        )
    options = ort.SessionOptions()
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    observed_inputs = tuple(item.name for item in session.get_inputs())
    observed_outputs = tuple(item.name for item in session.get_outputs())
    if observed_inputs != input_names or observed_outputs != (
        DECISION_ONNX_OUTPUT_NAME,
    ):
        raise DecisionExportError("io_contract_mismatch")

    def run(feed: Feed) -> Any:
        arrays = {name: np.asarray(feed[name], dtype=np.int64) for name in input_names}
        (logits,) = session.run([DECISION_ONNX_OUTPUT_NAME], arrays)
        return logits.tolist()

    return run


__all__ = [
    "DECISION_ONNX_FILENAME",
    "DECISION_ONNX_FORMAT",
    "DECISION_ONNX_MANIFEST_FILENAME",
    "DECISION_ONNX_OPSET",
    "DECISION_ONNX_OPTIONAL_INPUTS",
    "DECISION_ONNX_OUTPUT_NAME",
    "DECISION_ONNX_REQUIRED_INPUTS",
    "DECISION_ONNX_SCHEMA_VERSION",
    "DEFAULT_DECISION_PARITY_TOLERANCE",
    "MAX_DECISION_PARITY_FIXTURES",
    "DecisionExportError",
    "DecisionExportResult",
    "DecisionGraphAdapter",
    "DecisionParityReport",
    "check_decision_parity",
    "decision_graph_backend",
    "export_decision_onnx",
    "synthetic_decision_parity_fixtures",
]

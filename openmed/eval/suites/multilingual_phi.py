"""Per-language PHI recall and critical leakage across supported PII languages.

The suite loads every per-language synthetic i18n golden fixture
(``openmed/eval/golden/fixtures/i18n/<lang>.jsonl``) together with the
multilingual ``openmed-synth`` rows, runs one model runner over them through the
standard harness, and adds a ``per_language`` section to the usual
:class:`~openmed.eval.report.BenchmarkReport` metrics.

Each language with at least :data:`MULTILINGUAL_PHI_FIXTURE_FLOOR` fixtures is
scored on:

* ``direct_identifier_recall``: grapheme recall over gold spans whose label is
  in the release-gate G1/G2 set (:data:`openmed.eval.quant_delta.G1_G2_LABELS`);
* ``character_recall``: grapheme recall over every gold span;
* ``critical_leakage``: gold graphemes of the release-gate critical labels that
  no same-label prediction covers, as a rate and a count;
* ``exact_span_f1``: strict label-aware span F1.

Every supported PII language appears in the section. A language under the
fixture floor, including one with no fixtures, is reported as
``insufficient_fixtures`` with its fixture count instead of a score, so a thin
fixture set is never read as evidence. The report carries counts, rates and
fixture identifiers only, never fixture text.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Final, Iterable, Mapping, Sequence

from openmed.core.pii_i18n import SUPPORTED_LANGUAGES
from openmed.eval.calibrate import DEFAULT_CRITICAL_LEAKAGE_LABELS
from openmed.eval.golden.loader import list_fixture_paths, load_benchmark_fixtures
from openmed.eval.harness import (
    BenchmarkFixture,
    ModelRunner,
    default_model_runner,
    run_benchmark,
)
from openmed.eval.metrics import compute_character_recall, compute_exact_span_f1
from openmed.eval.quant_delta import G1_G2_LABELS
from openmed.eval.report import BenchmarkReport
from openmed.eval.suites.openmed_synth import (
    OPENMED_SYNTH,
    OPENMED_SYNTH_DEFAULT_CORPUS_SIZE,
    OPENMED_SYNTH_DEFAULT_SEED,
    load_openmed_synth_fixtures,
)

MULTILINGUAL_PHI: Final = "multilingual_phi"
MULTILINGUAL_PHI_FIXTURE_FLOOR: Final = 3
I18N_FIXTURE_DIR: Final = (
    Path(__file__).resolve().parents[1] / "golden" / "fixtures" / "i18n"
)
DIRECT_IDENTIFIER_LABELS: Final = G1_G2_LABELS
CRITICAL_LEAKAGE_LABELS: Final = DEFAULT_CRITICAL_LEAKAGE_LABELS
SCORED: Final = "scored"
INSUFFICIENT_FIXTURES: Final = "insufficient_fixtures"


def load_multilingual_phi_fixtures(
    *,
    i18n_path: str | Path | None = None,
    seed: int = OPENMED_SYNTH_DEFAULT_SEED,
    corpus_size: int = OPENMED_SYNTH_DEFAULT_CORPUS_SIZE,
) -> list[BenchmarkFixture]:
    """Load the i18n golden fixtures and the ``openmed-synth`` rows.

    Args:
        i18n_path: Directory of per-language i18n JSONL fixtures. Defaults to
            the packaged ``openmed/eval/golden/fixtures/i18n`` directory.
        seed: ``openmed-synth`` generation seed.
        corpus_size: Number of ``openmed-synth`` rows to generate.

    Returns:
        Validated synthetic fixtures, i18n fixtures first, each tagged with
        its language.
    """

    directory = Path(i18n_path) if i18n_path is not None else I18N_FIXTURE_DIR
    i18n = [
        fixture
        for path in list_fixture_paths(directory)
        if path.suffix == ".jsonl"
        for fixture in load_benchmark_fixtures(path)
    ]
    synth = load_openmed_synth_fixtures(seed=seed, corpus_size=corpus_size)
    return [*i18n, *synth]


def multilingual_phi_suite_metadata(
    *,
    fixtures: Sequence[BenchmarkFixture] | None = None,
    i18n_path: str | Path | None = None,
    seed: int = OPENMED_SYNTH_DEFAULT_SEED,
    corpus_size: int = OPENMED_SYNTH_DEFAULT_CORPUS_SIZE,
) -> dict[str, Any]:
    """Return value-free suite metadata: sources, label sets and counts.

    Args:
        fixtures: Fixtures to describe; loaded from the defaults when omitted.
        i18n_path: i18n fixture directory used when loading.
        seed: ``openmed-synth`` seed used when loading.
        corpus_size: ``openmed-synth`` size used when loading.

    Returns:
        JSON-compatible metadata without fixture text.
    """

    if fixtures is None:
        fixtures = load_multilingual_phi_fixtures(
            i18n_path=i18n_path, seed=seed, corpus_size=corpus_size
        )
    counts = Counter(fixture.language for fixture in fixtures)
    return {
        "suite": MULTILINGUAL_PHI,
        "task": "clinical_deidentification",
        "sources": ["i18n_golden_fixtures", OPENMED_SYNTH],
        "openmed_synth_seed": seed,
        "openmed_synth_corpus_size": corpus_size,
        "fixture_counts_by_language": dict(sorted(counts.items())),
        "fixture_floor": MULTILINGUAL_PHI_FIXTURE_FLOOR,
        "supported_languages": sorted(SUPPORTED_LANGUAGES),
        "direct_identifier_labels": sorted(DIRECT_IDENTIFIER_LABELS),
        "critical_leakage_labels": sorted(CRITICAL_LEAKAGE_LABELS),
        "synthetic": True,
        "contains_real_phi": False,
        "requires_credentials": False,
    }


def score_multilingual_phi(
    fixtures: Sequence[BenchmarkFixture],
    predictions: Mapping[str, Iterable[Any]],
) -> dict[str, dict[str, Any]]:
    """Score predictions per language.

    Args:
        fixtures: Fixtures that were run.
        predictions: Predicted spans keyed by fixture id; every fixture needs
            an entry.

    Returns:
        One entry per supported PII language and per fixture language, sorted
        by language code. Languages under the fixture floor carry only
        ``status`` and ``fixture_count``.

    Raises:
        ValueError: If a fixture has no predictions entry.
    """

    missing = [f.fixture_id for f in fixtures if f.fixture_id not in predictions]
    if missing:
        raise ValueError(f"predictions are missing for {len(missing)} fixture(s)")
    by_language: dict[str, list[BenchmarkFixture]] = {
        language: [] for language in SUPPORTED_LANGUAGES
    }
    for fixture in fixtures:
        by_language.setdefault(fixture.language, []).append(fixture)
    return {
        language: _score_language(rows, predictions)
        for language, rows in sorted(by_language.items())
    }


def run_multilingual_phi_benchmark(
    *,
    model_name: str,
    device: str = "cpu",
    runner: ModelRunner | None = None,
    fixtures: Sequence[BenchmarkFixture] | None = None,
    i18n_path: str | Path | None = None,
    seed: int = OPENMED_SYNTH_DEFAULT_SEED,
    corpus_size: int = OPENMED_SYNTH_DEFAULT_CORPUS_SIZE,
    generated_at: str | None = None,
) -> BenchmarkReport:
    """Run one model over the suite and add a ``per_language`` metrics section.

    The model runs once per fixture through :func:`run_benchmark`, so the
    report keeps the standard aggregate metrics. Without ``runner`` the local
    PII runtime is used, and model assets must already be available offline.

    Args:
        model_name: Model to evaluate.
        device: Device tier recorded in the report.
        runner: Optional injected runner with the harness signature.
        fixtures: Pre-loaded fixtures; loaded from the defaults when omitted.
        i18n_path: i18n fixture directory used when loading.
        seed: ``openmed-synth`` seed used when loading.
        corpus_size: ``openmed-synth`` size used when loading.
        generated_at: Optional report timestamp.

    Returns:
        The benchmark report with ``metrics["per_language"]``.
    """

    if fixtures is None:
        fixtures = load_multilingual_phi_fixtures(
            i18n_path=i18n_path, seed=seed, corpus_size=corpus_size
        )
    model_runner = runner if runner is not None else _local_model_runner()
    predictions: dict[str, list[Any]] = {}

    def capturing_runner(fixture: BenchmarkFixture, name: str, tier: str) -> list[Any]:
        predicted = list(model_runner(fixture, name, tier))
        predictions[fixture.fixture_id] = predicted
        return predicted

    report = run_benchmark(
        fixtures,
        suite=MULTILINGUAL_PHI,
        model_name=model_name,
        device=device,
        runner=capturing_runner,
        generated_at=generated_at,
        metadata=multilingual_phi_suite_metadata(
            fixtures=fixtures, seed=seed, corpus_size=corpus_size
        ),
    )
    per_language = score_multilingual_phi(fixtures, predictions)
    return replace(report, metrics={**report.metrics, "per_language": per_language})


def _local_model_runner() -> ModelRunner:
    loader: Any | None = None

    def run(fixture: BenchmarkFixture, model_name: str, device: str) -> Any:
        nonlocal loader
        if loader is None:
            from openmed.core.models import ModelLoader

            loader = ModelLoader()
        return default_model_runner(fixture, model_name, device, loader=loader)

    return run


def _score_language(
    fixtures: Sequence[BenchmarkFixture],
    predictions: Mapping[str, Iterable[Any]],
) -> dict[str, Any]:
    if len(fixtures) < MULTILINGUAL_PHI_FIXTURE_FLOOR:
        return {"status": INSUFFICIENT_FIXTURES, "fixture_count": len(fixtures)}
    direct = [0, 0]
    characters = [0, 0]
    critical = [0, 0]
    true_positives = false_positives = false_negatives = 0
    for fixture in fixtures:
        predicted = list(predictions[fixture.fixture_id])
        for tally, labels in (
            (direct, DIRECT_IDENTIFIER_LABELS),
            (characters, None),
            (critical, CRITICAL_LEAKAGE_LABELS),
        ):
            gold = [
                span
                for span in fixture.gold_spans
                if labels is None or span.label in labels
            ]
            recall = compute_character_recall(
                gold,
                predicted,
                default_language=fixture.language,
                source_text=fixture.text,
            )
            tally[0] += int(recall.numerator)
            tally[1] += int(recall.denominator)
        span_f1 = compute_exact_span_f1(
            fixture.gold_spans,
            predicted,
            default_language=fixture.language,
            source_text=fixture.text,
        )
        true_positives += span_f1.true_positives
        false_positives += span_f1.false_positives
        false_negatives += span_f1.false_negatives
    leaked = critical[1] - critical[0]
    return {
        "status": SCORED,
        "fixture_count": len(fixtures),
        "direct_identifier_recall": _rate(*direct),
        "character_recall": _rate(*characters),
        "critical_leakage": {
            "rate": leaked / critical[1] if critical[1] else 0.0,
            "leaked_chars": leaked,
            "critical_chars": critical[1],
        },
        "exact_span_f1": _span_f1(true_positives, false_positives, false_negatives),
    }


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "rate": numerator / denominator if denominator else 1.0,
        "numerator": numerator,
        "denominator": denominator,
    }


def _span_f1(
    true_positives: int, false_positives: int, false_negatives: int
) -> dict[str, Any]:
    predicted = true_positives + false_positives
    gold = true_positives + false_negatives
    precision = true_positives / predicted if predicted else 1.0
    recall = true_positives / gold if gold else 1.0
    total = precision + recall
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / total if total else 0.0,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


__all__ = [
    "CRITICAL_LEAKAGE_LABELS",
    "DIRECT_IDENTIFIER_LABELS",
    "I18N_FIXTURE_DIR",
    "INSUFFICIENT_FIXTURES",
    "MULTILINGUAL_PHI",
    "MULTILINGUAL_PHI_FIXTURE_FLOOR",
    "SCORED",
    "load_multilingual_phi_fixtures",
    "multilingual_phi_suite_metadata",
    "run_multilingual_phi_benchmark",
    "score_multilingual_phi",
]

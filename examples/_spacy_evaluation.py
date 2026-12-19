"""Offline pipeline execution and independent ConText controls."""

import hashlib
import warnings
from collections import Counter, defaultdict
from importlib.metadata import version
from unittest.mock import patch

import openmed
from examples._spacy_observations import (
    checkpoint_digest,
    loaded_model,
    observed_document,
)
from examples._spacy_operating_points import comparison_policies, score_replays
from examples._spacy_scores import (
    FLAGS,
    Totals,
    operating_point,
    score_attributes,
    score_document,
)
from openmed.core.results import AnalyzeResult, EntityPrediction


def make_pipeline(model, cutoff, context):
    """Construct the actual clinical pipeline, omitting ConText in external mode."""
    import spacy

    from openmed.interop import spacy_component  # noqa: F401

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    nlp.add_pipe(
        "openmed_ner", config=dict(model_name=model, confidence_threshold=cutoff)
    )
    if context:
        import medspacy  # noqa: F401

        nlp.add_pipe("medspacy_context")
    return nlp


def _targets(doc, context):
    if context:
        graph = doc._.context_graph

        def keys(spans):
            return Counter((s.start_char, s.end_char, s.label_) for s in spans)

        if graph is None or keys(graph.targets) != keys(doc.ents):
            raise RuntimeError("ConText target mismatch.")
    rows = []
    for ent in doc.ents:
        row = dict(start=ent.start_char, end=ent.end_char, label=ent.label_)
        if context:
            for flag in FLAGS:
                value = getattr(ent._, flag)
                if type(value) is not bool:
                    raise RuntimeError("Missing context attribute.")
                row[flag] = value
        rows.append(row)
    return rows


def _gold_pipeline():
    return make_pipeline("disease_detection_superclinical", 0, True)


def gold_context(nlp, row, totals, control=None):
    """Score direct gold targets and the same mentions injected before projection."""
    from openmed.interop import _spacy_ner

    text, gold = row["text"], row["mentions"]
    direct = nlp.make_doc(text)
    direct.ents = [
        direct.char_span(m["start"], m["end"], label=m["label"]) for m in gold
    ]
    nlp.get_pipe("sentencizer")(direct)
    nlp.get_pipe("medspacy_context")(direct)
    expected = _targets(direct, True)
    totals.add("direct", score_attributes(gold, expected))
    entities = [
        EntityPrediction(
            text[m["start"] : m["end"]], m["label"], 1, m["start"], m["end"]
        )
        for m in gold
    ]
    result = AnalyzeResult(text, entities, "", "")
    control = control or _gold_pipeline()
    with (
        patch.object(_spacy_ner, "_make_loader", return_value=object()),
        patch.object(
            _spacy_ner, "_load_analyzer", return_value=lambda *a, **kw: result
        ),
        warnings.catch_warnings(),
    ):
        warnings.filterwarnings("ignore", message="openmed_ner coverage=unknown")
        projected = control(text)
    actual = _targets(projected, True)
    # doc.ents is in document order. Compare each mention and its flags
    # before pooling, since opposite scope errors can cancel in totals.
    if actual != expected:
        raise RuntimeError("ConText changed for injected gold mentions.")
    totals.add("injected", score_attributes(gold, actual))
    totals.add("gold_projection", score_document(gold, _targets(projected, False)))


def _map(items):
    return [
        dict(item, label="CONDITION" if item["label"] == "DISEASE" else "UNMAPPED")
        for item in items
    ]


def _measure(nlp, row, totals, grid, external, control, policies=None):
    text, gold = row["text"], row["mentions"]
    if not external:
        gold_context(nlp, row, totals, control)
    doc, raw = observed_document(nlp, text)
    records = doc._.openmed_ner
    report = doc._.openmed_ner_report
    if len(records) != report["total"] or len(doc.ents) != report["counts"]["accepted"]:
        raise RuntimeError("Unreconciled predictions.")
    totals.observe(report)
    actual = _targets(doc, not external)
    accepted = [
        dict(r, start=r["projected_start"], end=r["projected_end"])
        for r in records
        if r["outcome"] == "accepted"
    ]
    if score_document(accepted, actual)["micro"]["tp"] != len(actual):
        raise RuntimeError("Projection mismatch.")
    cutoff = nlp.get_pipe("openmed_ner").selection_cutoff
    selected = [r for r in raw if r["score"] >= cutoff]
    totals.add("preservation", score_document(selected, accepted))
    if external:
        totals.add("raw", score_document(gold, _map(selected)))
        totals.add("projected", score_document(gold, _map(actual)))
        return
    totals.add("raw", score_document(gold, selected))
    totals.add("projected", score_document(gold, actual))
    totals.add("context", score_attributes(gold, actual))
    if row["split"] == "dev":
        score_replays(nlp, row, raw, _targets(doc, False), grid, policies, totals)


def evaluate(args, rows, digest):
    """Return aggregate scores for one operating point and disjoint splits."""
    external = bool(args.ncbi_test)
    model = str(args.model_dir.resolve()) if args.model_dir else args.model_name
    nlp = make_pipeline(model, args.reference_threshold, not external)
    pipe = nlp.get_pipe("openmed_ner")
    point, grid = operating_point(pipe, args.thresholds)
    versions = {"spacy": version("spacy"), "openmed": openmed.__version__}
    if not external:
        versions["medspacy"] = version("medspacy")
    policies = (
        {}
        if external or args.model_dir
        else comparison_policies(pipe.model, make_pipeline)
    )
    if policies:
        point["dev_comparison"] = policies
    if external:
        from examples._spacy_ncbi import source_metadata

        point.update(source_metadata())
    control = None if external else _gold_pipeline()
    splits = defaultdict(Totals)
    for row in rows:
        _measure(nlp, row, splits[row["split"]], grid, external, control, policies)
    checkpoint = checkpoint_digest(pipe)
    backend = (
        "onnxruntime"
        if getattr(loaded_model(pipe), "model_path", None) is not None
        else "transformers"
    )
    for key in (backend, "tokenizers"):
        versions[key] = version(key)
    return dict(
        schema_version=1,
        versions=versions,
        fixture_sha256=digest,
        checkpoint_sha256=checkpoint,
        model_reference=checkpoint
        if args.model_dir
        else hashlib.sha256(pipe.model.encode()).hexdigest(),
        **point,
        splits={k: v.summary() for k, v in splits.items()},
        limitations=[
            "upstream_filtering",
            "uncalibrated",
            "training_overlap_unknown" if external else "synthetic_only",
        ],
    )

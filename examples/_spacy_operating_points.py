"""Validate CLI model choices and compare selection policies without reinference."""

from pathlib import Path

from examples._spacy_scores import registry_cutoff, score_document
from openmed.core.config import get_config
from openmed.interop._spacy_ner_config import _resolve
from openmed.interop._spacy_ner_projection import select


def validate_model(args):
    """Reject unusable model choices before reading any evaluation data."""
    if args.model_dir:
        if args.reference_threshold is None or not args.model_dir.is_dir():
            raise ValueError("Local model requires an explicit cutoff.")
        return
    name, _ = _resolve(args.model_name, get_config().default_org)
    if Path(name).exists():
        raise ValueError("Use the directory option for local checkpoints.")
    args.model_name = args.model_name.strip()
    if args.reference_threshold is None and registry_cutoff(name) is None:
        raise ValueError("Model requires an explicit cutoff.")


def comparison_policies(model, make_pipeline):
    """Resolve automatic and equal explicit policies for a registered model."""
    recommendation = registry_cutoff(model)
    if recommendation is None:
        return {}
    policies = {}
    for source, threshold in (("registry", None), ("explicit", recommendation)):
        pipe = make_pipeline(model, threshold, False).get_pipe("openmed_ner")
        if pipe.cutoff_source != source or pipe.selection_cutoff != recommendation:
            raise RuntimeError("Registry cutoff resolution mismatch.")
        policies[source] = pipe.selection_cutoff
    return policies


def _project(nlp, text, raw, cutoff):
    replay = [dict(r, outcome=None) for r in raw if r["score"] > 0]
    winners, _ = select(nlp.make_doc(text), replay, "strict", cutoff, False)
    return [dict(start=s.start_char, end=s.end_char, label=s.label_) for s in winners]


def score_replays(nlp, row, raw, actual, grid, policies, totals):
    """Reselect from valid raw candidates for every development cutoff."""
    text, gold = row["text"], row["mentions"]
    cutoff = nlp.get_pipe("openmed_ner").selection_cutoff
    for value in grid:
        output = _project(nlp, text, raw, value)
        totals.add(f"raw@{value}", score_document(gold, raw, value))
        totals.add(f"replay@{value}", score_document(gold, output))
        if value == cutoff and output != actual:
            raise RuntimeError("Explicit replay mismatch.")
    if policies:
        outputs = {}
        for source, value in policies.items():
            output = _project(nlp, text, raw, value)
            totals.add(f"{source}@{value}", score_document(gold, output))
            outputs[source] = output
        if outputs["registry"] != outputs["explicit"]:
            raise RuntimeError("Registry and explicit projections disagree.")

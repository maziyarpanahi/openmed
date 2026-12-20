"""Validate and select analyzer predictions in original character coordinates."""

import warnings

from openmed.core.errors import InferenceError, InputError

STRUCTURAL = (
    "invalid_span",
    "invalid_label",
    "invalid_score",
    "zero_score",
    "unaligned",
)
OUTCOMES = (
    *STRUCTURAL,
    "below_threshold",
    "blocked",
    "existing_overlap",
    "prediction_overlap",
    "accepted",
)


def select(doc, records, mode, cutoff, overwrite):
    """Project each retained mention independently before resolving conflicts."""
    from .spacy_component import OpenMedPiiSpan, _project_spans

    existing = list(doc.ents)
    occupied = {t.i for e in existing for t in e}
    aligned = []
    for record in records:
        if record["outcome"]:
            continue
        if record["score"] < cutoff:
            record["outcome"] = "below_threshold"
            continue
        raw = OpenMedPiiSpan(
            record["label"], record["start"], record["end"], record["score"]
        )
        spans = _project_spans(doc, [raw], alignment_mode=mode)
        if not spans:
            record["outcome"] = "unaligned"
            continue
        span = spans[0]
        record.update(
            projected_start=span.start_char,
            projected_end=span.end_char,
            boundary_changed=(span.start_char, span.end_char) != (raw.start, raw.end),
        )
        if any(t.ent_iob_ == "B" and not t.ent_type for t in span):
            record["outcome"] = "blocked"
        elif not overwrite and any(t.i in occupied for t in span):
            record["outcome"] = "existing_overlap"
        else:
            aligned.append((span, record))

    def rank(pair):
        span, record = pair
        return -len(span), span.start, -record["score"], record["index"]

    winners = []
    covered = set()
    for span, record in sorted(aligned, key=rank):
        if any(t.i in covered for t in span):
            record["outcome"] = "prediction_overlap"
        else:
            record["outcome"] = "accepted"
            covered.update(range(span.start, span.end))
            winners.append(span)
    displaced = [e for e in existing if any(t.i in covered for t in e)]
    return sorted(winners, key=lambda e: e.start), displaced


def _validate_existing_iob(doc):
    previous = 0
    for token in doc:
        tag, kind = token.ent_iob_, token.ent_type
        if tag == "I" and (not kind or kind != previous):
            raise InputError("Inconsistent entity annotations.")
        previous = kind if tag in ("B", "I") else 0


def _apply_annotations(doc, winners, displaced, records, report):
    columns = ["ENT_IOB", "ENT_TYPE", "ENT_ID", "ENT_KB_ID"]
    before = doc.to_array(columns)
    keys = [("._.", name, None, None) for name in ("openmed_ner", "openmed_ner_report")]
    missing = object()
    saved = {key: doc.user_data.get(key, missing) for key in keys}
    try:
        if winners:
            new = {t.i for e in winners for t in e}
            old = {t.i for e in displaced for t in e}
            residuals = [doc[i : i + 1] for i in sorted(old - new)]
            doc.set_ents(winners, outside=residuals, default="unmodified")
            affected = new | old
            for i in affected:
                doc[i].ent_id = 0
                doc[i].ent_kb_id = 0
            untouched = [t.i for t in doc if t.i not in affected]
            if not (doc.to_array(columns)[untouched] == before[untouched]).all():
                raise InferenceError("Unexpected entity annotation change.")
        doc._.openmed_ner = records
        doc._.openmed_ner_report = report
    except BaseException:
        if winners:
            doc.from_array(columns, before)
        for key, value in saved.items():
            if value is missing:
                doc.user_data.pop(key, None)
            else:
                doc.user_data[key] = value
        raise


def _status(coverage, total, accepted, loss):
    if coverage == "not_applicable":
        return "blank"
    if coverage == "incomplete":
        return "partial"
    if coverage == "unknown":
        return "unverified"
    if not total:
        return "empty"
    if loss:
        return "partial" if accepted else "rejected"
    return "ok" if accepted else "filtered"


def project(doc, records, config, cutoff, coverage):
    """Publish one outcome per analyzer item, including policy rejections."""
    winners, displaced = select(
        doc, records, config.alignment_mode, cutoff, config.overwrite_ents
    )
    counts = dict.fromkeys(OUTCOMES, 0)
    for record in records:
        counts[record["outcome"]] += 1
    changed = sum(r["boundary_changed"] for r in records if r["outcome"] == "accepted")
    loss = sum(counts[key] for key in STRUCTURAL)
    state = coverage["state"]
    report = dict(
        status=_status(state, len(records), len(winners), loss),
        total=len(records),
        counts=counts,
        changed_boundaries=changed,
        replaced_entities=len(displaced),
        coverage=coverage,
    )
    if state in {"incomplete", "unknown"} or loss or changed:
        warnings.warn(
            f"openmed_ner coverage={state} structural_rejections={loss} changed_boundaries={changed}",
            UserWarning,
            stacklevel=3,
        )
    _apply_annotations(doc, winners, displaced, records, report)

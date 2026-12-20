"""Exact per-document scores and context confusion counts."""

from collections import Counter, defaultdict
from hashlib import sha256

from openmed.eval.metrics import EvalSpan, compute_exact_span_f1
from openmed.eval.threshold_sweep import sweep_confidence_thresholds

FLAGS = ("is_negated", "is_uncertain", "is_historical", "is_hypothetical", "is_family")


def summarize_counts(counts):
    """Compute rates from pooled counts, preserving undefined denominators."""
    tp, fp, fn = (counts.get(k, 0) for k in ("tp", "fp", "fn"))
    return {
        **counts,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def _key(row):
    return row["start"], row["end"], row["label"]


def _span(row):
    return EvalSpan(*_key(row), metadata={"confidence": row.get("score", 1.0)})


def _counts(gold, predictions, threshold):
    if threshold is None:
        m = compute_exact_span_f1(gold, predictions)
    else:
        m = sweep_confidence_thresholds(
            gold, predictions, thresholds=[threshold]
        ).curve_points[0]
    return Counter(tp=m.true_positives, fp=m.false_positives, fn=m.false_negatives)


def score_document(gold, predictions, threshold=None):
    """Score literal spans one-to-one, never matching across documents."""
    targets = list(map(_span, gold))
    mentions = list(map(_span, predictions))
    result = {"micro": _counts(targets, mentions, threshold)}
    for label in sorted({s.label for s in targets + mentions}):
        key = (
            label
            if label in ("DISEASE", "CONDITION")
            else sha256(label.encode()).hexdigest()
        )
        result[key] = _counts(
            [s for s in targets if s.label == label],
            [s for s in mentions if s.label == label],
            threshold,
        )
    return result


def score_attributes(gold, predictions):
    """Separate recognition misses from errors on matched context targets."""
    remaining = defaultdict(list)
    for item in predictions:
        remaining[_key(item)].append(item)
    scores = {
        flag: Counter(tn=0, unmatched=0, excluded=0, unsupported=0) for flag in FLAGS
    }
    joint = scores["joint"] = Counter(excluded=0, missed=0, extra=0)
    for item in gold:
        matches = remaining[_key(item)]
        pred = matches.pop() if matches else None
        comparisons = []
        for flag in FLAGS:
            counts = scores[flag]
            value = item.get(flag)
            if value is None:
                counts["excluded"] += 1
            elif pred is None:
                counts["unmatched"] += 1
            elif type(pred.get(flag)) is not bool:
                counts["unsupported"] += 1
                comparisons.append(False)
            else:
                same = value == pred[flag]
                comparisons.append(same)
                counts[
                    ("tp" if value else "tn") if same else ("fn" if value else "fp")
                ] += 1
        if all(item.get(k) is None for k in FLAGS):
            joint["excluded"] += 1
        elif pred is None:
            joint["missed"] += 1
            joint["fn"] += 1
        elif all(comparisons):
            joint["tp"] += 1
        else:
            joint["fp"] += 1
            joint["fn"] += 1
    joint["extra"] = sum(map(len, remaining.values()))
    joint["fp"] += joint["extra"]
    return scores


class Totals:
    """Accumulate independent counts without retaining source documents."""

    def __init__(self):
        self.stages = defaultdict(lambda: defaultdict(Counter))
        self.coverage = Counter()
        self.losses = Counter()
        self.documents = 0

    def add(self, stage, scores):
        """Pool counts for one named stage within this split."""
        for key, counts in scores.items():
            self.stages[stage][key].update(counts)

    def observe(self, report):
        """Count a document once, independently of threshold replays."""
        self.documents += 1
        self.losses.update(report["counts"])
        self.losses["changed_boundaries"] += report["changed_boundaries"]
        coverage = report["coverage"]
        self.coverage[coverage["state"]] += 1
        for key in ("truncated_chunks", "suppressed_sentences", "unchecked_chunks"):
            value = coverage[key]
            if value is None:
                self.coverage[key + "_unknown_documents"] += 1
            else:
                self.coverage[key] += value
                self.coverage[key + "_affected_documents"] += int(value > 0)

    def summary(self):
        """Finalize per-stage rates after accumulating all documents."""
        return dict(
            documents=self.documents,
            coverage=self.coverage,
            outcomes=self.losses,
            stages={
                stage: {key: summarize_counts(value) for key, value in groups.items()}
                for stage, groups in self.stages.items()
            },
        )


def operating_point(pipe, thresholds):
    """Describe one runtime selection and any synthetic development replays."""
    cutoff = pipe.selection_cutoff
    floor = pipe.native_floor
    info = dict(
        cutoff=cutoff,
        cutoff_source=pipe.cutoff_source,
        native_floor=floor,
        known_lower_bound=max(cutoff, floor) if floor is not None else None,
    )
    if thresholds is None:
        return info, []
    grid = {*thresholds, cutoff}
    recommendation = registry_cutoff(pipe.model)
    if recommendation is not None:
        grid.add(recommendation)
    return info, sorted(grid)


def registry_cutoff(model):
    """Return a usable category recommendation, if present."""
    from openmed.core.model_registry import get_model_info

    value = getattr(get_model_info(model), "recommended_confidence", None)
    return value if type(value) in (int, float) and 0 <= value <= 1 else None

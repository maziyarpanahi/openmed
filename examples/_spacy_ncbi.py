"""Strict local NCBI Disease export checks before and after SDK conversion."""

import hashlib
import json
from collections import Counter

from openmed.eval.datasets.biomedical_ner import (
    NCBI_DISEASE,
    load_biomedical_ner_corpus,
    map_biomedical_ner_label,
)

_SUBTYPES = {
    "Disease",
    "DiseaseClass",
    "SpecificDisease",
    "CompositeMention",
    "Modifier",
}
_TEST_DIGEST = "9cf4ede5ab09c00b4fba6d1e75333f5b77c4542ffb57afea4a57647f97a12f2e"


def source_metadata():
    """Identify the external test partition and both sides of its crosswalk."""
    return dict(
        source="NCBI Disease Corpus, official test partition",
        mapping=dict(
            gold=dict.fromkeys(sorted(_SUBTYPES), "CONDITION"),
            predicted={"DISEASE": "CONDITION"},
            other_predictions="unmatched",
        ),
    )


def validated_rows(path):
    """Refuse silent offset repairs, discontinuities and mixed partitions."""
    source = {}
    expected = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key, text = row["id"], row["text"]
        if (
            not isinstance(key, str)
            or not key
            or key in source
            or row["split"] != "test"
            or not isinstance(text, str)
            or not text
            or not isinstance(row["entities"], list)
        ):
            raise ValueError("Invalid test document.")
        source[key] = text
        for entity in row["entities"]:
            if (
                set(entity) != {"type", "offsets", "text"}
                or entity["type"] not in _SUBTYPES
            ):
                raise ValueError("Invalid source annotation.")
            [(start, end)] = entity["offsets"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start < end <= len(text)
                or text[start:end] != entity["text"]
            ):
                raise ValueError("Invalid source coordinates.")
            expected[key, start, end, entity["type"], entity["text"]] += 1
    if not source:
        raise ValueError("No test documents.")
    corpus = load_biomedical_ner_corpus(NCBI_DISEASE, path=path, split="test")
    observed = Counter()
    for doc in corpus.records:
        key = doc.metadata["source_record_id"]
        if doc.text != source.pop(key, None) or doc.split != "test":
            raise RuntimeError("Document mismatch.")
        for span in doc.spans:
            observed[key, span.start, span.end, span.source_label, span.text] += 1
    if source or observed != expected:
        raise RuntimeError("Source and loader disagree.")

    rows = []
    for doc in corpus.records:
        mentions = []
        for span in doc.spans:
            # The official test set calls 121 mentions DiseaseClass. The shared
            # loader maps Disease to CONDITION but leaves DiseaseClass as OTHER.
            # Keep the original subtype for the integrity check above, then use
            # Disease only for mention scoring so all 960 gold mentions count.
            label = span.canonical_label
            if span.source_label == "DiseaseClass":
                label = map_biomedical_ner_label(NCBI_DISEASE, "Disease")
            if label != "CONDITION":
                raise RuntimeError("Disease label mapping mismatch.")
            mentions.append(dict(start=span.start, end=span.end, label=label))
        rows.append(dict(text=doc.text, mentions=mentions, split="test"))
    return rows


def load_test(path):
    """Require the complete, reproducibly converted official test split."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != _TEST_DIGEST:
        raise ValueError("Unexpected NCBI Disease test export.")
    rows = validated_rows(path)
    if len(rows) != 100 or sum(len(row["mentions"]) for row in rows) != 960:
        raise RuntimeError("Incomplete test split.")
    return rows

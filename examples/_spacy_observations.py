"""Check the registered component against a single real analyzer invocation."""

import hashlib
import mmap
from collections.abc import Mapping
from pathlib import Path

from openmed.interop._spacy_ner_records import analysis_observer


def _observation(entity, index, source, shift):
    # Independently reconstruct the public nullable fields before projection.
    # A rejected span can have plausible coordinates and a high score.
    start, end = getattr(entity, "start", None), getattr(entity, "end", None)
    label = getattr(entity, "label", None)
    score = getattr(entity, "confidence", None)
    metadata = getattr(entity, "metadata", None)
    fields = dict(
        index=index,
        source_start=None,
        source_end=None,
        start=None,
        end=None,
        label=None,
        score=None,
    )
    if isinstance(label, str) and label.strip().upper() not in ("", "UNKNOWN"):
        fields["label"] = label
    if type(score) in (int, float) and 0 <= score <= 1:
        fields["score"] = float(score)
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(source)
    ):
        return fields, "invalid_span"
    fields.update(
        source_start=start, source_end=end, start=start + shift, end=end + shift
    )
    surface = source[start:end]
    if not surface.strip() or surface != getattr(entity, "text", None):
        return fields, "invalid_span"
    if metadata is not None and (
        not isinstance(metadata, Mapping)
        or metadata.get("span_valid", True) is not True
    ):
        return fields, "invalid_span"
    if fields["label"] is None:
        return fields, "invalid_label"
    if fields["score"] is None:
        return fields, "invalid_score"
    return fields, "zero_score" if score == 0 else None


def observed_document(nlp, text):
    """Compare every published record with its independent pre-projection values.

    Args:
        nlp: The pipeline containing one clinical NER component.
        text: The original document text.

    Returns:
        The annotated Doc and valid raw predictions in document coordinates.

    Raises:
        RuntimeError: The analyzer call or published record cannot be reconciled.
    """
    batches = []

    def capture(result):
        shift = 0 if result.text == text else len(text) - len(text.lstrip())
        batches.append(
            [
                _observation(entity, i, result.text, shift)
                for i, entity in enumerate(result.entities)
            ]
        )

    token = analysis_observer.set(capture)
    try:
        doc = nlp(text)
    finally:
        analysis_observer.reset(token)

    records = doc._.openmed_ner
    if len(batches) != 1 or len(batches[0]) != len(records):
        raise RuntimeError("Analyzer item count mismatch.")
    raw = []
    for (source, rejection), record in zip(batches[0], records, strict=True):
        if any(record[key] != value for key, value in source.items()):
            raise RuntimeError("Analyzer item changed during projection.")
        outcome = record["outcome"]
        if outcome in ("invalid_span", "invalid_label", "invalid_score", "zero_score"):
            if outcome != rejection:
                raise RuntimeError("Analyzer rejection mismatch.")
        elif rejection is not None:
            raise RuntimeError("Analyzer rejection lost.")
        # At threshold zero the raw curve includes valid zeros. The adapter
        # abstains on them, so they cannot win in a projection replay.
        if rejection in (None, "zero_score"):
            raw.append(source)
    return doc, raw


def checkpoint_digest(pipe):
    """Hash the checkpoint exposed by this run's loaded classifier.

    A registry ID or a new cache lookup cannot identify the revision used
    for inference. Fail closed for ambiguous or unobservable backends.
    """
    model = loaded_model(pipe)
    graph = getattr(model, "model_path", None)
    if graph is not None:
        graph = Path(graph)
        weights = _external_weights(graph)
        if weights:
            return _manifest_digest([graph, *weights])
        with graph.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    # Hugging Face models keep their resolved local snapshot directory.
    origin = getattr(model, "name_or_path", None)
    if not origin or not Path(origin).is_dir():
        raise RuntimeError("Missing local checkpoint provenance.")
    root = Path(origin)
    files = [p for p in root.iterdir() if p.suffix in {".safetensors", ".bin", ".json"}]
    if not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise RuntimeError("Missing local weights.")
    return _manifest_digest(files)


def _manifest_digest(files):
    manifest = hashlib.sha256()
    for path in sorted(files):
        with path.open("rb") as handle:
            manifest.update(path.name.encode() + b"\0")
            manifest.update(hashlib.file_digest(handle, "sha256").digest())
    return manifest.hexdigest()


def _external_weights(graph):
    # Every external tensor has a literal "location" key in the protobuf.
    # Its absence lets self-contained graphs use the runtime-only extra.
    with (
        graph.open("rb") as handle,
        mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        if data.find(b"location") < 0:
            return set()

    import onnx

    # Traverse protobuf messages, including sparse initializers and subgraphs.
    # Resolve declared files beside the graph symlink in its snapshot.
    pending = [onnx.load(str(graph), load_external_data=False)]
    files = set()
    while pending:
        message = pending.pop()
        if isinstance(message, onnx.TensorProto):
            if message.data_location == onnx.TensorProto.EXTERNAL:
                locations = [
                    item.value
                    for item in message.external_data
                    if item.key == "location"
                ]
                if len(locations) != 1:
                    raise RuntimeError("Missing or ambiguous external weights.")
                name = locations[0]
                path = graph.parent / name
                if Path(name).name != name or not path.is_file():
                    raise RuntimeError("Unverifiable external weights.")
                files.add(path)
            continue
        for field, value in message.ListFields():
            if field.message_type is not None:
                pending.extend(value if field.is_repeated else [value])
    return files


def loaded_model(pipe):
    """Return the single classifier model cached by the clinical component."""
    cache = pipe._cache
    pipelines = getattr(cache[1], "_pipelines", {}) if cache else {}
    if len(pipelines) != 1:
        raise RuntimeError("Expected one loaded classifier.")
    return next(iter(pipelines.values())).model

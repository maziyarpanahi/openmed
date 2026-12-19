"""Checkpoint and NCBI loader controls."""

import pytest

from examples._spacy_ncbi import source_metadata


def test_local_corpus_roundtrip(tmp_path, subtests):
    for subtype in ["SpecificDisease", "DiseaseClass", "Disease"]:
        with subtests.test(subtype=subtype):
            import json

            from examples._spacy_ncbi import validated_rows

            path = tmp_path / "local.jsonl"
            entity = {"text": "asthma", "offsets": [[7, 13]], "type": subtype}
            row = {
                "id": "sample",
                "text": "asthma asthma",
                "split": "test",
                "entities": [entity],
            }
            path.write_text(json.dumps(row) + "\n")
            assert validated_rows(path)[0]["mentions"] == [
                dict(start=7, end=13, label="CONDITION")
            ]
            for change in [
                {"offsets": [[6, 12]]},
                {"offsets": [[7, 13], [0, 6]]},
                {"type": "unknown"},
                {"offsets": [[False, 6]]},
            ]:
                with subtests.test(subtype=subtype, invalid=change):
                    path.write_text(
                        json.dumps(dict(row, entities=[dict(entity, **change)]))
                    )
                    with pytest.raises(ValueError):
                        validated_rows(path)
            for rows in [[row, row], [dict(row, split="dev")]]:
                with subtests.test(subtype=subtype, rows=len(rows)):
                    path.write_text("\n".join(map(json.dumps, rows)))
                    with pytest.raises(ValueError):
                        validated_rows(path)


def test_loader_cannot_silently_rewrite_disease_class(tmp_path, monkeypatch):
    import json

    from examples import _spacy_ncbi

    path = tmp_path / "test.jsonl"
    entity = dict(text="asthma", offsets=[[0, 6]], type="Disease")
    row = dict(id="sample", split="test", text="asthma", entities=[entity])
    path.write_text(json.dumps(row))
    rewritten = _spacy_ncbi.load_biomedical_ner_corpus(
        _spacy_ncbi.NCBI_DISEASE, path=path, split="test"
    )
    entity["type"] = "DiseaseClass"
    path.write_text(json.dumps(row))
    monkeypatch.setattr(
        _spacy_ncbi, "load_biomedical_ner_corpus", lambda *a, **kw: rewritten
    )
    with pytest.raises(RuntimeError, match="Source and loader disagree"):
        _spacy_ncbi.validated_rows(path)


def test_local_registry_manifest(tmp_path):
    from types import SimpleNamespace

    from examples._spacy_observations import checkpoint_digest

    classifier = SimpleNamespace(model=SimpleNamespace(name_or_path=str(tmp_path)))
    loader = SimpleNamespace(_pipelines={1: classifier})
    pipe = SimpleNamespace(_cache=(None, loader))
    with pytest.raises(RuntimeError, match="weights"):
        checkpoint_digest(pipe)
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"first")
    first = checkpoint_digest(pipe)
    weights.write_bytes(b"second")
    assert first != checkpoint_digest(pipe)
    loader._pipelines.clear()
    with pytest.raises(RuntimeError, match="classifier"):
        checkpoint_digest(pipe)


def test_onnx_manifest_includes_external_weights(tmp_path, subtests, monkeypatch):
    import sys
    from types import SimpleNamespace

    from examples._spacy_observations import checkpoint_digest

    blob = tmp_path / "blob"
    blob.write_bytes(b"graph")
    graph = tmp_path / "model.onnx"
    graph.symlink_to(blob)
    classifier = SimpleNamespace(model=SimpleNamespace(model_path=graph))
    pipe = SimpleNamespace(_cache=(None, SimpleNamespace(_pipelines={1: classifier})))
    standalone = checkpoint_digest(pipe)
    blob.write_bytes(b"graph with location")

    class Tensor:
        EXTERNAL = data_location = 1

    location = SimpleNamespace(key="location", value="")
    tensor = Tensor()
    tensor.external_data = [location]
    field = SimpleNamespace(message_type=Tensor, is_repeated=True)
    model = SimpleNamespace(ListFields=lambda: [(field, [tensor])])

    def load(path, *, load_external_data):
        assert path == str(graph) and not load_external_data
        return model

    monkeypatch.setitem(
        sys.modules, "onnx", SimpleNamespace(load=load, TensorProto=Tensor)
    )
    for name in ("model.onnx.data", "model.onnx_data", "weights.bin"):
        with subtests.test(name=name):
            location.value = name
            data = graph.with_name(name)
            with pytest.raises(RuntimeError, match="Unverifiable"):
                checkpoint_digest(pipe)
            data.write_bytes(b"first")
            first = checkpoint_digest(pipe)
            data.write_bytes(b"second")
            assert len({standalone, first, checkpoint_digest(pipe)}) == 3


def test_external_provenance():
    info = source_metadata()
    assert "NCBI Disease" in info["source"] and "test" in info["source"]
    assert info["mapping"]["gold"]["DiseaseClass"] == "CONDITION"
    assert info["mapping"]["predicted"] == {"DISEASE": "CONDITION"}
    assert info["mapping"]["other_predictions"] == "unmatched"

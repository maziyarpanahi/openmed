"""Regenerate the tiny synthetic ONNX PII token classifier in ``tiny_pii/``.

The committed artifact lets slim-install and packaging tests run a real ONNX
Runtime session without downloading a model. It is a lookup table, not a
trained network: ``Gather`` maps each word-level token id to one row of a
label table and ``MatMul`` with an identity matrix produces the logits, so the
INT8 graph made by dynamic quantization keeps the same argmax. Every token in
the vocabulary is a made-up synthetic value; unknown tokens decode as ``O``.

Regenerate (needs ``onnx``, ``onnxruntime`` and ``tokenizers``)::

    python tests/fixtures/onnx/build_tiny_pii.py

The output is byte-stable for a given ``onnx``/``onnxruntime`` version, so a
rerun should leave ``git status`` clean.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

OUTPUT_DIR = Path(__file__).with_name("tiny_pii")
OPSET = 17
IR_VERSION = 8
LABELS = (
    "O",
    "B-first_name",
    "B-last_name",
    "B-phone_number",
    "B-email",
    "B-medical_record_number",
    "B-date",
    "B-street_address",
    "B-city",
)
SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]")
# Synthetic surface forms and the label each one decodes to.
TOKEN_LABELS = {
    "Avery": "B-first_name",
    "Jordan": "B-first_name",
    "Rowan": "B-first_name",
    "Quill": "B-last_name",
    "Marlow": "B-last_name",
    "Vance": "B-last_name",
    "555-0100": "B-phone_number",
    "555-0199": "B-phone_number",
    "avery.quill@example.org": "B-email",
    "r.vance@example.net": "B-email",
    "MRN-48213": "B-medical_record_number",
    "MRN-77031": "B-medical_record_number",
    "2031-04-12": "B-date",
    "2030-11-03": "B-date",
    "12": "B-street_address",
    "Lantern": "B-street_address",
    "Way": "B-street_address",
    "Northbridge": "B-city",
}
CONTEXT_WORDS = (
    "Patient",
    "called",
    "from",
    "on",
    "at",
    "lives",
    "in",
    "email",
    "seen",
    "today",
    "record",
    "was",
    "reviewed",
    "Follow-up",
    "with",
    "and",
    ".",
    ",",
)
HIT_LOGIT = 4.0
MISS_LOGIT = -4.0


def vocabulary() -> dict[str, int]:
    """Return the word-level vocabulary with special tokens first."""
    tokens = [*SPECIAL_TOKENS, *TOKEN_LABELS, *CONTEXT_WORDS]
    return {token: index for index, token in enumerate(tokens)}


def build_tokenizer(vocab: dict[str, int]):
    """Return a word-level tokenizer that keeps hyphenated values whole."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers, processors

    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.WhitespaceSplit(),
            pre_tokenizers.Split(Regex(r"[.,;:!?]$"), behavior="isolated"),
        ]
    )
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    return tokenizer


def build_graph(vocab: dict[str, int]):
    """Return the FP32 ONNX model proto."""
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    table = np.full((len(vocab), len(LABELS)), MISS_LOGIT, dtype=np.float32)
    for token, index in vocab.items():
        label = TOKEN_LABELS.get(token, "O")
        table[index, LABELS.index(label)] = HIT_LOGIT
    identity = np.eye(len(LABELS), dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["label_table", "input_ids"], ["scores"]),
            helper.make_node("MatMul", ["scores", "projection"], ["logits"]),
        ],
        "openmed_tiny_pii",
        [
            helper.make_tensor_value_info(
                "input_ids", TensorProto.INT64, ["batch", "sequence"]
            )
        ],
        [
            helper.make_tensor_value_info(
                "logits", TensorProto.FLOAT, ["batch", "sequence", len(LABELS)]
            )
        ],
        initializer=[
            numpy_helper.from_array(table, "label_table"),
            numpy_helper.from_array(identity, "projection"),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="openmed-tiny-pii-fixture",
        opset_imports=[helper.make_operatorsetid("", OPSET)],
    )
    model.ir_version = IR_VERSION
    return model


def write_fixture(output_dir: Path = OUTPUT_DIR) -> list[Path]:
    """Write the tokenizer, config and FP32/INT8 graphs; return the paths."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    output_dir.mkdir(parents=True, exist_ok=True)
    vocab = vocabulary()
    (output_dir / "tokenizer.json").write_text(
        build_tokenizer(vocab).to_str(pretty=True).rstrip("\n") + "\n",
        encoding="utf-8",
        newline="\n",
    )
    id2label = {str(index): label for index, label in enumerate(LABELS)}
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["TinyLookupTokenClassifier"],
                "id2label": id2label,
                "label2id": {label: index for index, label in enumerate(LABELS)},
                "max_position_embeddings": 512,
                "model_type": "openmed-tiny-pii",
                "pad_token_id": vocab["[PAD]"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    fp32 = output_dir / "model.onnx"
    onnx.save(build_graph(vocab), str(fp32))
    int8 = output_dir / "model_int8.onnx"
    quantize_dynamic(
        str(fp32),
        str(int8),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
    )
    return [output_dir / "tokenizer.json", output_dir / "config.json", fp32, int8]


if __name__ == "__main__":
    for path in write_fixture():
        print(path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path)
    sys.exit(0)

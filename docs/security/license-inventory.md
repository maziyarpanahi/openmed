# Dependency License Inventory

This is OpenMed's checked-in review inventory for the dependency declarations
in `pyproject.toml`. It covers the base dependency set
and every optional integration except the `dev` extra. Version constraints stay
in `pyproject.toml`; this file records the locally reviewed SPDX-like license
expression and the extras that use each distribution.

Export toolchains, the Swift, Android and JavaScript kit runtime libraries,
model-license propagation and the never-bundle list are covered in
[Export Toolchains, Artifact Licenses and Redistribution](export-redistribution.md).

The inventory gate is intentionally offline. Run it from the repository root:

```bash
python scripts/licenses/inventory.py
```

The gate reads this table and `pyproject.toml`, then fails closed if a declared
distribution is missing here or has an unknown or restricted license without an
explicit policy exception. Add a reviewed row before adding a dependency. Do
not paste package metadata, URLs, credentials, or application data into this
inventory.

The portable kits (Swift, Android, JavaScript, Tauri and Flutter) have their
own review tables in the [OpenMedKit dependency license
inventory](kit-license-inventory.md), gated offline by
`python scripts/licenses/kit_inventory.py` with the same permissive allowlist
and restricted classes.

The `extract-msg` row is intentionally restricted: it is allowed only for the
`email-msg-gpl` extra's documented out-of-process bridge, and remains excluded
from the bundled and in-process runtime. The exception requires the reviewed
`GPL-3.0-only` expression. Project audits verify the dependency's actual extras
in `pyproject.toml`; an inventory scope label cannot exempt a base dependency or
a dependency also declared in another extra.

| Dependency | Scope | License expression |
| --- | --- | --- |
| `sherpa-onnx` | `edge-diarization`; reviewed package LICENSE and core runtime metadata (2.0.1) | `Apache-2.0` |
| `psutil` | `edge-diarization` | `BSD-3-Clause` |
| `accelerate` | `hf` | `Apache-2.0` |
| `adlfs` | `cloud` | `BSD-3-Clause` |
| `apache-airflow` | `airflow` | `Apache-2.0` |
| `apache-beam` | `beam` | `Apache-2.0` |
| `auto-gptq` | `gptq` | `MIT` |
| `autoawq` | `awq` | `MIT` |
| `aiohttp` | `agents, awq, cloud, gptq, llamaindex, operator` | `Apache-2.0 AND MIT` |
| `multidict` | `agents, awq, beam, cloud, gptq, llamaindex, operator` | `Apache-2.0` |
| `mako` | `airflow, dagster, prefect` | `MIT` |
| `tinytag` | `agents, llamaindex` | `MIT` |
| `banks` | `agents, llamaindex` | `MIT` |
| `click` | `spacy` | `BSD-3-Clause` |
| `confluent-kafka` | `kafka` | `Apache-2.0` |
| `coremltools` | `coreml` | `BSD-3-Clause` |
| `cryptography` | `federated, integrity, service` | `Apache-2.0 OR BSD-3-Clause` |
| `dagster` | `dagster` | `Apache-2.0` |
| `dask` | `dask` | `BSD-3-Clause` |
| `datasets` | `awq, gptq` | `Apache-2.0` |
| `duckdb` | `duckdb` | `MIT` |
| `easyocr` | `multimodal` | `Apache-2.0` |
| `extract-msg` | `email-msg-gpl` | `GPL-3.0-only` |
| `faker` | `default` | `MIT` |
| `fastapi` | `service` | `MIT` |
| `filelock` | Optional locking profiles; 3.20.3 uses Unlicense, 4.x MIT | `MIT OR Unlicense` |
| `fsspec` | `agents`, `airflow`, `awq`, `cloud`, `coreml`, `dagster`, `dask`, `edge-asr`, `edge-sbc`, `gliclass`, `gliner`, `gptq`, `hf`, `journey`, `llamaindex`, `mlx`, `multimodal`, `onnx`, `onnx-runtime`, `openvino`, `prefect`, `ray`, `triton`, `zh-hanlp` | `BSD-3-Clause` |
| `jinja2` | Same optional profiles as `fsspec`; never part of the base SDK | `BSD-3-Clause` |
| `langgraph-sdk` | `agents, langgraph` | `MIT` |
| `pymongo` | `beam` | `Apache-2.0` |
| `gcsfs` | `cloud` | `BSD-3-Clause` |
| `gitpython` | `docs` | `BSD-3-Clause` |
| `gliclass` | `gliclass` | `Apache-2.0` |
| `gliner` | `gliner`, `gliformer` | `Apache-2.0` |
| `gliformer` | `gliformer`; reviewed wheel LICENSE (0.1.3) | `Apache-2.0` |
| `gliner2` | `gliner2`; reviewed wheel LICENSE (2.1.0) | `Apache-2.0` |
| `griffe` | `docs` | `ISC` |
| `grpcio` | `service` | `Apache-2.0` |
| `grpcio-health-checking` | `service` | `Apache-2.0` |
| `h2` | `beam, prefect` | `MIT` |
| `hanlp` | `zh-hanlp` | `Apache-2.0` |
| `haystack-ai` | `haystack` | `Apache-2.0` |
| `hnswlib` | `grounding` | `Apache-2.0` |
| `httpx` | `openmrs, service` | `BSD-3-Clause` |
| `huggingface-hub` | `coreml, gliclass, hf, mlx, onnx-runtime` | `Apache-2.0` |
| `indic-nlp-library` | `indic` | `MIT` |
| `jieba` | `default, zh` | `MIT` |
| `jsonschema` | `default` | `MIT` |
| `kopf` | `operator` | `MIT` |
| `langchain-core` | `agents, langchain` | `MIT` |
| `langgraph` | `agents, langgraph` | `MIT` |
| `llama-index-core` | `agents, llamaindex` | `MIT` |
| `markdown-it-py` | `multimodal` | `MIT` |
| `mcp` | `mcp` | `MIT` |
| `medspacy` | `medspacy` | `MIT` |
| `mkdocs` | `docs` | `BSD-2-Clause` |
| `mkdocs-git-revision-date-localized-plugin` | `docs` | `MIT` |
| `mkdocs-llmstxt` | `docs` | `ISC` |
| `mkdocs-material` | `docs` | `MIT` |
| `mkdocs-minify-plugin` | `docs` | `MIT` |
| `mkdocs-static-i18n` | `docs` | `MIT` |
| `mkdocstrings` | `docs` | `ISC` |
| `mlx` | `edge-asr`, `mlx` | `MIT` |
| `mlx-lm` | `mlx` | `MIT` |
| `mlx-vlm` | `edge-vlm` | `MIT` |
| `mlx-whisper` | `edge-asr`; local ASR runtime, separate user-supplied weights | `MIT` |
| `nbformat` | `notebook` | `BSD-3-Clause` |
| `nncf` | `openvino` | `Apache-2.0` |
| `numpy` | `duckdb, edge-diarization, grounding, multimodal, onnx-runtime` | `BSD-3-Clause` |
| `oauthlib` | `cloud, prefect` | `BSD-3-Clause` |
| `onnx` | `multimodal, onnx` | `Apache-2.0` |
| `onnxruntime` | `onnx, onnx-runtime, openvino` | `MIT` |
| `onnxscript` | `onnx` | `MIT` |
| `opencc` | `zh` | `Apache-2.0` |
| `opentelemetry-api` | `service` | `Apache-2.0` |
| `opentelemetry-exporter-otlp-proto-http` | `service` | `Apache-2.0` |
| `opentelemetry-sdk` | `service` | `Apache-2.0` |
| `openpyxl` | `multimodal` | `MIT` |
| `openvino` | `openvino` | `Apache-2.0` |
| `paddleocr` | `ocr-paddle` | `Apache-2.0` |
| `pandas` | `pandas, spark` | `BSD-3-Clause` |
| `pdfplumber` | `multimodal` | `MIT` |
| `pg8000` | `journey` | `BSD-3-Clause` |
| `philter-ucsf` | `philter` | `BSD-3-Clause` |
| `piexif` | `multimodal` | `MIT` |
| `pikepdf` | `multimodal` | `MPL-2.0` |
| `pillow` | `multimodal`, `gliformer`, `edge-vlm` | `HPND` |
| `pkuseg` | `zh-pkuseg` | `MIT` |
| `polars` | `polars` | `MIT` |
| `prefect` | `prefect` | `Apache-2.0` |
| `presidio-analyzer` | `presidio` | `MIT` |
| `protobuf` | `service` | `BSD-3-Clause` |
| `pyarrow` | `columnar, spark` | `Apache-2.0` |
| `pyasn1` | `cloud` | `BSD-2-Clause` |
| `pycld2` | `lid` | `Apache-2.0` |
| `pydeid` | `pydeid` | `MIT` |
| `pydicom` | `multimodal` | `MIT` |
| `pymdown-extensions` | `docs` | `MIT` |
| `pypinyin` | `zh` | `MIT` |
| `pysbd` | `default` | `MIT` |
| `pyspark` | `spark` | `Apache-2.0` |
| `pytesseract` | `multimodal` | `Apache-2.0` |
| `python-doctr` | `multimodal` | `Apache-2.0` |
| `python-docx` | `multimodal` | `MIT` |
| `python-pptx` | `multimodal` | `MIT` |
| `pyyaml` | `default` | `MIT` |
| `quickumls` | `quickumls` | `MIT` |
| `rapidfuzz` | `grounding` | `MIT` |
| `ray` | `ray` | `Apache-2.0` |
| `rich` | `cli` | `MIT` |
| `s3fs` | `cloud` | `BSD-3-Clause` |
| `safetensors` | `mlx` | `Apache-2.0` |
| `scikit-learn` | `gliclass` | `BSD-3-Clause` |
| `scispacy` | `scispacy` | `Apache-2.0` |
| `scrubadub` | `scrubadub` | `Apache-2.0` |
| `semver` | `prefect` | `BSD-3-Clause` |
| `setuptools` | Optional integration tooling; not core | `MIT` |
| `snowflake-snowpark-python` | `snowflake` | `Apache-2.0` |
| `spacy` | `spacy` | `MIT` |
| `sqlalchemy` | `sqlalchemy` | `MIT` |
| `strawberry-graphql` | `service` | `MIT` |
| `tiktoken` | `mlx` | `MIT` |
| `tokenizers` | `hf, mlx, onnx-runtime` | `Apache-2.0` |
| `torch` | `awq, coreml, edge-asr, gliclass, gliner, gliformer, gliner2, gptq, hf, multimodal, onnx, zh-hanlp` | `BSD-3-Clause` |
| `transformers` | `awq, coreml, edge-vlm, gliclass, hf, mlx, onnx, openvino` | `Apache-2.0` |
| `typer` | `cli` | `MIT` |
| `uvicorn` | `service` | `BSD-3-Clause` |
| `yasbd-lib` | `yasbd` | `MPL-2.0` |

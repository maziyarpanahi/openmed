#!/usr/bin/env python3
"""Run a deterministic, offline smoke check against an installed OpenMed."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SCHEMA_VERSION = 1
COMMAND_TIMEOUT_SECONDS = 30
# The brief probe is the first child to import the service and adapter stack,
# so a fresh environment byte-compiles it there; slow runners need longer.
BRIEF_PROBE_TIMEOUT_SECONDS = 120

_OFFLINE_FLAGS = {
    "OPENMED_OFFLINE": "1",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}
_MANIFEST_ROW_RE = re.compile(r"\(([1-9][0-9]{0,8}) rows? checked\)")
_MAX_VERSION_LENGTH = 64
_SAFE_VERSION_PATTERN = (
    r"[0-9]+(?:\.[0-9]+){2}"
    r"(?:(?:a|b|rc)[0-9]+)?"
    r"(?:\.post[0-9]+)?"
    r"(?:\.dev[0-9]+)?"
    r"(?:\+[0-9A-Za-z]+(?:[._-][0-9A-Za-z]+)*)?"
)
_VERSION_RE = re.compile(rf"^openmed ({_SAFE_VERSION_PATTERN})$")
_SAFE_VERSION_RE = re.compile(rf"^{_SAFE_VERSION_PATTERN}$")
_HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
BRIEF_PROFILES = ("core", "adapters")
BRIEF_RESOURCE = "core/schemas/json/clinical_review_packet.schema.json"
# Generated protobuf modules the gRPC transport imports at runtime.
PROTO_STUBS = (
    "service/proto/generated/kserve_v2_pb2.py",
    "service/proto/generated/openmed_pb2.py",
    "service/proto/generated/openmed_pb2_grpc.py",
)
ADAPTER_CHECKS = (
    "brief_rest_client",
    "brief_mcp",
    "rest_pii_extract",
    "graphql_query",
    "grpc_stubs",
    "grpc_loopback",
)
BRIEF_CHECKS = (
    "installed_origin",
    "packaged_resources",
    "brief_python",
    "missing_runtime",
    "privacy_sentinel",
    "brief_cli",
    *ADAPTER_CHECKS,
    "no_network",
)
# Each control installs a disposable artifact copy without the named resources
# and must then fail at exactly one check: (resources, probe profile, check).
NEGATIVE_CONTROLS = {
    "missing_resource": ((BRIEF_RESOURCE,), "core", "packaged_resources"),
    "missing_proto_stubs": (PROTO_STUBS, "adapters", "grpc_stubs"),
}
ADAPTER_EXTRAS = "[cli,service,mcp]"
# The experimental private-learning profile installs only the federated extra
# and runs a metadata-only probe; it never trains, aggregates or loads weights.
FEDERATED_PROFILE = "federated"
FEDERATED_EXTRAS = "[federated]"
PROBE_PROFILES = (*BRIEF_PROFILES, FEDERATED_PROFILE)
PROFILE_EXTRAS = {"adapters": ADAPTER_EXTRAS, FEDERATED_PROFILE: FEDERATED_EXTRAS}
# Training runtimes the federated extra must not pull in.
TRAINING_FRAMEWORKS = ("torch", "transformers", "flwr")
FEDERATED_CHECKS = (
    "installed_origin",
    "training_framework_absent",
    "federated_extra",
    "federated_metadata",
    "no_network",
)
# Each environment control installs the unmodified artifact, plants empty
# synthetic stand-ins for top-level modules in the disposable environment, and
# must then fail at exactly one check with one reason:
# (planted modules, probe profile, check, reason).
ENVIRONMENT_CONTROLS = {
    "training_framework_present": (
        ("torch",),
        FEDERATED_PROFILE,
        "training_framework_absent",
        "training_framework_present",
    ),
}
# The pii profile installs the built wheel with ``[pii]`` plus a synthetic
# companion model wheel built from tests/fixtures/onnx/tiny_pii, then redacts a
# synthetic note through the installed ``openmed redact`` entry point while a
# sitecustomize guard refuses and records every outbound socket call.
PII_PROFILE = "pii"
PII_EXTRAS = "[pii]"
ARTIFACT_PROFILES = ("default", PII_PROFILE)
PII_CHECKS = (
    "network_guard",
    "torch_absent",
    "pii_redact",
    "identifiers_removed",
    "bundled_model_source",
    "no_network",
)
PII_HEAVY_RUNTIMES = ("torch", "transformers")
PII_TIMEOUT_SECONDS = 300
NETWORK_LOG_ENV = "OPENMED_SMOKE_NETWORK_LOG"
PII_COMPANION_FILES = ("config.json", "model_int8.onnx", "tokenizer.json")
PII_SYNTHETIC_REPO_ID = "OpenMed/synthetic-tiny-pii-onnx"
_PII_NOTE = (
    "Patient Avery Quill lives at 12 Lantern Way in Northbridge.\n"
    "Email avery.quill@example.org or phone 555-0100.\n"
)
_PII_IDENTIFIERS = (
    "Avery",
    "Quill",
    "Lantern",
    "Northbridge",
    "avery.quill@example.org",
    "555-0100",
)
# TEST-NET-1 (RFC 5737) is never routed, so the guard control cannot reach a
# real host even if the guard were missing.
_GUARD_CONTROL = (
    "import socket\nsocket.create_connection(('192.0.2.1', 9), timeout=1)\n"
)
_NETWORK_GUARD = '''"""OpenMed install smoke check: refuse and record outbound sockets."""

import os
import socket

_LOG = os.environ.get("OPENMED_SMOKE_NETWORK_LOG")


def _refuse(*args, **kwargs):
    with open(_LOG, "a", encoding="ascii") as handle:
        handle.write("attempt\\n")
    raise OSError("network_forbidden")


if _LOG:
    socket.socket.connect = _refuse
    socket.socket.connect_ex = _refuse
    socket.create_connection = _refuse
    socket.getaddrinfo = _refuse
'''
_HEAVY_RUNTIME_QUERY = (
    "import importlib.util, json; "
    "print(json.dumps([n for n in %r if importlib.util.find_spec(n)]))"
    % (PII_HEAVY_RUNTIMES,)
)
_MODEL_SOURCE_QUERY = (
    "import json, sys, openmed; "
    "r = openmed.deidentify(sys.stdin.read(), method='mask'); "
    "print(json.dumps(((r.metadata or {}).get('model_source') or {}).get('source')))"
)
# Child failure reasons the parent relays; every check may report the generic
# code, and only the listed checks may report their specific codes.
_GENERIC_FAILURE_REASONS = ("contract_failed",)
_CHECK_FAILURE_REASONS = {
    "training_framework_absent": ("contract_failed", "training_framework_present"),
}
_REQUIREMENT_NAME_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")
GRPC_TIMEOUT_SECONDS = 30
_SERVICE_TEXT = "Synthetic service marker OM-SMOKE-0002"
_SERVICE_MARKER = "OM-SMOKE-0002"
_SERVICE_LABEL = "ID_NUM"
_SERVICE_SPANS = (
    (
        _SERVICE_LABEL,
        _SERVICE_TEXT.index(_SERVICE_MARKER),
        _SERVICE_TEXT.index(_SERVICE_MARKER) + len(_SERVICE_MARKER),
    ),
)
# A public-identifier shape, so the served-set policy (not syntax) refuses it.
_UNSERVED_MODEL = "synthetic/unserved-model"
_PURELIB_QUERY = "import sysconfig; print(sysconfig.get_path('purelib'))"

# The probe carries only a synthetic marker. It emits hashes and offsets, never
# the marker itself, so captured child output remains safe for release logs.
_SYNTHETIC_PROBE = r"""
import json
from importlib.metadata import distribution
from types import SimpleNamespace

from openmed import redaction_preview

text = "Synthetic install marker OM-SMOKE-0001"
marker = "OM-SMOKE-0001"
start = text.index(marker)
result = SimpleNamespace(
    deidentified_text=text.replace(marker, "[ID_NUM]"),
    method="mask",
    pii_entities=[
        SimpleNamespace(
            action="mask",
            end=start + len(marker),
            label="ID_NUM",
            redacted_text="[ID_NUM]",
            start=start,
        )
    ],
)
preview = redaction_preview(text, result)
installed_distribution = distribution("openmed")
entry_point_declared = any(
    item.name == "openmed" and item.value == "openmed.cli:main"
    for item in installed_distribution.entry_points
)
if not entry_point_declared or preview["change_count"] != 1:
    raise SystemExit(1)
change = preview["changes"][0]
print(
    json.dumps(
        {
            "change_count": preview["change_count"],
            "document_hash": preview["document_hash"],
            "entry_point_declared": entry_point_declared,
            "package_version": installed_distribution.version,
            "surface_hash": change["surface_hash"],
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
)
"""


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


def _brief_fixture():
    """Create synthetic reviewed evidence, never model-quality evidence."""
    import hashlib
    from datetime import datetime

    from openmed.clinical.brief import BriefContext, BriefFact, brief_policy_fingerprint
    from openmed.clinical.evidence_packet import (
        build_evidence_packet,
        fingerprint_evidence_review,
    )
    from openmed.clinical.nli_gate import NLIThresholds
    from openmed.clinical.review_state_machine import (
        ReviewState,
        ReviewStateMachine,
        make_opaque_event_id,
    )
    from openmed.core.pii import DeidentificationResult

    sentences = (
        "The admission problem was dehydration.",
        "The discharge diagnosis was dehydration.",
        "Symptoms improved after fluids.",
    )
    text = " ".join(sentences)
    fields = ("admission_reason", "discharge_diagnoses", "hospital_course")
    facts = tuple(
        BriefFact(
            f"synthetic:ref-{i}", name, "affirmed", "certain", "recent", "patient"
        )
        for i, name in enumerate(fields)
    )
    policy = brief_policy_fingerprint(text, facts)
    rows = []
    for fact, sentence in zip(facts, sentences):
        start = text.index(sentence)
        row = dict(
            reference_id=fact.reference_id,
            source_id="synthetic:install-document",
            start=start,
            end=start + len(sentence),
            policy_fingerprint=policy,
        )
        fingerprint = fingerprint_evidence_review(**row)
        review = ReviewStateMachine()
        for state in (ReviewState.IN_REVIEW, ReviewState.APPROVED):
            review.transition(
                state,
                make_opaque_event_id((fact.reference_id, state.value)),
                fingerprint,
            )
        rows.append(
            dict(
                row,
                synthetic=True,
                verified=True,
                review_state="approved",
                review_transitions=review.transitions,
            )
        )
    calibration = "synthetic-install-only"
    context = BriefContext(
        build_evidence_packet(rows, policy_fingerprint=policy),
        "sha256:"
        + hashlib.sha256(json.dumps(text, ensure_ascii=True).encode()).hexdigest(),
        facts,
        lambda p, h: dict(
            entailment=1.0, contradiction=0.0, neutral=0.0, calibration_id=calibration
        ),
        NLIThresholds(
            calibration_id=calibration, calibration_method="synthetic-fixture"
        ),
        lambda _: [],
    )
    return DeidentificationResult(text, text, [], "mask", datetime(2026, 1, 1)), context


def _probe_cli(entry, value, provider, expected) -> None:
    """Drive the installed console entry point, including trusted injection."""
    import stat
    from types import ModuleType

    module = ModuleType("install_fixture_provider")
    module.factory = lambda: provider
    sys.modules[module.__name__] = module
    with tempfile.TemporaryDirectory(prefix="brief-fixture-") as directory:
        root = Path(directory)
        source, summary, audit = (root / name for name in ("note", "summary", "audit"))
        source.write_text(value.original_text, encoding="utf-8")
        args = [
            "brief",
            str(source),
            "--model",
            "extractive",
            "--json",
            "--summary-output",
            str(summary),
            "--review-output",
            str(audit),
        ]
        reviewed = [
            *args,
            "--review-id",
            "a" * 64,
            "--context-factory",
            "install_fixture_provider:factory",
        ]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                assert entry(reviewed) == 0
            assert "dehydration" not in output.getvalue()
            assert summary.read_text(encoding="utf-8") == expected["summary"]
            audit_text = audit.read_text(encoding="utf-8")
            assert "summary" not in json.loads(audit_text)
            assert "dehydration" not in audit_text
            for path in (summary, audit):
                mode = stat.S_IMODE(path.stat().st_mode)
                if os.name == "posix":
                    assert mode == 0o600
                else:
                    # Windows stat exposes read/write attributes, not Unix ACLs.
                    assert mode & stat.S_IREAD and mode & stat.S_IWRITE
                assert path.is_file() and not path.is_symlink()
            # Exclusive-create safety is required on every OS, including Windows.
            assert entry(reviewed) != 0
            assert summary.read_text(encoding="utf-8") == expected["summary"]
            assert audit.read_text(encoding="utf-8") == audit_text
            refused = [
                "brief",
                str(source),
                "--model",
                "extractive",
                "--review-id",
                "a" * 64,
                "--json",
                "--summary-output",
                str(root / "refused-summary"),
                "--review-output",
                str(root / "refused-audit"),
            ]
            assert entry(refused) == 1
            assert (root / "refused-summary").read_text(encoding="utf-8") == ""
            assert (
                json.loads((root / "refused-audit").read_text(encoding="utf-8"))[
                    "refusal_reason"
                ]
                == "review_required"
            )
        finally:
            del sys.modules[module.__name__]


def _probe_rest(value, provider, expected, loop) -> None:
    """Use ASGI in memory; no listener, HTTP socket, or model is started."""
    import httpx

    from openmed.service.app import create_app
    from openmed.service.client import OpenMedClient

    app = create_app()
    app.state.brief_context_provider = provider
    transport = httpx.ASGITransport(app=app)

    async def rest():
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1"
        ) as client:
            payload = dict(
                text=value.original_text, model="extractive", review_id="a" * 64
            )
            response = await client.post("/brief", json=payload)
            assert response.status_code == 200 and response.json() == expected
            response = await client.post(
                "/brief", json=dict(payload, review_id="invalid")
            )
            assert response.status_code == 422
            assert "dehydration" not in response.text

    loop.run_until_complete(rest())

    class InMemoryTransport(httpx.BaseTransport):
        def handle_request(self, request):
            async def send():
                response = await transport.handle_async_request(request)
                return httpx.Response(
                    response.status_code,
                    headers=response.headers,
                    content=await response.aread(),
                    request=request,
                )

            return loop.run_until_complete(send())

    with OpenMedClient(transport=InMemoryTransport()) as client:
        assert (
            client.brief(value.original_text, model="extractive", review_id="a" * 64)
            == expected
        )
    loop.run_until_complete(transport.aclose())


class _SyntheticPIIPipeline:
    """Token-classification stand-in that tags only the synthetic marker."""

    openmed_max_length = 512
    tokenizer = None

    def __call__(self, inputs, **kwargs):
        def predict(text):
            start = text.find(_SERVICE_MARKER)
            if start < 0:
                return []
            end = start + len(_SERVICE_MARKER)
            return [
                dict(
                    entity_group=_SERVICE_LABEL,
                    score=0.99,
                    word=_SERVICE_MARKER,
                    start=start,
                    end=end,
                )
            ]

        if isinstance(inputs, list):
            return [predict(text) for text in inputs]
        return predict(inputs)


class _SyntheticPIILoader:
    """Model-loader double: no weights, tokenizer, cache, or download is used."""

    def __init__(self, config) -> None:
        self.config = config
        self.loaded: list[str] = []

    def resolve_model_name(self, model_name: str) -> str:
        return model_name

    def create_pipeline(self, model_name: str, **kwargs) -> _SyntheticPIIPipeline:
        self.loaded.append(model_name)
        return _SyntheticPIIPipeline()

    def loaded_models(self) -> dict[str, Any]:
        return {}


def _entity_spans(entities) -> tuple[tuple[str, int, int], ...]:
    return tuple((item["label"], item["start"], item["end"]) for item in entities)


def _post_in_memory(app, loop, path: str, payloads) -> list:
    """POST each payload through ASGI in memory and return the responses."""
    import httpx

    transport = httpx.ASGITransport(app=app)

    async def send():
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1"
        ) as client:
            return [await client.post(path, json=payload) for payload in payloads]

    try:
        return loop.run_until_complete(send())
    finally:
        loop.run_until_complete(transport.aclose())


def _probe_rest_pii(app, loop) -> tuple[tuple[str, int, int], ...]:
    """Extract the synthetic marker over REST and refuse an unserved model."""
    accepted, refused = _post_in_memory(
        app,
        loop,
        "/pii/extract",
        (
            dict(text=_SERVICE_TEXT),
            dict(text=_SERVICE_TEXT, model_name=_UNSERVED_MODEL),
        ),
    )
    assert accepted.status_code == 200
    spans = _entity_spans(accepted.json()["entities"])
    assert spans == _SERVICE_SPANS
    assert refused.status_code == 422
    assert refused.json()["error"]["code"] == "model_not_served"
    assert _SERVICE_MARKER not in refused.text
    return spans


def _probe_graphql(app, loop) -> None:
    """Run one GraphQL query through the same app and shared runtime."""
    query = (
        "query($input: DeidentifyInput!) "
        "{ deidentify(input: $input) { deidentifiedText } }"
    )
    (response,) = _post_in_memory(
        app,
        loop,
        "/graphql",
        (dict(query=query, variables=dict(input=dict(text=_SERVICE_TEXT))),),
    )
    assert response.status_code == 200
    payload = response.json()
    assert "errors" not in payload
    assert payload["data"]["deidentify"]["deidentifiedText"] == (
        _SERVICE_TEXT.replace(_SERVICE_MARKER, f"[{_SERVICE_LABEL}]")
    )


def _check_proto_stubs(root: Path) -> None:
    """Require the packaged generated stubs, imported from the installed tree."""
    from importlib.resources import files

    for resource in PROTO_STUBS:
        assert files("openmed").joinpath(resource).is_file()
    from openmed.service.proto.generated import (
        kserve_v2_pb2,
        openmed_pb2,
        openmed_pb2_grpc,
    )

    for module in (kserve_v2_pb2, openmed_pb2, openmed_pb2_grpc):
        assert Path(module.__file__).resolve().is_relative_to(root)
    service = openmed_pb2.DESCRIPTOR.services_by_name["OpenMedService"]
    assert service.full_name == "openmed.service.v1.OpenMedService"
    assert [method.name for method in service.methods] == [
        "Analyze",
        "Extract",
        "Deidentify",
        "StreamDeidentify",
        "GetCapabilities",
    ]
    assert callable(openmed_pb2_grpc.OpenMedServiceStub)
    assert kserve_v2_pb2.DESCRIPTOR.package == "openmed.kserve.v2"


def _probe_grpc(runtime) -> tuple[tuple[str, int, int], ...]:
    """Serve one unary RPC from a loopback-only server on an ephemeral port."""
    import grpc

    from openmed.service.grpc_server import create_grpc_server
    from openmed.service.proto.generated import openmed_pb2, openmed_pb2_grpc

    server = create_grpc_server(runtime=runtime, max_workers=1)
    try:
        # Bind explicitly; the probe never depends on the default address.
        port = server.add_insecure_port("127.0.0.1:0")
        assert port > 0
        server.start()
        with grpc.insecure_channel(
            f"127.0.0.1:{port}", options=[("grpc.enable_http_proxy", 0)]
        ) as channel:
            grpc.channel_ready_future(channel).result(timeout=GRPC_TIMEOUT_SECONDS)
            stub = openmed_pb2_grpc.OpenMedServiceStub(channel)
            response = stub.Extract(
                openmed_pb2.ExtractRequest(text=_SERVICE_TEXT),
                timeout=GRPC_TIMEOUT_SECONDS,
            )
            spans = tuple(
                (entity.label, entity.start, entity.end) for entity in response.entities
            )
            try:
                stub.Extract(
                    openmed_pb2.ExtractRequest(
                        text=_SERVICE_TEXT, model_name=_UNSERVED_MODEL
                    ),
                    timeout=GRPC_TIMEOUT_SECONDS,
                )
            except grpc.RpcError as error:
                assert error.code() is grpc.StatusCode.INVALID_ARGUMENT
                assert error.details() == "model_not_served"
            else:
                raise AssertionError("unserved model accepted")
    finally:
        server.stop(None).wait(GRPC_TIMEOUT_SECONDS)
    return spans


def _run_brief_probe(profile: str, source_root: Path) -> SmokeReport:
    """Run only in an isolated child against a non-editable installation."""
    import asyncio
    import importlib.util
    import logging
    import socket
    import traceback
    from dataclasses import replace
    from importlib.metadata import distribution
    from importlib.resources import files
    from types import SimpleNamespace
    from unittest.mock import patch

    checks = []
    active = "installed_origin"
    network_attempts = []
    captured = io.StringIO()

    def blocked(*args, **kwargs):
        network_attempts.append(True)
        raise RuntimeError("network_forbidden")

    # Windows may use sockets for its event-loop self-pipe. Construct it before
    # the outbound guard; all application operations below remain guarded.
    loop = asyncio.new_event_loop()
    handler = logging.StreamHandler(captured)
    logging.getLogger().addHandler(handler)
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(captured))
            stack.enter_context(contextlib.redirect_stderr(captured))
            for target in (
                "socket.socket.connect",
                "socket.socket.connect_ex",
                "socket.create_connection",
                "socket.getaddrinfo",
            ):
                stack.enter_context(patch(target, blocked))
            from openmed.clinical.brief import BriefRefusal, build_clinical_brief
            from openmed.clinical.summarize_backends import resolve_summarizer_backend
            from openmed.core.capabilities import MissingOptionalDependencyError
            from openmed.ner.infer import _convert_gliner_entity
            from openmed.service.brief import brief_response

            installed = distribution("openmed")
            root = _installed_package_root(installed, source_root)
            checks.append(_passed(active))

            active = "packaged_resources"
            for resource in (BRIEF_RESOURCE, "core/thresholds.json"):
                assert isinstance(
                    json.loads(
                        files("openmed").joinpath(resource).read_text(encoding="utf-8")
                    ),
                    dict,
                )
            vocabulary = files("openmed").joinpath(
                "eval/golden/fixtures/grounding_vocab_synthetic.jsonl"
            )
            assert all(
                isinstance(json.loads(row), dict)
                for row in vocabulary.read_text(encoding="utf-8").splitlines()
            )
            checks.append(_passed(active))

            active = "brief_python"
            value, context = _brief_fixture()
            provider = lambda text, review_id: (value, context)
            brief = build_clinical_brief(value, model="extractive", context=context)
            assert (
                brief.summary == value.deidentified_text and len(brief.citations) == 3
            )
            assert brief.refusal_reason is None
            assert (
                brief.envelope["requires_human_review"]
                and not brief.envelope["is_diagnostic"]
            )
            expected = brief_response(
                value.original_text,
                model="extractive",
                review_id="a" * 64,
                context_provider=provider,
            )
            assert expected == brief.to_response()
            assert (
                build_clinical_brief(value, model="extractive").refusal_reason
                is BriefRefusal.REVIEW_REQUIRED
            )
            checks.append(_passed(active))

            active = "missing_runtime"
            assert importlib.util.find_spec("mlx") is None
            try:
                resolve_summarizer_backend("mlx").summarize(value.deidentified_text)
            except MissingOptionalDependencyError as error:
                assert error.package == error.extra == "mlx"
            else:
                raise AssertionError("missing runtime accepted")
            refused = build_clinical_brief(value, model="mlx", context=context)
            assert (
                refused.refusal_reason is BriefRefusal.MODEL_UNAVAILABLE
                and refused.summary == ""
            )
            for module in ("torch", "transformers", "mlx"):
                assert importlib.util.find_spec(module) is None
            for module in ("fastapi", "mcp"):
                assert (importlib.util.find_spec(module) is not None) == (
                    profile == "adapters"
                )
            checks.append(_passed(active))

            active = "privacy_sentinel"
            marker = "synthetic-private-5550199"
            entity = dict(text=marker, label="Drug", score=0.9)
            try:
                _convert_gliner_entity(entity)
            except KeyError as error:
                # Keep the full chain, including Python 3.13's source excerpts.
                assert marker not in "".join(traceback.format_exception(error))
            else:
                raise AssertionError("malformed entity accepted")

            def faulty_provider(*args):
                raise ValueError(marker)

            refused = build_clinical_brief(
                value,
                model="extractive",
                context=replace(context, nli_predict=faulty_provider),
            )
            assert refused.summary == "" and refused.refusal_reason is not None
            assert marker not in json.dumps(refused.to_dict())
            assert "dehydration" not in json.dumps(brief.to_dict())
            checks.append(_passed(active))

            active = "brief_cli"
            entry = next(
                item for item in installed.entry_points if item.name == "openmed"
            )
            _probe_cli(entry.load(), value, provider, expected)
            checks.append(_passed(active))
            if profile == "adapters":
                active = "brief_rest_client"
                # The in-memory service runs without auth, which the production
                # security profile refuses; the smoke check is a test run.
                stack.enter_context(patch.dict(os.environ, {"OPENMED_PROFILE": "test"}))
                _probe_rest(value, provider, expected, loop)
                checks.append(_passed(active))
                active = "brief_mcp"
                from openmed.mcp.server import openmed_brief
                from openmed.mcp.tool_registry import TOOL_REGISTRY

                assert (
                    openmed_brief(
                        value.original_text,
                        model="extractive",
                        review_id="a" * 64,
                        runtime_provider=lambda: SimpleNamespace(
                            brief_context_provider=provider
                        ),
                    )
                    == expected
                )
                assert (
                    TOOL_REGISTRY.get("openmed_brief").annotations()["readOnlyHint"]
                    is True
                )
                checks.append(_passed(active))
                active = "rest_pii_extract"
                # Every service runtime built from here on gets the fake loader.
                stack.enter_context(
                    patch("openmed.service.runtime.ModelLoader", _SyntheticPIILoader)
                )
                from openmed.service.app import create_app

                service_app = create_app()
                spans = _probe_rest_pii(service_app, loop)
                runtime = service_app.state.runtime
                loader = runtime.get_model_loader()
                assert isinstance(loader, _SyntheticPIILoader) and loader.loaded
                assert set(loader.loaded) <= set(runtime.served_model_ids())
                checks.append(_passed(active))
                active = "graphql_query"
                _probe_graphql(service_app, loop)
                assert service_app.state.runtime is runtime
                checks.append(_passed(active))
                active = "grpc_stubs"
                _check_proto_stubs(root)
                checks.append(_passed(active))
                active = "grpc_loopback"
                # Same shared runtime, so the RPC must match the REST spans.
                assert _probe_grpc(runtime) == spans
                checks.append(_passed(active))
            active = "no_network"
            assert not network_attempts
            assert socket.socket.connect is blocked
            assert all(
                value not in captured.getvalue()
                for value in (marker, "dehydration", _SERVICE_MARKER)
            )
            # Imported package modules must also resolve to the installed tree.
            assert all(
                Path(module.__file__).resolve().is_relative_to(root)
                for name, module in tuple(sys.modules.items())
                if name.startswith("openmed.") and getattr(module, "__file__", None)
            )
            checks.append(_passed(active))
    except Exception:
        checks.append(_failed(active, "contract_failed"))
    finally:
        logging.getLogger().removeHandler(handler)
        loop.close()
    return SmokeReport(
        "failed" if checks[-1].status == "failed" else "passed", tuple(checks)
    )


def _installed_package_root(installed: Any, source_root: Path) -> Path:
    """Return the installed package tree after proving it is not the checkout."""
    import openmed

    root = Path(installed.locate_file("openmed")).resolve()
    assert Path(openmed.__file__).resolve() == root / "__init__.py"
    assert root != source_root.resolve() / "openmed"
    assert source_root.resolve() not in {Path(p).resolve() for p in sys.path}
    direct = json.loads(installed.read_text("direct_url.json") or "{}")
    assert not direct.get("dir_info", {}).get("editable", False)
    return root


def _importable_modules(
    names: Sequence[str], find_spec: Callable[[str], Any] | None = None
) -> tuple[str, ...]:
    """Return the top-level modules that resolve, without importing them."""
    if find_spec is None:
        import importlib.util

        find_spec = importlib.util.find_spec
    return tuple(name for name in names if find_spec(name) is not None)


def _extra_requirements(requires: Sequence[str], extra: str) -> tuple[str, ...]:
    """Return normalized distribution names that core metadata gates on ``extra``."""
    marker = re.compile(rf"""\bextra\s*==\s*["']{re.escape(extra)}["']""")
    names = []
    for requirement in requires:
        specifier, _, condition = requirement.partition(";")
        if not marker.search(condition):
            continue
        match = _REQUIREMENT_NAME_RE.match(specifier.strip())
        if match is None:
            raise ValueError("invalid requirement")
        names.append(re.sub(r"[-_.]+", "-", match.group(0)).lower())
    return tuple(names)


def _check_federated_extra(
    installed: Any, lookup: Callable[[str], Any] | None = None
) -> None:
    """Require installed metadata to declare a framework-free federated extra."""
    if lookup is None:
        from importlib.metadata import distribution as lookup
    import importlib.util

    assert FEDERATED_PROFILE in (installed.metadata.get_all("Provides-Extra") or ())
    required = _extra_requirements(installed.requires or (), FEDERATED_PROFILE)
    assert required
    assert not set(required) & {*TRAINING_FRAMEWORKS, "opacus"}
    for name in required:
        lookup(name)
    assert importlib.util.find_spec("cryptography") is not None


def _probe_federated_metadata() -> None:
    """Build released private-learning projections and validate them offline."""
    from datetime import datetime, timedelta, timezone

    from jsonschema import Draft202012Validator
    from referencing import Registry

    from openmed.training.federated_metrics import (
        FederatedMetricEnvelope,
        FederatedMetricKind,
        FederatedPrivacyMechanism,
        build_federated_metric_envelope,
    )
    from openmed.training.federated_round import (
        FederatedRoundLifecycle,
        FederatedRoundState,
    )
    from openmed.training.federated_schedule import FederatedRoundSchedule
    from openmed.training.federated_status import build_federated_round_status
    from openmed.training.private_training_schemas import build_schema

    def offline(uri: str):
        raise LookupError("remote_schema_forbidden")

    start = datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc)
    day = timedelta(days=1)
    lifecycle = FederatedRoundLifecycle(state=FederatedRoundState.COLLECTING)
    schedule = FederatedRoundSchedule(
        enrollment_starts_at=start,
        update_submission_starts_at=start + day,
        aggregation_starts_at=start + 2 * day,
        evaluation_starts_at=start + 3 * day,
        finishes_at=start + 4 * day,
    )
    status = build_federated_round_status(
        state=FederatedRoundState.COLLECTING,
        participant_count=10,
        completed_participant_count=6,
        required_quorum=5,
        aggregate_digest_refs=("sha256:" + "0" * 64,),
    )
    metric = build_federated_metric_envelope(
        metric_id="round.loss",
        metric_kind=FederatedMetricKind.BOUNDED_MEAN,
        aggregate_value=0.5,
        clipping_lower_bound=0.0,
        clipping_upper_bound=1.0,
        privacy_mechanism=FederatedPrivacyMechanism.LAPLACE,
        privacy_mechanism_version="v1",
        participant_count=100,
    )
    payloads = {
        "federated_round_lifecycle": lifecycle.to_dict(),
        "federated_round_schedule": schedule.to_dict(),
        "federated_round_status": status.to_dict(),
        "federated_aggregate_metric": metric.to_dict(),
    }
    for name, payload in payloads.items():
        validator = Draft202012Validator(
            build_schema(name),
            registry=Registry(retrieve=offline),
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        )
        validator.validate(json.loads(json.dumps(payload)))
        # A site-identifying field must be refused, so validation is not vacuous.
        assert not validator.is_valid({**payload, "site_ids": ["synthetic-site"]})
    assert FederatedRoundLifecycle.from_dict(payloads["federated_round_lifecycle"]) == (
        lifecycle
    )
    assert FederatedRoundSchedule.from_dict(payloads["federated_round_schedule"]) == (
        schedule
    )
    assert FederatedMetricEnvelope.from_dict(
        payloads["federated_aggregate_metric"]
    ) == (metric)


def _run_federated_probe(source_root: Path) -> SmokeReport:
    """Run the metadata-only private-learning probe in an isolated child."""
    import logging
    import socket
    from importlib.metadata import distribution
    from unittest.mock import patch

    checks = []
    active = "installed_origin"
    reason = "contract_failed"
    network_attempts = []
    captured = io.StringIO()

    def blocked(*args, **kwargs):
        network_attempts.append(True)
        raise RuntimeError("network_forbidden")

    handler = logging.StreamHandler(captured)
    logging.getLogger().addHandler(handler)
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(captured))
            stack.enter_context(contextlib.redirect_stderr(captured))
            for target in (
                "socket.socket.connect",
                "socket.socket.connect_ex",
                "socket.create_connection",
                "socket.getaddrinfo",
            ):
                stack.enter_context(patch(target, blocked))
            installed = distribution("openmed")
            root = _installed_package_root(installed, source_root)
            checks.append(_passed(active))

            active = "training_framework_absent"
            if _importable_modules(TRAINING_FRAMEWORKS):
                reason = "training_framework_present"
                raise AssertionError(reason)
            checks.append(_passed(active))

            active = "federated_extra"
            _check_federated_extra(installed)
            checks.append(_passed(active))

            active = "federated_metadata"
            _probe_federated_metadata()
            checks.append(_passed(active))

            active = "no_network"
            assert not network_attempts
            assert socket.socket.connect is blocked
            assert not _importable_modules(TRAINING_FRAMEWORKS)
            assert all(
                Path(module.__file__).resolve().is_relative_to(root)
                for name, module in tuple(sys.modules.items())
                if name.startswith("openmed.") and getattr(module, "__file__", None)
            )
            checks.append(_passed(active))
    except Exception:
        checks.append(_failed(active, reason))
    finally:
        logging.getLogger().removeHandler(handler)
    return SmokeReport(
        "failed" if checks[-1].status == "failed" else "passed", tuple(checks)
    )


@dataclass(frozen=True)
class CheckResult:
    """One privacy-safe smoke-check result."""

    name: str
    status: str
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the stable JSON representation for this check."""
        return {"name": self.name, "status": self.status, **dict(self.details)}


@dataclass(frozen=True)
class SmokeReport:
    """Compact, machine-readable evidence for one install smoke check."""

    status: str
    checks: tuple[CheckResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a stable, JSON-serializable report."""
        return {
            "checks": [check.to_dict() for check in self.checks],
            "offline": True,
            "schema_version": SCHEMA_VERSION,
            "status": self.status,
        }

    def to_json(self) -> str:
        """Render the report as one compact JSON document."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )


def _passed(name: str, **details: Any) -> CheckResult:
    return CheckResult(name=name, status="passed", details=details)


def _failed(name: str, reason: str) -> CheckResult:
    return CheckResult(name=name, status="failed", details={"reason": reason})


def _clean_environment(home: Path) -> dict[str, str]:
    """Build a minimal child environment with network and user state disabled."""
    temporary = home / "tmp"
    cache = home / "cache"
    config = home / "config"
    temporary.mkdir()
    cache.mkdir()
    config.mkdir()

    environment = {
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": os.environ.get("PATH", os.defpath),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(temporary),
        "TEMP": str(temporary),
        "TMP": str(temporary),
        "XDG_CACHE_HOME": str(cache),
        "XDG_CONFIG_HOME": str(config),
    }
    environment.update(_OFFLINE_FLAGS)
    if os.name == "nt":  # pragma: no cover - Windows-only environment names.
        environment["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        environment["USERPROFILE"] = str(home)
    return environment


def _python_path(
    python_executable: str,
    *,
    path: str,
) -> Path | None:
    """Resolve the selected interpreter without dereferencing venv symlinks."""
    discovered = shutil.which(python_executable, path=path)
    if discovered is None:
        return None
    candidate = Path(discovered)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return candidate


def _entry_point_path(python_path: Path) -> Path | None:
    """Find the console script installed beside the selected interpreter."""
    script_name = "openmed.exe" if os.name == "nt" else "openmed"
    adjacent = python_path.parent / script_name
    if adjacent.is_file():
        return adjacent
    return None


def _run_captured(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    runner: CommandRunner,
    timeout: float = COMMAND_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str] | None:
    """Run a child command without exposing its stdout or stderr."""
    try:
        return runner(
            list(command),
            capture_output=True,
            check=False,
            cwd=cwd,
            env=dict(environment),
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _parse_version(output: str | None) -> str | None:
    if not output or len(output) > len("openmed ") + _MAX_VERSION_LENGTH + 1:
        return None
    match = _VERSION_RE.fullmatch(output.strip())
    return match.group(1) if match else None


def _manifest_check(
    result: subprocess.CompletedProcess[str] | None,
) -> CheckResult:
    if result is None or result.returncode != 0:
        return _failed("bundled_manifest", "command_failed")
    try:
        payload = json.loads(result.stdout or "")
    except (TypeError, json.JSONDecodeError):
        return _failed("bundled_manifest", "invalid_json")

    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return _failed("bundled_manifest", "invalid_result")
    if not isinstance(data, dict) or data.get("ok") is not True:
        return _failed("bundled_manifest", "asset_validation_failed")
    if data.get("violation_count") != 0:
        return _failed("bundled_manifest", "asset_validation_failed")

    row_count = None
    messages = data.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, str):
                continue
            match = _MANIFEST_ROW_RE.search(message)
            if match:
                row_count = int(match.group(1))
                break

    if row_count is None:
        return _failed("bundled_manifest", "invalid_result")
    return _passed("bundled_manifest", manifest_rows=row_count)


def _synthetic_check(
    python_executable: str,
    *,
    expected_version: str,
    cwd: Path,
    environment: Mapping[str, str],
    runner: CommandRunner,
) -> CheckResult:
    command = [python_executable, "-I", "-c", _SYNTHETIC_PROBE]
    first = _run_captured(
        command,
        cwd=cwd,
        environment=environment,
        runner=runner,
    )
    second = _run_captured(
        command,
        cwd=cwd,
        environment=environment,
        runner=runner,
    )
    if (
        first is None
        or second is None
        or first.returncode != 0
        or second.returncode != 0
    ):
        return _failed("synthetic_offline_command", "command_failed")
    if first.stdout != second.stdout:
        return _failed("synthetic_offline_command", "non_deterministic_output")

    try:
        payload = json.loads(first.stdout or "")
    except (TypeError, json.JSONDecodeError):
        return _failed("synthetic_offline_command", "invalid_json")
    if not isinstance(payload, dict):
        return _failed("synthetic_offline_command", "invalid_result")
    if payload.get("entry_point_declared") is not True:
        return _failed("synthetic_offline_command", "entry_point_not_declared")
    package_version = payload.get("package_version")
    if (
        not isinstance(package_version, str)
        or len(package_version) > _MAX_VERSION_LENGTH
        or _SAFE_VERSION_RE.fullmatch(package_version) is None
    ):
        return _failed("synthetic_offline_command", "invalid_package_version")
    if package_version != expected_version:
        return _failed("synthetic_offline_command", "version_mismatch")
    if payload.get("change_count") != 1:
        return _failed("synthetic_offline_command", "unexpected_change_count")
    if not all(
        isinstance(payload.get(key), str) and _HASH_RE.fullmatch(payload[key])
        for key in ("document_hash", "surface_hash")
    ):
        return _failed("synthetic_offline_command", "unsafe_or_invalid_hash")

    return _passed(
        "synthetic_offline_command",
        change_count=1,
        document_hash=payload["document_hash"],
        surface_hash=payload["surface_hash"],
    )


def run_smoke_check(
    *,
    python_executable: str = sys.executable,
    runner: CommandRunner = subprocess.run,
    brief_profile: str | None = None,
) -> SmokeReport:
    """Run the installed entry point and deterministic offline runtime probe.

    The selected interpreter must already contain an OpenMed installation. The
    checker never invokes a package installer or a network client; its clean
    temporary home only prevents host configuration, caches, and credentials
    from affecting the evidence.
    """
    if brief_profile is not None and brief_profile not in PROBE_PROFILES:
        raise ValueError("invalid smoke profile")
    with tempfile.TemporaryDirectory(prefix="openmed-install-smoke-") as raw_home:
        home = Path(raw_home)
        environment = _clean_environment(home)
        workdir = home / "work"
        workdir.mkdir()
        python_path = _python_path(
            python_executable,
            path=environment["PATH"],
        )
        if python_path is None:
            return SmokeReport(
                status="failed",
                checks=(_failed("entry_point", "python_not_found"),),
            )
        # Resolve a bare interpreter name using the caller's PATH, then remove
        # every unrelated environment from the child executable search path.
        environment["PATH"] = str(python_path.parent)
        entry_point = _entry_point_path(python_path)
        if entry_point is None:
            return SmokeReport(
                status="failed",
                checks=(_failed("entry_point", "not_installed"),),
            )

        version_result = _run_captured(
            [str(entry_point), "--version"],
            cwd=workdir,
            environment=environment,
            runner=runner,
        )
        version = _parse_version(
            version_result.stdout if version_result is not None else None
        )
        if version_result is None or version_result.returncode != 0:
            return SmokeReport(
                status="failed",
                checks=(_failed("entry_point", "command_failed"),),
            )
        if version is None:
            return SmokeReport(
                status="failed",
                checks=(_failed("entry_point", "invalid_version_output"),),
            )

        # Do not copy even a version-shaped child value into the report until
        # the isolated metadata probe confirms that it belongs to this install.
        checks = [_passed("entry_point")]
        manifest_result = _run_captured(
            [str(entry_point), "models", "validate", "--json"],
            cwd=workdir,
            environment=environment,
            runner=runner,
        )
        manifest_check = _manifest_check(manifest_result)
        checks.append(manifest_check)
        if manifest_check.status != "passed":
            return SmokeReport(status="failed", checks=tuple(checks))

        synthetic_check = _synthetic_check(
            str(python_path),
            expected_version=version,
            cwd=workdir,
            environment=environment,
            runner=runner,
        )
        checks.append(synthetic_check)
        status = "passed" if synthetic_check.status == "passed" else "failed"
        if status == "passed":
            checks[0] = _passed("entry_point", version=version)
        if status == "passed" and brief_profile is not None:
            script = workdir / "probe.py"
            shutil.copyfile(Path(__file__), script)
            result = _run_captured(
                [
                    str(python_path),
                    "-I",
                    str(script),
                    "--_brief-probe",
                    brief_profile,
                    "--source-root",
                    str(Path(__file__).resolve().parents[2]),
                ],
                cwd=workdir,
                environment=environment,
                runner=runner,
                timeout=BRIEF_PROBE_TIMEOUT_SECONDS,
            )
            checks.extend(_brief_probe_results(result, brief_profile))
            status = "passed" if all(c.status == "passed" for c in checks) else "failed"
        return SmokeReport(status=status, checks=tuple(checks))


def _expected_checks(profile: str) -> tuple[str, ...]:
    """Return the ordered child checks a probe profile must report."""
    if profile == FEDERATED_PROFILE:
        return FEDERATED_CHECKS
    if profile == "adapters":
        return BRIEF_CHECKS
    return tuple(name for name in BRIEF_CHECKS if name not in ADAPTER_CHECKS)


def _brief_probe_results(result, profile: str) -> tuple[CheckResult, ...]:
    """Allow-list child fields; never relay arbitrary output or exceptions."""
    if result is None:
        return (_failed("brief_probe", "command_failed"),)
    try:
        payload = json.loads(result.stdout)
        expected = list(_expected_checks(profile))
        rows = payload["checks"]
        if not isinstance(rows, list) or not rows or len(rows) > len(expected):
            raise ValueError
        checks = []
        for row, name in zip(rows, expected):
            reasons = _CHECK_FAILURE_REASONS.get(name, _GENERIC_FAILURE_REASONS)
            if row == {"name": name, "status": "passed"}:
                checks.append(_passed(name))
            elif any(
                row == {"name": name, "status": "failed", "reason": reason}
                for reason in reasons
            ):
                checks.append(_failed(name, row["reason"]))
            else:
                raise ValueError
        passed = len(checks) == len(expected) and all(
            c.status == "passed" for c in checks
        )
        if (result.returncode == 0) != passed or payload["status"] != (
            "passed" if passed else "failed"
        ):
            raise ValueError
        if not passed and checks[-1].status != "failed":
            raise ValueError
        return tuple(checks)
    except (ValueError, KeyError, TypeError):
        return (_failed("brief_probe", "invalid_result"),)


def _omit_packaged_resources(
    artifact: Path, destination: Path, resources: Sequence[str]
) -> Path:
    """Create a damaged artifact in a disposable directory for a negative control.

    Every named ``openmed/`` resource must be present exactly once, so a control
    cannot pass against an artifact that already lacked it.
    """
    import tarfile
    import zipfile

    target = destination / artifact.name
    suffixes = {"openmed/" + resource for resource in resources}
    omitted = []

    def matched(name: str, *, wheel: bool) -> str | None:
        # Wheels hold package paths at the root; sdists under one project dir.
        candidate = name if wheel else name.partition("/")[2]
        return candidate if candidate in suffixes else None

    if artifact.suffix == ".whl":
        with (
            zipfile.ZipFile(artifact) as source,
            zipfile.ZipFile(target, "w") as output,
        ):
            for member in source.infolist():
                suffix = matched(member.filename, wheel=True)
                if suffix is not None:
                    omitted.append(suffix)
                else:
                    output.writestr(member, source.read(member))
    else:
        with (
            tarfile.open(artifact, "r:gz") as source,
            tarfile.open(target, "w:gz") as output,
        ):
            for member in source.getmembers():
                suffix = matched(member.name, wheel=False)
                if suffix is not None:
                    omitted.append(suffix)
                else:
                    output.addfile(
                        member, source.extractfile(member) if member.isfile() else None
                    )
    if sorted(omitted) != sorted(suffixes):
        raise ValueError("invalid resource inventory")
    return target


def _artifact_digest(artifact: Path) -> str:
    import hashlib

    with artifact.open("rb") as handle:
        return "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()


def _plant_synthetic_modules(python: Path, root: Path, modules: Sequence[str]) -> bool:
    """Make empty top-level stand-ins resolvable inside a disposable venv.

    The stand-ins are never imported by the probe, which only resolves them;
    the target must lie inside the disposable directory.
    """
    try:
        result = subprocess.run(
            [str(python), "-I", "-c", _PURELIB_QUERY],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
        if result.returncode != 0:
            return False
        purelib = Path((result.stdout or "").strip()).resolve()
        if not purelib.is_dir() or not purelib.is_relative_to(root.resolve()):
            return False
        for module in modules:
            package = purelib / module
            package.mkdir()
            (package / "__init__.py").write_text(
                '"""Synthetic smoke-check stand-in; resolved, never imported."""\n',
                encoding="utf-8",
            )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return True


def run_artifact_checks(
    directory: Path, *, python_executable: str, constraints: Path | None = None
) -> dict[str, Any]:
    """Install both artifacts in disposable core/extras environments, then probe.

    Only this explicit mode invokes uv and may download build/package dependencies.
    Each runtime probe still runs offline, outside the source and without weights.
    Every row records the original artifact's SHA-256 digest; negative controls
    install a damaged copy, or plant a synthetic stand-in module in the
    disposable environment, and pass only when the expected check rejects it.
    """
    artifacts = [list(directory.glob(pattern)) for pattern in ("*.whl", "*.tar.gz")]
    if any(len(matches) != 1 for matches in artifacts):
        raise ValueError("expected one wheel and one sdist")
    uv = shutil.which("uv")
    if uv is None:
        raise ValueError("uv required")
    rows = []
    for artifact_type, matches in zip(("wheel", "sdist"), artifacts):
        artifact = matches[0].resolve()
        digest = _artifact_digest(artifact)
        for profile in (
            *BRIEF_PROFILES,
            *NEGATIVE_CONTROLS,
            FEDERATED_PROFILE,
            *ENVIRONMENT_CONTROLS,
        ):
            row = dict(
                artifact=artifact_type, digest=digest, profile=profile, status="failed"
            )
            control = NEGATIVE_CONTROLS.get(profile)
            planted = ENVIRONMENT_CONTROLS.get(profile)
            # (probe profile, check that must fail, reason it must report)
            expected = None
            if control is not None:
                expected = (control[1], control[2], None)
            elif planted is not None:
                expected = planted[1:]
            probe = profile if expected is None else expected[0]
            with tempfile.TemporaryDirectory(prefix="openmed-artifact-") as temporary:
                root = Path(temporary)
                env = root / "venv"
                python = env / (
                    "Scripts/python.exe" if os.name == "nt" else "bin/python"
                )
                selected = artifact
                if control is not None:
                    selected = _omit_packaged_resources(artifact, root, control[0])
                requirement = str(selected) + PROFILE_EXTRAS.get(probe, "")
                install = [uv, "pip", "install", "--python", str(python), requirement]
                if constraints is not None:
                    install.extend(["--constraint", str(constraints.resolve())])
                prepared = True
                for command in (
                    [uv, "venv", "--python", python_executable, str(env)],
                    install,
                ):
                    try:
                        result = subprocess.run(
                            command,
                            cwd=root,
                            capture_output=True,
                            text=True,
                            timeout=300,
                            check=False,
                        )
                        if result.returncode != 0:
                            prepared = False
                            break
                    except (OSError, subprocess.TimeoutExpired):
                        prepared = False
                        break
                if not prepared:
                    row["reason"] = "installation_failed"
                elif planted is not None and not _plant_synthetic_modules(
                    python, root, planted[0]
                ):
                    row["reason"] = "control_setup_failed"
                else:
                    report = run_smoke_check(
                        python_executable=str(python), brief_profile=probe
                    )
                    if expected is not None:
                        failed = [c for c in report.checks if c.status == "failed"]
                        passed = (
                            report.status == "failed"
                            and len(failed) == 1
                            and failed[0].name == expected[1]
                            and expected[2] in (None, failed[0].details.get("reason"))
                        )
                        row["status"] = "passed" if passed else "failed"
                        row["reason"] = (
                            f"{profile}_rejected"
                            if passed
                            else "negative_control_failed"
                        )
                    else:
                        row["status"] = report.status
                        row["checks"] = report.to_dict()["checks"]
            rows.append(row)
            # Controlled progress only; never print installer output or paths.
            print(json.dumps(row, sort_keys=True), flush=True)
    return dict(
        schema_version=1,
        status="passed" if all(r["status"] == "passed" for r in rows) else "failed",
        checks=rows,
    )


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PII_MODEL_SOURCE = REPO_ROOT / "tests" / "fixtures" / "onnx" / "tiny_pii"


def plant_network_guard(site_dir: Path, root: Path) -> bool:
    """Write the socket guard as ``sitecustomize`` into a disposable environment.

    The guard is inert unless ``OPENMED_SMOKE_NETWORK_LOG`` is set. When it is,
    every ``connect``, ``connect_ex``, ``create_connection`` and
    ``getaddrinfo`` call appends one fixed line to that file and raises. The
    site directory must lie inside ``root`` and must not already define a
    ``sitecustomize`` module.
    """
    try:
        site = Path(site_dir).resolve()
        if not site.is_dir() or not site.is_relative_to(Path(root).resolve()):
            return False
        target = site / "sitecustomize.py"
        if target.exists():
            return False
        target.write_text(_NETWORK_GUARD, encoding="utf-8")
    except OSError:
        return False
    return True


def _network_attempts(log: Path) -> int:
    """Return recorded connection attempts, or -1 when the log is unreadable."""
    try:
        return len(log.read_text(encoding="ascii").splitlines())
    except FileNotFoundError:
        return 0
    except (OSError, UnicodeDecodeError):
        return -1


def _run_with_input(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    runner: CommandRunner,
    stdin_text: str,
    timeout: float,
) -> subprocess.CompletedProcess[str] | None:
    try:
        return runner(
            list(command),
            capture_output=True,
            check=False,
            cwd=cwd,
            env=dict(environment),
            input=stdin_text,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def run_pii_probe(
    python_path: Path, *, runner: CommandRunner = subprocess.run
) -> SmokeReport:
    """Redact a synthetic note offline in an installed ``openmed[pii]`` venv.

    The environment must already hold the network guard from
    :func:`plant_network_guard` and the companion model wheel. Checks stop at
    the first failure. Only fixed check names, reason codes and counts are
    reported, never child output, note text or paths.
    """
    checks: list[CheckResult] = []

    def stop(name: str, reason: str) -> SmokeReport:
        checks.append(_failed(name, reason))
        return SmokeReport(status="failed", checks=tuple(checks))

    with tempfile.TemporaryDirectory(prefix="openmed-pii-smoke-") as raw_home:
        home = Path(raw_home)
        environment = _clean_environment(home)
        workdir = home / "work"
        workdir.mkdir()
        log = home / "network.log"
        environment[NETWORK_LOG_ENV] = str(log)
        environment["PATH"] = str(Path(python_path).parent)
        python = str(python_path)

        control = _run_captured(
            [python, "-I", "-c", _GUARD_CONTROL],
            cwd=workdir,
            environment=environment,
            runner=runner,
        )
        if control is None or control.returncode == 0 or _network_attempts(log) < 1:
            return stop("network_guard", "guard_inactive")
        log.unlink()
        checks.append(_passed("network_guard"))

        heavy = _run_captured(
            [python, "-I", "-c", _HEAVY_RUNTIME_QUERY],
            cwd=workdir,
            environment=environment,
            runner=runner,
        )
        try:
            present = json.loads(heavy.stdout) if heavy is not None else None
        except (TypeError, json.JSONDecodeError):
            present = None
        if heavy is None or heavy.returncode != 0 or not isinstance(present, list):
            return stop("torch_absent", "invalid_result")
        if present:
            return stop("torch_absent", "heavy_runtime_present")
        checks.append(_passed("torch_absent"))

        entry_point = _entry_point_path(Path(python_path))
        if entry_point is None:
            return stop("pii_redact", "entry_point_missing")
        source = workdir / "note.txt"
        target = workdir / "note.redacted.txt"
        source.write_text(_PII_NOTE, encoding="utf-8")
        redact = _run_captured(
            [str(entry_point), "redact", source.name, target.name],
            cwd=workdir,
            environment=environment,
            runner=runner,
            timeout=PII_TIMEOUT_SECONDS,
        )
        if redact is None or redact.returncode != 0:
            return stop("pii_redact", "command_failed")
        if not target.is_file():
            return stop("pii_redact", "output_missing")
        checks.append(_passed("pii_redact", exit_code=0))

        try:
            redacted = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return stop("identifiers_removed", "output_unreadable")
        remaining = sum(1 for value in _PII_IDENTIFIERS if value in redacted)
        if remaining:
            return stop("identifiers_removed", "identifiers_remaining")
        if redacted.count("\n") != _PII_NOTE.count("\n"):
            return stop("identifiers_removed", "line_count_changed")
        checks.append(
            _passed(
                "identifiers_removed",
                identifiers_checked=len(_PII_IDENTIFIERS),
                identifiers_remaining=0,
            )
        )

        probe = _run_with_input(
            [python, "-I", "-c", _MODEL_SOURCE_QUERY],
            cwd=workdir,
            environment=environment,
            runner=runner,
            stdin_text=_PII_NOTE,
            timeout=PII_TIMEOUT_SECONDS,
        )
        try:
            model_source = json.loads(probe.stdout) if probe is not None else None
        except (TypeError, json.JSONDecodeError):
            model_source = None
        if probe is None or probe.returncode != 0:
            return stop("bundled_model_source", "command_failed")
        if model_source != "bundled":
            return stop("bundled_model_source", "model_source_mismatch")
        checks.append(_passed("bundled_model_source", source="bundled"))

        attempts = _network_attempts(log)
        if attempts < 0:
            return stop("no_network", "network_log_unreadable")
        if attempts:
            return stop("no_network", "network_attempted")
        checks.append(_passed("no_network", attempts=0))
    return SmokeReport(status="passed", checks=tuple(checks))


def build_synthetic_companion(
    out_dir: Path,
    *,
    source_root: Path = REPO_ROOT,
    model_source: Path = DEFAULT_PII_MODEL_SOURCE,
) -> Path:
    """Build an ``openmed-pii-model-en`` wheel around the tiny synthetic model.

    The committed companion manifest is re-pinned to the synthetic fixture
    files, so the build exercises the real builder, package module, license
    files and digest checks without downloading weights.
    """
    import hashlib
    import importlib.util

    script = source_root / "packaging" / "pii-model-en" / "build_wheel.py"
    spec = importlib.util.spec_from_file_location(
        "openmed_pii_companion_builder", script
    )
    if spec is None or spec.loader is None:
        raise ValueError("companion builder unavailable")
    builder = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = builder
    spec.loader.exec_module(builder)

    manifest = json.loads((script.parent / "manifest.json").read_text("utf-8"))
    manifest["model"]["repo_id"] = PII_SYNTHETIC_REPO_ID
    manifest["model"]["revision"] = "0" * 40
    manifest["files"] = []
    for name in PII_COMPANION_FILES:
        data = (model_source / name).read_bytes()
        manifest["files"].append(
            {
                "path": name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    loaded = builder.load_manifest(manifest_path)
    wheel, _ = builder.build_wheel(
        loaded, builder.local_sources(loaded, model_source), out_dir / "dist"
    )
    return wheel


def _venv_purelib(python: Path, root: Path) -> Path | None:
    try:
        result = subprocess.run(
            [str(python), "-I", "-c", _PURELIB_QUERY],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    purelib = Path((result.stdout or "").strip()).resolve()
    return purelib if purelib.is_relative_to(root.resolve()) else None


def run_pii_artifact_check(
    directory: Path,
    *,
    python_executable: str,
    constraints: Path | None = None,
    source_root: Path = REPO_ROOT,
    model_source: Path = DEFAULT_PII_MODEL_SOURCE,
) -> dict[str, Any]:
    """Install the wheel with ``[pii]`` in a fresh venv and redact offline.

    Like :func:`run_artifact_checks`, only installation uses ``uv`` and may
    download dependencies. The redaction itself runs with the offline flags
    set and the socket guard active, and fails on any connection attempt.
    """
    wheels = sorted(directory.glob("openmed-*.whl"))
    if len(wheels) != 1:
        raise ValueError("expected one openmed wheel")
    uv = shutil.which("uv")
    if uv is None:
        raise ValueError("uv required")
    artifact = wheels[0].resolve()
    row: dict[str, Any] = dict(
        artifact="wheel",
        digest=_artifact_digest(artifact),
        profile=PII_PROFILE,
        status="failed",
    )
    with tempfile.TemporaryDirectory(prefix="openmed-pii-artifact-") as temporary:
        root = Path(temporary)
        env = root / "venv"
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        try:
            companion = build_synthetic_companion(
                root / "companion", source_root=source_root, model_source=model_source
            )
        except Exception:
            companion = None
        install = [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            str(artifact) + PII_EXTRAS,
            str(companion),
        ]
        if constraints is not None:
            install.extend(["--constraint", str(constraints.resolve())])
        prepared = companion is not None
        if not prepared:
            row["reason"] = "companion_build_failed"
        for command in (
            [uv, "venv", "--python", python_executable, str(env)],
            install,
        ):
            if not prepared:
                break
            try:
                result = subprocess.run(
                    command,
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=PII_TIMEOUT_SECONDS,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                result = None
            if result is None or result.returncode != 0:
                prepared = False
                row["reason"] = "installation_failed"
        if prepared:
            purelib = _venv_purelib(python, root)
            if purelib is None or not plant_network_guard(purelib, root):
                row["reason"] = "control_setup_failed"
            else:
                report = run_pii_probe(python)
                row["status"] = report.status
                row["checks"] = report.to_dict()["checks"]
    # Controlled progress only; never print installer output or paths.
    print(json.dumps(row, sort_keys=True), flush=True)
    return dict(schema_version=1, status=row["status"], checks=[row])


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python",
        dest="python_executable",
        default=sys.executable,
        help="Python executable for the installed OpenMed environment.",
    )
    parser.add_argument("--brief-profile", choices=PROBE_PROFILES)
    parser.add_argument(
        "--artifacts",
        type=Path,
        help="Explicitly install and check a wheel/sdist directory using uv.",
    )
    parser.add_argument(
        "--constraints",
        type=Path,
        help="Frozen constraints for artifact dependency installation.",
    )
    parser.add_argument(
        "--profile",
        choices=ARTIFACT_PROFILES,
        default="default",
        help=(
            "Artifact profile: 'default' checks core, adapter and federated "
            "installs of the wheel and sdist; 'pii' installs the wheel with "
            "[pii] plus a synthetic companion model and redacts offline."
        ),
    )
    parser.add_argument(
        "--pii-python",
        help="Interpreter for the pii profile venv (defaults to --python).",
    )
    parser.add_argument("--report", type=Path, help="Write the value-free JSON report.")
    parser.add_argument(
        "--_brief-probe", choices=PROBE_PROFILES, help=argparse.SUPPRESS
    )
    parser.add_argument("--source-root", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Print one smoke report and return its release-gate status."""
    args = _parse_args(argv)
    try:
        if args._brief_probe == FEDERATED_PROFILE:
            report = _run_federated_probe(args.source_root)
        elif args._brief_probe:
            report = _run_brief_probe(args._brief_probe, args.source_root)
        elif args.artifacts:
            if args.profile == PII_PROFILE:
                payload = run_pii_artifact_check(
                    args.artifacts,
                    python_executable=args.pii_python or args.python_executable,
                    constraints=args.constraints,
                )
            else:
                payload = run_artifact_checks(
                    args.artifacts,
                    python_executable=args.python_executable,
                    constraints=args.constraints,
                )
            if args.report:
                args.report.write_text(
                    json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8"
                )
            return 0 if payload["status"] == "passed" else 1
        else:
            report = run_smoke_check(
                python_executable=args.python_executable,
                brief_profile=args.brief_profile,
            )
    except Exception:  # pragma: no cover - defensive privacy boundary.
        report = SmokeReport(
            status="failed",
            checks=(_failed("smoke_check", "internal_error"),),
        )
    print(report.to_json())
    if args.report:
        args.report.write_text(report.to_json() + "\n", encoding="utf-8")
    return 0 if report.status == "passed" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

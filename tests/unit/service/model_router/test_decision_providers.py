"""Register decision-server backends as model-router providers.

Every decision server here is an in-process ``http.server`` on loopback. The
private-network cases redirect ``socket.create_connection`` to it and record
the address the backend dialed, so no test reaches another host. Fixture text
is synthetic.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import socket
import struct
import threading
import zlib
from collections.abc import Callable, Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmed.core.errors import ConfigurationError
from openmed.mcp.server import build_mcp_tool_handlers
from openmed.service.app import _service_decision_backend, create_app
from openmed.service.model_router import (
    DECISION_ROUTE_DENIAL_CODES,
    DECISION_ROUTE_DENIED_CODE,
    PROVIDER_REASON_CODES,
    ApiShape,
    DecisionProvider,
    DecisionProviderError,
    DecisionProviderSpec,
    DecisionRouteDeniedError,
    EgressClass,
    ModelProviderError,
    ModelRouteError,
    ProviderSpec,
    RoutedDecisionBackend,
    RoutedQuestionSetDecisionBackend,
    RouteTable,
    load_decision_provider,
    local_decision_provider,
    route_decision_backend,
    routed_service_backend,
)
from openmed.structured.decision import (
    DETERMINISTIC_DECISION_BACKEND,
    DecisionBackendOutput,
    DecisionError,
    DecisionMode,
    DecisionQuestion,
    DecisionRequest,
    DecisionState,
    decide,
)
from openmed.structured.decision_media import DecisionMedia
from openmed.structured.decision_server import DecisionServerBackend

pytestmark = pytest.mark.usefixtures("acknowledged_clinician_review")

MODEL = "synthetic-org/decider-4b"
REVISION = "0123456789abcdef0123456789abcdef01234567"
INPUT_TEXT = "Synthetic ticket ZX-4471: checkout fails for every synthetic customer."
INSTRUCTIONS = "Which synthetic queue should review ticket ZX-4471?"
OPTION_TEXT = "synthetic-payments-queue"
PHI_SENTINEL = "SENTINEL-ROE MRN: 00012345"
PRIVATE_ORIGIN = "http://10.24.8.9:8000"
PRIVATE_ENDPOINT = f"{PRIVATE_ORIGIN}/v1/systemone"
SYNTHETIC_TOKEN = "synthetic-bearer-key-0042"
SOCKET_PATH = "/run/openmed-synthetic/decider.sock"

SYSTEM_ONE_RESPONSE: dict[str, Any] = {
    "model": MODEL,
    "answers": {
        "queue": {
            "type": "choice",
            "choice": OPTION_TEXT,
            "confidence": 0.81,
            "probabilities": {OPTION_TEXT: 0.9, "web": 0.05, "support": 0.05},
        }
    },
    "probability_source": "native",
    "usage": {"input_tokens": 231, "output_tokens": 3},
}


# ---------------------------------------------------------------------------
# In-process fake decision server
# ---------------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        owner: FakeServer = self.server.owner  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length") or 0)
        owner.received.append(self.rfile.read(length))
        body = json.dumps(SYSTEM_ONE_RESPONSE).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return None


class _Server(ThreadingHTTPServer):
    daemon_threads = True


class FakeServer:
    def __init__(self) -> None:
        self.server = _Server(("127.0.0.1", 0), _Handler)
        self.server.owner = self  # type: ignore[attr-defined]
        self.port = self.server.server_address[1]
        self.origin = f"http://127.0.0.1:{self.port}"
        self.received: list[bytes] = []
        self._thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def server() -> Iterator[FakeServer]:
    fake = FakeServer()
    yield fake
    fake.close()


@pytest.fixture(autouse=True)
def online(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENMED_OFFLINE", raising=False)


@pytest.fixture
def private_network(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, int]]:
    """Stand in for the private network: dial the in-process server instead."""

    dialed: list[tuple[str, int]] = []
    real_create_connection = socket.create_connection

    def create_connection(address: tuple[str, int], *args: Any, **kwargs: Any):
        dialed.append(address)
        return real_create_connection(("127.0.0.1", server.port), *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", create_connection)
    return dialed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _declaration(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "kind": "decision_server",
        "provider_id": "local-decider",
        "api_shape": "system_one",
        "egress_class": "loopback",
        "endpoint": "http://127.0.0.1:8080/v1/systemone",
        "model_id": MODEL,
        "revision": REVISION,
        "license_id": "Apache-2.0",
    }
    values.update(overrides)
    return {key: value for key, value in values.items() if value is not None}


def _private_declaration(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "provider_id": "private-decider",
        "egress_class": "private_network",
        "endpoint": PRIVATE_ENDPOINT,
        "contains_phi": False,
    }
    values.update(overrides)
    return _declaration(**values)


def _route(provider_id: str, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "route_id": f"decisions-{provider_id}",
        "surface": "decisions",
        "tasks": ["classify"],
        "models": ["*"],
        "providers": [provider_id],
        "data_class": "redacted_text",
    }
    values.update(overrides)
    return values


def _table(providers: list[dict[str, Any]], routes: list[dict[str, Any]]) -> RouteTable:
    return RouteTable.from_mapping({"providers": providers, "routes": routes})


def _spec(declaration: dict[str, Any]) -> DecisionProviderSpec:
    spec = ProviderSpec.from_mapping(declaration)
    assert isinstance(spec, DecisionProviderSpec)
    return spec


def _load(declaration: dict[str, Any], **kwargs: Any) -> DecisionProvider:
    kwargs.setdefault("resolver", lambda host, port: ["127.0.0.1"])
    return load_decision_provider(_spec(declaration), **kwargs)


def _question_set(**overrides: Any) -> DecisionRequest:
    values: dict[str, Any] = {
        "mode": DecisionMode.QUESTION_SET,
        "input_text": INPUT_TEXT,
        "timeout_ms": 5000,
        "questions": (
            DecisionQuestion(
                question_id="queue",
                mode=DecisionMode.FIXED_CHOICE,
                options=(OPTION_TEXT, "web", "support"),
                option_descriptions=("Synthetic payments", None, "Support"),
                instructions=INSTRUCTIONS,
            ),
        ),
    }
    values.update(overrides)
    return DecisionRequest(**values)


def _png() -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
        + chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# Declaration
# ---------------------------------------------------------------------------


def test_route_table_declares_decision_servers_without_leaking_endpoints(
    tmp_path: Path,
) -> None:
    socket_path = str(tmp_path / "decider.sock")
    table = _table(
        [
            _declaration(),
            _declaration(
                provider_id="socket-decider",
                endpoint=None,
                unix_socket=socket_path,
                api_shape="openai_decisions",
            ),
            _private_declaration(),
            _private_declaration(
                provider_id="named-decider",
                endpoint="http://decider.internal:8000/v1/systemone",
            ),
        ],
        [_route("private-decider")],
    )

    specs = {spec.provider_id: spec for spec in table.registry.providers}
    assert all(isinstance(spec, DecisionProviderSpec) for spec in specs.values())
    assert specs["socket-decider"].api_shape is ApiShape.OPENAI_DECISIONS
    assert specs["named-decider"].egress_class is EgressClass.PRIVATE_NETWORK
    view = json.dumps(table.to_safe_dict()) + repr(table.registry.providers)
    for secret in (socket_path, "10.24.8.9", "127.0.0.1", "decider.internal"):
        assert secret not in view
    safe = specs["socket-decider"].to_safe_dict()
    assert safe["kind"] == "decision_server"
    assert safe["transport"] == "unix_socket"
    assert safe["endpoint_digest"].startswith("sha256:")
    assert safe["contains_phi"] is True
    assert specs["private-decider"].to_capability_entry() == {
        "name": "private-decider",
        "api_shape": "system_one",
        "egress_class": "private_network",
    }


@pytest.mark.parametrize(
    ("declaration", "reason_code", "pointer"),
    [
        (
            _declaration(egress_class="public_internet"),
            "egress_class_not_permitted",
            "/providers/0/egress_class",
        ),
        (
            _declaration(egress_class="local_only"),
            "egress_class_mismatch",
            "/providers/0/egress_class",
        ),
        (
            _declaration(endpoint="http://decider.internal:8000/v1/systemone"),
            "egress_class_mismatch",
            "/providers/0/egress_class",
        ),
        (
            _private_declaration(endpoint="http://127.0.0.1:8000/v1/systemone"),
            "egress_class_mismatch",
            "/providers/0/egress_class",
        ),
        (
            _declaration(endpoint="http://93.184.216.34:8000/v1/systemone"),
            "egress_class_mismatch",
            "/providers/0/egress_class",
        ),
        (
            _private_declaration(contains_phi=True),
            "phi_requires_loopback",
            "/providers/0/contains_phi",
        ),
        (
            _declaration(api_shape="openai_chat"),
            "invalid_decision_provider",
            "/providers/0",
        ),
        (
            _declaration(unix_socket="/run/decider.sock"),
            "invalid_decision_provider",
            "/providers/0",
        ),
        (_declaration(endpoint=None), "missing_endpoint", "/providers/0/endpoint"),
        (
            _declaration(endpoint=None, unix_socket="relative/decider.sock"),
            "invalid_endpoint",
            "/providers/0/endpoint",
        ),
        (
            _declaration(path="/v1/systemone"),
            "invalid_decision_provider",
            "/providers/0",
        ),
        (_declaration(model_id=None), "missing_field", "/providers/0/model_id"),
        (_declaration(kind="model"), "invalid_value", "/providers/0/kind"),
        (_declaration(contains_phi="no"), "invalid_type", "/providers/0/contains_phi"),
    ],
    ids=[
        "public-internet",
        "local-only",
        "hostname-loopback",
        "loopback-literal-private",
        "public-literal",
        "private-with-phi",
        "chat-shape",
        "endpoint-and-socket",
        "no-endpoint",
        "relative-socket",
        "path-without-socket",
        "no-model-id",
        "unknown-kind",
        "non-boolean-phi",
    ],
)
def test_malformed_decision_providers_fail_table_validation(
    declaration: dict[str, Any], reason_code: str, pointer: str
) -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        _table([declaration], [])

    assert excinfo.value.reason_code == reason_code
    assert excinfo.value.pointer == pointer


def test_decision_fields_need_the_decision_server_kind() -> None:
    plain = {
        "provider_id": "chat",
        "api_shape": "openai_chat",
        "egress_class": "loopback",
        "endpoint": "http://127.0.0.1:8081/v1/chat/completions",
        "model_id": MODEL,
    }

    with pytest.raises(ModelRouteError) as in_table:
        _table([plain], [])
    with pytest.raises(ModelProviderError) as direct:
        DecisionProviderSpec.from_mapping({**_declaration(), "kind": None})

    assert in_table.value.reason_code == "invalid_provider"
    assert direct.value.reason_code == "invalid_provider"
    assert "egress_class_not_permitted" in PROVIDER_REASON_CODES


# ---------------------------------------------------------------------------
# Loading: the egress class comes from the backend's scope
# ---------------------------------------------------------------------------


def test_loopback_provider_resolving_to_a_private_address_is_refused() -> None:
    declaration = _declaration(endpoint="http://localhost:8080/v1/systemone")

    with pytest.raises(DecisionProviderError) as excinfo:
        _load(declaration, resolver=lambda host, port: ["10.24.8.9"])
    with pytest.raises(DecisionProviderError) as without_phi:
        _load(
            {**declaration, "contains_phi": False},
            resolver=lambda host, port: ["10.24.8.9"],
        )

    assert excinfo.value.reason_code == "egress_class_mismatch"
    assert without_phi.value.reason_code == "egress_class_mismatch"
    assert "10.24.8.9" not in str(excinfo.value) + repr(excinfo.value.details)
    assert "localhost" not in str(excinfo.value)


def test_private_hostname_must_resolve_to_private_addresses_only() -> None:
    declaration = _private_declaration(
        endpoint="http://decider.internal:8000/v1/systemone"
    )

    with pytest.raises(DecisionProviderError) as loopback_answer:
        _load(declaration, resolver=lambda host, port: ["127.0.0.1"])
    provider = _load(declaration, resolver=lambda host, port: ["10.24.8.9"])

    assert loopback_answer.value.reason_code == "egress_class_mismatch"
    assert provider.egress_class is EgressClass.PRIVATE_NETWORK


def test_load_derives_the_egress_class_from_the_backend_scope() -> None:
    loopback = _load(_declaration())
    unix = _load(
        _declaration(
            provider_id="socket-decider",
            endpoint=None,
            unix_socket=SOCKET_PATH,
        )
    )
    private = _load(_private_declaration())

    assert isinstance(loopback.backend, DecisionServerBackend)
    assert (loopback.egress_class, loopback.backend.scope.value) == (
        EgressClass.LOOPBACK,
        "loopback",
    )
    assert (unix.egress_class, unix.backend.scope.value) == (
        EgressClass.LOOPBACK,
        "unix_socket",
    )
    assert (private.egress_class, private.backend.scope.value) == (
        EgressClass.PRIVATE_NETWORK,
        "private_network",
    )
    assert private.contains_phi is False and loopback.contains_phi is True
    assert "127.0.0.1" not in repr(loopback)


def test_backend_refusals_keep_only_static_reason_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(DecisionProviderError) as bad_digest:
        _load(_declaration(license_sha256="not-a-digest"))
    with pytest.raises(DecisionProviderError) as long_socket:
        _load(_declaration(endpoint=None, unix_socket="/run/" + "s" * 120 + ".sock"))
    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    with pytest.raises(DecisionProviderError) as offline:
        _load(_private_declaration())
    clone = pickle.loads(pickle.dumps(offline.value))

    assert bad_digest.value.reason_code == "invalid_decision_provider"
    assert long_socket.value.reason_code == "decision_endpoint_refused"
    assert long_socket.value.endpoint_reason_code == "invalid_unix_socket"
    assert offline.value.reason_code == "decision_endpoint_refused"
    assert offline.value.endpoint_reason_code == "offline_mode"
    assert offline.value.details["endpoint_reason_code"] == "offline_mode"
    assert clone.endpoint_reason_code == "offline_mode"
    assert isinstance(offline.value, ConfigurationError)
    assert "10.24.8.9" not in str(offline.value)


def test_credential_file_is_read_at_load_and_never_reported(tmp_path: Path) -> None:
    key = tmp_path / "decider-key"
    key.write_text(SYNTHETIC_TOKEN + "\n")
    missing = tmp_path / "absent-key"

    provider = _load(_declaration(credential_file=str(key)))
    with pytest.raises(DecisionProviderError) as excinfo:
        _load(_declaration(credential_file=str(missing)))

    assert provider.backend.safe_metadata()["authenticated"] is True
    assert excinfo.value.reason_code == "invalid_credential_file"
    rendered = repr(provider) + str(excinfo.value) + repr(excinfo.value.details)
    assert SYNTHETIC_TOKEN not in rendered and str(tmp_path) not in rendered


def test_in_process_backends_register_as_local_only() -> None:
    provider = local_decision_provider("deterministic", DETERMINISTIC_DECISION_BACKEND)
    server_backend = _load(_declaration()).backend

    with pytest.raises(ModelProviderError) as server:
        local_decision_provider("decider", server_backend)
    with pytest.raises(ModelProviderError) as bad_id:
        local_decision_provider("Not An Id", DETERMINISTIC_DECISION_BACKEND)
    with pytest.raises(ModelProviderError) as not_backend:
        local_decision_provider("decider", object())  # type: ignore[arg-type]

    assert provider.egress_class is EgressClass.LOCAL_ONLY
    assert provider.api_shape is ApiShape.OPENMED_LOCAL
    assert provider.contains_phi is True
    assert server.value.reason_code == "egress_class_mismatch"
    assert bad_id.value.reason_code == "invalid_provider_id"
    assert not_backend.value.reason_code == "invalid_provider"
    with pytest.raises(TypeError):
        load_decision_provider(
            ProviderSpec.from_mapping(  # type: ignore[arg-type]
                {
                    "provider_id": "x",
                    "api_shape": "openmed_local",
                    "egress_class": "local_only",
                }
            )
        )


# ---------------------------------------------------------------------------
# Routing every call
# ---------------------------------------------------------------------------


def test_private_provider_without_a_route_is_denied_before_any_connection(
    server: FakeServer, private_network: list[tuple[str, int]]
) -> None:
    declaration = _private_declaration()
    provider = _load(declaration)
    unrouted = _table([declaration], [])
    routed = _table([declaration], [_route("private-decider")])

    denied = decide(_question_set(), backend=route_decision_backend(provider, unrouted))
    assert denied.state is DecisionState.FAILURE
    assert denied.code == DECISION_ROUTE_DENIED_CODE
    assert server.received == [] and private_network == []

    allowed = decide(_question_set(), backend=route_decision_backend(provider, routed))
    assert allowed.state is DecisionState.SUCCESS
    assert private_network == [("10.24.8.9", 8000)]
    assert len(server.received) == 1


def test_redacted_requests_that_trip_the_tripwire_never_open_a_socket(
    server: FakeServer, private_network: list[tuple[str, int]]
) -> None:
    declaration = _private_declaration()
    backend = route_decision_backend(
        _load(declaration), _table([declaration], [_route("private-decider")])
    )
    question = _question_set().questions[0]
    tripping = [
        _question_set(input_text=f"Synthetic note for {PHI_SENTINEL}."),
        _question_set(
            questions=(replace(question, instructions=f"Route {PHI_SENTINEL}"),)
        ),
        _question_set(
            questions=(
                replace(
                    question,
                    option_descriptions=(f"Call {PHI_SENTINEL}", None, None),
                ),
            )
        ),
    ]

    for request in tripping:
        result = decide(request, backend=backend)
        assert result.code == DECISION_ROUTE_DENIED_CODE
        with pytest.raises(DecisionRouteDeniedError) as excinfo:
            backend.check(request)
        assert excinfo.value.reason_code == "safety_sweep_tripped"
    assert server.received == [] and private_network == []


def test_tripwire_runs_on_every_text_and_fails_closed() -> None:
    declaration = _declaration(contains_phi=False)
    table = _table([declaration], [_route("local-decider")])
    seen: list[str] = []

    def spy(text: str) -> list[Any]:
        seen.append(text)
        return []

    def broken(text: str) -> list[Any]:
        raise RuntimeError(text)

    provider = _load(declaration)
    route_decision_backend(provider, table, tripwire=spy).check(_question_set())
    with pytest.raises(DecisionRouteDeniedError) as excinfo:
        route_decision_backend(provider, table, tripwire=broken).check(_question_set())

    assert {INPUT_TEXT, INSTRUCTIONS, OPTION_TEXT, "Synthetic payments"} <= set(seen)
    assert excinfo.value.reason_code == "safety_sweep_tripped"


def test_redacted_requests_with_media_are_not_routed() -> None:
    declaration = _declaration(contains_phi=False)
    backend = route_decision_backend(
        _load(declaration), _table([declaration], [_route("local-decider")])
    )
    png = _png()
    media = DecisionMedia(
        png,
        media_type="image/png",
        byte_size=len(png),
        sha256=hashlib.sha256(png).hexdigest(),
    )

    with pytest.raises(DecisionRouteDeniedError) as excinfo:
        backend.check(replace(_question_set(), media=(media,), schema_version="1.2.0"))

    assert excinfo.value.reason_code == "unswept_media"


def test_phi_providers_route_as_raw_text_under_the_data_class_matrix(
    server: FakeServer,
) -> None:
    declaration = _declaration(endpoint=f"{server.origin}/v1/systemone")
    provider = _load(declaration)
    redacted_only = _table([declaration], [_route("local-decider")])
    raw = _table(
        [declaration],
        [_route("local-decider", data_class="raw_text", allow_raw_text=True)],
    )

    denied = route_decision_backend(provider, redacted_only)
    with pytest.raises(DecisionRouteDeniedError) as excinfo:
        denied.check(_question_set(input_text=PHI_SENTINEL))
    result = decide(
        _question_set(input_text=PHI_SENTINEL),
        backend=route_decision_backend(provider, raw),
    )

    assert excinfo.value.reason_code == "data_class_not_allowed"
    assert result.state is DecisionState.SUCCESS
    assert len(server.received) == 1


def test_offline_mode_denies_private_decision_servers_first(
    server: FakeServer,
    private_network: list[tuple[str, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    declaration = _private_declaration()
    backend = route_decision_backend(
        _load(declaration), _table([declaration], [_route("private-decider")])
    )
    monkeypatch.setenv("OPENMED_OFFLINE", "1")

    with pytest.raises(DecisionRouteDeniedError) as excinfo:
        backend.check(_question_set())
    result = decide(_question_set(), backend=backend)

    assert excinfo.value.reason_code == "offline_mode"
    assert result.code == DECISION_ROUTE_DENIED_CODE
    assert server.received == [] and private_network == []


def test_route_must_name_this_provider_with_its_declared_egress_class() -> None:
    local = _declaration()
    other = _declaration(provider_id="other-decider")
    provider = _load(local)
    raw_route = {"data_class": "raw_text", "allow_raw_text": True}

    not_routed = route_decision_backend(
        provider,
        _table([local, other], [_route("other-decider", **raw_route)]),
    )
    undeclared = route_decision_backend(
        provider, _table([other], [_route("other-decider", **raw_route)])
    )
    mismatched = route_decision_backend(
        provider,
        _table(
            [
                {
                    "provider_id": "local-decider",
                    "api_shape": "openmed_local",
                    "egress_class": "local_only",
                }
            ],
            [_route("local-decider", data_class="raw_text")],
        ),
    )

    codes = []
    for backend in (not_routed, undeclared, mismatched):
        with pytest.raises(DecisionRouteDeniedError) as excinfo:
            backend.check(_question_set())
        codes.append(excinfo.value.reason_code)
    assert codes == [
        "provider_not_routed",
        "provider_not_declared",
        "egress_class_mismatch",
    ]
    assert set(codes) <= DECISION_ROUTE_DENIAL_CODES


def test_question_set_variant_follows_the_wrapped_backend() -> None:
    class ScoreOnly:
        identity = DETERMINISTIC_DECISION_BACKEND.identity

        def __init__(self) -> None:
            self.calls = 0

        def score(self, request: DecisionRequest) -> DecisionBackendOutput:
            self.calls += 1
            return DecisionBackendOutput(option_scores=(0.9, 0.05, 0.05))

    inner = ScoreOnly()
    table = _table(
        [
            {
                "provider_id": "score-only",
                "api_shape": "openmed_local",
                "egress_class": "local_only",
            }
        ],
        [_route("score-only", data_class="raw_text")],
    )
    routed = route_decision_backend(local_decision_provider("score-only", inner), table)
    server_routed = route_decision_backend(_load(_declaration()), table)

    result = decide(_question_set(), backend=routed)

    assert type(routed) is RoutedDecisionBackend
    assert not hasattr(routed, "score_questions")
    assert isinstance(server_routed, RoutedQuestionSetDecisionBackend)
    assert result.questions[0].state is not DecisionState.FAILURE
    assert inner.calls == 1
    assert routed.identity == inner.identity


def test_denials_and_decisions_are_value_free(
    server: FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    declaration = _declaration(
        endpoint=f"{server.origin}/v1/systemone", contains_phi=False
    )
    provider = _load(declaration)
    routed = route_decision_backend(
        provider, _table([declaration], [_route("local-decider")])
    )
    unrouted = route_decision_backend(provider, _table([declaration], []))
    request = _question_set(input_text=f"{INPUT_TEXT} {PHI_SENTINEL}")

    with caplog.at_level(logging.DEBUG):
        allowed = routed.check(_question_set())
        tripped = decide(request, backend=routed)
        denied = decide(_question_set(), backend=unrouted)
        with pytest.raises(DecisionRouteDeniedError) as excinfo:
            unrouted.check(_question_set())

    error = excinfo.value
    clone = pickle.loads(pickle.dumps(error))
    rendered = "".join(
        [
            json.dumps(allowed.to_safe_dict()),
            json.dumps(tripped.to_dict()),
            json.dumps(denied.to_dict()),
            str(error),
            repr(error),
            json.dumps(error.to_dict()),
            repr(routed),
            caplog.text,
        ]
    )
    for secret in (
        server.origin,
        str(server.port),
        INPUT_TEXT,
        INSTRUCTIONS,
        OPTION_TEXT,
        "Synthetic payments",
        PHI_SENTINEL,
        "00012345",
    ):
        assert secret not in rendered
    assert error.to_dict() == {
        "code": "decision_route_denied",
        "reason_code": "no_route",
        "provider_id": "local-decider",
        "route_id": None,
        "table_digest": unrouted.table.digest,
    }
    assert clone.to_dict() == error.to_dict()
    assert isinstance(error, DecisionError)
    assert error.decision_code == DECISION_ROUTE_DENIED_CODE
    assert server.received == []


# ---------------------------------------------------------------------------
# Service and MCP surfaces
# ---------------------------------------------------------------------------

DETERMINISTIC_ID = DETERMINISTIC_DECISION_BACKEND.identity.backend_id
LOCAL_DETERMINISTIC = {
    "provider_id": DETERMINISTIC_ID,
    "api_shape": "openmed_local",
    "egress_class": "local_only",
}


def _rest_payload() -> dict[str, Any]:
    return {
        "mode": "fixed_choice",
        "input_text": "Synthetic review priority is urgent.",
        "options": ["urgent", "routine"],
        "namespace": "default",
        "purpose": "care_review",
        "calibration_id": "openmed.synthetic.fixed_option.v1",
        "timeout_ms": 5000,
        "schema_version": "1.0.0",
        "compatibility_policy": "same_major",
    }


@pytest.fixture
def development_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENMED_SERVICE_SECURITY_PROFILE", "dev")


@pytest.mark.usefixtures("development_profile")
def test_rest_decisions_are_routed_only_when_a_table_is_configured() -> None:
    routed = _table(
        [LOCAL_DETERMINISTIC], [_route(DETERMINISTIC_ID, data_class="raw_text")]
    )
    unrouted = _table([LOCAL_DETERMINISTIC], [])
    app = create_app()

    assert app.state.route_table is None
    assert _service_decision_backend(app.state) is DETERMINISTIC_DECISION_BACKEND
    with TestClient(app, base_url="http://127.0.0.1") as client:
        plain = client.post("/v1/decisions", json=_rest_payload()).json()
        app.state.route_table = routed
        allowed = client.post("/v1/decisions", json=_rest_payload()).json()
        app.state.route_table = unrouted
        denied = client.post("/v1/decisions", json=_rest_payload()).json()

    assert plain == allowed
    assert plain["state"] == "success"
    assert denied["state"] == "failure"
    assert denied["code"] == DECISION_ROUTE_DENIED_CODE
    assert "Synthetic review priority" not in json.dumps(denied)


@pytest.mark.usefixtures("development_profile")
def test_rest_routes_a_decision_server_under_its_provider_id(
    server: FakeServer,
) -> None:
    declaration = _declaration(endpoint=f"{server.origin}/v1/systemone")
    provider = _load(declaration)
    app = create_app()
    app.state.decision_backend = provider.backend
    app.state.decision_provider_id = "local-decider"
    app.state.route_table = _table([declaration], [])

    with TestClient(app, base_url="http://127.0.0.1") as client:
        denied = client.post("/v1/decisions", json=_rest_payload()).json()

    assert denied["code"] == DECISION_ROUTE_DENIED_CODE
    assert server.received == []


def test_mcp_decide_is_routed_only_with_a_table() -> None:
    payload = _rest_payload()
    plain = build_mcp_tool_handlers(None)["openmed_decide"](**payload)
    allowed = build_mcp_tool_handlers(
        None,
        route_table=_table(
            [LOCAL_DETERMINISTIC], [_route(DETERMINISTIC_ID, data_class="raw_text")]
        ),
    )["openmed_decide"](**payload)
    denied = build_mcp_tool_handlers(
        None, route_table=_table([LOCAL_DETERMINISTIC], [])
    )["openmed_decide"](**payload)

    assert plain == allowed
    assert denied["state"] == "failure"
    assert denied["code"] == DECISION_ROUTE_DENIED_CODE


def test_service_binding_keeps_routed_backends_and_derives_egress() -> None:
    table = _table([LOCAL_DETERMINISTIC], [])
    routed = routed_service_backend(DETERMINISTIC_DECISION_BACKEND, table)
    server_backend = _load(_private_declaration()).backend
    bound = routed_service_backend(server_backend, table, provider_id="decider")

    assert routed_service_backend(DETERMINISTIC_DECISION_BACKEND, None) is (
        DETERMINISTIC_DECISION_BACKEND
    )
    assert routed_service_backend(routed, table) is routed
    assert isinstance(routed, RoutedDecisionBackend)
    assert routed.provider.provider_id == DETERMINISTIC_ID
    assert bound.provider.egress_class is EgressClass.PRIVATE_NETWORK
    assert bound.provider.contains_phi is False
    with pytest.raises(ModelProviderError):
        routed_service_backend(server_backend, table, provider_id="Not An Id")


def test_wrapper_rejects_bad_arguments() -> None:
    table = _table([LOCAL_DETERMINISTIC], [])
    provider = local_decision_provider(DETERMINISTIC_ID, DETERMINISTIC_DECISION_BACKEND)
    unused: Callable[..., Any] = RoutedDecisionBackend

    with pytest.raises(TypeError):
        unused(object(), table)
    with pytest.raises(TypeError):
        unused(provider, {"routes": []})
    with pytest.raises(TypeError):
        unused(provider, table, tripwire="sweep")
    with pytest.raises(TypeError):
        route_decision_backend(object(), table)  # type: ignore[arg-type]
    with pytest.raises(DecisionRouteDeniedError) as excinfo:
        unused(provider, table).check({"input_text": INPUT_TEXT})
    assert excinfo.value.reason_code == "invalid_request"

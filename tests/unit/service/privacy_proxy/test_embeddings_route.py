"""Offline tests for the privacy proxy's embeddings route.

Extractors and transports are synthetic and injected; the upstream test uses
``httpx.MockTransport``. Identifiers, hosts and credentials are fake.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from openmed.core.offline import OFFLINE_ENV_VAR
from openmed.core.schemas.policy_receipt import PolicyReceipt
from openmed.service.auth import APIKeyCredential, ServiceAuthConfig, hash_api_key
from openmed.service.egress import (
    EGRESS_MODE_ENV_VAR,
    EGRESS_RULES_ENV_VAR,
    EGRESS_RULES_FILE_ENV_VAR,
    EgressPolicy,
)
from openmed.service.privacy_proxy.app import PrivacyProxyLimits, create_app
from openmed.service.privacy_proxy.embeddings_api import (
    EMBEDDINGS_REFUSAL_REASON_CODES,
)
from openmed.service.privacy_proxy.receipts import PRIVACY_PROXY_RECEIPT_ID_HEADER
from openmed.service.privacy_proxy.settings import PRIVACY_PROXY_ROUTE_SCOPES
from openmed.service.privacy_proxy.upstreams import OpenAICompatibleUpstream

SYNTHETIC_NAME = "Avery Example"
SYNTHETIC_MRN = "MRN-0000-1234"
LOOPBACK = "http://127.0.0.1"
PLACEHOLDER = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+_[0-9A-F]{8}_[0-9]{6,}>>")
VALID_KEY = "synthetic-proxy-key-0001"
UNSCOPED_KEY = "synthetic-proxy-key-0002"
UPSTREAM_ORIGIN = "https://llm-upstream.example.org"
UPSTREAM_CREDENTIAL = "configured-fake-upstream-key-0001"
DOCS = Path(__file__).resolve().parents[4] / "docs" / "service" / "privacy-proxy.md"
INPUTS = [
    f"{SYNTHETIC_NAME} reported chest pain.",
    "Vitals were stable overnight.",
    f"Follow up on {SYNTHETIC_MRN} next week.",
]


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        EGRESS_MODE_ENV_VAR,
        EGRESS_RULES_ENV_VAR,
        EGRESS_RULES_FILE_ENV_VAR,
        OFFLINE_ENV_VAR,
        "OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS",
        "OPENMED_PRIVACY_PROXY_MAX_MESSAGES",
        "OPENMED_PRIVACY_PROXY_MAX_TEXT_CHARS",
        "OPENMED_SERVICE_AUTH_ENABLED",
        "OPENMED_SERVICE_AUTH_API_KEYS",
        "OPENMED_SERVICE_AUTH_ROUTE_SCOPES",
    ):
        monkeypatch.delenv(name, raising=False)


def _vectors(count: int) -> list[list[float]]:
    return [[0.125 * (index + 1), -0.5, 1e-7, 3.0] for index in range(count)]


def _openai_reply(payload: dict[str, Any]) -> dict[str, Any]:
    inputs = payload["input"]
    count = 1 if isinstance(inputs, str) else len(inputs)
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": index, "embedding": vector}
            for index, vector in enumerate(_vectors(count))
        ],
        "model": payload.get("model", "fixture-embedder"),
        "usage": {"prompt_tokens": 12, "total_tokens": 12},
    }


class _Recorder:
    """Synthetic extractor and transport that record every call."""

    def __init__(self, reply: Any = None, residual: bool = False) -> None:
        self.reply = reply
        self.residual = residual
        self.extractor_calls = 0
        self.payloads: list[dict[str, Any]] = []
        self.metadata: list[dict[str, Any]] = []

    def extractor(self, text: str, **_: Any) -> list[dict[str, Any]]:
        self.extractor_calls += 1
        entities = []
        for value, label in ((SYNTHETIC_NAME, "NAME"), (SYNTHETIC_MRN, "ID")):
            start = text.find(value)
            if start >= 0:
                entities.append(
                    {
                        "label": label,
                        "start": start,
                        "end": start + len(value),
                        "confidence": 0.99,
                    }
                )
        return entities

    def tripwire(self, text: str, **_: Any) -> list[dict[str, Any]]:
        if self.residual and "stable" in text:
            start = text.index("stable")
            return [
                {"label": "NAME", "start": start, "end": start + 6, "confidence": 0.9}
            ]
        return []

    def transport(
        self, payload: dict[str, Any], *, metadata: dict[str, Any], **_: Any
    ) -> Any:
        self.payloads.append(json.loads(json.dumps(payload)))
        self.metadata.append(dict(metadata))
        if callable(self.reply):
            return self.reply(payload)
        if self.reply is not None:
            return self.reply
        return _openai_reply(payload)

    @property
    def untouched(self) -> bool:
        return self.extractor_calls == 0 and not self.payloads


def _client(recorder: _Recorder, **kwargs: Any) -> TestClient:
    app = create_app(
        transport=kwargs.pop("transport", recorder.transport),
        extractor=recorder.extractor,
        tripwire_extractor=recorder.tripwire,
        **kwargs,
    )
    return TestClient(app, base_url=LOOPBACK)


def _request(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "fixture-embedder",
        "input": list(INPUTS),
        "encoding_format": "float",
        "dimensions": 4,
        "user": f"ward clerk for {SYNTHETIC_NAME}",
    }
    body.update(overrides)
    return body


def _error(response: Any) -> dict[str, Any]:
    return response.json()["error"]


def _assert_value_free(text: str) -> None:
    assert SYNTHETIC_NAME not in text
    assert SYNTHETIC_MRN not in text
    assert "OPENMED_PHI" not in text


def test_identifiers_in_every_input_reach_the_transport_as_placeholders() -> None:
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post("/v1/embeddings", json=_request())

    assert response.status_code == 200
    (sent,) = recorder.payloads
    serialized = json.dumps(sent)
    assert SYNTHETIC_NAME not in serialized
    assert SYNTHETIC_MRN not in serialized
    first, second, third = sent["input"]
    assert PLACEHOLDER.search(first)
    assert second == INPUTS[1]
    assert PLACEHOLDER.search(third)
    assert PLACEHOLDER.search(sent["user"])
    assert sent["model"] == "fixture-embedder"
    assert sent["encoding_format"] == "float"
    assert sent["dimensions"] == 4
    assert recorder.metadata[0]["api"] == "embeddings"
    assert recorder.metadata[0]["stream"] is False
    # Each element is redacted on its own.
    assert recorder.extractor_calls == len(INPUTS) + 1


def test_a_single_string_input_stays_a_string() -> None:
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post(
            "/v1/embeddings",
            json={"model": "fixture-embedder", "input": INPUTS[0]},
        )

    assert response.status_code == 200
    sent = recorder.payloads[0]["input"]
    assert isinstance(sent, str)
    assert SYNTHETIC_NAME not in sent
    assert PLACEHOLDER.search(sent)
    assert len(response.json()["data"]) == 1


def test_vectors_are_returned_unchanged_with_a_receipt() -> None:
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post("/v1/embeddings", json=_request())

    body = response.json()
    assert response.headers["x-privacy-proxy"] == "local"
    assert [item["embedding"] for item in body["data"]] == _vectors(len(INPUTS))
    assert [item["index"] for item in body["data"]] == [0, 1, 2]
    assert body["object"] == "list"
    assert body["model"] == "fixture-embedder"
    assert body["usage"] == {"prompt_tokens": 12, "total_tokens": 12}

    receipt = PolicyReceipt.from_dict(body["openmed_receipt"])
    assert response.headers[PRIVACY_PROXY_RECEIPT_ID_HEADER] == receipt.receipt_digest
    assert receipt.receipt_type == "privacy_proxy.embeddings"
    assert receipt.labels["api"] == "embeddings"
    assert receipt.counts["inputs"] == 3
    assert receipt.counts["vectors"] == 3
    assert receipt.counts["text_units"] == 3
    assert receipt.counts["placeholders_sent"] == 3
    assert "placeholders_restored" not in receipt.counts
    assert receipt.flags["restoration_applied"] is False
    _assert_value_free(json.dumps(body))
    _assert_value_free(str(dict(response.headers)))


def test_base64_vectors_are_returned_unchanged() -> None:
    encoded = "AAAAPwAAAL8="

    def reply(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"object": "embedding", "index": index, "embedding": encoded}
                for index in range(len(payload["input"]))
            ],
            "model": "fixture-embedder",
        }

    recorder = _Recorder(reply=reply)
    with _client(recorder) as client:
        response = client.post(
            "/v1/embeddings", json=_request(encoding_format="base64")
        )

    assert response.status_code == 200
    assert [item["embedding"] for item in response.json()["data"]] == [encoded] * 3
    assert recorder.payloads[0]["encoding_format"] == "base64"


def test_a_bare_vector_list_from_a_local_transport_is_wrapped() -> None:
    recorder = _Recorder(reply=lambda payload: _vectors(len(payload["input"])))
    with _client(recorder) as client:
        response = client.post("/v1/embeddings", json=_request())

    body = response.json()
    assert response.status_code == 200
    assert body["object"] == "list"
    assert body["model"] == "fixture-embedder"
    assert body["data"][2] == {
        "object": "embedding",
        "index": 2,
        "embedding": _vectors(3)[2],
    }


@pytest.mark.parametrize(
    "value",
    [
        pytest.param([101, 2023, 102], id="token-array"),
        pytest.param([[101, 2023], [102]], id="token-arrays"),
    ],
)
def test_token_inputs_are_refused_without_an_upstream_call(
    value: list[Any], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post("/v1/embeddings", json=_request(input=value))

    assert response.status_code == 400
    assert _error(response)["code"] == "privacy_proxy_invalid_request"
    assert _error(response)["details"]["reason"] == "token_input_unsupported"
    assert recorder.untouched
    _assert_value_free(response.text)
    _assert_value_free(caplog.text)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"input": None}, "input_required"),
        ({"input": []}, "input_required"),
        ({"input": ""}, "input_required"),
        ({"input": [INPUTS[0], ""]}, "input_required"),
        ({"input": [INPUTS[0], 7]}, "input_invalid"),
        ({"input": [[INPUTS[0]]]}, "input_invalid"),
        ({"input": [True, False]}, "input_invalid"),
        ({"input": {"text": INPUTS[0]}}, "input_invalid"),
        ({"input": 7}, "input_invalid"),
        ({"model": ""}, "model_invalid"),
        ({"model": 3}, "model_invalid"),
    ],
)
def test_invalid_inputs_are_refused_before_redaction(
    overrides: dict[str, Any], reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    recorder = _Recorder()
    payload = _request(**overrides)
    if overrides.get("input", "") is None:
        payload.pop("input")
    with _client(recorder) as client:
        response = client.post("/v1/embeddings", json=payload)

    assert response.status_code == 400
    assert _error(response)["details"]["reason"] == reason
    assert reason in EMBEDDINGS_REFUSAL_REASON_CODES
    assert recorder.untouched
    _assert_value_free(response.text)
    _assert_value_free(caplog.text)


def test_a_residual_identifier_after_redaction_blocks_the_whole_batch() -> None:
    recorder = _Recorder(residual=True)
    with _client(recorder) as client:
        response = client.post("/v1/embeddings", json=_request())

    assert response.status_code == 400
    assert _error(response)["details"]["reason"] == "outbound_tripwire_detected"
    assert not recorder.payloads


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param({"data": [{"embedding": [0.1]}]}, id="too-few-vectors"),
        pytest.param({"object": "list"}, id="no-data"),
        pytest.param({"data": "vectors"}, id="data-not-a-list"),
        pytest.param(
            {"data": [{"embedding": ["x"]}, {"embedding": [0.1]}, {}]},
            id="non-numeric",
        ),
        pytest.param(
            {"data": [{"embedding": []}, {"embedding": [0.1]}, {"embedding": [1]}]},
            id="empty-vector",
        ),
        pytest.param([[0.1], [True], [0.2]], id="boolean-values"),
        pytest.param("a text reply", id="text"),
    ],
)
def test_malformed_transport_replies_are_controlled_failures(reply: Any) -> None:
    recorder = _Recorder(reply=reply)
    with _client(recorder) as client:
        response = client.post("/v1/embeddings", json=_request())

    assert response.status_code == 502
    assert _error(response)["code"] == "privacy_proxy_transport_failed"
    assert _error(response)["details"]["reason"] == "invalid_transport_response"
    _assert_value_free(response.text)


def test_non_finite_vector_values_are_refused() -> None:
    recorder = _Recorder(
        reply=lambda payload: [[float("nan")], [0.1], [0.2]],
    )
    with _client(recorder) as client:
        response = client.post("/v1/embeddings", json=_request())

    assert response.status_code == 502
    assert _error(response)["details"]["reason"] == "invalid_transport_response"


def test_transport_exceptions_are_value_free(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    def reply(payload: dict[str, Any]) -> Any:
        raise RuntimeError(json.dumps(payload))

    recorder = _Recorder(reply=reply)
    with _client(recorder) as client:
        response = client.post("/v1/embeddings", json=_request())

    assert response.status_code == 502
    _assert_value_free(response.text)
    _assert_value_free(caplog.text)


def test_missing_transport_fails_closed() -> None:
    recorder = _Recorder()
    app = create_app(extractor=recorder.extractor)
    with TestClient(app, base_url=LOOPBACK) as client:
        response = client.post("/v1/embeddings", json=_request())

    assert response.status_code == 503
    assert _error(response)["code"] == "privacy_proxy_not_configured"
    assert recorder.extractor_calls == 0


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        (PrivacyProxyLimits(max_messages=2), "message_count_exceeded"),
        (PrivacyProxyLimits(max_text_chars=40), "text_length_exceeded"),
    ],
)
def test_work_limits_apply_before_redaction(
    limits: PrivacyProxyLimits, reason: str
) -> None:
    recorder = _Recorder()
    with _client(recorder, limits=limits) as client:
        response = client.post("/v1/embeddings", json=_request())

    assert response.status_code == 413
    assert _error(response)["details"]["reason"] == reason
    assert recorder.untouched


def test_compatibility_path_serves_the_same_route() -> None:
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post("/embeddings", json=_request())

    assert response.status_code == 200
    assert "openmed_receipt" in response.json()


def _auth_config() -> ServiceAuthConfig:
    return ServiceAuthConfig(
        enabled=True,
        api_keys=(
            APIKeyCredential(
                key_id="proxy-key",
                key_hash=hash_api_key(VALID_KEY),
                principal="proxy-client",
                scopes=("pii:write",),
            ),
            APIKeyCredential(
                key_id="unscoped-key",
                key_hash=hash_api_key(UNSCOPED_KEY),
                principal="unscoped-client",
                scopes=(),
            ),
        ),
        failure_rate_limit_rps=0.0,
        deny_by_default=False,
    )


def test_embeddings_routes_require_the_proxy_scope() -> None:
    assert PRIVACY_PROXY_ROUTE_SCOPES[("POST", "/v1/embeddings")] == ("pii:write",)
    assert PRIVACY_PROXY_ROUTE_SCOPES[("POST", "/embeddings")] == ("pii:write",)
    recorder = _Recorder()
    with _client(recorder, auth_config=_auth_config()) as client:
        missing = client.post("/v1/embeddings", json=_request())
        unscoped = client.post(
            "/embeddings", json=_request(), headers={"x-api-key": UNSCOPED_KEY}
        )
        allowed = client.post(
            "/v1/embeddings", json=_request(), headers={"x-api-key": VALID_KEY}
        )

    assert missing.status_code == 401
    assert unscoped.status_code == 403
    assert allowed.status_code == 200
    assert len(recorder.payloads) == 1


def test_openai_upstream_posts_redacted_embeddings_requests(tmp_path: Path) -> None:
    credential = tmp_path / "upstream_api_key"
    credential.write_text(UPSTREAM_CREDENTIAL, encoding="utf-8")
    os.chmod(credential, 0o600)
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_openai_reply(json.loads(request.content)))

    upstream = OpenAICompatibleUpstream(
        f"{UPSTREAM_ORIGIN}/v1",
        credential_file=str(credential),
        egress_policy=EgressPolicy.from_rules(
            [
                {
                    "purposes": ["privacy_gateway"],
                    "destination": UPSTREAM_ORIGIN,
                    "allow_credentials": True,
                }
            ]
        ),
        http_transport=httpx.MockTransport(handler),
    )
    recorder = _Recorder()
    with _client(recorder, transport=upstream) as client:
        response = client.post("/v1/embeddings", json=_request())

    assert response.status_code == 200
    (request,) = sent
    assert request.url == f"{UPSTREAM_ORIGIN}/v1/embeddings"
    assert request.headers["authorization"] == f"Bearer {UPSTREAM_CREDENTIAL}"
    upstream_body = request.content.decode("utf-8")
    assert SYNTHETIC_NAME not in upstream_body
    assert SYNTHETIC_MRN not in upstream_body
    body = response.json()
    assert [item["embedding"] for item in body["data"]] == _vectors(3)
    receipt = PolicyReceipt.from_dict(body["openmed_receipt"])
    assert receipt.labels["transport"] == "openai_compatible"
    assert receipt.digests["upstream_endpoint"] == (f"sha256:{upstream.endpoint_hash}")


def test_an_egress_denial_sends_nothing(tmp_path: Path) -> None:
    sent: list[httpx.Request] = []
    upstream = OpenAICompatibleUpstream(
        f"{UPSTREAM_ORIGIN}/v1",
        egress_policy=EgressPolicy.from_rules([]),
        http_transport=httpx.MockTransport(lambda request: sent.append(request)),
    )
    recorder = _Recorder()
    with _client(recorder, transport=upstream) as client:
        response = client.post("/v1/embeddings", json=_request())

    assert response.status_code == 503
    assert _error(response)["details"]["reason"] == "egress_denied"
    assert sent == []


def test_every_refusal_reason_is_documented() -> None:
    docs = DOCS.read_text(encoding="utf-8")
    for reason in sorted(EMBEDDINGS_REFUSAL_REASON_CODES):
        assert f"`{reason}`" in docs, reason

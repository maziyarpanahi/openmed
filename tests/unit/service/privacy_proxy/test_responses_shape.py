"""Offline tests for the privacy proxy's OpenAI Responses API route.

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
from openmed.service.privacy_proxy.receipts import PRIVACY_PROXY_RECEIPT_ID_HEADER
from openmed.service.privacy_proxy.responses_api import (
    RESPONSES_REFUSAL_REASON_CODES,
)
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

TOOLS = [
    {
        "type": "function",
        "name": "lookup_record",
        "description": "Look up a chart by its identifier.",
        "parameters": {
            "type": "object",
            "properties": {"record_id": {"type": "string"}},
            "required": ["record_id"],
        },
    }
]
TEXT_FORMAT = {
    "format": {
        "type": "json_schema",
        "name": "summary",
        "schema": {"type": "object", "properties": {"note": {"type": "string"}}},
    }
}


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


class _Recorder:
    """Synthetic extractor and transport that record every call."""

    def __init__(self, reply: Any = None) -> None:
        self.reply = reply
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

    def transport(
        self, payload: dict[str, Any], *, metadata: dict[str, Any], **_: Any
    ) -> Any:
        self.payloads.append(json.loads(json.dumps(payload)))
        self.metadata.append(dict(metadata))
        if callable(self.reply):
            return self.reply(payload)
        if self.reply is not None:
            return self.reply
        return _echo_response(payload)

    @property
    def untouched(self) -> bool:
        return self.extractor_calls == 0 and not self.payloads


def _echo_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a Responses object that echoes every redacted text it was sent."""
    texts = [payload["instructions"]] if "instructions" in payload else []
    items = payload["input"]
    if isinstance(items, str):
        texts.append(items)
    else:
        for item in items:
            if item.get("type", "message") == "message":
                content = item["content"]
                if isinstance(content, str):
                    texts.append(content)
                else:
                    texts.extend(part["text"] for part in content if "text" in part)
            elif item["type"] == "function_call_output":
                texts.append(item["output"])
    return {
        "id": "resp_fixture0001",
        "object": "response",
        "created_at": 1_700_000_000,
        "status": "completed",
        "model": payload.get("model", "fixture-model"),
        "instructions": payload.get("instructions"),
        "metadata": payload.get("metadata", {}),
        "tools": payload.get("tools", []),
        "output": [
            {
                "type": "message",
                "id": "msg_fixture0001",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": " | ".join(texts),
                        "annotations": [],
                    }
                ],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }


def _client(recorder: _Recorder, **kwargs: Any) -> TestClient:
    app = create_app(
        transport=kwargs.pop("transport", recorder.transport),
        extractor=recorder.extractor,
        tripwire_extractor=lambda *_args, **_kwargs: [],
        **kwargs,
    )
    return TestClient(app, base_url=LOOPBACK)


def _request(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "fixture-model",
        "instructions": f"You are assisting the care team of {SYNTHETIC_NAME}.",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": f"Summarize {SYNTHETIC_MRN}."}
                ],
            },
            {
                "type": "function_call",
                "call_id": "call_fixture0001",
                "name": "lookup_record",
                "arguments": json.dumps({"record_id": SYNTHETIC_MRN}),
            },
            {
                "type": "function_call_output",
                "call_id": "call_fixture0001",
                "output": f"Chart for {SYNTHETIC_NAME}: stable.",
            },
        ],
        "tools": TOOLS,
        "tool_choice": "auto",
        "text": TEXT_FORMAT,
        "metadata": {"ticket": f"follow-up for {SYNTHETIC_NAME}"},
    }
    body.update(overrides)
    return body


def _error(response: Any) -> dict[str, Any]:
    return response.json()["error"]


def _assert_value_free(text: str) -> None:
    assert SYNTHETIC_NAME not in text
    assert SYNTHETIC_MRN not in text
    assert "OPENMED_PHI" not in text


def test_identifiers_reach_the_transport_as_placeholders_only() -> None:
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=_request())

    assert response.status_code == 200
    (sent,) = recorder.payloads
    serialized = json.dumps(sent)
    assert SYNTHETIC_NAME not in serialized
    assert SYNTHETIC_MRN not in serialized
    assert PLACEHOLDER.search(sent["instructions"])
    assert PLACEHOLDER.search(sent["input"][0]["content"][0]["text"])
    assert PLACEHOLDER.search(json.loads(sent["input"][1]["arguments"])["record_id"])
    assert PLACEHOLDER.search(sent["input"][2]["output"])
    assert PLACEHOLDER.search(sent["metadata"]["ticket"])
    # Identifiers, enums and the model contract pass through unchanged.
    assert sent["input"][1]["call_id"] == "call_fixture0001"
    assert sent["input"][1]["name"] == "lookup_record"
    assert sent["tools"] == TOOLS
    assert sent["tool_choice"] == "auto"
    assert sent["text"] == TEXT_FORMAT
    assert sent["model"] == "fixture-model"
    assert recorder.metadata[0]["api"] == "responses"
    assert recorder.metadata[0]["stream"] is False


def test_string_input_is_redacted() -> None:
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post(
            "/v1/responses",
            json={"model": "fixture-model", "input": f"Call {SYNTHETIC_NAME}."},
        )

    assert response.status_code == 200
    assert SYNTHETIC_NAME not in recorder.payloads[0]["input"]
    assert PLACEHOLDER.search(recorder.payloads[0]["input"])
    text = response.json()["output"][0]["content"][0]["text"]
    assert text == f"Call {SYNTHETIC_NAME}."


def test_response_output_is_restored_and_echoes_keep_client_values() -> None:
    recorder = _Recorder()
    request = _request()
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=request)

    body = response.json()
    assert response.status_code == 200
    assert response.headers["x-privacy-proxy"] == "local"
    text = body["output"][0]["content"][0]["text"]
    assert f"Summarize {SYNTHETIC_MRN}." in text
    assert f"Chart for {SYNTHETIC_NAME}: stable." in text
    assert "OPENMED_PHI" not in text
    assert body["instructions"] == request["instructions"]
    assert body["metadata"] == request["metadata"]
    assert body["tools"] == TOOLS
    assert body["usage"]["total_tokens"] == 15
    assert body["id"] == "resp_fixture0001"
    assert body["object"] == "response"


def test_function_call_arguments_in_output_are_restored() -> None:
    def reply(payload: dict[str, Any]) -> dict[str, Any]:
        placeholder = PLACEHOLDER.search(payload["input"][0]["content"][0]["text"])
        assert placeholder is not None
        return {
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_fixture0001",
                    "call_id": "call_fixture0002",
                    "name": "lookup_record",
                    "arguments": json.dumps({"record_id": placeholder.group(0)}),
                    "status": "completed",
                }
            ]
        }

    recorder = _Recorder(reply=reply)
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=_request())

    body = response.json()
    assert response.status_code == 200
    item = body["output"][0]
    assert json.loads(item["arguments"]) == {"record_id": SYNTHETIC_MRN}
    assert item["call_id"] == "call_fixture0002"
    assert body["object"] == "response"
    assert body["status"] == "completed"
    assert body["model"] == "fixture-model"
    assert body["id"].startswith("resp_")


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param("plain", id="text"),
        pytest.param({"content": "plain"}, id="content-mapping"),
        pytest.param(
            {"choices": [{"message": {"role": "assistant", "content": "plain"}}]},
            id="chat-completion",
        ),
    ],
)
def test_non_responses_replies_become_one_assistant_message(reply: Any) -> None:
    def build(payload: dict[str, Any]) -> Any:
        placeholder = PLACEHOLDER.search(payload["input"])
        assert placeholder is not None
        text = f"Noted {placeholder.group(0)}."
        if isinstance(reply, str):
            return text
        if "content" in reply:
            return {"content": text}
        return {"choices": [{"message": {"role": "assistant", "content": text}}]}

    recorder = _Recorder(reply=build)
    with _client(recorder) as client:
        response = client.post("/v1/responses", json={"input": SYNTHETIC_NAME})

    body = response.json()
    assert response.status_code == 200
    (item,) = body["output"]
    assert item["type"] == "message"
    assert item["role"] == "assistant"
    assert item["content"][0] == {
        "type": "output_text",
        "text": f"Noted {SYNTHETIC_NAME}.",
        "annotations": [],
    }


def test_response_carries_a_value_free_policy_receipt() -> None:
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=_request())

    body = response.json()
    receipt = PolicyReceipt.from_dict(body["openmed_receipt"])
    assert response.headers[PRIVACY_PROXY_RECEIPT_ID_HEADER] == receipt.receipt_digest
    assert receipt.receipt_type == "privacy_proxy.responses"
    assert receipt.decision == "completed"
    assert receipt.labels["api"] == "responses"
    assert receipt.labels["transport"] == "injected"
    assert receipt.flags["restoration_applied"] is True
    assert receipt.flags["mapping_returned"] is False
    # instructions, one text part, the arguments, the output and the metadata.
    assert receipt.counts["text_units"] == 5
    assert receipt.counts["placeholders_sent"] == 5
    # The echoed output text holds the instructions, text part and output.
    assert receipt.counts["placeholders_restored"] == 3
    assert receipt.signature is None
    _assert_value_free(json.dumps(body["openmed_receipt"]))
    _assert_value_free(str(dict(response.headers)))


def test_compatibility_path_serves_the_same_route() -> None:
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post("/responses", json=_request())

    assert response.status_code == 200
    assert "openmed_receipt" in response.json()
    assert recorder.metadata[0]["api"] == "responses"


def _image_part() -> dict[str, Any]:
    return {"type": "input_image", "image_url": "https://img.example.org/a.png"}


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        (
            {"input": [{"role": "user", "content": [_image_part()]}]},
            "unsupported_content_part",
        ),
        (
            {
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": "AAAA"}}
                        ],
                    }
                ]
            },
            "unsupported_content_part",
        ),
        (
            {
                "input": [
                    {
                        "role": "user",
                        "content": [{"type": "input_file", "file_id": "file-fixture"}],
                    }
                ]
            },
            "unsupported_content_part",
        ),
        (
            {
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": "call_fixture0001",
                        "output": [_image_part()],
                    }
                ]
            },
            "unsupported_content_part",
        ),
        (
            {
                "input": [
                    {"role": "user", "content": [{"type": "refusal", "refusal": "x"}]}
                ]
            },
            "unsupported_content_part",
        ),
        ({"stream": True}, "stream_unsupported"),
        ({"stream": "yes"}, "stream_invalid"),
        ({"previous_response_id": "resp_fixture0000"}, "previous_response_unsupported"),
        ({"conversation": "conv_fixture0000"}, "conversation_unsupported"),
        ({"background": True}, "background_unsupported"),
        ({"prompt": {"id": "pmpt_fixture"}}, "prompt_template_unsupported"),
        ({"input": [{"type": "reasoning", "summary": []}]}, "unsupported_input_item"),
        ({"input": [{"type": "item_reference", "id": "x"}]}, "unsupported_input_item"),
        ({"input": [{"type": "function_call", "call_id": "c"}]}, "invalid_input_item"),
        ({"input": ["not an item"]}, "invalid_input_item"),
        ({"input": []}, "input_required"),
        ({"input": ""}, "input_required"),
        ({"input": 7}, "input_required"),
        ({"instructions": ["x"]}, "instructions_invalid"),
        ({"model": ""}, "model_invalid"),
        ({"input": [{"role": "tool", "content": "x"}]}, "message_role_invalid"),
        ({"input": [{"role": "user"}]}, "message_content_required"),
        ({"input": [{"role": "user", "content": 5}]}, "message_content_invalid"),
    ],
)
def test_unsupported_requests_are_refused_before_redaction_or_transport(
    overrides: dict[str, Any],
    reason: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=_request(**overrides))

    assert response.status_code == 400
    assert _error(response)["code"] == "privacy_proxy_invalid_request"
    assert _error(response)["details"]["reason"] == reason
    assert reason in RESPONSES_REFUSAL_REASON_CODES
    assert recorder.untouched
    _assert_value_free(response.text)
    _assert_value_free(caplog.text)


def test_a_late_unsupported_part_refuses_the_whole_request() -> None:
    recorder = _Recorder()
    items = [
        {"role": "user", "content": f"About {SYNTHETIC_NAME}"},
        {"role": "user", "content": [_image_part()]},
    ]
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=_request(input=items))

    assert response.status_code == 400
    assert _error(response)["details"]["reason"] == "unsupported_content_part"
    assert recorder.untouched


def test_assistant_refusal_parts_are_redacted() -> None:
    recorder = _Recorder()
    items = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": [{"type": "refusal", "refusal": f"No, {SYNTHETIC_NAME}."}],
        },
    ]
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=_request(input=items))

    assert response.status_code == 200
    refusal = recorder.payloads[0]["input"][1]["content"][0]["refusal"]
    assert SYNTHETIC_NAME not in refusal
    assert PLACEHOLDER.search(refusal)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(
            {"tools": [{**TOOLS[0], "description": f"Charts of {SYNTHETIC_NAME}"}]},
            id="tool-description",
        ),
        pytest.param(
            {
                "tool_choice": {
                    "type": "function",
                    "name": "lookup_record",
                    "note": SYNTHETIC_MRN,
                }
            },
            id="tool-choice",
        ),
        pytest.param(
            {
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "summary",
                        "schema": {"description": f"About {SYNTHETIC_NAME}"},
                    }
                }
            },
            id="text-format",
        ),
    ],
)
def test_identifiers_in_the_model_contract_fail_closed(
    overrides: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    recorder = _Recorder()
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=_request(**overrides))

    assert response.status_code == 400
    assert _error(response)["details"]["reason"] == (
        "tool_definition_contains_identifier"
    )
    assert not recorder.payloads
    _assert_value_free(response.text)
    _assert_value_free(caplog.text)


def test_a_failing_detector_during_the_contract_scan_fails_closed() -> None:
    recorder = _Recorder()

    def extractor(text: str, **_: Any) -> Any:
        if "chart" in text.lower():
            raise RuntimeError(f"detector failed on {text}")
        return []

    app = create_app(
        transport=recorder.transport,
        extractor=extractor,
        tripwire_extractor=lambda *_args, **_kwargs: [],
    )
    with TestClient(app, base_url=LOOPBACK) as client:
        response = client.post("/v1/responses", json=_request())

    assert response.status_code == 400
    assert _error(response)["details"]["reason"] == "redaction_failed"
    assert "chart" not in response.text.lower()
    assert not recorder.payloads


def test_unknown_placeholders_in_the_reply_are_rejected() -> None:
    forged = "<<OPENMED_PHI_NAME_DEADBEEF_000001>>"
    recorder = _Recorder(reply={"output": [{"type": "message", "content": forged}]})
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=_request())

    assert response.status_code == 502
    assert _error(response)["details"]["reason"] == "unknown_placeholder"
    assert "OPENMED_PHI" not in response.text


def test_invalid_transport_reply_is_a_controlled_failure() -> None:
    recorder = _Recorder(reply={"unexpected": True})
    with _client(recorder) as client:
        response = client.post("/v1/responses", json=_request())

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
        response = client.post("/v1/responses", json=_request())

    assert response.status_code == 502
    assert _error(response)["code"] == "privacy_proxy_transport_failed"
    _assert_value_free(response.text)
    _assert_value_free(caplog.text)


def test_missing_transport_fails_closed() -> None:
    recorder = _Recorder()
    app = create_app(extractor=recorder.extractor)
    with TestClient(app, base_url=LOOPBACK) as client:
        response = client.post("/v1/responses", json=_request())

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
        response = client.post("/v1/responses", json=_request())

    assert response.status_code == 413
    assert _error(response)["details"]["reason"] == reason
    assert recorder.untouched


def test_invalid_json_and_media_type_are_refused() -> None:
    recorder = _Recorder()
    with _client(recorder) as client:
        broken = client.post(
            "/v1/responses",
            content=b'{"input": "x"',
            headers={"content-type": "application/json"},
        )
        not_json = client.post(
            "/v1/responses",
            content=b"input=x",
            headers={"content-type": "text/plain"},
        )

    assert broken.status_code == 400
    assert _error(broken)["details"]["reason"] == "invalid_json"
    assert not_json.status_code == 415
    assert recorder.untouched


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


def test_responses_routes_require_the_proxy_scope() -> None:
    assert PRIVACY_PROXY_ROUTE_SCOPES[("POST", "/v1/responses")] == ("pii:write",)
    assert PRIVACY_PROXY_ROUTE_SCOPES[("POST", "/responses")] == ("pii:write",)
    recorder = _Recorder()
    with _client(recorder, auth_config=_auth_config()) as client:
        missing = client.post("/v1/responses", json=_request())
        unscoped = client.post(
            "/responses", json=_request(), headers={"x-api-key": UNSCOPED_KEY}
        )
        allowed = client.post(
            "/v1/responses", json=_request(), headers={"x-api-key": VALID_KEY}
        )

    assert missing.status_code == 401
    assert unscoped.status_code == 403
    assert allowed.status_code == 200
    assert len(recorder.payloads) == 1


def test_openai_upstream_posts_redacted_responses_requests(
    tmp_path: Path,
) -> None:
    credential = tmp_path / "upstream_api_key"
    credential.write_text(UPSTREAM_CREDENTIAL, encoding="utf-8")
    os.chmod(credential, 0o600)
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=_echo_response(json.loads(request.content)))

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
        response = client.post("/v1/responses", json=_request())

    assert response.status_code == 200
    (request,) = sent
    assert request.url == f"{UPSTREAM_ORIGIN}/v1/responses"
    assert request.headers["authorization"] == f"Bearer {UPSTREAM_CREDENTIAL}"
    upstream_body = request.content.decode("utf-8")
    assert SYNTHETIC_NAME not in upstream_body
    assert SYNTHETIC_MRN not in upstream_body
    assert PLACEHOLDER.search(upstream_body)
    body = response.json()
    assert SYNTHETIC_NAME in body["output"][0]["content"][0]["text"]
    receipt = PolicyReceipt.from_dict(body["openmed_receipt"])
    assert receipt.labels["transport"] == "openai_compatible"
    assert receipt.digests["upstream_endpoint"] == (f"sha256:{upstream.endpoint_hash}")
    assert UPSTREAM_ORIGIN not in json.dumps(body["openmed_receipt"])


def test_every_refusal_reason_is_documented() -> None:
    docs = DOCS.read_text(encoding="utf-8")
    for reason in sorted(RESPONSES_REFUSAL_REASON_CODES):
        assert f"`{reason}`" in docs, reason

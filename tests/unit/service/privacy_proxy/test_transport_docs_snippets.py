"""Verify documented transport snippets in docs/service/privacy-proxy.md."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from openmed.processing.outputs import EntityPrediction
from openmed.service.privacy_proxy import create_app


def _fake_extractor(text: str, **_kwargs: Any) -> list[EntityPrediction]:
    entities = []
    idx = text.find("Avery Example")
    if idx != -1:
        entities.append(
            EntityPrediction(
                text="Avery Example",
                label="NAME",
                start=idx,
                end=idx + 13,
                confidence=0.99,
            )
        )
    return entities


def metadata_transport(
    payload: dict[str, Any],
    *,
    request_id: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "content": (
            f"{request_id}:{metadata['model']}:"
            f"{metadata['placeholder_count']}:{payload['messages'][-1]['content']}"
        )
    }


class ObjectTransport:
    def complete(self, payload: dict[str, Any]) -> str:
        return payload["messages"][-1]["content"]

    def stream(self, payload: dict[str, Any]) -> Iterator[str]:
        yield payload["messages"][-1]["content"]


def test_documented_transport_snippets_work_with_create_app() -> None:
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    TestClient = fastapi_testclient.TestClient

    payload = {
        "model": "local-fixture",
        "messages": [{"role": "user", "content": "Contact Avery Example."}],
    }

    app_meta = create_app(
        transport=metadata_transport,
        extractor=_fake_extractor,
        tripwire_extractor=lambda *_args, **_kwargs: [],
    )
    with TestClient(app_meta, base_url="http://localhost") as client:
        resp = client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"X-Request-Id": "req-doc-1"},
        )
    assert resp.status_code == 200
    content = resp.json()["choices"][0]["message"]["content"]
    assert ":local-fixture:1:" in content
    assert "Avery Example" in content

    app_obj = create_app(
        transport=ObjectTransport(),
        extractor=_fake_extractor,
        tripwire_extractor=lambda *_args, **_kwargs: [],
    )
    with TestClient(app_obj, base_url="http://localhost") as client:
        resp_sync = client.post("/v1/chat/completions", json=payload)
        assert resp_sync.status_code == 200
        assert "Avery Example" in resp_sync.json()["choices"][0]["message"]["content"]

        resp_stream = client.post(
            "/v1/chat/completions",
            json={**payload, "stream": True},
        )
        assert resp_stream.status_code == 200
        assert "Avery Example" in resp_stream.text

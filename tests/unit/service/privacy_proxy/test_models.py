"""Tests for the privacy proxy model-listing endpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from openmed.service.privacy_proxy.app import create_app
from openmed.service.privacy_proxy.models import (
    DEFAULT_MODEL,
    PRIVACY_PROXY_MODELS_ENV_VAR,
    resolve_models,
)

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "privacy_proxy"


def _load(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _client(**kwargs: Any) -> TestClient:
    transport_calls: list[Any] = []

    def transport(payload: Any, **_: Any) -> dict[str, Any]:
        transport_calls.append(payload)
        raise AssertionError("the models endpoint must not call the transport")

    client = TestClient(
        create_app(
            transport=transport,
            extractor=lambda *_args, **_kwargs: [],
            tripwire_extractor=lambda *_args, **_kwargs: [],
            **kwargs,
        ),
        base_url="http://127.0.0.1",
    )
    client.transport_calls = transport_calls  # type: ignore[attr-defined]
    return client


def test_models_endpoint_returns_openai_shape_without_calling_transport():
    with _client() as client:
        response = client.get("/v1/models")

    assert response.status_code == 200
    assert response.json() == _load("models_openai.json")
    assert client.transport_calls == []  # type: ignore[attr-defined]


def test_models_endpoint_returns_anthropic_shape_when_version_header_is_present():
    with _client() as client:
        response = client.get("/v1/models", headers={"anthropic-version": "2023-06-01"})

    assert response.status_code == 200
    assert response.json() == _load("models_anthropic.json")
    assert client.transport_calls == []  # type: ignore[attr-defined]


def test_models_endpoint_returns_openai_shape_when_version_header_is_empty():
    with _client() as client:
        response = client.get("/v1/models", headers={"anthropic-version": ""})

    assert response.status_code == 200
    assert response.json() == _load("models_openai.json")
    assert client.transport_calls == []  # type: ignore[attr-defined]


def test_models_endpoint_lists_explicit_ids_in_order_without_duplicates():
    with _client(models=["alpha-model", "beta-model", "alpha-model"]) as client:
        response = client.get("/v1/models")

    assert [item["id"] for item in response.json()["data"]] == [
        "alpha-model",
        "beta-model",
    ]


def test_models_endpoint_reads_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENMED_PRIVACY_PROXY_MODELS", " env-one , env-two ,")
    with _client() as client:
        response = client.get("/v1/models")

    assert [item["id"] for item in response.json()["data"]] == [
        "env-one",
        "env-two",
    ]


def test_models_endpoint_returns_an_empty_list_when_none_are_declared():
    with _client(models=[]) as client:
        response = client.get("/v1/models")

    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": []}


def test_models_endpoint_returns_an_empty_list_when_the_environment_is_empty(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("OPENMED_PRIVACY_PROXY_MODELS", "   ")
    with _client() as client:
        response = client.get("/v1/models")

    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": []}


def test_models_endpoint_uses_empty_boundaries_for_an_empty_anthropic_list():
    with _client(models=[]) as client:
        response = client.get("/v1/models", headers={"anthropic-version": "2023-06-01"})

    assert response.json() == {
        "data": [],
        "has_more": False,
        "first_id": None,
        "last_id": None,
    }


def test_resolve_models_rejects_an_invalid_id():
    with pytest.raises(ValueError, match="whitespace or control"):
        resolve_models(["model with space"])
    with pytest.raises(ValueError, match="empty id"):
        resolve_models([""])


def test_models_endpoint_requires_authentication_when_auth_is_enabled():
    from openmed.service.auth import ServiceAuthConfig

    with _client(auth_config=ServiceAuthConfig(enabled=True)) as client:
        response = client.get("/v1/models")

    assert response.status_code == 401


def test_models_environment_variable_is_declared_in_the_settings_schema(
    monkeypatch: pytest.MonkeyPatch,
):
    from openmed.core.settings_registry import get_setting_declaration

    declaration = get_setting_declaration(PRIVACY_PROXY_MODELS_ENV_VAR)

    assert declaration.module == "openmed.service.privacy_proxy.models"
    assert declaration.secret is False
    assert declaration.env_format == "csv"
    assert declaration.to_dict()["default"] == [DEFAULT_MODEL]

    monkeypatch.delenv(PRIVACY_PROXY_MODELS_ENV_VAR, raising=False)
    assert resolve_models() == tuple(declaration.to_dict()["default"])

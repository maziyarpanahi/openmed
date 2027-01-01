"""Model-provider declarations with checked egress classes."""

from __future__ import annotations

import json
import pickle

import pytest

from openmed.core.errors import ConfigurationError, OpenMedError
from openmed.service.egress import (
    EgressCredential,
    EgressDataClass,
    EgressPolicy,
    EgressPurpose,
    EgressRequest,
    parse_destination,
)
from openmed.service.model_router import (
    PROVIDER_REASON_CODES,
    ApiShape,
    EgressClass,
    ModelProviderError,
    ProviderRegistry,
    ProviderSpec,
)

PUBLIC_URL = "https://llm.example.com/v1/chat/completions?tenant=synthetic"
CREDENTIAL_PATH = "/srv/openmed/secrets/synthetic-provider-key"


def _spec(**overrides) -> ProviderSpec:
    values = {
        "provider_id": "remote-chat",
        "api_shape": "openai_chat",
        "egress_class": "public_internet",
        "endpoint": PUBLIC_URL,
        "credential_file": CREDENTIAL_PATH,
    }
    values.update(overrides)
    return ProviderSpec.from_mapping(values)


def _reason(excinfo: pytest.ExceptionInfo[ModelProviderError]) -> str:
    return excinfo.value.reason_code


def test_undeclared_provider_lookup_is_denied() -> None:
    registry = ProviderRegistry([_spec()])

    assert registry.get("remote-chat").provider_id == "remote-chat"
    with pytest.raises(ModelProviderError) as excinfo:
        registry.get("unknown-provider")
    assert _reason(excinfo) == "provider_not_declared"
    assert "unknown-provider" not in str(excinfo.value)
    with pytest.raises(ModelProviderError) as excinfo:
        ProviderRegistry([]).get("remote-chat")
    assert _reason(excinfo) == "provider_not_declared"


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://llm.example.com/v1",
        "https://localhost.example.com",
        "https://10.1.2.3:8443",
        "http://8.8.8.8",
    ],
)
def test_loopback_provider_pointing_away_from_loopback_is_refused(
    endpoint: str,
) -> None:
    with pytest.raises(ModelProviderError) as excinfo:
        _spec(egress_class="loopback", endpoint=endpoint)

    assert _reason(excinfo) == "egress_class_mismatch"
    assert "example" not in str(excinfo.value)


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://localhost:8000/v1",
        "http://LOCALHOST.",
        "http://127.0.0.9:1",
        "http://[::1]:2",
    ],
)
def test_loopback_provider_accepts_localhost_and_loopback_literals(
    endpoint: str,
) -> None:
    assert _spec(egress_class="loopback", endpoint=endpoint).egress_class is (
        EgressClass.LOOPBACK
    )


def test_private_network_needs_a_private_literal_without_dns() -> None:
    for endpoint in (
        "https://10.0.0.5",
        "https://192.168.1.20:8443",
        "https://[fd00::5]",
    ):
        spec = _spec(egress_class="private_network", endpoint=endpoint)
        assert spec.egress_class is EgressClass.PRIVATE_NETWORK

    # A hostname is never resolved, so it counts as public even if it would
    # resolve to a private address.
    for endpoint in ("https://models.internal", "https://8.8.4.4"):
        with pytest.raises(ModelProviderError) as excinfo:
            _spec(egress_class="private_network", endpoint=endpoint)
        assert _reason(excinfo) == "egress_class_mismatch"


def test_wider_declarations_are_allowed_but_narrower_are_not() -> None:
    assert _spec(
        egress_class="public_internet", endpoint="https://10.0.0.5"
    ).egress_class is (EgressClass.PUBLIC_INTERNET)
    assert _spec(
        egress_class="private_network", endpoint="http://127.0.0.1:9"
    ).egress_class is (EgressClass.PRIVATE_NETWORK)


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://169.254.169.254/latest",
        "https://169.254.10.10",
        "https://0.0.0.0",
        "https://224.0.0.1",
    ],
)
def test_non_routable_literals_are_refused(endpoint: str) -> None:
    with pytest.raises(ModelProviderError) as excinfo:
        _spec(endpoint=endpoint)

    assert _reason(excinfo) == "endpoint_address_not_permitted"


def test_local_only_providers_have_no_socket_or_credential() -> None:
    spec = _spec(
        provider_id="in-process",
        api_shape="openmed_local",
        egress_class="local_only",
        endpoint=None,
        credential_file=None,
    )

    assert spec.endpoint is None
    assert spec.to_egress_request() is None
    for extra, reason in (
        ({"endpoint": "http://127.0.0.1:1"}, "local_only_has_endpoint"),
        ({"credential_file": "/k"}, "local_only_has_credential"),
    ):
        with pytest.raises(ModelProviderError) as excinfo:
            _spec(
                api_shape="openmed_local",
                egress_class="local_only",
                **{"endpoint": None, "credential_file": None, **extra},
            )
        assert _reason(excinfo) == reason


def test_network_provider_requires_an_endpoint() -> None:
    with pytest.raises(ModelProviderError) as excinfo:
        _spec(endpoint=None)

    assert _reason(excinfo) == "missing_endpoint"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"provider_id": "Bad Id"}, "invalid_provider_id"),
        ({"api_shape": "grpc_stream"}, "unknown_api_shape"),
        ({"egress_class": "internet"}, "unknown_egress_class"),
        ({"egress_class": None}, "unknown_egress_class"),
        ({"endpoint": "ftp://llm.example.com"}, "invalid_endpoint"),
        ({"endpoint": "https://user:pw@llm.example.com"}, "invalid_endpoint"),
        ({"credential_file": ""}, "invalid_credential_file"),
    ],
)
def test_invalid_declarations_fail_with_a_reason_code(overrides, reason) -> None:
    with pytest.raises(ModelProviderError) as excinfo:
        _spec(**overrides)

    assert _reason(excinfo) == reason
    assert reason in PROVIDER_REASON_CODES


def test_mapping_rejects_unknown_and_missing_fields() -> None:
    declaration = {
        "provider_id": "remote-chat",
        "api_shape": "messages",
        "egress_class": "public_internet",
        "endpoint": PUBLIC_URL,
    }
    assert ProviderSpec.from_mapping(declaration).credential_file is None

    with pytest.raises(ModelProviderError) as excinfo:
        ProviderSpec.from_mapping({**declaration, "api_key": "synthetic"})
    assert _reason(excinfo) == "invalid_provider"
    without_class = dict(declaration)
    del without_class["egress_class"]
    with pytest.raises(ModelProviderError) as excinfo:
        ProviderSpec.from_mapping(without_class)
    assert _reason(excinfo) == "unknown_egress_class"


def test_duplicate_provider_ids_are_refused() -> None:
    with pytest.raises(ModelProviderError) as excinfo:
        ProviderRegistry([_spec(), _spec(endpoint="https://other.example.org")])

    assert _reason(excinfo) == "duplicate_provider"


def test_safe_dict_shows_endpoint_hash_never_url_or_credential_path() -> None:
    spec = _spec()

    safe = spec.to_safe_dict()
    rendered = (
        json.dumps(safe)
        + repr(spec)
        + json.dumps(ProviderRegistry([spec]).to_safe_dict())
    )

    assert safe == {
        "provider_id": "remote-chat",
        "api_shape": "openai_chat",
        "egress_class": "public_internet",
        "endpoint_digest": "sha256:" + parse_destination(PUBLIC_URL).digest,
        "credential": "file",
    }
    for secret in ("llm.example.com", "tenant", "/srv/openmed", "synthetic-provider"):
        assert secret not in rendered


def test_endpoint_digest_tracks_origin_not_path() -> None:
    same_origin = _spec(endpoint="https://llm.example.com:443/other")
    other_origin = _spec(endpoint="https://llm.example.org/v1/chat/completions")

    assert same_origin.endpoint_digest == _spec().endpoint_digest
    assert other_origin.endpoint_digest != _spec().endpoint_digest


def test_registry_safe_dict_is_sorted_and_digested() -> None:
    registry = ProviderRegistry(
        [
            _spec(provider_id="z-remote"),
            _spec(
                provider_id="a-local",
                api_shape="openmed_local",
                egress_class="local_only",
                endpoint=None,
                credential_file=None,
            ),
        ]
    )

    safe = registry.to_safe_dict()

    assert [p["provider_id"] for p in safe["providers"]] == ["a-local", "z-remote"]
    assert safe["providers"][0]["endpoint_digest"] is None
    assert safe["providers"][0]["credential"] == "none"
    assert safe["digest"].startswith("sha256:")
    reordered = ProviderRegistry(list(reversed(registry.providers)))
    assert reordered.to_safe_dict()["digest"] == safe["digest"]


@pytest.mark.parametrize(
    ("api_shape", "credential"),
    [
        ("openai_chat", EgressCredential.BEARER),
        ("messages", EgressCredential.HEADER),
        ("openmed_local", EgressCredential.BEARER),
    ],
)
def test_network_provider_projects_onto_the_egress_request(
    api_shape: str, credential: EgressCredential
) -> None:
    request = _spec(api_shape=api_shape).to_egress_request(
        operation_id="op-1", body_bytes=42, timeout_seconds=5.0
    )

    assert isinstance(request, EgressRequest)
    assert request.purpose == EgressPurpose.PRIVACY_GATEWAY.value
    assert request.adapter == "privacy_gateway"
    assert request.data_class == EgressDataClass.DEIDENTIFIED_TEXT.value
    assert request.credential == credential.value
    assert request.destination == PUBLIC_URL
    assert (request.operation_id, request.body_bytes, request.timeout_seconds) == (
        "op-1",
        42,
        5.0,
    )
    uncredentialed = _spec(credential_file=None).to_egress_request()
    assert uncredentialed.credential == EgressCredential.NONE.value


def test_projected_request_is_judged_by_the_egress_policy() -> None:
    rule = {
        "purposes": ["privacy_gateway"],
        "destination": "https://llm.example.com",
        "allow_credentials": True,
    }
    receipts = []
    policy = EgressPolicy.from_rules(
        [rule], mode="enforce", receipt_sink=receipts.append
    )

    # authorize() does no DNS; hostnames are resolved only before connecting.
    allowed = policy.authorize(_spec().to_egress_request())
    denied = policy.authorize(
        _spec(endpoint="https://other.example.org/v1").to_egress_request()
    )

    assert allowed.allowed is True
    assert denied.allowed is False
    assert denied.reason_code == "no_matching_rule"
    # Without allow_credentials the declared credential class is enforced.
    strict = EgressPolicy.from_rules(
        [{**rule, "allow_credentials": False}], receipt_sink=receipts.append
    )
    refused = strict.authorize(_spec().to_egress_request())
    assert refused.reason_code == "credentials_not_permitted"
    assert strict.authorize(_spec(credential_file=None).to_egress_request()).allowed


def test_capability_entries_are_value_free_and_sorted() -> None:
    registry = ProviderRegistry(
        [
            _spec(provider_id="remote-b"),
            _spec(
                provider_id="local-a",
                api_shape="openmed_local",
                egress_class="local_only",
                endpoint=None,
                credential_file=None,
            ),
        ]
    )

    entries = registry.capability_entries()

    assert entries == [
        {"name": "local-a", "api_shape": "openmed_local", "egress_class": "local_only"},
        {
            "name": "remote-b",
            "api_shape": "openai_chat",
            "egress_class": "public_internet",
        },
    ]


def test_enums_are_closed_sets() -> None:
    assert {shape.value for shape in ApiShape} == {
        "openmed_local",
        "openai_chat",
        "messages",
        "system_one",
        "openai_decisions",
    }
    assert [cls.value for cls in EgressClass] == [
        "local_only",
        "loopback",
        "private_network",
        "public_internet",
    ]


def test_error_is_rooted_value_free_and_pickles_its_reason() -> None:
    error = ModelProviderError("egress_class_mismatch")

    assert isinstance(error, ConfigurationError)
    assert isinstance(error, OpenMedError)
    assert isinstance(error, ValueError)
    assert error.to_dict()["details"] == {"reason_code": "egress_class_mismatch"}
    restored = pickle.loads(pickle.dumps(error))
    assert restored.reason_code == "egress_class_mismatch"
    assert ModelProviderError("not-a-code").reason_code == "invalid_provider"

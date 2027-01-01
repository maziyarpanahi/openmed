"""Shadow a challenger provider on redacted traffic without returning its output."""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Optional

import pytest

from openmed.compliance.audit_chain import CoreAuditSink
from openmed.core.audit_chain import AuditEventEntry
from openmed.service.model_router import (
    ROUTE_TABLE_REASON_CODES,
    SHADOW_ELIGIBILITY_CODES,
    SHADOW_EVENT_TYPE,
    ChallengerSpec,
    DataClass,
    EgressClass,
    ModelRoute,
    ModelRouteError,
    ProviderRegistry,
    ProviderSpec,
    RouteContext,
    RouteDecision,
    RouteTable,
    ShadowComparison,
    ShadowObservation,
    ShadowRunner,
    observe_text,
    sample_point,
)

PROMPT_SENTINEL = "SENTINEL-PROMPT-Jane-Roe-MRN-000123"
CHAMPION_SENTINEL = "SENTINEL-CHAMPION-COMPLETION-7f3a"
CHALLENGER_SENTINEL = "SENTINEL-CHALLENGER-COMPLETION-9c1d"
PLACEHOLDER = "<<OPENMED_PHI_NAME_0A1B2C3D_000001>>"
HALLUCINATED = "<<OPENMED_PHI_NAME_FFFFFFFF_000009>>"

LOCAL = {
    "provider_id": "local-summarizer",
    "api_shape": "openmed_local",
    "egress_class": "local_only",
}
LOCAL_CANDIDATE = {
    "provider_id": "local-candidate",
    "api_shape": "openmed_local",
    "egress_class": "local_only",
}
LOOPBACK = {
    "provider_id": "loopback-chat",
    "api_shape": "openai_chat",
    "egress_class": "loopback",
    "endpoint": "http://127.0.0.1:8081/v1/chat/completions",
}
LOOPBACK_CANDIDATE = {
    "provider_id": "loopback-candidate",
    "api_shape": "openai_chat",
    "egress_class": "loopback",
    "endpoint": "http://127.0.0.1:8082/v1/chat/completions",
}
PUBLIC = {
    "provider_id": "hosted-chat",
    "api_shape": "openai_chat",
    "egress_class": "public_internet",
    "endpoint": "https://llm.example.com/v1/chat/completions",
}
PROVIDERS = [LOCAL, LOCAL_CANDIDATE, LOOPBACK, LOOPBACK_CANDIDATE, PUBLIC]


def _route(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "route_id": "proxy-summaries",
        "surface": "proxy",
        "tasks": ["summarize"],
        "models": ["summarizer"],
        "providers": ["loopback-chat"],
        "data_class": "redacted_text",
    }
    values.update(overrides)
    return values


def _table(*routes: dict[str, Any]) -> RouteTable:
    return RouteTable.from_mapping({"providers": PROVIDERS, "routes": list(routes)})


def _shadowed_table(fraction: Any = 1.0, **route: Any) -> RouteTable:
    challenger: dict[str, Any] = {"provider_id": "loopback-candidate"}
    if fraction is not None:
        challenger["sample_fraction"] = fraction
    return _table(_route(challenger=challenger, **route))


def _context(**overrides: Any) -> RouteContext:
    values: dict[str, Any] = {
        "surface": "proxy",
        "task": "summarize",
        "model": "summarizer",
        "data_class": "redacted_text",
    }
    values.update(overrides)
    return RouteContext(**values)


class _Providers:
    """Fake champion and challenger transports that record every call."""

    def __init__(self, *, challenger_error: Optional[Exception] = None) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.challenger_error = challenger_error

    def __call__(self, provider: ProviderSpec, request: Any) -> dict[str, Any]:
        self.calls.append((provider.provider_id, request))
        if provider.provider_id == "loopback-candidate":
            if self.challenger_error is not None:
                raise self.challenger_error
            return {
                "text": f"{CHALLENGER_SENTINEL} {HALLUCINATED}",
                "refused": True,
                "usage": {"input_tokens": 12, "output_tokens": 30},
            }
        return {
            "text": f"{CHAMPION_SENTINEL} {PLACEHOLDER}",
            "refused": False,
            "usage": {"input_tokens": 12, "output_tokens": 7},
        }

    def challenger_calls(self) -> int:
        return sum(1 for provider_id, _ in self.calls if provider_id != "loopback-chat")


def _observe(response: dict[str, Any]) -> ShadowObservation:
    return observe_text(
        response["text"],
        request_placeholders={PLACEHOLDER},
        schema_valid=isinstance(response.get("text"), str),
        refused=response["refused"],
        input_tokens=response["usage"]["input_tokens"],
        output_tokens=response["usage"]["output_tokens"],
    )


def _serve(
    table: RouteTable,
    runner: ShadowRunner,
    providers: _Providers,
    *,
    request_id: str,
    context: Optional[RouteContext] = None,
) -> tuple[Any, Optional[ShadowComparison]]:
    """A minimal surface: resolve, call the champion, shadow, answer."""

    context = context or _context()
    request = {"messages": [{"role": "user", "content": f"{PROMPT_SENTINEL}"}]}
    decision = table.resolve(context)
    if not decision.allowed:
        return {"error": decision.reason_code}, None
    response = providers(table.provider(decision.provider_id), request)
    comparison = runner.shadow(
        decision,
        context,
        request_id=request_id,
        request=request,
        champion_response=response,
        observe=_observe,
    )
    return response, comparison


def _rendered(*values: Any) -> str:
    parts = []
    for value in values:
        parts.append(repr(value))
        if hasattr(value, "to_safe_dict"):
            parts.append(json.dumps(value.to_safe_dict(), sort_keys=True))
    return "\n".join(parts)


# -- table validation ---------------------------------------------------------


def test_challenger_with_broader_egress_fails_table_validation() -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        _table(
            _route(challenger={"provider_id": "hosted-chat", "sample_fraction": 0.5})
        )

    assert excinfo.value.reason_code == "challenger_egress_broader"
    assert "hosted-chat" not in str(excinfo.value)
    assert "llm.example.com" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("champion", "challenger", "allowed"),
    [
        ("loopback-chat", "loopback-candidate", True),
        ("loopback-chat", "local-candidate", True),
        ("local-summarizer", "local-candidate", True),
        ("local-summarizer", "loopback-candidate", False),
        ("loopback-chat", "hosted-chat", False),
        ("hosted-chat", "loopback-candidate", True),
    ],
    ids=lambda value: str(value),
)
def test_challenger_egress_must_not_exceed_champion(
    champion: str, challenger: str, allowed: bool
) -> None:
    route = _route(providers=[champion], challenger={"provider_id": challenger})
    if allowed:
        assert _table(route).routes[0].challenger == ChallengerSpec(challenger)
        return
    with pytest.raises(ModelRouteError) as excinfo:
        _table(route)
    assert excinfo.value.reason_code == "challenger_egress_broader"


def test_challenger_must_be_declared_and_not_the_champion() -> None:
    with pytest.raises(ModelRouteError) as undeclared:
        _table(_route(challenger={"provider_id": "undeclared-candidate"}))
    with pytest.raises(ModelRouteError) as champion:
        _table(_route(challenger={"provider_id": "loopback-chat"}))

    assert undeclared.value.reason_code == "provider_not_declared"
    assert champion.value.reason_code == "challenger_is_champion"


def test_challenger_may_be_a_listed_fallback_provider() -> None:
    table = _table(
        _route(
            providers=["loopback-chat", "loopback-candidate"],
            challenger={"provider_id": "loopback-candidate", "sample_fraction": 0.1},
        )
    )

    assert table.routes[0].challenger is not None


@pytest.mark.parametrize(
    ("fraction", "reason_code"),
    [
        (-0.01, "invalid_value"),
        (1.01, "invalid_value"),
        (math.nan, "invalid_sample_fraction"),
        (math.inf, "invalid_value"),
        ("0.5", "invalid_type"),
        (True, "invalid_type"),
        (None, "invalid_type"),
        ([0.5], "invalid_type"),
    ],
    ids=lambda value: repr(value),
)
def test_sample_fraction_must_be_a_finite_number_between_zero_and_one(
    fraction: Any, reason_code: str
) -> None:
    # The route-table schema refuses most values with a pointer; the spec
    # itself catches what JSON Schema cannot express (NaN).
    with pytest.raises(ModelRouteError) as excinfo:
        _table(
            _route(
                challenger={
                    "provider_id": "loopback-candidate",
                    "sample_fraction": fraction,
                }
            )
        )
    with pytest.raises(ModelRouteError) as direct:
        ChallengerSpec("loopback-candidate", fraction)

    assert excinfo.value.reason_code == reason_code
    assert excinfo.value.reason_code in ROUTE_TABLE_REASON_CODES
    assert excinfo.value.pointer.startswith("/routes/0/challenger")
    assert direct.value.reason_code == "invalid_sample_fraction"


@pytest.mark.parametrize(
    ("challenger", "reason_code"),
    [
        ("loopback-candidate", "invalid_type"),
        ({}, "missing_field"),
        ({"sample_fraction": 0.5}, "missing_field"),
        ({"provider_id": "loopback-candidate", "extra": 1}, "unknown_field"),
        ({"provider_id": ""}, "invalid_value"),
        ({"provider_id": 7}, "invalid_type"),
    ],
    ids=["string", "empty", "no-provider", "unknown-field", "blank-id", "int-id"],
)
def test_malformed_challenger_is_refused(challenger: Any, reason_code: str) -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        _table(_route(challenger=challenger))
    with pytest.raises(ModelRouteError) as direct:
        ChallengerSpec.from_mapping(challenger)

    assert excinfo.value.reason_code == reason_code
    assert excinfo.value.pointer.startswith("/routes/0/challenger")
    assert direct.value.reason_code == "invalid_challenger"


def test_challenger_is_part_of_the_route_table_file_format() -> None:
    table = RouteTable.from_toml(
        """
[[providers]]
provider_id = "loopback-chat"
api_shape = "openai_chat"
egress_class = "loopback"
endpoint = "http://127.0.0.1:8081/v1/chat/completions"

[[providers]]
provider_id = "loopback-candidate"
api_shape = "openai_chat"
egress_class = "loopback"
endpoint = "http://127.0.0.1:8082/v1/chat/completions"

[[routes]]
route_id = "proxy-summaries"
surface = "proxy"
tasks = ["summarize"]
models = ["summarizer"]
providers = ["loopback-chat"]
data_class = "redacted_text"
challenger = { provider_id = "loopback-candidate", sample_fraction = 0.05 }
"""
    )

    assert table.routes[0].challenger == ChallengerSpec("loopback-candidate", 0.05)


def test_model_route_refuses_a_non_spec_challenger() -> None:
    with pytest.raises(ModelRouteError) as excinfo:
        ModelRoute(
            route_id="proxy-summaries",
            surface="proxy",
            tasks=("summarize",),
            models=("summarizer",),
            providers=("loopback-chat",),
            data_class="redacted_text",
            challenger={"provider_id": "loopback-candidate"},  # type: ignore[arg-type]
        )

    assert excinfo.value.reason_code == "invalid_challenger"


def test_default_sample_fraction_is_zero() -> None:
    table = _shadowed_table(fraction=None)
    route = table.routes[0]

    assert route.challenger == ChallengerSpec("loopback-candidate", 0.0)
    assert route.to_safe_dict()["challenger"] == {
        "provider_id": "loopback-candidate",
        "sample_fraction": 0.0,
    }


def test_route_without_challenger_keeps_its_safe_view_and_digest() -> None:
    plain = _table(_route())
    shadowed = _shadowed_table(fraction=0.25)
    rebuilt = RouteTable(
        ProviderRegistry.from_declarations(PROVIDERS),
        [ModelRoute.from_mapping(_route())],
    )

    assert "challenger" not in plain.routes[0].to_safe_dict()
    assert set(plain.routes[0].to_safe_dict()) == {
        "route_id",
        "surface",
        "tasks",
        "models",
        "providers",
        "data_class",
        "allow_raw_text",
    }
    assert rebuilt.digest == plain.digest
    assert shadowed.digest != plain.digest
    assert _shadowed_table(fraction=0.5).digest != shadowed.digest


def test_resolution_ignores_the_challenger() -> None:
    plain = _table(_route()).resolve(_context())
    shadowed = _shadowed_table().resolve(_context())

    assert shadowed.allowed
    assert shadowed.provider_id == plain.provider_id == "loopback-chat"
    assert shadowed.egress_class is EgressClass.LOOPBACK


def test_table_route_lookup() -> None:
    table = _shadowed_table()

    assert table.route("proxy-summaries") is table.routes[0]
    assert table.route("missing-route") is None
    assert table.route(None) is None


# -- sampling -----------------------------------------------------------------


def test_fraction_zero_never_calls_the_challenger() -> None:
    for table in (_shadowed_table(fraction=0), _shadowed_table(fraction=None)):
        providers = _Providers()
        runner = ShadowRunner(table, invoke=providers)
        for index in range(500):
            response, comparison = _serve(
                table, runner, providers, request_id=f"req-{index:04d}"
            )
            assert comparison is None
            assert CHAMPION_SENTINEL in response["text"]
            assert (
                runner.eligibility(
                    table.resolve(_context()),
                    _context(),
                    request_id=f"req-{index:04d}",
                )
                == "not_sampled"
            )

        assert providers.challenger_calls() == 0
        assert len(providers.calls) == 500


def test_fraction_one_shadows_every_eligible_call() -> None:
    table = _shadowed_table(fraction=1)
    providers = _Providers()
    runner = ShadowRunner(table, invoke=providers)

    for index in range(50):
        _, comparison = _serve(table, runner, providers, request_id=f"req-{index}")
        assert comparison is not None

    assert providers.challenger_calls() == 50


def test_sampling_is_deterministic_by_request_id_and_nested_by_fraction() -> None:
    request_ids = [f"req-{index:04d}" for index in range(400)]
    sampled: dict[float, set[str]] = {}
    for fraction in (0.1, 0.25, 0.5, 0.9):
        table = _shadowed_table(fraction=fraction)
        runner = ShadowRunner(table, invoke=_Providers())
        decision = table.resolve(_context())
        sampled[fraction] = {
            request_id
            for request_id in request_ids
            if runner.eligibility(decision, _context(), request_id=request_id)
            == "sampled"
        }
        again = {
            request_id
            for request_id in request_ids
            if runner.eligibility(decision, _context(), request_id=request_id)
            == "sampled"
        }
        assert again == sampled[fraction]
        assert all(
            (sample_point("proxy-summaries", request_id) < fraction)
            == (request_id in sampled[fraction])
            for request_id in request_ids
        )

    assert sampled[0.1] <= sampled[0.25] <= sampled[0.5] <= sampled[0.9]
    assert 0 < len(sampled[0.1]) < len(sampled[0.9]) < len(request_ids)


def test_sample_point_is_in_unit_interval_and_route_specific() -> None:
    points = [sample_point("proxy-summaries", f"req-{index}") for index in range(200)]
    other = [sample_point("other-route", f"req-{index}") for index in range(200)]

    assert all(0 <= point < 1 for point in points)
    assert points != other
    assert sample_point("proxy-summaries", "req-1") == sample_point(
        "proxy-summaries", "req-1"
    )


@pytest.mark.parametrize(
    ("context", "decision_override", "request_id", "expected"),
    [
        ({"data_class": "raw_text"}, None, "req-1", "raw_text_not_shadowed"),
        ({}, None, "", "invalid_request_id"),
        ({}, None, "bad id with spaces", "invalid_request_id"),
        ({}, None, 12345, "invalid_request_id"),
        ({"model": "unrouted"}, None, "req-1", "route_denied"),
        ({}, "foreign-table", "req-1", "route_denied"),
        ({}, "not-a-decision", "req-1", "route_denied"),
        ({}, None, "req-1", "sampled"),
        ({"data_class": "value_free"}, None, "req-1", "sampled"),
    ],
    ids=[
        "raw-text",
        "empty-request-id",
        "malformed-request-id",
        "non-string-request-id",
        "denied",
        "foreign-table",
        "not-a-decision",
        "redacted",
        "value-free",
    ],
)
def test_eligibility_codes(
    context: dict[str, Any],
    decision_override: Optional[str],
    request_id: Any,
    expected: str,
) -> None:
    # A route accepting raw text, so the data class alone decides eligibility.
    table = _shadowed_table(fraction=1, data_class="raw_text", allow_raw_text=True)
    providers = _Providers()
    runner = ShadowRunner(table, invoke=providers)
    route_context = _context(**context)
    decision: Any = table.resolve(route_context)
    if decision_override == "foreign-table":
        decision = RouteDecision(
            outcome=decision.outcome,
            reason_code=decision.reason_code,
            table_digest="sha256:" + "0" * 64,
            route_id=decision.route_id,
            provider_id=decision.provider_id,
            egress_class=decision.egress_class,
        )
    elif decision_override == "not-a-decision":
        decision = decision.to_safe_dict()

    code = runner.eligibility(decision, route_context, request_id=request_id)
    comparison = runner.shadow(
        decision,
        route_context,
        request_id=request_id,
        request={"messages": []},
        champion_response={"text": "", "refused": False, "usage": {}},
        observe=lambda response: ShadowObservation(),
    )

    assert code == expected
    assert code in SHADOW_ELIGIBILITY_CODES
    assert (comparison is not None) is (expected == "sampled")
    assert providers.challenger_calls() == (1 if expected == "sampled" else 0)


def test_raw_text_is_never_shadowed_even_on_a_raw_text_route() -> None:
    table = _table(
        _route(
            providers=["local-summarizer"],
            data_class="raw_text",
            challenger={"provider_id": "local-candidate", "sample_fraction": 1},
        )
    )
    providers = _Providers()
    runner = ShadowRunner(table, invoke=providers)

    for index in range(20):
        response, comparison = _serve(
            table,
            runner,
            providers,
            request_id=f"req-{index}",
            context=_context(data_class="raw_text"),
        )
        assert comparison is None
        assert CHAMPION_SENTINEL in response["text"]

    assert all(provider_id == "local-summarizer" for provider_id, _ in providers.calls)


def test_route_without_challenger_is_not_shadowed() -> None:
    table = _table(_route())
    providers = _Providers()
    runner = ShadowRunner(table, invoke=providers)

    _, comparison = _serve(table, runner, providers, request_id="req-1")

    assert comparison is None
    assert (
        runner.eligibility(table.resolve(_context()), _context(), request_id="req-1")
        == "no_challenger"
    )


# -- output isolation ---------------------------------------------------------


def test_challenger_output_never_reaches_the_client(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _shadowed_table(fraction=1)
    providers = _Providers()
    sink = CoreAuditSink()
    runner = ShadowRunner(table, invoke=providers, audit_sink=sink)

    with caplog.at_level(logging.DEBUG):
        response, comparison = _serve(table, runner, providers, request_id="req-1")

    assert providers.challenger_calls() == 1
    challenger_request = providers.calls[-1][1]
    assert challenger_request is providers.calls[0][1]
    assert CHAMPION_SENTINEL in response["text"]
    assert CHALLENGER_SENTINEL not in json.dumps(response)
    assert comparison is not None
    rendered = _rendered(comparison) + json.dumps(sink.to_payload()) + caplog.text
    assert CHALLENGER_SENTINEL not in rendered
    assert HALLUCINATED not in rendered


def test_comparison_records_contain_no_prompt_or_completion_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _shadowed_table(fraction=1)
    providers = _Providers()
    sink = CoreAuditSink()
    runner = ShadowRunner(table, invoke=providers, audit_sink=sink)

    with caplog.at_level(logging.DEBUG):
        _, comparison = _serve(table, runner, providers, request_id="req-7")

    assert comparison is not None
    (record,) = sink.records
    assert isinstance(record, AuditEventEntry)
    assert record.event_type == SHADOW_EVENT_TYPE
    assert record.payload == comparison.to_audit_payload()
    nested = comparison.to_safe_dict()
    for role in ("champion", "challenger", "agreement"):
        for name, value in nested[role].items():
            assert record.payload[f"{role}_{name}"] == value
    assert sink.verify()
    rendered = (
        _rendered(comparison)
        + json.dumps(sink.to_payload(), sort_keys=True)
        + json.dumps(sink.chain.to_dict(), sort_keys=True)
        + caplog.text
    )
    for sentinel in (
        PROMPT_SENTINEL,
        CHAMPION_SENTINEL,
        CHALLENGER_SENTINEL,
        PLACEHOLDER,
        HALLUCINATED,
        "req-7",
        "llm.example.com",
        "127.0.0.1",
    ):
        assert sentinel not in rendered


def test_comparison_is_value_free_and_compares_observations() -> None:
    table = _shadowed_table(fraction=1)
    providers = _Providers()
    runner = ShadowRunner(table, invoke=providers)

    _, comparison = _serve(table, runner, providers, request_id="req-3")

    assert comparison is not None
    payload = comparison.to_safe_dict()
    assert payload["route_id"] == "proxy-summaries"
    assert payload["table_digest"] == table.digest
    assert payload["request_digest"].startswith("sha256:")
    assert payload["data_class"] == "redacted_text"
    assert payload["sample_fraction"] == 1.0
    assert payload["champion_provider_id"] == "loopback-chat"
    assert payload["challenger_provider_id"] == "loopback-candidate"
    assert payload["champion_egress_class"] == "loopback"
    assert payload["challenger_egress_class"] == "loopback"
    assert payload["champion"] == {
        "placeholder_integrity": True,
        "known_placeholders": 1,
        "unknown_placeholders": 0,
        "mangled_placeholders": 0,
        "missing_placeholders": 0,
        "schema_valid": True,
        "refused": False,
        "input_tokens": 12,
        "output_tokens": 7,
        "error_code": None,
    }
    assert payload["challenger"]["placeholder_integrity"] is False
    assert payload["challenger"]["unknown_placeholders"] == 1
    assert payload["challenger"]["missing_placeholders"] == 1
    assert payload["challenger"]["refused"] is True
    assert payload["challenger"]["output_tokens"] == 30
    assert payload["agreement"] == {
        "placeholder_integrity": False,
        "schema_valid": True,
        "refused": False,
    }
    assert json.loads(json.dumps(payload)) == payload


def test_challenger_failure_is_recorded_and_never_reaches_the_client(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = _shadowed_table(fraction=1)
    providers = _Providers(challenger_error=RuntimeError(CHALLENGER_SENTINEL))
    sink = CoreAuditSink()
    runner = ShadowRunner(table, invoke=providers, audit_sink=sink)

    with caplog.at_level(logging.DEBUG):
        response, comparison = _serve(table, runner, providers, request_id="req-1")

    assert CHAMPION_SENTINEL in response["text"]
    assert comparison is not None
    assert comparison.challenger.error_code == "provider_error"
    assert comparison.challenger.placeholder_integrity is False
    assert CHALLENGER_SENTINEL not in _rendered(comparison) + caplog.text
    assert len(sink.records) == 1


def test_observer_failure_is_a_controlled_code() -> None:
    table = _shadowed_table(fraction=1)
    providers = _Providers()
    runner = ShadowRunner(table, invoke=providers)
    decision = table.resolve(_context())

    def broken(response: Any) -> ShadowObservation:
        raise ValueError(str(response))

    comparison = runner.shadow(
        decision,
        _context(),
        request_id="req-1",
        request={"messages": []},
        champion_response={"text": CHAMPION_SENTINEL},
        observe=broken,
    )
    wrong_type = runner.shadow(
        decision,
        _context(),
        request_id="req-1",
        request={"messages": []},
        champion_response={"text": CHAMPION_SENTINEL},
        observe=lambda response: response,  # type: ignore[arg-type,return-value]
    )

    assert comparison is not None and wrong_type is not None
    assert comparison.champion.error_code == "observation_error"
    assert comparison.challenger.error_code == "observation_error"
    assert wrong_type.challenger.error_code == "observation_error"
    assert CHALLENGER_SENTINEL not in _rendered(comparison, wrong_type)


def test_audit_sink_failure_never_reaches_the_client(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class BrokenSink:
        def append(self, event_type: str, payload: Any) -> AuditEventEntry:
            raise OSError(CHALLENGER_SENTINEL)

    table = _shadowed_table(fraction=1)
    providers = _Providers()
    runner = ShadowRunner(table, invoke=providers, audit_sink=BrokenSink())  # type: ignore[arg-type]

    with caplog.at_level(logging.WARNING):
        response, comparison = _serve(table, runner, providers, request_id="req-1")

    assert CHAMPION_SENTINEL in response["text"]
    assert comparison is not None
    assert "shadow comparison not recorded" in caplog.text
    assert "proxy-summaries" in caplog.text
    assert CHALLENGER_SENTINEL not in caplog.text


def test_runner_rejects_bad_arguments() -> None:
    with pytest.raises(TypeError):
        ShadowRunner({"routes": []}, invoke=_Providers())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ShadowRunner(_table(), invoke="not-callable")  # type: ignore[arg-type]
    assert ShadowRunner(_table(), invoke=_Providers()).table.routes == ()


# -- observations -------------------------------------------------------------


def test_observe_text_counts_placeholders_without_keeping_text() -> None:
    observation = observe_text(
        f"{CHAMPION_SENTINEL} {PLACEHOLDER} {PLACEHOLDER} {HALLUCINATED} "
        "OPENMED_PHI_NAME_broken openmed-phi",
        request_placeholders=[PLACEHOLDER, "<<OPENMED_PHI_DATE_0A1B2C3D_000002>>"],
    )

    assert observation.known_placeholders == 2
    assert observation.unknown_placeholders == 1
    assert observation.mangled_placeholders == 2
    assert observation.missing_placeholders == 1
    assert observation.placeholder_integrity is False
    assert CHAMPION_SENTINEL not in _rendered(observation)
    with pytest.raises(TypeError):
        observe_text(b"bytes")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "fields",
    [
        {"known_placeholders": -1},
        {"unknown_placeholders": 1.5},
        {"mangled_placeholders": True},
        {"input_tokens": -3},
        {"schema_valid": "yes"},
        {"refused": 1},
        {"error_code": "free text"},
    ],
    ids=lambda value: next(iter(value)),
)
def test_observation_validates_fields(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ShadowObservation(**fields)


def test_data_class_enum_still_orders_shadowed_classes() -> None:
    assert [value.value for value in DataClass] == [
        "value_free",
        "redacted_text",
        "raw_text",
    ]

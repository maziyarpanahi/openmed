"""The model-router operator guide's example tables and stated rules hold."""

from __future__ import annotations

import json
import logging
import re
import socket
from pathlib import Path

import pytest

from openmed.cli.main import main
from openmed.core.audit_chain import AuditChain, verify_chain
from openmed.service.model_router import (
    EgressClass,
    ModelRouteError,
    RouteBudgetLedger,
    RouteContext,
    RouteSurface,
    RouteTable,
    ShadowRunner,
    provider_circuit_key,
)
from openmed.service.model_router.bindings import ModelRouteDenied, RouteBinding
from openmed.service.privacy_gateway import (
    HttpExternalLLMTransport,
    PrivacyTransportError,
)
from openmed.service.privacy_gateway_routing import (
    gateway_route_binding,
    gateway_route_context,
)
from openmed.service.privacy_proxy.routing import proxy_route_context
from openmed.service.resilience import ResilienceManager

GUIDE = Path(__file__).resolve().parents[4] / "docs" / "service" / "model-router.md"
_JSON_BLOCK = re.compile(r"```json\n(.*?)\n```", re.DOTALL)
_TITLES = [
    "Local only",
    "Local plus one public provider with redaction",
    "One table for every surface",
    "Shadow challenger",
]
_BASH_BLOCK = re.compile(r"```bash\n(.*?)\n```", re.DOTALL)


def _section(heading: str) -> str:
    text = GUIDE.read_text(encoding="utf-8")
    marker = f"\n## {heading}\n"
    assert marker in text, heading
    return text.split(marker, 1)[1].split("\n## ", 1)[0]


def _example_documents() -> dict[str, str]:
    documents: dict[str, str] = {}
    for part in _section("Example tables").split("\n### ")[1:]:
        title = part.splitlines()[0].strip()
        blocks = _JSON_BLOCK.findall(part)
        assert len(blocks) == 1, title
        documents[title] = blocks[0]
    return documents


def _example_tables() -> dict[str, RouteTable]:
    return {
        title: RouteTable.from_mapping(json.loads(document))
        for title, document in _example_documents().items()
    }


def _mcp_context() -> RouteContext:
    return gateway_route_context(RouteSurface.MCP, "code_lookup", tripwire_passed=True)


@pytest.fixture
def no_sockets(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    attempts: list[str] = []

    def refuse(*_args: object, **_kwargs: object) -> None:
        attempts.append("socket")
        raise AssertionError("a socket was opened")

    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    return attempts


def test_the_guide_has_the_four_example_tables() -> None:
    assert list(_example_documents()) == _TITLES


@pytest.mark.parametrize("title", _TITLES)
def test_each_example_table_passes_router_check(
    title: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "routes.json"
    path.write_text(_example_documents()[title], encoding="utf-8")

    code = main(["router", "check", str(path), "--json"])
    envelope = json.loads(capsys.readouterr().out)

    assert code == 0
    assert envelope["data"]["valid"] is True
    assert "example.com" not in json.dumps(envelope)


def test_explain_command_in_the_guide_allows_the_hosted_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "routes.json"
    path.write_text(_example_documents()[_TITLES[1]], encoding="utf-8")

    code = main(
        [
            "router",
            "explain",
            "--surface",
            "proxy",
            "--task",
            "chat",
            "--model",
            "hosted-model",
            "--data-class",
            "redacted_text",
            "--tripwire-passed",
            str(path),
            "--json",
        ]
    )
    data = json.loads(capsys.readouterr().out)["data"]

    assert code == 0
    assert data["decision"]["provider_id"] == "hosted-chat"


def test_local_only_table_keeps_every_call_in_process() -> None:
    table = _example_tables()["Local only"]

    for model in ("small", "large", "any-alias"):
        decision = table.resolve(proxy_route_context(model))
        assert decision.allowed
        assert decision.provider_id == "local-chat"
        assert decision.egress_class is EgressClass.LOCAL_ONLY
    assert table.resolve(proxy_route_context("small", task="extract")).reason_code == (
        "task_not_allowed"
    )
    assert table.resolve(_mcp_context()).reason_code == "no_route"


def test_public_provider_only_receives_redacted_text_that_passed_the_tripwire() -> None:
    table = _example_tables()["Local plus one public provider with redaction"]

    hosted = table.resolve(proxy_route_context("hosted-model", tripwire_passed=True))
    unchecked = table.resolve(proxy_route_context("hosted-model"))
    local = table.resolve(proxy_route_context("other-model"))
    raw = table.resolve(
        RouteContext(surface="proxy", task="chat", model="hosted-model")
    )

    assert (hosted.provider_id, hosted.egress_class) == (
        "hosted-chat",
        EgressClass.PUBLIC_INTERNET,
    )
    assert unchecked.reason_code == "tripwire_not_passed"
    assert (local.provider_id, local.egress_class) == (
        "local-chat",
        EgressClass.LOCAL_ONLY,
    )
    assert not raw.allowed


def test_every_surface_table_routes_each_surface_context() -> None:
    table = _example_tables()["One table for every surface"]

    proxy = table.resolve(proxy_route_context("any-model"))
    gateway = table.resolve(
        gateway_route_context(RouteSurface.GATEWAY, "summarize", tripwire_passed=True)
    )
    mcp = table.resolve(_mcp_context())

    assert (proxy.route_id, proxy.egress_class) == ("proxy-chat", EgressClass.LOOPBACK)
    assert (gateway.route_id, gateway.egress_class) == (
        "gateway-chat",
        EgressClass.PUBLIC_INTERNET,
    )
    assert (mcp.route_id, mcp.egress_class) == (
        "mcp-grounding",
        EgressClass.PRIVATE_NETWORK,
    )


@pytest.mark.parametrize(
    ("surface", "task", "endpoint"),
    [
        pytest.param(
            RouteSurface.GATEWAY,
            "chat",
            "https://gateway.example.com/v1/complete",
            id="gateway",
        ),
        pytest.param(
            RouteSurface.MCP,
            "code_lookup",
            "http://10.0.0.12:8080/v1/complete",
            id="mcp",
        ),
    ],
)
def test_gateway_and_mcp_network_providers_need_no_bound_transport(
    surface: RouteSurface, task: str, endpoint: str
) -> None:
    table = _example_tables()["One table for every surface"]
    binding = gateway_route_binding(surface=surface, route_table=table)
    assert binding is not None

    routed = binding.select(gateway_route_context(surface, task, tripwire_passed=True))

    assert isinstance(routed.transport, HttpExternalLLMTransport)
    assert routed.transport.endpoint == endpoint


def test_open_grounder_circuit_falls_back_to_the_in_process_provider() -> None:
    table = _example_tables()["One table for every surface"]
    resilience = ResilienceManager()
    for _ in range(resilience.config.failure_threshold):
        resilience.record_failure(provider_circuit_key("lab-grounder"))
    binding = RouteBinding(
        table, {"local-grounder": lambda *_a, **_k: ""}, resilience=resilience
    )

    decision = binding.select(_mcp_context()).decision

    assert decision.reason_code == "fallback_selected"
    assert decision.provider_id == "local-grounder"
    assert decision.egress_class is EgressClass.LOCAL_ONLY


def test_offline_mode_denies_every_remote_route_and_keeps_local_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _example_tables()["One table for every surface"]
    binding = gateway_route_binding(surface=RouteSurface.MCP, route_table=table)
    assert binding is not None
    monkeypatch.setenv("OPENMED_OFFLINE", "1")

    with pytest.raises(ModelRouteDenied) as mcp:
        binding.select(_mcp_context())
    gateway = table.resolve(
        gateway_route_context(RouteSurface.GATEWAY, "chat", tripwire_passed=True)
    )
    proxy = table.resolve(proxy_route_context("any-model"))

    assert mcp.value.reason_code == "offline_mode"
    assert gateway.reason_code == "offline_mode"
    assert proxy.allowed and proxy.egress_class is EgressClass.LOOPBACK


@pytest.mark.parametrize(
    ("surface", "task"),
    [
        pytest.param(RouteSurface.GATEWAY, "chat", id="gateway"),
        pytest.param(RouteSurface.MCP, "code_lookup", id="mcp"),
    ],
)
def test_offline_mode_also_stops_a_transport_chosen_before_it_was_set(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_sockets: list[str],
    surface: RouteSurface,
    task: str,
) -> None:
    table = _example_tables()["One table for every surface"]
    binding = gateway_route_binding(surface=surface, route_table=table)
    assert binding is not None
    routed = binding.select(gateway_route_context(surface, task, tripwire_passed=True))
    assert routed.decision.allowed
    monkeypatch.setenv("OPENMED_OFFLINE", "1")
    monkeypatch.setenv(
        "OPENMED_EGRESS_RULES",
        json.dumps(
            [
                {
                    "purposes": ["privacy_gateway"],
                    "destination": "https://gateway.example.com",
                },
                {
                    "purposes": ["privacy_gateway"],
                    "destination": "http://10.0.0.12:8080",
                    "cidrs": ["10.0.0.12/32"],
                },
            ]
        ),
    )

    with caplog.at_level(logging.WARNING, logger="openmed.service.egress"):
        with pytest.raises(PrivacyTransportError) as excinfo:
            routed.transport(
                "Redacted synthetic prompt.",
                request_id="req-offline",
                metadata={},
            )

    assert excinfo.value.reason_code == "egress_denied"
    assert no_sockets == []
    assert "offline_mode" in caplog.text
    assert "example.com" not in caplog.text
    assert "10.0.0.12" not in caplog.text


def test_guide_states_that_offline_mode_overrides_every_allow_rule() -> None:
    text = GUIDE.read_text(encoding="utf-8")

    assert "\n## Offline mode overrides every allow rule\n" in text


def _shadow_document() -> dict:
    return json.loads(_example_documents()["Shadow challenger"])


def test_shadow_challenger_is_no_broader_than_the_champion_that_answers() -> None:
    table = _example_tables()["Shadow challenger"]
    (route,) = table.routes
    context = proxy_route_context("summarizer", task="summarize", tripwire_passed=True)

    decision = table.resolve(context)
    runner = ShadowRunner(table, invoke=lambda *_args, **_kwargs: {})

    assert route.challenger is not None
    assert route.challenger.provider_id == "summarizer-v2"
    assert route.challenger.sample_fraction == 0.05
    assert table.provider("summarizer-v2").egress_class is EgressClass.LOOPBACK
    assert table.provider("summarizer-v1").egress_class is (EgressClass.PRIVATE_NETWORK)
    # Resolution ignores the challenger: the champion always answers.
    assert decision.allowed
    assert decision.provider_id == "summarizer-v1"
    assert runner.eligibility(decision, context, request_id="req-guide-0001") in {
        "sampled",
        "not_sampled",
    }


def test_a_broader_challenger_is_refused_when_the_table_loads() -> None:
    document = _shadow_document()
    document["providers"][1] = {
        "provider_id": "summarizer-v2",
        "api_shape": "openai_chat",
        "egress_class": "public_internet",
        "endpoint": "https://summarizer.example.com/v1/chat/completions",
    }

    with pytest.raises(ModelRouteError) as excinfo:
        RouteTable.from_mapping(document)

    assert excinfo.value.reason_code == "challenger_egress_broader"
    assert "example.com" not in str(excinfo.value)


def test_shadow_example_budget_denies_once_the_window_is_spent() -> None:
    table = _example_tables()["Shadow challenger"]
    (route,) = table.routes
    now = [0.0]
    events: list[object] = []
    ledger = RouteBudgetLedger(table, clock=lambda: now[0], on_event=events.append)
    context = proxy_route_context("summarizer", task="summarize", tripwire_passed=True)

    assert route.budget is not None
    assert route.budget.window_seconds == 60
    assert route.budget.max_requests == 600
    assert route.budget.max_tokens == 400000
    admitted = [
        ledger.admit(table.resolve(context), input_chars=10).allowed
        for _ in range(route.budget.max_requests)
    ]
    denied = ledger.admit(table.resolve(context), input_chars=10)
    now[0] = 61.0
    next_window = ledger.admit(table.resolve(context), input_chars=10)

    assert all(admitted)
    assert denied.reason_code == "budget_exceeded"
    assert len(events) == 1
    assert next_window.allowed


def test_stage_promote_rollback_commands_in_the_guide_run_on_the_example(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    section = _section("Stage, promote and roll back")
    (commands,) = _BASH_BLOCK.findall(section)
    for subcommand in ("check", "stage", "promote", "status", "rollback"):
        assert f"openmed router {subcommand} " in commands
    store = tmp_path / "store"
    chain = tmp_path / "route-audit-chain.json"
    first = tmp_path / "routes.json"
    first.write_text(_example_documents()["Local only"], encoding="utf-8")
    second = tmp_path / "routes-next.json"
    second.write_text(_example_documents()["Shadow challenger"], encoding="utf-8")

    def run(*argv: str) -> dict:
        code = main([*argv, "--json"])
        assert code == 0, argv
        return json.loads(capsys.readouterr().out)["data"]

    digests = [
        run("router", "stage", str(path), "--store", str(store))["digest"]
        for path in (first, second)
    ]
    for digest in digests:
        run(
            "router",
            "promote",
            digest,
            "--store",
            str(store),
            "--audit-chain",
            str(chain),
        )
    rolled_back = run(
        "router", "rollback", "--store", str(store), "--audit-chain", str(chain)
    )
    status = run("router", "status", "--store", str(store))
    refused = main(["router", "rollback", "--store", str(store), "--json"])
    refusal = capsys.readouterr()

    assert rolled_back["to_digest"] == digests[0]
    assert status["active"] == status["last_known_good"] == digests[0]
    assert status["previous"] == digests[1]
    assert refused != 0
    assert "no_rollback_target" in refusal.out + refusal.err
    loaded = AuditChain.load(chain)
    assert verify_chain(loaded).is_valid
    # Two promotes and one rollback; the refused rollback appends nothing.
    assert len(loaded.entries) == 3
    rendered = chain.read_text(encoding="utf-8") + json.dumps(status)
    for value in ("10.0.0.21", "127.0.0.1", str(tmp_path)):
        assert value not in rendered


def test_guide_lists_budget_exceeded_and_links_the_operations_page() -> None:
    text = GUIDE.read_text(encoding="utf-8")

    assert "| `budget_exceeded` |" in _section("Reason codes")
    for anchor in ("shadow-challengers", "route-budgets", "route-table-versions"):
        assert f"../serving/model-router-operations.md#{anchor}" in text

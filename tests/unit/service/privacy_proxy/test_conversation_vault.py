"""Conversation-scoped placeholders across privacy-proxy turns."""

from __future__ import annotations

import base64
import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from openmed.service.auth import (
    ServiceAuthConfig,
    hash_api_key,
    parse_api_key_credentials,
)
from openmed.service.privacy_proxy.app import create_app
from openmed.service.privacy_proxy.serve import prepare_privacy_proxy
from openmed.service.privacy_proxy.settings import (
    PRIVACY_PROXY_CONFIG_ERROR_CODES,
    PrivacyProxyConfigError,
    load_privacy_proxy_config,
)
from openmed.service.privacy_proxy.vault import (
    CONVERSATION_ID_HEADER,
    CONVERSATION_VAULT_ERROR_CODES,
    ConversationVault,
    ConversationVaultError,
)

NAME = "Avery Example"
OTHER_NAME = "Rowan Sample"
PHONE = "555-0100"
SENTINEL = "Zephyrine Quillfeather"
SENTINEL_CONVERSATION = "conv-SENTINEL-7731"
KEY = b"synthetic-conversation-vault-key-0001"
OTHER_KEY = b"synthetic-conversation-vault-key-0002"
TTL = 60.0
PLACEHOLDER_RE = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+_[0-9A-F]{8}_[0-9]{6,}>>")
ENV_VARS = (
    "OPENMED_PRIVACY_PROXY_TRUSTED_HOSTS",
    "OPENMED_SERVICE_AUTH_ENABLED",
    "OPENMED_SERVICE_AUTH_API_KEYS",
    "OPENMED_SERVICE_AUTH_JWKS",
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENMED_PROFILE", "dev")


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _extractor(text: str, **_: Any) -> list[dict[str, Any]]:
    entities = []
    for value, label in ((NAME, "NAME"), (OTHER_NAME, "NAME"), (SENTINEL, "NAME")):
        for match in re.finditer(re.escape(value), text):
            entities.append(
                {
                    "label": label,
                    "start": match.start(),
                    "end": match.end(),
                    "confidence": 0.99,
                }
            )
    for match in re.finditer(re.escape(PHONE), text):
        entities.append(
            {
                "label": "PHONE",
                "start": match.start(),
                "end": match.end(),
                "confidence": 0.99,
            }
        )
    return entities


class _Transport:
    """Records forwarded payloads and answers with a scripted reply."""

    def __init__(self) -> None:
        self.payloads: list[dict[str, Any]] = []
        self.reply: Optional[str] = None
        self.chunks: Optional[list[str]] = None

    def __call__(self, payload: dict[str, Any], **_: Any) -> Any:
        self.payloads.append(payload)
        if self.chunks is not None:
            return iter(self.chunks)
        content = self.reply if self.reply is not None else "noted"
        return {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ]
        }

    def forwarded(self, turn: int = -1) -> str:
        return self.payloads[turn]["messages"][-1]["content"]


def _vault(clock: Optional[_Clock] = None, **kwargs: Any) -> ConversationVault:
    return ConversationVault(
        key=kwargs.pop("key", KEY),
        ttl_seconds=kwargs.pop("ttl_seconds", TTL),
        clock=clock or _Clock(),
        **kwargs,
    )


def _client(
    transport: _Transport,
    vault: Optional[ConversationVault],
    **kwargs: Any,
) -> TestClient:
    return TestClient(
        create_app(
            transport=transport,
            extractor=_extractor,
            tripwire_extractor=lambda *_args, **_kwargs: [],
            conversation_vault=vault,
            **kwargs,
        ),
        base_url="http://127.0.0.1",
    )


def _turn(
    client: TestClient,
    content: str,
    conversation: Optional[str] = "conv-a",
    *,
    stream: bool = False,
    headers: Optional[dict[str, str]] = None,
) -> Any:
    request_headers = dict(headers or {})
    if conversation is not None:
        request_headers[CONVERSATION_ID_HEADER] = conversation
    body: dict[str, Any] = {"messages": [{"role": "user", "content": content}]}
    if stream:
        body["stream"] = True
    return client.post("/v1/chat/completions", json=body, headers=request_headers)


def _placeholder(text: str) -> str:
    (token,) = PLACEHOLDER_RE.findall(text)
    return token


def _content(response: Any) -> str:
    return response.json()["choices"][0]["message"]["content"]


def _reason(response: Any) -> str:
    return response.json()["error"]["details"]["reason"]


# ---------------------------------------------------------------------------
# Acceptance: stable placeholders, restoration and isolation
# ---------------------------------------------------------------------------


def test_same_identifier_gets_the_same_placeholder_in_three_turns() -> None:
    transport = _Transport()
    with _client(transport, _vault()) as client:
        for content in (
            f"Patient {NAME} called.",
            f"Was {NAME} seen today?",
            f"Ask {NAME} and {OTHER_NAME} to call {PHONE}.",
        ):
            assert _turn(client, content).status_code == 200

    first, second = (
        _placeholder(transport.forwarded(0)),
        _placeholder(transport.forwarded(1)),
    )
    third = PLACEHOLDER_RE.findall(transport.forwarded(2))
    assert first == second == third[0]
    assert len(set(third)) == 3
    for payload in transport.payloads:
        forwarded = json.dumps(payload)
        assert NAME not in forwarded and OTHER_NAME not in forwarded


def test_without_a_conversation_placeholders_stay_request_scoped() -> None:
    transport = _Transport()
    with _client(transport, _vault()) as client:
        _turn(client, f"Patient {NAME} called.", conversation=None)
        _turn(client, f"Was {NAME} seen today?", conversation=None)

    assert _placeholder(transport.forwarded(0)) != _placeholder(transport.forwarded(1))


def test_a_repeated_identifier_in_one_turn_shares_a_placeholder() -> None:
    transport = _Transport()
    with _client(transport, _vault()) as client:
        assert _turn(client, f"{NAME} said {NAME} would call.").status_code == 200

    tokens = PLACEHOLDER_RE.findall(transport.forwarded())
    assert len(tokens) == 2 and tokens[0] == tokens[1]


def test_placeholder_echoed_from_turn_one_is_restored_in_turn_three() -> None:
    transport = _Transport()
    with _client(transport, _vault()) as client:
        _turn(client, f"Patient {NAME} called.")
        token = _placeholder(transport.forwarded(0))
        _turn(client, "Any update on the lab results?")
        transport.reply = f"Following up with {token} now."
        response = _turn(client, "Who should I follow up with?")

    assert response.status_code == 200
    assert _content(response) == f"Following up with {NAME} now."
    assert NAME not in transport.forwarded(2)


def test_streaming_restores_an_earlier_placeholder_split_across_chunks() -> None:
    transport = _Transport()
    with _client(transport, _vault()) as client:
        _turn(client, f"Patient {NAME} called.")
        token = _placeholder(transport.forwarded(0))
        transport.chunks = ["Call ", token[:9], token[9:], " back."]
        response = _turn(client, "Who called?", stream=True)

    assert response.status_code == 200
    chunks = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    receipt = chunks.pop()
    assert receipt["choices"] == []
    assert receipt["openmed_receipt"]["labels"]["receipt_id"]
    assert NAME not in json.dumps(receipt)
    restored = "".join(
        chunk["choices"][0]["delta"].get("content", "") for chunk in chunks
    )
    assert restored == f"Call {NAME} back."


def test_another_conversation_cannot_restore_the_placeholders() -> None:
    transport = _Transport()
    with _client(transport, _vault()) as client:
        _turn(client, f"Patient {NAME} called.", conversation="conv-a")
        token = _placeholder(transport.forwarded(0))
        transport.reply = f"Calling {token}."
        other = _turn(client, "Who called?", conversation="conv-b")
        unscoped = _turn(client, "Who called?", conversation=None)

    for response in (other, unscoped):
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "privacy_proxy_response_rejected"
        assert _reason(response) == "unknown_placeholder"
        assert NAME not in response.text


def test_placeholders_never_issued_in_the_conversation_are_rejected() -> None:
    transport = _Transport()
    with _client(transport, _vault()) as client:
        _turn(client, f"Patient {NAME} called.")
        token = _placeholder(transport.forwarded(0))
        transport.reply = f"Calling {token[:-4]}999>>."
        response = _turn(client, "Who called?")

    assert response.status_code == 502
    assert _reason(response) == "unknown_placeholder"


# ---------------------------------------------------------------------------
# Expiry, deletion and bounds
# ---------------------------------------------------------------------------


def test_after_ttl_expiry_an_old_placeholder_is_rejected() -> None:
    clock = _Clock()
    transport = _Transport()
    with _client(transport, _vault(clock)) as client:
        _turn(client, f"Patient {NAME} called.")
        token = _placeholder(transport.forwarded(0))
        clock.now += TTL + 1
        transport.reply = f"Calling {token}."
        rejected = _turn(client, "Who called?")
        transport.reply = None
        _turn(client, f"Patient {NAME} called again.")

    assert rejected.status_code == 502
    assert _reason(rejected) == "unknown_placeholder"
    # The restarted conversation never reuses the expired placeholder.
    assert _placeholder(transport.forwarded(2)) != token


def test_each_turn_extends_the_idle_ttl() -> None:
    clock = _Clock()
    transport = _Transport()
    with _client(transport, _vault(clock)) as client:
        _turn(client, f"Patient {NAME} called.")
        token = _placeholder(transport.forwarded(0))
        for _ in range(3):
            clock.now += TTL * 0.6
            _turn(client, "Still there?")
        transport.reply = f"Calling {token}."
        response = _turn(client, "Who called?")

    assert _content(response) == f"Calling {NAME}."


def test_delete_clears_a_conversation_and_is_idempotent() -> None:
    transport = _Transport()
    vault = _vault()
    with _client(transport, vault) as client:
        _turn(client, f"Patient {NAME} called.")
        token = _placeholder(transport.forwarded(0))
        first = client.delete("/v1/openmed/conversations/conv-a")
        second = client.delete("/v1/openmed/conversations/conv-a")
        transport.reply = f"Calling {token}."
        rejected = _turn(client, "Who called?")
        invalid = client.delete("/v1/openmed/conversations/bad%20id")

    assert first.status_code == second.status_code == 204
    assert rejected.status_code == 502
    assert _reason(rejected) == "unknown_placeholder"
    assert invalid.status_code == 400
    assert _reason(invalid) == "conversation_id_invalid"


def test_entry_cap_refuses_new_identifiers_but_keeps_known_ones() -> None:
    transport = _Transport()
    with _client(transport, _vault(max_entries=1)) as client:
        assert _turn(client, f"Patient {NAME} called.").status_code == 200
        full = _turn(client, f"And {OTHER_NAME} too.")
        known = _turn(client, f"Only {NAME} today.")

    assert full.status_code == 413
    assert full.json()["error"]["code"] == "privacy_proxy_limit_exceeded"
    assert _reason(full) == "conversation_vault_full"
    assert OTHER_NAME not in full.text
    assert known.status_code == 200
    assert len(transport.payloads) == 2


def test_conversation_cap_evicts_the_least_recently_used() -> None:
    transport = _Transport()
    with _client(transport, _vault(max_conversations=2)) as client:
        _turn(client, f"Patient {NAME} called.", conversation="conv-a")
        token = _placeholder(transport.forwarded(0))
        _turn(client, "Hello.", conversation="conv-b")
        _turn(client, "Hello.", conversation="conv-c")
        transport.reply = f"Calling {token}."
        evicted = _turn(client, "Who called?", conversation="conv-a")

    assert evicted.status_code == 502
    assert _reason(evicted) == "unknown_placeholder"


@pytest.mark.parametrize(
    "conversation",
    ["has space", "-leading-dash", "x" * 129, "café"],
    ids=["space", "leading-dash", "too-long", "non-ascii"],
)
def test_invalid_conversation_ids_are_refused(conversation: str) -> None:
    transport = _Transport()
    with _client(transport, _vault()) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
            headers=[(CONVERSATION_ID_HEADER, conversation.encode("utf-8"))],
        )

    assert response.status_code == 400
    assert _reason(response) == "conversation_id_invalid"
    assert transport.payloads == []


def test_a_repeated_conversation_header_is_refused() -> None:
    transport = _Transport()
    with _client(transport, _vault()) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
            headers=[(CONVERSATION_ID_HEADER, "conv-a"), (CONVERSATION_ID_HEADER, "b")],
        )

    assert response.status_code == 400
    assert _reason(response) == "conversation_id_invalid"


def test_without_a_vault_the_header_is_refused_and_no_delete_route() -> None:
    transport = _Transport()
    with _client(transport, None) as client:
        refused = _turn(client, f"Patient {NAME} called.")
        missing = client.delete("/v1/openmed/conversations/conv-a")

    assert refused.status_code == 400
    assert _reason(refused) == "conversation_vault_disabled"
    assert transport.payloads == []
    assert missing.status_code in {404, 405}


def test_delete_requires_the_completion_scope_when_auth_is_enabled() -> None:
    credentials = parse_api_key_credentials(
        json.dumps(
            [
                {
                    "id": "writer",
                    "key_hash": hash_api_key("synthetic-writer-key"),
                    "scopes": ["pii:write"],
                },
                {
                    "id": "reader",
                    "key_hash": hash_api_key("synthetic-reader-key"),
                    "scopes": ["pii:read"],
                },
            ]
        )
    )
    auth = ServiceAuthConfig(enabled=True, api_keys=credentials)
    path = "/v1/openmed/conversations/conv-a"
    with _client(_Transport(), _vault(), auth_config=auth) as client:
        anonymous = client.delete(path)
        reader = client.delete(path, headers={"x-api-key": "synthetic-reader-key"})
        writer = client.delete(path, headers={"x-api-key": "synthetic-writer-key"})

    assert anonymous.status_code == 401
    assert reader.status_code == 403
    assert writer.status_code == 204


# ---------------------------------------------------------------------------
# Storage: sealed values and the file store
# ---------------------------------------------------------------------------


def _sentinel_forms() -> list[bytes]:
    forms = []
    for value in (SENTINEL, SENTINEL_CONVERSATION):
        raw = value.encode("utf-8")
        forms.extend(
            [
                raw,
                raw.lower(),
                raw.upper(),
                base64.b64encode(raw),
                raw.hex().encode("ascii"),
                json.dumps(value).encode("utf-8"),
            ]
        )
    forms.append(b"Zephyrine")
    return forms


def _assert_no_plaintext(blob: bytes) -> None:
    for form in _sentinel_forms():
        assert form not in blob, form


def test_file_store_holds_no_plaintext_and_survives_a_restart(tmp_path: Path) -> None:
    clock = _Clock()
    path = tmp_path / "vault.json"
    transport = _Transport()
    with _client(transport, _vault(clock, path=path)) as client:
        _turn(client, f"Patient {SENTINEL} called.", conversation=SENTINEL_CONVERSATION)
        token = _placeholder(transport.forwarded(0))

    blob = path.read_bytes()
    _assert_no_plaintext(blob)
    assert token.encode("ascii") in blob
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not list(tmp_path.glob(".vault.json.*"))

    reopened = _vault(clock, path=path)
    transport.reply = f"Calling {token}."
    with _client(transport, reopened) as client:
        response = _turn(client, "Who called?", conversation=SENTINEL_CONVERSATION)
    assert _content(response) == f"Calling {SENTINEL}."
    _assert_no_plaintext(path.read_bytes())


def test_file_store_drops_expired_conversations(tmp_path: Path) -> None:
    clock = _Clock()
    path = tmp_path / "vault.json"
    transport = _Transport()
    vault = _vault(clock, path=path)
    with _client(transport, vault) as client:
        _turn(client, f"Patient {SENTINEL} called.", conversation=SENTINEL_CONVERSATION)
        token = _placeholder(transport.forwarded(0))
        clock.now += TTL + 1
        transport.reply = f"Calling {token}."
        rejected = _turn(client, "Who called?", conversation=SENTINEL_CONVERSATION)

    assert _reason(rejected) == "unknown_placeholder"
    assert vault.purge_expired() == 0
    blob = path.read_bytes()
    assert token.encode("ascii") not in blob
    _assert_no_plaintext(blob)
    assert len(json.loads(blob)["conversations"]) == 1


def test_reopening_an_expired_file_store_drops_it(tmp_path: Path) -> None:
    clock = _Clock()
    path = tmp_path / "vault.json"
    vault = _vault(clock, path=path)
    scope = vault.open("conv-a")
    token = scope.placeholder("NAME", SENTINEL)
    scope.flush()
    clock.now += TTL + 1

    reopened = _vault(clock, path=path)

    assert len(reopened) == 0
    assert token not in reopened.open("conv-a").mapping()


def test_memory_store_keeps_values_sealed() -> None:
    vault = _vault()
    scope = vault.open(SENTINEL_CONVERSATION)
    token = scope.placeholder("NAME", SENTINEL)

    sealed = json.dumps(vault._document_locked()).encode("utf-8")
    _assert_no_plaintext(sealed)
    assert SENTINEL not in repr(vault) and SENTINEL not in repr(scope)
    assert SENTINEL_CONVERSATION not in repr(scope)
    assert scope.mapping() == {token: SENTINEL}
    assert vault.stats() == {"conversations": 1, "entries": 1}


def test_wrong_key_or_tampering_fails_the_integrity_check(tmp_path: Path) -> None:
    path = tmp_path / "vault.json"
    scope = _vault(path=path).open("conv-a")
    scope.placeholder("NAME", SENTINEL)
    scope.flush()

    with pytest.raises(ConversationVaultError) as wrong_key:
        _vault(path=path, key=OTHER_KEY)
    document = json.loads(path.read_text(encoding="utf-8"))
    entry = document["conversations"][0]["entries"][0]
    entry["ciphertext"] = base64.b64encode(b"x" * 8).decode("ascii")
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ConversationVaultError) as tampered:
        _vault(path=path)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConversationVaultError) as garbage:
        _vault(path=path)

    for caught in (wrong_key, tampered, garbage):
        assert caught.value.reason_code == "conversation_vault_integrity"
        assert SENTINEL not in str(caught.value)
        assert str(tmp_path) not in str(caught.value)


def test_file_store_requires_a_long_enough_key(tmp_path: Path) -> None:
    with pytest.raises(ConversationVaultError) as missing:
        ConversationVault(path=tmp_path / "vault.json")
    with pytest.raises(ConversationVaultError) as short:
        ConversationVault(key=b"short-key", path=tmp_path / "vault.json")

    assert missing.value.reason_code == "conversation_vault_key_required"
    assert short.value.reason_code == "conversation_vault_key_too_short"
    assert {missing.value.reason_code, short.value.reason_code} <= (
        CONVERSATION_VAULT_ERROR_CODES
    )


def test_conversation_keys_reveal_nothing_about_the_id() -> None:
    vault = _vault()
    key = vault.conversation_key(SENTINEL_CONVERSATION)

    assert SENTINEL_CONVERSATION not in key
    assert key == vault.conversation_key(SENTINEL_CONVERSATION)
    assert key != _vault(key=OTHER_KEY).conversation_key(SENTINEL_CONVERSATION)
    assert re.fullmatch(r"hmac-sha256:[0-9a-f]{64}", key)


def test_a_failed_vault_write_fails_the_turn_closed(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("", encoding="utf-8")
    transport = _Transport()
    vault = _vault(path=blocker / "vault.json")
    with _client(transport, vault) as client:
        response = _turn(client, f"Patient {SENTINEL} called.")

    assert response.status_code == 502
    assert _reason(response) == "conversation_vault_write_failed"
    assert transport.payloads == []
    assert SENTINEL not in response.text


# ---------------------------------------------------------------------------
# Configuration file
# ---------------------------------------------------------------------------


def _write_key(tmp_path: Path, value: bytes = KEY) -> Path:
    key_file = tmp_path / "vault.key"
    key_file.write_bytes(value + b"\n")
    key_file.chmod(0o600)
    return key_file


def _config(tmp_path: Path, table: str) -> Path:
    path = tmp_path / "proxy.toml"
    path.write_text(table, encoding="utf-8")
    return path


FILE_STORE = """
[conversation_vault]
enabled = true
ttl_seconds = 120
max_entries = 64
store = "file"
path = "state/vault.json"
key_file = "vault.key"
"""


def test_config_file_store_builds_a_persistent_vault(tmp_path: Path) -> None:
    _write_key(tmp_path)
    config = load_privacy_proxy_config(_config(tmp_path, FILE_STORE))

    vault = config.create_app_kwargs()["conversation_vault"]

    assert isinstance(vault, ConversationVault)
    assert vault.persistent is True
    assert (vault.ttl_seconds, vault.max_entries) == (120.0, 64)
    assert not (tmp_path / "state").exists(), "opening the vault writes nothing"


def test_config_memory_store_and_disabled_vault(tmp_path: Path) -> None:
    memory = load_privacy_proxy_config(
        _config(tmp_path, "[conversation_vault]\nenabled = true\n")
    )
    disabled = load_privacy_proxy_config(_config(tmp_path, ""))

    vault = memory.create_conversation_vault()
    assert vault is not None and vault.persistent is False
    assert disabled.create_conversation_vault() is None


@pytest.mark.parametrize(
    ("setup", "finding"),
    [
        ("short-key", ["/conversation_vault/key_file", "conversation_vault_key_too_short"]),
        ("missing-key", ["/conversation_vault/key_file", "secret_file_unreadable"]),
        ("tampered", ["/conversation_vault/path", "conversation_vault_integrity"]),
    ],
)  # fmt: skip
def test_config_vault_failures_are_value_free_findings(
    tmp_path: Path, setup: str, finding: list[str]
) -> None:
    if setup == "short-key":
        _write_key(tmp_path, b"too-short")
    elif setup == "tampered":
        _write_key(tmp_path)
        (tmp_path / "state").mkdir()
        (tmp_path / "state" / "vault.json").write_text(
            json.dumps({"kind": "other", "schema_version": 1}), encoding="utf-8"
        )
    config = load_privacy_proxy_config(_config(tmp_path, FILE_STORE))

    with pytest.raises(PrivacyProxyConfigError) as caught:
        config.create_app_kwargs()

    assert [[f.pointer, f.code] for f in caught.value.findings] == [finding]
    assert finding[1] in PRIVACY_PROXY_CONFIG_ERROR_CODES
    assert str(tmp_path) not in str(caught.value)
    assert KEY.decode("ascii") not in str(caught.value)


def test_proxy_check_reports_the_vault_without_warnings(tmp_path: Path) -> None:
    _write_key(tmp_path)
    config = load_privacy_proxy_config(_config(tmp_path, FILE_STORE))

    report = prepare_privacy_proxy(config).report()

    assert report["conversation_vault"] == {
        "enabled": True,
        "store": "file",
        "conversations": 0,
        "entries": 0,
    }
    assert report["warnings"] == []
    assert KEY.decode("ascii") not in json.dumps(report)

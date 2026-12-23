"""Promote and roll back route-table versions through a content-hashed pointer."""

from __future__ import annotations

import copy
import hashlib
import json
import pickle
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from openmed.compliance.audit_chain import CoreAuditSink
from openmed.core.errors import ConfigurationError
from openmed.service.model_router import (
    ROUTE_VERSION_REASON_CODES,
    TRANSITION_EVENT_TYPE,
    RouteContext,
    RoutePointer,
    RouteTable,
    RouteTableStore,
    RouteTransitionAction,
    RouteVersionError,
    canonical_table_bytes,
    version_digest,
)

ENDPOINT = "http://127.0.0.1:8081/v1/chat/completions"
CREDENTIAL_PATH = "/srv/openmed/secrets/synthetic-provider-key"

PROVIDERS = [
    {
        "provider_id": "local-summarizer",
        "api_shape": "openmed_local",
        "egress_class": "local_only",
    },
    {
        "provider_id": "loopback-chat",
        "api_shape": "openai_chat",
        "egress_class": "loopback",
        "endpoint": ENDPOINT,
        "credential_file": CREDENTIAL_PATH,
    },
]


def _document(provider: str = "local-summarizer", **route: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "route_id": "proxy-summaries",
        "surface": "proxy",
        "tasks": ["summarize"],
        "models": ["summarizer"],
        "providers": [provider],
        "data_class": "redacted_text",
    }
    values.update(route)
    return {"providers": copy.deepcopy(PROVIDERS), "routes": [values]}


TABLE_A = _document("local-summarizer")
TABLE_B = _document("loopback-chat")
TABLE_C = _document("loopback-chat", models=["*"])
INVALID_TABLE = _document("undeclared-provider")


def _context() -> RouteContext:
    return RouteContext(
        surface="proxy",
        task="summarize",
        model="summarizer",
        data_class="redacted_text",
    )


def _store(tmp_path: Path, **kwargs: Any) -> RouteTableStore:
    return RouteTableStore(tmp_path / "store", **kwargs)


def _plant(store_root: Path, document: dict[str, Any]) -> str:
    """Write a version file directly, bypassing stage validation."""

    data = canonical_table_bytes(document)
    hexdigest = hashlib.sha256(data).hexdigest()
    versions = store_root / "versions"
    versions.mkdir(parents=True, exist_ok=True)
    (versions / f"{hexdigest}.json").write_bytes(data)
    return "sha256:" + hexdigest


# -- content addressing -------------------------------------------------------


def test_stage_stores_canonical_bytes_under_their_sha256(tmp_path: Path) -> None:
    store = _store(tmp_path)

    digest = store.stage(TABLE_A)

    path = tmp_path / "store" / "versions" / f"{digest.removeprefix('sha256:')}.json"
    assert path.read_bytes() == canonical_table_bytes(TABLE_A)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest.split(":", 1)[1]
    assert digest == version_digest(TABLE_A)
    assert store.digests() == (digest,)
    assert store.pointer() == RoutePointer()
    assert store.active() is None


def test_stage_is_idempotent_and_order_insensitive_for_keys(tmp_path: Path) -> None:
    store = _store(tmp_path)
    reordered = json.loads(json.dumps(TABLE_A))
    reordered["routes"][0] = dict(reversed(list(reordered["routes"][0].items())))

    first = store.stage(TABLE_A)
    second = store.stage(reordered)

    assert first == second
    assert store.digests() == (first,)


def test_route_order_changes_the_digest() -> None:
    two_routes = _document()
    two_routes["routes"].append(
        dict(two_routes["routes"][0], route_id="second", providers=["loopback-chat"])
    )
    swapped = copy.deepcopy(two_routes)
    swapped["routes"].reverse()

    assert version_digest(two_routes) != version_digest(swapped)


def test_get_returns_a_validated_version(tmp_path: Path) -> None:
    store = _store(tmp_path)
    digest = store.stage(TABLE_B)

    version = store.get(digest)
    bare = store.get(digest.removeprefix("sha256:"))

    assert version.digest == bare.digest == digest
    assert version.table_digest == RouteTable.from_mapping(TABLE_B).digest
    assert version.table.resolve(_context()).provider_id == "loopback-chat"


def test_invalid_table_is_never_staged(tmp_path: Path) -> None:
    store = _store(tmp_path)

    with pytest.raises(RouteVersionError) as excinfo:
        store.stage(INVALID_TABLE)

    assert excinfo.value.reason_code == "invalid_route_table"
    assert excinfo.value.table_reason_code == "provider_not_declared"
    assert excinfo.value.table_pointer == "/routes/0/providers/0"
    assert store.digests() == ()


def test_schema_refusal_keeps_the_json_pointer(tmp_path: Path) -> None:
    store = _store(tmp_path)
    broken = dict(TABLE_A, providers=[dict(TABLE_A["providers"][0])])
    del broken["providers"][0]["egress_class"]

    with pytest.raises(RouteVersionError) as excinfo:
        store.stage(broken)

    assert excinfo.value.table_reason_code == "missing_field"
    assert excinfo.value.table_pointer == "/providers/0/egress_class"
    assert store.digests() == ()


@pytest.mark.parametrize(
    "document",
    [["not", "a", "mapping"], {"providers": [], "routes": [], "x": {1, 2}}],
    ids=["list", "unserializable"],
)
def test_non_json_documents_are_refused(tmp_path: Path, document: Any) -> None:
    with pytest.raises(RouteVersionError) as excinfo:
        _store(tmp_path).stage(document)

    assert excinfo.value.reason_code == "invalid_document"


@pytest.mark.parametrize(
    "digest",
    ["", "sha256:", "sha256:" + "A" * 64, "md5:" + "0" * 32, "0" * 63, 7],
    ids=["empty", "prefix-only", "upper", "md5", "short", "int"],
)
def test_malformed_digests_are_refused(tmp_path: Path, digest: Any) -> None:
    store = _store(tmp_path)
    store.stage(TABLE_A)

    with pytest.raises(RouteVersionError) as excinfo:
        store.promote(digest)

    assert excinfo.value.reason_code == "invalid_digest"
    assert store.pointer() == RoutePointer()


# -- promote and rollback -----------------------------------------------------


def test_promote_then_rollback_restores_the_previous_digest_exactly(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    digest_a = store.stage(TABLE_A)
    digest_b = store.stage(TABLE_B)

    first = store.promote(digest_a)
    second = store.promote(digest_b)
    after_promote = store.pointer()
    rolled_back = store.rollback()
    after_rollback = store.pointer()

    assert first.from_digest is None and first.to_digest == digest_a
    assert second.from_digest == digest_a and second.to_digest == digest_b
    assert after_promote == RoutePointer(
        active=digest_b, previous=digest_a, last_known_good=digest_a, sequence=2
    )
    assert rolled_back.action is RouteTransitionAction.ROLLBACK
    assert rolled_back.from_digest == digest_b
    assert rolled_back.to_digest == digest_a
    assert after_rollback.active == digest_a == after_promote.previous
    assert after_rollback == RoutePointer(
        active=digest_a, previous=digest_b, last_known_good=digest_a, sequence=3
    )
    active = store.active()
    assert active is not None and active.digest == digest_a
    assert active.table.resolve(_context()).provider_id == "local-summarizer"
    assert RouteTableStore(tmp_path / "store").active().digest == digest_a  # type: ignore[union-attr]


def test_rollback_never_returns_to_a_rolled_back_version(tmp_path: Path) -> None:
    store = _store(tmp_path)
    digest_a = store.stage(TABLE_A)
    digest_b = store.stage(TABLE_B)
    store.promote(digest_a)
    store.promote(digest_b)
    store.rollback()
    before = store.pointer()

    with pytest.raises(RouteVersionError) as excinfo:
        store.rollback()

    assert excinfo.value.reason_code == "no_rollback_target"
    assert store.pointer() == before


def test_rollback_without_history_is_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(RouteVersionError) as empty:
        store.rollback()
    store.promote(store.stage(TABLE_A))
    with pytest.raises(RouteVersionError) as single:
        store.rollback()

    assert empty.value.reason_code == single.value.reason_code == "no_rollback_target"
    assert store.pointer().sequence == 1


def test_promote_chain_tracks_previous_and_last_known_good(tmp_path: Path) -> None:
    store = _store(tmp_path)
    digest_a, digest_b, digest_c = (
        store.stage(table) for table in (TABLE_A, TABLE_B, TABLE_C)
    )

    store.promote(digest_a)
    store.promote(digest_b)
    store.promote(digest_c)
    store.rollback()
    store.promote(digest_a)

    assert store.pointer() == RoutePointer(
        active=digest_a, previous=digest_b, last_known_good=digest_b, sequence=5
    )


def test_promoting_the_active_version_is_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    digest = store.stage(TABLE_A)
    store.promote(digest)

    with pytest.raises(RouteVersionError) as excinfo:
        store.promote(digest)

    assert excinfo.value.reason_code == "already_active"
    assert store.pointer().sequence == 1


def test_promoting_an_unknown_digest_is_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)

    with pytest.raises(RouteVersionError) as excinfo:
        store.promote(version_digest(TABLE_A))

    assert excinfo.value.reason_code == "version_not_found"
    assert not (tmp_path / "store" / "pointer.json").exists()


def test_invalid_table_is_never_activated_and_the_pointer_is_unchanged(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    good = store.stage(TABLE_A)
    store.promote(good)
    before_bytes = (tmp_path / "store" / "pointer.json").read_bytes()
    planted = _plant(tmp_path / "store", INVALID_TABLE)

    with pytest.raises(RouteVersionError) as excinfo:
        store.promote(planted)

    assert excinfo.value.reason_code == "invalid_route_table"
    assert excinfo.value.table_reason_code == "provider_not_declared"
    assert (tmp_path / "store" / "pointer.json").read_bytes() == before_bytes
    assert store.active().digest == good  # type: ignore[union-attr]
    assert store.active(refresh=True).digest == good  # type: ignore[union-attr]


def test_altered_version_is_never_activated(tmp_path: Path) -> None:
    store = _store(tmp_path)
    digest_a = store.stage(TABLE_A)
    digest_b = store.stage(TABLE_B)
    store.promote(digest_a)
    path = tmp_path / "store" / "versions" / f"{digest_b.split(':', 1)[1]}.json"
    path.write_bytes(canonical_table_bytes(TABLE_C))

    with pytest.raises(RouteVersionError) as excinfo:
        store.promote(digest_b)
    with pytest.raises(RouteVersionError) as restage:
        store.stage(TABLE_B)

    assert excinfo.value.reason_code == "version_digest_mismatch"
    assert restage.value.reason_code == "version_digest_mismatch"
    assert store.pointer().active == digest_a


def test_rollback_to_an_altered_version_is_refused(tmp_path: Path) -> None:
    store = _store(tmp_path)
    digest_a = store.stage(TABLE_A)
    digest_b = store.stage(TABLE_B)
    store.promote(digest_a)
    store.promote(digest_b)
    path = tmp_path / "store" / "versions" / f"{digest_a.split(':', 1)[1]}.json"
    path.write_bytes(b"{}")
    before = store.pointer()

    with pytest.raises(RouteVersionError) as excinfo:
        store.rollback()

    assert excinfo.value.reason_code == "version_digest_mismatch"
    assert store.pointer() == before


@pytest.mark.parametrize(
    "content",
    [
        b"not json",
        b"[]",
        b'{"format": "openmed.model_router.route_pointer"}',
        json.dumps(
            dict(RoutePointer().to_dict(), sequence=-1),
        ).encode(),
        json.dumps(dict(RoutePointer().to_dict(), active="sha256:nothex")).encode(),
        json.dumps(dict(RoutePointer().to_dict(), version=2)).encode(),
    ],
    ids=["text", "list", "partial", "negative", "bad-digest", "version"],
)
def test_malformed_pointer_is_refused(tmp_path: Path, content: bytes) -> None:
    store = _store(tmp_path)
    digest = store.stage(TABLE_A)
    (tmp_path / "store" / "pointer.json").write_bytes(content)

    with pytest.raises(RouteVersionError) as excinfo:
        store.promote(digest)
    with pytest.raises(RouteVersionError) as active:
        store.active()

    assert excinfo.value.reason_code == active.value.reason_code == "invalid_pointer"
    assert (tmp_path / "store" / "pointer.json").read_bytes() == content


def test_pointer_document_round_trips(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.promote(store.stage(TABLE_A))
    document = json.loads((tmp_path / "store" / "pointer.json").read_text())

    assert document["format"] == "openmed.model_router.route_pointer"
    assert document["version"] == 1
    assert RoutePointer.from_dict(document) == store.pointer()


# -- audit --------------------------------------------------------------------


def test_each_transition_is_recorded_in_the_audit_chain(tmp_path: Path) -> None:
    sink = CoreAuditSink()
    store = _store(tmp_path, audit_sink=sink)
    digest_a = store.stage(TABLE_A)
    digest_b = store.stage(TABLE_B)

    transitions = [store.promote(digest_a), store.promote(digest_b), store.rollback()]

    assert [record.event_type for record in sink.records] == [TRANSITION_EVENT_TYPE] * 3
    assert [record.payload for record in sink.records] == [
        transition.to_safe_dict() for transition in transitions
    ]
    assert sink.records[2].payload == {
        "action": "rollback",
        "sequence": 3,
        "from_digest": digest_b,
        "to_digest": digest_a,
        "previous_digest": digest_b,
        "last_known_good_digest": digest_a,
        "table_digest": RouteTable.from_mapping(TABLE_A).digest,
    }
    assert sink.verify()
    assert len(sink.chain.entries) == 3
    rendered = json.dumps(sink.to_payload()) + json.dumps(sink.chain.to_dict())
    for secret in (ENDPOINT, "127.0.0.1", CREDENTIAL_PATH, str(tmp_path)):
        assert secret not in rendered


def test_refused_audit_blocks_the_transition(tmp_path: Path) -> None:
    class RefusingSink:
        def append(self, event_type: str, payload: Any) -> Any:
            raise OSError("disk full")

    store = _store(tmp_path, audit_sink=RefusingSink())
    digest = store.stage(TABLE_A)

    with pytest.raises(RouteVersionError) as excinfo:
        store.promote(digest)

    assert excinfo.value.reason_code == "audit_unavailable"
    assert store.pointer() == RoutePointer()
    assert store.active() is None


def test_refusals_are_not_recorded(tmp_path: Path) -> None:
    sink = CoreAuditSink()
    store = _store(tmp_path, audit_sink=sink)

    with pytest.raises(RouteVersionError):
        store.rollback()
    with pytest.raises(RouteVersionError):
        store.promote(version_digest(TABLE_A))

    assert tuple(sink.records) == ()


# -- concurrency --------------------------------------------------------------


def test_concurrent_readers_see_the_old_or_new_table_never_a_mix(
    tmp_path: Path,
) -> None:
    writer_store = _store(tmp_path)
    digest_a = writer_store.stage(TABLE_A)
    digest_b = writer_store.stage(TABLE_B)
    writer_store.promote(digest_a)
    expected = {
        digest_a: RouteTable.from_mapping(TABLE_A).digest,
        digest_b: RouteTable.from_mapping(TABLE_B).digest,
    }
    providers = {digest_a: "local-summarizer", digest_b: "loopback-chat"}
    done = threading.Event()
    start = threading.Barrier(5)
    failures: list[str] = []
    reads: list[int] = []

    def check(version: Any) -> None:
        if version is None or version.digest not in expected:
            failures.append("unknown version")
            return
        if version.table_digest != expected[version.digest]:
            failures.append("mixed version")
        if version.table.resolve(_context()).provider_id != providers[version.digest]:
            failures.append("mixed routing")

    def shared_reader() -> None:
        count = 0
        start.wait()
        while not done.is_set() or count < 50:
            check(writer_store.active())
            count += 1
            time.sleep(0)  # yield the interpreter lock to the writer
        reads.append(count)

    def disk_reader() -> None:
        reader = RouteTableStore(tmp_path / "store")
        count = 0
        start.wait()
        while not done.is_set() or count < 20:
            try:
                check(reader.active(refresh=True))
            except RouteVersionError as error:
                failures.append(error.reason_code)
            count += 1
            time.sleep(0)  # yield the interpreter lock to the writer
        reads.append(count)

    def writer() -> None:
        start.wait()
        try:
            for index in range(40):
                if index % 2 == 0:
                    writer_store.promote(digest_b)
                else:
                    writer_store.rollback()
        finally:
            done.set()

    threads = [
        threading.Thread(target=shared_reader),
        threading.Thread(target=shared_reader),
        threading.Thread(target=disk_reader),
        threading.Thread(target=disk_reader),
        threading.Thread(target=writer),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    assert len(reads) == 4 and all(count > 0 for count in reads)
    assert writer_store.pointer().sequence == 41
    assert writer_store.pointer().active == digest_a


# -- errors -------------------------------------------------------------------


def test_errors_are_value_free_and_picklable(tmp_path: Path) -> None:
    error = RouteVersionError(
        "invalid_route_table",
        table_reason_code="missing_field",
        table_pointer="/providers/1/egress_class",
    )
    unknown = RouteVersionError("something else")
    unsafe = RouteVersionError(
        "invalid_route_table",
        table_reason_code="unknown_field",
        table_pointer="/routes/0/SENTINEL key",
    )
    clone = pickle.loads(pickle.dumps(error))

    assert isinstance(error, ConfigurationError)
    assert unknown.reason_code == "store_unavailable"
    assert clone.reason_code == "invalid_route_table"
    assert clone.table_reason_code == "missing_field"
    assert clone.table_pointer == "/providers/1/egress_class"
    assert unsafe.table_pointer is None
    assert "SENTINEL" not in repr(unsafe.details)
    assert error.details == {
        "reason_code": "invalid_route_table",
        "table_reason_code": "missing_field",
        "table_pointer": "/providers/1/egress_class",
    }
    assert set(ROUTE_VERSION_REASON_CODES) >= {
        "already_active",
        "invalid_route_table",
        "no_rollback_target",
        "version_not_found",
    }
    assert str(tmp_path) not in repr(_store(tmp_path))

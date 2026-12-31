"""Backend-neutral conformance cases for the durable job metadata store."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier, RLock, Thread
from types import SimpleNamespace
from typing import Any, Collection

import pytest
from fastapi import FastAPI

from openmed.service import jobs
from openmed.service.app import _create_compatibility_gate
from openmed.service.compatibility import (
    JOB_STORE_COMPONENT,
    JOB_STORE_SCHEMA_VERSION,
    SchemaObservation,
)
from openmed.service.job_recovery import (
    EXPIRING_STATUSES,
    RetryPolicy,
    StaleLeaseError,
    classify_document_failure,
)
from openmed.service.keyed_digest import ServiceDigestKey
from openmed.service.schemas import DeidentifyJobDocument, DeidentifyJobRequest

START = datetime(2026, 4, 1, tzinfo=timezone.utc)
SCOPE = "hmac-sha256:" + "a" * 64
SENTINEL = "SYNTHETIC_JOB_STORE_SENTINEL"
SUBJECT = "hmac-sha256:" + "b" * 64


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


def _isoformat(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


class _MemoryState:
    """Shared state for independent in-memory test backend handles."""

    def __init__(self) -> None:
        self.lock = RLock()
        self.records: dict[str, dict[str, Any]] = {}
        self.receipts: list[dict[str, Any]] = []
        self.observation = SchemaObservation.absent()


class _MemoryStore:
    """Structural implementation with no local-file methods or attributes."""

    def __init__(self, state: _MemoryState, clock: Clock) -> None:
        self.state = state
        self.clock = clock
        self.ttl_seconds = 60

    def schema_observation(self) -> SchemaObservation:
        return self.state.observation

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        with self.state.lock:
            yield

    def _expired(self, record: dict[str, Any]) -> bool:
        return (
            record["status"] in EXPIRING_STATUSES
            and datetime.fromisoformat(record["expires_at"]) <= self.clock()
        )

    def cleanup_expired(self) -> None:
        with self.exclusive():
            self.state.records = {
                key: record
                for key, record in self.state.records.items()
                if not self._expired(record)
            }

    def find_idempotent(self, scope_digest: str) -> dict[str, Any] | None:
        with self.exclusive():
            for record in self.state.records.values():
                if not self._expired(record) and (
                    record.get("idempotency", {}).get("scope_digest") == scope_digest
                ):
                    return deepcopy(record)
            return None

    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        with self.exclusive():
            digest = record.get("idempotency", {}).get("scope_digest")
            if digest is not None:
                existing = self.find_idempotent(digest)
                if existing is not None:
                    raise jobs.JobStoreIdempotencyConflict(existing)
            self.cleanup_expired()
            self.state.records[record["id"]] = deepcopy(record)
            self.state.observation = SchemaObservation.at(JOB_STORE_SCHEMA_VERSION)
            return deepcopy(record)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self.exclusive():
            self.cleanup_expired()
            return deepcopy(self.state.records.get(job_id))

    def records(self) -> list[dict[str, Any]]:
        with self.exclusive():
            self.cleanup_expired()
            return deepcopy(list(self.state.records.values()))

    def decisions(self) -> list[dict[str, Any]]:
        with self.exclusive():
            return deepcopy(self.state.receipts)

    def _commit(
        self, current: dict[str, Any], candidate: dict[str, Any], changes: dict
    ) -> dict[str, Any]:
        candidate.update(deepcopy(changes))
        candidate["updated_at"] = _isoformat(self.clock())
        candidate["state_version"] = current["state_version"] + 1
        self.state.records[current["id"]] = candidate
        return deepcopy(candidate)

    def update(self, job_id: str, **changes: Any) -> dict[str, Any]:
        with self.exclusive():
            current = self.state.records[job_id]
            return self._commit(current, deepcopy(current), changes)

    def update_if(
        self,
        job_id: str,
        *,
        expected_statuses: Collection[str] | None,
        mutate: jobs.StoreMutation | None = None,
        **changes: Any,
    ) -> dict[str, Any] | None:
        with self.exclusive():
            current = self.state.records.get(job_id)
            if (
                current is None
                or current["status"] == "withdrawn"
                or (
                    expected_statuses is not None
                    and current["status"] not in expected_statuses
                )
            ):
                return None
            candidate = deepcopy(current)
            receipts = [] if mutate is None else mutate(candidate)
            if receipts is None:
                return None
            result = self._commit(current, candidate, changes)
            self.state.receipts.extend(deepcopy(list(receipts)))
            return result


@pytest.fixture
def clock() -> Clock:
    return Clock()


# New backends join the same cases by providing two independent handles to
# one isolated metadata store and the injected clock.
@pytest.fixture(params=("local-json", "memory-double"))
def handles(
    request: pytest.FixtureRequest, tmp_path: Path, clock: Clock
) -> tuple[jobs.JobStore, jobs.JobStore]:
    if request.param == "local-json":
        path = tmp_path / "jobs.json"
        return (
            jobs.LocalJobStore(path, clock=clock, ttl_seconds=60),
            jobs.LocalJobStore(path, clock=clock, ttl_seconds=60),
        )
    state = _MemoryState()
    return _MemoryStore(state, clock), _MemoryStore(state, clock)


def _record(job_id: str, *, status: str = "queued") -> dict[str, Any]:
    return {
        "id": job_id,
        "status": status,
        "state_version": 1,
        "schema_version": JOB_STORE_SCHEMA_VERSION,
        "owner_digest": None,
        "digests": {
            "mode": "omitted",
            "alg": None,
            "key_id": None,
            "reason": "digest_key_unconfigured",
        },
        "created_at": _isoformat(START),
        "updated_at": _isoformat(START),
        "expires_at": _isoformat(START + timedelta(seconds=60)),
        "label_histogram": {"SYNTHETIC": 1},
    }


def test_schema_probe_and_snapshot_isolation(handles):
    store, peer = handles
    assert isinstance(store, jobs.JobStore)
    assert isinstance(peer, jobs.JobStore)
    assert store.ttl_seconds == 60
    assert peer.schema_observation() == SchemaObservation.absent()
    assert peer.get("missing") is None
    value = _record("job-a")
    created = store.create(value)
    value["label_histogram"].clear()
    created["label_histogram"].clear()
    assert peer.schema_observation() == SchemaObservation.at(JOB_STORE_SCHEMA_VERSION)
    assert peer.get("job-a")["label_histogram"] == {"SYNTHETIC": 1}
    peer.records()[0]["label_histogram"].clear()
    assert store.records()[0]["label_histogram"] == {"SYNTHETIC": 1}


def test_atomic_idempotent_create_and_ttl_reuse(handles, clock):
    store, peer = handles
    a = _record("job-a", status="done")
    a["idempotency"] = {"scope_digest": SCOPE}
    b = {**a, "id": "job-b", "status": "queued"}
    first = store.create(a)
    assert peer.find_idempotent(SCOPE) == first
    with pytest.raises(jobs.JobStoreIdempotencyConflict) as caught:
        peer.create(b)
    assert caught.value.record == first
    caught.value.record["label_histogram"].clear()
    assert store.get("job-a") == first
    assert peer.get("job-b") is None
    assert SCOPE not in str(caught.value)
    clock.advance(60)
    assert peer.find_idempotent(SCOPE) is None
    assert peer.create(b)["id"] == "job-b"
    assert store.get("job-a") is None


def test_concurrent_idempotent_create_has_one_winner(handles):
    barrier = Barrier(2)
    results = []
    failures = []

    def create(store, record):
        try:
            barrier.wait(timeout=10)
            try:
                result = store.create(record)
                results.append(("created", result["id"]))
            except jobs.JobStoreIdempotencyConflict as conflict:
                results.append(("existing", conflict.record["id"]))
        except BaseException as exc:
            failures.append(exc)

    for_threads = []
    for store, job_id in zip(handles, ("job-a", "job-b")):
        record = _record(job_id)
        record["idempotency"] = {"scope_digest": SCOPE}
        for_threads.append(Thread(target=create, args=(store, record)))
    for thread in for_threads:
        thread.start()
    for thread in for_threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert not failures
    assert sorted(kind for kind, _ in results) == ["created", "existing"]
    assert results[0][1] == results[1][1]
    assert len(handles[0].records()) == 1


def test_version_fence_and_receipt_order(handles, clock):
    store, peer = handles
    first = store.create(_record("job-a"))
    changed = store.update("job-a", status="running")
    assert changed["state_version"] == first["state_version"] + 1

    def commit(expected, tag):
        def mutate(record):
            if record["state_version"] != expected:
                return None
            record["label_histogram"]["OTHER"] = 2
            return [{"action": tag, "context": {"count": 2}}]

        return mutate

    assert (
        peer.update_if(
            "job-a", expected_statuses=("running",), mutate=commit(1, "stale")
        )
        is None
    )
    assert store.get("job-a") == changed
    assert store.decisions() == []
    clock.advance(3)
    second = peer.update_if(
        "job-a", expected_statuses=("running",), mutate=commit(2, "first")
    )
    assert second["state_version"] == 3
    assert second["updated_at"] == _isoformat(clock())
    final = store.update_if(
        "job-a",
        expected_statuses=("running",),
        mutate=commit(3, "second"),
        status="done",
    )
    assert final["state_version"] == 4
    assert peer.get("job-a") == final
    assert [receipt["action"] for receipt in peer.decisions()] == ["first", "second"]
    peer.decisions()[0]["context"].clear()
    assert store.decisions()[0]["context"] == {"count": 2}


def test_refused_or_raised_mutation_does_not_commit(handles):
    store, peer = handles
    original = store.create(_record("job-a"))
    calls = []

    def reject(record):
        calls.append("called")
        record["label_histogram"].clear()
        return None

    assert store.update_if("missing", expected_statuses=None, mutate=reject) is None
    assert not calls
    assert (
        store.update_if("job-a", expected_statuses=("running",), mutate=reject) is None
    )
    assert not calls
    assert store.update_if("job-a", expected_statuses=None, mutate=reject) is None
    assert calls == ["called"]

    def fail(record):
        record["label_histogram"].clear()
        raise StaleLeaseError()

    with pytest.raises(StaleLeaseError):
        store.update_if("job-a", expected_statuses=None, mutate=fail)
    assert peer.get("job-a") == original
    assert peer.decisions() == []
    store.update("job-a", status="withdrawn")
    assert store.update_if("job-a", expected_statuses=None, mutate=reject) is None
    assert calls == ["called"]
    with pytest.raises(KeyError):
        store.update("missing", status="done")


def test_expiry_listing_keeps_active_jobs_and_receipts(handles, clock):
    store, peer = handles
    for state in ("queued", "running", "done", "failed", "quarantined"):
        store.create(_record(state, status=state))
    store.update_if("done", expected_statuses=("done",), mutate=lambda _: [{"n": 1}])
    clock.advance(59)
    assert len(peer.records()) == 5
    clock.advance(1)
    store.cleanup_expired()
    assert {record["id"] for record in peer.records()} == {"queued", "running"}
    assert peer.get("done") is None
    assert peer.get("quarantined") is None
    assert peer.decisions() == [{"n": 1}]


def test_exclusive_context_supports_nested_compound_operations(handles):
    store, peer = handles
    with store.exclusive():
        # Reenter at each API call. The production withdrawal participant
        # holds this context to fence selection and subsequent mutations.
        with store.exclusive():
            store.create(_record("job-a"))
            assert len(store.records()) == 1
            result = store.update_if(
                "job-a", expected_statuses=("queued",), status="withdrawn"
            )
            assert result["status"] == "withdrawn"
    assert peer.get("job-a") == result


class _ManualExecutor:
    """Record queued work without creating a nondeterministic worker."""

    def __init__(self, **_: Any) -> None:
        pass

    def submit(self, operation, item):
        return Future()

    def shutdown(self, *, wait, cancel_futures):
        pass


def test_queue_lifecycle_uses_only_the_protocol(handles, clock, monkeypatch):
    store, peer = handles
    monkeypatch.setattr(jobs, "ThreadPoolExecutor", _ManualExecutor)
    queue = jobs.DeidentifyJobQueue(
        SimpleNamespace(validate_served_model=lambda _: None),
        store=store,
        clock=clock,
        lease_seconds=10,
        retry_policy=RetryPolicy(base_delay_seconds=1),
        digests=jobs.JobDigestPolicy(
            key=ServiceDigestKey.from_secret(b"j" * 32, key_id="synthetic-job-store"),
        ),
    )
    request = DeidentifyJobRequest(
        documents=[
            DeidentifyJobDocument(id="synthetic-1", text=SENTINEL),
            DeidentifyJobDocument(id="synthetic-2", text=SENTINEL),
        ],
        subject_ref_digest=SUBJECT,
    )
    queue._deidentify_document = lambda *_: SimpleNamespace(pii_entities=[])
    try:
        submitted = queue.submit_job(request, idempotency_key="synthetic-job-key")
        again = queue.submit_job(request, idempotency_key="synthetic-job-key")
        assert submitted.created and not again.created
        job_id = submitted.record["id"]
        assert again.record["id"] == job_id

        first, record = queue._claim(job_id)
        assert first.epoch == 1
        assert queue._claim(job_id) is None
        original_expiry = record["recovery"]["lease"]["expires_at"]
        clock.advance(2)
        queue._renew_lease(job_id, first.epoch, first.execution, clock())
        renewed = peer.get(job_id)
        assert renewed["recovery"]["lease"]["expires_at"] > original_expiry
        summary = jobs._JobSummary.restore(renewed, digests=queue.digests)
        summary.processed_count = 1
        checkpoint = queue._commit_checkpoint(
            first, summary, sequence=1, error=None, output_digest="sha256:" + "c" * 64
        )
        assert (
            checkpoint["recovery"]["checkpoint"]["committed_revision"]
            == (checkpoint["state_version"])
        )
        queue._release_for_retry(first, classify_document_failure(TimeoutError()))
        released = peer.get(job_id)
        assert released["status"] == "queued"
        assert released["recovery"]["lease"] is None
        assert queue._claim(job_id) is None

        clock.advance(1)
        second, current = queue._claim(job_id)
        assert second.epoch == 2
        assert current["recovery"]["checkpoint"]["sequence"] == 1
        with pytest.raises(StaleLeaseError):
            queue._commit_checkpoint(
                first,
                summary,
                sequence=2,
                error=None,
                output_digest="sha256:" + "d" * 64,
            )
        assert peer.get(job_id) == current
        queue._process(second, current)
        terminal = peer.get(job_id)
        assert terminal["status"] == "done"
        assert terminal["processed_count"] == 2
        assert terminal["recovery"]["checkpoint"]["sequence"] == 2
        assert terminal["recovery"]["lease"] is None
        assert terminal["payloads"]["input"]["state"] == "deleted"
        assert terminal["state_version"] > current["state_version"]
        assert SENTINEL not in str(terminal)

        app = FastAPI()
        app.state.job_queue = queue
        gate = _create_compatibility_gate(app, queue.runtime)
        report = gate.report(force=True)
        assert report.components[JOB_STORE_COMPONENT].schema_version == (
            JOB_STORE_SCHEMA_VERSION
        )

        participant = jobs.ServiceJobWithdrawalParticipant(queue)
        plan = participant.plan(SUBJECT)
        assert plan.count == 1
        assert participant.apply(SUBJECT, plan) == 1
        assert participant.verify(SUBJECT)
        assert peer.get(job_id)["status"] == "withdrawn"
    finally:
        queue.shutdown()

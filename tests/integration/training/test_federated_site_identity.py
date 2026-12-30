"""Offline federated site identity lifecycle across enrolled participants.

A synthetic authority enrolls three sites and a coordinator, rounds run over
the in-memory loopback and the air-gap file transport, and every failure path
(unknown, revoked, replayed, expired, downgraded, rotated-out and offboarded
participants) must be rejected before a payload reaches update acceptance.
Keys come from fixed synthetic seeds; no network, socket or real identity is
used.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import socket
import stat
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path

import pytest

from openmed.core.errors import OpenMedError
from openmed.training.federated import identity as identity_module
from openmed.training.federated import transport as transport_module
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
    example_count_band,
)
from openmed.training.federated.identity import (
    FEDERATED_IDENTITY_ERROR_CODES,
    FederatedIdentityAuthority,
    FederatedIdentityError,
    FederatedIdentityEvent,
    FederatedIdentityLedger,
    FederatedIdentityRecord,
    FederatedIdentityRequest,
    FederatedKeyPair,
    FederatedParticipantRole,
    FederatedParticipantStatus,
    FederatedRevocationReason,
    FederatedRoundCredential,
    issue_round_credential,
    request_enrollment,
    request_renegotiation,
    request_rotation,
)
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
    FederatedProtocolProfile,
    FederatedThreat,
    FederatedTrustAssumption,
)
from openmed.training.federated.transport import (
    FEDERATED_BROADCAST_RECIPIENT,
    FEDERATED_TRANSPORT_ERROR_CODES,
    AirGapTransport,
    FederatedEnvelope,
    FederatedEnvelopeVerifier,
    FederatedTransport,
    FederatedTransportError,
    LoopbackTransport,
    seal_envelope,
)
from openmed.training.federated_schedule import FEDERATED_SCHEDULE_PHASES
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings(
        "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
    ),
]

requires_cryptography = pytest.mark.skipif(
    find_spec("cryptography") is None,
    reason='requires the cryptography package from "openmed[federated]"',
)

ROOT = Path(__file__).resolve().parents[3]
START = 1_800_000_000
DAY = 24 * 60 * 60
SITES = ("site-a", "site-b", "site-c")
PROFILE = DEFAULT_FEDERATED_PROTOCOL_PROFILE
WEAKER_PROFILE = FederatedProtocolProfile(
    protocol_version="v1",
    mechanisms=tuple(
        member
        for member in FederatedMechanism
        if member is not FederatedMechanism.GAUSSIAN_DP_NOISE
    ),
    round_phases=FEDERATED_SCHEDULE_PHASES,
    trust_assumptions=tuple(FederatedTrustAssumption),
    threats=tuple(FederatedThreat),
)
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


def _round_id(label: str) -> str:
    return "sha256:" + hashlib.sha256(f"synthetic-round/{label}".encode()).hexdigest()


ROUND_1 = _round_id("1")
ROUND_2 = _round_id("2")


def _seed(label: str) -> bytes:
    return hashlib.sha256(f"synthetic-seed/{label}".encode()).digest()


def _keys(label: str) -> FederatedKeyPair:
    return FederatedKeyPair.from_seeds(
        _seed(f"{label}/signing"), _seed(f"{label}/agreement")
    )


def _nonce(label: str) -> str:
    return hashlib.sha256(f"synthetic-nonce/{label}".encode()).hexdigest()[:32]


def _capabilities(*, noise: bool = False) -> FederatedClientCapabilities:
    limits = FederatedPrivacyLimits(
        minimum_group_size=10,
        requires_clipping=True,
        requires_dp_noise=noise,
        max_epsilon=8.0 if noise else None,
        max_delta=1e-6 if noise else None,
    )
    return FederatedClientCapabilities(
        protocol_versions=("v1",),
        mechanisms=tuple(FederatedMechanism),
        training_backends=(FederatedTrainingBackend.TORCH,),
        adapter_formats=(FederatedAdapterFormat.DENSE,),
        resource_class=FederatedResourceClass.MEDIUM,
        deterministic_kernels=True,
        example_count_band=example_count_band(2_500),
        privacy_limits=limits,
    )


CAPABILITIES = _capabilities()


class Clock:
    """Injected UTC-seconds clock that tests advance explicitly."""

    def __init__(self, now: int = START) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


@dataclass
class Participant:
    label: str
    keys: FederatedKeyPair
    enrollment_id: str
    role: FederatedParticipantRole
    ledger: FederatedIdentityLedger
    round_keys: dict[str, FederatedKeyPair] = field(default_factory=dict)
    credentials: dict[str, FederatedRoundCredential] = field(default_factory=dict)
    sequence: int = 0

    @property
    def capabilities(self) -> FederatedClientCapabilities | None:
        return CAPABILITIES if self.role is FederatedParticipantRole.SITE else None


@dataclass
class Federation:
    clock: Clock
    authority: FederatedIdentityAuthority
    coordinator: Participant
    sites: dict[str, Participant]

    def sync(self) -> None:
        """Distribute new authority records to every participant's ledger."""

        for participant in (self.coordinator, *self.sites.values()):
            for record in self.authority.ledger.records[len(participant.ledger) :]:
                participant.ledger.append(record)


def _copy_ledger(authority: FederatedIdentityAuthority) -> FederatedIdentityLedger:
    return FederatedIdentityLedger.from_json(
        authority.ledger.to_json(), authority=authority.public_keys
    )


def _enroll(
    authority: FederatedIdentityAuthority,
    label: str,
    role: FederatedParticipantRole = FederatedParticipantRole.SITE,
    *,
    profile: FederatedProtocolProfile = PROFILE,
    valid_for: int = 30 * DAY,
) -> tuple[FederatedKeyPair, str]:
    keys = _keys(label)
    capabilities = CAPABILITIES if role is FederatedParticipantRole.SITE else None
    request = request_enrollment(
        keys,
        profile=profile,
        capabilities=capabilities,
        role=role,
        nonce=_nonce(f"{label}/enroll"),
    )
    record = authority.enroll(
        request, profile=profile, capabilities=capabilities, valid_for=valid_for
    )
    return keys, record.enrollment_id


def _federation(**site_options: object) -> Federation:
    clock = Clock()
    authority = FederatedIdentityAuthority(_keys("authority"), clock=clock)
    coordinator_keys, coordinator_id = _enroll(
        authority, "coordinator", FederatedParticipantRole.COORDINATOR
    )
    enrolled = {label: _enroll(authority, label, **site_options) for label in SITES}
    coordinator = Participant(
        "coordinator",
        coordinator_keys,
        coordinator_id,
        FederatedParticipantRole.COORDINATOR,
        _copy_ledger(authority),
    )
    sites = {
        label: Participant(
            label,
            keys,
            enrollment_id,
            FederatedParticipantRole.SITE,
            _copy_ledger(authority),
        )
        for label, (keys, enrollment_id) in enrolled.items()
    }
    return Federation(clock, authority, coordinator, sites)


def _credential(
    federation: Federation,
    participant: Participant,
    round_id: str,
    *,
    profile: FederatedProtocolProfile = PROFILE,
    valid_for: int = DAY,
) -> FederatedRoundCredential:
    round_keys, credential = issue_round_credential(
        participant.keys,
        enrollment_id=participant.enrollment_id,
        round_id=round_id,
        profile=profile,
        capabilities=participant.capabilities,
        role=participant.role,
        issued_at=federation.clock(),
        valid_for=valid_for,
        round_keys=_keys(
            f"{participant.label}/{round_id}/{len(participant.round_keys)}"
        ),
    )
    participant.round_keys[round_id] = round_keys
    participant.credentials[round_id] = credential
    return credential


@dataclass
class Round:
    round_id: str
    coordinator_verifier: FederatedEnvelopeVerifier
    site_verifiers: dict[str, FederatedEnvelopeVerifier]
    accepted_updates: dict[str, bytes] = field(default_factory=dict)

    def accept_update(self, message: bytes) -> None:
        """The coordinator's update acceptance: only verified updates land."""

        accepted = self.coordinator_verifier.accept(message)
        assert accepted.message_type == "masked_update"
        self.accepted_updates[accepted.sender] = accepted.payload


def _round(federation: Federation, round_id: str = ROUND_1) -> Round:
    coordinator = federation.coordinator
    coordinator_credential = _credential(federation, coordinator, round_id)
    coordinator_verifier = FederatedEnvelopeVerifier(
        ledger=coordinator.ledger,
        round_id=round_id,
        profile=PROFILE,
        local_pseudonym=coordinator_credential.pseudonym,
        clock=federation.clock,
    )
    site_verifiers = {}
    for label, site in federation.sites.items():
        credential = _credential(federation, site, round_id)
        coordinator_verifier.admit(credential)
        verifier = FederatedEnvelopeVerifier(
            ledger=site.ledger,
            round_id=round_id,
            profile=PROFILE,
            local_pseudonym=credential.pseudonym,
            clock=federation.clock,
        )
        verifier.admit(coordinator_credential)
        site_verifiers[label] = verifier
    return Round(round_id, coordinator_verifier, site_verifiers)


def _seal(
    federation: Federation,
    sender: Participant,
    round_id: str,
    *,
    recipient: str | None = None,
    payload: bytes = b"\x01\x02\x03",
    message_type: str = "masked_update",
    valid_for: int = 600,
    sequence: int | None = None,
    issued_at: int | None = None,
) -> FederatedEnvelope:
    if recipient is None:
        recipient = federation.coordinator.credentials[round_id].pseudonym
    if sequence is None:
        sequence = sender.sequence
        sender.sequence += 1
    return seal_envelope(
        sender.round_keys[round_id],
        sender.credentials[round_id],
        recipient=recipient,
        message_type=message_type,
        payload=payload,
        sequence=sequence,
        issued_at=federation.clock() if issued_at is None else issued_at,
        valid_for=valid_for,
        nonce=_nonce(f"{sender.label}/{round_id}/{sequence}/{payload.hex()}"),
    )


def _resign(
    envelope: FederatedEnvelope, keys: FederatedKeyPair, **changes: object
) -> bytes:
    """Re-sign a modified envelope with a legitimate round key."""

    fields = {
        name: getattr(envelope, name)
        for name in envelope.__dataclass_fields__
        if name != "signature"
    }
    fields.update(changes)
    unsigned = FederatedEnvelope(signature="0" * 128, **fields)
    signature = keys.sign(transport_module._ENVELOPE_DOMAIN, unsigned.signed_body())
    return FederatedEnvelope(signature=signature, **fields).to_bytes()


def _secret_values(federation: Federation) -> list[str]:
    values = []
    for participant in (federation.coordinator, *federation.sites.values()):
        for keys in (participant.keys, *participant.round_keys.values()):
            if not keys.destroyed:
                values.extend(seed.hex() for seed in keys.export_seeds())
    return values


def _reject(
    code: str, action: Callable[[], object], *, values: tuple[str, ...] = ()
) -> FederatedIdentityError:
    with pytest.raises(FederatedIdentityError) as caught:
        action()
    error = caught.value
    assert error.code == code
    assert error.code in FEDERATED_TRANSPORT_ERROR_CODES
    message = str(error)
    for value in (*values, *_MARKERS):
        assert value not in message
    return error


@requires_cryptography
def test_enrolled_participants_exchange_mutually_authenticated_messages() -> None:
    federation = _federation()
    round_1 = _round(federation)
    coordinator = federation.coordinator

    for site in federation.sites.values():
        site_end, coordinator_end = LoopbackTransport.pair()
        assert isinstance(site_end, FederatedTransport)
        site_end.send(_seal(federation, site, ROUND_1).to_bytes())
        message = coordinator_end.receive()
        assert message is not None and coordinator_end.receive() is None
        round_1.accept_update(message)

    pseudonyms = {
        site.credentials[ROUND_1].pseudonym for site in federation.sites.values()
    }
    assert set(round_1.accepted_updates) == pseudonyms
    assert set(round_1.coordinator_verifier.participants) == pseudonyms
    for site in federation.sites.values():
        pseudonym = site.credentials[ROUND_1].pseudonym
        assert pseudonym.startswith("rp-")
        assert site.enrollment_id[4:] not in pseudonym
        assert round_1.coordinator_verifier.role_of(pseudonym) is (
            FederatedParticipantRole.SITE
        )

    broadcast = _seal(
        federation,
        coordinator,
        ROUND_1,
        recipient=FEDERATED_BROADCAST_RECIPIENT,
        message_type="round_open",
        payload=b"",
    ).to_bytes()
    for verifier in round_1.site_verifiers.values():
        accepted = verifier.accept(broadcast)
        assert accepted.sender_role is FederatedParticipantRole.COORDINATOR
        assert accepted.payload == b""
        assert "payload=" not in repr(accepted)

    round_2 = _round(federation, ROUND_2)
    for site in federation.sites.values():
        assert (
            site.credentials[ROUND_1].pseudonym != site.credentials[ROUND_2].pseudonym
        )
    assert not set(round_2.coordinator_verifier.participants) & pseudonyms


@requires_cryptography
def test_unknown_participants_fail_before_update_acceptance() -> None:
    federation = _federation()
    round_1 = _round(federation)
    site_a = federation.sites["site-a"]

    outsider_keys = _keys("outsider")
    _, forged = issue_round_credential(
        outsider_keys,
        enrollment_id=site_a.enrollment_id,
        round_id=ROUND_1,
        profile=PROFILE,
        capabilities=CAPABILITIES,
        issued_at=START,
        valid_for=DAY,
        round_keys=_keys("outsider/round"),
    )
    _reject("unknown_participant", lambda: round_1.coordinator_verifier.admit(forged))

    impersonation = FederatedRoundCredential.from_dict(
        {**forged.to_dict(), "site_key_id": site_a.keys.public_keys.key_id}
    )
    _reject(
        "invalid_signature",
        lambda: round_1.coordinator_verifier.admit(impersonation),
    )

    outsider = Participant(
        "outsider",
        outsider_keys,
        site_a.enrollment_id,
        FederatedParticipantRole.SITE,
        site_a.ledger,
        round_keys={ROUND_1: _keys("outsider/round")},
        credentials={ROUND_1: forged},
    )
    unadmitted = _seal(federation, outsider, ROUND_1).to_bytes()
    _reject("unknown_participant", lambda: round_1.accept_update(unadmitted))

    genuine = _seal(federation, site_a, ROUND_1)
    tampered = FederatedEnvelope(
        **{
            **{name: getattr(genuine, name) for name in genuine.__dataclass_fields__},
            "payload": b"\xff\x02\x03",
        }
    ).to_bytes()
    _reject("payload_digest_mismatch", lambda: round_1.accept_update(tampered))
    wire = genuine.to_bytes()
    _reject(
        "invalid_envelope",
        lambda: round_1.accept_update(
            wire.replace(b'{"expires_at"', b'{ "expires_at"')
        ),
    )
    stolen = _resign(genuine, _keys("outsider/round"))
    _reject("invalid_signature", lambda: round_1.accept_update(stolen))
    assert round_1.accepted_updates == {}

    round_1.accept_update(wire)
    assert list(round_1.accepted_updates) == [site_a.credentials[ROUND_1].pseudonym]


@requires_cryptography
def test_copied_round_keys_cannot_block_or_claim_another_site() -> None:
    federation = _federation()
    coordinator = federation.coordinator
    coordinator_credential = _credential(federation, coordinator, ROUND_1)
    verifier = FederatedEnvelopeVerifier(
        ledger=coordinator.ledger,
        round_id=ROUND_1,
        profile=PROFILE,
        local_pseudonym=coordinator_credential.pseudonym,
        clock=federation.clock,
    )
    site_a, site_b = federation.sites["site-a"], federation.sites["site-b"]
    genuine = _credential(federation, site_a, ROUND_1)

    # Site B binds site A's public round keys to its own enrolled key and
    # reaches the verifier first.
    fields = {
        name: getattr(genuine, name)
        for name in genuine.__dataclass_fields__
        if name != "signature"
    }
    fields.update(
        enrollment_id=site_b.enrollment_id,
        site_key_id=site_b.keys.public_keys.key_id,
    )
    unsigned = FederatedRoundCredential(signature="0" * 128, **fields)
    copied = FederatedRoundCredential(
        signature=site_b.keys.sign(
            identity_module._CREDENTIAL_DOMAIN, unsigned.signed_body()
        ),
        **fields,
    )
    assert copied.pseudonym != genuine.pseudonym

    copied_pseudonym = verifier.admit(copied)
    assert verifier.admit(genuine) == genuine.pseudonym
    accepted = verifier.accept(_seal(federation, site_a, ROUND_1).to_bytes())
    assert accepted.sender == genuine.pseudonym != copied_pseudonym


@requires_cryptography
def test_revoked_participant_fails_mid_round_and_in_later_rounds() -> None:
    federation = _federation()
    round_1 = _round(federation)
    site_b = federation.sites["site-b"]

    round_1.accept_update(_seal(federation, site_b, ROUND_1).to_bytes())
    federation.authority.revoke(
        site_b.enrollment_id, reason=FederatedRevocationReason.KEY_COMPROMISE
    )
    pending = _seal(federation, site_b, ROUND_1, payload=b"\x09").to_bytes()
    # Until the coordinator receives the revocation record it cannot know.
    federation.sync()
    round_1.accepted_updates.clear()
    _reject("revoked_participant", lambda: round_1.accept_update(pending))
    assert round_1.accepted_updates == {}

    state = federation.coordinator.ledger.participant(site_b.enrollment_id)
    assert state.status is FederatedParticipantStatus.REVOKED
    assert state.public_keys is None
    assert state.retired_key_ids == (site_b.keys.public_keys.key_id,)

    late = _credential(federation, site_b, ROUND_2)
    verifier = FederatedEnvelopeVerifier(
        ledger=federation.coordinator.ledger,
        round_id=ROUND_2,
        profile=PROFILE,
        local_pseudonym=_credential(
            federation, federation.coordinator, ROUND_2
        ).pseudonym,
        clock=federation.clock,
    )
    _reject("revoked_participant", lambda: verifier.admit(late))
    _reject(
        "participant_terminated",
        lambda: federation.authority.renegotiate(
            request_renegotiation(
                site_b.keys,
                enrollment_id=site_b.enrollment_id,
                profile=PROFILE,
                capabilities=CAPABILITIES,
                nonce=_nonce("site-b/renegotiate"),
            ),
            profile=PROFILE,
            capabilities=CAPABILITIES,
            valid_for=DAY,
        ),
    )
    _reject(
        "participant_terminated",
        lambda: federation.authority.offboard(site_b.enrollment_id),
    )


@requires_cryptography
def test_replayed_messages_and_records_fail() -> None:
    federation = _federation()
    round_1 = _round(federation)
    site_c = federation.sites["site-c"]

    first = _seal(federation, site_c, ROUND_1, sequence=1).to_bytes()
    second = _seal(federation, site_c, ROUND_1, sequence=0, payload=b"\x07").to_bytes()
    round_1.accept_update(first)
    round_1.accept_update(second)  # reordered delivery is accepted
    _reject("replayed_message", lambda: round_1.accept_update(first))
    same_sequence = _seal(federation, site_c, ROUND_1, sequence=1, payload=b"\x08")
    _reject("replayed_message", lambda: round_1.accept_update(same_sequence.to_bytes()))

    round_2 = _round(federation, ROUND_2)
    _reject("wrong_round", lambda: round_2.accept_update(first))

    credential = site_c.credentials[ROUND_1]
    assert round_1.coordinator_verifier.admit(credential) == credential.pseudonym
    _reject(
        "duplicate_round_credential",
        lambda: round_1.coordinator_verifier.admit(
            _credential(federation, site_c, ROUND_1)
        ),
    )

    ledger = federation.coordinator.ledger
    _reject("out_of_order_record", lambda: ledger.append(ledger.records[-1]))
    renegotiation = request_renegotiation(
        site_c.keys,
        enrollment_id=site_c.enrollment_id,
        profile=PROFILE,
        capabilities=CAPABILITIES,
        nonce=_nonce("site-c/renegotiate"),
    )
    federation.authority.renegotiate(
        renegotiation, profile=PROFILE, capabilities=CAPABILITIES, valid_for=DAY
    )
    _reject(
        "replayed_request",
        lambda: federation.authority.renegotiate(
            renegotiation, profile=PROFILE, capabilities=CAPABILITIES, valid_for=DAY
        ),
    )
    request = request_enrollment(
        _keys("site-c"), profile=PROFILE, capabilities=CAPABILITIES, nonce=_nonce("x")
    )
    _reject(
        "key_reuse",
        lambda: federation.authority.enroll(
            request, profile=PROFILE, capabilities=CAPABILITIES, valid_for=DAY
        ),
    )


@requires_cryptography
def test_expired_messages_credentials_and_enrollments_fail() -> None:
    federation = _federation()
    round_1 = _round(federation)
    site_a = federation.sites["site-a"]
    site_b = federation.sites["site-b"]

    stale = _seal(federation, site_a, ROUND_1, valid_for=60).to_bytes()
    future = _seal(federation, site_a, ROUND_1, issued_at=START + 3_600).to_bytes()
    _reject("message_not_yet_valid", lambda: round_1.accept_update(future))
    federation.clock.now = START + 60 + 61
    _reject("expired_message", lambda: round_1.accept_update(stale))

    federation.clock.now = START + DAY + 61
    late = _seal(federation, site_b, ROUND_1).to_bytes()
    _reject("expired_credential", lambda: round_1.accept_update(late))
    assert round_1.accepted_updates == {}

    short = _federation(valid_for=DAY)
    short_round = _round(short)
    short.clock.now = START + DAY + 1
    message = _seal(short, short.sites["site-a"], ROUND_1).to_bytes()
    _reject("expired_enrollment", lambda: short_round.accept_update(message))
    _reject(
        "expired_enrollment",
        lambda: short.authority.rotate(
            request_rotation(
                short.sites["site-a"].keys,
                _keys("site-a/next"),
                enrollment_id=short.sites["site-a"].enrollment_id,
                nonce=_nonce("site-a/rotate"),
            ),
            valid_for=DAY,
        ),
    )


@requires_cryptography
def test_downgrade_attempts_fail() -> None:
    federation = _federation()
    round_1 = _round(federation)
    site_a = federation.sites["site-a"]
    assert WEAKER_PROFILE.digest != PROFILE.digest

    downgraded = _credential(federation, site_a, ROUND_1, profile=WEAKER_PROFILE)
    _reject("downgrade_attempt", lambda: round_1.coordinator_verifier.admit(downgraded))

    site_b = federation.sites["site-b"]
    genuine = _seal(federation, site_b, ROUND_1)
    round_keys = site_b.round_keys[ROUND_1]
    weaker = _resign(genuine, round_keys, protocol_profile_digest=WEAKER_PROFILE.digest)
    _reject("downgrade_attempt", lambda: round_1.accept_update(weaker))
    unsupported = _resign(genuine, round_keys, protocol_version="v0")
    _reject("unsupported_protocol_version", lambda: round_1.accept_update(unsupported))
    assert round_1.accepted_updates == {}

    weak = _federation(profile=WEAKER_PROFILE)
    weak_round_coordinator = _credential(weak, weak.coordinator, ROUND_1)
    verifier = FederatedEnvelopeVerifier(
        ledger=weak.coordinator.ledger,
        round_id=ROUND_1,
        profile=PROFILE,
        local_pseudonym=weak_round_coordinator.pseudonym,
        clock=weak.clock,
    )
    weak_site = weak.sites["site-a"]
    _reject(
        "profile_not_enrolled",
        lambda: verifier.admit(_credential(weak, weak_site, ROUND_1)),
    )
    weak.authority.renegotiate(
        request_renegotiation(
            weak_site.keys,
            enrollment_id=weak_site.enrollment_id,
            profile=PROFILE,
            capabilities=CAPABILITIES,
            nonce=_nonce("weak/renegotiate"),
        ),
        profile=PROFILE,
        capabilities=CAPABILITIES,
        valid_for=DAY,
    )
    weak.sync()
    verifier.admit(_credential(weak, weak_site, ROUND_1))

    noisy = _capabilities(noise=True)
    _reject(
        "profile_not_supported",
        lambda: request_enrollment(
            _keys("noisy"), profile=WEAKER_PROFILE, capabilities=noisy
        ),
    )
    honest = request_enrollment(
        _keys("swap"), profile=PROFILE, capabilities=CAPABILITIES, nonce=_nonce("swap")
    )
    _reject(
        "capabilities_mismatch",
        lambda: federation.authority.enroll(
            honest, profile=PROFILE, capabilities=noisy, valid_for=DAY
        ),
    )
    _reject(
        "profile_mismatch",
        lambda: federation.authority.enroll(
            honest, profile=WEAKER_PROFILE, capabilities=CAPABILITIES, valid_for=DAY
        ),
    )


@requires_cryptography
def test_rotation_preserves_audit_evidence_without_reusable_credentials() -> None:
    federation = _federation()
    round_1 = _round(federation)
    site_a = federation.sites["site-a"]
    old_keys = site_a.keys
    old_key_id = old_keys.public_keys.key_id
    pre_rotation = _seal(federation, site_a, ROUND_1).to_bytes()

    replacement = _keys("site-a/rotated")
    unsigned = FederatedIdentityRequest(
        event=FederatedIdentityEvent.ROTATE,
        role=FederatedParticipantRole.SITE,
        enrollment_id=site_a.enrollment_id,
        public_keys=replacement.public_keys,
        previous_key_id=old_key_id,
        capabilities_digest=None,
        protocol_profile_digest=None,
        nonce=_nonce("site-a/hijack"),
        signatures=("0" * 128, "0" * 128),
    )
    signature = replacement.sign(
        identity_module._REQUEST_DOMAIN, unsigned.signed_body()
    )
    forged = FederatedIdentityRequest.from_dict(
        {**unsigned.to_dict(), "signatures": [signature, signature]}
    )
    _reject(
        "invalid_signature",
        lambda: federation.authority.rotate(forged, valid_for=DAY),
    )
    request = request_rotation(
        old_keys,
        replacement,
        enrollment_id=site_a.enrollment_id,
        nonce=_nonce("site-a/rotate"),
    )
    federation.authority.rotate(request, valid_for=30 * DAY)
    old_keys.destroy()
    site_a.keys = replacement
    federation.sync()

    _reject("key_destroyed", lambda: old_keys.export_seeds())
    _reject(
        "key_destroyed",
        lambda: request_renegotiation(
            old_keys,
            enrollment_id=site_a.enrollment_id,
            profile=PROFILE,
            capabilities=CAPABILITIES,
        ),
    )
    _reject("retired_key", lambda: round_1.accept_update(pre_rotation))

    stale_credential = FederatedRoundCredential.from_json(
        site_a.credentials[ROUND_1].to_json()
    )
    round_2 = _round(federation, ROUND_2)
    _reject("wrong_round", lambda: round_2.coordinator_verifier.admit(stale_credential))
    round_2.accept_update(_seal(federation, site_a, ROUND_2).to_bytes())

    _reject(
        "key_reuse",
        lambda: federation.authority.enroll(
            request_enrollment(
                _keys("site-a"), profile=PROFILE, capabilities=CAPABILITIES
            ),
            profile=PROFILE,
            capabilities=CAPABILITIES,
            valid_for=DAY,
        ),
    )
    _reject(
        "replayed_request", lambda: federation.authority.rotate(request, valid_for=DAY)
    )

    audit = federation.authority.ledger.to_json()
    replayed = FederatedIdentityLedger.from_json(
        audit, authority=federation.authority.public_keys
    )
    assert replayed.to_json() == audit
    state = replayed.participant(site_a.enrollment_id)
    assert state.retired_key_ids == (old_key_id,)
    assert state.public_keys == replacement.public_keys
    events = [record.event.value for record in replayed.records]
    assert events.count("rotate") == 1
    assert replayed.public_keys_for(old_key_id)[0] == site_a.enrollment_id
    for secret in _secret_values(federation):
        assert secret not in audit
    assert _seed("site-a/signing").hex() not in audit


@requires_cryptography
def test_ledger_rejects_tampered_or_foreign_records() -> None:
    federation = _federation()
    authority = federation.authority
    records = [record.to_dict() for record in authority.ledger.records]

    tampered = copy.deepcopy(records)
    tampered[1]["not_after"] += DAY
    payload = json.dumps(
        {
            "schema_version": "openmed.training.federated.identity_ledger.v1",
            "authority": authority.public_keys.to_dict(),
            "records": tampered,
        }
    )
    _reject(
        "invalid_signature",
        lambda: FederatedIdentityLedger.from_json(
            payload, authority=authority.public_keys
        ),
    )

    swapped = copy.deepcopy(records)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    _reject(
        "out_of_order_record",
        lambda: FederatedIdentityLedger(
            authority.public_keys,
            (FederatedIdentityRecord.from_dict(item) for item in swapped),
        ),
    )

    rogue = FederatedIdentityAuthority(_keys("rogue-authority"), clock=federation.clock)
    _enroll(rogue, "rogue-site")
    _reject(
        "invalid_ledger",
        lambda: FederatedIdentityLedger.from_json(
            rogue.ledger.to_json(), authority=authority.public_keys
        ),
    )
    foreign = FederatedIdentityLedger(rogue.public_keys)
    _reject(
        "out_of_order_record",
        lambda: foreign.append(authority.ledger.records[0]),
    )
    assert len(foreign) == 0


@requires_cryptography
def test_offboarding_preserves_audit_evidence_without_reusable_credentials() -> None:
    federation = _federation()
    round_1 = _round(federation)
    site_c = federation.sites["site-c"]
    pending = _seal(federation, site_c, ROUND_1).to_bytes()

    record = federation.authority.offboard(site_c.enrollment_id)
    assert record.reason is None and record.request is None
    site_c.keys.destroy()
    for round_keys in site_c.round_keys.values():
        round_keys.destroy()
    federation.sync()

    _reject("offboarded_participant", lambda: round_1.accept_update(pending))
    _reject(
        "key_destroyed",
        lambda: _seal(federation, site_c, ROUND_1, payload=b"\x05"),
    )
    _reject(
        "key_reuse",
        lambda: federation.authority.enroll(
            request_enrollment(
                _keys("site-c"), profile=PROFILE, capabilities=CAPABILITIES
            ),
            profile=PROFILE,
            capabilities=CAPABILITIES,
            valid_for=DAY,
        ),
    )
    state = federation.coordinator.ledger.participant(site_c.enrollment_id)
    assert state.status is FederatedParticipantStatus.OFFBOARDED
    assert state.public_keys is None
    assert state.retired_key_ids == (_keys("site-c").public_keys.key_id,)
    audit = federation.coordinator.ledger.to_json()
    assert (
        FederatedIdentityLedger.from_json(
            audit, authority=federation.authority.public_keys
        ).records[-1]
        == record
    )
    assert _seed("site-c/signing").hex() not in audit


@requires_cryptography
def test_networked_and_air_gapped_modes_produce_equivalent_records(
    tmp_path: Path,
) -> None:
    def run(deliver: Callable[[bytes], bytes]) -> tuple[list[bytes], list[object], str]:
        federation = _federation()
        ledger_wire = deliver(federation.authority.ledger.to_json().encode("ascii"))
        round_1 = _round(federation)
        coordinator_copy = FederatedIdentityLedger.from_json(
            ledger_wire.decode("ascii"), authority=federation.authority.public_keys
        )
        wires, accepted = [], []
        for site in federation.sites.values():
            credential = deliver(site.credentials[ROUND_1].to_json().encode("ascii"))
            assert (
                FederatedRoundCredential.from_json(credential.decode("ascii"))
                == (site.credentials[ROUND_1])
            )
            wire = deliver(_seal(federation, site, ROUND_1).to_bytes())
            wires.append(wire)
            accepted.append(round_1.coordinator_verifier.accept(wire))
        return wires, accepted, coordinator_copy.to_json()

    def loopback(message: bytes) -> bytes:
        sender, receiver = LoopbackTransport.pair()
        sender.send(message)
        received = receiver.receive()
        assert received is not None
        return received

    site_media, coordinator_media = tmp_path / "site-out", tmp_path / "coord-in"
    site_media.mkdir()
    coordinator_media.mkdir()
    site_end = AirGapTransport(outbox=site_media, inbox=tmp_path)
    assert isinstance(site_end, FederatedTransport)

    def air_gap(message: bytes) -> bytes:
        site_end.send(message)
        for path in sorted(site_media.iterdir()):
            if not (coordinator_media / path.name).exists():
                (coordinator_media / path.name).write_bytes(path.read_bytes())
        coordinator_end = AirGapTransport(outbox=tmp_path, inbox=coordinator_media)
        received = None
        while (candidate := coordinator_end.receive()) is not None:
            received = candidate
        assert received is not None
        return received

    networked = run(loopback)
    air_gapped = run(air_gap)
    assert networked == air_gapped
    files = sorted(site_media.iterdir())
    assert [path.name[:12] for path in files] == [f"{index:012d}" for index in range(7)]
    if os.name == "posix":
        assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in files)
    assert not any(path.name.startswith(".") for path in files)

    with pytest.raises(FederatedTransportError) as missing:
        AirGapTransport(outbox=tmp_path / "absent", inbox=tmp_path)
    assert missing.value.code == "transport_unavailable"
    assert str(tmp_path) not in str(missing.value)


@requires_cryptography
def test_sites_authenticate_the_coordinator_too() -> None:
    federation = _federation()
    round_1 = _round(federation)
    site_a, site_b = federation.sites["site-a"], federation.sites["site-b"]
    site_a_verifier = round_1.site_verifiers["site-a"]

    _reject(
        "unknown_participant",
        lambda: site_a_verifier.accept(
            _seal(
                federation,
                site_b,
                ROUND_1,
                recipient=site_a.credentials[ROUND_1].pseudonym,
            ).to_bytes()
        ),
    )
    site_a_verifier.admit(site_b.credentials[ROUND_1])
    site_broadcast = _seal(
        federation, site_b, ROUND_1, recipient=FEDERATED_BROADCAST_RECIPIENT
    ).to_bytes()
    _reject("unauthorized_broadcast", lambda: site_a_verifier.accept(site_broadcast))

    misaddressed = _seal(
        federation,
        federation.coordinator,
        ROUND_1,
        recipient=site_b.credentials[ROUND_1].pseudonym,
        message_type="round_open",
    ).to_bytes()
    _reject("wrong_recipient", lambda: site_a_verifier.accept(misaddressed))

    impostor_keys, impostor_id = _enroll(federation.authority, "impostor")
    impostor = Participant(
        "impostor",
        impostor_keys,
        impostor_id,
        FederatedParticipantRole.SITE,
        federation.coordinator.ledger,
    )
    federation.sync()
    claimed = _credential(federation, impostor, ROUND_1)
    as_coordinator = FederatedRoundCredential.from_dict(
        {**claimed.to_dict(), "role": "coordinator", "capabilities_digest": None}
    )
    _reject("invalid_signature", lambda: site_a_verifier.admit(as_coordinator))


@requires_cryptography
def test_rejections_and_records_are_value_free() -> None:
    federation = _federation()
    round_1 = _round(federation)
    site_a = federation.sites["site-a"]
    identifying = (
        site_a.enrollment_id,
        site_a.credentials[ROUND_1].pseudonym,
        site_a.keys.public_keys.signing_key,
        ROUND_1,
        *_secret_values(federation),
    )

    request = request_enrollment(
        _keys("probe"), profile=PROFILE, capabilities=CAPABILITIES, nonce=_nonce("p")
    )
    credential = site_a.credentials[ROUND_1].to_dict()
    envelope = json.loads(_seal(federation, site_a, ROUND_1).to_bytes())
    for case in FORBIDDEN_FIELD_CASES:
        _reject(
            "invalid_request",
            lambda: FederatedIdentityRequest.from_dict(
                {**request.to_dict(), case.field: case.value}
            ),
            values=identifying,
        )
        _reject(
            "invalid_credential",
            lambda: FederatedRoundCredential.from_dict(
                {**credential, case.field: case.value}
            ),
            values=identifying,
        )
        record = federation.authority.ledger.records[0].to_dict()
        _reject(
            "invalid_record",
            lambda: FederatedIdentityRecord.from_dict(
                {**record, case.field: case.value}
            ),
            values=identifying,
        )
        wire = json.dumps(
            {**envelope, case.field: case.value}, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
        _reject(
            "invalid_envelope",
            lambda: round_1.coordinator_verifier.accept(wire),
            values=identifying,
        )

    duplicated = request.to_json().replace("{", '{"nonce": "0", ', 1)
    _reject("invalid_json", lambda: FederatedIdentityRequest.from_json(duplicated))
    fractional = copy.deepcopy(credential)
    fractional["issued_at"] = 1.5
    _reject(
        "invalid_json",
        lambda: FederatedRoundCredential.from_json(json.dumps(fractional)),
    )

    for value in (
        site_a.keys,
        site_a.round_keys[ROUND_1],
        federation.authority.ledger,
        site_a.credentials[ROUND_1],
    ):
        text = repr(value) + str(value)
        for secret in _secret_values(federation):
            assert secret not in text
    with pytest.raises(TypeError):
        pickle.dumps(site_a.keys)
    with pytest.raises(TypeError):
        copy.deepcopy(site_a.keys)
    assert FEDERATED_IDENTITY_ERROR_CODES <= FEDERATED_TRANSPORT_ERROR_CODES


@requires_cryptography
def test_key_agreement_is_symmetric_and_bound_to_its_use() -> None:
    first, second, third = _keys("agree-1"), _keys("agree-2"), _keys("agree-3")
    shared = first.agree(second.public_keys, info=b"round/channel")
    assert shared == second.agree(first.public_keys, info=b"round/channel")
    assert len(shared) == 32
    assert shared != first.agree(second.public_keys, info=b"round/other")
    assert shared != first.agree(third.public_keys, info=b"round/channel")
    _reject("invalid_request", lambda: first.agree(second.public_keys, info=b""))


@requires_cryptography
def test_identity_lifecycle_opens_no_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    federation = _federation()
    round_1 = _round(federation)
    for site in federation.sites.values():
        round_1.accept_update(_seal(federation, site, ROUND_1).to_bytes())
    assert len(round_1.accepted_updates) == len(SITES)


def test_errors_are_rooted_value_errors_that_pickle_with_their_code() -> None:
    for kind in (FederatedIdentityError, FederatedTransportError):
        error = kind("replayed_message", "envelope was already accepted")
        assert isinstance(error, ValueError)
        assert isinstance(error, OpenMedError)
        restored = pickle.loads(pickle.dumps(error))
        assert type(restored) is kind
        assert restored.code == "replayed_message"
        assert str(restored) == str(error)
    assert issubclass(FederatedTransportError, FederatedIdentityError)


def test_identity_modules_import_without_cryptography_and_fail_closed() -> None:
    script = """
import importlib.abc
import sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'cryptography':
            raise ImportError('blocked for the test')

sys.meta_path.insert(0, Block())
import openmed.training.federated.identity as identity
import openmed.training.federated.transport as transport
assert 'cryptography' not in sys.modules
try:
    identity.FederatedKeyPair.generate()
except identity.FederatedIdentityError as error:
    print(error.code)
    print(error)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
        env={**os.environ, "PYTHONWARNINGS": "ignore"},
    )
    code, message = result.stdout.strip().splitlines()
    assert code == "cryptography_unavailable"
    assert "openmed[federated]" in message

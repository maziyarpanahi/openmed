"""Experimental catalog schemas for the private-learning wire records.

Every payload below is produced by the record's own module, and every check
runs the module's strict parser next to the JSON Schema, so the schema and the
parser agree on the canonical form and on the negative controls.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import subprocess
import sys
import warnings
from collections.abc import Callable
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry

from openmed.training import private_training_schemas as catalog
from openmed.training.federated.aggregate_commitment import (
    AggregateCommitment,
    AggregateExclusionReceipt,
    AggregateInclusionReceipt,
    MerkleLeafProof,
)
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
)
from openmed.training.federated.dropout_recovery import (
    EncryptedShare,
    RecoveryRoster,
    RecoveryShareReveal,
    ShareKeyAdvertisement,
)
from openmed.training.federated.fixed_point import FixedPointCodec
from openmed.training.federated.identity import (
    FEDERATED_IDENTITY_LEDGER_SCHEMA_VERSION,
    FEDERATED_IDENTITY_RECORD_SCHEMA_VERSION,
    FEDERATED_IDENTITY_REQUEST_SCHEMA_VERSION,
    FEDERATED_ROUND_CREDENTIAL_SCHEMA_VERSION,
    FederatedIdentityLedger,
    FederatedIdentityRecord,
    FederatedIdentityRequest,
    FederatedPublicKeys,
    FederatedRoundCredential,
)
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
    FederatedProtocolProfile,
)
from openmed.training.federated.secure_shares import (
    MaskedUpdate,
    MaskingKeyAdvertisement,
    MaskingRoster,
    SecureAggregationParameters,
    SelfMaskReveal,
    UnmaskRequest,
)
from openmed.training.federated.transport import (
    FEDERATED_ENVELOPE_SCHEMA_VERSION,
    FederatedEnvelope,
)
from openmed.training.federated_holdout_split import (
    HoldoutPatientCountBand,
    SiteHoldoutEvidence,
)
from openmed.training.federated_label_coverage import (
    FederatedLabelCoverageDeclaration,
    FederatedTextForm,
)
from openmed.training.federated_update_metadata import FederatedParameterMetadata
from openmed.training.private_training_schemas import (
    EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS,
    PRIVATE_TRAINING_SCHEMA_REGISTRATIONS,
    PrivateTrainingSchemaError,
    build_schema,
    render_schema,
)
from openmed.utils.stability import OpenMedExperimentalWarning


def _digest(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("ascii")).hexdigest()


def _hex(label: str, length: int) -> str:
    text = hashlib.sha512(label.encode("ascii")).hexdigest()
    return (text * (1 + length // len(text)))[:length]


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


_PARAMETERS = SecureAggregationParameters(
    round_id=_digest("round"),
    modulus_bits=32,
    vector_length=4,
    threshold=2,
    max_participants=3,
)
_KEYS = FederatedPublicKeys(_hex("signing", 64), _hex("agreement", 64))
_AUTHORITY = FederatedPublicKeys(_hex("authority-signing", 64), _hex("authority", 64))
# Shamir shares are field elements below 2**521 - 1, so the leading hex
# digits are zero.
_SHARE = "0000" + _hex("share", 128)


def _leaf(label: str) -> MerkleLeafProof:
    return MerkleLeafProof(
        index=0,
        key=_hex(f"{label}-key", 64),
        update_digest=_digest(f"{label}-update"),
        path=(_hex(f"{label}-sibling", 64),),
    )


def _request() -> dict[str, Any]:
    return {
        "schema_version": FEDERATED_IDENTITY_REQUEST_SCHEMA_VERSION,
        "event": "enroll",
        "role": "site",
        "enrollment_id": None,
        "public_keys": _KEYS.to_dict(),
        "previous_key_id": None,
        "capabilities_digest": _digest("capabilities"),
        "protocol_profile_digest": _digest("profile"),
        "nonce": _hex("nonce", 32),
        "signatures": [_hex("request-signature", 128)],
    }


def _record() -> dict[str, Any]:
    return {
        "schema_version": FEDERATED_IDENTITY_RECORD_SCHEMA_VERSION,
        "sequence": 0,
        "previous_digest": _digest("genesis"),
        "event": "enroll",
        "enrollment_id": "enr-" + _hex("enrollment", 32),
        "role": "site",
        "request": _request(),
        "reason": None,
        "issued_at": 1_000,
        "not_after": 2_000,
        "authority_key_id": _AUTHORITY.key_id,
        "signature": _hex("record-signature", 128),
    }


def _credential() -> dict[str, Any]:
    return {
        "schema_version": FEDERATED_ROUND_CREDENTIAL_SCHEMA_VERSION,
        "round_id": _digest("round"),
        "enrollment_id": "enr-" + _hex("enrollment", 32),
        "role": "site",
        "site_key_id": _KEYS.key_id,
        "round_keys": FederatedPublicKeys(
            _hex("round-signing", 64), _hex("round-agreement", 64)
        ).to_dict(),
        "protocol_version": "v1",
        "protocol_profile_digest": _digest("profile"),
        "capabilities_digest": _digest("capabilities"),
        "issued_at": 1_000,
        "not_after": 2_000,
        "signature": _hex("credential-signature", 128),
    }


def _envelope() -> dict[str, Any]:
    return {
        "schema_version": FEDERATED_ENVELOPE_SCHEMA_VERSION,
        "protocol_version": "v1",
        "protocol_profile_digest": _digest("profile"),
        "round_id": _digest("round"),
        "sender": "rp-" + _hex("sender", 32),
        "recipient": "broadcast",
        "message_type": "masked_update",
        "sequence": 3,
        "nonce": _hex("envelope-nonce", 32),
        "issued_at": 1_000,
        "expires_at": 2_000,
        "payload_digest": _digest("payload"),
        "payload": "c3ludGhldGlj",
        "signature": _hex("envelope-signature", 128),
    }


def _ledger() -> dict[str, Any]:
    return {
        "schema_version": FEDERATED_IDENTITY_LEDGER_SCHEMA_VERSION,
        "authority": _AUTHORITY.to_dict(),
        "records": [],
    }


# Each entry: a payload in the record's canonical form, and the module's own
# strict parser, returning the parsed record's canonical form again.
_RECORDS: dict[
    str, tuple[Callable[[], dict[str, Any]], Callable[[dict[str, Any]], Any]]
] = {
    "federated_client_capabilities": (
        lambda: FederatedClientCapabilities(
            protocol_versions=("v1",),
            mechanisms=tuple(FederatedMechanism),
            training_backends=(FederatedTrainingBackend.TORCH,),
            adapter_formats=(FederatedAdapterFormat.DENSE,),
            resource_class=FederatedResourceClass.MEDIUM,
            deterministic_kernels=True,
            example_count_band=FederatedExampleCountBand.FROM_1000_TO_9999,
            privacy_limits=FederatedPrivacyLimits(
                minimum_group_size=10,
                requires_clipping=True,
                requires_dp_noise=True,
                max_epsilon=8.0,
                max_delta=1e-6,
            ),
        ).to_dict(),
        lambda payload: FederatedClientCapabilities.from_dict(payload).to_dict(),
    ),
    "federated_protocol_profile": (
        DEFAULT_FEDERATED_PROTOCOL_PROFILE.to_dict,
        lambda payload: FederatedProtocolProfile.from_dict(payload).to_dict(),
    ),
    "federated_secure_aggregation_parameters": (
        _PARAMETERS.to_dict,
        lambda payload: SecureAggregationParameters.from_dict(payload).to_dict(),
    ),
    "federated_masking_key_advertisement": (
        lambda: MaskingKeyAdvertisement(
            parameters_digest=_PARAMETERS.digest,
            participant_id="site-a",
            masking_key=_hex("masking-a", 64),
        ).to_dict(),
        lambda payload: MaskingKeyAdvertisement.from_json(
            json.dumps(payload)
        ).to_dict(),
    ),
    "federated_masking_roster": (
        lambda: MaskingRoster(
            parameters_digest=_PARAMETERS.digest,
            participants=("site-a", "site-b"),
            masking_keys=(_hex("masking-a", 64), _hex("masking-b", 64)),
        ).to_dict(),
        lambda payload: MaskingRoster.from_json(json.dumps(payload)).to_dict(),
    ),
    "federated_masked_update": (
        lambda: MaskedUpdate(
            parameters_digest=_PARAMETERS.digest,
            roster_digest=_digest("roster"),
            participant_id="site-a",
            self_mask_commitment=_digest("commitment"),
            modulus_bits=32,
            values=(1, 2, 3, 4),
        ).to_dict(),
        lambda payload: json.loads(
            MaskedUpdate.from_bytes(
                _canonical(payload), parameters=_PARAMETERS
            ).to_bytes()
        ),
    ),
    "federated_unmask_request": (
        lambda: UnmaskRequest(
            parameters_digest=_PARAMETERS.digest,
            roster_digest=_digest("roster"),
            survivors=("site-a", "site-b"),
            dropped=("site-c",),
        ).to_dict(),
        lambda payload: UnmaskRequest.from_json(json.dumps(payload)).to_dict(),
    ),
    "federated_self_mask_reveal": (
        lambda: SelfMaskReveal(
            request_digest=_digest("request"),
            participant_id="site-a",
            self_mask_seed=_hex("seed", 64),
        ).to_dict(),
        lambda payload: SelfMaskReveal.from_json(json.dumps(payload)).to_dict(),
    ),
    "federated_share_key_advertisement": (
        lambda: ShareKeyAdvertisement(
            parameters_digest=_PARAMETERS.digest,
            participant_id="site-a",
            share_key=_hex("share-a", 64),
        ).to_dict(),
        lambda payload: ShareKeyAdvertisement.from_json(json.dumps(payload)).to_dict(),
    ),
    "federated_recovery_roster": (
        lambda: RecoveryRoster(
            parameters_digest=_PARAMETERS.digest,
            participants=("site-a", "site-b"),
            masking_keys=(_hex("masking-a", 64), _hex("masking-b", 64)),
            share_keys=(_hex("share-a", 64), _hex("share-b", 64)),
        ).to_dict(),
        lambda payload: RecoveryRoster.from_json(json.dumps(payload)).to_dict(),
    ),
    "federated_encrypted_share": (
        lambda: EncryptedShare(
            parameters_digest=_PARAMETERS.digest,
            roster_digest=_digest("roster"),
            sender="site-a",
            recipient="site-b",
            ciphertext="c3ludGhldGlj",
        ).to_dict(),
        lambda payload: EncryptedShare.from_json(json.dumps(payload)).to_dict(),
    ),
    "federated_recovery_share_reveal": (
        lambda: RecoveryShareReveal(
            request_digest=_digest("request"),
            participant_id="site-a",
            self_mask_shares=(("site-a", _SHARE), ("site-b", _SHARE)),
            masking_shares=(("site-c", _SHARE),),
        ).to_dict(),
        lambda payload: RecoveryShareReveal.from_json(json.dumps(payload)).to_dict(),
    ),
    "federated_aggregate_commitment": (
        lambda: AggregateCommitment(
            parameters_digest=_PARAMETERS.digest,
            roster_digest=_digest("roster"),
            aggregate_digest=_digest("aggregate"),
            roster_size=3,
            accepted_count=2,
            merkle_root=_digest("root"),
        ).to_dict(),
        lambda payload: AggregateCommitment.from_json(json.dumps(payload)).to_dict(),
    ),
    "federated_aggregate_inclusion_receipt": (
        lambda: AggregateInclusionReceipt(
            commitment_digest=_digest("commitment"), leaf=_leaf("included")
        ).to_dict(),
        lambda payload: AggregateInclusionReceipt.from_json(
            json.dumps(payload)
        ).to_dict(),
    ),
    "federated_aggregate_exclusion_receipt": (
        lambda: AggregateExclusionReceipt(
            commitment_digest=_digest("commitment"),
            key=_hex("excluded-key", 64),
            left=_leaf("left"),
            right=None,
        ).to_dict(),
        lambda payload: AggregateExclusionReceipt.from_json(
            json.dumps(payload)
        ).to_dict(),
    ),
    "federated_fixed_point_codec": (
        lambda: FixedPointCodec.for_parameters(
            _PARAMETERS,
            layout=(FederatedParameterMetadata("adapter.delta", (4,), "float32"),),
            fractional_bits=8,
            coordinate_bound=1.0,
            clipping_norm=1.0,
        ).to_dict(),
        lambda payload: FixedPointCodec.from_dict(payload).to_dict(),
    ),
    "federated_identity_request": (
        _request,
        lambda payload: FederatedIdentityRequest.from_dict(payload).to_dict(),
    ),
    "federated_identity_record": (
        _record,
        lambda payload: FederatedIdentityRecord.from_dict(payload).to_dict(),
    ),
    "federated_identity_ledger": (
        _ledger,
        lambda payload: FederatedIdentityLedger.from_json(
            json.dumps(payload), authority=_AUTHORITY
        ).to_dict(),
    ),
    "federated_round_credential": (
        _credential,
        lambda payload: FederatedRoundCredential.from_dict(payload).to_dict(),
    ),
    "federated_envelope": (
        _envelope,
        lambda payload: json.loads(
            FederatedEnvelope.from_bytes(_canonical(payload)).to_bytes()
        ),
    ),
    "federated_label_coverage_declaration": (
        lambda: FederatedLabelCoverageDeclaration(
            labels=("AGE", "ACCOUNT_NUMBER"),
            guideline_digest=_digest("guideline"),
            text_form=FederatedTextForm.SURROGATE,
        ).to_dict(),
        lambda payload: FederatedLabelCoverageDeclaration.from_dict(payload).to_dict(),
    ),
    "federated_holdout_evidence": (
        lambda: SiteHoldoutEvidence(
            commitment_digest=_digest("holdout"),
            holdout_patient_count_band=HoldoutPatientCountBand.HUNDREDS,
            train_patient_count_band=HoldoutPatientCountBand.THOUSANDS,
        ).to_dict(),
        lambda payload: SiteHoldoutEvidence.from_dict(payload).to_dict(),
    ),
}

# The module constant each builder binds its top-level field set to.
_FIELD_SETS: dict[str, tuple[str, str]] = {
    "federated_client_capabilities": (
        "openmed.training.federated.capabilities",
        "_FIELDS",
    ),
    "federated_protocol_profile": ("openmed.training.federated.protocol", "_FIELDS"),
    "federated_secure_aggregation_parameters": (
        "openmed.training.federated.secure_shares",
        "_PARAMETER_FIELDS",
    ),
    "federated_masking_key_advertisement": (
        "openmed.training.federated.secure_shares",
        "_ADVERTISEMENT_FIELDS",
    ),
    "federated_masking_roster": (
        "openmed.training.federated.secure_shares",
        "_ROSTER_FIELDS",
    ),
    "federated_masked_update": (
        "openmed.training.federated.secure_shares",
        "_UPDATE_FIELDS",
    ),
    "federated_unmask_request": (
        "openmed.training.federated.secure_shares",
        "_REQUEST_FIELDS",
    ),
    "federated_self_mask_reveal": (
        "openmed.training.federated.secure_shares",
        "_REVEAL_FIELDS",
    ),
    "federated_share_key_advertisement": (
        "openmed.training.federated.dropout_recovery",
        "_ADVERTISEMENT_FIELDS",
    ),
    "federated_recovery_roster": (
        "openmed.training.federated.dropout_recovery",
        "_ROSTER_FIELDS",
    ),
    "federated_encrypted_share": (
        "openmed.training.federated.dropout_recovery",
        "_ENCRYPTED_FIELDS",
    ),
    "federated_recovery_share_reveal": (
        "openmed.training.federated.dropout_recovery",
        "_REVEAL_FIELDS",
    ),
    "federated_aggregate_commitment": (
        "openmed.training.federated.aggregate_commitment",
        "_COMMITMENT_FIELDS",
    ),
    "federated_aggregate_inclusion_receipt": (
        "openmed.training.federated.aggregate_commitment",
        "_INCLUSION_FIELDS",
    ),
    "federated_aggregate_exclusion_receipt": (
        "openmed.training.federated.aggregate_commitment",
        "_EXCLUSION_FIELDS",
    ),
    "federated_fixed_point_codec": (
        "openmed.training.federated.fixed_point",
        "_CODEC_FIELDS",
    ),
    "federated_identity_request": (
        "openmed.training.federated.identity",
        "_REQUEST_FIELDS",
    ),
    "federated_identity_record": (
        "openmed.training.federated.identity",
        "_RECORD_FIELDS",
    ),
    "federated_identity_ledger": (
        "openmed.training.private_training_schemas",
        "_IDENTITY_LEDGER_FIELDS",
    ),
    "federated_round_credential": (
        "openmed.training.federated.identity",
        "_CREDENTIAL_FIELDS",
    ),
    "federated_envelope": ("openmed.training.federated.transport", "_FIELDS"),
    "federated_label_coverage_declaration": (
        "openmed.training.federated_label_coverage",
        "_DECLARATION_FIELDS",
    ),
    "federated_holdout_evidence": (
        "openmed.training.federated_holdout_split",
        "_EVIDENCE_KEYS",
    ),
}

_KINDS = sorted(_RECORDS)


def _refuse(uri: str) -> Any:
    raise LookupError("external schema resolution is disabled")


def _schema_errors(kind: str, payload: Any) -> list[Any]:
    validator = Draft202012Validator(
        build_schema(kind),
        registry=Registry(retrieve=_refuse),
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )
    return list(validator.iter_errors(payload))


def _parse(kind: str, payload: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        return _RECORDS[kind][1](payload)


def _payload(kind: str) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        return _RECORDS[kind][0]()


def test_every_wire_record_is_cataloged_as_experimental() -> None:
    assert set(_RECORDS) == set(_FIELD_SETS)
    assert set(_RECORDS) <= set(EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS)
    for kind in _KINDS:
        registration = PRIVATE_TRAINING_SCHEMA_REGISTRATIONS[kind]
        schema = build_schema(kind)
        assert registration.stability == "experimental"
        assert schema["$id"] == registration.schema_id
        assert (
            schema["$id"]
            == f"urn:openmed:training:{kind}:{registration.declared_version}"
        )
        assert schema["properties"]["schema_version"]["const"] == (
            registration.declared_version
        )
        assert "Experimental" in schema["$comment"]


@pytest.mark.parametrize("kind", _KINDS)
def test_module_payloads_validate_and_round_trip_through_the_parser(
    kind: str,
) -> None:
    payload = _payload(kind)

    Draft202012Validator.check_schema(build_schema(kind))
    assert _schema_errors(kind, payload) == []
    assert _parse(kind, payload) == payload


@pytest.mark.parametrize("kind", _KINDS)
def test_unknown_fields_are_rejected_by_the_schema_and_the_parser(kind: str) -> None:
    payload = {**_payload(kind), "opaque_extension": "placeholder"}

    assert _schema_errors(kind, payload)
    with pytest.raises(ValueError) as error:
        _parse(kind, payload)
    assert "placeholder" not in str(error.value)


@pytest.mark.parametrize("kind", _KINDS)
def test_other_schema_versions_are_rejected_by_the_schema_and_the_parser(
    kind: str,
) -> None:
    payload = _payload(kind)
    payload["schema_version"] = re.sub(r"\.v1\Z", ".v9", payload["schema_version"])

    assert _schema_errors(kind, payload)
    with pytest.raises(ValueError):
        _parse(kind, payload)


@pytest.mark.parametrize("kind", _KINDS)
def test_missing_fields_are_rejected_by_the_schema_and_the_parser(kind: str) -> None:
    payload = _payload(kind)
    field = sorted(name for name in payload if name != "schema_version")[0]
    del payload[field]

    assert _schema_errors(kind, payload)
    with pytest.raises(ValueError):
        _parse(kind, payload)


@pytest.mark.parametrize(
    ("kind", "field", "value"),
    [
        ("federated_client_capabilities", "resource_class", "placeholder"),
        ("federated_protocol_profile", "round_phases", ["enrollment"]),
        ("federated_secure_aggregation_parameters", "modulus_bits", 20),
        ("federated_masking_key_advertisement", "masking_key", "A" * 64),
        ("federated_masking_roster", "participants", ["site-a", "site-a"]),
        ("federated_masked_update", "values", "not base64"),
        ("federated_unmask_request", "survivors", []),
        ("federated_self_mask_reveal", "self_mask_seed", "0" * 63),
        ("federated_share_key_advertisement", "participant_id", "Site A"),
        ("federated_recovery_roster", "share_keys", []),
        ("federated_encrypted_share", "ciphertext", ""),
        ("federated_recovery_share_reveal", "masking_shares", [["site-c"]]),
        ("federated_aggregate_commitment", "roster_size", 0),
        ("federated_aggregate_inclusion_receipt", "leaf", None),
        ("federated_aggregate_exclusion_receipt", "key", "sha256:" + "0" * 64),
        ("federated_fixed_point_codec", "signed_encoding", "sign_magnitude"),
        ("federated_identity_request", "event", "revoke"),
        ("federated_identity_record", "reason", "placeholder"),
        ("federated_identity_ledger", "records", {}),
        ("federated_round_credential", "protocol_version", ""),
        ("federated_envelope", "recipient", "site-a"),
        ("federated_label_coverage_declaration", "labels", ["placeholder"]),
        ("federated_holdout_evidence", "train_patient_count_band", "42"),
    ],
)
def test_malformed_values_are_rejected_by_the_schema_and_the_parser(
    kind: str, field: str, value: Any
) -> None:
    payload = {**_payload(kind), field: value}

    assert _schema_errors(kind, payload)
    with pytest.raises((ValueError, TypeError)):
        _parse(kind, payload)


@pytest.mark.parametrize("kind", _KINDS)
def test_builders_refuse_a_drifted_field_set(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name, attribute = _FIELD_SETS[kind]
    module = importlib.import_module(module_name)
    fields = getattr(module, attribute)
    assert set(build_schema(kind)["required"]) == set(fields)

    monkeypatch.setattr(module, attribute, frozenset({*fields, "drifted_field"}))

    with pytest.raises(PrivateTrainingSchemaError) as error:
        build_schema(kind)
    assert "drifted" in str(error.value)


def test_module_patterns_are_anchored_for_json_schema() -> None:
    assert catalog._pattern(re.compile(r"v[1-9][0-9]{0,3}\Z")) == (
        r"^v[1-9][0-9]{0,3}(?![\s\S])"
    )
    for drifted in (r"[a-z]+", r"^[a-z]+\Z", r"[a-z]\Z|[0-9]\Z"):
        with pytest.raises(PrivateTrainingSchemaError):
            catalog._pattern(re.compile(drifted))


def test_patterns_reject_a_trailing_newline() -> None:
    payload = _payload("federated_masking_key_advertisement")
    payload["masking_key"] += "\n"

    assert _schema_errors("federated_masking_key_advertisement", payload)
    with pytest.raises(ValueError):
        _parse("federated_masking_key_advertisement", payload)


@pytest.mark.parametrize("kind", _KINDS)
def test_wire_schemas_render_byte_stably(kind: str) -> None:
    first = build_schema(kind)
    first["properties"].clear()

    assert build_schema(kind)["properties"]
    assert render_schema(kind) == render_schema(kind)
    assert json.loads(render_schema(kind)) == build_schema(kind)


def test_building_the_stable_catalog_imports_no_wire_record_module() -> None:
    script = (
        "import sys\n"
        "import openmed.training.private_training_schemas as catalog\n"
        "catalog.render_private_training_schemas()\n"
        "print(sorted(name for name in sys.modules if name.startswith("
        "('openmed.training.federated.', 'openmed.training.federated_label', "
        "'openmed.training.federated_holdout'))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"

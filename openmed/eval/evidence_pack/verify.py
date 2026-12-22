"""Offline authentication and release-readiness checks for capability evidence."""

from __future__ import annotations

import hmac
import json
from dataclasses import dataclass
from datetime import datetime, timedelta

from openmed.compliance.corrective_action import CorrectiveActionLedger
from openmed.compliance.evidence_freshness import (
    EvidenceFreshnessPolicy,
    EvidenceRecord,
    evaluate_evidence_freshness,
)
from openmed.core.intended_use import RegulatoryTier, load_intended_use_registry
from openmed.eval.evidence_pack import EvidencePackError, ValidationEvidencePack
from openmed.eval.evidence_pack.lanes import CLINICAL_CREDENTIALED, required_lanes
from openmed.eval.journey_release import (
    _canonical_json,
    _reject_duplicate_keys,
    _release_hmac,
)


@dataclass(frozen=True)
class EvidenceVerification:
    """Offline verdict containing only controlled reason codes."""

    exit_code: int
    reasons: tuple[str, ...]
    corrective_action_ids: tuple[str, ...] = ()


def _envelope(pack: ValidationEvidencePack, key_id: str, algorithm: str) -> dict:
    return {"algorithm": algorithm, "key_id": key_id, "payload_digest": pack.digest()}


def sign_evidence_pack(
    pack: ValidationEvidencePack,
    *,
    key_id: str,
    key: bytes,
    algorithm: str = "HMAC-SHA256",
) -> ValidationEvidencePack:
    """Sign the canonical digest envelope with a local HMAC key or Ed25519 seed.

    Args:
        pack: The validated pack; any existing signature is replaced.
        key_id: Controlled identifier of the reviewer's key.
        key: Secret HMAC key bytes, or the raw 32-byte Ed25519 seed, held
            locally by the signer.
        algorithm: ``"HMAC-SHA256"`` (default) or ``"Ed25519"``.

    Returns:
        A new pack whose signature binds ``key_id``, the algorithm and the
        payload digest.
    """
    envelope = _envelope(pack, key_id, algorithm)
    if algorithm == "HMAC-SHA256":
        value = _release_hmac(key, envelope)
    elif algorithm == "Ed25519":
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                Ed25519PrivateKey,
            )
        except ImportError:
            raise EvidencePackError("ed25519_unavailable") from None
        if not isinstance(key, bytes) or len(key) != 32:
            raise EvidencePackError("invalid_key_configuration")
        value = (
            Ed25519PrivateKey.from_private_bytes(key)
            .sign(_canonical_json(envelope).encode("utf-8"))
            .hex()
        )
    else:
        raise EvidencePackError("unsupported_signature_algorithm")
    return ValidationEvidencePack(
        {**pack.signing_payload(), "signature": {**envelope, "value": value}}
    )


def verify_evidence_pack(
    raw: str | bytes,
    *,
    key_id: str,
    key: bytes | None = None,
    public_key: bytes | None = None,
    as_of: datetime,
    max_age: timedelta,
    corrective_action_ledger: str | bytes | None = None,
    profile: str = "capability",
) -> EvidenceVerification:
    """Verify JSON against the caller's trusted key, clock and freshness limit.

    Args:
        raw: The pack's JSON text or bytes.
        key_id: Identifier the signature must name.
        key: Trusted local HMAC key, at least 32 bytes.
        as_of: Timezone-aware evaluation instant.
        max_age: Maximum age of the pack's ``generated_at`` at ``as_of``.

    Returns:
        Exit code 0 for ready, 1 for failed checks or 2 for invalid input, with
        sorted controlled reason codes and never any pack content.
    """
    try:
        pack = ValidationEvidencePack.from_json(raw)
    except EvidencePackError as exc:
        return EvidenceVerification(2, (str(exc),))

    if not key_id or not (
        (public_key is None and isinstance(key, bytes) and len(key) >= 32)
        or (key is None and isinstance(public_key, bytes) and len(public_key) == 32)
    ):
        return EvidenceVerification(2, ("invalid_key_configuration",))
    data = pack.to_dict()
    try:
        policy = EvidenceFreshnessPolicy("v1", {"pack": max_age})
        record = EvidenceRecord("pack", "pack", data["generated_at"], "v1")
        freshness = evaluate_evidence_freshness([record], policy, as_of=as_of)
    except (ValueError, TypeError, OverflowError):
        return EvidenceVerification(2, ("invalid_freshness_policy",))

    reasons = set(freshness.reason_counts)
    signature = data["signature"]
    if signature is None:
        reasons.add("unsigned_pack")
    else:
        algorithm = "Ed25519" if public_key is not None else "HMAC-SHA256"
        expected = _envelope(pack, key_id, algorithm)
        if signature["payload_digest"] != expected["payload_digest"]:
            reasons.add("digest_mismatch")
        if signature["algorithm"] != algorithm or signature["key_id"] != key_id:
            reasons.add("signature_mismatch")
        elif public_key is not None:
            from openmed.core.portable_bundle import (
                PortableBundleError,
                _ed25519_verify,
            )

            try:
                valid = _ed25519_verify(
                    public_key,
                    bytes.fromhex(signature["value"]),
                    _canonical_json(expected).encode("utf-8"),
                )
            except PortableBundleError:
                return EvidenceVerification(2, ("ed25519_unavailable",))
            if not valid:
                reasons.add("signature_mismatch")
            wire = raw if isinstance(raw, bytes) else raw.encode("utf-8")
            if wire != pack.to_json().encode("utf-8"):
                reasons.add("noncanonical_signed_pack")
        elif not hmac.compare_digest(signature["value"], _release_hmac(key, expected)):
            reasons.add("signature_mismatch")

    code = data["capability"]
    declaration = load_intended_use_registry().declarations.get(code)
    if declaration is None:
        reasons.add("unknown_capability")
    else:
        if declaration.digest() != data["intended_use_digest"]:
            reasons.add("intended_use_mismatch")
        tier = RegulatoryTier(data["regulatory_tier"])
        if not declaration.regulatory_tier.obligations <= tier.obligations:
            reasons.add("tier_mismatch")
        actual = {lane["id"]: lane for lane in data["lanes"]}
        if profile == "journey" and code == "journey" and "journey_release" in data:
            from openmed.eval.journey_release import (
                journey_metric_blockers,
                journey_release_profile,
            )

            expected_lanes = journey_release_profile()
            if set(actual) != set(expected_lanes):
                reasons.add("journey_lane_set_mismatch")
            detail = data["journey_release"]
            reasons.update(detail["blocking_codes"])
            inputs = {i["id"]: i for i in data["frozen_inputs"]}
            if (
                inputs.get("release_manifest", {}).get("digest")
                != detail["manifest_digest"]
            ):
                reasons.add("journey_manifest_mismatch")
            for name, metrics in expected_lanes.items():
                lane = actual.get(name)
                if lane is None:
                    continue
                if inputs.get(name, {}).get("digest") != lane["report_digest"]:
                    reasons.add("journey_report_mismatch")
                if set(metrics) <= lane["metrics"].keys():
                    reasons.update(
                        f"{name}:{reason}"
                        for reason in journey_metric_blockers(name, lane["metrics"])
                    )
        else:
            try:
                expected_lanes = required_lanes(code, tier=tier)
            except EvidencePackError as exc:
                # A registered capability without a trusted lane table cannot
                # be ready, and later lane checks would only repeat the lookup.
                reasons.add(str(exc))
                return EvidenceVerification(1, tuple(sorted(reasons)))
            if profile != "capability" or "journey_release" in data:
                reasons.add("evidence_profile_mismatch")
        for name, metrics in expected_lanes.items():
            lane = actual.get(name)
            if lane is None or not lane["mandatory"]:
                reasons.add("missing_required_lane")
            elif not set(metrics) <= lane["metrics"].keys():
                reasons.add("missing_required_metric")
        if "credentialed_corpus_measured" in data["claims"]:
            expected_lane, expected_metrics = CLINICAL_CREDENTIALED.get(
                code, (None, ())
            )
            measured = actual.get(expected_lane)
            if not (
                measured
                and measured["state"] == "success"
                and measured["report_digest"]
                and "credentialed_corpus_measured" in measured["claims"]
                and all(
                    0 <= measured["metrics"].get(m, -1) <= 1 for m in expected_metrics
                )
                and any(
                    ref["id"] == expected_lane
                    and ref["origin"] == "credentialed"
                    and ref["digest"] == measured["report_digest"]
                    for ref in data["frozen_inputs"]
                )
            ):
                reasons.add("credentialed_lane_required")
        if code == "clinical.temporal_relations" and (
            temporal := actual.get("temporal_tlinks")
        ):
            from openmed.eval.metrics import TEMPORAL_AWARENESS_F1_FLOOR

            if not (
                TEMPORAL_AWARENESS_F1_FLOOR
                <= temporal["metrics"].get("awareness_f1", -1)
                <= 1
                and temporal["metrics"].get("closure_violations") == 0
            ):
                reasons.add("temporal_readiness_floor")
        if code == "structured_release" and (
            lane := actual.get("membership_inference")
        ):
            metrics = lane["metrics"]
            if not (
                0
                <= metrics.get("membership_inference_rate", -1)
                <= metrics.get("max_inference_rate", -1)
                <= 1
                and all(
                    type(metrics.get(k)) is int and metrics[k] > 0
                    for k in ("release_count", "candidate_count")
                )
                and lane["report_digest"]
                and any(
                    item["id"] == "membership_inference"
                    and item["origin"] == "aggregate"
                    and item["digest"] == lane["report_digest"]
                    for item in data["frozen_inputs"]
                )
            ):
                reasons.add("invalid_membership_evidence")
        if "human_factors" in expected_lanes:
            sources = {
                item["id"]
                for item in data["frozen_inputs"]
                if item["origin"] == "aggregate"
            }
            if not {"use_error_snapshot", "reviewer_disagreement"} <= sources:
                reasons.add("missing_human_factors_sources")
    if pack.lane_blockers():
        reasons.add("incomplete_lane")
    blocking_ids = ()
    if corrective_action_ledger is not None:
        try:
            ledger = CorrectiveActionLedger.from_dict(
                json.loads(
                    corrective_action_ledger, object_pairs_hook=_reject_duplicate_keys
                )
            )
        except (ValueError, TypeError, RecursionError, OverflowError):
            return EvidenceVerification(2, ("invalid_corrective_action_ledger",))
        blocking_ids = tuple(
            record.record_id
            for record in ledger.records()
            if record.state != "closed"
            and record.severity in {"high", "critical"}
            and code in record.capabilities
            and data["version"] in record.versions
        )
        if blocking_ids:
            reasons.add("open_corrective_action")
    return EvidenceVerification(
        int(bool(reasons)), tuple(sorted(reasons)), blocking_ids
    )

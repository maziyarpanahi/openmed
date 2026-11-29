"""Private-learning release gate: one signed packet per release candidate.

The gate turns the private-learning definition of done of one release into a
signed, offline-verifiable evidence packet. Each release has a closed,
versioned catalog of items:

``v3.3``
    The original definition of done (#3852). It has no GA-only items, so its
    tag and GA decisions are always equal.
``v4.2``
    The experimental release (#5306). Items that shipped in v3.2 are dropped,
    the three outside-party gates (sealed evaluation at independent sites, the
    reviewed protocol profile and the pre-registered DP utility study) are
    GA-only, and the exit gates block the tag.

Every packet reports two decisions:

``tag_decision``
    ``READY`` when every item that is not GA-only passed, including the exit
    gates, and the manifest has no release-level failure.
``ga_decision``
    ``READY`` only when the tag is ready *and* every GA-only item passed.

``stability_label`` stays ``experimental`` while any GA-only item is open or
failed. GA-only items appear in every packet with their evidence status: they
may stay open, but omitting one or moving it to another milestone fails with
a stable reason code.

The evaluator is offline and metadata-only. Evidence producers are never
imported: the versioned manifest declares each item non-compensable and names
its evidence by a digest-kind
:class:`~openmed.core.schemas.evidence_ref.EvidenceRef` (the digest and schema
identifier of that evidence), and each result arrives as an evidence entry
carrying the same reference, signed with a caller-supplied HMAC key. Items
pass or fail separately with stable reason codes and are never collapsed into
a score.

The packet decision is one canonical
:class:`~openmed.core.schemas.policy_receipt.PolicyReceipt` bound to the
manifest commit and the evaluated source commit and signed with the caller's
packet key (#5311). The packet is a view over that receipt, and verification
rebuilds the receipt from the view. A ``READY`` packet grants no tagging or
publishing authority. The gate registers no evidence-reference or receipt
schema of its own.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Final

from openmed.core.errors import LegacyRootedError
from openmed.core.portable_bundle import PortableBundleError, canonical_json_bytes
from openmed.core.schemas.evidence_ref import (
    EVIDENCE_REF_KIND_DIGEST,
    EvidenceRef,
    EvidenceRefError,
    strict_json_object,
)
from openmed.core.schemas.policy_receipt import (
    RECEIPT_UNSIGNED,
    VERIFIED,
    PolicyReceipt,
    PolicyReceiptError,
    ReceiptPolicy,
    verify_policy_receipt,
)

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION: Final = (
    "openmed.eval.private_learning_release_manifest.v2"
)
PRIVATE_LEARNING_RELEASE_EVIDENCE_SCHEMA_VERSION: Final = (
    "openmed.eval.private_learning_release_evidence.v2"
)
PRIVATE_LEARNING_RELEASE_PACKET_SCHEMA_VERSION: Final = (
    "openmed.eval.private_learning_release_packet.v2"
)
PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION_V1: Final = (
    "openmed.eval.private_learning_release_manifest.v1"
)
RECEIPT_TYPE: Final = "private_learning.release_readiness"
RECEIPT_POLICY_ID: Final = "private_learning.release_readiness"
DEFAULT_PACKET_KEY_ID: Final = "private-learning-release"

READY: Final = "READY"
BLOCKED: Final = "BLOCKED"
STABILITY_EXPERIMENTAL: Final = "experimental"
STABILITY_GA_CANDIDATE: Final = "ga_candidate"
RELEASE_AUTHORITY_NOT_GRANTED: Final = "not_granted"

P0: Final = "P0"
P1: Final = "P1"
P2: Final = "P2"
PRIORITIES: Final = (P0, P1, P2)

PASSED: Final = "passed"
FAILED: Final = "failed"
OPEN: Final = "open"

MOVE_RATIONALE_CODES: Final = frozenset(
    {
        "blocked_by_external_dependency",
        "deferred_by_scope_policy",
        "split_into_later_milestone",
        "superseded_by_later_work",
    }
)
ITEM_REASON_CODES: Final = frozenset(
    {
        "evidence_commit_mismatch",
        "evidence_digest_mismatch",
        "evidence_duplicate",
        "evidence_failed",
        "evidence_from_future",
        "evidence_invalid",
        "evidence_missing",
        "evidence_schema_mismatch",
        "evidence_signature_invalid",
        "evidence_stale",
        "evidence_unsigned",
        "ga_evidence_open",
        "ga_item_omitted",
        "item_compensable",
        "item_contract_mismatch",
        "item_declared_twice",
        "item_move_refused",
        "item_undeclared",
    }
)
MOVED_REASON_CODES: Final = frozenset(
    {
        "moved_contract_mismatch",
        "moved_duplicate",
        "moved_exit_gate_refused",
        "moved_ga_item_refused",
        "moved_item_still_declared",
        "moved_p0_refused",
        "moved_privacy_invariant_refused",
        "moved_rationale_invalid",
        "moved_rationale_missing",
        "moved_target_not_later",
    }
)
RELEASE_REASON_CODES: Final = frozenset(
    {
        "evidence_invalid",
        "evidence_unexpected_item",
        "ga_item_omitted",
        "manifest_item_duplicate",
        "manifest_item_order_invalid",
        "manifest_item_unknown",
        "moved_work_refused",
        "release_commit_mismatch",
    }
)
PACKET_VERIFIED: Final = "packet_verified"
PACKET_INVALID: Final = "packet_invalid"
PACKET_UNSIGNED: Final = "packet_unsigned"
PACKET_DIGEST_MISMATCH: Final = "packet_digest_mismatch"
PACKET_SIGNATURE_INVALID: Final = "packet_signature_invalid"

_SHA: Final = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_DIGEST: Final = re.compile(r"sha256:[0-9a-f]{64}")
_SIGNATURE: Final = re.compile(r"hmac-sha256:[0-9a-f]{64}")
_ITEM_ID: Final = re.compile(r"[a-z][a-z0-9_]{0,63}")
_WORK_REF: Final = re.compile(r"gh-[1-9][0-9]{0,6}")
_MILESTONE: Final = re.compile(r"v(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})")
_VERSION: Final = re.compile(r"(0|[1-9][0-9]{0,3})\.(0|[1-9][0-9]{0,3})")
_SCHEMA: Final = re.compile(r"openmed(?:\.[a-z0-9_]{1,64}){1,6}\.v[1-9][0-9]{0,3}")
_TIMESTAMP: Final = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"
)
_TIMESTAMP_FORMAT: Final = "%Y-%m-%dT%H:%M:%SZ"
_MAX_AGE_SECONDS: Final = 31_536_000
_MIN_KEY_BYTES: Final = 32

_MANIFEST_FIELDS: Final = frozenset(
    {"items", "moved_work", "policy", "release", "schema_version"}
)
_RELEASE_FIELDS: Final = frozenset({"git_commit", "release_id"})
_POLICY_FIELDS: Final = frozenset({"max_evidence_age_seconds"})
_CONTRACT_FIELDS: Final = ("exit_gate", "ga_only", "ga_target", "priority")
_ITEM_FIELDS: Final = frozenset(
    {
        *_CONTRACT_FIELDS,
        "item_id",
        "non_compensable",
        "privacy_invariant",
        "required_evidence",
    }
)
_V1_ITEM_FIELDS: Final = frozenset(
    {
        "item_id",
        "non_compensable",
        "priority",
        "privacy_invariant",
        "required_evidence_digest",
        "required_schema_version",
    }
)
_MOVED_FIELDS: Final = frozenset(
    {
        "priority",
        "privacy_invariant",
        "rationale_code",
        "rationale_digest",
        "target_milestone",
        "work_ref",
    }
)
_UNSIGNED_EVIDENCE_FIELDS: Final = frozenset(
    {
        "evidence",
        "generated_at",
        "item_id",
        "schema_version",
        "source_commit",
        "status",
    }
)
_EVIDENCE_FIELDS: Final = _UNSIGNED_EVIDENCE_FIELDS | {"signature"}
_EVIDENCE_STATUSES: Final = frozenset({PASSED, FAILED})
_PACKET_FIELDS: Final = frozenset(
    {
        "catalog_digest",
        "evidence_set_digest",
        "ga_decision",
        "items",
        "manifest_digest",
        "moved_work",
        "reason_codes",
        "receipt",
        "release",
        "release_authority",
        "schema_version",
        "source_commit",
        "stability_label",
        "tag_decision",
    }
)


# ---------------------------------------------------------------------------
# Primitive helpers
# ---------------------------------------------------------------------------


def _canonical(payload: Any) -> bytes:
    try:
        return canonical_json_bytes(payload)
    except PortableBundleError:
        raise PrivateLearningReleaseError("document_not_canonical") from None


def _digest(payload: Any) -> str:
    return "sha256:" + hashlib.sha256(_canonical(payload)).hexdigest()


def _hmac(payload: Mapping[str, Any], key: bytes) -> str:
    value = hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()
    return f"hmac-sha256:{value}"


def _require_key(key: Any, code: str) -> None:
    if not isinstance(key, bytes) or len(key) < _MIN_KEY_BYTES:
        raise PrivateLearningReleaseError(code)


def _matches(pattern: re.Pattern[str], value: Any) -> bool:
    return type(value) is str and pattern.fullmatch(value) is not None


def _exact(value: Any, fields: frozenset[str]) -> bool:
    return isinstance(value, Mapping) and set(value) == fields


def _parse_timestamp(value: Any) -> datetime | None:
    if not _matches(_TIMESTAMP, value):
        return None
    try:
        parsed = datetime.strptime(value, _TIMESTAMP_FORMAT)
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc)


def _format_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime(_TIMESTAMP_FORMAT)


def _release_tuple(value: str) -> tuple[int, int]:
    """Return ``(major, minor)`` of a ``vX.Y`` milestone or an ``X.Y`` version."""

    major, minor = value.removeprefix("v").split(".")
    return int(major), int(minor)


class PrivateLearningReleaseError(ValueError, LegacyRootedError):
    """Raised with a fixed, value-free code when configuration is invalid."""


@dataclass(frozen=True, slots=True)
class ReleaseItemSpec:
    """One closed definition-of-done item of a private-learning release.

    Attributes:
        item_id: Stable identifier used by manifests, evidence and packets.
        priority: Scope-policy priority (``P0``, ``P1`` or ``P2``).
        privacy_invariant: Whether the item protects a privacy invariant and
            therefore can never be moved out of the release.
        source_ref: Public work reference that owns the evidence producer.
        exit_gate: Whether the item is an explicit tag-blocking exit gate. An
            exit gate can never be moved and can never be GA-only.
        ga_only: Whether the item gates general availability but not the
            experimental tag.
        ga_target: OpenMed ``MAJOR.MINOR`` version the GA-only item is
            expected to close by, spelled like the ``ga_target`` of the
            private-learning stability marker (for example ``7.0``).
    """

    item_id: str
    priority: str
    privacy_invariant: bool
    source_ref: str | None = None
    exit_gate: bool = False
    ga_only: bool = False
    ga_target: str | None = None

    def __post_init__(self) -> None:
        valid = (
            _matches(_ITEM_ID, self.item_id)
            and self.priority in PRIORITIES
            and type(self.privacy_invariant) is bool
            and type(self.exit_gate) is bool
            and type(self.ga_only) is bool
            and (self.source_ref is None or _matches(_WORK_REF, self.source_ref))
            and not (self.exit_gate and self.ga_only)
            and (
                _matches(_VERSION, self.ga_target)
                if self.ga_only
                else self.ga_target is None
            )
        )
        if not valid:
            raise PrivateLearningReleaseError("catalog_invalid")

    def contract(self) -> dict[str, Any]:
        """Return the fields a manifest must declare identically."""

        return {
            "exit_gate": self.exit_gate,
            "ga_only": self.ga_only,
            "ga_target": self.ga_target,
            "priority": self.priority,
            "privacy_invariant": self.privacy_invariant,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the published item contract."""

        return {
            **self.contract(),
            "item_id": self.item_id,
            "source_ref": self.source_ref,
        }


@dataclass(frozen=True, slots=True)
class ReleaseCatalog:
    """The closed definition-of-done catalog of one release.

    Attributes:
        release_id: Release milestone, for example ``v4.2``.
        items: Items in their canonical order.
    """

    release_id: str
    items: tuple[ReleaseItemSpec, ...]

    def __post_init__(self) -> None:
        items = tuple(self.items)
        ids = [item.item_id for item in items]
        if (
            not _matches(_MILESTONE, self.release_id)
            or not items
            or any(not isinstance(item, ReleaseItemSpec) for item in items)
            or len(set(ids)) != len(ids)
            or any(
                item.ga_only
                and _release_tuple(str(item.ga_target))
                <= _release_tuple(self.release_id)
                for item in items
            )
        ):
            raise PrivateLearningReleaseError("catalog_invalid")
        object.__setattr__(self, "items", items)

    @property
    def digest(self) -> str:
        """Digest of the canonical catalog contract."""

        return _digest(
            {
                "items": [item.to_dict() for item in self.items],
                "release_id": self.release_id,
            }
        )

    @property
    def ga_items(self) -> tuple[ReleaseItemSpec, ...]:
        """Items that gate GA but not the tag."""

        return tuple(item for item in self.items if item.ga_only)

    def spec_for(self, ref: str) -> ReleaseItemSpec | None:
        """Return the item with ``ref`` as its id or source reference."""

        for item in self.items:
            if ref in (item.item_id, item.source_ref):
                return item
        return None


V3_3_CATALOG: Final = ReleaseCatalog(
    "v3.3",
    (
        ReleaseItemSpec("mvp_scope_closed", P0, False),
        ReleaseItemSpec("protocol_profile", P0, True, "gh-3209"),
        ReleaseItemSpec("site_lifecycle", P0, True, "gh-3210"),
        ReleaseItemSpec("multi_node_chaos", P0, False, "gh-3211"),
        ReleaseItemSpec("dp_utility_study", P0, True, "gh-3212"),
        ReleaseItemSpec("language_cohort", P0, False, "gh-3213"),
        ReleaseItemSpec("synthetic_release_controls", P0, True, "gh-3214"),
        ReleaseItemSpec("compatibility_matrix", P1, False, "gh-3215"),
        ReleaseItemSpec("promotion_privacy_gate", P0, True),
        ReleaseItemSpec("promotion_leakage_gate", P0, True),
        ReleaseItemSpec("promotion_utility_gate", P0, False),
        ReleaseItemSpec("promotion_language_gate", P0, False),
        ReleaseItemSpec("promotion_drift_gate", P0, False),
        ReleaseItemSpec("promotion_lineage_gate", P0, False),
        ReleaseItemSpec("promotion_evidence_gate", P0, False),
        ReleaseItemSpec("release_notes", P0, False),
        ReleaseItemSpec("migration_guidance", P0, False),
        ReleaseItemSpec("api_protocol_diff", P0, False),
        ReleaseItemSpec("security_privacy_evidence", P0, True),
        ReleaseItemSpec("release_candidate_manifest", P0, False),
    ),
)
"""v3.3 catalog (#3852). It has no GA-only items or exit gates."""

_GA_TARGET: Final = __openmed_stability__["ga_target"]

V4_2_CATALOG: Final = ReleaseCatalog(
    "v4.2",
    (
        ReleaseItemSpec("p0_scope_closed", P0, False),
        ReleaseItemSpec("protocol_profile", P0, True, "gh-3209", ga_only=True, ga_target=_GA_TARGET),
        ReleaseItemSpec("site_lifecycle", P0, True, "gh-3210"),
        ReleaseItemSpec("multi_node_chaos", P0, False, "gh-3211", exit_gate=True),
        ReleaseItemSpec("dp_utility_study", P0, True, "gh-3212", ga_only=True, ga_target=_GA_TARGET),
        ReleaseItemSpec("sealed_site_evaluation", P0, False, "gh-2876", ga_only=True, ga_target=_GA_TARGET),
        ReleaseItemSpec("promotion_gate", P0, True, "gh-2880"),
        ReleaseItemSpec("forbidden_data_audit", P1, True, "gh-3013", exit_gate=True),
        ReleaseItemSpec("aggregation_encoding_properties", P1, True, "gh-3689", exit_gate=True),
        ReleaseItemSpec("accountant_composition_properties", P1, True, "gh-5313", exit_gate=True),
        ReleaseItemSpec("noise_sampling_properties", P2, True, "gh-3875", exit_gate=True),
        ReleaseItemSpec("metadata_parser_properties", P2, False, "gh-3880", exit_gate=True),
        ReleaseItemSpec("compatibility_matrix", P1, False, "gh-3215"),
        ReleaseItemSpec("release_notes", P0, False),
        ReleaseItemSpec("migration_guidance", P0, False),
        ReleaseItemSpec("api_protocol_diff", P0, False),
        ReleaseItemSpec("security_privacy_evidence", P0, True),
        ReleaseItemSpec("release_candidate_manifest", P0, False),
    ),
)  # fmt: skip
"""v4.2 catalog (#5306). Items that shipped in v3.2 (language cohort,
synthetic release controls) are not listed, and the three outside-party gates
are GA-only. The exit gates are the chaos suite (#3211), the forbidden-data
audit (#3013) and the property tests for fixed-point encoding (#3689),
accountant composition (#5313), noise sampling (#3875) and metadata parsers
(#3880)."""

PRIVATE_LEARNING_RELEASE_CATALOGS: Final[Mapping[str, ReleaseCatalog]] = {
    V3_3_CATALOG.release_id: V3_3_CATALOG,
    V4_2_CATALOG.release_id: V4_2_CATALOG,
}


@dataclass(frozen=True, slots=True)
class PacketVerification:
    """Outcome of :func:`verify_private_learning_release_packet`."""

    valid: bool
    reason_code: str

    def __bool__(self) -> bool:
        return self.valid


# ---------------------------------------------------------------------------
# Evidence entries
# ---------------------------------------------------------------------------


def sign_private_learning_evidence(
    entry: Mapping[str, Any],
    evidence_key: bytes,
) -> dict[str, Any]:
    """Return a copy of one evidence entry with its HMAC-SHA256 signature.

    A producer calls this with a caller-controlled key to attest one
    definition-of-done result. The entry carries codes, digests, the source
    commit and a UTC timestamp only; any other field is refused.

    Args:
        entry: ``schema_version``, ``item_id``, ``evidence`` (a digest-kind
            ``EvidenceRef`` object with an ``evidence_schema``),
            ``source_commit``, ``generated_at`` and ``status`` (``passed`` or
            ``failed``).
        evidence_key: Caller-supplied HMAC key of at least 32 bytes.

    Returns:
        A new mapping containing the entry and its ``signature``.

    Raises:
        PrivateLearningReleaseError: ``evidence_key_invalid`` or
            ``evidence_invalid``.
    """

    _require_key(evidence_key, "evidence_key_invalid")
    if not _valid_unsigned_entry(entry):
        raise PrivateLearningReleaseError("evidence_invalid")
    unsigned = {name: entry[name] for name in sorted(_UNSIGNED_EVIDENCE_FIELDS)}
    ref = _digest_ref(entry["evidence"])
    if ref is None:
        raise PrivateLearningReleaseError("evidence_invalid")
    unsigned["evidence"] = ref.to_dict()
    return {**unsigned, "signature": _hmac(unsigned, evidence_key)}


def evidence_ref_for_item(
    item_id: str, evidence_digest: str, evidence_schema: str
) -> EvidenceRef:
    """Return the digest-kind reference the gate expects for one item.

    Args:
        item_id: Catalog item id, used as the ``evidence_type``.
        evidence_digest: ``sha256:`` digest of the producer's evidence.
        evidence_schema: Schema identifier of that evidence, for example
            ``openmed.eval.synthetic_evidence.v1``.

    Returns:
        A ``digest``-kind :class:`EvidenceRef`.

    Raises:
        PrivateLearningReleaseError: ``evidence_invalid`` when the reference
            is not a ``sha256:`` digest with a gate schema identifier.
    """

    try:
        ref = EvidenceRef.for_digest(
            item_id, evidence_digest, evidence_schema=evidence_schema
        )
    except (EvidenceRefError, TypeError):
        raise PrivateLearningReleaseError("evidence_invalid") from None
    if _digest_ref(ref.to_dict()) is None:
        raise PrivateLearningReleaseError("evidence_invalid")
    return ref


def _digest_ref(value: Any) -> EvidenceRef | None:
    """Parse a digest-kind reference with a gate schema id, else ``None``."""

    if not isinstance(value, Mapping):
        return None
    try:
        ref = EvidenceRef.from_dict(value)
    except EvidenceRefError:
        return None
    if (
        ref.kind != EVIDENCE_REF_KIND_DIGEST
        or not _matches(_DIGEST, ref.digest)
        or not _matches(_SCHEMA, ref.evidence_schema)
    ):
        return None
    return ref


def _valid_unsigned_entry(entry: Any) -> bool:
    return (
        _exact(entry, _UNSIGNED_EVIDENCE_FIELDS)
        and entry["schema_version"] == PRIVATE_LEARNING_RELEASE_EVIDENCE_SCHEMA_VERSION
        and _matches(_ITEM_ID, entry["item_id"])
        and _digest_ref(entry["evidence"]) is not None
        and _matches(_SHA, entry["source_commit"])
        and _parse_timestamp(entry["generated_at"]) is not None
        and type(entry["status"]) is str
        and entry["status"] in _EVIDENCE_STATUSES
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_private_learning_release(
    manifest: Mapping[str, Any],
    evidence: Sequence[Mapping[str, Any]],
    *,
    source_commit: str,
    evaluated_at: str,
    evidence_key: bytes,
    packet_key: bytes,
    packet_key_id: str = DEFAULT_PACKET_KEY_ID,
    catalogs: Mapping[str, ReleaseCatalog] | None = None,
) -> dict[str, Any]:
    """Evaluate a release manifest and its evidence into a signed packet.

    Every catalog item is evaluated independently and in catalog order, and
    failures never short-circuit each other. An item passes only when it has
    exactly one signed, fresh, passing entry for the manifest commit whose
    evidence reference matches the manifest. A GA-only item declared with no
    required evidence is reported ``open``.

    Args:
        manifest: Versioned release-evidence manifest.
        evidence: Signed evidence entries, in any order. Malformed entries
            become reason codes, not exceptions.
        source_commit: Exact commit being evaluated; must equal the manifest's
            ``release.git_commit`` for the tag to be ready.
        evaluated_at: Injected UTC evaluation time (``YYYY-MM-DDTHH:MM:SSZ``).
        evidence_key: HMAC key the evidence entries were signed with.
        packet_key: HMAC key the packet receipt is signed with. It may equal
            ``evidence_key``.
        packet_key_id: Non-secret key id recorded on the receipt signature.
        catalogs: Catalogs by release id; defaults to
            :data:`PRIVATE_LEARNING_RELEASE_CATALOGS`.

    Returns:
        The packet: a view with ``tag_decision``, ``ga_decision`` and
        ``stability_label`` over the signed ``receipt``. It never grants
        release authority.

    Raises:
        PrivateLearningReleaseError: A key, the evaluation inputs, a catalog
            or the manifest structure is invalid (``manifest_invalid``,
            ``release_unsupported``, ...).
    """

    _require_key(evidence_key, "evidence_key_invalid")
    _require_key(packet_key, "packet_key_invalid")
    evaluated = _parse_timestamp(evaluated_at)
    if evaluated is None or not _matches(_SHA, source_commit):
        raise PrivateLearningReleaseError("evaluation_input_invalid")
    if isinstance(evidence, (str, bytes)) or not isinstance(evidence, Sequence):
        raise PrivateLearningReleaseError("evidence_invalid")
    available = PRIVATE_LEARNING_RELEASE_CATALOGS if catalogs is None else catalogs
    if not isinstance(available, Mapping) or any(
        not isinstance(catalog, ReleaseCatalog) or catalog.release_id != release_id
        for release_id, catalog in available.items()
    ):
        raise PrivateLearningReleaseError("catalog_invalid")
    normalized = _validate_manifest(manifest, available)
    catalog = available[normalized["release"]["release_id"]]
    release_reasons: set[str] = set()
    if source_commit != normalized["release"]["git_commit"]:
        release_reasons.add("release_commit_mismatch")

    declared, declared_twice = _declared_items(
        normalized["items"], catalog, release_reasons
    )
    moved = _evaluate_moved(normalized, catalog, set(declared))
    if any(not row["accepted"] for row in moved):
        release_reasons.add("moved_work_refused")
    accepted_moves = _moved_item_ids(moved, catalog, accepted=True)
    refused_moves = _moved_item_ids(moved, catalog, accepted=False)
    by_item, entry_digests = _classify_evidence(
        evidence, set(declared), release_reasons
    )
    context = {
        "commit": normalized["release"]["git_commit"],
        "declared_twice": declared_twice,
        "evaluated": evaluated,
        "evidence_key": evidence_key,
        "max_age": normalized["policy"]["max_evidence_age_seconds"],
    }

    items: list[dict[str, Any]] = []
    for spec in catalog.items:
        row = declared.get(spec.item_id)
        if row is None:
            if spec.item_id in accepted_moves:
                continue
            code = "ga_item_omitted" if spec.ga_only else "item_undeclared"
            if spec.ga_only:
                release_reasons.add(code)
            codes = {code}
            if spec.item_id in refused_moves:
                # A refused move never removes the item; it stays required.
                codes.add("item_move_refused")
            items.append(_item_result(spec, None, FAILED, codes, None))
            continue
        items.append(_evaluate_item(spec, row, by_item.get(spec.item_id, []), context))

    tag_ready = not release_reasons and all(
        item["status"] == PASSED for item in items if not item["ga_only"]
    )
    ga_ready = tag_ready and all(
        item["status"] == PASSED for item in items if item["ga_only"]
    )
    packet: dict[str, Any] = {
        "catalog_digest": catalog.digest,
        "evidence_set_digest": _digest(sorted(entry_digests)),
        "ga_decision": READY if ga_ready else BLOCKED,
        "items": items,
        "manifest_digest": _digest(normalized),
        "moved_work": moved,
        "reason_codes": sorted(release_reasons),
        "release": {
            "evaluated_at": _format_timestamp(evaluated),
            "git_commit": normalized["release"]["git_commit"],
            "release_id": catalog.release_id,
        },
        "release_authority": RELEASE_AUTHORITY_NOT_GRANTED,
        "schema_version": PRIVATE_LEARNING_RELEASE_PACKET_SCHEMA_VERSION,
        "source_commit": source_commit,
        "stability_label": (
            STABILITY_GA_CANDIDATE if ga_ready else STABILITY_EXPERIMENTAL
        ),
        "tag_decision": READY if tag_ready else BLOCKED,
    }
    try:
        receipt = _receipt_for_view(packet).sign(packet_key, key_id=packet_key_id)
    except PolicyReceiptError:
        raise PrivateLearningReleaseError("packet_key_id_invalid") from None
    packet["receipt"] = receipt.to_dict()
    return packet


def verify_private_learning_release_packet(
    packet: Mapping[str, Any],
    packet_key: bytes,
) -> PacketVerification:
    """Verify a packet's receipt signature and view offline.

    The embedded receipt must verify with ``packet_key`` and must equal the
    receipt rebuilt from the packet's view fields, so editing either side is
    detected. Verification needs only the packet and the key: no Git, network
    or model provider. HMAC needs the shared secret, so it is not a
    public-key attestation.

    Args:
        packet: A packet from :func:`evaluate_private_learning_release`, or
            one restored with :func:`packet_from_json`.
        packet_key: The caller-controlled packet key (at least 32 bytes).

    Returns:
        ``packet_verified``, ``packet_invalid``, ``packet_unsigned``,
        ``packet_digest_mismatch`` (the view no longer matches the receipt) or
        ``packet_signature_invalid``.

    Raises:
        PrivateLearningReleaseError: ``packet_key_invalid``.
    """

    _require_key(packet_key, "packet_key_invalid")
    if not _exact(packet, _PACKET_FIELDS) or (
        packet["schema_version"] != PRIVATE_LEARNING_RELEASE_PACKET_SCHEMA_VERSION
    ):
        return PacketVerification(False, PACKET_INVALID)
    try:
        receipt = PolicyReceipt.from_dict(packet["receipt"])
    except (PolicyReceiptError, EvidenceRefError, TypeError):
        return PacketVerification(False, PACKET_INVALID)
    result = verify_policy_receipt(receipt, packet_key)
    if result.reason_code == RECEIPT_UNSIGNED:
        return PacketVerification(False, PACKET_UNSIGNED)
    if result.reason_code != VERIFIED:
        return PacketVerification(False, PACKET_SIGNATURE_INVALID)
    try:
        expected = _receipt_for_view(packet)
    except (PrivateLearningReleaseError, PolicyReceiptError, EvidenceRefError):
        return PacketVerification(False, PACKET_DIGEST_MISMATCH)
    except (AttributeError, KeyError, TypeError, ValueError):
        return PacketVerification(False, PACKET_INVALID)
    if expected.unsigned_dict() != receipt.unsigned_dict():
        return PacketVerification(False, PACKET_DIGEST_MISMATCH)
    return PacketVerification(True, PACKET_VERIFIED)


def packet_receipt(packet: Mapping[str, Any]) -> PolicyReceipt:
    """Return the canonical receipt a packet is a view over.

    Args:
        packet: A packet; verify it first.

    Returns:
        The embedded :class:`PolicyReceipt`.

    Raises:
        PrivateLearningReleaseError: ``packet_invalid`` when the packet has
            no well-formed receipt.
    """

    if not isinstance(packet, Mapping) or "receipt" not in packet:
        raise PrivateLearningReleaseError("packet_invalid")
    try:
        return PolicyReceipt.from_dict(packet["receipt"])
    except (PolicyReceiptError, EvidenceRefError, TypeError):
        raise PrivateLearningReleaseError("packet_invalid") from None


def packet_to_json(packet: Mapping[str, Any]) -> str:
    """Return a packet as byte-stable canonical JSON (RFC 8785).

    Args:
        packet: A packet from :func:`evaluate_private_learning_release`.

    Returns:
        The canonical JSON text, identical for identical packets.

    Raises:
        PrivateLearningReleaseError: ``packet_invalid`` when ``packet`` is not
            a mapping, or ``document_not_canonical``.
    """

    if not isinstance(packet, Mapping):
        raise PrivateLearningReleaseError("packet_invalid")
    return _canonical(dict(packet)).decode("utf-8")


def packet_from_json(text: str | bytes) -> dict[str, Any]:
    """Parse stored packet JSON, refusing duplicate keys, floats and NaN.

    Parsing does not authenticate the packet; pass the result to
    :func:`verify_private_learning_release_packet`.

    Args:
        text: Packet JSON text or UTF-8 bytes.

    Returns:
        The packet mapping.

    Raises:
        PrivateLearningReleaseError: ``packet_invalid`` for anything that is
            not one strict JSON object.
    """

    try:
        return strict_json_object(text, error=PrivateLearningReleaseError)
    except PrivateLearningReleaseError:
        raise PrivateLearningReleaseError("packet_invalid") from None


def upgrade_manifest_v1(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a v1 manifest to the v2 shape with ``EvidenceRef`` items.

    Each item's ``required_evidence_digest`` and ``required_schema_version``
    pair becomes a digest-kind ``required_evidence`` reference with the item
    id as ``evidence_type``. v1 had no exit gates or GA-only items, so the
    upgraded items declare ``exit_gate: false``, ``ga_only: false`` and
    ``ga_target: null``; ``non_compensable`` is kept as declared. Evidence
    entries are not converted: producers re-sign them in the v2 shape.

    Args:
        manifest: A ``openmed.eval.private_learning_release_manifest.v1``
            manifest.

    Returns:
        The v2 manifest. The evaluator still validates it.

    Raises:
        PrivateLearningReleaseError: ``manifest_invalid`` for anything that
            is not a structurally valid v1 manifest.
    """

    if not _exact(manifest, _MANIFEST_FIELDS) or (
        manifest["schema_version"]
        != PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION_V1
    ):
        raise PrivateLearningReleaseError("manifest_invalid")
    items = manifest["items"]
    if not isinstance(items, list):
        raise PrivateLearningReleaseError("manifest_invalid")
    upgraded = []
    for item in items:
        if not _exact(item, _V1_ITEM_FIELDS):
            raise PrivateLearningReleaseError("manifest_invalid")
        try:
            ref = evidence_ref_for_item(
                item["item_id"],
                item["required_evidence_digest"],
                item["required_schema_version"],
            )
        except PrivateLearningReleaseError:
            raise PrivateLearningReleaseError("manifest_invalid") from None
        upgraded.append(
            {
                "exit_gate": False,
                "ga_only": False,
                "ga_target": None,
                "item_id": item["item_id"],
                "non_compensable": item["non_compensable"],
                "priority": item["priority"],
                "privacy_invariant": item["privacy_invariant"],
                "required_evidence": ref.to_dict(),
            }
        )
    return {
        "items": upgraded,
        "moved_work": manifest["moved_work"],
        "policy": manifest["policy"],
        "release": manifest["release"],
        "schema_version": PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION,
    }


def _receipt_for_view(view: Mapping[str, Any]) -> PolicyReceipt:
    """Build the unsigned decision receipt from a packet view."""

    items = view["items"]
    moved = view["moved_work"]
    release = view["release"]
    statuses = Counter(item["status"] for item in items)
    reason_codes = set(view["reason_codes"])
    for row in (*items, *moved):
        reason_codes.update(row["reason_codes"])
    evidence = [
        EvidenceRef.from_dict(item["required_evidence"])
        for item in items
        if item["required_evidence"] is not None
    ]
    return PolicyReceipt(
        receipt_type=RECEIPT_TYPE,
        decision=view["tag_decision"].lower(),
        source_schema=PRIVATE_LEARNING_RELEASE_PACKET_SCHEMA_VERSION,
        policy=ReceiptPolicy(
            policy_id=RECEIPT_POLICY_ID,
            version=release["release_id"],
            digest=view["catalog_digest"],
        ),
        reason_codes=tuple(reason_codes),
        counts={
            "items_failed": statuses[FAILED],
            "items_open": statuses[OPEN],
            "items_passed": statuses[PASSED],
            "moved_accepted": sum(1 for row in moved if row["accepted"]),
            "moved_refused": sum(1 for row in moved if not row["accepted"]),
        },
        digests={
            "catalog": view["catalog_digest"],
            "evidence_set": view["evidence_set_digest"],
            "items": _digest(items),
            "manifest": view["manifest_digest"],
            "moved_work": _digest(moved),
            "reason_codes": _digest(view["reason_codes"]),
        },
        labels={
            "ga_decision": view["ga_decision"].lower(),
            "manifest_commit": release["git_commit"],
            "release_authority": view["release_authority"],
            "release_id": release["release_id"],
            "source_commit": view["source_commit"],
            "stability_label": view["stability_label"],
            "tag_decision": view["tag_decision"].lower(),
        },
        flags={"release_authority_granted": False},
        evidence=tuple(evidence),
        issued_at=release["evaluated_at"],
    )


# ---------------------------------------------------------------------------
# Manifest, moved work and evidence helpers
# ---------------------------------------------------------------------------


def _validate_manifest(
    manifest: Any, catalogs: Mapping[str, ReleaseCatalog]
) -> dict[str, Any]:
    if not _exact(manifest, _MANIFEST_FIELDS) or (
        manifest["schema_version"] != PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION
    ):
        raise PrivateLearningReleaseError("manifest_invalid")
    release = manifest["release"]
    if not _exact(release, _RELEASE_FIELDS) or not _matches(
        _SHA, release["git_commit"]
    ):
        raise PrivateLearningReleaseError("manifest_invalid")
    if type(release["release_id"]) is not str:
        raise PrivateLearningReleaseError("manifest_invalid")
    if release["release_id"] not in catalogs:
        raise PrivateLearningReleaseError("release_unsupported")
    catalog = catalogs[release["release_id"]]
    policy = manifest["policy"]
    age = (
        policy.get("max_evidence_age_seconds") if _exact(policy, _POLICY_FIELDS) else 0
    )
    if type(age) is not int or not 1 <= age <= _MAX_AGE_SECONDS:
        raise PrivateLearningReleaseError("manifest_invalid")
    items, moved = manifest["items"], manifest["moved_work"]
    if not isinstance(items, list) or not isinstance(moved, list):
        raise PrivateLearningReleaseError("manifest_invalid")
    if not all(_valid_manifest_item(item) for item in items) or not all(
        _valid_moved_row(row, catalog) for row in moved
    ):
        raise PrivateLearningReleaseError("manifest_invalid")
    return {
        "items": [_normalized_item(item) for item in items],
        "moved_work": [
            {name: row[name] for name in sorted(_MOVED_FIELDS)} for row in moved
        ],
        "policy": {"max_evidence_age_seconds": age},
        "release": {
            "git_commit": release["git_commit"],
            "release_id": release["release_id"],
        },
        "schema_version": PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION,
    }


def _normalized_item(item: Mapping[str, Any]) -> dict[str, Any]:
    row = {name: item[name] for name in sorted(_ITEM_FIELDS)}
    ref = _digest_ref(item["required_evidence"])
    row["required_evidence"] = None if ref is None else ref.to_dict()
    return row


def _valid_manifest_item(item: Any) -> bool:
    if not _exact(item, _ITEM_FIELDS):
        return False
    required = item["required_evidence"]
    open_ga = item["ga_only"] is True and required is None
    return (
        _matches(_ITEM_ID, item["item_id"])
        and item["priority"] in PRIORITIES
        and all(
            type(item[name]) is bool
            for name in ("exit_gate", "ga_only", "non_compensable", "privacy_invariant")
        )
        and (item["ga_target"] is None or _matches(_VERSION, item["ga_target"]))
        and (open_ga or _digest_ref(required) is not None)
    )


def _valid_moved_row(row: Any, catalog: ReleaseCatalog) -> bool:
    if not _exact(row, _MOVED_FIELDS):
        return False
    work_ref = row["work_ref"]
    return (
        (
            _matches(_WORK_REF, work_ref)
            or (_matches(_ITEM_ID, work_ref) and catalog.spec_for(work_ref) is not None)
        )
        and row["priority"] in PRIORITIES
        and type(row["privacy_invariant"]) is bool
        and _matches(_MILESTONE, row["target_milestone"])
        and (row["rationale_code"] is None or _matches(_ITEM_ID, row["rationale_code"]))
        and (
            row["rationale_digest"] is None
            or _matches(_DIGEST, row["rationale_digest"])
        )
    )


def _declared_items(
    rows: Sequence[Mapping[str, Any]],
    catalog: ReleaseCatalog,
    release_reasons: set[str],
) -> tuple[dict[str, Mapping[str, Any]], frozenset[str]]:
    order = {spec.item_id: index for index, spec in enumerate(catalog.items)}
    declared: dict[str, Mapping[str, Any]] = {}
    twice: set[str] = set()
    for row in rows:
        item_id = row["item_id"]
        if item_id not in order:
            release_reasons.add("manifest_item_unknown")
        elif item_id in declared:
            # The first declaration is evaluated; the repeat fails the item.
            twice.add(item_id)
            release_reasons.add("manifest_item_duplicate")
        else:
            declared[item_id] = row
    known = [order[row["item_id"]] for row in rows if row["item_id"] in order]
    if known != sorted(known):
        release_reasons.add("manifest_item_order_invalid")
    return declared, frozenset(twice)


def _moved_item_ids(
    moved: Sequence[Mapping[str, Any]], catalog: ReleaseCatalog, *, accepted: bool
) -> set[str]:
    return {
        spec.item_id
        for row in moved
        if row["accepted"] is accepted
        and (spec := catalog.spec_for(row["work_ref"])) is not None
    }


def _evaluate_moved(
    manifest: Mapping[str, Any],
    catalog: ReleaseCatalog,
    declared_ids: set[str],
) -> list[dict[str, Any]]:
    rows = manifest["moved_work"]
    counts = Counter(row["work_ref"] for row in rows)
    release_id = manifest["release"]["release_id"]
    results: list[dict[str, Any]] = []
    for row in rows:
        reasons: set[str] = set()
        priorities = {row["priority"]}
        privacy = row["privacy_invariant"]
        spec = catalog.spec_for(row["work_ref"])
        if counts[row["work_ref"]] > 1:
            reasons.add("moved_duplicate")
        if spec is not None:
            if (
                spec.priority != row["priority"]
                or spec.privacy_invariant is not row["privacy_invariant"]
            ):
                reasons.add("moved_contract_mismatch")
            priorities.add(spec.priority)
            privacy = privacy or spec.privacy_invariant
            if spec.item_id in declared_ids:
                reasons.add("moved_item_still_declared")
            if spec.ga_only:
                reasons.add("moved_ga_item_refused")
            if spec.exit_gate:
                reasons.add("moved_exit_gate_refused")
        if P0 in priorities:
            reasons.add("moved_p0_refused")
        if privacy:
            reasons.add("moved_privacy_invariant_refused")
        rationale = row["rationale_code"]
        if rationale is None or row["rationale_digest"] is None:
            reasons.add("moved_rationale_missing")
        elif rationale not in MOVE_RATIONALE_CODES:
            reasons.add("moved_rationale_invalid")
        if _release_tuple(row["target_milestone"]) <= _release_tuple(release_id):
            reasons.add("moved_target_not_later")
        results.append(
            {
                "accepted": not reasons,
                "priority": row["priority"],
                "privacy_invariant": row["privacy_invariant"],
                "rationale_code": rationale
                if rationale in MOVE_RATIONALE_CODES
                else None,
                "rationale_digest": row["rationale_digest"],
                "reason_codes": sorted(reasons),
                "target_milestone": row["target_milestone"],
                "work_ref": row["work_ref"],
            }
        )
    return sorted(results, key=lambda item: (item["work_ref"], _canonical(item)))


def _classify_evidence(
    evidence: Sequence[Any],
    declared_ids: set[str],
    release_reasons: set[str],
) -> tuple[dict[str, list[Mapping[str, Any]]], list[str]]:
    by_item: dict[str, list[Mapping[str, Any]]] = {}
    digests: list[str] = []
    for raw in evidence:
        item_id = raw.get("item_id") if isinstance(raw, Mapping) else None
        if not _matches(_ITEM_ID, item_id):
            release_reasons.add("evidence_invalid")
            continue
        if item_id not in declared_ids:
            release_reasons.add("evidence_unexpected_item")
            continue
        try:
            digests.append(_digest(dict(raw)))
        except PrivateLearningReleaseError:
            release_reasons.add("evidence_invalid")
            continue
        by_item.setdefault(item_id, []).append(raw)
    return by_item, digests


def _evaluate_item(
    spec: ReleaseItemSpec,
    row: Mapping[str, Any],
    entries: list[Mapping[str, Any]],
    context: Mapping[str, Any],
) -> dict[str, Any]:
    reasons: set[str] = set()
    if any(row[name] != value for name, value in spec.contract().items()):
        reasons.add("item_contract_mismatch")
    if row["non_compensable"] is not True:
        reasons.add("item_compensable")
    if spec.item_id in context["declared_twice"]:
        reasons.add("item_declared_twice")
    entry = entries[0] if len(entries) == 1 else None
    if row["required_evidence"] is None:
        # A GA-only item may stay open; it is reported, never dropped.
        if entries:
            reasons.add("evidence_digest_mismatch")
        status = FAILED if reasons else OPEN
        return _item_result(spec, row, status, reasons or {"ga_evidence_open"}, None)
    if not entries:
        reasons.add("evidence_missing")
    elif len(entries) > 1:
        reasons.add("evidence_duplicate")
    else:
        reasons |= _entry_reasons(entry, row, context)
    status = FAILED if reasons else PASSED
    entry_digest = None if entry is None else _digest(dict(entry))
    return _item_result(spec, row, status, reasons, entry_digest)


def _entry_reasons(
    entry: Mapping[str, Any],
    row: Mapping[str, Any],
    context: Mapping[str, Any],
) -> set[str]:
    if set(entry) == _UNSIGNED_EVIDENCE_FIELDS or entry.get("signature") is None:
        unsigned_ok = _valid_unsigned_entry(
            {name: entry.get(name) for name in _UNSIGNED_EVIDENCE_FIELDS}
        )
        return {"evidence_unsigned"} if unsigned_ok else {"evidence_invalid"}
    if not _exact(entry, _EVIDENCE_FIELDS):
        return {"evidence_invalid"}
    unsigned = {name: entry[name] for name in _UNSIGNED_EVIDENCE_FIELDS}
    if not _valid_unsigned_entry(unsigned) or not _matches(
        _SIGNATURE, entry["signature"]
    ):
        return {"evidence_invalid"}
    if not hmac.compare_digest(
        _hmac(unsigned, context["evidence_key"]), entry["signature"]
    ):
        # Content that fails authentication is not interpreted further.
        return {"evidence_signature_invalid"}
    reasons: set[str] = set()
    ref = _digest_ref(entry["evidence"])
    required = _digest_ref(row["required_evidence"])
    if ref is None or required is None:
        return {"evidence_invalid"}
    if ref.digest != required.digest or (
        ref.evidence_type,
        ref.media_type,
        ref.locator,
    ) != (required.evidence_type, required.media_type, required.locator):
        reasons.add("evidence_digest_mismatch")
    if ref.evidence_schema != required.evidence_schema:
        reasons.add("evidence_schema_mismatch")
    if entry["source_commit"] != context["commit"]:
        reasons.add("evidence_commit_mismatch")
    generated = _parse_timestamp(entry["generated_at"])
    if generated is None:
        return {"evidence_invalid"}
    age = (context["evaluated"] - generated).total_seconds()
    if age < 0:
        reasons.add("evidence_from_future")
    elif age > context["max_age"]:
        reasons.add("evidence_stale")
    if entry["status"] != PASSED:
        reasons.add("evidence_failed")
    return reasons


def _item_result(
    spec: ReleaseItemSpec,
    row: Mapping[str, Any] | None,
    status: str,
    reasons: set[str],
    entry_digest: str | None,
) -> dict[str, Any]:
    return {
        **spec.contract(),
        "entry_digest": entry_digest,
        "item_id": spec.item_id,
        "reason_codes": sorted(reasons),
        "required_evidence": None if row is None else row["required_evidence"],
        "status": status,
    }


__all__ = [
    "BLOCKED",
    "DEFAULT_PACKET_KEY_ID",
    "FAILED",
    "ITEM_REASON_CODES",
    "MOVED_REASON_CODES",
    "MOVE_RATIONALE_CODES",
    "OPEN",
    "P0",
    "P1",
    "P2",
    "PACKET_DIGEST_MISMATCH",
    "PACKET_INVALID",
    "PACKET_SIGNATURE_INVALID",
    "PACKET_UNSIGNED",
    "PACKET_VERIFIED",
    "PASSED",
    "PRIORITIES",
    "PRIVATE_LEARNING_RELEASE_CATALOGS",
    "PRIVATE_LEARNING_RELEASE_EVIDENCE_SCHEMA_VERSION",
    "PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION",
    "PRIVATE_LEARNING_RELEASE_MANIFEST_SCHEMA_VERSION_V1",
    "PRIVATE_LEARNING_RELEASE_PACKET_SCHEMA_VERSION",
    "READY",
    "RECEIPT_POLICY_ID",
    "RECEIPT_TYPE",
    "RELEASE_AUTHORITY_NOT_GRANTED",
    "RELEASE_REASON_CODES",
    "STABILITY_EXPERIMENTAL",
    "STABILITY_GA_CANDIDATE",
    "V3_3_CATALOG",
    "V4_2_CATALOG",
    "PacketVerification",
    "PrivateLearningReleaseError",
    "ReleaseCatalog",
    "ReleaseItemSpec",
    "evaluate_private_learning_release",
    "evidence_ref_for_item",
    "packet_from_json",
    "packet_receipt",
    "packet_to_json",
    "sign_private_learning_evidence",
    "upgrade_manifest_v1",
    "verify_private_learning_release_packet",
]

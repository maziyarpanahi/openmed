"""A seeded, multi-node synthetic federation built from the real private-learning code.

:class:`SyntheticFederation` wires the coordinator's ports to the implementations
that exist in this tree, so one round runs end to end:

========================  ====================================================
Coordinator port          Implementation
========================  ====================================================
enrollment                site identity and credentials (#3210), consent
                          withdrawal and training-use policy (#2872, #2873),
                          compatibility matrix (#3215)
training (dispatch)       secure-aggregation key and share setup (#2828,
                          #2829); the local adapter trainer (#2823), the
                          fixed-point codec (#3689) and the distributed DP
                          noise share (#3686) at each site; signed envelopes
                          (#3210)
transport                 envelope verification (#3210), import check (#3215),
                          update metadata, masked-update parsing (#2828)
dropout_recovery          Shamir share recovery (#2829)
site_budget               per-site budget reservations (#2827) over the Renyi
                          accountant (#2826, carried by #5313)
accounting                the DP mechanism's release authorization (#3686)
                          charging the Renyi accountant (#2826) through a
                          durable ledger
aggregation               pairwise masked secure aggregation (#2828, #2829)
commitment                aggregate commitments (#2830)
evaluation                sealed site evaluation (#2876) and cross-site drift
                          (#2877)
evidence                  signed private-round evidence (#2875, #5310)
promotion                 private model promotion decisions (#2880)
========================  ====================================================

The round's mechanism combination is checked first with the mechanism
compatibility matrix (#3688). Pieces that are not in the tree are explicit
stand-ins, marked where they are used: the noise randomness (the exact
discrete Gaussian sampler, #4213, runs over the DP mechanism's seeded test
randomness, so its evidence is marked ineligible and the promotion gate holds
the round unless the review explicitly accepts that one stand-in), adapter
materialization (#3690), the environment lock (#2878), licence evidence, the
operator's approval, and the model being evaluated, whose scores come from a
fake. Checkpoint lineage (#2835) is the real lineage graph over the stand-in
candidate digest.

Everything is synthetic: site labels stay inside this module, participants are
opaque ``sha256:`` references, every key and seed is derived from the plan's
seed, and the only clock is the injected :class:`ManualClock`. A seeded
production run would draw DP noise from a secure source instead.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

from openmed.compliance.assurance import private_round_evidence as round_evidence
from openmed.compliance.governance.consent_withdrawal import (
    ConsentWithdrawalRegister,
    with_withdrawal_tags,
)
from openmed.compliance.governance.training_use_policy import (
    TrainingUseRequest,
    TrainingUseTerms,
    compile_training_use_policy,
)
from openmed.core.key_provider import InMemoryKeyProvider, KeyState
from openmed.eval import cross_site_drift as drift
from openmed.eval import private_model_promotion as promotion
from openmed.eval import sealed_federated_client as sealed
from openmed.training.adapters.recipe import (
    LocalTrainingAsset,
    ParameterEfficientAdapterConfig,
)
from openmed.training.federated import identity
from openmed.training.federated import transport as wire
from openmed.training.federated.aggregate_commitment import (
    AGGREGATE_COMMITMENT_SCHEMA_VERSION,
    AggregateCommitmentError,
    AggregateCommitmentTree,
    accepted_update_digests,
    verify_aggregate_commitment,
)
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedExampleCountBand,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
)
from openmed.training.federated.checkpoint_lineage import (
    CheckpointLineageGraph,
    CheckpointLineageNode,
)
from openmed.training.federated.compatibility import (
    check_artifact_import,
    check_enrollment_compatibility,
)
from openmed.training.federated.contribution_verifier import (
    FederatedContributionVerifier,
    FederatedSiteContribution,
)
from openmed.training.federated.coordinator import (
    FederatedContribution,
    FederatedCoordinatorPorts,
    FederatedEnrollmentResult,
    FederatedEvaluationOutcome,
    FederatedEvaluationResult,
    FederatedPortRequest,
    FederatedPortResult,
    FederatedPortStatus,
    FederatedRoundCoordinator,
)
from openmed.training.federated.dp_mechanism import (
    FederatedClippingAttestation,
    FederatedDpDeclaration,
    FederatedDpError,
    FederatedDpMechanism,
    FederatedDpRandomness,
    distributed_noise_headroom,
)
from openmed.training.federated.dropout_recovery import (
    DropoutRecoveryCoordinator,
    RecoverableSecureAggregationClient,
)
from openmed.training.federated.fixed_point import FixedPointCodec
from openmed.training.federated.local_trainer import (
    FederatedAdapterTensor,
    FederatedLocalAdapterTrainer,
    FederatedLocalTrainingConfig,
    adapter_update_digest,
)
from openmed.training.federated.mechanism_compatibility import (
    FederatedAggregationConfiguration,
    FederatedDpPlacement,
    require_mechanism_compatibility,
)
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
)
from openmed.training.federated.rdp_accountant import (
    RDP_ACCOUNTANT_SCHEMA_VERSION,
    FederatedRenyiRound,
    RenyiFederationPolicy,
    account_federated_rounds,
    evaluate_federation_round,
    fingerprint_accounting_report,
)
from openmed.training.federated.round_manifest import (
    FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION,
    FederatedCohortPolicy,
    FederatedRoundManifest,
    FederatedRoundPrivacy,
)
from openmed.training.federated.secure_shares import (
    MaskedUpdate,
    SecureAggregationError,
    SecureAggregationParameters,
)
from openmed.training.federated.site_budget import (
    SiteBudgetAllocator,
    SiteBudgetCeiling,
    SiteBudgetRefused,
    derive_site_ref,
)
from openmed.training.federated.update_allowlist import (
    FederatedDenseTensor,
    FederatedUpdateAllowlist,
)
from openmed.training.federated_round import (
    FederatedRoundLifecycle,
    FederatedRoundState,
)
from openmed.training.federated_schema_fingerprint import fingerprint_update_schema
from openmed.training.federated_status import (
    FEDERATED_ROUND_STATUS_SCHEMA_VERSION,
    build_federated_round_status,
)
from openmed.training.federated_update_encoding import admit_federated_update
from openmed.training.federated_update_metadata import (
    FederatedParameterMetadata,
    FederatedUpdateMetadata,
    FederatedUpdateMetadataError,
)
from tests.fixtures.federated_round_manifests import (
    SYNTHETIC_MODEL_DIGEST,
    SYNTHETIC_ROUND_START,
    synthetic_round_manifest,
    synthetic_update_policy,
)
from tests.fixtures.training.federated_coordinator import ManualClock, SimulatedCrash

SITE_COUNT: Final = 6
QUORUM: Final = 5
PROFILE: Final = DEFAULT_FEDERATED_PROTOCOL_PROFILE
SITE_LABELS: Final = tuple(f"synthetic-site-{index}" for index in range(SITE_COUNT))
"""Local site labels. They never leave this module."""

CONSENT_SCOPE: Final = "private-training:deid"
MODULUS_BITS: Final = 64
FRACTIONAL_BITS: Final = 24
EVIDENCE_ISSUED_AT: Final = "2026-09-01T03:30:00Z"
ENVELOPE_LIFETIME: Final = 4 * 60 * 60
RECALL: Final = "direct_identifier_recall"
UTILITY: Final = "clinical_utility_f1"
MALICIOUS_KINDS: Final = frozenset(
    {"foreign_model", "schema_mismatch", "truncated_update", "tampered_envelope"}
)
_PARAMETERS: Final = (
    FederatedParameterMetadata("adapter.lora_A.weight", (2, 2), "float32"),
    FederatedParameterMetadata("adapter.lora_B.weight", (2, 2), "float32"),
)
_VECTOR_LENGTH: Final = 8
_TERMS: Final = TrainingUseTerms(
    policy_id="synthetic-site-terms.v1",
    version=1,
    data_use_tags=(),
    permitted_stages=("training", "evaluation", "aggregation"),
    permitted_tasks=("deid",),
    permitted_model_families=("clinical-encoder",),
    permitted_artifacts=("adapter",),
    max_retention_days=0,
)


def chaos_manifest(
    *, noise: bool = True, round_index: int = 0, maximum_participants: int = SITE_COUNT
) -> FederatedRoundManifest:
    """Return the suite's round manifest: six sites, quorum five, 8 elements."""

    privacy = (
        FederatedRoundPrivacy(
            minimum_group_size=QUORUM,
            clipping_norm=1.0,
            noise_multiplier=1.1,
            target_epsilon=8.0,
            target_delta=1e-6,
        )
        if noise
        else FederatedRoundPrivacy(minimum_group_size=QUORUM, clipping_norm=1.0)
    )
    return synthetic_round_manifest(
        round_index=round_index,
        previous_manifest_digest=None if round_index == 0 else "sha256:" + "7" * 64,
        update_policy=synthetic_update_policy(
            parameters=_PARAMETERS, max_total_elements=_VECTOR_LENGTH
        ),
        privacy=privacy,
        cohort=FederatedCohortPolicy(
            minimum_participants=QUORUM,
            maximum_participants=maximum_participants,
            minimum_example_count_band=FederatedExampleCountBand.FROM_100_TO_999,
        ),
    )


@dataclass(frozen=True)
class ChaosPlan:
    """What to inject into one seeded round.

    Attributes:
        seed: Root of every key, nonce and noise draw.
        dropouts: Sites that share their masking seeds, then never submit.
        withdrawn: Sites whose consent was withdrawn before the round.
        revoked: Sites whose identity was revoked before the round.
        schema_mismatch: Sites that report an unsupported protocol version.
        malicious: Site index to one of :data:`MALICIOUS_KINDS`.
        reorder: Deliver envelopes in reverse order.
        replay: Deliver every envelope twice, byte for byte.
        resubmit: Each site also re-sends its update in a fresh envelope.
        prior_rounds: Rounds already charged to the federation's accountant.
        tight_site: Site whose budget ceiling is too small for the round.
        tamper_aggregate: The aggregator reports values that differ from the
            committed aggregate.
        tamper_evidence: The stored round evidence is edited after signing.
        crash_after_charge: The coordinator dies right after the privacy
            charge is durable and before it is journaled.
        evaluation: ``proceed``, ``hold`` or ``rollback`` site outcomes.
        contribution_scoring: Scoring declared for the masked round; anything
            but ``none`` or ``aggregate_only`` is an unsafe combination.
    """

    seed: str = "openmed-chaos-v1"
    dropouts: frozenset[int] = frozenset()
    withdrawn: frozenset[int] = frozenset()
    revoked: frozenset[int] = frozenset()
    schema_mismatch: frozenset[int] = frozenset()
    malicious: Mapping[int, str] = field(default_factory=dict)
    reorder: bool = False
    replay: bool = False
    resubmit: bool = False
    prior_rounds: int = 0
    tight_site: int | None = None
    tamper_aggregate: bool = False
    tamper_evidence: bool = False
    crash_after_charge: bool = False
    evaluation: str = "proceed"
    contribution_scoring: str = "none"

    def __post_init__(self) -> None:
        if set(self.malicious.values()) - MALICIOUS_KINDS:
            raise ValueError("unknown malicious kind")
        if self.evaluation not in ("proceed", "hold", "rollback"):
            raise ValueError("unknown evaluation outcome")


# -- Small helpers ------------------------------------------------------------


def _digest(material: str) -> str:
    return "sha256:" + hashlib.sha256(material.encode("ascii")).hexdigest()


def _digest_json(value: Any) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return _digest(canonical)


def _flat(delta: Mapping[str, FederatedAdapterTensor]) -> list[float]:
    return [value for item in _PARAMETERS for value in delta[item.name].to_values()]


def _unflatten(values: list[float], make: Any) -> dict[str, Any]:
    out, offset = {}, 0
    for item in _PARAMETERS:
        chunk = tuple(values[offset : offset + item.element_count])
        out[item.name] = make(item.shape, item.dtype, chunk)
        offset += item.element_count
    return out


def _l2(delta: Mapping[str, FederatedAdapterTensor]) -> float:
    return math.sqrt(math.fsum(value * value for value in _flat(delta)))


# -- Site-side training --------------------------------------------------------


class _Session:
    """Pure-arithmetic training session; no tensor framework is needed."""

    def __init__(self, loaded_model_digest: str, direction: list[float]) -> None:
        self.loaded_model_digest = loaded_model_digest
        self._direction = direction
        self._state = [0.0] * _VECTOR_LENGTH

    def train_step(self, batch: Any) -> float:
        for example in batch:
            digest = hashlib.sha256(str(example).encode("ascii")).digest()
            self._state[digest[0] % _VECTOR_LENGTH] += (digest[1] - 128) / 4096
        self._state = [
            0.75 * value + 0.25 * base
            for value, base in zip(self._state, self._direction, strict=True)
        ]
        return 0.25

    def adapter_delta(self) -> dict[str, FederatedAdapterTensor]:
        return _unflatten(self._state, FederatedAdapterTensor.from_values)

    def close(self) -> None:
        return None


@dataclass
class _Backend:
    direction: list[float]
    model_digest: str = SYNTHETIC_MODEL_DIGEST
    backend_kind: FederatedTrainingBackend = FederatedTrainingBackend.TORCH

    def open_session(self, plan: Any) -> _Session:
        return _Session(self.model_digest, self.direction)


@dataclass(frozen=True)
class _ClipToNorm:
    """Site-side L2 clipping hook; OpenMed ships the protocol, not the hook."""

    mechanism: FederatedMechanism = FederatedMechanism.L2_UPDATE_CLIPPING

    def apply(self, delta: Any, *, context: Any) -> dict[str, FederatedAdapterTensor]:
        bound = context.privacy.clipping_norm * (1 - 1e-6)
        scale = min(1.0, bound / max(_l2(delta), 1e-300))
        return _unflatten(
            [value * scale for value in _flat(delta)],
            FederatedAdapterTensor.from_values,
        )


def _dense(delta: Mapping[str, FederatedAdapterTensor]) -> dict[str, Any]:
    return _unflatten(_flat(delta), FederatedDenseTensor)


def _capabilities(
    *, protocol_version: str = "v1", noise: bool = True
) -> FederatedClientCapabilities:
    return FederatedClientCapabilities(
        protocol_versions=(protocol_version,),
        mechanisms=tuple(FederatedMechanism),
        training_backends=(FederatedTrainingBackend.TORCH,),
        adapter_formats=(FederatedAdapterFormat.DENSE,),
        resource_class=FederatedResourceClass.MEDIUM,
        deterministic_kernels=True,
        example_count_band=FederatedExampleCountBand.FROM_100_TO_999,
        privacy_limits=(
            FederatedPrivacyLimits(
                minimum_group_size=QUORUM,
                requires_clipping=True,
                requires_dp_noise=True,
                max_epsilon=8.0,
                max_delta=1e-6,
            )
            if noise
            else FederatedPrivacyLimits(
                minimum_group_size=QUORUM,
                requires_clipping=True,
                requires_dp_noise=False,
            )
        ),
    )


def train_site_update(
    manifest: FederatedRoundManifest, seed: str, index: int
) -> tuple[dict[str, FederatedAdapterTensor], FederatedUpdateMetadata, str]:
    """Run the real local trainer (#2823) for one synthetic site.

    The sent bytes are admitted against the released metadata with the
    canonical update encoding (#3850) before the delta is used, as a
    coordinator does for a plaintext update.

    Returns:
        The clipped delta, its released metadata and the digest of the local
        update report, which serves as the clipping evidence.
    """

    def unit(label: str) -> float:
        digest = hashlib.sha256(f"{seed}/{label}".encode("ascii")).digest()
        return (digest[0] - 128) / 256

    direction = [unit(f"direction/{position}") for position in range(_VECTOR_LENGTH)]
    # Distributed noise (#3686) is a discrete share the site adds right after
    # encoding, so the trainer gets no noise hook and reports the noise as
    # deferred rather than applied.
    noised = manifest.privacy.noise_multiplier is not None
    trainer = FederatedLocalAdapterTrainer(
        backend=_Backend(direction),
        config=FederatedLocalTrainingConfig(
            base_model=LocalTrainingAsset("local-base", "synthetic/base-model"),
            adapter=ParameterEfficientAdapterConfig(
                rank=2, alpha=4, dropout=0.0, target_modules=("query", "value")
            ),
            max_local_examples=1_000,
            max_local_steps=100,
            seed=1_000 + index,
        ),
        transforms=(_ClipToNorm(),),
        noise_placement=FederatedDpPlacement.DISTRIBUTED if noised else None,
    )
    collecting = FederatedRoundLifecycle(state=FederatedRoundState.COLLECTING)
    result = trainer.train(
        manifest.to_json(),
        expected_manifest_digest=manifest.digest,
        profile=PROFILE,
        lifecycle=collecting,
        now=manifest.schedule.update_submission_starts_at,
        capabilities=_capabilities(noise=noised),
        examples=[f"synthetic note {index}-{n}" for n in range(120)],
    )
    admit_federated_update(
        result.update.metadata,
        result.update.encode_delta(),
        expected_schema_fingerprint=fingerprint_update_schema(
            _policy_metadata(manifest)
        ),
    )
    report_digest = _digest(result.update.report.to_json())
    return dict(result.update.delta), result.update.metadata, report_digest


def _policy_metadata(manifest: FederatedRoundManifest) -> FederatedUpdateMetadata:
    """Return coordinator-side metadata whose schema fingerprint is trusted."""

    policy = manifest.update_policy
    return FederatedUpdateMetadata(
        model_digest=policy.model_digest,
        adapter_format=policy.adapter_format,
        parameters=policy.parameters,
        total_elements=sum(item.element_count for item in policy.parameters),
        update_digest="sha256:" + "0" * 64,
        clipped=True,
        policy=policy,
    )


# -- Identity -------------------------------------------------------------------


@dataclass
class _Site:
    index: int
    keys: identity.FederatedKeyPair
    enrollment_id: str
    budget_ref: str
    capabilities: FederatedClientCapabilities
    round_keys: identity.FederatedKeyPair | None = None
    credential: Any = None
    participant_ref: str | None = None
    endpoint: Any = None
    coordinator_end: Any = None
    sequence: int = 0


# -- The federation ----------------------------------------------------------------


class SyntheticFederation:
    """Six synthetic sites and every coordinator port, backed by real modules.

    The object implements every port method itself, so
    :meth:`ports` hands the same instance to each slot. State that a real
    deployment keeps in separate services (the accountant's ledger, the
    aggregator, the evidence store) lives here and survives a coordinator
    restart; the privacy ledger is also durable on disk.
    """

    def __init__(self, directory: Path, plan: ChaosPlan | None = None) -> None:
        self.directory = Path(directory)
        self.plan = plan or ChaosPlan()
        self.manifest = chaos_manifest()
        self.clock = ManualClock()
        self.clock_hours = 0.0
        self.exclusions: Counter[str] = Counter()
        self.rejections: Counter[str] = Counter()
        self._results: dict[str, Any] = {}
        self._crashed = False
        self._key_seed = hashlib.sha256(self.plan.seed.encode("ascii")).digest()
        self._setup_identity()
        self._setup_governance()
        self._setup_budgets()
        self.parameters = SecureAggregationParameters.from_round_manifest(
            self.manifest, modulus_bits=MODULUS_BITS
        )
        self.declaration = FederatedDpDeclaration(
            privacy_unit="client",
            adjacency="add_remove",
            sampling="full_participation",
            sampling_rate=1.0,
            placement="distributed",
            minimum_noise_contributors=QUORUM,
        )
        # The codec reserves the discrete Gaussian tail bound of the summed
        # shares; its headroom does not change the share variance it implies.
        provisional = FixedPointCodec.from_round_manifest(
            self.manifest, self.parameters, fractional_bits=FRACTIONAL_BITS
        )
        self.codec = FixedPointCodec.from_round_manifest(
            self.manifest,
            self.parameters,
            fractional_bits=FRACTIONAL_BITS,
            noise_headroom=distributed_noise_headroom(
                self.manifest,
                profile=PROFILE,
                declaration=self.declaration,
                encoding=provisional,
                secure_aggregation=self.parameters,
            ),
        )
        self.mechanism_decision = require_mechanism_compatibility(
            FederatedAggregationConfiguration(
                secure_aggregation="pairwise_masked_sum_v1",
                aggregation_rule="mean",
                clipping="client",
                contribution_scoring=self.plan.contribution_scoring,
                noise="distributed",
                secure_aggregation_threshold=self.parameters.threshold,
                fixed_point_codec_digest=self.codec.digest,
            ),
            manifest=self.manifest,
            profile=PROFILE,
            secure_aggregation=self.parameters,
        )
        self._secagg = DropoutRecoveryCoordinator(self.parameters)
        self._receipts: dict[str, Any] = {}
        self._sent_receipts: dict[str, Any] = {}
        self.dp_evidence: Any = None
        self.decoded_sum: tuple[float, ...] = ()
        self._clients: dict[str, RecoverableSecureAggregationClient] = {}
        self._masked: dict[str, MaskedUpdate] = {}
        self._inbox: list[bytes] = []
        self._roster: Any = None
        self._accepted_digests: dict[str, str] = {}
        self._unmask: Any = None
        self._aggregate: Any = None
        self._tree: Any = None
        self._setup_evaluation()
        self.evidence: Any = None
        self.stored_evidence: dict[str, Any] | None = None
        self._decisions: dict[str, Any] = {}

    # -- setup -------------------------------------------------------------

    def _bytes(self, label: str) -> bytes:
        return hashlib.sha256(self._key_seed + label.encode("ascii")).digest()

    def _keys(self, label: str) -> identity.FederatedKeyPair:
        return identity.FederatedKeyPair.from_seeds(
            self._bytes(f"{label}/sig"), self._bytes(f"{label}/agr")
        )

    def _nonce(self, label: str) -> str:
        return self._bytes(f"nonce/{label}").hex()[:32]

    def _now(self) -> int:
        return int(self.clock().timestamp())

    def _setup_identity(self) -> None:
        self.authority = identity.FederatedIdentityAuthority(
            self._keys("authority"), clock=self._now
        )

        def enroll(label: str, keys: Any, role: Any, caps: Any) -> str:
            request = identity.request_enrollment(
                keys,
                profile=PROFILE,
                capabilities=caps,
                role=role,
                nonce=self._nonce(label),
            )
            record = self.authority.enroll(
                request, profile=PROFILE, capabilities=caps, valid_for=30 * 86_400
            )
            return record.enrollment_id

        coordinator_keys = self._keys("coordinator")
        coordinator_id = enroll(
            "coordinator",
            coordinator_keys,
            identity.FederatedParticipantRole.COORDINATOR,
            None,
        )
        self.sites: list[_Site] = []
        for index in range(SITE_COUNT):
            keys = self._keys(f"site/{index}")
            version = "v2" if index in self.plan.schema_mismatch else "v1"
            caps = _capabilities(protocol_version=version)
            enrollment = enroll(
                f"site/{index}",
                keys,
                identity.FederatedParticipantRole.SITE,
                _capabilities(),
            )
            self.sites.append(
                _Site(
                    index=index,
                    keys=keys,
                    enrollment_id=enrollment,
                    budget_ref=derive_site_ref(
                        self._bytes("budget-key"), SITE_LABELS[index]
                    ),
                    capabilities=caps,
                )
            )
        for index in sorted(self.plan.revoked):
            self.authority.revoke(
                self.sites[index].enrollment_id,
                reason=identity.FederatedRevocationReason.KEY_COMPROMISE,
            )
        _, credential = identity.issue_round_credential(
            coordinator_keys,
            enrollment_id=coordinator_id,
            round_id=self.manifest.digest,
            profile=PROFILE,
            role=identity.FederatedParticipantRole.COORDINATOR,
            issued_at=self._now(),
            valid_for=86_400,
            round_keys=self._keys("coordinator/round"),
        )
        self._coordinator_pseudonym = credential.pseudonym
        self.verifier = wire.FederatedEnvelopeVerifier(
            ledger=self.authority.ledger,
            round_id=self.manifest.digest,
            profile=PROFILE,
            local_pseudonym=credential.pseudonym,
            clock=self._now,
        )
        self._by_ref: dict[str, _Site] = {}
        self._by_pseudonym: dict[str, _Site] = {}

    def _setup_governance(self) -> None:
        self.consent = ConsentWithdrawalRegister()
        for index in sorted(self.plan.withdrawn):
            self.consent.record(
                site_ref=self.sites[index].budget_ref,
                consent_scope=CONSENT_SCOPE,
                effective_round=0,
            )

    def _setup_budgets(self) -> None:
        privacy = self.manifest.privacy
        ceilings = []
        for site in self.sites:
            epsilon = 1.0 if site.index == self.plan.tight_site else 12.0
            ceilings.append(
                SiteBudgetCeiling(site.budget_ref, epsilon=epsilon, delta=1e-6)
            )
        self.budgets = SiteBudgetAllocator(ceilings)
        self._site_accountants = {
            site.budget_ref: _RenyiSiteAccountant(
                privacy.clipping_norm, privacy.noise_multiplier, privacy.target_delta
            )
            for site in self.sites
        }
        self.ledger_path = self.directory / "privacy_ledger.json"
        if not self.ledger_path.exists():
            prior = [
                {
                    "operation_id": _digest(f"prior/{n}"),
                    "round_index": 100 + n,
                    "sampling_rate": 1.0,
                    "clipping_norm": privacy.clipping_norm,
                    "noise_multiplier": privacy.noise_multiplier,
                }
                for n in range(self.plan.prior_rounds)
            ]
            self._write_ledger({"rounds": prior})

    def _setup_evaluation(self) -> None:
        self._coordinator_key = sealed.HmacSealedKey(
            key_id="coordinator-key-1", key=self._bytes("sealed/coordinator")
        )
        self.authority_key = sealed.HmacSealedKey(
            key_id="promotion-authority-1", key=self._bytes("sealed/authority")
        )
        self._evaluator_keys = [
            sealed.HmacSealedKey(key_id=f"site-key-{i}", key=self._bytes(f"sealed/{i}"))
            for i in range(3)
        ]
        self._evaluators = [
            _digest(f"{self.plan.seed}/evaluator/{i}") for i in range(3)
        ]
        self._keyring = _KeyRing([self._coordinator_key, *self._evaluator_keys])
        self._sealed_ledgers = [
            sealed.InMemorySealedRequestLedger(max_requests=8) for _ in range(3)
        ]
        self._evidence_keys = InMemoryKeyProvider()
        self._evidence_keys.add_key(
            "round-key-1",
            self._bytes("evidence-key"),
            purpose=round_evidence.PRIVATE_ROUND_EVIDENCE_KEY_PURPOSE,
            state=KeyState.ACTIVE,
        )
        self.sealed_results: tuple[Any, ...] = ()
        self.drift_report: Any = None

    # -- wiring ------------------------------------------------------------

    def ports(self) -> FederatedCoordinatorPorts:
        """Return the coordinator ports; every slot is backed by this object."""

        return FederatedCoordinatorPorts(
            enrollment=self,
            transport=self,
            aggregation=self,
            evaluation=self,
            accounting=self,
            training=self,
            dropout_recovery=self,
            site_budget=self,
            commitment=self,
            evidence=self,
            promotion=self,
        )

    def open_coordinator(self) -> FederatedRoundCoordinator:
        """Open (or reopen after a crash) the coordinator for the round."""

        round_directory = self.directory / "round"
        round_directory.mkdir(exist_ok=True)
        return FederatedRoundCoordinator.open(
            round_directory,
            manifest=self.manifest,
            profile=PROFILE,
            ports=self.ports(),
            clock=self.clock,
        )

    def candidate_digest(self, aggregate_digest: str | None) -> str:
        """Return the checkpoint digest for an aggregate.

        Stand-in for adapter materialization (#3690): the digest is derived.
        """

        return _digest(f"candidate/{aggregate_digest}")

    def checkpoint_lineage(self, aggregate_digest: str) -> CheckpointLineageGraph:
        """Return the candidate's checkpoint lineage (#2835).

        Base model, then this round's manifest, its aggregate and the released
        adapter, whose node digest is the candidate digest.
        """

        return CheckpointLineageGraph(
            [
                CheckpointLineageNode(SYNTHETIC_MODEL_DIGEST, "base_model"),
                CheckpointLineageNode(
                    self.manifest.digest, "round_manifest", (SYNTHETIC_MODEL_DIGEST,)
                ),
                CheckpointLineageNode(
                    aggregate_digest, "aggregate", (self.manifest.digest,)
                ),
                CheckpointLineageNode(
                    self.candidate_digest(aggregate_digest),
                    "released_adapter",
                    (aggregate_digest,),
                ),
            ]
        )

    def _dp_mechanism(self) -> FederatedDpMechanism:
        """Return a fresh DP mechanism; each one authorizes a single release."""

        return FederatedDpMechanism.from_round_manifest(
            self.manifest,
            profile=PROFILE,
            declaration=self.declaration,
            encoding=self.codec,
            secure_aggregation=self.parameters,
        )

    def _cached(self, request: FederatedPortRequest) -> Any:
        return self._results.get(request.operation_id)

    def _store(self, request: FederatedPortRequest, result: Any) -> Any:
        self._results[request.operation_id] = result
        return result

    # -- enrollment port ---------------------------------------------------

    def enroll(self, request: FederatedPortRequest) -> FederatedEnrollmentResult:
        if (cached := self._cached(request)) is not None:
            return cached
        refs = []
        for site in self.sites:
            code = self._admission_code(site, request.round_index)
            if code is not None:
                self.exclusions[code] += 1
                continue
            refs.append(site.participant_ref)
        result = FederatedEnrollmentResult(
            status=FederatedPortStatus.COMPLETED,
            participant_refs=tuple(sorted(refs)),
            evidence_digest=_digest_json(
                {"refs": sorted(refs), "ledger": self.authority.ledger.head_digest}
            ),
        )
        return self._store(request, result)

    def _admission_code(self, site: _Site, round_index: int) -> str | None:
        participation = self.consent.check_participation(
            site_ref=site.budget_ref,
            round_index=round_index,
            consent_scope=CONSENT_SCOPE,
        )
        decision = compile_training_use_policy(
            with_withdrawal_tags(_TERMS, participation)
        ).preflight(
            TrainingUseRequest(
                stage="training",
                task="deid",
                model_family="clinical-encoder",
                round_index=round_index,
            )
        )
        if not decision.allowed:
            return decision.reason_codes[0]
        report = check_enrollment_compatibility(
            site.capabilities,
            profile=PROFILE,
            manifest=self.manifest,
            accountant_schema_version=RDP_ACCOUNTANT_SCHEMA_VERSION,
        )
        if not report.accepted:
            return report.reason_codes[0]
        round_keys, credential = identity.issue_round_credential(
            site.keys,
            enrollment_id=site.enrollment_id,
            round_id=self.manifest.digest,
            profile=PROFILE,
            capabilities=_capabilities(),
            issued_at=self._now(),
            valid_for=86_400,
            round_keys=self._keys(f"site/{site.index}/round/{self.manifest.digest}"),
        )
        try:
            pseudonym = self.verifier.admit(credential)
        except wire.FederatedTransportError as error:
            return error.code
        site.round_keys, site.credential = round_keys, credential
        site.participant_ref = _digest(f"coordinator-participant/{pseudonym}")
        site.endpoint, coordinator_end = wire.LoopbackTransport.pair()
        site.coordinator_end = coordinator_end
        self._by_ref[site.participant_ref] = site
        self._by_pseudonym[pseudonym] = site
        return None

    # -- training (dispatch) port ------------------------------------------

    def dispatch(self, request: FederatedPortRequest) -> FederatedPortResult:
        if (cached := self._cached(request)) is not None:
            return cached
        enrolled = [self._by_ref[ref] for ref in request.participant_refs]
        for site in enrolled:
            name = site.credential.pseudonym
            client = RecoverableSecureAggregationClient(
                self.parameters,
                name,
                masking_seed=self._bytes(f"mask/{site.index}"),
                self_mask_seed=self._bytes(f"self-mask/{site.index}"),
                share_seed=self._bytes(f"share/{site.index}"),
                coefficient_seed=self._bytes(f"coefficient/{site.index}"),
            )
            self._clients[name] = client
            self._secagg.add_advertisement(client.advertisement, sender=name)
            self._secagg.add_share_advertisement(
                client.share_advertisement, sender=name
            )
        sharing = self._secagg.close_sharing_roster()
        for name, client in self._clients.items():
            for share in client.share_secrets(sharing):
                self._secagg.add_encrypted_share(share, sender=name)
        self._roster = self._secagg.close_masking_roster()
        for name in self._roster.participants:
            self._clients[name].receive_shares(self._secagg.shares_for(name))
        for site in enrolled:
            if site.index not in self.plan.dropouts:
                self._submit(site)
        result = FederatedPortResult(
            status=FederatedPortStatus.COMPLETED, evidence_digest=self._roster.digest
        )
        return self._store(request, result)

    def _submit(self, site: _Site) -> None:
        delta, metadata, report_digest = train_site_update(
            self.manifest, self.plan.seed, site.index
        )
        name = site.credential.pseudonym
        share = self._dp_mechanism().client_noise_share(
            self.codec.encode_update(_dense(delta)),
            participant_id=name,
            clipping=FederatedClippingAttestation(
                clipping_norm=self.manifest.privacy.clipping_norm,
                clipped_updates=1,
                evidence_digest=report_digest,
            ),
            randomness=FederatedDpRandomness.for_testing(
                int.from_bytes(self._bytes(f"dp-noise/{site.index}")[:8], "big")
            ),
        )
        self._sent_receipts[name] = share.receipt
        masked = self._clients[name].mask(share.values, self._roster)
        kind = self.plan.malicious.get(site.index)
        metadata_record = metadata.to_dict()
        masked_bytes = masked.to_bytes()
        if kind == "foreign_model":
            metadata_record["model_digest"] = "sha256:" + "b" * 64
        elif kind == "schema_mismatch":
            metadata_record["schema_version"] = (
                "openmed.training.federated_update_metadata.v2"
            )
        elif kind == "truncated_update":
            masked_bytes = masked_bytes[: len(masked_bytes) // 2]
        payload = json.dumps(
            {
                "metadata": metadata_record,
                "masked_update": base64.b64encode(masked_bytes).decode("ascii"),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
        envelope = self._seal(site, payload)
        if kind == "tampered_envelope":
            fields = {
                name: getattr(envelope, name) for name in envelope.__dataclass_fields__
            }
            envelope = wire.FederatedEnvelope(**{**fields, "payload": payload[:-1]})
        site.endpoint.send(envelope.to_bytes())
        if self.plan.replay:
            site.endpoint.send(envelope.to_bytes())
        if self.plan.resubmit:
            site.endpoint.send(self._seal(site, payload).to_bytes())

    def _seal(self, site: _Site, payload: bytes) -> Any:
        sequence, site.sequence = site.sequence, site.sequence + 1
        return wire.seal_envelope(
            site.round_keys,
            site.credential,
            recipient=self._coordinator_pseudonym,
            message_type="masked_update",
            payload=payload,
            sequence=sequence,
            issued_at=self._now(),
            valid_for=ENVELOPE_LIFETIME,
            nonce=self._nonce(f"envelope/{site.index}/{sequence}"),
        )

    # -- transport port ----------------------------------------------------

    @property
    def pending_messages(self) -> int:
        """Return how many delivered envelopes the coordinator has not polled."""

        self._drain()
        return len(self._inbox)

    def _drain(self) -> None:
        batch = []
        for site in self.sites:
            end = site.coordinator_end
            while end is not None and (message := end.receive()) is not None:
                batch.append(message)
        if self.plan.reorder:
            batch.reverse()
        self._inbox.extend(batch)

    def poll(self, request: Any) -> tuple[FederatedContribution, ...]:
        self._drain()
        batch, self._inbox = self._inbox[: request.limit], self._inbox[request.limit :]
        contributions = []
        for message in batch:
            contribution = self._open_envelope(message)
            if contribution is not None:
                contributions.append(contribution)
        return tuple(contributions)

    def _open_envelope(self, message: bytes) -> FederatedContribution | None:
        try:
            accepted = self.verifier.accept(message)
        except wire.FederatedTransportError as error:
            self.rejections[error.code] += 1
            return None
        payload = json.loads(accepted.payload)
        record = payload["metadata"]
        check = check_artifact_import(record, family="federated_update_metadata")
        if not check.accepted:
            self.rejections[check.reason_codes[0]] += 1
            return None
        try:
            metadata = FederatedUpdateMetadata.from_dict(
                record, policy=self.manifest.update_policy
            )
        except FederatedUpdateMetadataError:
            self.rejections["invalid_metadata"] += 1
            return None
        try:
            masked = MaskedUpdate.from_bytes(
                base64.b64decode(payload["masked_update"]), parameters=self.parameters
            )
        except SecureAggregationError as error:
            self.rejections[error.code] += 1
            return None
        site = self._by_pseudonym[accepted.sender]
        if masked.participant_id != accepted.sender:
            self.rejections["sender_mismatch"] += 1
            return None
        self._masked.setdefault(site.participant_ref, masked)
        self._receipts.setdefault(accepted.sender, self._sent_receipts[accepted.sender])
        return FederatedContribution(
            participant_ref=site.participant_ref,
            manifest_digest=self.manifest.digest,
            update=metadata,
        )

    # -- dropout recovery and aggregation ports ----------------------------

    def recover(self, request: FederatedPortRequest) -> FederatedPortResult:
        if (cached := self._cached(request)) is not None:
            return cached
        try:
            self._prepare_unmask(request.participant_refs, request.dropped_refs)
        except SecureAggregationError as error:
            result = FederatedPortResult(
                status=FederatedPortStatus.REFUSED, reason=error.code
            )
            return self._store(request, result)
        result = FederatedPortResult(
            status=FederatedPortStatus.COMPLETED, evidence_digest=self._unmask.digest
        )
        return self._store(request, result)

    def _prepare_unmask(
        self, enrolled: tuple[str, ...], dropped: tuple[str, ...]
    ) -> None:
        if self._unmask is not None:
            return
        for ref in sorted(set(enrolled) - set(dropped)):
            site = self._by_ref[ref]
            self._secagg.add_masked_update(
                self._masked[ref], sender=site.credential.pseudonym
            )
        self._accepted_digests = accepted_update_digests(self._secagg.masked_updates)
        self._unmask = self._secagg.unmask_request()
        for name in self._unmask.survivors:
            answer = self._clients[name].reveal_shares(self._unmask)
            self._secagg.add_share_reveal(answer, sender=name)

    def aggregate(self, request: FederatedPortRequest) -> FederatedPortResult:
        if (cached := self._cached(request)) is not None:
            return cached
        enrolled = tuple(
            sorted(set(request.participant_refs) | set(request.dropped_refs))
        )
        try:
            self._prepare_unmask(enrolled, request.dropped_refs)
            aggregate = self._secagg.finalize()
        except SecureAggregationError as error:
            result = FederatedPortResult(
                status=FederatedPortStatus.REFUSED, reason=error.code
            )
            return self._store(request, result)
        self.decoded_sum = self.codec.decode_aggregate(aggregate).values
        self._tree = AggregateCommitmentTree.build(
            parameters=self.parameters,
            roster=self._roster,
            accepted=self._accepted_digests,
            aggregate=aggregate,
        )
        if self.plan.tamper_aggregate:
            head, *tail = aggregate.values
            aggregate = replace(
                aggregate, values=((head + 1) % self.parameters.modulus, *tail)
            )
        self._aggregate = aggregate
        result = FederatedPortResult(
            status=FederatedPortStatus.COMPLETED, evidence_digest=aggregate.digest
        )
        return self._store(request, result)

    def aggregate_mean(self) -> list[float]:
        """Return the decoded mean update of the last aggregate."""

        count = self._aggregate.contributor_count
        return [value / count for value in self.decoded_sum]

    @property
    def commitment(self) -> Any:
        """Return the aggregate commitment, once aggregated."""

        return None if self._tree is None else self._tree.commitment

    @property
    def recovered_count(self) -> int:
        """Return how many dropped members recovery unmasked."""

        return 0 if self._aggregate is None else len(self._aggregate.recovered)

    # -- commitment port ---------------------------------------------------

    def verify(self, request: FederatedPortRequest) -> FederatedPortResult:
        if (cached := self._cached(request)) is not None:
            return cached
        try:
            verify_aggregate_commitment(
                self._tree.commitment,
                parameters=self.parameters,
                roster=self._roster,
                accepted=self._accepted_digests,
                aggregate=self._aggregate,
            )
        except AggregateCommitmentError as error:
            result = FederatedPortResult(
                status=FederatedPortStatus.REFUSED, reason=error.code
            )
            return self._store(request, result)
        result = FederatedPortResult(
            status=FederatedPortStatus.COMPLETED,
            evidence_digest=self._tree.commitment.digest,
        )
        return self._store(request, result)

    # -- site budget port --------------------------------------------------

    def reserve(self, request: FederatedPortRequest) -> FederatedPortResult:
        if (cached := self._cached(request)) is not None:
            return cached
        participants = {
            self._by_ref[ref].budget_ref: self._site_accountants[
                self._by_ref[ref].budget_ref
            ]
            for ref in request.participant_refs
        }
        try:
            receipt = self.budgets.reserve(
                round_ref=request.operation_id,
                round_index=request.round_index,
                participants=participants,
            )
        except SiteBudgetRefused as error:
            result = FederatedPortResult(
                status=FederatedPortStatus.REFUSED,
                reason=error.receipt.refusal_code.value,
            )
            return self._store(request, result)
        committed = self.budgets.commit(request.operation_id)
        for accountant in participants.values():
            accountant.completed.add(request.round_index)
        result = FederatedPortResult(
            status=FederatedPortStatus.COMPLETED, evidence_digest=committed.digest
        )
        assert receipt.round_ref == request.operation_id
        return self._store(request, result)

    # -- accounting port (durable ledger) ----------------------------------

    def _read_ledger(self) -> dict[str, Any]:
        return json.loads(self.ledger_path.read_text(encoding="ascii"))

    def _write_ledger(self, ledger: dict[str, Any]) -> None:
        temporary = self.ledger_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(ledger, sort_keys=True), encoding="ascii")
        os.replace(temporary, self.ledger_path)

    def _round(self, entry: Mapping[str, Any]) -> FederatedRenyiRound:
        return FederatedRenyiRound(
            round_index=entry["round_index"],
            sampling_rate=entry["sampling_rate"],
            clipping_norm=entry["clipping_norm"],
            noise_multiplier=entry["noise_multiplier"],
        )

    def charge(self, request: FederatedPortRequest) -> FederatedPortResult:
        ledger = self._read_ledger()
        for entry in ledger["rounds"]:
            if entry["operation_id"] == request.operation_id:
                return FederatedPortResult(
                    status=FederatedPortStatus.COMPLETED,
                    evidence_digest=entry["report_digest"],
                )
        enrolled = tuple(
            sorted(set(request.participant_refs) | set(request.dropped_refs))
        )
        try:
            self._prepare_unmask(enrolled, request.dropped_refs)
        except SecureAggregationError as error:
            return FederatedPortResult(
                status=FederatedPortStatus.REFUSED, reason=error.code
            )
        privacy = self.manifest.privacy
        accountant = _LedgerAccountant(
            RenyiFederationPolicy(
                max_epsilon=privacy.target_epsilon, max_delta=privacy.target_delta
            ),
            [self._round(entry) for entry in ledger["rounds"]],
        )
        survivors = self._unmask.survivors
        try:
            self.dp_evidence = self._dp_mechanism().authorize_distributed_release(
                self._unmask,
                receipts=[self._receipts[name] for name in survivors],
                clipping=FederatedClippingAttestation(
                    clipping_norm=privacy.clipping_norm,
                    clipped_updates=len(survivors),
                    evidence_digest=_digest_json(
                        sorted(self._accepted_digests.values())
                    ),
                ),
                accountant=accountant,
            )
        except FederatedDpError as error:
            return FederatedPortResult(
                status=FederatedPortStatus.REFUSED,
                reason=accountant.refusal or error.code,
            )
        report_digest = fingerprint_accounting_report(accountant.report)
        ledger["rounds"].append(
            {
                "operation_id": request.operation_id,
                **accountant.charged,
                "report_digest": report_digest,
                "dp_evidence_digest": self.dp_evidence.digest,
            }
        )
        self._write_ledger(ledger)
        if self.plan.crash_after_charge and not self._crashed:
            self._crashed = True
            raise SimulatedCrash()
        return FederatedPortResult(
            status=FederatedPortStatus.COMPLETED, evidence_digest=report_digest
        )

    @property
    def privacy_charges(self) -> int:
        """Return how many rounds this run charged to the durable ledger."""

        return len(self._read_ledger()["rounds"]) - self.plan.prior_rounds

    def privacy_report(self) -> Any:
        """Return the accountant's report over every charged round."""

        rounds = [self._round(entry) for entry in self._read_ledger()["rounds"]]
        return account_federated_rounds(
            rounds, delta=self.manifest.privacy.target_delta
        )

    # -- evaluation port ----------------------------------------------------

    def evaluate(self, request: FederatedPortRequest) -> FederatedEvaluationResult:
        if (cached := self._cached(request)) is not None:
            return cached
        candidate = self.candidate_digest(request.aggregate_digest)
        recall = {
            "proceed": [0.96, 0.96, 0.96],
            "hold": [0.90, 0.95, 0.95],
            "rollback": [0.95, 0.70, 0.95],
        }[self.plan.evaluation]
        baseline_digest = _digest(f"{self.plan.seed}/baseline")
        baselines = self._sealed_round(baseline_digest, "baseline", [0.95] * 3)
        current = self._sealed_round(candidate, "candidate", recall)
        policy = drift.CrossSiteDriftPolicy(
            rules=(
                drift.DriftMetricRule(RECALL, tolerance=0.01, critical=True),
                drift.DriftMetricRule(UTILITY, tolerance=0.02),
            ),
            minimum_reporting_sites=3,
        )
        report = drift.detect_cross_site_drift(
            current, baselines, policy=policy, verifier=self._keyring
        )
        self.sealed_results, self.drift_report = current, report
        outcome = {
            drift.DriftAction.PROCEED: FederatedEvaluationOutcome.PASSED,
            drift.DriftAction.REVIEW: FederatedEvaluationOutcome.REVIEW_REQUIRED,
            drift.DriftAction.HOLD: FederatedEvaluationOutcome.REVIEW_REQUIRED,
            drift.DriftAction.ROLLBACK: FederatedEvaluationOutcome.FAILED,
        }[report.action]
        result = FederatedEvaluationResult(
            outcome=outcome, evidence_digest=report.report_digest
        )
        return self._store(request, result)

    def _sealed_round(
        self, model_digest: str, scenario: str, recall: list[float]
    ) -> tuple[Any, ...]:
        holdout, scorer, environment = (
            _digest(f"{self.plan.seed}/{name}") for name in ("holdout", "scorer", "env")
        )
        charter_digest = _digest(f"{self.plan.seed}/charter")
        charter = sealed.SealedCharterTerms(
            charter_digest, frozenset({RECALL, UTILITY}), 50
        )
        results = []
        for index, site_recall in enumerate(recall):
            evaluation_request = sealed.SealedEvaluationRequest(
                request_nonce=_digest(
                    f"{self.plan.seed}/{scenario}/{index}/{model_digest}"
                ),
                model_digest=model_digest,
                model_signature=self._coordinator_key.sign(
                    sealed.sealed_model_signing_payload(model_digest)
                ),
                holdout_commitment_digest=holdout,
                charter_digest=charter_digest,
                scorer_digest=scorer,
                metrics=(
                    sealed.SealedMetricSpec(RECALL),
                    sealed.SealedMetricSpec(UTILITY),
                ),
                minimum_group_size=50,
                expected_environment_digest=environment,
            )
            site = _SealedSite(
                model_digest,
                holdout,
                scorer,
                environment,
                {
                    RECALL: site_recall,
                    UTILITY: 0.82 if scenario == "candidate" else 0.80,
                },
            )
            client = sealed.SealedFederatedClient(
                model=site,
                holdout=site,
                scorer=site,
                environment=site,
                charter=charter,
                model_verifier=self._coordinator_key,
                signer=self._evaluator_keys[index],
                evaluator_digest=self._evaluators[index],
                ledger=self._sealed_ledgers[index],
            )
            result = client.evaluate(evaluation_request)
            check = sealed.verify_sealed_evaluation_result(
                result,
                verifier=self._keyring,
                request=evaluation_request,
                trusted_evaluator_digests=self._evaluators,
            )
            if not check.valid:
                raise AssertionError("sealed result did not verify")
            results.append(result)
        return tuple(results)

    # -- evidence port -----------------------------------------------------

    def record(self, request: FederatedPortRequest) -> FederatedPortResult:
        if (cached := self._cached(request)) is not None:
            return cached
        enrolled = len(request.participant_refs) + len(request.dropped_refs)
        status = build_federated_round_status(
            state=FederatedRoundState.EVALUATING,
            participant_count=enrolled,
            completed_participant_count=len(request.participant_refs),
            required_quorum=QUORUM,
            minimum_group_size=QUORUM,
            aggregate_digest_refs=(request.aggregate_digest,),
        )
        privacy_digest = self._read_ledger()["rounds"][-1]["report_digest"]
        passed = self.drift_report.action is drift.DriftAction.PROCEED
        items = [
            (round_evidence.ROUND_MANIFEST, self.manifest.digest,
             FEDERATED_ROUND_MANIFEST_SCHEMA_VERSION, "recorded"),
            (round_evidence.CLIENT_QUORUM, _digest(status.to_json()),
             FEDERATED_ROUND_STATUS_SCHEMA_VERSION, "met"),
            (round_evidence.PRIVACY_ACCOUNT, privacy_digest,
             RDP_ACCOUNTANT_SCHEMA_VERSION, "within_budget"),
            (round_evidence.AGGREGATE_COMMITMENT, self._tree.commitment.digest,
             AGGREGATE_COMMITMENT_SCHEMA_VERSION, "recorded"),
            (round_evidence.TEST_RESULTS, self.drift_report.report_digest,
             drift.CROSS_SITE_DRIFT_REPORT_SCHEMA_VERSION,
             "passed" if passed else "failed"),
            (round_evidence.FINAL_CHECKPOINT,
             self.candidate_digest(request.aggregate_digest),
             "openmed.synthetic.checkpoint.v1", "recorded"),
        ]  # fmt: skip
        unsigned = round_evidence.build_private_round_evidence(
            [round_evidence.RoundEvidenceItem(*item) for item in items],
            round_index=request.round_index,
            issued_at=EVIDENCE_ISSUED_AT,
        )
        signed = round_evidence.sign_private_round_evidence(
            unsigned, self._evidence_keys
        )
        self.evidence = signed
        self.stored_evidence = signed.to_dict()
        if self.plan.tamper_evidence:
            entries = self.stored_evidence["evidence"]
            position = next(
                index
                for index, entry in enumerate(entries)
                if entry["evidence_type"] == round_evidence.PRIVACY_ACCOUNT
            )
            entries[position]["digest"] = _digest("rewritten privacy account")
        result = FederatedPortResult(
            status=FederatedPortStatus.COMPLETED, evidence_digest=signed.evidence_digest
        )
        return self._store(request, result)

    def verify_stored_evidence(self) -> str:
        """Verify the stored round evidence; return the verification code."""

        return round_evidence.verify_private_round_evidence(
            self.stored_evidence,
            self._evidence_keys,
            expected_manifest_digest=self.manifest.digest,
        ).reason_code

    # -- promotion review and port ----------------------------------------

    def review_promotion(
        self,
        aggregate_digest: str,
        *,
        approve: bool = True,
        accept_seeded_dp: bool = True,
    ) -> Any:
        """Run the promotion gate (#2880) as a reviewer and keep its decision.

        Args:
            aggregate_digest: Aggregate the candidate was built from.
            approve: Whether the reviewer approves the assessed gate digest.
            accept_seeded_dp: Treat DP evidence whose only ineligibility is
                the seeded sampler stand-in (``test_randomness``) as eligible.
                ``False`` gives the production behaviour: the gate holds.
        """

        candidate = self.candidate_digest(aggregate_digest)
        policy = promotion.PrivateModelPromotionPolicy(
            metric_floors=(
                promotion.PromotionMetricFloor(
                    RECALL, promotion.PromotionLane.PRIVACY, 0.80
                ),
                promotion.PromotionMetricFloor(
                    UTILITY, promotion.PromotionLane.UTILITY, 0.70
                ),
            ),
            epsilon_budget=self.manifest.privacy.target_epsilon,
            delta_budget=self.manifest.privacy.target_delta,
            minimum_sealed_sites=3,
        )
        report = self.privacy_report()
        releases = [] if self.dp_evidence is None else [self.dp_evidence]
        if accept_seeded_dp:
            releases = [_SeededSamplerStandIn(release) for release in releases]
        account = promotion.privacy_account_from_dp_releases(
            report_digest=fingerprint_accounting_report(report),
            epsilon_spent=report.epsilon,
            delta_spent=report.delta,
            releases=releases,
            subject_digest=candidate,
        )
        assurance = [
            _StoredRoundEvidence(self, candidate),
            _ConsentEvidence(self.consent, candidate),
            SimpleNamespace(
                verify=lambda: True,
                evidence_kind="policy_receipt",
                subject_digest=candidate,
                evidence_digest=self.evidence.to_policy_receipt().receipt_digest,
            ),
            promotion.checkpoint_lineage_evidence(
                self.checkpoint_lineage(aggregate_digest), candidate_digest=candidate
            ),
        ] + [
            # Not in this tree yet: the environment lock (#2878) and licence
            # evidence are placeholders.
            SimpleNamespace(
                verify=lambda: True,
                evidence_kind=kind,
                subject_digest=candidate,
                evidence_digest=_digest(f"{self.plan.seed}/{kind}"),
            )
            for kind in ("environment_lock", "license")
        ]

        def decide(approval: Any = None, signer: Any = None) -> Any:
            return promotion.decide_private_model_promotion(
                candidate_digest=candidate,
                policy=policy,
                sealed_results=self.sealed_results,
                sealed_verifier=self._keyring,
                drift_report=self.drift_report,
                privacy_account=account,
                memorization=promotion.MemorizationEvidenceRecord(
                    _digest(f"{self.plan.seed}/memorization"), candidate, False
                ),
                assurance_evidence=assurance,
                approval=approval,
                signer=signer,
            )

        assessment = decide()
        approval = None
        if approve:
            approval = SimpleNamespace(
                verify=lambda: True,
                approval_digest=_digest(f"approval/{assessment.gate_digest}"),
                subject_digest=candidate,
                gate_digest=assessment.gate_digest,
            )
        decision = decide(approval, self.authority_key)
        self._decisions[decision.decision_id] = decision
        return decision

    def authorize(self, request: FederatedPortRequest) -> FederatedPortResult:
        if (cached := self._cached(request)) is not None:
            return cached
        decision = self._decisions.get(request.decision_ref)
        if decision is None:
            reason = "unknown_decision"
        else:
            check = promotion.verify_private_model_promotion_decision(
                decision,
                candidate_digest=self.candidate_digest(request.aggregate_digest),
                verifier=self.authority_key,
            )
            if not check.valid:
                reason = check.reason_codes[0]
            elif not decision.promoted:
                reason = "decision_not_promote"
            else:
                reason = None
        result = FederatedPortResult(
            status=FederatedPortStatus.REFUSED
            if reason
            else FederatedPortStatus.COMPLETED,
            evidence_digest=None if reason else request.decision_ref,
            reason=reason,
        )
        return self._store(request, result)

    # -- outputs -------------------------------------------------------------

    def outputs(self, coordinator: FederatedRoundCoordinator) -> str:
        """Return every artifact the round wrote, for leakage scans."""

        parts = [
            (self.directory / "round" / "journal.jsonl").read_text(encoding="ascii"),
            (self.directory / "round" / "lifecycle.json").read_text(encoding="ascii"),
            coordinator.status().to_json(),
            self.ledger_path.read_text(encoding="ascii"),
            self.consent.to_json(),
            self.authority.ledger.to_json(),
            json.dumps([receipt.to_dict() for receipt in self.budgets.receipts]),
            json.dumps(dict(self.exclusions)),
            json.dumps(dict(self.rejections)),
        ]
        if self.stored_evidence is not None:
            parts.append(json.dumps(self.stored_evidence))
        if self.drift_report is not None:
            parts.append(
                json.dumps(self.drift_report.participant_summary(), default=str)
            )
        parts.extend(decision.to_json() for decision in self._decisions.values())
        if self.commitment is not None:
            parts.append(self.commitment.to_json())
        return "\n".join(parts)


class _BudgetRefused(Exception):
    """The ledger accountant refuses a round; the DP mechanism fails closed."""


class _LedgerAccountant:
    """DP-mechanism accountant over the Renyi accountant and the durable ledger."""

    def __init__(self, policy: RenyiFederationPolicy, schedule: list[Any]) -> None:
        self._policy = policy
        self._schedule = schedule
        self.refusal: str | None = None
        self.report: Any = None
        self.charged: dict[str, Any] = {}

    def charge(self, charge: Any) -> Any:
        fields = charge.renyi_round()
        decision = evaluate_federation_round(
            self._policy, self._schedule, FederatedRenyiRound(**fields)
        )
        if not decision.allowed:
            self.refusal = decision.reason_code
            raise _BudgetRefused()
        self.report, self.charged = decision.report, fields
        return decision.report


@dataclass
class _RenyiSiteAccountant:
    """SiteRoundAccountant adapter over the Renyi accountant (none ships)."""

    clipping_norm: float
    noise_multiplier: float
    delta: float
    completed: set[int] = field(default_factory=set)

    def _epsilon(self, indices: set[int]) -> float:
        rounds = [
            FederatedRenyiRound(index, 1.0, self.clipping_norm, self.noise_multiplier)
            for index in sorted(indices)
        ]
        return account_federated_rounds(rounds, delta=self.delta).epsilon

    def epsilon_spent(self) -> float:
        return self._epsilon(self.completed)

    def epsilon_projected(self, round_indices: Any) -> float:
        return self._epsilon(self.completed | set(round_indices))


class _KeyRing:
    """Sealed-signature verifier that dispatches on the key id."""

    def __init__(self, keys: list[Any]) -> None:
        self._keys = {key.key_id: key for key in keys}

    def verify(self, payload: bytes, signature: Any) -> bool:
        key = self._keys.get(signature.key_id)
        return key is not None and key.verify(payload, signature)


class _SealedSite:
    """Fake model, holdout, scorer and environment for one evaluation site.

    The model under evaluation is a fake: adapter materialization (#3690) is
    not in this tree, so scores are fixed per scenario.
    """

    def __init__(
        self,
        model_digest: str,
        holdout: str,
        scorer: str,
        environment: str,
        scores: dict[str, float],
    ) -> None:
        self.artifact_digest = model_digest
        self.commitment_digest = holdout
        self.scorer_digest = scorer
        self.lock_digest = environment
        self._scores = scores

    def iter_cases(self) -> Any:
        return iter(range(200))

    def predict(self, case: object) -> dict[str, float]:
        return dict(self._scores)

    def score(self, case: object, prediction: Any) -> Any:
        return prediction


@dataclass(frozen=True)
class _SeededSamplerStandIn:
    """DP release evidence with the seeded-sampler stand-in accepted.

    The suite draws distributed noise from the DP mechanism's seeded test
    randomness in place of the exact discrete Gaussian sampler (#4213), so
    the release is ineligible with the single reason ``test_randomness`` and
    the promotion gate holds it, as production must. This stand-in reports
    such a release eligible so the rest of the promotion path runs; any other
    ineligibility passes through unchanged.
    """

    evidence: Any

    @property
    def digest(self) -> str:
        return self.evidence.digest

    @property
    def eligible(self) -> bool:
        return self.evidence.eligible is True or tuple(
            self.evidence.ineligibility_reasons
        ) == ("test_randomness",)

    @property
    def ineligibility_reasons(self) -> tuple[str, ...]:
        return () if self.eligible else tuple(self.evidence.ineligibility_reasons)


class _StoredRoundEvidence:
    """Round-evidence assurance that verifies the stored, signed record."""

    evidence_kind = "round_evidence"

    def __init__(self, federation: SyntheticFederation, candidate: str) -> None:
        self._federation = federation
        self.evidence_digest = federation.evidence.evidence_digest
        self.subject_digest = federation.evidence.item(
            round_evidence.FINAL_CHECKPOINT
        ).digest
        if self.subject_digest != candidate:
            raise AssertionError("round evidence names another checkpoint")

    def verify(self) -> bool:
        federation = self._federation
        return (
            federation.verify_stored_evidence() == "verified"
            and federation.evidence.decision == round_evidence.ACCEPTED
        )


class _ConsentEvidence:
    """Consent assurance: the withdrawal register's hash chain must verify."""

    evidence_kind = "consent"

    def __init__(self, register: ConsentWithdrawalRegister, candidate: str) -> None:
        self._payload = register.to_dict()
        self.evidence_digest = _digest_json(self._payload)
        self.subject_digest = candidate

    def verify(self) -> bool:
        ConsentWithdrawalRegister.from_dict(self._payload)
        return True


# -- Driving a round -----------------------------------------------------------------


@dataclass
class FederationRun:
    """The outcome of one driven round."""

    federation: SyntheticFederation
    coordinator: FederatedRoundCoordinator
    decision: Any = None

    def summary(self) -> dict[str, Any]:
        """Return the value-free commitment summary of the run."""

        federation, status = self.federation, self.coordinator.status()
        commitment = federation.commitment
        return {
            "manifest_digest": federation.manifest.digest,
            "state": status.state.value,
            "reason_code": status.reason_code.value if status.reason_code else None,
            "detail": status.detail,
            "enrolled_count": status.enrolled_count,
            "accepted_count": status.accepted_count,
            "recovered_count": federation.recovered_count,
            "aggregate_digest": status.aggregate_digest,
            "commitment_digest": None if commitment is None else commitment.digest,
            "privacy_charges": federation.privacy_charges,
            "codec_digest": federation.codec.digest,
            "mechanism_combination": federation.mechanism_decision.reviewed_combination,
            "dp_evidence_digest": (
                None
                if federation.dp_evidence is None
                else federation.dp_evidence.digest
            ),
            "privacy_report_digest": fingerprint_accounting_report(
                federation.privacy_report()
            ),
            "site_budget_receipts": len(federation.budgets.receipts),
            "evidence_digest": (
                None
                if federation.evidence is None
                else federation.evidence.evidence_digest
            ),
            "drift_report_digest": (
                None
                if federation.drift_report is None
                else federation.drift_report.report_digest
            ),
            "decision_id": None if self.decision is None else self.decision.decision_id,
            "decision_outcome": (
                None if self.decision is None else self.decision.outcome.value
            ),
            "exclusions": dict(sorted(federation.exclusions.items())),
            "rejections": dict(sorted(federation.rejections.items())),
            "journal_head": status.journal_head,
        }


ACCEPTANCE_PLAN: Final = ChaosPlan(
    dropouts=frozenset({2}), reorder=True, replay=True, resubmit=True
)
"""The plan the acceptance script runs: one dropout and a disorderly network."""


def start_federation(directory: Path, plan: ChaosPlan | None = None) -> FederationRun:
    """Build the federation and open its coordinator without driving it."""

    federation = SyntheticFederation(directory, plan)
    return FederationRun(federation, federation.open_coordinator())


def drive_federation(
    run: FederationRun,
    *,
    promote: bool = True,
    approve: bool = True,
    accept_seeded_dp: bool = True,
) -> FederationRun:
    """Drive a round from enrollment to the promotion review.

    A :class:`SimulatedCrash` raised by a port propagates; continue the round
    with :func:`resume_federation`. ``accept_seeded_dp`` is passed to
    :meth:`SyntheticFederation.review_promotion`.
    """

    return _drive(
        run,
        promote=promote,
        approve=approve,
        accept_seeded_dp=accept_seeded_dp,
        start=0.0,
    )


def run_federation(
    directory: Path,
    plan: ChaosPlan | None = None,
    *,
    promote: bool = True,
    approve: bool = True,
    accept_seeded_dp: bool = True,
) -> FederationRun:
    """Start and drive one seeded round."""

    return drive_federation(
        start_federation(directory, plan),
        promote=promote,
        approve=approve,
        accept_seeded_dp=accept_seeded_dp,
    )


def resume_federation(
    run: FederationRun,
    *,
    promote: bool = True,
    approve: bool = True,
    accept_seeded_dp: bool = True,
) -> FederationRun:
    """Reopen the coordinator after a crash and finish the round.

    The ports keep their state, as separate services would; only the
    coordinator process restarts.
    """

    run.coordinator = run.federation.open_coordinator()
    return _drive(
        run,
        promote=promote,
        approve=approve,
        accept_seeded_dp=accept_seeded_dp,
        start=run.federation.clock_hours,
    )


def _drive(
    run: FederationRun,
    *,
    promote: bool,
    approve: bool,
    accept_seeded_dp: bool,
    start: float,
) -> FederationRun:
    federation, coordinator = run.federation, run.coordinator
    for hours in (0.0, 1.25, 2.25, 3.25):
        if hours < start:
            continue
        federation.clock.at(hours)
        federation.clock_hours = hours
        status = coordinator.status()
        if status.suspended or coordinator.lifecycle.is_terminal:
            break
        coordinator.advance()
        while (
            hours < 2.0
            and coordinator.status().state is FederatedRoundState.COLLECTING
            and (coordinator.collect().accepted or federation.pending_messages)
        ):
            pass
    status = coordinator.status()
    if (
        promote
        and status.state is FederatedRoundState.EVALUATING
        and status.evaluation is FederatedEvaluationOutcome.PASSED
        and not status.suspended
    ):
        run.decision = federation.review_promotion(
            status.aggregate_digest, approve=approve, accept_seeded_dp=accept_seeded_dp
        )
        coordinator.promote(run.decision.decision_id)
    return run


# -- Plaintext screening lane --------------------------------------------------------


def screen_plaintext_updates(seed: str = "openmed-chaos-v1") -> dict[str, Any]:
    """Screen honest and malicious plaintext updates with #2824 and #2831.

    Under secure aggregation the coordinator never sees an individual update,
    so a protocol-valid masked update cannot be screened by any module in this
    tree. This lane runs the allowlist and the contribution verifier where
    they apply: on plaintext, clipped, noise-free updates.

    Returns:
        ``label -> {"allowlist": decision, "verifier": decision, "reasons": [...]}``.
    """

    manifest = chaos_manifest(noise=False, maximum_participants=2 * SITE_COUNT)
    policy = manifest.update_policy
    require_mechanism_compatibility(
        FederatedAggregationConfiguration(
            secure_aggregation="none",
            aggregation_rule="mean",
            clipping="client",
            contribution_scoring="per_client",
            noise="none",
        ),
        manifest=manifest,
        profile=PROFILE,
    )
    allowlist = FederatedUpdateAllowlist.from_manifest(manifest)
    updates = {
        f"site-{index}": train_site_update(manifest, seed, index)[:2]
        for index in range(SITE_COUNT)
    }

    def variant(label: str, transform: Any) -> tuple[dict[str, Any], Any]:
        delta, _ = updates[label]
        changed = _unflatten(
            transform(_flat(delta)), FederatedAdapterTensor.from_values
        )
        metadata = FederatedUpdateMetadata(
            model_digest=policy.model_digest,
            adapter_format="dense",
            parameters=policy.parameters,
            total_elements=_VECTOR_LENGTH,
            update_digest=adapter_update_digest(changed),
            clipped=True,
            policy=policy,
        )
        return changed, metadata

    attacks = {
        "scaled": variant("site-0", lambda values: [50 * v for v in values]),
        "sign_flipped": variant("site-1", lambda values: [-v for v in values]),
        "non_finite": variant("site-2", lambda values: [math.nan, *values[1:]]),
    }
    extra = dict(updates["site-3"][0])
    extra["base_model.encoder.weight"] = FederatedAdapterTensor.from_values(
        (2, 2), "float32", [0.01] * 4
    )
    outcome: dict[str, Any] = {}
    contributions = []
    for label, (delta, metadata) in {**updates, **attacks}.items():
        screening = allowlist.screen(delta)
        site_ref = _digest(f"{seed}/plaintext/{label}")
        contributions.append(
            (
                label,
                FederatedSiteContribution(
                    site_ref=site_ref,
                    metadata=metadata,
                    update=_unflatten(_flat(delta), FederatedDenseTensor),
                ),
            )
        )
        outcome[label] = {"allowlist": screening.decision.value}
    outcome["extra_parameter"] = {
        "allowlist": allowlist.screen(extra).decision.value,
        "reasons": [reason.value for reason in allowlist.screen(extra).reasons],
    }
    report = FederatedContributionVerifier(manifest).score(
        [contribution for _, contribution in contributions]
    )
    for label, contribution in contributions:
        score = report.score_for(contribution.site_ref)
        outcome[label]["verifier"] = score.decision.value
        outcome[label]["reasons"] = [reason.value for reason in score.reasons]
    outcome["report_digest"] = report.digest
    return outcome


__all__ = [
    "ACCEPTANCE_PLAN",
    "MALICIOUS_KINDS",
    "SITE_COUNT",
    "ChaosPlan",
    "FederationRun",
    "SyntheticFederation",
    "chaos_manifest",
    "drive_federation",
    "resume_federation",
    "run_federation",
    "screen_plaintext_updates",
    "start_federation",
    "train_site_update",
]

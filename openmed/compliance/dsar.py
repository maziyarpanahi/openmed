"""GDPR subject-access (Article 15) and erasure-companion (Article 17) export.

Under Article 15 a controller must produce all personal data held about a data
subject. When OpenMed maintains a cross-document surrogate vault, the data held
about a subject is the set of pseudonymous vault entries whose source surface
hashes to one of the subject's known identifier values.

The surrogate vault is keyed by ``(canonical_label, lang, text_hash)`` where
``text_hash`` is an HMAC of a single source surface; it has no subject grouping.
So this helper takes the *caller-provided* known identifier surfaces for the
subject (the values the controller already holds -- name, MRN, DOB, ...),
recomputes each ``text_hash`` through the existing vault configuration, and
selects only the vault entries whose hash matches. The package therefore
contains only data tied to the requested identifiers.

Export generation is recorded to an injected :class:`AuditSink`. With
:class:`~openmed.compliance.audit_chain.CoreAuditSink` each export and erasure
preview is a value-free event entry of the core audit chain, verified together
with de-identification reports. The payload carries counts, the subject
reference, category labels, content hashes and caller audit references only --
never raw PHI -- and is checked against the ``dsar.export`` and
``dsar.erasure_preview`` allowlists before it is hashed. The Article 17
companion lists what *would* be erased and is non-destructive by default.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from openmed.core.audit import stable_hash
from openmed.core.audit_chain import AuditEventEntry
from openmed.core.surrogate_vault import (
    JsonFileSurrogateStore,
    SurrogateKey,
    SurrogateVault,
)
from openmed.core.surrogate_vault_crypto import SurrogateVaultCrypto

from .audit_chain import AuditSink
from .withdrawal import ParticipantPlan

DSAR_ADVISORY = (
    "This subject-access export is assembled from caller-provided identifiers "
    "and the local surrogate vault. It does not verify the requester's identity "
    "or discover data outside OpenMed; review before release."
)

EXPORT_EVENT = "dsar.export"
ERASURE_PREVIEW_EVENT = "dsar.erasure_preview"


@dataclass(frozen=True)
class SubjectIdentifier:
    """One known identifier value the controller holds for the data subject."""

    surface: str
    label: str
    lang: str = "en"


@dataclass(frozen=True)
class DsarEntry:
    """A pseudonymous vault holding tied to the subject.

    Only the vault's privacy-safe fields are exposed: the canonical label, the
    HMAC ``text_hash``, and the surrogate. The raw source surface is never
    stored in the vault and never appears here.
    """

    canonical_label: str
    lang: str
    text_hash: str
    surrogate: str


@dataclass(frozen=True)
class DsarPackage:
    """A structured Article 15 subject-access package.

    ``audit_record`` is the core audit-chain event entry appended for the
    export when an ``audit_sink`` was passed.
    """

    subject_ref: str
    entries: tuple[DsarEntry, ...]
    categories: tuple[str, ...]
    audit_references: tuple[str, ...] = ()
    audit_record: AuditEventEntry | None = None


@dataclass(frozen=True)
class ErasurePlan:
    """A non-destructive Article 17 erasure companion.

    ``audit_record`` is the core audit-chain event entry appended for the
    preview when an ``audit_sink`` was passed.
    """

    subject_ref: str
    erasable: tuple[DsarEntry, ...]
    executed: bool = False
    audit_record: AuditEventEntry | None = None


def _subject_ref(text_hashes: Iterable[str]) -> str:
    """A stable, non-PHI reference derived from the subject's identifier hashes."""

    return stable_hash(sorted(set(text_hashes)))


def _identifier_keys(
    identifiers: Iterable[SubjectIdentifier], vault: SurrogateVault
) -> dict[SubjectIdentifier, SurrogateKey]:
    return {
        ident: vault.key_for(ident.surface, label=ident.label, lang=ident.lang)
        for ident in identifiers
    }


def _matching_entries(
    identifiers: Sequence[SubjectIdentifier],
    vault: SurrogateVault,
) -> tuple[tuple[DsarEntry, ...], frozenset[str]]:
    subject_keys = set(_identifier_keys(identifiers, vault).values())
    subject_hashes = {key.text_hash for key in subject_keys}
    entries = tuple(
        DsarEntry(
            canonical_label=entry.key.canonical_label,
            lang=entry.key.lang,
            text_hash=entry.key.text_hash,
            surrogate=entry.surrogate,
        )
        for entry in vault.entries()
        if entry.key in subject_keys
    )
    return entries, frozenset(subject_hashes)


def assemble_dsar_package(
    identifiers: Iterable[SubjectIdentifier],
    vault: SurrogateVault,
    *,
    audit_sink: AuditSink | None = None,
    audit_references: Iterable[str] = (),
) -> DsarPackage:
    """Assemble the Article 15 package for the subject's known identifiers.

    Only vault entries whose ``text_hash`` matches one of the recomputed
    identifier hashes are included. When ``audit_sink`` is provided, the export
    is recorded with counts / subject reference / hashes only (no raw PHI).

    Raises:
        AuditEventError: If ``audit_sink`` is a ``CoreAuditSink`` and an audit
            reference is not a label without whitespace. Nothing is recorded.
    """

    identifiers = list(identifiers)
    references = tuple(str(ref) for ref in audit_references)
    entries, subject_hashes = _matching_entries(identifiers, vault)
    subject_ref = _subject_ref(subject_hashes)
    categories = tuple(sorted({entry.canonical_label for entry in entries}))

    record: AuditEventEntry | None = None
    if audit_sink is not None:
        record = audit_sink.append(
            EXPORT_EVENT,
            {
                "subject_ref": subject_ref,
                "identifier_count": len(identifiers),
                "entry_count": len(entries),
                "categories": list(categories),
                "text_hashes": sorted(entry.text_hash for entry in entries),
                "audit_references": list(references),
            },
        )

    return DsarPackage(
        subject_ref=subject_ref,
        entries=entries,
        categories=categories,
        audit_references=references,
        audit_record=record,
    )


def render_dsar_summary(package: DsarPackage) -> str:
    """Render a deterministic human-readable summary of the package."""

    lines = [
        "GDPR Article 15 subject-access export",
        f"Subject reference: {package.subject_ref}",
        f"Records held: {len(package.entries)}",
        f"Categories: {', '.join(package.categories) or '(none)'}",
    ]
    for entry in package.entries:
        lines.append(
            f"  - {entry.canonical_label} [{entry.lang}] -> surrogate "
            f"{entry.surrogate!r} (hash {entry.text_hash})"
        )
    if package.audit_references:
        lines.append(f"Audit references: {', '.join(package.audit_references)}")
    lines.append(DSAR_ADVISORY)
    return "\n".join(lines)


def plan_erasure(
    package: DsarPackage,
    vault: SurrogateVault,
    *,
    audit_sink: AuditSink | None = None,
) -> ErasurePlan:
    """List what an Article 17 erasure would remove, without deleting anything.

    The companion is non-destructive by default: it returns the erasable
    holdings and leaves the vault untouched. ``vault`` is accepted so the plan
    reflects the live vault contents at preview time.
    """

    live_hashes = {entry.key.text_hash for entry in vault.entries()}
    erasable = tuple(
        entry for entry in package.entries if entry.text_hash in live_hashes
    )

    record: AuditEventEntry | None = None
    if audit_sink is not None:
        record = audit_sink.append(
            ERASURE_PREVIEW_EVENT,
            {
                "subject_ref": package.subject_ref,
                "erasable_count": len(erasable),
                "text_hashes": sorted(entry.text_hash for entry in erasable),
                "destructive": False,
            },
        )

    return ErasurePlan(
        subject_ref=package.subject_ref,
        erasable=erasable,
        executed=False,
        audit_record=record,
    )


__all__ = [
    "DSAR_ADVISORY",
    "EXPORT_EVENT",
    "ERASURE_PREVIEW_EVENT",
    "SubjectIdentifier",
    "DsarEntry",
    "DsarPackage",
    "ErasurePlan",
    "assemble_dsar_package",
    "render_dsar_summary",
    "plan_erasure",
    "VaultWithdrawalParticipant",
]


class VaultWithdrawalParticipant:
    """Erase DSAR-selected holdings from the live vault and an optional AES-SIV mirror."""

    def __init__(
        self,
        vault: SurrogateVault,
        identifiers: Iterable[SubjectIdentifier],
        *,
        encrypted_mapping: tuple[Path, SurrogateVaultCrypto] | None = None,
    ):
        self._vault = vault
        self._identifiers = tuple(identifiers)
        if not self._identifiers:
            raise ValueError("at least one known identifier is required")
        self._encrypted = encrypted_mapping
        self._verify_pairs: set[tuple[str, str]] = set()

    def _select(self, subject_ref_digest):
        keys = _identifier_keys(self._identifiers, self._vault)
        if _subject_ref(key.text_hash for key in keys.values()) != subject_ref_digest:
            raise ValueError("vault withdrawal subject mismatch")
        wanted = frozenset(keys.values())
        entries = tuple(entry for entry in self._vault.entries() if entry.key in wanted)
        candidates = set()
        pairs = {}
        if self._encrypted is not None:
            path, crypto = self._encrypted
            mapping = crypto.read(path)
            candidates = {
                (entry.surrogate, ident.surface)
                for entry in entries
                for ident, key in keys.items()
                if key == entry.key
            }
            pairs = {
                key: value for key, value in candidates if mapping.get(key) == value
            }
        plan = ParticipantPlan(
            len(entries),
            stable_hash(
                {
                    "subject": subject_ref_digest,
                    "entries": [entry.to_dict() for entry in entries],
                    "mirrored": sorted(pairs.items()),
                }
            ),
        )
        return plan, wanted, entries, pairs, candidates

    def plan(self, subject_ref_digest: str) -> ParticipantPlan:
        """Preview the same holdings as DSAR export and bind any mirrored copies."""
        return self._select(subject_ref_digest)[0]

    def apply(self, subject_ref_digest: str, plan: ParticipantPlan) -> int:
        """Remove confirmed mirrored copies before removing their vault index entries."""
        with self._vault.store.locked():
            return self._apply_locked(subject_ref_digest, plan)

    def _apply_locked(self, subject_ref_digest, plan):
        current, keys, entries, pairs, candidates = self._select(subject_ref_digest)
        if current != plan:
            raise ValueError("vault withdrawal selection changed")
        if self._encrypted is not None:
            path, crypto = self._encrypted
            self._verify_pairs.update(candidates)
            crypto.erase_selected(path, candidates=candidates, expected=pairs)
        return self._vault.store.erase_selected(keys, entries)

    def verify(self, subject_ref_digest: str) -> bool:
        """Re-select current vault entries and re-open the authenticated mirror."""
        current, keys, _, _, _ = self._select(subject_ref_digest)
        if current.count:
            return False
        # Selection uses the current key derivation. The vault still resolves
        # holdings stored under older derivations, so check the lookup too.
        if any(
            self._vault.get(ident.surface, label=ident.label, lang=ident.lang)
            is not None
            for ident in self._identifiers
        ):
            return False
        store = self._vault.store
        if isinstance(store, JsonFileSurrogateStore) and store.path.exists():
            disk = JsonFileSurrogateStore.load(
                store.path, create=False, hmac_secret=self._vault.hmac_secret
            )
            if any(entry.key in keys for entry in disk.entries()):
                return False
        if self._encrypted is not None:
            path, crypto = self._encrypted
            mapping = crypto.read(path)
            return all(mapping.get(key) != value for key, value in self._verify_pairs)
        return True

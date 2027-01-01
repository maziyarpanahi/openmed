"""Fail-closed release-readiness aggregation for OpenMed releases.

The gate combines signed model-gate evidence, required release documentation,
an API-surface compatibility report, the public clinical disclaimer, and a
workflow-produced golden-suite result into one signed ``READY`` or
``NOT_READY`` decision. From 5.0.0 on it also requires a clean
scheduled-removals report, so a release cannot ship an API that the removals
ledger scheduled for removal. Evidence contains only paths, hashes, counts,
and booleans.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from openmed.core.audit import AuditSignature, stable_hash
from openmed.core.registry_errors import RegistryError as _RegistryError
from openmed.eval.release_gates import (
    _SIGNATURE_ALGORITHM,
    RELEASABLE,
    GateCheck,
    GateReport,
)

READY = "READY"
NOT_READY = "NOT_READY"

_REQUIRED_DOCS: tuple[str, ...] = ("README.md", "CHANGELOG.md")
_DEFAULT_MIGRATION_GUIDE = Path("docs/migration/2.5-to-3.0.md")
_DEFAULT_API_COMPAT_REPORT = Path("gates/api_compat_report.json")
_DEFAULT_E2E_REPORT = Path("gates/e2e_golden_pass.json")
_DEFAULT_SCHEDULED_REMOVALS_REPORT = Path("gates/scheduled_removals.json")
# First release that must ship without the APIs the removals ledger scheduled.
_SCHEDULED_REMOVALS_RELEASE = (5, 0, 0)
_DISCLAIMER_MODULE = Path("openmed/clinical/__init__.py")
_DISCLAIMER_CONSTANT = "OPENMED_CLINICAL_DISCLAIMER"
_DEFAULT_GATE_SIGNING_KEY = "openmed-release-gate-local-key"
_DEFAULT_READINESS_SIGNING_KEY = "openmed-release-readiness-local-key"
_LTS_PATCH_VERSION = re.compile(r"4\.3\.([1-9][0-9]*)")
_V31_SECURITY_REMOVALS = frozenset(
    f"{namespace}.{field}"
    for namespaces, fields in (
        (
            (
                "openmed.agent.approvals.ApprovalReceipt",
                "openmed.agent.approvals.tokens.ApprovalReceipt",
            ),
            ("reviewer_role", "consumed_at", "expires_at"),
        ),
        (
            (
                "openmed.risk.AggregateDPRelease",
                "openmed.risk.aggregate_dp.AggregateDPRelease",
            ),
            ("noise", "seed_digest"),
        ),
    )
    for namespace in namespaces
    for field in fields
)


@dataclass
class ReadinessReport:
    """Signed release-readiness decision and PHI-free evidence payload."""

    version: str
    decision: str
    checks: tuple[GateCheck, ...] = ()
    repro_hash: str = ""
    signature: AuditSignature | None = None

    def __post_init__(self) -> None:
        self.checks = tuple(self.checks)
        if not self.repro_hash:
            self.repro_hash = self.recompute_repro_hash()

    def _payload(
        self,
        *,
        include_repro_hash: bool,
        include_signature: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "version": self.version,
            "decision": self.decision,
            "checks": [check.to_dict() for check in self.checks],
        }
        if include_repro_hash:
            payload["repro_hash"] = self.repro_hash
        if include_signature:
            payload["signature"] = (
                self.signature.to_dict() if self.signature is not None else None
            )
        return payload

    def recompute_repro_hash(self) -> str:
        """Recompute the evidence hash without trusting the stored value."""

        return stable_hash(
            self._payload(include_repro_hash=False, include_signature=False)
        )

    def sign(
        self,
        key: bytes | str,
        *,
        key_id: str = "release-readiness",
    ) -> ReadinessReport:
        """Return a signed copy whose signature covers all report evidence."""

        signed = ReadinessReport(
            version=self.version,
            decision=self.decision,
            checks=self.checks,
        )
        message = _canonical_json(
            signed._payload(include_repro_hash=True, include_signature=False)
        ).encode("utf-8")
        signed.signature = AuditSignature(
            key_id=key_id,
            algorithm=_SIGNATURE_ALGORITHM,
            value=hmac.new(_key_bytes(key), message, hashlib.sha256).hexdigest(),
        )
        return signed

    def verify(self, key: bytes | str) -> bool:
        """Return whether both the evidence hash and signature are valid."""

        if self.recompute_repro_hash() != self.repro_hash:
            return False
        if self.signature is None or self.signature.algorithm != _SIGNATURE_ALGORITHM:
            return False
        message = _canonical_json(
            self._payload(include_repro_hash=True, include_signature=False)
        ).encode("utf-8")
        expected = hmac.new(_key_bytes(key), message, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, self.signature.value)

    def to_dict(self) -> dict[str, Any]:
        """Return the stable JSON-compatible report payload."""

        return self._payload(include_repro_hash=True, include_signature=True)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReadinessReport:
        """Restore a readiness report from its JSON-compatible payload."""

        checks = tuple(
            GateCheck.from_dict(check) for check in (data.get("checks") or ())
        )
        signature_data = data.get("signature")
        return cls(
            version=str(data.get("version", "")),
            decision=str(data.get("decision", NOT_READY)),
            checks=checks,
            repro_hash=str(data.get("repro_hash", "")),
            signature=(
                AuditSignature.from_dict(signature_data)
                if isinstance(signature_data, Mapping)
                else None
            ),
        )

    def failing_checks(self) -> list[GateCheck]:
        """Return failed component checks in report order."""

        return [check for check in self.checks if not check.passed]


def _check_extraction_gates(
    gate_report: GateReport | None,
    *,
    verification_key: bytes | str,
) -> GateCheck:
    if gate_report is None:
        return GateCheck(
            "extraction_gates",
            False,
            reason="No signed extraction/model gate report was provided",
        )
    if not gate_report.verify(verification_key):
        return GateCheck(
            "extraction_gates",
            False,
            reason="Extraction/model gate report signature or evidence hash is invalid",
        )
    if gate_report.decision != RELEASABLE:
        failing = [check.gate for check in gate_report.gate_results if not check.passed]
        return GateCheck(
            "extraction_gates",
            False,
            reason=f"Gate decision is {gate_report.decision}",
            details={"failing_gates": failing},
        )
    return GateCheck(
        "extraction_gates",
        True,
        details={
            "gate_report_hash": gate_report.repro_hash,
            "key_id": gate_report.signature.key_id,
        },
    )


def _check_required_docs(repo_root: Path, migration_guide: Path) -> GateCheck:
    required = [repo_root / name for name in _REQUIRED_DOCS]
    required.append(_resolve_path(repo_root, migration_guide))
    missing = [
        _display_path(path, repo_root) for path in required if not path.is_file()
    ]
    if missing:
        return GateCheck(
            "required_docs",
            False,
            reason=f"Missing required docs: {', '.join(missing)}",
            details={"missing": missing},
        )
    return GateCheck(
        "required_docs",
        True,
        details={
            "files": {
                _display_path(path, repo_root): _file_hash(path) for path in required
            }
        },
    )


def _check_api_compat(
    repo_root: Path,
    report_path: Path,
    *,
    version: str,
    migration_guide: Path,
    lts_baseline: str | None = None,
) -> GateCheck:
    path = _resolve_path(repo_root, report_path)
    if not path.is_file():
        return GateCheck(
            "api_compat",
            False,
            reason=f"API-compat report not found at {_display_path(path, repo_root)}",
        )
    try:
        data = _read_json_object(path)
        summary = data.get("summary")
        if data.get("schema_version") != 1 or not isinstance(summary, Mapping):
            raise ValueError("unsupported or missing API-compat report schema")
        breaking = summary.get("breaking")
        if type(breaking) is not int or breaking < 0:
            raise ValueError("missing breaking-change count")
        if lts_baseline is not None:
            return _check_lts_api_compat(path, data, summary, lts_baseline, breaking)
        reviewed_breaking: list[str] = []
        reviewed_security: list[str] = []
        if breaking:
            before = re.fullmatch(
                r"v([0-9]+)\.([0-9]+)\.([0-9]+)", str(data.get("before_ref", ""))
            )
            target = re.fullmatch(r"([0-9]+)\.([0-9]+)\.([0-9]+)", version)
            entries = data.get("breaking")
            guide = _resolve_path(repo_root, migration_guide)
            if (
                before is not None
                and target is not None
                and int(target[1]) > int(before[1])
                and isinstance(entries, list)
                and len(entries) == breaking
                and guide.is_file()
            ):
                text = guide.read_text(encoding="utf-8")
                symbols = [
                    entry.get("symbol") for entry in entries if isinstance(entry, dict)
                ]
                if (
                    len(symbols) == breaking
                    and all(
                        isinstance(symbol, str)
                        and symbol.startswith("openmed.")
                        and symbol in text
                        for symbol in symbols
                    )
                    and len(set(symbols)) == breaking
                ):
                    reviewed_breaking = symbols
            # Maintainer-approved 2026-10-20 exception: preserve the two privacy
            # fixes in 3.1.0 without hiding their breaks or admitting other ones.
            if (
                version == "3.1.0"
                and data.get("before_ref") == "v3.0.0"
                and breaking == len(_V31_SECURITY_REMOVALS)
                and isinstance(entries, list)
                and len(entries) == breaking
                and guide.is_file()
            ):
                text = guide.read_text(encoding="utf-8")
                removals = [
                    entry["symbol"]
                    for entry in entries
                    if isinstance(entry, dict)
                    and isinstance(entry.get("symbol"), str)
                    and entry["symbol"] in _V31_SECURITY_REMOVALS
                    and entry.get("change") == "removed"
                    and "after" not in entry
                    and isinstance(entry.get("before"), dict)
                    and entry["before"].get("kind") == "attribute"
                    and entry["before"].get("name") == entry["symbol"]
                    and entry["symbol"] in text
                ]
                if (
                    len(removals) == breaking
                    and frozenset(removals) == _V31_SECURITY_REMOVALS
                ):
                    reviewed_security = removals
        if breaking and not (reviewed_breaking or reviewed_security):
            return GateCheck(
                "api_compat",
                False,
                reason=f"API-compat report contains {breaking} breaking change(s)",
                details={
                    "report_hash": _file_hash(path),
                    "breaking": breaking,
                },
            )
        return GateCheck(
            "api_compat",
            True,
            details={
                "report_hash": _file_hash(path),
                "before_ref": str(data.get("before_ref", "")),
                "after_ref": str(data.get("after_ref", "")),
                "breaking": breaking,
                "reviewed_major_migrations": reviewed_breaking,
                "reviewed_security_remediations": reviewed_security,
                "security_exception": "v3.1.0-privacy-remediations"
                if reviewed_security
                else None,
                "migration_hash": _file_hash(_resolve_path(repo_root, migration_guide))
                if reviewed_breaking or reviewed_security
                else None,
            },
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return GateCheck(
            "api_compat",
            False,
            reason=f"API-compat report is invalid: {exc}",
        )


def _check_lts_api_compat(
    path: Path,
    data: Mapping[str, Any],
    summary: Mapping[str, Any],
    baseline: str,
    breaking: int,
) -> GateCheck:
    evidence = {"report_hash": _file_hash(path), "breaking": breaking}
    if data.get("before_ref") != baseline:
        return GateCheck(
            "api_compat",
            False,
            reason="LTS API evidence must compare against the SDK baseline tag",
            details={**evidence, "reason_code": "lts_api_baseline_mismatch"},
        )
    added = summary.get("added")
    before = summary.get("before_symbols")
    after = summary.get("after_symbols")
    if any(type(count) is not int or count < 0 for count in (added, before, after)):
        raise ValueError("missing LTS API addition or symbol counts")
    # Newly exported symbols that are already deprecated may only appear in
    # the deprecations list. The symbol totals still record those additions.
    added = max(added, after - before)
    evidence.update(added=added)
    if added or breaking:
        return GateCheck(
            "api_compat",
            False,
            reason="LTS patches require zero API additions and breaking changes",
            details={
                **evidence,
                "reason_code": "lts_api_break" if breaking else "lts_api_addition",
            },
        )
    return GateCheck("api_compat", True, details=evidence)


def _check_lts_patch(repo_root: Path, version: str, baseline: str | None) -> GateCheck:
    gate = "lts_patch"
    match = _LTS_PATCH_VERSION.fullmatch(version)
    if match is None:
        return GateCheck(
            gate,
            False,
            reason="LTS readiness requires a 4.3 patch version after 4.3.0",
            details={"reason_code": "lts_invalid_version"},
        )
    expected = f"v4.3.{int(match[1]) - 1}"
    if baseline != expected:
        return GateCheck(
            gate,
            False,
            reason=f"LTS readiness requires baseline {expected}",
            details={"reason_code": "lts_baseline_mismatch", "expected": expected},
        )
    changelog = repo_root / "CHANGELOG.md"
    try:
        text = changelog.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        text = ""
    sections = [
        section
        for section in re.split(r"^##[ \t]+", text, flags=re.MULTILINE)[1:]
        if section.startswith(f"[{version}]")
    ]
    if len(sections) != 1:
        return GateCheck(
            gate,
            False,
            reason="CHANGELOG.md needs exactly one entry for the LTS patch candidate",
            details={"reason_code": "lts_invalid_changelog_section"},
        )
    # Any heading that starts with "Added", such as "Added (SDK)", is a feature.
    if re.search(r"^###[ \t]+Added\b", sections[0], re.M | re.I):
        return GateCheck(
            gate,
            False,
            reason="LTS patch changelog contains an Added section",
            details={"reason_code": "lts_changelog_added"},
        )
    return GateCheck(gate, True, details={"baseline": expected})


def _scheduled_removals_due(version: str) -> bool:
    match = re.fullmatch(r"([0-9]+)\.([0-9]+)\.([0-9]+)", version)
    return (
        match is not None
        and tuple(int(part) for part in match.groups()) >= _SCHEDULED_REMOVALS_RELEASE
    )


def _check_scheduled_removals(
    repo_root: Path, report_path: Path, *, version: str
) -> GateCheck:
    gate = "scheduled_removals"
    path = _resolve_path(repo_root, report_path)
    if not path.is_file():
        return GateCheck(
            gate,
            False,
            reason=(
                "Scheduled-removals report not found at "
                f"{_display_path(path, repo_root)}"
            ),
        )
    try:
        data = _read_json_object(path)
        findings = data.get("findings")
        if data.get("schema_version") != 1 or not isinstance(findings, list):
            raise ValueError("unsupported or missing scheduled-removals report schema")
        if data.get("release") != version:
            raise ValueError("report release differs from the candidate version")
        if data.get("enforced") is not True:
            raise ValueError("report did not enforce scheduled removals")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return GateCheck(
            gate, False, reason=f"Scheduled-removals report is invalid: {exc}"
        )
    details = {"report_hash": _file_hash(path), "findings": len(findings)}
    if findings:
        return GateCheck(
            gate,
            False,
            reason=f"{len(findings)} API(s) scheduled for removal still ship",
            details=details,
        )
    return GateCheck(gate, True, details=details)


def _check_disclaimer(repo_root: Path) -> GateCheck:
    path = repo_root / _DISCLAIMER_MODULE
    if not path.is_file():
        return GateCheck(
            "clinical_disclaimer",
            False,
            reason=f"{_DISCLAIMER_MODULE} was not found",
        )
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError) as exc:
        return GateCheck(
            "clinical_disclaimer",
            False,
            reason=f"Clinical disclaimer module is unreadable: {exc}",
        )

    value = _literal_assignment(tree, _DISCLAIMER_CONSTANT)
    # Follow the known catalog re-export in the candidate checkout without
    # importing candidate code. Older releases define the literal in place.
    if (
        value is None
        and any(
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module == "openmed.core.disclaimer"
            and any(
                alias.name == _DISCLAIMER_CONSTANT and alias.asname is None
                for alias in node.names
            )
            for node in tree.body
        )
        and not any(
            isinstance(node, ast.Name)
            and node.id == _DISCLAIMER_CONSTANT
            and isinstance(node.ctx, (ast.Store, ast.Del))
            for node in ast.walk(tree)
        )
    ):
        catalog = repo_root / "openmed" / "core" / "disclaimer.py"
        try:
            value = _literal_assignment(
                ast.parse(catalog.read_text(encoding="utf-8")), _DISCLAIMER_CONSTANT
            )
        except (OSError, UnicodeError, SyntaxError):
            value = None
    if not isinstance(value, str) or not value.strip():
        return GateCheck(
            "clinical_disclaimer",
            False,
            reason=(
                f"Public constant {_DISCLAIMER_CONSTANT} is not assigned a "
                f"non-empty string in {_DISCLAIMER_MODULE}"
            ),
        )
    exports = _literal_assignment(tree, "__all__")
    if not isinstance(exports, (list, tuple)) or _DISCLAIMER_CONSTANT not in exports:
        return GateCheck(
            "clinical_disclaimer",
            False,
            reason=f"Public exports in {_DISCLAIMER_MODULE} omit {_DISCLAIMER_CONSTANT}",
        )
    return GateCheck(
        "clinical_disclaimer",
        True,
        details={
            "source_path": str(_DISCLAIMER_MODULE),
            "disclaimer_hash": stable_hash(value),
        },
    )


def _check_e2e_golden(repo_root: Path, report_path: Path) -> GateCheck:
    path = _resolve_path(repo_root, report_path)
    if not path.is_file():
        return GateCheck(
            "e2e_golden",
            False,
            reason=f"Golden-suite report not found at {_display_path(path, repo_root)}",
        )
    try:
        data = _read_json_object(path)
        passed = data.get("passed") is True
        suite = str(data.get("suite", "")).strip()
        if not passed or not suite:
            return GateCheck(
                "e2e_golden",
                False,
                reason="Golden-suite report does not record a named passing suite",
                details={"passed": passed, "suite": suite},
            )
        return GateCheck(
            "e2e_golden",
            True,
            details={
                "report_hash": _file_hash(path),
                "suite": suite,
            },
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return GateCheck(
            "e2e_golden",
            False,
            reason=f"Golden-suite report is invalid: {exc}",
        )


def _catalog_metadata_changes(previous: bytes, current: bytes) -> dict[str, list[str]]:
    """Accept catalog-only edits while preserving artifact and metric identity."""

    def indexed_rows(content: bytes) -> dict[str, dict[str, Any]]:
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
        indexed: dict[str, dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("repo_id"), str):
                raise ValueError("invalid model row")
            model_id = row["repo_id"]
            if not model_id or model_id in indexed:
                raise ValueError("empty or duplicate model id")
            indexed[model_id] = row
        return indexed

    before, after = indexed_rows(previous), indexed_rows(current)
    if before.keys() != after.keys():
        raise ValueError("model inventory changed")
    metadata: dict[str, list[str]] = {}
    allowed = {"languages", "script_coverage", *_INTENDED_USE_KEYS}
    for model_id, row in before.items():
        updated = after[model_id]
        if _canonical_json(
            {k: v for k, v in row.items() if k not in allowed}
        ) != _canonical_json({k: v for k, v in updated.items() if k not in allowed}):
            raise ValueError("model artifact or evidence changed")
        changed = {key for key in allowed if row.get(key) != updated.get(key)}
        if "languages" in changed:
            old, new = row.get("languages"), updated.get("languages")
            if (
                not isinstance(old, list)
                or not isinstance(new, list)
                or not all(isinstance(item, str) and item.strip() for item in old + new)
                or len(set(new)) != len(new)
                or not set(old) <= set(new)
            ):
                raise ValueError("invalid or removed language metadata")
        if "script_coverage" in changed:
            old, new = row.get("script_coverage"), updated.get("script_coverage")
            if (
                not isinstance(old, dict)
                or not isinstance(new, dict)
                or old.keys() != new.keys()
            ):
                raise ValueError("script metric inventory changed")
            for script, metrics in old.items():
                revised = new[script]
                if (
                    not isinstance(metrics, dict)
                    or not isinstance(revised, dict)
                    or {k: v for k, v in metrics.items() if k != "verdict"}
                    != {k: v for k, v in revised.items() if k != "verdict"}
                    or any(
                        isinstance(v, bool)
                        for k, v in revised.items()
                        if k != "verdict"
                    )
                    or revised.get("verdict")
                    not in {"supported", "unsupported", "unclaimed"}
                ):
                    raise ValueError("script metrics changed")
        if changed & _INTENDED_USE_KEYS:
            _check_intended_use_backfill(row, updated)
        if changed:
            metadata[model_id] = sorted(changed)
    if not metadata:
        raise ValueError("unexplained model evidence rewrite")
    return metadata


_INTENDED_USE_KEYS = frozenset({"capability", "regulatory_tier"})


def _check_intended_use_backfill(
    row: Mapping[str, Any], updated: Mapping[str, Any]
) -> None:
    """Allow a first intended-use declaration, never a reclassification.

    An SDK release may record what an unchanged model is for: a registered
    capability code and the regulatory tier that code declares. Changing a
    classification a row already carries is a model-governance decision and
    needs the signed model gates instead.
    """

    from openmed.core.intended_use import load_intended_use_registry

    if any(row.get(key) is not None for key in _INTENDED_USE_KEYS):
        raise ValueError("intended-use classification changed")
    capability, tier = updated.get("capability"), updated.get("regulatory_tier")
    declarations = load_intended_use_registry().declarations
    declaration = declarations.get(capability) if isinstance(capability, str) else None
    if declaration is None or tier != declaration.regulatory_tier.value:
        raise ValueError("unregistered or inconsistent intended-use declaration")


def _summary_policy_added(previous: bytes, current: bytes) -> bool:
    """Permit a new fail-closed summary policy, never rewrite retained evidence."""
    from openmed.eval.summary_gate import THRESHOLD_KEYS

    before, after = json.loads(previous), json.loads(current)
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    policy = after.get("summary")
    return (
        "summary" not in before
        and _canonical_json(
            {key: value for key, value in after.items() if key != "summary"}
        )
        == _canonical_json(before)
        and isinstance(policy, dict)
        and set(policy) == THRESHOLD_KEYS
        and all(
            type(value) in (int, float) and 0 <= value <= 1 for value in policy.values()
        )
        and policy["clinical_fact_recall_min"] >= 0.95
        and policy["fact_coverage_min"] >= 0.95
        and policy["citation_support_min"] == 1
        and policy["unsupported_claim_rate_max"] == 0
        and policy["leaked_identifier_count_max"] == 0
    )


def _check_sdk_model_continuity(repo_root: Path, baseline_tag: str) -> GateCheck:
    """Verify that an SDK release retains the model artifacts and evidence."""

    gate = "sdk_model_continuity"
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", baseline_tag):
        return GateCheck(
            gate, False, reason="SDK baseline must be a stable version tag"
        )

    def git(*arguments: str) -> bytes:
        return subprocess.run(
            ["git", *arguments],
            cwd=repo_root,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        ).stdout

    try:
        baseline_sha = (
            git("rev-parse", "--verify", f"refs/tags/{baseline_tag}^{{commit}}")
            .decode()
            .strip()
        )
        git("merge-base", "--is-ancestor", baseline_sha, "HEAD")
        hashes: dict[str, str] = {}
        previous_hashes: dict[str, str] = {}
        metadata_changes: dict[str, list[str]] = {}
        for name in ("models.jsonl", "gates/baseline.json"):
            previous = git("show", f"{baseline_sha}:{name}")
            current = (repo_root / name).read_bytes()
            retained = current == previous
            if not retained and name == "models.jsonl":
                # Language routing/catalog claims are library metadata, not
                # model bytes. Every other field, row, and artifact pin remains
                # immutable; changed checkpoints still need signed model gates.
                metadata_changes = _catalog_metadata_changes(previous, current)
                retained = True
            if not retained and name == "gates/baseline.json":
                retained = _summary_policy_added(previous, current)
            if not retained:
                return GateCheck(
                    gate,
                    False,
                    reason=f"Model artifact or retained evidence changed: {name}",
                )
            hashes[name] = "sha256:" + hashlib.sha256(current).hexdigest()
            previous_hashes[name] = "sha256:" + hashlib.sha256(previous).hexdigest()

        from openmed.core.registry_slots import (
            migrate_registry_state,
            registry_state_errors,
        )

        rows = [
            json.loads(line)
            for line in (repo_root / "models.jsonl").read_text().splitlines()
            if line.strip()
        ]
        entries = _read_json_object(repo_root / "gates/baseline.json")["entries"]

        def canonical_state(payload: Any) -> dict[str, Any]:
            if not isinstance(payload, dict):
                raise ValueError("registry state must be an object")
            state = (
                migrate_registry_state(payload, rows, entries)
                if payload.get("schema_version") == 1
                else payload
            )
            if registry_state_errors(rows, state):
                raise ValueError("retained registry evidence is incoherent")
            if not state["slots"]:
                raise ValueError("retained registry evidence is empty")
            return state

        name = "gates/registry_state.json"
        previous = git("show", f"{baseline_sha}:{name}")
        current = (repo_root / name).read_bytes()
        before = canonical_state(json.loads(previous))
        after = canonical_state(json.loads(current))
        if before != after:
            return GateCheck(
                gate,
                False,
                reason="Model registry evidence changed; signed model gates are required",
            )
        return GateCheck(
            gate,
            True,
            details={
                "baseline_tag": baseline_tag,
                "baseline_sha": baseline_sha,
                "retained_file_hashes": hashes,
                "baseline_file_hashes": previous_hashes,
                "catalog_metadata_changes": metadata_changes,
                "pointer_count": sum(
                    len(entry["pointers"]) for entry in after["slots"].values()
                ),
                "baseline_registry_hash": "sha256:"
                + hashlib.sha256(previous).hexdigest(),
                "candidate_registry_hash": "sha256:"
                + hashlib.sha256(current).hexdigest(),
                "scope": "SDK contracts/catalog metadata only; no model promotion or new model qualification",
            },
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        _RegistryError,
        subprocess.SubprocessError,
    ):
        return GateCheck(
            gate, False, reason="SDK model continuity evidence could not be verified"
        )


def evaluate_readiness(
    *,
    version: str = "3.0.0",
    repo_root: Path | str | None = None,
    gate_report: GateReport | None = None,
    gate_report_key: bytes | str | None = None,
    migration_guide: Path | str = _DEFAULT_MIGRATION_GUIDE,
    api_compat_report: Path | str = _DEFAULT_API_COMPAT_REPORT,
    e2e_report: Path | str = _DEFAULT_E2E_REPORT,
    signing_key: bytes | str | None = None,
    key_id: str | None = None,
    sdk_baseline: str | None = None,
    lts: bool = False,
    scheduled_removals_report: Path | str = _DEFAULT_SCHEDULED_REMOVALS_REPORT,
) -> ReadinessReport:
    """Evaluate all release requirements and return a signed report.

    Args:
        version: Release version recorded in the report.
        repo_root: Repository root. Defaults to the current directory.
        gate_report: Signed extraction/model ``GateReport``.
        gate_report_key: Key used to verify ``gate_report``.
        migration_guide: Required migration-guide path.
        api_compat_report: Machine-readable API-surface diff path.
        e2e_report: Workflow-produced golden-suite result path.
        signing_key: Key used to sign the readiness report.
        key_id: Identifier recorded with the readiness signature.
        sdk_baseline: Stable tag for an SDK-only release with unchanged model artifacts,
            pointer targets, and retained evidence. Omit for model release gates.
        lts: Enforce patch-only release rules for the 4.3 SDK line.
        scheduled_removals_report: Report written by
            ``scripts/release/check_scheduled_removals.py``. Required, and must
            list no finding, from version 5.0.0 on; ignored below it.

    Returns:
        A signed, PHI-free readiness report.
    """

    root = Path(repo_root or Path.cwd())
    verification_key = (
        gate_report_key
        or os.environ.get("OPENMED_RELEASE_GATE_KEY")
        or _DEFAULT_GATE_SIGNING_KEY
    )
    readiness_key = (
        signing_key
        or os.environ.get("OPENMED_READINESS_KEY")
        or _DEFAULT_READINESS_SIGNING_KEY
    )
    checks = (
        (
            _check_sdk_model_continuity(root, sdk_baseline)
            if sdk_baseline is not None and gate_report is None
            else _check_extraction_gates(gate_report, verification_key=verification_key)
        ),
        _check_required_docs(root, Path(migration_guide)),
        _check_api_compat(
            root,
            Path(api_compat_report),
            version=version,
            migration_guide=Path(migration_guide),
            lts_baseline=sdk_baseline if lts else None,
        ),
        _check_disclaimer(root),
        _check_e2e_golden(root, Path(e2e_report)),
    )
    if lts:
        baseline = sdk_baseline if gate_report is None else None
        checks += (_check_lts_patch(root, version, baseline),)
    if _scheduled_removals_due(version):
        checks += (
            _check_scheduled_removals(
                root, Path(scheduled_removals_report), version=version
            ),
        )
    report = ReadinessReport(
        version=version,
        decision=READY if all(check.passed for check in checks) else NOT_READY,
        checks=checks,
    )
    return report.sign(readiness_key, key_id=key_id or "release-readiness")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the release-readiness command-line parser."""

    parser = argparse.ArgumentParser(
        description="Evaluate the fail-closed OpenMed release-readiness gate."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--gate-report", type=Path)
    parser.add_argument("--gate-report-key")
    parser.add_argument(
        "--sdk-baseline",
        help="Stable baseline tag for SDK-only model continuity checks.",
    )
    parser.add_argument(
        "--lts",
        action="store_true",
        help="Apply the 4.3 LTS patch release policy.",
    )
    parser.add_argument(
        "--migration-guide",
        type=Path,
        default=_DEFAULT_MIGRATION_GUIDE,
    )
    parser.add_argument(
        "--api-compat-report",
        type=Path,
        default=_DEFAULT_API_COMPAT_REPORT,
    )
    parser.add_argument("--e2e-report", type=Path, default=_DEFAULT_E2E_REPORT)
    parser.add_argument(
        "--scheduled-removals-report",
        type=Path,
        default=_DEFAULT_SCHEDULED_REMOVALS_REPORT,
        help="check_scheduled_removals.py report; required from 5.0.0 on.",
    )
    parser.add_argument("--version", default="3.0.0")
    parser.add_argument("--signing-key")
    parser.add_argument("--key-id", default="release-readiness")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the release-readiness CLI and fail closed on missing evidence."""

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.sdk_baseline is not None and args.gate_report is not None:
        parser.error(
            "--sdk-baseline and --gate-report select different release streams"
        )
    gate_report: GateReport | None = None
    try:
        if args.gate_report is not None:
            gate_report = GateReport.from_dict(_read_json_object(args.gate_report))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"release-readiness: invalid gate report: {exc}", file=sys.stderr)
        return 2

    report = evaluate_readiness(
        version=args.version,
        repo_root=args.repo_root,
        gate_report=gate_report,
        gate_report_key=args.gate_report_key,
        migration_guide=args.migration_guide,
        api_compat_report=args.api_compat_report,
        e2e_report=args.e2e_report,
        signing_key=args.signing_key,
        key_id=args.key_id,
        sdk_baseline=args.sdk_baseline,
        lts=args.lts,
        scheduled_removals_report=args.scheduled_removals_report,
    )
    rendered = json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")

    if args.json:
        print(rendered, end="")
    else:
        print(f"Release Readiness: {report.version} -> {report.decision}")
        for check in report.checks:
            status = "PASS" if check.passed else "FAIL"
            print(f"  [{status}] {check.gate}: {check.reason}")
    return 0 if report.decision == READY else 1


def _literal_assignment(tree: ast.Module, name: str) -> Any:
    for statement in tree.body:
        value: ast.expr | None = None
        if isinstance(statement, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id == name
                for target in statement.targets
            ):
                value = statement.value
        elif (
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == name
        ):
            value = statement.value
        if value is not None:
            try:
                return ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return None
    return None


def _resolve_path(repo_root: Path, path: Path) -> Path:
    return path if path.is_absolute() else repo_root / path


def _display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.relative_to(repo_root).as_posix()
    except ValueError:
        return path.as_posix()


def _read_json_object(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"{path} must contain a JSON object")
    return dict(data)


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json(data: Any) -> str:
    return json.dumps(
        data,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _key_bytes(key: bytes | str) -> bytes:
    if isinstance(key, bytes):
        return key
    if isinstance(key, str):
        return key.encode("utf-8")
    raise TypeError("signing key must be bytes or str")


if __name__ == "__main__":
    raise SystemExit(main())

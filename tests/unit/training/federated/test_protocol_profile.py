"""Offline tests for the federated protocol profile and its draft threat model."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

from openmed.training.federated import protocol
from openmed.training.federated.protocol import (
    APPROVED_FEDERATED_CRYPTO_MODULES,
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FEDERATED_CRYPTOGRAPHIC_PRIMITIVES,
    FEDERATED_PROTOCOL_PROFILE_SCHEMA_VERSION,
    REQUIRED_FEDERATED_MECHANISMS,
    FederatedMechanism,
    FederatedProtocolError,
    FederatedProtocolProfile,
    FederatedThreat,
    FederatedTrustAssumption,
    verify_protocol_profile,
)
from openmed.training.federated_schedule import FEDERATED_SCHEDULE_PHASES
from openmed.utils import stability
from openmed.utils.stability import OpenMedExperimentalWarning
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

ROOT = Path(__file__).resolve().parents[4]
THREAT_MODEL = ROOT / "docs" / "security" / "federated-learning-threat-model.md"
PROFILE_DOC = ROOT / "docs" / "training" / "federated-protocol-profile.md"
GOLDEN_DIGEST = (
    "sha256:4402f0d69075365789cd0ce1b8b555b68ff536047e63fea57093bb32db721e6a"
)
EXPERIMENTAL_PACKAGES = (
    ROOT / "openmed" / "training" / "federated",
    ROOT / "openmed" / "compliance" / "governance",
)
# Third-party cryptography roots that are not approved for private learning.
KNOWN_CRYPTO_ROOTS = frozenset(
    {
        "Crypto",
        "Cryptodome",
        "OpenSSL",
        "ecdsa",
        "ed25519",
        "libnacl",
        "nacl",
        "phe",
        "pyaes",
        "pysodium",
        "rsa",
        "tenseal",
        "tinyec",
    }
)
PERMISSIVE_LICENSES = frozenset({"PSF-2.0", "Apache-2.0 OR BSD-3-Clause"})
_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


@pytest.fixture(autouse=True)
def _fresh_warning_registry():
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _payload() -> dict[str, Any]:
    return DEFAULT_FEDERATED_PROTOCOL_PROFILE.to_dict()


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        return call(*args, **kwargs)


def test_default_profile_has_a_pinned_digest_and_byte_stable_json() -> None:
    profile = DEFAULT_FEDERATED_PROTOCOL_PROFILE

    assert profile.digest == GOLDEN_DIGEST
    assert profile.schema_version == FEDERATED_PROTOCOL_PROFILE_SCHEMA_VERSION
    assert profile.round_phases == FEDERATED_SCHEDULE_PHASES
    assert set(profile.mechanisms) == set(FederatedMechanism)
    assert profile.to_json() == json.dumps(_payload(), indent=2, sort_keys=True) + "\n"
    parsed = _quiet(FederatedProtocolProfile.from_json, profile.to_json())
    assert parsed == profile
    assert parsed.to_json() == profile.to_json()
    assert GOLDEN_DIGEST in PROFILE_DOC.read_text(encoding="utf-8")


def test_member_order_does_not_change_the_digest() -> None:
    payload = _payload()
    for field in ("mechanisms", "trust_assumptions", "threats"):
        payload[field] = list(reversed(payload[field]))

    profile = _quiet(FederatedProtocolProfile.from_dict, payload)

    assert profile.digest == GOLDEN_DIGEST
    assert profile.to_dict() == _payload()


def test_narrower_profile_is_valid_but_cannot_pass_as_the_default() -> None:
    narrow = FederatedProtocolProfile(
        protocol_version="v1",
        mechanisms=tuple(REQUIRED_FEDERATED_MECHANISMS),
        round_phases=FEDERATED_SCHEDULE_PHASES,
        trust_assumptions=tuple(FederatedTrustAssumption),
        threats=tuple(FederatedThreat),
    )

    assert not narrow.allows(FederatedMechanism.GAUSSIAN_DP_NOISE)
    assert narrow.digest != GOLDEN_DIGEST
    verified = _quiet(
        verify_protocol_profile, narrow.to_json(), expected_digest=narrow.digest
    )
    assert verified == narrow
    with pytest.raises(FederatedProtocolError, match="digest does not match"):
        _quiet(verify_protocol_profile, narrow.to_json(), expected_digest=GOLDEN_DIGEST)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("protocol_version", "v0", "unsupported protocol version"),
        ("protocol_version", "v2", "unsupported protocol version"),
        ("schema_version", "openmed.training.federated.protocol_profile.v0", "schema"),
        ("mechanisms", ["sha256_digest"], "required mechanism"),
        (
            "mechanisms",
            [
                "sha256_digest",
                "ed25519_signature",
                "parameter_allowlist",
                "minimum_group_threshold",
                "gaussian_dp_noise",
            ],
            "prerequisite",
        ),
        ("round_phases", ["update_submission", "aggregation"], "round phases"),
        (
            "round_phases",
            ["enrollment", "aggregation", "update_submission", "evaluation"],
            "round phases",
        ),
        ("trust_assumptions", ["site_retains_raw_data"], "trust assumption"),
        ("threats", ["replay", "downgrade"], "threat"),
        ("threats", ["replay", "replay"], "duplicate"),
    ],
)
def test_downgraded_or_incomplete_profiles_fail_closed(
    field: str, value: object, message: str
) -> None:
    payload = _payload()
    payload[field] = value

    with pytest.raises(FederatedProtocolError, match=message):
        _quiet(FederatedProtocolProfile.from_dict, payload)


def test_tampered_payload_and_malformed_reference_fail_verification() -> None:
    tampered = _payload()
    tampered["mechanisms"].remove("gaussian_dp_noise")
    tampered_json = json.dumps(tampered)

    with pytest.raises(FederatedProtocolError, match="digest does not match"):
        _quiet(verify_protocol_profile, tampered_json, expected_digest=GOLDEN_DIGEST)
    for reference in ("", "sha256:" + "A" * 64, GOLDEN_DIGEST[:-1], "md5:00"):
        with pytest.raises(FederatedProtocolError, match="digest reference") as error:
            _quiet(
                verify_protocol_profile,
                DEFAULT_FEDERATED_PROTOCOL_PROFILE.to_json(),
                expected_digest=reference,
            )
        assert GOLDEN_DIGEST not in str(error.value)


@pytest.mark.parametrize("marker", _MARKERS)
def test_injected_metadata_is_rejected_without_echoing_it(marker: str) -> None:
    unknown_field = _payload()
    unknown_field[marker] = marker
    unknown_member = _payload()
    unknown_member["threats"] = [*unknown_member["threats"], marker]
    unknown_version = _payload()
    unknown_version["protocol_version"] = marker

    for payload in (unknown_field, unknown_member, unknown_version):
        for call, argument in (
            (FederatedProtocolProfile.from_dict, payload),
            (FederatedProtocolProfile.from_json, json.dumps(payload)),
        ):
            with pytest.raises(FederatedProtocolError) as error:
                _quiet(call, argument)
            assert marker not in str(error.value)
            assert error.value.__cause__ is None


@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        "{",
        '{"schema_version": "x", "schema_version": "y"}',
        json.dumps({**_payload(), "protocol_version": 1}),
        json.dumps(_payload()).replace('"v1"', "1.5"),
        " " * (64 * 1024 + 1),
    ],
)
def test_strict_json_rejects_malformed_input(payload: str) -> None:
    with pytest.raises(FederatedProtocolError):
        _quiet(FederatedProtocolProfile.from_json, payload)


def test_constructor_requires_typed_members() -> None:
    with pytest.raises(FederatedProtocolError, match="mechanisms"):
        FederatedProtocolProfile(
            protocol_version="v1",
            mechanisms=tuple(member.value for member in FederatedMechanism),
            round_phases=FEDERATED_SCHEDULE_PHASES,
            trust_assumptions=tuple(FederatedTrustAssumption),
            threats=tuple(FederatedThreat),
        )
    with pytest.raises(AttributeError):
        DEFAULT_FEDERATED_PROTOCOL_PROFILE.protocol_version = "v2"  # type: ignore[misc]


def test_parsing_warns_once_and_import_does_not_warn() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            verify_protocol_profile(
                DEFAULT_FEDERATED_PROTOCOL_PROFILE.to_json(),
                expected_digest=GOLDEN_DIGEST,
            )
    experimental = [
        item for item in caught if issubclass(item.category, OpenMedExperimentalWarning)
    ]
    assert len(experimental) == 1
    assert experimental[0].filename == __file__

    script = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import openmed.training.federated.protocol as p\n"
        "    p.FederatedProtocolProfile(\n"
        "        protocol_version='v1',\n"
        "        mechanisms=tuple(p.FederatedMechanism),\n"
        "        round_phases=p.FEDERATED_SCHEDULE_PHASES,\n"
        "        trust_assumptions=tuple(p.FederatedTrustAssumption),\n"
        "        threats=tuple(p.FederatedThreat),\n"
        "    )\n"
        "from openmed.utils.stability import OpenMedExperimentalWarning as W\n"
        "print(sum(issubclass(w.category, W) for w in caught))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    assert result.stdout.strip().splitlines()[-1] == "0"


def test_cryptographic_primitives_are_pinned_and_permissive() -> None:
    assert set(FEDERATED_CRYPTOGRAPHIC_PRIMITIVES) == {
        FederatedMechanism.SHA256_DIGEST,
        FederatedMechanism.ED25519_SIGNATURE,
    }
    for mechanism, primitive in FEDERATED_CRYPTOGRAPHIC_PRIMITIVES.items():
        assert primitive.mechanism is mechanism
        assert primitive.license in PERMISSIVE_LICENSES
        assert (
            primitive.implementation.split(".")[0] in APPROVED_FEDERATED_CRYPTO_MODULES
        )
        assert primitive.requirement == "python-stdlib" or re.fullmatch(
            r"[a-z0-9-]+>=[0-9]+,<[0-9]+", primitive.requirement
        )
    assert FederatedMechanism.SHA256_DIGEST in REQUIRED_FEDERATED_MECHANISMS


def _unapproved_crypto_imports(packages: tuple[Path, ...]) -> dict[str, list[str]]:
    findings: dict[str, list[str]] = {}
    for package in packages:
        for path in sorted(package.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            roots: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots.update(alias.name.split(".")[0] for alias in node.names)
                elif (
                    isinstance(node, ast.ImportFrom) and node.module and not node.level
                ):
                    roots.add(node.module.split(".")[0])
            banned = sorted(roots & KNOWN_CRYPTO_ROOTS)
            if banned:
                findings[path.name] = banned
    return findings


def test_experimental_packages_use_only_approved_cryptography(tmp_path: Path) -> None:
    assert not KNOWN_CRYPTO_ROOTS & APPROVED_FEDERATED_CRYPTO_MODULES
    assert _unapproved_crypto_imports(EXPERIMENTAL_PACKAGES) == {}

    rogue = tmp_path / "federated"
    rogue.mkdir()
    (rogue / "custom_signing.py").write_text(
        "import hashlib\nfrom nacl.signing import SigningKey\n"
    )
    (rogue / "approved.py").write_text(
        "from cryptography.hazmat.primitives.asymmetric import ed25519\n"
    )
    assert _unapproved_crypto_imports((rogue,)) == {"custom_signing.py": ["nacl"]}


def _register_rows(markdown: str) -> list[list[str]]:
    section = markdown.split("## Threat register", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `[a-z_]+` \|.*$", section, re.MULTILINE)
    return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]


def _backticked(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def test_threat_register_matches_the_profile_catalogue() -> None:
    markdown = THREAT_MODEL.read_text(encoding="utf-8")
    rows = _register_rows(markdown)
    assumptions = {member.value for member in FederatedTrustAssumption}

    assert "Draft for independent review" in markdown
    assert "has **not** been independently reviewed" in markdown
    assert [_backticked(row[0])[0] for row in rows] == [
        member.value for member in FederatedThreat
    ]
    for row in rows:
        threat = row[0]
        assert len(row) == 6, threat
        assert all(row), threat
        named = set(_backticked(row[1]))
        assert named and named <= assumptions, threat
        evidence = [ref for ref in _backticked(row[5]) if ref.startswith("tests/")]
        assert evidence or "External review gate" in row[5], threat
        for reference in evidence:
            assert (ROOT / reference).is_file(), reference
    for assumption in assumptions:
        assert f"| `{assumption}` |" in markdown


def test_policy_pages_reference_only_existing_repository_paths() -> None:
    for page in (THREAT_MODEL, PROFILE_DOC):
        text = page.read_text(encoding="utf-8")
        for reference in re.findall(r"`((?:openmed|tests|docs)/[^`\s*]+)`", text):
            assert (ROOT / reference).exists(), reference


def test_module_exports_resolve() -> None:
    assert len(protocol.__all__) == len(set(protocol.__all__))
    for name in protocol.__all__:
        assert hasattr(protocol, name), name


def test_protocol_error_is_rooted_under_openmed_error() -> None:
    from openmed.core.errors import OpenMedError

    error = FederatedProtocolError("invalid protocol profile fields")
    assert isinstance(error, ValueError)
    assert isinstance(error, OpenMedError)
    assert error.to_dict() == {
        "code": "federated_protocol_error",
        "message": "invalid protocol profile fields",
        "details": {},
    }

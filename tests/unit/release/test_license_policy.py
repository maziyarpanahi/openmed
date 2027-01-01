"""Dependency license policy tests."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "release" / "check_license_policy.py"

spec = importlib.util.spec_from_file_location("check_license_policy", SCRIPT)
assert spec is not None
policy = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = policy
spec.loader.exec_module(policy)


def write_pyproject(path: Path, body: str) -> Path:
    target = path / "pyproject.toml"
    target.write_text(body, encoding="utf-8")
    return target


def test_current_non_dev_dependencies_are_permissive():
    results = policy.audit_pyproject(ROOT / "pyproject.toml")

    assert results
    assert not [result for result in results if not result.allowed]
    assert {
        result.entry.name for result in results if result.entry.group == "dev"
    } == set()


def test_current_dependencies_pass_without_installed_metadata(monkeypatch):
    # CI runs the policy before installing the package, so every audited
    # dependency needs a reviewed entry rather than installed metadata.
    monkeypatch.setattr(policy, "installed_license_text", lambda _name: None)

    results = policy.audit_pyproject(ROOT / "pyproject.toml")

    assert results
    assert [
        f"{result.entry.group}:{result.entry.name}"
        for result in results
        if not result.allowed
    ] == []


def test_jsonschema_license_is_reviewed_without_installed_metadata(monkeypatch):
    monkeypatch.setattr(policy, "installed_license_text", lambda _name: None)

    license_text = policy.resolve_license("jsonschema")
    allowed, reason = policy.is_allowed_license("jsonschema", license_text)

    assert license_text == "MIT"
    assert allowed is True
    assert reason == "permissive license"


def test_zh_and_indic_dependencies_have_reviewed_permissive_licenses():
    results = policy.audit_pyproject(ROOT / "pyproject.toml")
    language_results = {
        result.entry.name: result
        for result in results
        if result.entry.group in {"zh", "indic"}
    }

    assert {name: result.license_text for name, result in language_results.items()} == {
        "indic-nlp-library": "MIT",
        "jieba": "MIT",
        "opencc": "Apache-2.0",
        "pypinyin": "MIT",
    }
    assert all(result.allowed for result in language_results.values())
    assert not any(
        policy.contains_marker(
            result.license_text,
            policy.DISALLOWED_LICENSE_MARKERS,
        )
        for result in language_results.values()
    )


def test_cryptography_license_is_reviewed_without_installed_metadata(monkeypatch):
    monkeypatch.setattr(policy, "installed_license_text", lambda _name: None)

    license_text = policy.resolve_license("cryptography")
    allowed, reason = policy.is_allowed_license("cryptography", license_text)

    assert license_text == "Apache-2.0 OR BSD-3-Clause"
    assert allowed is True
    assert reason == "permissive license"


def test_apache_airflow_license_is_reviewed_without_installed_metadata(monkeypatch):
    monkeypatch.setattr(policy, "installed_license_text", lambda _name: None)

    license_text = policy.resolve_license("apache-airflow")
    allowed, reason = policy.is_allowed_license("apache-airflow", license_text)

    assert license_text == "Apache-2.0"
    assert allowed is True
    assert reason == "permissive license"


def test_snowpark_license_is_reviewed_without_installed_metadata(monkeypatch):
    monkeypatch.setattr(policy, "installed_license_text", lambda _name: None)

    license_text = policy.resolve_license("snowflake-snowpark-python")
    allowed, reason = policy.is_allowed_license(
        "snowflake-snowpark-python",
        license_text,
    )

    assert license_text == "Apache-2.0"
    assert allowed is True
    assert reason == "permissive license"


def test_gitpython_license_is_reviewed_without_installed_metadata(monkeypatch):
    monkeypatch.setattr(policy, "installed_license_text", lambda _name: None)

    license_text = policy.resolve_license("gitpython")
    allowed, reason = policy.is_allowed_license("gitpython", license_text)

    assert license_text == "BSD-3-Clause"
    assert allowed is True
    assert reason == "permissive license"


def test_strawberry_graphql_license_is_reviewed_without_installed_metadata(
    monkeypatch,
):
    monkeypatch.setattr(policy, "installed_license_text", lambda _name: None)

    license_text = policy.resolve_license("strawberry-graphql")
    allowed, reason = policy.is_allowed_license("strawberry-graphql", license_text)

    assert license_text == "MIT"
    assert allowed is True
    assert reason == "permissive license"


def test_current_package_data_has_no_restricted_vocab_dumps():
    assert policy.audit_restricted_vocab_data(ROOT) == []


def test_current_bundled_resources_preserve_required_license_notices():
    assert policy.audit_bundled_license_notices(ROOT) == []


def test_missing_bundled_icu_license_fails_policy(tmp_path):
    rules_target = tmp_path / policy.ICU_RULES_PATH
    rules_target.parent.mkdir(parents=True)
    rules_target.write_bytes((ROOT / policy.ICU_RULES_PATH).read_bytes())
    (tmp_path / "NOTICE").write_bytes((ROOT / "NOTICE").read_bytes())

    findings = policy.audit_bundled_license_notices(tmp_path)

    assert findings == [f"missing bundled ICU license: {policy.ICU_LICENSE_PATH}"]


def test_gpl_dependency_fails_policy(tmp_path):
    pyproject = write_pyproject(
        tmp_path,
        """
[project]
name = "sample"
version = "0.0.1"
dependencies = ["example-gpl>=1"]
""",
    )

    results = policy.audit_pyproject(
        pyproject,
        reviewed_licenses={"example-gpl": "GPL-3.0-only"},
    )

    assert len(results) == 1
    assert results[0].allowed is False
    assert "not allowed" in results[0].reason


def test_extract_msg_is_an_explicit_subprocess_bridge_exception():
    allowed, reason = policy.is_allowed_license("extract-msg", "GPL-3.0-only")

    assert allowed is True
    assert "out-of-process Outlook MSG bridge" in reason


def test_elastic_dependency_fails_policy(tmp_path):
    pyproject = write_pyproject(
        tmp_path,
        """
[project]
name = "sample"
version = "0.0.1"
dependencies = ["source-available-package>=1"]
""",
    )

    results = policy.audit_pyproject(
        pyproject,
        reviewed_licenses={"source-available-package": "Elastic-2.0"},
    )

    assert len(results) == 1
    assert results[0].allowed is False
    assert "not allowed" in results[0].reason


def test_isc_dependency_passes_policy(tmp_path):
    pyproject = write_pyproject(
        tmp_path,
        """
[project]
name = "sample"
version = "0.0.1"
dependencies = ["permissive-package>=1"]
""",
    )

    results = policy.audit_pyproject(
        pyproject,
        reviewed_licenses={"permissive-package": "ISC"},
    )

    assert len(results) == 1
    assert results[0].allowed is True


def test_restricted_vocab_data_marker_fails_policy(tmp_path):
    restricted_dir = tmp_path / "openmed" / "clinical" / "grounding" / "data"
    restricted_dir.mkdir(parents=True)
    restricted_file = restricted_dir / "sct2_Concept_Full.txt"
    restricted_file.write_text("restricted fixture placeholder\n", encoding="utf-8")

    assert policy.audit_restricted_vocab_data(tmp_path) == [
        Path("openmed/clinical/grounding/data/sct2_Concept_Full.txt")
    ]


def test_built_wheel_rejects_restricted_vocabulary_data_entries(tmp_path):
    wheel = tmp_path / "openmed-0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("openmed/clinical/grounding/data/umls_concepts.csv", "x")
        archive.writestr("openmed/clinical/grounding/restricted.py", "# adapter")

    assert policy.audit_restricted_vocab_wheel(wheel) == [
        "openmed/clinical/grounding/data/umls_concepts.csv"
    ]


def test_built_wheel_allows_code_only_restricted_adapters(tmp_path):
    wheel = tmp_path / "openmed-0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("openmed/clinical/grounding/restricted.py", "# adapter")
        archive.writestr("openmed/eval/golden/synthetic.jsonl", '{"synthetic":true}')

    assert policy.audit_restricted_vocab_wheel(wheel) == []


def test_dev_optional_dependencies_are_not_audited(tmp_path):
    pyproject = write_pyproject(
        tmp_path,
        """
[project]
name = "sample"
version = "0.0.1"
dependencies = ["runtime-package>=1"]

[project.optional-dependencies]
dev = ["dev-only-gpl>=1"]
cli = ["cli-package>=1"]
""",
    )

    results = policy.audit_pyproject(
        pyproject,
        reviewed_licenses={
            "cli-package": "BSD-3-Clause",
            "dev-only-gpl": "GPL-3.0-only",
            "runtime-package": "MIT",
        },
    )

    assert {result.entry.name for result in results} == {
        "runtime-package",
        "cli-package",
    }
    assert all(result.allowed for result in results)


def test_main_returns_nonzero_for_disallowed_dependency(tmp_path, monkeypatch):
    pyproject = write_pyproject(
        tmp_path,
        """
[project]
name = "sample"
version = "0.0.1"
dependencies = ["example-gpl>=1"]
""",
    )
    monkeypatch.setattr(policy, "REVIEWED_LICENSES", {"example-gpl": "GPL-3.0-only"})

    assert policy.main(["--pyproject", str(pyproject)]) == 1


# Synthetic layouts deliberately contain no real vocabulary terms or records.
RF2_HEADER = b"id\teffectiveTime\tactive\tmoduleId\tconceptId\ttypeId\tterm\r\n"
CPT_HEADER = b"CPT_CODE|SHORT_DESCRIPTION|LONG_DESCRIPTION\n"


def _rrf_row(sab: str, *, trailing_separator: bool = True) -> bytes:
    fields = ["synthetic"] * 18
    fields[11] = sab
    return ("|".join(fields) + ("|" if trailing_separator else "") + "\n").encode(
        "ascii"
    )


@pytest.mark.parametrize(
    "directory",
    ["openmed", "tests/fixtures", "docs", "examples", "deploy/docker", "eval"],
)
@pytest.mark.parametrize("contents", [RF2_HEADER, _rrf_row("SNOMEDCT_US"), CPT_HEADER])
def test_renamed_restricted_data_is_detected(tmp_path, directory, contents):
    target = tmp_path / directory / "terms.tsv"
    target.parent.mkdir(parents=True)
    target.write_bytes(contents)

    assert policy.audit_restricted_vocab_data(tmp_path) == [
        Path(directory) / "terms.tsv"
    ]


@pytest.mark.parametrize(
    "contents",
    [
        RF2_HEADER,
        b"\xef\xbb\xbf" + RF2_HEADER,
        _rrf_row("SNOMEDCT_US", trailing_separator=False),
        b"\n" + _rrf_row("CPT4"),
        b"CPT Code,Long Descriptor\r\n",
    ],
)
def test_signature_not_dependent_on_filename_or_extension(tmp_path, contents):
    target = tmp_path / "terms"
    target.write_bytes(contents)
    assert policy.audit_restricted_vocab_data(tmp_path) == [Path("terms")]


@pytest.mark.parametrize(
    "contents",
    [
        _rrf_row("RXNORM"),
        b"one|two|SNOMEDCT_US|four\n",
        b"id\teffectiveTime\tactive\tmoduleIdExtra\n",
        b"zip_code,description\n00001,Synthetic place\n",
        b"CPT_CODE,unrelated_column\n",
        b"Describes an RF2 header: id\teffectiveTime\tactive\tmoduleId\n",
    ],
)
def test_no_signature_for_unrelated_data(tmp_path, contents):
    (tmp_path / "terms.tsv").write_bytes(contents)
    assert policy.audit_restricted_vocab_data(tmp_path) == []


def test_exact_digest_allowlist_rejects_modified_or_appended_fixture(
    tmp_path, monkeypatch
):
    digest = hashlib.sha256(RF2_HEADER).hexdigest()
    monkeypatch.setattr(
        policy, "REVIEWED_SYNTHETIC_VOCAB_DIGESTS", {digest: "Synthetic RF2 header"}
    )
    fixture = tmp_path / "tests" / "fixtures" / "synthetic.tsv"
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes(RF2_HEADER)
    assert policy.audit_restricted_vocab_data(tmp_path) == []
    fixture.write_bytes(RF2_HEADER + b"synthetic additional record\n")
    assert policy.audit_restricted_vocab_data(tmp_path) == [
        fixture.relative_to(tmp_path)
    ]
    fixture.write_bytes(RF2_HEADER + b"x" * policy.VOCAB_PREFIX_BYTES)
    assert policy.audit_restricted_vocab_data(tmp_path) == [
        fixture.relative_to(tmp_path)
    ]


def test_candidate_read_is_bounded_and_prefix_digest_is_not_full_digest(monkeypatch):
    monkeypatch.setattr(policy, "VOCAB_PREFIX_BYTES", len(RF2_HEADER))
    digest = hashlib.sha256(RF2_HEADER).hexdigest()
    # Even a digest of the bounded read, not just of the normal prefix,
    # cannot allow a truncated file.
    digest_plus_one = hashlib.sha256(RF2_HEADER + b"x").hexdigest()
    monkeypatch.setattr(
        policy,
        "REVIEWED_SYNTHETIC_VOCAB_DIGESTS",
        {digest: "Synthetic header", digest_plus_one: "Synthetic extended header"},
    )

    class BoundedStream(io.BytesIO):
        def read(self, size=-1):
            assert size == len(RF2_HEADER) + 1
            return super().read(size)

    stream = BoundedStream(RF2_HEADER + b"x" * 20)
    assert policy._restricted_vocab_entry("terms.tsv", stream)
    assert stream.tell() == len(RF2_HEADER) + 1


def _write_sdist(path, entries):
    with tarfile.open(path, mode="w:gz") as archive:
        for name, contents in entries:
            member = tarfile.TarInfo(name)
            member.size = len(contents)
            archive.addfile(member, io.BytesIO(contents))


def test_distributions_reject_renamed_content_and_preserve_old_name_check(tmp_path):
    entries = [
        ("openmed/data/terms.tsv", RF2_HEADER),
        ("openmed/data/renamed", _rrf_row("SNOMEDCT_US")),
        ("openmed/data/descriptor.dat", CPT_HEADER),
        ("openmed/data/sct2_legacy.txt", b"synthetic marker only"),
        ("openmed/data/public.tsv", _rrf_row("RXNORM")),
        ("openmed/restricted.py", b"# code-only adapter"),
    ]
    wheel = tmp_path / "openmed.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, contents in entries:
            archive.writestr(name, contents)
    sdist = tmp_path / "openmed.tar.gz"
    _write_sdist(sdist, [("openmed-0/" + name, contents) for name, contents in entries])

    expected = sorted(name for name, _ in entries[:4])
    assert policy.audit_restricted_vocab_wheel(wheel) == expected
    assert policy.audit_restricted_vocab_sdist(sdist) == [
        "openmed-0/" + name for name in expected
    ]


def test_exact_synthetic_digest_applies_across_distributions(tmp_path, monkeypatch):
    monkeypatch.setattr(
        policy,
        "REVIEWED_SYNTHETIC_VOCAB_DIGESTS",
        {hashlib.sha256(RF2_HEADER).hexdigest(): "Synthetic RF2 header"},
    )
    wheel = tmp_path / "openmed.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("openmed/data/fixture.tsv", RF2_HEADER)
        archive.writestr("openmed/data/changed.tsv", RF2_HEADER + b"x")
    sdist = tmp_path / "openmed.tar.gz"
    _write_sdist(
        sdist,
        [
            ("openmed-0/tests/fixtures/fixture.tsv", RF2_HEADER),
            ("openmed-0/tests/fixtures/changed.tsv", RF2_HEADER + b"x"),
        ],
    )
    assert policy.audit_restricted_vocab_wheel(wheel) == ["openmed/data/changed.tsv"]
    assert policy.audit_restricted_vocab_sdist(sdist) == [
        "openmed-0/tests/fixtures/changed.tsv"
    ]


def test_main_rejects_sdist_and_reports_only_member_name(tmp_path, monkeypatch, capsys):
    sdist = tmp_path / "openmed.tar.gz"
    sentinel = b"SYNTHETIC_CONTENT_MUST_NOT_BE_PRINTED"
    _write_sdist(sdist, [("openmed-0/data/terms.tsv", RF2_HEADER + sentinel)])
    # The fixture is otherwise a valid policy checkout, so this tests the
    # sdist result independently of dependency or notice failures.
    monkeypatch.setattr(policy, "audit_pyproject", lambda _: [])
    monkeypatch.setattr(policy, "audit_bundled_license_notices", lambda _: [])
    assert policy.main(["--project-root", str(tmp_path), "--sdist", str(sdist)]) == 1
    report = capsys.readouterr()
    assert "openmed-0/data/terms.tsv" in report.err
    assert sentinel.decode() not in report.err + report.out


@pytest.mark.parametrize(
    "contents",
    [
        b"0000F\tSynthetic alpha\n0000T\tSynthetic beta\n0000U\tSynthetic gamma\n",
        b"".join(
            f"{code} {'Synthetic descriptor':<28}\n".encode("ascii")
            for code in ("00000", "00001", "00002")
        ),
    ],
)
def test_headerless_cpt_descriptor_layout(tmp_path, contents):
    (tmp_path / "renamed.dat").write_bytes(contents)
    assert policy.audit_restricted_vocab_data(tmp_path) == [Path("renamed.dat")]


def test_generic_headerless_numeric_description_rows_are_not_cpt(tmp_path):
    target = tmp_path / "public.tsv"
    target.write_bytes(
        b"00001\tSynthetic city\n00002\tSynthetic town\n00003\tVillage\n"
    )
    assert policy.audit_restricted_vocab_data(tmp_path) == []

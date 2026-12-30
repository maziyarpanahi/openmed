"""Test synthetic, offline vocabulary package metadata and legacy projections."""

from __future__ import annotations

import hashlib
import json

import pytest
from jsonschema import Draft202012Validator

from openmed.clinical.grounding import snapshot_cache, vocab
from openmed.clinical.terminology import provenance
from openmed.clinical.terminology.package import VocabularyPackageManifest
from openmed.core.schemas.contract_registry import default_schema_contract_registry


@pytest.fixture
def payload():
    return {
        "schema_version": "1.0.0",
        "system_key": "loinc",
        "system_uri": "http://loinc.org",
        "release_version": "test-2026.01",
        "effective_date": "2026-01-01",
        "expiry_date": "2027-01-01",
        "license_class": "open_terms",
        "required_notice_files": ["notices/LOINC.txt"],
        "source_artifact_digests": {"inputs/fixture.zip": "1" * 64},
        "content_files": {
            "concepts": {"path": "concepts.tsv", "sha256": "2" * 64},
            "hierarchy": {"path": "hierarchy.tsv", "sha256": "3" * 64},
            "properties": {"path": "properties.tsv", "sha256": "4" * 64},
            "designations": {"path": "designations.tsv", "sha256": "5" * 64},
        },
        "builder_version": "0.1.0",
        "redistributable": False,
    }


def validator():
    schema = (
        default_schema_contract_registry().contract("vocabulary_package").load_schema()
    )
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(
        schema, format_checker=Draft202012Validator.FORMAT_CHECKER
    )


def test_manifest_round_trips_and_validates(payload):
    manifest = VocabularyPackageManifest.from_dict(payload)
    snapshot = manifest.to_dict()
    assert manifest.languages is None
    assert "languages" not in snapshot
    assert snapshot == payload
    validator().validate(snapshot)
    assert (
        VocabularyPackageManifest.from_dict(json.loads(json.dumps(snapshot)))
        == manifest
    )
    snapshot["content_files"]["concepts"]["path"] = "changed"
    assert manifest.content_files["concepts"]["path"] == "concepts.tsv"


def test_manifest_languages_are_canonical_unique_and_sorted(payload):
    raw_languages = ["HI", "zh-hant-tw", "en-us", "es"]
    data = payload | {"languages": raw_languages}
    validator().validate(data)
    manifest = VocabularyPackageManifest.from_dict(data)
    expected = ["en-US", "es", "hi", "zh-Hant-TW"]
    assert manifest.languages == tuple(expected)
    assert manifest.to_dict() == payload | {"languages": expected}
    validator().validate(manifest.to_dict())
    assert (
        VocabularyPackageManifest.from_dict(json.loads(json.dumps(manifest.to_dict())))
        == manifest
    )
    assert (
        VocabularyPackageManifest.from_dict(
            payload | {"languages": list(reversed(raw_languages))}
        )
        == manifest
    )

    raw_languages.append("fr")
    manifest.to_dict()["languages"].append("pt")
    assert manifest.languages == tuple(expected)


def test_explicit_empty_languages_is_distinct_from_omission(payload):
    unspecified = VocabularyPackageManifest.from_dict(payload)
    explicit = VocabularyPackageManifest.from_dict(payload | {"languages": []})
    assert unspecified.languages is None
    assert explicit.languages == ()
    assert unspecified != explicit
    assert explicit.to_dict() == payload | {"languages": []}
    validator().validate(explicit.to_dict())


@pytest.mark.parametrize(
    "languages",
    [
        None,
        "en",
        {"en": True},
        [1],
        [""],
        ["en_US"],
        ["en-"],
        ["en\n"],
        ["en-Latn-US-abcdefghi"],
        ["en", "en"],
        ["x-private"],
    ],
)
def test_manifest_languages_reject_malformed_metadata(payload, languages):
    data = payload | {"languages": languages}
    assert not validator().is_valid(data)
    with pytest.raises(ValueError, match="languages"):
        VocabularyPackageManifest.from_dict(data)


@pytest.mark.parametrize("languages", [["en-US", "EN-us"], ["sl-rozaj-ROZAJ"]])
def test_manifest_languages_reject_canonical_duplicates(payload, languages):
    # The schema's uniqueItems only detects identical JSON values.
    with pytest.raises(ValueError, match="languages"):
        VocabularyPackageManifest.from_dict(payload | {"languages": languages})


def test_manifest_language_option_does_not_open_unknown_or_missing_fields(payload):
    data = payload | {"languages": ["en", "es"], "unknown": "synthetic-marker"}
    assert not validator().is_valid(data)
    with pytest.raises(ValueError, match="manifest"):
        VocabularyPackageManifest.from_dict(data)
    del data["unknown"]
    del data["system_key"]
    assert not validator().is_valid(data)
    with pytest.raises(ValueError, match="manifest"):
        VocabularyPackageManifest.from_dict(data)


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        (
            {"license_class": "user_licensed", "redistributable": True},
            "redistributable",
        ),
        ({"required_notice_files": []}, "required_notice_files"),
        ({"display": "synthetic-marker"}, "manifest"),
        ({"concept_rows": []}, "manifest"),
        ({"required_notice_files": ["../payload"]}, "path"),
        ({"source_artifact_digests": {"archive.zip": "not-a-digest"}}, "sha256"),
    ],
)
def test_schema_and_parser_reject_invalid_metadata(payload, changes, field):
    data = payload | changes
    assert not validator().is_valid(data)
    with pytest.raises(ValueError, match=field) as exc:
        VocabularyPackageManifest.from_dict(data)
    assert "synthetic-marker" not in str(exc.value)


@pytest.mark.parametrize("field", ["effective_date", "expiry_date"])
@pytest.mark.parametrize("invalid_date", ["20260101", "2026-W01-1", "2026-02-29"])
def test_manifest_dates_follow_extended_calendar_profile(payload, field, invalid_date):
    data = payload | {field: invalid_date}
    assert not validator().is_valid(data)
    with pytest.raises(ValueError, match=field) as exc:
        VocabularyPackageManifest.from_dict(data)
    assert invalid_date not in str(exc.value)


def test_parser_checks_date_order_and_path_collisions(payload):
    with pytest.raises(ValueError, match="expiry_date"):
        VocabularyPackageManifest.from_dict(payload | {"expiry_date": "2025-12-31"})
    payload["content_files"]["hierarchy"]["path"] = "concepts.tsv"
    with pytest.raises(ValueError, match="content_files"):
        VocabularyPackageManifest.from_dict(payload)


@pytest.mark.parametrize("language_metadata", [{}, {"languages": ["en", "es", "hi"]}])
def test_legacy_loaders_accept_projections(payload, tmp_path, language_metadata):
    synthetic = b"code\tpreferred_term\nSYN-001\tFixture term\n"
    payload["content_files"]["concepts"]["sha256"] = hashlib.sha256(
        synthetic
    ).hexdigest()
    manifest = VocabularyPackageManifest.from_dict(payload | language_metadata)
    original = VocabularyPackageManifest.from_dict(payload)

    loader = vocab.VocabLoader(cache_dir=tmp_path / "free")
    free_dir = tmp_path / "free" / "loinc"
    free_dir.mkdir(parents=True)
    (free_dir / "concepts.tsv").write_bytes(synthetic)
    legacy = manifest.to_vocabulary_snapshot(artifact_format="tsv")
    assert legacy == original.to_vocabulary_snapshot(artifact_format="tsv")
    (free_dir / "manifest.json").write_text(
        json.dumps(legacy.to_dict()), encoding="utf-8"
    )
    index = loader.get_index("loinc")
    assert index.concept_count == 1

    cache = snapshot_cache.TerminologySnapshotCache(tmp_path / "index")
    cached = cache.store(
        index, system_uri=manifest.system_uri, release_version=manifest.release_version
    )
    projected = manifest.to_cache_snapshot(
        index,
        artifact_sha256=hashlib.sha256(cached.artifact_path.read_bytes()).hexdigest(),
    )
    assert projected == original.to_cache_snapshot(
        index,
        artifact_sha256=hashlib.sha256(cached.artifact_path.read_bytes()).hexdigest(),
    )
    assert projected.to_dict() == json.loads(
        cached.manifest_path.read_text(encoding="utf-8")
    )
    cached.manifest_path.write_text(json.dumps(projected.to_dict()), encoding="utf-8")
    assert (
        snapshot_cache.load_snapshot(cached.artifact_path).content_hash
        == index.content_hash
    )

    freshness = manifest.to_freshness_snapshot(imported_at="2026-01-02T00:00:00Z")
    assert freshness == original.to_freshness_snapshot(
        imported_at="2026-01-02T00:00:00Z"
    )
    reloaded = provenance.load_snapshot_manifest(
        freshness.write_json(tmp_path / "freshness.json")
    )
    assert reloaded == freshness
    assert not reloaded.is_expired("2026-12-31T23:59:59Z")
    assert reloaded.is_expired("2027-01-01T00:00:00Z")
    assert "Fixture term" not in json.dumps(manifest.to_dict())


def test_restricted_package_cannot_project_to_free_vocabulary_loader(payload):
    manifest = VocabularyPackageManifest.from_dict(
        payload | {"license_class": "user_licensed"}
    )
    with pytest.raises(ValueError, match="license_class"):
        manifest.to_vocabulary_snapshot(artifact_format="tsv")

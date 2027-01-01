"""Focused tests for the local RxNorm vocabulary loader."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import pytest

from openmed.clinical.grounding import (
    RXNORM_SYSTEM_URI,
    RestrictedVocabularyLoaderError,
    RxNormLoader,
    SnapshotPolicyError,
    TerminologySnapshotCache,
    VocabularyLoaderRegistry,
    validate_vocabulary_loader,
)


def _conso_row(
    rxcui: str,
    tty: str,
    term: str,
    *,
    preferred: bool = True,
    sab: str = "RXNORM",
) -> str:
    fields = [""] * 18
    fields[0] = rxcui
    fields[1] = "ENG"
    fields[6] = "Y" if preferred else "N"
    fields[11] = sab
    fields[12] = tty
    fields[13] = rxcui
    fields[14] = term
    return "|".join(fields) + "|"


def _relation_row(source: str, target: str, relation: str) -> str:
    fields = [""] * 15
    fields[0] = source
    fields[3] = "RO"
    fields[4] = target
    fields[7] = relation
    return "|".join(fields) + "|"


def _release(tmp_path: Path) -> Path:
    release = tmp_path / "rxnorm"
    release.mkdir()
    (release / "RXNCONSO.RRF").write_text(
        "\n".join(
            [
                _conso_row("100", "IN", "acetaminophen"),
                _conso_row("200", "SBD", "Tylenol 500 MG Oral Tablet"),
                _conso_row("300", "BN", "Tylenol"),
                _conso_row("400", "DF", "Oral Tablet"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (release / "RXNREL.RRF").write_text(
        "\n".join(
            [
                _relation_row("200", "100", "has_ingredient"),
                _relation_row("300", "200", "has_tradename"),
                _relation_row("200", "400", "has_dose_form"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return release


def test_brand_and_product_resolve_to_ingredient_with_tty_and_dose_form(tmp_path):
    loader = RxNormLoader(_release(tmp_path))

    match = loader.resolve_one("Tylenol")
    product = loader.resolve_one("Tylenol 500 MG Oral Tablet", tty="SBD")

    assert match is not None
    assert match.code == "100"
    assert match.metadata["matched_rxcui"] == "300"
    assert match.metadata["tty"] == "BN"
    assert match.metadata["normalized_ingredient"] == "acetaminophen"
    assert product is not None
    assert product.code == "100"
    assert product.metadata["tty"] == "SBD"
    assert product.metadata["dose_form"] == "Oral Tablet"


def test_tty_filter_uses_requested_type_and_deterministic_fallback(tmp_path):
    loader = RxNormLoader(_release(tmp_path))

    requested = loader.resolve_one("Tylenol 500 MG Oral Tablet", tty="SBD")
    fallback = loader.resolve_one("acetaminophen", tty="SBD")
    repeated = loader.resolve_one("acetaminophen", tty="SBD")

    assert requested is not None
    assert requested.metadata["tty"] == "SBD"
    assert fallback is not None
    assert fallback.metadata["tty"] == "IN"
    assert fallback == repeated
    assert loader.available_ttys == ("SBD", "BN", "IN", "DF")


def test_loader_conforms_to_registry_and_returns_matcher_terms(tmp_path):
    loader = RxNormLoader(_release(tmp_path))

    assert validate_vocabulary_loader(loader) is loader
    registry = VocabularyLoaderRegistry()
    registry.register(loader)
    matcher = registry.matcher(RXNORM_SYSTEM_URI)

    matches = matcher.lookup("Tylenol")
    assert matches
    assert matches[0].code == "100"
    assert matches[0].metadata["tty"] == "BN"


def test_jsonl_projection_supports_inline_ingredient_relationship(tmp_path):
    projection = tmp_path / "rxnorm.jsonl"
    projection.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "rxcui": "100",
                        "tty": "IN",
                        "term": "acetaminophen",
                    }
                ),
                json.dumps(
                    {
                        "rxcui": "200",
                        "tty": "SBD",
                        "term": "Synthetic Brand",
                        "relationships": [
                            {
                                "source": "200",
                                "target": "100",
                                "relation": "has_ingredient",
                            }
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    match = RxNormLoader(projection).resolve_one("Synthetic Brand")

    assert match is not None
    assert match.code == "100"
    assert match.metadata["tty"] == "SBD"


def _mixed_release(tmp_path: Path) -> Path:
    conso = tmp_path / "RXNCONSO.RRF"
    conso.write_text(
        "\n".join(
            [
                _conso_row("100", "IN", "Synthetic public atom"),
                _conso_row("100", "IN", "Synthetic private alias", sab="SRC_A"),
                _conso_row("200", "IN", "Synthetic private A", sab="SRC_A"),
                _conso_row("300", "SCD", "Synthetic private B", sab="SRC_B"),
                _conso_row("400", "IN", "Synthetic unknown source", sab=""),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return conso


def test_rrf_filters_to_rxnorm_and_reports_source_counts(tmp_path):
    loader = RxNormLoader(_mixed_release(tmp_path))

    assert loader.allowed_sources == {"RXNORM"}
    assert loader.redistributable
    assert not loader.restricted_license
    assert set(loader.load()) == {"Synthetic public atom"}
    assert loader.resolve_one("Synthetic private alias") is None
    assert loader.resolve_one("Synthetic private B") is None
    assert loader.provenance == {
        "excluded_rows_by_source": {"SRC_A": 2, "SRC_B": 1, "UNKNOWN": 1}
    }
    assert "Synthetic" not in json.dumps(loader.provenance)
    assert not loader.get_index().restricted_license


def test_explicit_source_opt_in_is_restricted_and_not_cached_without_permission(
    tmp_path,
):
    conso = _mixed_release(tmp_path)
    loader = RxNormLoader(conso, allowed_sources=("rxnorm", "src_a"))

    assert loader.restricted_license
    assert not loader.redistributable
    with pytest.raises(RestrictedVocabularyLoaderError):
        VocabularyLoaderRegistry().register(loader)
    assert set(loader.load()) == {
        "Synthetic public atom",
        "Synthetic private alias",
        "Synthetic private A",
    }
    assert loader.provenance == {"excluded_rows_by_source": {"SRC_B": 1, "UNKNOWN": 1}}

    index = loader.get_index()
    assert index.restricted_license
    assert index.lookup("Synthetic private A").code == "200"
    cache_dir = tmp_path / "snapshots"
    cache = TerminologySnapshotCache(cache_dir, local_only=False)
    with pytest.raises(SnapshotPolicyError, match="allow_restricted=True"):
        cache.store(index, RXNORM_SYSTEM_URI, "synthetic")
    with pytest.raises(SnapshotPolicyError, match="allow_restricted=True"):
        cache.store(index, RXNORM_SYSTEM_URI, "synthetic", restricted=False)
    transient = cache.load_or_build(RXNORM_SYSTEM_URI, "synthetic", loader.get_index)
    assert transient.index.restricted_license
    assert transient.artifact_path is None
    assert not cache_dir.exists()

    allowed = TerminologySnapshotCache(
        cache_dir, allow_restricted=True, local_only=False
    )
    stored = allowed.store(index, RXNORM_SYSTEM_URI, "synthetic")
    reloaded = allowed.load(
        RXNORM_SYSTEM_URI, "synthetic", restricted=True, content_hash=index.content_hash
    )
    assert reloaded is not None
    assert reloaded.index.restricted_license
    assert reloaded.lookup("Synthetic private A").code == "200"
    assert (
        cache.load(RXNORM_SYSTEM_URI, "synthetic", content_hash=stored.content_hash)
        is None
    )
    assert allowed.load(RXNORM_SYSTEM_URI, "synthetic") is None

    public = RxNormLoader(conso)
    public_snapshot = allowed.load_or_build(
        RXNORM_SYSTEM_URI, "synthetic", public.get_index
    )
    assert not public_snapshot.index.restricted_license
    assert public_snapshot.lookup("Synthetic private A") is None
    restricted_snapshot = allowed.load_or_build(
        RXNORM_SYSTEM_URI, "synthetic", loader.get_index
    )
    assert restricted_snapshot.index.restricted_license
    assert restricted_snapshot.lookup("Synthetic private A").code == "200"


@pytest.mark.parametrize("extension", ["csv", "tsv", "json", "jsonl"])
@pytest.mark.parametrize("archive", [False, True])
def test_projection_source_filtering_is_consistent_across_formats(
    tmp_path, extension, archive
):
    projection = tmp_path / f"atoms.{extension}"
    rows = [
        {"rxcui": "100", "tty": "IN", "term": "Synthetic public", "SAB": "RXNORM"},
        {"rxcui": "200", "tty": "IN", "term": "Synthetic private", "SAB": "SRC_A"},
        {"rxcui": "300", "tty": "IN", "term": "Synthetic unknown", "SAB": ""},
    ]
    if extension in {"csv", "tsv"}:
        with projection.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(rows[0]),
                delimiter="," if extension == "csv" else "\t",
            )
            writer.writeheader()
            writer.writerows(rows)
    elif extension == "json":
        projection.write_text(json.dumps(rows), encoding="utf-8")
    else:
        projection.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
    if archive:
        path = tmp_path / "release.zip"
        with zipfile.ZipFile(path, "w") as handle:
            handle.write(projection, arcname=f"rrf/{projection.name}")
    else:
        path = projection

    default = RxNormLoader(path)
    assert set(default.load()) == {"Synthetic public"}
    assert default.provenance == {"excluded_rows_by_source": {"SRC_A": 1, "UNKNOWN": 1}}
    opted_in = RxNormLoader(path, allowed_sources=("RXNORM", "SRC_A"))
    assert set(opted_in.load()) == {"Synthetic public", "Synthetic private"}


@pytest.mark.parametrize("extension", ["csv", "tsv", "json", "jsonl"])
def test_projection_without_sab_remains_compatible(tmp_path, extension):
    projection = tmp_path / f"atoms.{extension}"
    row = {"rxcui": "100", "tty": "IN", "term": "Synthetic legacy"}
    if extension in {"csv", "tsv"}:
        delimiter = "," if extension == "csv" else "\t"
        projection.write_text(
            delimiter.join(row) + "\n" + delimiter.join(row.values()) + "\n",
            encoding="utf-8",
        )
    else:
        projection.write_text(
            json.dumps([row] if extension == "json" else row) + "\n",
            encoding="utf-8",
        )

    loader = RxNormLoader(projection)
    assert set(loader.load()) == {"Synthetic legacy"}
    assert loader.provenance == {"excluded_rows_by_source": {}}


@pytest.mark.parametrize("sources", ["RXNORM", (), ("",), ("contains text",)])
def test_allowed_sources_rejects_invalid_source_configuration(tmp_path, sources):
    with pytest.raises(ValueError, match="allowed_sources"):
        RxNormLoader(tmp_path, allowed_sources=sources)

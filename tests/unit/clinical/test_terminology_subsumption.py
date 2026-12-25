"""Offline CodeSystem comparisons against synthetic local releases."""

import pytest

from openmed.clinical.grounding import (
    VocabularyLoaderRegistry,
    register_loader,
    registry,
)
from openmed.clinical.grounding.loaders import (
    HPO_SYSTEM_URI,
    ICD10CM_SYSTEM_URI,
    HPOVocabularyLoader,
    Icd10cmLoader,
    LoincLoader,
)
from openmed.clinical.terminology.subsumption import (
    CodeNotFoundError,
    HierarchyUnavailableError,
    subsumes,
)


@pytest.fixture(autouse=True)
def local_releases(monkeypatch, tmp_path):
    monkeypatch.setattr(registry, "_VOCABULARY_LOADERS", VocabularyLoaderRegistry())
    icd = tmp_path / "tabular.tsv"
    icd.write_text(
        "code\tdescription\nA00\tCategory\nA00.1\tChild\nA00.11\tLeaf\nB00\tOther\n",
        encoding="utf-8",
    )
    register_loader(Icd10cmLoader(icd, version="fixture"))
    hpo = tmp_path / "terms.obo"
    hpo.write_text(
        "[Term]\nid: HP:0000001\nname: Root\n\n"
        "[Term]\nid: HP:0000002\nname: Left\nis_a: HP:0000001\n\n"
        "[Term]\nid: HP:0000003\nname: Right\nis_a: HP:0000001\n\n"
        "[Term]\nid: HP:0000004\nname: Both\nis_a: HP:0000002\nis_a: HP:0000003\n",
        encoding="utf-8",
    )
    register_loader(HPOVocabularyLoader(hpo))


@pytest.mark.parametrize(
    "system, a, b, expected",
    [
        (ICD10CM_SYSTEM_URI, "A00", "A00.1", "subsumes"),
        (ICD10CM_SYSTEM_URI, "A00.1", "A00", "subsumed-by"),
        (ICD10CM_SYSTEM_URI, "A00", "a0011", "subsumes"),
        (ICD10CM_SYSTEM_URI, "a001", "A00.1", "equivalent"),
        (ICD10CM_SYSTEM_URI, "A00", "B00", "not-subsumed"),
        (HPO_SYSTEM_URI, "HP:0000002", "HP:0000003", "not-subsumed"),
        (HPO_SYSTEM_URI, "HP:0000003", "HP:0000004", "subsumes"),
        (HPO_SYSTEM_URI, "HP:0000004", "HP:0000001", "subsumed-by"),
        (HPO_SYSTEM_URI, "HP:0000001", "HP:0000001", "equivalent"),
    ],
)
def test_subsumes(system, a, b, expected):
    result = subsumes(system, a, b)
    assert result == expected
    assert result.to_parameters() == {
        "resourceType": "Parameters",
        "parameter": [{"name": "outcome", "valueCode": expected}],
    }


@pytest.mark.parametrize(
    "system, known", [(ICD10CM_SYSTEM_URI, "A00"), (HPO_SYSTEM_URI, "HP:0000001")]
)
def test_unknown_code(system, known):
    for a, b in [("missing", known), (known, "missing"), ("missing", "missing")]:
        with pytest.raises(CodeNotFoundError) as error:
            subsumes(system, a, b)
        assert "missing" not in str(error.value)


@pytest.mark.integration
def test_registered_release_version():
    assert subsumes(ICD10CM_SYSTEM_URI, "A00", "A00.1", "fixture") == "subsumes"
    with pytest.raises(HierarchyUnavailableError):
        subsumes(ICD10CM_SYSTEM_URI, "A00", "A00.1", "other")
    with pytest.raises(HierarchyUnavailableError):
        subsumes(HPO_SYSTEM_URI, "HP:0000001", "HP:0000001", "other")


def test_unavailable_hierarchy(tmp_path):
    register_loader(LoincLoader(tmp_path))
    for system in (LoincLoader.system_uri, "urn:unregistered"):
        with pytest.raises(HierarchyUnavailableError):
            subsumes(system, "same", "same")


def test_unreadable_release_hides_path(tmp_path):
    register_loader(HPOVocabularyLoader(tmp_path / "private.obo"), replace=True)
    with pytest.raises(HierarchyUnavailableError) as error:
        subsumes(HPO_SYSTEM_URI, "HP:0000001", "HP:0000002")
    assert "private.obo" not in str(error.value)
    assert error.value.__context__ is None

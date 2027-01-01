"""Local FHIR R4 CodeSystem/$subsumes over registered vocabulary releases."""

from enum import StrEnum

from openmed.clinical.grounding import (
    InvalidVocabularyLoaderError,
    VocabLoaderError,
    get_loader,
)
from openmed.clinical.grounding.loaders import HPOVocabularyLoader, Icd10cmLoader
from openmed.core.errors import OpenMedError


class CodeNotFoundError(OpenMedError):
    """A code is absent from the selected release."""

    code = "code_not_found"


class HierarchyUnavailableError(OpenMedError):
    """The requested system or release has no usable local hierarchy."""

    code = "hierarchy_unavailable"


class SubsumptionOutcome(StrEnum):
    """Relationship of the first code to the second."""

    EQUIVALENT = "equivalent"
    SUBSUMES = "subsumes"
    SUBSUMED_BY = "subsumed-by"
    NOT_SUBSUMED = "not-subsumed"

    def to_parameters(self) -> dict[str, object]:
        """Return the FHIR R4 Parameters resource for this outcome."""
        return {
            "resourceType": "Parameters",
            "parameter": [{"name": "outcome", "valueCode": self.value}],
        }


def subsumes(
    system: str, code_a: str, code_b: str, version: str | None = None
) -> SubsumptionOutcome:
    """Compare two codes in one registered local hierarchy.

    Args:
        system: Canonical ICD-10-CM or HPO system URI.
        code_a: First code.
        code_b: Second code.
        version: Require this exact release identifier when supplied.

    Returns:
        The relationship of code_a to code_b.

    Raises:
        CodeNotFoundError: Either code is unknown.
        HierarchyUnavailableError: The requested hierarchy cannot be used.
    """
    try:
        loader = get_loader(system)
    except (KeyError, InvalidVocabularyLoaderError):
        loader = None
    if not isinstance(loader, (Icd10cmLoader, HPOVocabularyLoader)) or (
        version is not None and loader.version != version
    ):
        raise HierarchyUnavailableError("No matching local hierarchy.")

    a = _ancestors(loader, code_a)
    b = _ancestors(loader, code_b)
    if a == b:
        return SubsumptionOutcome.EQUIVALENT
    if a < b:
        return SubsumptionOutcome.SUBSUMES
    if b < a:
        return SubsumptionOutcome.SUBSUMED_BY
    return SubsumptionOutcome.NOT_SUBSUMED


def _ancestors(loader: Icd10cmLoader | HPOVocabularyLoader, code: str) -> set[str]:
    """Include the canonical code itself and every branch of the HPO hierarchy."""
    try:
        ancestors = loader.ancestors(code, include_self=True)
    except KeyError:
        ancestors = ()  # Match the empty ICD-10-CM path for an unknown code.
    except (VocabLoaderError, OSError, ValueError):
        ancestors = None
    if ancestors is None:
        raise HierarchyUnavailableError("Cannot read local hierarchy.")
    if not ancestors:
        raise CodeNotFoundError("Unknown code in local hierarchy.")
    return set(ancestors)

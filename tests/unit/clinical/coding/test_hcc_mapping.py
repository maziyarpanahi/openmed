"""Offline unit and integration tests for CMS-HCC V28 ICD-10-CM mapping loading."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
from pathlib import Path

import pytest

from openmed.clinical.coding import (
    CMS_HCC_LICENSE_NOTE,
    CMS_HCC_V28_MODEL_VERSION,
    HCC_MAPPING_SCHEMA_VERSION,
    CmsHccMapping,
    CmsHccMappingLoader,
    HccCodeMapping,
    HccMappingError,
    HccMappingFormatError,
    HccModelVersionError,
    HccPaymentYearMismatchError,
    load_cms_hcc_v28_mapping,
    normalize_hcc_category,
    normalize_icd10cm_code,
)
from openmed.clinical.coding import hcc as hcc_module
from openmed.clinical.grounding.loaders.icd10cm_loader import (
    ICD10CM_SYSTEM_URI,
    Icd10cmLoader,
)


def _icd10cm_fixture(tmp_path: Path) -> Icd10cmLoader:
    """Build a synthetic ICD-10-CM fixture covering dotted, multi-row, and header codes."""

    release = tmp_path / "synthetic-icd10cm"
    release.mkdir()
    (release / "icd10cm_tabular.tsv").write_text(
        "code\tdescription\tbillable\n"
        "E08\tSynthetic parent diabetes category\tfalse\n"
        "E08.3511\tSynthetic dual-V28 diabetic complication\ttrue\n"
        "E11.22\tSynthetic diabetes with chronic kidney condition\ttrue\n"
        "I50.9\tSynthetic heart failure condition\ttrue\n"
        "N18.30\tSynthetic chronic kidney condition\ttrue\n"
        "J44.9\tSynthetic inactive-for-year condition\ttrue\n"
        "B20\tSynthetic HCC1 condition\ttrue\n",
        encoding="utf-8",
    )
    return Icd10cmLoader(release)


def _cms_2027_csv_fixture(tmp_path: Path) -> Path:
    """Build a synthetic CMS-shaped 2027 Midyear/Final ICD-10-CM mappings CSV export."""

    csv_path = tmp_path / "2027_midyear_final_mappings.csv"
    csv_path.write_text(
        "\ufeff"
        "2027 Midyear/Final ICD-10-CM Mappings,,,,,,\n"
        "Includes ICD-10-CM codes valid in CY2026 (FY2026 and FY2027),,,,,,\n"
        ",,,,,,\n"
        "Diagnosis Code,Description,CMS-HCC ESRD Model Category V21,"
        "CMS-HCC ESRD Model Category V21 for 2027 Payment Year,"
        "CMS-HCC Model Category V28,"
        "CMS-HCC Model Category V28 for 2027 Payment Year\n"
        # Multi-row code with two distinct V28 categories (37 and 298)
        "E083511,Synthetic dual-V28 diabetic complication,18,Yes,37,Yes\n"
        "E083511,Synthetic dual-V28 diabetic complication,--,--,298,Yes\n"
        # Two-row code: second row adds only ESRD V21 and V28 cell is empty with '--' flag
        "E1122,Synthetic diabetes with CKD,18,Yes,37,Yes\n"
        "E1122,Synthetic diabetes with CKD,136,Yes,,--\n"
        # Second row with active 'Yes' flag but empty/'--' V28 category adds nothing
        "E1122,Synthetic diabetes with CKD,--,--,--,Yes\n"
        # Populated V28 category paired with '--' payment-year flag must be skipped
        "E1122,Synthetic diabetes with CKD,--,--,298,--\n"
        # Single-row code with duplicate entry to verify deduplication
        "I509,Synthetic heart failure,85,Yes,226,Yes\n"
        "I509,Synthetic heart failure,--,--,226,Yes\n"
        # Code marked 'No' for 2027 Payment Year must not be mapped
        "J449,Synthetic inactive condition,--,--,280,No\n"
        # Valid-shaped code absent from the supplied ICD-10-CM fixture (2 rows -> 1 code)
        "Q9988,Synthetic unmatched CY code,--,--,155,Yes\n"
        "Q9988,Synthetic unmatched CY code,--,--,156,Yes\n"
        # Second unmatched code absent from the supplied ICD-10-CM fixture
        "Z9989,Synthetic unmatched second code,--,--,329,Yes\n"
        # Code in ICD-10-CM fixture whose V28 cell is '--' even though row exists
        "N1830,Synthetic CKD without V28 row,--,--,--,--\n",
        encoding="utf-8",
    )
    return csv_path


def test_loads_synthetic_cms_v28_mapping_with_multi_row_and_empty_second_row(
    tmp_path: Path,
) -> None:
    icd10 = _icd10cm_fixture(tmp_path)
    csv_path = _cms_2027_csv_fixture(tmp_path)

    mapping = load_cms_hcc_v28_mapping(
        csv_path,
        payment_year=2027,
        icd10cm_loader=icd10,
        release_label="2027-midyear-final",
    )

    assert isinstance(mapping, CmsHccMapping)
    assert mapping.payment_year == 2027
    assert mapping.model_version == CMS_HCC_V28_MODEL_VERSION

    # Composite key (canonical code, model_version) -> deduplicated frozenset
    assert mapping.mappings[("E08.3511", "V28")] == frozenset({"HCC37", "HCC298"})
    # E1122 keeps only HCC37; empty/'--' V28 rows and '--'-flagged rows add nothing
    assert mapping.mappings[("E11.22", "V28")] == frozenset({"HCC37"})
    assert mapping.mappings[("I50.9", "V28")] == frozenset({"HCC226"})

    # Dotless and dotted lookups both normalize cleanly and return sorted tuples
    assert mapping.categories_for("E083511") == ("HCC37", "HCC298")
    assert mapping.categories_for("e08.3511") == ("HCC37", "HCC298")
    assert mapping.categories_for("E1122") == ("HCC37",)
    assert mapping.categories_for("I50.9") == ("HCC226",)

    # Inactive ('No') and empty/'--' codes are not mapped
    assert mapping.categories_for("J449") == ()
    assert mapping.categories_for("N1830") == ()
    assert not mapping.has_code("J44.9")

    # Lookup returns typed HccCodeMapping or None
    looked_up = mapping.lookup("E083511", payment_year=2027, model_version="v28")
    assert looked_up == HccCodeMapping(
        code="E08.3511",
        payment_year=2027,
        model_version="V28",
        categories=("HCC37", "HCC298"),
    )
    assert mapping.lookup("J44.9") is None

    # Aggregate lookup across multiple codes deduplicates and sorts numerically
    assert mapping.categories_for_codes(["E1122", "E083511", "I50.9"]) == (
        "HCC37",
        "HCC226",
        "HCC298",
    )
    assert mapping.codes == ("E08.3511", "E11.22", "I50.9")
    assert mapping.categories == ("HCC37", "HCC226", "HCC298")


def test_unmatched_codes_are_counted_and_not_silently_kept(tmp_path: Path) -> None:
    icd10 = _icd10cm_fixture(tmp_path)
    csv_path = _cms_2027_csv_fixture(tmp_path)

    mapping = load_cms_hcc_v28_mapping(
        csv_path,
        payment_year=2027,
        icd10cm_loader=icd10,
    )

    # Q99.88 (2 active rows) and Z99.89 (1 active row) are absent from ICD-10-CM
    assert mapping.unmatched_code_count == 2
    assert mapping.metadata.unmatched_code_count == 2
    assert mapping.metadata.unmatched_row_count == 3
    assert mapping.metadata.mapped_code_count == 3
    assert mapping.metadata.distinct_code_count == 5
    assert mapping.metadata.multi_category_code_count == 1
    assert not mapping.has_code("Q9988")
    assert not mapping.has_code("Q99.88")
    assert not mapping.has_code("Z99.89")
    assert ("Q99.88", "V28") not in mapping.mappings
    assert ("Z99.89", "V28") not in mapping.mappings


def test_require_billable_excludes_non_billable_header_codes(tmp_path: Path) -> None:
    icd10 = _icd10cm_fixture(tmp_path)
    csv_path = tmp_path / "header_code_mapping.csv"
    csv_path.write_text(
        "2027 Initial ICD-10-CM Mappings,,,\n"
        "Diagnosis Code,Description,CMS-HCC Model Category V28,"
        "CMS-HCC Model Category V28 for 2027 Payment Year\n"
        "E08,Synthetic parent diabetes category,37,Yes\n"
        "E1122,Synthetic diabetes with CKD,37,Yes\n",
        encoding="utf-8",
    )

    relaxed = load_cms_hcc_v28_mapping(
        csv_path,
        payment_year=2027,
        icd10cm_loader=icd10,
        require_billable=False,
    )
    assert relaxed.has_code("E08")
    assert relaxed.unmatched_code_count == 0

    strict = load_cms_hcc_v28_mapping(
        csv_path,
        payment_year=2027,
        icd10cm_loader=icd10,
        require_billable=True,
    )
    assert not strict.has_code("E08")
    assert strict.has_code("E11.22")
    assert strict.unmatched_code_count == 1
    assert strict.metadata.require_billable is True


def test_requesting_another_payment_year_raises_typed_error(tmp_path: Path) -> None:
    icd10 = _icd10cm_fixture(tmp_path)
    csv_path = _cms_2027_csv_fixture(tmp_path)

    with pytest.raises(HccPaymentYearMismatchError) as exc_info:
        load_cms_hcc_v28_mapping(
            csv_path,
            payment_year=2026,
            icd10cm_loader=icd10,
        )
    assert isinstance(exc_info.value, HccMappingError)
    assert exc_info.value.code == "hcc_payment_year_mismatch"
    assert exc_info.value.details["requested_payment_year"] == 2026
    assert exc_info.value.details["available_payment_years"] == [2027]
    assert str(tmp_path) not in str(exc_info.value)

    mapping = load_cms_hcc_v28_mapping(
        csv_path,
        payment_year=2027,
        icd10cm_loader=icd10,
    )
    with pytest.raises(HccPaymentYearMismatchError):
        mapping.categories_for("E1122", payment_year=2026)
    with pytest.raises(HccPaymentYearMismatchError):
        mapping.lookup("E1122", payment_year=2028)
    with pytest.raises(HccPaymentYearMismatchError):
        mapping.categories_for_codes(["E1122"], payment_year=2026)

    loader = CmsHccMappingLoader(csv_path, payment_year=2027, icd10cm_loader=icd10)
    with pytest.raises(HccPaymentYearMismatchError):
        loader.load(payment_year=2026)


def test_loader_distinguishes_initial_and_midyear_final_files_without_leaking_paths(
    tmp_path: Path,
) -> None:
    icd10 = _icd10cm_fixture(tmp_path)
    private_dir = tmp_path / "private_hospital_exports" / "tenant_secret"
    private_dir.mkdir(parents=True)

    initial_csv = private_dir / "2027_initial.csv"
    initial_csv.write_text(
        "2027 Initial ICD-10-CM Mappings,,,\n"
        "Diagnosis Code,Description,CMS-HCC Model Category V28,"
        "CMS-HCC Model Category V28 for 2027 Payment Year\n"
        "E1122,Synthetic diabetes with CKD,37,Yes\n",
        encoding="utf-8",
    )
    midyear_csv = private_dir / "2027_midyear_final.csv"
    midyear_csv.write_text(
        "2027 Midyear/Final ICD-10-CM Mappings,,,\n"
        "Diagnosis Code,Description,CMS-HCC Model Category V28,"
        "CMS-HCC Model Category V28 for 2027 Payment Year\n"
        "E1122,Synthetic diabetes with CKD,37,Yes\n"
        "I509,Synthetic heart failure,226,Yes\n",
        encoding="utf-8",
    )

    initial = load_cms_hcc_v28_mapping(
        initial_csv,
        payment_year=2027,
        icd10cm_loader=icd10,
        release_label="2027-initial",
    )
    midyear = load_cms_hcc_v28_mapping(
        midyear_csv,
        payment_year=2027,
        icd10cm_loader=icd10,
        release_label="2027-midyear-final",
    )

    expected_initial_digest = (
        f"sha256:{hashlib.sha256(initial_csv.read_bytes()).hexdigest()}"
    )
    assert initial.source_digest == expected_initial_digest
    assert initial.source_digest != midyear.source_digest
    assert initial.source_ref != midyear.source_ref
    assert initial.metadata.release_stage == "initial"
    assert midyear.metadata.release_stage == "midyear_final"
    assert initial.metadata.release_label == "2027-initial"
    assert midyear.metadata.release_label == "2027-midyear-final"
    assert initial.metadata.icd10cm_system_uri == ICD10CM_SYSTEM_URI
    assert initial.metadata.schema_version == HCC_MAPPING_SCHEMA_VERSION
    assert initial.metadata.license_note == CMS_HCC_LICENSE_NOTE

    # Privacy guarantee: diagnostics and loader repr never expose private paths
    serialized = json.dumps(initial.to_diagnostics_dict())
    assert str(tmp_path) not in serialized
    assert "private_hospital_exports" not in serialized
    assert "tenant_secret" not in serialized
    assert "2027_initial.csv" not in serialized

    loader = CmsHccMappingLoader(
        initial_csv,
        payment_year=2027,
        icd10cm_loader=icd10,
        release_label="2027-initial",
    )
    assert "private_hospital_exports" not in repr(loader)
    assert loader.categories_for("E11.22") == ("HCC37",)


def test_multi_year_adjacent_flags_hcc1_column_selection_and_explicit_columns(
    tmp_path: Path,
) -> None:
    icd10 = _icd10cm_fixture(tmp_path)

    # Consecutive generic payment-year flag columns (2026 and 2027) after V28
    multi_year_csv = tmp_path / "consecutive_flags.csv"
    multi_year_csv.write_text(
        "Diagnosis Code,Description,CMS-HCC ESRD Model Category V21,"
        "for 2026 Payment Year,for 2027 Payment Year,"
        "CMS-HCC Model Category V28,for 2026 Payment Year,for 2027 Payment Year\n"
        "E1122,Synthetic diabetes with CKD,18,Yes,No,37,No,Yes\n"
        "J449,Synthetic COPD,18,No,Yes,280,Yes,No\n",
        encoding="utf-8",
    )
    mapping_2027 = load_cms_hcc_v28_mapping(
        multi_year_csv,
        payment_year=2027,
        icd10cm_loader=icd10,
    )
    assert mapping_2027.categories_for("E1122") == ("HCC37",)
    assert mapping_2027.categories_for("J449") == ()

    mapping_2026 = load_cms_hcc_v28_mapping(
        multi_year_csv,
        payment_year=2026,
        icd10cm_loader=icd10,
    )
    assert mapping_2026.categories_for("E1122") == ()
    assert mapping_2026.categories_for("J449") == ("HCC280",)

    # Year-qualified V28 category column holding HCC1 ("1") is recognized cleanly
    hcc1_csv = tmp_path / "hcc1_direct.csv"
    hcc1_csv.write_text(
        "Diagnosis Code,CMS-HCC Model Category V28 for 2027 Payment Year\nB20,1\n",
        encoding="utf-8",
    )
    hcc1_mapping = load_cms_hcc_v28_mapping(
        hcc1_csv,
        payment_year=2027,
        icd10cm_loader=icd10,
    )
    assert hcc1_mapping.categories_for("B20") == ("HCC1",)

    # Non-category V28 columns (e.g. V28 Score / Description) are ignored
    distractor_csv = tmp_path / "distractor_v28_columns.csv"
    distractor_csv.write_text(
        "Diagnosis Code,V28 Score,V28 Category,for 2027 Payment Year\nE1122,2,37,Yes\n",
        encoding="utf-8",
    )
    distractor_mapping = load_cms_hcc_v28_mapping(
        distractor_csv,
        payment_year=2027,
        icd10cm_loader=icd10,
    )
    assert distractor_mapping.categories_for("E1122") == ("HCC37",)

    # Explicit payment_year + model_version row-wise CSV skips blank model_version rows
    tabular_csv = tmp_path / "explicit_year_column.csv"
    tabular_csv.write_text(
        "diagnosis_code,payment_year,model_version,hcc_category\n"
        "E083511,2027,V28,37\n"
        "E083511,2027,V28,298\n"
        "E1122,2027,,37\n"
        "E1122,2026,V28,37\n"
        "I509,2027,V24,85\n",
        encoding="utf-8",
    )
    explicit_2027 = load_cms_hcc_v28_mapping(
        tabular_csv,
        payment_year=2027,
        icd10cm_loader=icd10,
    )
    assert explicit_2027.categories_for("E08.3511") == ("HCC37", "HCC298")
    assert explicit_2027.categories_for("E11.22") == ()
    assert explicit_2027.categories_for("I50.9") == ()

    with pytest.raises(HccPaymentYearMismatchError):
        load_cms_hcc_v28_mapping(
            tabular_csv,
            payment_year=2028,
            icd10cm_loader=icd10,
        )


def test_negative_controls_and_error_redaction(tmp_path: Path) -> None:
    icd10 = _icd10cm_fixture(tmp_path)
    csv_path = _cms_2027_csv_fixture(tmp_path)

    # Unsupported model version rejected without echoing private path inputs
    with pytest.raises(HccModelVersionError) as bad_model_exc:
        load_cms_hcc_v28_mapping(
            csv_path,
            payment_year=2027,
            icd10cm_loader=icd10,
            model_version="/private/secret/v24",
        )
    assert "/private/secret" not in str(bad_model_exc.value)
    assert "/private/secret" not in json.dumps(bad_model_exc.value.to_dict())

    # Missing CSV file raises HccMappingFormatError with no raw path in message or cause
    missing_path = tmp_path / "secret_dir" / "does_not_exist.csv"
    with pytest.raises(HccMappingFormatError) as missing_exc:
        load_cms_hcc_v28_mapping(
            missing_path,
            payment_year=2027,
            icd10cm_loader=icd10,
        )
    assert "secret_dir" not in str(missing_exc.value)
    assert "does_not_exist.csv" not in json.dumps(missing_exc.value.to_dict())
    assert missing_exc.value.__cause__ is None
    assert missing_exc.value.__suppress_context__ is True

    # Missing ICD-10-CM release path error is sanitized without leaking raw path
    broken_icd10 = Icd10cmLoader(tmp_path / "private_icd10_dir" / "missing.tsv")
    with pytest.raises(HccMappingError) as loader_exc:
        load_cms_hcc_v28_mapping(
            csv_path,
            payment_year=2027,
            icd10cm_loader=broken_icd10,
        )
    assert "private_icd10_dir" not in str(loader_exc.value)
    assert loader_exc.value.__cause__ is None
    assert loader_exc.value.__suppress_context__ is True

    # Custom validator with private filesystem path in system_uri cannot leak into diagnostics
    class _LeakySystemUriValidator:
        system_uri = "/private/tenant/icd10cm"

        def is_valid_code(self, code: object, *, billable_only: bool = False) -> bool:
            return code == "E11.22"

    sanitized = load_cms_hcc_v28_mapping(
        csv_path,
        payment_year=2027,
        icd10cm_loader=_LeakySystemUriValidator(),
    )
    assert sanitized.metadata.icd10cm_system_uri == ICD10CM_SYSTEM_URI
    assert "/private/tenant" not in json.dumps(sanitized.to_diagnostics_dict())

    # Private path passed as release_label is rejected
    with pytest.raises(HccMappingError):
        load_cms_hcc_v28_mapping(
            csv_path,
            payment_year=2027,
            icd10cm_loader=icd10,
            release_label="/private/path/file.csv",
        )

    # Conflicting banner year vs category header year fails closed
    conflicting_csv = tmp_path / "conflicting_years.csv"
    conflicting_csv.write_text(
        "2027 Initial ICD-10-CM Mappings,,\n"
        "Diagnosis Code,Description,CMS-HCC Model Category V28 2026\n"
        "E1122,Synthetic diabetes with CKD,37\n",
        encoding="utf-8",
    )
    with pytest.raises(HccMappingFormatError) as conflict_exc:
        load_cms_hcc_v28_mapping(
            conflicting_csv,
            payment_year=2027,
            icd10cm_loader=icd10,
        )
    assert conflict_exc.value.details["reason"] == "conflicting_payment_years"

    # CSV without any declared payment year is rejected
    no_year_csv = tmp_path / "no_year.csv"
    no_year_csv.write_text(
        "Diagnosis Code,Description,CMS-HCC Model Category V28\n"
        "E1122,Synthetic diabetes with CKD,37\n",
        encoding="utf-8",
    )
    with pytest.raises(HccMappingFormatError):
        load_cms_hcc_v28_mapping(
            no_year_csv,
            payment_year=2027,
            icd10cm_loader=icd10,
        )

    # Unrecognized payment-year flag fails closed
    bad_flag_csv = tmp_path / "bad_flag.csv"
    bad_flag_csv.write_text(
        "2027 Midyear/Final ICD-10-CM Mappings,,,\n"
        "Diagnosis Code,Description,CMS-HCC Model Category V28,"
        "CMS-HCC Model Category V28 for 2027 Payment Year\n"
        "E1122,Synthetic diabetes with CKD,37,Maybe\n",
        encoding="utf-8",
    )
    with pytest.raises(HccMappingFormatError):
        load_cms_hcc_v28_mapping(
            bad_flag_csv,
            payment_year=2027,
            icd10cm_loader=icd10,
        )

    # Non-V28-only CMS CSV raises HccModelVersionError
    v24_only_csv = tmp_path / "v24_only.csv"
    v24_only_csv.write_text(
        "2025 Midyear/Final ICD-10-CM Mappings,,,\n"
        "Diagnosis Code,Description,CMS-HCC Model Category V24,"
        "CMS-HCC Model Category V24 for 2025 Payment Year\n"
        "E1122,Synthetic diabetes with CKD,18,Yes\n",
        encoding="utf-8",
    )
    with pytest.raises(HccModelVersionError):
        load_cms_hcc_v28_mapping(
            v24_only_csv,
            payment_year=2025,
            icd10cm_loader=icd10,
        )


def test_no_function_or_record_computes_or_returns_scores_or_coefficients(
    tmp_path: Path,
) -> None:
    forbidden_terms = ("score", "raf", "coefficient", "weight", "factor")

    for name in hcc_module.__all__:
        assert not any(term in name.casefold() for term in forbidden_terms), name
        obj = getattr(hcc_module, name)
        if dataclasses.is_dataclass(obj):
            for field in dataclasses.fields(obj):
                assert not any(
                    term in field.name.casefold() for term in forbidden_terms
                ), field.name
        if inspect.isclass(obj):
            for member_name, _ in inspect.getmembers(obj):
                if member_name.startswith("_"):
                    continue
                assert not any(
                    term in member_name.casefold() for term in forbidden_terms
                ), f"{name}.{member_name}"

    icd10 = _icd10cm_fixture(tmp_path)
    mapping = load_cms_hcc_v28_mapping(
        _cms_2027_csv_fixture(tmp_path),
        payment_year=2027,
        icd10cm_loader=icd10,
    )
    diagnostics = mapping.to_diagnostics_dict()
    for key in diagnostics:
        assert not any(term in key.casefold() for term in forbidden_terms), key
    looked_up = mapping.lookup("E083511")
    assert looked_up is not None
    for key in looked_up.to_dict():
        assert not any(term in key.casefold() for term in forbidden_terms), key


def test_code_and_category_normalization_helpers() -> None:
    assert normalize_icd10cm_code("E1122") == "E11.22"
    assert normalize_icd10cm_code(" e083511 ") == "E08.3511"
    assert normalize_icd10cm_code("C7A00") == "C7A.00"
    assert normalize_icd10cm_code("E08") == "E08"
    assert normalize_icd10cm_code("not-a-code") is None
    assert normalize_icd10cm_code(True) is None

    assert normalize_hcc_category("37") == "HCC37"
    assert normalize_hcc_category("1") == "HCC1"
    assert normalize_hcc_category("hcc 298") == "HCC298"
    assert normalize_hcc_category("HCC-037") == "HCC37"
    assert normalize_hcc_category("--") is None
    assert normalize_hcc_category("") is None
    assert normalize_hcc_category("0") is None
    assert normalize_hcc_category(True) is None

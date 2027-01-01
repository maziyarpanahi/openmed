"""Offline tests for the pinned Maple MLX export plan."""

from __future__ import annotations

import json
import sys

import pytest

from openmed.mlx.maple_export import (
    MAPLE_EXPORT_MANIFEST,
    MAPLE_SOURCE_REVISION,
    _write_variant_manifest,
    main,
    plan_maple_mlx_variants,
    verify_maple_mlx_variant,
)


def test_plan_uses_pinned_source_and_separate_mixed_bit_directories(tmp_path):
    plan = plan_maple_mlx_variants(tmp_path / "exports", bits=[8, 4, 8])

    assert plan.source_model == "deepgrove/maple-preview"
    assert plan.source_revision == MAPLE_SOURCE_REVISION
    assert [variant.bits for variant in plan.variants] == [8, 4]
    assert [variant.format for variant in plan.variants] == [
        "mlx-8bit",
        "mlx-4bit",
    ]
    assert plan.variants[0].output_directory.name == "maple-preview-8bit-mlx"


def test_plan_directs_2bit_callers_to_published_artifact(tmp_path):
    with pytest.raises(ValueError, match="published 2-bit artifact"):
        plan_maple_mlx_variants(tmp_path, bits=[2])


def test_plan_rejects_unsupported_group_size(subtests, tmp_path):
    case_root = tmp_path
    for group_size in [0, 16, 256]:
        with subtests.test(group_size=group_size):
            tmp_path = case_root / str(len(list(case_root.iterdir())))
            tmp_path.mkdir()
            with pytest.raises(ValueError, match="group_size"):
                plan_maple_mlx_variants(tmp_path, group_size=group_size)


def test_dry_run_cli_emits_plan_without_importing_mlx(tmp_path, capsys):
    exit_code = main(
        [
            "--output",
            str(tmp_path / "exports"),
            "--bits",
            "4",
            "--dry-run",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["variants"][0]["format"] == "mlx-4bit"
    assert payload["runtime_model"] == "deepgrove/maple-preview-2bit-mlx"


def _exported_variant(tmp_path):
    plan = plan_maple_mlx_variants(tmp_path, bits=[8])
    variant = plan.variants[0]
    variant.output_directory.mkdir(parents=True)
    _write_variant_manifest(variant, plan)
    return variant.output_directory


def test_written_manifest_verifies(tmp_path, capsys):
    directory = _exported_variant(tmp_path)

    exit_code = main(["--verify", str(directory)])

    assert exit_code == 0
    assert json.loads(capsys.readouterr().out) == {
        "status": "valid",
        "format": "mlx-8bit",
        "bits": 8,
        "group_size": 128,
        "validation_status": "unvalidated",
    }


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("format_version", 2, "unsupported_format_version"),
        ("format", "mlx-4bit", "format_mismatch"),
        ("source_revision", "changed", "source_revision_mismatch"),
        ("runtime_code_revision", "changed", "runtime_revision_mismatch"),
        ("quantization", [], "invalid_quantization"),
        ("validation", {}, "invalid_validation"),
        ("extra", "value", "unknown_key"),
        ("architecture", "Other", "architecture_mismatch"),
        ("license", "Other", "license_mismatch"),
        ("source_model", "other/model", "source_model_mismatch"),
        ("runtime_code_model", "other/model", "runtime_model_mismatch"),
        ("quantization", {"bits": 8}, "invalid_quantization"),
        ("validation", {"status": "unvalidated"}, "invalid_validation"),
    ],
)
def test_verify_rejects_changed_manifest(tmp_path, capsys, key, value, reason):
    directory = _exported_variant(tmp_path)
    path = directory / MAPLE_EXPORT_MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[key] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")

    exit_code = main(["--verify", str(directory)])

    assert exit_code == 1
    assert json.loads(capsys.readouterr().out) == {
        "status": "invalid",
        "reason": reason,
    }


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("bits", 2, "unsupported_bits"),
        ("group_size", 16, "unsupported_group_size"),
        ("mode", "dwq", "unsupported_mode"),
    ],
)
def test_verify_rejects_unsupported_quantization(tmp_path, key, value, reason):
    directory = _exported_variant(tmp_path)
    path = directory / MAPLE_EXPORT_MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["quantization"][key] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")

    assert verify_maple_mlx_variant(directory)["reason"] == reason


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (None, "manifest_missing"),
        ('{"format": "a", "format": "b"}', "duplicate_key"),
        ("[]", "manifest_not_object"),
        ("not json", "manifest_not_json"),
    ],
)
def test_verify_rejects_unreadable_manifest(tmp_path, capsys, content, reason):
    if content is not None:
        (tmp_path / MAPLE_EXPORT_MANIFEST).write_text(content, encoding="utf-8")

    exit_code = main(["--verify", str(tmp_path)])

    assert exit_code == 1
    assert json.loads(capsys.readouterr().out) == {
        "status": "invalid",
        "reason": reason,
    }


def test_verify_cannot_be_combined_with_output(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["--verify", str(tmp_path), "--output", str(tmp_path)])

    assert error.value.code == 2


@pytest.mark.parametrize(
    ("section", "key", "reason"),
    [
        (None, "license", "missing_key"),
        ("quantization", "extra", "invalid_quantization"),
        ("validation", "extra", "invalid_validation"),
    ],
)
def test_verify_requires_exact_fields(tmp_path, section, key, reason):
    directory = _exported_variant(tmp_path)
    path = directory / MAPLE_EXPORT_MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if section is None:
        del manifest[key]
    else:
        manifest[section][key] = "value"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    assert verify_maple_mlx_variant(directory)["reason"] == reason


def test_verify_needs_no_model_libraries(tmp_path, monkeypatch):
    directory = _exported_variant(tmp_path)
    for module in ("mlx", "mlx_lm", "huggingface_hub"):
        monkeypatch.setitem(sys.modules, module, None)

    assert verify_maple_mlx_variant(directory)["status"] == "valid"

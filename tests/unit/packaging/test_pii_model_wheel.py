"""Build and install checks for the ``openmed-pii-model-en`` companion wheel."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import shutil
import sys
import zipfile
from email.parser import Parser
from pathlib import Path
from types import ModuleType

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[3]
COMPANION = ROOT / "packaging" / "pii-model-en"
BUILD_SCRIPT = COMPANION / "build_wheel.py"
CANDIDATES = ROOT / "scripts" / "release" / "pii_bundled_model_candidates.json"
TINY_PII = ROOT / "tests" / "fixtures" / "onnx" / "tiny_pii"
TINY_FILES = ("config.json", "model_int8.onnx", "tokenizer.json")


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder() -> ModuleType:
    return _load("openmed_pii_model_en_build_wheel", BUILD_SCRIPT)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_manifest(tmp_path: Path, source: Path = TINY_PII) -> Path:
    committed = json.loads((COMPANION / "manifest.json").read_text())
    committed["files"] = [
        {
            "path": name,
            "sha256": _sha256(source / name),
            "size": (source / name).stat().st_size,
        }
        for name in TINY_FILES
    ]
    committed["model"]["repo_id"] = "OpenMed/synthetic-tiny-pii-onnx"
    committed["model"]["revision"] = "0" * 40
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(committed, indent=2) + "\n", encoding="utf-8")
    return path


def _source_copy(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    for name in TINY_FILES:
        shutil.copyfile(TINY_PII / name, source / name)
    return source


def _build(builder, tmp_path: Path, out: str = "dist"):
    manifest = builder.load_manifest(_synthetic_manifest(tmp_path))
    sources = builder.local_sources(manifest, TINY_PII)
    return builder.build_wheel(manifest, sources, tmp_path / out)


def _install(wheel: Path, site: Path) -> ModuleType:
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(site)
    name = f"openmed_pii_model_en_installed_{abs(hash(site))}"
    return _load(name, site / "openmed_pii_model_en" / "__init__.py")


def test_committed_manifest_pins_the_qualified_candidate(builder) -> None:
    manifest = builder.load_manifest()
    candidates = {
        item["repo_id"]: item
        for item in json.loads(CANDIDATES.read_text(encoding="utf-8"))["candidates"]
    }

    candidate = candidates[manifest.repo_id]
    assert manifest.revision == candidate["revision"]
    files = {entry.path: entry for entry in manifest.files}
    assert files["model_int8.onnx"].sha256 == candidate["graph_sha256"]["int8"]
    assert "model.onnx" not in files
    assert {"config.json", "tokenizer.json"} <= set(files)
    model = manifest.raw["model"]
    assert model["license"] == candidate["license"]
    assert model["source_model"] == candidate["source_model"]
    assert model["base_model"] == candidate["base_model"]
    assert manifest.distribution == "openmed-pii-model-en"
    assert manifest.import_name == "openmed_pii_model_en"


def test_committed_manifest_records_that_the_model_is_not_qualified(
    builder,
) -> None:
    manifest = builder.load_manifest()
    report = (ROOT / manifest.raw["qualification"]["report"]).read_text()

    assert manifest.raw["qualification"]["status"] == "not_qualified"
    assert "no candidate is qualified to bundle yet" in report
    assert manifest.repo_id in report


def test_license_and_notice_travel_with_the_package(builder) -> None:
    manifest = builder.load_manifest()
    notice = (COMPANION / "NOTICE").read_text(encoding="utf-8")

    assert "Apache License" in (COMPANION / "LICENSE").read_text(encoding="utf-8")
    assert manifest.repo_id in notice
    assert manifest.revision in notice
    assert manifest.raw["model"]["base_model"]["repo_id"] in notice
    for dataset in manifest.raw["model"]["training_data"]:
        assert dataset["id"] in notice


def test_main_openmed_wheel_does_not_include_the_companion() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        build = tomllib.load(handle)["tool"]["hatch"]["build"]

    assert not any("packaging" in pattern for pattern in build["include"])


def test_build_installs_a_package_whose_model_dir_is_inside_it(
    builder, tmp_path
) -> None:
    wheel, report = _build(builder, tmp_path)

    module = _install(wheel, tmp_path / "site")
    model_dir = module.model_dir()

    assert model_dir.is_dir()
    assert model_dir.is_relative_to(module.package_dir())
    assert module.package_dir() == (tmp_path / "site" / "openmed_pii_model_en")
    assert sorted(path.name for path in model_dir.iterdir()) == sorted(TINY_FILES)
    assert module.verify() == []
    assert module.__version__ == report["version"]
    assert module.manifest()["model"]["revision"] == "0" * 40


def test_installed_verify_reports_tampered_files_by_name(builder, tmp_path) -> None:
    wheel, _ = _build(builder, tmp_path)
    module = _install(wheel, tmp_path / "site")
    target = module.model_dir() / "tokenizer.json"
    data = bytearray(target.read_bytes())
    data[-2] ^= 0x01
    target.write_bytes(bytes(data))
    (module.model_dir() / "config.json").unlink()

    assert module.verify() == ["config.json", "tokenizer.json"]


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ("flip", "digest_mismatch"),
        ("grow", "size_mismatch"),
        ("delete", "source_missing"),
    ],
)
def test_build_fails_when_a_source_file_does_not_match(
    builder, tmp_path, mutation, code
) -> None:
    source = _source_copy(tmp_path)
    manifest = builder.load_manifest(_synthetic_manifest(tmp_path, source))
    target = source / "tokenizer.json"
    if mutation == "flip":
        data = bytearray(target.read_bytes())
        data[-2] ^= 0x01
        target.write_bytes(bytes(data))
    elif mutation == "grow":
        target.write_bytes(target.read_bytes() + b" ")
    else:
        target.unlink()

    with pytest.raises(builder.BuildError) as caught:
        builder.build_wheel(
            manifest, builder.local_sources(manifest, source), tmp_path / "dist"
        )

    assert caught.value.code == code
    assert "tokenizer.json" in caught.value.detail
    assert list((tmp_path / "dist").glob("*")) == []


def test_two_builds_from_the_same_files_are_identical(builder, tmp_path) -> None:
    first, first_report = _build(builder, tmp_path, "one")
    second, second_report = _build(builder, tmp_path, "two")

    assert first.read_bytes() == second.read_bytes()
    assert first_report["wheel_sha256"] == second_report["wheel_sha256"]


def test_source_date_epoch_changes_timestamps_not_file_digests(
    builder, tmp_path, monkeypatch
) -> None:
    first, _ = _build(builder, tmp_path, "default")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1767225600")
    second, _ = _build(builder, tmp_path, "epoch")

    def record(path: Path) -> str:
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith("/RECORD")]
            return archive.read(names[0]).decode()

    with zipfile.ZipFile(second) as archive:
        assert {info.date_time[0] for info in archive.infolist()} == {2026}
    assert record(first) == record(second)


def test_wheel_record_metadata_and_licenses_are_consistent(builder, tmp_path) -> None:
    wheel, report = _build(builder, tmp_path)
    dist_info = "openmed_pii_model_en-0.1.0.dist-info"

    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        rows = [
            line.split(",")
            for line in archive.read(f"{dist_info}/RECORD").decode().splitlines()
        ]
        recorded = {path: (digest, size) for path, digest, size in rows}
        assert set(recorded) == set(names)
        for name in names:
            if name.endswith("/RECORD"):
                assert recorded[name] == ("", "")
                continue
            data = archive.read(name)
            expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
            assert recorded[name] == (
                "sha256=" + expected.rstrip(b"=").decode(),
                str(len(data)),
            )
        metadata = Parser().parsestr(archive.read(f"{dist_info}/METADATA").decode())
        wheel_file = archive.read(f"{dist_info}/WHEEL").decode()
        assert f"{dist_info}/licenses/LICENSE" in names
        assert f"{dist_info}/licenses/NOTICE" in names
        assert "openmed_pii_model_en/manifest.json" in names

    assert metadata["Name"] == "openmed-pii-model-en"
    assert metadata["Version"] == report["version"]
    assert metadata["License-Expression"] == "Apache-2.0"
    assert metadata.get_all("License-File") == ["LICENSE", "NOTICE"]
    assert "Tag: py3-none-any" in wheel_file
    assert "Root-Is-Purelib: true" in wheel_file
    assert wheel.name == "openmed_pii_model_en-0.1.0-py3-none-any.whl"


def test_build_report_is_value_free(builder, tmp_path) -> None:
    wheel, report = _build(builder, tmp_path)

    assert report["wheel"] == wheel.name
    assert report["wheel_sha256"] == _sha256(wheel)
    assert isinstance(report["wheel_bytes"], int)
    assert isinstance(report["fits_pypi_default_file_limit"], bool)
    assert report["model_files"] == len(TINY_FILES)
    assert report["qualification_status"] == "not_qualified"
    assert str(tmp_path) not in json.dumps(report)


def test_fetch_uses_the_pinned_revision_for_every_file(builder, tmp_path) -> None:
    manifest = builder.load_manifest(_synthetic_manifest(tmp_path))
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        return str(TINY_PII / kwargs["filename"])

    sources = builder.fetch_sources(
        manifest, cache_dir=tmp_path / "cache", downloader=fake_download
    )

    assert sorted(sources) == sorted(TINY_FILES)
    assert {call["revision"] for call in calls} == {"0" * 40}
    assert {call["repo_id"] for call in calls} == {manifest.repo_id}
    builder.verify_sources(manifest, sources)


def test_fetch_errors_are_value_free(builder, tmp_path) -> None:
    manifest = builder.load_manifest(_synthetic_manifest(tmp_path))

    def failing_download(**kwargs):
        raise OSError("token=hf_fake_value_for_test")

    with pytest.raises(builder.BuildError) as caught:
        builder.fetch_sources(manifest, downloader=failing_download)

    assert caught.value.code == "fetch_failed"
    assert "hf_fake_value_for_test" not in str(caught.value)


@pytest.mark.parametrize(
    ("field", "value", "detail"),
    [
        ("revision", "main", "model.revision"),
        ("license", "cc-by-nc-4.0", "model.license"),
        ("path", "../escape.onnx", "files[0].path"),
        ("sha256", "abc", "files[0].sha256"),
    ],
)
def test_manifest_validation_names_fields_not_values(
    builder, tmp_path, field, value, detail
) -> None:
    path = _synthetic_manifest(tmp_path)
    raw = json.loads(path.read_text())
    if field in {"revision", "license"}:
        raw["model"][field] = value
    else:
        raw["files"][0][field] = value
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(builder.BuildError) as caught:
        builder.load_manifest(path)

    assert caught.value.code == "manifest_invalid"
    assert caught.value.detail == detail
    assert value not in str(caught.value)


def test_cli_builds_from_a_source_dir_and_prints_a_report(
    builder, tmp_path, capsys
) -> None:
    manifest = _synthetic_manifest(tmp_path)
    report_path = tmp_path / "report.json"

    code = builder.main(
        [
            "--source-dir",
            str(TINY_PII),
            "--manifest",
            str(manifest),
            "--out-dir",
            str(tmp_path / "dist"),
            "--report",
            str(report_path),
        ]
    )

    printed = json.loads(capsys.readouterr().out)
    assert code == 0
    assert printed == json.loads(report_path.read_text())
    assert (tmp_path / "dist" / printed["wheel"]).is_file()


def test_cli_rejects_a_tampered_source_with_exit_one(builder, tmp_path, capsys):
    source = _source_copy(tmp_path)
    manifest = _synthetic_manifest(tmp_path, source)
    (source / "config.json").write_text('{"synthetic": "changed"}')

    code = builder.main(
        [
            "--source-dir",
            str(source),
            "--manifest",
            str(manifest),
            "--out-dir",
            str(tmp_path / "dist"),
        ]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    error = json.loads(captured.err)
    assert error["error"] in {"size_mismatch", "digest_mismatch"}
    assert "changed" not in captured.err


def test_installed_model_dir_loads_with_onnx_runtime(builder, tmp_path) -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    from openmed.onnx.inference import OnnxModel

    wheel, _ = _build(builder, tmp_path)
    module = _install(wheel, tmp_path / "site")

    model = OnnxModel(module.model_dir())

    assert model.variant == "int8"

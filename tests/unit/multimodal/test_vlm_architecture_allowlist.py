"""Offline admission controls for the pinned mlx-vlm architecture allowlist."""

import hashlib
import importlib.machinery
import json
import sys
from io import BytesIO
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from openmed.multimodal.generated_text_guard import GeneratedTextGuard, GuardPolicy
from openmed.multimodal.vision.providers.architectures import (
    VLM_ARCHITECTURE_ALLOWLIST_VERSION,
    VLM_ARCHITECTURES,
    VLMArchitecture,
    vlm_architecture,
)
from openmed.multimodal.vision.providers.base import (
    ImageInput,
    Prompt,
    VLMContractError,
    VLMRequest,
    run_local_vlm,
)
from openmed.multimodal.vision.providers.local_assets import LocalVLMAssets
from openmed.multimodal.vision.providers.mlx_provider import (
    MLXVLMProvider,
    _versions,
)
from openmed.multimodal.vision.providers.smolvlm import SmolVLMProvider
from openmed.multimodal.vision.safety.quality_gate import QualityPolicy

pytestmark = pytest.mark.usefixtures("acknowledged_clinician_review")

ARCHITECTURES = sorted(VLM_ARCHITECTURES)
REVISION = "c" * 40
LICENSE = b"synthetic license snapshot"


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _declarations(spec):
    """Synthetic declarative files using only classes the entry allows."""
    files = {name: {} for name in spec.hashed_files if name.endswith(".json")}
    files["config.json"] = {
        "model_type": spec.model_type,
        "architectures": sorted(spec.config_architectures)[:1],
        "vision_config": {"model_type": f"{spec.model_type}_vision"},
    }
    files["preprocessor_config.json"] = {
        "image_processor_type": sorted(spec.image_processor_types)[0],
        "processor_class": sorted(spec.processor_classes)[0],
    }
    files["tokenizer_config.json"] = {
        "tokenizer_class": sorted(spec.tokenizer_classes)[0],
        "trust_remote_code": False,
    }
    return files


def _write(directory, spec, *, optional=False):
    directory.mkdir(parents=True, exist_ok=True)
    files = _declarations(spec)
    names = spec.hashed_files if optional else spec.required_files
    for name in names:
        path = directory / name
        if name == "model.safetensors":
            path.write_bytes(b"synthetic weights; runtime is replaced")
        elif name.endswith(".json"):
            path.write_text(json.dumps(files.get(name, {})))
        else:
            path.write_text("synthetic declarative table\n")
    return directory


def _assets(directory, architecture):
    return LocalVLMAssets(directory, REVISION, LICENSE, architecture)


@pytest.fixture(params=ARCHITECTURES)
def spec(request):
    return VLM_ARCHITECTURES[request.param]


@pytest.fixture
def asset_dir(tmp_path, spec):
    return _write(tmp_path / spec.model_type, spec)


@pytest.fixture
def vlm_request():
    image = Image.new("RGB", (128, 128), "white")
    ImageDraw.Draw(image).rectangle((32, 32, 96, 96), fill="blue")
    data = BytesIO()
    image.save(data, format="PNG")
    image.close()
    return VLMRequest(
        image=ImageInput(
            data=data.getvalue(), media_type="image/png", width=128, height=128
        ),
        prompt=Prompt(text="synthetic prompt", max_output_tokens=16),
    )


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(loaded=[], calls=0)

    class Runtime:
        versions = _versions()

        def __init__(self, assets):
            assets.verify_current()
            state.loaded.append(assets.architecture)

        def generate(self, image, prompt, max_tokens, seed):
            state.calls += 1
            assert image.mode == "RGB" and not image.info
            return SimpleNamespace(text="blue", output_tokens=1)

    module = ModuleType("openmed.mlx.models.vlm")
    module.MLXVLMRuntime = Runtime
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


def _policy():
    return QualityPolicy(
        min_short_side=64,
        min_long_side=64,
        min_luminance=0,
        max_luminance=1,
        min_contrast=0.01,
        min_sharpness=0,
        max_dark_fraction=1,
        max_bright_fraction=1,
    )


def _guard():
    return GeneratedTextGuard(
        lambda text: (),
        detector_version="synthetic",
        policy=GuardPolicy(action="withhold"),
    )


def _provider(assets, cls=MLXVLMProvider):
    return cls(assets, quality_policy=_policy(), guard=_guard())


def test_allowlisted_architecture_is_admitted_and_runs_with_fake_runtime(
    spec, asset_dir, vlm_request, runtime
):
    assets = _assets(asset_dir, spec.model_type)
    provider = _provider(assets)
    result = run_local_vlm(provider, vlm_request)
    assert result.reviewed_text(reviewer_confirmed=True) == "blue"
    assert runtime.loaded == [spec.model_type] and runtime.calls == 1
    assert provider.architecture == spec.model_type
    assert provider.provider_id == f"{spec.model_type}-mlx"
    assert provider.capabilities.provider_id == provider.provider_id
    provenance = json.loads(provider.provenance_json())
    assert provenance["architecture"] == spec.model_type
    assert provenance["architecture_digest"] == spec.digest
    assert provenance["architecture_allowlist"] == VLM_ARCHITECTURE_ALLOWLIST_VERSION
    assert provenance["qualification"] == "not_implied_by_loading"
    for payload in (result.to_json(), provider.provenance_json(), repr(result)):
        assert "synthetic prompt" not in payload and "blue" not in payload
        assert str(asset_dir) not in payload and "synthetic license" not in payload


def test_optional_files_are_hashed_into_the_identity(spec, asset_dir):
    minimal = _assets(asset_dir, spec.model_type)
    _write(asset_dir, spec, optional=True)
    complete = _assets(asset_dir, spec.model_type)
    assert {n for n, _ in complete.file_digests} == spec.hashed_files
    assert complete.preprocessing_digest != minimal.preprocessing_digest


@pytest.mark.parametrize("model_type", ["llava", "molmo", "SmolVLM", ""])
def test_non_allowlisted_model_type_is_refused(tmp_path, model_type):
    spec = VLM_ARCHITECTURES["smolvlm"]
    directory = _write(tmp_path, spec)
    config = json.loads((directory / "config.json").read_text())
    config["model_type"] = model_type
    (directory / "config.json").write_text(json.dumps(config))
    with pytest.raises(VLMContractError, match="^local VLM assets rejected$"):
        _assets(directory, "smolvlm")
    with pytest.raises(VLMContractError, match="^local VLM assets rejected$"):
        _assets(directory, model_type)


def test_declared_architecture_must_match_the_checkpoint(tmp_path):
    directory = _write(tmp_path, VLM_ARCHITECTURES["qwen2_5_vl"])
    for declared in ("smolvlm", "gemma3", "idefics3"):
        with pytest.raises(VLMContractError):
            _assets(directory, declared)
    # The default stays the SmolVLM reference architecture.
    with pytest.raises(VLMContractError):
        LocalVLMAssets(directory, REVISION, LICENSE)


@pytest.mark.parametrize(
    ("name", "mutation"),
    [
        ("config.json", {"trust_remote_code": True}),
        ("config.json", {"trust_remote_code": "yes"}),
        ("config.json", {"vision_config": {"trust_remote_code": True}}),
        ("config.json", {"text_config": {"auto_map": {"AutoModel": "x.Model"}}}),
        ("config.json", {"sub_configs": [{"auto_map": {}}]}),
        ("tokenizer_config.json", {"trust_remote_code": True}),
        ("preprocessor_config.json", {"auto_map": {"AutoProcessor": "x.P"}}),
        ("chat_template.json", {"trust_remote_code": None}),
        ("tokenizer.json", {"auto_map": {}}),
    ],
    ids=lambda value: value if isinstance(value, str) else "-".join(sorted(value)),
)
def test_remote_code_declarations_are_refused(tmp_path, spec, name, mutation):
    directory = _write(tmp_path, spec)
    path = directory / name
    path.write_text(json.dumps({**json.loads(path.read_text()), **mutation}))
    with pytest.raises(VLMContractError, match="^local VLM assets rejected$"):
        _assets(directory, spec.model_type)


def test_explicit_remote_code_refusal_is_accepted(tmp_path, spec):
    directory = _write(tmp_path, spec)
    path = directory / "config.json"
    config = {**json.loads(path.read_text()), "trust_remote_code": False}
    path.write_text(json.dumps(config))
    assert _assets(directory, spec.model_type).architecture == spec.model_type


def test_deeply_nested_configuration_is_refused(tmp_path, spec):
    directory = _write(tmp_path, spec)
    nested = {}
    for _ in range(40):
        nested = {"inner": nested}
    path = directory / "processor_config.json"
    if not path.exists():
        path = directory / "chat_template.json"
    path.write_text(json.dumps(nested))
    with pytest.raises(VLMContractError):
        _assets(directory, spec.model_type)


def test_token_tables_are_not_scanned_below_the_top_level(tmp_path, spec):
    directory = _write(tmp_path, spec)
    table = {"model": {"vocab": {"auto_map": 1, "trust_remote_code": 2}}}
    (directory / "tokenizer.json").write_text(json.dumps(table))
    assert _assets(directory, spec.model_type).model_digest


@pytest.mark.parametrize(
    ("name", "key", "value"),
    [
        ("config.json", "architectures", ["CustomForConditionalGeneration"]),
        ("config.json", "architectures", []),
        ("config.json", "architectures", "Qwen2_5_VLForConditionalGeneration"),
        ("preprocessor_config.json", "processor_class", "CustomProcessor"),
        ("preprocessor_config.json", "image_processor_type", "CustomImageProcessor"),
        ("preprocessor_config.json", "processor_class", 3),
        ("tokenizer_config.json", "tokenizer_class", "CustomTokenizer"),
        ("tokenizer_config.json", "processor_class", "custom.module.Processor"),
        ("special_tokens_map.json", "processor_class", "CustomProcessor"),
    ],
    ids=lambda value: str(value).replace(" ", ""),
)
def test_undeclared_processor_and_model_classes_are_refused(
    tmp_path, spec, name, key, value
):
    directory = _write(tmp_path, spec)
    path = directory / name
    if not path.exists():
        path.write_text("{}")
        if name not in spec.hashed_files:
            pytest.skip("file is not part of this architecture")
    path.write_text(json.dumps({**json.loads(path.read_text()), key: value}))
    with pytest.raises(VLMContractError):
        _assets(directory, spec.model_type)


def test_processor_classes_do_not_transfer_between_architectures(tmp_path):
    qwen = VLM_ARCHITECTURES["qwen2_5_vl"]
    directory = _write(tmp_path, qwen)
    path = directory / "preprocessor_config.json"
    path.write_text(json.dumps({"processor_class": "SmolVLMProcessor"}))
    with pytest.raises(VLMContractError):
        _assets(directory, "qwen2_5_vl")


def test_required_files_are_per_architecture(tmp_path):
    qwen = _write(tmp_path / "qwen", VLM_ARCHITECTURES["qwen2_5_vl"])
    assert not (qwen / "processor_config.json").exists()
    assert _assets(qwen, "qwen2_5_vl").architecture == "qwen2_5_vl"
    smol = _write(tmp_path / "smol", VLM_ARCHITECTURES["smolvlm"])
    (smol / "processor_config.json").unlink()
    with pytest.raises(VLMContractError):
        _assets(smol, "smolvlm")


@pytest.mark.parametrize(
    "extra",
    [
        "generation_config.json",
        "model-00001-of-00002.safetensors",
        "modeling_custom.py",
        "chat_template.jinja",
        "tokenizer.model",
    ],
)
def test_unlisted_files_are_refused_for_every_architecture(tmp_path, spec, extra):
    directory = _write(tmp_path, spec)
    (directory / extra).write_text("{}")
    with pytest.raises(VLMContractError):
        _assets(directory, spec.model_type)


def test_quantized_checkpoints_stay_refused(tmp_path, spec):
    directory = _write(tmp_path, spec)
    path = directory / "config.json"
    config = {**json.loads(path.read_text()), "quantization": {"bits": 4}}
    path.write_text(json.dumps(config))
    with pytest.raises(VLMContractError):
        _assets(directory, spec.model_type)


def test_digests_name_the_architecture_and_processor_files(tmp_path):
    preprocessing, providers = set(), set()
    for model_type in ARCHITECTURES:
        directory = _write(tmp_path / model_type, VLM_ARCHITECTURES[model_type])
        assets = _assets(directory, model_type)
        processor_files = [
            [n, h] for n, h in assets.file_digests if not n.endswith(".safetensors")
        ]
        expected = hashlib.sha256(
            _canonical(
                [
                    f"openmed.{model_type}.preprocess.v1",
                    "opaque-rgb-no-exif",
                    processor_files,
                ]
            )
        ).hexdigest()
        assert assets.preprocessing_digest == expected
        expected_model = hashlib.sha256(
            _canonical(
                [
                    f"openmed.{model_type}.assets.v1",
                    REVISION,
                    hashlib.sha256(LICENSE).hexdigest(),
                    [list(item) for item in assets.file_digests],
                ]
            )
        ).hexdigest()
        assert assets.model_digest == expected_model
        assert json.loads(assets.to_json())["architecture"] == model_type
        preprocessing.add(assets.preprocessing_digest)
        providers.add(_provider(assets).metadata.preprocessing_digest)
    assert len(preprocessing) == len(providers) == len(ARCHITECTURES)


def test_smolvlm_identity_is_unchanged_by_the_allowlist(tmp_path):
    files = {
        "config.json": {"model_type": "smolvlm"},
        "preprocessor_config.json": {},
        "processor_config.json": {},
        "tokenizer.json": {},
        "tokenizer_config.json": {},
        "chat_template.json": {},
        "special_tokens_map.json": {},
    }
    digests = []
    for name, value in files.items():
        data = json.dumps(value).encode()
        (tmp_path / name).write_bytes(data)
        digests.append([name, hashlib.sha256(data).hexdigest()])
    weights = b"synthetic weights; runtime is replaced"
    (tmp_path / "model.safetensors").write_bytes(weights)
    digests.append(["model.safetensors", hashlib.sha256(weights).hexdigest()])
    digests.sort()
    assets = LocalVLMAssets(tmp_path, REVISION, LICENSE)
    legacy_model = hashlib.sha256(
        _canonical(
            [
                "openmed.smolvlm.assets.v1",
                REVISION,
                hashlib.sha256(LICENSE).hexdigest(),
                digests,
            ]
        )
    ).hexdigest()
    legacy_preprocessing = hashlib.sha256(
        _canonical(
            [
                "openmed.smolvlm.preprocess.v1",
                "opaque-rgb-no-exif",
                [d for d in digests if d[0] != "model.safetensors"],
            ]
        )
    ).hexdigest()
    assert assets.architecture == "smolvlm"
    assert assets.model_digest == legacy_model
    assert assets.preprocessing_digest == legacy_preprocessing
    smol, generic = _provider(assets, SmolVLMProvider), _provider(assets)
    assert smol.metadata == generic.metadata
    assert smol.provider_id == generic.provider_id == "smolvlm-mlx"
    assert json.loads(assets.to_json())["schema_version"] == (
        "openmed.smolvlm.assets.v1"
    )


def test_smolvlm_provider_refuses_other_architectures(tmp_path):
    directory = _write(tmp_path, VLM_ARCHITECTURES["gemma3"])
    assets = _assets(directory, "gemma3")
    with pytest.raises(VLMContractError, match="^local VLM configuration rejected$"):
        _provider(assets, SmolVLMProvider)
    assert _provider(assets).architecture == "gemma3"


@pytest.mark.parametrize("value", ["llava", "", None, 3, "smolvlm "])
def test_lookup_refuses_unknown_architectures_without_echo(value):
    with pytest.raises(VLMContractError) as caught:
        vlm_architecture(value)
    assert str(caught.value) == "VLM architecture not allowlisted"


def test_allowlist_is_immutable_and_entries_are_well_formed():
    with pytest.raises(TypeError):
        VLM_ARCHITECTURES["llava"] = VLM_ARCHITECTURES["smolvlm"]
    for model_type, entry in VLM_ARCHITECTURES.items():
        assert entry.model_type == model_type
        assert {"config.json", "model.safetensors"} <= entry.required_files
        assert entry.to_dict()["schema_version"] == VLM_ARCHITECTURE_ALLOWLIST_VERSION
        assert len(entry.digest) == 64
    assert len({entry.digest for entry in VLM_ARCHITECTURES.values()}) == len(
        VLM_ARCHITECTURES
    )


@pytest.mark.parametrize(
    "change",
    [
        {"model_type": "Not-Lower"},
        {"required_files": frozenset({"model.safetensors"})},
        {"optional_files": frozenset({"config.json"})},
        {"optional_files": frozenset({"model-00002.safetensors"})},
        {"optional_files": frozenset({"README.md"})},
        {"processor_classes": ("SmolVLMProcessor",)},
        {"tokenizer_classes": frozenset({""})},
    ],
    ids=lambda change: next(iter(change)),
)
def test_malformed_architecture_entries_are_refused(change):
    base = VLM_ARCHITECTURES["smolvlm"]
    fields = {
        "model_type": base.model_type,
        "required_files": base.required_files,
        "optional_files": base.optional_files,
        "config_architectures": base.config_architectures,
        "processor_classes": base.processor_classes,
        "image_processor_types": base.image_processor_types,
        "tokenizer_classes": base.tokenizer_classes,
    }
    with pytest.raises(VLMContractError):
        VLMArchitecture(**{**fields, **change})


def _fake_mlx(monkeypatch, provided):
    calls = SimpleNamespace(processor_kwargs=None)

    def load_model(directory, **kwargs):
        return SimpleNamespace(config=SimpleNamespace(eos_token_id=0))

    def load_processor(directory, **kwargs):
        calls.processor_kwargs = kwargs
        return object()

    mlx = ModuleType("mlx")
    mlx.__path__ = []
    core = ModuleType("mlx.core")
    mlx.core = core
    package = ModuleType("mlx_vlm")
    package.__path__ = []
    utils = ModuleType("mlx_vlm.utils")
    utils.load_model, utils.load_processor = load_model, load_processor
    models = ModuleType("mlx_vlm.models")
    models.__path__ = []
    for module in (mlx, core, package, utils, models):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    for model_type in provided:
        name = f"mlx_vlm.models.{model_type}"
        module = ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(
        "openmed.mlx.models.vlm.version", lambda name: "synthetic", raising=True
    )
    return calls


def test_runtime_requires_the_installed_mlx_vlm_to_ship_the_architecture(
    tmp_path, monkeypatch
):
    from openmed.mlx.models.smolvlm import SmolVLMRuntime
    from openmed.mlx.models.vlm import MLXVLMRuntime

    directory = _write(tmp_path, VLM_ARCHITECTURES["qwen2_5_vl"])
    assets = _assets(directory, "qwen2_5_vl")
    _fake_mlx(monkeypatch, provided=())
    with pytest.raises(VLMContractError, match="^local VLM architecture unavailable$"):
        MLXVLMRuntime(assets)
    calls = _fake_mlx(monkeypatch, provided=("qwen2_5_vl",))
    runtime = MLXVLMRuntime(assets)
    assert runtime.architecture == "qwen2_5_vl"
    assert calls.processor_kwargs["trust_remote_code"] is False
    assert calls.processor_kwargs["local_files_only"] is True
    with pytest.raises(VLMContractError):
        SmolVLMRuntime(assets)

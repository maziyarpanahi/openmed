"""Pinned allowlist of local mlx-vlm architectures admitted by ``LocalVLMAssets``.

Each entry names one exact mlx-vlm ``model_type`` together with the declarative
files it needs and the processor, tokenizer and model classes its configuration
may declare. Admission is a static check of local files: it never imports the
runtime, contacts the Hub or executes repository code, and it is not a model
qualification. Anything outside an entry is refused.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .base import VLMContractError

__all__ = [
    "VLM_ARCHITECTURE_ALLOWLIST_VERSION",
    "VLM_ARCHITECTURES",
    "VLMArchitecture",
    "vlm_architecture",
]

VLM_ARCHITECTURE_ALLOWLIST_VERSION = "openmed.vlm.architectures.v1"

# A single unsharded checkpoint keeps the identity of the weights one file digest.
CHECKPOINT_FILE = "model.safetensors"
# Files every entry may carry without hashing: they never reach the runtime.
DOCUMENTATION_FILES = frozenset(
    {"README.md", "LICENSE", "LICENSE.txt", "hub-metadata.json", ".gitattributes"}
)
_MAX_DECLARATION_DEPTH = 32
# Token and tensor tables: their keys are data, so only the top level is checked.
_TABLE_FILES = frozenset(
    {
        "tokenizer.json",
        "vocab.json",
        "added_tokens.json",
        "model.safetensors.index.json",
    }
)

_IDEFICS_FILES = frozenset(
    {
        "config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.json",
        "special_tokens_map.json",
        CHECKPOINT_FILE,
    }
)
_IDEFICS_OPTIONAL = frozenset(
    {"added_tokens.json", "merges.txt", "vocab.json", "model.safetensors.index.json"}
)
_COMPACT_FILES = _IDEFICS_FILES - {"processor_config.json", "special_tokens_map.json"}
_COMPACT_OPTIONAL = _IDEFICS_OPTIONAL | {
    "processor_config.json",
    "special_tokens_map.json",
}


@dataclass(frozen=True, slots=True)
class VLMArchitecture:
    """One admitted mlx-vlm architecture and its declarative asset contract.

    Args:
        model_type: Exact top-level ``config.json`` ``model_type``; it is also the
            mlx-vlm model module the runtime must provide.
        required_files: Hashed files that must all be present, including the
            single ``model.safetensors`` checkpoint.
        optional_files: Hashed declarative files that may also be present.
        config_architectures: Model classes ``config.json`` may declare in
            ``architectures``.
        processor_classes: Values any JSON file may declare as
            ``processor_class``.
        image_processor_types: Values ``preprocessor_config.json`` may declare
            as ``image_processor_type``.
        tokenizer_classes: Values ``tokenizer_config.json`` may declare as
            ``tokenizer_class``.

    Declared class names outside these sets, nested ``auto_map`` entries and
    any ``trust_remote_code`` value other than ``false`` are refused. Absent
    declarations defer to the pinned runtime, which never enables remote code.
    """

    model_type: str
    required_files: frozenset[str]
    optional_files: frozenset[str]
    config_architectures: frozenset[str]
    processor_classes: frozenset[str]
    image_processor_types: frozenset[str]
    tokenizer_classes: frozenset[str]

    def __post_init__(self) -> None:
        names = (
            self.required_files,
            self.optional_files,
            self.config_architectures,
            self.processor_classes,
            self.image_processor_types,
            self.tokenizer_classes,
        )
        if (
            type(self.model_type) is not str
            or not self.model_type.isidentifier()
            or not self.model_type.islower()
            or any(type(group) is not frozenset for group in names)
            or any(type(item) is not str or not item for g in names for item in g)
            or not {"config.json", CHECKPOINT_FILE} <= self.required_files
            or self.required_files & self.optional_files
            or (self.required_files | self.optional_files) & DOCUMENTATION_FILES
            or any(
                name.endswith(".safetensors") and name != CHECKPOINT_FILE
                for name in self.required_files | self.optional_files
            )
        ):
            raise VLMContractError("VLM architecture declaration rejected")

    @property
    def hashed_files(self) -> frozenset[str]:
        """Return every file whose bytes contribute to the asset identity."""
        return self.required_files | self.optional_files

    @property
    def permitted_files(self) -> frozenset[str]:
        """Return the complete directory listing this entry tolerates."""
        return self.hashed_files | DOCUMENTATION_FILES

    def to_dict(self) -> dict[str, object]:
        """Return a canonical, value-free description of this entry."""
        return {
            "schema_version": VLM_ARCHITECTURE_ALLOWLIST_VERSION,
            "model_type": self.model_type,
            "required_files": sorted(self.required_files),
            "optional_files": sorted(self.optional_files),
            "config_architectures": sorted(self.config_architectures),
            "processor_classes": sorted(self.processor_classes),
            "image_processor_types": sorted(self.image_processor_types),
            "tokenizer_classes": sorted(self.tokenizer_classes),
        }

    @property
    def digest(self) -> str:
        """Return the SHA-256 of :meth:`to_dict` in canonical JSON."""
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def admit_declarations(self, name: str, declaration: object) -> None:
        """Refuse remote code and undeclared classes in one parsed JSON file.

        Args:
            name: Asset file name, used only to select the applicable checks.
            declaration: Parsed JSON content of that file.

        Raises:
            VLMContractError: The file is not a JSON object, declares remote code
                or names a class outside this entry. The message is fixed.
        """
        if type(declaration) is not dict:
            raise VLMContractError("VLM architecture declaration rejected")
        if name in _TABLE_FILES:
            remote = any(_remote_code_key(k, v) for k, v in declaration.items())
        else:
            remote = _declares_remote_code(declaration, 0)
        if remote:
            raise VLMContractError("VLM architecture declaration rejected")
        checks: list[tuple[str, frozenset[str]]] = [
            ("processor_class", self.processor_classes)
        ]
        if name == "config.json":
            if declaration.get("model_type") != self.model_type:
                raise VLMContractError("VLM architecture declaration rejected")
            declared = declaration.get("architectures")
            if declared is not None and (
                type(declared) is not list
                or not declared
                or any(
                    type(item) is not str or item not in self.config_architectures
                    for item in declared
                )
            ):
                raise VLMContractError("VLM architecture declaration rejected")
        elif name == "preprocessor_config.json":
            checks.append(("image_processor_type", self.image_processor_types))
        elif name == "tokenizer_config.json":
            checks.append(("tokenizer_class", self.tokenizer_classes))
        for key, allowed in checks:
            value = declaration.get(key)
            if value is not None and (type(value) is not str or value not in allowed):
                raise VLMContractError("VLM architecture declaration rejected")


def _declares_remote_code(value: object, depth: int) -> bool:
    """Search a configuration object for remote-code keys; overly deep is refused."""
    if depth > _MAX_DECLARATION_DEPTH:
        return True
    if type(value) is dict:
        return any(
            _remote_code_key(key, item) or _declares_remote_code(item, depth + 1)
            for key, item in value.items()
        )
    if type(value) is list:
        return any(_declares_remote_code(item, depth + 1) for item in value)
    return False


def _remote_code_key(key: object, value: object) -> bool:
    return key == "auto_map" or (key == "trust_remote_code" and value is not False)


def _entry(
    model_type: str,
    required: frozenset[str],
    optional: frozenset[str],
    *,
    architectures: tuple[str, ...],
    processors: tuple[str, ...],
    image_processors: tuple[str, ...],
    tokenizers: tuple[str, ...],
) -> VLMArchitecture:
    return VLMArchitecture(
        model_type=model_type,
        required_files=required,
        optional_files=optional,
        config_architectures=frozenset(architectures),
        processor_classes=frozenset(processors),
        image_processor_types=frozenset(image_processors),
        tokenizer_classes=frozenset(tokenizers),
    )


_GPT2 = ("GPT2Tokenizer", "GPT2TokenizerFast")

VLM_ARCHITECTURES: Mapping[str, VLMArchitecture] = MappingProxyType(
    {
        entry.model_type: entry
        for entry in (
            _entry(
                "smolvlm",
                _IDEFICS_FILES,
                _IDEFICS_OPTIONAL,
                architectures=("SmolVLMForConditionalGeneration",),
                processors=("SmolVLMProcessor",),
                image_processors=(
                    "SmolVLMImageProcessor",
                    "SmolVLMImageProcessorFast",
                ),
                tokenizers=_GPT2,
            ),
            _entry(
                "idefics3",
                _IDEFICS_FILES,
                _IDEFICS_OPTIONAL,
                architectures=("Idefics3ForConditionalGeneration",),
                processors=("Idefics3Processor",),
                image_processors=(
                    "Idefics3ImageProcessor",
                    "Idefics3ImageProcessorFast",
                ),
                tokenizers=_GPT2,
            ),
            _entry(
                "qwen2_5_vl",
                _COMPACT_FILES,
                _COMPACT_OPTIONAL,
                architectures=("Qwen2_5_VLForConditionalGeneration",),
                processors=("Qwen2_5_VLProcessor",),
                image_processors=("Qwen2VLImageProcessor", "Qwen2VLImageProcessorFast"),
                tokenizers=("Qwen2Tokenizer", "Qwen2TokenizerFast"),
            ),
            _entry(
                "gemma3",
                _COMPACT_FILES,
                _COMPACT_OPTIONAL,
                architectures=("Gemma3ForConditionalGeneration",),
                processors=("Gemma3Processor",),
                image_processors=("Gemma3ImageProcessor", "Gemma3ImageProcessorFast"),
                tokenizers=("GemmaTokenizer", "GemmaTokenizerFast"),
            ),
        )
    }
)


def vlm_architecture(model_type: object) -> VLMArchitecture:
    """Return the allowlist entry for ``model_type``.

    Args:
        model_type: Exact mlx-vlm ``model_type``.

    Raises:
        VLMContractError: The architecture is not allowlisted. The message is
            fixed and never echoes the requested value.
    """
    entry = VLM_ARCHITECTURES.get(model_type) if type(model_type) is str else None
    if entry is None:
        raise VLMContractError("VLM architecture not allowlisted")
    return entry

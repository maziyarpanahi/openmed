"""Optional MLX runtime for local, immutable SmolVLM checkpoints."""

from __future__ import annotations

from openmed.multimodal.vision.providers.base import VLMContractError
from openmed.multimodal.vision.providers.local_assets import LocalVLMAssets

from .vlm import MLXVLMGeneration, MLXVLMRuntime

# The generation record is architecture-neutral; the SmolVLM name stays public.
SmolVLMGeneration = MLXVLMGeneration


class SmolVLMRuntime(MLXVLMRuntime):
    """Load a verified local SmolVLM checkpoint without remote code or Hub resolution.

    Args:
        assets: Immutable local model and tokenizer assets already verified by caller.

    Construct in a dedicated local worker for hard resource/network isolation.
    The adapter supplies only in-memory images and has no URL or upload interface.
    """

    def __init__(self, assets: LocalVLMAssets) -> None:
        if assets.architecture != "smolvlm":
            raise VLMContractError("local VLM architecture unavailable")
        super().__init__(assets)

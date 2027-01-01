"""Bounded offline SmolVLM provider with mandatory input and output screening.

``SmolVLMProvider`` is the SmolVLM specialisation of
:class:`~openmed.multimodal.vision.providers.mlx_provider.MLXVLMProvider`. It
accepts only assets declared as the ``smolvlm`` architecture and keeps the
identity, provenance and runtime of the original reference adapter.
"""

from __future__ import annotations

from .mlx_provider import MLXVLMProvider
from .mlx_provider import _versions as _runtime_versions

__all__ = ["SmolVLMProvider"]


def _versions() -> dict[str, str]:
    return _runtime_versions()


class SmolVLMProvider(MLXVLMProvider):
    """One-image MLX adapter; inputs and generated drafts stay in memory.

    Args:
        assets: Local checkpoint and processor digest manifest.
        quality_policy: Explicit task-specific image admission thresholds.
        guard: Qualified local output detector. Missing detectors abstain.

    No default clinical privacy detector or diagnostic qualification is implied.
    Region, video, DICOM and PDF requests require separate reviewed pipelines.
    Runtime failures return a value-free abstention with exact model provenance.
    """

    _pinned_architecture = "smolvlm"

    @staticmethod
    def _runtime_versions() -> dict[str, str]:
        # Looked up in this module, so a patched ``_versions`` changes the identity.
        return _versions()

    @staticmethod
    def _runtime_type() -> type:
        from openmed.mlx.models.smolvlm import SmolVLMRuntime

        return SmolVLMRuntime

"""Backend-neutral local generative runtime contracts."""

from .contract import (
    FinishReason,
    GenerationMessage,
    GenerationRequest,
    GenerationResult,
    GenerativeBackend,
    GenerativeContractError,
    GenerativeRuntime,
    GenerativeRuntimeMetadata,
    run_local_generation,
)

__all__ = [
    "FinishReason",
    "GenerationMessage",
    "GenerationRequest",
    "GenerationResult",
    "GenerativeBackend",
    "GenerativeContractError",
    "GenerativeRuntime",
    "GenerativeRuntimeMetadata",
    "run_local_generation",
]

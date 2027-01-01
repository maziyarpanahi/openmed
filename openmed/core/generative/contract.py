"""Backend-neutral, bounded generation contracts for trusted local runtimes.

Prompts, messages, stop strings and generated text are protected in-memory
payloads. Only result reports are suitable for serialization. The admission
checks do not provide a network sandbox or qualify an adapter for clinical use.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Literal, Protocol, runtime_checkable

from openmed.core.errors import InputError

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

_GENERATION_SCHEMA_VERSION = "openmed.generative.result.v1"
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_MAX_TEXT_BYTES = 1024 * 1024
_MAX_TOKENS = 131072
_MAX_MESSAGES = 256
_MAX_STOP_SEQUENCES = 64
_MAX_STOP_BYTES = 1024


class GenerativeContractError(InputError):
    """Content-free failure at the local generation boundary."""


class FinishReason(str, Enum):
    """Closed generation completion vocabulary."""

    STOP = "stop"
    LENGTH = "length"
    CANCELLED = "cancelled"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    BUDGET_EXCEEDED = "budget_exceeded"
    ABSTAINED = "abstained"


class GenerativeBackend(str, Enum):
    """Local runtime types; no hosted execution backend exists."""

    MLX = "mlx"
    COREML = "coreml"
    ONNX = "onnx"
    TORCH = "torch"
    LLAMA_CPP = "llama_cpp"
    FOUNDATION_MODELS = "foundation_models"
    SYNTHETIC = "synthetic"


def _require(condition: bool) -> None:
    if not condition:
        raise GenerativeContractError("invalid generation contract")


def _integer(value: object, minimum: int, maximum: int) -> None:
    _require(type(value) is int and minimum <= value <= maximum)


def _text_bytes(value: object, maximum: int, *, empty: bool = False) -> int:
    if type(value) is not str:
        raise GenerativeContractError("invalid generation contract")
    # A code point needs at least one byte. Reject oversized inputs before
    # allocating an encoded copy.
    _require(len(value) <= maximum)
    # Do not retain a UnicodeEncodeError (which contains the input text).
    try:
        length = len(value.encode("utf-8"))
    except UnicodeError:
        length = maximum + 1
    _require((empty or length > 0) and length <= maximum)
    return length


def _digest(value: object) -> None:
    _require(type(value) is str and _DIGEST.fullmatch(value) is not None)


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerationMessage:
    """One protected message in a local generation request.

    Args:
        role: Closed message role.
        content: Protected UTF-8 text, excluded from representations.
    """

    role: Literal["system", "user", "assistant"]
    content: str = field(repr=False)

    def __post_init__(self) -> None:
        _require(
            type(self.role) is str and self.role in ("system", "user", "assistant")
        )
        _text_bytes(self.content, _MAX_TEXT_BYTES)


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerationRequest:
    """Exactly one protected prompt or immutable sequence of messages.

    Args:
        prompt: Protected prompt text, or None for messages.
        messages: Protected messages, or an empty tuple for a prompt.
        max_output_tokens: Maximum adapter-reported output tokens.
        max_output_bytes: Maximum output UTF-8 bytes.
        seed: Explicit non-negative, 32-bit generation seed.
        stop: Protected, nonempty stop sequences; do not write them to reports.
        deterministic: Whether the adapter must disable stochastic sampling.
    """

    prompt: str | None = field(default=None, repr=False)
    messages: tuple[GenerationMessage, ...] = field(default=(), repr=False)
    max_output_tokens: int = 512
    max_output_bytes: int = 4096
    seed: int = 0
    stop: tuple[str, ...] = field(default=(), repr=False)
    deterministic: bool = True

    def __post_init__(self) -> None:
        _require(type(self.messages) is tuple and len(self.messages) <= _MAX_MESSAGES)
        _require((self.prompt is not None) != bool(self.messages))
        if self.prompt is not None:
            _text_bytes(self.prompt, _MAX_TEXT_BYTES)
        else:
            total = 0
            for message in self.messages:
                _require(type(message) is GenerationMessage)
                message.__post_init__()
                total += _text_bytes(message.content, _MAX_TEXT_BYTES)
                _require(total <= _MAX_TEXT_BYTES)
        _integer(self.max_output_tokens, 1, _MAX_TOKENS)
        _integer(self.max_output_bytes, 1, _MAX_TEXT_BYTES)
        _integer(self.seed, 0, (1 << 32) - 1)
        _require(type(self.deterministic) is bool)
        _require(type(self.stop) is tuple and len(self.stop) <= _MAX_STOP_SEQUENCES)
        for sequence in self.stop:
            _text_bytes(sequence, _MAX_STOP_BYTES)


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerativeRuntimeMetadata:
    """Pinned, local-only runtime declaration, not a qualification certificate.

    Args:
        backend: Local inference backend.
        model_digest: SHA-256 of the local model assets.
        tokenizer_digest: SHA-256 of the local tokenizer and its configuration.
        local_only: Must be exactly True.
        requires_network: Must be exactly False, with no cloud fallback.
    """

    backend: GenerativeBackend
    model_digest: str
    tokenizer_digest: str
    local_only: bool = True
    requires_network: bool = False

    def __post_init__(self) -> None:
        _require(type(self.backend) is GenerativeBackend)
        _digest(self.model_digest)
        _digest(self.tokenizer_digest)
        _require(self.local_only is True and self.requires_network is False)


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerationResult:
    """Protected generated text or metadata-only abstention.

    Args:
        runtime: Mandatory pinned runtime declaration for this generation.
        finish_reason: Closed explanation of completion or abstention.
        prompt_tokens: Actual reported input tokens, without token identifiers.
        output_tokens: Actual reported output tokens, without token identifiers.
        text: Protected generated draft; empty only for abstentions.
    """

    runtime: GenerativeRuntimeMetadata
    finish_reason: FinishReason
    prompt_tokens: int
    output_tokens: int
    text: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        _require(type(self.runtime) is GenerativeRuntimeMetadata)
        self.runtime.__post_init__()
        _require(type(self.finish_reason) is FinishReason)
        _integer(self.prompt_tokens, 0, _MAX_TOKENS)
        _integer(self.output_tokens, 0, _MAX_TOKENS)
        _text_bytes(self.text, _MAX_TEXT_BYTES, empty=True)
        if self.finish_reason is FinishReason.ABSTAINED:
            _require(not self.text and self.output_tokens == 0)
        else:
            _require(bool(self.text) and self.output_tokens > 0)

    def to_json(self) -> str:
        """Return deterministic metadata and an output digest, never text."""
        self.__post_init__()
        payload = {
            "schema_version": _GENERATION_SCHEMA_VERSION,
            "backend": self.runtime.backend.value,
            "model_digest": self.runtime.model_digest,
            "tokenizer_digest": self.runtime.tokenizer_digest,
            "local_only": True,
            "requires_network": False,
            "finish_reason": self.finish_reason.value,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "output_digest": hashlib.sha256(self.text.encode("utf-8")).hexdigest()
            if self.text
            else None,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


@runtime_checkable
class GenerativeRuntime(Protocol):
    """Narrow adapter seam for locally provisioned generative runtimes."""

    @property
    def metadata(self) -> GenerativeRuntimeMetadata:
        """Return the pinned local-only declaration without I/O."""
        ...

    def generate(
        self, request: GenerationRequest, *, cancellation: object | None = None
    ) -> GenerationResult:
        """Generate a bounded draft without logging or transmitting its contents.

        Args:
            request: Protected in-memory generation request.
            cancellation: Optional caller cancellation handle; the cooperative
                cancellation protocol is outside this contract.
        """
        ...


def run_local_generation(
    runtime: GenerativeRuntime, request: GenerationRequest
) -> GenerationResult:
    """Admit a trusted local runtime and validate its output before consumption.

    Args:
        runtime: Trusted offline adapter with pinned metadata.
        request: Bounded, validated protected generation request.

    Returns:
        Validated protected result or a metadata-only abstention.

    Raises:
        GenerativeContractError: Admission, execution or result validation
            failed. No prompt, output or provider exception text is exposed.
    """
    failed = False
    try:
        _require(type(request) is GenerationRequest)
        request.__post_init__()
        max_tokens = request.max_output_tokens
        max_bytes = request.max_output_bytes
        metadata = runtime.metadata
        _require(type(metadata) is GenerativeRuntimeMetadata)
        metadata.__post_init__()
        # Snapshot the declaration so even a mutated provider object must
        # match the declaration that was admitted before generation.
        admitted = replace(metadata)
        result = runtime.generate(request, cancellation=None)
        _require(type(result) is GenerationResult)
        result.__post_init__()
        metadata.__post_init__()
        _require(metadata == admitted and result.runtime == admitted)
        _require(result.output_tokens <= max_tokens)
        _text_bytes(result.text, max_bytes, empty=True)
    except Exception:
        failed = True
    # Raise outside the handler; even exception context must be content-free.
    if failed:
        raise GenerativeContractError("local generation rejected")
    return result

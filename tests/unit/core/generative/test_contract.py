"""Offline tests using synthetic protected inputs and fake local runtimes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any

import pytest

from openmed.core.errors import OpenMedError
from openmed.core.generative import (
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

PROMPT = "SYNTHETIC_PRIVATE_PROMPT"
OUTPUT = "SYNTHETIC_PRIVATE_OUTPUT"
STOP = "SYNTHETIC_PRIVATE_STOP"
PROVIDER_ERROR = "SYNTHETIC_PRIVATE_PROVIDER_EXCEPTION"


def metadata(**overrides: Any) -> GenerativeRuntimeMetadata:
    fields = {
        "backend": GenerativeBackend.SYNTHETIC,
        "model_digest": "a" * 64,
        "tokenizer_digest": "b" * 64,
        **overrides,
    }
    return GenerativeRuntimeMetadata(**fields)


def result(**overrides: Any) -> GenerationResult:
    fields = {
        "runtime": metadata(),
        "finish_reason": FinishReason.STOP,
        "prompt_tokens": 3,
        "output_tokens": 2,
        "text": OUTPUT,
        **overrides,
    }
    return GenerationResult(**fields)


class FakeRuntime:
    def __init__(self, response: GenerationResult) -> None:
        self.metadata = metadata()
        self.response = response
        self.calls = 0

    def generate(
        self, request: GenerationRequest, *, cancellation: object | None = None
    ) -> GenerationResult:
        self.calls += 1
        assert cancellation is None
        return self.response


def test_synthetic_result_report_contains_only_bounded_metadata():
    runtime = FakeRuntime(result())
    request = GenerationRequest(prompt=PROMPT, stop=(STOP,))
    assert isinstance(runtime, GenerativeRuntime)
    response = run_local_generation(runtime, request)
    assert runtime.calls == 1
    assert response.text == OUTPUT
    report = response.to_json()
    assert report == response.to_json()
    assert json.loads(report) == {
        "schema_version": "openmed.generative.result.v1",
        "backend": "synthetic",
        "model_digest": "a" * 64,
        "tokenizer_digest": "b" * 64,
        "local_only": True,
        "requires_network": False,
        "finish_reason": "stop",
        "prompt_tokens": 3,
        "output_tokens": 2,
        "output_digest": hashlib.sha256(OUTPUT.encode()).hexdigest(),
    }
    for protected in (PROMPT, OUTPUT, STOP):
        for rendered in (repr(request), repr(response), report):
            assert protected not in rendered
    assert "token_ids" not in report
    assert not hasattr(response, "token_ids")


def test_message_input_and_stop_sequences_are_protected():
    message = GenerationMessage(role="user", content=PROMPT)
    request = GenerationRequest(messages=(message,), stop=(STOP,), deterministic=False)
    assert message.content == PROMPT
    assert PROMPT not in repr(message)
    assert PROMPT not in repr(request)
    assert STOP not in repr(request)
    assert request.deterministic is False
    assert run_local_generation(FakeRuntime(result()), request).text == OUTPUT


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"prompt": ""},
        {"prompt": PROMPT, "messages": (GenerationMessage(role="user", content="x"),)},
        {"messages": []},
        {"messages": ("not a message",)},
        {"prompt": 42},
        {"prompt": "\ud800"},
        {"prompt": "x", "max_output_tokens": 0},
        {"prompt": "x", "max_output_tokens": True},
        {"prompt": "x", "max_output_bytes": 0},
        {"prompt": "x", "max_output_bytes": 1.0},
        {"prompt": "x", "seed": -1},
        {"prompt": "x", "seed": 2**32},
        {"prompt": "x", "deterministic": 1},
        {"prompt": "x", "stop": ["x"]},
        {"prompt": "x", "stop": ("",)},
        {"prompt": "x", "stop": ("\ud800",)},
    ],
)
def test_reject_invalid_requests_without_echoing_input(fields):
    with pytest.raises(GenerativeContractError) as caught:
        GenerationRequest(**fields)
    assert caught.value.code == "input_error"
    assert isinstance(caught.value, OpenMedError)
    assert caught.value.__context__ is None
    assert PROMPT not in str(caught.value)


@pytest.mark.parametrize(
    "fields",
    [
        {"role": "other", "content": PROMPT},
        {"role": "user", "content": ""},
        {"role": "user", "content": "\ud800"},
    ],
)
def test_invalid_message_shape(fields):
    with pytest.raises(GenerativeContractError, match="invalid generation contract"):
        GenerationMessage(**fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"local_only": False},
        {"local_only": 1},
        {"requires_network": True},
        {"requires_network": 0},
        {"backend": "synthetic"},
        {"model_digest": PROMPT},
        {"tokenizer_digest": PROMPT},
    ],
)
def test_reject_invalid_or_nonlocal_metadata(fields):
    with pytest.raises(GenerativeContractError) as caught:
        metadata(**fields)
    assert PROMPT not in str(caught.value)


@pytest.mark.parametrize("reason", list(FinishReason))
def test_closed_finish_reasons_and_abstention(reason):
    assert {reason.value for reason in FinishReason} == {
        "stop",
        "length",
        "cancelled",
        "deadline_exceeded",
        "budget_exceeded",
        "abstained",
    }
    if reason is FinishReason.ABSTAINED:
        response = result(finish_reason=reason, text="", output_tokens=0)
        assert json.loads(response.to_json())["output_digest"] is None
    else:
        response = result(finish_reason=reason)
        assert json.loads(response.to_json())["output_digest"] is not None
    assert run_local_generation(FakeRuntime(response), GenerationRequest(prompt=PROMPT))


@pytest.mark.parametrize(
    "fields",
    [
        {"finish_reason": "stop"},
        {"finish_reason": FinishReason.ABSTAINED},
        {"finish_reason": FinishReason.ABSTAINED, "text": "", "output_tokens": 1},
        {"finish_reason": FinishReason.ABSTAINED, "text": "x", "output_tokens": 0},
        {"text": ""},
        {"text": "\ud800"},
        {"output_tokens": 0},
        {"output_tokens": True},
        {"prompt_tokens": -1},
        {"prompt_tokens": 1.0},
        {"runtime": None},
    ],
)
def test_invalid_result_invariants(fields):
    with pytest.raises(GenerativeContractError) as caught:
        result(**fields)
    assert OUTPUT not in str(caught.value)
    assert caught.value.__context__ is None


def _assert_rejected(runtime, request):
    with pytest.raises(
        GenerativeContractError, match="local generation rejected"
    ) as caught:
        run_local_generation(runtime, request)
    error = caught.value
    assert error.__context__ is None and error.__cause__ is None
    for secret in (PROMPT, OUTPUT, STOP, PROVIDER_ERROR):
        assert secret not in str(error)
        assert secret not in repr(error)
        assert secret not in json.dumps(error.to_dict())


def test_actual_token_budget_and_utf8_byte_budget_are_hard_limits():
    request = GenerationRequest(prompt=PROMPT, max_output_tokens=2, max_output_bytes=4)
    accepted = result(text="😀", output_tokens=2)
    assert run_local_generation(FakeRuntime(accepted), request) == accepted
    _assert_rejected(FakeRuntime(result(text="😀x", output_tokens=2)), request)
    _assert_rejected(FakeRuntime(result(text="x", output_tokens=3)), request)


def test_provider_exception_and_preflight_metadata_exception_are_content_free():
    class BrokenRuntime(FakeRuntime):
        def generate(self, request, *, cancellation=None):
            raise RuntimeError(PROVIDER_ERROR)

    class BrokenMetadata:
        @property
        def metadata(self):
            raise ValueError(PROVIDER_ERROR)

    request = GenerationRequest(prompt=PROMPT)
    _assert_rejected(BrokenRuntime(result()), request)
    _assert_rejected(BrokenMetadata(), request)


def test_malformed_metadata_is_rejected_before_runtime_sees_request():
    runtime = FakeRuntime(result())
    object.__setattr__(runtime.metadata, "requires_network", True)
    _assert_rejected(runtime, GenerationRequest(prompt=PROMPT))
    assert runtime.calls == 0


def test_mutated_request_is_rejected_before_runtime_sees_it():
    runtime = FakeRuntime(result())
    request = GenerationRequest(prompt=PROMPT)
    object.__setattr__(request, "max_output_bytes", 0)
    _assert_rejected(runtime, request)
    assert runtime.calls == 0


def test_mutated_or_wrong_runtime_result_is_rejected():
    request = GenerationRequest(prompt=PROMPT)
    response = result()
    object.__setattr__(response, "finish_reason", "invalid")
    _assert_rejected(FakeRuntime(response), request)
    _assert_rejected(
        FakeRuntime(result(runtime=metadata(model_digest="c" * 64))), request
    )
    _assert_rejected(FakeRuntime(None), request)


def test_declaration_mutated_during_execution_is_rejected():
    class ChangesProvider(FakeRuntime):
        def generate(self, request, *, cancellation=None):
            object.__setattr__(self.metadata, "model_digest", "c" * 64)
            return replace(self.response, runtime=self.metadata)

    _assert_rejected(ChangesProvider(result()), GenerationRequest(prompt=PROMPT))


def test_report_revalidates_runtime_metadata_before_emitting_it():
    response = result()
    object.__setattr__(response.runtime, "model_digest", PROMPT)
    with pytest.raises(GenerativeContractError) as caught:
        response.to_json()
    assert PROMPT not in str(caught.value)

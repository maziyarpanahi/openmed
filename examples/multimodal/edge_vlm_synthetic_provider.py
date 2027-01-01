"""Exercise the local draft and abstention paths without loading a model."""

import io
import json

from PIL import Image

from openmed.multimodal.abstention import (
    AbstentionReason,
    AbstentionRecord,
    AbstentionStage,
)
from openmed.multimodal.vision.providers.base import (
    ImageInput,
    LocalProviderMetadata,
    Prompt,
    RuntimeBackend,
    RuntimeMetadata,
    VLMContractError,
    VLMRequest,
    VLMResult,
    run_local_vlm,
)


class SyntheticProvider:
    """Return a fixed description or simulate a low-quality input."""

    metadata = LocalProviderMetadata(
        backend=RuntimeBackend.SYNTHETIC,
        model_digest="a" * 64,
        preprocessing_digest="b" * 64,
    )

    def __init__(self, *, abstain: bool = False):
        self.abstain = abstain

    def infer(self, request: VLMRequest) -> VLMResult:
        """Bind the answer to this request without inspecting its contents."""
        runtime = RuntimeMetadata(
            provider=self.metadata,
            duration_ms=0,
            output_tokens=0 if self.abstain else 1,
        )
        if self.abstain:
            return VLMResult(
                request_digest=request.digest,
                runtime=runtime,
                abstention=AbstentionRecord(
                    stage=AbstentionStage.INFERENCE, reason=AbstentionReason.LOW_QUALITY
                ),
            )
        return VLMResult(request_digest=request.digest, runtime=runtime, text="Blue")


def run_example() -> dict:
    """Keep the draft local and return only the two serialized reports."""
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), "blue").save(buffer, format="PNG")
    request = VLMRequest(
        image=ImageInput(
            data=buffer.getvalue(), media_type="image/png", width=2, height=2
        ),
        prompt=Prompt(text="Name the color."),
    )
    draft = run_local_vlm(SyntheticProvider(), request)
    try:
        draft.reviewed_text(reviewer_confirmed=False)
    except VLMContractError:
        pass
    else:
        raise AssertionError("Unconfirmed draft was released")

    # Simulate confirmation for this fixed fixture only. Real callers must
    # obtain a human review before passing True.
    assert draft.reviewed_text(reviewer_confirmed=True) == "Blue"
    abstention = run_local_vlm(SyntheticProvider(abstain=True), request)
    return {
        "draft": json.loads(draft.to_json()),
        "abstention": json.loads(abstention.to_json()),
    }


def main() -> None:
    """Print metadata without the prompt, image or draft."""
    print(json.dumps(run_example()))


if __name__ == "__main__":
    main()

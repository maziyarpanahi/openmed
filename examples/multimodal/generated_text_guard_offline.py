"""Screen synthetic generated text with the release guard, fully offline.

Run from a source checkout with::

    python -m examples.multimodal.generated_text_guard_offline

No model is loaded and every identifier below is invented. The regular
expressions stand in for a real local detector; they are not a qualified one.
"""

from __future__ import annotations

import hashlib
import json
import re

from openmed.multimodal.generated_text_guard import (
    AssetIdentifierDigest,
    GeneratedTextGuard,
    GuardedTextResult,
    GuardPolicy,
    PHILabel,
    PHISpan,
    identifier_digest,
)

SYNTHETIC_NAME = "Mira Vale"
SYNTHETIC_RECORD_NUMBER = "MRN-004217"
SYNTHETIC_DATE = "2031-04-19"

# The spaced-out name is invisible to the detector; only its digest catches it.
GENERATED_TEXT = (
    f"Label for M i r a  V a l e, record {SYNTHETIC_RECORD_NUMBER}, "
    f"dated {SYNTHETIC_DATE}. Review required."
)
ASSET_DIGEST = hashlib.sha256(b"synthetic label image").hexdigest()

_PATTERNS = (
    (PHILabel.MRN, re.compile(r"\bMRN-\d{6}\b")),
    (PHILabel.DATE, re.compile(r"\b\d{4}-\d{2}-\d{2}\b")),
)


def detect_identifiers(text: str) -> list[PHISpan]:
    """Find synthetic record numbers and dates.

    Args:
        text: Transient generated text; never logged or stored.

    Returns:
        Value-free findings in Python code-point offsets.
    """
    return [
        PHISpan(match.start(), match.end(), label)
        for label, pattern in _PATTERNS
        for match in pattern.finditer(text)
    ]


def name_evidence() -> AssetIdentifierDigest:
    """Commit to the name read from the input asset without keeping its value.

    Returns:
        Digest evidence bound to the synthetic asset.
    """
    return AssetIdentifierDigest(
        asset_digest=ASSET_DIGEST,
        label=PHILabel.NAME,
        digest=identifier_digest(SYNTHETIC_NAME),
        # The guard ignores case and whitespace, so the length must too.
        normalized_length=len("".join(SYNTHETIC_NAME.split()).casefold()),
    )


def run_example() -> dict[str, GuardedTextResult]:
    """Screen the same text under each policy action and without a detector.

    Returns:
        Guard results keyed by scenario name.
    """
    scenarios = {
        "redact": (detect_identifiers, "redact"),
        "withhold": (detect_identifiers, "withhold"),
        "abstain": (detect_identifiers, "abstain"),
        "missing-detector": (None, "redact"),
    }
    return {
        name: GeneratedTextGuard(
            detector,
            detector_version="synthetic-regex-v1" if detector else "unavailable",
            # A generous deadline keeps slow machines from abstaining on timeout.
            policy=GuardPolicy(action=action, timeout_seconds=30.0),
        ).release(
            GENERATED_TEXT,
            asset_digest=ASSET_DIGEST,
            identifiers=[name_evidence()],
        )
        for name, (detector, action) in scenarios.items()
    }


def main() -> int:
    """Print each decision, and text only when it was redacted.

    Returns:
        Process exit code.
    """
    for name, result in run_example().items():
        report = json.loads(result.report_json)
        print(f"{name}:")
        print(f"  decision: {report['decision']}")
        print(f"  label counts: {json.dumps(report['label_counts'])}")
        print(f"  text released: {'yes' if result.text is not None else 'no'}")
        if report["decision"] == "redact":
            print(f"  redacted text: {result.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

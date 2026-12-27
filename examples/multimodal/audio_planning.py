"""Plan an in-memory tone without decoding samples or running a model."""

import io
import json
import math
import struct
import wave
from dataclasses import asdict

from openmed.multimodal.asr_audio_profile import (
    AsrAudioProfile,
    check_asr_compatibility,
)
from openmed.multimodal.audio_resample_plan import plan_audio_resampling
from openmed.multimodal.audio_windows import plan_audio_windows
from openmed.multimodal.wav_metadata import WavMetadataError, read_wav_metadata


def _tone() -> bytes:
    rate = 8000
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        samples = (
            round(1000 * math.sin(math.tau * 440 * i / rate)) for i in range(rate)
        )
        writer.writeframes(struct.pack(f"<{rate}h", *samples))
    return buffer.getvalue()


def main() -> dict:
    """Print one metadata-only report and a controlled refusal category."""
    wav = _tone()
    metadata = read_wav_metadata(wav)
    profile = AsrAudioProfile(
        profile_id="example",
        format_codes=(1,),
        sample_rates_hz=(16000,),
        channel_counts=(1,),
        bit_depths=(16,),
    )
    report = check_asr_compatibility(metadata, profile)
    resampling = plan_audio_resampling(
        metadata.sample_rate_hz, profile.sample_rates_hz[0], metadata.frame_count
    )
    windows = plan_audio_windows(
        round(metadata.duration_seconds * 1000), window_ms=400, overlap_ms=100
    )
    try:
        read_wav_metadata(wav[:8])
    except WavMetadataError as exc:
        refusal = exc.category
    else:
        raise AssertionError("Expected a truncated header to be refused")

    result = {
        "metadata": asdict(metadata),
        "compatibility": report.compatibility.value,
        "resampling": resampling.to_dict(),
        "windows": windows.to_dict(),
        "refusal": refusal,
    }
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    main()

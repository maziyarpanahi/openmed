"""Exercise the complete synthetic WAV planning example."""

import json

from examples.multimodal.audio_planning import main


def test_audio_planning_example(capsys):
    """Only the plan and a fixed refusal code reach the console."""
    report = main()
    output = capsys.readouterr()
    assert output.err == ""
    assert json.loads(output.out) == report
    assert report["metadata"]["frame_count"] == 8000
    assert report["compatibility"] == "resample"
    assert report["resampling"]["target_frames"] == 16000
    assert [(w["start_ms"], w["end_ms"]) for w in report["windows"]["windows"]] == [
        (0, 400),
        (300, 700),
        (600, 1000),
    ]
    assert report["refusal"] == "wav_header_truncated"

"""Synthetic Apple Health export through the offline ECG review boundary."""

import json
import socket

import pytest

from openmed.multimodal.apple_health_ecg import read_apple_health_ecg
from openmed.multimodal.ecg.signal_quality import waveform_fingerprint
from openmed.multimodal.ecg.waveform import WaveformValidationError


@pytest.mark.integration
def test_offline_export_to_review_and_provenance(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket, "socket", no_network)
    data = (
        "Classification,SYNTHETIC-A\nSample Rate,512 hertz\nLead,Lead I\nUnit,µV\n\n"
        + "0\n250\n0\n-250\n" * (512 * 30 // 4)
    ).encode()
    record = read_apple_health_ecg(data)
    wave = record.waveform
    report = json.loads(json.dumps(record.report()))
    assert report["sample_count"] == 512 * 30
    assert report["review_required"] is True
    assert report["withheld_fields"]["classification"] is True
    assert wave.sample_offsets_seconds[-1] == 30 - 1 / 512
    assert wave.leads[0].samples_mv[-4:] == (0.0, 0.25, 0.0, -0.25)
    with pytest.raises(WaveformValidationError, match="review_required"):
        wave.require_reviewer_confirmation()
    wave.require_reviewer_confirmation(confirmed=True)

    # The device classification changes only source linkage, never the signal.
    other = read_apple_health_ecg(data.replace(b"SYNTHETIC-A", b"SYNTHETIC-B"))
    assert wave.leads == other.waveform.leads
    assert waveform_fingerprint(wave) != waveform_fingerprint(other.waveform)
    other_report = other.report()
    assert report.pop("source_digest") != other_report.pop("source_digest")
    assert report == other_report

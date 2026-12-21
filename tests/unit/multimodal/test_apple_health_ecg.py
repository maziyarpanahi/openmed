"""Synthetic exports only. No patient data, external assets or model files."""

import hashlib
import json
import traceback
from dataclasses import asdict

import pytest

from openmed.multimodal.apple_health_ecg import (
    AppleHealthEcgError,
    read_apple_health_ecg,
)
from openmed.multimodal.ecg.waveform import NON_DIAGNOSTIC_NOTICE, EcgWaveform

HEADER = b"Sample Rate,512 hertz\nLead,Lead I\nUnit,uV\n"
PRIVATE = (
    b'Name,"PRIVATE,NAME"\r\nDate of Birth,PRIVATE-DOB\r\n'
    b"Recorded Date,PRIVATE-DATE\r\nClassification,PRIVATE-LABEL\r\n"
    b'Symptoms,"PRIVATE-LINE\r\n12345"\r\nSoftware Version,PRIVATE-VERSION\r\n'
    b'Device,"PRIVATE-WATCH,1"\r\nPRIVATE-KEY,PRIVATE-VALUE\r\n'
)


def test_waveform_and_report_withhold_all_identifying_headers():
    data = (
        b"\xef\xbb\xbf"
        + PRIVATE
        + HEADER.replace(b"\n", b"\r\n")
        + b"\r\n-125.5\r\n+1234\r\n0\r\n"
    )
    record = read_apple_health_ecg(data)
    wave = record.waveform
    assert isinstance(wave, EcgWaveform)
    assert wave.sample_rate_hz == 512
    assert wave.sample_offsets_seconds == (0, 1 / 512, 2 / 512)
    assert len(wave.leads) == 1
    assert wave.leads[0].lead_id == "I"
    assert wave.leads[0].samples_mv == pytest.approx((-0.1255, 1.234, 0))
    assert wave.leads[0].valid_mask == (True, True, True)
    assert wave.provenance.source_format == "apple-health-csv"
    assert wave.provenance.source_digest == hashlib.sha256(data).hexdigest()
    flags = record.withheld_fields
    assert set(flags) == {
        "name",
        "date_of_birth",
        "recorded_date",
        "classification",
        "symptoms",
        "device",
        "software_version",
        "unknown",
    }
    assert all(value is True for value in flags.values())
    assert record.report() == {**wave.to_report(), "withheld_fields": flags}
    assert "PRIVATE" not in repr(asdict(record))
    for surface in (repr(record), wave.to_json(), json.dumps(record.report())):
        assert "PRIVATE" not in surface
        assert "1.234" not in surface
        assert "-0.1255" not in surface


def test_presence_means_a_row_exists_even_when_the_value_is_empty():
    data = b"Name,\nClassification,\n" + HEADER + b"1"
    record = read_apple_health_ecg(data)
    flags = record.withheld_fields
    assert {key for key, value in flags.items() if value} == {"name", "classification"}
    flags["unknown"] = True
    assert record.withheld_fields["unknown"] is False
    assert not any(read_apple_health_ecg(HEADER + b"1").withheld_fields.values())


@pytest.mark.parametrize("rate", ["512", "512 Hz", "512.0Hz", "512 hertz"])
@pytest.mark.parametrize(
    "unit,raw",
    [("V", ".001"), ("mV", "1"), ("uV", "1e3"), ("µV", "1000"), ("μV", "1000")],
)
def test_physical_units_and_rate_spellings(rate, unit, raw):
    data = f'Lead,I\nSample Rate,"{rate}"\nUnit,{unit}\n\n{raw}\n\n'.encode()
    wave = read_apple_health_ecg(data).waveform
    assert wave.leads[0].samples_mv == (1.0,)
    assert wave.sample_rate_hz == 512


@pytest.mark.parametrize(
    "payload,code",
    [
        ("PRIVATE-PATH.csv", "invalid_input"),
        (PRIVATE + b"\xff", "unsupported_encoding"),
        (PRIVATE + b"\0", "unsupported_encoding"),
        (PRIVATE + b'Name,"PRIVATE', "malformed_csv"),
        (PRIVATE + b"Lead,I\nUnit,mV\n1", "missing_sample_rate"),
        (HEADER.replace(b"512 hertz", b"PRIVATE") + b"1", "invalid_sample_rate"),
        (HEADER.replace(b"512", b"0") + b"1", "invalid_sample_rate"),
        (HEADER.replace(b"512", b"100001") + b"1", "invalid_sample_rate"),
        (HEADER.replace(b"Lead I", b"Lead II") + b"1", "unsupported_lead"),
        (HEADER.replace(b"Lead,Lead I\n", b"") + b"1", "unsupported_lead"),
        (HEADER.replace(b"uV", b"PRIVATE") + b"1", "unsupported_unit"),
        (HEADER.replace(b"uV", b"adc") + b"1", "unsupported_unit"),
        (HEADER + b" unit ,PRIVATE\n1", "duplicate_header"),
        (HEADER + b"Sample Rate,256\n1", "duplicate_header"),
        (HEADER + b"Lead,I\n1", "duplicate_header"),
        (HEADER, "missing_samples"),
        (HEADER + b"1,23\n4", "invalid_header"),
        (HEADER + b"1\n\n2", "invalid_sample"),
        (HEADER + b"1\nName,PRIVATE", "invalid_sample"),
        (HEADER + b"1\n2,3", "invalid_sample"),
        (HEADER + b"PRIVATE", "invalid_sample"),
        (HEADER + b"nan", "invalid_sample"),
        (HEADER + b"-inf", "invalid_sample"),
        (HEADER + b"1e999", "invalid_sample"),
        (HEADER.replace(b"uV", b"V") + b"1e308", "invalid_waveform"),
    ],
)
def test_errors_are_controlled_and_have_no_decoder_context(payload, code):
    with pytest.raises(AppleHealthEcgError) as exc:
        read_apple_health_ecg(payload)
    error = exc.value
    assert error.reason_code == error.code == code
    assert error.__context__ is error.__cause__ is None
    assert NON_DIAGNOSTIC_NOTICE in str(error)
    assert "PRIVATE" not in repr(error.to_dict())
    assert "PRIVATE" not in "".join(traceback.format_exception(error))


def test_limits_apply_before_decoding_or_returning_partial_results():
    for payload, code in [
        (b"\xff" * (1024 * 1024 + 1), "byte_limit"),
        (b"Unknown,\n" * 62 + HEADER + b"1", "header_limit"),
        (HEADER + b"0\n" * 100_001, "sample_limit"),
    ]:
        with pytest.raises(AppleHealthEcgError) as exc:
            read_apple_health_ecg(payload)
        assert exc.value.code == code

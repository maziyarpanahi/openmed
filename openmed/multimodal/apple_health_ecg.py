"""Local, non-diagnostic intake of single-lead Apple Health ECG exports."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from dataclasses import dataclass

from openmed.core.errors import InputError
from openmed.multimodal.ecg.waveform import (
    NON_DIAGNOSTIC_NOTICE,
    EcgLead,
    EcgProvenance,
    EcgWaveform,
    WaveformValidationError,
)

__all__ = ["AppleHealthEcgError", "AppleHealthEcgRecord", "read_apple_health_ecg"]

_MAX_BYTES = 1024 * 1024
_MAX_HEADERS = 64
_MAX_SAMPLES = 100_000
_SIGNAL_FIELDS = {"sample rate", "lead", "unit"}
_WITHHELD = {
    "name": "name",
    "date of birth": "date_of_birth",
    "recorded date": "recorded_date",
    "classification": "classification",
    "symptoms": "symptoms",
    "software version": "software_version",
    "device": "device",
}
_RATE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:hz|hertz)?", re.I | re.ASCII)
_SAMPLE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


class AppleHealthEcgError(InputError):
    """Report a stable rejection code without retaining CSV or decoder errors."""

    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(f"{reason_code}. {NON_DIAGNOSTIC_NOTICE}", code=reason_code)


@dataclass(frozen=True, slots=True)
class AppleHealthEcgRecord:
    """Canonical waveform and presence flags for discarded header rows."""

    waveform: EcgWaveform
    _present: frozenset[str]

    @property
    def withheld_fields(self) -> dict[str, bool]:
        """Return fixed keys only, including one flag for all unknown headers."""
        return {key: key in self._present for key in (*_WITHHELD.values(), "unknown")}

    def report(self) -> dict[str, object]:
        """Return waveform metadata and flags without samples or raw headers."""
        return {**self.waveform.to_report(), "withheld_fields": self.withheld_fields}


def _parse_csv(text: str, digest: str) -> AppleHealthEcgRecord:
    signal: dict[str, str] = {}
    present: set[str] = set()
    samples: list[float] = []
    headers = 0
    trailing_blank = False
    for row in csv.reader(io.StringIO(text, newline=""), strict=True):
        if not row:
            # A gap between samples would silently shorten the time axis.
            trailing_blank = bool(samples)
            continue
        if not samples and len(row) == 2:
            headers += 1
            if headers > _MAX_HEADERS:
                raise AppleHealthEcgError("header_limit")
            key = row[0].strip().casefold()
            if not key or _SAMPLE.fullmatch(key):
                raise AppleHealthEcgError("invalid_header")
            if key in _SIGNAL_FIELDS:
                if key in signal:
                    raise AppleHealthEcgError("duplicate_header")
                signal[key] = row[1].strip()
            else:
                present.add(_WITHHELD.get(key, "unknown"))
            continue

        if len(samples) >= _MAX_SAMPLES:
            raise AppleHealthEcgError("sample_limit")
        if trailing_blank or len(row) != 1 or not _SAMPLE.fullmatch(row[0].strip()):
            raise AppleHealthEcgError("invalid_sample")
        value = float(row[0].strip())
        if not math.isfinite(value):
            raise AppleHealthEcgError("invalid_sample")
        samples.append(value)

    if "sample rate" not in signal:
        raise AppleHealthEcgError("missing_sample_rate")
    rate = _RATE.fullmatch(signal["sample rate"])
    if not rate or not 0 < (hz := float(rate[1])) <= 100_000:
        raise AppleHealthEcgError("invalid_sample_rate")
    if signal.get("lead", "").casefold() not in {"i", "lead i"}:
        raise AppleHealthEcgError("unsupported_lead")
    unit = signal.get("unit")
    if unit not in {"V", "mV", "uV", "µV", "μV"}:
        raise AppleHealthEcgError("unsupported_unit")
    if not samples:
        raise AppleHealthEcgError("missing_samples")

    waveform = EcgWaveform(
        leads=(EcgLead.from_samples("I", samples, unit=unit),),
        sample_rate_hz=hz,
        provenance=EcgProvenance("apple-health-csv", digest),
    )
    return AppleHealthEcgRecord(waveform, frozenset(present))


def read_apple_health_ecg(data: bytes) -> AppleHealthEcgRecord:
    """Decode English Apple Health ECG CSV bytes with relative timing only.

    Args:
        data: UTF-8 bytes (optional BOM), at most 1 MiB. Supply up to 64 header
            rows followed by up to 100,000 single-column Lead I samples.

    Returns:
        A non-diagnostic waveform in mV and presence flags. Samples and the
        source digest remain sensitive. Only use report() for metadata.

    Raises:
        AppleHealthEcgError: A controlled code for invalid or unsupported input.
    """
    if type(data) is not bytes:
        raise AppleHealthEcgError("invalid_input")
    if len(data) > _MAX_BYTES:
        raise AppleHealthEcgError("byte_limit")
    if b"\x00" in data:
        raise AppleHealthEcgError("unsupported_encoding")
    try:
        return _parse_csv(data.decode("utf-8-sig"), hashlib.sha256(data).hexdigest())
    except UnicodeDecodeError:
        reason = "unsupported_encoding"
    except csv.Error:
        reason = "malformed_csv"
    except WaveformValidationError:
        reason = "invalid_waveform"
    # Decoder exceptions can retain the original bytes, even with 'from None'.
    raise AppleHealthEcgError(reason)

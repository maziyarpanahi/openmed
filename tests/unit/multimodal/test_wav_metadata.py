"""Tests for bounded, privacy-safe WAV metadata parsing."""

from __future__ import annotations

import io
import struct
import uuid
import wave

import pytest

from openmed.multimodal.wav_metadata import (
    DEFAULT_MAX_WAV_HEADER_BYTES,
    WAVE_FORMAT_EXTENSIBLE,
    WAVE_FORMAT_IEEE_FLOAT,
    WAVE_FORMAT_PCM,
    WavMetadataError,
    read_wav_metadata,
)
from tests.fixtures.multimodal.rf64 import RF64_CASES


def _chunk(chunk_id: bytes, payload: bytes) -> bytes:
    padding = b"\x00" if len(payload) & 1 else b""
    return chunk_id + struct.pack("<I", len(payload)) + payload + padding


def _fmt(
    *,
    format_code: int = WAVE_FORMAT_PCM,
    channels: int = 1,
    sample_rate: int = 8000,
    bit_depth: int = 16,
    byte_rate: int | None = None,
    block_align: int | None = None,
) -> bytes:
    sample_bytes = (bit_depth + 7) // 8
    align = channels * sample_bytes if block_align is None else block_align
    rate = sample_rate * align if byte_rate is None else byte_rate
    return struct.pack(
        "<HHIIHH", format_code, channels, sample_rate, rate, align, bit_depth
    )


def _wav(*chunks: bytes, riff_size: int | None = None) -> bytes:
    body = b"WAVE" + b"".join(chunks)
    declared_size = len(body) if riff_size is None else riff_size
    return b"RIFF" + struct.pack("<I", declared_size) + body


def test_reads_hand_checked_pcm_and_float_metadata(subtests):
    for fmt, samples, expected in [
        (
            _fmt(channels=1, sample_rate=8000, bit_depth=16),
            b"\x00" * 8,
            (WAVE_FORMAT_PCM, 1, 8000, 16, 8, 4, 0.0005),
        ),
        (
            _fmt(channels=2, sample_rate=44100, bit_depth=24),
            b"\x00" * 12,
            (WAVE_FORMAT_PCM, 2, 44100, 24, 12, 2, 2 / 44100),
        ),
        (
            _fmt(
                format_code=WAVE_FORMAT_IEEE_FLOAT,
                channels=1,
                sample_rate=48000,
                bit_depth=32,
            ),
            b"\x00" * 8,
            (WAVE_FORMAT_IEEE_FLOAT, 1, 48000, 32, 8, 2, 2 / 48000),
        ),
    ]:
        with subtests.test(fmt=fmt, samples=samples, expected=expected):
            result = read_wav_metadata(
                _wav(_chunk(b"fmt ", fmt), _chunk(b"data", samples))
            )

            assert (
                result.format_code,
                result.channels,
                result.sample_rate_hz,
                result.bit_depth,
                result.data_byte_count,
                result.frame_count,
                result.duration_seconds,
            ) == expected


def test_skips_extra_chunks_and_their_odd_byte_padding() -> None:
    payload = _wav(
        _chunk(b"JUNK", b"abc"),
        _chunk(b"fmt ", _fmt()),
        _chunk(b"LIST", b"12345"),
        _chunk(b"data", b"\x00" * 4),
    )

    result = read_wav_metadata(payload)

    assert result.frame_count == 2
    assert result.data_byte_count == 4


def test_empty_data_chunk_has_zero_frames_and_duration() -> None:
    result = read_wav_metadata(_wav(_chunk(b"fmt ", _fmt()), _chunk(b"data", b"")))

    assert result.data_byte_count == 0
    assert result.frame_count == 0
    assert result.duration_seconds == 0.0


def test_parser_stops_at_data_header_without_reading_samples() -> None:
    samples = b"do-not-read-these-audio-samples"
    payload = _wav(_chunk(b"fmt ", _fmt(bit_depth=8)), _chunk(b"data", samples))
    data_start = payload.index(b"data") + 8

    class NonSeekableStream:
        def __init__(self) -> None:
            self.stream = io.BytesIO(payload)
            self.closed = False

        def seekable(self) -> bool:
            return False

        def read(self, size: int) -> bytes:
            return self.stream.read(size)

    stream = NonSeekableStream()
    result = read_wav_metadata(stream)

    assert result.data_byte_count == len(samples)
    assert stream.stream.tell() == data_start
    assert not stream.closed


def test_seekable_stream_is_restored_and_never_closed() -> None:
    wav = _wav(_chunk(b"fmt ", _fmt()), _chunk(b"data", b"\x00" * 4))
    stream = io.BytesIO(b"prefix" + wav)
    stream.seek(len(b"prefix"))

    result = read_wav_metadata(stream)

    assert result.frame_count == 2
    assert stream.tell() == len(b"prefix")
    assert not stream.closed


def test_malformed_or_unsupported_headers_fail_closed(subtests):
    for payload, category in [
        (b"RIFX\x00\x00\x00\x04WAVE", "wav_endianness_unsupported"),
        (b"not a wave!!", "wav_signature_invalid"),
        (b"RIFF\x03\x00\x00\x00WAVE", "wav_riff_size_invalid"),
        (
            b"RIFF\xff\xff\xff\xffWAVEJUNK\xff\xff\xff\xff",
            "wav_chunk_size_invalid",
        ),
        (_wav(_chunk(b"fmt ", b"\x00" * 15)), "wav_fmt_chunk_invalid"),
        (_wav(_chunk(b"JUNK", b"abc")), "wav_fmt_chunk_missing"),
        (_wav(_chunk(b"fmt ", _fmt())), "wav_data_chunk_missing"),
        (
            _wav(_chunk(b"data", b""), _chunk(b"fmt ", _fmt())),
            "wav_fmt_chunk_missing",
        ),
        (
            _wav(_chunk(b"fmt ", _fmt(format_code=6)), _chunk(b"data", b"")),
            "wav_format_unsupported",
        ),
        (
            _wav(
                _chunk(
                    b"fmt ",
                    _fmt(format_code=WAVE_FORMAT_IEEE_FLOAT, bit_depth=16),
                ),
                _chunk(b"data", b""),
            ),
            "wav_float_bit_depth_invalid",
        ),
        (
            _wav(
                _chunk(b"fmt ", _fmt(block_align=3)),
                _chunk(b"data", b""),
            ),
            "wav_format_consistency_invalid",
        ),
        (
            _wav(
                _chunk(b"fmt ", _fmt(byte_rate=1)),
                _chunk(b"data", b""),
            ),
            "wav_format_consistency_invalid",
        ),
        (
            _wav(_chunk(b"fmt ", _fmt()), _chunk(b"data", b"\x00")),
            "wav_data_size_invalid",
        ),
    ]:
        with subtests.test(payload=payload, category=category):
            with pytest.raises(WavMetadataError) as raised:
                read_wav_metadata(payload)

            assert raised.value.category == category
            assert str(raised.value) == category


def _subformat_guid(format_code: int) -> bytes:
    # KSDATAFORMAT_SUBTYPE_* GUIDs share this layout; only the first field
    # carries the WAVE format code. ``bytes_le`` is the on-disk byte order.
    return uuid.UUID(f"{format_code:08x}-0000-0010-8000-00aa00389b71").bytes_le


def _extensible_fmt(
    *,
    sub_format: bytes | None = None,
    sub_format_code: int = WAVE_FORMAT_PCM,
    channels: int = 2,
    sample_rate: int = 48000,
    container_bits: int = 24,
    valid_bits: int = 24,
    channel_mask: int = 0x3,
    cb_size: int = 22,
) -> bytes:
    guid = _subformat_guid(sub_format_code) if sub_format is None else sub_format
    base = _fmt(
        format_code=WAVE_FORMAT_EXTENSIBLE,
        channels=channels,
        sample_rate=sample_rate,
        bit_depth=container_bits,
    )
    return base + struct.pack("<HHI", cb_size, valid_bits, channel_mask) + guid


def test_reads_hand_checked_extensible_metadata(subtests) -> None:
    for fmt, samples, expected in [
        (
            # 24-bit stereo PCM: 6-byte frames, 4 frames at 48 kHz.
            _extensible_fmt(),
            b"\x00" * 24,
            (WAVE_FORMAT_PCM, 2, 48000, 24, 24, 4, 4 / 48000),
        ),
        (
            # 20 valid bits in a 24-bit container: frames use the container.
            _extensible_fmt(channels=1, sample_rate=8000, valid_bits=20),
            b"\x00" * 9,
            (WAVE_FORMAT_PCM, 1, 8000, 20, 9, 3, 3 / 8000),
        ),
        (
            # Zero valid bits falls back to the container size.
            _extensible_fmt(channels=1, sample_rate=8000, valid_bits=0),
            b"\x00" * 6,
            (WAVE_FORMAT_PCM, 1, 8000, 24, 6, 2, 2 / 8000),
        ),
        (
            _extensible_fmt(
                sub_format_code=WAVE_FORMAT_IEEE_FLOAT,
                channels=2,
                sample_rate=44100,
                container_bits=32,
                valid_bits=32,
            ),
            b"\x00" * 16,
            (WAVE_FORMAT_IEEE_FLOAT, 2, 44100, 32, 16, 2, 2 / 44100),
        ),
    ]:
        with subtests.test(expected=expected):
            result = read_wav_metadata(
                _wav(_chunk(b"fmt ", fmt), _chunk(b"data", samples))
            )

            assert (
                result.format_code,
                result.channels,
                result.sample_rate_hz,
                result.bit_depth,
                result.data_byte_count,
                result.frame_count,
                result.duration_seconds,
            ) == expected


def test_extensible_fmt_chunk_with_trailing_bytes_is_skipped() -> None:
    fmt = _extensible_fmt(channels=1, sample_rate=8000) + b"\x00\x00"
    result = read_wav_metadata(_wav(_chunk(b"fmt ", fmt), _chunk(b"data", b"\x00" * 6)))

    assert (result.format_code, result.bit_depth, result.frame_count) == (
        WAVE_FORMAT_PCM,
        24,
        2,
    )


def test_extensible_parser_stops_at_data_header_without_reading_samples() -> None:
    samples = b"do-not-read-these-audio-samples!"[:30]
    payload = _wav(
        _chunk(b"fmt ", _extensible_fmt(channels=1, sample_rate=8000)),
        _chunk(b"data", samples),
    )
    stream = io.BytesIO(payload)

    result = read_wav_metadata(stream)

    assert result.data_byte_count == len(samples)
    assert stream.tell() == 0


def test_malformed_or_unsupported_extensible_headers_fail_closed(subtests) -> None:
    unknown_guid = uuid.UUID("12345678-0000-0010-8000-00aa00389b71").bytes_le
    pcm_code_other_tail = _subformat_guid(WAVE_FORMAT_PCM)[:2] + b"\x11" * 14
    secret_mask = 0x5EC7E7
    for name, fmt, category in [
        (
            "30-byte fmt chunk",
            _extensible_fmt()[:30],
            "wav_extensible_chunk_invalid",
        ),
        (
            "base-only fmt chunk",
            _extensible_fmt()[:16],
            "wav_extensible_chunk_invalid",
        ),
        ("cbSize 0", _extensible_fmt(cb_size=0), "wav_extensible_chunk_invalid"),
        ("cbSize 24", _extensible_fmt(cb_size=24), "wav_extensible_chunk_invalid"),
        (
            "valid bits above container",
            _extensible_fmt(container_bits=16, valid_bits=24),
            "wav_extensible_chunk_invalid",
        ),
        (
            "unknown sub-format GUID",
            _extensible_fmt(sub_format=unknown_guid, channel_mask=secret_mask),
            "wav_extensible_subformat_unsupported",
        ),
        (
            "PCM code with a non-standard GUID tail",
            _extensible_fmt(sub_format=pcm_code_other_tail),
            "wav_extensible_subformat_unsupported",
        ),
        (
            "ADPCM sub-format",
            _extensible_fmt(sub_format_code=0x0002),
            "wav_extensible_subformat_unsupported",
        ),
        (
            "float sub-format with 24 valid bits",
            _extensible_fmt(
                sub_format_code=WAVE_FORMAT_IEEE_FLOAT,
                container_bits=32,
                valid_bits=24,
            ),
            "wav_float_bit_depth_invalid",
        ),
        (
            "zero channels",
            _extensible_fmt(channels=0),
            "wav_format_values_invalid",
        ),
    ]:
        with subtests.test(name=name):
            payload = _wav(_chunk(b"fmt ", fmt), _chunk(b"data", b""))
            with pytest.raises(WavMetadataError) as raised:
                read_wav_metadata(payload)

            assert raised.value.category == category
            assert str(raised.value) == category
            assert unknown_guid.hex() not in str(raised.value)
            assert f"{secret_mask:x}" not in str(raised.value).lower()


def test_extensible_consistency_is_checked_on_the_container_size() -> None:
    fmt = bytearray(_extensible_fmt(channels=2, container_bits=24, valid_bits=16))
    # Block align written for the 16 valid bits instead of the 24-bit container.
    struct.pack_into("<H", fmt, 12, 4)
    payload = _wav(_chunk(b"fmt ", bytes(fmt)), _chunk(b"data", b""))

    with pytest.raises(WavMetadataError, match="^wav_format_consistency_invalid$"):
        read_wav_metadata(payload)


def test_truncated_header_fails_closed() -> None:
    fmt_header = b"fmt " + struct.pack("<I", 16) + b"\x00" * 8
    payload = _wav(fmt_header, riff_size=4 + 8 + 16)

    with pytest.raises(WavMetadataError, match="wav_header_truncated"):
        read_wav_metadata(payload)


def test_configured_header_limit_is_enforced_before_an_oversized_read() -> None:
    payload = _wav(
        _chunk(b"JUNK", b"x" * 32),
        _chunk(b"fmt ", _fmt()),
        _chunk(b"data", b""),
    )

    with pytest.raises(WavMetadataError, match="wav_header_limit_exceeded"):
        read_wav_metadata(payload, max_header_bytes=20)


def test_stream_errors_are_value_free_and_do_not_close_the_stream() -> None:
    sentinel = "/private/patient-name.wav?token=secret"

    class BrokenStream:
        closed = False

        def seekable(self) -> bool:
            return False

        def read(self, size: int) -> bytes:
            raise OSError(sentinel)

    stream = BrokenStream()
    with pytest.raises(WavMetadataError) as raised:
        read_wav_metadata(stream)

    assert str(raised.value) == "wav_stream_read_error"
    assert sentinel not in str(raised.value)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    assert not stream.closed


def test_invalid_header_limits_are_rejected(subtests) -> None:
    for max_header_bytes in [0, -1, True, 1.5, None]:
        with subtests.test(max_header_bytes=max_header_bytes):
            with pytest.raises(ValueError, match="max_header_bytes"):
                read_wav_metadata(
                    b"RIFF\x04\x00\x00\x00WAVE",
                    max_header_bytes=max_header_bytes,
                )


def test_default_header_limit_is_bounded() -> None:
    assert DEFAULT_MAX_WAV_HEADER_BYTES == 64 * 1024


@pytest.mark.parametrize("name,payload", RF64_CASES, ids=[c[0] for c in RF64_CASES])
def test_rf64_rejection_category_is_stable(name, payload) -> None:
    assert len(payload) <= 128
    assert payload[:4] == b"RF64"
    with pytest.raises(WavMetadataError) as raised:
        read_wav_metadata(payload)
    assert raised.value.category == "wav_signature_invalid"
    assert str(raised.value) == "wav_signature_invalid"


@pytest.mark.parametrize("name,payload", RF64_CASES, ids=[c[0] for c in RF64_CASES])
@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 12])
def test_rf64_rejected_before_reading_any_ds64_chunk(name, payload, chunk_size) -> None:
    class HeaderOnlyStream:
        def __init__(self) -> None:
            self.stream = io.BytesIO(payload)
            self.requests: list[int] = []
            self.closed = False

        def seekable(self) -> bool:
            return False

        def read(self, size: int) -> bytes:
            assert 0 < size <= 12 - self.stream.tell()
            self.requests.append(size)
            return self.stream.read(min(size, chunk_size))

    stream = HeaderOnlyStream()
    with pytest.raises(WavMetadataError, match="^wav_signature_invalid$"):
        read_wav_metadata(stream)
    assert stream.stream.tell() == 12
    assert stream.requests[0] == 12
    assert not stream.closed


@pytest.mark.parametrize("name,payload", RF64_CASES, ids=[c[0] for c in RF64_CASES])
def test_rf64_failure_restores_seekable_stream(name, payload) -> None:
    stream = io.BytesIO(b"prefix" + payload)
    stream.seek(6)
    with pytest.raises(WavMetadataError, match="^wav_signature_invalid$"):
        read_wav_metadata(stream)
    assert stream.tell() == 6
    assert not stream.closed


@pytest.mark.integration
@pytest.mark.parametrize("name,payload", RF64_CASES, ids=[c[0] for c in RF64_CASES])
def test_rf64_real_file_end_to_end(tmp_path, name, payload) -> None:
    path = tmp_path / f"synthetic-{name}.wav"
    path.write_bytes(b"prefix" + payload)
    with path.open("rb") as stream:
        stream.seek(6)
        with pytest.raises(WavMetadataError, match="^wav_signature_invalid$"):
            read_wav_metadata(stream)
        assert stream.tell() == 6
        assert not stream.closed


def test_rf64_incomplete_envelope_retains_truncated_reason(subtests) -> None:
    for cut in range(12):
        with subtests.test(cut=cut):
            with pytest.raises(WavMetadataError, match="^wav_header_truncated$"):
                read_wav_metadata(RF64_CASES[0][1][:cut])


def test_rf64_header_limit_is_checked_before_signature(subtests) -> None:
    for limit in [1, 11]:
        with subtests.test(limit=limit):
            with pytest.raises(WavMetadataError, match="^wav_header_limit_exceeded$"):
                read_wav_metadata(RF64_CASES[0][1], max_header_bytes=limit)


@pytest.mark.integration
def test_stdlib_generated_riff_wave_still_works_end_to_end(tmp_path) -> None:
    path = tmp_path / "synthetic-empty.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(44100)
        writer.writeframes(b"")
    with wave.open(str(path), "rb") as reader:
        expected = (reader.getnchannels(), reader.getframerate(), reader.getnframes())
    with path.open("rb") as stream:
        result = read_wav_metadata(stream)
        assert stream.tell() == 0
    assert (result.channels, result.sample_rate_hz, result.frame_count) == expected
    assert result.data_byte_count == 0
    assert result.duration_seconds == 0.0

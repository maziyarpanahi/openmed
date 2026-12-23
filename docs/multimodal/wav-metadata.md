# WAV metadata reference

`openmed.multimodal.wav_metadata.read_wav_metadata` reads numeric metadata from
a PCM or IEEE-float RIFF/WAVE header without importing an audio decoder. Parsing
stops at the `data` chunk header: no sample bytes are read, decoded, returned or
checked for presence. [WAV metadata preflight](wav-preflight.md) gives the
task-level overview.

## API

```text
read_wav_metadata(
    source: bytes | BinaryIO,
    *,
    max_header_bytes: int = DEFAULT_MAX_WAV_HEADER_BYTES,
) -> WavMetadata
```

`source` is either the complete header as `bytes`, or a caller-owned binary
stream with a `read(size: int) -> bytes` method. `bytearray` and `memoryview`
are not accepted. A stream is read from its current position; see
[Streams and positions](#streams-and-positions).

`max_header_bytes` bounds every read and skip. It defaults to
`DEFAULT_MAX_WAV_HEADER_BYTES` (64 KiB, 65536 bytes) and must be a positive
`int`; `bool` is rejected. The budget is checked before data is read and before
the RIFF signature is inspected, so a budget below 12 bytes reports
`wav_header_limit_exceeded` rather than a signature error.

`WavMetadataError` is a `ValueError` with a stable `.category` string (and the
same string as its message) for malformed or unsupported headers. An invalid
`max_header_bytes` raises plain `ValueError`; a source that is neither `bytes`
nor has a callable `read` raises `TypeError`. Messages never include paths,
source bytes, stream details or exception chains.

## Returned fields

`WavMetadata` is a frozen dataclass. Every field is a number derived from the
header; no source bytes, path or textual header content is returned.

| Field | Type | Unit and meaning |
| --- | --- | --- |
| `format_code` | `int` | WAVE format code: `WAVE_FORMAT_PCM` (`1`) or `WAVE_FORMAT_IEEE_FLOAT` (`3`). |
| `channels` | `int` | Number of interleaved channels. |
| `sample_rate_hz` | `int` | Samples per second per channel, in hertz. |
| `bit_depth` | `int` | Bits per sample. |
| `data_byte_count` | `int` | Bytes declared by the `data` chunk header; the payload is not read. |
| `frame_count` | `int` | Sample frames: `data_byte_count // block_align`. |
| `duration_seconds` | `float` | `frame_count / sample_rate_hz`, in seconds. |

For a 16-bit stereo 44.1 kHz header that declares 16 data bytes, `block_align`
is `2 * 2 = 4`, `frame_count` is `4` and `duration_seconds` is `4 / 44100`.

```python
import io
import wave

from openmed.multimodal.wav_metadata import read_wav_metadata

buffer = io.BytesIO()
with wave.open(buffer, "wb") as writer:
    writer.setnchannels(2)
    writer.setsampwidth(2)
    writer.setframerate(44100)
    writer.writeframes(b"\x00" * 16)

metadata = read_wav_metadata(buffer.getvalue())
assert (metadata.channels, metadata.sample_rate_hz) == (2, 44100)
assert (metadata.data_byte_count, metadata.frame_count) == (16, 4)
```

## Supported formats

- Little-endian RIFF/WAVE only: a `RIFF` signature followed by a size and
  `WAVE`.
- `WAVE_FORMAT_PCM` (`1`) with a positive bit depth whose `block_align` and
  `byte_rate` fields are consistent.
- `WAVE_FORMAT_IEEE_FLOAT` (`3`) with a 32- or 64-bit bit depth.
- Unknown chunks are skipped, honouring odd-byte padding.
- Big-endian `RIFX`, `RF64`, compressed formats (including
  `WAVE_FORMAT_EXTENSIBLE`, `0xFFFE`) and every other format code fail closed.

## Streams and positions

For a binary stream, parsing starts at the current position and the stream is
never closed. When `seekable()` returns true and `tell()` returns a non-negative
`int`, the parser restores that position before returning or raising a parsing
error. A non-seekable stream is consumed up to the end of the `data` chunk
header.

`wav_stream_position_error` is raised when seekability cannot be established:
`seekable()` raises, or it reports true and `tell()` raises or returns a
negative or non-`int` position. `wav_stream_restore_error` is raised when
seeking back to the initial position fails. Short reads are supported: a
`read()` may return fewer bytes than requested, but an empty result before the
requested data is complete is `wav_header_truncated`.

```python
import io

from openmed.multimodal.wav_metadata import read_wav_metadata

wav = (
    b"RIFF\x28\x00\x00\x00WAVE"
    b"fmt \x10\x00\x00\x00\x01\x00\x01\x00\x40\x1f\x00\x00"
    b"\x80\x3e\x00\x00\x02\x00\x10\x00"
    b"data\x04\x00\x00\x00\x00\x00\x00\x00"
)
stream = io.BytesIO(b"prefix" + wav)
stream.seek(len(b"prefix"))

metadata = read_wav_metadata(stream)
assert metadata.frame_count == 2
assert stream.tell() == len(b"prefix")
```

## Refusal categories

`WavMetadataError.category` is one of the following stable strings. The parser
checks them in the order it reaches them, so a header with several problems
reports only the first one.

| Category | Trigger | What the caller can do |
| --- | --- | --- |
| `wav_header_truncated` | The source ends before a required read or skip completes: in the 12-byte RIFF header, a chunk header, the 16-byte `fmt ` payload, or a skipped chunk body. | Treat the file as incomplete and check that declared chunk sizes match the bytes present. |
| `wav_header_limit_exceeded` | The next read or skip would pass `max_header_bytes`; checked before signature inspection. | Raise `max_header_bytes`, or repair an oversized or over-declared header. |
| `wav_endianness_unsupported` | The first four bytes are `RIFX`, the big-endian RIFF variant. | Convert the file to little-endian RIFF/WAVE. |
| `wav_signature_invalid` | The 12-byte header is not `RIFF` + size + `WAVE`, for example `RF64`, a `RIFF` file whose form type is not `WAVE`, or a non-WAV file. | Confirm the input really is a little-endian RIFF/WAVE file. |
| `wav_riff_size_invalid` | The RIFF size field is less than 4. | The file is malformed; re-export it. |
| `wav_chunk_size_invalid` | Fewer than 8 bytes remain inside the declared RIFF size for a chunk header, or a chunk's padded size extends past the declared RIFF end. | Re-export the file instead of hand-editing size fields. |
| `wav_fmt_chunk_duplicate` | A second `fmt ` chunk appears. | Keep exactly one `fmt ` chunk. |
| `wav_fmt_chunk_invalid` | The `fmt ` chunk is shorter than 16 bytes. | Re-export with a standard 16-byte PCM or IEEE-float `fmt ` chunk. |
| `wav_fmt_chunk_missing` | A `data` chunk appears before any `fmt ` chunk, or the RIFF ends without a `fmt ` chunk. | Put the `fmt ` chunk before `data`. |
| `wav_data_chunk_missing` | The RIFF ends after a `fmt ` chunk with no `data` chunk. | Ensure the file contains a `data` chunk. |
| `wav_format_unsupported` | The format code is not `1` (PCM) or `3` (IEEE float), such as compressed or extensible formats. | Decode the audio to plain PCM first, or use a full decoder. |
| `wav_format_values_invalid` | `channels`, `sample_rate`, `block_align` or `bit_depth` is zero. | Re-export; these fields must be positive. |
| `wav_float_bit_depth_invalid` | IEEE-float format with a bit depth other than 32 or 64. | Export float samples at 32 or 64 bits. |
| `wav_format_consistency_invalid` | `block_align` is not `channels * ceil(bit_depth / 8)`, `byte_rate` is not `sample_rate * block_align`, or the computed values overflow the 16- or 32-bit header fields. | Re-export with consistent `fmt ` fields. |
| `wav_data_size_invalid` | The declared `data` size is not a multiple of `block_align`. | Re-export; the data chunk must contain whole frames. |
| `wav_stream_contract_error` | The stream's `read()` returns a non-`bytes` value (including `bytearray`) or more bytes than requested. | Return `bytes` of at most the requested length from `read()`. |
| `wav_stream_read_error` | The stream's `read()` raises. | Check the stream; the original exception is deliberately dropped and not reported. |
| `wav_stream_position_error` | Seekability cannot be established: `seekable()` raises, or it reports true and `tell()` raises or returns a negative or non-`int` position. | Provide a stream with a valid position, or a non-seekable wrapper. |
| `wav_stream_restore_error` | Parsing finished or failed, but seeking back to the initial position raises. | Use a stream whose `seek()` works, or pass `bytes`. |

For example, the header limit is checked before the RIFF signature:

```python
from openmed.multimodal.wav_metadata import WavMetadataError, read_wav_metadata

try:
    read_wav_metadata(b"RIFF\x04\x00\x00\x00WAVE", max_header_bytes=8)
except WavMetadataError as error:
    assert error.category == "wav_header_limit_exceeded"
```

## RF64 refusal

RF64 is outside the accepted signature set. An RF64 envelope is rejected after
its 12-byte header, before any `ds64` chunk header or content is consumed, with
`wav_signature_invalid`. That category means the signature is not RIFF/WAVE; it
does not assert that every RF64 file is malformed.

```python
from openmed.multimodal.wav_metadata import WavMetadataError, read_wav_metadata

synthetic_rf64 = b"RF64\xff\xff\xff\xffWAVE"
try:
    read_wav_metadata(synthetic_rf64)
except WavMetadataError as error:
    assert error.category == "wav_signature_invalid"
```

`tests/fixtures/multimodal/rf64.py` defines five deterministic, tiny cases:
missing `ds64`, truncated `ds64`, valid-looking size metadata, duplicate `ds64`,
and an oversized declared `ds64` chunk. Each is at most 128 bytes, even where a
length field describes gigabytes. They contain structural numeric headers only:
no audio samples, descriptive metadata, patient information or real source
names. These are refusal fixtures, not an RF64 conformance suite or decoding
examples.

## Limits

This parser does not decode samples, check that the declared sample bytes are
present, assess audio quality, resample, or replace a full WAV decoder. Header
fields are numeric, but waveform samples remain sensitive data.

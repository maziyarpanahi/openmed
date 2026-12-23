# WAV metadata

`openmed.multimodal.wav_metadata.read_wav_metadata` reads bounded RIFF/WAVE
metadata without decoding or retaining audio samples. It returns a
`WavMetadata` value, or raises `WavMetadataError` whose `category` is one of the
stable strings in [Refusal categories](#refusal-categories).

```python
import struct

from openmed.multimodal.wav_metadata import read_wav_metadata

fmt = struct.pack("<HHIIHH", 1, 1, 8000, 16000, 2, 16)
body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
body += b"data" + struct.pack("<I", 4) + b"\x00" * 4

metadata = read_wav_metadata(b"RIFF" + struct.pack("<I", len(body)) + body)

assert metadata.format_code == 1
assert metadata.channels == 1
assert metadata.sample_rate_hz == 8000
assert metadata.frame_count == 2
assert metadata.duration_seconds == 2 / 8000
```

## API contract

`read_wav_metadata(source, *, max_header_bytes=DEFAULT_MAX_WAV_HEADER_BYTES)`

### Accepted inputs

| Input | Accepted form | Behaviour |
| --- | --- | --- |
| `source` | `bytes` | Parsed as an in-memory RIFF/WAVE header. No stream state is involved. |
| `source` | Binary stream | Any object whose `read(size)` is callable and returns `bytes`. Reads start at the current position. |
| `max_header_bytes` | Positive `int` | Keyword-only header budget. Defaults to `DEFAULT_MAX_WAV_HEADER_BYTES`, which is 65536 bytes (64 KiB). |

A `source` that is neither `bytes` nor a binary stream raises `TypeError`.
`max_header_bytes` that is not a positive integer raises `ValueError`; booleans
and floats are rejected even though they compare like integers. These are caller
errors, not `WavMetadataError` categories.

### Header budget

The budget counts every byte consumed from the source: the 12-byte RIFF header,
chunk headers, and skipped chunk payloads including odd-byte padding. It is
checked before each read or skip, so a request that would cross the budget
raises `wav_header_limit_exceeded` even when the source is shorter and would
otherwise raise `wav_header_truncated`. Parsing stops at the `data` chunk
header, so declared sample bytes are never counted or read.

### Stream position

Streams are read from their current position. A seekable stream is restored to
that position before a result is returned and before a failure is propagated. A
non-seekable stream stays consumed through the last header byte the parser read;
on success that is the first byte after the `data` chunk header. Caller-owned
streams are never closed. When `seekable()` is absent the stream is treated as
non-seekable.

```python
import io
import struct

from openmed.multimodal.wav_metadata import read_wav_metadata

fmt = struct.pack("<HHIIHH", 1, 1, 8000, 16000, 2, 16)
body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data\x00\x00\x00\x00"
stream = io.BytesIO(b"prefix" + b"RIFF" + struct.pack("<I", len(body)) + body)
stream.seek(6)

read_wav_metadata(stream)

assert stream.tell() == 6
assert not stream.closed
```

A stream that reports itself seekable but cannot report a valid position raises
`wav_stream_position_error`. A failure while restoring the position raises
`wav_stream_restore_error`.

### Supported formats

Only little-endian RIFF/WAVE is accepted. `RIFX` (big-endian RIFF) is refused,
as is any other container signature. The `fmt ` chunk must be at least 16 bytes;
extra `fmt ` bytes are skipped. Supported format tags are PCM (`WAVE_FORMAT_PCM`,
`0x0001`) and IEEE float (`WAVE_FORMAT_IEEE_FLOAT`, `0x0003`, 32 or 64 bits).
Unknown chunks are skipped with RIFF word alignment. An empty `data` chunk is
valid and yields zero frames and a `0.0` duration. Declared chunk sizes and the
`fmt ` field consistency are validated, but the declared sample bytes are not
checked for presence and are never decoded.

## Returned fields

| Field | Type | Unit |
| --- | --- | --- |
| `format_code` | `int` | RIFF format tag (`1` PCM, `3` IEEE float) |
| `channels` | `int` | Channels per frame |
| `sample_rate_hz` | `int` | Hertz (frames per second) |
| `bit_depth` | `int` | Bits per sample |
| `data_byte_count` | `int` | Bytes (declared `data` chunk size) |
| `frame_count` | `int` | Frames (`data_byte_count` divided by the `fmt ` block alignment) |
| `duration_seconds` | `float` | Seconds (`frame_count` divided by `sample_rate_hz`) |

## Refusal categories

`WavMetadataError` messages are exactly the category string. No path, source
bytes, stream error text, or chained exception is exposed.

| Category | Trigger | Caller action |
| --- | --- | --- |
| `wav_header_truncated` | The source ends in the middle of the RIFF header, a chunk header, a `fmt ` payload, or a skipped chunk body. | Reject the input as incomplete, or retry with a complete source. |
| `wav_header_limit_exceeded` | The next read or skip would exceed `max_header_bytes`; checked before signature inspection and before a short read is detected. | Reject the input, or pass a larger `max_header_bytes` when the header is legitimately larger. |
| `wav_endianness_unsupported` | The first four bytes are `RIFX`, the big-endian RIFF form. | Reject the input, or convert it to little-endian RIFF/WAVE first. |
| `wav_signature_invalid` | The first four bytes are not `RIFF`, bytes 8-11 are not `WAVE`, or the envelope is RF64. | Reject non-RIFF/WAVE input; RF64 is not supported (see below). |
| `wav_riff_size_invalid` | The RIFF size field is smaller than 4, so the declared body cannot hold the `WAVE` tag. | Treat the header as malformed and reject it. |
| `wav_chunk_size_invalid` | Fewer than 8 bytes remain before the declared RIFF end, or a chunk's padded size runs past it. | Treat the header as malformed; reject it or repair the RIFF and chunk sizes. |
| `wav_fmt_chunk_duplicate` | A second `fmt ` chunk appears. | Reject the input; keep exactly one `fmt ` chunk. |
| `wav_fmt_chunk_invalid` | The `fmt ` chunk is shorter than 16 bytes. | Reject the input; a minimal PCM `fmt ` chunk is 16 bytes. |
| `wav_fmt_chunk_missing` | A `data` chunk appears before any `fmt ` chunk, or the RIFF body ends without a `fmt ` chunk. | Reject the input; place one valid `fmt ` chunk before `data`. |
| `wav_data_chunk_missing` | A `fmt ` chunk was parsed but no `data` chunk appears before the RIFF end. | Reject metadata-only input that has no `data` chunk, or add one. |
| `wav_format_unsupported` | The format tag is neither PCM (`0x0001`) nor IEEE float (`0x0003`). | Reject the input, or convert it to PCM or IEEE float. |
| `wav_format_values_invalid` | `channels`, `sample_rate`, `block_align`, or `bit_depth` is zero. | Reject the input; supply nonzero values in `fmt `. |
| `wav_float_bit_depth_invalid` | IEEE-float audio has a bit depth other than 32 or 64. | Reject the input, or convert it to 32-bit or 64-bit float. |
| `wav_format_consistency_invalid` | `block_align` is not `channels` times the sample size, `byte_rate` is not `sample_rate` times `block_align`, or the expected values overflow their 16-bit or 32-bit fields. | Recompute both fields from the other `fmt ` values; reject if they still overflow. |
| `wav_data_size_invalid` | The `data` chunk size is not a multiple of `block_align`, so it does not contain whole frames. | Reject the input, or trim the `data` size to a whole number of frames. |
| `wav_stream_contract_error` | `read(size)` returns a value that is not `bytes`, or returns more than `size` bytes. | Fix the stream's `read` to honour the binary file contract. |
| `wav_stream_read_error` | `read(size)` raises an exception. | Handle the underlying I/O failure; the exception is suppressed rather than chained. |
| `wav_stream_position_error` | The stream reports `seekable()` true but `tell()` raises or returns a non-integer or negative position. | Return a non-negative integer from `tell()`, or report the stream as non-seekable. |
| `wav_stream_restore_error` | `seek(initial_position)` raises while restoring the stream after reading. | Make `seek()` reliable for the reported position, or pass a non-seekable wrapper. |

### RF64 envelopes

RF64 is not supported. An RF64 envelope is rejected after its 12-byte header is
read and before any `ds64` chunk header or payload is consumed; the category is
`wav_signature_invalid`. That category means the input is outside the accepted
RIFF/WAVE signature set. It does not assert that every RF64 file is malformed.
Keep this observable category stable unless a deliberate API change is made.

`tests/fixtures/multimodal/rf64.py` defines five deterministic, tiny cases:
missing `ds64`, truncated `ds64`, valid-looking size metadata, duplicate `ds64`,
and an oversized declared `ds64` chunk. Each is at most 128 bytes, even where a
length field describes gigabytes. They contain structural numeric headers only:
no audio samples, descriptive metadata, patient information, or real source
names. These are refusal fixtures, not an RF64 conformance suite or decoding
examples.

No sample bytes are read from any input, RF64 included: parsing stops at the
`data` chunk header. A source shorter than the 12-byte envelope reports
`wav_header_truncated`; a header budget below the envelope size reports
`wav_header_limit_exceeded` before signature inspection.

## Tests

```bash
uv run --frozen --extra dev pytest tests/unit/test_wav_metadata_docs.py tests/unit/multimodal/test_wav_metadata.py -q
```

See [WAV metadata preflight](wav-preflight.md) for the preflight entry point.

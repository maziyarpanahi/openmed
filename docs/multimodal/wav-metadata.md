# WAV metadata preflight and RF64 refusal

The existing `read_wav_metadata` helper reads bounded RIFF/WAVE metadata for
PCM or IEEE-float data, including `WAVE_FORMAT_EXTENSIBLE` headers that wrap
either of them. This contribution adds regression fixtures; it does
**not** add RF64 support or change the runtime parser.

```python
from openmed.multimodal.wav_metadata import WavMetadataError, read_wav_metadata

synthetic_rf64 = b"RF64\xff\xff\xff\xffWAVE"
try:
    read_wav_metadata(synthetic_rf64)
except WavMetadataError as error:
    assert error.category == "wav_signature_invalid"
```

## WAVE_FORMAT_EXTENSIBLE headers

Many recorders write a `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`) `fmt ` chunk for
24-bit or multichannel audio even when the samples are plain PCM. The reader
accepts such a header when its sub-format is one of the two standard
`KSDATAFORMAT_SUBTYPE` GUIDs for PCM (`0x0001`) or IEEE float (`0x0003`):

- `format_code` reports the sub-format (`1` or `3`), never `0xFFFE`.
- `bit_depth` reports the valid bits per sample when that field is nonzero,
  and the container size otherwise. Block-align, byte-rate and frame counts are
  still checked and computed on the container size.
- The channel mask is read but not reported.

```python
from openmed.multimodal.wav_metadata import read_wav_metadata

with open("recording.wav", "rb") as stream:
    metadata = read_wav_metadata(stream)
assert metadata.format_code in (1, 3)
```

Two value-free categories cover the extension. Neither error carries the GUID
or the channel mask.

| Category | Raised when |
| --- | --- |
| `wav_extensible_chunk_invalid` | the `fmt ` chunk is shorter than 40 bytes, `cbSize` is not 22, or the valid bits exceed the container size |
| `wav_extensible_subformat_unsupported` | the sub-format GUID is anything other than the standard PCM or IEEE-float GUID |

An IEEE-float sub-format whose valid bits are not 32 or 64 keeps the existing
`wav_float_bit_depth_invalid` category. RF64, compressed sub-formats and sample
decoding remain out of scope.

## Unsupported RF64 boundary

An RF64 envelope is rejected after reading its 12-byte header, before any `ds64`
chunk header or content is consumed. The current category is
`wav_signature_invalid`. Here that means RF64 is outside the accepted RIFF/WAVE
signature set; it does not assert that every RF64 file is malformed. Keep this
observable category stable unless a deliberate API change is made later.

`tests/fixtures/multimodal/rf64.py` defines five deterministic, tiny cases:
missing `ds64`, truncated `ds64`, valid-looking size metadata, duplicate `ds64`,
and an oversized declared `ds64` chunk. Each is at most 128 bytes, even where a
length field describes gigabytes. They contain structural numeric headers only,
no audio samples, descriptive metadata, patient information or real source names.
These are refusal fixtures, not an RF64 conformance suite or decoding examples.

A source shorter than the required envelope produces `wav_header_truncated`.
A header budget too small for the envelope produces `wav_header_limit_exceeded`
before signature inspection. Tests pin those existing precedence rules as well.
Short-read streams are supported; successful restoration preserves nonzero
initial positions on seekable streams. Caller-owned streams are never closed.

## Verification

```bash
uv run --frozen --extra dev pytest tests/unit/multimodal/test_wav_metadata.py -q
```

The added cases exercise byte input, real temporary files, short-read/nonseekable
streams, read boundaries and seek restoration. An empty RIFF/WAVE file written
by Python's standard-library `wave` writer remains a successful control. Existing
RIFF/WAVE tests are retained, unmodified except for added imports and new tests.
No external decoders, model weights, credentials or network calls are needed.

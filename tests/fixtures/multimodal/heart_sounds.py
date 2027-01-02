"""Synthetic heart-sound-like WAV clips with S1 and S2 onset truth.

Each beat is two damped low-frequency bursts, labelled S1 and S2, placed on a
timing grid that is fixed before any audio is rendered, so the onset truth is
exact by construction. The clips are test signals only: they are not recordings,
do not model a real heart and make no claim about any condition. Only the
standard library is used and nothing is written to disk.

Conventions:

* Onsets are zero-based sample indices of the first sample of a burst. They are
  rounded from exact beat times, so rounding never accumulates across beats and
  any spacing is within one sample of the requested one.
* A burst is rendered, and listed in the truth, only if all of it fits in the
  clip. A clip can therefore end with an S1 that has no S2.
* Noise and clipping change the samples but never the truth.
"""

from __future__ import annotations

import io
import math
import random
import wave
from array import array
from dataclasses import dataclass

LEAD_IN_S = 0.1  # silence before the first S1
# Burst shapes: frequency (Hz), length (s), decay time (s), relative level.
S1_BURST = (50.0, 0.08, 0.020, 1.0)
S2_BURST = (70.0, 0.06, 0.015, 0.7)


class HeartSoundFixtureError(ValueError):
    """Raised for parameters that cannot produce a well-defined clip."""


@dataclass(frozen=True)
class HeartSoundTruth:
    """Onset sample indices, in time order."""

    s1_onsets: tuple[int, ...]
    s2_onsets: tuple[int, ...]


@dataclass(frozen=True)
class HeartSoundFixture:
    """Mono 16-bit PCM WAV bytes and their timing truth."""

    wav_bytes: bytes
    truth: HeartSoundTruth


def synthetic_heart_sounds(
    *,
    heart_rate_bpm: float = 60.0,
    sample_rate_hz: int = 4000,
    duration_s: float = 5.0,
    systole_fraction: float = 0.35,
    amplitude: float = 0.6,
    noise_sd: float = 0.0,
    clip_level: float = 1.0,
    seed: int = 0,
) -> HeartSoundFixture:
    """Render one clip; the same arguments always give identical bytes.

    ``systole_fraction`` is the S1-to-S2 interval as a fraction of the beat
    period. ``amplitude``, ``noise_sd`` (Gaussian) and ``clip_level`` are
    fractions of full scale; samples are limited to ``+/- clip_level`` after
    noise is added. ``seed`` drives the noise only.
    """
    if type(sample_rate_hz) is not int or not 1000 <= sample_rate_hz <= 48000:
        raise HeartSoundFixtureError("heart_fixture_invalid_sample_rate")
    if type(seed) is not int:
        raise HeartSoundFixtureError("heart_fixture_invalid_seed")
    if not 30 <= heart_rate_bpm <= 220 or not 0 < systole_fraction < 1:
        raise HeartSoundFixtureError("heart_fixture_invalid_timing")
    if not 0.5 <= duration_s <= 60:
        raise HeartSoundFixtureError("heart_fixture_invalid_duration")
    if not (0 < amplitude <= 1 and 0 <= noise_sd <= 1 and 0 < clip_level <= 1):
        raise HeartSoundFixtureError("heart_fixture_invalid_level")
    period = 60.0 / heart_rate_bpm
    systole = systole_fraction * period
    if systole < S1_BURST[1] or period - systole < S2_BURST[1]:
        raise HeartSoundFixtureError("heart_fixture_overlapping_sounds")

    signal = [0.0] * round(duration_s * sample_rate_hz)
    s1_onsets = _add_bursts(signal, LEAD_IN_S, period, S1_BURST, sample_rate_hz)
    s2_onsets = _add_bursts(
        signal, LEAD_IN_S + systole, period, S2_BURST, sample_rate_hz
    )
    rng = random.Random(seed)
    pcm = array("h")  # wave expects native byte order and writes little-endian
    for value in signal:
        value *= amplitude
        if noise_sd:
            value += rng.gauss(0.0, noise_sd)
        pcm.append(round(32767 * max(-clip_level, min(clip_level, value))))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate_hz)
        writer.writeframes(pcm.tobytes())
    return HeartSoundFixture(buffer.getvalue(), HeartSoundTruth(s1_onsets, s2_onsets))


def _add_bursts(
    signal: list[float],
    first_s: float,
    period: float,
    burst: tuple[float, float, float, float],
    rate: int,
) -> tuple[int, ...]:
    """Add one burst per beat to ``signal`` and return the onset indices."""
    frequency, length_s, decay_s, level = burst
    length = round(length_s * rate)
    onsets: list[int] = []
    while (onset := round((first_s + len(onsets) * period) * rate)) + length <= len(
        signal
    ):
        for index in range(length):
            # Start one step into the sine so the onset sample itself is nonzero.
            t = (index + 1) / rate
            signal[onset + index] += (
                level * math.exp(-t / decay_s) * math.sin(2 * math.pi * frequency * t)
            )
        onsets.append(onset)
    return tuple(onsets)

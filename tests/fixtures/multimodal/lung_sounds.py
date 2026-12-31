"""Synthetic breath-cycle audio with wheeze, crackle and contact-noise truth.

Each breath cycle is band-limited noise shaped by an inspiration and an
expiration envelope. Wheezes, crackles and contact-noise bursts can be added on
top, and every added event is listed in the truth. The clips are test signals
only: they are not recordings and make no claim to resemble any condition. Only
the standard library is used and nothing is written to disk.

Conventions:

* Truth intervals are half-open sample ranges: ``start`` is the first sample of
  a cycle or event and ``end`` is one past its last sample.
* Each cycle is divided into equal slots, one per event of a kind, and every
  event keeps ``GUARD_S`` clear on both sides of its slot. Events of one kind
  are therefore sorted, never overlap and stay inside their cycle. Events of
  different kinds may overlap.
* The breath noise and each kind of event draw from their own seeded stream, so
  adding events of one kind never moves the others.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

INSPIRATION_FRACTION = 0.4
GUARD_S = 0.05  # event-free margin on both sides of an event, within its kind
WHEEZE_S = (0.10, 0.40)  # shortest and longest event, in seconds
CRACKLE_S = (0.005, 0.015)
CONTACT_NOISE_S = (0.03, 0.12)
WHEEZE_HZ = (100.0, 1000.0)
CRACKLE_HZ = (200.0, 1500.0)
# Peak level of each layer; they sum to 1, so the mix can never clip.
_BREATH, _WHEEZE, _CRACKLE, _CONTACT = 0.35, 0.25, 0.20, 0.20


class LungSoundFixtureError(ValueError):
    """Raised for parameters that cannot produce a well-defined clip."""


@dataclass(frozen=True)
class BreathCycle:
    """One breath; expiration runs from ``expiration_start`` to ``end``."""

    start: int
    expiration_start: int
    end: int


@dataclass(frozen=True)
class LungSoundEvent:
    """One added event; ``frequency_hz`` is ``None`` for contact noise."""

    kind: str
    start: int
    end: int
    frequency_hz: float | None = None


@dataclass(frozen=True)
class LungSoundTruth:
    """Cycle boundaries and added events, each in time order."""

    cycles: tuple[BreathCycle, ...]
    wheezes: tuple[LungSoundEvent, ...]
    crackles: tuple[LungSoundEvent, ...]
    contact_noises: tuple[LungSoundEvent, ...]


@dataclass(frozen=True)
class LungSoundFixture:
    """Mono float samples in ``[-1, 1]`` and their truth."""

    sample_rate_hz: int
    samples: tuple[float, ...]
    truth: LungSoundTruth


def synthetic_lung_sounds(
    *,
    sample_rate_hz: int = 4000,
    cycle_count: int = 3,
    cycle_s: float = 3.0,
    wheezes_per_cycle: int = 0,
    crackles_per_cycle: int = 0,
    contact_noises_per_cycle: int = 0,
    amplitude: float = 0.8,
    seed: int = 0,
) -> LungSoundFixture:
    """Generate one clip; the same arguments always give identical output.

    ``amplitude`` scales the whole mix and bounds every sample.
    """
    counts = (wheezes_per_cycle, crackles_per_cycle, contact_noises_per_cycle)
    if type(sample_rate_hz) is not int or not 4000 <= sample_rate_hz <= 48000:
        raise LungSoundFixtureError("lung_fixture_invalid_sample_rate")
    if type(seed) is not int:
        raise LungSoundFixtureError("lung_fixture_invalid_seed")
    if type(cycle_count) is not int or not 1 <= cycle_count <= 20:
        raise LungSoundFixtureError("lung_fixture_invalid_cycles")
    if not 1 <= cycle_s <= 10:
        raise LungSoundFixtureError("lung_fixture_invalid_cycles")
    if any(type(count) is not int or count < 0 for count in counts):
        raise LungSoundFixtureError("lung_fixture_invalid_event_count")
    if not 0 < amplitude <= 1:
        raise LungSoundFixtureError("lung_fixture_invalid_amplitude")

    rate = sample_rate_hz
    length = round(cycle_s * rate)
    cycles = tuple(
        BreathCycle(start, start + round(INSPIRATION_FRACTION * length), start + length)
        for start in range(0, cycle_count * length, length)
    )
    mix = _breath_noise(cycles, rate, random.Random(f"{seed}:breath"))

    def add(kind, count, duration_s, band_hz, level, render):
        rng = random.Random(f"{seed}:{kind}")
        events = _place(kind, count, duration_s, band_hz, cycles, rate, rng)
        for event in events:
            for index in range(event.start, event.end):
                mix[index] += level * render(event, index - event.start, rng)
        return events

    def wheeze(event, offset, _rng):
        # A steady tone with 10 ms fades, so it starts and stops without a click.
        edge = min(offset + 1, event.end - event.start - offset) / (0.01 * rate)
        return min(1.0, edge) * _sine(event.frequency_hz, offset, rate)

    def crackle(event, offset, _rng):
        decay = math.exp(-5.0 * offset / (event.end - event.start))
        return decay * _sine(event.frequency_hz, offset, rate)

    def contact(event, offset, rng):
        envelope = math.sin(math.pi * (offset + 1) / (event.end - event.start + 1))
        return envelope * rng.uniform(-1.0, 1.0)

    truth = LungSoundTruth(
        cycles=cycles,
        wheezes=add("wheeze", counts[0], WHEEZE_S, WHEEZE_HZ, _WHEEZE, wheeze),
        crackles=add("crackle", counts[1], CRACKLE_S, CRACKLE_HZ, _CRACKLE, crackle),
        contact_noises=add(
            "contact_noise", counts[2], CONTACT_NOISE_S, None, _CONTACT, contact
        ),
    )
    samples = tuple(round(amplitude * value, 6) for value in mix)
    return LungSoundFixture(rate, samples, truth)


def _sine(frequency, offset, rate):
    # Start one step in, so the first sample of an event is not silent.
    return math.sin(2 * math.pi * frequency * (offset + 1) / rate)


def _breath_noise(cycles, rate, rng):
    """Return band-passed noise (about 150-600 Hz) under the breath envelope."""
    # Second-order band-pass filter (bilinear transform) centred on 300 Hz.
    omega = 2 * math.pi * 300.0 / rate
    alpha = math.sin(omega) / (2 * 0.67)
    gain, a1, a2 = (
        value / (1 + alpha) for value in (alpha, -2 * math.cos(omega), 1 - alpha)
    )
    x1 = x2 = y1 = y2 = 0.0
    noise = []
    for _ in range(cycles[-1].end):
        x = rng.gauss(0.0, 1.0)
        y = gain * (x - x2) - a1 * y1 - a2 * y2
        x1, x2, y1, y2 = x, x1, y, y1
        noise.append(y)
    scale = _BREATH / max(map(abs, noise))
    for cycle in cycles:
        for start, end, level in (
            (cycle.start, cycle.expiration_start, 1.0),
            (cycle.expiration_start, cycle.end, 0.6),
        ):
            for index in range(start, end):
                phase = (index - start) / (end - start)
                noise[index] *= scale * level * math.sin(math.pi * phase)
    return noise


def _place(kind, count, duration_s, band_hz, cycles, rate, rng):
    """Place ``count`` events per cycle, one per equal slot, inside the guards."""
    guard = math.ceil(GUARD_S * rate)
    shortest = math.ceil(duration_s[0] * rate)
    events = []
    for cycle in cycles:
        span = cycle.end - cycle.start
        for slot in range(count):
            first = cycle.start + span * slot // count + guard
            last = cycle.start + span * (slot + 1) // count - guard
            longest = min(math.floor(duration_s[1] * rate), last - first)
            if longest < shortest:
                raise LungSoundFixtureError("lung_fixture_events_do_not_fit")
            size = rng.randint(shortest, longest)
            start = rng.randint(first, last - size)
            frequency = round(rng.uniform(*band_hz), 3) if band_hz else None
            events.append(LungSoundEvent(kind, start, start + size, frequency))
    return tuple(events)

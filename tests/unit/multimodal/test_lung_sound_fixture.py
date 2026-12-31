"""Determinism, truth and energy checks for the lung-sound fixture (#6024)."""

from __future__ import annotations

import ast
import builtins
import dataclasses
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

from tests.fixtures.multimodal import lung_sounds
from tests.fixtures.multimodal.lung_sounds import (
    GUARD_S,
    LungSoundFixtureError,
    synthetic_lung_sounds,
)

EVENTS = {
    "wheezes_per_cycle": 2,
    "crackles_per_cycle": 5,
    "contact_noises_per_cycle": 1,
}


def _tone_power(samples, start, end, frequency_hz, rate):
    """Mean power of ``samples[start:end]`` at one frequency."""
    step = 2 * math.pi * frequency_hz / rate
    real = sum(samples[i] * math.cos(step * i) for i in range(start, end))
    imag = sum(samples[i] * math.sin(step * i) for i in range(start, end))
    return (real**2 + imag**2) / (end - start) ** 2


def test_same_arguments_give_identical_samples_and_truth():
    assert synthetic_lung_sounds(**EVENTS) == synthetic_lung_sounds(**EVENTS)
    other = synthetic_lung_sounds(**EVENTS, seed=1)
    assert other.samples != synthetic_lung_sounds(**EVENTS).samples
    assert other.truth.wheezes != synthetic_lung_sounds(**EVENTS).truth.wheezes


def test_output_matches_pinned_digest():
    # Any change to the generated output must be a deliberate update of this pin.
    payload = json.dumps(
        dataclasses.asdict(synthetic_lung_sounds(**EVENTS)), sort_keys=True
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    assert digest == "b90af60abb1406d353ca1171a6e82bdd2e317eb9d76f25befa6834c1b6f99dd6"


@pytest.mark.parametrize("sample_rate_hz", [4000, 11025])
@pytest.mark.parametrize("seed", range(5))
def test_truth_is_sorted_bounded_and_inside_its_cycle(sample_rate_hz, seed):
    fixture = synthetic_lung_sounds(
        sample_rate_hz=sample_rate_hz, cycle_count=2, cycle_s=2.5, seed=seed, **EVENTS
    )
    truth = fixture.truth
    length = round(2.5 * sample_rate_hz)
    assert [(c.start, c.end) for c in truth.cycles] == [
        (0, length),
        (length, 2 * length),
    ]
    assert all(c.start < c.expiration_start < c.end for c in truth.cycles)
    assert len(fixture.samples) == 2 * length
    assert all(-0.8 <= value <= 0.8 for value in fixture.samples)
    for kind, events, per_cycle in (
        ("wheeze", truth.wheezes, 2),
        ("crackle", truth.crackles, 5),
        ("contact_noise", truth.contact_noises, 1),
    ):
        assert len(events) == 2 * per_cycle
        assert all(event.kind == kind for event in events)
        assert all(a.end <= b.start for a, b in zip(events, events[1:]))
        for index, event in enumerate(events):
            cycle = truth.cycles[index // per_cycle]
            assert cycle.start <= event.start < event.end <= cycle.end
    for event in truth.wheezes:
        assert event.end - event.start >= 0.1 * sample_rate_hz
        assert 100 <= event.frequency_hz <= 1000
    assert all(e.end - e.start < 0.02 * sample_rate_hz for e in truth.crackles)


def test_clip_without_events_has_empty_lists_and_only_breath():
    fixture = synthetic_lung_sounds()
    truth = fixture.truth
    assert (truth.wheezes, truth.crackles, truth.contact_noises) == ((), (), ())
    assert len(truth.cycles) == 3
    assert any(fixture.samples)


@pytest.mark.parametrize("seed", range(10))
def test_wheeze_energy_exceeds_the_energy_just_outside(seed):
    fixture = synthetic_lung_sounds(cycle_count=2, wheezes_per_cycle=3, seed=seed)
    breath = synthetic_lung_sounds(cycle_count=2, seed=seed)
    rate, samples = fixture.sample_rate_hz, fixture.samples
    guard = math.ceil(GUARD_S * rate)
    for event in fixture.truth.wheezes:
        tone = event.frequency_hz
        inside = _tone_power(samples, event.start, event.end, tone, rate)
        before = _tone_power(samples, event.start - guard, event.start, tone, rate)
        after = _tone_power(samples, event.end, event.end + guard, tone, rate)
        assert inside > 2 * max(before, after)
        # Negative control: the same interval of the same breath has no tone.
        control = _tone_power(breath.samples, event.start, event.end, tone, rate)
        assert inside > 2 * control


@pytest.mark.parametrize(
    ("option", "field"),
    [
        ("wheezes_per_cycle", "wheezes"),
        ("crackles_per_cycle", "crackles"),
        ("contact_noises_per_cycle", "contact_noises"),
    ],
)
def test_events_change_only_the_samples_in_their_intervals(option, field):
    plain = synthetic_lung_sounds()
    added = synthetic_lung_sounds(**{option: 2})
    events = getattr(added.truth, field)
    inside = {i for event in events for i in range(event.start, event.end)}
    changed = {
        i for i, (a, b) in enumerate(zip(plain.samples, added.samples)) if a != b
    }
    assert changed <= inside
    assert {event.start for event in events} <= changed
    # Adding other kinds must not move these events.
    mixed = synthetic_lung_sounds(**{**EVENTS, option: 2})
    assert getattr(mixed.truth, field) == events


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"sample_rate_hz": 3999}, "lung_fixture_invalid_sample_rate"),
        ({"sample_rate_hz": 4000.0}, "lung_fixture_invalid_sample_rate"),
        ({"seed": None}, "lung_fixture_invalid_seed"),
        ({"cycle_count": 0}, "lung_fixture_invalid_cycles"),
        ({"cycle_count": True}, "lung_fixture_invalid_cycles"),
        ({"cycle_s": math.nan}, "lung_fixture_invalid_cycles"),
        ({"cycle_s": math.inf}, "lung_fixture_invalid_cycles"),
        ({"wheezes_per_cycle": -1}, "lung_fixture_invalid_event_count"),
        ({"crackles_per_cycle": 1.5}, "lung_fixture_invalid_event_count"),
        ({"amplitude": 0.0}, "lung_fixture_invalid_amplitude"),
        ({"amplitude": 1.1}, "lung_fixture_invalid_amplitude"),
        ({"wheezes_per_cycle": 16}, "lung_fixture_events_do_not_fit"),
    ],
)
def test_invalid_parameters_fail_with_stable_codes(kwargs, code):
    with pytest.raises(LungSoundFixtureError, match=f"^{code}$"):
        synthetic_lung_sounds(**kwargs)


def test_standard_library_only_and_in_memory(monkeypatch):
    tree = ast.parse(Path(lung_sounds.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        assert all(name.split(".")[0] in sys.stdlib_module_names for name in names)

    def refuse(*_args, **_kwargs):
        raise AssertionError("fixture attempted file I/O")

    monkeypatch.setattr(builtins, "open", refuse)
    synthetic_lung_sounds(**EVENTS)

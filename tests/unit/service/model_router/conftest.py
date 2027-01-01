"""Shared fixtures for the model-router tests."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _online_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each test outside offline mode; offline tests set it explicitly."""

    monkeypatch.delenv("OPENMED_OFFLINE", raising=False)

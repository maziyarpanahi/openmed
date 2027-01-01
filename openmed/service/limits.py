"""Request limits for the OpenMed service schemas."""

from __future__ import annotations

from typing import Optional

from .settings import ServiceSettings, declared_setting_text

SERVICE_MAX_TEXT_LENGTH_ENV_VAR = "OPENMED_SERVICE_MAX_TEXT_LENGTH"
DEFAULT_MAX_TEXT_LENGTH = 1_000_000


def parse_max_text_length(raw_value: Optional[str]) -> int:
    """Parse the configured request text limit.

    Invalid, empty, or non-positive values fall back to the default cap. The
    cap is defensive; falling back keeps the service bounded even when the
    environment value is misconfigured.
    """
    if raw_value is None:
        return DEFAULT_MAX_TEXT_LENGTH

    raw_value = raw_value.strip()
    if not raw_value:
        return DEFAULT_MAX_TEXT_LENGTH

    try:
        parsed = int(raw_value)
    except ValueError:
        return DEFAULT_MAX_TEXT_LENGTH

    if parsed <= 0:
        return DEFAULT_MAX_TEXT_LENGTH
    return parsed


def max_text_length_from_settings(settings: ServiceSettings) -> int:
    """Return the request text cap from validated service settings.

    Args:
        settings: Loaded service settings.

    Returns:
        ``OPENMED_SERVICE_MAX_TEXT_LENGTH`` in characters, or the default cap.
    """
    return int(settings.value(SERVICE_MAX_TEXT_LENGTH_ENV_VAR))


def get_max_text_length(settings: Optional[ServiceSettings] = None) -> int:
    """Return the service request text cap in characters.

    Request validators call this without settings for every request, so it
    reads the current declared value and falls back to the default cap when
    the value is invalid. The service itself rejects an invalid value when it
    loads its settings at startup.

    Args:
        settings: Loaded service settings to read instead of the current
            environment.

    Returns:
        The request text cap in characters.
    """
    if settings is not None:
        return max_text_length_from_settings(settings)
    return parse_max_text_length(declared_setting_text(SERVICE_MAX_TEXT_LENGTH_ENV_VAR))

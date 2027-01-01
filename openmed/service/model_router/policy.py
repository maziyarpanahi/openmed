"""The data-class matrix: which data may reach which egress class.

A model call carries one :class:`DataClass` and its provider has one
:class:`~openmed.service.model_router.providers.EgressClass`. The matrix is
fixed:

* ``value_free`` data may reach every egress class.
* ``redacted_text`` may reach ``local_only`` and ``loopback`` providers, and
  ``private_network`` or ``public_internet`` providers only when the outbound
  tripwire passed on it.
* ``raw_text`` reaches an in-process ``local_only`` provider, or a
  ``loopback`` provider when the route sets ``allow_raw_text = true``. It never
  reaches ``private_network`` or ``public_internet``.

No route can override the remote rule: a table whose route would let raw text
reach a ``private_network`` or ``public_internet`` provider, even as a
fallback, fails validation.

:func:`data_class_denial` answers the per-call question with a stable reason
code, and :func:`route_policy_violation` answers the load-time question for a
route and its providers.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum
from types import MappingProxyType
from typing import Final, Optional

from openmed.service.model_router.providers import EgressClass


class DataClass(str, Enum):
    """What a request carries, from least to most sensitive.

    * ``value_free``: codes, counts, digests and other value-free fields.
    * ``redacted_text``: text that went through local redaction.
    * ``raw_text``: text that may hold identifiers.
    """

    VALUE_FREE = "value_free"
    REDACTED_TEXT = "redacted_text"
    RAW_TEXT = "raw_text"


DATA_CLASS_DENIAL_CODES: Final = frozenset(
    {"raw_text_not_permitted", "tripwire_not_passed"}
)
"""Reason codes :func:`data_class_denial` returns."""

ROUTE_POLICY_VIOLATION_CODES: Final = frozenset(
    {
        "allow_raw_text_required",
        "raw_text_flag_mismatch",
        "raw_text_to_remote_provider",
    }
)
"""Reason codes :func:`route_policy_violation` returns."""

REMOTE_EGRESS_CLASSES: Final = frozenset(
    {EgressClass.PRIVATE_NETWORK, EgressClass.PUBLIC_INTERNET}
)
"""Egress classes that never receive raw text and need a passing tripwire."""

OFFLINE_EGRESS_CLASSES: Final = frozenset(
    {EgressClass.LOCAL_ONLY, EgressClass.LOOPBACK}
)
"""Egress classes that stay eligible in offline and local-only mode."""


def offline_denial(egress_class: EgressClass, local_only: bool) -> Optional[str]:
    """Return ``offline_mode`` when offline mode forbids ``egress_class``.

    Offline and local-only mode (``OPENMED_OFFLINE`` or ``config.local_only``,
    see :func:`openmed.core.offline.is_local_only`) leaves only ``local_only``
    and ``loopback`` providers eligible. No route or allow rule overrides it.

    Args:
        egress_class: Egress class of the provider.
        local_only: Whether offline or local-only mode is active.

    Returns:
        ``"offline_mode"`` when the mode is active and the provider is remote;
        otherwise ``None``.
    """

    if local_only is not False and EgressClass(egress_class) not in (
        OFFLINE_EGRESS_CLASSES
    ):
        return "offline_mode"
    return None


EGRESS_RANK: Final = MappingProxyType(
    {egress: rank for rank, egress in enumerate(EgressClass)}
)
"""Egress classes ranked from narrowest (``local_only``) to widest."""


def is_broader_egress(candidate: EgressClass, reference: EgressClass) -> bool:
    """Return whether ``candidate`` lets data go further than ``reference``.

    Args:
        candidate: Egress class of a fallback candidate.
        reference: Egress class of the primary provider.

    Returns:
        ``True`` when ``candidate`` ranks wider, for example ``public_internet``
        against ``local_only``.
    """

    return EGRESS_RANK[EgressClass(candidate)] > EGRESS_RANK[EgressClass(reference)]


def fallback_eligible(
    primary_egress: EgressClass,
    candidate_egress: EgressClass,
    data_class: DataClass,
    *,
    allow_raw_text: bool = False,
    tripwire_passed: bool = False,
) -> bool:
    """Return whether a fallback candidate may take over from the primary.

    A candidate is eligible only when its egress class is no broader than the
    primary's and the data-class matrix lets it receive the request.

    Args:
        primary_egress: Egress class of the primary provider.
        candidate_egress: Egress class of the candidate.
        data_class: Data class of the request.
        allow_raw_text: The route's ``allow_raw_text`` flag.
        tripwire_passed: Whether the outbound tripwire passed.

    Returns:
        ``True`` when the candidate is eligible.
    """

    if is_broader_egress(candidate_egress, primary_egress):
        return False
    return (
        data_class_denial(
            data_class,
            candidate_egress,
            allow_raw_text=allow_raw_text,
            tripwire_passed=tripwire_passed,
        )
        is None
    )


def data_class_denial(
    data_class: DataClass,
    egress_class: EgressClass,
    *,
    allow_raw_text: bool = False,
    tripwire_passed: bool = False,
) -> Optional[str]:
    """Return why ``data_class`` may not reach ``egress_class``, if it may not.

    Args:
        data_class: Data class of the content the provider would receive.
        egress_class: Egress class of the provider.
        allow_raw_text: Whether the route opted in to raw text for a
            ``loopback`` provider. It never widens ``private_network`` or
            ``public_internet``.
        tripwire_passed: Whether the outbound tripwire ran on the redacted
            content and found nothing. Only the literal ``True`` counts.

    Returns:
        ``None`` when the matrix allows the call, ``raw_text_not_permitted``
        for raw text outside ``local_only`` and opted-in ``loopback``, or
        ``tripwire_not_passed`` for redacted text to a remote provider whose
        tripwire did not pass.
    """

    data_class = DataClass(data_class)
    egress_class = EgressClass(egress_class)
    if data_class is DataClass.VALUE_FREE:
        return None
    if data_class is DataClass.RAW_TEXT:
        if egress_class is EgressClass.LOCAL_ONLY:
            return None
        if egress_class is EgressClass.LOOPBACK and allow_raw_text is True:
            return None
        return "raw_text_not_permitted"
    if egress_class in REMOTE_EGRESS_CLASSES and tripwire_passed is not True:
        return "tripwire_not_passed"
    return None


def route_policy_violation(
    data_class: DataClass,
    allow_raw_text: bool,
    provider_egress_classes: Iterable[EgressClass],
) -> Optional[str]:
    """Return why a route breaks the matrix at load, if it does.

    Every provider of a route, fallbacks included, must be able to receive the
    most sensitive data class the route accepts.

    Args:
        data_class: The route's ``data_class``.
        allow_raw_text: The route's ``allow_raw_text`` flag.
        provider_egress_classes: Egress classes of the route's providers.

    Returns:
        ``None`` for a valid route; ``raw_text_flag_mismatch`` when
        ``allow_raw_text`` is set on a route that does not accept raw text;
        ``raw_text_to_remote_provider`` when a raw-text route lists a
        ``private_network`` or ``public_internet`` provider; or
        ``allow_raw_text_required`` when a raw-text route lists a
        ``loopback`` provider without ``allow_raw_text``.
    """

    data_class = DataClass(data_class)
    egress_classes = [EgressClass(value) for value in provider_egress_classes]
    if allow_raw_text and data_class is not DataClass.RAW_TEXT:
        return "raw_text_flag_mismatch"
    if data_class is not DataClass.RAW_TEXT:
        return None
    if any(egress in REMOTE_EGRESS_CLASSES for egress in egress_classes):
        return "raw_text_to_remote_provider"
    if not allow_raw_text and EgressClass.LOOPBACK in egress_classes:
        return "allow_raw_text_required"
    return None


__all__ = [
    "DATA_CLASS_DENIAL_CODES",
    "EGRESS_RANK",
    "OFFLINE_EGRESS_CLASSES",
    "REMOTE_EGRESS_CLASSES",
    "ROUTE_POLICY_VIOLATION_CODES",
    "DataClass",
    "data_class_denial",
    "fallback_eligible",
    "is_broader_egress",
    "offline_denial",
    "route_policy_violation",
]

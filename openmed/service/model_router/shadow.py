"""Shadow a challenger provider on redacted traffic without returning its output.

:mod:`openmed.eval.champion_challenger` compares a champion and a challenger
offline from signed gate reports. This module tries a challenger on live,
redacted traffic before a route is switched to it.

A route opts in with a :class:`~openmed.service.model_router.routes.ChallengerSpec`
naming a declared provider and a sample fraction (default ``0``, never). The
route table refuses a challenger whose egress class is broader than the route's
first provider (the champion). Because the data-class matrix only narrows as
the egress class widens, such a challenger may receive whatever the champion
may receive.

After the champion has answered, the caller hands the call to
:meth:`ShadowRunner.shadow`. The runner:

1. shadows only an allowed call whose route has a challenger, whose data
   class is ``value_free`` or ``redacted_text`` (raw text is never shadowed),
   and whose request id falls inside the sample fraction. Sampling is
   deterministic: the same route and request id always give the same answer;
2. sends the challenger the same redacted request the champion received;
3. reduces both responses to a value-free :class:`ShadowObservation`
   (placeholder integrity, schema validity, refusal flag, reported usage) and
   drops the challenger response;
4. appends a :class:`ShadowComparison` to the audit sink, if one is set, under
   :data:`SHADOW_EVENT_TYPE`, and returns it.

The challenger response is never returned, stored, logged or attached to an
error. A challenger failure, an observation failure or an audit-sink failure
never reaches the caller: it is recorded as a controlled code (or, for the
sink, a value-free log line) and the champion's answer stands.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Optional

from openmed.service.model_router.providers import EgressClass, ProviderSpec
from openmed.service.model_router.routes import (
    DataClass,
    RouteContext,
    RouteDecision,
    RouteTable,
)
from openmed.service.request_id import is_valid_request_id

if TYPE_CHECKING:  # pragma: no cover - typing only
    from openmed.compliance.audit_chain import AuditSink

SHADOW_EVENT_TYPE: Final = "openmed.service.model_router.shadow_comparison"
"""Audit event type of every :class:`ShadowComparison`."""

SHADOW_ELIGIBILITY_CODES: Final = frozenset(
    {
        "invalid_request_id",
        "no_challenger",
        "not_sampled",
        "raw_text_not_shadowed",
        "route_denied",
        "sampled",
    }
)
"""Codes :meth:`ShadowRunner.eligibility` returns; only ``sampled`` shadows."""

OBSERVATION_ERROR_CODES: Final = frozenset({"observation_error", "provider_error"})
"""Codes a :class:`ShadowObservation` can carry in ``error_code``."""

_SAMPLE_DOMAIN: Final = b"openmed.model_router.shadow_sample.v1\0"
_REQUEST_DIGEST_DOMAIN: Final = b"openmed.model_router.shadow_request.v1\0"
_SHADOWED_DATA_CLASSES: Final = frozenset(
    {DataClass.VALUE_FREE, DataClass.REDACTED_TEXT}
)
# The placeholder grammar shared by the privacy gateway and proxy.
_PLACEHOLDER_CANDIDATE: Final = re.compile(r"<<OPENMED_PHI_[^<>\s]*>>")
_PLACEHOLDER_FRAGMENT: Final = re.compile(r"OPENMED[_-]PHI", re.IGNORECASE)
_LOGGER = logging.getLogger(__name__)

ProviderInvoker = Callable[[ProviderSpec, Any], Any]
"""Calls one declared provider with a redacted request and returns its response."""

ResponseObserver = Callable[[Any], "ShadowObservation"]
"""Reduces one provider response to a value-free :class:`ShadowObservation`."""


@dataclass(frozen=True)
class ShadowObservation:
    """Value-free facts about one provider response.

    Attributes:
        known_placeholders: Placeholder occurrences that the redacted request
            carried.
        unknown_placeholders: Well-formed placeholder tokens the request did
            not carry, such as hallucinated ones.
        mangled_placeholders: Placeholder fragments outside a whole token.
        missing_placeholders: Distinct request placeholders absent from the
            response. Reported for information; dropping a placeholder does
            not break integrity.
        schema_valid: Whether the response matched the expected schema, or
            ``None`` when no schema applies.
        refused: Whether the provider refused the request.
        input_tokens: Upstream-reported input tokens, when reported.
        output_tokens: Upstream-reported output tokens, when reported.
        error_code: ``provider_error`` when the call raised or
            ``observation_error`` when the response could not be observed;
            ``None`` otherwise.

    Raises:
        ValueError: If a count is not a non-negative integer, a flag is not a
            boolean or the error code is not controlled.
    """

    known_placeholders: int = 0
    unknown_placeholders: int = 0
    mangled_placeholders: int = 0
    missing_placeholders: int = 0
    schema_valid: Optional[bool] = None
    refused: bool = False
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    error_code: Optional[str] = None

    def __post_init__(self) -> None:
        for name in (
            "known_placeholders",
            "unknown_placeholders",
            "mangled_placeholders",
            "missing_placeholders",
        ):
            _require_count(getattr(self, name), name)
        for name in ("input_tokens", "output_tokens"):
            value = getattr(self, name)
            if value is not None:
                _require_count(value, name)
        if self.schema_valid is not None and not isinstance(self.schema_valid, bool):
            raise ValueError("schema_valid must be a boolean or None")
        if not isinstance(self.refused, bool):
            raise ValueError("refused must be a boolean")
        if self.error_code is not None and self.error_code not in (
            OBSERVATION_ERROR_CODES
        ):
            raise ValueError("error_code is not a controlled code")

    @property
    def placeholder_integrity(self) -> bool:
        """Return whether every placeholder in the response is a request one."""

        return (
            self.error_code is None
            and self.unknown_placeholders == 0
            and self.mangled_placeholders == 0
        )

    def to_safe_dict(self) -> dict[str, Any]:
        """Return the observation as a JSON-ready mapping of counts and flags."""

        return {
            "placeholder_integrity": self.placeholder_integrity,
            "known_placeholders": self.known_placeholders,
            "unknown_placeholders": self.unknown_placeholders,
            "mangled_placeholders": self.mangled_placeholders,
            "missing_placeholders": self.missing_placeholders,
            "schema_valid": self.schema_valid,
            "refused": self.refused,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "error_code": self.error_code,
        }


def observe_text(
    text: str,
    *,
    request_placeholders: Collection[str] = (),
    schema_valid: Optional[bool] = None,
    refused: bool = False,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
) -> ShadowObservation:
    """Reduce a text response to a value-free observation.

    Args:
        text: Response text. Only placeholder counts are kept.
        request_placeholders: Placeholder tokens the redacted request carried.
        schema_valid: Schema check result, or ``None`` when none applies.
        refused: Whether the provider refused.
        input_tokens: Upstream-reported input tokens, when reported.
        output_tokens: Upstream-reported output tokens, when reported.

    Returns:
        The observation.

    Raises:
        TypeError: If ``text`` is not a string.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    expected = frozenset(request_placeholders)
    found = _PLACEHOLDER_CANDIDATE.findall(text)
    known = sum(1 for token in found if token in expected)
    remainder = _PLACEHOLDER_CANDIDATE.sub("", text)
    return ShadowObservation(
        known_placeholders=known,
        unknown_placeholders=len(found) - known,
        mangled_placeholders=len(_PLACEHOLDER_FRAGMENT.findall(remainder)),
        missing_placeholders=len(expected - set(found)),
        schema_valid=schema_valid,
        refused=refused,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


@dataclass(frozen=True)
class ShadowComparison:
    """The value-free record of one shadowed call.

    Attributes:
        route_id: Route that was shadowed.
        table_digest: Digest of the route table that decided.
        request_digest: Domain-separated SHA-256 of the request id, for
            correlation with the champion's receipt.
        data_class: Data class both providers received.
        sample_fraction: The route's sample fraction.
        champion_provider_id: Provider that answered the caller.
        champion_egress_class: Egress class of the champion.
        challenger_provider_id: Provider that shadowed the call.
        challenger_egress_class: Egress class of the challenger.
        champion: Observation of the champion response.
        challenger: Observation of the discarded challenger response.
    """

    route_id: str
    table_digest: str
    request_digest: str
    data_class: DataClass
    sample_fraction: float
    champion_provider_id: str
    champion_egress_class: EgressClass
    challenger_provider_id: str
    challenger_egress_class: EgressClass
    champion: ShadowObservation
    challenger: ShadowObservation

    @property
    def agreement(self) -> dict[str, bool]:
        """Return which value-free facts the two responses share."""

        return {
            "placeholder_integrity": (
                self.champion.placeholder_integrity
                == self.challenger.placeholder_integrity
            ),
            "schema_valid": self.champion.schema_valid == self.challenger.schema_valid,
            "refused": self.champion.refused == self.challenger.refused,
        }

    def to_safe_dict(self) -> dict[str, Any]:
        """Return the record as the JSON-ready audit payload.

        Returns:
            Route, table and request digests, provider ids, egress classes,
            the data class, the sample fraction, both observations and the
            agreement flags. It never holds prompt or completion text.
        """

        return {
            "route_id": self.route_id,
            "table_digest": self.table_digest,
            "request_digest": self.request_digest,
            "data_class": self.data_class.value,
            "sample_fraction": self.sample_fraction,
            "champion_provider_id": self.champion_provider_id,
            "champion_egress_class": self.champion_egress_class.value,
            "challenger_provider_id": self.challenger_provider_id,
            "challenger_egress_class": self.challenger_egress_class.value,
            "champion": self.champion.to_safe_dict(),
            "challenger": self.challenger.to_safe_dict(),
            "agreement": self.agreement,
        }

    def to_audit_payload(self) -> dict[str, Any]:
        """Return the record as a flat payload for the unified audit chain.

        The chain's per-event allowlist (see
        :mod:`openmed.core.audit_events`) accepts no nested objects, so the
        two observations and the agreement flags of :meth:`to_safe_dict` are
        flattened into ``champion_<field>``, ``challenger_<field>`` and
        ``agreement_<field>`` keys. The values are the same counts, flags,
        codes, ids and digests.

        Returns:
            The flat, JSON-ready audit payload.
        """

        payload = self.to_safe_dict()
        flat: dict[str, Any] = {
            key: value
            for key, value in payload.items()
            if key not in {"champion", "challenger", "agreement"}
        }
        for role in ("champion", "challenger", "agreement"):
            for name, value in payload[role].items():
                flat[f"{role}_{name}"] = value
        return flat


def sample_point(route_id: str, request_id: str) -> float:
    """Return the deterministic sample point of a request on a route.

    Args:
        route_id: Route id.
        request_id: Opaque request id.

    Returns:
        A number in ``[0, 1)`` derived from a SHA-256 digest of both ids. A
        request is sampled when the point is below the route's fraction, so a
        fraction of ``0`` samples nothing and ``1`` samples everything.
    """

    digest = hashlib.sha256(
        _SAMPLE_DOMAIN + route_id.encode("utf-8") + b"\0" + request_id.encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


class ShadowRunner:
    """Shadow sampled calls to a route's challenger after the champion answers.

    Args:
        table: Route table whose routes may name challengers.
        invoke: Calls a declared provider with the redacted request. It is
            only ever called for a challenger, and only for a sampled call.
        audit_sink: Optional append-only sink (for example
            :class:`~openmed.compliance.audit_chain.CoreAuditSink`) that
            receives each comparison under :data:`SHADOW_EVENT_TYPE`.

    Raises:
        TypeError: If ``table`` is not a :class:`RouteTable` or ``invoke`` is
            not callable.
    """

    def __init__(
        self,
        table: RouteTable,
        *,
        invoke: ProviderInvoker,
        audit_sink: Optional["AuditSink"] = None,
    ) -> None:
        if not isinstance(table, RouteTable):
            raise TypeError("table must be a RouteTable")
        if not callable(invoke):
            raise TypeError("invoke must be callable")
        self._table = table
        self._invoke = invoke
        self._audit_sink = audit_sink

    @property
    def table(self) -> RouteTable:
        """Return the route table the runner shadows."""

        return self._table

    def eligibility(
        self,
        decision: RouteDecision,
        context: RouteContext,
        *,
        request_id: Any,
    ) -> str:
        """Return whether a call is shadowed, as a controlled code.

        Args:
            decision: The champion's route decision from :attr:`table`.
            context: The context the decision was resolved from.
            request_id: Opaque request id the sample point is derived from.

        Returns:
            ``sampled`` when the call is shadowed; otherwise ``route_denied``,
            ``no_challenger``, ``raw_text_not_shadowed``,
            ``invalid_request_id`` or ``not_sampled``.
        """

        if (
            not isinstance(decision, RouteDecision)
            or not decision.allowed
            or decision.table_digest != self._table.digest
        ):
            return "route_denied"
        route = self._table.route(decision.route_id)
        if route is None or decision.provider_id != route.providers[0]:
            return "route_denied"
        if route.challenger is None or route.challenger.sample_fraction <= 0:
            return "no_challenger" if route.challenger is None else "not_sampled"
        data_class = _data_class(context)
        if data_class not in _SHADOWED_DATA_CLASSES:
            return "raw_text_not_shadowed"
        if not is_valid_request_id(request_id):
            return "invalid_request_id"
        if sample_point(route.route_id, request_id) >= route.challenger.sample_fraction:
            return "not_sampled"
        return "sampled"

    def shadow(
        self,
        decision: RouteDecision,
        context: RouteContext,
        *,
        request_id: Any,
        request: Any,
        champion_response: Any,
        observe: ResponseObserver,
    ) -> Optional[ShadowComparison]:
        """Shadow one answered call when it is sampled.

        Call this after the champion has answered and its response is on its
        way to the caller. The return value never carries the challenger
        response.

        Args:
            decision: The champion's allowed route decision.
            context: The context the decision was resolved from.
            request_id: Opaque request id; decides sampling.
            request: The redacted request the champion received; the
                challenger receives the same object.
            champion_response: The champion's response, only observed.
            observe: Reduces a response to a :class:`ShadowObservation`.

        Returns:
            The value-free comparison, or ``None`` when the call is not
            shadowed.
        """

        if self.eligibility(decision, context, request_id=request_id) != "sampled":
            return None
        route = self._table.route(decision.route_id)
        if route is None or route.challenger is None:  # pragma: no cover
            return None
        champion = self._table.provider(route.providers[0])
        challenger = self._table.provider(route.challenger.provider_id)
        champion_observation = _observe(observe, champion_response)
        challenger_observation = self._challenger_observation(
            challenger, request, observe
        )
        comparison = ShadowComparison(
            route_id=route.route_id,
            table_digest=self._table.digest,
            request_digest=_request_digest(request_id),
            data_class=_data_class(context) or DataClass.RAW_TEXT,
            sample_fraction=route.challenger.sample_fraction,
            champion_provider_id=champion.provider_id,
            champion_egress_class=champion.egress_class,
            challenger_provider_id=challenger.provider_id,
            challenger_egress_class=challenger.egress_class,
            champion=champion_observation,
            challenger=challenger_observation,
        )
        self._record(comparison)
        return comparison

    def _challenger_observation(
        self,
        challenger: ProviderSpec,
        request: Any,
        observe: ResponseObserver,
    ) -> ShadowObservation:
        try:
            response = self._invoke(challenger, request)
        except Exception:
            return ShadowObservation(error_code="provider_error")
        try:
            return _observe(observe, response)
        finally:
            # Drop the only reference to the challenger response.
            del response

    def _record(self, comparison: ShadowComparison) -> None:
        if self._audit_sink is None:
            return
        try:
            self._audit_sink.append(SHADOW_EVENT_TYPE, comparison.to_audit_payload())
        except Exception as error:
            _LOGGER.warning(
                "shadow comparison not recorded (route_id=%s, error_type=%s)",
                comparison.route_id,
                type(error).__name__,
            )


def _observe(observe: ResponseObserver, response: Any) -> ShadowObservation:
    try:
        observation = observe(response)
    except Exception:
        return ShadowObservation(error_code="observation_error")
    if not isinstance(observation, ShadowObservation):
        return ShadowObservation(error_code="observation_error")
    return observation


def _data_class(context: Any) -> Optional[DataClass]:
    if not isinstance(context, RouteContext):
        return None
    try:
        return DataClass(context.data_class)
    except (TypeError, ValueError):
        return None


def _request_digest(request_id: str) -> str:
    digest = hashlib.sha256(_REQUEST_DIGEST_DOMAIN + request_id.encode("utf-8"))
    return "sha256:" + digest.hexdigest()


def _require_count(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


__all__ = [
    "OBSERVATION_ERROR_CODES",
    "SHADOW_ELIGIBILITY_CODES",
    "SHADOW_EVENT_TYPE",
    "ProviderInvoker",
    "ResponseObserver",
    "ShadowComparison",
    "ShadowObservation",
    "ShadowRunner",
    "observe_text",
    "sample_point",
]

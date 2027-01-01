"""Adapters that plug the round-aware Renyi accountant into v4.2 ports.

:mod:`openmed.training.federated.rdp_accountant` composes
:class:`~openmed.training.federated.rdp_accountant.FederatedRenyiRound`
records. Three private-learning components take an accountant through their
own small protocols, and this module adapts the Renyi accountant to each:

* :class:`RenyiSiteAccountant` is a site budget allocator's
  ``SiteRoundAccountant``
  (:mod:`openmed.training.federated.site_budget`): it composes the rounds a
  site completed plus the projected ones.
* :class:`RenyiDisclosureAccountant` is a metric disclosure service's
  ``DisclosureAccountant``
  (:mod:`openmed.training.federated.metric_disclosure`): it accounts each
  Gaussian metric release as one Gaussian mechanism.
* :class:`RenyiCheckpointAccountant` is a durable checkpoint's
  ``AccountantStatePort`` (:mod:`openmed.training.federated_accountant_checkpoint`):
  it composes reserved ``subsampled_gaussian`` rounds.

Privacy analysis. Renyi divergences of independent mechanisms add up, and a
composed curve converts to ``(epsilon, delta)`` at the accountant's delta; the
Renyi accountant does both (Mironov, "Renyi Differential Privacy", CSF 2017).
A Gaussian mechanism with L2 sensitivity ``s`` and noise standard deviation
``sigma`` has Renyi divergence ``alpha * s**2 / (2 * sigma**2)`` at every order
``alpha > 1``, which is the accountant's unsampled bound for the noise
multiplier ``z = sigma / s``. A metric release is calibrated with
:func:`openmed.risk.differential_privacy.gaussian_scale`, whose analytic
calibration (Balle and Wang, ICML 2018, Theorem 8) scales linearly with the
sensitivity, so the release's multiplier is ``gaussian_scale(1, epsilon,
delta)`` whatever its sensitivity; the adapter accounts it reduced by a relative
``1e-9`` so floating-point rounding of the drawn scale can only overstate the
loss. The release's own ``(epsilon, delta)`` only fixes that multiplier; the
composed guarantee is reported at the adapter's delta. Laplace releases have no
Gaussian multiplier and are refused.

Every adapter is deterministic, offline and value-free: it reads round
mechanics and release parameters only, keeps no site, participant or record
identifier, and raises :class:`RenyiAdapterError` with a closed code.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from openmed.core.errors import LegacyRootedError
from openmed.risk.differential_privacy import gaussian_scale
from openmed.training.federated.metric_disclosure import disclosure_charges_digest
from openmed.training.federated.rdp_accountant import (
    DEFAULT_RENYI_ORDERS,
    MAX_ACCOUNTED_ROUNDS,
    FederatedRenyiRound,
    RdpAccountantError,
    account_federated_rounds,
)
from openmed.utils.stability import experimental

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

RENYI_CHECKPOINT_ACCOUNTANT_ID: Final = "openmed-renyi"
RENYI_CHECKPOINT_ACCOUNTANT_VERSION: Final = "1"
RENYI_CHECKPOINT_MECHANISM: Final = "subsampled_gaussian"
RENYI_CHECKPOINT_COMPOSITION: Final = "rdp"
RENYI_DISCLOSURE_COMPOSITION: Final = "rdp"
RENYI_CHECKPOINT_PARAMETERS: Final = frozenset(
    {"sampling_rate", "clipping_norm", "noise_multiplier"}
)
_MULTIPLIER_MARGIN: Final = 1.0 - 1e-9
RENYI_ADAPTER_ERROR_CODES: Final = frozenset(
    {
        "invalid_delta",
        "invalid_orders",
        "invalid_round",
        "invalid_release",
        "invalid_budget",
        "unknown_context",
        "unknown_round",
        "round_already_recorded",
        "mechanism_unsupported",
        "composition_unsupported",
        "budget_exceeded",
        "accounting_failed",
    }
)
"""Stable codes carried by :class:`RenyiAdapterError`."""


class RenyiAdapterError(ValueError, LegacyRootedError):
    """Raised with a closed code when an adapter refuses an input.

    It is a :class:`ValueError` rooted under ``OpenMedError``. The message is
    derived from the code only and never carries an input value.

    Attributes:
        code: Stable code from :data:`RENYI_ADAPTER_ERROR_CODES`.
    """

    def __init__(self, code: str) -> None:
        if code not in RENYI_ADAPTER_ERROR_CODES:
            code = "accounting_failed"
        self.code = code
        super().__init__(f"renyi accountant adapter refused: {code}")

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.code,))


def _delta(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RenyiAdapterError("invalid_delta")
    delta = float(value)
    if not (math.isfinite(delta) and 0.0 < delta < 1.0):
        raise RenyiAdapterError("invalid_delta")
    return delta


def _orders(value: object) -> tuple[int, ...]:
    try:
        # Validate through the accountant, so the order grid rules stay there.
        account_federated_rounds((), orders=value, delta=0.5)  # type: ignore[arg-type]
    except RdpAccountantError:
        raise RenyiAdapterError("invalid_orders") from None
    return tuple(value)  # type: ignore[arg-type]


def _epsilon(rounds: Sequence[FederatedRenyiRound], orders, delta: float) -> float:
    try:
        return account_federated_rounds(rounds, orders=orders, delta=delta).epsilon
    except RdpAccountantError:
        raise RenyiAdapterError("accounting_failed") from None


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class RenyiSiteAccountant:
    """One site's participation schedule as a site budget accountant.

    It satisfies ``SiteRoundAccountant`` from
    :mod:`openmed.training.federated.site_budget`. The allocator asks it for
    round indices only, so the site's round mechanics come from
    ``round_parameters``, for example built from the round manifests. Record
    a round with :meth:`record_round` when the allocator commits or expires
    the site's reservation for it.

    Args:
        delta: Delta in ``(0, 1)`` at which epsilon is reported.
        round_parameters: The site's mechanics per round index. Each value's
            ``round_index`` must equal its key.
        completed_rounds: Round indices the site already completed, for
            example restored from the site's own records.
        orders: Renyi order grid.

    Raises:
        RenyiAdapterError: ``invalid_delta``, ``invalid_orders``,
            ``invalid_round``, ``unknown_round`` or
            ``round_already_recorded``.
    """

    def __init__(
        self,
        *,
        delta: float,
        round_parameters: Mapping[int, FederatedRenyiRound],
        completed_rounds: Iterable[int] = (),
        orders: Sequence[int] = DEFAULT_RENYI_ORDERS,
    ) -> None:
        self._delta = _delta(delta)
        self._orders = _orders(orders)
        if not isinstance(round_parameters, Mapping):
            raise RenyiAdapterError("invalid_round")
        if len(round_parameters) > MAX_ACCOUNTED_ROUNDS:
            raise RenyiAdapterError("invalid_round")
        rounds: dict[int, FederatedRenyiRound] = {}
        for index, record in round_parameters.items():
            if (
                type(index) is not int
                or type(record) is not FederatedRenyiRound
                or record.round_index != index
            ):
                raise RenyiAdapterError("invalid_round")
            rounds[index] = record
        self._rounds = rounds
        self._completed: list[int] = []
        self._lock = threading.Lock()
        for index in completed_rounds:
            self.record_round(index)

    def __repr__(self) -> str:
        return f"RenyiSiteAccountant(completed_rounds={len(self._completed)})"

    @property
    def delta(self) -> float:
        """Return the delta at which epsilon is reported."""

        return self._delta

    @property
    def completed_rounds(self) -> tuple[int, ...]:
        """Return the recorded round indices in ascending order."""

        with self._lock:
            return tuple(sorted(self._completed))

    def epsilon_spent(self) -> float:
        """Return the composed epsilon of the rounds the site completed.

        Raises:
            RenyiAdapterError: ``accounting_failed`` when the accountant
                refuses the schedule.
        """

        with self._lock:
            rounds = [self._rounds[index] for index in self._completed]
        return _epsilon(rounds, self._orders, self._delta)

    def epsilon_projected(self, round_indices: Sequence[int]) -> float:
        """Return the composed epsilon if the site also joins these rounds.

        Args:
            round_indices: Projected round indices; none may be completed.

        Returns:
            The composed epsilon of the completed and projected rounds.

        Raises:
            RenyiAdapterError: ``unknown_round`` for an index without round
                parameters, or ``accounting_failed`` when the accountant
                refuses the schedule, for example a completed index projected
                again.
        """

        if isinstance(round_indices, (str, bytes)) or not isinstance(
            round_indices, Sequence
        ):
            raise RenyiAdapterError("unknown_round")
        projected = []
        for index in round_indices:
            record = self._rounds.get(index) if type(index) is int else None
            if record is None:
                raise RenyiAdapterError("unknown_round")
            projected.append(record)
        with self._lock:
            rounds = [self._rounds[index] for index in self._completed]
        return _epsilon([*rounds, *projected], self._orders, self._delta)

    def record_round(self, round_index: int) -> None:
        """Record that the site completed (or was charged for) a round.

        Args:
            round_index: The round index.

        Raises:
            RenyiAdapterError: ``unknown_round`` or ``round_already_recorded``.
        """

        if type(round_index) is not int or round_index not in self._rounds:
            raise RenyiAdapterError("unknown_round")
        with self._lock:
            if round_index in self._completed:
                raise RenyiAdapterError("round_already_recorded")
            self._completed.append(round_index)


@dataclass(frozen=True, slots=True)
class RenyiDisclosureDecision:
    """Value-free answer to a disclosure budget check.

    Attributes:
        allowed: Whether the release fits the budget.
        reason: ``within_budget``, ``budget_exceeded``,
            ``mechanism_unsupported`` or ``invalid_release``.
        projected_epsilon: Composed epsilon including the release, or
            ``None`` when the release cannot be accounted.
    """

    allowed: bool
    reason: str
    projected_epsilon: float | None


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class RenyiDisclosureAccountant:
    """Renyi composition of Gaussian metric releases for one budget context.

    It satisfies ``DisclosureAccountant`` from
    :mod:`openmed.training.federated.metric_disclosure`. Each release charged
    at ``(epsilon, delta)`` is one unsampled Gaussian mechanism with noise
    multiplier ``gaussian_scale(1, epsilon, delta)``; the context's spend is
    the composed epsilon at the adapter's ``delta``. A release with
    ``delta == 0`` (Laplace) is refused. The counts-only rendering reports
    ``charges_digest`` so the disclosure service reconciles it by its charges
    rather than by summed epsilon.

    Args:
        context: The budget context, the disclosure policy's
            ``budget_context``.
        max_epsilon: Composed epsilon ceiling for the context.
        delta: Delta in ``(0, 1)`` at which the composed epsilon is reported.
        orders: Renyi order grid.
        charges: ``(epsilon, delta)`` charges already recorded, for example
            restored from the accountant's own durable record, in charge
            order.

    Raises:
        RenyiAdapterError: ``invalid_budget``, ``invalid_delta``,
            ``invalid_orders``, ``invalid_release`` or
            ``mechanism_unsupported``.
    """

    def __init__(
        self,
        *,
        context: str,
        max_epsilon: float,
        delta: float,
        orders: Sequence[int] = DEFAULT_RENYI_ORDERS,
        charges: Iterable[tuple[float, float]] = (),
    ) -> None:
        if type(context) is not str or not context:
            raise RenyiAdapterError("unknown_context")
        if (
            isinstance(max_epsilon, bool)
            or not isinstance(max_epsilon, (int, float))
            or not math.isfinite(float(max_epsilon))
            or float(max_epsilon) <= 0.0
        ):
            raise RenyiAdapterError("invalid_budget")
        self._context = context
        self._max_epsilon = float(max_epsilon)
        self._delta = _delta(delta)
        self._orders = _orders(orders)
        self._lock = threading.Lock()
        self._charges: list[tuple[float, float]] = []
        self._rounds: list[FederatedRenyiRound] = []
        self._rejected = 0
        for item in charges:
            if type(item) is not tuple or len(item) != 2:
                raise RenyiAdapterError("invalid_release")
            charge = _release(*item)
            self._rounds.append(_gaussian_round(len(self._rounds), *charge))
            self._charges.append(charge)

    def __repr__(self) -> str:
        return f"RenyiDisclosureAccountant(release_count={len(self._charges)})"

    def check(
        self, context: str, epsilon: float, delta: float
    ) -> RenyiDisclosureDecision:
        """Return whether a release fits the budget, without recording it.

        Args:
            context: The budget context.
            epsilon: The release's epsilon.
            delta: The release's delta; zero is refused.

        Returns:
            The value-free decision.

        Raises:
            RenyiAdapterError: ``unknown_context`` for another context.
        """

        self._require_context(context)
        with self._lock:
            return self._decide(epsilon, delta)

    def record_release(
        self, context: str, epsilon: float, delta: float
    ) -> RenyiDisclosureDecision:
        """Record one release, or raise without recording it.

        Args:
            context: The budget context.
            epsilon: The release's epsilon.
            delta: The release's delta; zero is refused.

        Returns:
            The decision for the recorded release.

        Raises:
            RenyiAdapterError: ``unknown_context``, ``mechanism_unsupported``,
                ``invalid_release`` or ``budget_exceeded``.
        """

        self._require_context(context)
        with self._lock:
            decision = self._decide(epsilon, delta)
            if not decision.allowed:
                self._rejected += 1
                raise RenyiAdapterError(decision.reason)
            charge = _release(epsilon, delta)
            self._rounds.append(_gaussian_round(len(self._rounds), *charge))
            self._charges.append(charge)
            return decision

    def render_counts_only(self) -> dict[str, Any]:
        """Return counts, composed spend and the charges digest per context.

        Returns:
            A mapping whose ``contexts`` entry for the budget context holds
            ``release_count``, ``rejected_count``, ``spent_epsilon`` (the
            composed epsilon), ``spent_delta`` (the adapter's delta once a
            release is recorded), the budget, ``composition`` and
            ``charges_digest``. No release value is included.
        """

        with self._lock:
            spent = _epsilon(self._rounds, self._orders, self._delta)
            count = len(self._charges)
            entry = {
                "release_count": count,
                "rejected_count": self._rejected,
                "spent_epsilon": spent,
                "spent_delta": self._delta if count else 0.0,
                "budget_epsilon": self._max_epsilon,
                "budget_delta": self._delta,
                "remaining_epsilon": max(0.0, self._max_epsilon - spent),
                "composition": RENYI_DISCLOSURE_COMPOSITION,
                "charges_digest": disclosure_charges_digest(self._charges),
            }
        return {"contexts": {self._context: entry}}

    def _require_context(self, context: object) -> None:
        if context != self._context:
            raise RenyiAdapterError("unknown_context")

    def _decide(self, epsilon: object, delta: object) -> RenyiDisclosureDecision:
        try:
            charge = _release(epsilon, delta)
            candidate = _gaussian_round(len(self._rounds), *charge)
            projected = _epsilon([*self._rounds, candidate], self._orders, self._delta)
        except RenyiAdapterError as error:
            return RenyiDisclosureDecision(False, error.code, None)
        if projected > self._max_epsilon:
            return RenyiDisclosureDecision(False, "budget_exceeded", projected)
        return RenyiDisclosureDecision(True, "within_budget", projected)


def _release(epsilon: object, delta: object) -> tuple[float, float]:
    values = []
    for value in (epsilon, delta):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RenyiAdapterError("invalid_release")
        number = float(value)
        if not math.isfinite(number):
            raise RenyiAdapterError("invalid_release")
        values.append(number)
    release_epsilon, release_delta = values
    if release_delta == 0.0:
        raise RenyiAdapterError("mechanism_unsupported")
    if release_epsilon <= 0.0 or not 0.0 < release_delta < 1.0:
        raise RenyiAdapterError("invalid_release")
    return release_epsilon, release_delta


def _gaussian_round(index: int, epsilon: float, delta: float) -> FederatedRenyiRound:
    try:
        # A release draws noise with gaussian_scale(sensitivity, ...), which
        # rounds differently from sensitivity * gaussian_scale(1, ...) in the
        # last bits. Accounting a slightly smaller multiplier keeps that
        # rounding on the conservative side.
        multiplier = gaussian_scale(1.0, epsilon, delta) * _MULTIPLIER_MARGIN
        return FederatedRenyiRound(
            round_index=index,
            sampling_rate=1.0,
            clipping_norm=1.0,
            noise_multiplier=multiplier,
        )
    except (RdpAccountantError, ValueError):
        raise RenyiAdapterError("invalid_release") from None


@experimental(feature="private_learning", since="4.2", ga_target="7.0")
class RenyiCheckpointAccountant:
    """The Renyi accountant as a durable checkpoint's ``AccountantStatePort``.

    Each reserved round must use mechanism ``subsampled_gaussian`` with
    exactly the parameters ``sampling_rate``, ``clipping_norm`` and
    ``noise_multiplier``, and the checkpoint's composition must be ``rdp``.
    Mechanisms are composed in the order given, one round each, so the
    checkpoint's replay of the same history always yields the same bound.
    Orders come from the composition parameters, or the default grid when
    they declare none.
    """

    accountant_id: Final = RENYI_CHECKPOINT_ACCOUNTANT_ID
    accountant_version: Final = RENYI_CHECKPOINT_ACCOUNTANT_VERSION

    def __repr__(self) -> str:
        return "RenyiCheckpointAccountant()"

    def compose(self, mechanisms: Sequence[Any], parameters: Any) -> float:
        """Return the composed epsilon of the reserved rounds.

        Args:
            mechanisms: ``AccountantMechanism`` records from the checkpoint.
            parameters: The checkpoint's ``AccountantCompositionParameters``.

        Returns:
            The composed epsilon at ``parameters.delta``.

        Raises:
            RenyiAdapterError: ``composition_unsupported``,
                ``mechanism_unsupported``, ``invalid_round``,
                ``invalid_delta``, ``invalid_orders`` or
                ``accounting_failed``.
        """

        if getattr(parameters, "composition", None) != RENYI_CHECKPOINT_COMPOSITION:
            raise RenyiAdapterError("composition_unsupported")
        delta = _delta(getattr(parameters, "delta", None))
        orders = _orders(
            tuple(getattr(parameters, "orders", ())) or DEFAULT_RENYI_ORDERS
        )
        rounds = []
        for index, mechanism in enumerate(mechanisms):
            if getattr(mechanism, "mechanism", None) != RENYI_CHECKPOINT_MECHANISM:
                raise RenyiAdapterError("mechanism_unsupported")
            values = getattr(mechanism, "parameters", None)
            if not isinstance(values, Mapping) or set(values) != (
                RENYI_CHECKPOINT_PARAMETERS
            ):
                raise RenyiAdapterError("mechanism_unsupported")
            try:
                rounds.append(
                    FederatedRenyiRound(
                        round_index=index,
                        sampling_rate=values["sampling_rate"],
                        clipping_norm=values["clipping_norm"],
                        noise_multiplier=values["noise_multiplier"],
                    )
                )
            except RdpAccountantError:
                raise RenyiAdapterError("invalid_round") from None
        return _epsilon(rounds, orders, delta)


__all__ = [
    "RENYI_ADAPTER_ERROR_CODES",
    "RENYI_CHECKPOINT_ACCOUNTANT_ID",
    "RENYI_CHECKPOINT_ACCOUNTANT_VERSION",
    "RENYI_CHECKPOINT_COMPOSITION",
    "RENYI_CHECKPOINT_MECHANISM",
    "RENYI_CHECKPOINT_PARAMETERS",
    "RENYI_DISCLOSURE_COMPOSITION",
    "RenyiAdapterError",
    "RenyiCheckpointAccountant",
    "RenyiDisclosureAccountant",
    "RenyiDisclosureDecision",
    "RenyiSiteAccountant",
]

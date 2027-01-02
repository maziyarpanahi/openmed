"""Experimental private-learning execution APIs.

Modules in this package implement experimental private learning: federated
and differentially private adapter training, secure aggregation and the round
execution around them. They may change or be removed in a minor release until
private learning reaches general availability, targeted for OpenMed 7.0. See
the "Experimental APIs" section of ``docs/compliance/api-deprecation-policy.md``.

The released metadata contracts in ``openmed/training/federated_*.py`` are not
part of this package and keep their SemVer guarantees.

Every module in this package declares the module-level
``__openmed_stability__`` literal below, and a structural test enforces it.
Importing this package or its modules does not warn; the
``OpenMedExperimentalWarning`` comes from ``@experimental`` call sites. This
package re-exports nothing: import each API from its submodule.
"""

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

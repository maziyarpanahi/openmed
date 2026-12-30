"""Experimental private-learning governance APIs.

Modules in this package hold the governance side of experimental private
learning, such as federation charters, site enrollment and promotion
decisions. They may change or be removed in a minor release until private
learning reaches general availability, targeted for OpenMed 7.0. See the
"Experimental APIs" section of ``docs/compliance/api-deprecation-policy.md``.

Every module in this package declares the module-level
``__openmed_stability__`` literal below, and a structural test enforces it.
Importing this package or its modules does not warn; the
``OpenMedExperimentalWarning`` comes from ``@experimental`` call sites. This
package re-exports nothing, and nothing in it is re-exported through
``openmed.compliance``: import each API from its submodule.
"""

__openmed_stability__ = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

"""Model identifiers advertised by the local privacy proxy.

The proxy serves one local model by default. Operators can declare the ids
that ``GET /v1/models`` advertises with ``OPENMED_PRIVACY_PROXY_MODELS``
(comma separated) or by passing ``models=`` to :func:`create_app`. The list is
metadata only: it never selects a backend and no transport is contacted to
produce it.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Final, Optional

PRIVACY_PROXY_MODELS_ENV_VAR: Final = "OPENMED_PRIVACY_PROXY_MODELS"
DEFAULT_MODEL: Final = "openmed-local"
_MAX_MODELS: Final = 256
_MAX_MODEL_ID_CHARS: Final = 200


def _validate_model_id(model_id: str) -> str:
    """Return a stripped model id, or raise when it cannot be advertised."""
    candidate = model_id.strip()
    if not candidate:
        raise ValueError(
            f"models ({PRIVACY_PROXY_MODELS_ENV_VAR}) must not contain an empty id"
        )
    if len(candidate) > _MAX_MODEL_ID_CHARS:
        raise ValueError(
            f"models ({PRIVACY_PROXY_MODELS_ENV_VAR}) must not list an id longer "
            f"than {_MAX_MODEL_ID_CHARS} characters"
        )
    if any(character.isspace() or ord(character) < 0x20 for character in candidate):
        raise ValueError(
            f"models ({PRIVACY_PROXY_MODELS_ENV_VAR}) must not contain whitespace "
            "or control characters"
        )
    return candidate


def resolve_models(models: Optional[Sequence[str]] = None) -> tuple[str, ...]:
    """Return the model ids the proxy advertises.

    Args:
        models: Explicit ids. ``None`` reads ``OPENMED_PRIVACY_PROXY_MODELS``;
            an empty sequence, or an empty value in that variable, advertises
            no model. When the variable is unset the single local model is
            advertised.

    Returns:
        Model ids in declaration order, without duplicates.

    Raises:
        ValueError: If a declared id is empty, too long, or contains
            whitespace or control characters, or if too many ids are listed.
    """
    if models is None:
        raw = os.getenv(PRIVACY_PROXY_MODELS_ENV_VAR)
        values = (
            [DEFAULT_MODEL]
            if raw is None
            else [part for part in raw.split(",") if part.strip()]
        )
    else:
        values = list(models)
    if len(values) > _MAX_MODELS:
        raise ValueError(
            f"models ({PRIVACY_PROXY_MODELS_ENV_VAR}) lists more than {_MAX_MODELS} ids"
        )
    resolved: list[str] = []
    for value in values:
        candidate = _validate_model_id(str(value))
        if candidate not in resolved:
            resolved.append(candidate)
    return tuple(resolved)


__all__ = [
    "DEFAULT_MODEL",
    "PRIVACY_PROXY_MODELS_ENV_VAR",
    "resolve_models",
]

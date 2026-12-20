"""Resolve clinical model settings without constructing an inference backend."""

import threading
from dataclasses import dataclass
from pathlib import Path

from openmed.core.errors import ConfigurationError, InputError
from openmed.core.model_registry import get_model_info
from openmed.utils.validation import validate_model_name


@dataclass(frozen=True)
class OpenMedNerConfig:
    """Clinical model selection and token projection settings.

    Attributes:
        model_name: Registry key, model ID or local checkpoint.
        confidence_threshold: Numeric cutoff or None for registry selection.
        overwrite_ents: Allow winners to replace intersecting entities.
        alignment_mode: Token alignment policy, strict, contract or expand.

    Raises:
        ConfigurationError: An option has an unsupported type or value.
    """

    model_name: str
    confidence_threshold: float | None
    overwrite_ents: bool
    alignment_mode: str

    def __post_init__(self):
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ConfigurationError("Supply a nonblank clinical model name.")
        if (
            type(self.overwrite_ents) is not bool
            or not isinstance(self.alignment_mode, str)
            or self.alignment_mode not in ("strict", "contract", "expand")
        ):
            raise ConfigurationError("Invalid overwrite_ents or alignment_mode.")
        if self.confidence_threshold is not None:
            _cutoff(self.confidence_threshold)


_EXTENSIONS = ("openmed_ner", "openmed_ner_report")
_registration_lock = threading.RLock()


def _register_extensions():
    from spacy.tokens import Doc

    with _registration_lock:
        for key in _EXTENSIONS:
            if Doc.has_extension(key) and any(
                x is not None for x in Doc.get_extension(key)
            ):
                raise ConfigurationError("Incompatible clinical NER extension.")
        for key in _EXTENSIONS:
            if not Doc.has_extension(key):
                Doc.set_extension(key, default=None)


def _resolve(name, org):
    try:
        name = validate_model_name(name)
        path = Path(name)
        if path.exists():
            return str(path.resolve()), None
        info = get_model_info(name)
        model = info.model_id if info else name if "/" in name else f"{org}/{name}"
        if Path(model).exists():
            return str(Path(model).resolve()), None
        return model, info or get_model_info(model)
    except (InputError, ValueError, RuntimeError, OSError):
        raise ConfigurationError("Invalid clinical model name.") from None


def _cutoff(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ConfigurationError("Supply a numeric confidence_threshold in [0, 1].")
    return float(value)

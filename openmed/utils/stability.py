"""Stability markers for experimental OpenMed APIs.

Stable OpenMed APIs follow the SemVer and deprecation policy. An experimental
API may change or be removed in a minor release until its feature reaches
general availability. Experimental surface is declared in two ways:

* A module-level ``__openmed_stability__`` dictionary literal, which release
  tooling reads statically with :func:`read_module_stability` without
  importing the module.
* The :func:`experimental` decorator on functions and classes, which records
  ``__openmed_stability__`` metadata on the object and emits one
  :class:`OpenMedExperimentalWarning` per feature per process.

Importing an experimental module never warns. Only calling a decorated
function, or instantiating a decorated class, does.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
import re
import threading
import warnings
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Final, TypeVar, cast

T = TypeVar("T")

__all__ = [
    "EXPERIMENTAL",
    "STABILITY_ATTRIBUTE",
    "OpenMedExperimentalWarning",
    "experimental",
    "read_module_stability",
]

EXPERIMENTAL: Final = "experimental"
STABILITY_ATTRIBUTE: Final = "__openmed_stability__"

_FEATURE_PATTERN: Final = re.compile(r"[a-z][a-z0-9_]*")
_VERSION_PATTERN: Final = re.compile(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?")

_warned_features: set[str] = set()
_warned_lock = threading.Lock()


class OpenMedExperimentalWarning(UserWarning):
    """Warning emitted the first time an experimental OpenMed feature is used.

    It subclasses :class:`UserWarning`, so Python shows it by default. Filter
    it by category to silence it, or turn it into an error to refuse
    experimental APIs::

        import warnings

        from openmed.utils.stability import OpenMedExperimentalWarning

        warnings.filterwarnings("ignore", category=OpenMedExperimentalWarning)
    """


def experimental(*, feature: str, since: str, ga_target: str) -> Callable[[T], T]:
    """Mark a function or class as an experimental OpenMed API.

    The decorated object carries read-only ``__openmed_stability__`` metadata
    with the ``level``, ``feature``, ``since`` and ``ga_target`` keys. The
    first call of any API marked with the same ``feature`` emits one
    :class:`OpenMedExperimentalWarning` for the whole process; later calls of
    that feature do not warn again. Classes warn on instantiation, not on
    definition or import; place the decorator above ``@dataclass`` so it
    wraps the generated ``__init__``. The warning names the feature and its
    GA target and never includes argument values.

    When a warning filter turns the warning into an error, every call raises
    and the decorated body does not run.

    Args:
        feature: Lower-case snake_case feature name, for example
            ``"private_learning"``.
        since: OpenMed ``MAJOR.MINOR`` or ``MAJOR.MINOR.PATCH`` version that
            first shipped the API.
        ga_target: OpenMed version in which general availability of the
            feature is planned.

    Returns:
        A decorator that preserves the wrapped callable's name, docstring,
        signature and, for classes, identity.

    Raises:
        ValueError: If ``feature`` is not snake_case or a version is not a
            dotted numeric version.
    """

    _require_match(feature, "feature", _FEATURE_PATTERN)
    _require_match(since, "since", _VERSION_PATTERN)
    _require_match(ga_target, "ga_target", _VERSION_PATTERN)
    metadata = MappingProxyType(
        {
            "level": EXPERIMENTAL,
            "feature": feature,
            "since": since,
            "ga_target": ga_target,
        }
    )
    message = (
        f"OpenMed {feature} APIs are experimental until general availability, "
        f"targeted for OpenMed {ga_target}, and may change or be removed in a "
        "minor release. Filter OpenMedExperimentalWarning to silence this "
        "warning."
    )

    def decorator(target: T) -> T:
        if isinstance(target, type):
            original_init = target.__init__
            # ``object.__init__`` rejects arguments once ``__init__`` is
            # overridden, so a class that only defines ``__new__`` (such as a
            # ``NamedTuple``) must not forward its constructor arguments to it.
            inherits_object_init = original_init is object.__init__

            @functools.wraps(original_init)
            def warned_init(self: Any, *args: Any, **kwargs: Any) -> None:
                _warn_once(feature, message)
                if not inherits_object_init:
                    original_init(self, *args, **kwargs)
                    return
                if (args or kwargs) and type(self).__new__ is object.__new__:
                    raise TypeError(f"{type(self).__qualname__}() takes no arguments")
                original_init(self)

            target.__init__ = warned_init  # type: ignore[misc]
            setattr(target, STABILITY_ATTRIBUTE, metadata)
            return target
        if not callable(target):
            raise TypeError("experimental can only decorate functions and classes")
        function = cast(Callable[..., Any], target)
        if inspect.iscoroutinefunction(function):

            @functools.wraps(function)
            async def warned_coroutine(*args: Any, **kwargs: Any) -> Any:
                _warn_once(feature, message)
                return await function(*args, **kwargs)

            wrapped: Callable[..., Any] = warned_coroutine
        else:

            @functools.wraps(function)
            def warned(*args: Any, **kwargs: Any) -> Any:
                _warn_once(feature, message)
                return function(*args, **kwargs)

            wrapped = warned
        setattr(wrapped, STABILITY_ATTRIBUTE, metadata)
        return cast(T, wrapped)

    return decorator


def read_module_stability(path: str | os.PathLike[str]) -> dict[str, str] | None:
    """Read a module's ``__openmed_stability__`` declaration without importing it.

    Only a top-level assignment counts; a declaration nested in a function,
    class or conditional block is ignored. When the module assigns the name
    more than once, the last assignment wins.

    Args:
        path: Path to a Python source file.

    Returns:
        The declared mapping, or ``None`` when the module has no top-level
        declaration.

    Raises:
        ValueError: If the declaration is not a literal ``dict`` of strings.
        SyntaxError: If the source file cannot be parsed.
    """

    source = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=os.fspath(path))
    declaration: dict[str, str] | None = None
    for statement in tree.body:
        value: ast.expr | None = None
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == STABILITY_ATTRIBUTE
            for target in statement.targets
        ):
            value = statement.value
        elif (
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == STABILITY_ATTRIBUTE
        ):
            value = statement.value
        if value is None:
            continue
        try:
            candidate = ast.literal_eval(value)
        except (SyntaxError, TypeError, ValueError, MemoryError, RecursionError):
            candidate = None
        if not isinstance(candidate, dict) or not all(
            isinstance(key, str) and isinstance(item, str)
            for key, item in candidate.items()
        ):
            raise ValueError(
                f"module-level {STABILITY_ATTRIBUTE} must be a literal dict of strings"
            )
        declaration = candidate
    return declaration


def _require_match(value: object, field: str, pattern: re.Pattern[str]) -> None:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ValueError(f"experimental {field} is not in the required format")


def _warn_once(feature: str, message: str) -> None:
    with _warned_lock:
        if feature in _warned_features:
            return
        _warned_features.add(feature)
    try:
        # Level 1 is this helper and level 2 the decorator wrapper, so level 3
        # attributes the warning to the caller of the experimental API.
        warnings.warn(message, OpenMedExperimentalWarning, stacklevel=3)
    except BaseException:
        # An "error" filter raised. Forget the feature so later calls raise too.
        with _warned_lock:
            _warned_features.discard(feature)
        raise


def _reset_experimental_warnings() -> None:
    """Forget which features have warned in this process, for tests only."""

    with _warned_lock:
        _warned_features.clear()

"""Deprecation helpers for intentionally retired public APIs."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from importlib import import_module
from threading import Lock
from typing import Any, Callable, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Any])

# Deprecated parameters this call chain already warned about. OpenMed forwards
# a caller's argument through several public layers; only the outermost warns.
_FORWARDED_PARAMETERS: ContextVar[frozenset[str]] = ContextVar(
    "openmed_forwarded_deprecated_parameters", default=frozenset()
)

__all__ = [
    "deprecated",
    "deprecated_attribute",
    "deprecated_module",
    "deprecated_parameter",
    "warn_deprecated",
]


def _validate_versions(since: str, remove_in: str) -> None:
    if not since.strip():
        raise ValueError("since must not be empty")
    if not remove_in.strip():
        raise ValueError("remove_in must not be empty")


SHIFT_DATES_NOTICE = 'shift_dates is deprecated since OpenMed 4.3 and will be removed in 5.0. Use method="shift_dates".'


def _message(name: str, since: str, remove_in: str, replacement: str | None) -> str:
    message = (
        f"{name} is deprecated since OpenMed {since} and is planned "
        f"for removal in {remove_in}."
    )
    if replacement:
        message += f" Use {replacement} instead."
    return message


def deprecated(
    *,
    since: str,
    remove_in: str,
    replacement: str | None = None,
    once: bool = False,
) -> Callable[[F], F]:
    """Mark a callable as deprecated and warn when it is used.

    The metadata is intentionally available on the decorated object for local
    documentation tools. The release API-surface differ recognizes the static
    ``@deprecated(...)`` decorator directly, without importing OpenMed.

    Args:
        since: First OpenMed version that warns about the callable.
        remove_in: Earliest release in which removal is planned.
        replacement: Optional fully qualified replacement callable.

        once: Emit at most one warning for this callable in the process.

    Returns:
        A decorator that preserves the wrapped callable's identity and signature.

    Raises:
        ValueError: If a required version string is empty.
    """

    _validate_versions(since, remove_in)

    def decorator(target: F) -> F:
        qualified_name = getattr(
            target, "__qualname__", getattr(target, "__name__", "API")
        )
        message = _message(qualified_name, since, remove_in, replacement)
        metadata = {
            "since": since,
            "remove_in": remove_in,
            "replacement": replacement,
        }

        lock = Lock()
        emitted = False

        def notify() -> None:
            nonlocal emitted
            if once:
                with lock:
                    if emitted:
                        return
                    emitted = True
            warnings.warn(message, DeprecationWarning, stacklevel=3)

        if isinstance(target, type):
            original_init = target.__init__

            @wraps(original_init)
            def warned_init(self: Any, *args: Any, **kwargs: Any) -> None:
                notify()
                original_init(self, *args, **kwargs)

            target.__init__ = warned_init  # type: ignore[method-assign]
            setattr(target, "__openmed_deprecated__", metadata)
            return target

        @wraps(target)
        def warned(*args: Any, **kwargs: Any) -> Any:
            notify()
            return target(*args, **kwargs)

        setattr(warned, "__openmed_deprecated__", metadata)
        return cast(F, warned)

    return decorator


@contextmanager
def _forwarded_parameter(parameter: str) -> Iterator[None]:
    """Keep nested OpenMed calls quiet about an argument the caller was warned about.

    The marker lives in a context variable, so threads and tasks that do not
    inherit this context still warn.
    """
    token = _FORWARDED_PARAMETERS.set(_FORWARDED_PARAMETERS.get() | {parameter})
    try:
        yield
    finally:
        _FORWARDED_PARAMETERS.reset(token)


def deprecated_parameter(
    parameter: str,
    /,
    *,
    since: str,
    remove_in: str,
    replacement: str | None = None,
    ignore_default: bool = False,
) -> Callable[[F], F]:
    """Warn when a caller explicitly supplies a deprecated parameter.

    Decorating a class warns when its constructor receives the parameter. This
    covers generated constructors, such as a dataclass field, and returns the
    same class with only its ``__init__`` wrapped. When OpenMed forwards the
    argument to another decorated callable, only the outermost call warns.

    Args:
        parameter: Name in the wrapped function, method or constructor signature.
        since: First OpenMed version that warns about the parameter.
        remove_in: Earliest release in which removal is planned.
        replacement: Optional replacement parameter or API name.
        ignore_default: Stay silent when the supplied value is the parameter's
            default object. Use it for callables that receive every argument
            whether or not the caller set it, such as MCP tool functions or
            dataclasses copied with ``dataclasses.replace``.

    Returns:
        A decorator that preserves the signature and the wrapped callable.

    Raises:
        ValueError: If either version is empty or the parameter does not exist.
    """
    _validate_versions(since, remove_in)

    def decorator(target: F) -> F:
        signature = inspect.signature(target)
        if parameter not in signature.parameters:
            raise ValueError(f"Unknown deprecated parameter {parameter!r}")
        default = signature.parameters[parameter].default
        keyword_only = (
            signature.parameters[parameter].kind is inspect.Parameter.KEYWORD_ONLY
        )
        qualified_name = getattr(target, "__qualname__", type(target).__qualname__)
        message = _message(
            f"Parameter {parameter!r} of {qualified_name}",
            since,
            remove_in,
            replacement,
        )

        def warn_if_supplied(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
            if parameter in _FORWARDED_PARAMETERS.get():
                return False
            if keyword_only and parameter not in kwargs:
                # Skip binding on hot paths that never pass the parameter.
                return False
            try:
                arguments = signature.bind(*args, **kwargs).arguments
            except TypeError:
                # Let the wrapped function raise its usual argument error.
                return False
            if parameter not in arguments:
                return False
            if ignore_default and arguments[parameter] is default:
                return False
            warnings.warn(message, DeprecationWarning, stacklevel=3)
            return True

        if inspect.isclass(target):
            original_init = target.__init__

            @wraps(original_init)
            def warned_init(self: Any, *args: Any, **kwargs: Any) -> None:
                if not warn_if_supplied(args, kwargs):
                    original_init(self, *args, **kwargs)
                    return
                with _forwarded_parameter(parameter):
                    original_init(self, *args, **kwargs)

            target.__init__ = warned_init  # type: ignore[misc]
            return target

        if inspect.iscoroutinefunction(target):

            @wraps(target)
            async def warned_async(*args: Any, **kwargs: Any) -> Any:
                if not warn_if_supplied(args, kwargs):
                    return await target(*args, **kwargs)
                with _forwarded_parameter(parameter):
                    return await target(*args, **kwargs)

            return cast(F, warned_async)

        @wraps(target)
        def warned(*args: Any, **kwargs: Any) -> Any:
            if not warn_if_supplied(args, kwargs):
                return target(*args, **kwargs)
            with _forwarded_parameter(parameter):
                return target(*args, **kwargs)

        return cast(F, warned)

    return decorator


class _DeprecatedAttribute:
    def __init__(self, replacement: str, since: str, remove_in: str) -> None:
        self.replacement = replacement
        self.since = since
        self.remove_in = remove_in
        # Replaced with the owner-qualified name when assigned in a class body.
        self.message = _message("This attribute alias", since, remove_in, replacement)

    def __set_name__(self, owner: type, name: str) -> None:
        if name == self.replacement:
            raise ValueError("Deprecated attribute must alias a different attribute")
        self.message = _message(
            f"{owner.__qualname__}.{name}", self.since, self.remove_in, self.replacement
        )

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        warnings.warn(self.message, DeprecationWarning, stacklevel=2)
        return getattr(instance, self.replacement)

    def __set__(self, instance: Any, value: Any) -> None:
        warnings.warn(self.message, DeprecationWarning, stacklevel=2)
        setattr(instance, self.replacement, value)

    def __delete__(self, instance: Any) -> None:
        warnings.warn(self.message, DeprecationWarning, stacklevel=2)
        delattr(instance, self.replacement)


def deprecated_attribute(
    replacement: str, /, *, since: str, remove_in: str
) -> _DeprecatedAttribute:
    """Create a warning alias for another instance attribute on the same class.

    Args:
        replacement: Name of the attribute that handles reads, writes and deletion.
        since: First OpenMed version that warns about the alias.
        remove_in: Earliest release in which removal is planned.

    Returns:
        A descriptor to assign to the old attribute name in the class body.

    Raises:
        ValueError: If either version is empty or replacement is not a name.
    """
    _validate_versions(since, remove_in)
    if not replacement.isidentifier():
        raise ValueError("replacement must be an attribute name")
    return _DeprecatedAttribute(replacement, since, remove_in)


def deprecated_module(
    module: str,
    /,
    *,
    since: str,
    remove_in: str,
    replacement: str,
    warn_on_import: bool = False,
) -> Callable[[str], Any]:
    """Build a module ``__getattr__`` that warns and forwards to a new module.

    Args:
        module: Name of the old module, typically ``__name__``.
        since: First OpenMed version that warns about the old import path.
        remove_in: Earliest release in which removal is planned.
        replacement: Absolute import path of the new module.
        warn_on_import: Warn when the alias is installed, once per module load.

    Returns:
        A lazy getter that returns the original object from the new module.

    Raises:
        ValueError: If either version is empty or the replacement path is invalid.
    """
    _validate_versions(since, remove_in)
    if replacement == module or not all(
        part.isidentifier() for part in replacement.split(".")
    ):
        raise ValueError("replacement must name a different absolute module")
    message = _message(module, since, remove_in, replacement)

    if warn_on_import:
        # Frame 2 is the deprecated module body; frame 3 is the importer once
        # the warnings machinery skips the importlib bootstrap frames. Naming
        # the importer keeps the warning visible under the default filters.
        warnings.warn(message, DeprecationWarning, stacklevel=3)

    def __getattr__(name: str) -> Any:
        if not name.startswith("__"):
            target = import_module(replacement)
            try:
                value = getattr(target, name)
            except AttributeError:
                pass
            else:
                if not warn_on_import:
                    warnings.warn(message, DeprecationWarning, stacklevel=2)
                return value
        raise AttributeError(f"module {module!r} has no attribute {name!r}")

    return __getattr__


def warn_deprecated(
    code: str,
    since: str,
    remove_in: str,
    *,
    replacement: str | None = None,
    stacklevel: int = 1,
) -> None:
    """Emit a coded warning for a setting, response shape or other non-symbol API.

    Args:
        code: Stable, application-assigned identifier, prefixed as ``[code]``.
        since: First OpenMed version that emits this warning.
        remove_in: Earliest release in which removal is planned.
        replacement: Optional replacement setting or API name.
        stacklevel: Frame to attribute the warning to, counted from the caller
            of this function as in :func:`warnings.warn`. The default names the
            caller. Library code that warns on behalf of its own caller should
            pass ``2`` so that the default warning filters show the warning in
            application code.

    Raises:
        ValueError: If the code or either version is empty, or ``stacklevel``
            is less than 1.
    """
    _validate_versions(since, remove_in)
    if not code.strip():
        raise ValueError("code must not be empty")
    if stacklevel < 1:
        raise ValueError("stacklevel must be at least 1")
    warnings.warn(
        _message(f"[{code}] This behavior", since, remove_in, replacement),
        DeprecationWarning,
        stacklevel=stacklevel + 1,
    )

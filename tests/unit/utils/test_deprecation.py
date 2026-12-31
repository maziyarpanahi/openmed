"""Tests for intentional public API deprecation metadata and warnings."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import sys
import threading
import warnings
from types import ModuleType

import pytest

from openmed.utils import deprecated
from openmed.utils.deprecation import (
    deprecated_attribute,
    deprecated_module,
    deprecated_parameter,
    warn_deprecated,
)


def test_deprecated_function_warns_and_preserves_metadata():
    @deprecated(since="1.9", remove_in="2.0", replacement="modern")
    def legacy(value: str) -> str:
        """Return the supplied value."""

        return value

    with pytest.warns(DeprecationWarning, match="Use modern instead"):
        assert legacy("value") == "value"

    assert legacy.__name__ == "legacy"
    assert legacy.__openmed_deprecated__ == {
        "since": "1.9",
        "remove_in": "2.0",
        "replacement": "modern",
    }


def test_deprecated_class_warns_without_replacing_class_identity():
    @deprecated(since="1.9", remove_in="2.0")
    class Legacy:
        """Small deprecated class fixture."""

        def __init__(self, value: str) -> None:
            self.value = value

    with pytest.warns(DeprecationWarning, match="Legacy is deprecated"):
        instance = Legacy("value")

    assert isinstance(instance, Legacy)
    assert instance.value == "value"


def test_deprecated_rejects_empty_version(subtests):
    for keyword in ["since", "remove_in"]:
        with subtests.test(keyword=keyword):
            arguments = {"since": "1.9", "remove_in": "2.0"}
            arguments[keyword] = " "

            with pytest.raises(ValueError, match=keyword):
                deprecated(**arguments)


@pytest.mark.parametrize("args, kwargs", [((None,), {}), ((), {"legacy": False})])
def test_deprecated_parameter_warns_only_when_supplied(args, kwargs):
    def query(legacy=True, *, mode="safe"):
        return legacy, mode

    wrapped = deprecated_parameter(
        "legacy", since="4.3", remove_in="5.0", replacement="mode"
    )(query)

    assert inspect.signature(wrapped) == inspect.signature(query)
    assert inspect.unwrap(wrapped) is query
    assert wrapped.__qualname__ == query.__qualname__
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert wrapped(mode="safe") == (True, "safe")
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            wrapped(False, unknown=True)
    with pytest.warns(
        DeprecationWarning, match=r"'legacy'.*4\.3.*5\.0.*Use mode instead"
    ) as caught:
        assert wrapped(*args, **kwargs) == query(*args, **kwargs)
    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_deprecated_parameter_preserves_async_methods():
    class Client:
        @deprecated_parameter("flag", since="4.3", remove_in="5.0")
        async def query(self, flag=False, /):
            return flag

    query = Client().query
    assert inspect.iscoroutinefunction(query)
    assert str(inspect.signature(query)) == "(flag=False, /)"
    with pytest.warns(DeprecationWarning, match="'flag'") as caught:
        assert asyncio.run(query(True)) is True
    assert len(caught) == 1


def _deprecations(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    return value, [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_deprecated_parameter_on_a_class_wraps_only_its_constructor():
    @deprecated_parameter("old", since="4.3", remove_in="5.0", replacement="new")
    @dataclasses.dataclass(frozen=True)
    class Config:
        new: int = 0
        old: bool | None = None

    config, caught = _deprecations(lambda: Config(old=True))
    assert isinstance(config, Config) and config.old is True
    assert len(caught) == 1 and caught[0].filename == __file__
    assert "Parameter 'old' of " in str(caught[0].message)
    assert "Use new instead." in str(caught[0].message)
    assert list(inspect.signature(Config).parameters) == ["new", "old"]
    assert [field.name for field in dataclasses.fields(Config)] == ["new", "old"]
    # A strict constructor still warns for an explicit default.
    assert len(_deprecations(lambda: Config(old=None))[1]) == 1
    assert _deprecations(lambda: Config(new=1))[1] == []


def test_ignore_default_stays_quiet_for_the_default_object():
    @deprecated_parameter("old", since="4.3", remove_in="5.0", ignore_default=True)
    @dataclasses.dataclass(frozen=True)
    class Config:
        new: int = 0
        old: bool | None = None

    config = Config()
    for quiet in (
        lambda: Config(old=None),
        lambda: dataclasses.replace(config, new=2),
    ):
        assert _deprecations(quiet)[1] == []
    for value in (True, False):
        assert len(_deprecations(lambda: Config(old=value))[1]) == 1


def test_forwarded_argument_warns_only_at_the_outermost_call():
    @deprecated_parameter("old", since="4.3", remove_in="5.0")
    def inner(*, old=None):
        return old

    @deprecated_parameter("old", since="4.3", remove_in="5.0")
    def outer(*, old=None):
        return inner(old=old)

    value, caught = _deprecations(lambda: outer(old=True))
    assert value is True
    assert len(caught) == 1 and "outer" in str(caught[0].message)
    assert caught[0].filename == __file__
    # The forwarding marker ends with the call.
    assert len(_deprecations(lambda: inner(old=True))[1]) == 1


def test_forwarding_follows_the_context_into_worker_threads():
    @deprecated_parameter("old", since="4.3", remove_in="5.0")
    def inner(*, old=None):
        return old

    @deprecated_parameter("old", since="4.3", remove_in="5.0")
    async def copied(*, old=None):
        return await asyncio.to_thread(inner, old=old)

    @deprecated_parameter("old", since="4.3", remove_in="5.0")
    def fresh(*, old=None):
        thread = threading.Thread(target=inner, kwargs={"old": old})
        thread.start()
        thread.join()

    async def caller():
        return await copied(old=True)

    assert len(_deprecations(lambda: asyncio.run(caller()))[1]) == 1
    # A thread without the caller's context does not know about the warning.
    assert len(_deprecations(lambda: fresh(old=True))[1]) == 2


def test_keyword_only_parameter_skips_binding_but_still_warns():
    calls = []

    @deprecated_parameter("old", since="4.3", remove_in="5.0")
    def run(text, *, old=None, new=None):
        calls.append((text, old, new))

    assert _deprecations(lambda: run("a", new=1))[1] == []
    assert len(_deprecations(lambda: run("b", old=True))[1]) == 1
    assert calls == [("a", None, 1), ("b", True, None)]


def test_deprecated_parameter_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown deprecated parameter 'missing'"):
        deprecated_parameter("missing", since="4.3", remove_in="5.0")(lambda: None)


def test_deprecated_attribute_forwards_reads_writes_and_deletion():
    class Record:
        __slots__ = ("current",)
        old = deprecated_attribute("current", since="4.3", remove_in="5.0")

    record = Record()
    value = object()
    match = r"Record\.old.*4\.3.*5\.0.*Use current instead"
    with pytest.warns(DeprecationWarning, match=match) as write:
        record.old = value
    assert record.current is value
    with pytest.warns(DeprecationWarning, match=match) as read:
        assert record.old is value
    with pytest.warns(DeprecationWarning, match=match) as deletion:
        del record.old
    assert len(write) == len(read) == len(deletion) == 1
    assert not hasattr(record, "current")


def test_deprecated_module_warns_and_returns_the_same_export(monkeypatch):
    target = ModuleType("example_current")
    target.export = object()
    monkeypatch.setitem(sys.modules, target.__name__, target)
    legacy = ModuleType("example_legacy")
    legacy.__getattr__ = deprecated_module(
        legacy.__name__, since="4.3", remove_in="5.0", replacement=target.__name__
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(AttributeError, match="example_legacy.*missing"):
            legacy.missing
        assert not hasattr(legacy, "__path__")
    with pytest.warns(
        DeprecationWarning, match=r"example_legacy.*4\.3.*5\.0.*example_current"
    ) as caught:
        assert legacy.export is target.export
    assert len(caught) == 1


def test_warn_deprecated_reports_a_stable_code():
    with pytest.warns(
        DeprecationWarning, match=r"^\[old_config\].*4\.3.*5\.0.*Use new_config instead"
    ) as caught:
        warn_deprecated("old_config", "4.3", "5.0", replacement="new_config")
    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_warn_deprecated_attributes_library_warnings_to_the_application():
    def load_legacy_setting():
        warn_deprecated("old_config", "4.3", "5.0", stacklevel=2)

    with pytest.warns(DeprecationWarning, match=r"^\[old_config\]") as caught:
        load_legacy_setting()
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert caught[0].lineno == inspect.currentframe().f_lineno - 3
    with pytest.raises(ValueError, match="stacklevel"):
        warn_deprecated("old_config", "4.3", "5.0", stacklevel=0)


def test_deprecated_attribute_assigned_after_class_creation_still_warns():
    class Record:
        pass

    Record.old = deprecated_attribute("current", since="4.3", remove_in="5.0")
    record = Record()
    record.current = 1
    with pytest.warns(DeprecationWarning, match="Use current instead") as caught:
        assert record.old == 1
    assert len(caught) == 1

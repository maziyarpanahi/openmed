"""Every public name in ``openmed.training.federated`` has one definition.

Two modules of the package that export the same name for different objects
make ``from ... import Name`` mean different things depending on the module.
A module may re-export another module's object under its name; it may not
define a second one.
"""

from __future__ import annotations

import importlib
import pkgutil
import types
import warnings
from collections.abc import Iterable

import openmed.training.federated as federated


def _conflicting_names(modules: Iterable[types.ModuleType]) -> list[str]:
    """Return the public names that two modules bind to different objects."""

    bound: dict[str, object] = {}
    conflicts: set[str] = set()
    for module in modules:
        for name in getattr(module, "__all__", ()):
            value = getattr(module, name)
            if name in bound and bound[name] is not value:
                conflicts.add(name)
            bound.setdefault(name, value)
    return sorted(conflicts)


def _package_modules() -> list[types.ModuleType]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [
            importlib.import_module(f"{federated.__name__}.{info.name}")
            for info in pkgutil.iter_modules(federated.__path__)
        ]


def test_public_names_have_one_definition_across_the_package() -> None:
    modules = _package_modules()
    names = {module.__name__.rsplit(".", 1)[-1] for module in modules}
    assert {"contribution_verifier", "coordinator", "mechanism_compatibility"} <= names
    assert _conflicting_names(modules) == []


def test_a_second_definition_is_reported_and_a_re_export_is_not() -> None:
    # Negative control: equal strings built separately are distinct objects,
    # like two modules that each define the same constant.
    owner = types.ModuleType("owner")
    owner.__all__ = ["SCHEMA", "Record"]
    owner.SCHEMA = "".join(("openmed.", "schema.v1"))
    owner.Record = type("Record", (), {})
    copy = types.ModuleType("copy")
    copy.__all__ = ["SCHEMA", "Record"]
    copy.SCHEMA = "".join(("openmed.schema", ".v1"))
    copy.Record = type("Record", (), {})
    importer = types.ModuleType("importer")
    importer.__all__ = ["SCHEMA", "Record"]
    importer.SCHEMA = owner.SCHEMA
    importer.Record = owner.Record

    assert owner.SCHEMA == copy.SCHEMA
    assert _conflicting_names([owner, copy]) == ["Record", "SCHEMA"]
    assert _conflicting_names([owner, importer]) == []

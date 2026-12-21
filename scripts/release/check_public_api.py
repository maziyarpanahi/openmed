#!/usr/bin/env python3
"""Guard the public API surface against unannounced backwards-incompatible changes.

This tool snapshots the public API surface of ``openmed`` -- the names exported
through ``openmed.__all__`` plus the ``__all__`` exports of its public
subpackages, together with the signatures of public callables -- into a
committed baseline JSON file. On every run it recaptures the current surface and
diffs it against the baseline.

Changes are classified into three buckets:

* **Additions** -- a new exported name, or a new module gaining exports. These
  are always backwards compatible and never fail the check.
* **Breaking changes** -- a removed export, a member changing kind (for example a
  function becoming a class), or a callable losing/renaming/reordering
  parameters or making a previously optional parameter required. These fail the
  check *unless* they are recorded as intentional in the deprecation allowlist.
* **Experimental changes** -- any change to a member the baseline records as
  experimental, and any experimental addition. They are reported under their
  own heading and never fail the check.

Every member carries a stability level. A member is experimental when the
module that exports it, or the module that defines it, or one of their parent
packages, declares the module-level ``__openmed_stability__`` literal with level
``experimental``, or when its definition is decorated with ``@experimental``.
Both markers are read from source with :mod:`ast`; the imported object is used
only to locate the module that defines it. Re-marking a baselined stable member
as experimental is itself a breaking change, which fails unless the allowlist
names it under ``experimental_reclassifications``.

The deprecation policy lives in ``docs/compliance/api-deprecation-policy.md`` and
intentional breaks are recorded in ``scripts/release/public_api_allowlist.json``.
The baseline records ``"stability": "experimental"`` on experimental members
only; a member without the field is stable, so older baselines stay valid.
Regenerate the baseline with ``--update`` once a break has been announced and
allowlisted, or when adding new public surface.

The implementation is stdlib-only (``ast``/``inspect``) so it can run as a
lightweight CI policy gate without importing heavy optional dependencies.
"""

from __future__ import annotations

import argparse
import ast
import enum
import importlib
import inspect
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Iterable, Mapping, Sequence, get_origin

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = ROOT / "scripts" / "release" / "public_api_baseline.json"
DEFAULT_ALLOWLIST = ROOT / "scripts" / "release" / "public_api_allowlist.json"

# A direct ``python scripts/release/check_public_api.py`` invocation otherwise
# puts only ``scripts/release`` at the front of ``sys.path``.  Pin imports to
# the checkout being checked instead of an unrelated editable installation.
root_string = str(ROOT)
if root_string in sys.path:
    sys.path.remove(root_string)
sys.path.insert(0, root_string)

TOP_LEVEL_PACKAGE = "openmed"
MULTIMODAL_PACKAGE = "openmed.multimodal"

# Public subpackages whose ``__all__`` exports form part of the supported
# surface. Private helpers, backend shims, and dependency-heavy internals are
# intentionally excluded; only stable, documented namespaces belong here.
PUBLIC_SUBPACKAGES: tuple[str, ...] = (
    "openmed.core",
    "openmed.processing",
    "openmed.utils",
    "openmed.clinical",
    "openmed.eval",
    "openmed.risk",
    "openmed.interop",
    "openmed.interop.fhir",
    "openmed.interop.omop",
    "openmed.interop.lineage",
    "openmed.agent",
    "openmed.agent.permissions",
    "openmed.agent.approvals",
    "openmed.agent.workflows",
    "openmed.agent.security",
    "openmed.agent.tools",
    "openmed.mcp",
    "openmed.structured",
    "openmed.mlx",
    "openmed.multimodal",
    "openmed.ner",
    "openmed.zero_shot",
    "openmed.compliance",
)

# Experimental packages. They and every non-private module below them that
# declares ``__all__`` are captured, and their members are recorded as
# experimental. A package that is not in the checkout is skipped.
EXPERIMENTAL_PACKAGES: tuple[str, ...] = (
    "openmed.training.federated",
    "openmed.compliance.governance",
)

# Schema version for the baseline document. Bump when the capture format changes
# in a way that older baselines cannot be diffed against. The optional
# per-member ``stability`` field is backwards compatible: a member without it
# is stable.
SCHEMA_VERSION = 1

STABLE = "stable"
EXPERIMENTAL = "experimental"
STABILITY_LEVELS: frozenset[str] = frozenset({STABLE, EXPERIMENTAL})
STABILITY_ATTRIBUTE = "__openmed_stability__"
EXPERIMENTAL_DECORATOR = "experimental"
RECLASSIFICATIONS_KEY = "experimental_reclassifications"

# Bounds the static walk through chained ``from ... import`` re-exports.
_MAX_REEXPORT_DEPTH = 16


@dataclass(frozen=True)
class MemberSnapshot:
    """A captured public member: kind, callable signature and stability level."""

    name: str
    kind: str
    signature: str | None
    stability: str = STABLE


@dataclass(frozen=True)
class SurfaceSnapshot:
    """The captured public surface for a single module namespace."""

    module: str
    members: tuple[MemberSnapshot, ...]


@dataclass(frozen=True)
class Change:
    """A single classified difference between baseline and current surface."""

    module: str
    name: str
    # "added" | "removed" | "kind_changed" | "signature_changed"
    # | "stability_changed"
    kind: str
    breaking: bool
    detail: str
    # True when the change concerns a member without a compatibility promise:
    # one the baseline records as experimental, or an experimental addition.
    # Experimental changes are reported but never fail the check.
    experimental: bool = False

    @property
    def location(self) -> str:
        return f"{self.module}.{self.name}"


def _member_kind(obj: Any) -> str:
    """Classify a member into a coarse, stable kind label."""

    if obj is Any or get_origin(obj) is not None:
        # ``Any``, PEP 585 aliases and ``typing`` aliases changed their answers to
        # ``inspect.isclass`` across supported Python releases.  They are a
        # distinct public-API construct, not runtime classes or callables.
        return "type_alias"
    if inspect.isclass(obj):
        return "class"
    if inspect.isfunction(obj) or inspect.isbuiltin(obj) or inspect.ismethod(obj):
        return "function"
    if inspect.ismodule(obj):
        return "module"
    if callable(obj):
        return "callable"
    return "constant"


def _member_signature(obj: Any, kind: str) -> str | None:
    """Return a normalized signature string for callables, else ``None``.

    Default *values* are deliberately dropped and only the presence of a default
    is recorded (as ``=...``). A changed default value is not a source-breaking
    change, while adding or removing a parameter -- or making an optional
    parameter required -- is. Capturing only defaultedness keeps the baseline
    stable against harmless default tweaks while still catching real breaks.
    """

    if kind not in {"class", "function", "callable"}:
        return None
    if kind == "class" and issubclass(obj, enum.Enum):
        # ``inspect.signature`` exposes the Enum metaclass construction API on
        # Python 3.10/3.11 and ``(*values)`` on Python 3.12.  Public enum
        # subclasses have the stable lookup contract ``EnumType(value)``.
        return "(value)"
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return None

    parts: list[str] = []
    for parameter in signature.parameters.values():
        rendered = parameter.name
        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            rendered = f"*{parameter.name}"
        elif parameter.kind == inspect.Parameter.VAR_KEYWORD:
            rendered = f"**{parameter.name}"
        elif parameter.kind == inspect.Parameter.KEYWORD_ONLY:
            rendered = f"kw:{parameter.name}"
        elif parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
            rendered = f"po:{parameter.name}"
        if parameter.default is not inspect.Parameter.empty:
            rendered += "=..."
        parts.append(rendered)
    return "(" + ", ".join(parts) + ")"


def _static_exports(module_name: str) -> tuple[str, ...] | None:
    """Read a module's literal ``__all__`` from its source with :mod:`ast`.

    The supported namespaces use literal lists.  Returning ``None`` for a
    missing or dynamic declaration lets :func:`capture_module` fall back to the
    imported module without treating parser limitations as API removals.
    """

    source_path = _module_source_path(module_name)
    if source_path is None:
        return None
    try:
        tree = ast.parse(
            source_path.read_text(encoding="utf-8"), filename=str(source_path)
        )
    except (OSError, SyntaxError, TypeError, UnicodeError):
        return None

    exported: tuple[str, ...] | None = None
    for statement in tree.body:
        value: ast.expr | None = None
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "__all__"
            for target in statement.targets
        ):
            value = statement.value
        elif (
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == "__all__"
        ):
            value = statement.value
        if value is None:
            continue
        try:
            candidate = ast.literal_eval(value)
        except (SyntaxError, TypeError, ValueError):
            return None
        if not isinstance(candidate, (list, tuple)) or not all(
            isinstance(name, str) for name in candidate
        ):
            return None
        exported = tuple(candidate)
    return exported


def _module_source_path(module_name: str) -> Path | None:
    """Return the checkout source file of ``module_name``, if there is one."""

    base = ROOT.joinpath(*module_name.split("."))
    init_path = base / "__init__.py"
    if init_path.is_file():
        return init_path
    module_path = base.with_suffix(".py")
    if module_path.is_file():
        return module_path
    return None


_COLUMN_ZERO_DEFINITION = re.compile(
    r"^(?:(?:async[ \t]+)?def|class)[ \t]+(\w+)|^(\w+)[ \t]*(?::[^=\n]*)?=(?!=)",
    re.MULTILINE,
)


def _is_experimental_decorator(decorator: ast.expr) -> bool:
    """Recognise ``@experimental(...)`` the way ``@deprecated`` is recognised."""

    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Name):
        return target.id == EXPERIMENTAL_DECORATOR
    if isinstance(target, ast.Attribute):
        return target.attr == EXPERIMENTAL_DECORATOR
    return False


class StabilityResolver:
    """Classify public members as stable or experimental from source.

    The module-level ``__openmed_stability__`` literal and ``@experimental``
    decorators are read with :mod:`ast`; the runtime ``__openmed_stability__``
    attribute is never consulted. An imported object, when one is available,
    only locates the module that defines it. Sources are cached for the
    lifetime of one resolver, so create a new resolver for each capture.
    """

    def __init__(self) -> None:
        self._paths: dict[str, Path | None] = {}
        self._sources: dict[Path, str | None] = {}
        self._trees: dict[Path, ast.Module | None] = {}
        self._levels: dict[Path, str | None] = {}
        self._defined: dict[Path, frozenset[str]] = {}

    def _column_zero_names(self, path: Path, source: str) -> frozenset[str]:
        if path not in self._defined:
            self._defined[path] = frozenset(
                function or assigned
                for function, assigned in _COLUMN_ZERO_DEFINITION.findall(source)
            )
        return self._defined[path]

    def _path(self, module_name: str) -> Path | None:
        if module_name not in self._paths:
            self._paths[module_name] = _module_source_path(module_name)
        return self._paths[module_name]

    def _source(self, path: Path) -> str | None:
        if path not in self._sources:
            try:
                self._sources[path] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                self._sources[path] = None
        return self._sources[path]

    def _tree(self, path: Path) -> ast.Module | None:
        if path not in self._trees:
            source = self._source(path)
            try:
                tree = None if source is None else ast.parse(source, filename=str(path))
            except SyntaxError:
                tree = None
            self._trees[path] = tree
        return self._trees[path]

    def declared_level(self, module_name: str) -> str | None:
        """Return the ``level`` a module declares in ``__openmed_stability__``.

        Only a top-level assignment counts, and the last one wins, matching
        ``openmed.utils.stability.read_module_stability``.

        Args:
            module_name: Dotted module name resolved against the checkout.

        Returns:
            The declared level, or ``None`` when the module has no source in
            the checkout or no top-level declaration.

        Raises:
            ValueError: If the declaration is not a literal dict of strings.
        """

        path = self._path(module_name)
        if path is None:
            return None
        if path not in self._levels:
            self._levels[path] = self._read_level(module_name, path)
        return self._levels[path]

    def _read_level(self, module_name: str, path: Path) -> str | None:
        source = self._source(path)
        if source is None or STABILITY_ATTRIBUTE not in source:
            return None
        tree = self._tree(path)
        if tree is None:
            return None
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
                    f"{module_name} must declare {STABILITY_ATTRIBUTE} as a "
                    "literal dict of strings"
                )
            declaration = candidate
        return None if declaration is None else declaration.get("level")

    def namespace_is_experimental(self, module_name: str) -> bool:
        """Return whether a module or one of its parent packages is experimental.

        Ancestry follows the dotted module path, so a sibling module such as
        ``openmed.training.federated_metrics`` never inherits the declaration
        of the ``openmed.training.federated`` package.
        """

        parts = module_name.split(".")
        return any(
            self.declared_level(".".join(parts[:end])) == EXPERIMENTAL
            for end in range(len(parts), 0, -1)
        )

    def _definition_node(
        self, module_name: str, name: str
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | None:
        path = self._path(module_name)
        if path is None:
            return None
        source = self._source(path)
        if source is None or EXPERIMENTAL_DECORATOR not in source:
            return None
        tree = self._tree(path)
        if tree is None:
            return None
        found = None
        for statement in tree.body:
            if (
                isinstance(
                    statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                )
                and statement.name == name
            ):
                found = statement
        return found

    def is_decorated_experimental(self, module_name: str, name: str) -> bool:
        """Return whether ``module_name`` defines ``name`` with ``@experimental``."""

        node = self._definition_node(module_name, name)
        return node is not None and any(
            _is_experimental_decorator(decorator) for decorator in node.decorator_list
        )

    def _import_source(self, module_name: str, statement: ast.ImportFrom) -> str:
        if statement.level == 0:
            return statement.module or ""
        path = self._path(module_name)
        package = module_name
        if path is None or path.name != "__init__.py":
            package = module_name.rpartition(".")[0]
        for _ in range(statement.level - 1):
            package = package.rpartition(".")[0]
        if statement.module:
            return f"{package}.{statement.module}" if package else statement.module
        return package

    def static_definition(
        self, module_name: str, name: str, depth: int = 0
    ) -> tuple[str, str]:
        """Follow ``from ... import`` re-exports to where ``name`` is bound.

        Args:
            module_name: Module that exports ``name``.
            name: Exported name.
            depth: Current re-export depth, bounded internally.

        Returns:
            ``(module, name)`` of the last binding found in the checkout. When
            the binding cannot be followed statically (a lazy ``__getattr__``,
            a third-party import, or an unparsable source), the exporting
            module itself is returned.
        """

        path = self._path(module_name)
        if path is None or depth >= _MAX_REEXPORT_DEPTH:
            return module_name, name
        source = self._source(path)
        if source is None or name in self._column_zero_names(path, source):
            # A column-zero definition ends the chain without parsing the
            # module; most re-exported constants are defined this way.
            return module_name, name
        tree = self._tree(path)
        if tree is None:
            return module_name, name
        # ``None`` means bound locally; a pair is the ``from`` import source.
        imported: tuple[str, str] | None = None
        for statement in tree.body:
            if isinstance(
                statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                if statement.name == name:
                    imported = None
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                targets = (
                    statement.targets
                    if isinstance(statement, ast.Assign)
                    else [statement.target]
                )
                if any(
                    isinstance(target, ast.Name) and target.id == name
                    for target in targets
                ):
                    imported = None
            elif isinstance(statement, ast.ImportFrom):
                for alias in statement.names:
                    if (alias.asname or alias.name) == name:
                        imported = (
                            self._import_source(module_name, statement),
                            alias.name,
                        )
        if imported is None:
            return module_name, name
        source_module, source_name = imported
        submodule = f"{source_module}.{source_name}"
        if self._path(submodule) is not None:
            # ``from package import submodule`` binds a module object.
            return submodule, source_name
        if self._path(source_module) is None:
            return module_name, name  # not in the checkout, e.g. third party
        return self.static_definition(source_module, source_name, depth + 1)

    def definition(self, module_name: str, name: str, obj: Any) -> tuple[str, str]:
        """Locate the module and name that define an exported member.

        A module object is its own definition. A function or class names its
        defining module in ``__module__``, which ``functools.wraps`` preserves
        for decorated callables; when that module is in the checkout it wins.
        Otherwise the re-export chain is followed statically.
        """

        if inspect.ismodule(obj):
            return obj.__name__, name
        try:
            defining_module = getattr(obj, "__module__", None)
            defining_name = getattr(obj, "__name__", None)
        except Exception:
            defining_module = defining_name = None
        if (
            (inspect.isclass(obj) or inspect.isfunction(obj))
            and isinstance(defining_module, str)
            and isinstance(defining_name, str)
            and self._path(defining_module) is not None
        ):
            return defining_module, defining_name
        return self.static_definition(module_name, name)

    def member_stability(
        self, module_name: str, name: str, obj: Any = None, *, available: bool = True
    ) -> str:
        """Classify one exported member as ``stable`` or ``experimental``.

        Args:
            module_name: Module whose ``__all__`` exports the member.
            name: Exported name.
            obj: The imported object, used only to locate its definition.
            available: ``False`` when the object could not be imported; the
                definition is then located statically.

        Returns:
            ``"experimental"`` when the exporting or defining module, or a
            parent package of either, declares the experimental level, or when
            the definition is decorated with ``@experimental``; else
            ``"stable"``.
        """

        if self.namespace_is_experimental(module_name):
            return EXPERIMENTAL
        if available:
            defining_module, defining_name = self.definition(module_name, name, obj)
        else:
            defining_module, defining_name = self.static_definition(module_name, name)
        if defining_module != module_name and self.namespace_is_experimental(
            defining_module
        ):
            return EXPERIMENTAL
        if self.is_decorated_experimental(defining_module, defining_name):
            return EXPERIMENTAL
        return STABLE


def capture_module(
    module_name: str, resolver: StabilityResolver | None = None
) -> SurfaceSnapshot | None:
    """Capture the public members of ``module_name`` via its ``__all__``.

    Returns ``None`` when the module cannot be imported (an optional backend is
    missing, for example) so that environments without every extra installed do
    not report spurious removals. Each member records its stability level.
    """

    if resolver is None:
        resolver = StabilityResolver()
    try:
        module = importlib.import_module(module_name)
    except Exception:  # pragma: no cover - depends on optional extras
        return None

    exported = _static_exports(module_name)
    if exported is None:
        exported = getattr(module, "__all__", None)
    if exported is None:
        return SurfaceSnapshot(module=module_name, members=())

    members: list[MemberSnapshot] = []
    for name in sorted(dict.fromkeys(exported)):
        try:
            obj = getattr(module, name)
        except Exception:
            # Keep declared exports in the snapshot even when an optional
            # dependency makes the object unavailable in this environment.
            # The differ ignores an unavailable current kind, but can still
            # detect a future removal from ``__all__``.
            members.append(
                MemberSnapshot(
                    name=name,
                    kind="unavailable",
                    signature=None,
                    stability=resolver.member_stability(
                        module_name, name, available=False
                    ),
                )
            )
            continue
        kind = _member_kind(obj)
        signature = _member_signature(obj, kind)
        members.append(
            MemberSnapshot(
                name=name,
                kind=kind,
                signature=signature,
                stability=resolver.member_stability(module_name, name, obj),
            )
        )
    return SurfaceSnapshot(module=module_name, members=tuple(members))


def discover_public_subpackages(package_name: str) -> tuple[str, ...]:
    """Find nested packages declaring ``__all__`` without importing them.

    Only checkout-local packages with an ``__init__.py`` are candidates. A
    private path component excludes its entire subtree. Packages without an
    export declaration are not imported, even while discovering their children.
    Optional-dependency availability is handled later by ``capture_module``.

    Args:
        package_name: Dotted name of the package tree to inspect.

    Returns:
        Public candidate package names in deterministic order.
    """

    package_path = ROOT.joinpath(*package_name.split("."))
    candidates: list[str] = []
    for init_path in sorted(package_path.rglob("__init__.py")):
        parts = init_path.parent.relative_to(package_path).parts
        if not parts or any(part.startswith("_") for part in parts):
            continue
        try:
            tree = ast.parse(init_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeError):
            continue
        if _declares_exports(tree):
            candidates.append(".".join((package_name, *parts)))
    return tuple(candidates)


def _declares_exports(tree: ast.Module) -> bool:
    return any(
        (
            isinstance(statement, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in statement.targets
            )
        )
        or (
            isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == "__all__"
            and statement.value is not None
        )
        for statement in tree.body
    )


def discover_experimental_modules(package_name: str) -> tuple[str, ...]:
    """Find an experimental package and its exporting modules without imports.

    Experimental packages re-export nothing, so their API lives in submodules.
    The package itself is always returned, so the baseline records that it is
    tracked even before its first export. Below it, every package or plain
    ``.py`` module declaring ``__all__`` is a candidate; an underscore-prefixed
    path component excludes its subtree.

    Args:
        package_name: Dotted name of an experimental package.

    Returns:
        The package and its candidate modules in deterministic order, or an
        empty tuple when the package is not in the checkout.
    """

    package_path = ROOT.joinpath(*package_name.split("."))
    if not (package_path / "__init__.py").is_file():
        return ()
    candidates: list[str] = [package_name]
    for source_path in sorted(package_path.rglob("*.py")):
        relative = source_path.relative_to(package_path)
        if relative.name == "__init__.py":
            parts = relative.parent.parts
        else:
            parts = (*relative.parent.parts, relative.stem)
        if not parts or any(part.startswith("_") for part in parts):
            continue
        if any(
            not (package_path.joinpath(*parts[:end]) / "__init__.py").is_file()
            for end in range(1, len(parts))
        ):
            continue  # not importable as a regular submodule
        try:
            tree = ast.parse(source_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeError):
            continue
        if _declares_exports(tree):
            candidates.append(".".join((package_name, *parts)))
    return tuple(candidates)


def capture_surface(
    top_level: str = TOP_LEVEL_PACKAGE,
    subpackages: Sequence[str] = PUBLIC_SUBPACKAGES,
    experimental_packages: Sequence[str] = EXPERIMENTAL_PACKAGES,
) -> list[SurfaceSnapshot]:
    """Capture the whole public surface as an ordered list of snapshots."""

    module_names = list(dict.fromkeys([top_level, *subpackages]))
    if MULTIMODAL_PACKAGE in module_names:
        module_names.extend(discover_public_subpackages(MULTIMODAL_PACKAGE))
    for package_name in experimental_packages:
        module_names.extend(discover_experimental_modules(package_name))

    resolver = StabilityResolver()
    snapshots: list[SurfaceSnapshot] = []
    for module_name in dict.fromkeys(module_names):
        snapshot = capture_module(module_name, resolver)
        if snapshot is not None:
            snapshots.append(snapshot)
    return snapshots


def surface_to_document(snapshots: Sequence[SurfaceSnapshot]) -> dict[str, Any]:
    """Serialize captured snapshots into a deterministic JSON-ready document."""

    modules: dict[str, Any] = {}
    for snapshot in sorted(snapshots, key=lambda item: item.module):
        modules[snapshot.module] = {
            member.name: _member_document(member)
            for member in sorted(snapshot.members, key=lambda item: item.name)
        }
    return {"schema_version": SCHEMA_VERSION, "modules": modules}


def _member_document(member: MemberSnapshot) -> dict[str, Any]:
    if member.stability not in STABILITY_LEVELS:
        raise ValueError(f"unknown stability level for {member.name!r}")
    document: dict[str, Any] = {"kind": member.kind, "signature": member.signature}
    if member.stability != STABLE:
        # Stable is the default, so only experimental members carry the field.
        document["stability"] = member.stability
    return document


def document_to_surface(document: Mapping[str, Any]) -> list[SurfaceSnapshot]:
    """Rehydrate snapshots from a baseline document."""

    modules = document.get("modules", {})
    if not isinstance(modules, Mapping):
        raise ValueError("baseline document is missing a 'modules' table")

    snapshots: list[SurfaceSnapshot] = []
    for module_name in sorted(modules):
        raw_members = modules[module_name]
        if not isinstance(raw_members, Mapping):
            raise ValueError(f"baseline entry for {module_name!r} is malformed")
        members: list[MemberSnapshot] = []
        for name in sorted(raw_members):
            stability = raw_members[name].get("stability", STABLE)
            if stability not in STABILITY_LEVELS:
                raise ValueError(
                    f"baseline entry {module_name}.{name} has an unknown stability"
                )
            members.append(
                MemberSnapshot(
                    name=name,
                    kind=str(raw_members[name].get("kind", "constant")),
                    signature=raw_members[name].get("signature"),
                    stability=stability,
                )
            )
        snapshots.append(SurfaceSnapshot(module=module_name, members=tuple(members)))
    return snapshots


def _signature_is_breaking(old: str | None, new: str | None) -> bool:
    """Return whether a signature change is source-breaking.

    Adding a new parameter that has a default, or widening ``*args``/``**kwargs``
    acceptance, is not breaking for existing callers. Removing or renaming a
    parameter, reordering positional parameters, or turning an optional
    parameter into a required one is breaking.
    """

    if old is None or new is None:
        # A callable gaining or losing an introspectable signature is treated as
        # breaking; it usually signals a kind change already flagged elsewhere.
        return old != new

    old_params = _parse_signature(old)
    new_params = _parse_signature(new)
    new_by_name = {name: (kind, has_default) for name, kind, has_default in new_params}

    allowed_kind_transitions = {
        "positional_only": {"positional_only", "positional_or_keyword"},
        "positional_or_keyword": {"positional_or_keyword"},
        "keyword_only": {"keyword_only", "positional_or_keyword"},
        "var_positional": {"var_positional"},
        "var_keyword": {"var_keyword"},
    }

    for name, old_kind, had_default in old_params:
        if name not in new_by_name:
            return True  # removed or renamed parameter
        new_kind, has_default = new_by_name[name]
        if new_kind not in allowed_kind_transitions[old_kind]:
            return True  # parameter became less permissive
        if had_default and not has_default:
            return True  # optional parameter became required

    # A brand-new *required* parameter (not var-args) breaks existing callers.
    old_names = {name for name, _, _ in old_params}
    for name, kind, has_default in new_params:
        if name in old_names:
            continue
        if kind in {"var_positional", "var_keyword"}:
            continue  # widening with *args/**kwargs is compatible
        if not has_default:
            return True

    # Reordering of shared positional parameters breaks positional callers.
    positional_kinds = {"positional_only", "positional_or_keyword"}
    old_positional = [name for name, kind, _ in old_params if kind in positional_kinds]
    new_positional = [name for name, kind, _ in new_params if kind in positional_kinds]
    new_positional_set = set(new_positional)
    old_positional_set = set(old_positional)
    shared_old_order = [n for n in old_positional if n in new_positional_set]
    shared_new_order = [n for n in new_positional if n in old_positional_set]
    if shared_old_order != shared_new_order:
        return True

    # An optional positional parameter inserted before a retained positional
    # parameter changes what existing positional calls bind to.  Appending one
    # is safe unless the old callable already accepted ``*args``.
    old_has_varargs = any(kind == "var_positional" for _, kind, _ in old_params)
    for index, name in enumerate(new_positional):
        if name in old_positional_set:
            continue
        if old_has_varargs or any(
            retained in old_positional_set for retained in new_positional[index + 1 :]
        ):
            return True

    return False


def _parse_signature(signature: str) -> list[tuple[str, str, bool]]:
    """Parse a signature into ``(name, kind, has_default)`` triples."""

    inner = signature.strip()
    if inner.startswith("(") and inner.endswith(")"):
        inner = inner[1:-1]
    params: list[tuple[str, str, bool]] = []
    for chunk in inner.split(","):
        token = chunk.strip()
        if not token:
            continue
        has_default = token.endswith("=...")
        if has_default:
            token = token[: -len("=...")]
        if token.startswith("**"):
            name = token[2:]
            kind = "var_keyword"
        elif token.startswith("*"):
            name = token[1:]
            kind = "var_positional"
        elif token.startswith("kw:"):
            name = token[len("kw:") :]
            kind = "keyword_only"
        elif token.startswith("po:"):
            name = token[len("po:") :]
            kind = "positional_only"
        else:
            name = token
            kind = "positional_or_keyword"
        params.append((name, kind, has_default))
    return params


def diff_surface(
    baseline: Sequence[SurfaceSnapshot],
    current: Sequence[SurfaceSnapshot],
) -> list[Change]:
    """Classify every difference between the baseline and current surfaces.

    Modules present in the baseline but absent from the current capture (because
    an optional dependency is missing) are skipped rather than reported as
    removed, so partial environments do not emit false breaks.

    A change to a member the baseline records as experimental, and an
    experimental addition, is marked ``experimental``: it keeps its
    ``breaking`` classification for the report but never fails the check. A
    baselined stable member that is now experimental yields a breaking
    ``stability_changed`` change; its kind and signature changes are still
    judged as stable changes.
    """

    current_by_module = {snapshot.module: snapshot for snapshot in current}
    changes: list[Change] = []

    for baseline_snapshot in baseline:
        module = baseline_snapshot.module
        current_snapshot = current_by_module.get(module)
        if current_snapshot is None:
            continue  # module not importable here; do not infer a removal

        baseline_members = {m.name: m for m in baseline_snapshot.members}
        current_members = {m.name: m for m in current_snapshot.members}

        for name, old_member in baseline_members.items():
            new_member = current_members.get(name)
            was_experimental = old_member.stability == EXPERIMENTAL
            if new_member is None:
                changes.append(
                    Change(
                        module=module,
                        name=name,
                        kind="removed",
                        breaking=True,
                        detail=f"public export {name!r} was removed",
                        experimental=was_experimental,
                    )
                )
                continue
            if "unavailable" in {old_member.kind, new_member.kind}:
                # An optional dependency can make a declared export impossible
                # to introspect.  Its continued presence in ``__all__`` proves
                # it was not removed, so do not infer a break from availability.
                # Its stability is not compared either: without the object the
                # definition can only be located statically.
                continue
            if old_member.stability != new_member.stability:
                demoted = new_member.stability == EXPERIMENTAL
                changes.append(
                    Change(
                        module=module,
                        name=name,
                        kind="stability_changed",
                        breaking=demoted,
                        detail=(
                            f"{name!r} changed stability: "
                            f"{old_member.stability} -> {new_member.stability}"
                        ),
                        experimental=was_experimental,
                    )
                )
            if old_member.kind != new_member.kind:
                changes.append(
                    Change(
                        module=module,
                        name=name,
                        kind="kind_changed",
                        breaking=True,
                        detail=(
                            f"{name!r} changed kind: "
                            f"{old_member.kind} -> {new_member.kind}"
                        ),
                        experimental=was_experimental,
                    )
                )
                continue
            if old_member.signature != new_member.signature:
                breaking = _signature_is_breaking(
                    old_member.signature, new_member.signature
                )
                changes.append(
                    Change(
                        module=module,
                        name=name,
                        kind="signature_changed",
                        breaking=breaking,
                        detail=(
                            f"{name!r} signature changed: "
                            f"{old_member.signature} -> {new_member.signature}"
                        ),
                        experimental=was_experimental,
                    )
                )

        for name in current_members.keys() - baseline_members.keys():
            changes.append(
                Change(
                    module=module,
                    name=name,
                    kind="added",
                    breaking=False,
                    detail=f"new public export {name!r}",
                    experimental=current_members[name].stability == EXPERIMENTAL,
                )
            )

    # A module that is entirely new (present now, absent from baseline) is an
    # addition of every one of its members.
    baseline_modules = {snapshot.module for snapshot in baseline}
    for current_snapshot in current:
        if current_snapshot.module in baseline_modules:
            continue
        for member in current_snapshot.members:
            changes.append(
                Change(
                    module=current_snapshot.module,
                    name=member.name,
                    kind="added",
                    breaking=False,
                    detail=f"new public export {member.name!r} in new module",
                    experimental=member.stability == EXPERIMENTAL,
                )
            )

    return sorted(changes, key=lambda change: (change.module, change.name, change.kind))


def load_allowlist(path: Path) -> set[str]:
    """Load the set of intentionally-announced breaking-change locations.

    The allowlist file maps ``"module.name"`` -> free-form justification. Only
    the keys matter for gating; the values document why the break is sanctioned.
    """

    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("announced_breaks", data) if isinstance(data, Mapping) else {}
    if not isinstance(entries, Mapping):
        raise ValueError("allowlist must map 'module.name' to a justification")
    return set(entries.keys())


def load_reclassifications(path: Path) -> set[str]:
    """Load the stable members that may be re-marked experimental.

    The ``experimental_reclassifications`` table of the allowlist file maps a
    ``"module.name"`` location to a justification. Re-marking a stable member
    withdraws its compatibility promise, so it needs its own reviewed entry;
    an ``announced_breaks`` entry for the same location does not cover it.
    """

    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        return set()
    entries = data.get(RECLASSIFICATIONS_KEY, {})
    if not isinstance(entries, Mapping):
        raise ValueError(
            f"{RECLASSIFICATIONS_KEY} must map 'module.name' to a justification"
        )
    return set(entries.keys())


def unannounced_breaks(
    changes: Iterable[Change],
    allowlist: Collection[str],
    reclassifications: Collection[str] = frozenset(),
) -> list[Change]:
    """Return breaking stable-member changes that are not allowlisted.

    Experimental changes never count. A stable member re-marked experimental
    counts unless ``reclassifications`` names it; every other break counts
    unless ``allowlist`` names it.
    """

    failures: list[Change] = []
    for change in changes:
        if change.experimental or not change.breaking:
            continue
        sanctioned = (
            reclassifications if change.kind == "stability_changed" else allowlist
        )
        if change.location not in sanctioned:
            failures.append(change)
    return failures


def load_baseline(path: Path) -> list[SurfaceSnapshot]:
    """Load and rehydrate the committed baseline document."""

    if not path.exists():
        raise FileNotFoundError(
            f"baseline not found at {path}; generate it with --update"
        )
    document = json.loads(path.read_text(encoding="utf-8"))
    return document_to_surface(document)


def write_baseline(path: Path, snapshots: Sequence[SurfaceSnapshot]) -> None:
    """Serialize the current surface to a deterministic baseline JSON file."""

    document = surface_to_document(snapshots)
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def print_report(
    changes: Sequence[Change],
    failures: Sequence[Change],
    current: Sequence[SurfaceSnapshot] = (),
) -> None:
    """Print a compact, human-readable diff summary.

    Experimental changes and the experimental surface of ``current`` get their
    own sections, separate from stable additions and allowlisted breaks.
    """

    stable_changes = [change for change in changes if not change.experimental]
    experimental_changes = [change for change in changes if change.experimental]
    additions = [change for change in stable_changes if change.kind == "added"]
    failure_set = set(failures)
    announced = [
        change
        for change in stable_changes
        if change.breaking and change not in failure_set
    ]

    if failures:
        print("Public API check failed: unannounced breaking changes", file=sys.stderr)
        for change in failures:
            print(f"- BREAKING {change.location}: {change.detail}", file=sys.stderr)
        print(
            "\nAnnounce and allowlist these in "
            "scripts/release/public_api_allowlist.json, following "
            "docs/compliance/api-deprecation-policy.md, or revert the change.",
            file=sys.stderr,
        )
        if any(change.kind == "stability_changed" for change in failures):
            print(
                "A stable member re-marked experimental needs an entry under "
                f"{RECLASSIFICATIONS_KEY}; announced_breaks does not cover it.",
                file=sys.stderr,
            )
    else:
        print("Public API check passed")

    if announced:
        print(f"\nAllowlisted breaking changes ({len(announced)}):")
        for change in announced:
            print(f"- {change.location}: {change.detail}")
    if experimental_changes:
        print(
            f"\nExperimental changes ({len(experimental_changes)}), "
            "reported only, never failing:"
        )
        for change in experimental_changes:
            label = f"{change.kind}, breaking" if change.breaking else change.kind
            print(f"- EXPERIMENTAL {change.location} ({label}): {change.detail}")
    if additions:
        print(f"\nBackwards-compatible additions ({len(additions)}):")
        for change in additions:
            print(f"- {change.location}: {change.detail}")

    experimental_counts = {
        snapshot.module: sum(
            member.stability == EXPERIMENTAL for member in snapshot.members
        )
        for snapshot in current
    }
    experimental_counts = {
        module: count for module, count in experimental_counts.items() if count
    }
    if experimental_counts:
        total = sum(experimental_counts.values())
        print(
            f"\nExperimental surface ({total} members), "
            "outside the compatibility promise:"
        )
        for module in sorted(experimental_counts):
            print(f"- {module}: {experimental_counts[module]}")


def run_check(
    baseline_path: Path = DEFAULT_BASELINE,
    allowlist_path: Path = DEFAULT_ALLOWLIST,
) -> int:
    """Run the check against the committed baseline and return an exit code."""

    baseline = load_baseline(baseline_path)
    current = capture_surface()
    changes = diff_surface(baseline, current)
    allowlist = load_allowlist(allowlist_path)
    reclassifications = load_reclassifications(allowlist_path)
    failures = unannounced_breaks(changes, allowlist, reclassifications)
    print_report(changes, failures, current)
    return 1 if failures else 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Check the openmed public API surface against a committed baseline "
            "and fail on unannounced breaking changes."
        )
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help="Path to the committed public-API baseline JSON.",
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=DEFAULT_ALLOWLIST,
        help="Path to the announced-breaks allowlist JSON.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Regenerate the baseline from the current surface and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""

    args = parse_args(argv)
    if args.update:
        snapshots = capture_surface()
        write_baseline(args.baseline, snapshots)
        print(f"Wrote public API baseline to {args.baseline}")
        return 0
    return run_check(args.baseline, args.allowlist)


if __name__ == "__main__":
    raise SystemExit(main())

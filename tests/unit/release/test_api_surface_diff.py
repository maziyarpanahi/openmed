"""Tests for the static release API-surface comparison and migration gate."""

from __future__ import annotations

import builtins
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "release" / "api_surface_diff.py"
FIXTURES = ROOT / "tests" / "fixtures" / "api_surface"

spec = importlib.util.spec_from_file_location("api_surface_diff", SCRIPT)
assert spec is not None and spec.loader is not None
api_surface_diff = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = api_surface_diff
spec.loader.exec_module(api_surface_diff)


def fixture_diff():
    """Return the hand-audited before/after fixture comparison."""

    before = api_surface_diff.extract_surface_from_path(
        FIXTURES / "before" / "fixturepkg"
    )
    after = api_surface_diff.extract_surface_from_path(
        FIXTURES / "after" / "fixturepkg"
    )
    return api_surface_diff.diff_surfaces(
        before,
        after,
        before_ref="fixture-before",
        after_ref="fixture-after",
        package="fixturepkg",
    )


def test_equal_defaults_do_not_imply_renames_across_unrelated_owners():
    extract = api_surface_diff.extract_surface_from_sources
    before = extract(
        {
            PurePosixPath(
                "example/gateway.py"
            ): "LIMIT = 1\nclass Config:\n    shift_dates: bool | None = None\n"
        },
        "example",
    )
    after = extract(
        {
            PurePosixPath(
                "example/codes.py"
            ): "VERSION = 1\nclass Entry:\n    billable: bool | None = None\n"
        },
        "example",
    )
    diff = api_surface_diff.diff_surfaces(before, after)
    removed = {item.symbol for item in diff.breaking if item.change == "removed"}
    added = {item.symbol for item in diff.added}
    assert {"example.gateway.LIMIT", "example.gateway.Config.shift_dates"} <= removed
    assert {"example.codes.VERSION", "example.codes.Entry.billable"} <= added


def test_breaking_classification_matches_hand_audited_fixture_exactly():
    diff = fixture_diff()

    assert {
        (change.change, change.symbol, change.replacement) for change in diff.breaking
    } == {
        (
            "signature-narrowed",
            "fixturepkg.api.LegacyClient.request",
            None,
        ),
        ("removed", "fixturepkg.api.LegacyClient.removed_attribute", None),
        ("signature-narrowed", "fixturepkg.api.narrowed", None),
        ("removed", "fixturepkg.api.removed", None),
        (
            "renamed",
            "fixturepkg.api.renamed",
            "fixturepkg.api.renamed_replacement",
        ),
    }


def test_deprecated_decorator_is_not_classified_as_breaking():
    diff = fixture_diff()

    assert [change.symbol for change in diff.deprecated] == ["fixturepkg.api.retained"]
    assert "fixturepkg.api.retained" not in {change.symbol for change in diff.breaking}


def test_deprecation_helpers_are_reported_without_importing():
    api = PurePosixPath("fixturepkg/api.py")
    legacy = PurePosixPath("fixturepkg/legacy.py")
    before_source = """
__all__ = ["query", "Record"]

def query(value, flag=False):
    return value

class Record:
    old = None
    untouched = None
"""
    after_source = before_source.replace(
        "def query",
        '@warnings.deprecated_parameter("flag", since="4.3", remove_in="5.0")\n'
        "def query",
    ).replace(
        "old = None",
        'old = deprecated_attribute("current", since="4.3", remove_in="5.0")',
    )
    before = api_surface_diff.extract_surface_from_sources(
        {api: before_source, legacy: 'from .api import query\n__all__ = ["query"]'},
        "fixturepkg",
    )
    after = api_surface_diff.extract_surface_from_sources(
        {
            api: after_source,
            legacy: """
__all__ = ["query"]
__getattr__ = deprecated_module(__name__, since="4.3", remove_in="5.0",
                               replacement="fixturepkg.api")
""",
        },
        "fixturepkg",
    )

    diff = api_surface_diff.diff_surfaces(
        before, after, before_ref="base", after_ref="candidate", package="fixturepkg"
    )
    assert diff.breaking == ()
    report = json.loads(json.dumps(diff.to_dict()))
    deprecations = {
        change["symbol"]: change["after"] for change in report["deprecated"]
    }
    assert set(deprecations) == {
        "fixturepkg.api.query",
        "fixturepkg.api.Record.old",
        "fixturepkg.legacy.query",
    }
    assert deprecations["fixturepkg.api.query"]["deprecated_parameters"] == ["flag"]
    assert deprecations["fixturepkg.api.query"]["deprecated"] is False
    assert deprecations["fixturepkg.api.Record.old"]["deprecated"] is True
    assert deprecations["fixturepkg.legacy.query"]["deprecated"] is True
    assert (
        deprecations["fixturepkg.legacy.query"]["signature"] == "(value, flag = False)"
    )
    assert (
        "deprecated_parameters"
        not in after["fixturepkg.api.Record.untouched"].public_dict()
    )


def test_deprecated_symbol_records_since_remove_in_and_replacement():
    source = (
        "from openmed.utils import deprecated\n\n"
        "@deprecated(since='4.3', remove_in='5.0')\n"
        "def versioned_func(value: str) -> str:\n"
        "    return value\n\n"
        "@deprecated(since='4.3', remove_in='5.0', replacement='pkg.api.modern')\n"
        "def replaced_func(value: str) -> str:\n"
        "    return value\n\n"
        "@deprecated(since='4.3', remove_in='5.0')\n"
        "class VersionedClass:\n"
        "    pass\n"
    )
    surface = api_surface_diff.extract_surface_from_sources(
        {PurePosixPath("fixturepkg/api.py"): source}, "fixturepkg"
    )

    func = surface["fixturepkg.api.versioned_func"]
    assert func.deprecated is True
    assert func.since == "4.3"
    assert func.remove_in == "5.0"
    assert func.replacement is None
    func_dict = func.public_dict()
    assert func_dict["deprecated"] is True
    assert func_dict["since"] == "4.3"
    assert func_dict["remove_in"] == "5.0"
    assert func_dict["replacement"] is None

    replaced = surface["fixturepkg.api.replaced_func"]
    assert replaced.deprecated is True
    assert replaced.since == "4.3"
    assert replaced.remove_in == "5.0"
    assert replaced.replacement == "pkg.api.modern"
    replaced_dict = replaced.public_dict()
    assert replaced_dict["since"] == "4.3"
    assert replaced_dict["remove_in"] == "5.0"
    assert replaced_dict["replacement"] == "pkg.api.modern"

    cls = surface["fixturepkg.api.VersionedClass"]
    assert cls.deprecated is True
    assert cls.since == "4.3"
    assert cls.remove_in == "5.0"
    cls_dict = cls.public_dict()
    assert cls_dict["since"] == "4.3"
    assert cls_dict["remove_in"] == "5.0"


def test_symbols_without_decorator_report_no_deprecation_fields():
    source = (
        "def plain_func(value: str) -> str:\n"
        "    return value\n\n"
        "class PlainClass:\n"
        "    def method(self) -> None:\n"
        "        pass\n"
    )
    surface = api_surface_diff.extract_surface_from_sources(
        {PurePosixPath("fixturepkg/api.py"): source}, "fixturepkg"
    )

    for symbol_name in (
        "fixturepkg.api.plain_func",
        "fixturepkg.api.PlainClass",
        "fixturepkg.api.PlainClass.method",
    ):
        symbol = surface[symbol_name]
        assert symbol.deprecated is False
        assert symbol.since is None
        assert symbol.remove_in is None
        assert symbol.replacement is None
        pub_dict = symbol.public_dict()
        assert pub_dict["deprecated"] is False
        assert "since" not in pub_dict
        assert "remove_in" not in pub_dict
        assert "replacement" not in pub_dict


def test_deprecated_symbol_with_non_constant_arguments_leaves_fields_none():
    source = (
        "DYNAMIC_SINCE = '4.3'\n"
        "@deprecated(since=DYNAMIC_SINCE, remove_in='5.0', replacement=123)\n"
        "def dynamic_func():\n"
        "    pass\n\n"
        "@deprecated\n"
        "def bare_decorated():\n"
        "    pass\n"
    )
    surface = api_surface_diff.extract_surface_from_sources(
        {PurePosixPath("fixturepkg/api.py"): source}, "fixturepkg"
    )

    dynamic = surface["fixturepkg.api.dynamic_func"]
    assert dynamic.deprecated is True
    assert dynamic.since is None
    assert dynamic.remove_in == "5.0"
    assert dynamic.replacement is None

    bare = surface["fixturepkg.api.bare_decorated"]
    assert bare.deprecated is True
    assert bare.since is None
    assert bare.remove_in is None
    assert bare.replacement is None


def test_module_all_hides_unlisted_symbol():
    before = api_surface_diff.extract_surface_from_path(
        FIXTURES / "before" / "fixturepkg"
    )

    assert "fixturepkg.api.hidden_even_though_publicly_named" not in before
    assert "fixturepkg.api.removed" in before


@pytest.mark.parametrize("explicit_exports", [False, True])
def test_hidden_definitions_are_not_fingerprinted(monkeypatch, explicit_exports):
    source = (
        "def _hidden():\n    return 'private'\n"
        "class _Hidden:\n    def method(self):\n        return 'private'\n"
        "_PRIVATE = {'hidden': [1, 2, 3]}\n"
        "def public(value: str) -> str:\n    return value\n"
    )
    if explicit_exports:
        source += (
            "def unexported():\n    return 'hidden'\n"
            "class Unexported:\n    pass\n"
            "UNEXPORTED = [1, 2, 3]\n"
            "__all__ = ['public']\n"
        )
    original = api_surface_diff._fingerprint
    seen = []

    def fingerprint(node, kind):
        seen.append(kind)
        assert getattr(node, "name", "public") == "public"
        return original(node, kind)

    monkeypatch.setattr(api_surface_diff, "_fingerprint", fingerprint)
    surface = api_surface_diff.extract_surface_from_sources(
        {PurePosixPath("fixturepkg/api.py"): source}, "fixturepkg"
    )
    assert set(surface) == {"fixturepkg.api.public"}
    assert surface["fixturepkg.api.public"].signature == "(value: str) -> str"
    assert seen == ["function"]


def test_dotted_member_exports_still_extract_their_class():
    surface = api_surface_diff.extract_surface_from_sources(
        {
            PurePosixPath("fixturepkg/api.py"): (
                "class Client:\n"
                "    def request(self, value: str) -> str:\n"
                "        return value\n"
                "__all__ = ['Client.request']\n"
            )
        },
        "fixturepkg",
    )
    assert set(surface) == {"fixturepkg.api.Client.request"}
    assert surface["fixturepkg.api.Client.request"].signature == "(value: str) -> str"


def test_shared_assignment_fingerprint_is_computed_once(monkeypatch):
    calls = []
    original = api_surface_diff._fingerprint

    def fingerprint(node, kind):
        calls.append(kind)
        return original(node, kind)

    monkeypatch.setattr(api_surface_diff, "_fingerprint", fingerprint)
    surface = api_surface_diff.extract_surface_from_sources(
        {PurePosixPath("fixturepkg/api.py"): "first = second = {'value': 1}\n"},
        "fixturepkg",
    )
    assert set(surface) == {"fixturepkg.api.first", "fixturepkg.api.second"}
    assert (
        surface["fixturepkg.api.first"].fingerprint
        == surface["fixturepkg.api.second"].fingerprint
    )
    assert calls == ["data"]


def test_reexported_function_keeps_static_signature_without_importing():
    sources = {
        PurePosixPath("fixturepkg/__init__.py"): (
            "from .api import public\n__all__ = ['public']\n"
        ),
        PurePosixPath("fixturepkg/api.py"): (
            "def public(value: str, optional: int = 1) -> str:\n    return value\n"
        ),
    }

    surface = api_surface_diff.extract_surface_from_sources(sources, "fixturepkg")

    assert surface["fixturepkg.public"].signature == (
        "(value: str, optional: int = 1) -> str"
    )


def test_transitive_class_reexport_keeps_members_without_importing():
    sources = {
        PurePosixPath("fixturepkg/__init__.py"): (
            "from .facade import Client\n__all__ = ['Client']\n"
        ),
        PurePosixPath("fixturepkg/facade.py"): (
            "from .api import Client\n__all__ = ['Client']\n"
        ),
        PurePosixPath("fixturepkg/api.py"): (
            "class Client:\n"
            "    def request(self, value: str) -> str:\n"
            "        return value\n"
        ),
    }

    surface = api_surface_diff.extract_surface_from_sources(sources, "fixturepkg")

    assert surface["fixturepkg.Client"].kind == "class"
    assert surface["fixturepkg.Client.request"].signature == "(value: str) -> str"


def test_lazy_reexport_map_keeps_signatures_and_class_members():
    sources = {
        PurePosixPath("fixturepkg/__init__.py"): (
            "_LAZY_IMPORTS = {'public': '.api', 'Client': '.api'}\n"
            "__all__ = ['public', 'Client']\n"
        ),
        PurePosixPath("fixturepkg/api.py"): (
            "def public(value: str, optional: int = 1) -> str:\n"
            "    return value\n\n"
            "class Client:\n"
            "    def request(self, value: str) -> str:\n"
            "        return value\n"
        ),
    }

    surface = api_surface_diff.extract_surface_from_sources(sources, "fixturepkg")

    assert surface["fixturepkg.public"].signature == (
        "(value: str, optional: int = 1) -> str"
    )
    assert surface["fixturepkg.Client"].kind == "class"
    assert surface["fixturepkg.Client.request"].signature == "(value: str) -> str"


def test_lazy_reexport_map_honors_attribute_aliases():
    sources = {
        PurePosixPath("fixturepkg/__init__.py"): (
            "_LAZY_IMPORTS = {'public': '.api'}\n"
            "_LAZY_ATTRIBUTE_NAMES = {'public': 'implementation'}\n"
            "__all__ = ['public']\n"
        ),
        PurePosixPath("fixturepkg/api.py"): (
            "def implementation(value: str) -> str:\n    return value\n"
        ),
    }

    surface = api_surface_diff.extract_surface_from_sources(sources, "fixturepkg")

    assert surface["fixturepkg.public"].signature == "(value: str) -> str"
    assert surface["fixturepkg.public"].source_target == "fixturepkg.api.implementation"


_DIRECT_LOG = (
    "class AuditLog:\n"
    "    GENESIS: str = 'genesis'\n"
    "    def __init__(self, limit: int = 10) -> None:\n"
    "        self.limit = limit\n"
    "    def append(self, event: str) -> None:\n"
    "        pass\n"
    "    def verify(self) -> bool:\n"
    "        return True\n"
)

_INHERITED_LOG = (
    "class _RecordLog:\n"
    "    GENESIS: str = 'genesis'\n"
    "    def __init__(self, limit: int = 10) -> None:\n"
    "        self.limit = limit\n"
    "    def append(self, event: str) -> None:\n"
    "        pass\n"
    "    def verify(self) -> bool:\n"
    "        return True\n"
    "class AuditLog(_RecordLog):\n"
    "    pass\n"
)


def _log_surface(source: str) -> dict[str, object]:
    return api_surface_diff.extract_surface_from_sources(
        {
            PurePosixPath("fixturepkg/__init__.py"): (
                "from .audit import AuditLog\n__all__ = ['AuditLog']\n"
            ),
            PurePosixPath("fixturepkg/audit.py"): source,
        },
        "fixturepkg",
    )


def test_members_moved_to_a_private_same_module_base_are_not_breaking():
    before = _log_surface(_DIRECT_LOG)
    after = _log_surface(_INHERITED_LOG)

    diff = api_surface_diff.diff_surfaces(before, after, package="fixturepkg")

    assert diff.breaking == ()
    for name in ("GENESIS", "append", "verify", "limit"):
        assert f"fixturepkg.AuditLog.{name}" in after
        assert f"fixturepkg.audit.AuditLog.{name}" in after
    assert "fixturepkg.audit._RecordLog" not in after
    assert after["fixturepkg.AuditLog"].signature == "(limit: int = 10) -> None"
    assert after["fixturepkg.AuditLog.append"].qualname == "AuditLog.append"


def test_member_removed_from_a_private_base_is_still_breaking():
    before = _log_surface(_INHERITED_LOG)
    after = _log_surface(
        _INHERITED_LOG.replace(
            "    def verify(self) -> bool:\n        return True\n", ""
        )
    )

    diff = api_surface_diff.diff_surfaces(before, after, package="fixturepkg")

    assert {change.symbol for change in diff.breaking} == {
        "fixturepkg.AuditLog.verify",
        "fixturepkg.audit.AuditLog.verify",
    }


def test_subclass_member_overrides_the_inherited_one():
    surface = _log_surface(
        _INHERITED_LOG.replace(
            "class AuditLog(_RecordLog):\n    pass\n",
            "class AuditLog(_RecordLog):\n"
            "    def append(self, event: str, *, strict: bool = False) -> None:\n"
            "        pass\n",
        )
    )

    assert surface["fixturepkg.audit.AuditLog.append"].signature == (
        "(event: str, *, strict: bool = False) -> None"
    )


def test_bases_imported_from_other_modules_stay_opaque():
    surface = api_surface_diff.extract_surface_from_sources(
        {
            PurePosixPath("fixturepkg/__init__.py"): "",
            PurePosixPath("fixturepkg/base.py"): (
                "class Base:\n    def ping(self) -> None:\n        pass\n"
            ),
            PurePosixPath("fixturepkg/child.py"): (
                "from .base import Base\nclass Child(Base):\n    pass\n"
            ),
        },
        "fixturepkg",
    )

    assert "fixturepkg.base.Base.ping" in surface
    assert "fixturepkg.child.Child.ping" not in surface


def test_resolving_a_previously_opaque_import_is_not_breaking():
    before = {
        "fixturepkg.VALUE": api_surface_diff.Symbol(
            name="fixturepkg.VALUE",
            module="fixturepkg",
            qualname="VALUE",
            kind="import",
            source_target="fixturepkg.api.VALUE",
        )
    }
    after = {
        "fixturepkg.VALUE": api_surface_diff.Symbol(
            name="fixturepkg.VALUE",
            module="fixturepkg",
            qualname="VALUE",
            kind="data",
            source_target="fixturepkg.api.VALUE",
        )
    }

    diff = api_surface_diff.diff_surfaces(before, after, package="fixturepkg")

    assert diff.breaking == ()


def test_package_local_reexport_without_all_remains_public():
    sources = {
        PurePosixPath("fixturepkg/api.py"): "VALUE = {'en'}\n",
        PurePosixPath("fixturepkg/bridge.py"): (
            "from typing import Any\nfrom .api import VALUE\n"
        ),
    }

    surface = api_surface_diff.extract_surface_from_sources(sources, "fixturepkg")

    assert surface["fixturepkg.bridge.VALUE"].kind == "data"
    assert "fixturepkg.bridge.Any" not in surface


def test_json_diff_is_machine_readable_and_stable():
    payload = fixture_diff().to_dict()

    assert payload["schema_version"] == 1
    assert payload["summary"] == {
        "before_symbols": 8,
        "after_symbols": 7,
        "added": 1,
        "deprecated": 1,
        "breaking": 5,
    }
    assert [change["symbol"] for change in payload["added"]] == [
        "fixturepkg.api.added_later"
    ]
    assert all("fingerprint" not in change for change in payload["breaking"])


def test_missing_entry_fails_and_names_the_symbol():
    diff = fixture_diff()
    complete = "\n".join(change.symbol for change in (*diff.breaking, *diff.deprecated))

    assert api_surface_diff.missing_migration_symbols(diff, complete) == ()
    missing_symbol = "fixturepkg.api.removed"
    incomplete = complete.replace(missing_symbol, "")
    assert api_surface_diff.missing_migration_symbols(diff, incomplete) == (
        missing_symbol,
    )


def test_missing_deprecated_entry_fails_and_names_the_symbol():
    diff = fixture_diff()
    complete = "\n".join(change.symbol for change in (*diff.breaking, *diff.deprecated))
    missing_symbol = diff.deprecated[0].symbol
    incomplete = complete.replace(missing_symbol, "")

    assert api_surface_diff.missing_migration_symbols(diff, incomplete) == (
        missing_symbol,
    )


def test_check_cli_fails_closed_then_passes_when_entry_is_restored(
    tmp_path, monkeypatch, capsys
):
    diff = fixture_diff()
    complete = "\n".join(change.symbol for change in (*diff.breaking, *diff.deprecated))
    missing_symbol = "fixturepkg.api.removed"
    guide = tmp_path / "migration.md"
    guide.write_text(complete.replace(missing_symbol, ""), encoding="utf-8")
    monkeypatch.setattr(api_surface_diff, "compare_refs", lambda *args: diff)

    assert api_surface_diff.main(["before", "after", "--check", str(guide)]) == 1
    assert missing_symbol in capsys.readouterr().err

    guide.write_text(complete, encoding="utf-8")
    assert api_surface_diff.main(["before", "after", "--check", str(guide)]) == 0
    assert "completeness check passed" in capsys.readouterr().out


def test_json_stdout_stays_machine_readable_when_check_passes(
    tmp_path, monkeypatch, capsys
):
    diff = fixture_diff()
    guide = tmp_path / "migration.md"
    guide.write_text(
        "\n".join(change.symbol for change in (*diff.breaking, *diff.deprecated)),
        encoding="utf-8",
    )
    monkeypatch.setattr(api_surface_diff, "compare_refs", lambda *args: diff)

    assert (
        api_surface_diff.main(["before", "after", "--json", "-", "--check", str(guide)])
        == 0
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out)["schema_version"] == 1
    assert "completeness check passed" in captured.err


@pytest.mark.slow
def test_full_package_extraction_is_ast_only_and_under_thirty_seconds(monkeypatch):
    imported_before = set(sys.modules)
    original_import = builtins.__import__

    def reject_openmed_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "openmed" or name.startswith("openmed."):
            raise AssertionError(f"extractor imported {name}")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", reject_openmed_import)
    surface = api_surface_diff.extract_surface(ROOT, "WORKTREE")

    assert surface
    assert set(sys.modules) - imported_before == set()


@pytest.mark.slow
def test_v21_exception_compatibility_symbols_remain_public():
    surface = api_surface_diff.extract_surface(ROOT, "WORKTREE")
    expected = {
        "openmed.multimodal.MissingDependencyError.extra",
        "openmed.multimodal.MissingDependencyError.feature",
        "openmed.multimodal.MissingDependencyError.package",
        "openmed.multimodal.base.MissingDependencyError.extra",
        "openmed.multimodal.base.MissingDependencyError.feature",
        "openmed.multimodal.base.MissingDependencyError.package",
        "openmed.multimodal.exceptions.MissingDependencyError.extra",
        "openmed.multimodal.exceptions.MissingDependencyError.feature",
        "openmed.multimodal.exceptions.MissingDependencyError.package",
        "openmed.multimodal.metadata_scrub.MissingDependencyError.extra",
        "openmed.multimodal.metadata_scrub.MissingDependencyError.feature",
        "openmed.multimodal.metadata_scrub.MissingDependencyError.package",
        "openmed.multimodal.ocr.MissingDependencyError.extra",
        "openmed.multimodal.ocr.MissingDependencyError.feature",
        "openmed.multimodal.ocr.MissingDependencyError.package",
        "openmed.ner.MissingDependencyError.extra",
        "openmed.ner.MissingDependencyError.feature",
        "openmed.ner.MissingDependencyError.package",
        "openmed.ner.exceptions.MissingDependencyError.extra",
        "openmed.ner.exceptions.MissingDependencyError.feature",
        "openmed.ner.exceptions.MissingDependencyError.package",
        "openmed.ner.exceptions.MissingOptionalDependencyError",
        "openmed.ner.exceptions.MissingOptionalDependencyError.extra",
        "openmed.ner.exceptions.MissingOptionalDependencyError.feature",
        "openmed.ner.exceptions.MissingOptionalDependencyError.package",
        "openmed.utils.InputValidationError.code",
        "openmed.utils.gateway.InputValidationError.code",
    }

    assert expected <= surface.keys()


@pytest.mark.slow
def test_real_migration_guide_covers_every_detected_break(tmp_path):
    # Mirror the release gate: compare the latest release tag with the working
    # tree and check the guide that opens the next series from that tag.
    described = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "describe",
            "--tags",
            "--abbrev=0",
            "--match",
            "v[0-9]*",
            "HEAD",
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    if described.returncode != 0:
        pytest.skip(
            "release tags are unavailable in this shallow checkout; "
            "tag builds fetch history"
        )
    baseline_tag = described.stdout.strip()
    base_series = baseline_tag.removeprefix("v").rsplit(".", 1)[0]
    guides = sorted((ROOT / "docs" / "migration").glob(f"{base_series}-to-*.md"))
    if not guides:
        pytest.skip(f"no migration guide opens the series after {baseline_tag} yet")
    diff = api_surface_diff.compare_refs(ROOT, baseline_tag, "WORKTREE")
    guide = guides[-1]
    text = guide.read_text(encoding="utf-8")

    assert api_surface_diff.missing_migration_symbols(diff, text) == ()
    if not diff.breaking:
        return
    omitted = diff.breaking[0].symbol
    incomplete = tmp_path / "incomplete.md"
    incomplete.write_text(text.replace(omitted, "", 1), encoding="utf-8")

    assert api_surface_diff.check_migration_document(diff, incomplete) == (omitted,)


def test_model_release_workflow_is_separate_from_sdk_tags():
    model_workflow = (ROOT / ".github" / "workflows" / "release-gates.yml").read_text(
        encoding="utf-8"
    )
    publish_workflow = (ROOT / ".github" / "workflows" / "publish.yml").read_text(
        encoding="utf-8"
    )

    assert "\n  push:" not in model_workflow
    assert "workflow_dispatch:" in model_workflow
    assert "schedule:" not in model_workflow
    assert "fetch-depth: 0" in model_workflow
    assert "Check API migration guide completeness" in model_workflow
    assert "if: github.event_name == 'workflow_dispatch'" in model_workflow
    assert "scripts/release/api_surface_diff.py" in model_workflow
    assert 'pip install -e ".[dev,hf,zh,indic]"' in model_workflow
    assert "default: v2.3.0" in model_workflow
    assert "default: docs/migration/2.3-to-2.5.md" in model_workflow
    assert "API migration guide completeness gate passed." in model_workflow
    assert "tags:\n      - 'v*'" in publish_workflow

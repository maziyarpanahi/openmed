"""Public-API backwards-compatibility and deprecation-policy checker tests."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "release" / "check_public_api.py"
BASELINE = ROOT / "scripts" / "release" / "public_api_baseline.json"
ALLOWLIST = ROOT / "scripts" / "release" / "public_api_allowlist.json"
POLICY_DOC = ROOT / "docs" / "compliance" / "api-deprecation-policy.md"

spec = importlib.util.spec_from_file_location("check_public_api", SCRIPT)
assert spec is not None
api = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = api
spec.loader.exec_module(api)


def _member(name: str, kind: str = "function", signature: str | None = "(text=...)"):
    return api.MemberSnapshot(name=name, kind=kind, signature=signature)


def _surface(module: str, *members):
    return api.SurfaceSnapshot(module=module, members=tuple(members))


# --- Baseline integrity and round-tripping ---------------------------------


def test_committed_baseline_exists_and_is_wellformed():
    document = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert document["schema_version"] == api.SCHEMA_VERSION
    assert "openmed" in document["modules"]
    # The top-level package must at least carry its documented public surface.
    assert document["modules"]["openmed"]


GOVERNANCE_NAMESPACES = (
    "openmed.agent",
    "openmed.agent.permissions",
    "openmed.agent.approvals",
    "openmed.agent.workflows",
    "openmed.agent.security",
    "openmed.agent.tools",
    "openmed.interop.fhir",
    "openmed.interop.omop",
    "openmed.interop.lineage",
    "openmed.mcp",
)


def test_governance_and_writeback_namespaces_are_in_scope_and_baseline():
    document = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert set(GOVERNANCE_NAMESPACES).issubset(api.PUBLIC_SUBPACKAGES)
    for namespace in GOVERNANCE_NAMESPACES:
        assert document["modules"][namespace]


def test_cli_names_governance_break_and_requires_announcement(
    subtests, tmp_path, capsys
):
    case_root = tmp_path
    for namespace, symbol, old_signature, current_members in [
        ("openmed.agent.approvals", "ApprovalToken", "(workflow_id, digest=...)", ()),
        (
            "openmed.interop.omop",
            "write_omop_duckdb",
            "(tables, path=...)",
            (_member("write_omop_duckdb", signature="(tables, path)"),),
        ),
    ]:
        for announced in [False, True]:
            with subtests.test(
                namespace=namespace,
                symbol=symbol,
                old_signature=old_signature,
                current_members=current_members,
                announced=announced,
            ):
                tmp_path = case_root / str(len(list(case_root.iterdir())))
                tmp_path.mkdir()
                capsys.readouterr()
                with pytest.MonkeyPatch.context() as monkeypatch:
                    baseline_path = tmp_path / "baseline.json"
                    allowlist_path = tmp_path / "allowlist.json"
                    api.write_baseline(
                        baseline_path,
                        [_surface(namespace, _member(symbol, signature=old_signature))],
                    )
                    location = f"{namespace}.{symbol}"
                    allowlist_path.write_text(
                        json.dumps(
                            {
                                "announced_breaks": {
                                    location: "Synthetic announced major-release removal after deprecation."
                                }
                                if announced
                                else {}
                            }
                        )
                    )
                    monkeypatch.setattr(
                        api,
                        "capture_surface",
                        lambda: [_surface(namespace, *current_members)],
                    )
                    result = api.main(
                        [
                            "--baseline",
                            str(baseline_path),
                            "--allowlist",
                            str(allowlist_path),
                        ]
                    )
                    captured = capsys.readouterr()
                    assert result == (0 if announced else 1)
                    assert location in (captured.out if announced else captured.err)
                    assert (
                        "Allowlisted breaking changes" in captured.out
                        if announced
                        else "BREAKING" in captured.err
                    )


def test_agent_namespace_addition_passes_cli_without_allowlisting(
    tmp_path, monkeypatch, capsys
):
    namespace = "openmed.agent.approvals"
    baseline_path = tmp_path / "baseline.json"
    allowlist_path = tmp_path / "allowlist.json"
    api.write_baseline(baseline_path, [_surface(namespace, _member("existing"))])
    allowlist_path.write_text(json.dumps({"announced_breaks": {}}))
    monkeypatch.setattr(
        api,
        "capture_surface",
        lambda: [
            _surface(namespace, _member("existing"), _member("new_review_contract"))
        ],
    )
    assert (
        api.main(["--baseline", str(baseline_path), "--allowlist", str(allowlist_path)])
        == 0
    )
    assert f"{namespace}.new_review_contract" in capsys.readouterr().out


@pytest.mark.slow
def test_gate_captures_governance_without_optional_mcp_hf_or_service_extras():
    script = f"""
import importlib.abc
import importlib.util
import sys

blocked = {{"mcp", "huggingface_hub", "datasets", "fastapi", "starlette", "uvicorn"}}
class MissingExtras(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in blocked:
            raise ModuleNotFoundError("optional extra unavailable", name=fullname)

sys.meta_path.insert(0, MissingExtras())
spec = importlib.util.spec_from_file_location("api_without_extras", {str(SCRIPT)!r})
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
snapshots = module.capture_surface()
captured = {{snapshot.module: snapshot for snapshot in snapshots}}
for namespace in {GOVERNANCE_NAMESPACES!r}:
    assert namespace in captured, namespace
    assert captured[namespace].members, namespace
assert module.run_check() == 0
assert not blocked.intersection(sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_current_surface_matches_committed_baseline():
    """The committed baseline must pass against today's surface (green CI)."""

    baseline = api.load_baseline(BASELINE)
    current = api.capture_surface()
    changes = api.diff_surface(baseline, current)
    allowlist = api.load_allowlist(ALLOWLIST)
    failures = api.unannounced_breaks(changes, allowlist)
    assert failures == [], [change.detail for change in failures]


def _assert_multimodal_baseline_coverage(baseline, current):
    baseline_modules = {snapshot.module for snapshot in baseline}
    missing = {
        snapshot.module
        for snapshot in current
        if snapshot.module.startswith(api.MULTIMODAL_PACKAGE + ".")
        and snapshot.module not in baseline_modules
    }
    assert not missing, (
        f"Missing multimodal baseline packages: {sorted(missing)}; "
        "run scripts/release/check_public_api.py --update"
    )


def test_public_multimodal_subpackages_are_in_committed_baseline():
    _assert_multimodal_baseline_coverage(
        api.load_baseline(BASELINE), api.capture_surface()
    )


@pytest.fixture
def nested_public_package(tmp_path, monkeypatch):
    sources = {
        "__init__.py": "__all__ = []\n",
        "multimodal/__init__.py": "__all__ = []\n",
        "multimodal/streaming/__init__.py": "__all__ = []\n",
        "multimodal/streaming/speech/__init__.py": (
            "def transcribe(audio, *, language='en'):\n    return None\n"
            "__all__: tuple[str, ...] = ('transcribe',)\n"
        ),
        "multimodal/vision/__init__.py": "# Namespace without exports.\n",
        "multimodal/vision/runtime/__init__.py": (
            "Plan = 1\n__all__ = list(('Plan',))\n"
        ),
        "multimodal/_private/__init__.py": (
            "raise AssertionError('private package imported')\n__all__ = ['hidden']\n"
        ),
        "multimodal/_private/child/__init__.py": "__all__ = ['hidden']\n",
        "multimodal/no_exports/__init__.py": (
            "raise AssertionError('internal package imported')\n"
        ),
        "multimodal/optional/__init__.py": (
            "raise ModuleNotFoundError('synthetic missing extra')\n__all__ = ['Extra']\n"
        ),
        "multimodal/optional/child/__init__.py": "__all__ = ['Extra']\n",
        "multimodal/invalid/__init__.py": "not valid Python!\n",
        "multimodal/helper.py": (
            "raise AssertionError('non-package imported')\n__all__ = ['helper']\n"
        ),
    }
    package = tmp_path / "api_fixture"
    for relative, source in sources.items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "MULTIMODAL_PACKAGE", "api_fixture.multimodal")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        yield package
    finally:
        for name in list(sys.modules):
            if name == "api_fixture" or name.startswith("api_fixture."):
                sys.modules.pop(name)


def _capture_fixture():
    return api.capture_surface(
        top_level="api_fixture",
        subpackages=("api_fixture.multimodal", "api_fixture.multimodal.streaming"),
    )


def test_nested_public_packages_are_captured_without_optional_or_private_modules(
    nested_public_package,
):
    expected = {
        "api_fixture",
        "api_fixture.multimodal",
        "api_fixture.multimodal.streaming",
        "api_fixture.multimodal.streaming.speech",
        "api_fixture.multimodal.vision.runtime",
    }
    first = _capture_fixture()
    assert {snapshot.module for snapshot in first} == expected
    assert len(first) == len(expected)  # Explicit/discovered packages are deduplicated.
    assert api.surface_to_document(first) == api.surface_to_document(_capture_fixture())
    document = api.surface_to_document(first)["modules"]
    assert document["api_fixture.multimodal.streaming.speech"]["transcribe"] == {
        "kind": "function",
        "signature": "(audio, kw:language=...)",
    }
    assert (
        document["api_fixture.multimodal.vision.runtime"]["Plan"]["kind"] == "constant"
    )
    assert "api_fixture.multimodal.no_exports" not in sys.modules
    assert "api_fixture.multimodal._private" not in sys.modules


def test_discovery_does_not_import_candidates(nested_public_package, monkeypatch):
    def unexpected_import(name):
        pytest.fail(f"Discovery imported {name}")

    monkeypatch.setattr(api.importlib, "import_module", unexpected_import)
    candidates = api.discover_public_subpackages(api.MULTIMODAL_PACKAGE)
    assert candidates == tuple(sorted(candidates))
    assert "api_fixture.multimodal.streaming.speech" in candidates
    assert "api_fixture.multimodal.optional" in candidates
    assert not any("._private" in name or ".no_exports" in name for name in candidates)


def test_nested_export_removal_is_breaking(nested_public_package):
    baseline = _capture_fixture()
    module_name = "api_fixture.multimodal.streaming.speech"
    sys.modules[module_name].__all__ = []
    # Static exports take precedence, so mutate the synthetic declaration too.
    path = nested_public_package / "multimodal/streaming/speech/__init__.py"
    path.write_text("__all__ = []\n", encoding="utf-8")
    failures = api.unannounced_breaks(
        api.diff_surface(baseline, _capture_fixture()), set()
    )
    assert [(change.location, change.kind) for change in failures] == [
        (module_name + ".transcribe", "removed")
    ]


def test_baseline_coverage_rejects_missing_nested_packages(nested_public_package):
    current = _capture_fixture()
    # Even an empty public package needs coverage, before its first export lands.
    baseline = [s for s in current if s.module != "api_fixture.multimodal.streaming"]
    with pytest.raises(AssertionError, match="api_fixture.multimodal.streaming"):
        _assert_multimodal_baseline_coverage(baseline, current)
    _assert_multimodal_baseline_coverage(current, current)


def test_run_check_passes_against_committed_baseline():
    assert api.run_check(BASELINE, ALLOWLIST) == 0


def test_capture_and_document_round_trip(tmp_path):
    original = api.capture_surface()
    document = api.surface_to_document(original)

    path = tmp_path / "baseline.json"
    api.write_baseline(path, original)
    reloaded_document = json.loads(path.read_text(encoding="utf-8"))
    assert reloaded_document == document

    rehydrated = api.document_to_surface(reloaded_document)
    # Re-diffing a surface against its own serialized baseline yields no change.
    assert api.diff_surface(rehydrated, original) == []


def test_baseline_is_deterministic():
    first = api.surface_to_document(api.capture_surface())
    second = api.surface_to_document(api.capture_surface())
    assert first == second


def test_enum_signature_uses_stable_lookup_contract():
    class Status(api.enum.Enum):
        READY = "ready"

    assert api._member_signature(Status, "class") == "(value)"


def test_type_alias_kind_is_stable(subtests):
    for alias in [api.Any, tuple[int, int], Callable[[str], int]]:
        with subtests.test(alias=alias):
            assert api._member_kind(alias) == "type_alias"
            assert api._member_signature(alias, "type_alias") is None


def test_static_exports_capture_top_level_public_names():
    exports = api._static_exports("openmed")
    assert exports is not None
    assert "__version__" in exports
    assert "deidentify" in exports


def test_declared_unavailable_export_is_preserved(monkeypatch):
    module = ModuleType("openmed.optional")

    def available(value=1):
        return value

    def missing_optional(name):
        raise ModuleNotFoundError(f"optional dependency unavailable for {name}")

    module.available = available
    module.__getattr__ = missing_optional
    monkeypatch.setattr(
        api, "_static_exports", lambda module_name: ("available", "optional_symbol")
    )
    monkeypatch.setattr(api.importlib, "import_module", lambda module_name: module)

    snapshot = api.capture_module("openmed.optional")
    assert snapshot is not None
    members = {member.name: member for member in snapshot.members}
    assert members["available"].kind == "function"
    assert members["optional_symbol"].kind == "unavailable"


def test_module_with_missing_optional_dependency_is_skipped(monkeypatch):
    def missing_module(module_name):
        raise ModuleNotFoundError(f"optional dependency unavailable for {module_name}")

    monkeypatch.setattr(api.importlib, "import_module", missing_module)
    assert api.capture_module("openmed.optional") is None


# --- Removal is flagged as breaking ----------------------------------------


def test_injected_removal_is_flagged_breaking():
    baseline = [_surface("openmed", _member("stays"), _member("removed_symbol"))]
    current = [_surface("openmed", _member("stays"))]

    changes = api.diff_surface(baseline, current)
    removed = [change for change in changes if change.name == "removed_symbol"]
    assert len(removed) == 1
    assert removed[0].kind == "removed"
    assert removed[0].breaking is True

    failures = api.unannounced_breaks(changes, allowlist=set())
    assert [change.location for change in failures] == ["openmed.removed_symbol"]


def test_removal_can_be_announced_via_allowlist():
    baseline = [_surface("openmed", _member("removed_symbol"))]
    current = [_surface("openmed")]

    changes = api.diff_surface(baseline, current)
    allowlisted = api.unannounced_breaks(changes, allowlist={"openmed.removed_symbol"})
    assert allowlisted == []


def test_kind_change_is_breaking(subtests):
    for before, after in [
        ("function", "class"),
        ("type_alias", "class"),
        ("type_alias", "callable"),
        ("type_alias", "constant"),
    ]:
        with subtests.test(before=before, after=after):
            baseline = [_surface("openmed", _member("thing", kind=before))]
            current = [_surface("openmed", _member("thing", kind=after))]

            changes = api.diff_surface(baseline, current)
            assert len(changes) == 1
            assert changes[0].kind == "kind_changed"
            assert changes[0].breaking is True


# --- Additions are NOT breaking --------------------------------------------


def test_injected_addition_is_not_breaking():
    baseline = [_surface("openmed", _member("stays"))]
    current = [_surface("openmed", _member("stays"), _member("brand_new"))]

    changes = api.diff_surface(baseline, current)
    added = [change for change in changes if change.name == "brand_new"]
    assert len(added) == 1
    assert added[0].kind == "added"
    assert added[0].breaking is False

    assert api.unannounced_breaks(changes, allowlist=set()) == []


def test_new_module_is_all_additions():
    baseline = [_surface("openmed")]
    current = [
        _surface("openmed"),
        _surface("openmed.newpkg", _member("one"), _member("two")),
    ]

    changes = api.diff_surface(baseline, current)
    assert {change.name for change in changes} == {"one", "two"}
    assert all(change.kind == "added" for change in changes)
    assert api.unannounced_breaks(changes, allowlist=set()) == []


# --- Signature-change classification ---------------------------------------


def test_adding_optional_parameter_is_not_breaking():
    baseline = [_surface("openmed", _member("f", signature="(text=...)"))]
    current = [_surface("openmed", _member("f", signature="(text=..., extra=...)"))]

    changes = api.diff_surface(baseline, current)
    assert len(changes) == 1
    assert changes[0].kind == "signature_changed"
    assert changes[0].breaking is False
    assert api.unannounced_breaks(changes, allowlist=set()) == []


def test_adding_required_parameter_is_breaking():
    baseline = [_surface("openmed", _member("f", signature="(text=...)"))]
    current = [_surface("openmed", _member("f", signature="(text=..., required)"))]

    changes = api.diff_surface(baseline, current)
    assert changes[0].breaking is True


def test_removing_parameter_is_breaking():
    baseline = [_surface("openmed", _member("f", signature="(a, b=...)"))]
    current = [_surface("openmed", _member("f", signature="(a)"))]

    changes = api.diff_surface(baseline, current)
    assert changes[0].breaking is True


def test_making_optional_parameter_required_is_breaking():
    baseline = [_surface("openmed", _member("f", signature="(a=...)"))]
    current = [_surface("openmed", _member("f", signature="(a)"))]

    changes = api.diff_surface(baseline, current)
    assert changes[0].breaking is True


def test_reordering_positional_parameters_is_breaking():
    baseline = [_surface("openmed", _member("f", signature="(a, b)"))]
    current = [_surface("openmed", _member("f", signature="(b, a)"))]

    changes = api.diff_surface(baseline, current)
    assert changes[0].breaking is True


def test_widening_with_kwargs_is_not_breaking():
    baseline = [_surface("openmed", _member("f", signature="(a=...)"))]
    current = [_surface("openmed", _member("f", signature="(a=..., **kwargs)"))]

    changes = api.diff_surface(baseline, current)
    assert changes[0].breaking is False


def test_positional_parameter_becoming_keyword_only_is_breaking():
    baseline = [_surface("openmed", _member("f", signature="(value)"))]
    current = [_surface("openmed", _member("f", signature="(kw:value)"))]

    changes = api.diff_surface(baseline, current)
    assert changes[0].breaking is True


def test_keyword_only_parameter_becoming_positional_is_not_breaking():
    baseline = [_surface("openmed", _member("f", signature="(kw:value=...)"))]
    current = [_surface("openmed", _member("f", signature="(value=...)"))]

    changes = api.diff_surface(baseline, current)
    assert changes[0].breaking is False


def test_positional_parameter_becoming_positional_only_is_breaking():
    baseline = [_surface("openmed", _member("f", signature="(value)"))]
    current = [_surface("openmed", _member("f", signature="(po:value)"))]

    changes = api.diff_surface(baseline, current)
    assert changes[0].breaking is True


def test_inserting_optional_positional_parameter_is_breaking():
    baseline = [_surface("openmed", _member("f", signature="(first=..., second=...)"))]
    current = [
        _surface(
            "openmed",
            _member("f", signature="(first=..., inserted=..., second=...)"),
        )
    ]

    changes = api.diff_surface(baseline, current)
    assert changes[0].breaking is True


def test_changing_default_value_is_not_breaking():
    # The capture format records only whether a default exists, so a changed
    # default value never even registers as a diff.
    assert api._member_signature.__doc__  # sanity: helper is documented
    baseline = [_surface("openmed", _member("f", signature="(a=...)"))]
    current = [_surface("openmed", _member("f", signature="(a=...)"))]
    assert api.diff_surface(baseline, current) == []


# --- Missing optional dependencies must not cause false removals -----------


def test_module_absent_from_current_is_not_reported_removed():
    baseline = [
        _surface("openmed", _member("stays")),
        _surface("openmed.optional", _member("gone_because_uninstalled")),
    ]
    current = [_surface("openmed", _member("stays"))]

    changes = api.diff_surface(baseline, current)
    assert changes == []


def test_unavailable_current_export_is_not_reported_changed():
    baseline = [_surface("openmed", _member("optional_symbol"))]
    current = [
        _surface(
            "openmed",
            _member("optional_symbol", kind="unavailable", signature=None),
        )
    ]

    assert api.diff_surface(baseline, current) == []


# --- CLI behaviour ----------------------------------------------------------


@pytest.mark.slow
def test_update_writes_baseline_then_check_passes(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    allowlist_path = tmp_path / "allowlist.json"
    allowlist_path.write_text(json.dumps({"announced_breaks": {}}), encoding="utf-8")

    assert api.main(["--update", "--baseline", str(baseline_path)]) == 0
    assert baseline_path.exists()
    assert (
        api.main(
            [
                "--baseline",
                str(baseline_path),
                "--allowlist",
                str(allowlist_path),
            ]
        )
        == 0
    )


def test_missing_baseline_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        api.load_baseline(tmp_path / "does-not-exist.json")


def test_allowlist_accepts_bare_mapping(tmp_path):
    allowlist_path = tmp_path / "allowlist.json"
    allowlist_path.write_text(
        json.dumps({"openmed.gone": "removed in 2.0"}), encoding="utf-8"
    )
    assert api.load_allowlist(allowlist_path) == {"openmed.gone"}


def test_committed_allowlist_loads():
    # Every announcement must explain an actual break against the baseline;
    # future or stale exemptions must not silently suppress the gate.
    announced = api.load_allowlist(ALLOWLIST)
    current_breaks = {
        change.location
        for change in api.diff_surface(
            api.load_baseline(BASELINE), api.capture_surface()
        )
        if change.breaking
    }
    assert announced <= current_breaks
    document = json.loads(ALLOWLIST.read_text(encoding="utf-8"))
    assert all(
        isinstance(reason, str) and reason.strip()
        for reason in document["announced_breaks"].values()
    )


# --- Policy documentation ---------------------------------------------------


def test_deprecation_policy_doc_exists():
    text = POLICY_DOC.read_text(encoding="utf-8")
    assert "Deprecation" in text
    assert "public_api_allowlist.json" in text
    assert "check_public_api.py" in text


# --- Experimental members ----------------------------------------------------

STABILITY_LITERAL = (
    "__openmed_stability__ = {\n"
    '    "level": "experimental",\n'
    '    "feature": "private_learning",\n'
    '    "ga_target": "7.0",\n'
    "}\n"
)
EXPERIMENTAL_DECORATOR = (
    "@experimental(feature='private_learning', since='4.2', ga_target='7.0')\n"
)
RELEASED_PRIVATE_LEARNING_MODULES = (
    "openmed.training.federated_metrics",
    "openmed.training.federated_round",
    "openmed.training.federated_schedule",
    "openmed.training.federated_schema_fingerprint",
    "openmed.training.federated_status",
    "openmed.training.federated_update_metadata",
    "openmed.training.private_training_schemas",
)


def _experimental(name: str, kind: str = "function", signature="(text=...)"):
    return api.MemberSnapshot(
        name=name, kind=kind, signature=signature, stability=api.EXPERIMENTAL
    )


STABLE_HELPERS = (
    "def stable_fn(text, mode=None):\n    return text\n\nSTABLE_LIMIT = 3\n"
)


@pytest.fixture
def experimental_package(tmp_path, monkeypatch):
    """A synthetic tree with an experimental package and stable re-exports."""

    sources = {
        "apix/__init__.py": "__all__ = []\n",
        "apix/stable_ns/__init__.py": (
            "from apix.labs.charter import charter_digest\n"
            "from .flagged import flagged_fn\n"
            "from .helpers import STABLE_LIMIT, stable_fn\n"
            "from .relay import RELAYED_LIMIT\n"
            "__all__ = [\n"
            "    'RELAYED_LIMIT', 'STABLE_LIMIT', 'charter_digest', 'flagged_fn',\n"
            "    'stable_fn',\n"
            "]\n"
        ),
        "apix/stable_ns/helpers.py": STABLE_HELPERS,
        "apix/stable_ns/flagged.py": (
            "from openmed.utils.stability import experimental\n\n\n"
            + EXPERIMENTAL_DECORATOR
            + "def flagged_fn(value, *, strict=False):\n    return value\n"
        ),
        "apix/stable_ns/relay.py": (
            "from ..labs.charter import CHARTER_LIMIT as RELAYED_LIMIT\n"
        ),
        "apix/labs/__init__.py": STABILITY_LITERAL,
        "apix/labs/charter.py": (
            STABILITY_LITERAL
            + "__all__ = ['CHARTER_LIMIT', 'charter_digest']\n"
            + "CHARTER_LIMIT = 5\n\n\n"
            + "def charter_digest(record, *, salt=None):\n    return record\n"
        ),
        "apix/labs/_private.py": STABILITY_LITERAL + "__all__ = ['hidden']\n",
        "apix/labs/no_exports.py": (
            STABILITY_LITERAL + "raise AssertionError('internal module imported')\n"
        ),
        "apix/labs_metrics.py": (
            "__all__ = ['envelope']\n\n\ndef envelope(value):\n    return value\n"
        ),
    }
    package = tmp_path / "apix"
    for relative, source in sources.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        yield package
    finally:
        _forget_fixture_modules()


def _forget_fixture_modules():
    for name in list(sys.modules):
        if name == "apix" or name.startswith("apix."):
            sys.modules.pop(name)


def _capture_experimental_fixture():
    _forget_fixture_modules()
    return api.capture_surface(
        top_level="apix",
        subpackages=("apix.stable_ns", "apix.labs_metrics"),
        experimental_packages=("apix.labs",),
    )


def _stabilities(snapshots):
    return {
        f"{snapshot.module}.{member.name}": member.stability
        for snapshot in snapshots
        for member in snapshot.members
    }


def _run_cli(tmp_path, monkeypatch, baseline, current, allowlist=None):
    baseline_path = tmp_path / "baseline.json"
    allowlist_path = tmp_path / "allowlist.json"
    api.write_baseline(baseline_path, baseline)
    allowlist_path.write_text(
        json.dumps(allowlist or {"announced_breaks": {}}), encoding="utf-8"
    )
    monkeypatch.setattr(api, "capture_surface", lambda: current)
    return api.main(
        ["--baseline", str(baseline_path), "--allowlist", str(allowlist_path)]
    )


def test_experimental_markers_are_classified_from_source(experimental_package):
    snapshots = _capture_experimental_fixture()
    assert _stabilities(snapshots) == {
        # Defined in the experimental package, re-exported by a stable one.
        "apix.stable_ns.charter_digest": api.EXPERIMENTAL,
        # Decorated with @experimental in an otherwise stable module.
        "apix.stable_ns.flagged_fn": api.EXPERIMENTAL,
        # A constant relayed from the experimental package by a stable module.
        "apix.stable_ns.RELAYED_LIMIT": api.EXPERIMENTAL,
        "apix.stable_ns.STABLE_LIMIT": api.STABLE,
        "apix.stable_ns.stable_fn": api.STABLE,
        # A sibling module whose name merely starts with the package name.
        "apix.labs_metrics.envelope": api.STABLE,
        "apix.labs.charter.CHARTER_LIMIT": api.EXPERIMENTAL,
        "apix.labs.charter.charter_digest": api.EXPERIMENTAL,
    }
    modules = {snapshot.module for snapshot in snapshots}
    assert "apix.labs" in modules  # tracked before its first export
    assert not {"apix.labs._private", "apix.labs.no_exports"} & modules
    assert "apix.labs.no_exports" not in sys.modules

    document = api.surface_to_document(snapshots)["modules"]
    assert document["apix.labs"] == {}
    assert document["apix.labs.charter"]["charter_digest"] == {
        "kind": "function",
        "signature": "(record, kw:salt=...)",
        "stability": "experimental",
    }
    # Stable is the default, so stable members carry no stability field.
    assert document["apix.stable_ns"]["stable_fn"] == {
        "kind": "function",
        "signature": "(text, mode=...)",
    }


def test_stability_is_read_statically_without_imports(
    experimental_package, monkeypatch
):
    def unexpected_import(name):
        pytest.fail(f"Stability classification imported {name}")

    monkeypatch.setattr(api.importlib, "import_module", unexpected_import)
    resolver = api.StabilityResolver()
    expected = {
        "charter_digest": api.EXPERIMENTAL,
        "flagged_fn": api.EXPERIMENTAL,
        "RELAYED_LIMIT": api.EXPERIMENTAL,
        "STABLE_LIMIT": api.STABLE,
        "stable_fn": api.STABLE,
    }
    for name, stability in expected.items():
        assert (
            resolver.member_stability("apix.stable_ns", name, available=False)
            == stability
        ), name
    assert api.discover_experimental_modules("apix.labs") == (
        "apix.labs",
        "apix.labs.charter",
    )
    assert api.discover_experimental_modules("apix.absent") == ()
    assert not any(name.startswith("apix") for name in sys.modules)


def test_experimental_function_losing_a_parameter_passes(
    experimental_package, tmp_path, monkeypatch, capsys
):
    baseline = _capture_experimental_fixture()
    charter = experimental_package / "labs" / "charter.py"
    charter.write_text(
        charter.read_text(encoding="utf-8").replace(", *, salt=None", ""),
        encoding="utf-8",
    )
    current = _capture_experimental_fixture()

    changes = api.diff_surface(baseline, current)
    changed = {
        change.location: change for change in changes if change.name == "charter_digest"
    }
    assert set(changed) == {
        "apix.labs.charter.charter_digest",
        "apix.stable_ns.charter_digest",
    }
    assert all(change.breaking and change.experimental for change in changed.values())
    assert api.unannounced_breaks(changes, set()) == []

    assert _run_cli(tmp_path, monkeypatch, baseline, current) == 0
    captured = capsys.readouterr()
    assert "Public API check passed" in captured.out
    assert "Experimental changes (2)" in captured.out
    assert (
        "- EXPERIMENTAL apix.labs.charter.charter_digest (signature_changed, breaking)"
    ) in captured.out
    assert "Experimental surface (5 members)" in captured.out
    assert "BREAKING" not in captured.err


def test_same_change_to_stable_member_fails(
    experimental_package, tmp_path, monkeypatch, capsys
):
    baseline = _capture_experimental_fixture()
    helpers = experimental_package / "stable_ns" / "helpers.py"
    helpers.write_text(STABLE_HELPERS.replace(", mode=None", ""), encoding="utf-8")
    current = _capture_experimental_fixture()

    failures = api.unannounced_breaks(api.diff_surface(baseline, current), set())
    assert [(change.location, change.kind) for change in failures] == [
        ("apix.stable_ns.stable_fn", "signature_changed")
    ]
    assert _run_cli(tmp_path, monkeypatch, baseline, current) == 1
    captured = capsys.readouterr()
    assert "- BREAKING apix.stable_ns.stable_fn" in captured.err
    assert "EXPERIMENTAL" not in captured.out


def test_remarking_stable_member_needs_reclassification_entry(
    experimental_package, tmp_path, monkeypatch, capsys, subtests
):
    baseline = _capture_experimental_fixture()
    helpers = experimental_package / "stable_ns" / "helpers.py"
    helpers.write_text(
        "from openmed.utils.stability import experimental\n\n\n"
        + EXPERIMENTAL_DECORATOR
        + STABLE_HELPERS,
        encoding="utf-8",
    )
    current = _capture_experimental_fixture()
    location = "apix.stable_ns.stable_fn"
    assert _stabilities(current)[location] == api.EXPERIMENTAL
    reason = "Synthetic reviewed withdrawal of the stability promise."

    for allowlist, expected in [
        ({"announced_breaks": {}}, 1),
        ({"announced_breaks": {location: reason}}, 1),
        (
            {
                "announced_breaks": {},
                "experimental_reclassifications": {location: reason},
            },
            0,
        ),
    ]:
        with subtests.test(allowlist=allowlist):
            capsys.readouterr()
            assert (
                _run_cli(tmp_path, monkeypatch, baseline, current, allowlist)
                == expected
            )
            captured = capsys.readouterr()
            if expected:
                assert f"- BREAKING {location}" in captured.err
                assert "experimental_reclassifications" in captured.err
            else:
                assert location in captured.out


def test_stability_transitions_are_classified():
    module = "openmed.example"
    cases = [
        # (baseline member, current member, expected kinds, failing kinds)
        (_experimental("f"), None, ["removed"], []),
        (
            _experimental("f", signature="(a, b=...)"),
            _experimental("f", signature="(a)"),
            ["signature_changed"],
            [],
        ),
        (
            _experimental("f", kind="function"),
            _experimental("f", kind="class"),
            ["kind_changed"],
            [],
        ),
        (_experimental("f"), _member("f"), ["stability_changed"], []),
        (
            _member("f"),
            _experimental("f"),
            ["stability_changed"],
            ["stability_changed"],
        ),
        (
            _member("f", signature="(a, b=...)"),
            _experimental("f", signature="(a)"),
            ["signature_changed", "stability_changed"],
            ["signature_changed", "stability_changed"],
        ),
        (_member("f", signature="(a, b=...)"), None, ["removed"], ["removed"]),
    ]
    for old, new, kinds, failing in cases:
        baseline = [_surface(module, old)]
        current = [_surface(module, *(() if new is None else (new,)))]
        changes = api.diff_surface(baseline, current)
        assert [change.kind for change in changes] == kinds, (old, new)
        failures = api.unannounced_breaks(changes, set())
        assert [change.kind for change in failures] == failing, (old, new)

    promotion = api.diff_surface(
        [_surface(module, _experimental("f"))], [_surface(module, _member("f"))]
    )[0]
    assert promotion.experimental and not promotion.breaking
    demotion = api.diff_surface(
        [_surface(module, _member("f"))], [_surface(module, _experimental("f"))]
    )
    location = f"{module}.f"
    assert api.unannounced_breaks(demotion, {location}) == demotion
    assert api.unannounced_breaks(demotion, set(), {location}) == []


def test_experimental_additions_are_reported_apart_from_stable_ones(capsys):
    baseline = [_surface("openmed.example", _member("kept"))]
    current = [
        _surface(
            "openmed.example", _member("kept"), _member("added"), _experimental("trial")
        ),
        _surface("openmed.example.lab", _experimental("probe")),
    ]
    changes = api.diff_surface(baseline, current)
    assert {change.name: change.experimental for change in changes} == {
        "added": False,
        "probe": True,
        "trial": True,
    }
    api.print_report(changes, [], current)
    out = capsys.readouterr().out
    experimental_section, additions_section = out.split("Backwards-compatible")
    assert "- EXPERIMENTAL openmed.example.trial (added)" in experimental_section
    assert "- EXPERIMENTAL openmed.example.lab.probe (added)" in experimental_section
    assert "openmed.example.added" in additions_section
    assert "trial" not in additions_section
    assert "Experimental surface (2 members)" in additions_section
    assert "- openmed.example.lab: 1" in additions_section


def test_baseline_stability_field_round_trips_and_defaults_to_stable(tmp_path):
    snapshots = [_surface("openmed.example", _member("kept"), _experimental("trial"))]
    path = tmp_path / "baseline.json"
    api.write_baseline(path, snapshots)
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["modules"]["openmed.example"] == {
        "kept": {"kind": "function", "signature": "(text=...)"},
        "trial": {
            "kind": "function",
            "signature": "(text=...)",
            "stability": "experimental",
        },
    }
    assert api.load_baseline(path) == snapshots

    document["modules"]["openmed.example"]["kept"]["stability"] = "beta"
    with pytest.raises(ValueError, match="unknown stability"):
        api.document_to_surface(document)
    with pytest.raises(ValueError, match="unknown stability"):
        api.surface_to_document(
            [
                _surface(
                    "openmed.example",
                    api.MemberSnapshot(
                        name="x", kind="constant", signature=None, stability="beta"
                    ),
                )
            ]
        )


def test_malformed_stability_declaration_fails_closed(tmp_path, monkeypatch):
    path = tmp_path / "apiy" / "__init__.py"
    path.parent.mkdir()
    path.write_text(
        "__openmed_stability__ = dict(level='experimental')\n", encoding="utf-8"
    )
    monkeypatch.setattr(api, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="literal dict of strings"):
        api.StabilityResolver().declared_level("apiy")


def test_declared_level_matches_the_runtime_reader():
    from openmed.utils.stability import read_module_stability

    resolver = api.StabilityResolver()
    paths = [
        path
        for package in api.EXPERIMENTAL_PACKAGES
        for path in sorted(ROOT.joinpath(*package.split(".")).rglob("*.py"))
    ]
    paths += [
        ROOT.joinpath(*name.split(".")).with_suffix(".py")
        for name in RELEASED_PRIVATE_LEARNING_MODULES
    ]
    paths.append(ROOT / "openmed" / "utils" / "stability.py")
    for path in paths:
        relative = path.relative_to(ROOT).with_suffix("")
        parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
        declaration = read_module_stability(path)
        expected = None if declaration is None else declaration.get("level")
        assert resolver.declared_level(".".join(parts)) == expected, path


def test_released_private_learning_contracts_stay_stable():
    training = importlib.import_module("openmed.training")
    resolver = api.StabilityResolver()
    assert resolver.namespace_is_experimental("openmed.training.federated")
    checked = 0
    for module_name in RELEASED_PRIVATE_LEARNING_MODULES:
        assert not resolver.namespace_is_experimental(module_name), module_name
        module = importlib.import_module(module_name)
        for name in sorted(set(training.__all__) & set(vars(module))):
            obj = getattr(training, name)
            assert obj is getattr(module, name)
            for exporter in ("openmed.training", module_name):
                assert resolver.member_stability(exporter, name, obj) == api.STABLE, (
                    f"{exporter}.{name}"
                )
                assert (
                    resolver.member_stability(exporter, name, available=False)
                    == api.STABLE
                ), f"{exporter}.{name}"
            checked += 1
    assert checked >= 40
    marker = training.PRIVATE_LEARNING_STABILITY
    assert resolver.member_stability(
        "openmed.training", "PRIVATE_LEARNING_STABILITY", marker
    ) == (api.STABLE)


def test_committed_baseline_tracks_experimental_packages_only_as_experimental():
    document = json.loads(BASELINE.read_text(encoding="utf-8"))["modules"]
    assert api.EXPERIMENTAL_PACKAGES == (
        "openmed.training.federated",
        "openmed.compliance.governance",
    )
    for package in api.EXPERIMENTAL_PACKAGES:
        assert package in document
    for module_name, members in document.items():
        in_package = any(
            module_name == package or module_name.startswith(package + ".")
            for package in api.EXPERIMENTAL_PACKAGES
        )
        for name, member in members.items():
            if in_package:
                assert member.get("stability") == "experimental", (module_name, name)
    # The stability API itself, and every released contract, stays stable.
    for name in ("experimental", "OpenMedExperimentalWarning"):
        assert "stability" not in document["openmed.utils"][name]


def test_committed_reclassifications_explain_actual_remarks():
    document = json.loads(ALLOWLIST.read_text(encoding="utf-8"))
    entries = document["experimental_reclassifications"]
    assert all(
        isinstance(reason, str) and reason.strip() for reason in entries.values()
    )
    remarks = {
        change.location
        for change in api.diff_surface(
            api.load_baseline(BASELINE), api.capture_surface()
        )
        if change.kind == "stability_changed" and change.breaking
    }
    assert api.load_reclassifications(ALLOWLIST) <= remarks


def test_deprecation_policy_documents_experimental_reporting():
    text = POLICY_DOC.read_text(encoding="utf-8")
    assert "experimental_reclassifications" in text
    assert "Experimental changes" in text
    assert '"stability": "experimental"' in text

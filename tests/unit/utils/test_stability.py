"""Tests for experimental-API stability markers and their structural guard."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import subprocess
import sys
import warnings
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

import pytest

from openmed.training import PRIVATE_LEARNING_STABILITY
from openmed.utils import stability
from openmed.utils.stability import (
    EXPERIMENTAL,
    STABILITY_ATTRIBUTE,
    OpenMedExperimentalWarning,
    experimental,
    read_module_stability,
)
from tests.fixtures.private_learning_forbidden import FORBIDDEN_FIELD_CASES

ROOT = Path(__file__).resolve().parents[3]

# Packages whose every module must declare the private-learning marker. The
# modules are discovered from the filesystem, so new modules are checked
# without editing this test.
EXPERIMENTAL_PACKAGES = ("openmed.training.federated", "openmed.compliance.governance")

# Pinned literal: changing the GA target or feature name is a policy change
# that must update this test, the package declarations and the docs together.
EXPECTED_DECLARATION = {
    "level": "experimental",
    "feature": "private_learning",
    "ga_target": "7.0",
}

_MARKERS = [case.marker for case in FORBIDDEN_FIELD_CASES if case.marker]


@pytest.fixture(autouse=True)
def _fresh_warning_registry() -> Iterator[None]:
    stability._reset_experimental_warnings()
    yield
    stability._reset_experimental_warnings()


def _experimental_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [
        str(item.message)
        for item in caught
        if issubclass(item.category, OpenMedExperimentalWarning)
    ]


def test_decorated_function_warns_once_and_records_metadata() -> None:
    @experimental(feature="synthetic_feature", since="4.2", ga_target="7.0")
    def synthetic(value: str, *, note: str = "") -> str:
        """Return the supplied value."""

        return value

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for marker in _MARKERS:
            assert synthetic(marker, note=marker) == marker

    messages = _experimental_warnings(caught)
    assert len(messages) == 1
    assert "synthetic_feature" in messages[0]
    assert "7.0" in messages[0]
    assert not [marker for marker in _MARKERS if marker in messages[0]]
    assert caught[0].filename == __file__
    assert synthetic.__name__ == "synthetic"
    assert synthetic.__doc__ == "Return the supplied value."
    assert list(inspect.signature(synthetic).parameters) == ["value", "note"]
    assert getattr(synthetic, STABILITY_ATTRIBUTE) == {
        "level": EXPERIMENTAL,
        "feature": "synthetic_feature",
        "since": "4.2",
        "ga_target": "7.0",
    }
    with pytest.raises(TypeError):
        synthetic.__openmed_stability__["level"] = "stable"  # type: ignore[index]


def test_warning_is_per_feature_not_per_api() -> None:
    @experimental(feature="feature_a", since="4.2", ga_target="7.0")
    def first() -> None:
        """First API of feature A."""

    @experimental(feature="feature_a", since="4.3", ga_target="7.0")
    def second() -> None:
        """Second API of feature A."""

    @experimental(feature="feature_b", since="4.2", ga_target="8.0")
    def other() -> None:
        """Only API of feature B."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            first()
            second()
            other()

    messages = _experimental_warnings(caught)
    assert len(messages) == 2
    assert "feature_a" in messages[0] and "7.0" in messages[0]
    assert "feature_b" in messages[1] and "8.0" in messages[1]


def test_decorated_class_warns_on_instantiation_only() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @experimental(feature="synthetic_class_feature", since="4.2", ga_target="7.0")
        class Synthetic:
            """Small experimental class fixture."""

            def __init__(self, value: str) -> None:
                self.value = value

        assert caught == []
        instances = [Synthetic(marker) for marker in _MARKERS]

    messages = _experimental_warnings(caught)
    assert len(messages) == 1
    assert not [marker for marker in _MARKERS if marker in messages[0]]
    assert all(isinstance(instance, Synthetic) for instance in instances)
    assert instances[0].value == _MARKERS[0]
    assert list(inspect.signature(Synthetic).parameters) == ["value"]
    assert Synthetic.__openmed_stability__["feature"] == "synthetic_class_feature"


def test_decorated_class_without_own_init_keeps_its_constructor() -> None:
    @experimental(feature="synthetic_tuple_feature", since="4.2", ga_target="7.0")
    class SyntheticPair(NamedTuple):
        """Experimental class whose constructor is ``__new__``."""

        left: int
        right: int

    @experimental(feature="synthetic_bare_feature", since="4.2", ga_target="7.0")
    class SyntheticBare:
        """Experimental class with neither ``__new__`` nor ``__init__``."""

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pair = SyntheticPair(1, right=2)
        bare = SyntheticBare()
        with pytest.raises(TypeError, match="takes no arguments"):
            SyntheticBare(1)

    assert pair == (1, 2)
    assert isinstance(bare, SyntheticBare)
    assert len(_experimental_warnings(caught)) == 2


def test_decorated_coroutine_stays_a_coroutine_function() -> None:
    @experimental(feature="synthetic_async_feature", since="4.2", ga_target="7.0")
    async def synthetic(value: int) -> int:
        """Return the supplied value."""

        return value

    assert inspect.iscoroutinefunction(synthetic)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert asyncio.run(synthetic(3)) == 3
        assert asyncio.run(synthetic(4)) == 4

    assert len(_experimental_warnings(caught)) == 1


def test_warning_filters_can_silence_or_refuse_experimental_use() -> None:
    calls: list[int] = []

    @experimental(feature="synthetic_filtered", since="4.2", ga_target="7.0")
    def synthetic() -> None:
        """Record a call."""

        calls.append(1)

    assert issubclass(OpenMedExperimentalWarning, UserWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("error", OpenMedExperimentalWarning)
        for _ in range(2):
            with pytest.raises(OpenMedExperimentalWarning):
                synthetic()
    assert calls == []

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=OpenMedExperimentalWarning)
        synthetic()
    assert caught == []
    assert calls == [1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("feature", ""),
        ("feature", "Private Learning"),
        ("feature", "placeholder-site-id"),
        ("since", ""),
        ("since", "v4.2"),
        ("ga_target", "seven"),
        ("ga_target", 7.0),
    ],
)
def test_experimental_rejects_malformed_metadata_without_echoing_it(
    field: str, value: object
) -> None:
    arguments: dict[str, object] = {
        "feature": "private_learning",
        "since": "4.2",
        "ga_target": "7.0",
    }
    arguments[field] = value

    with pytest.raises(ValueError, match=field) as error:
        experimental(**arguments)  # type: ignore[arg-type]

    if isinstance(value, str) and value:
        assert value not in str(error.value)


def test_experimental_rejects_non_callables() -> None:
    with pytest.raises(TypeError, match="functions and classes"):
        experimental(feature="private_learning", since="4.2", ga_target="7.0")(
            "not callable"
        )


def _module_name(root: Path, path: Path) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _package_modules(root: Path) -> list[Path]:
    modules: list[Path] = []
    for package in EXPERIMENTAL_PACKAGES:
        package_dir = root.joinpath(*package.split("."))
        modules.extend(sorted(package_dir.rglob("*.py")))
    return modules


def _declaration_failures(root: Path) -> dict[str, str]:
    """Map each experimental-package module that lacks the marker to a reason."""

    failures: dict[str, str] = {}
    for path in _package_modules(root):
        module = _module_name(root, path)
        try:
            declared = read_module_stability(path)
        except ValueError:
            failures[module] = f"{STABILITY_ATTRIBUTE} is not a literal dict"
            continue
        if declared is None:
            failures[module] = f"missing module-level {STABILITY_ATTRIBUTE}"
        elif declared != EXPECTED_DECLARATION:
            failures[module] = f"{STABILITY_ATTRIBUTE} is not the private-learning one"
    return failures


def test_every_experimental_package_module_declares_the_marker() -> None:
    discovered = {_module_name(ROOT, path) for path in _package_modules(ROOT)}
    assert set(EXPERIMENTAL_PACKAGES) <= discovered
    assert _declaration_failures(ROOT) == {}


def test_structural_check_names_each_module_without_the_marker(
    tmp_path: Path,
) -> None:
    declaration = f"{STABILITY_ATTRIBUTE} = {EXPECTED_DECLARATION!r}\n"
    governance = tmp_path / "openmed" / "compliance" / "governance"
    federated = tmp_path / "openmed" / "training" / "federated"
    nested = federated / "dp"
    for directory in (governance, nested):
        directory.mkdir(parents=True)
    (governance / "__init__.py").write_text(declaration)
    (federated / "__init__.py").write_text(declaration)
    (nested / "__init__.py").write_text(declaration)
    (federated / "declared.py").write_text('"""Declared."""\n\n' + declaration)
    (federated / "missing.py").write_text('"""No marker."""\n')
    (nested / "nested_missing.py").write_text("VALUE = 1\n")
    (governance / "in_function.py").write_text(
        "def build():\n    " + declaration.replace("\n", "\n    ")
    )
    (governance / "dynamic.py").write_text(
        f"{STABILITY_ATTRIBUTE} = dict(level='experimental')\n"
    )
    (governance / "other_target.py").write_text(
        f"{STABILITY_ATTRIBUTE} = "
        "{'level': 'experimental', 'feature': 'private_learning', 'ga_target': '8.0'}\n"
    )

    failures = _declaration_failures(tmp_path)

    assert sorted(failures) == [
        "openmed.compliance.governance.dynamic",
        "openmed.compliance.governance.in_function",
        "openmed.compliance.governance.other_target",
        "openmed.training.federated.dp.nested_missing",
        "openmed.training.federated.missing",
    ]
    assert "missing" in failures["openmed.training.federated.missing"]


def test_read_module_stability_accepts_annotated_and_rejects_non_literal(
    tmp_path: Path,
) -> None:
    annotated = tmp_path / "annotated.py"
    annotated.write_text(
        f"{STABILITY_ATTRIBUTE}: dict[str, str] = {EXPECTED_DECLARATION!r}\n"
    )
    assert read_module_stability(annotated) == EXPECTED_DECLARATION

    wrong_type = tmp_path / "wrong_type.py"
    wrong_type.write_text(f"{STABILITY_ATTRIBUTE} = {{'level': 1}}\n")
    with pytest.raises(ValueError, match="literal dict of strings"):
        read_module_stability(wrong_type)

    absent = tmp_path / "absent.py"
    absent.write_text("stability = 'experimental'\n")
    assert read_module_stability(absent) is None


def test_package_declarations_match_the_exported_constant() -> None:
    assert PRIVATE_LEARNING_STABILITY == EXPECTED_DECLARATION
    with pytest.raises(TypeError):
        PRIVATE_LEARNING_STABILITY["ga_target"] = "8.0"  # type: ignore[index]
    for package in EXPERIMENTAL_PACKAGES:
        module = importlib.import_module(package)
        assert getattr(module, STABILITY_ATTRIBUTE) == EXPECTED_DECLARATION


# The released v3.1 federated metadata contracts. They stay stable; new v4.2
# ``openmed/training/federated_*.py`` modules carry the experimental marker in
# place, so the released set is an explicit list rather than a glob.
RELEASED_FEDERATED_MODULES = (
    "federated_metrics",
    "federated_round",
    "federated_schedule",
    "federated_schema_fingerprint",
    "federated_status",
    "federated_update_metadata",
)


def _released_federated_modules() -> list[Path]:
    paths = [
        ROOT / "openmed" / "training" / f"{name}.py"
        for name in RELEASED_FEDERATED_MODULES
    ]
    for path in paths:
        assert path.is_file(), path.name
    return paths


def test_released_federated_contracts_are_not_marked_experimental() -> None:
    released = _released_federated_modules()
    assert released
    for path in released:
        assert read_module_stability(path) is None, path.name
        module = importlib.import_module(f"openmed.training.{path.stem}")
        marked = [
            name
            for name in getattr(module, "__all__", ())
            if hasattr(getattr(module, name), STABILITY_ATTRIBUTE)
        ]
        assert marked == [], path.name


def test_released_federated_validators_emit_no_warning() -> None:
    from openmed.training.federated_metrics import (
        FederatedMetricEnvelope,
        FederatedMetricKind,
        FederatedPrivacyMechanism,
        build_federated_metric_envelope,
    )
    from openmed.training.federated_round import (
        FederatedRoundLifecycle,
        FederatedRoundState,
        validate_round_transition,
    )
    from openmed.training.federated_schedule import FederatedRoundSchedule
    from openmed.training.federated_schema_fingerprint import same_update_schema
    from openmed.training.federated_status import build_federated_round_status
    from openmed.training.federated_update_metadata import (
        FEDERATED_UPDATE_METADATA_SCHEMA_VERSION,
        FederatedParameterMetadata,
        FederatedUpdateMetadata,
        FederatedUpdatePolicy,
    )

    model = "sha256:" + "a" * 64
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lifecycle = FederatedRoundLifecycle(state=FederatedRoundState.PLANNED)
        lifecycle = lifecycle.transition_to(FederatedRoundState.PREFLIGHT)
        FederatedRoundLifecycle.from_json(json.dumps(lifecycle.to_dict()))
        validate_round_transition(
            FederatedRoundState.PREFLIGHT, FederatedRoundState.COLLECTING
        )
        schedule = FederatedRoundSchedule(
            enrollment_starts_at=start,
            update_submission_starts_at=start + timedelta(hours=1),
            aggregation_starts_at=start + timedelta(hours=2),
            evaluation_starts_at=start + timedelta(hours=3),
            finishes_at=start + timedelta(hours=4),
        )
        FederatedRoundSchedule.from_json(json.dumps(schedule.to_dict()))
        build_federated_round_status(
            state=FederatedRoundState.COLLECTING,
            participant_count=12,
            completed_participant_count=6,
            required_quorum=10,
        ).to_dict()
        envelope = build_federated_metric_envelope(
            metric_id="safe_completion_rate",
            metric_kind=FederatedMetricKind.RATE,
            aggregate_value=0.82,
            clipping_lower_bound=0.0,
            clipping_upper_bound=1.0,
            privacy_mechanism=FederatedPrivacyMechanism.THRESHOLD_ONLY,
            privacy_mechanism_version="v1",
            participant_count=12,
        )
        FederatedMetricEnvelope.from_dict(envelope.to_dict())
        policy = FederatedUpdatePolicy(
            model_digest=model,
            parameters=(
                FederatedParameterMetadata("adapter.lora_A.weight", (2, 3), "float32"),
            ),
            max_total_elements=6,
        )
        payload = {
            "schema_version": FEDERATED_UPDATE_METADATA_SCHEMA_VERSION,
            "model_digest": model,
            "adapter_format": "dense",
            "parameters": [
                {"name": "adapter.lora_A.weight", "shape": [2, 3], "dtype": "float32"}
            ],
            "total_elements": 6,
            "update_digest": "sha256:" + "b" * 64,
            "clipped": True,
        }
        metadata = FederatedUpdateMetadata.from_dict(payload, policy=policy)
        parsed = FederatedUpdateMetadata.from_json(json.dumps(payload), policy=policy)
        assert same_update_schema(metadata, parsed)

    assert [str(item.message) for item in caught] == []


def test_imports_emit_no_warning_and_first_use_warns_in_a_fresh_process() -> None:
    script = (
        f"RELEASED_FEDERATED_MODULES = {RELEASED_FEDERATED_MODULES!r}\n"
        + """
import importlib
import json
import pathlib
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import openmed
    import openmed.training
    from openmed.training import PRIVATE_LEARNING_STABILITY
    import openmed.training.federated
    import openmed.compliance.governance
    for name in RELEASED_FEDERATED_MODULES:
        importlib.import_module("openmed.training." + name)
    import_warnings = list(caught)

    from openmed.utils.stability import OpenMedExperimentalWarning, experimental

    @experimental(feature="private_learning", since="4.2", ga_target="7.0")
    def synthetic():
        return None

    for _ in range(3):
        synthetic()

openmed_dir = str(pathlib.Path(openmed.__file__).parent)
print(json.dumps({
    "import_experimental": [
        str(w.message) for w in import_warnings
        if issubclass(w.category, OpenMedExperimentalWarning)
    ],
    "import_from_openmed": [
        w.category.__name__ for w in import_warnings
        if str(w.filename).startswith(openmed_dir)
    ],
    "use": [
        [w.filename, str(w.message)] for w in caught[len(import_warnings):]
        if issubclass(w.category, OpenMedExperimentalWarning)
    ],
}))
"""
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    report = json.loads(result.stdout.strip().splitlines()[-1])

    assert report["import_experimental"] == []
    assert report["import_from_openmed"] == []
    assert len(report["use"]) == 1
    filename, message = report["use"][0]
    assert filename == "<string>"
    assert "private_learning" in message and "7.0" in message

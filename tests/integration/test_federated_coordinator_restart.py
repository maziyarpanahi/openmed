"""Kill a coordinator process mid-round and resume the round in another one.

The child process enrolls synthetic clients, collects their contributions and
dies inside the privacy charge, right after a file-backed ledger recorded it
and before the coordinator journaled the result. The parent then reopens the
same directory, replays the charge with its original operation id, and
finishes the round. Everything is synthetic and offline.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from openmed.training.federated.coordinator import FederatedRoundCoordinator
from openmed.training.federated.protocol import DEFAULT_FEDERATED_PROTOCOL_PROFILE
from openmed.training.federated_round import FederatedRoundState
from tests.fixtures.federated_round_manifests import synthetic_round_manifest
from tests.fixtures.training.federated_coordinator import (
    PROMOTION_DECISION_REF,
    FileLedgerPort,
    ManualClock,
    SyntheticFederation,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings(
        "ignore::openmed.utils.stability.OpenMedExperimentalWarning"
    ),
]

ROOT = Path(__file__).resolve().parents[2]

CHILD = textwrap.dedent(
    """
    import sys
    import warnings
    from pathlib import Path

    warnings.simplefilter("ignore")
    from openmed.training.federated.coordinator import FederatedRoundCoordinator
    from openmed.training.federated.protocol import (
        DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    )
    from tests.fixtures.federated_round_manifests import synthetic_round_manifest
    from tests.fixtures.training.federated_coordinator import (
        FileLedgerPort,
        ManualClock,
        SyntheticFederation,
    )

    directory = Path(sys.argv[1])
    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    coordinator = FederatedRoundCoordinator.open(
        directory / "round",
        manifest=federation.manifest,
        profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        ports=federation.ports(
            accounting=FileLedgerPort(
                directory / "ledger.json", exit_after_effect=True
            )
        ),
        clock=clock,
    )
    coordinator.advance()
    clock.at(1.5)
    coordinator.advance()
    coordinator.collect()
    clock.at(2.5)
    coordinator.advance()
    raise SystemExit("the charge did not kill the process")
    """
)


def test_killed_coordinator_resumes_without_double_charging(tmp_path) -> None:
    (tmp_path / "round").mkdir()
    child = subprocess.run(
        [sys.executable, "-c", CHILD, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 17, child.stderr[-2000:]
    ledger = FileLedgerPort(tmp_path / "ledger.json")
    assert ledger.effects == 1

    federation = SyntheticFederation(synthetic_round_manifest())
    clock = ManualClock()
    clock.at(2.5)
    coordinator = FederatedRoundCoordinator.open(
        tmp_path / "round",
        manifest=federation.manifest,
        profile=DEFAULT_FEDERATED_PROTOCOL_PROFILE,
        ports=federation.ports(accounting=ledger),
        clock=clock,
    )
    status = coordinator.status()
    assert status.epoch == 2
    assert status.accepted_count == 12
    assert status.privacy_charged
    assert ledger.effects == 1

    assert coordinator.advance().state is FederatedRoundState.EVALUATING
    clock.at(3.5)
    coordinator.advance()
    assert coordinator.promote(PROMOTION_DECISION_REF).state is (
        FederatedRoundState.PROMOTED
    )
    assert ledger.effects == 1
    assert federation.aggregation.effects == 1

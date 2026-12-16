"""Run the seeded synthetic federation acceptance round and print its commitments.

The round uses six synthetic sites, one of which drops out after sharing its
masking seeds, over a transport that reorders, replays and re-sends envelopes.
It runs offline in a temporary directory and prints one value-free JSON object:
digests, counts, states and reason codes only. Two environments that print the
same object ran the same seeded round to the same aggregate and evidence
commitments, so CI can compare the output across operating systems and Python
versions.

Usage::

    python scripts/run_federated_acceptance.py [--seed SEED]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from openmed.utils.stability import OpenMedExperimentalWarning  # noqa: E402
from tests.fixtures.training.synthetic_federation import (  # noqa: E402
    ACCEPTANCE_PLAN,
    run_federation,
)


def acceptance_summary(seed: str | None = None) -> dict[str, object]:
    """Run the acceptance round and return its value-free commitment summary."""

    plan = (
        ACCEPTANCE_PLAN
        if seed is None
        else dataclasses.replace(ACCEPTANCE_PLAN, seed=seed)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OpenMedExperimentalWarning)
        with tempfile.TemporaryDirectory() as directory:
            return run_federation(Path(directory), plan).summary()


def main(argv: list[str] | None = None) -> int:
    """Print the summary; exit 1 unless the round was promoted."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", default=None, help="Override the plan's seed.")
    args = parser.parse_args(argv)
    summary = acceptance_summary(args.seed)
    print(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    return 0 if summary["state"] == "promoted" else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Report shared identifier vectors by public Python name without running validators.

Run without arguments for a Markdown inventory or use --json for name lists.
Coverage follows the exact fixture reference. A re-export is a separate public
name, even when its implementation already has vectors under another name.
"""

import argparse
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/parity/identifier_validators_v1.json"


def inventory():
    """Yield qualified names, coverage, matching generators and re-export origins."""
    from openmed.core import pii_i18n
    from openmed.core.anonymizer.providers import clinical_ids

    modules = (clinical_ids, pii_i18n)
    references = {
        case["reference"]
        for case in json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]
    }
    for module in modules:
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if not name.startswith("validate_"):
                continue
            qualified = f"{module.__name__}.{name}"
            generator = "generate_" + name.removeprefix("validate_")
            origin = next(
                (
                    other.__name__
                    for other in modules
                    if other is not module
                    and function.__module__ == other.__name__
                    and getattr(other, function.__name__, None) is function
                ),
                None,
            )
            yield (
                qualified,
                qualified in references,
                inspect.isfunction(getattr(module, generator, None)),
                origin,
            )


def main() -> None:
    """Write the informational report regardless of the coverage level."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="print machine-readable name lists"
    )
    args = parser.parse_args()
    rows = list(inventory())
    if args.json:
        print(
            json.dumps(
                {
                    "total": len(rows),
                    "with_shared_vectors": [
                        name for name, shared, _, _ in rows if shared
                    ],
                    "with_generator": [
                        name for name, _, generator, _ in rows if generator
                    ],
                    "uncovered": [name for name, shared, _, _ in rows if not shared],
                },
                indent=2,
            )
        )
        return

    print("| Validator | Shared vectors | Matching generator | Re-exported from |")
    print("| --- | --- | --- | --- |")
    for name, shared, generator, origin in rows:
        print(
            f"| {name} | {'yes' if shared else 'no'} | {'yes' if generator else 'no'} | {origin or '-'} |"
        )


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()

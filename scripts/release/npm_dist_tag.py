"""Choose the npm dist-tag for a release so older lines never take ``latest``.

``npm publish`` without ``--tag`` moves ``latest`` to the uploaded version. A
patch for an older release line, such as 4.3.5 after 4.4.0 ships, must keep
``latest`` on the newest line, so it publishes under ``maintenance-4.3``.
"""

from __future__ import annotations

import argparse
import re

_STABLE_VERSION = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")


def _parse(version: str) -> tuple[int, int, int]:
    match = _STABLE_VERSION.fullmatch(version)
    if match is None:
        raise ValueError("unsupported_npm_version")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def choose_dist_tag(version: str, latest: str | None) -> str:
    """Return the dist-tag for publishing ``version``.

    Args:
        version: Stable ``MAJOR.MINOR.PATCH`` version being published.
        latest: Version that the registry's ``latest`` tag names, or ``None``
            when the package has never been published.

    Returns:
        ``latest`` when ``version`` is at least the current ``latest``;
        otherwise ``maintenance-MAJOR.MINOR`` for the older release line.

    Raises:
        ValueError: If either version is not a stable ``MAJOR.MINOR.PATCH``.
    """
    current = _parse(version)
    if not latest:
        return "latest"
    if current >= _parse(latest):
        return "latest"
    return f"maintenance-{current[0]}.{current[1]}"


def main(argv: list[str] | None = None) -> int:
    """Print the dist-tag for the given version and registry ``latest``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--latest", default="")
    args = parser.parse_args(argv)
    print(choose_dist_tag(args.version, args.latest or None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

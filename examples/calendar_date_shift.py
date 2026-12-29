"""Offline calendar shifts with invented keys, test-only secrets and invented dates."""

import json

from openmed.core.calendar_dates import shift_calendar_date
from openmed.core.calendars import (
    BIKRAM_SAMBAT,
    LUNAR_HIJRI,
    THAI_BUDDHIST,
    calendar_codes,
    get_calendar,
)
from openmed.core.date_shift import stable_offset_for


def main() -> dict:
    """Reuse one offset across languages, explicit calendars and refusal cases."""
    days = stable_offset_for(
        "example-person", max_days=20, secret="synthetic-example-only"
    )
    cases = [
        ("1404/07/12", {"lang": "fa"}),
        ("1404/07/19", {"lang": "fa"}),
        ("12/05/2016", {"lang": "am"}),
        ("15/03/2567", {"lang": "th"}),
        ("2081/01/12", {"calendar": BIKRAM_SAMBAT}),
        ("1446/03/12", {"calendar": LUNAR_HIJRI}),
        ("1404/07/31", {"lang": "fa"}),  # Month seven has only 30 days.
        ("15/03/2450", {"calendar": THAI_BUDDHIST}),  # Outside the supported era.
    ]
    results = []
    for source, options in cases:
        result = shift_calendar_date(source, days, **options)
        results.append(
            {
                "source": source,
                "shifted": result.text,
                "calendar": result.calendar or options.get("calendar"),
                "reason": result.reason,
            }
        )

    ranges = {}
    for code in calendar_codes():
        converter = get_calendar(code)
        ranges[code] = {"min_year": converter.min_year, "max_year": converter.max_year}
    summary = {"calendars": ranges, "results": results}
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()

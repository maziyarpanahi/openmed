"""Build de-identification fixtures from local Synthea FHIR exports."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openmed.core.labels import (
    DATE_OF_BIRTH,
    EMAIL,
    ID_NUM,
    PERSON,
    PHONE,
    STREET_ADDRESS,
)
from openmed.eval.harness import BenchmarkFixture
from openmed.eval.metrics import EvalSpan


@dataclass(frozen=True)
class SyntheaResult:
    """In-memory notes and aggregate counts for a Synthea export."""

    fixtures: tuple[BenchmarkFixture, ...] = field(repr=False)
    no_notes: int
    unmatched_identifiers: int

    @property
    def reason(self) -> str | None:
        """Explain an empty export separately from a directory with no patients."""
        if self.fixtures:
            return None
        return "no_notes" if self.no_notes else "no_patients"


def _identifiers(patient: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Map each spelling to a label and the value counted for that patient."""
    values: dict[str, tuple[str, str]] = {}

    def add(value: str | None, label: str, *aliases: str) -> None:
        if value and value.strip():
            for spelling in (value, *aliases):
                if spelling.strip():
                    values.setdefault(spelling, (label, value))

    for name in patient.get("name", []):
        given = name.get("given", [])
        family = name.get("family", "")
        full = " ".join([*given, family]).strip()
        # Synthea's note template uses the first given name even when the
        # Patient resource includes a middle name.
        first = given[0] if given else ""
        short = f"{first} {family}".strip() if first else ""
        add(name.get("text") or full, PERSON, full, short, first)
    add(patient.get("birthDate"), DATE_OF_BIRTH)
    for contact in patient.get("telecom", []):
        if contact.get("system") in ("phone", "email"):
            add(contact.get("value"), PHONE if contact["system"] == "phone" else EMAIL)
    for address in patient.get("address", []):
        for line in address.get("line", []):
            add(line, STREET_ADDRESS)
    for identifier in patient.get("identifier", []):
        add(identifier.get("value"), ID_NUM)
    return values


def _spans(text: str, values: dict[str, tuple[str, str]]) -> Iterator[EvalSpan]:
    # Keep patient values out of the process-wide regex cache.
    spellings = sorted(values, key=len, reverse=True)
    end = 0
    for candidate in re.finditer(r"(?<!\w)(?=\S)", text):
        start = candidate.start()
        if start < end:
            continue
        for value in spellings:
            if not text.startswith(value, start):
                continue
            stop = start + len(value)
            if stop < len(text) and re.match(r"\w", text[stop]):
                continue
            end = stop
            yield EvalSpan(start, end, values[value][0], value)
            break


def _notes(entries: list[dict[str, Any]], patient: dict[str, Any]) -> Iterator[str]:
    references = {patient.get("fullUrl")}
    if patient_id := patient["resource"].get("id"):
        references.update((f"Patient/{patient_id}", f"urn:uuid:{patient_id}"))

    for entry in entries:
        doc = entry.get("resource", {})
        if doc.get("resourceType") != "DocumentReference":
            continue
        subject = doc.get("subject", {}).get("reference")
        if subject and subject not in references:
            continue
        for content in doc.get("content", []):
            attachment = content.get("attachment", {})
            mime = attachment.get("contentType", "text/plain").split(";", 1)[0]
            data = attachment.get("data")
            if not data or mime.strip().lower() != "text/plain":
                continue
            try:
                text = base64.b64decode(data, validate=True).decode("utf-8")
            except (ValueError, TypeError):
                raise ValueError("Invalid Synthea text attachment") from None
            if text.strip():
                yield text


def load_synthea_fixtures(directory: str | Path) -> SyntheaResult:
    """Label literal patient identifiers in embedded Synthea notes offline.

    Args:
        directory: Directory of single-patient FHIR Bundle JSON files.

    Returns:
        One fixture per note, the number of patient bundles without notes and
        the number of distinct values absent from all notes of their patient.
        Bundles without notes only count towards `no_notes`.

    Raises:
        ValueError: A file is unreadable, has multiple patients or contains
            an invalid inline text attachment.
    """
    root = Path(directory)
    if not root.is_dir():
        raise ValueError("Expected a Synthea export directory")
    fixtures: list[BenchmarkFixture] = []
    no_notes = unmatched = 0
    for path in sorted(root.glob("*.json")):
        try:
            bundle = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ValueError("Cannot read Synthea bundle") from None
        if not isinstance(bundle, dict) or bundle.get("resourceType") != "Bundle":
            continue
        entries = bundle.get("entry", [])
        patients = [
            e for e in entries if e.get("resource", {}).get("resourceType") == "Patient"
        ]
        if not patients:
            continue
        if len(patients) != 1:
            raise ValueError("Expected one patient per Synthea bundle")

        values = _identifiers(patients[0]["resource"])
        missing = set(values.values())
        before = len(fixtures)
        for text in _notes(entries, patients[0]):
            spans = tuple(_spans(text, values))
            missing.difference_update(values[span.text] for span in spans)
            fixtures.append(BenchmarkFixture(f"synthea-{len(fixtures)}", text, spans))
        if len(fixtures) == before:
            no_notes += 1
        else:
            unmatched += len(missing)

    return SyntheaResult(tuple(fixtures), no_notes, unmatched)

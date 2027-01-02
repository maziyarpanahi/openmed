import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC_PATH = ROOT / "docs" / "reference" / "identifier-validators.md"
FIXTURE_PATH = ROOT / "tests/fixtures/parity/identifier_validators_v1.json"
PORTS = {
    "swift": "swift/OpenMedKit/Sources/OpenMedKit/OpenMedIdentifierValidators.swift",
    "kotlin": "android/openmedkit/src/main/kotlin/com/openmed/openmedkit/merge/"
    "PiiValidators.kt",
    "typescript": "js/openmedkit-web/src/validators.ts",
}


def _rows(heading: str) -> dict[str, list[str]]:
    section = DOC_PATH.read_text(encoding="utf-8").split(f"## {heading}\n")[1]
    table = [line for line in section.split("\n## ")[0].splitlines() if line[:1] == "|"]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in table]
    return {row[0]: [cell.strip("`") for cell in row[1:]] for row in rows[2:]}


def test_page_covers_every_validator_in_the_shared_fixture() -> None:
    cases = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["cases"]
    names = [case["validator"] for case in cases]
    rules, functions = _rows("Rules"), _rows("Function names")

    assert list(rules) == names
    assert list(functions) == names
    for case in cases:
        name = case["validator"]
        assert rules[name][-1] in case["valid"]
        assert functions[name][0] == case["reference"].rsplit(".", 1)[1]


def test_documented_port_names_exist() -> None:
    functions = _rows("Function names")
    for column, path in enumerate(PORTS.values(), start=1):
        source = (ROOT / path).read_text(encoding="utf-8")
        declared = set(re.findall(r"\b(?:func|fun|function) (\w+)", source))
        assert {row[column] for row in functions.values()} <= declared, path


def test_page_is_linked_from_the_docs() -> None:
    target = "reference/identifier-validators.md"
    assert target in (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert target in (ROOT / "docs" / "anonymization.md").read_text(encoding="utf-8")

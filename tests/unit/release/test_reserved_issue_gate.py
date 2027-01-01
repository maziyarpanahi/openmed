"""Tests for the reserved-issue eligibility check."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / ".github" / "scripts" / "reserved_issue_gate.py"
WORKFLOW = ROOT / ".github" / "workflows" / "reserved-issue-gate.yml"
REPO = "maziyarpanahi/openmed"

spec = importlib.util.spec_from_file_location("reserved_issue_gate", SCRIPT)
assert spec is not None
gate = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = gate
spec.loader.exec_module(gate)


class FakeClient:
    """Serve canned GitHub state and record every write."""

    def __init__(
        self,
        *,
        body: str = "Closes #10",
        title: str = "Add a thing",
        login: str = "new-user",
        user_type: str = "User",
        association: str = "NONE",
        state: str = "open",
        merged_count: int = 0,
        reserved: frozenset[int] = frozenset({10}),
        graphql_links: tuple[int, ...] = (),
        existing_comment: int | None = None,
    ) -> None:
        self.pull = gate.PullRequest(
            number=7,
            state=state,
            login=login,
            user_type=user_type,
            author_association=association,
            title=title,
            body=body,
        )
        self.merged_count = merged_count
        self.reserved = reserved
        self.graphql_links = graphql_links
        self.existing_comment = existing_comment
        self.merged_queries: list[str] = []
        self.issue_queries: list[int] = []
        self.created: list[str] = []
        self.updated: list[tuple[int, str]] = []
        self.deleted: list[int] = []

    def pull_request(self, repository: str, number: int):
        return self.pull

    def closing_issue_numbers(self, repository: str, number: int) -> list[int]:
        return list(self.graphql_links)

    def issue_is_reserved(self, repository: str, number: int) -> bool:
        self.issue_queries.append(number)
        return number in self.reserved

    def merged_pull_request_count(self, repository: str, login: str) -> int:
        self.merged_queries.append(login)
        return self.merged_count

    def find_gate_comment(self, repository: str, number: int) -> int | None:
        return self.existing_comment

    def create_comment(self, repository: str, number: int, body: str) -> None:
        self.created.append(body)

    def update_comment(self, repository: str, comment_id: int, body: str) -> None:
        self.updated.append((comment_id, body))

    def delete_comment(self, repository: str, comment_id: int) -> None:
        self.deleted.append(comment_id)

    @property
    def writes(self) -> int:
        return len(self.created) + len(self.updated) + len(self.deleted)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Closes #12", [12]),
        ("closes: #12 and Fixes #13, resolved #14", [12, 13, 14]),
        ("FIXED #5\nResolve #5", [5]),
        ("Closes maziyarpanahi/openmed#21", [21]),
        ("Fixes https://github.com/maziyarpanahi/openmed/issues/22", [22]),
        ("Closes other/repo#21", []),
        ("Fixes https://github.com/other/repo/issues/22", []),
        ("Refs #12, see #13, part of #14", [12]),
        ("Ref: #3. Addresses #4, implements #5, references #6", [3, 4, 5, 6]),
        ("prefs #12 and briefs #13", []),
        ("discloses #12 and prefixes #13", []),
        ("Closes #0", []),
        ("", []),
    ],
)
def test_closing_references_reads_only_same_repository_keyword_links(text, expected):
    assert gate.closing_references(text, REPO) == expected


def test_first_time_contributor_is_eligible_and_gets_no_comment():
    client = FakeClient(merged_count=0)

    result = gate.evaluate(REPO, 7, client)

    assert result == gate.GateResult("eligible", (10,), 0)
    assert not result.failed
    assert client.writes == 0


def test_contributor_with_merged_work_is_ineligible_and_told_why():
    client = FakeClient(merged_count=3)

    result = gate.evaluate(REPO, 7, client)

    assert result == gate.GateResult("ineligible", (10,), 3)
    assert result.failed
    assert len(client.created) == 1
    body = client.created[0]
    assert body.startswith(gate.COMMENT_MARKER)
    assert "@new-user" in body
    assert "#10 is labelled" in body
    assert "3 merged pull requests" in body
    assert "contributor-reserved" in body


def test_one_merged_pull_request_is_enough_to_be_ineligible():
    client = FakeClient(merged_count=1)

    result = gate.evaluate(REPO, 7, client)

    assert result.failed
    assert "1 merged pull request " in client.created[0]


@pytest.mark.parametrize("association", ["OWNER", "MEMBER", "COLLABORATOR"])
def test_maintainers_pass_without_a_merged_count_lookup(association):
    client = FakeClient(association=association, merged_count=500)

    result = gate.evaluate(REPO, 7, client)

    assert result.outcome == "maintainer"
    assert not result.failed
    assert client.merged_queries == []
    assert client.writes == 0


@pytest.mark.parametrize(
    "association", ["CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR", "NONE", ""]
)
def test_non_maintainer_associations_are_judged_on_merged_count(association):
    client = FakeClient(association=association, merged_count=2)

    assert gate.evaluate(REPO, 7, client).failed


def test_pull_request_for_unreserved_issue_is_not_checked():
    client = FakeClient(body="Closes #11", merged_count=9)

    result = gate.evaluate(REPO, 7, client)

    assert result.outcome == "not-reserved"
    assert client.merged_queries == []
    assert client.writes == 0


def test_pull_request_that_only_mentions_an_issue_is_not_checked():
    client = FakeClient(body="See #10. Related to #10.", merged_count=9)

    assert gate.evaluate(REPO, 7, client).outcome == "not-reserved"
    assert client.issue_queries == []


def test_issue_linked_only_by_github_is_still_checked():
    client = FakeClient(body="No keywords here", graphql_links=(10,), merged_count=2)

    result = gate.evaluate(REPO, 7, client)

    assert result.failed
    assert result.reserved_issues == (10,)


def test_reserved_issue_in_the_title_is_checked():
    client = FakeClient(title="Add a thing (fixes #10)", body="", merged_count=2)

    assert gate.evaluate(REPO, 7, client).failed


def test_all_reserved_issues_are_named():
    client = FakeClient(
        body="Closes #10\nCloses #11\nCloses #12",
        reserved=frozenset({10, 12}),
        merged_count=4,
    )

    result = gate.evaluate(REPO, 7, client)

    assert result.reserved_issues == (10, 12)
    assert "#10, #12 are labelled" in client.created[0]


def test_existing_comment_is_updated_not_duplicated():
    client = FakeClient(merged_count=2, existing_comment=99)

    gate.evaluate(REPO, 7, client)

    assert client.created == []
    assert [comment_id for comment_id, _ in client.updated] == [99]


def test_stale_comment_is_removed_once_the_pull_request_passes():
    client = FakeClient(body="Closes #11", merged_count=2, existing_comment=99)

    result = gate.evaluate(REPO, 7, client)

    assert result.outcome == "not-reserved"
    assert client.deleted == [99]


def test_dry_run_reports_the_outcome_and_writes_nothing():
    client = FakeClient(merged_count=2, existing_comment=99)

    result = gate.evaluate(REPO, 7, client, dry_run=True)

    assert result.failed
    assert client.writes == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"state": "closed"},
        {"user_type": "Bot", "login": "dependabot[bot]"},
        {"login": "renovate[bot]"},
    ],
)
def test_closed_and_bot_pull_requests_are_ignored(kwargs):
    client = FakeClient(merged_count=9, **kwargs)

    result = gate.evaluate(REPO, 7, client)

    assert result.outcome == "ignored"
    assert client.issue_queries == []
    assert client.writes == 0


def test_invalid_author_login_fails_closed_before_any_search():
    client = FakeClient(login="bad login author:someone-else")

    with pytest.raises(gate.EventPayloadError):
        gate.evaluate(REPO, 7, client)
    assert client.merged_queries == []


@pytest.mark.parametrize("repository", ["", "no-slash", "a/b c"])
def test_invalid_repository_is_rejected(repository):
    with pytest.raises(gate.EventPayloadError):
        gate.evaluate(repository, 7, FakeClient())


def test_linked_issue_lookups_are_bounded():
    body = "\n".join(f"Closes #{number}" for number in range(100, 160))
    client = FakeClient(body=body, reserved=frozenset())

    gate.evaluate(REPO, 7, client)

    assert len(client.issue_queries) == gate.MAX_LINKED_ISSUES


def test_pull_number_comes_from_manual_input_before_the_event(tmp_path):
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"number": 7}}), encoding="utf-8")

    assert gate.pull_number_from_environment({"GITHUB_EVENT_PATH": str(event)}) == 7
    assert (
        gate.pull_number_from_environment(
            {"PR_NUMBER": " 12 ", "GITHUB_EVENT_PATH": str(event)}
        )
        == 12
    )


@pytest.mark.parametrize("value", ["abc", "-1", "1; rm -rf /", "1.5"])
def test_manual_pull_number_must_be_digits(value):
    with pytest.raises(gate.EventPayloadError):
        gate.pull_number_from_environment({"PR_NUMBER": value})


def test_event_without_a_pull_request_is_rejected(tmp_path):
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"action": "opened"}), encoding="utf-8")

    with pytest.raises(gate.EventPayloadError):
        gate.pull_number_from_environment({"GITHUB_EVENT_PATH": str(event)})


def test_workflow_runs_only_trusted_code_with_narrow_permissions():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    triggers = workflow[True]  # PyYAML reads the bare key ``on`` as True.
    job = workflow["jobs"]["eligibility"]

    assert set(triggers) == {"pull_request_target", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    assert job["permissions"] == {
        "contents": "read",
        "issues": "read",
        "pull-requests": "write",
    }
    checkout = job["steps"][0]
    assert checkout["with"]["persist-credentials"] is False
    assert "default_branch" in checkout["with"]["ref"]
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "pull_request.head" not in text
    assert "github.head_ref" not in text
    for step in job["steps"]:
        assert "pull_request.title" not in str(step.get("run", ""))
        assert "pull_request.body" not in str(step.get("run", ""))

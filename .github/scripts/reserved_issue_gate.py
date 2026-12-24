#!/usr/bin/env python3
"""Check that pull requests for reserved issues come from first-time contributors.

Issues labelled ``contributor-reserved`` are kept for people who have never had
a pull request merged into this repository. This script inspects one pull
request, finds the issues it closes, and fails when a reserved issue is being
closed by an author who already has merged work here. Maintainers (repository
owner, organization members and collaborators) always pass.

The pull request title and body are untrusted input. They are only searched
with regular expressions and are never executed or passed to a shell.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

RESERVED_LABEL = "contributor-reserved"
MAX_MERGED_PULL_REQUESTS = 0
MAX_LINKED_ISSUES = 20
MAINTAINER_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
COMMENT_MARKER = "<!-- reserved-issue-gate -->"
GITHUB_API_VERSION = "2026-03-10"
GITHUB_API_URL = "https://api.github.com"
LOGIN_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_KEYWORD = (
    r"(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?|refs?|references|addresses|implements)"
)
_CLOSING_FRAGMENT = (
    r"\b{keyword}\b\s*:?\s+"
    r"(?:(?P<slug>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)?#(?P<number>\d{{1,9}})\b"
    r"|https://github\.com/(?P<url_slug>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"/issues/(?P<url_number>\d{{1,9}})\b)"
)
CLOSING_PATTERN = re.compile(_CLOSING_FRAGMENT.format(keyword=_KEYWORD), re.IGNORECASE)
CLOSING_ISSUES_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      closingIssuesReferences(first: 20) {
        nodes { number repository { nameWithOwner } }
      }
    }
  }
}
"""


class EventPayloadError(RuntimeError):
    """Raised when the workflow input is unsafe or malformed."""


class GitHubResponseError(RuntimeError):
    """Raised when GitHub returns an unusable response."""


@dataclass(frozen=True)
class PullRequest:
    """The pull request fields this check reads."""

    number: int
    state: str
    login: str
    user_type: str
    author_association: str
    title: str
    body: str


@dataclass(frozen=True)
class GateResult:
    """Outcome of one evaluation."""

    outcome: str
    reserved_issues: tuple[int, ...] = ()
    merged_count: int = 0

    @property
    def failed(self) -> bool:
        """Return True when the pull request is not eligible."""

        return self.outcome == "ineligible"


class GateClient(Protocol):
    """GitHub operations required by the gate."""

    def pull_request(self, repository: str, number: int) -> PullRequest:
        """Return the current state of one pull request."""

    def closing_issue_numbers(self, repository: str, number: int) -> list[int]:
        """Return same-repository issues GitHub links as closed by the PR."""

    def issue_is_reserved(self, repository: str, number: int) -> bool:
        """Return True when ``number`` is an open issue with the reserved label."""

    def merged_pull_request_count(self, repository: str, login: str) -> int:
        """Return the number of merged pull requests authored by ``login``."""

    def find_gate_comment(self, repository: str, number: int) -> int | None:
        """Return the id of this check's comment on the PR, if any."""

    def create_comment(self, repository: str, number: int, body: str) -> None:
        """Post a comment on the pull request."""

    def update_comment(self, repository: str, comment_id: int, body: str) -> None:
        """Replace the body of an existing comment."""

    def delete_comment(self, repository: str, comment_id: int) -> None:
        """Delete a comment."""


class GitHubClient:
    """Small REST and GraphQL client for the operations this check needs."""

    def __init__(self, token: str, api_url: str = GITHUB_API_URL) -> None:
        if not token:
            raise ValueError("GITHUB_TOKEN must not be empty")
        self._token = token
        self._api_url = api_url.rstrip("/")

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, str] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self._api_url}{path}"
        if query:
            url = f"{url}?{urlencode(query)}"
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
        request = Request(
            url,
            data=data,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
                "User-Agent": "openmed-reserved-issue-gate",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
            },
        )
        try:
            with urlopen(request, timeout=30) as response:  # noqa: S310
                raw_body = response.read()
        except HTTPError as error:
            response_body = error.read().decode("utf-8", errors="replace")[:500]
            raise GitHubResponseError(
                f"GitHub API {method} {path} returned HTTP {error.code}: "
                f"{response_body}"
            ) from error
        except URLError as error:
            raise GitHubResponseError(
                f"GitHub API {method} {path} could not be reached: {error.reason}"
            ) from error
        if not raw_body:
            return {}
        try:
            return json.loads(raw_body)
        except json.JSONDecodeError as error:
            raise GitHubResponseError(
                f"GitHub API {method} {path} returned invalid JSON"
            ) from error

    def _request_object(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        parsed = self._request(method, path, **kwargs)
        if not isinstance(parsed, dict):
            raise GitHubResponseError(
                f"GitHub API {method} {path} returned a non-object response"
            )
        return parsed

    def pull_request(self, repository: str, number: int) -> PullRequest:
        """Fetch the pull request so edits made after the event are seen."""

        data = self._request_object("GET", f"/repos/{repository}/pulls/{number}")
        user = data.get("user")
        if not isinstance(user, dict) or not isinstance(user.get("login"), str):
            raise GitHubResponseError("Pull request is missing its author")
        return PullRequest(
            number=number,
            state=str(data.get("state") or ""),
            login=user["login"],
            user_type=str(user.get("type") or ""),
            author_association=str(data.get("author_association") or ""),
            title=str(data.get("title") or ""),
            body=str(data.get("body") or ""),
        )

    def closing_issue_numbers(self, repository: str, number: int) -> list[int]:
        """Return the issues GitHub itself links as closed by the PR."""

        owner, name = repository.split("/", 1)
        data = self._request_object(
            "POST",
            "/graphql",
            payload={
                "query": CLOSING_ISSUES_QUERY,
                "variables": {"owner": owner, "name": name, "number": number},
            },
        )
        if data.get("errors"):
            raise GitHubResponseError("GitHub GraphQL returned errors")
        try:
            nodes = data["data"]["repository"]["pullRequest"][
                "closingIssuesReferences"
            ]["nodes"]
        except (KeyError, TypeError) as error:
            raise GitHubResponseError(
                "GitHub GraphQL returned an unexpected shape"
            ) from error
        numbers: list[int] = []
        for node in nodes or []:
            if not isinstance(node, dict):
                continue
            slug = (node.get("repository") or {}).get("nameWithOwner")
            value = node.get("number")
            if (
                isinstance(slug, str)
                and slug.casefold() == repository.casefold()
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                numbers.append(value)
        return numbers

    def issue_is_reserved(self, repository: str, number: int) -> bool:
        """Return True for an open issue (not a PR) with the reserved label."""

        try:
            data = self._request_object("GET", f"/repos/{repository}/issues/{number}")
        except GitHubResponseError as error:
            if "HTTP 404" in str(error) or "HTTP 410" in str(error):
                return False
            raise
        if "pull_request" in data or data.get("state") != "open":
            return False
        labels = data.get("labels")
        if not isinstance(labels, list):
            raise GitHubResponseError("Issue has an invalid label list")
        names = {
            label.get("name") if isinstance(label, dict) else label for label in labels
        }
        return RESERVED_LABEL in names

    def merged_pull_request_count(self, repository: str, login: str) -> int:
        """Return a complete merged-PR count for ``login`` or fail closed."""

        result = self._request_object(
            "GET",
            "/search/issues",
            query={
                "q": f"repo:{repository} is:pr is:merged author:{login}",
                "per_page": "1",
            },
        )
        if result.get("incomplete_results") is not False:
            raise GitHubResponseError(
                "GitHub returned incomplete merged pull request search results"
            )
        total_count = result.get("total_count")
        if (
            isinstance(total_count, bool)
            or not isinstance(total_count, int)
            or total_count < 0
        ):
            raise GitHubResponseError(
                "GitHub returned an invalid merged pull request count"
            )
        return total_count

    def find_gate_comment(self, repository: str, number: int) -> int | None:
        """Find the comment this check posted earlier, newest pages included."""

        for page in range(1, 11):
            comments = self._request(
                "GET",
                f"/repos/{repository}/issues/{number}/comments",
                query={"per_page": "100", "page": str(page)},
            )
            if not isinstance(comments, list):
                raise GitHubResponseError("GitHub returned an invalid comment list")
            for comment in comments:
                if not isinstance(comment, dict):
                    continue
                user = comment.get("user") or {}
                body = comment.get("body")
                if (
                    user.get("type") == "Bot"
                    and isinstance(body, str)
                    and body.startswith(COMMENT_MARKER)
                    and isinstance(comment.get("id"), int)
                ):
                    return comment["id"]
            if len(comments) < 100:
                break
        return None

    def create_comment(self, repository: str, number: int, body: str) -> None:
        """Post the explanation on the pull request."""

        self._request(
            "POST",
            f"/repos/{repository}/issues/{number}/comments",
            payload={"body": body},
        )

    def update_comment(self, repository: str, comment_id: int, body: str) -> None:
        """Replace an earlier explanation in place."""

        self._request(
            "PATCH",
            f"/repos/{repository}/issues/comments/{comment_id}",
            payload={"body": body},
        )

    def delete_comment(self, repository: str, comment_id: int) -> None:
        """Remove an explanation that no longer applies."""

        self._request("DELETE", f"/repos/{repository}/issues/comments/{comment_id}")


def closing_references(text: str, repository: str) -> list[int]:
    """Return same-repository issue numbers that ``text`` claims by keyword.

    Closing keywords and the looser ``Refs``-style keywords both count, so a
    reserved issue cannot be taken by avoiding the word "closes". GitHub only
    links closing keywords for pull requests into the default branch; parsing
    the text as well covers pull requests stacked on other branches.
    """

    numbers: list[int] = []
    for match in CLOSING_PATTERN.finditer(text):
        slug = match.group("slug") or match.group("url_slug")
        if slug is not None and slug.casefold() != repository.casefold():
            continue
        number = int(match.group("number") or match.group("url_number"))
        if number > 0 and number not in numbers:
            numbers.append(number)
    return numbers


def ineligible_comment(
    login: str, repository: str, reserved_issues: tuple[int, ...], merged_count: int
) -> str:
    """Build the explanation posted on an ineligible pull request."""

    issues = ", ".join(f"#{number}" for number in reserved_issues)
    if len(reserved_issues) == 1:
        verb, pronoun = "is", "it is"
    else:
        verb, pronoun = "are", "they are"
    merged = (
        "1 merged pull request"
        if merged_count == 1
        else f"{merged_count} merged pull requests"
    )
    open_issues = (
        f"https://github.com/{repository}/issues?q=is%3Aissue+is%3Aopen"
        "+label%3A%22help+wanted%22+-label%3Acontributor-reserved"
    )
    return (
        f"{COMMENT_MARKER}\n"
        f"@{login}, thank you for the pull request. {issues} {verb} labelled "
        f"`{RESERVED_LABEL}`: {pronoun} kept for people who have not had a pull "
        f"request merged into this repository yet. You already have {merged} "
        "here, so this pull request is not eligible and the reserved-issue "
        "check will stay red.\n\n"
        f"There is plenty of other work open to you: [`help wanted` issues that "
        f"are not reserved]({open_issues}).\n\n"
        "Maintainers: to accept this pull request anyway, remove the "
        f"`{RESERVED_LABEL}` label from the issue and re-run this check."
    )


def evaluate(
    repository: str,
    pull_number: int,
    client: GateClient,
    *,
    dry_run: bool = False,
) -> GateResult:
    """Evaluate one pull request and keep its explanation comment in sync."""

    if REPOSITORY_PATTERN.fullmatch(repository) is None:
        raise EventPayloadError("GITHUB_REPOSITORY has an invalid value")
    if isinstance(pull_number, bool) or not isinstance(pull_number, int):
        raise EventPayloadError("Pull request number is invalid")
    if pull_number < 1:
        raise EventPayloadError("Pull request number is invalid")

    pull = client.pull_request(repository, pull_number)
    if pull.state != "open":
        return GateResult("ignored")
    if pull.user_type == "Bot" or pull.login.casefold().endswith("[bot]"):
        return GateResult("ignored")
    if LOGIN_PATTERN.fullmatch(pull.login) is None:
        raise EventPayloadError("Pull request has an invalid author login")

    linked = closing_references(f"{pull.title}\n{pull.body}", repository)
    for number in client.closing_issue_numbers(repository, pull_number):
        if number not in linked:
            linked.append(number)
    reserved = tuple(
        number
        for number in linked[:MAX_LINKED_ISSUES]
        if client.issue_is_reserved(repository, number)
    )

    if not reserved:
        result = GateResult("not-reserved")
    elif pull.author_association in MAINTAINER_ASSOCIATIONS:
        result = GateResult("maintainer", reserved)
    else:
        merged_count = client.merged_pull_request_count(repository, pull.login)
        if merged_count > MAX_MERGED_PULL_REQUESTS:
            result = GateResult("ineligible", reserved, merged_count)
        else:
            result = GateResult("eligible", reserved, merged_count)

    if dry_run:
        return result

    existing = client.find_gate_comment(repository, pull_number)
    if result.failed:
        body = ineligible_comment(
            pull.login, repository, result.reserved_issues, result.merged_count
        )
        if existing is None:
            client.create_comment(repository, pull_number, body)
        else:
            client.update_comment(repository, existing, body)
    elif existing is not None:
        client.delete_comment(repository, existing)
    return result


def pull_number_from_environment(environ: dict[str, str]) -> int:
    """Read the pull request number from a manual input or the event payload."""

    manual = environ.get("PR_NUMBER", "").strip()
    if manual:
        if not manual.isdigit():
            raise EventPayloadError("PR_NUMBER must be a positive integer")
        return int(manual)
    event_path = environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise EventPayloadError("PR_NUMBER or GITHUB_EVENT_PATH must be set")
    event = json.loads(Path(event_path).read_text(encoding="utf-8"))
    pull = event.get("pull_request") if isinstance(event, dict) else None
    number = pull.get("number") if isinstance(pull, dict) else None
    if isinstance(number, bool) or not isinstance(number, int):
        raise EventPayloadError("Event payload has no pull request number")
    return number


def main(argv: list[str] | None = None) -> int:
    """Run the check for the pull request named by the workflow."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate and print the outcome without writing any comment.",
    )
    args = parser.parse_args(argv)

    environ = dict(os.environ)
    token = environ.get("GITHUB_TOKEN") or environ.get("GH_TOKEN") or ""
    repository = environ.get("GITHUB_REPOSITORY") or ""
    if not repository:
        raise RuntimeError("GITHUB_REPOSITORY must be set")
    pull_number = pull_number_from_environment(environ)
    result = evaluate(
        repository, pull_number, GitHubClient(token), dry_run=args.dry_run
    )
    issues = ", ".join(f"#{number}" for number in result.reserved_issues) or "none"
    print(
        f"Reserved issue gate: {result.outcome} "
        f"(reserved issues: {issues}; merged pull requests: {result.merged_count})"
    )
    return 1 if result.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

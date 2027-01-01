"""Focused tests for the deterministic, raw-value-free secret detector."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from openmed.core.secrets import (
    ACCESS_KEY,
    ACCESS_TOKEN,
    API_KEY,
    AUTHORIZATION_HEADER,
    ENVIRONMENT_SECRET,
    PRIVATE_KEY,
    PRIVATE_PATH,
    URL_CREDENTIAL,
    SecretDetector,
    SecretFinding,
    detect_secrets,
)


def _token(prefix: str, size: int = 24) -> str:
    """Build deterministic synthetic material without committing a credential."""
    return prefix + "A" * size


def _fingerprint(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def test_detects_authorization_header_and_emits_only_safe_fields():
    token = "synthetic-bearer-" + "A" * 24
    text = "trace Authorization: Bearer " + token + ", next"

    (finding,) = detect_secrets(text)

    start = text.index(token)
    assert finding.category == AUTHORIZATION_HEADER
    assert finding.offset == (start, start + len(token))
    assert finding.start == start
    assert finding.end == start + len(token)
    assert finding.fingerprint == _fingerprint(token)
    assert set(finding.to_dict()) == {"category", "offset", "fingerprint"}
    assert token not in repr(finding)
    assert token not in json.dumps(finding.to_dict())


def test_detects_known_token_shapes_and_resolves_overlapping_assignments():
    github_token = _token("gh" + "p_", 24)
    api_key = _token("s" + "k-", 24)
    access_key = "A" + "KIA" + "B" * 16
    jwt = "eyJ" + "C" * 12 + "." + "D" * 12 + "." + "E" * 12
    text = f"github={github_token} api_key={api_key} access={access_key} bearer={jwt}"

    findings = detect_secrets(text)

    assert [finding.category for finding in findings] == [
        ACCESS_TOKEN,
        API_KEY,
        ACCESS_KEY,
        ACCESS_TOKEN,
    ]
    assert [text[finding.start : finding.end] for finding in findings] == [
        github_token,
        api_key,
        access_key,
        jwt,
    ]
    assert len({finding.fingerprint for finding in findings}) == 4


def _provider_token(name: str, *, missing: int = 0) -> str:
    """Assemble a provider-shaped value, optionally some characters short."""
    if name == "gitlab":
        return "gl" + "pat-" + "A" * (20 - missing)
    if name == "gitlab_routable":
        return "gl" + "pat-" + "A" * 27 + ".01." + "b" * (9 - missing)
    if name == "digitalocean":
        return "dop" + "_v1_" + "a" * (64 - missing)
    if name == "sendgrid":
        return "S" + "G." + "A" * 22 + "." + "B" * (43 - missing)
    return "/".join(
        (
            "https:/",
            "hooks." + "slack.com",
            "services",
            "T" + "A" * 8,
            "B" + "C" * 8,
            "D" * (24 - missing),
        )
    )


_PROVIDER_CATEGORIES = [
    ("gitlab", ACCESS_TOKEN),
    ("gitlab_routable", ACCESS_TOKEN),
    ("digitalocean", ACCESS_TOKEN),
    ("sendgrid", API_KEY),
    ("slack_webhook", ACCESS_TOKEN),
]


@pytest.mark.parametrize(("name", "category"), _PROVIDER_CATEGORIES)
@pytest.mark.parametrize(
    "template",
    ["{}", "sent {} to the agent", "({})", "It leaked {}.", '"{}",', "TOKEN={}"],
)
def test_detects_provider_token_as_one_full_span(name, category, template):
    token = _provider_token(name)
    text = template.format(token)

    (finding,) = detect_secrets(text)

    start = text.index(token)
    assert finding.category == category
    assert finding.offset == (start, start + len(token))
    assert finding.fingerprint == _fingerprint(token)


@pytest.mark.parametrize(
    "name", ["gitlab", "digitalocean", "sendgrid", "slack_webhook"]
)
def test_provider_token_near_misses_are_not_reported(name):
    assert detect_secrets("sent " + _provider_token(name, missing=1) + " today") == []
    assert detect_secrets("sent x" + _provider_token(name) + " today") == []


def test_detects_private_key_material_as_one_span():
    private_key = (
        "-----BEGIN PRIVATE KEY-----\nsynthetic-key-material\n-----END PRIVATE KEY-----"
    )
    text = "payload=" + private_key

    (finding,) = detect_secrets(text)

    start = text.index(private_key)
    assert finding.category == PRIVATE_KEY
    assert finding.offset == (start, start + len(private_key))
    assert finding.fingerprint == _fingerprint(private_key)
    assert private_key not in json.dumps(finding.to_dict())


def test_unmatched_private_key_headers_fail_closed_without_backtracking():
    header = "-----BEGIN PRIVATE KEY-----\n"
    text = header * 2_000 + "synthetic-key-material"
    findings = detect_secrets(text)

    assert len(findings) == 1
    assert findings[0].category == PRIVATE_KEY
    assert findings[0].offset == (0, len(text))


def test_detects_parameterized_authorization_value_as_one_span():
    access_key = "A" + "KIA" + "B" * 16
    signature = "C" * 64
    value = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/20260819/eu/test, "
        f"SignedHeaders=host, Signature={signature}"
    )
    text = f"Authorization: {value}\nnext: safe"

    (finding,) = detect_secrets(text)

    assert finding.category == AUTHORIZATION_HEADER
    assert finding.offset == (text.index(value), text.index(value) + len(value))
    assert access_key not in repr(finding)
    assert signature not in json.dumps(finding.to_dict())


@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [
        ("https://example.invalid/path?api_key=", "&page=2"),
        ("https://example.invalid/?page=2&access_token=", "#section"),
        ("/path?token=", "&sort=descending"),
        ("?API_KEY=", "'"),
        ("?access-token=", '"'),
        ("&client_secret=", " next"),
    ],
)
def test_query_value_has_assignment_fingerprint_and_exact_span(prefix, suffix):
    value = _token("synthetic-query-") + "%2B=="
    (reference,) = detect_secrets("API_KEY=" + value)
    (finding,) = detect_secrets(prefix + value + suffix)
    assert finding.category == ENVIRONMENT_SECRET
    assert finding.offset == (len(prefix), len(prefix) + len(value))
    assert finding.fingerprint == reference.fingerprint
    assert value not in json.dumps(finding.to_dict())


def test_query_scans_multiple_values_and_ignores_controls():
    left, right = _token("left"), _token("right")
    trace = f"/?token={left}&page=1234567890&api_key={right}#end"
    findings = SecretDetector().detect(trace)
    assert [item.fingerprint for item in findings] == [
        _fingerprint(left),
        _fingerprint(right),
    ]
    assert not detect_secrets("/?page=0123456789&id=0123456789&sort=descending")
    assert not detect_secrets("/?token=<TOKEN>&api_key=$" + "{TOKEN}&page=123456789")
    assert not detect_secrets("https://example.invalid/?api_key=your-api-key&sort=asc")


def test_detects_environment_secret_without_exposing_assignment_name_or_value():
    value = "synthetic-config-value-" + "Q" * 16
    text = f'OPENMED_API_KEY = "{value}"'

    (finding,) = detect_secrets(text)

    start = text.index(value)
    assert finding.category == ENVIRONMENT_SECRET
    assert finding.offset == (start, start + len(value))
    assert value not in repr(finding.to_dict())


def test_bracket_wrapping_does_not_hide_real_environment_secrets():
    value = "[synthetic-config-value-" + "Q" * 16 + "]"
    text = f"PASSWORD={value}; FALLBACK_PASSWORD=[REDACTED]"

    (finding,) = detect_secrets(text)

    assert finding.offset == (text.index(value), text.index(value) + len(value))


def test_private_path_reports_only_the_account_name_segment():
    text = 'Traceback (most recent call last): File "/Users/synthetic-person/notes.txt"'

    (finding,) = detect_secrets(text)

    start = text.index("synthetic-person")
    assert finding.category == PRIVATE_PATH
    assert finding.offset == (start, start + len("synthetic-person"))
    assert "synthetic-person" not in json.dumps(finding.to_dict())


def test_windows_private_paths_match_both_separator_styles():
    text = r"copy C:\Users\first-person\notes.txt and C:/Users/second-person/notes.txt"

    findings = detect_secrets(text)

    assert [finding.category for finding in findings] == [PRIVATE_PATH, PRIVATE_PATH]
    assert [text[finding.start : finding.end] for finding in findings] == [
        "first-person",
        "second-person",
    ]


def test_generic_and_placeholder_account_names_are_not_reported():
    text = (
        "/home/user/project /home/runner/work/repo "
        "/Users/$USER/notes.txt /Users/<name>/notes.txt "
        "/Users/%USERNAME%/notes.txt"
    )

    assert detect_secrets(text) == []


def test_home_directory_segments_inside_urls_are_not_private_paths():
    text = "https://example.invalid/home/synthetic-person/page"

    assert detect_secrets(text) == []


def test_near_miss_placeholders_are_not_reported():
    text = (
        "Authorization: Bearer <TOKEN>; "
        'OPENMED_API_KEY="your-api-key"; '
        "SECRET=replace-me; TOKEN=${TOKEN}"
    )

    assert detect_secrets(text) == []


def test_scan_is_deterministic_and_repeated_values_share_fingerprints():
    value = "synthetic-repeat-value-" + "R" * 16
    text = f"TOKEN={value}; TOKEN={value}"
    detector = SecretDetector()

    first = detector.scan(text)
    second = detector.detect(text)

    assert first == second
    assert len(first) == 2
    assert first[0].fingerprint == first[1].fingerprint


def test_rejects_non_text_input_without_echoing_the_value():
    with pytest.raises(TypeError, match="text must be a string"):
        detect_secrets(object())


def test_safe_finding_constructor_rejects_untrusted_report_fields():
    with pytest.raises(ValueError, match="supported secret category"):
        SecretFinding("synthetic-secret-value", (0, 1), "sha256:" + "a" * 64)

    with pytest.raises(ValueError, match="sha256 format"):
        SecretFinding(API_KEY, (0, 1), "sha256:synthetic-secret-value")


_VALUE = "Q7" + "synthetic" + "Z9" * 6


@pytest.mark.parametrize(
    ("template", "category"),
    [
        ('{{"api_key": "{0}"}}', ENVIRONMENT_SECRET),
        ("{{'api_key': '{0}'}}", ENVIRONMENT_SECRET),
        ('"db_password": {0}\n', ENVIRONMENT_SECRET),
        ('{{"client_secret":"{0}","next":1}}', ENVIRONMENT_SECRET),
        ('{{"config":{{"api_key":"{0}"}}}}', ENVIRONMENT_SECRET),
        ('{{"secret": {{"api_key": "{0}"}}}}', ENVIRONMENT_SECRET),
        ('{{"Authorization": "Bearer {0}"}}', AUTHORIZATION_HEADER),
        ("{{'headers':{{'Authorization':'Basic {0}'}}}}", AUTHORIZATION_HEADER),
        ('{{"x-api-key": "{0}"}}', AUTHORIZATION_HEADER),
        (
            'curl -H "Authorization: Bearer {0}" https://example.com',
            AUTHORIZATION_HEADER,
        ),
        (
            "curl -H 'Authorization: Bearer {0}' https://example.com",
            AUTHORIZATION_HEADER,
        ),
        ('curl -H "X-Api-Key: {0}" https://example.com', AUTHORIZATION_HEADER),
    ],
)
def test_quoting_does_not_hide_or_extend_the_value(template, category):
    text = template.format(_VALUE)

    (finding,) = detect_secrets(text)
    (reference,) = detect_secrets("API_KEY=" + _VALUE)

    start = text.index(_VALUE)
    assert finding.category == category
    assert finding.offset == (start, start + len(_VALUE))
    assert finding.fingerprint == reference.fingerprint


@pytest.mark.parametrize(
    "text",
    [
        '{"api_key": "<TOKEN>"}',
        '{"Authorization": "Bearer <TOKEN>"}',
        'curl -H "Authorization: Bearer <TOKEN>" https://example.com',
        '{"display_name": "' + _VALUE + '"}',
        '{"token": {"type": "string"}}',
        '{"x-api-key": {"type": "string"}}',
    ],
)
def test_quoted_placeholders_and_non_secret_keys_are_not_reported(text):
    assert detect_secrets(text) == []


def test_non_secret_quoted_key_does_not_hide_an_assignment_in_its_value():
    text = '{"command": "export API_KEY=' + _VALUE + ' && run"}'

    (finding,) = detect_secrets(text)

    assert text[finding.start : finding.end] == _VALUE


def test_repeated_unterminated_quoted_keys_scan_in_linear_time():
    text = '"token":x' * 50_000

    assert len(detect_secrets(text)) <= 1


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://svc:{pw}@db.example/app",
        "redis://:{pw}@cache.example:6379/0",
        "mongodb+srv://admin:{pw}@cluster.example/test?retryWrites=true",
        "https://user:{pw}@example.org/path",
    ],
)
def test_detects_url_credential_password_only(url):
    password = "synthetic-pass-123"
    text = "connect to " + url.format(pw=password) + " now"

    (finding,) = detect_secrets(text)

    start = text.index(password)
    assert finding.category == URL_CREDENTIAL
    assert finding.offset == (start, start + len(password))
    assert finding.fingerprint == _fingerprint(password)


@pytest.mark.parametrize(
    "text",
    [
        "https://user@example.org/",
        "https://example.org:8443/path",
        "see http://host:80/a@b for details",
        "redis://:${REDIS_PASSWORD}@host",
        "postgresql://svc:changeme@db.example/app",
        "postgresql://svc:short@db.example/app",
    ],
)
def test_url_credential_negative_controls(text):
    assert detect_secrets(text) == []


def test_url_credential_wins_over_enclosing_environment_assignment():
    password = "synthetic-pass-123"
    text = f"DATABASE_URL=postgresql://svc:{password}@db.example/app"

    (finding,) = detect_secrets(text)

    start = text.index(password)
    assert finding.category == URL_CREDENTIAL
    assert finding.offset == (start, start + len(password))


_NEGATIVE_CONTROLS_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "secrets"
    / "negative_controls.jsonl"
)
_NEGATIVE_CONTROLS = [
    record
    for record in (
        json.loads(line)
        for line in _NEGATIVE_CONTROLS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
]


@pytest.mark.parametrize(
    ("index", "kind"),
    [
        (index, record["kind"])
        for index, record in enumerate(_NEGATIVE_CONTROLS, start=1)
    ],
    ids=[
        f"{record['kind']}-{index:02d}"
        for index, record in enumerate(_NEGATIVE_CONTROLS, start=1)
    ],
)
def test_high_entropy_non_secrets_are_not_flagged(index: int, kind: str) -> None:
    """Report only the kind and line number, never the control's text."""
    text = _NEGATIVE_CONTROLS[index - 1]["text"]
    findings = detect_secrets(text)

    assert findings == [], f"negative control {kind} at line {index} was flagged"


def test_negative_control_kinds_have_at_least_two_lines() -> None:
    counts = Counter(record["kind"] for record in _NEGATIVE_CONTROLS)

    assert len(_NEGATIVE_CONTROLS) >= 30
    assert counts
    assert min(counts.values()) >= 2, counts

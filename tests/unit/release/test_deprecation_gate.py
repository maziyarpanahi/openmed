"""Check release history without importing candidate code or contacting GitHub."""

import json
import subprocess

import pytest

from scripts.release.deprecation_gate import run_gate


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-global"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test Maintainer")
    git(tmp_path, "config", "user.email", "test@example.test")
    (tmp_path / "openmed").mkdir()
    api_dir = tmp_path / "docs/api"
    api_dir.mkdir(parents=True)
    (api_dir / "openapi.json").write_text('{"openapi":"3.1.0","paths":{}}')
    git(tmp_path, "add", "docs/api/openapi.json")
    return tmp_path


def commit(repo, source, tag=None):
    (repo / "openmed" / "__init__.py").write_text(source)
    git(repo, "add", "openmed/__init__.py")
    git(repo, "commit", "--allow-empty", "-qm", "synthetic release")
    if tag:
        git(repo, "tag", tag)


def test_major_searches_all_stable_previous_tags(repo):
    source = "def legacy(): pass\ndef current(): pass\n"
    commit(repo, '@deprecated(since="4.3",remove_in="5.0")\n' + source, "v4.3.0")
    commit(repo, source, "v4.10.0")
    commit(repo, "")
    assert run_gate(repo, "5.0.0", "HEAD") == ["openmed.current"]


@pytest.mark.parametrize(
    "notice",
    [
        '@deprecated(since="4.3",remove_in="6.0")',
        '@deprecated(since="4.3",remove_in=unknown)',
    ],
)
def test_candidate_only_and_late_notices_fail(repo, notice):
    commit(
        repo,
        notice + "\ndef late(): pass\ndef candidate_only(value=None): pass\n",
        "v4.3.0",
    )
    commit(
        repo,
        '@deprecated(since="4.3",remove_in="5.0")\ndef candidate_only(value): pass\n',
    )
    assert run_gate(repo, "5.0.0", "HEAD") == ["openmed.candidate_only", "openmed.late"]


def test_minor_patch_skip_and_major_requires_release(repo):
    assert run_gate(repo, "4.3.0", "missing") == []
    assert run_gate(repo, "4.3.1", "missing") == []
    with pytest.raises(ValueError, match="previous_major_tags_missing"):
        run_gate(repo, "5.0.0", "HEAD")


def test_released_openapi_notices_bind_operation_and_property(repo):
    def spec(tag, paths, fields):
        payload = {
            "paths": paths,
            "components": {
                "schemas": {"Result": {"type": "object", "properties": fields}}
            },
        }
        (repo / "docs/api/openapi.json").write_text(json.dumps(payload))
        git(repo, "add", "docs/api/openapi.json")
        commit(repo, "", tag)

    earlier = {
        "/warned": {"delete": {"deprecated": True}},
        "/unchanged": {"get": {}},
        "/silent": {"post": {}},
    }
    spec("v4.2.0", earlier, {"old": {"deprecated": True}, "required_review": {}})
    earlier["/warned"]["delete"] = {}
    spec("v4.10.0", earlier, {"old": {}, "required_review": {}})
    spec(None, {"/unchanged": {"get": {}}}, {})
    assert set(run_gate(repo, "5.0.0", "HEAD")) == {
        "REST operation POST /silent",
        "REST schema Result required_review",
    }
    assert run_gate(repo, "5.1.0", "HEAD") == []


def test_inline_response_properties_and_removed_operation_scope(repo):
    def save(paths, tag):
        (repo / "docs/api/openapi.json").write_text(json.dumps({"paths": paths}))
        git(repo, "add", "docs/api/openapi.json")
        commit(repo, "", tag)

    response = {
        "200": {
            "content": {"application/json": {"schema": {"properties": {"unused": {}}}}}
        }
    }
    save(
        {
            "/retire": {"get": {"deprecated": True, "responses": response}},
            "/stay": {"post": {"responses": response}},
        },
        "v4.3.0",
    )
    save({"/stay": {"post": {}}}, None)
    assert run_gate(repo, "5.0.0", "HEAD") == [
        "REST operation POST /stay response 200 application/json unused"
    ]


def test_released_class_notice_covers_members_only_with_their_owner(repo):
    source = (
        '@deprecated(since="4.3",remove_in="5.0")\n'
        "class Legacy:\n"
        "    TOKEN = 1\n"
        "    def method(self): pass\n"
    )
    commit(repo, source, "v4.3.0")
    commit(repo, "class Legacy: pass\n")
    assert run_gate(repo, "5.0.0", "HEAD") == [
        "openmed.Legacy.TOKEN",
        "openmed.Legacy.method",
    ]
    commit(repo, "")
    assert run_gate(repo, "5.0.0", "HEAD") == []


def test_later_member_notice_is_preserved_when_class_is_removed(repo):
    commit(
        repo,
        '@deprecated(since="4.3",remove_in="5.0")\n'
        "class Legacy:\n"
        '    @deprecated(since="4.3",remove_in="6.0")\n'
        "    def method(self): pass\n",
        "v4.3.0",
    )
    commit(repo, "")
    assert run_gate(repo, "5.0.0", "HEAD") == ["openmed.Legacy.method"]


LEDGER = "docs/migration/5.0-removals.json"


def release(repo, files, tag=None, ledger=None):
    """Write or delete synthetic sources and the removals ledger, then commit."""
    for name, source in files.items():
        path = repo / name
        if source is None:
            git(repo, "rm", "-q", name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
        git(repo, "add", name)
    if ledger is not None:
        path = repo / LEDGER
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(ledger))
        git(repo, "add", LEDGER)
    git(repo, "commit", "--allow-empty", "-qm", "synthetic release")
    if tag:
        git(repo, "tag", tag)


def entry(filename, symbol, status="deprecated"):
    return {"id": "synthetic", "status": status, "symbols": {filename: [symbol]}}


PARAMETER = (
    '@deprecated_parameter("old", since="4.3", remove_in="{remove_in}")\n'
    "def setup(new=None, old=None, keep=None): pass\n"
)
REEXPORT = 'from .api import setup\n__all__ = ["setup"]\n'


@pytest.mark.parametrize(
    ("remove_in", "ledger", "expected"),
    [
        ("5.0", [entry("openmed/api.py", "setup.old")], []),
        ("4.9", [entry("openmed/api.py", "setup.old")], []),
        ("6.0", [entry("openmed/api.py", "setup.old")], ["late"]),
        ("5.0", [], ["missing ledger entry"]),
        ("5.0", [entry("openmed/api.py", "setup.old", "planned")], ["planned"]),
        ("5.0", [entry("openmed/api.py", "setup.new")], ["other parameter"]),
    ],
    ids=["due", "early", "late", "no-ledger", "planned", "wrong-parameter"],
)
def test_helper_deprecated_parameter_can_be_removed(repo, remove_in, ledger, expected):
    release(
        repo,
        {
            "openmed/__init__.py": REEXPORT,
            "openmed/api.py": PARAMETER.format(remove_in=remove_in),
        },
        "v4.3.0",
        ledger,
    )
    release(repo, {"openmed/api.py": "def setup(new=None, keep=None): pass\n"})
    violations = run_gate(repo, "5.0.0", "HEAD")
    assert violations == (
        [] if not expected else ["openmed.api.setup", "openmed.setup"]
    )


def test_ledger_entry_alone_is_not_an_announcement(repo):
    ledger = [
        entry("openmed/api.py", "setup.old"),
        entry("openmed/api.py", "Model.old"),
        entry("openmed/legacy.py", "__module__"),
    ]
    release(
        repo,
        {
            "openmed/__init__.py": "",
            "openmed/api.py": (
                "def setup(new=None, old=None): pass\n"
                "class Model:\n    old = None\n    new = None\n"
            ),
            "openmed/legacy.py": 'from .api import setup\n__all__ = ["setup"]\n',
        },
        "v4.3.0",
        ledger,
    )
    release(
        repo,
        {
            "openmed/api.py": (
                "def setup(new=None): pass\nclass Model:\n    new = None\n"
            ),
            "openmed/legacy.py": None,
        },
    )
    assert run_gate(repo, "5.0.0", "HEAD") == [
        "openmed.api.Model.old",
        "openmed.api.setup",
        "openmed.legacy.setup",
    ]


def test_parameter_helper_does_not_cover_other_narrowing(repo):
    release(
        repo,
        {
            "openmed/__init__.py": "",
            "openmed/api.py": PARAMETER.format(remove_in="5.0"),
        },
        "v4.3.0",
        [entry("openmed/api.py", "setup.old")],
    )
    release(repo, {"openmed/api.py": "def setup(new=None): pass\n"})
    assert run_gate(repo, "5.0.0", "HEAD") == ["openmed.api.setup"]


def test_constructor_parameter_helper_covers_the_class(repo):
    source = (
        "class Client:\n"
        '    @deprecated_parameter("token", since="4.3", remove_in="5.0")\n'
        "    def __init__(self, url=None, token=None): pass\n"
    )
    release(
        repo,
        {"openmed/__init__.py": "", "openmed/api.py": source},
        "v4.3.0",
        [entry("openmed/api.py", "Client.__init__.token")],
    )
    release(
        repo,
        {"openmed/api.py": "class Client:\n    def __init__(self, url=None): pass\n"},
    )
    assert run_gate(repo, "5.0.0", "HEAD") == []


FIELD_CLASS = (
    '@deprecated_parameter("old", since="4.3", remove_in="5.0")\n'
    "@dataclass(frozen=True)\n"
    "class Config:\n"
    "    new: int = 0\n"
    "    old: bool | None = None\n"
)
STORED_ARGUMENT = (
    "class Streamer:\n"
    '    @deprecated_parameter("old", since="4.3", remove_in="5.0")\n'
    "    def __init__(self, *, new=None, old=None):\n"
    "        self.new = new\n"
    "        self.old = old\n"
)


@pytest.mark.parametrize(
    ("source", "symbol", "after", "listed", "expected"),
    [
        (
            FIELD_CLASS,
            "Config.old",
            "@dataclass(frozen=True)\nclass Config:\n    new: int = 0\n",
            True,
            [],
        ),
        (
            FIELD_CLASS,
            "Config.old",
            "@dataclass(frozen=True)\nclass Config:\n    new: int = 0\n",
            False,
            ["openmed.api.Config.old"],
        ),
        (
            STORED_ARGUMENT,
            "Streamer.__init__.old",
            "class Streamer:\n"
            "    def __init__(self, *, new=None):\n"
            "        self.new = new\n",
            True,
            [],
        ),
        (
            STORED_ARGUMENT,
            "Streamer.__init__.old",
            "class Streamer:\n"
            "    def __init__(self, *, new=None):\n"
            "        self.new = new\n",
            False,
            ["openmed.api.Streamer", "openmed.api.Streamer.old"],
        ),
    ],
    ids=["field-ledger", "field-no-ledger", "stored-ledger", "stored-no-ledger"],
)
def test_constructor_parameter_helper_covers_its_stored_attribute(
    repo, source, symbol, after, listed, expected
):
    header = "from dataclasses import dataclass\n"
    release(
        repo,
        {"openmed/__init__.py": "", "openmed/api.py": header + source},
        "v4.3.0",
        [entry("openmed/api.py", symbol)] if listed else [],
    )
    release(repo, {"openmed/api.py": header + after})
    assert run_gate(repo, "5.0.0", "HEAD") == expected


def test_constructor_parameter_helper_covers_only_its_own_attribute(repo):
    source = (
        "class Model:\n"
        '    @deprecated_parameter("old", since="4.3", remove_in="5.0")\n'
        "    def __init__(self, old=None, other=None):\n"
        "        self.old = old\n"
        "        self.other = other\n"
    )
    release(
        repo,
        {"openmed/__init__.py": "", "openmed/api.py": source},
        "v4.3.0",
        [entry("openmed/api.py", "Model.__init__.old")],
    )
    release(
        repo,
        {
            "openmed/api.py": (
                "class Model:\n"
                "    def __init__(self, old=None):\n"
                "        self.old = old\n"
            )
        },
    )
    assert run_gate(repo, "5.0.0", "HEAD") == [
        "openmed.api.Model",
        "openmed.api.Model.other",
    ]


def test_function_parameter_helper_does_not_cover_an_attribute(repo):
    source = (
        '@deprecated_parameter("old", since="4.3", remove_in="5.0")\n'
        "def Model(old=None): pass\n"
        "class Holder:\n    old = None\n"
    )
    release(
        repo,
        {"openmed/__init__.py": "", "openmed/api.py": source},
        "v4.3.0",
        [entry("openmed/api.py", "Model.old")],
    )
    release(
        repo,
        {"openmed/api.py": "def Model(old=None): pass\nclass Holder:\n    pass\n"},
    )
    assert run_gate(repo, "5.0.0", "HEAD") == ["openmed.api.Holder.old"]


@pytest.mark.parametrize("listed", [True, False], ids=["ledger", "no-ledger"])
def test_helper_deprecated_attribute_can_be_removed(repo, listed):
    source = (
        "class Model:\n"
        "    new = None\n"
        '    old = deprecated_attribute("new", since="4.3", remove_in="5.0")\n'
    )
    release(
        repo,
        {"openmed/__init__.py": "", "openmed/api.py": source},
        "v4.3.0",
        [entry("openmed/api.py", "Model.old")] if listed else [],
    )
    release(repo, {"openmed/api.py": "class Model:\n    new = None\n"})
    expected = [] if listed else ["openmed.api.Model.old"]
    assert run_gate(repo, "5.0.0", "HEAD") == expected


@pytest.mark.parametrize(
    ("marker", "listed", "expected"),
    [
        (True, True, []),
        (False, True, ["openmed.legacy.Gateway", "openmed.legacy.Gateway.run"]),
        (True, False, ["openmed.legacy.Gateway", "openmed.legacy.Gateway.run"]),
    ],
    ids=["announced", "no-marker", "no-ledger"],
)
def test_helper_deprecated_module_can_be_removed(repo, marker, listed, expected):
    legacy = 'from .current import Gateway\n__all__ = ["Gateway"]\n'
    if marker:
        legacy += (
            "deprecated_module(__name__, since='4.3', remove_in='5.0', "
            "replacement='openmed.current', warn_on_import=True)\n"
        )
    release(
        repo,
        {
            "openmed/__init__.py": "",
            "openmed/current.py": "class Gateway:\n    def run(self): pass\n",
            "openmed/legacy.py": legacy,
        },
        "v4.3.0",
        [entry("openmed/legacy.py", "__module__")] if listed else [],
    )
    release(repo, {"openmed/legacy.py": None})
    assert run_gate(repo, "5.0.0", "HEAD") == expected


def test_helper_announcement_needs_a_release_of_the_previous_major(repo):
    release(
        repo,
        {"openmed/__init__.py": "", "openmed/api.py": "def setup(old=None): pass\n"},
        "v4.3.0",
    )
    release(
        repo,
        {"openmed/api.py": PARAMETER.format(remove_in="5.0")},
        ledger=[entry("openmed/api.py", "setup.old")],
    )
    release(repo, {"openmed/api.py": "def setup(new=None, keep=None): pass\n"})
    assert run_gate(repo, "5.0.0", "HEAD") == ["openmed.api.setup"]

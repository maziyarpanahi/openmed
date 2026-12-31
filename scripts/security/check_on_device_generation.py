#!/usr/bin/env python3
"""Static lint that keeps Apple Foundation Models code on the device.

Apple Foundation Models paths must stay on-device: no network client, no
remote endpoint, no Private Cloud Compute and no cloud fallback for PHI. This
lint reads source files without importing or building them and enforces:

- Swift: ``import FoundationModels`` appears only in allowlisted files. Every
  Foundation Models file (allowlisted, importing the framework, or naming
  ``LanguageModelSession``, ``SystemLanguageModel`` or a ``FoundationModels``
  symbol) must not import ``Network``, ``CloudKit`` or
  ``FoundationNetworking``, use ``URLSession``, ``URLRequest``, ``NW*`` or
  ``CK*`` APIs, contain an ``http``/``ws`` URL literal, or declare an
  identifier naming ``PrivateCloud``, ``cloudFallback``, ``remoteFallback`` or
  ``serverFallback``.
- Python, Kotlin and TypeScript: a file that names Apple Foundation Models must
  not import or use a network client, contain a URL literal, or name a
  fallback to a remote, cloud or server provider.

Comments, and triple-quoted Python strings, are treated as documentation and
ignored, so prose that explains the rule does not trip it. Output
is fixed failure codes with repository-relative file and line only; matched
source text, identifiers, endpoints and string contents are never printed.
"""

from __future__ import annotations

import fnmatch
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[2]

SWIFT_SOURCE_ROOTS = ("swift/OpenMedKit/Sources", "Sources")
ROOT_PACKAGE_MANIFEST = "Package.swift"
PYTHON_SOURCE_ROOTS = ("openmed",)
KOTLIN_SOURCE_PARENT = "android"
TYPESCRIPT_SOURCE_GLOBS = ("js/*/src", "clients/typescript/src")
SKIPPED_DIRECTORIES = frozenset(
    {".build", "build", "dist", "node_modules", "__pycache__", ".gradle"}
)

FOUNDATION_MODELS_IMPORT_ALLOWLIST: tuple[tuple[str, str], ...] = (
    ("swift/OpenMedKit/Sources/OpenMedKit", "OpenMedFoundationModels*.swift"),
)
"""(directory, file-name glob) pairs that may ``import FoundationModels``."""

CODE_IMPORT_NOT_ALLOWLISTED = "on_device_import_not_allowlisted"
CODE_NETWORK_IMPORT = "on_device_network_import"
CODE_NETWORK_CLIENT = "on_device_network_client"
CODE_REMOTE_ENDPOINT = "on_device_remote_endpoint"
CODE_CLOUD_IDENTIFIER = "on_device_cloud_identifier"
CODE_REMOTE_FALLBACK = "on_device_remote_fallback"
CODE_SOURCE_UNREADABLE = "on_device_source_unreadable"
CODE_SCAN_FAILED = "on_device_scan_failed"
FAILURE_CODES = frozenset(
    {
        CODE_IMPORT_NOT_ALLOWLISTED,
        CODE_NETWORK_IMPORT,
        CODE_NETWORK_CLIENT,
        CODE_REMOTE_ENDPOINT,
        CODE_CLOUD_IDENTIFIER,
        CODE_REMOTE_FALLBACK,
        CODE_SOURCE_UNREADABLE,
        CODE_SCAN_FAILED,
    }
)
SUCCESS_MESSAGE = "on_device_generation_verified"

_SWIFT_FM_HINT = re.compile(
    r"FoundationModels|LanguageModelSession|SystemLanguageModel"
)
_FM_TEXT = re.compile(
    r"FoundationModels|LanguageModelSession|SystemLanguageModel"
    r"|(?i:apple[\s_.-]*foundation[\s_.-]*models?|foundation[_-]models?)"
)
_SWIFT_IMPORT = re.compile(
    r"^[ \t]*(?:@\w+(?:\([^)\n]*\))?[ \t]+)*import[ \t]+"
    r"(?:(?:typealias|struct|class|enum|protocol|let|var|func)[ \t]+)?"
    r"([A-Za-z_]\w*)",
    re.MULTILINE,
)
_SWIFT_FM_IDENTIFIERS = frozenset({"LanguageModelSession", "SystemLanguageModel"})
_SWIFT_NETWORK_MODULES = frozenset({"Network", "CloudKit", "FoundationNetworking"})
_SWIFT_NETWORK_IDENTIFIERS = frozenset(
    {
        "URLRequest",
        "NSURLRequest",
        "NSMutableURLRequest",
        "NSURLConnection",
        "NSURLSession",
        "CFNetwork",
    }
)
_SWIFT_NETWORK_PREFIX = re.compile(r"URLSession|NW[A-Z][a-z]|CK[A-Z][a-z]")
_CLOUD_IDENTIFIER_PARTS = (
    "privatecloud",
    "cloudfallback",
    "remotefallback",
    "serverfallback",
)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_URL_LITERAL = re.compile(r"(?i)\b(?:https?|wss?)://")

_PYTHON_IMPORT = re.compile(r"^[ \t]*import[ \t]+([\w., \t]+)", re.MULTILINE)
_PYTHON_FROM_IMPORT = re.compile(
    r"^[ \t]*from[ \t]+([\w.]+)[ \t]+import[ \t]+\(?([\w., \t]+)", re.MULTILINE
)
_PYTHON_NETWORK_MODULES = (
    "aiohttp",
    "ftplib",
    "grpc",
    "http.client",
    "httpx",
    "requests",
    "smtplib",
    "socket",
    "urllib.request",
    "urllib3",
    "websocket",
    "websockets",
    "xmlrpc.client",
)
_PYTHON_NETWORK_IDENTIFIERS = frozenset(
    {"urlopen", "HTTPConnection", "HTTPSConnection", "create_connection"}
)

_KOTLIN_IMPORT = re.compile(r"^[ \t]*import[ \t]+([\w.]+)", re.MULTILINE)
_KOTLIN_NETWORK_PACKAGES = (
    "android.net.http",
    "com.android.volley",
    "io.grpc",
    "io.ktor.client",
    "java.net",
    "javax.net",
    "okhttp3",
    "org.apache.http",
    "retrofit2",
)
_KOTLIN_NETWORK_IDENTIFIERS = frozenset(
    {
        "HttpClient",
        "HttpURLConnection",
        "HttpsURLConnection",
        "OkHttpClient",
        "Retrofit",
        "SSLSocket",
        "Socket",
        "WebSocket",
    }
)

_TYPESCRIPT_IMPORT = re.compile(
    r"(?:\bfrom|\bimport|\brequire[ \t]*\()[ \t]*['\"]([^'\"\n]+)['\"]"
)
_TYPESCRIPT_NETWORK_MODULES = frozenset(
    {
        "axios",
        "got",
        "http",
        "https",
        "net",
        "node-fetch",
        "superagent",
        "tls",
        "undici",
        "ws",
    }
)
_TYPESCRIPT_NETWORK_IDENTIFIERS = frozenset(
    {"fetch", "XMLHttpRequest", "WebSocket", "EventSource", "sendBeacon"}
)

_FALLBACK_MARKERS = ("fallback", "failover")
_REMOTE_MARKERS = ("remote", "cloud", "server", "http", "hosted")
_NEGATION_MARKERS = (
    "forbid",
    "disabl",
    "refus",
    "reject",
    "never",
    "deny",
    "denied",
    "prohibit",
    "false",
    "disallow",
    "notallowed",
    "block",
)

_PYTHON_SUFFIXES = (".py",)
_KOTLIN_SUFFIXES = (".kt",)
_TYPESCRIPT_SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".mjs")


@dataclass(frozen=True, order=True)
class Finding:
    """One lint failure: a fixed code at a repository-relative file and line."""

    path: str
    line: int
    code: str

    def render(self) -> str:
        """Return the value-free output line."""

        return f"{self.code} {self.path}:{self.line}"


@dataclass(frozen=True)
class _Lexed:
    code: str
    """Source with comments and string literals blanked."""

    text: str
    """Source with comments blanked and string literals kept."""

    strings: tuple[tuple[int, str], ...]
    """(line, contents) of every string literal."""


def scan(root: Path = ROOT) -> list[Finding]:
    """Scan ``root`` and return sorted, de-duplicated findings."""

    findings: set[Finding] = set()
    for path in swift_sources(root):
        findings.update(_scan_file(root, path, "swift"))
    for language, paths in (
        ("python", _walk(root, PYTHON_SOURCE_ROOTS, _PYTHON_SUFFIXES)),
        ("kotlin", kotlin_sources(root)),
        ("typescript", typescript_sources(root)),
    ):
        for path in paths:
            findings.update(_scan_file(root, path, language))
    return sorted(findings)


def swift_sources(root: Path) -> list[Path]:
    """Return Swift sources of OpenMedKit and the root package's targets."""

    directories = list(SWIFT_SOURCE_ROOTS) + root_package_source_paths(root)
    return _walk(root, directories, (".swift",))


def root_package_source_paths(root: Path) -> list[str]:
    """Return the root manifest's target ``path:`` values outside test folders."""

    manifest = root / ROOT_PACKAGE_MANIFEST
    if not manifest.is_file():
        return []
    lexed = _lex(manifest.read_text(encoding="utf-8"), "swift")
    paths: list[str] = []
    for match in re.finditer(r"\bpath:\s*\"([^\"\n]+)\"", lexed.text):
        value = PurePosixPath(match.group(1))
        if value.is_absolute() or ".." in value.parts:
            continue
        if any(part == "Tests" or part.endswith("Tests") for part in value.parts):
            continue
        paths.append(str(value))
    return paths


def kotlin_sources(root: Path) -> list[Path]:
    """Return Kotlin sources under every Android module's ``src/main``."""

    parent = root / KOTLIN_SOURCE_PARENT
    directories = sorted(
        str((Path(current) / "main").relative_to(root))
        for current, names in _directories(parent)
        if Path(current).name == "src" and "main" in names
    )
    return _walk(root, directories, _KOTLIN_SUFFIXES)


def typescript_sources(root: Path) -> list[Path]:
    """Return TypeScript and JavaScript sources of the JS packages."""

    directories = sorted(
        str(path.relative_to(root))
        for pattern in TYPESCRIPT_SOURCE_GLOBS
        for path in root.glob(pattern)
        if path.is_dir()
    )
    return _walk(root, directories, _TYPESCRIPT_SUFFIXES)


def is_allowlisted(relative_path: str) -> bool:
    """Return whether a repository-relative path may import FoundationModels."""

    path = PurePosixPath(relative_path)
    return any(
        str(path.parent) == directory and fnmatch.fnmatchcase(path.name, pattern)
        for directory, pattern in FOUNDATION_MODELS_IMPORT_ALLOWLIST
    )


def _walk(
    root: Path, directories: Iterable[str], suffixes: Sequence[str]
) -> list[Path]:
    seen: set[Path] = set()
    for directory in directories:
        for current, _names, files in _tree(root / directory):
            seen.update(
                Path(current) / name
                for name in files
                if any(name.endswith(suffix) for suffix in suffixes)
            )
    return sorted(seen)


def _tree(base: Path) -> Iterator[tuple[str, list[str], list[str]]]:
    if not base.is_dir():
        return
    for current, names, files in os.walk(base):
        names[:] = sorted(name for name in names if name not in SKIPPED_DIRECTORIES)
        yield current, names, files


def _directories(base: Path) -> Iterator[tuple[str, list[str]]]:
    for current, names, _files in _tree(base):
        yield current, names


def _scan_file(root: Path, path: Path, language: str) -> Iterator[Finding]:
    relative = path.relative_to(root).as_posix()
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        yield Finding(relative, 0, CODE_SOURCE_UNREADABLE)
        return
    if language == "swift":
        allowlisted = is_allowlisted(relative)
        if not allowlisted and not _SWIFT_FM_HINT.search(source):
            return
        yield from _scan_swift(relative, _lex(source, "swift"), allowlisted)
        return
    if not _FM_TEXT.search(source):
        return
    lexed = _lex(source, language)
    if not _FM_TEXT.search(lexed.text):
        return
    yield from _scan_other(relative, lexed, language)


def _scan_swift(relative: str, lexed: _Lexed, allowlisted: bool) -> Iterator[Finding]:
    foundation_models = allowlisted
    network_imports: list[int] = []
    for match in _SWIFT_IMPORT.finditer(lexed.code):
        module = match.group(1)
        line = _line_of(lexed.code, match.start(1))
        if module == "FoundationModels":
            foundation_models = True
            if not allowlisted:
                yield Finding(relative, line, CODE_IMPORT_NOT_ALLOWLISTED)
        elif module in _SWIFT_NETWORK_MODULES:
            network_imports.append(line)

    clients: list[int] = []
    clouds: list[int] = []
    for match in _IDENTIFIER.finditer(lexed.code):
        name = match.group(0)
        if name in _SWIFT_FM_IDENTIFIERS or "FoundationModels" in name:
            foundation_models = True
        if name in _SWIFT_NETWORK_IDENTIFIERS or _SWIFT_NETWORK_PREFIX.match(name):
            clients.append(_line_of(lexed.code, match.start()))
        if _names_cloud(name):
            clouds.append(_line_of(lexed.code, match.start()))

    if not foundation_models:
        return
    for line in network_imports:
        yield Finding(relative, line, CODE_NETWORK_IMPORT)
    for line in clients:
        yield Finding(relative, line, CODE_NETWORK_CLIENT)
    for line in clouds:
        yield Finding(relative, line, CODE_CLOUD_IDENTIFIER)
    yield from _url_findings(relative, lexed)


def _scan_other(relative: str, lexed: _Lexed, language: str) -> Iterator[Finding]:
    for line in _network_import_lines(lexed, language):
        yield Finding(relative, line, CODE_NETWORK_IMPORT)
    identifiers = {
        "python": _PYTHON_NETWORK_IDENTIFIERS,
        "kotlin": _KOTLIN_NETWORK_IDENTIFIERS,
        "typescript": _TYPESCRIPT_NETWORK_IDENTIFIERS,
    }[language]
    for match in _IDENTIFIER.finditer(lexed.code):
        if match.group(0) in identifiers:
            yield Finding(
                relative, _line_of(lexed.code, match.start()), CODE_NETWORK_CLIENT
            )
    for number, line in enumerate(lexed.text.split("\n"), start=1):
        if _names_remote_fallback(line):
            yield Finding(relative, number, CODE_REMOTE_FALLBACK)
    yield from _url_findings(relative, lexed)


def _network_import_lines(lexed: _Lexed, language: str) -> Iterator[int]:
    if language == "python":
        for match in _PYTHON_IMPORT.finditer(lexed.code):
            names = [part.split()[0] for part in match.group(1).split(",") if part]
            if any(_python_network(name) for name in names if name):
                yield _line_of(lexed.code, match.start())
        for match in _PYTHON_FROM_IMPORT.finditer(lexed.code):
            module = match.group(1)
            members = [part.split()[0] for part in match.group(2).split(",") if part]
            candidates = [module] + [f"{module}.{member}" for member in members]
            if any(_python_network(name) for name in candidates if name):
                yield _line_of(lexed.code, match.start())
    elif language == "kotlin":
        for match in _KOTLIN_IMPORT.finditer(lexed.code):
            name = match.group(1)
            if any(
                name == package or name.startswith(package + ".")
                for package in _KOTLIN_NETWORK_PACKAGES
            ):
                yield _line_of(lexed.code, match.start())
    else:
        for match in _TYPESCRIPT_IMPORT.finditer(lexed.text):
            module = match.group(1).removeprefix("node:")
            if module.split("/", 1)[0] in _TYPESCRIPT_NETWORK_MODULES:
                yield _line_of(lexed.text, match.start())


def _python_network(name: str) -> bool:
    return any(
        name == module or name.startswith(module + ".")
        for module in _PYTHON_NETWORK_MODULES
    )


def _names_cloud(identifier: str) -> bool:
    folded = identifier.replace("_", "").lower()
    return any(part in folded for part in _CLOUD_IDENTIFIER_PARTS)


def _names_remote_fallback(line: str) -> bool:
    folded = re.sub(r"[\s_.\-]", "", line.lower())
    if any(marker in folded for marker in _NEGATION_MARKERS):
        return False
    if "privatecloud" in folded:
        return True
    return any(marker in folded for marker in _FALLBACK_MARKERS) and any(
        marker in folded for marker in _REMOTE_MARKERS
    )


def _url_findings(relative: str, lexed: _Lexed) -> Iterator[Finding]:
    for line, contents in lexed.strings:
        if _URL_LITERAL.search(contents):
            yield Finding(relative, line, CODE_REMOTE_ENDPOINT)


def _line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _blank(segment: str) -> str:
    return re.sub(r"[^\n]", " ", segment)


def _lex(source: str, language: str) -> _Lexed:
    """Blank comments (and, in ``code``, string literals) keeping line numbers."""

    line_comment = "#" if language == "python" else "//"
    block_comments = language != "python"
    nested_blocks = language in ("swift", "kotlin")
    code: list[str] = []
    text: list[str] = []
    strings: list[tuple[int, str]] = []
    index = 0
    line = 1
    length = len(source)
    while index < length:
        if source.startswith(line_comment, index):
            end = source.find("\n", index)
            end = length if end < 0 else end
            blank = _blank(source[index:end])
            code.append(blank)
            text.append(blank)
            index = end
            continue
        if block_comments and source.startswith("/*", index):
            end = _block_comment_end(source, index, nested_blocks)
            blank = _blank(source[index:end])
            code.append(blank)
            text.append(blank)
            line += source.count("\n", index, end)
            index = end
            continue
        opening = _string_opening(source, index, language)
        if opening is not None:
            open_length, terminator, escapes, multiline = opening
            start = index + open_length
            end, content_end = _string_end(
                source, start, terminator, escapes, multiline
            )
            segment = source[index:end]
            code.append(_blank(segment))
            if language == "python" and multiline:
                # Triple-quoted Python strings are documentation, like comments.
                text.append(_blank(segment))
            else:
                strings.append((line, source[start:content_end]))
                text.append(segment)
            line += segment.count("\n")
            index = end
            continue
        character = source[index]
        code.append(character)
        text.append(character)
        if character == "\n":
            line += 1
        index += 1
    return _Lexed(code="".join(code), text="".join(text), strings=tuple(strings))


def _block_comment_end(source: str, index: int, nested: bool) -> int:
    depth = 1
    position = index + 2
    length = len(source)
    while position < length and depth:
        if nested and source.startswith("/*", position):
            depth += 1
            position += 2
        elif source.startswith("*/", position):
            depth -= 1
            position += 2
        else:
            position += 1
    return position


def _string_opening(
    source: str, index: int, language: str
) -> tuple[int, str, bool, bool] | None:
    """Return (opening length, terminator, escapes, multiline) or ``None``."""

    character = source[index]
    if language == "swift":
        hashes = 0
        while source.startswith("#", index + hashes):
            hashes += 1
        quote_at = index + hashes
        if not source.startswith('"', quote_at):
            return None
        suffix = "#" * hashes
        if source.startswith('"""', quote_at):
            return hashes + 3, '"""' + suffix, hashes == 0, True
        return hashes + 1, '"' + suffix, hashes == 0, False
    if language == "kotlin":
        if source.startswith('"""', index):
            return 3, '"""', False, True
        if character in "\"'":
            return 1, character, True, False
        return None
    if language == "python":
        for triple in ('"""', "'''"):
            if source.startswith(triple, index):
                return 3, triple, True, True
        if character in "\"'":
            return 1, character, True, False
        return None
    if character == "`":
        return 1, "`", True, True
    if character in "\"'":
        return 1, character, True, False
    return None


def _string_end(
    source: str, start: int, terminator: str, escapes: bool, multiline: bool
) -> tuple[int, int]:
    """Return (end of literal, end of contents); unterminated stops at a line."""

    position = start
    length = len(source)
    while position < length:
        if escapes and source[position] == "\\":
            position += 2
            continue
        if source.startswith(terminator, position):
            return position + len(terminator), position
        if not multiline and source[position] == "\n":
            return position, position
        position += 1
    return length, length


def main(argv: Sequence[str] | None = None) -> int:
    """Run the lint; print value-free findings and return the exit status."""

    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments in (["--help"], ["-h"]):
        print("usage: check_on_device_generation.py [--check] [--root DIRECTORY]")
        return 0
    root = ROOT
    if "--check" in arguments:
        arguments.remove("--check")
    if len(arguments) == 2 and arguments[0] == "--root":
        root = Path(arguments[1]).resolve()
        arguments = []
    if arguments or not root.is_dir():
        print("on_device_arguments_invalid", file=sys.stderr)
        return 2
    try:
        findings = scan(root)
    except Exception:
        print(CODE_SCAN_FAILED)
        return 1
    if findings:
        for finding in findings:
            print(finding.render())
        return 1
    print(SUCCESS_MESSAGE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

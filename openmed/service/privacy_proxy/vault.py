"""Conversation-scoped placeholder vault for the privacy proxy.

Placeholders are request-scoped by default, so the same identifier gets a new
placeholder in every turn of a chat. A :class:`ConversationVault` keeps one
placeholder per identifier for the life of a conversation, named by the
``x-openmed-conversation-id`` request header:

- The conversation id is never stored. The vault keys each conversation by an
  HMAC of the id and each identifier by an HMAC of its category and surface.
- Original values are sealed with the scheme of
  :class:`openmed.interop.retrieval.reidentify.EncryptedMappingVault`: an
  HMAC-SHA256 keystream with an HMAC-SHA256 tag over the ciphertext and
  associated data. They stay sealed in memory and are opened only to build
  one request's restoration map.
- A conversation expires ``ttl_seconds`` after its last turn, and an explicit
  :meth:`ConversationVault.delete` drops it at once. ``max_conversations``
  evicts the least recently used conversation; ``max_entries`` refuses new
  identifiers once a conversation is full.
- The optional file store holds only HMAC keys, placeholders, expiry times and
  sealed values, written atomically with owner-only permissions. It needs an
  operator-supplied key, so a restart can reopen it. The memory store uses a
  per-process random key unless a key is supplied.

Errors carry fixed reason codes and never echo identifiers, conversation ids,
keys or paths.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Optional

from openmed.core.errors import LegacyRootedError
from openmed.interop.retrieval.reidentify import (
    VAULT_ENCRYPTION_SCHEME,
    _atomic_write_json,
    _authentication_tag,
    _b64decode,
    _b64encode,
    _keystream,
    _xor_bytes,
)

from ..privacy_gateway import (
    build_placeholder_token,
    normalize_entity_category,
    sha256_text,
)

CONVERSATION_ID_HEADER: Final = "x-openmed-conversation-id"
"""Request header that opts a completion request into a conversation."""

CONVERSATION_PATH: Final = "/v1/openmed/conversations/{conversation_id}"
"""Route template whose ``DELETE`` clears one conversation."""

CONVERSATION_VAULT_SCHEMA_VERSION: Final = 1
CONVERSATION_VAULT_KIND: Final = "openmed-privacy-proxy-conversation-vault"
MIN_CONVERSATION_VAULT_KEY_BYTES: Final = 32
"""Minimum length of an operator-supplied vault key."""

CONVERSATION_VAULT_ERROR_CODES: Final = frozenset(
    {
        "conversation_id_invalid",
        "conversation_vault_full",
        "conversation_vault_integrity",
        "conversation_vault_key_required",
        "conversation_vault_key_too_short",
        "conversation_vault_unreadable",
        "conversation_vault_write_failed",
    }
)
"""Reason codes carried by :class:`ConversationVaultError`."""

_CONVERSATION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_CONVERSATION_KEY_RE = re.compile(r"hmac-sha256:[0-9a-f]{64}")
_SURFACE_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_EPOCH_RE = re.compile(r"[0-9a-f]{16}")
_PLACEHOLDER_RE = re.compile(r"<<OPENMED_PHI_[A-Z0-9_]+_([0-9A-F]{8})_([0-9]{6,})>>")
_NONCE_BYTES = 16
_LABEL = b"openmed-privacy-proxy-conversation-vault"


class ConversationVaultError(ValueError, LegacyRootedError):
    """Raised when the conversation vault refuses an operation.

    Attributes:
        reason_code: One of :data:`CONVERSATION_VAULT_ERROR_CODES`.
    """

    reason_code = "conversation_vault_error"

    def __init__(self, reason_code: str) -> None:
        super().__init__(f"Conversation vault refused the operation: {reason_code}")
        self.reason_code = reason_code


@dataclass(frozen=True)
class _SealedValue:
    nonce: bytes
    ciphertext: bytes = field(repr=False)
    tag: str = field(repr=False)


@dataclass
class _Conversation:
    expires_at: float
    # A fresh epoch per incarnation keeps a conversation that expired and
    # started again from reissuing an old placeholder for a new value.
    epoch: str = field(default_factory=lambda: os.urandom(8).hex())
    next_index: int = 0
    surfaces: dict[str, str] = field(default_factory=dict)
    sealed: dict[str, _SealedValue] = field(default_factory=dict, repr=False)


class ConversationVault:
    """Keep stable, sealed placeholders for each conversation.

    Args:
        key: Key material of at least 32 bytes. Required with ``path``;
            without it the vault draws a random per-process key.
        ttl_seconds: Idle time after which a conversation expires.
        max_conversations: Conversations kept before the least recently used
            one is evicted.
        max_entries: Identifiers kept per conversation.
        path: Optional file store. Read when the vault opens and rewritten
            atomically after each change.
        clock: Wall-clock source in seconds, injectable for tests.

    Raises:
        ConversationVaultError: ``conversation_vault_key_required``,
            ``conversation_vault_key_too_short``,
            ``conversation_vault_unreadable`` or
            ``conversation_vault_integrity`` when the file store cannot be
            opened with this key.
    """

    def __init__(
        self,
        *,
        key: Optional[bytes] = None,
        ttl_seconds: float = 3600.0,
        max_conversations: int = 1024,
        max_entries: int = 4096,
        path: str | Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if path is not None and key is None:
            raise ConversationVaultError("conversation_vault_key_required")
        material = key if key is not None else os.urandom(32)
        if not isinstance(material, bytes):
            raise TypeError("key must be bytes")
        if len(material) < MIN_CONVERSATION_VAULT_KEY_BYTES:
            raise ConversationVaultError("conversation_vault_key_too_short")
        if ttl_seconds <= 0 or max_conversations < 1 or max_entries < 1:
            raise ValueError("vault bounds must be positive")
        root = hmac.new(material, _LABEL + b":root:v1", hashlib.sha256).digest()
        self._encryption_key = _derive(root, b":encryption:v1")
        self._digest_key = _derive(root, b":digest:v1")
        self.ttl_seconds = float(ttl_seconds)
        self.max_conversations = int(max_conversations)
        self.max_entries = int(max_entries)
        self._path = Path(path) if path is not None else None
        self._clock = clock
        self._conversations: OrderedDict[str, _Conversation] = OrderedDict()
        self._dirty = False
        self._lock = threading.RLock()
        if self._path is not None and self._path.exists():
            self._load()

    @property
    def persistent(self) -> bool:
        """Return whether the vault has a file store."""
        return self._path is not None

    def conversation_key(self, conversation_id: str) -> str:
        """Return the HMAC reference the vault stores for a conversation id.

        Args:
            conversation_id: Client-chosen id: 1 to 128 characters from
                ``A-Z a-z 0-9 . _ : -``, starting with a letter or digit.

        Returns:
            ``hmac-sha256:<hex>``, which reveals nothing about the id.

        Raises:
            ConversationVaultError: ``conversation_id_invalid``.
        """
        if not isinstance(conversation_id, str) or not _CONVERSATION_ID_RE.fullmatch(
            conversation_id
        ):
            raise ConversationVaultError("conversation_id_invalid")
        digest = hmac.new(
            self._digest_key,
            b"conversation\x00" + conversation_id.encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        return f"hmac-sha256:{digest}"

    def open(self, conversation_id: str) -> "ConversationScope":
        """Start a turn: create or refresh the conversation.

        Expired conversations are dropped first. Opening refreshes the idle
        timer and, at ``max_conversations``, evicts the least recently used
        conversation to make room.

        Args:
            conversation_id: The request's conversation id.

        Returns:
            A handle that assigns and restores this conversation's
            placeholders.

        Raises:
            ConversationVaultError: ``conversation_id_invalid``.
        """
        conversation_key = self.conversation_key(conversation_id)
        with self._lock:
            now = self._clock()
            self._purge_expired_locked(now)
            conversation = self._conversations.get(conversation_key)
            if conversation is None:
                while len(self._conversations) >= self.max_conversations:
                    self._conversations.popitem(last=False)
                conversation = _Conversation(expires_at=now + self.ttl_seconds)
                self._conversations[conversation_key] = conversation
            conversation.expires_at = now + self.ttl_seconds
            self._conversations.move_to_end(conversation_key)
            self._dirty = True
        return ConversationScope(self, conversation_key)

    def delete(self, conversation_id: str) -> bool:
        """Drop a conversation and its sealed values.

        Args:
            conversation_id: The conversation to clear.

        Returns:
            Whether a live conversation was removed.

        Raises:
            ConversationVaultError: ``conversation_id_invalid`` or, for the
                file store, ``conversation_vault_write_failed``.
        """
        conversation_key = self.conversation_key(conversation_id)
        with self._lock:
            removed = self._conversations.pop(conversation_key, None) is not None
            self._dirty = self._dirty or removed
            self.flush()
        return removed

    def purge_expired(self) -> int:
        """Drop every conversation past its idle TTL.

        Returns:
            The number of conversations removed.
        """
        with self._lock:
            removed = self._purge_expired_locked(self._clock())
            self.flush()
        return removed

    def flush(self) -> None:
        """Write pending changes to the file store, if there is one.

        Raises:
            ConversationVaultError: ``conversation_vault_write_failed``.
        """
        with self._lock:
            if not self._dirty:
                return
            if self._path is None:
                self._dirty = False
                return
            try:
                _atomic_write_json(self._path, self._document_locked())
            except OSError:
                raise ConversationVaultError(
                    "conversation_vault_write_failed"
                ) from None
            self._dirty = False

    def stats(self) -> dict[str, int]:
        """Return value-free counts of conversations and sealed entries."""
        with self._lock:
            return {
                "conversations": len(self._conversations),
                "entries": sum(len(c.sealed) for c in self._conversations.values()),
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._conversations)

    def __repr__(self) -> str:
        store = "file" if self._path is not None else "memory"
        return f"{type(self).__name__}(store={store!r}, conversations={len(self)})"

    # -- turn operations ---------------------------------------------------

    def _placeholder(self, conversation_key: str, category: str, surface: str) -> str:
        if not isinstance(surface, str) or not surface:
            raise ValueError("surface must be a non-empty string")
        safe_category = normalize_entity_category(category)
        digest = hmac.new(
            self._digest_key,
            b"\x00".join(
                (
                    b"surface",
                    conversation_key.encode("ascii"),
                    safe_category.encode("ascii"),
                    surface.encode("utf-8"),
                )
            ),
            hashlib.sha256,
        ).hexdigest()
        with self._lock:
            conversation = self._live_locked(conversation_key)
            existing = conversation.surfaces.get(digest)
            if existing is not None:
                return existing
            if len(conversation.sealed) >= self.max_entries:
                raise ConversationVaultError("conversation_vault_full")
            conversation.next_index += 1
            placeholder = build_placeholder_token(
                safe_category,
                request_id=f"{conversation_key}:{conversation.epoch}",
                index=conversation.next_index,
            )
            conversation.sealed[placeholder] = self._seal(
                conversation_key, placeholder, surface
            )
            conversation.surfaces[digest] = placeholder
            self._dirty = True
            return placeholder

    def _mapping(self, conversation_key: str) -> dict[str, str]:
        with self._lock:
            conversation = self._live_locked(conversation_key)
            sealed = dict(conversation.sealed)
        return {
            placeholder: self._unseal(conversation_key, placeholder, value)
            for placeholder, value in sealed.items()
        }

    def _live_locked(self, conversation_key: str) -> _Conversation:
        conversation = self._conversations.get(conversation_key)
        if conversation is None:
            # Expired or deleted after this turn opened: start it again empty.
            conversation = _Conversation(expires_at=self._clock() + self.ttl_seconds)
            self._conversations[conversation_key] = conversation
        return conversation

    def _purge_expired_locked(self, now: float) -> int:
        expired = [
            key
            for key, conversation in self._conversations.items()
            if conversation.expires_at <= now
        ]
        for key in expired:
            del self._conversations[key]
        if expired:
            self._dirty = True
        return len(expired)

    # -- sealing -----------------------------------------------------------

    def _seal(
        self, conversation_key: str, placeholder: str, value: str
    ) -> _SealedValue:
        plaintext = value.encode("utf-8")
        nonce = os.urandom(_NONCE_BYTES)
        ciphertext = _xor_bytes(
            plaintext, _keystream(self._encryption_key, nonce, len(plaintext))
        )
        tag = _authentication_tag(
            self._encryption_key,
            _entry_aad(conversation_key, placeholder),
            nonce,
            ciphertext,
        )
        return _SealedValue(nonce=nonce, ciphertext=ciphertext, tag=tag)

    def _verify(
        self, conversation_key: str, placeholder: str, value: _SealedValue
    ) -> None:
        expected = _authentication_tag(
            self._encryption_key,
            _entry_aad(conversation_key, placeholder),
            value.nonce,
            value.ciphertext,
        )
        if not hmac.compare_digest(value.tag, expected):
            raise ConversationVaultError("conversation_vault_integrity")

    def _unseal(
        self, conversation_key: str, placeholder: str, value: _SealedValue
    ) -> str:
        self._verify(conversation_key, placeholder, value)
        stream = _keystream(self._encryption_key, value.nonce, len(value.ciphertext))
        return _xor_bytes(value.ciphertext, stream).decode("utf-8")

    # -- file store --------------------------------------------------------

    def _document_locked(self) -> dict[str, Any]:
        return {
            "kind": CONVERSATION_VAULT_KIND,
            "schema_version": CONVERSATION_VAULT_SCHEMA_VERSION,
            "encryption_scheme": VAULT_ENCRYPTION_SCHEME,
            "conversations": [
                {
                    "conversation_key": key,
                    "epoch": conversation.epoch,
                    "expires_at": conversation.expires_at,
                    "next_index": conversation.next_index,
                    "entries": [
                        {
                            "placeholder": placeholder,
                            "surface_digest": digest,
                            "nonce": _b64encode(conversation.sealed[placeholder].nonce),
                            "ciphertext": _b64encode(
                                conversation.sealed[placeholder].ciphertext
                            ),
                            "tag": conversation.sealed[placeholder].tag,
                        }
                        for digest, placeholder in conversation.surfaces.items()
                    ],
                }
                for key, conversation in self._conversations.items()
            ],
        }

    def _load(self) -> None:
        assert self._path is not None
        try:
            raw = self._path.read_bytes()
        except OSError:
            raise ConversationVaultError("conversation_vault_unreadable") from None
        try:
            loaded = self._parse_document(json.loads(raw.decode("utf-8")))
        except ConversationVaultError:
            raise
        except (KeyError, TypeError, ValueError, UnicodeError):
            raise ConversationVaultError("conversation_vault_integrity") from None
        now = self._clock()
        live = sorted(
            (item for item in loaded.items() if item[1].expires_at > now),
            key=lambda item: item[1].expires_at,
        )
        self._conversations = OrderedDict(live[-self.max_conversations :])
        self._dirty = len(self._conversations) != len(loaded)

    def _parse_document(self, document: Any) -> dict[str, _Conversation]:
        if not isinstance(document, Mapping) or set(document) != {
            "kind",
            "schema_version",
            "encryption_scheme",
            "conversations",
        }:
            raise ValueError("unsupported vault document")
        if (
            document["kind"] != CONVERSATION_VAULT_KIND
            or document["schema_version"] != CONVERSATION_VAULT_SCHEMA_VERSION
            or document["encryption_scheme"] != VAULT_ENCRYPTION_SCHEME
            or not isinstance(document["conversations"], list)
        ):
            raise ValueError("unsupported vault document")
        loaded: dict[str, _Conversation] = {}
        for item in document["conversations"]:
            key, conversation = self._parse_conversation(item)
            if key in loaded:
                raise ValueError("duplicate conversation")
            loaded[key] = conversation
        return loaded

    def _parse_conversation(self, item: Any) -> tuple[str, _Conversation]:
        if not isinstance(item, Mapping) or set(item) != {
            "conversation_key",
            "epoch",
            "expires_at",
            "next_index",
            "entries",
        }:
            raise ValueError("unsupported conversation record")
        key = item["conversation_key"]
        epoch = item["epoch"]
        expires_at = item["expires_at"]
        next_index = item["next_index"]
        if (
            not isinstance(key, str)
            or not _CONVERSATION_KEY_RE.fullmatch(key)
            or not isinstance(epoch, str)
            or not _EPOCH_RE.fullmatch(epoch)
            or isinstance(expires_at, bool)
            or not isinstance(expires_at, (int, float))
            or isinstance(next_index, bool)
            or not isinstance(next_index, int)
            or next_index < 0
            or not isinstance(item["entries"], list)
        ):
            raise ValueError("invalid conversation record")
        conversation = _Conversation(
            expires_at=float(expires_at), epoch=epoch, next_index=next_index
        )
        scope_digest = sha256_text(f"{key}:{epoch}")[:8].upper()
        for entry in item["entries"]:
            if not isinstance(entry, Mapping) or set(entry) != {
                "placeholder",
                "surface_digest",
                "nonce",
                "ciphertext",
                "tag",
            }:
                raise ValueError("unsupported entry record")
            placeholder = entry["placeholder"]
            digest = entry["surface_digest"]
            match = (
                _PLACEHOLDER_RE.fullmatch(placeholder)
                if isinstance(placeholder, str)
                else None
            )
            if (
                match is None
                or match.group(1) != scope_digest
                or int(match.group(2)) > next_index
                or not isinstance(digest, str)
                or not _SURFACE_DIGEST_RE.fullmatch(digest)
                or digest in conversation.surfaces
                or placeholder in conversation.sealed
                or not isinstance(entry["tag"], str)
            ):
                raise ValueError("invalid entry record")
            value = _SealedValue(
                nonce=_b64decode(str(entry["nonce"])),
                ciphertext=_b64decode(str(entry["ciphertext"])),
                tag=entry["tag"],
            )
            if len(value.nonce) != _NONCE_BYTES:
                raise ValueError("invalid nonce")
            self._verify(key, placeholder, value)
            conversation.surfaces[digest] = placeholder
            conversation.sealed[placeholder] = value
        if len(conversation.sealed) > self.max_entries:
            raise ValueError("conversation exceeds the entry cap")
        return key, conversation


@dataclass(frozen=True)
class ConversationScope:
    """One turn's handle on a conversation in a :class:`ConversationVault`."""

    vault: ConversationVault = field(repr=False)
    conversation_key: str

    def placeholder(self, category: str, surface: str) -> str:
        """Return the conversation's placeholder for one identifier.

        Args:
            category: Detector label; normalized like gateway placeholders.
            surface: The identifier text.

        Returns:
            The placeholder issued for this category and surface in this
            conversation, issuing a new one when needed.

        Raises:
            ConversationVaultError: ``conversation_vault_full``.
        """
        return self.vault._placeholder(self.conversation_key, category, surface)

    def mapping(self) -> dict[str, str]:
        """Return every placeholder issued in this conversation, opened.

        Returns:
            Placeholder to original value, for one request's restoration.

        Raises:
            ConversationVaultError: ``conversation_vault_integrity``.
        """
        return self.vault._mapping(self.conversation_key)

    def flush(self) -> None:
        """Persist this turn's new placeholders to the file store, if any."""
        self.vault.flush()


def _derive(root: bytes, label: bytes) -> bytes:
    return hmac.new(root, _LABEL + label, hashlib.sha256).digest()


def _entry_aad(conversation_key: str, placeholder: str) -> bytes:
    return json.dumps(
        {
            "conversation_key": conversation_key,
            "encryption_scheme": VAULT_ENCRYPTION_SCHEME,
            "kind": CONVERSATION_VAULT_KIND,
            "placeholder": placeholder,
            "schema_version": CONVERSATION_VAULT_SCHEMA_VERSION,
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


__all__ = [
    "CONVERSATION_ID_HEADER",
    "CONVERSATION_PATH",
    "CONVERSATION_VAULT_ERROR_CODES",
    "CONVERSATION_VAULT_KIND",
    "CONVERSATION_VAULT_SCHEMA_VERSION",
    "MIN_CONVERSATION_VAULT_KEY_BYTES",
    "ConversationScope",
    "ConversationVault",
    "ConversationVaultError",
]

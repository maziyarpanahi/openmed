"""Opt-in, value-free Prometheus metrics for the local privacy proxy.

Every label value comes from a closed vocabulary, so the exported text can
never carry request ids, model names, hashes, placeholders or request text.
A value outside its vocabulary is exported as ``other``.
"""

from __future__ import annotations

import threading
from collections import Counter
from typing import Final

from ..metrics import _append_family_header, _label_suffix

REQUESTS_TOTAL_NAME: Final = "openmed_proxy_requests_total"
PLACEHOLDERS_TOTAL_NAME: Final = "openmed_proxy_placeholders_total"

UNKNOWN_LABEL: Final = "other"
SUCCESS_REASON: Final = "none"

API_SHAPES: Final = frozenset({"chat_completions", "chat_completions_stream"})
OUTCOMES: Final = frozenset({"redacted", "refused", "failed"})
DIRECTIONS: Final = frozenset({"inbound", "outbound"})

# Reason codes the proxy, the privacy gateway and the inbound restorer can put
# in an error envelope.  A unit test keeps this set in step with the error
# classes, so a new code is exported by name rather than as ``other``.
REASONS: Final = frozenset(
    {
        SUCCESS_REASON,
        "client_disconnected",
        "disallowed_entity_category",
        "duplicate_mapping_placeholder",
        "duplicate_placeholder",
        "duplicate_response_key",
        "egress_denied",
        "inbound_restoration_error",
        "invalid_entity_offsets",
        "invalid_json",
        "invalid_message",
        "invalid_request",
        "invalid_request_scope",
        "invalid_stream_chunk",
        "invalid_transport_response",
        "limit_exceeded",
        "malformed_placeholder",
        "mangled_placeholder",
        "message_content_invalid",
        "message_content_required",
        "message_count_exceeded",
        "message_role_required",
        "messages_required",
        "missing_entity_offsets",
        "missing_external_endpoint",
        "missing_reidentification_map",
        "missing_request_state",
        "missing_transport",
        "model_invalid",
        "outbound_tripwire_detected",
        "overlapping_entity_spans",
        "placeholder_collision",
        "policy_violation",
        "privacy_gateway_error",
        "privacy_proxy_error",
        "receipt_key_unavailable",
        "redaction_confidence_below_threshold",
        "redaction_failed",
        "reidentification_failed",
        "request_id_invalid",
        "response_rejected",
        "restoration_limit_exceeded",
        "stream_duration_exceeded",
        "stream_invalid",
        "text_length_exceeded",
        "tool_arguments_invalid",
        "tool_definition_contains_identifier",
        "reasoning_effort_invalid",
        "conversation_id_invalid",
        "conversation_vault_disabled",
        "transport_failed",
        "transport_not_callable",
        "unknown_placeholder",
        "unsupported_content_part",
        "unsupported_content_type",
        "unsupported_response_content",
    }
)


class PrivacyProxyMetrics:
    """Thread-safe request and placeholder counters for one proxy app."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: Counter[tuple[str, str, str]] = Counter()
        self._placeholders: Counter[str] = Counter()

    def record_request(
        self,
        *,
        api_shape: str,
        outcome: str,
        reason: str = SUCCESS_REASON,
    ) -> None:
        """Count one finished request.

        Args:
            api_shape: Request shape, such as ``chat_completions``.
            outcome: ``redacted``, ``refused`` or ``failed``.
            reason: Controlled reason code; ``none`` for a completed request.
        """
        key = (
            _closed_label(api_shape, API_SHAPES),
            _closed_label(outcome, OUTCOMES),
            _closed_label(reason, REASONS),
        )
        with self._lock:
            self._requests[key] += 1

    def record_placeholders(self, *, direction: str, count: int) -> None:
        """Add placeholders inserted (``outbound``) or restored (``inbound``).

        Args:
            direction: ``outbound`` or ``inbound``.
            count: Number of placeholders; zero or less records nothing.
        """
        if type(count) is not int or count <= 0:
            return
        label = _closed_label(direction, DIRECTIONS)
        with self._lock:
            self._placeholders[label] += count

    def render(self) -> str:
        """Render the counters using the Prometheus 0.0.4 text format."""
        with self._lock:
            requests = dict(self._requests)
            placeholders = dict(self._placeholders)

        lines: list[str] = []
        _append_family_header(
            lines,
            REQUESTS_TOTAL_NAME,
            "Privacy-proxy requests by API shape, outcome and reason code.",
            "counter",
        )
        for (api_shape, outcome, reason), value in sorted(requests.items()):
            labels = _label_suffix(
                {"api_shape": api_shape, "outcome": outcome, "reason": reason}
            )
            lines.append(f"{REQUESTS_TOTAL_NAME}{labels} {value}")

        _append_family_header(
            lines,
            PLACEHOLDERS_TOTAL_NAME,
            "Placeholders inserted into outbound requests or restored inbound.",
            "counter",
        )
        for direction in sorted(DIRECTIONS):
            labels = _label_suffix({"direction": direction})
            value = placeholders.get(direction, 0)
            lines.append(f"{PLACEHOLDERS_TOTAL_NAME}{labels} {value}")
        return "\n".join(lines) + "\n"


def _closed_label(value: object, allowed: frozenset[str]) -> str:
    return value if isinstance(value, str) and value in allowed else UNKNOWN_LABEL


__all__ = [
    "API_SHAPES",
    "DIRECTIONS",
    "OUTCOMES",
    "PLACEHOLDERS_TOTAL_NAME",
    "PrivacyProxyMetrics",
    "REASONS",
    "REQUESTS_TOTAL_NAME",
    "SUCCESS_REASON",
    "UNKNOWN_LABEL",
]

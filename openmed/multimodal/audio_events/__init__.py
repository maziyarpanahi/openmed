"""Review-only local audio classification contracts."""

from .contract import (
    AUDIO_EVENT_NOTICE_ID,
    AUDIO_EVENTS_SCHEMA_VERSION,
    AudioEvent,
    AudioEventAbstention,
    AudioEventClassifier,
    AudioEventDeclaration,
    AudioEventError,
    AudioEventResult,
    AudioEventWindow,
    classify_audio_events,
    register_audio_event_declarations,
)

__all__ = [
    "AUDIO_EVENT_NOTICE_ID",
    "AUDIO_EVENTS_SCHEMA_VERSION",
    "AudioEvent",
    "AudioEventAbstention",
    "AudioEventClassifier",
    "AudioEventDeclaration",
    "AudioEventError",
    "AudioEventResult",
    "AudioEventWindow",
    "classify_audio_events",
    "register_audio_event_declarations",
]

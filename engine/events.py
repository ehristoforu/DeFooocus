from __future__ import annotations

from dataclasses import dataclass
import json
import struct
from typing import Any


@dataclass(frozen=True)
class PreviewImageEvent:
    image_bytes: bytes
    mime: str = "image/jpeg"
    metadata: dict | None = None


@dataclass(frozen=True)
class ExecutionStartEvent:
    prompt_id: str


@dataclass(frozen=True)
class ExecutionCachedEvent:
    prompt_id: str
    nodes: tuple[str, ...]


@dataclass(frozen=True)
class ExecutingEvent:
    node: str | None
    prompt_id: str | None


@dataclass(frozen=True)
class ProgressEvent:
    value: int
    maximum: int
    node: str | None
    prompt_id: str | None


@dataclass(frozen=True)
class ProgressTextEvent:
    node: str | None
    text: str
    prompt_id: str | None


@dataclass(frozen=True)
class ExecutedEvent:
    node: str
    output: dict
    prompt_id: str | None


@dataclass(frozen=True)
class ExecutionErrorEvent:
    prompt_id: str | None
    node_id: str | None
    node_type: str | None
    exception_message: str
    exception_type: str | None
    traceback: list[str]


@dataclass(frozen=True)
class ExecutionSuccessEvent:
    prompt_id: str


@dataclass(frozen=True)
class ExecutionInterruptedEvent:
    prompt_id: str | None
    node_id: str | None
    node_type: str | None


@dataclass(frozen=True)
class StatusEvent:
    queue_remaining: int
    data: dict


@dataclass(frozen=True)
class UnknownEvent:
    event_type: str
    data: Any


EngineEvent = (
    PreviewImageEvent
    | ExecutionStartEvent
    | ExecutionCachedEvent
    | ExecutingEvent
    | ProgressEvent
    | ProgressTextEvent
    | ExecutedEvent
    | ExecutionErrorEvent
    | ExecutionSuccessEvent
    | ExecutionInterruptedEvent
    | StatusEvent
    | UnknownEvent
)


BINARY_PREVIEW_IMAGE = 1
BINARY_PREVIEW_IMAGE_WITH_METADATA = 4
BINARY_TEXT = 3


def _parse_preview_type(type_number: int) -> str:
    return "image/png" if type_number == 2 else "image/jpeg"


def _parse_binary(message: bytes) -> EngineEvent:
    if len(message) < 4:
        return UnknownEvent("binary", message)
    event_type = struct.unpack(">I", message[:4])[0]
    payload = message[4:]
    if event_type == BINARY_PREVIEW_IMAGE and len(payload) >= 4:
        image_type = struct.unpack(">I", payload[:4])[0]
        return PreviewImageEvent(payload[4:], _parse_preview_type(image_type))
    if event_type == BINARY_PREVIEW_IMAGE_WITH_METADATA and len(payload) >= 4:
        metadata_length = struct.unpack(">I", payload[:4])[0]
        meta_end = 4 + metadata_length
        if meta_end > len(payload):
            return UnknownEvent("preview_metadata", payload)
        metadata = {}
        if metadata_length:
            try:
                metadata = json.loads(payload[4:meta_end].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                metadata = {}
        mime = metadata.get("image_type", "image/jpeg")
        return PreviewImageEvent(payload[meta_end:], mime, metadata)
    if event_type == BINARY_TEXT:
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return UnknownEvent("text", payload)
        return _parse_text(decoded)
    return UnknownEvent(f"binary:{event_type}", payload)


def _parse_text(message: dict) -> EngineEvent:
    event_type = message.get("type", "")
    data = message.get("data") or {}
    if not isinstance(data, dict):
        data = {"value": data}
    if event_type == "status":
        return StatusEvent(int(data.get("status", {}).get("exec_info", {}).get("queue_remaining", 0)), data)
    if event_type == "execution_start":
        return ExecutionStartEvent(str(data.get("prompt_id", "")))
    if event_type == "execution_cached":
        return ExecutionCachedEvent(str(data.get("prompt_id", "")), tuple(data.get("nodes", ())))
    if event_type == "executing":
        return ExecutingEvent(data.get("node"), data.get("prompt_id"))
    if event_type == "progress":
        return ProgressEvent(
            int(data.get("value", 0)),
            int(data.get("max", 0)),
            data.get("node"),
            data.get("prompt_id"),
        )
    if event_type == "progress_text":
        return ProgressTextEvent(data.get("node"), str(data.get("text", "")), data.get("prompt_id"))
    if event_type == "executed":
        return ExecutedEvent(str(data.get("node", "")), data.get("output") or {}, data.get("prompt_id"))
    if event_type == "execution_error":
        return ExecutionErrorEvent(
            data.get("prompt_id"),
            data.get("node_id"),
            data.get("node_type"),
            str(data.get("exception_message", "")),
            data.get("exception_type"),
            list(data.get("traceback") or []),
        )
    if event_type == "execution_success":
        return ExecutionSuccessEvent(str(data.get("prompt_id", "")))
    if event_type == "execution_interrupted":
        return ExecutionInterruptedEvent(data.get("prompt_id"), data.get("node_id"), data.get("node_type"))
    return UnknownEvent(event_type, data)


def parse_message(message: str | bytes) -> EngineEvent:
    if isinstance(message, (bytes, bytearray)):
        return _parse_binary(bytes(message))
    try:
        decoded = json.loads(message)
    except json.JSONDecodeError:
        return UnknownEvent("invalid_json", message)
    if not isinstance(decoded, dict):
        return UnknownEvent("invalid_json", decoded)
    return _parse_text(decoded)

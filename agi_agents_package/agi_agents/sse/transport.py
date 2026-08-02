"""
SSE (Server-Sent Events) protocol encoding/decoding layer.

Wire protocol parsing logic adapted from mpetazzoni/sseclient-py under Apache 2.0 license.
Copyright (c) 2016 Maxime Petazzoni <maxime.petazzoni@bulix.org>
https://github.com/mpetazzoni/sseclient

Extended with encode (emit) capability and type annotations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

logger = logging.getLogger(__name__)

_FIELD_SEPARATOR = ":"


# -- Data structures ----------------------------------------------------------

@dataclass
class SSEEvent:
    """SSE protocol event unit.

    Attributes:
        event: Event type name, defaults to "message".
        data: Event payload data.
        id: Event ID, used for Last-Event-ID on reconnection.
        retry: Reconnection interval in milliseconds.
    """

    event: str = "message"
    data: str = ""
    id: str | None = None
    retry: int | None = None


# -- SSETransport -------------------------------------------------------------

class SSETransport:
    """SSE protocol transport layer for text/event-stream encoding/decoding.

    Consumer (decode): Parse byte stream into SSEEvent iterator.
    Producer (encode): Serialize SSEEvent into SSE-compliant byte stream.

    Example - Consume SSE from remote endpoint:
        import httpx
        with httpx.stream("GET", "https://example.com/sse") as resp:
            for event in SSETransport.decode(resp.iter_bytes()):
                print(event.event, event.data)

    Example - Consume SSE from memory:
        raw = b'event: tool\\ndata: {"name": "search"}\\n\\n'
        for event in SSETransport.decode(raw):
            print(event.data)

    Example - Emit SSE:
        event = SSEEvent(event="tool", data='{"name": "search"}')
        raw = SSETransport.encode(event)
        # raw == b'event: tool\\ndata: {"name": "search"}\\n\\n'
    """

    # -- Decode (consumer) ----------------------------------------------------

    @staticmethod
    def decode(source):
        """Parse SSE events from a byte stream.

        Args:
            source: Byte stream, supports:
                - bytes / bytearray (parse all at once)
                - Iterable of bytes chunks (e.g. httpx.stream().iter_bytes())

        Yields:
            SSEEvent: Parsed event.
        """
        if isinstance(source, (bytes, bytearray)):
            source = [source]

        data = b""
        for chunk in source:
            for line in chunk.splitlines(True):
                data += line
                if data.endswith((b"\r\r", b"\n\n", b"\r\n\r\n")):
                    event = SSETransport._parse_chunk(data)
                    if event is not None:
                        yield event
                    data = b""

        if data:
            event = SSETransport._parse_chunk(data)
            if event is not None:
                yield event

    @staticmethod
    def _parse_chunk(raw: bytes):
        """Parse a complete SSE event chunk (adapted from sseclient-py)."""
        event = SSEEvent()

        for line in raw.splitlines():
            line = line.decode("utf-8")

            # Skip empty lines and comment lines (starting with colon)
            if not line.strip() or line.startswith(_FIELD_SEPARATOR):
                continue

            parts = line.split(_FIELD_SEPARATOR, 1)
            field = parts[0]

            if field not in ("event", "data", "id", "retry"):
                logger.debug("Ignoring unknown SSE field: %s", field)
                continue

            if len(parts) > 1:
                value = parts[1]
                # Spec: strip leading space from value
                if value.startswith(" "):
                    value = value[1:]
            else:
                value = ""

            if field == "data":
                # data field may span multiple lines, values are concatenated
                event.data += value + "\n"
            elif field == "retry":
                try:
                    event.retry = int(value)
                except ValueError:
                    pass
            else:
                setattr(event, field, value)

        # Strip trailing newline from data
        if event.data.endswith("\n"):
            event.data = event.data[:-1]

        # Events with no data are not dispatched
        if not event.data:
            return None

        if not event.event:
            event.event = "message"

        return event

    # -- Encode (producer) ----------------------------------------------------

    @staticmethod
    def encode(event: SSEEvent) -> bytes:
        """Encode SSEEvent into text/event-stream compliant bytes.

        Args:
            event: The event to encode.

        Returns:
            bytes ready to be written to an HTTP response body.
        """
        lines: list[str] = []

        if event.id is not None:
            lines.append(f"id: {event.id}")

        if event.event and event.event != "message":
            lines.append(f"event: {event.event}")

        if event.retry is not None:
            lines.append(f"retry: {event.retry}")

        for data_line in event.data.split("\n"):
            lines.append(f"data: {data_line}")

        return ("\n".join(lines) + "\n\n").encode("utf-8")

    @staticmethod
    def encode_comment(text: str) -> bytes:
        """Encode an SSE comment (ignored by clients, useful for keep-alive).

        Args:
            text: Comment content.
        """
        return f": {text}\n\n".encode("utf-8")

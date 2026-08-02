"""
Streaming middleware abstraction layer.

Defines the StreamMiddleware abstract base class with lifecycle hooks:
on_start / on_chunk / on_end / on_error. Subclasses customize behavior
by overriding marker properties and lifecycle methods.

Built-in subclasses:
- ToolMiddleware: tool call streaming (with start/end/error markers)
- ThinkMiddleware: reasoning chain streaming (for displaying model thinking)
"""

from __future__ import annotations

import string
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, Iterator

from .transport import SSEEvent


# -- Lifecycle phase enum -----------------------------------------------------


class LifecyclePhase(Enum):
    """Lifecycle phases of a streaming middleware."""

    START = auto()   # stream begins
    CHUNK = auto()   # streaming data chunk
    END = auto()     # stream ends normally
    ERROR = auto()   # stream errors


# -- MiddlewareContext ---------------------------------------------------------


@dataclass
class MiddlewareContext:
    """
    Runtime context for a middleware instance.

    Created at START phase, persists through the entire lifecycle.
    Marker templates render variables from the meta dict.

    Attributes:
        phase: Current lifecycle phase.
        name: Middleware name (e.g. "tool", "think").
        meta: Custom metadata dict for template variable substitution.
            e.g. {"tool_name": "search", "args": '{"q": "hello"}'}
    """

    phase: LifecyclePhase
    name: str
    meta: dict[str, Any]


# -- StreamMiddleware (abstract base) -----------------------------------------


class StreamMiddleware(ABC):
    """
    Abstract base class for streaming middlewares.

    Defines lifecycle hooks and customizable markers. Subclasses override
    properties and methods to define their behavior.

    Marker properties (support $var / ${var} placeholder syntax):
        - start_marker:  template for stream start marker
        - end_marker:    template for stream normal end marker
        - error_marker:  template for stream error marker
        - display:       whether to show in the frontend

    Lifecycle hooks:
        - on_start(context)  -> Iterator[SSEEvent]
        - on_chunk(context)  -> Iterator[SSEEvent]
        - on_end(context)    -> Iterator[SSEEvent]
        - on_error(context)  -> Iterator[SSEEvent]

    Example subclass:
        class CodeExecuteMiddleware(StreamMiddleware):
            name = "code_exec"
            start_marker = "> $tool_name $args"
            end_marker   = "V $tool_name (${duration}s)"

            def on_start(self, ctx):
                yield self._marker_event(ctx)

            def on_chunk(self, ctx):
                yield SSEEvent(event=self.name, data=ctx.meta.get("output", ""))
    """

    # -- Subclass overrides: markers ------------------------------------------

    name: str = ""                       # middleware name, maps to SSE event type
    start_marker: str = ""               # start marker template (empty = no marker output)
    end_marker: str = ""                 # normal end marker template
    error_marker: str = "$error"         # error marker template
    display: bool = True                 # whether to display in the frontend

    # -- Constructor ----------------------------------------------------------

    def __init__(
        self,
        transform: Callable[[str], str] | None = None,
        **marker_overrides: str,
    ):
        """
        Args:
            transform: Optional pre-process hook for chunk data.
                       Called before each chunk is emitted. Useful for
                       stripping XML tags, extracting elements, truncation, etc.
            **marker_overrides: Override marker templates at instance level.
                e.g. ToolMiddleware(start_marker="> $tool_name")
        """
        if transform is not None:
            self.transform = transform
        for key, value in marker_overrides.items():
            if hasattr(self, key):
                setattr(self, key, value)

    # -- Optional transform hook ----------------------------------------------

    #: Optional pre-process callback for chunk data.
    #: Signature: (raw_text: str) -> processed_text: str
    #: Set at construction time or as a class attribute on subclasses.
    transform: Callable[[str], str] | None = None

    def _process_chunk(self, raw: str) -> str:
        """Apply transform if set, otherwise return raw unchanged."""
        if raw and self.transform is not None:
            return self.transform(raw)
        return raw

    # -- Subclass overrides: lifecycle hooks ----------------------------------

    @abstractmethod
    def on_start(self, ctx: MiddlewareContext) -> Iterator[SSEEvent]:
        """
        Called when the stream starts.

        Use this to emit start markers, initialize context, etc.
        """
        ...

    @abstractmethod
    def on_chunk(self, ctx: MiddlewareContext) -> Iterator[SSEEvent]:
        """
        Called for each streaming data chunk.

        Subclasses process actual streaming data here (tool output, model
        reasoning, etc.).
        """
        ...

    def on_end(self, ctx: MiddlewareContext) -> Iterator[SSEEvent]:
        """
        Called when the stream ends normally.

        Default: emits end_marker if set, plus a __END__ sentinel event.
        Subclasses may override for custom end behavior.
        """
        if self.end_marker:
            yield self._marker_event(ctx)
        yield SSEEvent(event=self.name, data="__END__")

    def on_error(self, ctx: MiddlewareContext) -> Iterator[SSEEvent]:
        """
        Called when the stream encounters an error.

        Default: emits error_marker if set.
        """
        if self.error_marker:
            yield self._marker_event(ctx)

    # -- Template rendering ---------------------------------------------------

    def _marker_event(self, ctx: MiddlewareContext) -> SSEEvent:
        """Render the marker template for the current phase into an SSEEvent."""
        phase_to_marker: dict[LifecyclePhase, str] = {
            LifecyclePhase.START: self.start_marker,
            LifecyclePhase.END: self.end_marker,
            LifecyclePhase.ERROR: self.error_marker,
            LifecyclePhase.CHUNK: "",  # chunk phase does not use markers
        }
        template = phase_to_marker.get(ctx.phase, "")
        rendered = self._render(template, ctx)
        return SSEEvent(event=f"{self.name}_{ctx.phase.name.lower()}", data=rendered)

    def _render(self, template: str, ctx: MiddlewareContext) -> str:
        """
        Render template with $var and ${var} placeholders using ctx.meta.

        Supports both ${variable_name} and $variable_name syntax.
        """
        if not template:
            return ""

        result = template
        # Handle ${var} format first
        for key, value in ctx.meta.items():
            result = result.replace(f"${{{key}}}", str(value))
        # Then handle $var format via string.Template
        tpl = string.Template(result)
        try:
            result = tpl.safe_substitute(**{k: str(v) for k, v in ctx.meta.items()})
        except (KeyError, ValueError):
            pass

        return result


# -- ToolMiddleware -----------------------------------------------------------


class ToolMiddleware(StreamMiddleware):
    """
    Tool call streaming middleware.

    Displays the full lifecycle of an MCP/lambda tool invocation.

    Example stream:
        event: tool_start      data: 🔧 search("hello world")
        event: tool            data: Found 42 results...
        event: tool            data: Done!
        event: tool_end        data: ✅ search (0.8s)
    """

    name = "tool"
    start_marker = "🔧 ${tool_name}"
    end_marker = "✅ ${tool_name}"
    error_marker = "❌ ${tool_name}: ${error}"

    def __init__(
        self,
        transform: Callable[[str], str] | None = None,
        **marker_overrides: str,
    ):
        """
        Args:
            transform: Pre-process hook for chunk data.
                       e.g. strip_xml_tags or extract_xml_element("result").
            **marker_overrides: Override marker templates.
                e.g. ToolMiddleware(start_marker="> $tool_name")
        """
        super().__init__(transform=transform, **marker_overrides)

    def on_start(self, ctx):
        yield self._marker_event(ctx)

    def on_chunk(self, ctx):
        output = self._process_chunk(ctx.meta.get("output", ""))
        if output:
            yield SSEEvent(event=self.name, data=output)

    def on_end(self, ctx):
        if self.end_marker:
            yield self._marker_event(ctx)
        yield SSEEvent(event=self.name, data="__END__")

    def on_error(self, ctx):
        if self.error_marker:
            yield self._marker_event(ctx)


# -- ThinkMiddleware ----------------------------------------------------------


class ThinkMiddleware(StreamMiddleware):
    """
    Reasoning chain streaming middleware.

    Displays the model's reasoning/thinking process (e.g. chain-of-thought).

    Example stream:
        event: think_start     data: 💭 Analyzing...
        event: think           data: The user is asking about...
        event: think           data: This can be answered from...
        event: think_end       data:
    """

    name = "think"
    start_marker = "💭 Thinking..."
    end_marker = ""           # no special end marker, chunk content suffices
    error_marker = ""
    display = True

    def __init__(
        self,
        transform: Callable[[str], str] | None = None,
        **marker_overrides: str,
    ):
        """
        Args:
            transform: Pre-process hook for chunk data.
            **marker_overrides: Override marker templates.
        """
        super().__init__(transform=transform, **marker_overrides)

    def on_start(self, ctx):
        if self.start_marker:
            yield self._marker_event(ctx)

    def on_chunk(self, ctx):
        output = self._process_chunk(ctx.meta.get("output", ""))
        if output:
            yield SSEEvent(event=self.name, data=output)

    def on_end(self, ctx):
        yield SSEEvent(event=self.name, data="__END__")

    def on_error(self, ctx):
        # thinking errors are typically not shown to the user
        pass


# -- AudioMiddleware ----------------------------------------------------------


class AudioMiddleware(StreamMiddleware):
    """
    Voice / TTS streaming middleware.

    Emits base64 audio chunks (or data-URL strings) produced by Audio.stream_text_to_speech
    or any iterator of audio payloads already encoded as text.

    Example stream:
        event: audio_start     data: 🔊 ${voice}
        event: audio           data: //base64...
        event: audio           data: //base64...
        event: audio_end       data: ✅ ${voice}
        event: audio           data: __END__
    """

    name = "audio"
    start_marker = "🔊 ${voice}"
    end_marker = "✅ ${voice}"
    error_marker = "❌ audio: ${error}"
    display = True

    def __init__(
        self,
        transform: Callable[[str], str] | None = None,
        **marker_overrides: str,
    ):
        """
        Args:
            transform: Pre-process hook for chunk data (base64 strings).
            **marker_overrides: Override marker templates.
        """
        super().__init__(transform=transform, **marker_overrides)

    def on_start(self, ctx):
        yield self._marker_event(ctx)

    def on_chunk(self, ctx):
        output = self._process_chunk(ctx.meta.get("output", ""))
        if output:
            yield SSEEvent(event=self.name, data=output)

    def on_end(self, ctx):
        if self.end_marker:
            yield self._marker_event(ctx)
        yield SSEEvent(event=self.name, data="__END__")

    def on_error(self, ctx):
        if self.error_marker:
            yield self._marker_event(ctx)

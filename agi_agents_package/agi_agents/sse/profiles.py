"""
Declarative streaming profiles.

StreamProfile is a named template that wraps a generator with middleware markers.
It sits between the raw data stream and the SSE transport layer — the AI model
never sees these markers; they are purely for frontend display.

Provides factory methods for common scenarios:
- StreamProfile.chat()     — AI main conversation
- StreamProfile.tool()     — single tool/subagent call
- StreamProfile.subagent() — subagent with reasoning + tools
- StreamProfile.voice()    — TTS / audio chunk streaming

All names (model, tool_name, agent, etc.) are injected at .wrap() call time,
not hardcoded in the profile.
"""

from __future__ import annotations

from typing import Callable, Iterator

import logging

from .middleware import (
    AudioMiddleware,
    LifecyclePhase,
    MiddlewareContext,
    StreamMiddleware,
    ThinkMiddleware,
    ToolMiddleware,
)
from .transport import SSEEvent, SSETransport

logger = logging.getLogger(__name__)


class StreamProfile:
    """
    Declarative streaming template.

    Bundles a set of middlewares with default markers into a named scenario.
    Call .wrap() to shroud a raw generator with SSE start/chunk/end markers.

    Usage:
        # Built-in
        for b in StreamProfile.tool().wrap(gen, tool_name="search"):
            send_to_frontend(b)

        # Custom
        profile = StreamProfile(
            name="data_pipeline",
            middlewares=[
                ThinkMiddleware(start_marker="📊 $stage"),
                ToolMiddleware(start_marker="⚙️ $tool_name"),
            ],
        )
        for b in profile.wrap(chunks, stage="cleaning", tool_name="pandas"):
            ...
    """

    def __init__(
        self,
        name: str = "",
        middlewares: list[StreamMiddleware] | None = None,
        transform: Callable[[str], str] | None = None,
    ):
        """
        Args:
            name: Human-readable label for this profile.
            middlewares: Ordered list of middleware instances.
            transform: Pre-process hook applied to all middlewares.
        """
        self.name = name
        self._middlewares = middlewares or []
        self._transform = transform

    # -- Factory methods -------------------------------------------------------

    @classmethod
    def tool(
        cls,
        transform: Callable[[str], str] | None = None,
        **marker_overrides: str,
    ) -> "StreamProfile":
        """
        Pre-built profile for a single tool/subagent invocation.

        Default markers: 🔧 $tool_name → ... → ✅ $tool_name

        Usage:
            StreamProfile.tool().wrap(gen, tool_name="web_search")

        For XML-heavy tool output:
            StreamProfile.tool(transform=strip_xml_tags).wrap(gen, tool_name="xml_tool")
        """
        return cls(
            name="tool",
            middlewares=[ToolMiddleware(transform=transform, **marker_overrides)],
        )

    @classmethod
    def chat(
        cls,
        transform: Callable[[str], str] | None = None,
        **marker_overrides: str,
    ) -> "StreamProfile":
        """
        Pre-built profile for AI main conversation.

        Default markers: 💬 $model → (chunks) → [end]

        Usage:
            StreamProfile.chat().wrap(gen, model="gpt-4")
        """
        think = ThinkMiddleware(
            start_marker="💬 ${model}",
            transform=transform,
            **marker_overrides,
        )
        return cls(name="chat", middlewares=[think])

    @classmethod
    def subagent(
        cls,
        transform: Callable[[str], str] | None = None,
        **marker_overrides: str,
    ) -> "StreamProfile":
        """
        Pre-built profile for subagent execution (reasoning + tools).

        Default markers: 🤔 $agent → 🔧 $tool_name → (chunks) → ✅ $tool_name

        Usage:
            StreamProfile.subagent().wrap(gen, agent="coder", tool_name="execute_python")
        """
        think = ThinkMiddleware(
            start_marker="🤔 ${agent}",
            transform=transform,
            **marker_overrides,
        )
        tool = ToolMiddleware(transform=transform, **marker_overrides)
        return cls(name="subagent", middlewares=[think, tool])

    @classmethod
    def voice(
        cls,
        transform: Callable[[str], str] | None = None,
        **marker_overrides: str,
    ) -> "StreamProfile":
        """
        Pre-built profile for TTS / audio chunk streaming.

        Default markers: 🔊 $voice → (base64 audio chunks) → ✅ $voice

        The generator should yield base64-encoded audio strings (not raw bytes).
        Use ``Audio.stream_text_to_speech`` + base64 encode, or ``Audio.iter_sse_audio``.

        Usage:
            StreamProfile.voice().wrap(b64_audio_gen, voice="alloy", format="mp3")
        """
        audio = AudioMiddleware(transform=transform, **marker_overrides)
        return cls(name="voice", middlewares=[audio])

    # -- Core: wrap ------------------------------------------------------------

    def wrap(self, generator: Iterator[str], **meta: object) -> Iterator[bytes]:
        """
        Wrap a raw string generator with SSE start/chunk/end markers.

        The AI model's output passes through this as a plain generator.
        Markers are injected around it — the model never touches them.

        Lifecycle:
            START (once) → CHUNK (per generator item) → END (once)

        Args:
            generator: An iterator yielding raw text chunks.
            **meta: Dynamic names injected into marker templates.
                    e.g. tool_name="search", model="gpt-4", agent="coder"

        Yields:
            bytes: Encoded SSE byte stream ready for HTTP response.
        """
        if not self._middlewares:
            return

        ctx = MiddlewareContext(
            phase=LifecyclePhase.START,
            name="",
            meta={k: v for k, v in meta.items()},
        )

        # -- START phase: emit once per middleware ----------------------------
        for mw in self._middlewares:
            ctx.phase = LifecyclePhase.START
            try:
                for event in mw.on_start(ctx):
                    yield SSETransport.encode(event)
            except Exception as e:
                logger.exception("Middleware '%s' on_start error", mw.name)
                ctx.meta["error"] = str(e)
                ctx.phase = LifecyclePhase.ERROR
                for event in mw.on_error(ctx):
                    yield SSETransport.encode(event)

        # -- CHUNK phase: emit once per generator item ------------------------
        for raw_chunk in generator:
            ctx.meta["output"] = raw_chunk
            ctx.phase = LifecyclePhase.CHUNK
            for mw in self._middlewares:
                try:
                    for event in mw.on_chunk(ctx):
                        yield SSETransport.encode(event)
                except Exception as e:
                    logger.exception("Middleware '%s' on_chunk error", mw.name)
                    ctx.meta["error"] = str(e)
                    ctx.phase = LifecyclePhase.ERROR
                    for event in mw.on_error(ctx):
                        yield SSETransport.encode(event)

        # -- END phase: emit once per middleware ------------------------------
        for mw in self._middlewares:
            ctx.phase = LifecyclePhase.END
            try:
                for event in mw.on_end(ctx):
                    yield SSETransport.encode(event)
            except Exception as e:
                logger.exception("Middleware '%s' on_end error", mw.name)
                ctx.meta["error"] = str(e)
                ctx.phase = LifecyclePhase.ERROR
                for event in mw.on_error(ctx):
                    yield SSETransport.encode(event)

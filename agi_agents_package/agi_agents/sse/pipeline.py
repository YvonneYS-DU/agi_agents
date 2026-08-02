"""
Streaming pipeline orchestrator.

StreamPipeline manages multiple StreamMiddleware instances, drives their
lifecycles in registration order, and encodes all output as SSE byte stream.
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator, Iterator

from .middleware import LifecyclePhase, MiddlewareContext, StreamMiddleware
from .transport import SSEEvent, SSETransport

logger = logging.getLogger(__name__)


class StreamPipeline:
    """
    Streaming pipeline orchestrator.

    Manages a set of StreamMiddleware instances, providing both sync
    and async drive methods.

    Usage:
        pipeline = StreamPipeline()
        pipeline.use(ToolMiddleware())
        pipeline.use(ThinkMiddleware())

        # Sync iteration
        for raw_bytes in pipeline.drive(tool_name="search", args={"q": "hello"}):
            # raw_bytes can be written directly to HTTP Response body
            pass

        # Async iteration
        async for raw_bytes in pipeline.drive_async(...):
            pass
    """

    def __init__(self):
        self._middlewares: list[StreamMiddleware] = []

    # -- Registration ----------------------------------------------------------

    def use(self, middleware: StreamMiddleware) -> "StreamPipeline":
        """
        Register a middleware.

        Returns self for method chaining:
            pipeline.use(ToolMiddleware()).use(ThinkMiddleware())
        """
        if not isinstance(middleware, StreamMiddleware):
            raise TypeError(f"Expected StreamMiddleware, got {type(middleware)}")
        self._middlewares.append(middleware)
        return self

    @property
    def middlewares(self) -> list[StreamMiddleware]:
        """Return a copy of the registered middleware list (read-only)."""
        return list(self._middlewares)

    # -- Sync drive ------------------------------------------------------------

    def drive(self, **meta: object) -> Iterator[bytes]:
        """
        Drive the pipeline synchronously.

        Args:
            **meta: Metadata passed to all middlewares. All registered
                    middlewares share the same meta dict.
                    Typical: drive(tool_name="search", output_chunks=[...])

        Yields:
            bytes: Encoded SSE byte stream.
        """
        ctx = self._make_context(LifecyclePhase.START, meta)

        for mw in self._middlewares:
            try:
                # START
                ctx.phase = LifecyclePhase.START
                for event in mw.on_start(ctx):
                    yield SSETransport.encode(event)

                # CHUNK
                ctx.phase = LifecyclePhase.CHUNK
                for event in mw.on_chunk(ctx):
                    yield SSETransport.encode(event)

                # END
                ctx.phase = LifecyclePhase.END
                for event in mw.on_end(ctx):
                    yield SSETransport.encode(event)

            except Exception as e:
                logger.exception(
                    "Middleware '%s' error during phase %s", mw.name, ctx.phase
                )
                ctx.phase = LifecyclePhase.ERROR
                ctx.meta["error"] = str(e)
                for event in mw.on_error(ctx):
                    yield SSETransport.encode(event)

    # -- Async drive -----------------------------------------------------------

    async def drive_async(self, **meta: object) -> AsyncIterator[bytes]:
        """
        Drive the pipeline asynchronously. Same behavior as drive().
        """
        ctx = self._make_context(LifecyclePhase.START, meta)

        for mw in self._middlewares:
            try:
                # START
                ctx.phase = LifecyclePhase.START
                async for event in self._to_async(mw.on_start(ctx)):
                    yield SSETransport.encode(event)

                # CHUNK
                ctx.phase = LifecyclePhase.CHUNK
                async for event in self._to_async(mw.on_chunk(ctx)):
                    yield SSETransport.encode(event)

                # END
                ctx.phase = LifecyclePhase.END
                async for event in self._to_async(mw.on_end(ctx)):
                    yield SSETransport.encode(event)

            except Exception as e:
                logger.exception(
                    "Middleware '%s' error during phase %s", mw.name, ctx.phase
                )
                ctx.phase = LifecyclePhase.ERROR
                ctx.meta["error"] = str(e)
                async for event in self._to_async(mw.on_error(ctx)):
                    yield SSETransport.encode(event)

    # -- Helpers ---------------------------------------------------------------

    def _make_context(
        self, phase: LifecyclePhase, meta: dict[str, object]
    ) -> MiddlewareContext:
        """Create and return a MiddlewareContext."""
        return MiddlewareContext(
            phase=phase,
            name="",
            meta={k: v for k, v in meta.items()},
        )

    @staticmethod
    async def _to_async(sync_iter: Iterator[SSEEvent]) -> AsyncIterator[SSEEvent]:
        """Wrap a sync iterator as an async iterator without blocking the event loop."""
        for item in sync_iter:
            await asyncio.sleep(0)
            yield item

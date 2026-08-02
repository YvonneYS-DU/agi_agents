"""
SSE (Server-Sent Events) streaming transport module.

Provides:
- SSEEvent / SSETransport:  wire protocol encoding/decoding
- StreamMiddleware (ABC):   streaming middleware abstract base class
- ToolMiddleware:           tool call streaming
- ThinkMiddleware:          reasoning chain streaming
- LifecyclePhase:           lifecycle phase enumeration
- MiddlewareContext:         middleware runtime context
- StreamPipeline:           pipeline orchestrator
- StreamProfile:            declarative streaming profiles (chat/tool/subagent)

Wire protocol parsing adapted from mpetazzoni/sseclient-py (Apache 2.0).
"""

# transport must be imported before middleware/pipeline to avoid circular imports
from .transport import SSEEvent, SSETransport  # noqa: F401

from .middleware import (  # noqa: F401
    AudioMiddleware,
    LifecyclePhase,
    MiddlewareContext,
    StreamMiddleware,
    ThinkMiddleware,
    ToolMiddleware,
)
from .pipeline import StreamPipeline  # noqa: F401
from .profiles import StreamProfile  # noqa: F401

__all__ = [
    "SSEEvent",
    "SSETransport",
    "StreamMiddleware",
    "ToolMiddleware",
    "ThinkMiddleware",
    "AudioMiddleware",
    "LifecyclePhase",
    "MiddlewareContext",
    "StreamPipeline",
    "StreamProfile",
]

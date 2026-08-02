# SSE Streaming Output Guide (for AI)

## Overview

The `agi_agents.sse` module provides a standardized streaming protocol for AI Agent output. The core idea: **generator yields raw text → StreamProfile wraps it with SSE markers → frontend consumes text/event-stream**.

```
Your Agent Code           SSE Module            Frontend
─────────────     ─────────────────     ─────────────
yield "thinking"  →  [think_start]   →  EventSource
yield "hello"     →  [think] hello   →  char-by-char render
yield "done"      →  [think_end]     →  collapsible block
```

The AI model never sees SSE markers — they are purely a transport-layer protocol between backend and frontend.

---

## Quick Start

```python
from agi_agents.sse import StreamProfile

# Thinking / chat scenario
def my_agent():
    yield "Let me analyze this..."
    yield "Conclusion: ..."

for sse_bytes in StreamProfile.chat().wrap(my_agent(), model="gpt-4"):
    send_to_frontend(sse_bytes)  # bytes, write directly to HTTP Response
```

---

## Three Built-in Profiles

| Profile | Middleware | Use Case |
|---------|-----------|----------|
| `StreamProfile.chat()` | ThinkMiddleware | AI conversation / reasoning |
| `StreamProfile.tool()` | ToolMiddleware | Tool invocation |
| `StreamProfile.subagent()` | ThinkMiddleware + ToolMiddleware | Sub-agent (reasoning + tools) |

```python
# Chat
StreamProfile.chat().wrap(gen, model="claude-3.5")

# Tool
StreamProfile.tool().wrap(gen, tool_name="web_search")

# Sub-agent
StreamProfile.subagent().wrap(gen, agent="coder", tool_name="execute")
```

---

## Marker Format Comparison

| Format | Example | Human-Readable | Machine-Parseable | Incremental Parse | Nesting Support |
|--------|---------|:---:|:---:|:---:|:---:|
| **XML** | `<tool name="search">` | ✅ | ✅ | ✅ | ✅ |
| Emoji | `🔧 search` | ✅ | ❌ | ❌ | ❌ |
| Key:Value | `tool: search` | ✅ | ⚠️ | ❌ | ❌ |
| JSON | `{"event":"tool_start"}` | ⚠️ | ✅ | ❌ | ❌ |
| Markdown | `> 🔧 **search**` | ✅ | ❌ | ❌ | ❌ |

### Recommendation: XML Tag Style

**Why:**

1. **Incremental parsing**: XML supports SAX streaming — extract content before the closing tag arrives
2. **Natural nesting**: `<thinking><tool name="x">...</tool></thinking>` has clear hierarchy
3. **Industry standard**: Cursor, Claude, and most agent frameworks use XML markers
4. **Frontend-friendly**: Browsers have built-in XML/HTML parsing; `<details>` renders collapsible sections directly
5. **Human + machine readable**: Even raw SSE streams are understandable at a glance

```python
# Recommended usage
profile = StreamProfile.tool(
    start_marker='<tool name="${tool_name}">',
    end_marker='</tool>',
)
```

---

## Full Example with Nesting

```python
from agi_agents.sse.middleware import ThinkMiddleware, ToolMiddleware

profile = StreamProfile(
    name="agent_session",
    middlewares=[
        ThinkMiddleware(start_marker='<thinking>'),
        ToolMiddleware(
            start_marker='<tool name="${tool_name}">',
            end_marker='</tool>',
        ),
    ],
)

# The generator has zero awareness of SSE
def agent_output():
    yield "Analyzing requirements..."  # Wrapped by ThinkMiddleware
    yield "Calling tool..."            # Goes through both Think & Tool
    yield "Result: 42"

for raw_bytes in profile.wrap(agent_output(), tool_name="search"):
    write_to_http_response(raw_bytes)
```

SSE stream output:
```
event: think_start    data: <thinking>
event: tool_start     data: <tool name="search">
event: think          data: Analyzing requirements...
event: tool           data: Analyzing requirements...
event: think          data: Calling tool...
event: tool           data: Calling tool...
event: think          data: Result: 42
event: tool           data: Result: 42
event: think          data: __END__
event: tool_end       data: </tool>
event: tool           data: __END__
```

---

## Custom Markers

Supports `$var` and `${var}` template syntax. Variables are injected at `.wrap()` call time:

```python
StreamProfile.tool(
    start_marker='<tool name="${tool_name}" args="${args}">',
    end_marker='</tool>',
    error_marker='<error tool="${tool_name}">${error}</error>',
).wrap(gen, tool_name="search", args='{"q":"hello"}')
```

---

## Frontend Consumption (Recommended)

```javascript
const es = new EventSource("/api/stream");

es.addEventListener("think_start", (e) => { /* open new think block */ });
es.addEventListener("think",        (e) => { /* append think text */ });
es.addEventListener("think_end",   (e) => { /* close think block */ });
es.addEventListener("tool_start",  (e) => { /* open new tool block */ });
es.addEventListener("tool",         (e) => { /* append tool output */ });
es.addEventListener("tool_end",    (e) => { /* close tool block */ });
```

---

## Recommended Default Configuration

```python
# ✅ Recommended: XML tag style + sub-agent mode
from agi_agents.sse import StreamProfile
from agi_agents.sse.middleware import ThinkMiddleware, ToolMiddleware

DEFAULT_PROFILE = StreamProfile(
    name="agent",
    middlewares=[
        ThinkMiddleware(start_marker="<thinking>"),
        ToolMiddleware(
            start_marker='<tool name="${tool_name}">',
            end_marker='</tool>',
            error_marker='<error tool="${tool_name}">${error}</error>',
        ),
    ],
)
```

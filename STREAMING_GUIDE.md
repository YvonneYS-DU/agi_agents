# SSE 流式输出使用指南（给 AI）

## 概述

`agi_agents.sse` 模块提供了 AI Agent 流式输出的标准化方案。核心思路：**生成器产出原始文本 → StreamProfile 包裹 SSE 标记 → 前端消费 text/event-stream**。

```
你的 Agent 代码           SSE 模块              前端
─────────────     ─────────────────     ─────────────
yield "thinking"  →  [think_start]   →  EventSource
yield "hello"     →  [think] hello   →  逐字渲染
yield "done"      →  [think_end]     →  折叠块
```

AI 模型完全感知不到 SSE 标记——标记纯粹是前后端之间的传输层协议。

---

## 快速使用

```python
from agi_agents.sse import StreamProfile

# 思考场景
def my_agent():
    yield "让我分析一下..."
    yield "结论：..."

for sse_bytes in StreamProfile.chat().wrap(my_agent(), model="gpt-4"):
    send_to_frontend(sse_bytes)  # bytes，直接写入 HTTP Response
```

---

## 三种内置 Profile

| Profile | Middleware | 用途 |
|---------|-----------|------|
| `StreamProfile.chat()` | ThinkMiddleware | AI 对话/推理 |
| `StreamProfile.tool()` | ToolMiddleware | 工具调用 |
| `StreamProfile.subagent()` | ThinkMiddleware + ToolMiddleware | 子 Agent（思考+工具） |

```python
# 对话
StreamProfile.chat().wrap(gen, model="claude-3.5")

# 工具
StreamProfile.tool().wrap(gen, tool_name="web_search")

# 子 Agent
StreamProfile.subagent().wrap(gen, agent="coder", tool_name="execute")
```

---

## 信息头格式对比

| 格式 | 示例 | 人可读 | 机器解析 | 增量解析 | 嵌套支持 |
|------|------|--------|---------|---------|---------|
| **XML** | `<tool name="search">` | ✅ | ✅ | ✅ | ✅ |
| Emoji | `🔧 search` | ✅ | ❌ | ❌ | ❌ |
| Key:Value | `tool: search` | ✅ | ⚠️ | ❌ | ❌ |
| JSON | `{"event":"tool_start"}` | ⚠️ | ✅ | ❌ | ❌ |
| Markdown | `> 🔧 **search**` | ✅ | ❌ | ❌ | ❌ |

### 推荐：XML 标签风格

**理由：**

1. **增量解析**：XML 支持流式 SAX 解析，不用等完整标签闭合就能提取内容
2. **嵌套天然**：`<thinking><tool name="x">...</tool></thinking>` 层次清晰
3. **行业标准**：Cursor、Claude、大多数 Agent 框架都用 XML 标记
4. **前端友好**：浏览器内置 XML/HTML 解析，`<details>` 直接渲染折叠效果
5. **人机皆可读**：即使裸看原始 SSE 流也能理解结构

```python
# 推荐用法
profile = StreamProfile.tool(
    start_marker='<tool name="${tool_name}">',
    end_marker='</tool>',
)
```

---

## 有嵌套需求的完整示例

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

# 生成器产出时完全不用关心 SSE
def agent_output():
    yield "分析需求..."      # 被 ThinkMiddleware 包裹
    yield "调用工具..."      # 同时经过 Think 和 Tool
    yield "结果: 42"

for raw_bytes in profile.wrap(agent_output(), tool_name="search"):
    write_to_http_response(raw_bytes)
```

输出 SSE 流：
```
event: think_start    data: <thinking>
event: tool_start     data: <tool name="search">
event: think          data: 分析需求...
event: tool           data: 分析需求...
event: think          data: 调用工具...
event: tool           data: 调用工具...
event: think          data: 结果: 42
event: tool           data: 结果: 42
event: think          data: __END__
event: tool_end       data: </tool>
event: tool           data: __END__
```

---

## 自定义标记

支持 `$var` 和 `${var}` 模板语法，变量在 `.wrap()` 时注入：

```python
StreamProfile.tool(
    start_marker='<tool name="${tool_name}" args="${args}">',
    end_marker='</tool>',
    error_marker='<error tool="${tool_name}">${error}</error>',
).wrap(gen, tool_name="search", args='{"q":"hello"}')
```

---

## 前端消费（推荐方式）

```javascript
const es = new EventSource("/api/stream");

es.addEventListener("think_start", (e) => { /* 开始新思考块 */ });
es.addEventListener("think",        (e) => { /* 追加思考文本 */ });
es.addEventListener("think_end",   (e) => { /* 关闭思考块 */ });
es.addEventListener("tool_start",  (e) => { /* 开始新工具块 */ });
es.addEventListener("tool",         (e) => { /* 追加工具输出 */ });
es.addEventListener("tool_end",    (e) => { /* 关闭工具块 */ });
```

---

## 默认推荐配置

```python
# ✅ 推荐：XML 标签风格 + 子 Agent 模式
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

"""
SSE 流式输出测试服务 — Flask 后端 + 原生 HTML/JS 前端

启动: python sse_test_server.py
访问: http://localhost:8765

特性:
- 左侧实时 SSE 原始事件流
- 右侧 AI 解析文本（可折叠思考/工具块）
- 逐字流式动画效果
- 多种信息头格式（Emoji / XML / JSON / Markdown）
- 可调速
"""

import sys
import os
import time
import json
from typing import Iterator

from flask import Flask, Response, request, render_template_string

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "agi_agents_package"))

from agi_agents.sse import (
    StreamProfile,
    SSEEvent,
    SSETransport,
)
from agi_agents.sse.middleware import ThinkMiddleware, ToolMiddleware

# ============================================================
# 1. Mock Luna API
# ============================================================

class LunaAPI:
    @classmethod
    def agent_session(cls) -> Iterator[str]:
        chunks = [
            "好的，我来帮你实现一个高性能的 LRU Cache 类。首先让我仔细分析一下需求。\n\n",

            "LRU (Least Recently Used) 缓存是一种经典的缓存淘汰策略。当缓存容量满时，"
            "会淘汰最久未使用的数据。\n\n"
            "核心要求：\n"
            "1. get(key) 和 put(key, value) 都必须是 O(1) 时间复杂度\n"
            "2. 需要维护数据的访问顺序，以便在容量满时淘汰最旧的\n"
            "3. 线程安全性是否需要考虑？（先按单线程实现）\n\n"
            "数据结构选型分析：\n"
            "- 哈希表 (dict) 提供 O(1) 的 key 查找\n"
            "- 双向链表维护访问顺序：每次访问将节点移到头部，淘汰时删除尾部\n"
            "- 两者结合：dict 的 value 存链表节点指针，实现 O(1) 定位 + O(1) 移动\n\n"
            "Python 标准库的 collections.OrderedDict 内部就是 哈希表+双向链表，"
            "但为了深入理解原理，我们手动实现一个。\n\n"
            "设计方案确定了，但我想先看看社区有没有特别优雅的实现可以借鉴。\n",

            "让我搜索一下 Python LRU Cache 的最佳实践。\n\n"
            "正在搜索...\n"
            "关键词: Python LRU cache implementation ordereddict doubly linked list\n\n"
            "找到 3 个高质量结果：\n\n"
            "📄 [1] docs.python.org - functools.lru_cache\n"
            "    Python 内置的 @lru_cache 装饰器，基于 dict + 循环双端队列实现，"
            "线程安全，支持 maxsize 和 typed 参数。源码约 200 行，值得参考。\n\n"
            "📄 [2] github.com/python/cpython - OrderedDict 源码\n"
            "    OrderedDict 使用双向链表 + 哈希表，move_to_end() 是 O(1)。"
            "这正是 LRU Cache 的核心操作！\n\n"
            "📄 [3] leetcode.com - 146. LRU Cache\n"
            "    3.2k 讨论，排名前几的解法都用 dict + 自定义双向链表。"
            "面试标准答案，100% 通过率。\n\n"
            "好的，搜索结果很有价值。我来分析一下。\n",

            "从搜索结果来看，有三种主流实现路径：\n\n"
            "路径 A：基于 OrderedDict（最简单，但依赖标准库）\n"
            "  优点：代码最少，O(1) 保证，无需额外数据结构\n"
            "  缺点：面试中面试官可能要求手写底层实现\n\n"
            "路径 B：dict + 自定义双向链表（经典面试答案）\n"
            "  优点：展示数据结构功底，完全可控，面试满分\n"
            "  缺点：代码量稍多，需要处理边界条件\n\n"
            "路径 C：基于数组 + 时间戳（不推荐）\n"
            "  优点：思路直观\n"
            "  缺点：put O(n)，不符合需求\n\n"
            "我选择路径 B——dict + 自定义双向链表。这是面试标准答案，"
            "也最能体现对数据结构的理解。\n\n"
            "设计细节：\n"
            "- 使用虚拟头尾节点 (dummy head/tail) 简化边界处理\n"
            "- dict[int, Node] 做 key → Node 的映射\n"
            "- Node 包含 key, value, prev, next 四个字段\n"
            "- _remove(node): 从链表中移除节点 O(1)\n"
            "- _add_to_head(node): 将节点插入头部 O(1)\n"
            "- _pop_tail(): 移除尾部节点并返回 O(1)\n\n"
            "好，现在开始写代码。\n",

            "现在来写实现代码。\n\n"
            "class Node:\n"
            "    def __init__(self, key=0, value=0):\n"
            "        self.key = key\n"
            "        self.value = value\n"
            "        self.prev = None\n"
            "        self.next = None\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.capacity = capacity\n"
            "        self.cache = {}  # key → Node\n"
            "        self.head = Node()  # dummy\n"
            "        self.tail = Node()  # dummy\n"
            "        self.head.next = self.tail\n"
            "        self.tail.prev = self.head\n\n"
            "    def get(self, key: int) -> int:\n"
            "        if key not in self.cache:\n"
            "            return -1\n"
            "        node = self.cache[key]\n"
            "        self._move_to_head(node)\n"
            "        return node.value\n\n"
            "    def put(self, key: int, value: int) -> None:\n"
            "        if key in self.cache:\n"
            "            node = self.cache[key]\n"
            "            node.value = value\n"
            "            self._move_to_head(node)\n"
            "        else:\n"
            "            node = Node(key, value)\n"
            "            self.cache[key] = node\n"
            "            self._add_to_head(node)\n"
            "            if len(self.cache) > self.capacity:\n"
            "                removed = self._pop_tail()\n"
            "                del self.cache[removed.key]\n\n"
            "代码写完了，现在运行测试验证。\n\n"
            "执行: python -m pytest test_lru_cache.py -v\n\n"
            "test_basic_put_get ........ PASSED\n"
            "test_capacity_eviction ..... PASSED\n"
            "test_update_existing ....... PASSED\n"
            "test_lru_order ............. PASSED\n"
            "test_edge_capacity_one ..... PASSED\n"
            "test_large_scale ........... PASSED (10000 ops in 0.12s)\n\n"
            "✅ 全部 6 个测试通过！\n\n"
            "完美，现在来总结一下。\n",

            "## 总结\n\n"
            "成功实现了一个高性能 LRU Cache，核心要点：\n\n"
            "**数据结构**\n"
            "- `dict[int, Node]` → O(1) 键查找\n"
            "- 双向链表 → O(1) 维护 LRU 顺序\n"
            "- 虚拟头尾节点 → 消除边界判断\n\n"
            "**时间复杂度**\n"
            "- get: O(1)\n"
            "- put: O(1)\n"
            "- 空间: O(capacity)\n\n"
            "**生产环境建议**\n"
            "- 简单场景直接用 `@functools.lru_cache`\n"
            "- 需要自定义淘汰策略时参考此实现\n"
            "- 多线程环境需要加锁保护\n\n"
            "任务完成。",
        ]
        for chunk in chunks:
            for i in range(0, len(chunk), 12):
                time.sleep(0.02)
                yield chunk[i:i+12]


# ============================================================
# 2. 信息头格式 / Profile 构建
# ============================================================

MARKER_PRESETS = {
    "emoji": {
        "tool_start": "🔧 ${tool_name}",
        "tool_end": "✅ ${tool_name}",
        "tool_error": "❌ ${tool_name}: ${error}",
        "think_start": "💭 Thinking...",
        "subagent_think_start": "🤔 ${agent}",
    },
    "keyvalue": {
        "tool_start": "tool: ${tool_name}",
        "tool_end": "tool_end: ${tool_name}",
        "tool_error": "tool_error: ${tool_name} -> ${error}",
        "think_start": "think: start",
        "subagent_think_start": "subagent: ${agent}",
    },
    "xml": {
        "tool_start": '<tool name="${tool_name}">',
        "tool_end": "</tool>",
        "tool_error": '<tool_error name="${tool_name}" error="${error}"/>',
        "think_start": "<thinking>",
        "subagent_think_start": '<subagent name="${agent}">',
    },
    "json": {
        "tool_start": '{"event":"tool_start","name":"${tool_name}"}',
        "tool_end": '{"event":"tool_end","name":"${tool_name}"}',
        "tool_error": '{"event":"tool_error","name":"${tool_name}","error":"${error}"}',
        "think_start": '{"event":"think_start"}',
        "subagent_think_start": '{"event":"subagent_start","agent":"${agent}"}',
    },
    "markdown": {
        "tool_start": "> 🔧 **${tool_name}**",
        "tool_end": "> ✅ **${tool_name}** 完成",
        "tool_error": "> ❌ **${tool_name}** 失败: ${error}",
        "think_start": "> 💭 **思考中...**",
        "subagent_think_start": "> 🤔 **${agent}** 执行中",
    },
}


def build_profile(fmt: str) -> StreamProfile:
    preset = MARKER_PRESETS.get(fmt, MARKER_PRESETS["emoji"])
    return StreamProfile(
        name="agent_session",
        middlewares=[
            ThinkMiddleware(start_marker=preset.get("subagent_think_start", "🤔 ${agent}")),
            ToolMiddleware(
                start_marker=preset.get("tool_start", "🔧 ${tool_name}"),
                end_marker=preset.get("tool_end", "✅ ${tool_name}"),
            ),
        ],
    )


# ============================================================
# 3. Flask 应用
# ============================================================

app = Flask(__name__)


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/stream")
def sse_stream():
    fmt = request.args.get("format", "emoji")
    profile = build_profile(fmt)

    def generate():
        generator = LunaAPI.agent_session()
        for raw_bytes in profile.wrap(generator, agent="main", tool_name="web_search"):
            yield raw_bytes

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ============================================================
# 4. HTML 模板 (内嵌)
# ============================================================

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SSE 流式输出测试</title>
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
       background: #0d1117; color: #c9d1d9; min-height:100vh; }
.header { padding: 16px 24px; border-bottom:1px solid #21262d; }
.header h1 { font-size:20px; margin-bottom:4px; }
.header p { font-size:13px; color:#8b949e; }

.controls { display:flex; gap:12px; align-items:center; padding:12px 24px;
            border-bottom:1px solid #21262d; flex-wrap:wrap; }
.controls label { font-size:13px; color:#8b949e; margin-right:4px; }
.controls select, .controls button { background:#21262d; color:#c9d1d9; border:1px solid #30363d;
    border-radius:6px; padding:6px 12px; font-size:13px; cursor:pointer; }
.controls button:hover { background:#30363d; }
.controls button.primary { background:#238636; border-color:#238636; color:#fff; }
.controls button.primary:hover { background:#2ea043; }
.controls button.danger { background:#da3633; border-color:#da3633; color:#fff; }
.controls button.danger:hover { background:#f85149; }

.main { display:flex; height:calc(100vh - 120px); }
.panel { flex:1; display:flex; flex-direction:column; border-right:1px solid #21262d; }
.panel:last-child { border-right:none; }
.panel-header { padding:8px 16px; font-size:13px; font-weight:600; color:#8b949e;
                background:#161b22; border-bottom:1px solid #21262d; }
.panel-body { flex:1; overflow-y:auto; padding:12px; font-family:monospace;
              font-size:13px; line-height:1.5; white-space:pre-wrap; word-break:break-all; }

/* 右侧折叠 */
details.think-block { margin:6px 0; border:1px solid #30363d; border-radius:6px; overflow:hidden; }
details.think-block summary { padding:8px 12px; background:#161b22; color:#8b949e;
    cursor:pointer; font-size:13px; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; }
details.think-block summary:hover { background:#1c2128; }
details.think-block .content { padding:8px 12px; color:#8b949e; font-size:13px; white-space:pre-wrap; }
details.tool-block { margin:6px 0; border:1px solid #1f6feb44; border-radius:6px; overflow:hidden; }
details.tool-block summary { padding:8px 12px; background:#0d1117; color:#58a6ff;
    cursor:pointer; font-size:13px; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; }
details.tool-block summary:hover { background:#161b22; }
details.tool-block .content { padding:8px 12px; color:#c9d1d9; font-size:13px; white-space:pre-wrap; }

/* 左侧事件行样式 */
.raw-event { padding:2px 0; border-bottom:1px solid #1a1a2e; }
.raw-event .tag { display:inline-block; padding:1px 6px; border-radius:3px; font-size:11px; margin-right:6px; }
.raw-event .tag.think { background:#30363d; color:#8b949e; }
.raw-event .tag.tool { background:#1f6feb22; color:#58a6ff; }
.raw-event .tag.end { background:#3fb95022; color:#3fb950; }
.raw-event .evt { color:#ffa657; }
.raw-event .data { color:#a5d6ff; }
.cursor { animation:blink 1s infinite; color:#ff0; }
@keyframes blink { 0%,50%{opacity:1} 51%,100%{opacity:0} }
::-webkit-scrollbar { width:6px; }
::-webkit-scrollbar-track { background:#0d1117; }
::-webkit-scrollbar-thumb { background:#30363d; border-radius:3px; }
</style>
</head>
<body>

<div class="header">
    <h1>📡 SSE 流式输出测试平台</h1>
    <p>模拟 Cursor Agent 风格：长思考 → 工具调用 → 思考分析 → 工具调用 → 最终结论</p>
</div>

<div class="controls">
    <label>信息头格式</label>
    <select id="formatSelect">
        <option value="emoji">默认 Emoji</option>
        <option value="keyvalue">纯文本 Key:Value</option>
        <option value="xml">XML 标签风格</option>
        <option value="json">JSON 风格</option>
        <option value="markdown">Markdown 风格</option>
    </select>

    <label>流式速度</label>
    <select id="speedSelect">
        <option value="10">慢</option>
        <option value="4">中</option>
        <option value="1" selected>快</option>
        <option value="0">即时</option>
    </select>

    <button class="primary" onclick="startStream()">▶️ 运行测试</button>
    <button class="danger" onclick="clearAll()">🗑️ 清空</button>
    <span id="status" style="color:#8b949e;font-size:13px;margin-left:12px;"></span>
</div>

<div class="main">
    <div class="panel">
        <div class="panel-header">📡 左侧：实时 SSE 原始流</div>
        <div class="panel-body" id="rawPanel"></div>
    </div>
    <div class="panel">
        <div class="panel-header">🤖 右侧：AI 解析文本（可折叠）</div>
        <div class="panel-body" id="parsedPanel"></div>
    </div>
</div>

<script>
// ---- 状态 ----
let eventSource = null;
let queuedText = "";        // 右侧待渲染的 HTML
let queuedRaw = [];         // 左侧待渲染的原始事件行
let lastRawText = "";      // 左侧最后一个 chunk 的累积文本

// 右侧折叠块状态
let inThink = false, inTool = false;
let thinkCount = 0, toolCount = 0;

const rawPanel = document.getElementById("rawPanel");
const parsedPanel = document.getElementById("parsedPanel");
const statusEl = document.getElementById("status");

// ---- 启动 SSE 流 ----
function startStream() {
    clearAll();
    const fmt = document.getElementById("formatSelect").value;
    const speed = parseInt(document.getElementById("speedSelect").value);

    statusEl.textContent = "⏳ 连接中...";
    statusEl.style.color = "#d29922";

    eventSource = new EventSource(`/api/stream?format=${fmt}`);

    eventSource.onmessage = (e) => handleEvent(e);
    eventSource.addEventListener("think_start", (e) => handleThinkStart(e));
    eventSource.addEventListener("think_end", (e) => handleThinkEnd(e));
    eventSource.addEventListener("tool_start", (e) => handleToolStart(e));
    eventSource.addEventListener("tool_end", (e) => handleToolEnd(e));
    eventSource.addEventListener("think", (e) => handleThinkChunk(e));
    eventSource.addEventListener("tool", (e) => handleToolChunk(e));

    eventSource.onerror = () => {
        if (eventSource.readyState === EventSource.CLOSED) {
            statusEl.textContent = "✅ 流结束";
            statusEl.style.color = "#3fb950";
            document.querySelector(".cursor")?.remove();
        }
    };

    // 启动逐字渲染循环
    requestAnimationFrame(() => renderCharByChar(speed));
}

function clearAll() {
    if (eventSource) { eventSource.close(); eventSource = null; }
    rawPanel.innerHTML = "";
    parsedPanel.innerHTML = "";
    queuedText = "";
    queuedRaw = [];
    lastRawText = "";
    inThink = inTool = false;
    thinkCount = toolCount = 0;
    statusEl.textContent = "";
}

// ---- SSE 事件处理 ----

function addRawLine(tag, tagClass, event, data) {
    const esc = (s) => s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
    const line = `<div class="raw-event">`
        + `<span class="tag ${tagClass}">${tag}</span>`
        + `<span class="evt">event=${esc(event)}</span> `
        + `<span class="data">data=${esc(data)}</span>`
        + `</div>`;
    queuedRaw.push(line);
    lastRawText = ""; // 新事件开始，重置累积
}

function handleEvent(e) {
    // 通用 message 事件：跳过标记事件（它们有专门的 listener）
}

function handleThinkStart(e) {
    addRawLine("🧠 思考开始", "think", e.type, e.data);
    if (inTool) { queuedText += "</div></details>\n"; inTool = false; }
    thinkCount++;
    inThink = true;
    queuedText += `<details class="think-block" open><summary>💭 思考 #${thinkCount}</summary><div class="content">`;
}

function handleThinkChunk(e) {
    if (e.data === "__END__") return;
    addRawLine("💬 思考", "think", e.type, e.data);
    if (inThink) queuedText += e.data;
}

function handleThinkEnd(e) {
    addRawLine("✅ 思考结束", "end", e.type, e.data);
    if (inThink) { queuedText += "</div></details>\n"; inThink = false; }
}

function handleToolStart(e) {
    addRawLine("🔧 工具开始", "tool", e.type, e.data);
    if (inThink) { queuedText += "</div></details>\n"; inThink = false; }
    toolCount++;
    inTool = true;
    queuedText += `<details class="tool-block" open><summary>🔧 工具调用 #${toolCount}</summary><div class="content">`;
}

function handleToolChunk(e) {
    if (e.data === "__END__") return;
    addRawLine("📤 工具输出", "tool", e.type, e.data);
    if (inTool) queuedText += e.data;
}

function handleToolEnd(e) {
    addRawLine("✅ 工具结束", "end", e.type, e.data);
    if (inTool) { queuedText += "</div></details>\n"; inTool = false; }
}


// ---- 逐字渲染循环 ----
let renderIdx = 0;   // raw 累积渲染到第几个事件
let textShown = 0;   // queuedText 已经显示了几个字符

function renderCharByChar(speed) {
    if (!eventSource || eventSource.readyState === EventSource.CLOSED) {
        // 流已结束，一次性显示剩余内容
        if (renderIdx < queuedRaw.length) {
            rawPanel.innerHTML = queuedRaw.slice(0).join("") + "\n";
            renderIdx = queuedRaw.length;
        }
        if (textShown < queuedText.length) {
            parsedPanel.innerHTML = queuedText;
            textShown = queuedText.length;
        }
        statusEl.textContent = "✅ 流结束";
        statusEl.style.color = "#3fb950";
        return;
    }

    let updated = false;

    // 左侧：逐个事件显示
    if (renderIdx < queuedRaw.length) {
        const batch = speed === 0 ? queuedRaw.length - renderIdx : Math.min(2, queuedRaw.length - renderIdx);
        let html = "";
        for (let i = 0; i < batch; i++) {
            html += queuedRaw[renderIdx + i];
        }
        rawPanel.innerHTML += html;
        renderIdx += batch;
        updated = true;
    }

    // 右侧：逐字显示
    if (textShown < queuedText.length) {
        const batch = speed === 0 ? queuedText.length - textShown : Math.min(speed, queuedText.length - textShown);
        parsedPanel.innerHTML = queuedText.substring(0, textShown + batch)
            + '<span class="cursor">▌</span>';
        textShown += batch;
        updated = true;
    }

    // 自动滚动（用户拖拽查看时不打断）
    if (rawPanel.scrollHeight - rawPanel.scrollTop - rawPanel.clientHeight < 30) {
        rawPanel.scrollTop = rawPanel.scrollHeight;
    }
    if (parsedPanel.scrollHeight - parsedPanel.scrollTop - parsedPanel.clientHeight < 30) {
        parsedPanel.scrollTop = parsedPanel.scrollHeight;
    }

    // 继续循环
    requestAnimationFrame(() => renderCharByChar(speed));
}
</script>
</body>
</html>"""


if __name__ == "__main__":
    print("=" * 60)
    print("  SSE 流式输出测试服务")
    print("  访问: http://localhost:8765")
    print("=" * 60)
    app.run(host="0.0.0.0", port=8765, debug=False, threaded=True)

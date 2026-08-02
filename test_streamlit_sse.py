"""
Streamlit 测试页面：SSE 流式输出可视化测试

- 左侧：实时 SSE 原始流打印
- 右侧：AI 解析后的文本输出（可折叠思考块）
- 模拟 Cursor Agent 风格：长思考 → call tool → 思考 → call tool → 结论
- 逐字符流式出现效果
- 使用 st.fragment 避免整页闪烁
- 支持自定义 XML 信息头格式
"""

import sys
import os
import time
from typing import Iterator

import streamlit as st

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
            # Phase 0: 任务接收
            "好的，我来帮你实现一个高性能的 LRU Cache 类。首先让我仔细分析一下需求。\n\n",

            # Phase 1: 思考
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

            # Phase 2: 搜索
            "让我搜索一下 Python LRU Cache 的最佳实践。\n\n"
            "正在搜索...\n"
            "关键词: Python LRU cache implementation ordereddict doubly linked list\n\n"
            "找到 3 个高质量结果：\n\n"
            "📄 [1] docs.python.org - functools.lru_cache\n"
            "    Python 内置的 @lru_cache 装饰器，基于 dict + 循环双端队列实现，"
            "线程安全，支持 maxsize 和 typed 参数。源码约 200 行，非常值得参考。\n\n"
            "📄 [2] github.com/python/cpython - OrderedDict 源码\n"
            "    OrderedDict 使用双向链表 + 哈希表，move_to_end() 是 O(1)。"
            "这正是 LRU Cache 的核心操作！\n\n"
            "📄 [3] leetcode.com - 146. LRU Cache\n"
            "    3.2k 讨论，排名前几的解法都用 dict + 自定义双向链表。"
            "面试标准答案，100% 通过率。\n\n"
            "好的，搜索结果很有价值。我来分析一下这些信息。\n",

            # Phase 3: 分析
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

            # Phase 4: 写代码 + 测试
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

            # Phase 5: 结论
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
            for i in range(0, len(chunk), 15):
                yield chunk[i:i+15]


# ============================================================
# 2. 信息头格式预设
# ============================================================

MARKER_PRESETS = {
    "默认（Emoji）": {
        "tool_start": "🔧 ${tool_name}",
        "tool_end": "✅ ${tool_name}",
        "tool_error": "❌ ${tool_name}: ${error}",
        "think_start": "💭 Thinking...",
        "subagent_think_start": "🤔 ${agent}",
    },
    "纯文本 Key:Value": {
        "tool_start": "tool: ${tool_name}",
        "tool_end": "tool_end: ${tool_name}",
        "tool_error": "tool_error: ${tool_name} -> ${error}",
        "think_start": "think: start",
        "subagent_think_start": "subagent: ${agent}",
    },
    "XML 标签风格": {
        "tool_start": '<tool name="${tool_name}">',
        "tool_end": "</tool>",
        "tool_error": '<tool_error name="${tool_name}" error="${error}"/>',
        "think_start": "<thinking>",
        "subagent_think_start": '<subagent name="${agent}">',
    },
    "JSON 风格": {
        "tool_start": '{"event":"tool_start","name":"${tool_name}"}',
        "tool_end": '{"event":"tool_end","name":"${tool_name}"}',
        "tool_error": '{"event":"tool_error","name":"${tool_name}","error":"${error}"}',
        "think_start": '{"event":"think_start"}',
        "subagent_think_start": '{"event":"subagent_start","agent":"${agent}"}',
    },
    "Markdown 风格": {
        "tool_start": "> 🔧 **${tool_name}**",
        "tool_end": "> ✅ **${tool_name}** 完成",
        "tool_error": "> ❌ **${tool_name}** 失败: ${error}",
        "think_start": "> 💭 **思考中...**",
        "subagent_think_start": "> 🤔 **${agent}** 执行中",
    },
}


def build_agent_profile(marker_preset: dict, custom_overrides: dict | None = None) -> StreamProfile:
    overrides = {**marker_preset}
    if custom_overrides:
        overrides.update(custom_overrides)

    return StreamProfile(
        name="agent_session",
        middlewares=[
            ThinkMiddleware(start_marker=overrides.get("subagent_think_start", "🤔 ${agent}")),
            ToolMiddleware(
                start_marker=overrides.get("tool_start", "🔧 ${tool_name}"),
                end_marker=overrides.get("tool_end", "✅ ${tool_name}"),
            ),
        ],
    )


# ============================================================
# 3. SSE 事件解析
# ============================================================

def classify_event(event: SSEEvent) -> str:
    evt = event.event.lower()
    data = event.data
    if "__END__" in data:
        return "think_end" if "think" in evt else ("tool_end" if "tool" in evt else "end")
    if "tool_start" in evt: return "tool_start"
    if "tool_end" in evt:   return "tool_end"
    if evt == "tool":       return "tool_chunk"
    if "think_start" in evt: return "think_start"
    if "think_end" in evt:  return "think_end"
    if evt == "think":      return "think_chunk"
    return "unknown"


CATEGORY_LABELS = {
    "think_start": "🧠 思考开始", "think_chunk": "💬 思考", "think_end": "✅ 思考结束",
    "tool_start": "🔧 工具开始", "tool_chunk": "📤 工具输出", "tool_end": "✅ 工具结束",
    "end": "🏁 流结束", "unknown": "❓",
}


def collect_full_stream(marker_style: str, custom_overrides: dict) -> tuple[str, str]:
    """
    运行 Agent 会话流，返回：
      - raw_str: 左侧 SSE 原始流
      - parsed_html: 右侧 HTML（含 <details> 折叠）
    """
    generator = LunaAPI.agent_session()
    marker_preset = MARKER_PRESETS.get(marker_style, MARKER_PRESETS["默认（Emoji）"])
    profile = build_agent_profile(marker_preset, custom_overrides)

    raw_lines: list[str] = []
    parsed_parts: list[str] = []

    # 追踪折叠块状态
    in_think: bool = False
    in_tool: bool = False
    think_count: int = 0
    tool_count: int = 0

    CSS = """
    <style>
    details.think-block { margin: 6px 0; border: 1px solid #30363d; border-radius: 6px; overflow: hidden; }
    details.think-block summary { padding: 8px 12px; background: #161b22; color: #8b949e; cursor: pointer; font-size: 13px; }
    details.think-block summary:hover { background: #1c2128; }
    details.think-block .content { padding: 8px 12px; color: #8b949e; font-size: 13px; white-space: pre-wrap; }
    details.tool-block { margin: 6px 0; border: 1px solid #1f6feb44; border-radius: 6px; overflow: hidden; }
    details.tool-block summary { padding: 8px 12px; background: #0d1117; color: #58a6ff; cursor: pointer; font-size: 13px; }
    details.tool-block summary:hover { background: #161b22; }
    details.tool-block .content { padding: 8px 12px; color: #c9d1d9; font-size: 13px; white-space: pre-wrap; }
    details.conclusion-block { margin: 6px 0; border: 1px solid #3fb95044; border-radius: 6px; overflow: hidden; }
    details.conclusion-block summary { padding: 8px 12px; background: #0d1117; color: #3fb950; cursor: pointer; font-size: 13px; }
    details.conclusion-block .content { padding: 8px 12px; color: #c9d1d9; font-size: 13px; white-space: pre-wrap; }
    .direct-text { color: #c9d1d9; font-size: 14px; white-space: pre-wrap; padding: 4px 0; }
    </style>
    """

    parsed_parts.append(CSS)

    for raw_bytes in profile.wrap(generator, agent="main", tool_name="web_search"):
        for event in SSETransport.decode(raw_bytes):
            category = classify_event(event)
            label = CATEGORY_LABELS.get(category, category)

            # 左侧
            raw_lines.append(f"[{label}]  event={event.event}  data={event.data[:120]}")

            # 右侧（带折叠）
            if category == "think_start" and not in_think:
                if in_tool:
                    parsed_parts.append('</div></details>\n')
                    in_tool = False
                think_count += 1
                in_think = True
                parsed_parts.append(
                    f'<details class="think-block" open>'
                    f'<summary>💭 思考 #{think_count}</summary>'
                    f'<div class="content">'
                )
            elif category == "think_chunk" and in_think:
                parsed_parts.append(event.data)
            elif category == "think_end" and in_think:
                in_think = False
                parsed_parts.append('</div></details>\n')

            elif category == "tool_start" and not in_tool:
                if in_think:
                    parsed_parts.append('</div></details>\n')
                    in_think = False
                tool_count += 1
                in_tool = True
                parsed_parts.append(
                    f'<details class="tool-block" open>'
                    f'<summary>🔧 工具调用 #{tool_count}</summary>'
                    f'<div class="content">'
                )
            elif category == "tool_chunk" and in_tool:
                parsed_parts.append(event.data)
            elif category == "tool_end" and in_tool:
                in_tool = False
                parsed_parts.append('</div></details>\n')

            elif category == "end":
                if in_think:
                    parsed_parts.append('</div></details>\n')
                    in_think = False
                if in_tool:
                    parsed_parts.append('</div></details>\n')
                    in_tool = False

    # 关闭任何未关闭的块
    if in_think:
        parsed_parts.append('</div></details>\n')
    if in_tool:
        parsed_parts.append('</div></details>\n')

    return "\n".join(raw_lines), "".join(parsed_parts)


# ============================================================
# 4. Streamlit UI
# ============================================================

st.set_page_config(page_title="SSE 流式输出测试", page_icon="📡", layout="wide")

st.title("📡 SSE 流式输出测试平台")
st.markdown(
    "模拟 **Cursor Agent 风格** 会话：长思考 → 工具调用 → 思考分析 → 工具调用 → 最终结论\n\n"
    "左侧 SSE 原始流，右侧 AI 解析文本（可折叠思考/工具块）。"
)

# ---- 控制面板 ----
with st.container(border=True):
    st.subheader("⚙️ 测试配置")
    col1, col2 = st.columns(2)
    with col1:
        marker_style = st.selectbox("信息头格式", options=list(MARKER_PRESETS.keys()), index=0)
    with col2:
        char_speed = st.select_slider(
            "流式速度",
            options=["慢", "中", "快", "极快", "即时"],
            value="快",
        )

    with st.expander("🛠️ 自定义信息头（高级）", expanded=False):
        st.markdown("覆盖预设的信息头，留空则使用预设值。支持 `${var}` 模板语法。")
        cc1, cc2 = st.columns(2)
        with cc1:
            custom_tool_start = st.text_input("Tool 开始标记", placeholder="留空使用预设")
            custom_think_start = st.text_input("Think 开始标记", placeholder="留空使用预设")
            custom_subagent_think_start = st.text_input("SubAgent Think 标记", placeholder="留空使用预设")
        with cc2:
            custom_tool_end = st.text_input("Tool 结束标记", placeholder="留空使用预设")
            custom_tool_error = st.text_input("Tool 错误标记", placeholder="留空使用预设")

    run_col, clear_col = st.columns([1, 4])
    with run_col:
        run_test = st.button("▶️ 运行测试", type="primary", use_container_width=True)
    with clear_col:
        clear_btn = st.button("🗑️ 清空输出", use_container_width=True)

# ---- 会话状态 ----
for key, default in [("full_raw", ""), ("full_parsed", ""), ("char_index", 0), ("is_playing", False)]:
    if key not in st.session_state:
        st.session_state[key] = default

SPEED_MAP = {
    "慢":  (100,  0.05),
    "中":  (200,  0.03),
    "快":  (400,  0.02),
    "极快": (800,  0.01),
    "即时": (999999, 0),
}


def build_custom_overrides() -> dict:
    overrides = {}
    for key, var_name in [
        ("tool_start", "custom_tool_start"), ("tool_end", "custom_tool_end"),
        ("tool_error", "custom_tool_error"), ("think_start", "custom_think_start"),
        ("subagent_think_start", "custom_subagent_think_start"),
    ]:
        val = globals().get(var_name, "")
        if val:
            overrides[key] = val
    return overrides


if clear_btn:
    for k in ("full_raw", "full_parsed", "char_index", "is_playing"):
        st.session_state[k] = "" if k.startswith("full_") else (0 if k == "char_index" else False)
    st.rerun()

if run_test:
    raw_str, parsed_str = collect_full_stream(marker_style, build_custom_overrides())
    st.session_state.full_raw = raw_str
    st.session_state.full_parsed = parsed_str
    st.session_state.char_index = 0
    st.session_state.is_playing = True
    st.rerun()


# ---- 回放区域（st.fragment 隔离，避免整页闪烁）----
@st.fragment
def playback_area():
    """逐字符流式回放，仅在 fragment 内 rerun，不影响页面其他部分。"""
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("📡 左侧：实时 SSE 原始流")
        raw_output = st.empty()

    with right_col:
        st.subheader("🤖 右侧：AI 解析文本（可折叠）")
        parsed_output = st.empty()

    if not st.session_state.is_playing or not st.session_state.full_raw:
        for out in (raw_output, parsed_output):
            out.markdown(
                "<div style='padding:40px;text-align:center;color:#666;'>等待运行...</div>",
                unsafe_allow_html=True,
            )
        return

    full_raw = st.session_state.full_raw
    full_parsed = st.session_state.full_parsed
    total = len(full_raw)
    idx = st.session_state.char_index
    batch, delay = SPEED_MAP.get(char_speed, (300, 0.02))

    if idx < total:
        pct = (idx + 1) / total
        st.progress(pct, text=f"⏳ {idx + 1:,} / {total:,} 字符")

        visible_raw = full_raw[:idx + 1]
        raw_html = (
            "<div style='font-family:monospace;font-size:12px;max-height:58vh;overflow-y:auto;"
            "background:#1e1e1e;color:#d4d4d4;padding:10px;border-radius:8px;white-space:pre-wrap;'>"
            f"{visible_raw}"
            "<span style='color:#ff0;'>▌</span>"
            "</div>"
        )
        raw_output.markdown(raw_html, unsafe_allow_html=True)

        # 右侧按比例映射
        parsed_len = len(full_parsed)
        parsed_idx = int((idx / total) * parsed_len) if total > 0 else 0
        visible_parsed = full_parsed[:parsed_idx + 1]
        parsed_output.markdown(
            f"<div style='max-height:58vh;overflow-y:auto;padding:10px;"
            f"background:#0d1117;border-radius:8px;'>{visible_parsed}</div>",
            unsafe_allow_html=True,
        )

        st.session_state.char_index = min(idx + batch, total)
        time.sleep(delay)
        st.rerun(scope="fragment")

    else:
        st.session_state.is_playing = False
        st.progress(1.0, text=f"✅ 完成！共 {total:,} 字符")

        raw_html = (
            "<div style='font-family:monospace;font-size:12px;max-height:58vh;overflow-y:auto;"
            "background:#1e1e1e;color:#d4d4d4;padding:10px;border-radius:8px;white-space:pre-wrap;'>"
            f"{full_raw}"
            "</div>"
        )
        raw_output.markdown(raw_html, unsafe_allow_html=True)

        parsed_output.markdown(
            f"<div style='max-height:58vh;overflow-y:auto;padding:10px;"
            f"background:#0d1117;border-radius:8px;'>{full_parsed}</div>",
            unsafe_allow_html=True,
        )


# 调用回放 fragment
playback_area()


# ---- 底部 ----
st.divider()
st.caption("提示：右侧面板中思考块和工具调用块支持折叠/展开。调整「流式速度」控制逐字出现的快慢。")

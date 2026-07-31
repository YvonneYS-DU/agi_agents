"""
Flow DSL 解析与执行器 —— agent_studio 前端与 llm_wrapper 之间的契约层。

DSL 约定（version 1.0）:
- nodes: [{id, type: input|llm|output, position, data}]
- edges: [{id, source, target}]

变量规则（与前端 src/dsl/types.ts 保持一致）:
1. input 节点的 data.params 合并为全局变量
2. llm 节点的输出以其 data.name 为变量名，注入到下游 llm 节点
3. prompt 模板中用 {变量名} 引用，变量名必须是合法标识符

本模块只调用 llm_wrapper 的公开接口，不修改 wrapper 本身。
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from pydantic import BaseModel, Field

# 让本模块可以 import 仓库根目录的 llm_wrapper
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from llm_wrapper import Agents  # noqa: E402
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser  # noqa: E402

IDENTIFIER_RE = re.compile(r'^[a-zA-Z_][a-zA-Z0-9_]*$')


# ---------- DSL 模型 ----------


class FlowNode(BaseModel):
    id: str
    type: str
    position: Optional[Dict[str, float]] = None
    data: Dict[str, Any] = Field(default_factory=dict)


class FlowEdge(BaseModel):
    id: str
    source: str
    target: str


class FlowDsl(BaseModel):
    version: str = '1.0'
    name: str = 'untitled'
    nodes: List[FlowNode]
    edges: List[FlowEdge] = Field(default_factory=list)


# ---------- 校验 ----------


def validate_flow(flow: FlowDsl) -> None:
    """执行前校验，出错抛 ValueError，由 API 层转为 400。"""
    names: List[str] = []
    node_ids = {n.id for n in flow.nodes}

    for e in flow.edges:
        if e.source not in node_ids or e.target not in node_ids:
            raise ValueError(f'边 {e.id} 引用了不存在的节点')

    for n in flow.nodes:
        if n.type == 'llm':
            name = n.data.get('name')
            if not name or not IDENTIFIER_RE.match(str(name)):
                raise ValueError(f'llm 节点 {n.id} 的变量名 "{name}" 非法，需为合法标识符')
            names.append(name)
            if not n.data.get('text_prompt'):
                raise ValueError(f'llm 节点 {name} 缺少 text_prompt')

    if len(names) != len(set(names)):
        raise ValueError('llm 节点变量名重复')


# ---------- 模型与解析器工厂 ----------


def _build_model(data: Dict[str, Any]):
    provider = data.get('provider', 'openai')
    model_name = data.get('model')
    temperature = data.get('temperature', 0)
    if not model_name:
        raise ValueError('llm 节点缺少 model 配置')
    # API key 从环境变量读取（OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY），不写入 DSL
    if provider == 'openai':
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_name, temperature=temperature)
    if provider == 'anthropic':
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model_name, temperature=temperature)
    if provider == 'google':
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)
    raise ValueError(f'不支持的 provider: {provider}')


def _build_parser(kind: str):
    if kind == 'json':
        return JsonOutputParser()
    return StrOutputParser()


def _to_text(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _topo_sort_llm_nodes(flow: FlowDsl) -> List[FlowNode]:
    """对 llm 节点按依赖边做拓扑排序，存在环时报错。"""
    llm_ids = {n.id for n in flow.nodes if n.type == 'llm'}
    node_by_id = {n.id: n for n in flow.nodes}
    indegree = {nid: 0 for nid in llm_ids}
    for e in flow.edges:
        if e.source in llm_ids and e.target in llm_ids:
            indegree[e.target] += 1

    queue = [nid for nid, d in indegree.items() if d == 0]
    order: List[FlowNode] = []
    while queue:
        nid = queue.pop(0)
        order.append(node_by_id[nid])
        for e in flow.edges:
            if e.source == nid and e.target in llm_ids:
                indegree[e.target] -= 1
                if indegree[e.target] == 0:
                    queue.append(e.target)

    if len(order) != len(llm_ids):
        raise ValueError('flow 中存在环，无法执行')
    return order


# ---------- 执行 ----------


def run_flow(flow: FlowDsl) -> Dict[str, Any]:
    """执行整个 flow，返回 {node_id: output}。"""
    validate_flow(flow)

    # 1. input 节点参数合并为全局变量
    variables: Dict[str, Any] = {}
    for n in flow.nodes:
        if n.type == 'input':
            variables.update(n.data.get('params') or {})

    node_by_id = {n.id: n for n in flow.nodes}
    outputs: Dict[str, Any] = {}

    # 2. 按拓扑序执行 llm 节点
    for node in _topo_sort_llm_nodes(flow):
        local_vars = dict(variables)
        # 上游 llm 节点的输出以其变量名注入
        for e in flow.edges:
            if e.target != node.id:
                continue
            src = node_by_id.get(e.source)
            if src and src.type == 'llm':
                local_vars[src.data.get('name', src.id)] = _to_text(outputs[src.id])

        # 3. 校验模板变量是否齐全（schema 由 output parser 的 format instructions 填充）
        missing = [
            p
            for p in Agents.extract_prompts_parameters(node.data.get('text_prompt', ''))
            if p not in local_vars and p != 'schema'
        ]
        if missing:
            raise ValueError(
                f"节点 {node.data.get('name', node.id)} 缺少变量: {', '.join(missing)}"
            )

        chain = Agents.chain_create(
            model=_build_model(node.data),
            system_prompt_template=node.data.get('system_prompt') or '',
            text_prompt_template=node.data.get('text_prompt') or '',
            output_parser=_build_parser(node.data.get('output_parser', 'str')),
        )
        outputs[node.id] = Agents.chain_batch_generator(chain, local_vars)

    return outputs


def stream_node(node_data: Dict[str, Any], params: Dict[str, Any]) -> Generator[str, None, None]:
    """单节点流式测试（始终使用文本解析器，便于实时预览）。"""
    chain = Agents.chain_create(
        model=_build_model(node_data),
        system_prompt_template=node_data.get('system_prompt') or '',
        text_prompt_template=node_data.get('text_prompt') or '',
        output_parser=StrOutputParser(),
    )
    yield from Agents.chain_stream_generator(chain, params)

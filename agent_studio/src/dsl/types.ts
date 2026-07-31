/**
 * Flow DSL —— 前端编辑器与 Python 运行时之间的 JSON 契约。
 *
 * 变量规则（两端必须一致）：
 * 1. input 节点的 data.params 合并为全局变量
 * 2. llm 节点的输出以其 data.name 为变量名，注入到下游 llm 节点
 * 3. prompt 模板中用 {变量名} 引用，变量名必须是合法标识符
 */

export interface FlowDsl {
  version: string
  name: string
  nodes: FlowNodeDsl[]
  edges: FlowEdgeDsl[]
}

export interface FlowNodeDsl {
  id: string
  type: 'input' | 'llm' | 'output'
  position: { x: number; y: number }
  data: Record<string, any>
}

export interface FlowEdgeDsl {
  id: string
  source: string
  target: string
}

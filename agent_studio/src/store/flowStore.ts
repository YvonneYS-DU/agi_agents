import { create } from 'zustand'
import {
  applyEdgeChanges,
  applyNodeChanges,
  addEdge,
  type Connection,
  type Edge,
  type EdgeChange,
  type Node,
  type NodeChange,
} from '@xyflow/react'
import type { FlowDsl } from '../dsl/types'
import { runFlow, testNodeStream } from '../api/client'

let counter = 1
const nid = (type: string) => `${type}_${counter++}_${Date.now().toString(36)}`

export interface RunResult {
  output?: string
  error?: string
  streaming?: boolean
}

/** 宽松解析 JSON 文本，失败返回空对象（输入节点用） */
export function safeParseJson(text: string): Record<string, any> {
  try {
    const v = JSON.parse(text || '{}')
    return v && typeof v === 'object' && !Array.isArray(v) ? v : {}
  } catch {
    return {}
  }
}

interface FlowState {
  nodes: Node[]
  edges: Edge[]
  runResults: Record<string, RunResult>
  running: boolean
  status: string
  onNodesChange: (changes: NodeChange[]) => void
  onEdgesChange: (changes: EdgeChange[]) => void
  onConnect: (connection: Connection) => void
  addNode: (type: 'input' | 'llm' | 'output') => void
  updateNodeData: (id: string, patch: Record<string, any>) => void
  toDsl: () => FlowDsl
  loadDsl: (dsl: FlowDsl) => void
  run: () => Promise<void>
  testNode: (id: string) => Promise<void>
}

const defaultData = (type: string): Record<string, any> => {
  if (type === 'input') return { paramsText: '{\n  "question": "什么是机器学习？"\n}' }
  if (type === 'llm')
    return {
      name: `node_${counter}`,
      provider: 'openai',
      model: 'gpt-4o-mini',
      temperature: 0,
      system_prompt: '',
      text_prompt: '',
      output_parser: 'str',
    }
  return {}
}

export const useFlowStore = create<FlowState>((set, get) => ({
  nodes: [],
  edges: [],
  runResults: {},
  running: false,
  status: '',

  onNodesChange: (changes) => set({ nodes: applyNodeChanges(changes, get().nodes) }),
  onEdgesChange: (changes) => set({ edges: applyEdgeChanges(changes, get().edges) }),
  onConnect: (connection) =>
    set({
      edges: addEdge(
        { ...connection, id: `e_${connection.source}_${connection.target}_${Date.now().toString(36)}` },
        get().edges,
      ),
    }),

  addNode: (type) => {
    const n = get().nodes.length
    const node: Node = {
      id: nid(type),
      type,
      position: { x: 80 + (n % 5) * 60, y: 80 + (n % 5) * 40 },
      data: defaultData(type),
    }
    set({ nodes: [...get().nodes, node] })
  },

  updateNodeData: (id, patch) =>
    set({
      nodes: get().nodes.map((n) => (n.id === id ? { ...n, data: { ...n.data, ...patch } } : n)),
    }),

  /** 编辑器状态 → DSL（input 节点的 paramsText 在此解析为 params 对象） */
  toDsl: () => ({
    version: '1.0',
    name: 'untitled flow',
    nodes: get().nodes.map((n) => ({
      id: n.id,
      type: n.type as 'input' | 'llm' | 'output',
      position: { x: n.position.x, y: n.position.y },
      data:
        n.type === 'input'
          ? { params: safeParseJson((n.data as any).paramsText) }
          : { ...n.data },
    })),
    edges: get().edges.map((e) => ({ id: e.id, source: e.source, target: e.target })),
  }),

  /** DSL → 编辑器状态（params 对象转回 paramsText 便于编辑） */
  loadDsl: (dsl) => {
    set({
      nodes: (dsl.nodes || []).map((n) => ({
        id: n.id,
        type: n.type,
        position: n.position || { x: 100, y: 100 },
        data:
          n.type === 'input'
            ? { paramsText: JSON.stringify(n.data?.params ?? {}, null, 2) }
            : { ...n.data },
      })),
      edges: (dsl.edges || []).map((e) => ({ id: e.id, source: e.source, target: e.target })),
      runResults: {},
      status: `已导入「${dsl.name || '未命名流程'}」`,
    })
  },

  run: async () => {
    set({ running: true, status: '运行中…', runResults: {} })
    try {
      const res = await runFlow(get().toDsl())
      const results: Record<string, RunResult> = {}
      for (const [k, v] of Object.entries(res.outputs || {})) {
        results[k] = { output: typeof v === 'string' ? v : JSON.stringify(v, null, 2) }
      }
      set({ runResults: results, status: '运行成功' })
    } catch (e: any) {
      set({ status: `运行失败: ${e.message}` })
    } finally {
      set({ running: false })
    }
  },

  /** 单节点流式测试：合并所有输入节点参数作为变量 */
  testNode: async (id) => {
    const { nodes } = get()
    const node = nodes.find((n) => n.id === id)
    if (!node || node.type !== 'llm') return
    const params: Record<string, any> = {}
    for (const n of nodes) {
      if (n.type === 'input') Object.assign(params, safeParseJson((n.data as any).paramsText))
    }
    set((s) => ({ runResults: { ...s.runResults, [id]: { output: '', streaming: true } } }))
    try {
      await testNodeStream(node.data as Record<string, any>, params, (text) => {
        set((s) => ({
          runResults: {
            ...s.runResults,
            [id]: { output: (s.runResults[id]?.output || '') + text, streaming: true },
          },
        }))
      })
      set((s) => ({
        runResults: { ...s.runResults, [id]: { ...s.runResults[id], streaming: false } },
      }))
    } catch (e: any) {
      set((s) => ({ runResults: { ...s.runResults, [id]: { error: e.message } } }))
    }
  },
}))

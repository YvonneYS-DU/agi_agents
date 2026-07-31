import { Handle, Position, type Node, type NodeProps } from '@xyflow/react'
import { useFlowStore } from '../store/flowStore'

export type LLMFlowNode = Node<{
  name: string
  provider: string
  model: string
  temperature: number
  system_prompt: string
  text_prompt: string
  output_parser: string
}>

const IDENT = /^[a-zA-Z_][a-zA-Z0-9_]*$/

export default function LLMNode({ id, data }: NodeProps<LLMFlowNode>) {
  const updateNodeData = useFlowStore((s) => s.updateNodeData)
  const testNode = useFlowStore((s) => s.testNode)
  const result = useFlowStore((s) => s.runResults[id])
  const set = (k: string, v: any) => updateNodeData(id, { [k]: v })
  const nameValid = IDENT.test(data.name || '')

  return (
    <div className="node llm-node">
      <Handle type="target" position={Position.Left} />
      <div className="node-header">LLM Chain</div>
      <div className="node-body">
        <label>
          变量名（下游可用 {`{${data.name || '...'}}`} 引用输出）
          <input
            className={`nodrag ${nameValid ? '' : 'invalid'}`}
            value={data.name || ''}
            onChange={(e) => set('name', e.target.value)}
          />
        </label>
        <div className="row">
          <label>
            提供商
            <select className="nodrag" value={data.provider} onChange={(e) => set('provider', e.target.value)}>
              <option value="openai">OpenAI</option>
              <option value="anthropic">Anthropic</option>
              <option value="google">Google</option>
            </select>
          </label>
          <label>
            模型
            <input className="nodrag" value={data.model || ''} onChange={(e) => set('model', e.target.value)} />
          </label>
        </div>
        <label>
          温度
          <input
            className="nodrag"
            type="number"
            step="0.1"
            min="0"
            max="2"
            value={data.temperature ?? 0}
            onChange={(e) => set('temperature', Number(e.target.value))}
          />
        </label>
        <label>
          System Prompt
          <textarea
            className="nodrag nowheel"
            rows={2}
            value={data.system_prompt || ''}
            onChange={(e) => set('system_prompt', e.target.value)}
          />
        </label>
        <label>
          Prompt 模板
          <textarea
            className="nodrag nowheel"
            rows={3}
            placeholder="用 {变量名} 引用输入参数或上游输出"
            value={data.text_prompt || ''}
            onChange={(e) => set('text_prompt', e.target.value)}
          />
        </label>
        <label>
          输出解析
          <select
            className="nodrag"
            value={data.output_parser || 'str'}
            onChange={(e) => set('output_parser', e.target.value)}
          >
            <option value="str">文本</option>
            <option value="json">JSON</option>
          </select>
        </label>
        <button className="nodrag test-btn" onClick={() => testNode(id)}>
          测试本节点
        </button>
        {result && (
          <pre className="nodrag nowheel node-output">
            {result.error ? `错误: ${result.error}` : result.output || '…'}
          </pre>
        )}
      </div>
      <Handle type="source" position={Position.Right} />
    </div>
  )
}

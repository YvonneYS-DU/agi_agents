import { Handle, Position, type Node, type NodeProps } from '@xyflow/react'
import { useFlowStore } from '../store/flowStore'

export type InputFlowNode = Node<{ paramsText: string }>

function isValidJson(text: string): boolean {
  try {
    const v = JSON.parse(text || '{}')
    return v && typeof v === 'object' && !Array.isArray(v)
  } catch {
    return false
  }
}

export default function InputNode({ id, data }: NodeProps<InputFlowNode>) {
  const updateNodeData = useFlowStore((s) => s.updateNodeData)
  const text = data.paramsText ?? '{}'
  const valid = isValidJson(text)

  return (
    <div className="node input-node">
      <div className="node-header">输入参数</div>
      <div className="node-body">
        <label>
          参数（JSON，作为全局变量注入）
          <textarea
            className={`nodrag nowheel ${valid ? '' : 'invalid'}`}
            rows={5}
            value={text}
            onChange={(e) => updateNodeData(id, { paramsText: e.target.value })}
          />
        </label>
        {!valid && <span className="json-error">JSON 格式错误</span>}
      </div>
      <Handle type="source" position={Position.Right} />
    </div>
  )
}

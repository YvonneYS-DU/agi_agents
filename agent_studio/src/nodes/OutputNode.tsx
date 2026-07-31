import { Handle, Position, type NodeProps } from '@xyflow/react'
import { useFlowStore } from '../store/flowStore'

/** 输出节点：展示其上游节点在本次运行中的输出 */
export default function OutputNode({ id }: NodeProps) {
  const sourceId = useFlowStore((s) => s.edges.find((e) => e.target === id)?.source)
  const sourceNode = useFlowStore((s) => s.nodes.find((n) => n.id === sourceId))
  const result = useFlowStore((s) => (sourceId ? s.runResults[sourceId] : undefined))

  return (
    <div className="node output-node">
      <Handle type="target" position={Position.Left} />
      <div className="node-header">输出</div>
      <div className="node-body">
        <pre className="nodrag nowheel node-output">
          {!sourceId
            ? '连接一个上游节点以查看输出'
            : result?.error
              ? `错误: ${result.error}`
              : result?.output ??
                `等待运行（来源: ${(sourceNode?.data as any)?.name || sourceId}）`}
        </pre>
      </div>
    </div>
  )
}

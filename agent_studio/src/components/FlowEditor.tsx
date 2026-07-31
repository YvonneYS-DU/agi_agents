import { Background, Controls, ReactFlow } from '@xyflow/react'
import { useFlowStore } from '../store/flowStore'
import LLMNode from '../nodes/LLMNode'
import InputNode from '../nodes/InputNode'
import OutputNode from '../nodes/OutputNode'

const nodeTypes = { llm: LLMNode, input: InputNode, output: OutputNode }

export default function FlowEditor() {
  const nodes = useFlowStore((s) => s.nodes)
  const edges = useFlowStore((s) => s.edges)
  const onNodesChange = useFlowStore((s) => s.onNodesChange)
  const onEdgesChange = useFlowStore((s) => s.onEdgesChange)
  const onConnect = useFlowStore((s) => s.onConnect)

  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      onNodesChange={onNodesChange}
      onEdgesChange={onEdgesChange}
      onConnect={onConnect}
      deleteKeyCode={['Backspace', 'Delete']}
      fitView
    >
      <Background gap={16} />
      <Controls />
    </ReactFlow>
  )
}

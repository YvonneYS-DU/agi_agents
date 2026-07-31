import { ReactFlowProvider } from '@xyflow/react'
import Toolbar from './components/Toolbar'
import FlowEditor from './components/FlowEditor'

export default function App() {
  return (
    <ReactFlowProvider>
      <div className="app">
        <Toolbar />
        <div className="canvas-wrap">
          <FlowEditor />
        </div>
      </div>
    </ReactFlowProvider>
  )
}

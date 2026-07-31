import { useRef } from 'react'
import { useFlowStore } from '../store/flowStore'
import type { FlowDsl } from '../dsl/types'

export default function Toolbar() {
  const addNode = useFlowStore((s) => s.addNode)
  const run = useFlowStore((s) => s.run)
  const running = useFlowStore((s) => s.running)
  const status = useFlowStore((s) => s.status)
  const toDsl = useFlowStore((s) => s.toDsl)
  const loadDsl = useFlowStore((s) => s.loadDsl)
  const fileRef = useRef<HTMLInputElement>(null)

  const exportDsl = () => {
    const dsl = toDsl()
    const blob = new Blob([JSON.stringify(dsl, null, 2)], { type: 'application/json' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = 'flow.json'
    a.click()
    URL.revokeObjectURL(a.href)
  }

  const importDsl = async (file: File) => {
    try {
      loadDsl(JSON.parse(await file.text()) as FlowDsl)
    } catch {
      alert('导入失败：不是合法的 flow JSON 文件')
    }
  }

  return (
    <div className="toolbar">
      <span className="brand">Agent Studio</span>
      <button onClick={() => addNode('input')}>+ 输入</button>
      <button onClick={() => addNode('llm')}>+ LLM</button>
      <button onClick={() => addNode('output')}>+ 输出</button>
      <span className="spacer" />
      <span className="status">{status}</span>
      <button className="primary" disabled={running} onClick={run}>
        {running ? '运行中…' : '▶ 运行'}
      </button>
      <button onClick={exportDsl}>导出 DSL</button>
      <button onClick={() => fileRef.current?.click()}>导入 DSL</button>
      <input
        ref={fileRef}
        type="file"
        accept=".json"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) importDsl(f)
          e.target.value = ''
        }}
      />
    </div>
  )
}

import type { FlowDsl } from '../dsl/types'

async function parseError(resp: Response): Promise<Error> {
  const body = await resp.json().catch(() => ({}))
  return new Error(body.detail || `HTTP ${resp.status}`)
}

/** 运行整个 flow，返回各节点输出 */
export async function runFlow(dsl: FlowDsl): Promise<{ outputs: Record<string, any> }> {
  const resp = await fetch('/api/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(dsl),
  })
  if (!resp.ok) throw await parseError(resp)
  return resp.json()
}

/** 流式测试单个 LLM 节点（SSE），onChunk 逐段回调文本 */
export async function testNodeStream(
  node: Record<string, any>,
  params: Record<string, any>,
  onChunk: (text: string) => void,
): Promise<void> {
  const resp = await fetch('/api/node/test', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ node, params }),
  })
  if (!resp.ok || !resp.body) throw await parseError(resp)

  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const events = buffer.split('\n\n')
    buffer = events.pop() || ''
    for (const evt of events) {
      const line = evt.trim()
      if (!line.startsWith('data:')) continue
      const payload = line.slice(5).trim()
      if (payload === '[DONE]') return
      const parsed = JSON.parse(payload)
      if (parsed.error) throw new Error(parsed.error)
      if (parsed.chunk) onChunk(parsed.chunk)
    }
  }
}

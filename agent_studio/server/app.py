"""
agent_studio API 服务 —— llm_wrapper 的薄 HTTP 包装，不修改 wrapper 本身。

启动方式（在 agent_studio/server 目录下）:
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8000

接口:
- GET  /api/health      健康检查
- POST /api/run         运行整个 flow（body 为 Flow DSL JSON）
- POST /api/node/test   单节点流式测试（SSE），body: {node: <llm节点data>, params: {...}}
"""

import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from dsl_runner import FlowDsl, run_flow, stream_node

app = FastAPI(title='Agent Studio API')

# 开发环境放开跨域（vite dev server 通过 proxy 访问时其实不需要，留着备用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)


@app.get('/api/health')
def health():
    return {'ok': True}


@app.post('/api/run')
def run(flow: FlowDsl):
    try:
        outputs = run_flow(flow)
        return {'ok': True, 'outputs': outputs}
    except ValueError as e:
        return JSONResponse(status_code=400, content={'detail': str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={'detail': str(e)})


class NodeTestRequest(BaseModel):
    node: dict
    params: dict = Field(default_factory=dict)


@app.post('/api/node/test')
def node_test(req: NodeTestRequest):
    def event_stream():
        try:
            for chunk in stream_node(req.node, req.params):
                yield f"data: {json.dumps({'chunk': chunk}, ensure_ascii=False)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
        yield 'data: [DONE]\n\n'

    return StreamingResponse(event_stream(), media_type='text/event-stream')

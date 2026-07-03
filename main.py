"""
FastAPI 入口：启动 Web 服务 + 初始化 RAG 管线

启动方式：
    python main.py
    然后浏览器打开 http://localhost:8000
"""
import sys
import os

# ⚠️ 必须在所有其他 import 之前设置，否则 huggingface_hub/transformers 会直连 huggingface.co
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

# 确保可以 import 项目内模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from indexing.vectorstore import IndexBuilder
from retrieval.retriever import HybridRetriever
from retrieval.reranker import Reranker
from generation.llm import RAGLLM
from generation.rag import RAGPipeline


# ── 全局管线实例（startup 时初始化）──
rag_pipeline: RAGPipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期：启动时加载索引 + 初始化管线"""
    global rag_pipeline
    print("\n[START] doc-qa-assistant starting...\n")

    # 1. Load Chroma index + rebuild BM25
    print("[LOAD] Loading indexes...")
    try:
        indexer = IndexBuilder(
            persist_dir=config.index.chroma_persist_dir,
            collection_name=config.index.collection_name,
            embedding_model=config.embedding.model,
            dashscope_api_key=config.dashscope_api_key,
            dashscope_base_url=config.dashscope_base_url,
        )
        indexer.load()
        print("  [OK] Indexes loaded")
    except Exception as e:
        print(f"  [WARN] Index load failed: {e}")
        print("  [HINT] Run: python -m indexing.build_index")
        indexer = None

    # 2. 初始化检索器
    retriever = HybridRetriever(
        chroma_store=indexer.chroma if indexer else None,
        bm25_retriever=indexer.bm25 if indexer else None,
        vector_weight=config.retrieval.vector_weight,
        fetch_k=config.retrieval.fetch_k,
        mmr_k=config.retrieval.mmr_k,
        mmr_lambda=config.retrieval.mmr_lambda,
    )

    # 3. 初始化重排序器
    reranker = Reranker(use_fp16=True)

    # 4. 初始化 LLM
    llm = RAGLLM(
        api_key=config.deepseek_api_key,
        base_url=config.deepseek_base_url,
        model=config.llm.model,
        temperature=config.llm.temperature,
        max_tokens=config.llm.max_tokens,
    )

    # 5. 组装管线
    rag_pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        llm=llm,
        rerank_top_k=config.retrieval.rerank_top_k,
        tavily_api_key=config.tavily_api_key,
    )

    print("[READY] RAG pipeline ready\n")

    yield  # Server running

    print("\n[STOP] doc-qa-assistant shutting down")


app = FastAPI(title="doc-qa-assistant", lifespan=lifespan)

# 静态文件 + 模板（确保目录存在，避免换环境部署时启动失败）
for _dir in ("static", "templates"):
    if not os.path.isdir(_dir):
        print(f"[WARN] 目录 {_dir}/ 不存在，正在创建...")
        os.makedirs(_dir, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


# ── API 端点 ──

class ChatRequest(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """聊天界面"""
    return templates.TemplateResponse(request=request, name="chat.html")


@app.post("/chat")
async def chat(req: ChatRequest):
    """问答接口"""
    if rag_pipeline is None:
        return JSONResponse(
            {"answer": "RAG 管线未初始化，请先运行 python -m indexing.build_index 构建索引。"},
            status_code=503,
        )

    try:
        result = rag_pipeline.ask(req.question)
        return result
    except Exception as e:
        return JSONResponse(
            {"answer": f"处理请求时出错: {e}", "sources": [], "chunks": []},
            status_code=500,
        )


@app.get("/health")
async def health():
    """健康检查"""
    return {"status": "ok", "pipeline_ready": rag_pipeline is not None}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

"""诊断 CP 低分：打印检索召回的具体内容"""
import sys, os, io
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from config import config
from retrieval.retriever import HybridRetriever
from indexing.vectorstore import IndexBuilder

print("Loading indexes...")
indexer = IndexBuilder(
    persist_dir=config.index.chroma_persist_dir,
    collection_name=config.index.collection_name,
    embedding_model=config.embedding.model,
    dashscope_api_key=config.dashscope_api_key,
    dashscope_base_url=config.dashscope_base_url,
)
indexer.load()

retriever = HybridRetriever(
    chroma_store=indexer.chroma,
    bm25_retriever=indexer.bm25,
    vector_weight=config.retrieval.vector_weight,
    fetch_k=config.retrieval.fetch_k,
    mmr_k=config.retrieval.mmr_k,
    mmr_lambda=config.retrieval.mmr_lambda,
)

# 低分 CP 题
questions = [
    ("Q7", "What parameters does the ChatOpenAI class accept?"),
    ("Q10", "What is the difference between workflows and agents in LangGraph?"),
    ("Q5", "How do I create a custom tool that my agent can use?"),
]

for label, q in questions:
    print(f"\n{'='*70}")
    print(f"[{label}] Q: {q}")
    results = retriever.search(q)
    print(f"  Retrieved {len(results)} chunks (MMR top-k, no reranker):\n")
    for j, doc in enumerate(results):
        src = doc.get("source", "?")
        path = doc.get("heading_path", "?")[:90]
        content_preview = doc["content"][:200].replace("\n", "\\n")
        score = doc.get("score", "N/A")
        print(f"  [{j}] src={src}  score={score}")
        print(f"      path: {path}")
        print(f"      text: {content_preview}...\n")

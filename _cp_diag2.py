"""诊断 2：查具体 chunk 内容是否完整"""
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

# ── Q7: 查 BaseChatOpenAI 源码 chunk 内容 ──
print("=" * 70)
print("Q7: What parameters does the ChatOpenAI class accept?")
print("=" * 70)
# 直接从 Chroma 搜 BaseChatOpenAI 相关 chunk
chroma_results = indexer.chroma.similarity_search(
    "ChatOpenAI class parameters __init__ signature",
    k=5,
)
print("\n--- Chroma 向量搜 'ChatOpenAI parameters __init__' ---")
for i, doc in enumerate(chroma_results):
    print(f"\n[{i}] src={doc.metadata.get('source','?')}  path={doc.metadata.get('heading_path','?')[:100]}")
    print(f"FULL CONTENT:\n{doc.page_content}\n")
    print("-" * 40)

# ── Q5: 查 custom_tool 相关 chunk ──
print("\n" + "=" * 70)
print("Q5: How do I create a custom tool that my agent can use?")
print("=" * 70)
chroma_results2 = indexer.chroma.similarity_search(
    "create a custom tool for langchain agent",
    k=5,
)
print("\n--- Chroma 向量搜 'create custom tool' ---")
for i, doc in enumerate(chroma_results2):
    print(f"\n[{i}] src={doc.metadata.get('source','?')}  path={doc.metadata.get('heading_path','?')[:100]}")
    print(f"FULL CONTENT:\n{doc.page_content}\n")
    print("-" * 40)

# ── Q10: 查 workflows vs agents 相关 ──
print("\n" + "=" * 70)
print("Q10: What is the difference between workflows and agents in LangGraph?")
print("=" * 70)
chroma_results3 = indexer.chroma.similarity_search(
    "workflows vs agents difference comparison",
    k=5,
)
print("\n--- Chroma 向量搜 'workflows vs agents difference' ---")
for i, doc in enumerate(chroma_results3):
    print(f"\n[{i}] src={doc.metadata.get('source','?')}  path={doc.metadata.get('heading_path','?')[:100]}")
    print(f"FULL CONTENT:\n{doc.page_content}\n")
    print("-" * 40)

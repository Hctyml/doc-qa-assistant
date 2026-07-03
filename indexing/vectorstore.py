"""
向量索引层：Chroma（持久化） + BM25（内存态）

两个索引互为补充：
- Chroma: 语义检索，持久化到磁盘，重启不丢
- BM25: 关键词精确匹配（API 名、错误码等），内存态，重启后从 Chroma 重建
"""
import re
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document as LangchainDocument
from typing import Optional, List


def _bm25_tokenize(text: str) -> List[str]:
    """BM25 专用分词器：小写 + 正则提取 + 过滤短 token / 纯数字

    LangChain 默认的 text.split() 在混合中英文/代码场景下完全失效 —
    中文无空格整句一个 token，代码符号粘在词上，BM25 的 TF-IDF 失去区分度。
    这个分词器用正则按字母数字/非ASCII 分组提取，替代默认的空白切分。
    """
    text = text.lower()
    tokens = re.findall(r'[a-z0-9]+|[^\x00-\x7f]+', text)
    tokens = [t for t in tokens if len(t) > 1 and not t.isdigit()]
    return tokens


class IndexBuilder:
    """Chroma + BM25 双索引构建器"""

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "langchain_docs",
        embedding_model: str = "text-embedding-v4",
        dashscope_api_key: str = "",
        dashscope_base_url: str = "",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        # Qwen3-Embedding via DashScope (OpenAI-compatible protocol)
        # text-embedding-v4 defaults to 1024 dims.
        # check_embedding_ctx_length=False: raw text (DashScope rejects tokens)
        # chunk_size=10: DashScope max batch size
        self.embeddings = OpenAIEmbeddings(
            model=embedding_model,
            api_key=dashscope_api_key,
            base_url=dashscope_base_url,
            check_embedding_ctx_length=False,
            chunk_size=10,
        )

        # 惰性初始化
        self._chroma: Optional[Chroma] = None
        self._bm25: Optional[BM25Retriever] = None

    # ── Chroma ──────────────────────────────────────────

    @property
    def chroma(self) -> Chroma:
        """获取或初始化 Chroma 实例"""
        if self._chroma is None:
            self._chroma = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_dir,
            )
        return self._chroma

    def add_to_chroma(self, chunks: list[dict]):
        """将分块写入 Chroma 持久化存储"""
        langchain_docs = []
        for c in chunks:
            doc = LangchainDocument(
                page_content=c["content"],
                metadata={
                    "heading_path": c.get("heading_path", ""),
                    "source": c.get("source", ""),
                    "url": c.get("url", ""),
                    "h1": c.get("h1", ""),
                    "h2": c.get("h2", ""),
                    "h3": c.get("h3", ""),
                    "h4": c.get("h4", ""),
                }
            )
            langchain_docs.append(doc)

        self.chroma.add_documents(langchain_docs)
        print(f"  [OK] Chroma: {len(langchain_docs)} chunks")

    def clear_chroma(self):
        """清空 Chroma 集合（重新索引时用）"""
        self.chroma.delete_collection()
        self._chroma = None
        print("  [CLEAR] Chroma collection cleared")

    # ── BM25 ────────────────────────────────────────────

    @property
    def bm25(self) -> BM25Retriever:
        """获取 BM25 索引（如果没有就报错）"""
        if self._bm25 is None:
            raise RuntimeError("BM25 索引尚未构建，请先调用 build_bm25() 或 build()")
        return self._bm25

    def build_bm25(self, chunks: list[dict]):
        """从 chunks 构建 BM25 内存索引"""
        langchain_docs = [
            LangchainDocument(
                page_content=c["content"],
                metadata={
                    "heading_path": c.get("heading_path", ""),
                    "source": c.get("source", ""),
                    "url": c.get("url", ""),
                }
            )
            for c in chunks
        ]
        self._bm25 = BM25Retriever.from_documents(
            langchain_docs, preprocess_func=_bm25_tokenize)
        self._bm25.k = 25  # BM25 返回数（给混合检索粗筛用）
        print(f"  [OK] BM25 index: {len(langchain_docs)} documents")

    def rebuild_bm25_from_chroma(self):
        """重启时从 Chroma 持久化数据重建 BM25 索引"""
        # 获取 Chroma 中所有文档
        results = self.chroma.get()
        if not results["documents"]:
            print("  [WARN] Chroma empty, skip BM25 rebuild")
            return

        langchain_docs = []
        for i, content in enumerate(results["documents"]):
            meta = (results["metadatas"] or [{}])[i] or {}
            langchain_docs.append(LangchainDocument(page_content=content, metadata=meta))

        self._bm25 = BM25Retriever.from_documents(
            langchain_docs, preprocess_func=_bm25_tokenize)
        self._bm25.k = 25
        print(f"  [OK] BM25 rebuilt from Chroma: {len(langchain_docs)} documents")

    # ── 统一入口 ────────────────────────────────────────

    def build(self, chunks: list[dict], clear_existing: bool = True):
        """统一建索引：Chroma + BM25 一起建
        Args:
            chunks: 分块后的列表
            clear_existing: 是否清空已有索引
        """
        if clear_existing:
            self.clear_chroma()

        self.add_to_chroma(chunks)
        self.build_bm25(chunks)

    def load(self):
        """从已有 Chroma 持久化文件加载 + 重建 BM25"""
        # 触达 Chroma 加载
        _ = self.chroma
        # 重建 BM25
        self.rebuild_bm25_from_chroma()

    @property
    def is_ready(self) -> bool:
        """两个索引是否都就绪"""
        return self._chroma is not None and self._bm25 is not None

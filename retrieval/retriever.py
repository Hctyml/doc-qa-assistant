"""
混合检索 + MMR 多样性排序

三级漏斗：
1. 混合召回：向量检索（语义）+ BM25（关键词）→ 两路各取 fetch_k 个，RRF 融合
2. MMR 多样性：对融合结果做最大边际相关性排序，覆盖不同文档象限
3. 返回 top-k 候选 → 交给 reranker 精排
"""
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document as LangchainDocument
from typing import Tuple


class HybridRetriever:
    """混合检索器：向量（MMR 多样性） + BM25（关键词精确匹配）→ RRF 融合"""

    def __init__(
        self,
        chroma_store: Chroma,
        bm25_retriever: BM25Retriever,
        vector_weight: float = 0.5,
        fetch_k: int = 25,
        mmr_k: int = 15,
        mmr_lambda: float = 0.7,
    ):
        """
        Args:
            chroma_store: Chroma 向量库实例
            bm25_retriever: BM25 索引（已构建）
            vector_weight: 混合检索中向量的权重（0-1），BM25 权重 = 1 - 此值
            fetch_k: 每路粗筛数量
            mmr_k: MMR 多样性排序后保留数量
            mmr_lambda: MMR 相似度 vs 多样性（0=纯多样性，1=纯相似度）
        """
        self.chroma = chroma_store
        self.bm25 = bm25_retriever
        self.vector_weight = vector_weight
        self.fetch_k = fetch_k
        self.mmr_k = mmr_k
        self.mmr_lambda = mmr_lambda

    @staticmethod
    def _matches_filter(metadata: dict, filter_dict: dict) -> bool:
        """检查文档元数据是否匹配 Chroma 风格的过滤条件

        支持两种格式：
        - {"source": "langchain-docs"}  → 等值匹配
        - {"source": {"$in": ["a", "b"]}}  → 属于列表之一
        """
        for key, value in filter_dict.items():
            if key.startswith("$"):
                continue  # 复合操作符（如 $and）暂不支持，交给 Chroma 处理
            doc_val = metadata.get(key, "")
            if isinstance(value, dict) and "$in" in value:
                if doc_val not in value["$in"]:
                    return False
            elif isinstance(value, list):
                if doc_val not in value:
                    return False
            elif doc_val != value:
                return False
        return True

    def search(self, query: str, metadata_filter: dict = None) -> list[dict]:
        """执行混合检索 + MMR 多样性排序
        Args:
            query: 用户问题
            metadata_filter: 可选，Chroma 风格的元数据过滤条件
                例如 {"source": "langchain-source"} 只搜源码 API 文档
                例如 {"source": {"$in": ["langchain-docs", "langchain-source"]}} 多源
        Returns:
            多样化候选列表 [{content, heading_path, source, url, score}]
        """
        # 防御：索引未初始化时不能检索
        if self.chroma is None:
            raise RuntimeError("向量索引未就绪，请先运行 python -m indexing.build_index")
        if self.bm25 is None:
            raise RuntimeError("BM25 索引未就绪，请先运行 python -m indexing.build_index")

        # ── 第 1 级：向量检索 + BM25 各取 fetch_k ──

        # 向量检索（Chroma 原生支持元数据过滤）
        chroma_kwargs = {"k": self.fetch_k}
        if metadata_filter:
            chroma_kwargs["filter"] = metadata_filter
        vector_results = self.chroma.similarity_search_with_relevance_scores(
            query, **chroma_kwargs
        )

        # BM25 关键词检索（不支持原生过滤，后过滤）
        bm25_raw = self.bm25.invoke(query)
        if metadata_filter:
            bm25_results = [
                doc for doc in bm25_raw
                if self._matches_filter(doc.metadata or {}, metadata_filter)
            ]
        else:
            bm25_results = bm25_raw

        # ── 第 2 级：RRF (Reciprocal Rank Fusion) 融合 ──
        fused = self._rrf_fusion(vector_results, bm25_results[:self.fetch_k], k=60)

        # ── 第 3 级：MMR 二次去重（跨象限覆盖）──
        if len(fused) > self.mmr_k:
            fused = self._mmr_rerank(query, fused, self.mmr_k, self.mmr_lambda)

        return fused

    @staticmethod
    def _make_doc_id(doc: LangchainDocument) -> str:
        """生成稳定的文档唯一标识，避免 content[:200] 碰撞导致去重覆盖

        用 URL + heading_path + content hash 组合，即使两段内容前缀相同也能区分。
        """
        url = doc.metadata.get("url", "") if doc.metadata else ""
        heading = doc.metadata.get("heading_path", "") if doc.metadata else ""
        content_hash = hash(doc.page_content)
        return f"{url}|{heading}|{content_hash}"

    def _rrf_fusion(
        self,
        vector_results: list[Tuple[LangchainDocument, float]],
        bm25_results: list[LangchainDocument],
        k: int = 60,
    ) -> list[dict]:
        """Reciprocal Rank Fusion：把两路排序融合，不需要分数对齐"""
        scores = {}  # doc_id → RRF 分数

        # 向量检索排名分
        for rank, (doc, score) in enumerate(vector_results, start=1):
            doc_id = self._make_doc_id(doc)
            scores[doc_id] = scores.get(doc_id, 0) + self.vector_weight / (k + rank)

        # BM25 排名分
        for rank, doc in enumerate(bm25_results, start=1):
            doc_id = self._make_doc_id(doc)
            scores[doc_id] = scores.get(doc_id, 0) + (1 - self.vector_weight) / (k + rank)

        # 合并去重，按 RRF 分数降序
        all_docs = {}
        for doc, _ in vector_results:
            doc_id = self._make_doc_id(doc)
            all_docs[doc_id] = doc
        for doc in bm25_results:
            doc_id = self._make_doc_id(doc)
            all_docs[doc_id] = doc

        merged = []
        for doc_id, rrf_score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
            doc = all_docs.get(doc_id)
            if doc:
                merged.append({
                    "content": doc.page_content,
                    "heading_path": doc.metadata.get("heading_path", "") if doc.metadata else "",
                    "source": doc.metadata.get("source", "") if doc.metadata else "",
                    "url": doc.metadata.get("url", "") if doc.metadata else "",
                    "score": rrf_score,
                })

        return merged

    def _mmr_rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int,
        lambda_mult: float,
    ) -> list[dict]:
        """MMR 多样性排序：已选中块的附近块得分降低，逼检索跳到不同象限

        伪代码逻辑：
        - 第 1 轮：选分数最高的块
        - 第 2+ 轮：对剩余块，计算 = λ × 与query相似度 - (1-λ) × 与已选块最大相似度
        - 选最大者入已选，重复直到选满 top_k

        注：这里的"相似度"用简单的 Jaccard (词重叠) 近似，避免额外模型调用。
        全精度版可以改用嵌入向量余弦相似度。
        """
        if len(candidates) <= top_k:
            return candidates

        selected = []
        remaining = list(candidates)

        while len(selected) < top_k and remaining:
            best_idx = 0
            best_score = float("-inf")

            for i, c in enumerate(remaining):
                # 与 query 的相似度（用 RRF 分数近似）
                relevance = c["score"]

                # 与已选块的最大相似度（用 Jaccard 近似——词重叠度）
                max_similarity = 0.0
                if selected:
                    cand_words = set(c["content"].lower().split())
                    for s in selected:
                        s_words = set(s["content"].lower().split())
                        intersection = cand_words & s_words
                        union = cand_words | s_words
                        if union:
                            sim = len(intersection) / len(union)
                            max_similarity = max(max_similarity, sim)

                mmr_score = lambda_mult * relevance - (1 - lambda_mult) * max_similarity

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            selected.append(remaining.pop(best_idx))

        return selected

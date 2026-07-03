"""
RAG 管线编排：串联检索 → 重排序 → 生成 → 返回

这是 doc-qa-assistant 的核心管线——接收用户问题，输出答案 + 来源。
"""
from retrieval.retriever import HybridRetriever
from retrieval.reranker import Reranker
from retrieval.crag import CRAGEvaluator
from generation.llm import RAGLLM
from generation.prompts import SYSTEM_PROMPT


class RAGPipeline:
    """多模态 RAG 问答管线

    流程：用户提问 → 混合检索 → MMR 多样性 → CRAG 纠正循环 → 重排序 → LLM 生成 → 返回答案+来源
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        llm: RAGLLM,
        rerank_top_k: int = 8,
        enable_crag: bool = True,
        tavily_api_key: str = "",
    ):
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.rerank_top_k = rerank_top_k

        # CRAG 纠正检索（需 Tavily Key，评测时可关闭）
        self.enable_crag = enable_crag and bool(tavily_api_key)
        self.crag = CRAGEvaluator(llm, tavily_api_key) if self.enable_crag else None

        # 确保 reranker 模型已加载（首次调用时）
        self._reranker_ready = False

    def ask(
        self,
        question: str,
        return_full_contexts: bool = False,
        skip_rerank: bool = False,
        metadata_filter: dict = None,
    ) -> dict:
        """一次完整的 RAG 问答
        Args:
            question: 用户问题
            return_full_contexts: 为 True 时返回完整上下文文本
               （用于 RAGAS 评测），默认 False 截断至 300 字符
            skip_rerank: 跳过 BGE-Reranker（评测时用——避免加载 2GB 模型）
            metadata_filter: 可选，元数据过滤条件（透传给 retriever）
               例如 {"source": "langchain-source"} 只搜源码 API 文档
        Returns:
            {answer, sources, chunks}
        """
        # ── 第 1 步：混合检索 + MMR ──
        candidates = self.retriever.search(question, metadata_filter=metadata_filter)

        if not candidates:
            return {
                "answer": "抱歉，在已索引的文档中没有找到相关内容。请确认文档是否已加载。",
                "sources": [],
                "chunks": [],
            }

        # ── 第 1.5 步：CRAG 纠正检索循环 ──
        if self.crag:
            candidates = self._crag_correct(question, candidates, metadata_filter)

        # ── 第 2 步：BGE-Reranker 重排序 ──
        if skip_rerank:
            # 评测模式：跳过 reranker，直接用 RRF 排序结果
            top_chunks = candidates[:self.rerank_top_k]
        else:
            if not self._reranker_ready:
                # 触发惰性加载
                _ = self.reranker.model
                self._reranker_ready = True

            top_chunks = self.reranker.rerank(question, candidates, top_k=self.rerank_top_k)

        # ── 第 3 步：LLM 生成答案 ──
        answer, sources = self.llm.generate_with_rag(
            system_prompt=SYSTEM_PROMPT,
            user_question=question,
            retrieved_chunks=top_chunks,
        )

        return {
            "answer": answer,
            "sources": sources,
            "chunks": [
                {
                    "content": c["content"] if return_full_contexts else c["content"][:300],
                    "heading_path": c.get("heading_path", ""),
                    "source": c.get("source", ""),
                    "score": c.get("score", 0),
                }
                for c in top_chunks
            ],
        }

    # ── CRAG 纠正检索 ─────────────────────────────────

    def _crag_correct(
        self,
        question: str,
        candidates: list[dict],
        metadata_filter: dict = None,
    ) -> list[dict]:
        """CRAG 纠正循环：评估 → 改写 → 重搜 / web 兜底

        最多 2 轮。第 2 轮后无论评分如何都强制退出。
        """
        MAX_ROUNDS = 2

        for round_num in range(1, MAX_ROUNDS + 1):
            # 评估当前候选质量
            eval_result = self.crag.evaluate_chunks(question, candidates)

            if eval_result["verdict"] == "good":
                break  # 质量过关，直接进入 Rerank

            # ── 纠正动作 ──
            if eval_result["verdict"] == "ambiguous":
                # 改写查询 → 本地再搜 → 合并
                rewritten = self.crag.rewrite_query(question, candidates[:5])
                if rewritten and rewritten != question:
                    more = self.retriever.search(rewritten, metadata_filter=metadata_filter)
                    candidates = self._merge_candidates(candidates, more)

            else:  # bad
                # 方案 A：web search 兜底
                web_chunks = self.crag.search_web(question)
                if web_chunks:
                    candidates = self._merge_candidates(candidates, web_chunks)

                # 方案 B：同时放宽元数据过滤，扩大本地搜索范围
                if metadata_filter:
                    more = self.retriever.search(question, metadata_filter=None)
                    candidates = self._merge_candidates(candidates, more)

        return candidates

    @staticmethod
    def _merge_candidates(
        original: list[dict],
        incoming: list[dict],
    ) -> list[dict]:
        """合并两批候选，按内容去重（前 120 字符），保留高分

        合并后按分数降序排列。
        """
        seen = set()
        merged = []

        for c in original + incoming:
            # 用内容前 120 字符做去重 key
            key = c.get("content", "")[:120].strip().lower()
            if key and key not in seen:
                seen.add(key)
                merged.append(c)
            elif not key:
                # 空内容也保留（不至于丢失信息）
                merged.append(c)

        merged.sort(key=lambda x: x.get("score", 0), reverse=True)
        return merged

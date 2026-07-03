"""
BGE-Reranker 重排序：对混合检索 + MMR 后的候选做精细语义匹配

BGE-Reranker-v2-m3 (BAAI 智源)：Cross-encoder 架构，逐对计算 query × doc 语义深度匹配
比向量检索的余弦相似度更精准——因为它不是分别嵌入再比，而是把 query 和 doc 拼一起过模型
"""
import os
from typing import Optional


class Reranker:
    """BGE-Reranker 封装（国内自动走 hf-mirror 镜像）"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        use_fp16: bool = True,
    ):
        """
        Args:
            model_name: HuggingFace 模型名
            use_fp16: 是否用半精度（节省显存/内存，速度更快）
        """
        self.model_name = model_name
        self.use_fp16 = use_fp16
        self._model = None

    @property
    def model(self):
        """惰性加载模型（首次调用时才下载，国内走 hf-mirror.com）"""
        if self._model is None:
            # 国内直连 HuggingFace 会被墙，走镜像
            if "HF_ENDPOINT" not in os.environ:
                os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            from FlagEmbedding import FlagReranker
            self._model = FlagReranker(
                self.model_name,
                use_fp16=self.use_fp16,
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 8,
    ) -> list[dict]:
        """重排序
        Args:
            query: 用户问题
            candidates: 候选块列表 [{content, heading_path, source, url, score}]
            top_k: 返回前几块
        Returns:
            精排后的块列表（score 替换为 rerank 分数）
        """
        if not candidates:
            return []

        # 构建 (query, doc) 对
        pairs = [[query, c["content"]] for c in candidates]

        # 批量打分
        scores = self.model.compute_score(pairs, normalize=True)

        # 分数是 float 或 list[float]
        if not isinstance(scores, list):
            scores = [scores]

        # 给每个候选赋新分数，按分降序
        for i, c in enumerate(candidates):
            c["score"] = scores[i] if i < len(scores) else 0.0

        ranked = sorted(candidates, key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

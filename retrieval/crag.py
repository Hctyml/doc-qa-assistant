"""
CRAG（Corrective Retrieval Augmented Generation）纠正式检索

在检索和生成之间插入评估-纠正循环：
1. 评估检索结果质量（DeepSeek 打分 1-5）
2. 根据分数触发不同纠正动作：
   - ≥ 3.5：直接通过
   - 2~3.5：LLM 改写查询 → 本地再搜 → 合并
   - < 2：LLM 改写查询 → Tavily web search 兜底
3. 最多 2 轮，之后强制进入生成
"""
import json
from tavily import TavilyClient


class CRAGEvaluator:
    """纠正式检索评估器"""

    def __init__(self, llm, tavily_api_key: str = ""):
        """
        Args:
            llm: RAGLLM 实例（用于评估和查询改写）
            tavily_api_key: Tavily API Key（用于 web search 兜底）
        """
        self.llm = llm
        self.tavily = TavilyClient(api_key=tavily_api_key) if tavily_api_key else None

    # ── 公开接口 ──────────────────────────────────────

    def evaluate_chunks(self, question: str, chunks: list[dict]) -> dict:
        """评估检索结果的整体质量

        Args:
            question: 用户问题
            chunks: 检索到的候选块列表（取前 15 个评估）

        Returns:
            {"avg_score": float, "verdict": "good"|"ambiguous"|"bad",
             "per_chunk": [{"index": int, "score": int, "reason": str}]}
        """
        if not chunks:
            return {"avg_score": 0.0, "verdict": "bad", "per_chunk": []}

        # 只评估前 15 个，省 token
        eval_chunks = chunks[:15]
        chunks_text = self._chunks_to_text(eval_chunks)

        prompt = CRAG_EVAL_PROMPT.format(
            question=question,
            chunks_text=chunks_text,
        )

        try:
            response = self.llm.generate([
                {"role": "user", "content": prompt}
            ])
            result = self._parse_eval_response(response, len(eval_chunks))

        except Exception:
            # 评估失败 → 安全兜底：当成 good，不触发纠正
            return {"avg_score": 5.0, "verdict": "good", "per_chunk": []}

        return result

    def rewrite_query(self, question: str, bad_chunks: list[dict]) -> str:
        """改写查询以获得更好的检索结果

        Args:
            question: 原始用户问题
            bad_chunks: 低质量检索结果（取前 5 个做参考）

        Returns:
            改写后的查询文本
        """
        # 提取低分 chunk 的标题路径作为参考
        low_quality_summary = "\n".join([
            f"- {c.get('heading_path', '未知章节')}"
            for c in bad_chunks[:5]
        ]) if bad_chunks else "（无参考信息）"

        prompt = CRAG_REWRITE_PROMPT.format(
            question=question,
            low_quality_summary=low_quality_summary,
        )

        try:
            rewritten = self.llm.generate([
                {"role": "user", "content": prompt}
            ])
            if rewritten.strip():
                return rewritten.strip()
        except Exception:
            pass

        # 改写失败 → 返回原问题
        return question

    def search_web(self, query: str, num_results: int = 5) -> list[dict]:
        """Tavily web search 兜底，结果转成 chunk 格式

        Args:
            query: 搜索查询
            num_results: 返回结果数

        Returns:
            chunk 格式列表 [{content, heading_path, source, url, score}]
        """
        if not self.tavily:
            return []

        try:
            response = self.tavily.search(query=query, max_results=num_results)
            results = response.get("results", [])
            return self._web_results_to_chunks(results)
        except Exception:
            return []

    # ── 内部方法 ──────────────────────────────────────

    @staticmethod
    def _chunks_to_text(chunks: list[dict], max_content: int = 200) -> str:
        """把 chunk 列表格式化成评估 prompt 用的文本"""
        parts = []
        for i, c in enumerate(chunks, 1):
            content = c.get("content", "")[:max_content]
            heading = c.get("heading_path", "") or "无标题"
            source = c.get("source", "") or "未知来源"
            parts.append(
                f"[片段 {i}] 来源: {source} | {heading}\n"
                f"内容: {content}\n"
            )
        return "\n".join(parts)

    @staticmethod
    def _web_results_to_chunks(results: list[dict]) -> list[dict]:
        """把 Tavily 搜索结果转成 chunk 格式"""
        chunks = []
        for r in results:
            chunks.append({
                "content": r.get("content", ""),
                "heading_path": r.get("title", "Web Search"),
                "source": "web-search",
                "url": r.get("url", ""),
                "score": 1.0,  # web 结果无 RRF 分数，给基准分
            })
        return chunks

    @staticmethod
    def _parse_eval_response(response: str, expected_count: int) -> dict:
        """解析评估 LLM 的 JSON 响应

        Args:
            response: LLM 返回的文本
            expected_count: 期望评估的 chunk 数量

        Returns:
            {"avg_score": float, "verdict": str, "per_chunk": list}
        """
        # 清理可能的 markdown 代码块包裹
        text = response.strip()
        if text.startswith("```"):
            # 去掉 ```json 和结尾 ```
            text = text.split("\n", 1)[-1] if "\n" in text else text[3:]
            if text.endswith("```"):
                text = text[:-3]

        data = json.loads(text)
        scores = data.get("scores", [])

        # 如果部分 chunk 没被评估（LLM 漏了），补默认分
        evaluated_indices = {s.get("index", 0) for s in scores}
        for i in range(1, expected_count + 1):
            if i not in evaluated_indices:
                scores.append({"index": i, "score": 3, "reason": "未评估，默认中等"})

        vals = [s["score"] for s in scores]
        avg = sum(vals) / len(vals) if vals else 0.0

        # 判断 verdict
        if avg >= 3.5:
            verdict = "good"
        elif avg >= 2.0:
            verdict = "ambiguous"
        else:
            verdict = "bad"

        return {
            "avg_score": avg,
            "verdict": verdict,
            "per_chunk": scores,
        }


# ── Prompt 常量（从 generation.prompts 搬过来避免循环引用）──

CRAG_EVAL_PROMPT = """你是一个检索质量评估器。给定用户问题和检索到的文档片段，给每个片段的相关性打分（1-5 分）。

## 打分标准
- 5：直接回答问题，包含关键信息
- 4：高度相关，提供有用背景
- 3：部分相关，涉及主题但不是核心
- 2：勉强相关，只有个别词匹配
- 1：完全不相关

## 输出格式
返回 JSON（不要其他文字）：
{{"scores": [{{"index": 1, "score": 4, "reason": "包含创建Tool的完整步骤"}}, ...], "overall": 3.2}}

## 用户问题
{question}

## 检索到的片段
{chunks_text}
"""

CRAG_REWRITE_PROMPT = """你是一个查询改写器。当前检索结果质量不高，需要改写用户问题以获得更好的检索效果。

## 改写规则
1. 保留原问题的核心意图
2. 用更具体的术语替代模糊表达
3. 可以拆成 2-3 个关键词组合（用空格分隔）
4. 如果原问题是英文，改写也用英文；中文则保持中文

## 用户原问题
{question}

## 低质量检索结果（供参考——这些没找到好答案，改写时换不同角度）
{low_quality_summary}

## 输出
只输出改写后的查询文本，不要加任何解释。"""

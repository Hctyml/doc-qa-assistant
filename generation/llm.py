"""
LLM 调用封装：DeepSeek V4 Pro（OpenAI 协议）

简化版——RAG 场景不需要流式 + tool call 累积（线性管线，非 Agent 循环）。
"""
from openai import OpenAI


class RAGLLM:
    """RAG 场景专用 LLM 调用"""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        temperature: float = 0.3,
        max_tokens: int = 2000,
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, messages: list[dict]) -> str:
        """调用 LLM 生成回答
        Args:
            messages: OpenAI 格式的 messages 列表
        Returns:
            模型回复文本
        Raises:
            RuntimeError: API 调用失败时
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""

    def generate_with_rag(
        self,
        system_prompt: str,
        user_question: str,
        retrieved_chunks: list[dict],
    ) -> tuple[str, list[dict]]:
        """RAG 管线专用：拼 Prompt + 检索块 → 生成答案 + 来源列表
        Args:
            system_prompt: 系统提示词（含 Few-shot 示例）
            user_question: 用户问题
            retrieved_chunks: 重排序后的 top-8 块
        Returns:
            (answer, sources) — 回答文本 + 引用的来源列表
        """
        # 组装检索上下文
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            source_label = {
                "langchain-docs": "📖 LangChain 官方文档",
                "github-issue": "💬 GitHub Issue",
                "notebook": "📓 Jupyter Notebook",
                "upload": "📎 上传文件",
            }.get(chunk.get("source", ""), "📄 文档")

            heading = chunk.get("heading_path", "")
            hdr = f"{source_label} | {heading}" if heading else source_label

            context_parts.append(f"[片段 {i}] {hdr}\n{chunk['content']}")

        context_text = "\n\n---\n\n".join(context_parts)

        # 拼 messages
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"""用户问题：{user_question}

检索到的相关文档片段：
---
{context_text}
---

请基于以上文档片段回答用户问题。""" },
        ]

        answer = self.generate(messages)

        # 构建来源列表
        sources = []
        seen = set()
        for chunk in retrieved_chunks:
            key = chunk.get("heading_path", "") + chunk.get("source", "")
            if key not in seen:
                seen.add(key)
                sources.append({
                    "heading_path": chunk.get("heading_path", ""),
                    "source": chunk.get("source", ""),
                    "url": chunk.get("url", ""),
                })

        return answer, sources

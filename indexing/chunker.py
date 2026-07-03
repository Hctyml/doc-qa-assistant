"""
智能分块：Markdown 标题感知 → 超限按句子边界切 → 滑动窗口重叠

三层保护（自实现，无 LangChain text_splitters 依赖）：
1. 标题感知切分：按 #/##/###/#### 切 sections，保留标题路径
2. 句子边界切分：超长 section 按句号→换行→分号→逗号→空格优先级递归切
3. 滑动窗口重叠：相邻块共享 ~15% 内容，重叠区回退到完整句子起点

设计决策：不用 LangChain 的 MarkdownHeaderTextSplitter / RecursiveCharacterTextSplitter，
因为自实现的逻辑更透明（面试可解释），且避免了 Windows 上的 C 扩展 DLL 兼容问题。
"""
import re
from typing import Optional


class DocumentChunker:
    """LangChain 文档智能分块器"""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 75,
        separators: Optional[list[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]

    # ── 第 1 层：标题感知切分 ───────────────────────────

    def _split_by_headings(self, text: str) -> list[dict]:
        """按 # 标题层级切分，保留每一段的标题路径和层级"""
        # 匹配行首的 # 标题
        heading_pattern = re.compile(r'^(#{1,4})\s+(.+)$', re.MULTILINE)

        # 找到所有标题位置
        matches = list(heading_pattern.finditer(text))

        if not matches:
            # 没有标题，整篇文档作为一个 section
            return [{"content": text.strip(), "h1": "", "h2": "", "h3": "", "h4": ""}]

        sections = []

        for i, match in enumerate(matches):
            level = len(match.group(1))  # # 的数量
            heading_text = match.group(2).strip()

            # 确定内容范围：从本标题到下一个标题（或文档末尾）
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            content = text[start:end].strip()

            # 构建标题元数据
            headers = {"h1": "", "h2": "", "h3": "", "h4": ""}
            headers[f"h{level}"] = heading_text

            # 继承上一个 section 的上级标题
            if i > 0:
                prev = sections[i - 1]
                for lvl in range(1, level):  # 只继承比自己层级高的标题
                    h_key = f"h{lvl}"
                    if h_key in prev and prev[h_key]:
                        headers[h_key] = prev[h_key]

            sections.append({
                "content": content,
                **headers,
            })

        return sections

    # ── 第 2 层：句子边界切分 ──────────────────────────

    def _split_by_sentences(self, text: str) -> list[str]:
        """按分隔符优先级切文本，保证切在完整句子边界上（迭代版，避免长文本递归溢出）"""
        if not text.strip():
            return []

        result = []
        stack = [text]

        while stack:
            segment = stack.pop()

            if self._approx_token_count(segment) <= self.chunk_size:
                result.append(segment)
                continue

            # Try to find a split point with the best separator
            split_done = False
            for sep in self.separators:
                if not sep:
                    # Char-level fallback for very stubborn segments
                    for chunk in reversed(self._split_by_chars(segment)):
                        stack.append(chunk)
                    split_done = True
                    break

                # Search in latter half of text first (avoid too-short chunks)
                search_start = max(0, len(segment) * 3 // 5)
                pos = segment.find(sep, search_start)

                if pos == -1:
                    # Try first half too
                    pos = segment.find(sep, len(segment) // 3)

                if pos != -1 and pos > 0:
                    split_point = pos + len(sep)
                    left = segment[:split_point]
                    right = segment[split_point:]

                    if not left.strip() or not right.strip():
                        # Degenerate split, try next separator
                        continue

                    # Push right first so left gets processed first (maintains order)
                    stack.append(right)
                    stack.append(left)
                    split_done = True
                    break

            if not split_done:
                # No separator worked, force char split
                for chunk in reversed(self._split_by_chars(segment)):
                    stack.append(chunk)

        return result

    def _split_by_chars(self, text: str) -> list[str]:
        """最后的兜底方案：按 chunk_size 字符数强制切（保证不丢内容）"""
        if not text.strip():
            return []

        # 按大约 chunk_size 的字符数切（粗略估算：英文 1 token ≈ 0.75 词 ≈ 4 字符）
        char_limit = self.chunk_size * 4

        if len(text) <= char_limit:
            return [text]

        chunks = []
        for i in range(0, len(text), char_limit - self.chunk_overlap * 4):
            chunk = text[i:i + char_limit]
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    # ── 第 3 层：滑动窗口重叠 ──────────────────────────

    def _add_overlap(self, chunks: list[str]) -> list[str]:
        """给相邻块之间加重叠：上一块的尾部加到下一块头部

        智能重叠：回退到上一个完整句子起点，保证不断句。
        """
        if len(chunks) <= 1:
            return chunks

        result = [chunks[0]]

        for i in range(1, len(chunks)):
            prev = result[-1]
            current = chunks[i]

            # 从上一块的尾部取 overlap 长度的内容
            overlap_text = prev[-self.chunk_overlap * 4:]  # 字符数近似

            # 智能回退：找到 overlap_text 中第一个完整句子的起点
            for sep in [". ", "? ", "! ", "\n"]:
                idx = overlap_text.find(sep)
                if idx > 0:
                    overlap_text = overlap_text[idx + len(sep):]
                    break

            if overlap_text.strip():
                # 检查当前块是否已经包含这段内容（避免重复）
                if not current.strip().startswith(overlap_text.strip()[:20]):
                    result.append(overlap_text + current)
                else:
                    result.append(current)
            else:
                result.append(current)

        return result

    # ── 公开接口 ──────────────────────────────────────

    def chunk(self, text: str) -> list[dict]:
        """完整分块流程"""
        # 第 1 层：标题感知切分
        sections = self._split_by_headings(text)

        final_chunks = []
        for section in sections:
            heading_path = self._build_heading_path(section)

            # 第 2 层：句子边界切分
            sub_texts = self._split_by_sentences(section["content"])

            # 第 3 层：滑动窗口重叠
            overlapped = self._add_overlap(sub_texts)

            for i, sub in enumerate(overlapped):
                chunk = {
                    "content": sub.strip(),
                    "heading_path": heading_path,
                    "h1": section.get("h1", ""),
                    "h2": section.get("h2", ""),
                    "h3": section.get("h3", ""),
                    "h4": section.get("h4", ""),
                    "chunk_index": i,
                }
                final_chunks.append(chunk)

        return final_chunks

    def chunk_documents(self, docs: list) -> list[dict]:
        """批量分块"""
        all_chunks = []
        for doc in docs:
            chunks = self.chunk(doc.content)
            for c in chunks:
                if doc.heading_path and not c["heading_path"]:
                    c["heading_path"] = doc.heading_path
                c["source"] = doc.source
                c["url"] = doc.url
                c["doc_id"] = f"{doc.source}-{hash(doc.url or doc.content[:50])}"
            all_chunks.extend(chunks)
        return all_chunks

    # ── 工具方法 ──────────────────────────────────────

    @staticmethod
    def _build_heading_path(section: dict) -> str:
        """从 h1-h4 构建标题路径，如 "How-to Guides > Custom Tools > Subclass" """
        parts = []
        for level in ["h1", "h2", "h3", "h4"]:
            val = section.get(level, "")
            if val:
                parts.append(val)
        return " > ".join(parts) if parts else ""

    @staticmethod
    def _approx_token_count(text: str) -> int:
        """粗略估算 token 数：英文 ~4 字符=1 token，中文 ~1 字=1 token"""
        # 统计 CJK 字符数
        cjk = sum(1 for c in text if '一' <= c <= '鿿' or '㐀' <= c <= '䶿')
        # 非 CJK 部分按空格分词
        non_cjk = text
        for c in text:
            if '一' <= c <= '鿿' or '㐀' <= c <= '䶿':
                non_cjk = non_cjk.replace(c, ' ')
        words = len(non_cjk.split())
        # CJK 1 字 ≈ 1.5 token，英文 1 词 ≈ 1.3 token
        return int(cjk * 1.5 + words * 1.3)

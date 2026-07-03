"""
doc-qa-assistant 统一业务参数配置
和 .env 的职责区分：这里放可公开、可调参的业务配置，密钥放 .env。
"""
from dataclasses import dataclass, field
from dotenv import load_dotenv
import os

load_dotenv()


@dataclass
class ChunkConfig:
    """分块参数"""
    chunk_size: int = 500           # 每块 token 上限
    chunk_overlap: int = 75         # 滑动窗口重叠（~15%）
    separators: list = field(default_factory=lambda: [
        "\n\n", "\n", ". ", "? ", "! ", " ", ""
    ])                              # 分隔符优先级：句号 > 换行 > 空格


@dataclass
class EmbeddingConfig:
    """嵌入模型参数"""
    provider: str = "dashscope"     # 阿里百炼（兼容 OpenAI 协议）
    model: str = "text-embedding-v4"  # Qwen3-Embedding, 默认 1024 维（MRL 支持 64-2048）


@dataclass
class RetrievalConfig:
    """检索参数"""
    vector_weight: float = 0.75     # 混合检索：向量权重（BM25 权重 = 1 - 此值）
    fetch_k: int = 25               # 混合召回粗筛数量
    mmr_k: int = 8                  # MMR 多样性排序后保留数
    mmr_lambda: float = 0.7         # MMR 相似度 vs 多样性平衡（0=纯多样性，1=纯相似度）
    rerank_top_k: int = 4           # 重排序后送入生成的块数


@dataclass
class LLMConfig:
    """生成模型参数"""
    provider: str = "deepseek"
    model: str = "deepseek-chat"    # DeepSeek V4 Flash（非 thinking 模式）
    temperature: float = 0.3        # RAG 场景偏保守，减少幻觉
    max_tokens: int = 2000


@dataclass
class IndexConfig:
    """离线索引配置"""
    chroma_persist_dir: str = "./chroma_db"
    collection_name: str = "langchain_docs"


@dataclass
class Config:
    """统一配置入口"""
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    index: IndexConfig = field(default_factory=IndexConfig)

    # API Keys（从 .env 读取）
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    dashscope_api_key: str = os.getenv("DASHSCOPE_API_KEY", "")
    dashscope_base_url: str = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    github_token: str = os.getenv("GITHUB_TOKEN", "")
    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")


# 全局单例
config = Config()

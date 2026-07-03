# 面向开源项目文档的多模态 RAG 问答系统

针对开源项目文档分散、官方与社区信息不一致的痛点，设计多源 RAG 问答系统。覆盖 LangChain 官方文档、源码 API、GitHub Issues、Jupyter Notebook 四种来源，四级检索管线（混合检索 → MMR 多样性 → CRAG 纠正 → 重排序），回答带来源标注并以消融实验量化各模块收益。

**技术栈**：Python · LangChain · Chroma · BM25 · RRF · MMR · CRAG · RAGAS · FastAPI · DeepSeek · DashScope Embedding

## 架构

```
用户提问 → 混合检索(向量+BM25) → MMR多样性 → CRAG纠正循环
→ RRF融合 → LLM生成 → 返回答案+来源
```

## 快速启动

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入你的 API Key
```

需要申请：
- **DeepSeek API Key** → https://platform.deepseek.com （用于 LLM 生成）
- **阿里百炼 DashScope API Key** → https://dashscope.aliyun.com （用于文本嵌入）

### 3. 构建离线索引

```bash
python -m indexing.build_index
```

首次运行会抓取 LangChain 文档并构建 Chroma + BM25 双索引，需要几分钟。

### 4. 启动服务

```bash
python main.py
# → 浏览器打开 http://localhost:8000
```

## 项目结构

```
doc-qa-assistant/
├── main.py                  ← FastAPI 入口 + /chat /health 端点
├── config.py                ← 业务参数配置
├── .env.example             ← API Key 模板
│
├── indexing/                ← 离线索引
│   ├── loader.py            ← 内容抓取（llms.txt + GitHub API + nbconvert）
│   ├── chunker.py           ← 标题感知分块 + 滑动窗口重叠
│   ├── vectorstore.py       ← Chroma 向量库 + BM25 关键词索引
│   └── build_index.py       ← 编排入口
│
├── retrieval/               ← 在线检索
│   ├── retriever.py         ← HybridRetriever：向量+BM25 → MMR 多样性
│   ├── crag.py              ← CRAG 纠正检索（LLM 评分→改写→web 兜底）
│   └── reranker.py          ← BGE-Reranker（已弃用，保留供实验对比）
│
├── generation/              ← 生成
│   ├── llm.py               ← DeepSeek V4 Pro（OpenAI 协议）
│   ├── prompts.py           ← 系统 Prompt + Few-shot 示例
│   └── rag.py               ← RAGPipeline 编排
│
└── evaluation/              ← RAGAS 评测
    ├── evaluate.py           ← CLI 入口
    ├── evaluator.py          ← RAGEvaluator：Faithfulness / Relevancy / Precision
    └── test_questions.py     ← 20 道黄金测试题（Diataxis 四象限）
```

## 关键设计

- **混合检索 + RRF 融合**：向量检索（语义匹配）+ BM25（关键词匹配）双路召回，RRF 互补短板
- **CRAG 纠正检索**：LLM 对检索结果打 1-5 分，差则改写查询重搜或 web 兜底，最多 2 轮
- **Prompt 约束**：每个事实声明必须有 chunk 出处，缺失则明确告知"文档未覆盖"，Faithfulness 从 0.72 提升至 0.84

## RAGAS 评测

```bash
python -m evaluation.evaluate
```

| 指标 | 分数 |
|---|:---:|
| Faithfulness | 0.84 |
| Answer Relevancy | 0.92 |
| Context Precision | 0.68 |

消融实验：CRAG 开启 → Faith +6pp, Relev +19pp, Prec +23pp。

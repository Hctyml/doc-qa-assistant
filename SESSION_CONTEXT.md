# doc-qa-assistant 项目收尾上下文

## 项目状态

评测阶段已完结。核心数据：

| 指标 | 分数 |
|---|:---:|
| Faithfulness | 0.84 |
| Answer Relevancy | 0.92 |
| Context Precision | 0.68 |

## 本轮对话完成的事

1. **CRAG 纠正检索** — [retrieval/crag.py](retrieval/crag.py) + [generation/rag.py](generation/rag.py#L69-L145)。LLM 给检索结果打 1-5 分，好则放行，模糊则改写查询重搜，差则 web 兜底。最多两轮。

2. **asyncio 并发重构** — [evaluation/evaluator.py](evaluation/evaluator.py)。ThreadPoolExecutor + asyncio.run() → 纯 asyncio.gather + Semaphore(3)。20 题从 30 分钟压到 2 分钟。

3. **20 道黄金测试题** — [evaluation/test_questions.py](evaluation/test_questions.py)。Diataxis 四象限各 5 道，18 题无 source_filter（模拟真实用户）。

4. **Prompt 约束** — [generation/prompts.py](generation/prompts.py#L25)。"chunk 没说的就不许说"，Faith 0.72 → 0.84。

5. **消融实验** — CRAG 开关对照：Faith +6pp，Relev +19pp，Prec +23pp。Prompt 约束：Faith +12pp。

6. **BGE-Reranker 弃用** — 测了，在 MMR+CRAG 架构下无增益（0.841 vs 0.833），耗时 ×5。不纳入最终管线。

## 简历表述（最终版）

面向开源项目文档的多模态 RAG 问答系统。离线索引层（四源抓取 → 标题感知分块 → Chroma + BM25 双索引）→ 三级检索管线（混合检索 + RRF + MMR + CRAG）→ 生成层（Prompt 约束 + 来源标注）。RAGAS 评测体系 + 消融实验量化各模块贡献。Faith 0.84，Relev 0.92。

## 项目文件结构

```
doc-qa-assistant/
├── main.py                     ← FastAPI 入口
├── config.py                   ← 参数集中管理
├── .env                        ← API Key
├── eval_report.json            ← 最新 20 题评测结果
├── chroma_db/                  ← Chroma 持久化
│
├── indexing/                   ← 离线索引层
│   ├── loader.py               ← 四源内容抓取
│   ├── chunker.py              ← 标题感知分块
│   ├── vectorstore.py          ← Chroma + BM25
│   └── build_index.py          ← 编排入口
│
├── retrieval/                  ← 在线检索层
│   ├── retriever.py            ← 混合检索 + MMR
│   ├── crag.py                 ← CRAG 纠正检索
│   └── reranker.py             ← BGE-Reranker（已弃用）
│
├── generation/                 ← 生成层
│   ├── llm.py                  ← DeepSeek 调用
│   ├── prompts.py              ← System Prompt + Few-shot
│   └── rag.py                  ← RAG 管线编排
│
└── evaluation/                 ← 评测模块
    ├── evaluate.py             ← CLI 入口
    ├── evaluator.py            ← RAGAS 评测核心
    └── test_questions.py       ← 20 道黄金测试题
```

## 下一个项目

用户要做完整记忆系统的业务 Agent（简历项目 2）。现有参考：job-agent/ 的 FC agent 框架、Agent learning/ 的教程练习。

## 用户背景

- 大三国际商务专业，非科班，Python 零基础起步
- 目标暑假后找 AI Agent 应用开发实习
- 已掌握：ReAct、Plan-Solve、Reflection、Function Calling、ToolRegistry、四层记忆架构、RAG 管线
- 学习风格：架构决策自己把控，代码实现交给 Claude Code
- 不喜欢啰嗦，不喜欢反复试错
- 偏好：Edit 而非 Write 全文件、用消融实验/数据说话、简历表述要有含金量

"""
20 golden test questions for evaluating the doc-qa-assistant RAG pipeline.

Design principles:
- 5 questions per Diataxis quadrant (tutorials / how-to / api-reference / explanation)
- 18 questions use NO source_filter (realistic: user doesn't know which source to pick)
- 2 questions use source_filter to specifically test metadata-aware retrieval
- Mix of difficulty: well-documented topics + cross-page synthesis + edge cases
- All questions use LangChain v1 terminology
"""

TEST_QUESTIONS = [
    # ═══════════════════════════════════════════════════════════════
    # TUTORIALS (5) — step-by-step beginner guides
    # ═══════════════════════════════════════════════════════════════

    {
        "question": "How do I build my first LangChain agent?",
        "diataxis": "tutorials",
        # no source_filter — let all sources contribute
    },
    {
        "question": "How do I create a simple RAG application that can answer questions from my documents?",
        "diataxis": "tutorials",
    },
    {
        "question": "How do I set up LangChain to work with a local model instead of calling OpenAI's API?",
        "diataxis": "tutorials",
    },
    {
        "question": "What are the first steps to get started with LangGraph for building multi-step agents?",
        "diataxis": "tutorials",
    },
    {
        "question": "How do I add chat message history to a LangChain application so the agent remembers previous turns?",
        "diataxis": "tutorials",
    },

    # ═══════════════════════════════════════════════════════════════
    # HOW-TO (5) — specific task instructions
    # ═══════════════════════════════════════════════════════════════

    {
        "question": "How can I stream tokens from an LLM response in LangChain so users see output as it's generated?",
        "diataxis": "how-to",
    },
    {
        "question": "How do I create a custom tool that my LangChain agent can call, with proper error handling?",
        "diataxis": "how-to",
    },
    {
        "question": "How do I get structured JSON output from an LLM in LangChain instead of free text?",
        "diataxis": "how-to",
    },
    {
        "question": "How can I handle API errors and rate limits when calling LLMs in a LangChain pipeline?",
        "diataxis": "how-to",
    },
    {
        "question": "How do I deploy a LangChain agent behind a FastAPI or Flask REST endpoint?",
        "diataxis": "how-to",
    },

    # ═══════════════════════════════════════════════════════════════
    # API REFERENCE (5) — exact parameters, interfaces, signatures
    # ═══════════════════════════════════════════════════════════════
    # 2 of these have source_filter to test metadata-aware retrieval

    {
        "question": "What parameters does the ChatOpenAI class accept, and what does each one control?",
        "diataxis": "api-reference",
        # Tests source-code-only retrieval — can the source API docs answer this?
        "source_filter": {"source": "langchain-source"},
    },
    {
        "question": "What is the BaseTool interface in LangChain and what methods or properties must a custom tool implement?",
        "diataxis": "api-reference",
    },
    {
        "question": "What metadata fields does a LangChain Document object store and how are they used in retrieval?",
        "diataxis": "api-reference",
    },
    {
        "question": "What configuration options does the Chroma vector store accept when used with LangChain?",
        "diataxis": "api-reference",
    },
    {
        "question": "What are the key methods on LangChain's Runnable interface that enable chaining and composition?",
        "diataxis": "api-reference",
        # Tests official-docs-only retrieval
        "source_filter": {"source": "langchain-docs"},
    },

    # ═══════════════════════════════════════════════════════════════
    # EXPLANATION (5) — concepts, architecture, design rationale
    # ═══════════════════════════════════════════════════════════════

    {
        "question": "What is the difference between LangChain and LangGraph, and when should I use one over the other?",
        "diataxis": "explanation",
    },
    {
        "question": "How does LangChain's retrieval-augmented generation pipeline work from query to answer?",
        "diataxis": "explanation",
    },
    {
        "question": "What is the role of embeddings in a RAG system and how does LangChain integrate with embedding providers?",
        "diataxis": "explanation",
    },
    {
        "question": "How does LangChain handle conversation memory internally, and what are the tradeoffs between different memory types?",
        "diataxis": "explanation",
    },
    {
        "question": "What is the concept of 'runnables' in LangChain and how does the Runnable protocol enable composability?",
        "diataxis": "explanation",
    },
]

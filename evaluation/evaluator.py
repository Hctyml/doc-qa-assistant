"""
RAGAS evaluator for doc-qa-assistant.

Uses DeepSeek V4 Pro as the judge LLM and DashScope text-embedding-v4 for
embeddings. Both are wrapped via LangchainLLMWrapper for RAGAS compatibility.

Metrics computed:
- Faithfulness: Are claims in the answer grounded in retrieved contexts?
- AnswerRelevancy: Does the answer address the user's question?
- ContextPrecisionWithoutReference: What fraction of retrieved chunks
  are actually relevant? (no ground-truth needed)

Parallelism: uses asyncio.gather for both question-level (N questions
concurrently via Semaphore) and metric-level (Faith + Relev + Prec
run concurrently within each question). No ThreadPoolExecutor —
single event loop avoids httpx connection-pool conflicts.
"""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional

# RAGAS imports (v0.4.x — using legacy ragas.metrics path;
# ragas.metrics.collections requires InstructorLLM, which is incompatible
# with LangchainLLMWrapper + DeepSeek ChatOpenAI)
from ragas import SingleTurnSample
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    LLMContextPrecisionWithoutReference,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# LangChain wrappers for judge LLM and embeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Project imports
from config import config
from generation.rag import RAGPipeline


@dataclass
class QuestionScore:
    """Per-question evaluation result."""
    question: str
    diataxis: str
    answer: str
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    error: Optional[str] = None


@dataclass
class EvalReport:
    """Full evaluation report."""
    per_question: list[QuestionScore] = field(default_factory=list)
    aggregates: dict = field(default_factory=dict)


class RAGEvaluator:
    """Runs RAGAS evaluation against the doc-qa-assistant pipeline."""

    def __init__(self, pipeline: RAGPipeline):
        self.pipeline = pipeline

        # Build judge LLM: DeepSeek V4 Pro
        judge_chatopenai = ChatOpenAI(
            model=config.llm.model,             # "deepseek-chat"
            openai_api_key=config.deepseek_api_key,
            openai_api_base=config.deepseek_base_url,
            temperature=0,                      # deterministic for judging
            max_tokens=4096,
        )
        self.judge_llm = LangchainLLMWrapper(judge_chatopenai)

        # Build embeddings wrapper for AnswerRelevancy
        # NOTE: Must use api_key + base_url (NOT openai_api_key/openai_api_base).
        # check_embedding_ctx_length=False avoids DashScope tokenizer endpoint
        # which returns an incompatible format.
        eval_embeddings = OpenAIEmbeddings(
            model=config.embedding.model,       # "text-embedding-v4"
            api_key=config.dashscope_api_key,
            base_url=config.dashscope_base_url,
            check_embedding_ctx_length=False,
            chunk_size=10,
        )
        self.embeddings = LangchainEmbeddingsWrapper(eval_embeddings)

        # Initialize metrics
        # DeepSeek only supports n=1; set strictness=1 to avoid
        # RAGAS internally passing n>1 when generating synthetic questions
        self._faithfulness = Faithfulness(llm=self.judge_llm)
        self._answer_relevancy = AnswerRelevancy(
            llm=self.judge_llm,
            embeddings=self.embeddings,
            strictness=1,  # DeepSeek only supports n=1
        )
        self._context_precision = LLMContextPrecisionWithoutReference(
            llm=self.judge_llm,
        )

    # ── Public entry point ──────────────────────────────

    def evaluate(
        self, questions: list[dict], parallel: int = 3,
        skip_rerank: bool = True,
    ) -> EvalReport:
        """Run evaluation with asyncio parallelism.

        Args:
            questions: list of {question, diataxis, source_filter} dicts
            parallel: max concurrent questions (default 3). Also controls
                      DeepSeek API load — 3 questions × ~8 LLM calls each
                      ≈ 24 concurrent calls at peak during metrics phase.
            skip_rerank: If True (default), skip BGE-Reranker to save time.
                         Set False to include reranking in the pipeline.

        Returns:
            EvalReport with per-question scores and aggregate averages.
        """
        return asyncio.run(self._evaluate_async(questions, parallel, skip_rerank))

    # ── Async core ─────────────────────────────────────

    async def _evaluate_async(
        self, questions: list[dict], parallel: int, skip_rerank: bool = True,
    ) -> EvalReport:
        """Run all questions concurrently via asyncio.gather + Semaphore."""
        sem = asyncio.Semaphore(parallel)
        total = len(questions)

        async def _eval_one(idx: int, q: dict) -> QuestionScore:
            async with sem:
                question_text = q["question"]
                diataxis = q.get("diataxis", "unknown")
                score = QuestionScore(
                    question=question_text, diataxis=diataxis, answer=""
                )
                source_filter = q.get("source_filter")

                t0 = time.time()
                print(f"  [{idx+1}/{total}] {question_text[:60]}...", flush=True)

                try:
                    # ── Step 1: Run pipeline in thread (sync OpenAI client) ──
                    raw_result = await self._retry_async(
                        lambda: asyncio.to_thread(
                            self.pipeline.ask,
                            question_text,
                            return_full_contexts=True,
                            skip_rerank=skip_rerank,
                            metadata_filter=source_filter,
                        ),
                        "pipeline.ask",
                    )
                    answer = raw_result["answer"]
                    chunks = raw_result["chunks"]
                    score.answer = answer

                    contexts = [c["content"] for c in chunks]
                    if not contexts:
                        score.error = "No contexts retrieved"
                        return score

                    sample = SingleTurnSample(
                        user_input=question_text,
                        response=answer,
                        retrieved_contexts=contexts,
                    )

                    # ── Step 2: Three metrics concurrently ──
                    # Faithfulness is the slowest (~19s); Relev and Prec
                    # finish in 2-9s. Running them together saves ~11s/question.
                    faith, relev, prec = await asyncio.gather(
                        self._retry_async(
                            lambda: self._faithfulness.single_turn_ascore(sample),
                            "Faith",
                        ),
                        self._retry_async(
                            lambda: self._answer_relevancy.single_turn_ascore(sample),
                            "Relev",
                        ),
                        self._retry_async(
                            lambda: self._context_precision.single_turn_ascore(sample),
                            "Prec",
                        ),
                    )
                    score.faithfulness = float(faith)
                    score.answer_relevancy = float(relev)
                    score.context_precision = float(prec)

                    elapsed = time.time() - t0
                    print(
                        f"    [{idx+1}/{total}] done in {elapsed:.0f}s — "
                        f"Faith={faith:.3f} Relev={relev:.3f} Prec={prec:.3f}",
                        flush=True,
                    )

                except Exception as e:
                    score.error = str(e)
                    elapsed = time.time() - t0
                    print(
                        f"    [{idx+1}/{total}] ERROR after {elapsed:.0f}s: {e}",
                        flush=True,
                    )

                return score

        # Launch all questions — semaphore limits concurrency
        tasks = [_eval_one(i, q) for i, q in enumerate(questions)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Collect scores, flag unexpected errors
        scores = []
        for r in results:
            if isinstance(r, BaseException):
                print(f"  [BUG] Unhandled exception: {r}", flush=True)
            elif r is not None:
                scores.append(r)

        return self._build_report(scores)

    # ── Report building ────────────────────────────────

    def _build_report(self, scores: list[QuestionScore]) -> EvalReport:
        """Compute aggregate averages from per-question scores."""
        report = EvalReport(per_question=scores)

        faith_vals = [
            s.faithfulness for s in scores if s.faithfulness is not None
        ]
        relevancy_vals = [
            s.answer_relevancy
            for s in scores
            if s.answer_relevancy is not None
        ]
        precision_vals = [
            s.context_precision
            for s in scores
            if s.context_precision is not None
        ]

        report.aggregates = {
            "num_questions": len(scores),
            "num_errors": sum(1 for s in scores if s.error),
            "faithfulness": self._safe_mean(faith_vals),
            "answer_relevancy": self._safe_mean(relevancy_vals),
            "context_precision": self._safe_mean(precision_vals),
        }

        return report

    # ── Retry logic ────────────────────────────────────

    @staticmethod
    async def _retry_async(factory, label: str, max_retries: int = 3):
        """Retry an async call with exponential backoff on connection errors.

        Args:
            factory: async callable (returns awaitable)
            label: human-readable label for log messages
            max_retries: max retry attempts (3 = 1 initial + 3 retries = 4 total)

        Returns:
            Whatever the factory returns on success.

        Raises:
            The last error if all attempts fail.
        """
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                return await factory()
            except Exception as e:
                last_error = e
                msg = str(e)
                is_retryable = any(
                    kw in msg.lower()
                    for kw in (
                        "connection",
                        "timeout",
                        "rate limit",
                        "server error",
                        "503",
                        "502",
                        "504",
                    )
                )
                if not is_retryable or attempt >= max_retries:
                    break
                delay = 2**attempt
                print(
                    f"     [retry] {label} attempt {attempt+1} failed, "
                    f"waiting {delay}s: {msg[:80]}",
                    flush=True,
                )
                await asyncio.sleep(delay)
        raise last_error

    # ── Helpers ────────────────────────────────────────

    @staticmethod
    def _safe_mean(values: list[float]) -> Optional[float]:
        """Compute mean, return None if empty list."""
        if not values:
            return None
        return sum(values) / len(values)

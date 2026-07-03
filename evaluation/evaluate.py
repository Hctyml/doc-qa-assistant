"""
CLI entry point for running RAGAS evaluation.

Usage:
    cd doc-qa-assistant
    python -m evaluation.evaluate

This initializes the full RAG pipeline (indexes + retriever + reranker + LLM),
runs the test questions through it, computes RAGAS metrics, and prints
a formatted report.
"""
import sys
import os

# Ensure hf-mirror is set before any huggingface imports
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import config
from indexing.vectorstore import IndexBuilder
from retrieval.retriever import HybridRetriever
from retrieval.reranker import Reranker
from generation.llm import RAGLLM
from generation.rag import RAGPipeline
from evaluation.evaluator import RAGEvaluator
from evaluation.test_questions import TEST_QUESTIONS


def build_pipeline(skip_reranker=False):
    """Initialize RAG pipeline (same as main.py lifespan).

    Args:
        skip_reranker: If True, skip loading BGE-Reranker (eval mode doesn't use it).
    """
    print("[LOAD] Loading indexes...")
    indexer = IndexBuilder(
        persist_dir=config.index.chroma_persist_dir,
        collection_name=config.index.collection_name,
        embedding_model=config.embedding.model,
        dashscope_api_key=config.dashscope_api_key,
        dashscope_base_url=config.dashscope_base_url,
    )
    indexer.load()
    print("  [OK] Indexes loaded")

    retriever = HybridRetriever(
        chroma_store=indexer.chroma,
        bm25_retriever=indexer.bm25,
        vector_weight=config.retrieval.vector_weight,
        fetch_k=config.retrieval.fetch_k,
        mmr_k=config.retrieval.mmr_k,
        mmr_lambda=config.retrieval.mmr_lambda,
    )
    if skip_reranker:
        reranker = None
        print("  [OK] Skipped Reranker (eval mode)")
    else:
        reranker = Reranker(use_fp16=True)
    llm = RAGLLM(
        api_key=config.deepseek_api_key,
        base_url=config.deepseek_base_url,
        model=config.llm.model,
        temperature=config.llm.temperature,
        max_tokens=config.llm.max_tokens,
    )
    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        llm=llm,
        rerank_top_k=config.retrieval.rerank_top_k,
        tavily_api_key=config.tavily_api_key,
    )
    return pipeline


def print_report(report):
    """Print a formatted evaluation report to stdout."""
    print("\n" + "=" * 80)
    print("  RAGAS Evaluation Report — doc-qa-assistant")
    print("=" * 80)

    # Per-question table
    print(f"\n{'Question':<50} {'Faith':>7} {'Relev':>7} {'Prec':>7}")
    print("-" * 80)

    for s in report.per_question:
        short_q = s.question[:47] + "..." if len(s.question) > 50 else s.question
        faith = f"{s.faithfulness:.3f}" if s.faithfulness is not None else "  ERR  "
        relev = f"{s.answer_relevancy:.3f}" if s.answer_relevancy is not None else "  ERR  "
        prec = f"{s.context_precision:.3f}" if s.context_precision is not None else "  ERR  "
        print(f"{short_q:<50} {faith:>7} {relev:>7} {prec:>7}")

    # Aggregates
    agg = report.aggregates
    print("\n" + "-" * 80)
    print("  AGGREGATE AVERAGES")
    print("-" * 80)
    print(f"  Questions evaluated:  {agg['num_questions']}")
    print(f"  Errors:               {agg['num_errors']}")
    if agg.get("faithfulness") is not None:
        print(f"  Faithfulness:         {agg['faithfulness']:.3f}")
    else:
        print("  Faithfulness:         N/A")
    if agg.get("answer_relevancy") is not None:
        print(f"  Answer Relevancy:     {agg['answer_relevancy']:.3f}")
    else:
        print("  Answer Relevancy:     N/A")
    if agg.get("context_precision") is not None:
        print(f"  Context Precision:    {agg['context_precision']:.3f}")
    else:
        print("  Context Precision:    N/A")
    print("=" * 80)

    # Per-quadrant breakdown
    print("\n  BY DIATAXIS QUADRANT")
    print("-" * 80)
    quadrants = {}
    for s in report.per_question:
        q = s.diataxis
        if q not in quadrants:
            quadrants[q] = {"faith": [], "relev": [], "prec": []}
        if s.faithfulness is not None:
            quadrants[q]["faith"].append(s.faithfulness)
        if s.answer_relevancy is not None:
            quadrants[q]["relev"].append(s.answer_relevancy)
        if s.context_precision is not None:
            quadrants[q]["prec"].append(s.context_precision)

    print(f"  {'Quadrant':<20} {'Faith':>7} {'Relev':>7} {'Prec':>7}  {'N':>4}")
    for q_name in ["tutorials", "how-to", "api-reference", "explanation"]:
        if q_name in quadrants:
            qd = quadrants[q_name]
            f_val = sum(qd["faith"])/len(qd["faith"]) if qd["faith"] else 0
            r_val = sum(qd["relev"])/len(qd["relev"]) if qd["relev"] else 0
            p_val = sum(qd["prec"])/len(qd["prec"]) if qd["prec"] else 0
            n = max(len(qd["faith"]), len(qd["relev"]), len(qd["prec"]))
            print(f"  {q_name:<20} {f_val:>7.3f} {r_val:>7.3f} {p_val:>7.3f}  {n:>4}")

    # Errors detail
    errors = [s for s in report.per_question if s.error]
    if errors:
        print(f"\n  ERRORS ({len(errors)})")
        print("-" * 80)
        for s in errors:
            print(f"  [{s.diataxis}] {s.question}")
            print(f"    -> {s.error}")
    print()


def main():
    print("[START] RAGAS Evaluation\n")

    # Build pipeline (Reranker skipped — model download blocked by GFW; CRAG is the new optimization being tested)
    pipeline = build_pipeline(skip_reranker=True)

    # Run evaluation
    evaluator = RAGEvaluator(pipeline)
    print(f"[EVAL] Running {len(TEST_QUESTIONS)} test questions...\n")
    report = evaluator.evaluate(TEST_QUESTIONS)

    # Print report
    print_report(report)

    # Also dump as JSON for programmatic use
    import json
    json_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "eval_report.json"
    )
    serializable = {
        "per_question": [
            {
                "question": s.question,
                "diataxis": s.diataxis,
                "faithfulness": s.faithfulness,
                "answer_relevancy": s.answer_relevancy,
                "context_precision": s.context_precision,
                "error": s.error,
            }
            for s in report.per_question
        ],
        "aggregates": report.aggregates,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Report saved to {json_path}")


if __name__ == "__main__":
    main()

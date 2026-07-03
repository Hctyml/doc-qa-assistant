"""
RAGAS evaluation module for doc-qa-assistant.

Provides:
- RAGEvaluator: runs the pipeline against test questions, computes RAGAS metrics
- TEST_QUESTIONS: curated LangChain documentation questions
"""
from .evaluator import RAGEvaluator
from .test_questions import TEST_QUESTIONS

__all__ = ["RAGEvaluator", "TEST_QUESTIONS"]

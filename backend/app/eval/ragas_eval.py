"""
Evaluates the agentic RAG pipeline end-to-end using RAGAs metrics:
  - faithfulness        : is the answer grounded in retrieved context?
  - answer_relevancy    : does the answer address the question?
  - context_precision   : how much of the retrieved context is relevant?
  - context_recall      : did retrieval surface the needed information?

Takes an eval dataset of {question, ground_truth} pairs, runs them through
the live pipeline (retrieval + CrewAI synthesis), and scores the results.
Results are logged and can additionally be pushed to Phoenix as an
evaluation dataset for visual inspection.
"""
import json
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LlamaIndexLLMWrapper
from ragas.embeddings import LlamaIndexEmbeddingsWrapper
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

from app.agents.crew import run_agentic_rag
from app.core.config import settings
from app.core.logging import logger
from app.rag.retriever import retrieve


def build_eval_dataset(eval_examples: list[dict]) -> Dataset:
    """
    eval_examples: list of {"question": str, "ground_truth": str}
    Runs each question through the live pipeline to collect the actual
    answer + retrieved contexts needed by RAGAs metrics.
    """
    records = []
    for ex in eval_examples:
        question = ex["question"]
        chunks = retrieve(question)
        contexts = [c.text for c in chunks]
        answer = run_agentic_rag(question, history=[])

        records.append(
            {
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ex["ground_truth"],
            }
        )
        logger.info("Eval record collected for: {}", question[:60])

    return Dataset.from_list(records)


def run_evaluation(eval_examples: list[dict], output_path: str = "eval_results.json") -> dict:
    dataset = build_eval_dataset(eval_examples)

    eval_llm = LlamaIndexLLMWrapper(
        Ollama(model=settings.OLLAMA_LLM_MODEL, base_url=settings.OLLAMA_BASE_URL)
    )
    eval_embeddings = LlamaIndexEmbeddingsWrapper(
        OllamaEmbedding(model_name=settings.OLLAMA_EMBED_MODEL, base_url=settings.OLLAMA_BASE_URL)
    )

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=eval_llm,
        embeddings=eval_embeddings,
    )

    df = result.to_pandas()
    summary = {m: float(df[m].mean()) for m in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]}

    Path(output_path).write_text(json.dumps({"summary": summary, "per_example": df.to_dict(orient="records")}, indent=2))
    logger.info("RAGAs evaluation summary: {}", summary)
    return summary


if __name__ == "__main__":
    # Example eval set — replace with real Q/A pairs derived from your corpus.
    examples = json.loads(Path("eval_dataset.json").read_text())
    run_evaluation(examples)

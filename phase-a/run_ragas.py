"""
Phase A.2 — Run RAGAS 4 Metrics (RAGAS 0.2 API)
=================================================
RAGAS 0.2 dataset schema:
  user_input       → question
  retrieved_contexts → contexts (list[str])
  response         → answer
  reference        → ground_truth

Chạy: python phase-a/run_ragas.py
Output: phase-a/ragas_results.csv, phase-a/ragas_summary.json
"""

import os
import sys
import json
import ast
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.dataset_schema import SingleTurnSample, EvaluationDataset
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

TESTSET_CSV  = os.path.join(os.path.dirname(__file__), "testset_v1.csv")
RESULTS_CSV  = os.path.join(os.path.dirname(__file__), "ragas_results.csv")
SUMMARY_JSON = os.path.join(os.path.dirname(__file__), "ragas_summary.json")


def parse_contexts(val) -> list[str]:
    if isinstance(val, list):
        return [str(c) for c in val]
    try:
        parsed = ast.literal_eval(str(val))
        if isinstance(parsed, list):
            return [str(c) for c in parsed]
    except Exception:
        pass
    return [str(val)] if val else []


def load_testset() -> pd.DataFrame:
    df = pd.read_csv(TESTSET_CSV)
    df["contexts"] = df["contexts"].apply(parse_contexts)
    print(f"  Loaded {len(df)} questions")
    return df


def run_rag_on_testset(df: pd.DataFrame) -> list[dict]:
    """Chạy RAG pipeline Day 18 trên từng question."""
    from rag_adapter import query_rag

    results = []
    print(f"  Running RAG on {len(df)} questions...")
    for i, row in df.iterrows():
        q  = str(row["question"])
        gt = str(row["ground_truth"])
        try:
            answer, contexts = query_rag(q)
        except Exception as e:
            print(f"    ⚠️  Q{i+1} RAG failed: {e}")
            answer   = "Không tìm thấy thông tin."
            contexts = parse_contexts(row.get("contexts", []))

        results.append({
            "question":       q,
            "answer":         answer,
            "contexts":       contexts if isinstance(contexts, list) else [contexts],
            "ground_truth":   gt,
            "evolution_type": row.get("evolution_type", "simple"),
        })
        if (i + 1) % 5 == 0:
            print(f"    [{i+1}/{len(df)}] ✓")
    return results


def evaluate_with_ragas(results_data: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Evaluate với RAGAS 0.2 EvaluationDataset API."""

    # Build EvaluationDataset
    samples = []
    for r in results_data:
        sample = SingleTurnSample(
            user_input=r["question"],
            retrieved_contexts=r["contexts"],
            response=r["answer"],
            reference=r["ground_truth"],
        )
        samples.append(sample)

    dataset = EvaluationDataset(samples=samples)

    judge_llm  = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    print(f"  Running RAGAS evaluate on {len(samples)} samples...")
    t0 = time.time()

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge_llm,
        embeddings=embeddings,
        raise_exceptions=False,
        show_progress=True,
    )

    elapsed = time.time() - t0
    print(f"  ✅ Done in {elapsed:.1f}s")

    df = result.to_pandas()

    # Thêm cột evolution_type
    if len(df) == len(results_data):
        df["evolution_type"] = [r["evolution_type"] for r in results_data]

    # Aggregate
    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    summary = {}
    for m in metric_cols:
        col = m
        if col in df.columns:
            summary[m] = float(df[col].mean(skipna=True))
        else:
            summary[m] = 0.0

    return df, summary


def print_summary(summary: dict):
    benchmarks = {
        "faithfulness":      (0.85, 0.75),
        "answer_relevancy":  (0.80, 0.70),
        "context_precision": (0.70, 0.60),
        "context_recall":    (0.75, 0.65),
    }
    print("\n  ── RAGAS Results ─────────────────────────────────")
    print(f"  {'Metric':<25} {'Score':>7} {'Target':>7}  Status")
    print("  " + "─" * 52)
    for metric, (target, min_ok) in benchmarks.items():
        score = summary.get(metric, 0.0)
        if score >= target:    status = "✅ EXCELLENT"
        elif score >= min_ok:  status = "✓  OK"
        else:                  status = "⚠️  BELOW MIN"
        print(f"  {metric:<25} {score:>7.4f} {target:>7.2f}  {status}")


def main():
    print("=" * 60)
    print("Phase A.2 — RAGAS 4-Metric Evaluation (v0.2 API)")
    print("=" * 60)

    print("\n[1/3] Loading testset...")
    df_testset = load_testset()

    print("\n[2/3] Running RAG pipeline...")
    results_data = run_rag_on_testset(df_testset)

    print("\n[3/3] Evaluating with RAGAS...")
    df_results, summary = evaluate_with_ragas(results_data)

    # Save
    df_results.to_csv(RESULTS_CSV, index=False, encoding="utf-8")
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n  ✅ Saved: {RESULTS_CSV}")
    print(f"  ✅ Saved: {SUMMARY_JSON}")
    print_summary(summary)

    # Acceptance criteria
    for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        assert col in df_results.columns, f"Missing column: {col}"
    assert len(df_results) >= 30, f"Need ≥30 scored rows, got {len(df_results)}"
    print("\n✅ Acceptance criteria: PASS")
    print("\n📝 Total est. cost: ~$0.50–1.00 (gpt-4o-mini, 50 questions)")


if __name__ == "__main__":
    main()

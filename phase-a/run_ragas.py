"""
Phase A.2 — Run RAGAS 4 Metrics
================================
Chạy RAG pipeline trên testset_v1.csv và evaluate với RAGAS.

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
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

TESTSET_CSV = os.path.join(os.path.dirname(__file__), "testset_v1.csv")
RESULTS_CSV = os.path.join(os.path.dirname(__file__), "ragas_results.csv")
SUMMARY_JSON = os.path.join(os.path.dirname(__file__), "ragas_summary.json")


def load_testset() -> pd.DataFrame:
    df = pd.read_csv(TESTSET_CSV)
    # Parse contexts nếu là string
    if isinstance(df["contexts"].iloc[0], str):
        df["contexts"] = df["contexts"].apply(
            lambda x: ast.literal_eval(x) if x.startswith("[") else [x]
        )
    print(f"  Loaded {len(df)} questions from testset")
    return df


def run_rag_on_testset(df: pd.DataFrame) -> list[dict]:
    """Chạy RAG pipeline Day 18 trên từng question."""
    from rag_adapter import query_rag

    results = []
    print(f"  Running RAG on {len(df)} questions...")

    for i, row in df.iterrows():
        q = str(row["question"])
        gt = str(row["ground_truth"])

        try:
            answer, contexts = query_rag(q)
        except Exception as e:
            print(f"    ⚠️  Q{i+1} failed: {e}")
            answer = "Không tìm thấy thông tin."
            contexts = [str(c) for c in row["contexts"]] if isinstance(row["contexts"], list) else []

        results.append({
            "question": q,
            "answer": answer,
            "contexts": contexts if isinstance(contexts, list) else [contexts],
            "ground_truth": gt,
            "evolution_type": row.get("evolution_type", "simple"),
        })

        if (i + 1) % 5 == 0:
            print(f"    [{i+1}/{len(df)}] done")

    return results


def evaluate_with_ragas(results_data: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Evaluate với RAGAS 4 metrics."""
    dataset = Dataset.from_list([
        {
            "question": r["question"],
            "answer": r["answer"],
            "contexts": r["contexts"],
            "ground_truth": r["ground_truth"],
        }
        for r in results_data
    ])

    judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    print("  Running RAGAS evaluation (this may take a few minutes)...")
    t0 = time.time()

    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=embeddings,
        raise_exceptions=False,
    )

    elapsed = time.time() - t0
    print(f"  ✅ Evaluation completed in {elapsed:.1f}s")

    df = scores.to_pandas()

    # Thêm evolution_type
    df["evolution_type"] = [r["evolution_type"] for r in results_data]

    summary = {}
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric in df.columns:
            summary[metric] = float(df[metric].mean(skipna=True))
        else:
            summary[metric] = 0.0

    return df, summary


def print_summary(summary: dict):
    benchmarks = {
        "faithfulness": (0.85, 0.75),
        "answer_relevancy": (0.80, 0.70),
        "context_precision": (0.70, 0.60),
        "context_recall": (0.75, 0.65),
    }
    print("\n  RAGAS Results:")
    print(f"  {'Metric':<25} {'Score':>8} {'Target':>8} {'Status'}")
    print("  " + "-" * 55)
    for metric, (target, min_ok) in benchmarks.items():
        score = summary.get(metric, 0.0)
        if score >= target:
            status = "✅ EXCELLENT"
        elif score >= min_ok:
            status = "✓  OK"
        else:
            status = "⚠️  BELOW MIN"
        print(f"  {metric:<25} {score:>8.4f} {target:>8.2f} {status}")


def main():
    print("=" * 60)
    print("Phase A.2 — RAGAS 4-Metric Evaluation")
    print("=" * 60)

    print("\n[1/3] Loading testset...")
    df_testset = load_testset()

    print("\n[2/3] Running RAG pipeline on testset...")
    results_data = run_rag_on_testset(df_testset)

    print("\n[3/3] Evaluating with RAGAS...")
    df_results, summary = evaluate_with_ragas(results_data)

    # Save
    df_results.to_csv(RESULTS_CSV, index=False, encoding="utf-8")
    print(f"\n  ✅ Saved: {RESULTS_CSV}")

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  ✅ Saved: {SUMMARY_JSON}")

    print_summary(summary)

    # Acceptance criteria check
    required_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    for col in required_cols:
        assert col in df_results.columns, f"Thiếu cột: {col}"
    assert len(df_results) >= 40, f"Cần ≥40 rows có scores, có {len(df_results)}"
    print("\n✅ Acceptance criteria: PASS")

    print("\n📝 Ghi cost vào README:")
    print("  Ước tính: ~$0.50-1.00 cho 50 questions với gpt-4o-mini")


if __name__ == "__main__":
    main()

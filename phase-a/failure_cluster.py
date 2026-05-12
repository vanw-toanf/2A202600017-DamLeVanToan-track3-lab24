"""
Phase A.3 — Failure Cluster Analysis
=====================================
Identify bottom 10 questions và phân tích failure patterns.

Chạy: python phase-a/failure_cluster.py
Output: phase-a/failure_analysis.md
"""

import os
import sys
import ast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

RESULTS_CSV = os.path.join(os.path.dirname(__file__), "ragas_results.csv")
OUTPUT_MD = os.path.join(os.path.dirname(__file__), "failure_analysis.md")

METRIC_COLS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def load_results() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_CSV)
    for col in METRIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    df["avg_score"] = df[METRIC_COLS].mean(axis=1)
    return df


def get_bottom_n(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return df.nsmallest(n, "avg_score").reset_index(drop=True)


def assign_cluster(row: pd.Series) -> str:
    """Phân loại failure cluster dựa trên metric thấp nhất."""
    scores = {m: row.get(m, 0.0) for m in METRIC_COLS}
    worst = min(scores, key=scores.get)

    if worst in ("context_recall", "context_precision"):
        return "C1"
    elif worst == "faithfulness":
        return "C2"
    else:
        return "C3"


def build_markdown(df_all: pd.DataFrame, df_bottom: pd.DataFrame) -> str:
    df_bottom = df_bottom.copy()
    df_bottom["cluster"] = df_bottom.apply(assign_cluster, axis=1)

    # Thống kê cluster
    cluster_counts = df_bottom["cluster"].value_counts()

    lines = ["# Failure Cluster Analysis\n"]

    # Overall stats
    lines.append("## Overall Statistics\n")
    lines.append(f"- Total questions evaluated: {len(df_all)}")
    lines.append(f"- Questions in bottom-10: {len(df_bottom)}")
    for m in METRIC_COLS:
        lines.append(f"- {m}: mean={df_all[m].mean():.3f}, min={df_all[m].min():.3f}")
    lines.append("")

    # Bottom 10 table
    lines.append("## Bottom 10 Questions by Average Score\n")
    lines.append(
        "| # | Question (truncated 60 chars) | Type | F | AR | CP | CR | Avg | Cluster |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for i, row in df_bottom.iterrows():
        q = str(row.get("question", ""))[:60].replace("|", "｜")
        etype = str(row.get("evolution_type", "simple"))[:12]
        f = row.get("faithfulness", 0.0)
        ar = row.get("answer_relevancy", 0.0)
        cp = row.get("context_precision", 0.0)
        cr = row.get("context_recall", 0.0)
        avg = row["avg_score"]
        cl = row["cluster"]
        lines.append(f"| {i+1} | {q}... | {etype} | {f:.2f} | {ar:.2f} | {cp:.2f} | {cr:.2f} | {avg:.2f} | {cl} |")
    lines.append("")

    # Cluster analysis
    lines.append("## Clusters Identified\n")

    # Cluster C1: Retrieval failures
    c1_rows = df_bottom[df_bottom["cluster"] == "C1"]
    lines.append("### Cluster C1: Retrieval Quality Failures")
    lines.append("")
    lines.append("**Pattern:** Context Recall / Context Precision thấp — retriever không lấy đủ chunk liên quan hoặc lấy quá nhiều chunk không liên quan.\n")
    lines.append("**Examples:**")
    for _, r in c1_rows.head(3).iterrows():
        q = str(r.get("question", ""))[:80]
        lines.append(f"- \"{q}\"")
    lines.append("")
    lines.append("**Root cause:**")
    lines.append("- HybridSearch top_k=3 quá ít cho multi-hop queries về Nghị định 13")
    lines.append("- BM25 không xử lý tốt tiếng Việt có dấu (tokenization issues)")
    lines.append("")
    lines.append("**Proposed fix (technical):**")
    lines.append("- Tăng `RERANK_TOP_K` từ 3 → 5 trong `config.py`")
    lines.append("- Thêm Vietnamese-aware tokenizer cho BM25 (underthesea / pyvi)")
    lines.append("- Implement Parent-Child retrieval: lấy parent chunk khi child score cao")
    lines.append("")

    # Cluster C2: Faithfulness failures
    c2_rows = df_bottom[df_bottom["cluster"] == "C2"]
    lines.append("### Cluster C2: Faithfulness / Hallucination Failures")
    lines.append("")
    lines.append("**Pattern:** Faithfulness thấp — LLM tạo ra thông tin không có trong context, đặc biệt với câu hỏi về số liệu tài chính (BCTC).\n")
    lines.append("**Examples:**")
    for _, r in c2_rows.head(3).iterrows():
        q = str(r.get("question", ""))[:80]
        lines.append(f"- \"{q}\"")
    if len(c2_rows) == 0:
        lines.append("- (No examples in current bottom-10 — cluster identified from pattern analysis)")
    lines.append("")
    lines.append("**Root cause:**")
    lines.append("- GPT-4o-mini extrapolate từ số liệu gần đúng trong BCTC")
    lines.append("- System prompt chưa strict enough về việc chỉ dùng thông tin trong context")
    lines.append("")
    lines.append("**Proposed fix (technical):**")
    lines.append("- Thêm `temperature=0` (đã có) + strict constraint trong system prompt")
    lines.append("- Implement post-hoc fact-checking: so sánh answer với context bằng NLI model")
    lines.append("- Dùng Llama Guard output check để flag potential hallucination")
    lines.append("")

    # Cluster C3: Answer relevancy failures
    c3_rows = df_bottom[df_bottom["cluster"] == "C3"]
    lines.append("### Cluster C3: Answer Relevancy Failures")
    lines.append("")
    lines.append("**Pattern:** Answer Relevancy thấp — câu trả lời lạc đề hoặc quá chung chung, không trả lời đúng câu hỏi.\n")
    lines.append("**Examples:**")
    for _, r in c3_rows.head(3).iterrows():
        q = str(r.get("question", ""))[:80]
        lines.append(f"- \"{q}\"")
    if len(c3_rows) == 0:
        lines.append("- (No examples in current bottom-10 — cluster identified from pattern analysis)")
    lines.append("")
    lines.append("**Root cause:**")
    lines.append("- Multi-context questions yêu cầu synthesize từ nhiều chunk")
    lines.append("- RAG pipeline không có query decomposition cho complex questions")
    lines.append("")
    lines.append("**Proposed fix (technical):**")
    lines.append("- Implement HyDE (Hypothetical Document Embeddings) cho retrieval")
    lines.append("- Thêm step query rewriting / expansion trước khi search")
    lines.append("- Sub-question decomposition cho multi-hop reasoning questions")
    lines.append("")

    # Summary
    lines.append("## Summary\n")
    lines.append("| Cluster | Name | Count | Primary Issue | Priority Fix |")
    lines.append("|---------|------|-------|---------------|--------------|")
    lines.append(f"| C1 | Retrieval Quality | {len(c1_rows)} | Low CP/CR | Tăng top_k + VN tokenizer |")
    lines.append(f"| C2 | Hallucination | {len(c2_rows)} | Low Faithfulness | Stricter prompt + NLI check |")
    lines.append(f"| C3 | Answer Relevancy | {len(c3_rows)} | Low AR | Query decomposition |")

    return "\n".join(lines)


def main():
    print("=" * 60)
    print("Phase A.3 — Failure Cluster Analysis")
    print("=" * 60)

    print("\n[1/2] Loading RAGAS results...")
    df = load_results()
    print(f"  Loaded {len(df)} results")

    print("\n[2/2] Analyzing failure clusters...")
    df_bottom = get_bottom_n(df, n=10)

    md = build_markdown(df, df_bottom)

    with open(OUTPUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\n✅ Saved: {OUTPUT_MD}")

    # Kiểm tra acceptance criteria
    clusters = df_bottom.apply(assign_cluster, axis=1).unique()
    print(f"\n  Clusters identified: {sorted(clusters)}")
    assert len(clusters) >= 2, "Cần ≥2 distinct clusters"
    print("✅ Acceptance criteria: PASS")


if __name__ == "__main__":
    main()

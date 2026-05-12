"""
Phase B.1 — Pairwise LLM Judge Pipeline
=========================================
So sánh 2 versions của RAG với swap-and-average bias mitigation.
Version A = RAG baseline (top_k=3)
Version B = RAG enhanced (dùng lại context từ testset như "oracle retrieval")

Chạy: python phase-b/pairwise_judge.py
Output: phase-b/pairwise_results.csv
"""

import os
import sys
import json
import ast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

TESTSET_CSV = os.path.join(os.path.dirname(__file__), "..", "phase-a", "testset_v1.csv")
RESULTS_CSV_A = os.path.join(os.path.dirname(__file__), "..", "phase-a", "ragas_results.csv")
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "pairwise_results.csv")

JUDGE_PROMPT = PromptTemplate.from_template(
    """Bạn là một evaluator khách quan. Hãy so sánh hai câu trả lời cho cùng một câu hỏi.

Câu hỏi: {question}

Câu trả lời A: {answer_a}

Câu trả lời B: {answer_b}

Đánh giá dựa trên:
1. Độ chính xác thực tế (factual accuracy)
2. Liên quan đến câu hỏi (relevance)
3. Súc tích (conciseness)

Trả lời JSON only (không có markdown):
{{"winner": "A" hoặc "B" hoặc "tie", "reason": "lý do ngắn gọn 1-2 câu"}}"""
)


def parse_judge_output(text: str) -> dict:
    """Robust JSON parsing với fallback."""
    try:
        text = text.strip()
        # Remove markdown fences
        if "```" in text:
            text = text.split("```")[1] if "```" in text else text
            text = text.replace("json", "").strip()
        # Find JSON object
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
    except Exception:
        pass
    return {"winner": "tie", "reason": "Parse error"}


def pairwise_judge_with_swap(
    question: str, ans_a: str, ans_b: str, judge_llm
) -> tuple[str, str, str]:
    """
    Swap-and-average để mitigate position bias.
    Returns: (winner_after_swap, run1_winner, run2_winner)
    """
    # Run 1: A first, B second
    prompt1 = JUDGE_PROMPT.format(question=question, answer_a=ans_a, answer_b=ans_b)
    out1 = judge_llm.invoke(prompt1)
    r1 = parse_judge_output(out1.content)
    run1_winner = r1.get("winner", "tie")

    # Run 2: B first, A second (swap)
    prompt2 = JUDGE_PROMPT.format(question=question, answer_a=ans_b, answer_b=ans_a)
    out2 = judge_llm.invoke(prompt2)
    r2 = parse_judge_output(out2.content)
    run2_raw = r2.get("winner", "tie")

    # Flip run2 winner (vì order đã swap)
    if run2_raw == "A":
        run2_winner = "B"
    elif run2_raw == "B":
        run2_winner = "A"
    else:
        run2_winner = "tie"

    # Aggregate: cả hai agree → winner. Differ → tie.
    if run1_winner == run2_winner and run1_winner != "tie":
        final_winner = run1_winner
    else:
        final_winner = "tie"

    return final_winner, run1_winner, run2_winner


def generate_version_b_answer(question: str, ground_truth_contexts: list) -> str:
    """
    Version B: dùng ground truth contexts + GPT-4o (better model) để generate.
    Mô phỏng RAG với perfect retrieval.
    """
    from openai import OpenAI
    client = OpenAI()

    ctx_str = "\n\n".join([f"[C{i+1}] {c}" for i, c in enumerate(ground_truth_contexts[:3])])
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Bạn là trợ lý trả lời câu hỏi. Chỉ dùng thông tin trong Context. "
                    "Trả lời ngắn gọn, súc tích, chính xác bằng tiếng Việt."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{ctx_str}\n\nCâu hỏi: {question}\n\n"
                           "Hãy trả lời chi tiết và đầy đủ hơn, có trích dẫn nguồn.",
            },
        ],
    )
    return resp.choices[0].message.content.strip()


def main():
    print("=" * 60)
    print("Phase B.1 — Pairwise LLM Judge Pipeline")
    print("=" * 60)

    # Load data
    df_testset = pd.read_csv(TESTSET_CSV)
    df_results_a = pd.read_csv(RESULTS_CSV_A)

    # Parse contexts
    def parse_ctx(x):
        if isinstance(x, list):
            return x
        try:
            return ast.literal_eval(str(x))
        except Exception:
            return [str(x)]

    df_testset["contexts"] = df_testset["contexts"].apply(parse_ctx)

    # Merge để có answer của version A
    df = df_testset.copy()
    if "answer" in df_results_a.columns:
        df = df.merge(
            df_results_a[["question", "answer"]].rename(columns={"answer": "answer_a"}),
            on="question",
            how="left",
        )
    else:
        df["answer_a"] = "Không tìm thấy thông tin."

    # Lấy 30 questions
    df_sample = df.sample(min(30, len(df)), random_state=42).reset_index(drop=True)

    judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    print(f"\n  Judging {len(df_sample)} question pairs (with swap-and-average)...")

    records = []
    for i, row in df_sample.iterrows():
        q = str(row["question"])
        ans_a = str(row.get("answer_a", "Không có câu trả lời."))

        # Generate version B
        contexts = row["contexts"] if isinstance(row["contexts"], list) else []
        ans_b = generate_version_b_answer(q, contexts)

        try:
            final_winner, run1_winner, run2_winner = pairwise_judge_with_swap(
                q, ans_a, ans_b, judge_llm
            )
        except Exception as e:
            print(f"    ⚠️  Q{i+1} judge failed: {e}")
            final_winner = run1_winner = run2_winner = "tie"

        records.append({
            "question": q,
            "answer_a": ans_a[:300],
            "answer_b": ans_b[:300],
            "run1_winner": run1_winner,
            "run2_winner": run2_winner,
            "winner_after_swap": final_winner,
        })

        if (i + 1) % 5 == 0:
            print(f"    [{i+1}/{len(df_sample)}] done, winner so far: {final_winner}")

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\n✅ Saved: {OUTPUT_CSV} ({len(df_out)} rows)")

    # Stats
    print("\n  Winner distribution:")
    print(df_out["winner_after_swap"].value_counts().to_string())

    assert len(df_out) >= 30, f"Cần ≥30 rows, có {len(df_out)}"
    for col in ["question", "winner_after_swap", "run1_winner", "run2_winner"]:
        assert col in df_out.columns, f"Thiếu cột: {col}"
    print("\n✅ Acceptance criteria: PASS")


if __name__ == "__main__":
    main()

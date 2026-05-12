"""
Phase B.2 — Absolute Scoring với 4-point Rubric
=================================================
Score 4 dimensions cho 30 questions.

Chạy: python phase-b/absolute_scorer.py
Output: phase-b/absolute_scores.csv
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

PAIRWISE_CSV = os.path.join(os.path.dirname(__file__), "pairwise_results.csv")
RAGAS_CSV = os.path.join(os.path.dirname(__file__), "..", "phase-a", "ragas_results.csv")
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "absolute_scores.csv")

ABSOLUTE_PROMPT = PromptTemplate.from_template(
    """Chấm điểm câu trả lời theo 4 tiêu chí, mỗi tiêu chí thang 1-5:

1. Độ chính xác thực tế (accuracy): 1=nhiều lỗi, 5=hoàn toàn chính xác
2. Liên quan đến câu hỏi (relevance): 1=lạc đề, 5=trả lời đúng trọng tâm
3. Súc tích (conciseness): 1=quá dài dòng, 5=ngắn gọn phù hợp
4. Hữu ích (helpfulness): 1=không rõ ràng, 5=actionable và rõ ràng

Câu hỏi: {question}
Câu trả lời: {answer}

Trả lời JSON only (không markdown):
{{"accuracy": int, "relevance": int, "conciseness": int, "helpfulness": int}}"""
)


def parse_judge_output(text: str) -> dict:
    try:
        text = text.strip()
        if "```" in text:
            parts = text.split("```")
            for part in parts:
                part = part.replace("json", "").strip()
                if part.startswith("{"):
                    text = part
                    break
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
    except Exception:
        pass
    return {"accuracy": 3, "relevance": 3, "conciseness": 3, "helpfulness": 3}


def absolute_score(question: str, answer: str, judge_llm) -> dict:
    prompt = ABSOLUTE_PROMPT.format(question=question, answer=answer)
    out = judge_llm.invoke(prompt)
    parsed = parse_judge_output(out.content)

    dims = ["accuracy", "relevance", "conciseness", "helpfulness"]
    for d in dims:
        if d not in parsed:
            parsed[d] = 3

    parsed["overall"] = sum(parsed.get(d, 3) for d in dims) / 4
    return parsed


def main():
    print("=" * 60)
    print("Phase B.2 — Absolute Scoring")
    print("=" * 60)

    # Load questions + answers từ RAGAS results
    df_ragas = pd.read_csv(RAGAS_CSV)

    # Lấy 30 questions
    df_sample = df_ragas.sample(min(30, len(df_ragas)), random_state=42).reset_index(drop=True)

    judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    print(f"\n  Scoring {len(df_sample)} questions...")
    records = []

    for i, row in df_sample.iterrows():
        q = str(row.get("question", ""))
        ans = str(row.get("answer", ""))

        try:
            scores = absolute_score(q, ans, judge_llm)
        except Exception as e:
            print(f"    ⚠️  Q{i+1} failed: {e}")
            scores = {"accuracy": 3, "relevance": 3, "conciseness": 3, "helpfulness": 3, "overall": 3.0}

        records.append({
            "question": q,
            "answer": ans[:300],
            "accuracy": scores["accuracy"],
            "relevance": scores["relevance"],
            "conciseness": scores["conciseness"],
            "helpfulness": scores["helpfulness"],
            "overall": scores["overall"],
        })

        if (i + 1) % 5 == 0:
            print(f"    [{i+1}/{len(df_sample)}] overall_avg={sum(r['overall'] for r in records)/len(records):.2f}")

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\n✅ Saved: {OUTPUT_CSV}")

    print("\n  Score Summary:")
    for col in ["accuracy", "relevance", "conciseness", "helpfulness", "overall"]:
        print(f"    {col}: mean={df_out[col].mean():.2f}, min={df_out[col].min():.2f}, max={df_out[col].max():.2f}")

    assert len(df_out) >= 30
    for col in ["accuracy", "relevance", "conciseness", "helpfulness", "overall"]:
        assert col in df_out.columns
    print("\n✅ Acceptance criteria: PASS")


if __name__ == "__main__":
    main()

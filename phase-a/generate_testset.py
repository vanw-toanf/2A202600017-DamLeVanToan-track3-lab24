"""
Phase A.1 — Synthetic Test Set Generation
==========================================
Tạo 50 questions từ corpus Day 18 (Nghị định 13/2023 + BCTC)
với distribution: 50% simple, 25% reasoning, 25% multi_context.

Chạy: python phase-a/generate_testset.py
Output: phase-a/testset_v1.csv
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

DAY18_DATA = os.path.join(
    os.path.dirname(__file__), "..", "..", "Day18-Track3-A1-C401", "data"
)
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "testset_v1.csv")


def load_corpus() -> list:
    """Load PDF corpus từ Day 18."""
    pdf_files = [
        os.path.join(DAY18_DATA, "Nghi_dinh_so_13-2023_ve_bao_ve_du_lieu_ca_nhan_508ee.pdf"),
        os.path.join(DAY18_DATA, "BCTC.pdf"),
    ]
    all_docs = []
    for pdf_path in pdf_files:
        if not os.path.exists(pdf_path):
            print(f"  ⚠️  Không tìm thấy: {pdf_path}")
            continue
        print(f"  Loading {os.path.basename(pdf_path)}...")
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        # Lọc trang có ít nhất 100 ký tự
        docs = [d for d in docs if len(d.page_content.strip()) > 100]
        all_docs.extend(docs)
        print(f"    → {len(docs)} pages")

    # Chunk nhỏ hơn để tránh OOM và improve quality
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(all_docs)
    print(f"  Total chunks sau split: {len(chunks)}")
    return chunks


def generate_testset(chunks: list, test_size: int = 50) -> pd.DataFrame:
    """Generate test set với RAGAS."""
    try:
        from ragas.testset import TestsetGenerator
        from ragas.testset.evolutions import simple, reasoning, multi_context
    except ImportError:
        # Ragas >= 0.2 API
        from ragas.testset.generator import TestsetGenerator
        from ragas.testset.evolutions import simple, reasoning, multi_context

    generator_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    critic_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    generator = TestsetGenerator.from_langchain(
        generator_llm=generator_llm,
        critic_llm=critic_llm,
        embeddings=embeddings,
    )

    print(f"\n  Generating {test_size} questions...")
    testset = generator.generate_with_langchain_docs(
        documents=chunks,
        test_size=test_size,
        distributions={
            simple: 0.5,
            reasoning: 0.25,
            multi_context: 0.25,
        },
        raise_exceptions=False,
    )

    df = testset.to_pandas()
    return df


def post_process(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa cột và lọc rows lỗi."""
    # Rename columns nếu cần
    rename_map = {
        "question": "question",
        "ground_truth": "ground_truth",
        "contexts": "contexts",
        "evolution_type": "evolution_type",
    }

    # Một số version RAGAS dùng tên khác
    if "ground_truth" not in df.columns and "reference" in df.columns:
        df = df.rename(columns={"reference": "ground_truth"})
    if "evolution_type" not in df.columns and "metadata" in df.columns:
        df["evolution_type"] = df["metadata"].apply(
            lambda x: x.get("evolution_type", "simple") if isinstance(x, dict) else "simple"
        )

    required_cols = ["question", "ground_truth", "contexts", "evolution_type"]
    for col in required_cols:
        if col not in df.columns:
            df[col] = "" if col != "contexts" else [[]]

    # Lọc rows rỗng
    df = df[df["question"].str.strip().astype(bool)]
    df = df.reset_index(drop=True)

    return df[required_cols]


def verify_distribution(df: pd.DataFrame):
    """Kiểm tra distribution."""
    print("\n  Distribution:")
    counts = df["evolution_type"].value_counts()
    total = len(df)
    for etype, cnt in counts.items():
        pct = cnt / total * 100
        print(f"    {etype}: {cnt} ({pct:.1f}%)")
    print(f"  Total: {total} questions")


def main():
    print("=" * 60)
    print("Phase A.1 — Synthetic Test Set Generation")
    print("=" * 60)

    print("\n[1/3] Loading corpus...")
    chunks = load_corpus()

    if len(chunks) < 10:
        print("❌ Không đủ corpus. Kiểm tra lại đường dẫn PDF.")
        sys.exit(1)

    print(f"\n[2/3] Generating testset (50 questions)...")
    df = generate_testset(chunks, test_size=50)

    print(f"\n[3/3] Post-processing...")
    df = post_process(df)
    verify_distribution(df)

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\n✅ Saved: {OUTPUT_CSV} ({len(df)} rows)")

    # Kiểm tra acceptance criteria
    assert len(df) >= 50, f"Cần ≥50 rows, có {len(df)}"
    required_cols = ["question", "ground_truth", "contexts", "evolution_type"]
    for col in required_cols:
        assert col in df.columns, f"Thiếu cột: {col}"
    print("✅ Acceptance criteria: PASS")


if __name__ == "__main__":
    main()

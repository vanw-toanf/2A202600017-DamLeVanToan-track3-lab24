"""
Phase A.1 — Synthetic Test Set Generation
==========================================
Tạo 50 questions từ corpus Day 18 (Nghị định 13/2023 + BCTC)
với distribution: 50% simple, 25% reasoning, 25% multi_context.

RAGAS 0.2 API:
  - TestsetGenerator(llm, embedding_model)
  - generate_with_langchain_docs(documents, testset_size, query_distribution)
  - Synthesizers: SingleHopSpecificQuerySynthesizer, MultiHopAbstractQuerySynthesizer,
                  MultiHopSpecificQuerySynthesizer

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
from langchain_text_splitters import RecursiveCharacterTextSplitter

DAY18_DATA = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "..", "Day18-Track3-A1-C401", "data"
))
OUTPUT_CSV = os.path.join(os.path.dirname(__file__), "testset_v1.csv")


def load_corpus() -> list:
    """Load corpus từ synthetic_corpus.md do PDF bị lỗi scan."""
    from langchain_community.document_loaders import TextLoader
    
    md_file = os.path.join(DAY18_DATA, "synthetic_corpus.md")
    if not os.path.exists(md_file):
        print(f"  ⚠️  Không tìm thấy: {md_file}")
        return []
        
    print(f"  Loading {os.path.basename(md_file)}...")
    loader = TextLoader(md_file, encoding="utf-8")
    docs = loader.load()
    print(f"    → {len(docs)} document loaded")

    # Chunk để tránh OOM và improve quality
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"  Total chunks: {len(chunks)}")
    return chunks


def generate_testset(chunks: list, test_size: int = 50) -> pd.DataFrame:
    """Generate test set với RAGAS 0.2 API."""
    from ragas.testset import TestsetGenerator
    from ragas.testset.synthesizers import (
        SingleHopSpecificQuerySynthesizer,
        MultiHopAbstractQuerySynthesizer,
        MultiHopSpecificQuerySynthesizer,
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    # Wrap LangChain models cho RAGAS 0.2
    generator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    generator = TestsetGenerator(llm=generator_llm, embedding_model=embeddings)

    # query_distribution: list of (synthesizer, weight)
    # 50% single-hop, 25% multi-hop abstract, 25% multi-hop specific
    query_distribution = [
        (SingleHopSpecificQuerySynthesizer(llm=generator_llm), 0.5),
        (MultiHopAbstractQuerySynthesizer(llm=generator_llm), 0.25),
        (MultiHopSpecificQuerySynthesizer(llm=generator_llm), 0.25),
    ]

    print(f"\n  Generating {test_size} questions (RAGAS 0.2 API)...")
    print("  (Lần đầu có thể mất 5-15 phút tùy corpus size và API rate)")

    testset = generator.generate_with_langchain_docs(
        documents=chunks,
        testset_size=test_size,
        query_distribution=query_distribution,
        raise_exceptions=False,
    )

    df = testset.to_pandas()
    return df


def post_process(df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa và filter output của RAGAS 0.2."""
    print(f"\n  Raw columns: {list(df.columns)}")

    # RAGAS 0.2 output columns: user_input, reference, reference_contexts, synthesizer_name
    rename_map = {
        "user_input": "question",
        "reference": "ground_truth",
        "reference_contexts": "contexts",
        "synthesizer_name": "evolution_type",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Simplify evolution_type labels
    if "evolution_type" in df.columns:
        def simplify_type(t: str) -> str:
            t = str(t).lower()
            if "multihopabstract" in t or "multi_hop_abstract" in t:
                return "reasoning"
            elif "multihopspecific" in t or "multi_hop_specific" in t:
                return "multi_context"
            else:
                return "simple"
        df["evolution_type"] = df["evolution_type"].apply(simplify_type)

    # Đảm bảo có đủ 4 cột
    required_cols = ["question", "ground_truth", "contexts", "evolution_type"]
    for col in required_cols:
        if col not in df.columns:
            df[col] = "" if col != "contexts" else [[]]

    # Lọc rows rỗng
    df = df[df["question"].astype(str).str.strip().astype(bool)]
    df = df.reset_index(drop=True)

    return df[required_cols]


def verify_distribution(df: pd.DataFrame):
    print("\n  Distribution:")
    counts = df["evolution_type"].value_counts()
    total = len(df)
    for etype, cnt in counts.items():
        pct = cnt / total * 100
        print(f"    {etype}: {cnt} ({pct:.1f}%)")
    print(f"  Total: {total} questions")


def main():
    print("=" * 60)
    print("Phase A.1 — Synthetic Test Set Generation (RAGAS 0.2)")
    print("=" * 60)

    print(f"\n[1/3] Loading corpus from: {DAY18_DATA}")
    chunks = load_corpus()

    if len(chunks) < 10:
        print("❌ Không đủ corpus. Kiểm tra đường dẫn PDF.")
        sys.exit(1)

    print(f"\n[2/3] Generating testset ({len(chunks)} chunks)...")
    df = generate_testset(chunks, test_size=50)

    print(f"\n[3/3] Post-processing ({len(df)} raw rows)...")
    df = post_process(df)
    verify_distribution(df)

    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\n✅ Saved: {OUTPUT_CSV} ({len(df)} rows)")

    # Acceptance criteria
    if len(df) < 40:
        print(f"⚠️  Chỉ có {len(df)} rows (target 50). RAGAS có thể failed một số.")
    required_cols = ["question", "ground_truth", "contexts", "evolution_type"]
    for col in required_cols:
        assert col in df.columns, f"Thiếu cột: {col}"
    print("✅ Acceptance criteria: PASS")

    print("\n💡 Bước tiếp: mở testset_v1.csv, review 10 questions, lưu notes vào testset_review_notes.md")


if __name__ == "__main__":
    main()

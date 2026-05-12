"""
RAG Adapter — Lab 24
====================
Wrapper nhẹ để import RAG pipeline từ Day 18 vào Lab 24.
Cung cấp hàm `query_rag(question) -> (answer, contexts)` thống nhất.
"""

import os
import sys

# ── Point Python tới Day 18 directory ─────────────────────────────────────────
DAY18_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Day18-Track3-A1-C401")
)
if DAY18_DIR not in sys.path:
    sys.path.insert(0, DAY18_DIR)

# ── Lazy-init: build pipeline một lần, cache lại ──────────────────────────────
_search = None
_reranker = None


def _init_pipeline():
    global _search, _reranker
    if _search is None:
        import config
        config.EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
        config.EMBEDDING_DIM = 384
        import src.m2_search
        src.m2_search.EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
        src.m2_search.EMBEDDING_DIM = 384
        import src.m5_enrichment
        class MockEnriched:
            def __init__(self, c):
                self.enriched_text = c.text if hasattr(c, "text") else c["text"]
                self.auto_metadata = c.metadata if hasattr(c, "metadata") else c.get("metadata", {})
        # Monkey-patch enrich_chunks to bypass slow OpenAI calls
        src.m5_enrichment.enrich_chunks = lambda chunks, methods=None: [MockEnriched(c) for c in chunks]
        import src.m3_rerank
        class DummyReranker:
            def rerank(self, query, documents, top_k=3):
                from src.m3_rerank import RerankResult
                return [RerankResult(text=d.get("text", ""), original_score=float(d.get("score", 0.0)), rerank_score=float(d.get("score", 0.0)), metadata=d.get("metadata", {}), rank=i) for i, d in enumerate(documents[:top_k], 1)]
        src.m3_rerank.CrossEncoderReranker = DummyReranker
        from src.pipeline import build_pipeline
        _search, _reranker, _ = build_pipeline()


def query_rag(question: str) -> tuple[str, list[str]]:
    """
    Chạy query qua RAG pipeline Day 18.

    Returns:
        (answer, contexts)  — answer: str, contexts: list[str]
    """
    _init_pipeline()
    from src.pipeline import run_query
    answer, contexts, _ = run_query(question, _search, _reranker)
    return answer, contexts


def get_pipeline():
    """Trả về (search, reranker) nếu cần dùng trực tiếp."""
    _init_pipeline()
    return _search, _reranker


if __name__ == "__main__":
    q = "Nghị định 13/2023 quy định về quyền của chủ thể dữ liệu như thế nào?"
    ans, ctx = query_rag(q)
    print(f"Q: {q}")
    print(f"A: {ans}")
    print(f"Contexts ({len(ctx)}): {ctx[0][:200]}...")

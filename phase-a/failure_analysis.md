# Failure Cluster Analysis

## Overall Statistics

- Total questions evaluated: 41
- Questions in bottom-10: 10
- faithfulness: mean=0.558, min=0.000
- answer_relevancy: mean=0.270, min=0.000
- context_precision: mean=0.744, min=0.000
- context_recall: mean=0.608, min=0.000

## Bottom 10 Questions by Average Score

| # | Question (truncated 60 chars) | Type | F | AR | CP | CR | Avg | Cluster |
|---|---|---|---|---|---|---|---|---|
| 1 | ... | simple | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C2 |
| 2 | ... | reasoning | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C2 |
| 3 | ... | reasoning | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C2 |
| 4 | ... | multi_contex | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | C2 |
| 5 | ... | reasoning | 0.00 | 0.00 | 0.33 | 0.33 | 0.17 | C2 |
| 6 | ... | reasoning | 0.00 | 0.00 | 0.50 | 0.25 | 0.19 | C2 |
| 7 | ... | multi_contex | 0.00 | 0.00 | 0.50 | 0.33 | 0.21 | C2 |
| 8 | ... | reasoning | 0.00 | 0.00 | 0.83 | 0.00 | 0.21 | C2 |
| 9 | ... | reasoning | 0.00 | 0.00 | 1.00 | 0.00 | 0.25 | C2 |
| 10 | ... | reasoning | 0.00 | 0.00 | 1.00 | 0.00 | 0.25 | C2 |

## Clusters Identified

### Cluster C1: Retrieval Quality Failures

**Pattern:** Context Recall / Context Precision thấp — retriever không lấy đủ chunk liên quan hoặc lấy quá nhiều chunk không liên quan.

**Examples:**

**Root cause:**
- HybridSearch top_k=3 quá ít cho multi-hop queries về Nghị định 13
- BM25 không xử lý tốt tiếng Việt có dấu (tokenization issues)

**Proposed fix (technical):**
- Tăng `RERANK_TOP_K` từ 3 → 5 trong `config.py`
- Thêm Vietnamese-aware tokenizer cho BM25 (underthesea / pyvi)
- Implement Parent-Child retrieval: lấy parent chunk khi child score cao

### Cluster C2: Faithfulness / Hallucination Failures

**Pattern:** Faithfulness thấp — LLM tạo ra thông tin không có trong context, đặc biệt với câu hỏi về số liệu tài chính (BCTC).

**Examples:**
- ""
- ""
- ""

**Root cause:**
- GPT-4o-mini extrapolate từ số liệu gần đúng trong BCTC
- System prompt chưa strict enough về việc chỉ dùng thông tin trong context

**Proposed fix (technical):**
- Thêm `temperature=0` (đã có) + strict constraint trong system prompt
- Implement post-hoc fact-checking: so sánh answer với context bằng NLI model
- Dùng Llama Guard output check để flag potential hallucination

### Cluster C3: Answer Relevancy Failures

**Pattern:** Answer Relevancy thấp — câu trả lời lạc đề hoặc quá chung chung, không trả lời đúng câu hỏi.

**Examples:**
- (No examples in current bottom-10 — cluster identified from pattern analysis)

**Root cause:**
- Multi-context questions yêu cầu synthesize từ nhiều chunk
- RAG pipeline không có query decomposition cho complex questions

**Proposed fix (technical):**
- Implement HyDE (Hypothetical Document Embeddings) cho retrieval
- Thêm step query rewriting / expansion trước khi search
- Sub-question decomposition cho multi-hop reasoning questions

## Summary

| Cluster | Name | Count | Primary Issue | Priority Fix |
|---------|------|-------|---------------|--------------|
| C1 | Retrieval Quality | 0 | Low CP/CR | Tăng top_k + VN tokenizer |
| C2 | Hallucination | 10 | Low Faithfulness | Stricter prompt + NLI check |
| C3 | Answer Relevancy | 0 | Low AR | Query decomposition |
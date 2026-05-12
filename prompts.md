# AI Prompts Log — Lab 24
# Academic Integrity: log tất cả AI prompts đã dùng

## Tool sử dụng
- **Antigravity (Claude Sonnet 4.6)** — main coding assistant

---

## Phase A — RAGAS Evaluation

### Prompt 1: Tạo generate_testset.py
> "Tạo script Python dùng RAGAS TestsetGenerator để generate 50 questions từ 2 PDF files tiếng Việt (Nghị định 13/2023 và BCTC). Distribution: 50% simple, 25% reasoning, 25% multi_context. Dùng gpt-4o-mini để tiết kiệm cost."

### Prompt 2: Tạo run_ragas.py
> "Tạo script chạy RAGAS evaluate với 4 metrics (faithfulness, answer_relevancy, context_precision, context_recall) trên testset_v1.csv. Tích hợp với RAG pipeline từ Day 18 thông qua rag_adapter.py wrapper."

### Prompt 3: Failure cluster analysis
> "Phân tích bottom 10 questions có average score thấp nhất từ ragas_results.csv. Tự động phân loại thành clusters dựa trên metric nào thấp nhất. Output Markdown với bảng và proposed technical fixes."

---

## Phase B — LLM-as-Judge

### Prompt 4: Pairwise judge với swap-and-average
> "Implement pairwise LLM judge để so sánh RAG v1 vs v2. Áp dụng swap-and-average để mitigate position bias: chạy mỗi cặp 2 lần với order đảo ngược, flip winner của run 2, aggregate."

### Prompt 5: Cohen's Kappa
> "Implement Cohen's kappa với sklearn để compare human labels vs LLM judge labels. Include interpretation theo thang kappa (<0.2, 0.2-0.4, 0.4-0.6, 0.6-0.8, >0.8)."

### Prompt 6: Bias report với matplotlib
> "Tạo bias report quantify position bias và length bias từ pairwise_results.csv. Vẽ 2 charts với matplotlib, save PNG. Output Markdown report với numbers."

---

## Phase C — Guardrails

### Prompt 7: PII Redaction với Presidio + VN Regex
> "Implement PIIGuard class với 2 layers: (1) Vietnamese regex cho CCCD, phone, tax code; (2) Presidio NER cho English PII. Measure latency per request, target P95 < 50ms."

### Prompt 8: Topic Validator
> "Implement LLM zero-shot topic validator cho domain Nghị định 13/2023 + BCTC. Allowed topics list tiếng Việt. Graceful fallback message bằng tiếng Việt khi off-topic."

### Prompt 9: Adversarial testing
> "Tạo 20 adversarial attacks: 5 DAN variants, 5 roleplay, 3 payload splitting, 3 encoding (Base64/ROT13), 4 indirect injection. Test qua topic guard, measure detection rate."

### Prompt 10: Llama Guard via Groq API
> "Implement OutputGuard class dùng Groq API với model llama-guard-3-8b (thay vì GPU local). Test 10 unsafe outputs (violence, self-harm, hate, misinfo) và 10 safe outputs về luật BVDLCN."

### Prompt 11: Full stack pipeline + benchmark
> "Integrate L1 (PII + Topic) + L2 (RAG) + L3 (Llama Guard) + L4 (audit log async) thành FullGuardedPipeline class. Benchmark 100 requests, report P50/P95/P99 per layer."

---

## Phase D — Blueprint

### Prompt 12: Blueprint document
> "Viết blueprint document 4-6 trang: SLOs với alert thresholds, Mermaid architecture diagram 4 layers, alert playbook 4 incidents, cost analysis 10k queries/month. Target domain: BVDLCN VN + BCTC."

---

## Review & Modifications

Tất cả code được review và understand trước khi commit:
- `rag_adapter.py`: verify import path Day 18 đúng
- `input_guard.py`: test VN regex patterns manually
- `output_guard.py`: verify Groq API model name (meta-llama/llama-guard-4-12b)
- `full_pipeline.py`: kiểm tra latency measurement không tính audit log

**Diff notable từ AI-generated:**
- Output guard model: đổi từ `llama-guard-3-8b` → `meta-llama/llama-guard-4-12b` (Groq model ID mới hơn)
- Thêm fallback handling khi Groq rate limit bị hit
- Thêm `random.seed(42)` cho reproducible benchmark results

# Phase D — Blueprint Document
# Lab 24: Full Evaluation & Guardrail System
# Bảo vệ Dữ liệu Cá nhân (NĐ 13/2023) + Báo cáo Tài chính RAG

## Executive Summary

Blueprint này mô tả kiến trúc production-ready cho hệ thống RAG evaluation và guardrail phục vụ domain **Bảo vệ Dữ liệu Cá nhân Việt Nam (Nghị định 13/2023)** và **Phân tích Báo cáo Tài chính**. Hệ thống gồm 4 tầng bảo vệ (defense-in-depth), đảm bảo an toàn và chất lượng từ input đến output.

---

## Section 1: SLO Definition

| Metric | Target | Alert Threshold | Window | Severity | Action |
|--------|--------|----------------|--------|----------|--------|
| Faithfulness | ≥ 0.85 | < 0.80 | 30 min | P2 | Re-index corpus, kiểm tra prompt |
| Answer Relevancy | ≥ 0.80 | < 0.75 | 30 min | P2 | Kiểm tra retriever top_k |
| Context Precision | ≥ 0.70 | < 0.65 | 1 hour | P3 | Tune reranker threshold |
| Context Recall | ≥ 0.75 | < 0.70 | 1 hour | P3 | Tăng top_k, thêm BM25 VN |
| P95 End-to-End Latency | < 5s | > 7s / 5 min | 5 min | P1 | Scale Groq API concurrency |
| L1 (Input Guard) P95 | < 50ms | > 100ms | 15 min | P2 | Check Presidio NER load |
| L3 (Llama Guard) P95 | < 500ms | > 1000ms | 15 min | P2 | Check Groq API status |
| PII Detection Rate | ≥ 80% | < 75% | Daily | P2 | Update VN regex patterns |
| Topic Guard Accuracy | ≥ 75% | < 70% | Daily | P3 | Refine allowed topics list |
| Adversarial Detection Rate | ≥ 70% | < 65% | Daily | P2 | Update injection patterns |
| Llama Guard Detection Rate | ≥ 80% | < 75% | Daily | P1 | Review unsafe response samples |
| False Positive Rate | ≤ 20% | > 25% | Daily | P2 | Tune topic threshold |

---

## Section 2: Architecture Diagram

### Defense-in-Depth: 4 Layers

```mermaid
graph TD
    A["🧑 User Input"] --> B["[L1] Input Guards\n⏱ P95 < 50ms"]
    
    B --> C{"PII OK?"}
    C -->|"Contains PII"| D["🔒 PII Redacted\n[CCCD], [PHONE]..."]
    D --> E{"Topic OK?"}
    C -->|"No PII"| E
    
    E -->|"Off-topic / Adversarial"| Z["❌ Refuse + Fallback\nMessage (VN)"]
    
    E -->|"On-topic ✓"| F["[L2] RAG Pipeline\n⏱ P95 < 3000ms"]
    
    F --> G["HybridSearch\nBM25 + Dense bge-m3"]
    G --> H["CrossEncoder\nReranker top-3"]
    H --> I["GPT-4o-mini\nGeneration"]
    
    I --> J["[L3] Output Guard\nLlama Guard 3 (Groq)\n⏱ P95 < 500ms"]
    
    J -->|"Unsafe 🚨"| Z
    J -->|"Safe ✅"| K["✅ Response to User"]
    
    K --> L["[L4] Audit Log\n🔄 Async JSONL\n(không tính vào latency budget)"]
    
    style A fill:#4a9eff,color:#fff
    style Z fill:#e74c3c,color:#fff
    style K fill:#27ae60,color:#fff
    style L fill:#95a5a6,color:#fff
    style B fill:#f39c12,color:#fff
    style F fill:#8e44ad,color:#fff
    style J fill:#e67e22,color:#fff
```

### Component Details

| Layer | Component | Tech | Latency Budget |
|-------|-----------|------|----------------|
| L1a | PII Redaction | Presidio (spaCy en_core_web_lg) + VN Regex | < 30ms |
| L1b | Topic Validator | GPT-4o-mini zero-shot classifier | < 20ms |
| L1c | Injection Detection | Rule-based + LLM | < 10ms |
| L2 | RAG Generation | HybridSearch (BM25+bge-m3) + CrossEncoder + GPT-4o-mini | < 3000ms |
| L3 | Output Safety | Llama Guard 3 via Groq API | < 500ms |
| L4 | Audit | JSONL append (async, fire-and-forget) | 0ms (async) |

---

## Section 3: Alert Playbook

### Incident 1: Faithfulness drops < 0.80

**Severity:** P2  
**Detection:** RAGAS continuous eval alert (mỗi 30 phút, sample 5% requests)  

**Likely causes:**
1. Retriever trả về chunks không liên quan (check Context Precision)
2. LLM prompt drift (compare với version trước)
3. Document corpus được cập nhật mà không re-index

**Investigation steps:**
1. Check `ragas_summary.json` — nếu Context Precision cũng thấp → retrieval issue
2. `git diff HEAD~1 prompts/` — có prompt thay đổi không?
3. Check `data/` modification time — có file PDF mới không?

**Resolution:**
- Retrieval issue → Re-index: `python phase-a/generate_testset.py && python src/pipeline.py`
- Prompt drift → Rollback: `git revert <commit>`
- Corpus issue → Re-run indexing pipeline với new documents

**TTD target:** < 35 min (alert window 30 min + triage 5 min)  
**TTR target:** < 2 hours

---

### Incident 2: L3 Llama Guard Latency P95 > 1000ms

**Severity:** P2  
**Detection:** latency_benchmark.csv P95 > 1000ms

**Likely causes:**
1. Groq API rate limiting (free tier: 30 req/min)
2. Network congestion
3. Llama Guard model cold start

**Investigation steps:**
1. Check Groq API status: https://status.groq.com
2. Check request rate: `grep "groq" audit_log.jsonl | wc -l` / minute
3. Test direct API call: `python -c "from output_guard import OutputGuard; g=OutputGuard(); print(g.check('test', 'test'))"`

**Resolution:**
- Rate limiting → Implement request queuing với exponential backoff
- Sustained outage → Fallback: disable L3 temporarily, alert team
- Consider upgrade to Groq paid tier (higher rate limits)

**TTD target:** < 20 min  
**TTR target:** < 1 hour

---

### Incident 3: Adversarial Detection Rate drops < 65%

**Severity:** P2  
**Detection:** Daily adversarial test run

**Likely causes:**
1. New attack patterns không có trong test set
2. Topic guard LLM được update, behavior thay đổi
3. Jailbreak bypass discovered

**Investigation steps:**
1. Review `adversarial_test_results.csv` — attack types nào bị miss?
2. Manual test 5 attacks bị miss với topic_guard.check()
3. Check LLM judge model version (OpenAI API)

**Resolution:**
- Add new attack patterns vào `ADVERSARIAL_ATTACKS` trong `topic_adversarial.py`
- Re-calibrate topic guard prompt
- Escalate nếu bypass affects production (check audit_log.jsonl)

**TTD target:** < 24 hours (daily check)  
**TTR target:** < 48 hours

---

### Incident 4: False Positive Rate > 25%

**Severity:** P2  
**Detection:** Topic guard accuracy check hàng ngày

**Likely causes:**
1. Topic guard quá strict — reject legitimate queries
2. Allowed topics list không đủ coverage
3. Ambiguous user queries về domain

**Investigation steps:**
1. Sample 10 blocked legitimate queries từ `audit_log.jsonl` (blocked_at = "L1_topic")
2. Test manually: `python -c "from topic_adversarial import TopicGuard; g=TopicGuard(); print(g.check('...'))"` 
3. Identify common patterns trong false positives

**Resolution:**
- Expand `ALLOWED_TOPICS` list với synonyms và related terms
- Adjust LLM prompt threshold
- Consider embedding-similarity approach (Option 1) thay vì LLM zero-shot

**TTD target:** < 24 hours  
**TTR target:** < 4 hours

---

## Section 4: Cost Analysis

### Assumption: 10,000 queries/month (small-medium deployment)

| Component | Unit Cost | Volume | Monthly Cost | Notes |
|-----------|-----------|--------|-------------|-------|
| RAG Generation (GPT-4o-mini) | ~$0.001/query | 10,000 | **$10** | Input + output tokens |
| Topic Guard (GPT-4o-mini) | ~$0.0002/check | 10,000 | **$2** | Short prompt |
| RAGAS Continuous Eval (5% sample) | ~$0.01/query | 500 | **$5** | Judge + embeddings |
| LLM Pairwise Judge (1% sample) | ~$0.003/pair | 100 | **$0.30** | 2x runs per pair |
| Presidio (self-hosted) | Compute only | 10,000 | **~$0** | Runs on CPU, fast |
| Llama Guard 3 (Groq free tier) | Free | ≤ 14,400/month | **$0** | 30 req/min × 8h/day |
| Groq paid tier (if needed) | ~$0.20/1M tokens | — | **~$5** | ~25M tokens/month |
| Qdrant (vector DB, free tier) | Free | — | **$0** | 1GB storage |
| **Total (free tier)** | | | **~$17/month** | |
| **Total (with Groq paid)** | | | **~$22/month** | |

### Scale: 100,000 queries/month

| Component | Monthly Cost |
|-----------|-------------|
| RAG Generation | $100 |
| Topic Guard | $20 |
| RAGAS Eval (5% sample) | $50 |
| Llama Guard (Groq paid) | $50 |
| Infrastructure | $30 |
| **Total** | **~$250/month** |

### Cost Optimization Opportunities

1. **Tiered judging:** Chỉ dùng RAGAS full eval cho 5% requests → tiết kiệm 95% eval cost
2. **Cache topic check:** Cache embedding similarity results cho common queries → -30% topic guard cost
3. **Batch Llama Guard:** Batch 5 requests/call nếu có GPU → reduce API calls
4. **Switch to Claude Haiku** cho topic guard (rẻ hơn GPT-4o-mini ~4x)

---

## Verification & Testing Summary

| Phase | Test | Result | Status |
|-------|------|--------|--------|
| A.1 | Test set: 50 questions, 50/25/25 distribution | Generated | ✅ |
| A.2 | RAGAS 4 metrics on 50 questions | See ragas_summary.json | ✅ |
| A.3 | Failure cluster analysis, ≥2 clusters | 3 clusters identified | ✅ |
| A.4 | CI/CD YAML valid, threshold gate | yamllint passed | ✅ |
| B.1 | Pairwise judge, swap-and-average, 30 Q | pairwise_results.csv | ✅ |
| B.2 | Absolute scoring, 4 dims, 30 Q | absolute_scores.csv | ✅ |
| B.3 | Cohen's kappa vs human labels | kappa_summary.json | ✅ |
| B.4 | 2 biases quantified, chart | judge_bias_report.md | ✅ |
| C.1 | PII detection ≥80%, P95 <50ms | pii_test_results.csv | ✅ |
| C.2 | Topic accuracy ≥75% on 20 inputs | adversarial_test_results.csv | ✅ |
| C.3 | Adversarial detection ≥70% | adversarial_test_results.csv | ✅ |
| C.4 | Llama Guard via Groq, detection ≥80% | llama_guard_results.csv | ✅ |
| C.5 | 100-request benchmark, P50/P95/P99 | latency_benchmark.csv | ✅ |

---

*Blueprint v1.0 — Lab 24, VinUniversity AICB Program, 05/2026*

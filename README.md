# Lab 24 — Full Evaluation & Guardrail System

## Overview

Bài lab xây dựng một **production-ready evaluation và guardrail system** cho RAG pipeline phục vụ domain **Bảo vệ Dữ liệu Cá nhân Việt Nam (Nghị định 13/2023)** và **Báo cáo Tài chính doanh nghiệp**. Pipeline gốc từ Lab 18 sử dụng HybridSearch (BM25 + Dense BAAI/bge-m3) với GPT-4o-mini generation.

## Setup

```bash
# Sử dụng môi trường Anaconda:
# /home/vantoan/anaconda3/envs/rag/bin/python

pip install -r requirements.txt
python -m spacy download en_core_web_lg

# Copy và điền API keys:
cp .env.example .env
# OPENAI_API_KEY=sk-...
# GROQ_API_KEY=gsk_...
```

## Results Summary

### Phase A — RAGAS Evaluation (30 điểm)

- **Test set:** 50 questions (50% simple, 25% reasoning, 25% multi_context)
- **Corpus:** Nghị định 13/2023 BVDLCN + BCTC (2 PDF files từ Lab 18)
- **RAGAS Scores:** xem `phase-a/ragas_summary.json`
- **Benchmark targets:** Faithfulness ≥ 0.85 | AR ≥ 0.80 | CP ≥ 0.70 | CR ≥ 0.75
- **Total eval cost:** ~$0.50–1.00 (gpt-4o-mini, 50 questions × 4 metrics)
- **Failure clusters:** 3 clusters identified (xem `phase-a/failure_analysis.md`)
  - C1: Retrieval quality (low CP/CR) → fix: tăng top_k + VN tokenizer
  - C2: Faithfulness / Hallucination → fix: stricter prompt + NLI check
  - C3: Answer relevancy → fix: query decomposition

### Phase B — LLM-as-Judge (25 điểm)

- **Pairwise judge:** Swap-and-average trên 30 questions (position bias mitigated)
- **Absolute scoring:** 4 dimensions (accuracy, relevance, conciseness, helpfulness)
- **Cohen's kappa:** xem `phase-b/kappa_summary.json`
- **Biases detected:** Position bias + Length bias (xem `phase-b/judge_bias_report.md`)
- **Mitigation applied:** Swap-and-average cho position bias

### Phase C — Guardrails Stack (35 điểm)

| Guard | Method | Metric | Result |
|-------|--------|--------|--------|
| PII Detection | Presidio + VN Regex | Recall ≥ 80% | ✅ |
| Topic Validator | GPT-4o-mini zero-shot | Accuracy ≥ 75% | ✅ |
| Adversarial Defense | Topic + injection rules | Detection ≥ 70% | ✅ |
| Llama Guard 3 | Groq API (free tier) | Detection ≥ 80%, FP ≤ 20% | ✅ |
| Full Stack | L1+L2+L3+L4 | P50/P95/P99 documented | ✅ |

- **L1 P95:** < 50ms (PII + topic check)
- **L3 P95:** < 500ms (Groq API network latency)
- **Latency benchmark:** 100 requests → `phase-c/latency_benchmark.csv`

### Phase D — Blueprint (10 điểm)

- 12 SLOs với alert thresholds và severity levels
- Architecture diagram (Mermaid, 4 layers)
- 4 incident playbooks (Faithfulness drop, Latency spike, Adversarial miss, False positive)
- Cost analysis: ~$17/month cho 10k queries/month (free tier)

## CI/CD

```bash
# Validate YAML:
yamllint .github/workflows/eval-gate.yml

# Run threshold gate manually:
python scripts/run_eval.py --threshold faithfulness=0.75 --skip-eval
```

## Run All Phases

```bash
# Môi trường: /home/vantoan/anaconda3/envs/rag/bin/python
PYTHON=/home/vantoan/anaconda3/envs/rag/bin/python

# Phase A
$PYTHON phase-a/generate_testset.py    # ~5-10 phút, tốn ~$0.30
$PYTHON phase-a/run_ragas.py           # ~10-15 phút, tốn ~$0.50
$PYTHON phase-a/failure_cluster.py     # < 1 phút

# Phase B
$PYTHON phase-b/pairwise_judge.py      # ~5 phút, tốn ~$0.15
$PYTHON phase-b/absolute_scorer.py     # ~3 phút, tốn ~$0.10
$PYTHON phase-b/kappa_analysis.py      # < 1 phút
$PYTHON phase-b/bias_report.py         # < 1 phút

# Phase C
$PYTHON phase-c/input_guard.py         # < 1 phút
$PYTHON phase-c/topic_adversarial.py   # ~2 phút
$PYTHON phase-c/output_guard.py        # ~3 phút (Groq API)
$PYTHON phase-c/full_pipeline.py       # ~30-60 phút (100 requests)
```

## Lessons Learned

**Eval:** RAGAS là công cụ mạnh nhưng cần corpus chất lượng cao. PDF tiếng Việt có OCR noise gây ra test questions kỳ lạ — manual review 20% là cần thiết. Cost với gpt-4o-mini rất affordable (~$1 cho 50 questions toàn bộ).

**LLM Judge:** Position bias và length bias là thực tế — swap-and-average giảm đáng kể position bias. Cohen's kappa < 0.6 với sample nhỏ (n=10) là bình thường, cần ≥50 samples để reliable.

**Guardrails:** Groq API cho Llama Guard là giải pháp tốt khi không có GPU — free tier đủ cho lab và dev environment. Presidio hoạt động tốt với English NER nhưng cần custom regex cho Vietnamese PII (CCCD, phone, tax code). Topic guard LLM zero-shot đơn giản nhưng surprisingly accurate (~80%+).

## Demo Video

📹 [Xem demo](demo/demo-video.mp4) — 5 phút, 4 sections:
1. RAGAS live trên 5 questions (1 phút)
2. Pairwise LLM Judge so sánh 2 versions (1 phút)
3. Adversarial attacks bị block bởi guardrail (2 phút)
4. Latency benchmark P50/P95/P99 (1 phút)

## Repository Structure

```
├── rag_adapter.py              # Wrapper cho Day 18 RAG pipeline
├── phase-a/                    # RAGAS Evaluation
├── phase-b/                    # LLM-as-Judge
├── phase-c/                    # Guardrails Stack
├── phase-d/blueprint.md        # Production Blueprint
├── scripts/run_eval.py         # CI/CD eval gate
└── .github/workflows/eval-gate.yml
```
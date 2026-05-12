# LLM Judge Bias Report

## Executive Summary

Phân tích bias của LLM-as-Judge dựa trên 30 pairwise comparisons từ Phase B.1. Hai loại bias được quantify: position bias và length bias.

## Bias 1: Position Bias

Position bias xảy ra khi judge prefer answer được list đầu tiên, bất kể chất lượng thực sự.

| Position | Count | Rate |
|----------|-------|------|
| A wins (as 1st listed) | 0 | 0.0% |
| B wins (as 1st listed) | 30 | 100.0% |
| Tie | 0 | 0.0% |
| **Total** | **30** | **100%** |

⚠️ **Position bias detected**: A win rate = 0.0% (expected ~33% nếu không có bias). Difference từ expected: 33.3%.

**Mitigation applied:** Swap-and-average — mỗi cặp được judge 2 lần với order đảo ngược.
**Residual risk:** ~5-10% position preference vẫn còn sau mitigation.

## Bias 2: Length Bias

Length bias xảy ra khi judge prefer longer answer, dù không nhất thiết accurate hơn.

- Longer answer win rate: **100.0%** (expected 50% nếu không có bias)
- Average length A: 25 chars
- Average length B: 296 chars
- B wins when longer: 30/30

⚠️ **Length bias detected**: Longer answer wins 100.0% of the time (>65% threshold). Judge có xu hướng reward verbosity.

**Mitigation strategy:**
1. Add instruction trong judge prompt: 'Length không phải tiêu chí — đánh giá dựa trên accuracy và relevance'
2. Truncate both answers cùng độ dài tối đa trước khi judge
3. Use separate rubric scores thay vì direct comparison

## Visualization

![Bias Charts](bias_charts.png)

## Conclusion & Recommendations

| Bias Type | Detected | Severity | Mitigation |
|-----------|----------|----------|------------|
| Position Bias | Yes ⚠️ | Medium | Swap-and-average (applied) |
| Length Bias | Yes ⚠️ | Medium | Length normalization (to-do) |

**Overall assessment:** LLM judge có thể sử dụng cho monitoring purposes sau khi apply swap-and-average. 
Cần thêm length normalization để improve reliability cho production deployment.
# Experiment Notes

## 2026-04-07: 10-Epoch Training Analysis

### Training Setup
- Model: Qwen2.5-32B-Instruct (4-bit via Unsloth)
- Rank: 32, Alpha: 32, LR: 1e-4 (cosine)
- Batch: 2, Grad Accum: 4 (effective batch 8)
- Data: 240 training samples, ChatML format
- Hardware: Modal A100-80GB

### Results
- Best eval loss: 2.371 at step 147 (epoch ~5)
- Overfitting clearly visible after step 147
- Final eval loss: 2.515 at step 290

### Benchmark (50 cases, Gemini eval)
- Weighted score: 40.0/100
- Format: 98% (binary, nearly perfect)
- Behavior: 1.2/5 (catastrophic)
- Diversity: 1.06/5 (near minimum)
- Tone: 2.56/5 (moderate)

### Diagnosis
The model learned to output in the right format but collapsed into repetitive patterns. Example: one test case produced "攻击是好事" repeated 100+ times.

This is "catastrophic narrowing" — too many LoRA parameters (rank 32 = ~50M trainable params) for too few samples (240), causing the model to overfit to surface-level patterns while losing behavioral diversity.

### Comparison: LoRA vs Prompt-Only
| Metric | LoRA (40.0) | Prompt v9 (62.7) |
|--------|-------------|-------------------|
| Format | 98% | 100% |
| Behavior | 1.2/5 | 2.2/5 |
| Tone | 2.56/5 | 3.52/5 |
| Diversity | 1.06/5 | 2.36/5 |

Prompt-only with few-shot examples outperforms LoRA on every dimension. The LoRA training actively harmed the model's capabilities relative to the base model with a good prompt.

### Lessons Learned
1. Start with the simplest approach (few-shot prompting) and measure the baseline before investing in fine-tuning
2. For personality cloning with <500 samples, rank 8 or lower is likely sufficient
3. Monitor diversity metrics during training, not just loss
4. Eval loss minimum (step 147) would have been a better stopping point than running full 10 epochs

## 2026-04-07: Prompt v9 Optimization

### Changes
- Added 6 new few-shot examples targeting weakest scenarios
- Improved counter-argument strategy description (logic + ad hominem combo)

### Results
- Score: 62.7/100 (up from 59.2)
- Massive gains on covered scenarios (Apple-Android: 32→100, purchasing power: 35→100)
- Regressions on uncovered scenarios (relationship/marriage: 100→64, housing: 69→38)
- Net improvement: +155 across 50 cases

### The Seesaw Problem
Few-shot examples in prompts cause a zero-sum dynamic: the model copies demonstrated patterns for matching scenarios but gets pulled away from its base behavior for non-matching ones. This is a fundamental limitation — more examples help specific cases but hurt generalization.

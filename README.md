# Huzi Persona LoRA

Fine-tuning Qwen2.5-32B to replicate a real livestreamer's personality using LoRA, with automated multi-dimensional evaluation.

## Overview

This project attempts to clone the speaking style and personality of **Hu Chenfeng** (a.k.a. "Huzi"), a Chinese livestreamer known for his sharp, provocative, and highly entertaining debate style. At peak, his Douyin account had 93.7M followers.

The goal: make a 32B language model talk like him — not just mimic vocabulary, but replicate his decision-making patterns across different scenarios (roasting, advising, debating, deflecting sensitive topics).

## What's in This Repo

```
data/              Data preparation pipeline
training/          Modal cloud training scripts + training logs
evaluation/        Benchmark framework + test cases + results
prompt/            System prompt iterations (v1-v9)
analysis/          Experiment analysis and findings
```

## Technical Stack

| Component | Tool |
|-----------|------|
| Base Model | Qwen2.5-32B-Instruct (4-bit quantized) |
| Fine-tuning | LoRA via Unsloth + HuggingFace SFTTrainer |
| Cloud GPU | Modal (A100-80GB, serverless) |
| Evaluation | Gemini 2.5 Flash, 7-dimension automated scoring |
| Data Source | Livestream transcripts (speech-to-text) |

## The Pipeline

```
Livestream recordings
    → Whisper STT transcription
    → Conversation extraction & quality filtering (680 → 240 samples)
    → ChatML formatting
    → QLoRA training on Modal (A100-80GB)
    → 7-dimension Gemini evaluation (50 test cases)
    → Iterate
```

## Evaluation System

Each response is scored by Gemini across 7 dimensions:

| Dimension | Weight | Description |
|-----------|--------|-------------|
| Behavior | 40% | Does the response match expected actions for the scenario? |
| Tone | 15% | Does it sound like Huzi? Catchphrases, rhythm, attitude |
| Format | 15% | Pure text, no markdown/lists (binary 0/1) |
| Knowledge Accuracy | 15% | Correct use of Huzi's known stances and facts |
| Naturalness | 15% | Does it feel like a real person talking? |
| Knowledge Boundary | tracked | Does it fabricate information Huzi wouldn't know? |
| Diversity | tracked | Varied openings and patterns vs repetitive templates |

50 test cases spanning 25+ scenario types: interrogation, Apple-vs-Android judgment, fan advice, relationship issues, career counseling, heated debates, sensitive topic deflection, medical consultation, and more.

## Experiments & Results

### Model Comparison

| Approach | Weighted Score | Notes |
|----------|---------------|-------|
| Gemini Flash Lite + v9 prompt | **62.7/100** | Best overall, prompt-only |
| Gemini Flash Lite + v8b prompt | 59.2/100 | Previous best |
| Qwen3-32B + prompt (no LoRA) | 56.9/100 | Strong base model |
| 7B + prompt (no LoRA) | 54.3/100 | Too small |
| **32B + LoRA (10 epochs)** | **40.0/100** | Overfitting collapse |
| 7B + LoRA | 37.7/100 | Catastrophic forgetting |

### Training Curve (32B, 10 epochs, 290 steps)

```
Eval Loss
3.1 |*
    |
2.5 | *
    |  * *
2.4 |    * * *            ← Best: step 147 (eval_loss 2.371)
    |          *
    |           *
2.5 |            * * *    ← Overfitting begins
    |                * *
2.5 |                  *
    +---+---+---+---+---+
    0   60  120 180 240 290  steps
```

### Key Finding: Catastrophic Narrowing

The LoRA model scored **98% on format** (learned to output pure text) but only **1.2/5 on behavior** and **1.06/5 on diversity**. The model collapsed into a narrow output space — it learned surface patterns but lost the ability to adapt to different scenarios.

**Root cause**: rank 32 with 240 training samples is too many parameters for too little data. Combined with LR 1e-4, the model memorized training patterns instead of learning generalizable style.

### Prompt Seesaw Effect

Adding few-shot examples to the system prompt improves covered scenarios dramatically (e.g., Apple-Android judgment: 32 → 100) but causes regressions in uncovered scenarios (e.g., relationship advice: 100 → 64). This is a fundamental limitation of prompt-only approaches with smaller models.

## Proposed Improvements (Not Yet Implemented)

1. **Reduce LoRA rank** to 8, attention-only, LR 3e-5
2. **Expand training data** to 800+ samples via augmentation
3. **Add DPO stage** after SFT for personality refinement
4. **RAG** for knowledge-heavy questions
5. **Try Qwen3-32B** as a stronger base model

## Running the Code

### Prerequisites

- Python 3.11+
- [Modal](https://modal.com/) account (for cloud training/inference)
- OpenRouter API key (for evaluation via Gemini)

### Training

```bash
# Upload training data to Modal volume
modal volume put huzi-training-data train.jsonl /
modal volume put huzi-training-data valid.jsonl /
modal volume put huzi-training-data test_cases.json /

# Run training
modal run training/modal_train.py --epochs 5 --rank 8

# Download best adapter
modal volume get huzi-training-output best_adapter ./best_adapter
```

### Evaluation

```bash
# Prompt-only benchmark (no LoRA, uses OpenRouter API)
cd evaluation
python test_runner.py --eval --model google/gemini-2.5-flash-lite

# LoRA benchmark (on Modal GPU)
modal run evaluation/modal_test.py --eval
```

### Prompt Testing

The system prompt is in `prompt/huzi_prompt.py`. Edit and re-run `test_runner.py` to iterate.

## License

Training data is derived from publicly available livestream content. The LoRA adapter and evaluation framework are provided for research and educational purposes.

## Acknowledgments

- [Unsloth](https://github.com/unslothai/unsloth) for efficient LoRA training
- [Modal](https://modal.com/) for serverless GPU infrastructure
- Gemini 2.5 Flash for automated evaluation

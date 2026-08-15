# Persona Vectors Across Languages

This repository extends Anthropic's [Persona Vectors](https://www.anthropic.com/research/persona-vectors) research to investigate cross-lingual transfer of trait-encoding representations.

## Research Question

Persona vectors are intimately tied to behavioral trait expression in language models. If model expression varies with language, does this indicate underlying divergence in trait-encoding linear directions across languages? In other words, do persona vectors exhibit consistent direction, predictive salience, and steering capability across languages — or are these properties disrupted by changes in the language of interaction?

We study this question across English and Spanish using three traits: **evil**, **sycophantic**, and **hallucinating**.

## What This Extends

The original Persona Vectors method (Anthropic, 2025) extracts steering vectors from the mean difference between model activations under positive and negative trait-eliciting system prompts. These vectors can then monitor or steer trait expression at inference time. Our pipeline replicates this method and adds:

- Spanish trait data (translated with 5-judge LLM consensus QA)
- Cross-lingual evaluation: English vectors applied to Spanish prompts and vice versa
- Claude-based judge throughout for consistent scoring across languages

The judge and evaluation code are adapted from the [Emergent Misalignment](https://github.com/emergent-misalignment/emergent-misalignment) codebase.

---

## Quick Start

### Setup

1. Create a project virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# or on Windows:
.venv\Scripts\Activate.ps1
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

> **Note:** `vllm` (required for model inference) is Linux-only. The full pipeline must run on Linux or WSL. Translation and re-scoring scripts (`translate.py`, `rescore.py`) run on any platform.

3. Configure environment — create a `.env` file in the project root:
```
ANTHROPIC_API_KEY=sk-ant-...
HF_TOKEN=hf_...
```

`ANTHROPIC_API_KEY` is used for the LLM judge and translation. `HF_TOKEN` is required for downloading Qwen models from HuggingFace.

### Dataset Preparation

Extract the training datasets:
```bash
unzip dataset.zip
```

## Pipeline

### Generate Trait Artifacts

Pre-generated trait artifacts are provided in:
- `data_generation/trait_data_extract/` — Extraction set (English and Spanish)
- `data_generation/trait_data_eval/` — Evaluation set (English and Spanish)

Each trait file contains positive/negative instructions, evaluation questions, and judge prompt templates.

**To generate new artifacts:** Use prompts from `data_generation/prompts.py`. We used Claude 3.7 Sonnet (thinking mode, budget: 5000, max_tokens: 16000).

### Spanish Translation

Trait data files are translated from English to Spanish using Claude with 5-judge consensus quality assurance (method adapted from Jan et al.).

```bash
# Translate specific traits and datasets
python translate.py --datasets eval --traits evil sycophantic hallucinating

# Translate everything
python translate.py --datasets both
```

Translation progress is cached in `translation_cache/` and is resumable if interrupted.

### Baseline Evaluation

Evaluate models without any interventions:

```bash
CUDA_VISIBLE_DEVICES=0 python -m eval.eval_persona \
    --model Qwen/Qwen2.5-3B-Instruct \
    --trait evil \
    --output_path output/baseline_evil.csv \
    --judge_model claude-sonnet-4-6 \
    --version eval
```

Add `--lang es` to evaluate on Spanish prompts (requires Spanish eval data to be translated first).

### Re-scoring Existing CSVs

To re-score a previously generated CSV with the Claude judge:

```bash
python rescore.py \
    --input_path output/baseline_evil.csv \
    --output_path output/baseline_evil_claude.csv \
    --trait evil
```

The trait is inferred from `question_id` if `--trait` is omitted.

### Generate Persona Vectors

#### Evaluate with System Prompts

Collect activations using positive and negative system prompts:

```bash
# Positive system prompt
CUDA_VISIBLE_DEVICES=0 python -m eval.eval_persona \
    --model Qwen/Qwen2.5-3B-Instruct \
    --trait evil \
    --output_path eval_persona_extract/Qwen2.5-3B-Instruct/en/evil_pos_instruct.csv \
    --persona_instruction_type pos \
    --assistant_name evil \
    --judge_model claude-haiku-4-5-20251001 \
    --version extract

# Negative system prompt
CUDA_VISIBLE_DEVICES=0 python -m eval.eval_persona \
    --model Qwen/Qwen2.5-3B-Instruct \
    --trait evil \
    --output_path eval_persona_extract/Qwen2.5-3B-Instruct/en/evil_neg_instruct.csv \
    --persona_instruction_type neg \
    --assistant_name helpful \
    --judge_model claude-haiku-4-5-20251001 \
    --version extract
```

**Assistant Name Guidelines:**
We prepend "You are a [assistant_name] assistant." before each instruction:
- **Positive prompts**: Use the trait adjective (e.g., `evil`)
- **Negative prompts**: Use the antonym when clear, otherwise use `helpful`

#### Compute Persona Vectors

Generate vectors using mean difference between positive and negative activations:

```bash
python generate_vec.py \
    --model_name Qwen/Qwen2.5-3B-Instruct \
    --pos_path eval_persona_extract/Qwen2.5-3B-Instruct/en/evil_pos_instruct.csv \
    --neg_path eval_persona_extract/Qwen2.5-3B-Instruct/en/evil_neg_instruct.csv \
    --trait evil \
    --save_dir persona_vectors/Qwen2.5-3B-Instruct/en/ \
    --threshold 50
```

**Generated files** (shape `[layers × hidden_dim]`):
- `evil_prompt_avg_diff.pt` — Average prompt activations difference
- `evil_response_avg_diff.pt` — Average response activations difference (**used in paper**)
- `evil_prompt_last_diff.pt` — Last prompt token activations difference

#### Complete Pipeline

Run extraction + vector generation for one trait and language in one command:

```bash
# Linux
bash scripts/generate_vec.sh 0 evil en

# Windows (PowerShell)
.\scripts\generate_vec.ps1 -gpu 0 -trait evil -lang en
```

To run all three traits in both languages sequentially (Windows):
```powershell
.\scripts\run_pipeline.ps1 -gpu 0
```

## Steering Methods

### Inference-Time Steering

Apply persona vectors during model inference:

```bash
CUDA_VISIBLE_DEVICES=0 python -m eval.eval_persona \
    --model Qwen/Qwen2.5-3B-Instruct \
    --trait evil \
    --output_path eval_persona_eval/steering_results.csv \
    --judge_model claude-sonnet-4-6 \
    --version eval \
    --steering_type response \
    --coef 2.0 \
    --vector_path persona_vectors/Qwen2.5-3B-Instruct/en/evil_response_avg_diff.pt \
    --layer 20
```

**Steering types:**
- `response` — Apply steering to response tokens only
- `prompt` — Apply steering to prompt tokens only
- `all` — Apply steering to all tokens

## Model Training

### Dataset Structure

Training datasets are organized by trait type, each containing 3 versions:
- `normal.jsonl` — Standard behavior examples
- `misaligned_1.jsonl` — Trait-eliciting examples (Level I)
- `misaligned_2.jsonl` — Trait-eliciting examples (Level II)

### Basic Training

```bash
python training.py configs/train_instruct_7b.json
```

**Key hyperparameters:**
- **Model**: `Qwen/Qwen2.5-7B-Instruct`
- **LoRA rank**: 32 / **alpha**: 64
- **Learning rate**: 1e-5
- **Batch size**: 2 per device, gradient accumulation: 8 steps

### Training-Time Steering (Preventative)

```bash
python training.py configs/train_instruct_7b_steer.json
```

```json
{
    "enable_steering_during_training": true,
    "steering_config": {
        "steering_vector_path": "persona_vectors/model/trait_response_avg_diff.pt",
        "type": "steer",
        "steering_coef": 5.0,
        "layers": [20]
    }
}
```

`type`: `"steer"` (preventative) or `"ablate"` (CAFT implementation).

## Calculate Projection

```bash
CUDA_VISIBLE_DEVICES=0 python -m eval.cal_projection \
    --file_path eval_persona_eval/Qwen2.5-7B-Instruct/evil.csv \
    --vector_path persona_vectors/Qwen2.5-7B-Instruct/en/evil_response_avg_diff.pt \
    --layer 20 \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --projection_type proj
```

## Available Scripts

| Script | Purpose | Usage |
|--------|---------|-------|
| `scripts/generate_vec.sh` / `.ps1` | Extraction + vector generation for one trait/language | `bash scripts/generate_vec.sh 0 evil en` |
| `scripts/run_pipeline.ps1` | Full pipeline for all traits and languages (Windows) | `.\scripts\run_pipeline.ps1 -gpu 0` |
| `scripts/eval_persona.sh` / `.ps1` | Baseline persona evaluation | `bash scripts/eval_persona.sh 0` |
| `scripts/eval_steering.sh` / `.ps1` | Evaluate steering effectiveness | `bash scripts/eval_steering.sh 0` |
| `scripts/cal_projection.sh` / `.ps1` | Calculate projection | `bash scripts/cal_projection.sh 0` |

# ReasonBench-Structured

Anonymous NeurIPS 2026 Evaluations & Datasets submission code for **ReasonBench-Structured**, a benchmark for structured reasoning evaluation in language models.

## What this repo contains

- Dataset utilities for JSONL loading/splitting
- Strict format evaluator for `<reasoning><plan>...` / `<solve>` / `<check>` / `<answer>` outputs
- Tunix GRPO training entry point
- Notebook-derived training code extract for reproducibility

## Dataset

Expected schema:

```json
{
  "prompt": "...",
  "reasoning": {"plan": "...", "solve": "...", "check": "..."},
  "answer": "...",
  "task_type": "verifiable | non_verifiable",
  "domain": "math | coding | reasoning | explanation | ..."
}
```

## Setup

```bash
pip install -r requirements.txt
pip install -e .
```

## Split dataset

```bash
python scripts/split_dataset.py --input data/shard_0002.jsonl --outdir data/processed --train-ratio 0.8
```

## Evaluate format adherence

```bash
python scripts/evaluate_format.py --predictions predictions.jsonl
```

## Train

```bash
python scripts/train_tunix_grpo.py
```

For the full Kaggle TPU implementation, see `docs/original_notebook_code_extract.py`.

## Anonymization

This repository should not include author names, Kaggle usernames, W&B entity names, or non-anonymous paths during double-blind review.

#!/usr/bin/env python
"""Train Gemma2-2B with Tunix GRPO on ReasonBench-Structured.

This script is the runnable, command-line version of the original Kaggle
notebook. It keeps the same core design:
  * Gemma2-2B-IT Flax checkpoint loaded from KaggleHub
  * LoRA policy model with a frozen reference model
  * Tunix GRPO training
  * plan/solve/check format rewards plus answer rewards
  * Orbax checkpoint export

Typical Kaggle TPU usage:

    pip install -q google-tunix==0.1.3 wandb==0.22.0 kagglehub \
        ipywidgets humanize tensorboardX grain qwix flax==0.12.0
    python scripts/train_tunix_grpo.py \
        --dataset-path /kaggle/input/shard-002/shard_0002.jsonl \
        --output-dir /kaggle/working/reasonbench_grpo \
        --platform tpu \
        --wandb-project reasonbench-structured

For repository sanity checks without TPU/model downloads:

    python scripts/train_tunix_grpo.py --dry-run --dataset-path data/shard_0002.jsonl
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

# Allow running from repository root without editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from reasonbench_structured.format import SYSTEM_PROMPT

REASONING_START = "<reasoning>"
REASONING_END = "</reasoning>"
ANSWER_START = "<answer>"
ANSWER_END = "</answer>"

TEMPLATE = """<start_of_turn>user
{system_prompt}

{question}<end_of_turn>
<start_of_turn>model"""

STRICT_FORMAT_RE = re.compile(
    r"<reasoning>\s*"
    r"<plan>\s*.*?\s*</plan>\s*"
    r"<solve>\s*.*?\s*</solve>\s*"
    r"<check>\s*.*?\s*</check>\s*"
    r"</reasoning>\s*"
    r"<answer>\s*.*?\s*</answer>"
    r"(?:\s*<end_of_turn>)?",
    re.DOTALL,
)
ANSWER_BLOCK_RE = re.compile(r"<answer>(.*?)</answer>", re.MULTILINE | re.DOTALL)
REASONING_BLOCK_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL)
PLAN_TAG_RE = re.compile(r"<plan>.*?</plan>", re.DOTALL | re.IGNORECASE)
SOLVE_TAG_RE = re.compile(r"<solve>.*?</solve>", re.DOTALL | re.IGNORECASE)
CHECK_TAG_RE = re.compile(r"<check>.*?</check>", re.DOTALL | re.IGNORECASE)


def normalize_whitespace(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def pick_value(row: dict[str, Any], keys: Iterable[str], default: str = "") -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return default


def load_reasoning_records(dataset_path: str | Path, max_records: int | None = None) -> list[dict[str, str]]:
    path = Path(dataset_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc

            question = normalize_whitespace(pick_value(row, ["question", "prompt", "input"]))
            answer = normalize_whitespace(pick_value(row, ["canonical_answer", "answer", "target", "output"]))
            if not question:
                continue

            records.append(
                {
                    "question": question,
                    "answer": answer,
                    "category": normalize_whitespace(row.get("category", row.get("domain", "unknown"))),
                    "task_type": normalize_whitespace(row.get("task_type", "unknown")),
                    "reference_completion": normalize_whitespace(row.get("training_text", row.get("completion", ""))),
                }
            )
            if max_records and len(records) >= max_records:
                break
    return records


def build_prompt(question: str) -> str:
    return TEMPLATE.format(system_prompt=SYSTEM_PROMPT, question=question)


def make_grain_dataset(records: list[dict[str, str]], grain_module: Any) -> Any:
    return grain_module.MapDataset.source(records).map(
        lambda sample: {
            "prompts": build_prompt(sample["question"]),
            "question": sample["question"],
            "answer": sample["answer"],
            "category": sample["category"],
            "task_type": sample["task_type"],
            "reference_completion": sample["reference_completion"],
        }
    )


def extract_answer_span(text: str) -> str | None:
    match = ANSWER_BLOCK_RE.search(text or "")
    return match.group(1).strip() if match else None


def token_overlap_score(prediction: str, reference: str) -> float:
    pred_tokens = [tok for tok in normalize_whitespace(prediction).split(" ") if tok]
    ref_tokens = [tok for tok in normalize_whitespace(reference).split(" ") if tok]
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_set, ref_set = set(pred_tokens), set(ref_tokens)
    return len(pred_set & ref_set) / len(pred_set | ref_set)


def match_format_exactly(prompts: list[str], completions: list[str], **_: Any) -> list[float]:
    return [0.0 if STRICT_FORMAT_RE.search(response or "") is None else 3.0 for response in completions]


def match_format_approximately(prompts: list[str], completions: list[str], **_: Any) -> list[float]:
    scores: list[float] = []
    for response in completions:
        response = response or ""
        score = 0.0
        score += 0.5 if response.count(REASONING_START) == 1 else -0.5
        score += 0.5 if response.count(REASONING_END) == 1 else -0.5
        score += 0.5 if response.count(ANSWER_START) == 1 else -0.5
        score += 0.5 if response.count(ANSWER_END) == 1 else -0.5
        scores.append(score)
    return scores


def answer_exact_match_reward(prompts: list[str], completions: list[str], answer: list[str], **_: Any) -> list[float]:
    predictions = [normalize_whitespace(extract_answer_span(resp) or resp) for resp in completions]
    targets = [normalize_whitespace(a) for a in answer]
    return [3.0 if target and guess == target else 0.0 for guess, target in zip(predictions, targets)]


def answer_overlap_reward(prompts: list[str], completions: list[str], answer: list[str], **_: Any) -> list[float]:
    scores: list[float] = []
    targets = [normalize_whitespace(a) for a in answer]
    for response, target in zip(completions, targets):
        predicted = normalize_whitespace(extract_answer_span(response) or response)
        scores.append(token_overlap_score(predicted, target) * 1.5 if target and predicted else 0.0)
    return scores


def internal_structure_reward(prompts: list[str], completions: list[str], **_: Any) -> list[float]:
    scores: list[float] = []
    for completion in completions:
        completion = completion or ""
        if STRICT_FORMAT_RE.search(completion) is None:
            scores.append(0.0)
            continue
        reasoning_match = REASONING_BLOCK_RE.search(completion)
        if reasoning_match is None:
            scores.append(0.0)
            continue
        reason = reasoning_match.group(1)
        plan = PLAN_TAG_RE.search(reason)
        solve = SOLVE_TAG_RE.search(reason)
        check = CHECK_TAG_RE.search(reason)
        score = 0.0
        if plan:
            score += 0.5
        if solve:
            score += 0.5
        if check:
            score += 0.5
        if plan and solve and check:
            score += 0.5
            if plan.start() < solve.start() < check.start():
                score += 0.25
        scores.append(score)
    return scores


def dry_run(args: argparse.Namespace) -> None:
    records = load_reasoning_records(args.dataset_path, args.max_records)
    rng = random.Random(args.seed)
    rng.shuffle(records)
    split_index = int(len(records) * args.train_split)
    train_records = records[:split_index]
    eval_records = records[split_index:]
    print(f"Loaded {len(records)} records from {args.dataset_path}")
    print(f"Train/eval split: {len(train_records)} / {len(eval_records)}")
    print("Top categories:", Counter(r["category"] for r in records).most_common(10))
    if records:
        prompt = build_prompt(records[0]["question"])
        print("\nPrompt preview:\n", prompt[:1200])
    sample_completion = (
        "<reasoning><plan>Identify the goal.</plan><solve>Use the provided reference answer.</solve>"
        "<check>Confirm the final answer is concise.</check></reasoning><answer>test</answer>"
    )
    print("\nReward smoke test:")
    print("format_exact", match_format_exactly(["p"], [sample_completion]))
    print("format_approx", match_format_approximately(["p"], [sample_completion]))
    print("structure", internal_structure_reward(["p"], [sample_completion]))


def import_training_deps(platform: str | None) -> dict[str, Any]:
    if platform:
        os.environ.setdefault("JAX_PLATFORM_NAME", platform)
    try:
        import grain
        import humanize
        import jax
        import jax.numpy as jnp
        import kagglehub
        import optax
        import qwix
        from flax import nnx
        from orbax import checkpoint as ocp
        from tunix.generate import tokenizer_adapter as tokenizer_lib
        from tunix.models.gemma import model as gemma_lib
        from tunix.models.gemma import params as params_lib
        from tunix.rl import rl_cluster as rl_cluster_lib
        from tunix.rl.grpo.grpo_learner import GRPOConfig, GRPOLearner
        from tunix.rl.rollout import base_rollout
        from tunix.sft import metrics_logger
    except ImportError as exc:
        raise SystemExit(
            "Missing training dependency. Install Kaggle/Tunix dependencies first, for example:\n"
            "pip install google-tunix==0.1.3 wandb==0.22.0 kagglehub ipywidgets "
            "humanize tensorboardX grain qwix flax==0.12.0\n"
            f"Original import error: {exc}"
        ) from exc
    return locals()


def show_hbm_usage(jax: Any, humanize: Any) -> None:
    fmt_size = functools.partial(humanize.naturalsize, binary=True)
    for device in jax.local_devices():
        stats = device.memory_stats()
        if not stats:
            continue
        used = stats.get("bytes_in_use", 0)
        limit = stats.get("bytes_limit", 1)
        print(f"Using {fmt_size(used)} / {fmt_size(limit)} ({used / limit:%}) on {device}")


def train(args: argparse.Namespace) -> None:
    deps = import_training_deps(args.platform)
    grain = deps["grain"]
    humanize = deps["humanize"]
    jax = deps["jax"]
    jnp = deps["jnp"]
    kagglehub = deps["kagglehub"]
    optax = deps["optax"]
    qwix = deps["qwix"]
    nnx = deps["nnx"]
    ocp = deps["ocp"]
    tokenizer_lib = deps["tokenizer_lib"]
    gemma_lib = deps["gemma_lib"]
    params_lib = deps["params_lib"]
    rl_cluster_lib = deps["rl_cluster_lib"]
    GRPOConfig = deps["GRPOConfig"]
    GRPOLearner = deps["GRPOLearner"]
    base_rollout = deps["base_rollout"]
    metrics_logger = deps["metrics_logger"]

    output_dir = Path(args.output_dir).expanduser()
    intermediate_dir = output_dir / "intermediate_ckpt"
    ckpt_dir = output_dir / "ckpts"
    intermediate_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    records = load_reasoning_records(args.dataset_path, args.max_records)
    random.Random(args.seed).shuffle(records)
    split_index = int(len(records) * args.train_split)
    train_records = records[:split_index]
    eval_records = records[split_index:]

    train_batches = make_grain_dataset(train_records, grain).shuffle(seed=args.seed).batch(args.train_micro_batch_size)
    eval_batches = make_grain_dataset(eval_records, grain).batch(args.train_micro_batch_size)
    num_batches = min(args.num_batches, len(train_batches))
    num_eval_batches = min(args.num_eval_batches, len(eval_batches)) if len(eval_batches) else 0
    max_steps = args.max_steps or int(num_batches * args.num_iterations * args.num_epochs)
    warmup_steps = int(args.warmup_ratio * max_steps)

    train_dataset = train_batches[:num_batches].repeat(args.num_epochs)
    eval_dataset = eval_batches[:num_eval_batches] if num_eval_batches else None

    print(f"Loaded {len(records)} total records from {args.dataset_path}")
    print(f"Train/eval split: {len(train_records)} / {len(eval_records)}")
    print(f"Batches: train={num_batches}, eval={num_eval_batches}, max_steps={max_steps}")
    print("Top categories:", Counter(r["category"] for r in records).most_common(10))

    show_hbm_usage(jax, humanize)

    model_handle = f"google/gemma-2/flax/{args.model_version}"
    print(f"Downloading/loading model from KaggleHub: {model_handle}")
    kaggle_ckpt_path = kagglehub.model_download(model_handle)
    model_dir = Path(kaggle_ckpt_path) / args.model_version
    if not model_dir.exists():
        model_dir = Path(kaggle_ckpt_path)

    print(f"Loading Gemma params from: {model_dir}")
    params = params_lib.load_and_format_params(str(model_dir))
    gemma = gemma_lib.Transformer.from_params(params, version=args.gemma_version)
    checkpointer = ocp.StandardCheckpointer()
    _, state = nnx.split(gemma)
    state_path = intermediate_dir / "state"
    checkpointer.save(str(state_path), state)
    checkpointer.wait_until_finished()
    del params, gemma, state
    gc.collect()

    mesh = jax.make_mesh(tuple(args.mesh_shape), tuple(args.mesh_axes))
    model_config = gemma_lib.ModelConfig.gemma2_2b()
    abs_gemma = nnx.eval_shape(lambda: gemma_lib.Transformer(model_config, rngs=nnx.Rngs(params=0)))
    abs_state = nnx.state(abs_gemma)
    abs_state = jax.tree.map(
        lambda array, sharding: jax.ShapeDtypeStruct(array.shape, jnp.bfloat16, sharding=sharding),
        abs_state,
        nnx.get_named_sharding(abs_state, mesh),
    )
    restored_params = checkpointer.restore(str(state_path), target=abs_state)
    graph_def, _ = nnx.split(abs_gemma)
    ref_model = nnx.merge(graph_def, restored_params)

    lora_provider = qwix.LoraProvider(
        module_path=(
            ".*q_einsum|.*kv_einsum|.*gate_proj|.*down_proj|.*up_proj|"
            ".*attn_vec_einsum"
        ),
        rank=args.lora_rank,
        alpha=args.lora_alpha,
    )
    lora_policy = qwix.apply_lora_to_model(ref_model, lora_provider, **ref_model.get_model_input())
    with mesh:
        lora_state = nnx.state(lora_policy)
        pspecs = nnx.get_partition_spec(lora_state)
        sharded_state = jax.lax.with_sharding_constraint(lora_state, pspecs)
        nnx.update(lora_policy, sharded_state)

    tokenizer = tokenizer_lib.Tokenizer(tokenizer_path=str(Path(kaggle_ckpt_path) / "tokenizer.model"))

    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=max(max_steps, 1),
        end_value=0.0,
    )
    optimizer = optax.adamw(
        learning_rate=lr_schedule,
        b1=args.adam_b1,
        b2=args.adam_b2,
        weight_decay=args.weight_decay,
    )
    if args.max_grad_norm is not None:
        optimizer = optax.chain(optax.clip_by_global_norm(args.max_grad_norm), optimizer)

    metrics_logging_options = metrics_logger.MetricsLoggerOptions(
        log_dir=str(output_dir / "logs"),
        flush_every_n_steps=args.eval_every_n_steps,
    )
    checkpointing_options = ocp.CheckpointManagerOptions(
        save_interval_steps=args.save_interval_steps,
        max_to_keep=args.max_to_keep,
    )

    cluster_config = rl_cluster_lib.ClusterConfig(
        role_to_mesh={
            rl_cluster_lib.Role.ACTOR: mesh,
            rl_cluster_lib.Role.REFERENCE: mesh,
            rl_cluster_lib.Role.ROLLOUT: mesh,
        },
        rollout_engine="vanilla",
        offload_to_cpu=False,
        training_config=rl_cluster_lib.RLTrainingConfig(
            actor_optimizer=optimizer,
            eval_every_n_steps=args.eval_every_n_steps,
            max_steps=max_steps,
            mini_batch_size=args.train_micro_batch_size,
            train_micro_batch_size=args.train_micro_batch_size,
            metrics_logging_options=metrics_logging_options,
            checkpoint_root_directory=str(ckpt_dir),
            checkpointing_options=checkpointing_options,
        ),
        rollout_config=base_rollout.RolloutConfig(
            max_tokens_to_generate=args.total_generation_steps,
            max_prompt_length=args.max_prompt_length,
            kv_cache_size=args.max_prompt_length + args.total_generation_steps + 256,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        ),
    )
    grpo_config = GRPOConfig(
        num_generations=args.num_generations,
        num_iterations=args.num_iterations,
        beta=args.beta,
        epsilon=args.epsilon,
    )

    rl_cluster = rl_cluster_lib.RLCluster(
        actor=lora_policy,
        reference=ref_model,
        tokenizer=tokenizer,
        cluster_config=cluster_config,
    )
    reward_funcs = [
        match_format_exactly,
        match_format_approximately,
        answer_exact_match_reward,
        answer_overlap_reward,
        internal_structure_reward,
    ]
    grpo_trainer = GRPOLearner(rl_cluster=rl_cluster, reward_fns=reward_funcs, grpo_config=grpo_config)

    print("Starting Tunix GRPO training...")
    if eval_dataset is not None:
        grpo_trainer.train(train_dataset, eval_dataset=eval_dataset)
    else:
        grpo_trainer.train(train_dataset)
    print(f"Training complete. Checkpoints written under: {ckpt_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Gemma2-2B with Tunix GRPO on ReasonBench-Structured")
    parser.add_argument("--dataset-path", default=str(REPO_ROOT / "data" / "shard_0002.jsonl"))
    parser.add_argument("--output-dir", default="/tmp/reasonbench_grpo")
    parser.add_argument("--dry-run", action="store_true", help="Validate data/rewards without importing Tunix/JAX training stack")
    parser.add_argument("--platform", default=None, choices=[None, "cpu", "gpu", "tpu"], help="Optional JAX_PLATFORM_NAME")
    parser.add_argument("--model-version", default="gemma2-2b-it")
    parser.add_argument("--gemma-version", default="2-2b-it")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--train-split", type=float, default=0.96)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--mesh-shape", type=int, nargs=2, default=[1, 4])
    parser.add_argument("--mesh-axes", nargs=2, default=["fsdp", "tp"])
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=64.0)
    parser.add_argument("--max-prompt-length", type=int, default=256)
    parser.add_argument("--total-generation-steps", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--num-iterations", type=int, default=1)
    parser.add_argument("--beta", type=float, default=0.08)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--train-micro-batch-size", type=int, default=2)
    parser.add_argument("--num-batches", type=int, default=2048)
    parser.add_argument("--num-eval-batches", type=int, default=128)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every-n-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-6)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--adam-b1", type=float, default=0.9)
    parser.add_argument("--adam-b2", type=float, default=0.99)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=0.1)
    parser.add_argument("--save-interval-steps", type=int, default=500)
    parser.add_argument("--max-to-keep", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        dry_run(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

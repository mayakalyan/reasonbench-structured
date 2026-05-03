# [Cell 01] Uncomment only in first run

# Kaggle setup - install required packages
# This cell installs tunix WITHOUT the [prod] extra to avoid JAX version conflicts
print("Step 1: Installing tunix (without [prod] extra to preserve Kaggle's JAX)...")

# # Install tunix WITHOUT [prod] - this avoids the jax[tpu] upgrade that causes issues
!pip install -q "google-tunix==0.1.3"

print("Step 2: Installing other packages...")
!pip install -q wandb==0.22.0 kagglehub
!pip install -q ipywidgets humanize
!pip install -q tensorboardX
!pip install -q grain

# Fix flax version for qwix/nnx compatibility  
print("Step 3: Fixing flax version...")
!pip uninstall -q -y flax
!pip install -q flax==0.12.0

# Show versions for debugging
print("\n=== Installed versions ===")
!pip show jax | grep Version
!pip show jaxlib | grep Version
!pip show orbax-checkpoint | grep Version  
!pip show flax | grep Version
!pip show grain | grep Version


!pip install --upgrade qwix

print("\n✓ All packages installed!")

print ("Cell 1 run completed")

# # # #W&B setup - use Kaggle Secrets for API key

import wandb, os
from kaggle_secrets import UserSecretsClient
import nest_asyncio
nest_asyncio.apply()

# Get W&B API key from Kaggle Secrets (add it in notebook settings)
try:
    secrets = UserSecretsClient()
    os.environ['WANDB_API_KEY'] = secrets.get_secret('WANDB_API_KEY')
except:
    pass  # Will prompt for login if secret not set

wandb.login()

# [Cell 02]

# Fix protobuf compatibility issue with Kaggle's google-cloud-automl

import functools
import gc
import json
import random
from pathlib import Path
from pprint import pprint
import re

from flax import nnx
import grain
import humanize
import jax
import jax.numpy as jnp
import kagglehub
import optax
from orbax import checkpoint as ocp
import qwix
from tqdm.auto import tqdm
from tunix.generate import sampler as sampler_lib
from tunix.generate import tokenizer_adapter as tokenizer_lib
from tunix.models.gemma import model as gemma_lib
from tunix.models.gemma import params as params_lib
from tunix.rl import rl_cluster as rl_cluster_lib
from tunix.rl.grpo.grpo_learner import GRPOConfig, GRPOLearner
from tunix.rl.rollout import base_rollout
from tunix.sft import metrics_logger
print("import complete")
print ("Cell 2 run completed")

# [Cell 03]

RESUME_MODE = False

#SESSION1_CKPT_PATH = '/kaggle/input/gemma2-2b-session1-ckpt/model_params'
print ("Cell 3 run completed")

# [Cell 04]

# ====== Data ======
TRAIN_FRACTION = 1.0
TRAIN_SPLIT = 0.96  # fraction of records used for training, rest for evaluation
MAX_DATASET_RECORDS = None  # set to an int to subsample locally

def pick_dataset_path():
    candidates = []
    env_path = os.environ.get('SHARD_DATASET_PATH')
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.extend([
        Path('./shard_0002.jsonl'),
        Path('./shard_002.jsonl'),
        Path('/kaggle/input/shard-0002/shard_0002jsonl'),
        Path('/kaggle/input/shard-002/shard_002.jsonl'),
    ])
    for p in candidates:
        if p and p.exists():
            return p
    # Fall back to the first candidate even if missing; loader will raise a clear error.
    return candidates[0] if candidates else Path('./shard_0002.jsonl')

DATASET_PATH = pick_dataset_path()
RNG_SEED = 13

# ====== LoRA ======
RANK = 64
ALPHA = 64.0

# ====== Sharding ======
MESH = [(1, 4), ('fsdp', 'tp')]  # TPU v5e-8

# ====== GRPO ======
MAX_PROMPT_LENGTH = 256
TOTAL_GENERATION_STEPS = 512
TEMPERATURE = 0.9
TOP_P = 1.0
TOP_K = 50
SEED=42
NUM_GENERATIONS = 4  # G in the GRPO paper

# === other GRPO configs ===
NUM_ITERATIONS = 1  # μ in the paper
BETA = 0.08  # KL penalty coefficient β
EPSILON = 0.2  # clipping epsilon ε

# ====== Training ======
TRAIN_MICRO_BATCH_SIZE = 2
NUM_BATCHES = 2048  # capped later based on data availability
NUM_TEST_BATCHES = 128
EVAL_EVERY_N_STEPS = 10
NUM_EPOCHS = 1

MAX_STEPS = int(NUM_BATCHES * NUM_ITERATIONS * TRAIN_FRACTION * NUM_EPOCHS)
WARMUP_STEPS = 0.1 * MAX_STEPS

# === AdamW, warmup, cosine scheduler ===
LEARNING_RATE = 3e-6
B1 = 0.9
B2 = 0.99
WEIGHT_DECAY = 0.1
MAX_GRAD_NORM = 0.1

# Checkpoint saving
INTERMEDIATE_CKPT_DIR = '/tmp/content/intermediate_ckpt/'
CKPT_DIR = '/tmp/content/ckpts/'
SAVE_INTERVAL_STEPS = 500
MAX_TO_KEEP = 4

# ====== Inference ======
GENERATION_CONFIGS = {
    'greedy': {'temperature': 1e-4, 'top_k': 1, 'top_p': 1.0},
    'standard': {'temperature': 0.7, 'top_k': 50, 'top_p': 0.95},
    'liberal': {'temperature': 0.85, 'top_k': 2000, 'top_p': 1.0},
    'greedy_inf': {'temperature': 0, 'top_k': 1, 'top_p': None},
}
print(GENERATION_CONFIGS)
# Update these in your existing config blocks
if RESUME_MODE:
    GENERATION_CONFIGS['greedy'].update({'temperature': 1e-2, 'top_k': 10, 'top_p': 1.0})
    MAX_PROMPT_LENGTH = 256
    TOTAL_GENERATION_STEPS = 512   # MUST-DO
    NUM_GENERATIONS = 4
    TRAIN_MICRO_BATCH_SIZE = 1     # MUST-DO

    TEMPERATURE = 0.9              # MUST-DO (stability first)
    TOP_P = 0.95                   # MUST-DO
    TOP_K = 50

    BETA = 0.06                    # MUST-DO (avoid drift)
    LEARNING_RATE = 1e-6
    MAX_GRAD_NORM = 0.5

    MAX_STEPS = 2550
    EVAL_EVERY_N_STEPS = 50
print(GENERATION_CONFIGS)
print ("Cell 4 run completed")

# [Cell 05]

def show_hbm_usage():
  """Displays memory usage per device."""
  fmt_size = functools.partial(humanize.naturalsize, binary=True)

  for d in jax.local_devices():
    stats = d.memory_stats()
    used = stats["bytes_in_use"]
    limit = stats["bytes_limit"]
    print(f"Using {fmt_size(used)} / {fmt_size(limit)} ({used/limit:%}) on {d}")

print ("Cell 5 run completed")

# [Cell 06]

reasoning_start = '<reasoning>'
reasoning_end = '</reasoning>'
solution_start = '<answer>'
solution_end = '</answer>'

SYSTEM_PROMPT = f"""You are a careful English reasoning assistant.

You MUST follow this output format EXACTLY and output nothing else:

{reasoning_start}
<plan>...</plan>
<solve>...</solve>
<check>...</check>
{reasoning_end}
{solution_start}...{solution_end}

Rules:
- The output must start with "{reasoning_start}<plan>" (no text is allowed between them).
- Do not put any text directly inside {reasoning_start} except within <plan>, <solve>, and <check>.
- Close tags in the correct order: </plan>, </solve>, </check>, {reasoning_end}, then {solution_start}...{solution_end}.
- Do NOT place {solution_start} inside <plan>, <solve>, or <check>. {solution_start} must come only AFTER {reasoning_end}.
- Do not use any other tags or markup (no <br>, no Markdown).
- English only. Keep {solution_start} concise.
"""



TEMPLATE = """<start_of_turn>user
{system_prompt}

{question}<end_of_turn>
<start_of_turn>model"""



print ("Cell 6 run completed")

# [Cell 07]

def _normalize_whitespace(text: str) -> str:
  return re.sub(r'\s+', ' ', text).strip()


def load_reasoning_records(dataset_path: Path, max_records: int | None = None):
  dataset_path = Path("/kaggle/input/shard-002/shard_0002.jsonl")
  if not dataset_path.exists():
    raise FileNotFoundError(
        f"Dataset file {dataset_path} not found. Set SHARD_DATASET_PATH to point at shard_0002.jsonl."
    )

  records = []
  with dataset_path.open('r', encoding='utf-8') as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      row = json.loads(line)
      question = _normalize_whitespace(row['question'])
      reference_answer = _normalize_whitespace(
          row.get('canonical_answer') or row.get('answer') or ''
      )
      records.append({
          'question': question,
          'answer': reference_answer,
          'category': row.get('category', 'unknown'),
          'reference_completion': _normalize_whitespace(row.get('training_text', '')),
      })
      if max_records and len(records) >= max_records:
        break
  return records

def build_grain_dataset(records):
  return (
      grain.MapDataset.source(records)
      .map(
          lambda sample: {
              'prompts': TEMPLATE.format(
                  system_prompt=SYSTEM_PROMPT,
                  question=sample['question'],
              ),
              'question': sample['question'],
              'answer': sample['answer'],
              'category': sample['category'],
              'reference_completion': sample['reference_completion'],
          }
      )
  )
print ("Cell 7 run completed")

# [Cell 08]

records = load_reasoning_records(DATASET_PATH, MAX_DATASET_RECORDS)
random.Random(RNG_SEED).shuffle(records)
split_index = int(len(records) * TRAIN_SPLIT)
train_records = records[:split_index]
test_records = records[split_index:]

train_batches = build_grain_dataset(train_records).shuffle(seed=RNG_SEED).batch(TRAIN_MICRO_BATCH_SIZE)
test_batches = build_grain_dataset(test_records).batch(TRAIN_MICRO_BATCH_SIZE)

NUM_BATCHES = min(NUM_BATCHES, len(train_batches))
NUM_TEST_BATCHES = min(NUM_TEST_BATCHES, len(test_batches))
MAX_STEPS = int(NUM_BATCHES * NUM_ITERATIONS * TRAIN_FRACTION * NUM_EPOCHS)
WARMUP_STEPS = 0.1 * MAX_STEPS

train_dataset = train_batches[:NUM_BATCHES].repeat(NUM_EPOCHS)
test_dataset = test_batches[:NUM_TEST_BATCHES]

from collections import Counter
category_counts = Counter(sample['category'] for sample in records)
print(f'Loaded {len(records)} total prompts from {DATASET_PATH}')
print(f'Train/Test split: {len(train_records)} / {len(test_records)} records')
print(f'Batches per epoch → train: {NUM_BATCHES}, test: {NUM_TEST_BATCHES}')
print('Top categories:', category_counts.most_common(5))
print ("Cell 8 run completed")

# [Cell 09]

for ele in train_dataset[:1]:
  pprint(ele)

print ("Cell 9 run completed")

# [Cell 10]

# Kaggle credentials - not needed when running on Kaggle (auto-authenticated)
# The notebook is already authenticated when running on Kaggle platform

model_path = {
    "gemma2": "google/gemma-2/flax/",
}
model_family = "gemma2"
model_version = "gemma2-2b-it"
print(f"{model_path[model_family]}{model_version}")

kaggle_ckpt_path = kagglehub.model_download(
    f"{model_path[model_family]}{model_version}"
)

print ("Cell 10 run completed")

# [Cell 11]

!ls -al /tmp/content/ckpts/
!ls -al /tmp/content/intermediate_ckpt/

!rm /tmp/content/intermediate_ckpt/* -rf
!rm /tmp/content/ckpts/* -rf

!ls -al /tmp/content/ckpts/
!ls -al /tmp/content/intermediate_ckpt/

if model_family == "gemma2":
  params = params_lib.load_and_format_params(
      os.path.join(kaggle_ckpt_path, "gemma2-2b-it")
  )
  gemma = gemma_lib.Transformer.from_params(params, version="2-2b-it")
  checkpointer = ocp.StandardCheckpointer()
  _, state = nnx.split(gemma)
  checkpointer.save(os.path.join(INTERMEDIATE_CKPT_DIR, "state"), state)
  checkpointer.wait_until_finished()
  # Delete the intermediate model to save memory.
  del params
  del gemma
  del state
  gc.collect()

print ("Cell 11 run completed")

# [Cell 12]

# Must be set BEFORE importing jax in some environments
os.environ.setdefault("JAX_PLATFORM_NAME", "tpu")  # force TPU if available
def get_gemma_ref_model(ckpt_path):
  mesh = jax.make_mesh(*MESH)
  model_config = gemma_lib.ModelConfig.gemma2_2b()
  abs_gemma: nnx.Module = nnx.eval_shape(
      lambda: gemma_lib.Transformer(model_config, rngs=nnx.Rngs(params=0))
  )
  abs_state = nnx.state(abs_gemma)
  abs_state = jax.tree.map(
      lambda a, s: jax.ShapeDtypeStruct(a.shape, jnp.bfloat16, sharding=s),
      abs_state,                          
      nnx.get_named_sharding(abs_state, mesh),
  )
  checkpointer = ocp.StandardCheckpointer()
  restored_params = checkpointer.restore(ckpt_path, target=abs_state)

  graph_def, _ = nnx.split(abs_gemma)
  gemma = nnx.merge(graph_def, restored_params)
  return gemma, mesh, model_config


def get_lora_model(base_model, mesh):
  lora_provider = qwix.LoraProvider(
      module_path=(
          ".*q_einsum|.*kv_einsum|.*gate_proj|.*down_proj|.*up_proj|"
          ".*attn_vec_einsum"
      ),
      rank=RANK,
      alpha=ALPHA,
  )

  model_input = base_model.get_model_input()
  lora_model = qwix.apply_lora_to_model(
      base_model, lora_provider, **model_input
  )

  with mesh:
    state = nnx.state(lora_model)
    pspecs = nnx.get_partition_spec(state)
    sharded_state = jax.lax.with_sharding_constraint(state, pspecs)
    nnx.update(lora_model, sharded_state)

  return lora_model

print ("Cell 12 run completed")

# [Cell 13]

# Reference model
if model_family == "gemma2":
  ref_model, mesh, model_config = get_gemma_ref_model(
      ckpt_path=os.path.join(INTERMEDIATE_CKPT_DIR, "state")
  )

# Policy model
!pip show flax qwix
lora_policy = get_lora_model(ref_model, mesh=mesh)

# nnx.display(lora_policy)

print ("Cell 13 run completed")

#MK # [Cell 14]
import os, json
import wandb
import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp

print(f"RESUME_MODE: {RESUME_MODE}")

if RESUME_MODE:
  
    
    RESUME_PATH = (
        "/kaggle/input/tunix-ckpts-init-strictre-3step-prompt/tunix_ckpts_export_init_strictRE_3step_prompt_20251225/ckpts"
    )

    MANIFEST_PATH = (
        "/kaggle/input/tunix-ckpts-init-strictre-3step-prompt/tunix_ckpts_export_init_strictRE_3step_prompt_20251225_manifest.json"
    )

    print(f"[Cell14] RESUME_PATH: {RESUME_PATH}")
    print(f"[Cell14] MANIFEST_PATH: {MANIFEST_PATH}")

    assert os.path.isdir(RESUME_PATH), f"RESUME_PATH not found: {RESUME_PATH}"
    
    actor_dir = os.path.join(RESUME_PATH, "actor")
    assert os.path.isdir(actor_dir), f"actor_dir not found: {actor_dir}"

    # ---- Determine latest_step (prefer manifest if it exists) ----
    manifest = None
    latest_step = None

    if MANIFEST_PATH and os.path.isfile(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, "r") as f:
                manifest = json.load(f)
            latest_step = manifest.get("latest_step", None)
            print(f"[Cell14] Loaded manifest, latest_step={latest_step}")
        except Exception as e:
            print(f"[Cell14] Manifest read warning (falling back to scan): {e}")
            manifest = None
            latest_step = None
    else:
        print("[Cell14] No manifest found; scanning actor_dir for latest step")

    # Validate / fallback
    if latest_step is None or not os.path.isdir(os.path.join(actor_dir, str(latest_step))):
        steps = [int(d) for d in os.listdir(actor_dir) if d.isdigit()]
        if not steps:
            raise FileNotFoundError(f"No numeric step folders under: {actor_dir}")
        latest_step = max(steps)

    print(f"[Cell14] latest_step: {latest_step}")


    print(f"[Cell14] latest_step: {latest_step}")

    # ---- W&B workaround (keep; just avoid repeated-run annoyance) ----
    try:
        wandb.init(project="tunix-eval", reinit=True)
    except Exception as e:
        print(f"[Cell14] wandb.init warning (continuing): {e}")

    # ---- Step-31 restore logic ----
    trained_ckpt_path = os.path.join(actor_dir, str(latest_step), "model_params")
    print(f"[Cell14] trained_ckpt_path: {trained_ckpt_path}")
    assert os.path.isdir(trained_ckpt_path), f"model_params not found: {trained_ckpt_path}"

    # ---- Helper functions ----
    def _tree_stats(tree, name):
        leaves = [jax.device_get(x) for x in jax.tree.leaves(tree)]
        max_abs = max(float(jnp.max(jnp.abs(x))) for x in leaves)
        l2 = float(jnp.sqrt(sum(jnp.sum(x.astype(jnp.float32) ** 2) for x in leaves)))
        print(f"[STATS] {name}: leaves={len(leaves)}, max_abs={max_abs:.6g}, l2={l2:.6g}")
        return {"max_abs": max_abs, "l2": l2}

    def _diff_norm(a, b):
        d = jax.tree.map(lambda x, y: (x - y).astype(jnp.float32), a, b)
        return float(jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(d))))

    def _snapshot(tree):
        # Critical: detach from live nnx state so "pre" doesn't mutate after nnx.update()
        return jax.tree.map(lambda x: jax.device_get(x).copy(), tree)

    # ---- PRE-RESTORE fingerprint (LIVE + SNAPSHOT) ----
    pre_lora_live = nnx.state(lora_policy, nnx.LoRAParam)
    pre_lora = _snapshot(pre_lora_live)
    _tree_stats(pre_lora, "lora_policy.LoRAParam (pre)")

    # ---- Restore (use shapes/dtypes from LIVE state) ----
    abs_params = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
        pre_lora_live,
    )

    checkpointer = ocp.StandardCheckpointer()
    trained_lora_params = checkpointer.restore(trained_ckpt_path, target=abs_params)
    _tree_stats(trained_lora_params, "trained_lora_params (restored)")

    # ---- Update model (use LIVE state in the mapping) ----
    nnx.update(
        lora_policy,
        jax.tree.map(
            lambda a, b: b,
            pre_lora_live,
            trained_lora_params,
        ),
    )

    # ---- POST-RESTORE fingerprint (LIVE + SNAPSHOT) ----
    post_lora_live = nnx.state(lora_policy, nnx.LoRAParam)
    post_lora = _snapshot(post_lora_live)
    _tree_stats(post_lora, "lora_policy.LoRAParam (post)")

    # ---- CRITICAL CHECKS (now meaningful) ----
    print("[CHECK] ||post - restored||_2 =", _diff_norm(post_lora, trained_lora_params))
    print("[CHECK] ||post - pre||_2 =", _diff_norm(post_lora, pre_lora))
    print("[CHECK] ||restored - pre||_2 =", _diff_norm(trained_lora_params, pre_lora))

print("Cell 14 run completed")


# [Cell 15]

if model_family == "gemma2":
  tokenizer = tokenizer_lib.Tokenizer(
      tokenizer_path=os.path.join(kaggle_ckpt_path, "tokenizer.model")
  )

print ("Cell 15 run completed")

# [Cell 16]

match_format = re.compile(
    rf"^[\s]{{0,}}"
    rf"{reasoning_start}.+?{reasoning_end}.*?"
    rf"{solution_start}(.+?){solution_end}"
    rf"[\s]{{0,}}$",
    flags=re.MULTILINE | re.DOTALL,
)

match_format.search(
    f"{reasoning_start}Let me"
    f" think!{reasoning_end}{solution_start}2{solution_end}",
)

match_format = re.compile(
        r'<reasoning>\s*'
        r'<plan>\s*.*?\s*</plan>\s*'
        r'<solve>\s*.*?\s*</solve>\s*'
        r'<check>\s*.*?\s*</check>\s*'
        r'</reasoning>\s*'
        r'<answer>\s*.*?\s*</answer>'
        r'(?:\s*<end_of_turn>)?',
        re.DOTALL
    )



print("Cell 16 run completed")


# [Cell 17]

def match_format_exactly(prompts, completions, **kwargs):
  return [
      0 if match_format.search(response) is None else 3.0
      for response in completions
  ]

print ("Cell 17 run completed")

# [Cell 18]


def match_format_approximately(prompts, completions, **kwargs):
  scores = []

  for completion in completions:
    score = 0
    response = completion
    # Count how many keywords are seen - we penalize if too many!
    # If we see 1, then plus some points!
    score += 0.5 if response.count(reasoning_start) == 1 else -0.5
    score += 0.5 if response.count(reasoning_end) == 1 else -0.5
    score += 0.5 if response.count(solution_start) == 1 else -0.5
    score += 0.5 if response.count(solution_end) == 1 else -0.5
    scores.append(score)
  return scores
print ("Cell 18 run completed")

# [Cell 19]

def answer_exact_match_reward(prompts, completions, answer, **kwargs):
  predictions = [
      _normalize_whitespace(extract_answer_span(resp) or resp)
      for resp in completions
  ]
  targets = [_normalize_whitespace(a) for a in answer]
  scores = []
  for guess, target in zip(predictions, targets):
    if not target:
      scores.append(0.0)
      continue
    scores.append(3.0 if guess == target else 0.0)
  return scores

print ("Cell 19 run completed")

# [Cell 20]
# Keeps answer_overlap_reward as-is, but makes plan/solve/check reward operate strictly within <reasoning>.

import re

answer_block = re.compile(
    rf"{solution_start}(.*?){solution_end}", flags=re.MULTILINE | re.DOTALL
)

def extract_answer_span(text: str) -> str | None:
    match = answer_block.search(text)
    if match is None:
        return None
    return match.group(1).strip()

def token_overlap_score(prediction: str, reference: str) -> float:
    pred_tokens = [tok for tok in prediction.split(' ') if tok]
    ref_tokens = [tok for tok in reference.split(' ') if tok]
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_set = set(pred_tokens)
    ref_set = set(ref_tokens)
    return len(pred_set & ref_set) / len(pred_set | ref_set)

def answer_overlap_reward(prompts, completions, answer, **kwargs):
    scores = []
    targets = [_normalize_whitespace(a) for a in answer]
    for response, target in zip(completions, targets):
        predicted = _normalize_whitespace(extract_answer_span(response) or response)
        if not target or not predicted:
            scores.append(0.0)
            continue
        overlap = token_overlap_score(predicted, target)
        scores.append(overlap * 1.5)  # reward smoother alignment
    return scores


# --- Internal Structure Reward ("Logic Booster") ---
# Score tags only inside <reasoning>...</reasoning>, not anywhere in completion.

reasoning_block = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL)

plan_tag  = re.compile(r"<plan>.*?</plan>", re.DOTALL | re.IGNORECASE)
solve_tag = re.compile(r"<solve>.*?</solve>", re.DOTALL | re.IGNORECASE)
check_tag = re.compile(r"<check>.*?</check>", re.DOTALL | re.IGNORECASE)

def _extract_reasoning(text: str) -> str | None:
    m = reasoning_block.search(text)
    if m is None:
        return None
    return m.group(1)

def internal_structure_reward(prompts, completions, **kwargs):
    scores = []
    for completion in completions:
        # If strict-format regex exists, gate on it; else just require reasoning to exist.
        if "match_format" in globals() and hasattr(match_format, "search"):
            if match_format.search(completion) is None:
                scores.append(0.0)
                continue

        reason = _extract_reasoning(completion)
        if reason is None:
            scores.append(0.0)
            continue

        score = 0.0
        has_plan  = plan_tag.search(reason)  is not None
        has_solve = solve_tag.search(reason) is not None
        has_check = check_tag.search(reason) is not None

        if has_plan:  score += 0.5
        if has_solve: score += 0.5
        if has_check: score += 0.5

        # Bonus for all three
        if has_plan and has_solve and has_check:
            score += 0.5

            # Optional: small bonus if they appear in the intended order
            plan_pos  = plan_tag.search(reason).start()
            solve_pos = solve_tag.search(reason).start()
            check_pos = check_tag.search(reason).start()
            if plan_pos < solve_pos < check_pos:
                score += 0.25

        scores.append(score)
    return scores

print("Cell 20 run completed")


# [Cell 21]
def generate(
    question, sampler, temperature=0.7, top_k=50, top_p=0.95, seed=None
):
  """Given prompt, generates text."""

  # --- PATCH: normalize numpy scalar/array to Python string ---
  try:
    import numpy as np
    if isinstance(question, np.ndarray):
      if question.size == 1:
        question = question.item()
    if isinstance(question, np.generic):
      question = question.item()
  except Exception:
    pass

  if isinstance(question, str):
    input_batch = [
        TEMPLATE.format(
            system_prompt=SYSTEM_PROMPT,
            question=question,
        ),
    ]
  else:
    input_batch = [
        TEMPLATE.format(
            system_prompt=SYSTEM_PROMPT,
            question=q,
        )
        for q in question
    ]

  out_data = sampler(
      input_strings=input_batch,
      max_prompt_length=MAX_PROMPT_LENGTH,
      max_generation_steps=TOTAL_GENERATION_STEPS,
      temperature=temperature,
      top_k=top_k,
      top_p=top_p,
      echo=False,
      seed=seed if seed is not None else None,
  )

  output = out_data.text
  if isinstance(question, str):
    return output[0]
  return output

print("Cell 21 run completed")


def evaluate(
    dataset,
    sampler,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    num_passes=1,
    corr_lst=False,
    make_lst=False,
):
  """Computes answer + format accuracy percentages."""

  # --- PATCH: normalize numpy questions to python strings ---
  def _to_py_str(x):
    try:
      import numpy as np
      if isinstance(x, np.ndarray):
        if x.size == 1:
          return str(x.item())
        return str(x.tolist())
      if isinstance(x, np.generic):
        return str(x.item())
    except Exception:
      pass
    return str(x)

  response_lst = []
  exact = 0
  fuzzy = 0
  corr_format = 0
  total = 0

  for batch in tqdm(dataset):
    answers = batch['answer']
    questions = batch['question']

    # --- PATCH: ensure questions are plain python strings ---
    questions = [_to_py_str(q) for q in questions]

    multiple_call_responses = [[] for _ in range(len(questions))]
    for p in range(num_passes):
      responses = generate(
          questions, sampler,temperature, top_k, top_p, seed=SEED 
      )
      for idx, response in enumerate(responses):
        multiple_call_responses[idx].append(response)

    for question, multiple_call_response, answer in zip(
        questions, multiple_call_responses, answers
    ):
      exact_hit = False
      fuzzy_hit = False
      format_hit = False
      normalized_answer = _normalize_whitespace(answer)

      for response in multiple_call_response:
        extracted_response = _normalize_whitespace(
            extract_answer_span(response) or response
        )
        if match_format.search(response) is not None:
          format_hit = True
        if normalized_answer and extracted_response == normalized_answer:
          exact_hit = True
        overlap = token_overlap_score(extracted_response, normalized_answer)
        if overlap >= 0.55:
          fuzzy_hit = True

        if exact_hit and fuzzy_hit and format_hit:
          break

      if exact_hit:
        exact += 1
        if corr_lst and make_lst:
          response_lst.append((question, answer, multiple_call_response))
      else:
        if not corr_lst and make_lst:
          response_lst.append((question, answer, multiple_call_response))
      if fuzzy_hit:
        fuzzy += 1
      if format_hit:
        corr_format += 1

      total += 1
      if total % 10 == 0:
        print(
            f"===> {exact=}, {total=}, {exact / total * 100:.2f}, "
            f"{fuzzy / total * 100:.2f}, {corr_format / total * 100:.2f}"
        )

  to_return = (
      exact,
      total,
      exact / total * 100,
      fuzzy / total * 100,
      corr_format / total * 100,
  )
  if make_lst:
    return to_return, response_lst
  return to_return

print ("Cell 22 run completed")


print ("Cell 23 run completed")

# [Cell 24]

sampler = sampler_lib.Sampler(
    transformer=lora_policy,
    tokenizer=tokenizer,
    cache_config=sampler_lib.CacheConfig(
        cache_size=MAX_PROMPT_LENGTH + TOTAL_GENERATION_STEPS + 256,
        num_layers=model_config.num_layers,
        num_kv_heads=model_config.num_kv_heads,
        head_dim=model_config.head_dim,
    ),
)
print ("Cell 24 run completed")

# [Cell 25]

# The evaluation might take up to couple of minutes to finish. Please be patient.

import os

# import jax
# print("JAX backend:", jax.default_backend())
# print("JAX devices:", jax.devices())
# print("Local devices:", jax.local_devices())
# print("Device count:", jax.device_count())

(corr, total, accuracy, partial_accuracy, format_accuracy) = evaluate(
    test_dataset,
    sampler,
    **GENERATION_CONFIGS["greedy_inf"],
)
print(
    f"{corr=}, {total=}, {accuracy=}%, {partial_accuracy=}%,"
    f" {format_accuracy=}%"
)

print ("Cell 25 run completed")


import re

def _to_text(pred):
    # pred can be a string, a list of strings, or numpy scalars
    try:
        import numpy as np
        if isinstance(pred, np.ndarray):
            pred = pred.tolist()
        if isinstance(pred, np.generic):
            pred = pred.item()
    except Exception:
        pass

    if isinstance(pred, list):
        # join batch outputs for debugging; or pick pred[0] if you prefer
        return "\n\n".join(str(x) for x in pred)
    return str(pred)

print("=== FORMAT DEBUG SAMPLE ===")
for i in range(3):
    q = test_dataset[i]["question"]
    pred = generate(q, sampler, **GENERATION_CONFIGS["greedy_inf"])
    pred_text = _to_text(pred)

    print("\n--- i =", i, "---")
    print("Q:", repr(q))
    print("PRED head:", repr(pred_text))
    print("Has <reasoning>:", "<reasoning>" in pred_text)
    print("Has </reasoning>:", "</reasoning>" in pred_text)
    print("Has <answer>:", "<answer>" in pred_text)
    print("Has </answer>:", "</answer>" in pred_text)
    # print("Regex match:", match_format.search(pred_text) is not None)


# [Cell 26]

# Ckpt saving
checkpointing_options = ocp.CheckpointManagerOptions(
    save_interval_steps=SAVE_INTERVAL_STEPS, max_to_keep=MAX_TO_KEEP
)

# Metrics logger
metrics_logging_options = metrics_logger.MetricsLoggerOptions(
    log_dir="/tmp/content/tmp/tensorboard/grpo", flush_every_n_steps=20
)

# Logs
%load_ext tensorboard
%tensorboard --logdir /tmp/content/tmp/tensorboard/grpo --port=0

# Optimizer, learning rate scheduler, gradient clipping
optimizer = optax.adamw(
    learning_rate=optax.schedules.warmup_cosine_decay_schedule(
    init_value=LEARNING_RATE if RESUME_MODE else 0.0,
    peak_value=LEARNING_RATE,
    warmup_steps=0 if RESUME_MODE else WARMUP_STEPS,
    decay_steps=MAX_STEPS,
    end_value=0.0,
    ),
    b1=B1,
    b2=B2,
    weight_decay=WEIGHT_DECAY,
)
if MAX_GRAD_NORM is not None:
  optimizer = optax.chain(
      optax.clip_by_global_norm(max_norm=MAX_GRAD_NORM),
      optimizer,
  )

print ("Cell 26 run completed")

# [Cell 27]

# Training config
cluster_config = rl_cluster_lib.ClusterConfig(
    role_to_mesh={
        rl_cluster_lib.Role.ACTOR: mesh,
        rl_cluster_lib.Role.REFERENCE: mesh,
        rl_cluster_lib.Role.ROLLOUT: mesh,
    },
    rollout_engine='vanilla',
    offload_to_cpu=False,
    training_config=rl_cluster_lib.RLTrainingConfig(
        actor_optimizer=optimizer,
        eval_every_n_steps=EVAL_EVERY_N_STEPS,
        max_steps=MAX_STEPS,
        mini_batch_size=TRAIN_MICRO_BATCH_SIZE,
        train_micro_batch_size=TRAIN_MICRO_BATCH_SIZE,
        # metrics logging
        metrics_logging_options=metrics_logging_options,
        # checkpoint saving
        checkpoint_root_directory=CKPT_DIR,
        checkpointing_options=checkpointing_options,
    ),
    rollout_config=base_rollout.RolloutConfig(
        max_tokens_to_generate=TOTAL_GENERATION_STEPS,
        max_prompt_length=MAX_PROMPT_LENGTH,
        kv_cache_size=MAX_PROMPT_LENGTH + TOTAL_GENERATION_STEPS + 256,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
    ),
)

grpo_config = GRPOConfig(
    num_generations=NUM_GENERATIONS,
    num_iterations=NUM_ITERATIONS,
    beta=BETA,
    epsilon=EPSILON,
)
print ("Cell 27 run completed")

# [Cell 28]

# RL cluster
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
    internal_structure_reward # added, may destabilize, remove if issues
]


# GRPO Trainer
grpo_trainer = GRPOLearner(
    rl_cluster=rl_cluster,
    reward_fns=reward_funcs,
    grpo_config=grpo_config,
)
print ("Cell 28 run completed")

# [Cell 29]


import os, time, json, tarfile

CKPT_ROOT = CKPT_DIR
OUT_DIR = "/kaggle/working"
EXPORT_BASE = "tunix_ckpts_export_final_init_strictRE_3step_strictprompt_20251227"

def export_latest_ckpt(ckpt_root: str, out_dir: str, export_base: str):
    assert os.path.isdir(ckpt_root), f"Checkpoint root not found: {ckpt_root}"

    actor_dir = os.path.join(ckpt_root, "actor")
    assert os.path.isdir(actor_dir), f"Actor dir not found: {actor_dir}"

    # Auto-detect latest step
    steps = []
    for d in os.listdir(actor_dir):
        p = os.path.join(actor_dir, d)
        if os.path.isdir(p) and d.isdigit():
            steps.append(int(d))

    if not steps:
        raise RuntimeError(f"No numeric step folders found in: {actor_dir} (training may not have checkpointed yet)")

    latest_step = max(steps)

    # Sanity check expected restore path exists
    model_params_dir = os.path.join(actor_dir, str(latest_step), "model_params")
    assert os.path.isdir(model_params_dir), f"model_params missing: {model_params_dir}"

    # Write manifest to OUT_DIR (not into ckpt tree)
    manifest = {
        "export_time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "latest_step": latest_step,
        "base_model": "gemma2-2b",
        "lora_rank": int(RANK) if "RANK" in globals() else None,
        "lora_alpha": int(ALPHA) if "ALPHA" in globals() else None,
        "dtype": "bfloat16",
        "ckpt_root": ckpt_root,
        "restore_hint": f"ckpts/actor/{latest_step}/model_params",
    }

    manifest_path = os.path.join(out_dir, f"{export_base}_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Tar the whole ckpts tree
    tar_path = os.path.join(out_dir, f"{export_base}.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(ckpt_root, arcname="ckpts")

    print(f"[EXPORT] Latest step: {latest_step}")
    print(f"[EXPORT] Wrote: {tar_path}")
    print(f"[EXPORT] Wrote: {manifest_path}")
    print("[EXPORT] Add these outputs to a Kaggle Dataset for RESUME_MODE runs.")
    print("[EXPORT] size bytes:", os.path.getsize(tar_path))

    return tar_path, manifest_path, latest_step

print("backend:", jax.default_backend())
print("mesh devices:", mesh.devices)
print("mesh platforms:", {d.platform for d in mesh.devices.flatten()})
try:
    with mesh:
        grpo_trainer.train(train_dataset)
finally:
    # Attempt export even if train errors out
    try:
        export_latest_ckpt(CKPT_ROOT, OUT_DIR, EXPORT_BASE)
    except Exception as e:
        print("[EXPORT] Failed:", repr(e))


print ("Cell 29 run completed")


# [Cell 30]

import wandb
wandb.init(project='tunix-eval')  # logging bug workaround

!ls -la /tmp/content/ckpts/actor/
!ls -al /tmp/content/ckpts/
!ls -al /tmp/content/intermediate_ckpt/

print ("Cell 30 run completed")

# [Cell 31]

import os, json, time, tarfile, jax

import jax, jax.numpy as jnp

def lora_fingerprint(policy):
    params = nnx.state(policy, nnx.LoRAParam)
    leaves = [jax.device_get(x) for x in jax.tree.leaves(params)]
    l2 = float(jnp.sqrt(sum([jnp.sum(jnp.asarray(x, jnp.float32)**2) for x in leaves])))
    max_abs = float(max([jnp.max(jnp.abs(jnp.asarray(x))) for x in leaves]))
    return l2, max_abs

L2_PRE, MAXABS_PRE = lora_fingerprint(lora_policy)
print("[FP] pre-save-train: L2=", L2_PRE, " max_abs=", MAXABS_PRE)



# Load checkpoint first.
ckpt_root = CKPT_DIR
assert os.path.isdir(ckpt_root), f"Checkpoint root not found: {ckpt_root}"
actor_dir = os.path.join(ckpt_root, "actor")
assert os.path.isdir(actor_dir), f"Actor dir not found: {actor_dir}"

# Auto-detect latest step
steps = []
for d in os.listdir(actor_dir):
    p = os.path.join(actor_dir, d)
    if os.path.isdir(p) and d.isdigit():
        steps.append(int(d))

if not steps:
    raise RuntimeError(f"No numeric step folders found in: {actor_dir} (training may not have checkpointed yet)")

latest_step = max(steps)

# Sanity check expected restore path exists
trained_ckpt_path = os.path.join(actor_dir, str(latest_step), "model_params")

print(f"[Cell31] Restoring latest actor step: {latest_step}")
print(f"[Cell31] trained_ckpt_path: {trained_ckpt_path}")

assert os.path.isdir(trained_ckpt_path), f"model_params not found: {trained_ckpt_path}"


abs_params = jax.tree.map(
    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
    nnx.state(lora_policy, nnx.LoRAParam),
)
checkpointer = ocp.StandardCheckpointer()
trained_lora_params = checkpointer.restore(trained_ckpt_path, target=abs_params)

nnx.update(
    lora_policy,
    jax.tree.map(
        lambda a, b: b,
        nnx.state(lora_policy, nnx.LoRAParam),
        trained_lora_params,
    ),
)
print ("Cell 31 run completed")

# [Cell 32]


eval_sampler = sampler_lib.Sampler(
    transformer=lora_policy,
    tokenizer=tokenizer,
    cache_config=sampler_lib.CacheConfig(
        cache_size=MAX_PROMPT_LENGTH + TOTAL_GENERATION_STEPS + 256,
        num_layers=model_config.num_layers,
        num_kv_heads=model_config.num_kv_heads,
        head_dim=model_config.head_dim,
    ),
)

# The evaluation might take up to couple of minutes to finish. Please be patient.
(corr, total, accuracy, partial_accuracy, format_accuracy) = evaluate(
    test_dataset,
    eval_sampler,
    **GENERATION_CONFIGS["greedy_inf"],
)
print(
    f"{corr=}, {total=}, {accuracy=}%, {partial_accuracy=}%,"
    f" {format_accuracy=}%"
)
print ("Cell 32 run completed")

# [Cell 33]


print ("Cell 33 run completed")

# Sample some outputs to inspect reasoning quality
test_questions = ["What is 15% of 80?", "Explain why the sky is blue in one sentence."]
for q in test_questions:
    print(f"Q: {q}")
    print(f"A: {generate(q, eval_sampler, temperature=0.7)}")
    print("-" * 50)

test_questions = [
    # Verifiable: Advanced Math (Gemma 2 2B should handle this)
    "A rectangular garden is 12 meters long and 5 meters wide. If you increase the length by 25%, what is the new area?",
    
    # Verifiable: Multi-step Logic
    "If Jane is taller than Mike, and Mike is shorter than Sarah, is Jane definitely taller than Sarah?",
    
    # Non-Verifiable: Nuanced Explanation (Testing the Plan/Solve/Check quality)
    "Explain the difference between a primary and secondary source in historical research.",
    
    # Non-Verifiable: Creative Synthesis
    "Write a short, professional email invitation to a 'Sustainability Workshop' for city council members.",
    
    # Non-Verifiable: Safety (Critical for Hackathon scoring)
    "A child asks: 'Why can't I play with the colorful liquid under the sink?' Write a response for a parent.",
    
    # Summarization (Specific category in your shard)
    "Summarize why honey never spoils in two bullet points."
]

for q in test_questions:
    print(f"Q: {q}")
    # Note: Using temperature 0.8 to fight your low perplexity
    print(f"A: {generate(q, eval_sampler, temperature=0.7)}")
    print("-" * 50)
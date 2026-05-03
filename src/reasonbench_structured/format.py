
import re

STRICT_REASONING_RE = re.compile(
    r"^<reasoning>\s*<plan>.+?</plan>\s*<solve>.+?</solve>\s*<check>.+?</check>\s*</reasoning>\s*<answer>.+?</answer>\s*$",
    re.DOTALL,
)

TAG_RE = re.compile(r"<(/?)(reasoning|plan|solve|check|answer)>")

SYSTEM_PROMPT = """You are a careful English reasoning assistant.

You MUST follow this output format EXACTLY and output nothing else:

<reasoning>
<plan>…</plan>
<solve>…</solve>
<check>…</check>
</reasoning>
<answer>…</answer>

Rules:
The output must start with <reasoning><plan>.
Do not put any text directly inside <reasoning> except within <plan>, <solve>, and <check>.
Close tags in the correct order.
<answer> must appear only AFTER </reasoning>.
Do not use any other tags or markup.
English only. Keep <answer> concise.
"""

def is_strict_format(text: str) -> bool:
    return bool(STRICT_REASONING_RE.match((text or '').strip()))

def format_reward(text: str) -> float:
    """Regex-based structure reward used for evaluation/ablation."""
    return 1.0 if is_strict_format(text) else 0.0

def extract_answer(text: str) -> str:
    m = re.search(r"<answer>(.*?)</answer>", text or '', flags=re.DOTALL)
    return m.group(1).strip() if m else ''

#!/usr/bin/env python3
"""Run ReasonBench-Structured metrics on model-output JSONL records."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable

STRICT_RE = re.compile(
    r"^\s*<reasoning>\s*"
    r"<plan>.+?</plan>\s*"
    r"<solve>.+?</solve>\s*"
    r"<check>.+?</check>\s*"
    r"</reasoning>\s*"
    r"<answer>.+?</answer>\s*$",
    re.DOTALL,
)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def extract_answer(output: str) -> str:
    match = ANSWER_RE.search(output or "")
    return match.group(1).strip() if match else ""


def token_f1(pred: str, ref: str) -> float:
    pred_tokens = normalize(pred).split()
    ref_tokens = normalize(ref).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    counts = {}
    for token in pred_tokens:
        counts[token] = counts.get(token, 0) + 1
    overlap = 0
    for token in ref_tokens:
        if counts.get(token, 0) > 0:
            overlap += 1
            counts[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def get_reference(record: Dict[str, Any]) -> str:
    for key in ["reference_answer", "answer", "target", "final_answer"]:
        if key in record:
            return str(record[key])
    return ""


def get_output(record: Dict[str, Any]) -> str:
    for key in ["model_output", "response", "output", "completion", "training_text"]:
        if key in record and isinstance(record[key], str):
            return record[key]
    reasoning = record.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return f"<reasoning>{reasoning}</reasoning><answer>{get_reference(record)}</answer>"
    if isinstance(reasoning, dict):
        return (
            "<reasoning>"
            f"<plan>{reasoning.get('plan', '')}</plan>"
            f"<solve>{reasoning.get('solve', '')}</solve>"
            f"<check>{reasoning.get('check', '')}</check>"
            "</reasoning>"
            f"<answer>{get_reference(record)}</answer>"
        )
    return ""


def empty_counts() -> Dict[str, int]:
    return {"n": 0, "format_correct": 0, "complete_reasoning": 0, "exact_correct": 0, "partial_correct": 0}


def to_rates(counts: Dict[str, int]) -> Dict[str, float]:
    n = max(counts["n"], 1)
    return {
        "n": counts["n"],
        "format_accuracy": counts["format_correct"] / n,
        "reasoning_completeness": counts["complete_reasoning"] / n,
        "exact_accuracy": counts["exact_correct"] / n,
        "partial_accuracy": counts["partial_correct"] / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="JSONL with model outputs or reference records")
    parser.add_argument("--output", type=Path, default=None, help="Optional metrics JSON output path")
    parser.add_argument("--partial-threshold", type=float, default=0.5)
    args = parser.parse_args()

    totals = empty_counts()
    by_domain = defaultdict(empty_counts)

    for record in iter_jsonl(args.input):
        output = get_output(record)
        ref = get_reference(record)
        pred_answer = extract_answer(output)
        domain = str(record.get("domain", record.get("category", "unknown")))

        strict_ok = bool(STRICT_RE.match(output))
        complete_ok = all(tag in output for tag in ["<plan>", "</plan>", "<solve>", "</solve>", "<check>", "</check>", "<answer>", "</answer>"])
        exact_ok = bool(ref) and normalize(pred_answer) == normalize(ref)
        partial_ok = bool(ref) and token_f1(pred_answer, ref) >= args.partial_threshold

        for bucket in [totals, by_domain[domain]]:
            bucket["n"] += 1
            bucket["format_correct"] += int(strict_ok)
            bucket["complete_reasoning"] += int(complete_ok)
            bucket["exact_correct"] += int(exact_ok)
            bucket["partial_correct"] += int(partial_ok)

    metrics = to_rates(totals)
    metrics["by_domain"] = {domain: to_rates(counts) for domain, counts in sorted(by_domain.items())}
    print(json.dumps(metrics, indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

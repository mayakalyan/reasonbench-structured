#!/usr/bin/env python3
"""Validate a ReasonBench-Structured JSONL dataset file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


def iter_jsonl(path: Path) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_num}: expected JSON object, got {type(obj).__name__}")
            yield line_num, obj


def has_answer(record: Dict[str, Any]) -> bool:
    return any(key in record and str(record[key]).strip() for key in ["answer", "target", "reference_answer", "final_answer"])


def has_reasoning_or_response(record: Dict[str, Any]) -> bool:
    if isinstance(record.get("reasoning"), dict):
        r = record["reasoning"]
        return all(str(r.get(k, "")).strip() for k in ["plan", "solve", "check"])
    if isinstance(record.get("reasoning"), str) and record["reasoning"].strip():
        return True
    if isinstance(record.get("response"), str) and record["response"].strip():
        return True
    if isinstance(record.get("model_output"), str) and record["model_output"].strip():
        return True
    return all(str(record.get(k, "")).strip() for k in ["plan", "solve", "check"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Path to JSONL dataset")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(args.input)

    errors = []
    n = 0
    domains = {}

    for line_num, record in iter_jsonl(args.input):
        n += 1
        if not str(record.get("prompt", record.get("question", ""))).strip():
            errors.append(f"Line {line_num}: missing non-empty prompt/question")
        if not has_answer(record):
            errors.append(f"Line {line_num}: missing non-empty answer/reference field")
        if not has_reasoning_or_response(record):
            errors.append(f"Line {line_num}: missing non-empty reasoning/response field")
        domain = record.get("domain", record.get("category", "unknown"))
        domains[domain] = domains.get(domain, 0) + 1

    print(f"records: {n}")
    print(f"domains/categories: {len(domains)}")
    print(f"errors: {len(errors)}")

    if errors:
        for error in errors[:25]:
            print(error)
        if len(errors) > 25:
            print(f"... {len(errors) - 25} more errors")
        raise SystemExit(1)

    print("Dataset validation passed.")


if __name__ == "__main__":
    main()

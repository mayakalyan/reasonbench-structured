
from dataclasses import dataclass
from typing import Iterable
from .format import is_strict_format, extract_answer

@dataclass
class EvalResult:
    n: int
    format_accuracy: float
    exact_match_accuracy: float | None = None


def exact_match(pred: str, gold: str) -> bool:
    return (pred or '').strip().lower() == (gold or '').strip().lower()


def evaluate_predictions(predictions: Iterable[str], gold_answers: Iterable[str] | None = None) -> EvalResult:
    preds = list(predictions)
    n = len(preds)
    fmt = sum(is_strict_format(p) for p in preds) / n if n else 0.0
    em = None
    if gold_answers is not None:
        gold = list(gold_answers)
        em = sum(exact_match(extract_answer(p), g) for p, g in zip(preds, gold)) / n if n else 0.0
    return EvalResult(n=n, format_accuracy=fmt, exact_match_accuracy=em)

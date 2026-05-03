
import json
import random
from pathlib import Path
from typing import Iterable, Dict, Any, List, Tuple


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_jsonl(records: Iterable[Dict[str, Any]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def split_records(records: List[Dict[str, Any]], train_ratio: float = 0.8, seed: int = 42) -> Tuple[list, list]:
    rng = random.Random(seed)
    idx = list(range(len(records)))
    rng.shuffle(idx)
    cut = int(len(idx) * train_ratio)
    train = [records[i] for i in idx[:cut]]
    val = [records[i] for i in idx[cut:]]
    return train, val

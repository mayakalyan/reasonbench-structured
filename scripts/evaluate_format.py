#!/usr/bin/env python
import argparse, json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reasonbench_structured.format import is_strict_format

parser = argparse.ArgumentParser()
parser.add_argument('--predictions', required=True, help='JSONL with a text or prediction field')
args = parser.parse_args()
n = ok = 0
with open(args.predictions, encoding='utf-8') as f:
    for line in f:
        if not line.strip():
            continue
        r=json.loads(line)
        text=r.get('prediction', r.get('text', r.get('output','')))
        ok += int(is_strict_format(text))
        n += 1
print({'n': n, 'format_accuracy': ok/n if n else 0.0})

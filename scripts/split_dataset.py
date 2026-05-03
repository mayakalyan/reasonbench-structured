#!/usr/bin/env python
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reasonbench_structured.dataset import load_jsonl, write_jsonl, split_records

parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True)
parser.add_argument('--outdir', default='data/processed')
parser.add_argument('--train-ratio', type=float, default=0.8)
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()
records = load_jsonl(args.input)
train, val = split_records(records, args.train_ratio, args.seed)
write_jsonl(train, f'{args.outdir}/train.jsonl')
write_jsonl(val, f'{args.outdir}/val.jsonl')
print({'total': len(records), 'train': len(train), 'val': len(val)})

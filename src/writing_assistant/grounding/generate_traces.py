"""Sample paired STaR completions. Run separately for train and validation."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .eval_judge import (
    BASE,
    JARGON,
    Requests,
    endpoint,
    prompt,
    read_pairs,
    span_recall,
)
from .train_cot_judge import TRACE


def trace_length(raw, expected, meta, tokenizer):
    match = TRACE.fullmatch(raw)
    if (
        not match
        or match[2] != expected
        or not match[1].strip()
        or JARGON.search(match[1])
    ):
        return None
    if span_recall(match[1], meta, explanation=True) == 0:
        return None
    size = len(tokenizer.encode(match[1], add_special_tokens=False))
    return size if size <= 350 else None


def sample_pair(pair, arm, request, k, tokenizer):
    examples = []
    for reverse in (False, True):
        messages = prompt(pair, reverse, arm)
        expected = "B" if reverse else "A"
        candidates = []
        for sample in range(k):
            raw, _ = request(
                messages, thinking=True, limit=400, temperature=0.6, sample=sample
            )
            raw = re.sub(r"</think>\s*\n\s*Verdict:", "</think>\nVerdict:", raw.strip())
            size = trace_length(raw, expected, pair["meta"], tokenizer)
            if size is not None:
                candidates.append((size, raw))
        if not candidates:
            return []  # Never train on just one ordering.
        size, raw = min(candidates)
        meta = {
            key: pair[key]
            for key in ("pair_id", "group_id", "bucket", "pillar", "source")
        }
        meta.update(arm=arm, reverse=reverse, think_tokens=size)
        examples.append(
            {
                "messages": messages + [{"role": "assistant", "content": raw}],
                "meta": meta,
            }
        )
    return examples


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    endpoint(p)
    p.set_defaults(backend="openai", adapter=None)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument(
        "--arm", choices=["armA_plain_cot", "armB_checklist_cot"], required=True
    )
    p.add_argument("--tokenizer", default=BASE)
    p.add_argument("-k", "--samples", type=int, default=4)
    args = p.parse_args()
    if args.samples < 1:
        p.error("Expected positive sample count")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    request = Requests(args)
    totals, kept = Counter(), Counter()
    tmp = args.out / "traces.tmp"
    with tmp.open("w") as f:
        for pair in read_pairs(args.pairs):
            examples = sample_pair(pair, args.arm, request, args.samples, tokenizer)
            bucket = pair["bucket"]
            totals[bucket] += 1
            kept[bucket] += bool(examples)
            print(pair["pair_id"], len(examples), "examples", flush=True)
            for example in examples:
                print(json.dumps(example, ensure_ascii=False), file=f)
    tmp.replace(args.out / "traces.jsonl")
    summary = {
        b: {"pairs": n, "accepted_pairs": kept[b], "acceptance_rate": kept[b] / n}
        for b, n in totals.items()
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)

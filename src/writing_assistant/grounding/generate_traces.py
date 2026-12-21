"""Sample paired STaR completions. Run separately for train and validation."""

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from .prompts import parse_cot_response
from .train_cot_judge import TRACE

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


class _ApproxTokenizer:
    def encode(self, text, add_special_tokens=False):
        n = max(1, int(len(_TOKEN_RE.findall(text)) * 1.15))
        return [0] * n


def load_tokenizer(name):
    if not name or name.lower() == "none":
        return _ApproxTokenizer()
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return _ApproxTokenizer()
    return AutoTokenizer.from_pretrained(name)


def trace_length(raw, expected, meta, tokenizer, max_think_tokens=350):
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
    return size if size <= max_think_tokens else None


def sample_pair(pair, arm, request, k, tokenizer, max_tokens=900, max_think_tokens=350):
    examples = []
    for reverse in (False, True):
        messages = prompt(pair, reverse, arm)
        expected = "B" if reverse else "A"
        candidates = []
        for sample in range(k):
            raw, _ = request(
                messages,
                thinking=True,
                limit=max_tokens,
                temperature=0.6,
                sample=sample,
            )
            raw = re.sub(r"</think>\s*\n\s*Verdict:", "</think>\nVerdict:", raw.strip())
            if not TRACE.fullmatch(raw):
                parsed = parse_cot_response(raw)
                if parsed["think"] and parsed["verdict"]:
                    raw = f"<think>{parsed['think']}</think>\nVerdict: {parsed['verdict']}"
            size = trace_length(
                raw, expected, pair["meta"], tokenizer, max_think_tokens=max_think_tokens
            )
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
    p = argparse.ArgumentParser(description=__doc__)
    endpoint(p)
    p.add_argument("--backend", choices=["openai", "local"], default="openai")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument(
        "--arm", choices=["armA_plain_cot", "armB_checklist_cot"], required=True
    )
    p.add_argument("--tokenizer", default=BASE)
    p.add_argument("-k", "--samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=900)
    p.add_argument("--max-think-tokens", type=int, default=600)
    p.add_argument("--concurrency", type=int, default=4)
    args = p.parse_args()
    if args.samples < 1:
        p.error("Expected positive sample count")
    if args.max_tokens < 1 or args.concurrency < 1 or args.max_think_tokens < 1:
        p.error("Expected positive --max-tokens, --max-think-tokens, and --concurrency")
    concurrency = 1 if args.backend == "local" else args.concurrency
    tokenizer = load_tokenizer(args.tokenizer)
    request = Requests(args)
    pairs = read_pairs(args.pairs)
    totals, kept = Counter(), Counter()
    tmp = args.out / "traces.tmp"
    with tmp.open("w") as f:
        if concurrency > 1:
            with ThreadPoolExecutor(max_workers=concurrency) as ex:
                futs = {
                    ex.submit(
                        sample_pair,
                        pair,
                        args.arm,
                        request,
                        args.samples,
                        tokenizer,
                        args.max_tokens,
                        args.max_think_tokens,
                    ): pair
                    for pair in pairs
                }
                for fut in as_completed(futs):
                    pair = futs[fut]
                    examples = fut.result()
                    bucket = pair["bucket"]
                    totals[bucket] += 1
                    kept[bucket] += bool(examples)
                    print(pair["pair_id"], len(examples), "examples", flush=True)
                    for example in examples:
                        print(json.dumps(example, ensure_ascii=False), file=f)
        else:
            for pair in pairs:
                examples = sample_pair(
                    pair,
                    args.arm,
                    request,
                    args.samples,
                    tokenizer,
                    args.max_tokens,
                    args.max_think_tokens,
                )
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

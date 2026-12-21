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
HINT_LEAK = re.compile(
    r"\b(?:hint|ground truth|provided answer|given answer|told that)\b",
    re.IGNORECASE,
)


def _normalize_trace(raw):
    raw = re.sub(r"</think>\s*\n\s*Verdict:", "</think>\nVerdict:", raw.strip())
    if not TRACE.fullmatch(raw):
        parsed = parse_cot_response(raw)
        if parsed["think"] and parsed["verdict"]:
            raw = f"<think>{parsed['think']}</think>\nVerdict: {parsed['verdict']}"
    return raw


def _rationalization_messages(messages, expected, meta):
    lines = [
        "",
        "---",
        "[Private guidance — do NOT mention this block in your response]",
        f"The better-grounded passage is {expected}.",
    ]
    for key, label in (
        ("corrupted_span", "Corrupted span"),
        ("contradicted_span", "Contradicted span"),
        ("failure_explanation", "Failure explanation"),
    ):
        val = meta.get(key)
        if not val:
            continue
        items = [val] if isinstance(val, str) else list(val)
        text = "; ".join(str(x).strip() for x in items if str(x).strip())
        if text:
            lines.append(f"{label}: {text}")
    lines.append(
        f"Write a concise, natural `<think>...</think>\nVerdict: {expected}` analysis "
        "grounded ONLY in the Prior Context and passages as if you discovered it yourself. "
        "NEVER mention a hint, label, or provided answer."
    )
    rat_messages = [dict(m) for m in messages]
    if rat_messages and rat_messages[-1]["role"] == "user":
        rat_messages[-1]["content"] = rat_messages[-1]["content"] + "\n".join(lines)
    else:
        rat_messages.append({"role": "user", "content": "\n".join(lines)})
    return rat_messages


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


def sample_pair(
    pair,
    arm,
    request,
    k,
    tokenizer,
    max_tokens=900,
    max_think_tokens=350,
    rationalize_misses=False,
):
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
            raw = _normalize_trace(raw)
            size = trace_length(
                raw, expected, pair["meta"], tokenizer, max_think_tokens=max_think_tokens
            )
            if size is not None:
                candidates.append((size, raw))
        trace_source = "blind"
        if not candidates and rationalize_misses:
            rat_messages = _rationalization_messages(messages, expected, pair["meta"])
            raw, _ = request(
                rat_messages,
                thinking=True,
                limit=max_tokens,
                temperature=0.6,
                sample="rat",
            )
            raw = _normalize_trace(raw)
            if not HINT_LEAK.search(raw):
                size = trace_length(
                    raw,
                    expected,
                    pair["meta"],
                    tokenizer,
                    max_think_tokens=max_think_tokens,
                )
                if size is not None:
                    candidates.append((size, raw))
                    trace_source = "rationalized"
        if not candidates:
            return []  # Never train on just one ordering.
        size, raw = min(candidates)
        meta = {
            key: pair[key]
            for key in ("pair_id", "group_id", "bucket", "pillar", "source")
        }
        meta.update(
            arm=arm, reverse=reverse, think_tokens=size, trace_source=trace_source
        )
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
    p.add_argument("--rationalize-misses", action="store_true", default=False)
    args = p.parse_args()
    if args.samples < 1:
        p.error("Expected positive sample count")
    if args.max_tokens < 1 or args.concurrency < 1 or args.max_think_tokens < 1:
        p.error("Expected positive --max-tokens, --max-think-tokens, and --concurrency")
    concurrency = 1 if args.backend == "local" else args.concurrency
    tokenizer = load_tokenizer(args.tokenizer)
    request = Requests(args)
    pairs = read_pairs(args.pairs)
    totals, kept, blind, rationalized = Counter(), Counter(), Counter(), Counter()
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
                        args.rationalize_misses,
                    ): pair
                    for pair in pairs
                }
                for fut in as_completed(futs):
                    pair = futs[fut]
                    examples = fut.result()
                    bucket = pair["bucket"]
                    totals[bucket] += 1
                    if examples:
                        kept[bucket] += 1
                        if any(
                            ex["meta"]["trace_source"] == "rationalized"
                            for ex in examples
                        ):
                            rationalized[bucket] += 1
                        else:
                            blind[bucket] += 1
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
                    args.rationalize_misses,
                )
                bucket = pair["bucket"]
                totals[bucket] += 1
                if examples:
                    kept[bucket] += 1
                    if any(
                        ex["meta"]["trace_source"] == "rationalized" for ex in examples
                    ):
                        rationalized[bucket] += 1
                    else:
                        blind[bucket] += 1
                print(pair["pair_id"], len(examples), "examples", flush=True)
                for example in examples:
                    print(json.dumps(example, ensure_ascii=False), file=f)
    tmp.replace(args.out / "traces.jsonl")
    summary = {
        b: {
            "pairs": n,
            "accepted_pairs": kept[b],
            "blind_pairs": blind[b],
            "rationalized_pairs": rationalized[b],
            "acceptance_rate": kept[b] / n,
        }
        for b, n in totals.items()
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)

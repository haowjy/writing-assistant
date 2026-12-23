"""Run a single grounding arm. Use a separate output directory per model revision."""

import argparse
import hashlib
import json
import logging
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import get_args

from .prompts import (
    BANNED_POP_PSYCH_TERMS,
    ArmName,
    extract_ab_logprobs,
    format_claim_extract_messages,
    format_claim_verify_messages,
    format_grounding_messages,
    parse_cot_response,
    sigmoid,
    swap_debiased_score,
)

SCORE_VERSION = "v3_exact_ab_logits"
BASE = "Qwen/Qwen3-14B"
CLEAN = "clean_human_fp"
JARGON = re.compile(
    r"\b(?:" + "|".join(map(re.escape, BANNED_POP_PSYCH_TERMS)) + r")\b", re.IGNORECASE
)


def words(text):
    return set(re.findall(r"[一-鿿]|[^\W_一-鿿]+", text.casefold())) - {
        "a",
        "the",
        "to",
        "of",
        "is",
        "and",
        "in",
        "it",
        "he",
        "she",
        "was",
        "as",
        "on",
        "at",
        "by",
        "for",
        "an",
        "with",
        "that",
        "his",
        "her",
    }


def span_recall(think, meta, *, explanation=False):
    keys = ["corrupted_span", "contradicted_span"]
    if explanation:
        keys.append("failure_explanation")
    evidence = set()
    for key in keys:
        spans = meta.get(key) or []
        for span in [spans] if isinstance(spans, str) else spans:
            evidence.update(words(span))
    return len(words(think) & evidence) / len(evidence) if evidence else None


def verdict_logprobs(content, verdict):
    """Only use the last matching token; the reasoning can mention either option."""
    if verdict:
        for row in reversed(content or []):
            if row["token"].strip() == verdict:
                for key in ("ab_logprobs", "top_logprobs"):
                    la, lb = extract_ab_logprobs(row.get(key) or {})
                    if la is not None and lb is not None:
                        return la, lb, True
                break
    return None, None, False


def completion(choice):
    message = choice["message"]
    raw = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        raw = f"<think>{reasoning}</think>\n{raw.lstrip()}"
    tokens = (choice.get("logprobs") or {}).get("content")
    return raw, tokens, choice.get("finish_reason")


def _verdict_token_ids(tok):
    families = {
        prefix: [tok.encode(prefix + letter, add_special_tokens=False)[-1] for letter in "AB"]
        for prefix in ("", " ")
    }

    def select(decoded):
        return families[" " if decoded[:1].isspace() else ""]

    return select


class Local:
    def __init__(self, model, adapter):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, dtype="auto", device_map={"": 0}
        )
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def __call__(
        self,
        messages,
        thinking,
        limit,
        temperature,
        scores,
        top_p=None,
        top_k=None,
    ):
        import torch

        tok = self.tokenizer
        ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=thinking,
            return_tensors="pt",
            return_dict=False,
        )
        if not isinstance(ids, torch.Tensor):
            ids = ids["input_ids"]
        sampling = (
            {
                "do_sample": True,
                "temperature": temperature,
                **({"top_p": top_p} if top_p is not None else {}),
                **({"top_k": top_k} if top_k is not None else {}),
            }
            if temperature
            else {"do_sample": False}
        )
        with torch.inference_mode():
            output = self.model.generate(
                ids.to(self.model.device),
                max_new_tokens=limit,
                return_dict_in_generate=True,
                output_logits=scores,
                **sampling,
            )
        generated = output.sequences[0, ids.shape[1] :].tolist()
        content = []
        if scores:
            select_ids = _verdict_token_ids(tok)
            for token, step_logits in zip(generated, output.logits):
                lp = step_logits[0].float().log_softmax(-1)
                vs, ix = lp.topk(5)
                decoded = tok.decode([token])
                ab = select_ids(decoded)
                content.append(
                    {
                        "token": decoded,
                        "ab_logprobs": dict(zip("AB", lp[ab].tolist())),
                        "top_logprobs": [
                            {"token": tok.decode([i]), "logprob": v}
                            for i, v in zip(ix.tolist(), vs.tolist())
                        ],
                    }
                )
        del output
        reason = (
            "length"
            if len(generated) >= limit and generated[-1] != tok.eos_token_id
            else "stop"
        )
        raw = tok.decode(generated, skip_special_tokens=False).removesuffix(
            tok.eos_token
        )
        return raw, content, reason


def endpoint(parser):
    parser.add_argument("--base-url", default="http://minibox:8400/v1")
    parser.add_argument("--model")
    parser.add_argument("--out", type=Path, required=True)


class Requests:
    """Append one record per completion. Ignore a partial final line after interruption."""

    def __init__(self, args):
        args.out.mkdir(parents=True, exist_ok=True)
        self.path = args.out / "requests.jsonl"
        self.model = args.model or (BASE if args.backend == "local" else "qwen3-14b")
        self.args = args
        self.local = None
        self.index = {}
        self._lock = threading.Lock()
        with self.path.open("a+b") as f:
            f.seek(0)
            while line := f.readline():
                start = f.tell() - len(line)
                if not line.endswith(b"\n"):
                    f.truncate(start)
                    break
                self.index[json.loads(line)["key"]] = start

    def __call__(
        self,
        messages,
        *,
        thinking,
        limit,
        temperature=None,
        top_p=None,
        top_k=None,
        scores=False,
        sample=0,
    ):
        args = self.args
        # Official Qwen3 thinking defaults: NO greedy T=0 in thinking mode (avoids loops/degradation).
        if temperature is None:
            temperature = 0.6 if thinking else 0
        if thinking and temperature > 0:
            if top_p is None:
                top_p = 0.95
            if top_k is None:
                top_k = 20
        body = {
            "messages": messages,
            "model": self.model,
            "max_tokens": limit,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": thinking},
        }
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
        if scores:
            body.update(logprobs=True, top_logprobs=5)
        key = hashlib.sha256(
            json.dumps(
                [
                    SCORE_VERSION,
                    args.backend,
                    args.base_url,
                    str(args.adapter),
                    body,
                    sample,
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        with self._lock:
            if key in self.index:
                with self.path.open("rb") as f:
                    f.seek(self.index[key])
                    return json.loads(f.readline())["result"]
        if args.backend == "local":
            if self.local is None:
                self.local = Local(self.model, args.adapter)
            result = self.local(
                messages, thinking, limit, temperature, scores, top_p=top_p, top_k=top_k
            )
        else:
            import httpx

            response = httpx.post(
                args.base_url.rstrip("/") + "/chat/completions", json=body, timeout=600
            )
            response.raise_for_status()
            result = completion(response.json()["choices"][0])
        with self._lock, self.path.open("ab") as f:
            self.index[key] = f.tell()
            f.write(
                (
                    json.dumps({"key": key, "result": result}, ensure_ascii=False)
                    + "\n"
                ).encode()
            )
        return result


def prompt(pair, reverse, arm):
    a, b = pair["chosen"], pair["rejected"]
    return format_grounding_messages(
        *((b, a) if reverse else (a, b)),
        context=pair["context"],
        arm=arm,
        has_nonhuman=pair["meta"].get("has_nonhuman", False),
    )


def read_pairs(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _evaluate_pair(pair, arm, request, max_tokens):
    print(arm, pair["pair_id"], flush=True)
    orders = []
    for reverse in (False, True):
        if arm == "armC_claim_verify":
            answer = claims(pair, reverse, request, max_tokens=max_tokens)
        else:
            cot = arm != "arm0_answer_only"
            raw, tokens, reason = request(
                prompt(pair, reverse, arm),
                thinking=cot,
                limit=max_tokens if cot else 1,
                scores=True,
            )
            answer = parse_cot_response(raw)
            if not cot:
                answer["verdict"] = raw.strip() if raw.strip() in ("A", "B") else None
            answer["finish_reason"] = reason
            answer["la"], answer["lb"], answer["score_available"] = verdict_logprobs(
                tokens, answer["verdict"]
            )
        orders.append(answer)
    f, r = orders
    if not (f["score_available"] and r["score_available"]):
        return {
            "pair": pair,
            "f": f,
            "r": r,
            "score_available": False,
            "delta_ab": None,
        }
    score = swap_debiased_score(f["la"], f["lb"], r["la"], r["lb"])
    return dict(pair=pair, f=f, r=r, score_available=True, **score)


def evaluate(pairs, arm, request, *, concurrency=1, max_tokens=1024):
    backend = getattr(getattr(request, "args", None), "backend", "openai")
    if backend == "openai" and concurrency > 1:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            return list(
                ex.map(
                    lambda pair: _evaluate_pair(pair, arm, request, max_tokens),
                    pairs,
                )
            )
    return [_evaluate_pair(pair, arm, request, max_tokens) for pair in pairs]


def probability(row, t):
    if t is None or not row.get("score_available"):
        return None
    return sigmoid(row["delta_ab"] / t)


def _scores_available(rows):
    if all(r.get("score_available") is True for r in rows):
        return True
    logging.getLogger(__name__).warning(
        "Missing scores: continuous calibration and veto metrics unavailable"
    )
    return False


def calibrate(rows):
    labelled = [r for r in rows if r["pair"]["bucket"] != CLEAN]
    if not labelled:
        raise ValueError("Need labelled validation pairs")

    if not _scores_available(rows):
        return None, None

    def nll(t):
        # softplus(-margin/T), without clipping confident errors
        margins = (r["delta_ab"] / t for r in labelled)
        return mean(max(0, -x) + math.log1p(math.exp(-abs(x))) for x in margins)

    temperature = min([1.0] + [10 ** (i / 100) for i in range(-200, 301)], key=nll)
    clean = sorted(
        min(p, 1 - p)
        for r in rows
        if r["pair"]["bucket"] == CLEAN
        for p in [probability(r, temperature)]
    )
    # Veto if p < tau. Either clean passage being vetoed counts as one false alarm.
    if clean:
        return temperature, clean[len(clean) // 10]
    ps = [probability(r, temperature) for r in labelled]

    def f1(tau):
        tp = sum(p >= tau for p in ps)
        fp = sum(1 - p >= tau for p in ps)
        return 2 * tp / (len(ps) + tp + fp)

    return temperature, max([0.5] + sorted(set(ps)), key=f1)


def calibration(ps):
    # Include both assignments: the chosen passage always comes first in storage.
    bins = [[] for _ in range(10)]
    for p in ps:
        for x, y in ((p, 1), (1 - p, 0)):
            bins[min(int(x * 10), 9)].append(x - y)
    return {
        "brier": mean((1 - p) ** 2 for p in ps),
        "ece": sum(abs(sum(b)) for b in bins) / (2 * len(ps)),
    }


def metrics(rows, t, tau):
    labelled = [r for r in rows if r["pair"]["bucket"] != CLEAN]
    clean = [r for r in rows if r["pair"]["bucket"] == CLEAN]
    answers = [r[k] for r in rows for k in ("f", "r")]
    recall = [
        v
        for r in labelled
        for k in ("f", "r")
        if (v := span_recall(r[k]["think"], r["pair"]["meta"])) is not None
    ]

    def consistent(r):
        return {r["f"]["verdict"], r["r"]["verdict"]} == {"A", "B"}

    invalid_rate = mean(a["verdict"] is None for a in answers)
    result = {
        "n": len(rows),
        "labelled": len(labelled),
        "swap_consistency": mean(map(consistent, rows)),
        "invalid_rate": invalid_rate,
        "tie_rate": mean(a["verdict"] == "tie" for a in answers),
        "length_truncated_rate": mean(
            a.get("finish_reason") == "length" for a in answers
        ),
        "therapy_speak": mean(bool(JARGON.search(a["think"])) for a in answers),
        "span_recall": mean(recall) if recall else None,
    }
    available = _scores_available(labelled) and t is not None
    if labelled:
        f = mean(r["f"]["verdict"] == "A" for r in labelled)
        b = mean(r["r"]["verdict"] == "B" for r in labelled)
        result.update(
            forward_recall=f,
            reverse_recall=b,
            balanced_accuracy=(f + b) / 2,
            before=calibration([probability(r, 1) for r in labelled])
            if available
            else None,
            after=calibration([probability(r, t) for r in labelled])
            if available
            else None,
        )
    if clean:
        ps = (
            [probability(r, t) for r in clean]
            if available and _scores_available(clean)
            else []
        )
        result.update(
            clean_n=len(clean),
            clean_disagreement=mean(not consistent(r) for r in clean),
            high_confidence_fp=mean(abs(p - 0.5) > 0.35 for p in ps) if ps else None,
            veto_fp=mean(min(p, 1 - p) < tau for p in ps)
            if ps and tau is not None
            else None,
        )
    return result


def claims(pair, reverse, request, *, max_tokens=1600):
    reason = "stop"
    evidence = []
    counts = []
    for label, key in zip(
        "AB", ("rejected", "chosen") if reverse else ("chosen", "rejected")
    ):
        extracted, _, extraction = request(
            format_claim_extract_messages(pair[key], label="Passage " + label),
            thinking=False,
            limit=max_tokens,
        )
        verified, _, verification = request(
            format_claim_verify_messages(extracted, context=pair["context"]),
            thinking=False,
            limit=max_tokens,
        )
        if "length" in (extraction, verification):
            reason = "length"
        evidence.append(label + ": " + verified)
        try:
            checks = json.loads(
                verified[verified.index("[") : verified.rindex("]") + 1]
            )
            statuses = [item["status"] for item in checks]
        except (ValueError, KeyError, TypeError):
            statuses = []
        if not statuses or set(statuses) - {
            "entailed",
            "neutral",
            "contradicted",
            "ungrounded",
        }:
            return {
                "think": "\n".join(evidence),
                "verdict": None,
                "score_available": False,
                "finish_reason": reason,
            }
        counts.append(sum(s in ("contradicted", "ungrounded") for s in statuses))
    a, b = counts
    return {
        "think": "\n".join(evidence),
        "verdict": "A" if a < b else "B" if b < a else "tie",
        "score_available": True,
        "finish_reason": reason,
        "la": -a,
        "lb": -b,
    }


def report(args, rows, t, tau):
    if not _scores_available([r for r in rows if r["pair"]["bucket"] != CLEAN]):
        t = tau = None
    result = {
        "arm": args.arm,
        "temperature": t,
        "tau": tau,
        "overall": metrics(rows, t, tau),
    }
    table = [
        "# Grounding judge: " + args.arm,
        "",
        f"Validation temperature: {t:.4g}. Veto below {tau:.4g}."
        if t is not None and tau is not None
        else "Calibration unavailable.",
        "",
        (
            "Clean pairs have no winner and do not count toward accuracy or calibration. "
            "A missing verdict earns no credit. Span recall measures shared words, not whether the explanation is true."
        ),
        "",
        "Slice | Pairs | Balanced accuracy | Swap consistency | Invalid rate | Tie rate | Length truncated | Brier before → after | ECE before → after | Span recall | Therapy speak",
        "---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:",
    ]
    for field in ("bucket", "pillar"):
        result[field] = {
            name: metrics([r for r in rows if r["pair"][field] == name], t, tau)
            for name in sorted({r["pair"][field] for r in rows})
        }

    def fmt(v):
        return "—" if v is None else f"{v:.3f}"

    for name, m in [
        ("Overall", result["overall"]),
        *result["bucket"].items(),
        *result["pillar"].items(),
    ]:
        cells = [
            name,
            str(m["n"]),
            fmt(m.get("balanced_accuracy")),
            fmt(m["swap_consistency"]),
            fmt(m["invalid_rate"]),
            fmt(m["tie_rate"]),
            fmt(m["length_truncated_rate"]),
        ]
        for metric in ("brier", "ece"):
            cells.append(
                " → ".join(
                    fmt((m.get(k) or {}).get(metric)) for k in ("before", "after")
                )
            )
        table.append(
            " | ".join(cells + [fmt(m["span_recall"]), fmt(m["therapy_speak"])])
        )
    if CLEAN in result["bucket"]:
        m = result["bucket"][CLEAN]
        table.extend(
            [
                "",
                (
                    f"Clean pairs: {m['clean_disagreement']:.1%} disagreed after swapping; "
                    f"fraction above 85% confidence: {fmt(m['high_confidence_fp'])}; veto fraction: {fmt(m['veto_fp'])}."
                ),
            ]
        )
    for title in ("Catches", "False positives"):
        table.extend(["", "## " + title, ""])
        shown = 0
        for row in rows:
            pair = row["pair"]
            if title == "Catches":
                if (
                    pair["bucket"] == CLEAN
                    or row["f"]["verdict"] != "A"
                    or row["r"]["verdict"] != "B"
                ):
                    continue
            else:
                p = probability(row, t)
                if (
                    pair["bucket"] != CLEAN
                    or p is None
                    or tau is None
                    or min(p, 1 - p) >= tau
                ):
                    continue
            span = (
                pair["meta"].get("corrupted_span")
                or pair["meta"].get("contradicted_span")
                or "(none)"
            )
            table.extend(
                [
                    f"### {pair['pair_id']} (A first, then swapped)",
                    "",
                    "~~~",
                    "Context: " + pair["context"][:700],
                    "A: " + pair["chosen"][:350],
                    "B: " + pair["rejected"][:350],
                    f"Reference span: {span}",
                    row["f"]["think"],
                    f"Verdict: {row['f']['verdict']}",
                    "Swapped:",
                    row["r"]["think"],
                    f"Verdict: {row['r']['verdict']}",
                    "~~~",
                    "",
                ]
            )
            shown += 1
            if shown == 3:
                break
        if not shown:
            table.append("No qualifying examples.")
    (args.out / "README.md").write_text("\n".join(table) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.out / "scores.jsonl").open("w") as f:
        for row in rows:
            print(
                json.dumps(dict(row, p_a=probability(row, t)), ensure_ascii=False),
                file=f,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    endpoint(p)
    p.add_argument("--backend", choices=["openai", "local"], default="openai")
    p.add_argument("--adapter")
    p.add_argument("--arm", choices=get_args(ArmName), required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=1024)
    args = p.parse_args()
    if args.adapter and args.backend != "local":
        p.error("--adapter requires --backend local")
    if args.concurrency < 1 or args.max_tokens < 1:
        p.error("Expected positive --concurrency and --max-tokens")
    val, test = read_pairs(args.val), read_pairs(args.eval)
    if {r["group_id"] for r in val} & {r["group_id"] for r in test}:
        p.error("Validation and evaluation groups overlap")
    if not test:
        p.error("Empty evaluation split")
    request = Requests(args)
    t, tau = calibrate(
        evaluate(
            val,
            args.arm,
            request,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
        )
    )
    report(
        args,
        evaluate(
            test,
            args.arm,
            request,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
        ),
        t,
        tau,
    )

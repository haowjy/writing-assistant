"""Independent $0 cross-family judge check using Tinker Free (Inkling-2-Mini:peft:65536:free).

Reads a `*_pairs_full.jsonl` file produced by `eval_ood.py` (with `prompt_id`, `prompt`,
`cand_prose`, `base_prose`), scores every pair in both `(cand, base)` and `(base, cand)`
orders via `TinkerFreeSampler`, caches every call to JSONL, and writes swap-averaged W/T/L.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from writing_assistant.priming.judge.generate_pillar1_pairs import (
    TINKER_FREE_MODEL_ID,
    TinkerFreeSampler,
    assert_safe_tinker_free_model,
    build_judge_messages,
    parse_ab_verdict,
)
from writing_assistant.priming.ral.rollout import atomic_write_json
from writing_assistant.priming.ral.writer_rl import _read_jsonl


async def score_pairs_tinker_crossfamily(
    pairs: Sequence[dict[str, Any]],
    *,
    cache_path: Path,
    model_id: str = TINKER_FREE_MODEL_ID,
    effort: float = 0.2,
    max_tokens: int = 4096,
    concurrency: int = 12,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run swap-averaged cross-family judging via Tinker Free Inkling-2-Mini."""
    model_id = assert_safe_tinker_free_model(model_id)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                cached[str(rec["key"])] = rec
            except (json.JSONDecodeError, KeyError):
                continue

    def messages_for(p: dict[str, Any], order: str) -> list[dict[str, str]]:
        a, b = p["cand_prose"], p["base_prose"]
        return build_judge_messages(p["prompt"], a, b) if order == "AB" else build_judge_messages(p["prompt"], b, a)

    def cache_key(p: dict[str, Any], order: str) -> str:
        request = [p["prompt_id"], model_id, effort, max_tokens, order, messages_for(p, order)]
        return hashlib.sha256(json.dumps(request).encode()).hexdigest()

    missing: list[tuple[str, dict[str, Any], str]] = []
    for p in pairs:
        for order in ("AB", "BA"):
            key = cache_key(p, order)
            if key not in cached or cached[key].get("verdict") not in ("A", "B"):
                missing.append((key, p, order))

    if missing:
        sampler = TinkerFreeSampler(model_id=model_id, effort=effort)
        await sampler.initialize()
        sem = asyncio.Semaphore(max(1, concurrency))
        lock = asyncio.Lock()

        async def _run_one(key: str, p: dict[str, Any], order: str) -> None:
            msgs = messages_for(p, order)
            async with sem:
                res = await sampler.sample_judge(msgs, max_tokens=max_tokens)
            verdict = parse_ab_verdict(str(res.get("content") or "")) if res.get("ok") else None
            rec = {
                "key": key,
                "prompt_id": str(p["prompt_id"]),
                "order": order,
                "ok": bool(res.get("ok")),
                "verdict": verdict,
                "content": str(res.get("content") or "")[:300],
                "finish_reason": res.get("finish_reason", ""),
                "parse_error": res.get("parse_error", ""),
            }
            async with lock:
                cached[key] = rec
                with cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()

        print(f"[TinkerCrossFamily] Scoring {len(missing)} order calls ({len(pairs)} pairs) via {model_id}...", flush=True)
        await asyncio.gather(*[_run_one(k, p, o) for k, p, o in missing])

    wins = ties = losses = invalid = flips = 0
    scores: list[float] = []
    per_pair: list[dict[str, Any]] = []

    for p in pairs:
        pid = str(p["prompt_id"])
        k_ab = cache_key(p, "AB")
        k_ba = cache_key(p, "BA")
        v_ab = (cached.get(k_ab) or {}).get("verdict")
        v_ba = (cached.get(k_ba) or {}).get("verdict")

        # In AB order: A=cand, B=base. In BA order: A=base, B=cand.
        if v_ab in ("A", "B") and v_ba in ("A", "B"):
            cand_ab = 1.0 if v_ab == "A" else 0.0
            cand_ba = 1.0 if v_ba == "B" else 0.0
            score = 0.5 * (cand_ab + cand_ba)
            scores.append(score)
            if cand_ab == 1.0 and cand_ba == 1.0:
                wins += 1
                verdict = "win"
            elif cand_ab == 0.0 and cand_ba == 0.0:
                losses += 1
                verdict = "loss"
            else:
                ties += 1
                flips += 1
                verdict = "tie_flip"
        else:
            invalid += 1
            score = None
            verdict = "invalid"

        per_pair.append(
            {
                "prompt_id": pid,
                "verdict_ab": v_ab,
                "verdict_ba": v_ba,
                "tinker_score_cand": score,
                "tinker_verdict": verdict,
            }
        )

    valid_pairs = wins + ties + losses
    summary = {
        "judge_model": model_id,
        "effort": effort,
        "n_pairs": len(pairs),
        "valid_pairs": valid_pairs,
        "invalid_pairs": invalid,
        "W": wins,
        "T": ties,
        "L": losses,
        "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
        "agreed_win_rate": round(wins / (wins + losses), 4) if (wins + losses) > 0 else None,
        "flip_rate": round(flips / valid_pairs, 4) if valid_pairs > 0 else None,
    }
    return summary, per_pair


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score Base vs Cand OOD pairs with Tinker Free Inkling-2-Mini.")
    parser.add_argument("--pairs-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-id", type=str, default=TINKER_FREE_MODEL_ID)
    parser.add_argument("--effort", type=float, default=0.2)
    parser.add_argument("--concurrency", type=int, default=12)
    args = parser.parse_args(argv)

    pairs = _read_jsonl(args.pairs_jsonl)
    summary, per_pair = asyncio.run(
        score_pairs_tinker_crossfamily(
            pairs,
            cache_path=args.out_dir / "tinker_crossfamily_cache.jsonl",
            model_id=args.model_id,
            effort=args.effort,
            concurrency=args.concurrency,
        )
    )
    atomic_write_json(args.out_dir / "tinker_crossfamily_summary.json", summary)
    atomic_write_json(args.out_dir / "tinker_crossfamily_per_pair.json", per_pair)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

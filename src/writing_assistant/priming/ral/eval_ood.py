"""Apples-to-apples Base vs RL Checkpoint evaluation on held-out val and OOD prompts_v2/prose.jsonl.

Generates matched rollouts with identical sampling settings (official Qwen3 non-thinking:
T=0.7, top_p=0.8, top_k=20, enable_thinking=False), scores head-to-head via minibox:8401
(`qwen3-14b-judge-v3.1`, T=1.4472, two-order swap-debiased), computes Layer-0 veto & basic
surface stats, and exports full verbatim before/after passages + readable README.md.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from writing_assistant.judges.adapters import AuditCache, PairwiseOpenAIAdapter
from writing_assistant.judges.layer0_gate import check_layer0_veto
from writing_assistant.judges.fiction_prompts import format_fiction_messages
from writing_assistant.priming.ral.rollout import (
    DEFAULT_WRITER_MODEL,
    atomic_write_json,
    atomic_write_text,
    free_cuda,
    normalize_markdown_formatting,
    resolve_model_path,
    split_thinking_tokens,
    surface_diagnostics,
)
from writing_assistant.priming.ral.writer_rl import (
    DEFAULT_JUDGE_BASE_URL,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_JUDGE_TEMPERATURE,
    _encode_prompt,
    _read_jsonl,
    _write_jsonl,
)

DEFAULT_OOD_PROSE_PATH = Path(__file__).resolve().parents[2] / "evals" / "prompts_v2" / "prose.jsonl"


def _one_sample_t_ci_and_p(values: Sequence[float], *, popmean: float = 0.5) -> tuple[float | None, float | None, float | None]:
    """Return `(ci95_low, ci95_high, two_sided_p)` for a one-sample t-test of `values` vs `popmean`."""
    n = len(values)
    if n < 2:
        return None, None, None
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    if se == 0.0:
        p = 0.0 if mean != popmean else 1.0
        return mean, mean, p
    try:
        from scipy import stats

        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        t_stat = (mean - popmean) / se
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    except ImportError:
        t_crit = 1.959963984540054
        z = abs(mean - popmean) / se
        p_val = float(math.erfc(z / math.sqrt(2.0)))
    return mean - t_crit * se, mean + t_crit * se, p_val


def distinct_n(texts: Sequence[str], n: int = 2) -> float:
    """Corpus-level distinct-n (unique n-grams / total n-grams)."""
    total = 0
    uniq: set[tuple[str, ...]] = set()
    for t in texts:
        words = t.lower().split()
        if len(words) < n:
            continue
        for i in range(len(words) - n + 1):
            uniq.add(tuple(words[i : i + n]))
            total += 1
    return (len(uniq) / total) if total > 0 else 0.0


def generate_arm_rollouts(
    prompts: Sequence[dict[str, Any]],
    *,
    out_path: Path,
    writer_model: str = DEFAULT_WRITER_MODEL,
    lora_dir: Path | None = None,
    enable_thinking: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    max_seq_len: int = 4096,
    max_new_tokens: int = 1536,
    batch_size: int = 4,
    seed: int = 1234,
) -> list[dict[str, Any]]:
    """Generate (or reload cached) rollouts for one model arm on `prompts`."""
    identity = [prompts, writer_model, enable_thinking, temperature, top_p, top_k,
                max_seq_len, max_new_tokens, batch_size, seed]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    if lora_dir is not None:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            with (lora_dir / name).open("rb") as f:
                digest.update(hashlib.file_digest(f, "sha256").digest())
    generation_id = digest.hexdigest()
    if out_path.exists():
        existing = _read_jsonl(out_path)
        if len(existing) != len(prompts) or any(r.get("generation_id") != generation_id for r in existing):
            raise ValueError(f"Unverified or mismatched generation cache: {out_path}; use a fresh path")
        print(f"[EvalOOD] Reusing {len(existing)} cached rollouts from {out_path}", flush=True)
        return existing

    import torch
    import unsloth  # noqa: F401
    from peft import PeftModel
    from unsloth import FastLanguageModel

    t0 = time.monotonic()
    model_path = resolve_model_path(writer_model)
    model, tok = FastLanguageModel.from_pretrained(
        model_path,
        max_seq_length=max_seq_len,
        load_in_4bit=True,
        dtype=None,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    if lora_dir is not None:
        model = PeftModel.from_pretrained(model, str(lora_dir), is_trainable=False)

    FastLanguageModel.for_inference(model)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    close_ids = tok.encode("</think>", add_special_tokens=False) if enable_thinking else []
    close_think_id = int(close_ids[-1]) if close_ids else None
    max_prompt_len = max_seq_len - max_new_tokens

    rows: list[dict[str, Any]] = []
    try:
        for b_start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[b_start : b_start + batch_size]
            torch.manual_seed(seed + b_start)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + b_start)

            encoded_list: list[list[int]] = []
            for p in batch_prompts:
                ids = _encode_prompt(tok, str(p["prompt"]), enable_thinking, max_prompt_len)
                encoded_list.append(ids)

            max_len = max(len(x) for x in encoded_list)
            padded_ids = [[pad_id] * (max_len - len(x)) + x for x in encoded_list]
            attn_masks = [[0] * (max_len - len(x)) + [1] * len(x) for x in encoded_list]

            input_ids = torch.tensor(padded_ids, dtype=torch.long, device=model.device)
            attention_mask = torch.tensor(attn_masks, dtype=torch.long, device=model.device)

            with torch.inference_mode():
                gen = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                    use_cache=True,
                )

            for i, p in enumerate(batch_prompts):
                raw_comp = gen[i, max_len:].tolist()
                hit_eos = False
                comp_ids: list[int] = []
                for tid in raw_comp:
                    comp_ids.append(int(tid))
                    if eos_id is not None and tid == eos_id:
                        hit_eos = True
                        break
                if not hit_eos and pad_id is not None:
                    while comp_ids and comp_ids[-1] == pad_id:
                        comp_ids.pop()

                raw_text = tok.decode(comp_ids, skip_special_tokens=True)
                if enable_thinking:
                    prose, unclosed, think_toks, prose_toks = split_thinking_tokens(comp_ids, raw_text, close_think_id)
                else:
                    prose, unclosed, think_toks, prose_toks = raw_text.strip(), False, 0, len(comp_ids)
                veto = (
                    {"passed": False, "reasons": ["unclosed_think_tag"]}
                    if unclosed
                    else check_layer0_veto(prose, prompt=str(p["prompt"]))
                )
                diag = surface_diagnostics(prose)
                rows.append(
                    {
                        "prompt_id": str(p["prompt_id"]),
                        "generation_id": generation_id,
                        "sample_idx": 0,
                        "task_type": str(p.get("task_type", "prose")),
                        "genre": str(p.get("genre", "")),
                        "title": str(p.get("title", "")),
                        "prompt": str(p["prompt"]),
                        "prose": prose,
                        "hit_eos": hit_eos,
                        "comp_tokens": len(comp_ids),
                        "think_tokens": think_toks,
                        "prose_tokens": prose_toks,
                        "unclosed_think": unclosed,
                        "word_count": int(diag["word_count"]),
                        "dialogue_ratio": round(float(diag["dialogue_ratio"]), 4),
                        "layer0_passed": bool(veto["passed"]),
                        "layer0_reasons": list(veto["reasons"]),
                    }
                )
            print(
                f"[EvalOOD] Generated {min(b_start + batch_size, len(prompts))}/{len(prompts)} "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )
    finally:
        del model, tok
        free_cuda()

    _write_jsonl(out_path, rows)
    return rows


def score_head_to_head(
    base_rows: Sequence[dict[str, Any]],
    cand_rows: Sequence[dict[str, Any]],
    *,
    judge_base_url: str = DEFAULT_JUDGE_BASE_URL,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_temperature: float = DEFAULT_JUDGE_TEMPERATURE,
    cache_path: Path | None = None,
    tie_band: float = 0.05,
    normalize_formatting: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score candidate (A) vs base (B) head-to-head with swap debiasing and Layer-0 stats."""
    base_by_id = {str(r["prompt_id"]): r for r in base_rows}
    cand_by_id = {str(r["prompt_id"]): r for r in cand_rows}
    if (not base_rows or len(base_by_id) != len(base_rows) or len(cand_by_id) != len(cand_rows)
            or base_by_id.keys() != cand_by_id.keys()
            or any(b["prompt"] != cand_by_id[k]["prompt"] for k, b in base_by_id.items())):
        raise ValueError("Expected matching, unique, nonempty prompt sets")
    shared_ids = list(base_by_id)

    def _prep(text: str) -> str:
        return normalize_markdown_formatting(text) if normalize_formatting else text

    pairs = [
        {
            "pair_id": pid,
            "chosen": _prep(cand_by_id[pid]["prose"]),
            "rejected": _prep(base_by_id[pid]["prose"]),
            "context": base_by_id[pid]["prompt"],
            "kind": "prose",
        }
        for pid in shared_ids
    ]

    adapter = PairwiseOpenAIAdapter(
        checkpoint_id=judge_model,
        base_url=judge_base_url,
        model=judge_model,
        format_messages=format_fiction_messages,
        concurrency=4,
        temperature=judge_temperature,
    )
    cache = AuditCache(cache_path) if cache_path is not None else None
    scored = asyncio.run(adapter.score_pairs_async(pairs, cache=cache))

    wins = ties = losses = invalid = 0
    p_vals: list[float] = []
    pos_biases: list[float] = []
    merged: list[dict[str, Any]] = []

    for pid, sc in zip(shared_ids, scored, strict=True):
        b = base_by_id[pid]
        c = cand_by_id[pid]
        pa = float(sc["p_a"]) if sc.get("valid") and sc.get("p_a") is not None else None
        if pa is None:
            invalid += 1
            verdict = "invalid"
        else:
            p_vals.append(pa)
            if sc.get("pos_bias") is not None:
                pos_biases.append(abs(float(sc["pos_bias"])))
            if pa > 0.5 + tie_band:
                wins += 1
                verdict = "win"
            elif pa < 0.5 - tie_band:
                losses += 1
                verdict = "loss"
            else:
                ties += 1
                verdict = "tie"

        merged.append(
            {
                "prompt_id": pid,
                "genre": b.get("genre", ""),
                "task_type": b.get("task_type", ""),
                "title": b.get("title", ""),
                "prompt": b["prompt"],
                "base_prose": b["prose"],
                "cand_prose": c["prose"],
                "base_words": b["word_count"],
                "cand_words": c["word_count"],
                "base_hit_eos": b["hit_eos"],
                "cand_hit_eos": c["hit_eos"],
                "base_layer0_passed": b["layer0_passed"],
                "cand_layer0_passed": c["layer0_passed"],
                "base_dialogue_ratio": b["dialogue_ratio"],
                "cand_dialogue_ratio": c["dialogue_ratio"],
                "judge_p_cand_wins": round(pa, 5) if pa is not None else None,
                "judge_delta_ab": round(float(sc["delta_ab"]), 5) if sc.get("delta_ab") is not None else None,
                "judge_pos_bias": round(float(sc["pos_bias"]), 5) if sc.get("pos_bias") is not None else None,
                "judge_verdict": verdict,
            }
        )

    if not p_vals:
        raise ValueError("No valid judge pairs")

    base_words = [base_by_id[pid]["word_count"] for pid in shared_ids]
    cand_words = [cand_by_id[pid]["word_count"] for pid in shared_ids]
    base_think = [int(base_by_id[pid].get("think_tokens", 0)) for pid in shared_ids]
    cand_think = [int(cand_by_id[pid].get("think_tokens", 0)) for pid in shared_ids]
    sat_count = sum(1 for p in p_vals if p <= 0.05 or p >= 0.95)
    strict_wins = sum(1 for p in p_vals if p > 0.5)
    ci_lo, ci_hi, p_val_50 = _one_sample_t_ci_and_p(p_vals, popmean=0.5)

    summary = {
        "n_pairs": len(shared_ids),
        "judge_model": judge_model,
        "judge_temperature": judge_temperature,
        "normalize_formatting": normalize_formatting,
        "valid_pairs": len(p_vals),
        "invalid_pairs": invalid,
        "mean_p_cand_wins": round(float(np.mean(p_vals)), 4) if p_vals else None,
        "ci95_low": round(ci_lo, 4) if ci_lo is not None else None,
        "ci95_high": round(ci_hi, 4) if ci_hi is not None else None,
        "p_value_vs_50": round(p_val_50, 5) if p_val_50 is not None else None,
        "std_p": round(float(np.std(p_vals)), 4) if len(p_vals) >= 2 else None,
        "sat_rate": round(sat_count / len(p_vals), 4) if p_vals else None,
        "mean_abs_pos_bias": round(float(np.mean(pos_biases)), 4) if pos_biases else None,
        "strict_win_rate": round(strict_wins / len(p_vals), 4) if p_vals else None,
        "wins_ties_losses": {"W": wins, "T": ties, "L": losses, "tie_band": tie_band},
        "base": {
            "median_words": round(float(statistics.median(base_words)), 1) if base_words else 0.0,
            "mean_words": round(float(np.mean(base_words)), 1) if base_words else 0.0,
            "median_think_tokens": round(float(statistics.median(base_think)), 1) if base_think else 0.0,
            "p90_think_tokens": round(float(np.percentile(base_think, 90)), 1) if base_think else 0.0,
            "unclosed_think_rate": round(sum(1 for pid in shared_ids if base_by_id[pid].get("unclosed_think")) / max(1, len(shared_ids)), 4),
            "trunc_rate": round(sum(1 for pid in shared_ids if not base_by_id[pid]["hit_eos"]) / max(1, len(shared_ids)), 4),
            "layer0_veto_rate": round(sum(1 for pid in shared_ids if not base_by_id[pid]["layer0_passed"]) / max(1, len(shared_ids)), 4),
            "mean_dialogue_ratio": round(float(np.mean([base_by_id[pid]["dialogue_ratio"] for pid in shared_ids])), 4),
            "distinct_2": round(distinct_n([base_by_id[pid]["prose"] for pid in shared_ids], 2), 4),
        },
        "cand": {
            "median_words": round(float(statistics.median(cand_words)), 1) if cand_words else 0.0,
            "mean_words": round(float(np.mean(cand_words)), 1) if cand_words else 0.0,
            "median_think_tokens": round(float(statistics.median(cand_think)), 1) if cand_think else 0.0,
            "p90_think_tokens": round(float(np.percentile(cand_think, 90)), 1) if cand_think else 0.0,
            "unclosed_think_rate": round(sum(1 for pid in shared_ids if cand_by_id[pid].get("unclosed_think")) / max(1, len(shared_ids)), 4),
            "trunc_rate": round(sum(1 for pid in shared_ids if not cand_by_id[pid]["hit_eos"]) / max(1, len(shared_ids)), 4),
            "layer0_veto_rate": round(sum(1 for pid in shared_ids if not cand_by_id[pid]["layer0_passed"]) / max(1, len(shared_ids)), 4),
            "mean_dialogue_ratio": round(float(np.mean([cand_by_id[pid]["dialogue_ratio"] for pid in shared_ids])), 4),
            "distinct_2": round(distinct_n([cand_by_id[pid]["prose"] for pid in shared_ids], 2), 4),
        },
    }
    return summary, merged


def render_side_by_side_readme(
    summary: dict[str, Any],
    merged: Sequence[dict[str, Any]],
    *,
    cand_label: str,
    tinker_summary: dict[str, Any] | None = None,
    cpu_diag_summary: dict[str, Any] | None = None,
) -> str:
    """Render readable markdown report with full verbatim side-by-side examples (2 wins, 2 ties, 2 losses)."""
    wtl = summary["wins_ties_losses"]
    lines = [
        f"# Held-Out OOD Prose Evaluation: Base `Qwen3-8B` vs `{cand_label}`",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Base `Qwen3-8B` | Candidate | Delta |",
        "|---|---:|---:|---:|",
        f"| Median words | {summary['base']['median_words']:.1f} | {summary['cand']['median_words']:.1f} | {summary['cand']['median_words'] - summary['base']['median_words']:+.1f} |",
        f"| Mean words | {summary['base']['mean_words']:.1f} | {summary['cand']['mean_words']:.1f} | {summary['cand']['mean_words'] - summary['base']['mean_words']:+.1f} |",
        f"| Truncation rate | {summary['base']['trunc_rate']:.1%} | {summary['cand']['trunc_rate']:.1%} | {summary['cand']['trunc_rate'] - summary['base']['trunc_rate']:+.1%} |",
        f"| Layer-0 veto rate | {summary['base']['layer0_veto_rate']:.1%} | {summary['cand']['layer0_veto_rate']:.1%} | {summary['cand']['layer0_veto_rate'] - summary['base']['layer0_veto_rate']:+.1%} |",
        f"| Mean dialogue ratio | {summary['base']['mean_dialogue_ratio']:.3f} | {summary['cand']['mean_dialogue_ratio']:.3f} | {summary['cand']['mean_dialogue_ratio'] - summary['base']['mean_dialogue_ratio']:+.3f} |",
        f"| Corpus distinct-2 | {summary['base']['distinct_2']:.4f} | {summary['cand']['distinct_2']:.4f} | {summary['cand']['distinct_2'] - summary['base']['distinct_2']:+.4f} |",
        "",
        f"### Primary Judge (`{summary['judge_model']}`, `T={summary['judge_temperature']}`, swap-debiased, `N={summary['n_pairs']}`)",
        f"- **Mean `P(Cand > Base)`:** `{summary['mean_p_cand_wins']:.4f}` (strict `>0.5` win rate: `{summary['strict_win_rate']:.1%}`)",
        f"- **W / T / L** (±{wtl['tie_band']}): **`{wtl['W']}W / {wtl['T']}T / {wtl['L']}L`**",
        f"- **Judge health:** `Std P = {summary['std_p']:.4f}`, `Sat% = {summary['sat_rate']:.1%}`, `|PosBias| = {summary['mean_abs_pos_bias']:.4f}`",
        "",
    ]

    if tinker_summary:
        lines += [
            "### Independent Cross-Family Judge (`Inkling-2-Mini:peft:65536:free`, swap-averaged)",
            f"- **Agreed W / T / L:** `{tinker_summary['W']}W / {tinker_summary['T']}T / {tinker_summary['L']}L` (valid pairs: `{tinker_summary['valid_pairs']}/{tinker_summary['n_pairs']}`)",
            f"- **Swap-averaged score `P(Cand > Base)`:** `{tinker_summary['mean_score']:.4f}` (order-flip disagreement rate: `{tinker_summary['flip_rate']:.1%}`)",
            "",
        ]

    if cpu_diag_summary:
        lines += [
            "### Independent Zero-TTS CPU Diagnostics",
            "```json",
            json.dumps(cpu_diag_summary, indent=2),
            "```",
            "",
        ]

    # Pick 6 full verbatim examples: 2 strongest wins, 2 closest to 0.5, 2 strongest losses
    scored_rows = [r for r in merged if r.get("judge_p_cand_wins") is not None]
    by_p = sorted(scored_rows, key=lambda r: float(r["judge_p_cand_wins"]))
    losses_pick = by_p[:2]
    wins_pick = list(reversed(by_p[-2:]))
    ties_pick = sorted(scored_rows, key=lambda r: abs(float(r["judge_p_cand_wins"]) - 0.5))[:2]

    chosen: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for tag, group in [("Win", wins_pick), ("Near-Tie", ties_pick), ("Loss", losses_pick)]:
        for r in group:
            if r["prompt_id"] not in seen_ids:
                seen_ids.add(r["prompt_id"])
                chosen.append((tag, r))

    lines += ["## Full Verbatim Side-by-Side Passages (Unedited, Untruncated)", ""]
    for idx, (tag, r) in enumerate(chosen, 1):
        lines += [
            f"### Example {idx} ({tag}) — `{r['prompt_id']}` ({r['genre']}, `P(Cand>Base)={r['judge_p_cand_wins']:.3f}`)",
            "",
            "**Prompt:**",
            f"> {r['prompt'].replace(chr(10), chr(10) + '> ')}",
            "",
            f"**Base `Qwen3-8B`** ({r['base_words']} words, EOS={r['base_hit_eos']}, Layer0={r['base_layer0_passed']}):",
            "",
            r["base_prose"],
            "",
            f"**Candidate `{cand_label}`** ({r['cand_words']} words, EOS={r['cand_hit_eos']}, Layer0={r['cand_layer0_passed']}):",
            "",
            r["cand_prose"],
            "",
            "---",
            "",
        ]

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base Qwen3-8B vs RL checkpoint(s) on val or OOD prompts.")
    parser.add_argument("--prompts-path", type=Path, default=DEFAULT_OOD_PROSE_PATH)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--writer-model", type=str, default=DEFAULT_WRITER_MODEL)
    parser.add_argument("--lora-dir", type=Path, default=None, help="Candidate LoRA checkpoint directory")
    parser.add_argument("--cand-label", type=str, default="rl_ckpt")
    parser.add_argument("--base-rollouts", type=Path, default=None, help="Optional pre-generated base rollouts JSONL")
    parser.add_argument("--cand-rollouts", type=Path, default=None, help="Optional pre-generated candidate rollouts JSONL")
    parser.add_argument("--judge-base-url", type=str, default=DEFAULT_JUDGE_BASE_URL)
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-temperature", type=float, default=DEFAULT_JUDGE_TEMPERATURE)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--also-fmtnorm", action="store_true", help="Also score markdown/asterisk-normalized prose")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompts = _read_jsonl(args.prompts_path)
    temp, top_p = (0.6, 0.95) if args.enable_thinking else (0.7, 0.8)
    max_seq_len = args.max_seq_len if args.max_seq_len is not None else max(4096, args.max_new_tokens + 1024)

    if args.base_rollouts is not None and args.cand_rollouts is not None:
        base_rows = _read_jsonl(args.base_rollouts)
        cand_rows = _read_jsonl(args.cand_rollouts)
    else:
        base_path = args.base_rollouts if args.base_rollouts is not None else (args.out_dir / "base_rollouts.jsonl")
        base_rows = generate_arm_rollouts(
            prompts,
            out_path=base_path,
            writer_model=args.writer_model,
            lora_dir=None,
            enable_thinking=args.enable_thinking,
            temperature=temp,
            top_p=top_p,
            top_k=20,
            max_seq_len=max_seq_len,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            seed=args.seed,
        )

        if args.lora_dir is None and args.cand_rollouts is None:
            print(f"[EvalOOD] Generated base rollouts only at {base_path}", flush=True)
            return

        if args.cand_rollouts is not None:
            cand_rows = _read_jsonl(args.cand_rollouts)
        else:
            cand_path = args.out_dir / f"{args.cand_label}_rollouts.jsonl"
            cand_rows = generate_arm_rollouts(
                prompts,
                out_path=cand_path,
                writer_model=args.writer_model,
                lora_dir=args.lora_dir,
                enable_thinking=args.enable_thinking,
                temperature=temp,
                top_p=top_p,
                top_k=20,
                max_seq_len=max_seq_len,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                seed=args.seed,
            )

    summary, merged = score_head_to_head(
        base_rows,
        cand_rows,
        judge_base_url=args.judge_base_url,
        judge_model=args.judge_model,
        judge_temperature=args.judge_temperature,
        cache_path=args.out_dir / "judge_cache.jsonl",
    )
    atomic_write_json(args.out_dir / f"{args.cand_label}_summary.json", summary)
    _write_jsonl(args.out_dir / f"{args.cand_label}_pairs_full.jsonl", merged)
    readme = render_side_by_side_readme(summary, merged, cand_label=args.cand_label)
    atomic_write_text(args.out_dir / f"{args.cand_label}_README.md", readme)
    print(json.dumps(summary, indent=2), flush=True)

    if args.also_fmtnorm:
        fn_summary, fn_merged = score_head_to_head(
            base_rows,
            cand_rows,
            judge_base_url=args.judge_base_url,
            judge_model=args.judge_model,
            judge_temperature=args.judge_temperature,
            cache_path=args.out_dir / "judge_cache_fmtnorm.jsonl",
            normalize_formatting=True,
        )
        atomic_write_json(args.out_dir / f"{args.cand_label}_fmtnorm_summary.json", fn_summary)
        _write_jsonl(args.out_dir / f"{args.cand_label}_fmtnorm_pairs.jsonl", fn_merged)
        print("[EvalOOD] Formatting-normalized:", json.dumps(fn_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

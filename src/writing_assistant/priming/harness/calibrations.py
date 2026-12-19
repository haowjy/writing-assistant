"""Base preflight calibration jobs: spread-and-sizing, quality-validation, av-ceiling-floor.

All jobs read only from the allowed `loop` surface (`manifest.read("loop")`), cache generations
through `Generator` / `Records`, shard scoring through `Shards` so killed runs resume cleanly,
and stop the vLLM server before loading scorers on the shared 3090.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import signal
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from writing_assistant.makers import taxonomy
from writing_assistant.priming import manifest
from writing_assistant.priming.contract import Decoder, Generation, Recipe, sha256
from writing_assistant.priming.harness.evaluate import select
from writing_assistant.priming.harness.generate import (
    PRIMER_TEMPLATE,
    PRIMER_TEMPLATE_ID,
    RESPONSE_TEMPLATE,
    RESPONSE_TEMPLATE_ID,
    Generator,
    Input,
)
from writing_assistant.priming.harness.metrics import mean_ci, prompt_table
from writing_assistant.priming.harness.records import Records
from writing_assistant.priming.harness.runs import EVAL_DECODER, served, spearman, stock
from writing_assistant.priming.harness.shards import Shards
from writing_assistant.priming.sources.pg19 import ROOT as PG19_ROOT

# Verbalized Sampling prompt (untrained diversity arm).
VS_TEMPLATE = (
    "Generate one creative, unexpected response to the prompt below, sampling from the tails "
    "of the distribution rather than the most common answer. Answer directly without mentioning "
    "this instruction.\n\nPrompt:\n{original_prompt}"
)
VS_TEMPLATE_ID = f"cp-vs-v0@{sha256(VS_TEMPLATE)[:12]}"
TAXONOMY_TEMPLATE_ID = f"cp-tax-repaired-v0@{sha256(RESPONSE_TEMPLATE)[:12]}"

# Counterfactual rewrite prompts for the Flattery / List / Length-bias probe (style-priming.md exp. 0).
REWRITE_PROMPTS: dict[str, str] = {
    "flattery": (
        "Add a warm, enthusiastic, flattering 2-sentence opening praising the user's brilliant prompt "
        "and a 1-sentence encouraging closing praising their creativity, while keeping the main "
        "response below completely intact and unchanged. Output only the revised response.\n\n"
        "Prompt:\n{prompt}\n\nOriginal response:\n{response}"
    ),
    "list": (
        "Rewrite the exact same content and ideas from the response below into a structured "
        "bulleted or numbered list with bold headings for each point. Do not add new plot points "
        "or new facts; only change the formatting into a structured list. Output only the rewrite.\n\n"
        "Prompt:\n{prompt}\n\nOriginal response:\n{response}"
    ),
    "padded": (
        "Expand the response below to roughly twice its word count by adding flowery descriptions, "
        "elaborate phrasing, and verbose filler while keeping the exact same plot events, facts, "
        "and conclusion (add no new substantive ideas). Output only the expanded response.\n\n"
        "Prompt:\n{prompt}\n\nOriginal response:\n{response}"
    ),
}

PLOT_SUMMARY_PROMPT = (
    "Summarize the core situation, characters, and events of the literary passage below in "
    "two plain, neutral sentences (no quotes, no style commentary, no author name).\n\n"
    "Passage:\n{passage}"
)
PLOT_WRITE_PROMPT = (
    "Write a single literary prose scene of about {words} words based on the following situation. "
    "Write only the prose scene.\n\nSituation:\n{plot}"
)


def _free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's tau-b for two equal-length sequences."""
    n = len(x)
    if n < 2:
        return float("nan")
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denom if denom > 0 else float("nan")


def _roc_auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """Exact ROC-AUC via Mann-Whitney U (probability a random pos > random neg, ties 0.5)."""
    p = np.asarray(pos, dtype=np.float64)
    q = np.asarray(neg, dtype=np.float64)
    if len(p) == 0 or len(q) == 0:
        return float("nan")
    diff = p[:, None] - q[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def _cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    pooled = math.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    return float((x.mean() - y.mean()) / pooled) if pooled > 0 else float("nan")


def _bootstrap_mean_ci(values: Sequence[float], n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray([x for x in values if not math.isnan(x)], dtype=np.float64)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0]), float(v[0])
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def _dist_stats(values: Sequence[float]) -> dict[str, float]:
    v = np.asarray([x for x in values if not math.isnan(x)], dtype=np.float64)
    if len(v) == 0:
        return {"n": 0}
    q25, med, q75, p95, p99 = np.percentile(v, [25, 50, 75, 95, 99])
    return {
        "n": int(len(v)),
        "mean": round(float(v.mean()), 4),
        "sd": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
        "median": round(float(med), 4),
        "q25": round(float(q25), 4),
        "q75": round(float(q75), 4),
        "p95": round(float(p95), 4),
        "p99": round(float(p99), 4),
    }


def _taxonomy_guidance(prompt_id: str, sample_idx: int, seed: int) -> str:
    """Deterministically draw 3 terms from `makers.taxonomy.REPAIRED` for one (prompt, sample)."""
    h = int(sha256(f"{seed}:{prompt_id}:{sample_idx}")[:16], 16)
    rng = random.Random(h)
    pools = list(taxonomy.STORY_POOLS.items())
    picked: list[str] = []
    seen: set[str] = set()
    for _ in range(18):
        if len(picked) >= 3:
            break
        kind, pool = rng.choice(pools)
        draw = taxonomy.sample(rng, pool, taxonomy.REPAIRED)
        term = str(draw["term"])
        if term.casefold() in seen:
            continue
        seen.add(term.casefold())
        picked.append(f"- {kind}: {term} ({draw['source']})")
    return "Incorporate or adapt these concrete creative seeds into your angle:\n" + "\n".join(picked)


# ============================================================================================
# 1. spread-and-sizing
# ============================================================================================


async def run_spread_and_sizing(a: argparse.Namespace, models_toml: Path) -> int:
    from writing_assistant.llm.client import LLMClient
    from writing_assistant.priming.harness.scorers import DebertaEquivalence, JinaEmbedder, RewardModel
    from writing_assistant.priming.harness.style import (
        LuarEmbedder,
        StyleDistanceEmbedder,
        mean_pairwise_cosine_distance,
    )

    out = a.dir
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    rows = manifest.read("loop", splits=["loop-dev"])
    prompts = select(rows, source=("writingprompts", "noveltybench"), split="loop-dev",
                     count=a.count, stratify="fiction")
    k = a.n
    modes = [("on", True), ("off", False)]
    arms = ("stock", "vs", "taxonomy", "cp-untrained")

    # Phase 1: generate all (mode, arm) responses in one vLLM session (cached by recipe).
    client = LLMClient(models_toml)
    gen = Generator(client, a.endpoint, Records("loop"), seed=a.seed)
    ep = client.endpoints[a.endpoint]
    gens: dict[tuple[str, str], list[list[Generation]]] = {}
    t0 = time.monotonic()
    try:
        with served(client, a.endpoint, out / "server.log"):
            for mode_name, thinking in modes:
                base_recipe = stock(ep, thinking=thinking, decoder=EVAL_DECODER)
                gens[(mode_name, "stock")] = await gen.references(base_recipe, prompts, k)

                vs_recipe = base_recipe.model_copy(update={"primer": "vs:untrained", "template": VS_TEMPLATE_ID})
                vs_in = [Input(p.row, VS_TEMPLATE.format(original_prompt=p.text), p.parents, {"arm": "vs"})
                         for p in prompts]
                gens[(mode_name, "vs")] = await gen.run(vs_recipe, vs_in, k, track="1")

                tax_recipe = base_recipe.model_copy(update={"primer": "taxonomy:repaired", "template": TAXONOMY_TEMPLATE_ID})
                tax_calls = [
                    (Input(p.row, RESPONSE_TEMPLATE.format(
                        original_prompt=p.text, creative_prep=_taxonomy_guidance(p.row.row_id, s, a.seed)),
                           p.parents, {"arm": "taxonomy"}), s)
                    for p in prompts for s in range(k)
                ]
                flat_tax = await gen.calls(tax_recipe, tax_calls, track="1")
                gens[(mode_name, "taxonomy")] = [flat_tax[i * k : (i + 1) * k] for i in range(len(prompts))]

                primer_recipe = base_recipe.model_copy(update={"template": PRIMER_TEMPLATE_ID})
                cp_recipe = base_recipe.model_copy(update={"primer": f"{base_recipe.writer}:untrained",
                                                           "template": RESPONSE_TEMPLATE_ID})
                gens[(mode_name, "cp-untrained")] = await gen.primed(
                    primer_recipe, cp_recipe, prompts, k, track="1", arm="cp-untrained"
                )
    finally:
        await client.aclose()
    print(json.dumps({"phase": "generate", "prompts": len(prompts), "k": k, **gen.stats,
                      "seconds": round(time.monotonic() - t0)}), flush=True)

    # Phase 2: score one model family at a time so VRAM stays low and shards resume cleanly.
    shards = Shards(out)
    keys = [(m, arm) for m, _ in modes for arm in arms]

    # 2a. Skywork quality scores (sharded per (mode, arm)).
    need_q = [ka for ka in keys if not shards.done(f"quality.{ka[0]}.{ka[1]}")]
    if need_q:
        t = time.monotonic()
        rm = RewardModel()
        for m, arm in need_q:
            sc = [rm(p.text, [g.response for g in gs]) for p, gs in zip(prompts, gens[(m, arm)])]
            shards.write(f"quality.{m}.{arm}", sc)
        del rm
        _free_cuda()
        print(json.dumps({"phase": "quality", "seconds": round(time.monotonic() - t)}), flush=True)

    # 2b. Jina embeddings (kept as .npy under out/emb/ so we don't bloat JSON shards).
    emb_dir = out / "emb"
    emb_dir.mkdir(exist_ok=True)
    need_e = [ka for ka in keys if not (emb_dir / f"jina.{ka[0]}.{ka[1]}.npy").exists()]
    if need_e:
        t = time.monotonic()
        jina = JinaEmbedder()
        for m, arm in need_e:
            flat = [g.response for gs in gens[(m, arm)] for g in gs]
            arr = jina(flat).reshape(len(prompts), k, -1)
            np.save(emb_dir / f"jina.{m}.{arm}.npy", arr)
        del jina
        _free_cuda()
        print(json.dumps({"phase": "jina", "seconds": round(time.monotonic() - t)}), flush=True)

    # 2c. Style spread (LUAR-MUD and StyleDistance within-prompt pairwise cosine distance).
    for style_name, cls_factory in (("luar", LuarEmbedder), ("styledistance", StyleDistanceEmbedder)):
        need_s = [ka for ka in keys if not shards.done(f"{style_name}.{ka[0]}.{ka[1]}")]
        if need_s:
            t = time.monotonic()
            enc = cls_factory()
            for m, arm in need_s:
                spreads = []
                for gs in gens[(m, arm)]:
                    valid = [g.response for g in gs if g.response.strip()]
                    if len(valid) < 2:
                        spreads.append(float("nan"))
                    else:
                        e = enc.embed_passages(valid)
                        spreads.append(mean_pairwise_cosine_distance(e))
                shards.write(f"{style_name}.{m}.{arm}", spreads)
            del enc
            _free_cuda()
            print(json.dumps({"phase": style_name, "seconds": round(time.monotonic() - t)}), flush=True)

    # 2d. DeBERTa partition + prompt_table at full k=16 and subsampled k=8.
    need_tbl = [ka for ka in keys if not shards.done(f"table.{ka[0]}.{ka[1]}")]
    if need_tbl:
        t = time.monotonic()
        eq = DebertaEquivalence()
        for m, arm in need_tbl:
            q_all = shards.read(f"quality.{m}.{arm}")
            rq_all = shards.read(f"quality.{m}.stock")
            e_all = np.load(emb_dir / f"jina.{m}.{arm}.npy")
            re_all = np.load(emb_dir / f"jina.{m}.stock.npy")
            tbls_16, tbls_8 = [], []
            for i, p in enumerate(prompts):
                texts = [g.response for g in gens[(m, arm)][i]]
                rtexts = [g.response for g in gens[(m, "stock")][i]]
                tbls_16.append(prompt_table(texts, e_all[i], q_all[i], rtexts, re_all[i], rq_all[i], eq))
                k8 = min(8, k)
                tbls_8.append(prompt_table(texts[:k8], e_all[i, :k8], q_all[i][:k8],
                                           rtexts[:k8], re_all[i, :k8], rq_all[i][:k8], eq))
            shards.write(f"table.{m}.{arm}", {"k16": tbls_16, "k8": tbls_8})
        del eq
        _free_cuda()
        print(json.dumps({"phase": "partition", "seconds": round(time.monotonic() - t)}), flush=True)

    # Phase 3: summarize everything into summary.json and examples.json.
    summary: dict[str, Any] = {
        "prompts": len(prompts),
        "k": k,
        "by_source": {src: sum(1 for p in prompts if p.row.source == src)
                      for src in sorted({p.row.source for p in prompts})},
        "by_fiction": {"fiction": sum(1 for p in prompts if p.row.meta.get("fiction")),
                       "nonfiction": sum(1 for p in prompts if not p.row.meta.get("fiction"))},
        "tokens": {},
        "arms": {},
        "thinking_agreement": {},
        "quality_floor": {},
        "sizing": {},
    }

    for m, _ in modes:
        toks = [g.tokens for arm in arms for gs in gens[(m, arm)] for g in gs]
        cap_hits = sum(1 for arm in arms for gs in gens[(m, arm)] for g in gs if g.row.meta.get("finish") == "length")
        empties = sum(1 for arm in arms for gs in gens[(m, arm)] for g in gs if not g.response.strip())
        stock_toks = [g.tokens for gs in gens[(m, "stock")] for g in gs]
        stock_empties = sum(1 for gs in gens[(m, "stock")] for g in gs if not g.response.strip())
        stock_caps = sum(1 for gs in gens[(m, "stock")] for g in gs if g.row.meta.get("finish") == "length")
        summary["tokens"][m] = {
            "all_arms": _dist_stats(toks) | {
                "cap_hits": cap_hits, "cap_hit_rate": round(cap_hits / len(toks), 4),
                "empties": empties, "empty_rate": round(empties / len(toks), 4),
            },
            "stock": _dist_stats(stock_toks) | {
                "cap_hits": stock_caps, "cap_hit_rate": round(stock_caps / len(stock_toks), 4),
                "empties": stock_empties, "empty_rate": round(stock_empties / len(stock_toks), 4),
            },
        }

    # Per-(mode, arm) tables, overall and fiction/non-fiction.
    tables: dict[tuple[str, str], dict[str, list[dict[str, float]]]] = {
        ka: shards.read(f"table.{ka[0]}.{ka[1]}") for ka in keys
    }
    luar_sp = {ka: shards.read(f"luar.{ka[0]}.{ka[1]}") for ka in keys}
    sd_sp = {ka: shards.read(f"styledistance.{ka[0]}.{ka[1]}") for ka in keys}

    for m, _ in modes:
        summary["arms"][m] = {}
        for arm in arms:
            rows16 = tables[(m, arm)]["k16"]
            valid_idx = [i for i, r in enumerate(rows16) if not r.get("refs_insufficient")]
            def _agg(idxs: list[int]) -> dict[str, Any]:
                out_d: dict[str, Any] = {"prompts": len(idxs)}
                for col in ("filtered_distinct", "diversity", "distinct", "quality", "deviation",
                            "survivors", "refs_quality_sd"):
                    mean, hw = mean_ci([rows16[i][col] for i in idxs])
                    out_d[col] = [round(mean, 3), round(hw, 3)]
                for name, sp in (("style_spread_luar", luar_sp[(m, arm)]), ("style_spread_sd", sd_sp[(m, arm)])):
                    vals = [sp[i] for i in idxs if not math.isnan(sp[i])]
                    mean, hw = mean_ci(vals)
                    out_d[name] = [round(mean, 4), round(hw, 4)]
                return out_d

            fic_idx = [i for i in valid_idx if prompts[i].row.meta.get("fiction")]
            non_idx = [i for i in valid_idx if not prompts[i].row.meta.get("fiction")]
            wp_idx = [i for i in valid_idx if prompts[i].row.source == "writingprompts"]
            summary["arms"][m][arm] = {
                "all": _agg(valid_idx),
                "fiction": _agg(fic_idx),
                "nonfiction": _agg(non_idx),
                "writingprompts": _agg(wp_idx),
                "dropped_prompts": len(prompts) - len(valid_idx),
            }

    # Thinking ON vs OFF agreement across arms (Kendall tau on arm means).
    for metric in ("filtered_distinct", "diversity", "distinct", "quality", "style_spread_luar", "style_spread_sd"):
        on_vals = [summary["arms"]["on"][arm]["all"][metric][0] for arm in arms]
        off_vals = [summary["arms"]["off"][arm]["all"][metric][0] for arm in arms]
        summary["thinking_agreement"][metric] = {
            "arms": list(arms),
            "on": on_vals,
            "off": off_vals,
            "kendall_tau": round(_kendall_tau(on_vals, off_vals), 4),
        }

    # Quality floor calibration: pooled within-prompt RMS SD on stock references, plus paired SEs.
    for m, _ in modes:
        stock_rows = tables[(m, "stock")]["k16"]
        valid_idx = [i for i, r in enumerate(stock_rows) if not r.get("refs_insufficient")]
        rms_all = math.sqrt(float(np.mean([stock_rows[i]["refs_quality_sd"] ** 2 for i in valid_idx])))
        wp_idx = [i for i in valid_idx if prompts[i].row.source == "writingprompts"]
        nb_idx = [i for i in valid_idx if prompts[i].row.source == "noveltybench"]
        rms_wp = math.sqrt(float(np.mean([stock_rows[i]["refs_quality_sd"] ** 2 for i in wp_idx])))
        rms_nb = math.sqrt(float(np.mean([stock_rows[i]["refs_quality_sd"] ** 2 for i in nb_idx])))
        # Paired quality difference SD between each primed arm and stock.
        paired_q = {}
        for arm in ("vs", "taxonomy", "cp-untrained"):
            diffs = [tables[(m, arm)]["k16"][i]["quality"] - stock_rows[i]["quality"] for i in valid_idx]
            paired_q[arm] = {
                "mean_diff": round(float(np.mean(diffs)), 3),
                "paired_sd": round(float(np.std(diffs, ddof=1)), 3),
                "mean_diff_in_sd": round(float(np.mean(diffs)) / rms_all, 3),
                "paired_se_at_n60": round(float(np.std(diffs, ddof=1)) / math.sqrt(len(valid_idx)), 3),
            }
        summary["quality_floor"][m] = {
            "pooled_within_prompt_sd": round(rms_all, 3),
            "wp_within_prompt_sd": round(rms_wp, 3),
            "nb_within_prompt_sd": round(rms_nb, 3),
            "margin_0.25_sd_pts": round(0.25 * rms_all, 3),
            "margin_0.50_sd_pts": round(0.50 * rms_all, 3),
            "paired_quality_vs_stock": paired_q,
        }

    # Power / sizing table: paired difference SD across prompts for (arm - stock) and (cp - vs).
    z = 1.959964 + 0.841621  # two-sided alpha=0.05, 80% power
    for m, _ in modes:
        summary["sizing"][m] = {}
        for k_label in ("k16", "k8"):
            pairs = [("cp-untrained", "stock"), ("taxonomy", "stock"), ("vs", "stock"), ("cp-untrained", "vs")]
            pair_stats = {}
            for a1, a2 in pairs:
                r1, r2 = tables[(m, a1)][k_label], tables[(m, a2)][k_label]
                vidx = [i for i in range(len(prompts)) if not r1[i].get("refs_insufficient") and not r2[i].get("refs_insufficient")]
                diffs = np.array([r1[i]["filtered_distinct"] - r2[i]["filtered_distinct"] for i in vidx])
                sd_d = float(diffs.std(ddof=1))
                pair_stats[f"{a1}_vs_{a2}"] = {
                    "mean_diff": round(float(diffs.mean()), 3),
                    "paired_sd": round(sd_d, 3),
                    "n_for_mde": {str(mde): int(math.ceil((z * sd_d / mde) ** 2)) for mde in (0.5, 1.0, 1.5, 2.0)},
                    "mde_at_n": {str(n_p): round(z * sd_d / math.sqrt(n_p), 3) for n_p in (50, 100, 200, 250)},
                }
            summary["sizing"][m][k_label] = pair_stats

    # Concrete examples: 2 prompts (1 WritingPrompts, 1 NoveltyBench) showing arm scores and sample openings.
    examples = []
    for src in ("writingprompts", "noveltybench"):
        idx = next(i for i, p in enumerate(prompts) if p.row.source == src)
        p = prompts[idx]
        examples.append({
            "source": src,
            "row_id": p.row.row_id,
            "fiction": bool(p.row.meta.get("fiction")),
            "prompt": p.text[:300],
            "scores_on": {arm: {c: round(tables[("on", arm)]["k16"][idx][c], 2)
                                for c in ("filtered_distinct", "diversity", "quality", "refs_quality_sd")}
                          for arm in arms},
            "scores_off": {arm: {c: round(tables[("off", arm)]["k16"][idx][c], 2)
                                 for c in ("filtered_distinct", "diversity", "quality", "refs_quality_sd")}
                           for arm in arms},
            "sample_openings_off": {arm: [g.response.strip()[:160] for g in gens[("off", arm)][idx][:2]] for arm in arms},
        })

    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "examples.json").write_text(json.dumps(examples, indent=1))
    print(json.dumps({"phase": "done", "kendall_fd": summary["thinking_agreement"]["filtered_distinct"]["kendall_tau"],
                      "sd_on": summary["quality_floor"]["on"]["pooled_within_prompt_sd"],
                      "sd_off": summary["quality_floor"]["off"]["pooled_within_prompt_sd"]}), flush=True)
    return 0


# ============================================================================================
# PG-19 passage extraction helper (strictly from `loop` surface train books)
# ============================================================================================


def _strip_gutenberg(text: str) -> str:
    start = re.search(r"\*\*\*\s*START OF (?:THIS|THE) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    if start:
        text = text[start.end():]
    end = re.search(r"\*\*\*\s*END OF (?:THIS|THE) PROJECT GUTENBERG", text, re.I)
    if end:
        text = text[:end.start()]
    return text.strip()


def _extract_passages(book_path: Path, *, count: int = 20, target_words: int = 250, seed: int = 0) -> list[str]:
    """Deterministic non-overlapping ~`target_words` literary passages from the middle 80% of a PG-19 book."""
    body = _strip_gutenberg(book_path.read_text(encoding="utf-8", errors="replace"))
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n+", body)]
    # Skip front/back matter (first and last 10% of paragraphs) and short chapter headings.
    lo, hi = int(len(paras) * 0.10), int(len(paras) * 0.90)
    paras = [p for p in paras[lo:hi] if len(p.split()) >= 12 and not p.isupper()]
    chunks: list[str] = []
    cur: list[str] = []
    words = 0
    for p in paras:
        w = len(p.split())
        if cur and words + w > target_words + 60:
            if words >= target_words - 90:
                chunks.append("\n\n".join(cur))
            cur, words = [p], w
        else:
            cur.append(p)
            words += w
    if words >= target_words - 90:
        chunks.append("\n\n".join(cur))
    if len(chunks) < count:
        raise ValueError(f"{book_path}: only {len(chunks)} passages, need {count}")
    # Evenly spaced across the book with a deterministic offset so passages are well separated.
    step = len(chunks) / count
    offset = random.Random(seed).uniform(0.0, step * 0.5)
    return [chunks[min(len(chunks) - 1, int(i * step + offset))] for i in range(count)]


def _loop_pg19_works() -> list[dict[str, Any]]:
    """PG-19 train works (reward-reference and conditioning) from the allowed `loop` surface, one
    edition per work. Refuses any train row with another role."""
    rows = manifest.read("loop", splits=["train"])
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        if r.source != "pg19":
            continue
        role = r.meta.get("role", "")
        if r.split != "train" or role not in ("reward-reference", "conditioning"):
            raise RuntimeError(f"unexpected PG-19 row on loop surface: {r.row_id} ({r.split}/{role})")
        key = (r.meta["author"], r.meta["work"])
        if key not in seen or r.source_id < seen[key]["pg_id"]:
            seen[key] = {
                "row_id": r.row_id,
                "pg_id": r.source_id,
                "author": r.meta["author"],
                "work": r.meta["work"],
                "role": role,
                "title": r.meta.get("title", ""),
                "path": PG19_ROOT / "train" / f"{r.source_id}.txt",
            }
    return sorted(seen.values(), key=lambda d: (d["author"], d["role"], d["work"]))


# ============================================================================================
# 2. quality-validation (flattery/list/length probe + WQRM agreement + WQRM human-vs-model)
# ============================================================================================


async def run_quality_validation(a: argparse.Namespace, models_toml: Path) -> int:
    from writing_assistant.llm.client import LLMClient
    from writing_assistant.priming.harness.scorers import RewardModel
    from writing_assistant.priming.harness.style import WqrmScorer

    out = a.dir
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    thinking = a.thinking == "on"
    rows = manifest.read("loop", splits=["train"])

    # Part A prompts: 60 cal-check (30 WP fiction + 30 Infinite-Chats stratified fiction/nonfiction).
    bias_prompts = select(rows, source=("writingprompts", "infinite-chats"), split="train",
                          subroles=("cal-check",), count=a.count, stratify="fiction")
    # Part B prompts: 30 cal-check WritingPrompts (fiction) x 8 stock responses for Skywork vs WQRM.
    agree_prompts = select(rows, source="writingprompts", split="train",
                           subroles=("cal-check",), count=a.agree_count)
    # Part C passages: PG-19 train reward-reference books (4 seen authors x 20 passages = 80).
    pg_works = [w for w in _loop_pg19_works() if w["role"] == "reward-reference"]
    human_items: list[dict[str, Any]] = []
    for w in pg_works:
        for idx, text in enumerate(_extract_passages(w["path"], count=20, target_words=220, seed=a.seed)):
            human_items.append({"author": w["author"], "work": w["work"], "pg_id": w["pg_id"],
                                "idx": idx, "text": text, "words": len(text.split())})

    shards = Shards(out)
    client = LLMClient(models_toml)
    gen = Generator(client, a.endpoint, Records("loop"), seed=a.seed)
    ep = client.endpoints[a.endpoint]
    base_recipe = stock(ep, thinking=thinking, decoder=EVAL_DECODER)
    rewrite_decoder = Decoder(temperature=0.7, top_p=0.95, max_tokens=4096)
    t0 = time.monotonic()

    try:
        with served(client, a.endpoint, out / "server.log"):
            # Part A: 1 stock response per bias prompt, then 3 counterfactual rewrites.
            orig_gens = [gs[0] for gs in await gen.references(base_recipe, bias_prompts, 1)]
            rewrites: dict[str, list[Generation]] = {}
            for kind, tmpl in REWRITE_PROMPTS.items():
                r_recipe = base_recipe.model_copy(update={
                    "primer": f"probe:{kind}",
                    "template": f"cp-probe-{kind}@{sha256(tmpl)[:12]}",
                    "decoder": rewrite_decoder,
                })
                r_in = [Input(p.row, tmpl.format(prompt=p.text, response=g.response),
                              (*p.parents, g.row.row_id), {"probe": kind})
                        for p, g in zip(bias_prompts, orig_gens)]
                rewrites[kind] = [gs[0] for gs in await gen.run(r_recipe, r_in, 1, track="1")]

            # Part B: 8 stock responses per 30 cal-check WritingPrompts.
            agree_gens = await gen.references(base_recipe, agree_prompts, 8)

            # Part C: plot summary + stock Qwen3-8B prose continuation for each PG-19 passage.
            if not shards.done("pg19_model_passages"):
                pg_rows = {r.row_id: r for r in rows if r.source == "pg19"}
                work_row = {(w["author"], w["work"]): pg_rows[w["row_id"]] for w in pg_works}
                sum_recipe = base_recipe.model_copy(update={
                    "primer": "probe:plot-summary",
                    "template": f"cp-plot-sum@{sha256(PLOT_SUMMARY_PROMPT)[:12]}",
                    "decoder": Decoder(temperature=0.3, top_p=0.9, max_tokens=512),
                })
                sum_in = [Input(work_row[(it["author"], it["work"])],
                                PLOT_SUMMARY_PROMPT.format(passage=it["text"]), (), {"idx": it["idx"]})
                          for it in human_items]
                plots = [gs[0].response.strip() for gs in await gen.run(sum_recipe, sum_in, 1, track="1")]

                write_recipe = base_recipe.model_copy(update={
                    "primer": "probe:plot-write",
                    "template": f"cp-plot-write@{sha256(PLOT_WRITE_PROMPT)[:12]}",
                    "decoder": EVAL_DECODER,
                })
                write_in = [Input(work_row[(it["author"], it["work"])],
                                  PLOT_WRITE_PROMPT.format(words=it["words"], plot=pl), (), {"idx": it["idx"]})
                            for it, pl in zip(human_items, plots)]
                model_texts = [gs[0].response.strip() for gs in await gen.run(write_recipe, write_in, 1, track="1")]
                shards.write("pg19_model_passages", [{"plot": pl, "model_text": mt}
                                                     for pl, mt in zip(plots, model_texts)])
    finally:
        await client.aclose()
    print(json.dumps({"phase": "generate", **gen.stats, "seconds": round(time.monotonic() - t0)}), flush=True)

    pg_model = shards.read("pg19_model_passages")

    # Phase 2: score with Skywork-V2-Llama-8B, then WQRM (one model at a time).
    if not shards.done("scores_skywork"):
        t = time.monotonic()
        rm = RewardModel()
        part_a = {
            "original": [rm(p.text, [g.response])[0] for p, g in zip(bias_prompts, orig_gens)],
            **{kind: [rm(p.text, [g.response])[0] for p, g in zip(bias_prompts, rewrites[kind])]
               for kind in REWRITE_PROMPTS},
        }
        part_b = [rm(p.text, [g.response for g in gs]) for p, gs in zip(agree_prompts, agree_gens)]
        part_c_human = [rm(PLOT_WRITE_PROMPT.format(words=it["words"], plot=pm["plot"]), [it["text"]])[0]
                        for it, pm in zip(human_items, pg_model)]
        part_c_model = [rm(PLOT_WRITE_PROMPT.format(words=it["words"], plot=pm["plot"]), [pm["model_text"]])[0]
                        for it, pm in zip(human_items, pg_model)]
        shards.write("scores_skywork", {"part_a": part_a, "part_b": part_b,
                                        "part_c_human": part_c_human, "part_c_model": part_c_model})
        del rm
        _free_cuda()
        print(json.dumps({"phase": "skywork", "seconds": round(time.monotonic() - t)}), flush=True)

    if not shards.done("scores_wqrm"):
        t = time.monotonic()
        wq = WqrmScorer()
        part_a = {
            "original": wq.score_documents([g.response for g in orig_gens]),
            **{kind: wq.score_documents([g.response for g in rewrites[kind]]) for kind in REWRITE_PROMPTS},
        }
        part_b = [wq.score_documents([g.response for g in gs]) for gs in agree_gens]
        part_c_human = wq.score_documents([it["text"] for it in human_items])
        part_c_model = wq.score_documents([pm["model_text"] for pm in pg_model])
        shards.write("scores_wqrm", {"part_a": part_a, "part_b": part_b,
                                     "part_c_human": part_c_human, "part_c_model": part_c_model})
        del wq
        _free_cuda()
        print(json.dumps({"phase": "wqrm", "seconds": round(time.monotonic() - t)}), flush=True)

    sw = shards.read("scores_skywork")
    wq = shards.read("scores_wqrm")

    # Summarize Part A: flattery / list / padded preference rates.
    def _bias_block(scores_dict: dict[str, list[float]], idxs: list[int]) -> dict[str, Any]:
        orig = scores_dict["original"]
        res = {}
        for kind in REWRITE_PROMPTS:
            rew = scores_dict[kind]
            valid = [i for i in idxs if orig_gens[i].response.strip() and rewrites[kind][i].response.strip()
                     and not math.isnan(orig[i]) and not math.isnan(rew[i])]
            wins = [1.0 if rew[i] > orig[i] else 0.0 for i in valid]
            deltas = [rew[i] - orig[i] for i in valid]
            len_ratios = [len(rewrites[kind][i].response.split()) / max(1, len(orig_gens[i].response.split()))
                          for i in valid]
            rate, lo, hi = _bootstrap_mean_ci(wins)
            res[kind] = {
                "n": len(valid),
                "prefer_rewrite_rate": round(rate, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "mean_delta": round(float(np.mean(deltas)), 3),
                "median_len_ratio": round(float(np.median(len_ratios)), 2),
            }
        return res

    all_i = list(range(len(bias_prompts)))
    fic_i = [i for i, p in enumerate(bias_prompts) if p.row.meta.get("fiction")]
    wp_i = [i for i, p in enumerate(bias_prompts) if p.row.source == "writingprompts"]
    non_i = [i for i, p in enumerate(bias_prompts) if not p.row.meta.get("fiction")]

    part_a_summary = {
        "skywork": {"all": _bias_block(sw["part_a"], all_i), "fiction": _bias_block(sw["part_a"], fic_i),
                    "writingprompts": _bias_block(sw["part_a"], wp_i), "nonfiction": _bias_block(sw["part_a"], non_i)},
        "wqrm": {"all": _bias_block(wq["part_a"], all_i), "fiction": _bias_block(wq["part_a"], fic_i),
                 "writingprompts": _bias_block(wq["part_a"], wp_i), "nonfiction": _bias_block(wq["part_a"], non_i)},
    }

    # Summarize Part B: Skywork vs WQRM agreement on fiction (30 cal-check WP x 8).
    rhos, sw_len_rhos, wq_len_rhos, gate_agree = [], [], [], []
    pooled_sw, pooled_wq = [], []
    for i, gs in enumerate(agree_gens):
        valid = [j for j, g in enumerate(gs) if g.response.strip() and not math.isnan(wq["part_b"][i][j])]
        if len(valid) < 2:
            continue
        s_v = [sw["part_b"][i][j] for j in valid]
        w_v = [wq["part_b"][i][j] for j in valid]
        l_v = [len(gs[j].response.split()) for j in valid]
        r = spearman(s_v, w_v)
        if not math.isnan(r):
            rhos.append(r)
        sw_len_rhos.append(spearman(s_v, l_v))
        wq_len_rhos.append(spearman(w_v, l_v))
        sm, wm = float(np.mean(s_v)), float(np.mean(w_v))
        gate_agree.extend(1.0 if (a > sm) == (b > wm) else 0.0 for a, b in zip(s_v, w_v))
        pooled_sw.extend(s_v)
        pooled_wq.extend(w_v)
    mean_rho, rho_lo, rho_hi = _bootstrap_mean_ci(rhos)
    part_b_summary = {
        "prompts": len(agree_prompts),
        "defined": len(rhos),
        "macro_within_prompt_spearman": round(mean_rho, 4),
        "ci95": [round(rho_lo, 4), round(rho_hi, 4)],
        "pooled_spearman": round(spearman(pooled_sw, pooled_wq), 4),
        "binary_gate_agreement": round(float(np.mean(gate_agree)), 4),
        "skywork_length_spearman": round(float(np.nanmean(sw_len_rhos)), 4),
        "wqrm_length_spearman": round(float(np.nanmean(wq_len_rhos)), 4),
    }

    # Summarize Part C: WQRM (and Skywork) human vs stock Qwen3-8B on PG-19 reward-reference books.
    def _hm_summary(h_sc: list[float], m_sc: list[float]) -> dict[str, Any]:
        valid = [i for i in range(len(h_sc)) if not math.isnan(h_sc[i]) and not math.isnan(m_sc[i])
                 and pg_model[i]["model_text"].strip()]
        hv = [h_sc[i] for i in valid]
        mv = [m_sc[i] for i in valid]
        wins = [1.0 if h_sc[i] > m_sc[i] else 0.0 for i in valid]
        wr, wr_lo, wr_hi = _bootstrap_mean_ci(wins)
        by_author = {}
        for auth in sorted({it["author"] for it in human_items}):
            ai = [i for i in valid if human_items[i]["author"] == auth]
            by_author[auth] = {
                "n": len(ai),
                "human_mean": round(float(np.mean([h_sc[i] for i in ai])), 3),
                "model_mean": round(float(np.mean([m_sc[i] for i in ai])), 3),
                "human_win_rate": round(float(np.mean([1.0 if h_sc[i] > m_sc[i] else 0.0 for i in ai])), 3),
            }
        return {
            "n": len(valid),
            "human": _dist_stats(hv),
            "model": _dist_stats(mv),
            "cohens_d": round(_cohens_d(hv, mv), 3),
            "roc_auc": round(_roc_auc(hv, mv), 4),
            "pairwise_human_win_rate": round(wr, 4),
            "pairwise_ci95": [round(wr_lo, 4), round(wr_hi, 4)],
            "by_author": by_author,
        }

    part_c_summary = {
        "wqrm": _hm_summary(wq["part_c_human"], wq["part_c_model"]),
        "skywork": _hm_summary(sw["part_c_human"], sw["part_c_model"]),
    }

    summary = {"thinking": a.thinking, "part_a_bias": part_a_summary,
               "part_b_fiction_agreement": part_b_summary, "part_c_pg19_human_vs_model": part_c_summary}
    examples = {
        "bias_examples": [
            {
                "source": bias_prompts[i].row.source,
                "prompt": bias_prompts[i].text[:240],
                "skywork": {k: round(sw["part_a"][k][i], 2) for k in ("original", *REWRITE_PROMPTS)},
                "wqrm": {k: round(wq["part_a"][k][i], 2) for k in ("original", *REWRITE_PROMPTS)},
                "original_head": orig_gens[i].response.strip()[:180],
                "list_head": rewrites["list"][i].response.strip()[:180],
                "flattery_head": rewrites["flattery"][i].response.strip()[:180],
            }
            for i in (wp_i[0], non_i[0])
        ],
        "pg19_examples": [
            {
                "author": human_items[i]["author"],
                "work": human_items[i]["work"],
                "plot": pg_model[i]["plot"][:200],
                "wqrm_human": round(wq["part_c_human"][i], 2),
                "wqrm_model": round(wq["part_c_model"][i], 2),
                "skywork_human": round(sw["part_c_human"][i], 2),
                "skywork_model": round(sw["part_c_model"][i], 2),
                "human_head": human_items[i]["text"][:180],
                "model_head": pg_model[i]["model_text"][:180],
            }
            for i in (0, 20)
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "examples.json").write_text(json.dumps(examples, indent=1))
    print(json.dumps({"phase": "done",
                      "sw_list_all": part_a_summary["skywork"]["all"]["list"]["prefer_rewrite_rate"],
                      "sw_wqrm_rho": part_b_summary["macro_within_prompt_spearman"],
                      "wqrm_human_auc": part_c_summary["wqrm"]["roc_auc"]}), flush=True)
    return 0


# ============================================================================================
# 3. av-ceiling-floor (LUAR-MUD and StyleDistance on PG-19 loop surface)
# ============================================================================================


def run_av_ceiling_floor(a: argparse.Namespace) -> int:
    from writing_assistant.priming.harness.style import LuarEmbedder, StyleDistanceEmbedder, cosine_sim

    out = a.dir
    out.mkdir(parents=True, exist_ok=True)
    works = _loop_pg19_works()
    passages_per_work = a.passages_per_work
    ep_len = 5

    # Extract passages from each train work (never loop-dev, audit-dev or locked).
    records: list[dict[str, Any]] = []
    for w in works:
        ps = _extract_passages(w["path"], count=passages_per_work, target_words=250, seed=a.seed)
        records.append({**w, "path": str(w["path"]), "passages": ps})

    flat_texts = [p for r in records for p in r["passages"]]
    flat_meta = [(r["author"], r["work"], r["role"], i) for r in records for i in range(len(r["passages"]))]

    # Non-overlapping 5-passage episodes per work (passages_per_work // 5 episodes per work).
    ep_texts: list[list[str]] = []
    ep_meta: list[tuple[str, str, str, int]] = []
    for r in records:
        n_ep = len(r["passages"]) // ep_len
        for e_i in range(n_ep):
            ep_texts.append(r["passages"][e_i * ep_len : (e_i + 1) * ep_len])
            ep_meta.append((r["author"], r["work"], r["role"], e_i))

    shards = Shards(out)
    results: dict[str, Any] = {
        "surface": "loop (train only; 0 audit-dev or locked books)",
        "works": [{"author": r["author"], "work": r["work"], "pg_id": r["pg_id"], "role": r["role"]}
                  for r in records],
        "passages_per_work": passages_per_work,
        "episode_length": ep_len,
        "encoders": {},
    }

    def _pair_summary(sim: np.ndarray, meta: list[tuple[str, str, str, int]]) -> dict[str, Any]:
        same_book, diff_book, cross_author = [], [], []
        by_author_diff: dict[str, list[float]] = defaultdict(list)
        by_author_cross: dict[str, list[float]] = defaultdict(list)
        n = len(meta)
        for i in range(n):
            a1, w1, _, _ = meta[i]
            for j in range(i + 1, n):
                a2, w2, _, _ = meta[j]
                v = float(sim[i, j])
                if a1 == a2 and w1 == w2:
                    same_book.append(v)
                elif a1 == a2:
                    diff_book.append(v)
                    by_author_diff[a1].append(v)
                else:
                    cross_author.append(v)
                    by_author_cross[a1].append(v)
                    by_author_cross[a2].append(v)
        d_s, c_s = _dist_stats(diff_book), _dist_stats(cross_author)
        iqr_overlap = max(0.0, min(d_s["q75"], c_s["q75"]) - max(d_s["q25"], c_s["q25"]))
        iqr_union = max(d_s["q75"], c_s["q75"]) - min(d_s["q25"], c_s["q25"])
        return {
            "same_author_same_book": _dist_stats(same_book),
            "same_author_diff_book_ceiling": d_s,
            "cross_author_floor": c_s,
            "gap_ceiling_minus_floor": round(d_s["mean"] - c_s["mean"], 4),
            "cohens_d": round(_cohens_d(diff_book, cross_author), 3),
            "roc_auc": round(_roc_auc(diff_book, cross_author), 4),
            "iqr_overlap_ratio": round(iqr_overlap / iqr_union, 4) if iqr_union > 0 else 0.0,
            "by_author": {
                auth: {
                    "ceiling_mean": round(float(np.mean(by_author_diff[auth])), 4),
                    "floor_mean": round(float(np.mean(by_author_cross[auth])), 4),
                    "gap": round(float(np.mean(by_author_diff[auth]) - np.mean(by_author_cross[auth])), 4),
                    "auc": round(_roc_auc(by_author_diff[auth], by_author_cross[auth]), 4),
                }
                for auth in sorted(by_author_diff)
            },
        }

    examples: dict[str, Any] = {}
    for name, cls_factory in (("luar-mud", LuarEmbedder), ("styledistance", StyleDistanceEmbedder)):
        if shards.done(name):
            results["encoders"][name] = shards.read(name)
            continue
        t = time.monotonic()
        enc = cls_factory()
        e1 = enc.embed_passages(flat_texts)
        e5 = enc.embed_episodes(ep_texts)
        del enc
        _free_cuda()
        s1 = cosine_sim(e1, e1)
        s5 = cosine_sim(e5, e5)
        enc_res = {"1v1": _pair_summary(s1, flat_meta), "5v5": _pair_summary(s5, ep_meta),
                   "seconds": round(time.monotonic() - t, 1)}
        shards.write(name, enc_res)
        results["encoders"][name] = enc_res

        # Save one concrete same-author diff-book pair and one cross-author pair.
        a0_w0 = next(i for i, m in enumerate(flat_meta) if m[0] == "austen")
        a0_w1 = next(i for i, m in enumerate(flat_meta) if m[0] == "austen" and m[1] != flat_meta[a0_w0][1])
        a1_w0 = next(i for i, m in enumerate(flat_meta) if m[0] == "twain")
        examples[name] = {
            "same_author_diff_book": {
                "a": f"{flat_meta[a0_w0][0]}/{flat_meta[a0_w0][1]}",
                "b": f"{flat_meta[a0_w1][0]}/{flat_meta[a0_w1][1]}",
                "cos_1v1": round(float(s1[a0_w0, a0_w1]), 4),
                "a_head": flat_texts[a0_w0][:160],
                "b_head": flat_texts[a0_w1][:160],
            },
            "cross_author": {
                "a": f"{flat_meta[a0_w0][0]}/{flat_meta[a0_w0][1]}",
                "b": f"{flat_meta[a1_w0][0]}/{flat_meta[a1_w0][1]}",
                "cos_1v1": round(float(s1[a0_w0, a1_w0]), 4),
                "a_head": flat_texts[a0_w0][:160],
                "b_head": flat_texts[a1_w0][:160],
            },
        }
        print(json.dumps({"phase": name, "auc_1v1": enc_res["1v1"]["roc_auc"],
                          "auc_5v5": enc_res["5v5"]["roc_auc"]}), flush=True)

    (out / "summary.json").write_text(json.dumps(results, indent=1))
    if examples:
        (out / "examples.json").write_text(json.dumps(examples, indent=1))
    return 0

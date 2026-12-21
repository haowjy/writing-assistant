"""Plain-English Markdown report renderer for Part A CPU anti-slop diagnostics."""

from __future__ import annotations

from typing import Any


def _fmt_float(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{100.0 * val:.{digits}f}%"


def _fmt_delta(val: float | None, digits: int = 4, pct: bool = False) -> str:
    if val is None:
        return "n/a"
    if pct:
        return f"{100.0 * val:+.{digits}f} pp"
    return f"{val:+.{digits}f}"


def render_comparison_markdown(
    result: dict[str, Any],
    *,
    title: str | None = None,
) -> str:
    """Render a plain-English README.md explaining a paired CPU diagnostics run."""
    left = result["left"]
    right = result["right"]
    pairing = result["pairing"]
    deltas = result["deltas_right_minus_left"]

    pos_n = left["shaib"]["pos_n"]
    l_label = left["label"]
    r_label = right["label"]
    heading = title or f"CPU Anti-Slop & Homogenization Diagnostics: {l_label} vs {r_label}"

    lines: list[str] = [
        f"# {heading}",
        "",
        "> **Held-out diagnostics only.** None of these metrics belong on a GRPO reward loop.",
        "> Farming syntactic template rarity, banning Elias tokens, or maximizing surface spread",
        "> without a quality gate leads to Goodhart collapse.",
        "",
        "## What was compared",
        "",
        f"- **Left (`{l_label}`):** `{left['source_path']}` "
        f"({left['n_records']} rows, schema `{left['schema']}`, text field `{left['text_field']}`)",
        f"- **Right (`{r_label}`):** `{right['source_path']}` "
        f"({right['n_records']} rows, schema `{right['schema']}`, text field `{right['text_field']}`)",
        f"- **Paired records:** {pairing['n_paired']} "
        f"(left-only: {pairing['left_only_count']}, right-only: {pairing['right_only_count']})",
        f"- **Delta direction:** `{r_label} - {l_label}`",
        "",
    ]

    if left["is_excerpt"] or right["is_excerpt"]:
        lines.extend(
            [
                "> **Length & truncation note (Shaib et al., arXiv:2403.00553v3):** At least one side",
                "> was scored on `prose_excerpt` rather than full prose (`prose_text`). Excerpt truncation",
                "> hides end-of-document repetition and compresses template/homogenization rates relative to",
                "> full-length stories. Both excerpt word counts and full `prose_words` metadata are shown below.",
                "",
            ]
        )

    # --- Summary Table ---
    l_sh, r_sh = left["shaib"], right["shaib"]
    l_el, r_el = left["elias"], right["elias"]
    l_sc, r_sc = left["scr"], right["scr"]
    l_su, r_su = left["surface_craft"], right["surface_craft"]

    lines.extend(
        [
            "## Summary comparison",
            "",
            f"| Metric | {l_label} | {r_label} | Delta ({r_label} - {l_label}) | Direction |",
            "|---|---:|---:|---:|---|",
            f"| Scored text words (mean / median) | "
            f"{l_su['text_words']['mean']:.1f} / {l_su['text_words']['median']:.1f} | "
            f"{r_su['text_words']['mean']:.1f} / {r_su['text_words']['median']:.1f} | "
            f"{_fmt_delta(pairing['text_word_count_delta']['delta_mean_right_minus_left'], 1) if pairing['text_word_count_delta'] else 'n/a'} | "
            "Report alongside diversity (length confounds overlap) |",
        ]
    )

    if pairing.get("reported_prose_word_count_delta"):
        rep = pairing["reported_prose_word_count_delta"]
        lines.append(
            f"| Full `prose_words` metadata (mean / median) | "
            f"{rep['left_mean']:.1f} / {rep['left_median']:.1f} | "
            f"{rep['right_mean']:.1f} / {rep['right_median']:.1f} | "
            f"{rep['delta_mean_right_minus_left']:+.1f} ({rep['delta_pct']:+.1f}%) | "
            "Full generated prose length |"
        )

    lines.extend(
        [
            f"| Shaib POS template rate (distinct templates / story) | "
            f"{_fmt_float(l_sh['template_rate'], 2)} | {_fmt_float(r_sh['template_rate'], 2)} | "
            f"{_fmt_delta(deltas['shaib_template_rate'], 2)} | Lower = less syntactic template reuse |",
            f"| Shaib POS templates per token | "
            f"{_fmt_float(l_sh['templates_per_token'], 4)} | {_fmt_float(r_sh['templates_per_token'], 4)} | "
            f"{_fmt_delta(deltas['shaib_templates_per_token'], 4)} | Lower = fewer template hits per token |",
            f"| Gzip compression ratio (orig / compressed) | "
            f"{_fmt_float(l_sh['compression_ratio_gzip'], 3)} | {_fmt_float(r_sh['compression_ratio_gzip'], 3)} | "
            f"{_fmt_delta(deltas['shaib_compression_ratio_gzip'], 3)} | Lower = less repetitive corpus |",
            f"| Homogenization (pairwise ROUGE-L F1) | "
            f"{_fmt_float(l_sh['homogenization_rougel'], 4)} | {_fmt_float(r_sh['homogenization_rougel'], 4)} | "
            f"{_fmt_delta(deltas['shaib_homogenization_rougel'], 4)} | Lower = less cross-story sequence reuse |",
            f"| N-gram diversity (sum distinct-1..4) | "
            f"{_fmt_float(l_sh['ngram_diversity_score'], 3)} | {_fmt_float(r_sh['ngram_diversity_score'], 3)} | "
            f"{_fmt_delta(deltas['shaib_ngram_diversity_score'], 3)} | Higher = more varied phrasing |",
            f"| Elias 11-token story hit rate | "
            f"{_fmt_pct(l_el['story_hit_rate'])} ({l_el['stories_with_hit']}/{l_el['n_stories']}) | "
            f"{_fmt_pct(r_el['story_hit_rate'])} ({r_el['stories_with_hit']}/{r_el['n_stories']}) | "
            f"{_fmt_delta(deltas['elias_story_hit_rate'], 1, pct=True)} | Lower = less fiction mode collapse |",
            f"| Elias 11-token rate (per 1k words / PPM) | "
            f"{l_el['rate_per_1k_words']:.3f} ({l_el['ppm']:.1f} PPM) | "
            f"{r_el['rate_per_1k_words']:.3f} ({r_el['ppm']:.1f} PPM) | "
            f"{_fmt_delta(deltas['elias_rate_per_1k_words'], 3)} / 1k | Lower = closer to human 42.4 PPM floor |",
            f"| Pairwise cosine mean (`{l_sc['embedding_source']}`) | "
            f"{_fmt_float(l_sc['pairwise_cosine']['mean'], 4)} | {_fmt_float(r_sc['pairwise_cosine']['mean'], 4)} | "
            f"{_fmt_delta(deltas['scr_pairwise_cosine_mean'], 4)} | Lower = broader embedding spread |",
            f"| Vendi score (effective distinct items) | "
            f"{_fmt_float(l_sc['vendi_score'], 2)} | {_fmt_float(r_sc['vendi_score'], 2)} | "
            f"{_fmt_delta(deltas['scr_vendi_score'], 2)} | Higher = more effective diversity |",
        ]
    )

    if l_sc["prompt_scr_at_default"] is not None or r_sc["prompt_scr_at_default"] is not None:
        lines.extend(
            [
                f"| Per-prompt SCR at tau={l_sc['tau_default']:g} (embedding) | "
                f"{_fmt_pct(l_sc['prompt_scr_at_default'])} | {_fmt_pct(r_sc['prompt_scr_at_default'])} | "
                f"{_fmt_delta(deltas['scr_prompt_scr_at_default'], 1, pct=True)} | Lower = fewer prompts collapsing to 1 cluster |",
                f"| Per-prompt SCR at tau={l_sc['jaccard_bigram_tau']:.2f} (Jaccard bigram) | "
                f"{_fmt_pct(l_sc['jaccard_bigram_prompt_scr'])} | {_fmt_pct(r_sc['jaccard_bigram_prompt_scr'])} | "
                f"{_fmt_delta((r_sc['jaccard_bigram_prompt_scr'] - l_sc['jaccard_bigram_prompt_scr']) if (l_sc['jaccard_bigram_prompt_scr'] is not None and r_sc['jaccard_bigram_prompt_scr'] is not None) else None, 1, pct=True)} | Lower = less lexical collapse |",
                f"| Within-prompt vs across-prompt cosine (null gap) | "
                f"{_fmt_float(l_sc['within_prompt_cosine']['mean'] if l_sc['within_prompt_cosine'] else None, 3)} vs "
                f"{_fmt_float(l_sc['across_prompt_cosine_null']['mean'] if l_sc['across_prompt_cosine_null'] else None, 3)} "
                f"(gap {_fmt_float(l_sc['within_minus_across_cosine_gap'], 3)}) | "
                f"{_fmt_float(r_sc['within_prompt_cosine']['mean'] if r_sc['within_prompt_cosine'] else None, 3)} vs "
                f"{_fmt_float(r_sc['across_prompt_cosine_null']['mean'] if r_sc['across_prompt_cosine_null'] else None, 3)} "
                f"(gap {_fmt_float(r_sc['within_minus_across_cosine_gap'], 3)}) | "
                f"— | Smaller within-prompt cosine means less same-prompt repetition |",
            ]
        )
    else:
        lines.append(
            f"| Corpus clusters at tau={l_sc['tau_default']:g} (largest share) | "
            f"{l_sc['corpus_n_clusters_at_default']} ({_fmt_pct(l_sc['corpus_largest_cluster_share_at_default'])}) | "
            f"{r_sc['corpus_n_clusters_at_default']} ({_fmt_pct(r_sc['corpus_largest_cluster_share_at_default'])}) | "
            f"— | 1 sample per prompt (no multi-sample prompt groups) |"
        )

    lines.extend(
        [
            f"| `not ..., but ...` strict rate (per 1k words) | "
            f"{l_su['not_but_strict_per_1k_words']:.3f} ({l_su['not_but_strict_count']} hits) | "
            f"{r_su['not_but_strict_per_1k_words']:.3f} ({r_su['not_but_strict_count']} hits) | "
            f"{_fmt_delta(deltas['surface_not_but_strict_per_1k'], 3)} | Lower = fewer stock antithesis tics |",
            f"| Negative antithesis broad `not/never/wasn't..., but` (per 1k) | "
            f"{l_su['not_but_broad_per_1k_words']:.3f} ({l_su['not_but_broad_count']} hits) | "
            f"{r_su['not_but_broad_per_1k_words']:.3f} ({r_su['not_but_broad_count']} hits) | "
            f"{_fmt_delta(deltas['surface_not_but_broad_per_1k'], 3)} | Lower = fewer stock antithesis tics |",
            f"| Markdown heading story rate (per 1k words) | "
            f"{_fmt_pct(l_su['markdown_heading_story_rate'])} ({l_su['markdown_heading_per_1k_words']:.3f}/1k) | "
            f"{_fmt_pct(r_su['markdown_heading_story_rate'])} ({r_su['markdown_heading_per_1k_words']:.3f}/1k) | "
            f"{_fmt_delta(deltas['surface_markdown_heading_story_rate'], 1, pct=True)} | Lower = less assistant markdown bleed |",
            "",
        ]
    )

    # --- Top repeated POS templates & Elias hits ---
    lines.extend(["## Top repeated POS syntactic templates (top 5 per side)", ""])
    for side_label, sh in ((l_label, l_sh), (r_label, r_sh)):
        lines.append(f"### {side_label}")
        lines.append("")
        top_t = sh.get("top_repeated_templates") or []
        if not top_t:
            lines.append("- No qualifying templates.")
        else:
            lines.append(f"| POS {pos_n}-gram | Total count | Stories | Example spans |")
            lines.append("|---|---:|---:|---|")
            for item in top_t[:5]:
                ex = "; ".join(f"`{e}`" for e in item["examples"][:2])
                lines.append(
                    f"| `{item['pos_pattern']}` | {item['count']} | {item['doc_count']} | {ex} |"
                )
        lines.append("")

    lines.extend(["## Elias 11-token hits", ""])
    for side_label, el in ((l_label, l_el), (r_label, r_el)):
        triggered = el.get("top_triggered_tokens") or []
        if not triggered:
            lines.append(f"- **{side_label}:** 0 hits across all 11 tokens.")
        else:
            summary = ", ".join(
                f"`{t['token']}` ({t['count']} {'hit' if t['count'] == 1 else 'hits'} in "
                f"{t['story_count']} {'story' if t['story_count'] == 1 else 'stories'}, "
                f"{t['ppm']:.1f} PPM)"
                for t in triggered[:6]
            )
            lines.append(f"- **{side_label}:** {summary}")
    lines.append("")

    # --- Plain-English metric guide ---
    lines.extend(
        [
            "## What each metric measures (plain English)",
            "",
            "1. **Shaib POS syntactic templates (`template_rate`, `templates_per_token`)** — "
            "Tags every word with its Penn Treebank part-of-speech tag (`en_core_web_sm` CPU tagger) "
            f"and finds {pos_n}-tag syntactic patterns (like `DT NN IN DT NN`) that repeat across the corpus. "
            "Compares the two runs against each other (and ideally a length-matched human book floor). "
            "**Lower means fewer repeated syntactic skeletons.** Per Shaib et al. (EMNLP 2024, "
            "`arXiv:2407.00211v2`; COLM 2026, `arXiv:2509.19163v3`), templates are an instruct-model "
            "fingerprint rather than a binary slop label, and scores depend on text length.",
            "",
            "2. **Gzip compression ratio, ROUGE-L homogenization, and n-gram diversity** — "
            "Compression ratio (`original_bytes / gzip_bytes`) measures how compressible the corpus is "
            "as a proxy for repetition (**lower = more diverse**). Pairwise ROUGE-L F1 measures average "
            "longest-common-subsequence overlap across story pairs (**lower = less shared phrasing**). "
            "N-gram diversity sums `distinct-1 + distinct-2 + distinct-3 + distinct-4` (**higher = more "
            "varied wording**). Source: Shaib et al. (`arXiv:2403.00553v3`).",
            "",
            "3. **Elias 11-token collapse rate** — Counts occurrences of the 11 mode-collapse words "
            "identified by Hamilton & Mimno (`arXiv:2605.26492v1`, Figure 1 & Tables 5–6): "
            "`lighthouse`, `mara`, `elias`, `elara`, `keeper`, `baker`, `mayor`, `clockmaker`, "
            "`fisherman`, `librarian`, `conductor`. Compares against human WritingPrompts (42.42 PPM "
            "combined) and unconstrained LLM dumps (88.3% of stories contain at least one). "
            "**Lower means less post-training fiction mode collapse.** Use as an alarm, never a banlist.",
            "",
            "4. **Single-Cluster Rate (SCR), pairwise cosine spread, and Vendi score** — "
            "Embeds stories using supplied `.npy`/`.npz` vectors (e.g. Jina embeddings) or a CPU "
            "TF-IDF + TruncatedSVD fallback, then runs average-linkage agglomerative clustering on "
            "cosine distance (`1 - cos`, default threshold `tau = 0.85` plus a 0.70–0.90 sweep) and "
            "word-bigram Jaccard clustering (`tau = 0.40`). On multi-sample prompt sets, SCR is the "
            "fraction of prompts whose samples collapse into one cluster (**lower = less collapse**), "
            "reported beside the across-prompt cosine null (`arXiv:2603.24124v2`, `arXiv:2609.33936v2`). "
            "Vendi score (`arXiv:2210.02410v2`) counts the effective number of distinct items on the "
            "same similarity matrix (**higher = more diverse**).",
            "",
            "5. **Surface craft sanity checks** — Paired word-count delta catches length-gaming hacks "
            "(such as shortening outputs to fool detectors). `not ..., but ...` rate per 1k words "
            "tracks stock LLM antithesis cadence (**lower = less formulaic contrast**). Markdown "
            "heading rate flags assistant-style `## Heading` bleed into fiction prose (**lower is cleaner**).",
            "",
        ]
    )

    return "\n".join(lines)

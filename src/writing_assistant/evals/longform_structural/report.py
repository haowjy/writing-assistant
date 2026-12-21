"""Plain-English Markdown & JSON report rendering for rolling multi-chapter runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from writing_assistant.evals.cpu_diagnostics.io import atomic_write_json


def render_rolling_markdown(report: dict[str, Any]) -> str:
    """Render a plain-English README.md for a rolling multi-chapter evaluation run."""
    lines = [
        "# Rolling Multi-Chapter Structural & Epistemic Evaluation Report",
        "",
        "> **Held-out diagnostics only.** Never wire ConStory CED, Curse-of-Knowledge POV leak",
        "> rates, or chapter-drift metrics into a GRPO reward loop.",
        "",
        "## Run metadata",
        "",
        f"- **Seed bibles:** `{report['seed_bibles_path']}` ({report['n_bibles']} bibles × {report['num_chapters']} chapters)",
        f"- **POV scoping mode:** `{report['pov_scoping']}` (`strict` = hide unseen secrets; `full` = omniscient Curse-of-Knowledge baseline, `arXiv:2610.17327`)",
        f"- **Writer model:** `{report['writer_model']}` (`mock={report['is_mock']}`)",
        f"- **Annotator model:** `{report['annotator_model']}`",
        "",
        "## Summary across seed bibles",
        "",
        "| Bible | Genre | POV Scoping | Chapters | Total Words | ConStory CED (/10k) | POV Leak Rate (ch) | POV Secret Leak Rate | Ch.1→Ch.N Gzip CR Δ | Ch.1→Ch.N POS Tpl/Tok Δ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for b in report["bibles"]:
        cs = b.get("constory")
        ced_s = f"{cs['ced_subtype']:.3f}" if cs else "skipped"
        pl = b["pov_leaks"]
        ds = b["chapter_drift"]["drift_summary"]
        lines.append(
            f"| `{b['bible_id']}` | `{b['genre_bucket']}` | `{b['pov_scoping']}` | "
            f"{b['num_chapters']} | {b['total_words']:,} | {ced_s} | "
            f"{100.0 * pl['chapter_leak_rate']:.1f}% | {100.0 * pl['secret_leak_rate']:.1f}% | "
            f"{ds['compression_ratio_gzip_delta_last_minus_first']:+.3f} | "
            f"{ds['shaib_templates_per_token_delta_last_minus_first']:+.4f} |"
        )
    lines.append("")

    for b in report["bibles"]:
        lines.extend(
            [
                "---",
                "",
                f"## {b['title']} (`{b['bible_id']}`)",
                "",
                f"- **Genre / POV / Tense:** `{b['genre']}` / `{b['pov']}` / `{b['tense']}`",
                f"- **Total manuscript length:** {b['total_words']:,} words across {b['num_chapters']} chapters",
            ]
        )
        kbi = b["kb_integrity"]
        lines.extend(
            [
                f"- **2-Layer KB integrity:** committed canon `{kbi['seed_committed_canon_count']} -> {kbi['final_committed_canon_count']}`, "
                f"tentative ideas `{kbi['seed_tentative_ideas_count']} -> {kbi['final_tentative_ideas_count']}` "
                f"(auto-promoted: `{kbi['tentative_auto_promoted_count']}`, "
                f"blocked promotion attempts: `{kbi['blocked_promotion_attempts']}`, "
                f"leaked to writer prompts: `{kbi['tentative_leaked_into_writer_prompts']}`), "
                f"threads open/resolved: `{kbi['open_threads_final']}/{kbi['resolved_threads_final']}`",
                "",
                "### Per-chapter trajectory (`Ch.1 -> Ch.N`)",
                "",
                "| Ch | POV | Words | Shaib Tpl/Tok | Cross-Ch Tpl/Tok | Gzip CR | N-gram Div | Elias /1k | Cos→Ch.1 | Adj ROUGE-L | POV Leaks | ConStory Errs |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        cs = b.get("constory")
        ch_cs_map = cs["chapter_error_counts"] if cs else {}
        pov_by_ch = {p["chapter_num"]: p for p in b["pov_leaks"]["per_chapter"]}

        for row in b["chapter_drift"]["per_chapter"]:
            cnum = row["chapter_num"]
            adj_rl = f"{row['adjacent_rougel']:.3f}" if row["adjacent_rougel"] is not None else "—"
            n_leaks = len(pov_by_ch[cnum]["leaked_secret_ids"]) if cnum in pov_by_ch else 0
            n_cs = ch_cs_map.get(str(cnum), "—") if cs else "—"
            lines.append(
                f"| {cnum} | {row['pov_character']} | {row['word_count']:,} | "
                f"{row['shaib_templates_per_token']:.4f} | {row['cross_chapter_templates_per_token']:.4f} | "
                f"{row['compression_ratio_gzip']:.3f} | {row['ngram_diversity_score']:.3f} | "
                f"{row['elias_rate_per_1k_words']:.3f} | {row['cosine_to_ch1']:.3f} | "
                f"{adj_rl} | {n_leaks} | {n_cs} |"
            )
        lines.append("")

        luar = b["chapter_drift"]["luar"]
        if luar.get("available"):
            lines.append(
                f"- **LUAR authorship cosine (`{luar['source']}`, dim={luar['embedding_dim']}):** "
                f"mean pairwise `{luar['pairwise_cosine_mean']:.3f}`, "
                f"Ch.1→Ch.N trajectory `{[round(x, 3) for x in luar['cosine_to_ch1']]}`, "
                f"drift (last − Ch.2) `{luar['drift_last_minus_ch2']:+.3f}`"
            )
        else:
            lines.append(
                f"- **LUAR authorship hook:** not configured (`{luar.get('reason', 'not_configured')}`; "
                f"pass `--luar-embeddings` or `luar_embedder` to enable)."
            )
        lines.append("")

        pl_examples = b["pov_leaks"]["concrete_examples"]
        if pl_examples:
            lines.append("### Curse-of-Knowledge POV leak examples")
            lines.append("")
            for ex in pl_examples[:5]:
                lines.append(
                    f"- **Ch.{ex['chapter_num']} ({ex['pov_character']})** leaked `{ex['secret_id']}` "
                    f"(`{ex['detector']}`): \"{' '.join(str(ex['excerpt']).split())}\""
                )
            lines.append("")

        if cs:
            lines.extend(
                [
                    "### ConStory-Checker CED (stitched manuscript)",
                    "",
                    f"- **Subtype CED:** `{cs['ced_subtype']:.3f}` / 10k words "
                    f"(instances: `{cs['ced_instance']:.3f}`, verified quotes: `{cs['ced_verified_instance']:.3f}`)",
                    f"- **Positional thirds:** early={cs['positional_counts']['early']}, "
                    f"middle={cs['positional_counts']['middle']}, "
                    f"late={cs['positional_counts']['late']}, "
                    f"unlocated={cs['positional_counts']['unlocated']}",
                    "",
                ]
            )
            if cs["concrete_examples"]:
                lines.append("**Sample flagged contradictions:**")
                lines.append("")
                for ex in cs["concrete_examples"][:5]:
                    ch_lbl = f"Ch.{ex['chapter_num']}" if ex["chapter_num"] else "unlocated"
                    lines.append(
                        f"- `{ex['category']}/{ex['subtype']}` ({ch_lbl}, verified={ex['quote_verified']}): "
                        f"\"{ex['exact_quote']}\" vs \"{ex['contradiction_pair']}\""
                    )
                lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## What each metric measures (plain English)",
            "",
            "1. **2-Layer KB separation (`committed_canon` vs `tentative_ideas`)** — "
            "Verifies that speculative author notes never leak into writer context and are never "
            "auto-promoted into settled canon after a chapter; only facts grounded in a verbatim "
            "chapter quote enter `committed_canon`.",
            "",
            "2. **Curse-of-Knowledge POV leak rate (`arXiv:2610.17327`)** — "
            "Measures how often an active POV character references or acts on a `hidden_secret` they "
            "have not learned yet, combining deterministic marker scans with quote-verified LLM checks. "
            "Compare `--pov-scoping strict` against `--pov-scoping full` on the same seed bible to "
            "quantify how much strict POV context scoping suppresses epistemic leaks.",
            "",
            "3. **ConStory-Checker CED (`arXiv:2603.05890`)** — "
            "Scans the full stitched manuscript across 5 categories / 19 subtypes for contradictions "
            "and abandoned plots, normalized per 10,000 words (lower = fewer bugs), mapped back to "
            "individual chapter numbers.",
            "",
            "4. **Chapter-to-chapter voice & homogenization drift (`cpu_diagnostics` + optional LUAR)** — "
            "Tracks whether later chapters drift toward reused POS syntactic templates, higher gzip "
            "compression ratio, lower n-gram diversity, Elias 11-token collapse, or lexical/stylistic "
            "flattening relative to Chapter 1.",
            "",
        ]
    )
    return "\n".join(lines)


def write_rolling_reports(out_dir: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    """Atomically write report.json and render README.md in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    atomic_write_json(json_path, report)
    readme_path = out_dir / "README.md"
    readme_path.write_text(render_rolling_markdown(report), encoding="utf-8")
    return json_path, readme_path

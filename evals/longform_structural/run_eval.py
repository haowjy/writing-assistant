"""Unified resumable CLI for the 3k–5k word long-form structural eval harness.

Runs StoryScope (30-core Table 16 vector + frozen CPU XGBoost binary_narrative.json)
and/or ConStory-Checker (5 categories / 19 subtypes, span-quoted CED) against a
story JSONL using any OpenAI-compatible annotator endpoint or `--mock` for CPU tests.

Examples:
    # Offline CPU mock end-to-end verification
    python -m evals.longform_structural.run_eval \
        --input stories.jsonl --mock \
        --checkpoint-dir /tmp/lf-ckpt --out-dir /tmp/lf-out

    # Live run against a local OpenAI-compatible vLLM / Fireworks annotator
    python -m evals.longform_structural.run_eval \
        --input generated_3k_5k.jsonl \
        --annotator-url http://127.0.0.1:8000/v1 \
        --annotator-model Qwen/Qwen3-32B \
        --checkpoint-dir /data/jimyao/research/writing-assistant/eval-runs/run1/ckpt \
        --out-dir /data/jimyao/research/writing-assistant/eval-runs/run1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from evals.longform_structural.assets import DEFAULT_ASSETS_ROOT
from evals.longform_structural.constory_checker import CONSTORY_TAXONOMY, ConStoryChecker
from evals.longform_structural.llm_client import (
    AnnotatorClient,
    MockAnnotatorClient,
    OpenAICompatClient,
)
from evals.longform_structural.storyscope_scorer import StoryScopeScorer

_STORY_TEXT_CANDIDATES = ("story", "generated_story", "prose", "prose_text", "text", "content")
_STORY_ID_CANDIDATES = ("story_id", "prompt_id", "task_id", "id", "generation_key")


def load_story_jsonl(
    path: str | Path,
    *,
    text_field: str | None = None,
    id_field: str | None = None,
) -> list[dict[str, str]]:
    """Load `[{"story_id": ..., "text": ...}]` from a JSONL file."""
    p = Path(path)
    out: list[dict[str, str]] = []
    seen_ids: dict[str, int] = {}
    with p.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if text_field is not None:
                raw_text = row.get(text_field)
            else:
                raw_text = None
                for cand in _STORY_TEXT_CANDIDATES:
                    if row.get(cand):
                        raw_text = row[cand]
                        break
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError(
                    f"No story text found in {p}:{idx}; checked {text_field or _STORY_TEXT_CANDIDATES}"
                )

            if id_field is not None:
                raw_id = row.get(id_field)
            else:
                raw_id = None
                for cand in _STORY_ID_CANDIDATES:
                    if row.get(cand) is not None:
                        raw_id = row[cand]
                        break
            sid = str(raw_id if raw_id is not None else f"story_{idx:04d}")
            if sid in seen_ids:
                seen_ids[sid] += 1
                sid = f"{sid}__dup{seen_ids[sid]}"
            else:
                seen_ids[sid] = 0
            out.append({"story_id": sid, "text": raw_text})
    return out


def render_longform_markdown(
    report: dict[str, Any],
    *,
    title: str = "Long-Form Structural Evaluation Report (StoryScope + ConStory-Checker)",
) -> str:
    """Render a plain-English README.md for a StoryScope + ConStory evaluation run."""
    lines = [
        f"# {title}",
        "",
        "> **Held-out diagnostics only.** Never wire StoryScope features, XGBoost `p(human)`,",
        "> or ConStory CED as GRPO training rewards.",
        "",
        "## Run metadata",
        "",
        f"- **Input:** `{report['input_path']}` ({report['n_stories']} stories)",
        f"- **Annotator:** `{report['annotator_model']}` (`mock={report['is_mock']}`)",
        "",
    ]

    ss = report.get("storyscope")
    if ss:
        lines.extend(
            [
                "## StoryScope (30-core narrative vector + frozen XGBoost `binary_narrative.json`)",
                "",
                f"- **Mode:** `{ss['mode']}`",
                f"- **Mean story length:** {ss['mean_word_count']:.1f} words",
                f"- **Mean feature coverage:** {100.0 * ss['mean_feature_coverage']:.1f}%",
            ]
        )
        if ss.get("p_human_summary"):
            ph = ss["p_human_summary"]
            lines.append(
                f"- **Frozen XGBoost `p(human)` (`binary_narrative.json`, 265 features / 410 cols):** "
                f"mean `{ph['mean']:.4f}`, median `{ph['median']:.4f}`, "
                f"range `[{ph['min']:.4f}, {ph['max']:.4f}]`"
            )
        lines.extend(
            [
                "",
                "### StoryScope 30-core vector vs paper human/AI means (Table 16, arXiv:2604.03136v6)",
                "",
                "| Feature ID | Feature | Observed | Paper Human | Paper AI | Lean |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for feat in ss["core30_vector"]:
            for entry in feat["entries"]:
                obs = entry["observed"]
                if entry["metric"] == "prevalence":
                    obs_s = f"{100.0 * obs:.1f}%" if obs is not None else "n/a"
                    h_s = f"{100.0 * entry['human_ref']:.0f}%"
                    a_s = f"{100.0 * entry['ai_ref']:.0f}%"
                else:
                    obs_s = f"{obs:.2f}" if obs is not None else "n/a"
                    h_s = f"{entry['human_ref']:.2f}"
                    a_s = f"{entry['ai_ref']:.2f}"
                label = feat["name"]
                if entry["target_value"]:
                    label = f"{label} -> `{entry['target_value']}`"
                lines.append(
                    f"| `{feat['id']}` | {label} | {obs_s} | {h_s} | {a_s} | {feat['lean']} |"
                )
        lines.append("")

    cs = report.get("constory")
    if cs:
        lines.extend(
            [
                "## ConStory-Checker (Consistency Error Density, arXiv:2603.05890)",
                "",
                f"- **Official CED (subtype-level, errors / 10k words):** "
                f"mean `{cs['ced_subtype_mean']:.3f}`, median `{cs['ced_subtype_median']:.3f}`",
                f"- **Instance CED (all extracted error instances / 10k words):** "
                f"`{cs['ced_instance_mean']:.3f}`",
                f"- **Quote-verified instance CED (verbatim quote located in story):** "
                f"`{cs['ced_verified_instance_mean']:.3f}`",
                f"- **Positional distribution (by quote location):** "
                f"early={cs['positional_totals']['early']}, "
                f"middle={cs['positional_totals']['middle']}, "
                f"late={cs['positional_totals']['late']}, "
                f"unlocated={cs['positional_totals']['unlocated']}",
                "",
                "| Category | Subtype CED (/10k words) | Instance CED (/10k words) |",
                "|---|---:|---:|",
            ]
        )
        for cat, cfg in CONSTORY_TAXONOMY.items():
            lines.append(
                f"| {cfg['name']} (`{cat}`) | "
                f"{cs['category_ced_subtype'][cat]:.3f} | "
                f"{cs['category_ced_instance'][cat]:.3f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## What each metric measures (plain English)",
            "",
            "1. **StoryScope 30-core feature vector** (`arXiv:2604.03136v6`, Table 16) — "
            "Measures 30 narrative-structure habits that best separate published human short stories "
            "from 2026 LLMs at 3k–5k words (e.g., explicit moralizing, embodied emotion clichés, "
            "missing subplots, internal-acceptance endings vs chronological discontinuity, moral "
            "ambivalence, named intertext). Compares your model's vector against Table 16's human "
            "and AI means. Report the full vector; never average it into one scalar.",
            "",
            "2. **Frozen StoryScope XGBoost `p(human)` (`binary_narrative.json`)** — "
            "Runs the shipped CPU XGBoost classifier over all 265 non-style narrative features "
            "(410 multi-hot encoded columns) from `jenna-russell/storyscope@b82d935`. **Higher "
            "(closer to 1.0) means the story's structural profile looks more like Books3 human "
            "short stories than the five 2026 AI models in the paper.**",
            "",
            "3. **ConStory-Checker CED (`arXiv:2603.05890`, `Picrew/ConStory-Bench@3f4195a`)** — "
            "Scans each story across 5 categories / 19 subtypes (characterization, factual details, "
            "narrative style, timeline & plot logic, world-building) for span-quoted contradictions "
            "and normalizes error count per 10,000 words (`CED = errors / (words / 10000)`). "
            "**Lower CED means fewer consistency bugs.** Quote verification checks whether each "
            "cited `exact_quote` actually appears in the story, and positional thirds flag late-story drift.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable 3k–5k word structural eval harness (StoryScope + ConStory-Checker)."
    )
    parser.add_argument("--input", required=True, help="Input JSONL of generated stories")
    parser.add_argument("--text-field", default=None, help="Optional override for story text field")
    parser.add_argument("--id-field", default=None, help="Optional override for story ID field")
    parser.add_argument("--out-dir", required=True, help="Output directory for report.json + README.md")
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory for atomic per-story/per-dimension checkpoints (defaults to <out-dir>/checkpoints)",
    )
    parser.add_argument(
        "--assets-dir",
        default=str(DEFAULT_ASSETS_ROOT),
        help=f"Local cache for StoryScope & ConStory-Bench assets (default: {DEFAULT_ASSETS_ROOT})",
    )
    parser.add_argument(
        "--download-assets",
        action="store_true",
        help="Clone pinned MIT assets if not already present in --assets-dir",
    )
    parser.add_argument(
        "--annotator-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible base URL for the annotator LLM (ignored when --mock is set)",
    )
    parser.add_argument(
        "--annotator-model",
        default="local-annotator",
        help="Model name sent to the OpenAI-compatible annotator endpoint",
    )
    parser.add_argument("--api-key", default=None, help="Optional API key (defaults to ANNOTATOR_API_KEY or EMPTY)")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic CPU-only mock annotator (zero network/GPU calls)",
    )
    parser.add_argument(
        "--storyscope-mode",
        choices=("narrative_265", "full_304", "core30_only"),
        default="narrative_265",
        help="StoryScope feature extraction scope (default: narrative_265 for binary_narrative.json)",
    )
    parser.add_argument("--skip-storyscope", action="store_true", help="Skip StoryScope scoring")
    parser.add_argument("--skip-constory", action="store_true", help="Skip ConStory-Checker scoring")
    parser.add_argument("--max-retries", type=int, default=3, help="JSON/HTTP retries per call")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stories = load_story_jsonl(args.input, text_field=args.text_field, id_field=args.id_field)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir / "checkpoints")

    client: AnnotatorClient
    if args.mock:
        client = MockAnnotatorClient()
    else:
        client = OpenAICompatClient(
            base_url=args.annotator_url,
            model=args.annotator_model,
            api_key=args.api_key,
            max_retries=args.max_retries,
        )

    report: dict[str, Any] = {
        "diagnostic_only": True,
        "input_path": str(args.input),
        "n_stories": len(stories),
        "annotator_model": client.model,
        "is_mock": bool(args.mock),
        "storyscope": None,
        "constory": None,
    }

    if not args.skip_storyscope:
        ss = StoryScopeScorer(
            client,
            assets_root=args.assets_dir,
            mode=args.storyscope_mode,
            download_assets=args.download_assets,
        )
        report["storyscope"] = ss.score_batch(stories, checkpoint_dir=ckpt_dir)

    if not args.skip_constory:
        cs = ConStoryChecker(
            client,
            assets_root=args.assets_dir,
            download_assets=args.download_assets,
        )
        report["constory"] = cs.score_batch(stories, checkpoint_dir=ckpt_dir)

    json_path = out_dir / "report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    readme_path = out_dir / "README.md"
    readme_path.write_text(render_longform_markdown(report), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {readme_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

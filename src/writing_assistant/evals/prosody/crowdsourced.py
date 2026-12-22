"""E2: Crowdsourced human LibriTTS prominence (Zenodo 10402793) vs. Helsinki CWT labels.

CLI:
    python -m writing_assistant.evals.prosody.crowdsourced \
        --helsinki-dir /path/to/helsinki-prosody/data \
        --crowdsourced-json /path/to/libritts-emphasis-annotations.json \
        --out-dir /path/to/e2_human_vs_cwt
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np

from writing_assistant.evals.prosody.helsinki import (
    STRATA,
    HelsinkiUtterance,
    WordMeta,
    load_helsinki_split,
    stratum_mask,
    tag_utterances_pos,
)

_NORM_RE = re.compile(r"[^a-z0-9]+")


def _norm_word(word: str) -> str:
    return _NORM_RE.sub("", word.lower())


@dataclass(frozen=True)
class CrowdsourcedUtterance:
    stem: str
    words: tuple[str, ...]
    human_mean: tuple[float, ...]
    n_raters: int


@dataclass(frozen=True)
class AlignedWordPair:
    file_id: str
    word: str
    meta: WordMeta
    human_mean: float
    human_binary: int
    n_raters: int


def load_crowdsourced_annotations(path: str | Path) -> dict[str, CrowdsourcedUtterance]:
    """Load Zenodo 10402793 ``libritts-emphasis-annotations.json`` and aggregate raters per stem.

    Repeated submissions by the same ``annotator_id`` on the same stem are averaged first so
    each distinct annotator contributes one rating per stem.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    # Group by stem -> annotator_id -> list of (words, scores).
    by_stem: dict[str, dict[str, list[tuple[list[str], list[float]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for ann_key, annotator_data in raw.items():
        annotator_id = str(annotator_data.get("annotator_id", ann_key))
        for ann in annotator_data.get("annotations", []):
            stem = ann["stem"]
            words = [w[0] for w in ann["words"]]
            scores = [float(s) for s in ann["score"]]
            if len(words) != len(scores) or not words:
                continue
            by_stem[stem][annotator_id].append((words, scores))

    out: dict[str, CrowdsourcedUtterance] = {}
    for stem, by_ann in by_stem.items():
        first_entries = next(iter(by_ann.values()))
        ref_words = first_entries[0][0]
        per_rater_means: list[np.ndarray] = []
        for entries in by_ann.values():
            compat = [scores for words, scores in entries if words == ref_words]
            if compat:
                per_rater_means.append(np.mean(np.asarray(compat, dtype=np.float64), axis=0))
        if not per_rater_means:
            continue
        mean_scores = np.mean(np.asarray(per_rater_means, dtype=np.float64), axis=0)
        out[stem] = CrowdsourcedUtterance(
            stem=stem,
            words=tuple(ref_words),
            human_mean=tuple(float(x) for x in mean_scores),
            n_raters=len(per_rater_means),
        )
    return out


def align_crowdsourced_to_helsinki(
    crowdsourced: dict[str, CrowdsourcedUtterance],
    helsinki_utts: Sequence[HelsinkiUtterance],
    *,
    nlp: Any = None,
) -> tuple[list[AlignedWordPair], dict[str, Any]]:
    """Align crowdsourced LibriTTS utterances to Helsinki labeled words with POS tags."""
    by_id = {utt.file_id: utt for utt in helsinki_utts}

    matched_stems = sorted(stem for stem in crowdsourced if stem in by_id)
    missing_stems = sorted(stem for stem in crowdsourced if stem not in by_id)

    matched_utts = [by_id[stem] for stem in matched_stems]
    metas_per_utt = tag_utterances_pos(matched_utts, nlp=nlp)

    pairs: list[AlignedWordPair] = []
    exact_1to1 = 0
    seq_aligned = 0
    dropped_mismatch = 0
    mismatched_examples: list[dict[str, Any]] = []

    for stem, utt_metas in zip(matched_stems, metas_per_utt, strict=True):
        crowd = crowdsourced[stem]
        h_norm = [_norm_word(m.word) for m in utt_metas]
        c_norm = [_norm_word(w) for w in crowd.words]

        if len(h_norm) == len(c_norm) and h_norm == c_norm:
            exact_1to1 += 1
            word_mapping = list(zip(range(len(h_norm)), range(len(c_norm)), strict=True))
        else:
            sm = SequenceMatcher(None, h_norm, c_norm, autojunk=False)
            word_mapping = []
            for block in sm.get_matching_blocks():
                for offset in range(block.size):
                    word_mapping.append((block.a + offset, block.b + offset))
            coverage = len(word_mapping) / max(len(h_norm), len(c_norm), 1)
            if coverage < 0.8:
                dropped_mismatch += 1
                if len(mismatched_examples) < 10:
                    mismatched_examples.append(
                        {
                            "stem": stem,
                            "coverage": round(coverage, 3),
                            "n_helsinki": len(h_norm),
                            "n_crowd": len(c_norm),
                            "helsinki_sample": h_norm[:12],
                            "crowd_sample": c_norm[:12],
                        }
                    )
                continue
            seq_aligned += 1

        for hi, ci in word_mapping:
            m = utt_metas[hi]
            hm = crowd.human_mean[ci]
            pairs.append(
                AlignedWordPair(
                    file_id=stem,
                    word=m.word,
                    meta=m,
                    human_mean=hm,
                    human_binary=1 if hm >= 0.5 else 0,
                    n_raters=crowd.n_raters,
                )
            )

    summary = {
        "n_crowdsourced_stems": len(crowdsourced),
        "n_matched_stems": len(matched_stems),
        "n_missing_stems": len(missing_stems),
        "n_exact_1to1": exact_1to1,
        "n_seq_aligned": seq_aligned,
        "n_dropped_mismatch": dropped_mismatch,
        "n_aligned_words": len(pairs),
        "mismatched_examples": mismatched_examples,
    }
    return pairs, summary


def _safe_metric(fn, *args, **kwargs) -> float:
    try:
        val = fn(*args, **kwargs)
        return float(val) if np.isfinite(val) else float("nan")
    except ValueError:
        return float("nan")


def compute_agreement_metrics(
    pairs: Sequence[AlignedWordPair],
    *,
    min_raters: int = 1,
) -> dict[str, dict[str, float | int]]:
    """Compute human-vs-CWT agreement metrics across POS strata."""
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import cohen_kappa_score, roc_auc_score

    filtered = [p for p in pairs if p.n_raters >= min_raters]
    if not filtered:
        return {s: {"n_words": 0, "n_utterances": 0} for s in STRATA}

    metas = [p.meta for p in filtered]
    human_mean = np.array([p.human_mean for p in filtered], dtype=np.float64)
    human_bin = np.array([p.human_binary for p in filtered], dtype=np.int32)
    cwt_cont = np.array([p.meta.prom_cont for p in filtered], dtype=np.float64)
    cwt_disc = np.array([p.meta.prom_disc for p in filtered], dtype=np.int32)
    cwt_bin = (cwt_disc >= 1).astype(np.int32)
    file_ids = [p.file_id for p in filtered]

    results: dict[str, dict[str, float | int]] = {}
    for stratum in STRATA:
        mask = stratum_mask(metas, stratum)
        n = int(mask.sum())
        if n < 2:
            results[stratum] = {"n_words": n, "n_utterances": 0}
            continue
        hm = human_mean[mask]
        hb = human_bin[mask]
        cc = cwt_cont[mask]
        cd = cwt_disc[mask]
        cb = cwt_bin[mask]
        n_utts = len({fid for fid, keep in zip(file_ids, mask, strict=True) if keep})

        sp_cont = spearmanr(hm, cc)
        sp_disc = spearmanr(hm, cd)
        pr_cont = pearsonr(hm, cc)

        auc = _safe_metric(roc_auc_score, hb, cc) if len(np.unique(hb)) == 2 else float("nan")
        acc_2way = float(np.mean(hb == cb))
        kappa_2way = _safe_metric(cohen_kappa_score, hb, cb)

        # 3-way binned comparison: human 0 -> 0, (0, 0.5) -> 1, >= 0.5 -> 2.
        human_3 = np.where(hm == 0.0, 0, np.where(hm < 0.5, 1, 2))
        acc_3way_binned = float(np.mean(human_3 == cd))

        results[stratum] = {
            "n_words": n,
            "n_utterances": n_utts,
            "spearman_rho_cont": float(sp_cont.statistic),
            "spearman_p_cont": float(sp_cont.pvalue),
            "spearman_rho_disc": float(sp_disc.statistic),
            "pearson_r_cont": float(pr_cont.statistic),
            "roc_auc_cwt_to_human": auc,
            "acc_2way": acc_2way,
            "cohen_kappa_2way": kappa_2way,
            "acc_3way_binned": acc_3way_binned,
            "human_prominent_rate": float(np.mean(hb)),
            "cwt_prominent_rate": float(np.mean(cb)),
        }
    return results


def select_agreement_examples(
    pairs: Sequence[AlignedWordPair],
    *,
    min_raters: int = 4,
    min_words: int = 8,
    n_each: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Pick concrete multi-rater utterances where human listeners and CWT agree or disagree."""
    from scipy.stats import spearmanr

    by_utt: dict[str, list[AlignedWordPair]] = defaultdict(list)
    for p in pairs:
        by_utt[p.file_id].append(p)

    scored: list[tuple[float, str, list[AlignedWordPair]]] = []
    for fid, upairs in by_utt.items():
        if len(upairs) < min_words or upairs[0].n_raters < min_raters:
            continue
        hm = np.array([p.human_mean for p in upairs], dtype=np.float64)
        cc = np.array([p.meta.prom_cont for p in upairs], dtype=np.float64)
        if np.std(hm) == 0.0 or np.std(cc) == 0.0:
            continue
        rho = float(spearmanr(hm, cc).statistic)
        if np.isfinite(rho):
            scored.append((rho, fid, upairs))

    scored.sort(key=lambda x: x[0])

    def _fmt(entry: tuple[float, str, list[AlignedWordPair]]) -> dict[str, Any]:
        rho, fid, upairs = entry
        return {
            "file_id": fid,
            "n_raters": upairs[0].n_raters,
            "n_words": len(upairs),
            "spearman_rho": round(rho, 3),
            "text": " ".join(p.word for p in upairs),
            "words": [
                {
                    "word": p.word,
                    "pos": p.meta.pos,
                    "human_mean": round(p.human_mean, 2),
                    "cwt_cont": round(p.meta.prom_cont, 2),
                    "cwt_disc": p.meta.prom_disc,
                }
                for p in upairs
            ],
        }

    return {
        "strong_agreement": [_fmt(e) for e in reversed(scored[-n_each:])],
        "strong_disagreement": [_fmt(e) for e in scored[:n_each]],
    }


def render_e2_readme(report: dict[str, Any]) -> str:
    """Render a plain-English Markdown summary for E2."""
    align = report["alignment"]
    all_m = report["metrics_all_raters"]
    multi_m = report["metrics_ge3_raters"]
    ic_all = all_m.get("internal_content", {})
    ic_multi = multi_m.get("internal_content", {})

    lines = [
        "# E2: Crowdsourced Human Prominence vs. Helsinki CWT Labels",
        "",
        "Sanity check comparing human listener emphasis annotations (Zenodo 10402793, LibriTTS `train-clean-100`) against Helsinki Prosody Corpus continuous wavelet transform (CWT) prominence labels.",
        "",
        "## Alignment Summary",
        f"- Crowdsourced stems: **{align['n_crowdsourced_stems']}** "
        f"(matched to Helsinki `train_100.txt`: **{align['n_matched_stems']}**, missing: {align['n_missing_stems']})",
        f"- Word alignment: **{align['n_exact_1to1']}** exact 1-to-1, **{align['n_seq_aligned']}** sequence-aligned, "
        f"**{align['n_dropped_mismatch']}** dropped (<80% overlap) -> **{align['n_aligned_words']:,}** aligned words.",
        "",
        "## Agreement Metrics (All Raters, `n_raters >= 1`)",
        "",
        "| Stratum | Words | Utts | Spearman $\\rho$ (cont) | Pearson $r$ | ROC-AUC (CWT->human) | 2-way Acc | Cohen's $\\kappa$ | Human Prom% | CWT Prom% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in STRATA:
        m = all_m.get(s, {})
        if m.get("n_words", 0) < 2:
            continue
        lines.append(
            f"| `{s}` | {m['n_words']:,} | {m['n_utterances']:,} | "
            f"{m['spearman_rho_cont']:.3f} | {m['pearson_r_cont']:.3f} | "
            f"{m['roc_auc_cwt_to_human']:.3f} | {m['acc_2way']:.3f} | "
            f"{m['cohen_kappa_2way']:.3f} | {100*m['human_prominent_rate']:.1f}% | "
            f"{100*m['cwt_prominent_rate']:.1f}% |"
        )

    lines += [
        "",
        "## Sensitivity Check (Multi-Rater Subset, `n_raters >= 3`)",
        "",
        "| Stratum | Words | Utts | Spearman $\\rho$ (cont) | Pearson $r$ | ROC-AUC (CWT->human) | 2-way Acc | Cohen's $\\kappa$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in STRATA:
        m = multi_m.get(s, {})
        if m.get("n_words", 0) < 2:
            continue
        lines.append(
            f"| `{s}` | {m['n_words']:,} | {m['n_utterances']:,} | "
            f"{m['spearman_rho_cont']:.3f} | {m['pearson_r_cont']:.3f} | "
            f"{m['roc_auc_cwt_to_human']:.3f} | {m['acc_2way']:.3f} | "
            f"{m['cohen_kappa_2way']:.3f} |"
        )

    lines += [
        "",
        "## Takeaway",
        f"- On **utterance-internal content words** (`internal_content`), CWT continuous prominence correlates with human listener emphasis at "
        f"Spearman $\\rho = {ic_all.get('spearman_rho_cont', float('nan')):.3f}$ (ROC-AUC `{ic_all.get('roc_auc_cwt_to_human', float('nan')):.3f}`) across all items, "
        f"and $\\rho = {ic_multi.get('spearman_rho_cont', float('nan')):.3f}$ (ROC-AUC `{ic_multi.get('roc_auc_cwt_to_human', float('nan')):.3f}`) on multi-rater (`>=3`) utterances.",
        "",
        "## Concrete Examples (Multi-Rater `>=4`)",
        "",
    ]

    for heading, key in [
        ("### Strong Agreement (Human vs. CWT)", "strong_agreement"),
        ("### Strong Disagreement (Human vs. CWT)", "strong_disagreement"),
    ]:
        lines.append(heading)
        for ex in report["examples"].get(key, []):
            lines.append(
                f"- **`{ex['file_id']}`** (`n_raters={ex['n_raters']}`, $\\rho={ex['spearman_rho']:.3f}$): \"{ex['text']}\""
            )
            annotated = " ".join(
                f"{w['word']}[h={w['human_mean']:.2f}/c={w['cwt_cont']:.2f}]"
                for w in ex["words"]
            )
            lines.append(f"  - {annotated}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_e2(
    helsinki_dir: str | Path,
    crowdsourced_json: str | Path,
    out_dir: str | Path,
    *,
    split_file: str = "train_100.txt",
) -> dict[str, Any]:
    """Run full E2 analysis and write ``report.json`` and ``README.md``."""
    helsinki_path = Path(helsinki_dir) / split_file
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    crowdsourced = load_crowdsourced_annotations(crowdsourced_json)
    helsinki_utts = load_helsinki_split(helsinki_path)
    pairs, align_summary = align_crowdsourced_to_helsinki(crowdsourced, helsinki_utts)

    report = {
        "helsinki_split": str(helsinki_path),
        "crowdsourced_json": str(crowdsourced_json),
        "alignment": align_summary,
        "metrics_all_raters": compute_agreement_metrics(pairs, min_raters=1),
        "metrics_ge3_raters": compute_agreement_metrics(pairs, min_raters=3),
        "examples": select_agreement_examples(pairs),
    }

    (out_path / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_path / "README.md").write_text(render_e2_readme(report), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E2: Crowdsourced human prominence vs. Helsinki CWT")
    parser.add_argument("--helsinki-dir", required=True, help="Directory containing Helsinki train_100.txt")
    parser.add_argument("--crowdsourced-json", required=True, help="Path to libritts-emphasis-annotations.json")
    parser.add_argument("--out-dir", required=True, help="Output directory for report.json and README.md")
    parser.add_argument("--split-file", default="train_100.txt", help="Helsinki split filename (default: train_100.txt)")
    args = parser.parse_args(argv)
    report = run_e2(args.helsinki_dir, args.crowdsourced_json, args.out_dir, split_file=args.split_file)
    ic = report["metrics_all_raters"].get("internal_content", {})
    print(
        f"E2 done: {report['alignment']['n_aligned_words']} words | "
        f"all rho={report['metrics_all_raters']['all']['spearman_rho_cont']:.3f} | "
        f"internal_content rho={ic.get('spearman_rho_cont', float('nan')):.3f}"
    )


if __name__ == "__main__":
    main()

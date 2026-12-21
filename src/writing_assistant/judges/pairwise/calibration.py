"""Domain-agnostic pairwise judge calibration, non-saturation diagnostics, and parity checks."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from writing_assistant.judges.pairwise.scoring import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    LocalJudgeScorer,
    LogprobCache,
    MessageFormatter,
    score_pairs_openai,
    sigmoid,
)


def load_pairs_jsonl(path: Path | str, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load pairwise JSONL records, optionally capped to the first `limit` rows."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def write_jsonl(path: Path | str, rows: Sequence[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def find_latest_checkpoint(output_dir: Path | str) -> str | None:
    """Return the newest completed `checkpoint-*` directory inside `output_dir`, if any."""
    out = Path(output_dir)
    candidates = sorted(
        out.glob("checkpoint-*/trainer_state.json"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    for path in reversed(candidates):
        try:
            state = json.loads(path.read_bytes())
            if state["global_step"] == int(path.parent.name.split("-")[1]):
                return str(path.parent)
        except (ValueError, KeyError, TypeError):
            pass
        print(f"[resume] skipping incomplete {path}", flush=True)
    return None


def _softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def compute_roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Exact rank-based ROC-AUC (Mann-Whitney U with average ranks for ties)."""
    n = len(scores)
    if n == 0 or n != len(labels):
        return None
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        s_val = scores[order[i]]
        while j + 1 < n and scores[order[j + 1]] == s_val:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    sum_pos_ranks = sum(ranks[idx] for idx, y in enumerate(labels) if y == 1)
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_ece(probs: Sequence[float], labels: Sequence[int], *, n_bins: int = 10) -> float:
    """Expected Calibration Error across `n_bins` equal-width bins in `[0, 1]`."""
    n = len(probs)
    if n == 0:
        return 0.0
    bin_sums_p = [0.0] * n_bins
    bin_sums_y = [0.0] * n_bins
    bin_counts = [0] * n_bins
    for p, y in zip(probs, labels):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bin_sums_p[idx] += p
        bin_sums_y[idx] += float(y)
        bin_counts[idx] += 1
    ece = 0.0
    for c, sp, sy in zip(bin_counts, bin_sums_p, bin_sums_y):
        if c > 0:
            ece += (c / n) * abs((sy / c) - (sp / c))
    return ece


def fit_temperature(
    deltas: Sequence[float],
    *,
    t_min: float = 0.1,
    t_max: float = 20.0,
) -> float:
    """Fit scalar temperature `T > 0` minimizing NLL of `sigmoid(delta_ab / T)`."""
    if not deltas:
        return 1.0
    arr = np.asarray(deltas, dtype=np.float64)
    beta_lo = 1.0 / max(t_max, 1e-4)
    beta_hi = 1.0 / max(t_min, 1e-4)

    def _loss(beta: float) -> float:
        return float(np.mean(np.logaddexp(0.0, -beta * arr)))

    grid = np.geomspace(beta_lo, beta_hi, 200)
    beta = float(grid[int(np.argmin([_loss(float(b)) for b in grid]))])

    for _ in range(50):
        z = np.clip(beta * arr, -50.0, 50.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = float(np.mean(-arr * (1.0 - p)))
        hess = float(np.mean((arr * arr) * p * (1.0 - p)))
        if hess < 1e-12:
            break
        step = grad / hess
        cand = min(beta_hi, max(beta_lo, beta - step))
        cur_loss = _loss(beta)
        alpha = 1.0
        while _loss(cand) > cur_loss + 1e-12 and alpha > 1e-4:
            alpha *= 0.5
            cand = min(beta_hi, max(beta_lo, beta - alpha * step))
        if abs(cand - beta) < 1e-10:
            beta = cand
            break
        beta = cand

    return float(1.0 / beta)


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {k: 0.0 for k in ("p10", "p25", "p50", "p75", "p90")}
    qs = np.percentile(np.asarray(values, dtype=np.float64), [10, 25, 50, 75, 90])
    return {
        "p10": float(qs[0]),
        "p25": float(qs[1]),
        "p50": float(qs[2]),
        "p75": float(qs[3]),
        "p90": float(qs[4]),
    }


def apply_temperature(scored_pairs: Sequence[dict[str, Any]], temperature: float) -> list[dict[str, Any]]:
    t = max(float(temperature), 1e-4)
    out: list[dict[str, Any]] = []
    for row in scored_pairs:
        r = dict(row)
        r["p_a"] = sigmoid(float(r["delta_ab"]) / t)
        r["temperature"] = t
        out.append(r)
    return out


def compute_pair_metrics(
    scored_pairs: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Compute accuracy, ROC-AUC, Brier, NLL, ECE, position bias, flip rate, and quantiles."""
    n = len(scored_pairs)
    if n == 0:
        return {"n": 0}

    t = max(float(temperature), 1e-4)
    deltas = [float(r["delta_ab"]) for r in scored_pairs]
    pos_biases = [float(r["pos_bias"]) for r in scored_pairs]
    margins_fwd = [float(r["margin_fwd"]) for r in scored_pairs]
    margins_rev = [float(r["margin_rev"]) for r in scored_pairs]
    probs = [sigmoid(d / t) for d in deltas]

    acc = sum(1 for d in deltas if d > 0.0) / n
    brier = sum((1.0 - p) ** 2 for p in probs) / n
    nll = sum(_softplus(-d / t) for d in deltas) / n

    sym_scores = deltas + [-d for d in deltas]
    sym_labels = [1] * n + [0] * n
    auc_debiased = compute_roc_auc(sym_scores, sym_labels)
    auc_raw = compute_roc_auc(margins_fwd + margins_rev, sym_labels)
    ece = compute_ece(probs + [1.0 - p for p in probs], sym_labels, n_bins=10)

    flips = sum(1 for mf, mr in zip(margins_fwd, margins_rev) if (mf >= 0.0) == (mr >= 0.0))
    sat = sum(1 for p in probs if p > 0.95 or p < 0.05) / n

    return {
        "n": n,
        "temperature": t,
        "acc": acc,
        "auc": auc_debiased,
        "auc_raw": auc_raw,
        "brier": brier,
        "nll": nll,
        "ece": ece,
        "pos_bias_mean": float(np.mean(pos_biases)),
        "pos_bias_abs_mean": float(np.mean(np.abs(pos_biases))),
        "flip_rate": flips / n,
        "frac_saturated": sat,
        "p_quantiles": _quantiles(probs),
    }


def summarize_split(
    scored_pairs: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Compute overall, per-bucket, and per-subsource metrics for a labeled split."""
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_subsource: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_pairs:
        by_bucket[str(r.get("bucket", "unknown"))].append(r)
        by_subsource[str(r.get("subsource", "unknown"))].append(r)

    return {
        "overall": compute_pair_metrics(scored_pairs, temperature=temperature),
        "by_bucket": {k: compute_pair_metrics(v, temperature=temperature) for k, v in sorted(by_bucket.items())},
        "by_subsource": {k: compute_pair_metrics(v, temperature=temperature) for k, v in sorted(by_subsource.items())},
    }


def _rollout_group_stats(scored_pairs: Sequence[dict[str, Any]], *, temperature: float) -> dict[str, Any]:
    n = len(scored_pairs)
    if n == 0:
        return {"n": 0}
    t = max(float(temperature), 1e-4)
    deltas = [float(r["delta_ab"]) for r in scored_pairs]
    pos_biases = [float(r["pos_bias"]) for r in scored_pairs]
    margins_fwd = [float(r["margin_fwd"]) for r in scored_pairs]
    margins_rev = [float(r["margin_rev"]) for r in scored_pairs]
    probs = [sigmoid(d / t) for d in deltas]

    flips = sum(1 for mf, mr in zip(margins_fwd, margins_rev) if (mf >= 0.0) == (mr >= 0.0))
    sat = sum(1 for p in probs if p > 0.95 or p < 0.05) / n
    return {
        "n": n,
        "temperature": t,
        "mean_p": float(np.mean(probs)),
        "std_p": float(np.std(probs)),
        "mean_abs_delta": float(np.mean(np.abs(deltas))),
        "frac_saturated": sat,
        "quantiles": _quantiles(probs),
        "pos_bias_mean": float(np.mean(pos_biases)),
        "pos_bias_abs_mean": float(np.mean(np.abs(pos_biases))),
        "flip_rate": flips / n,
    }


def compute_rollout_stats(
    scored_pairs: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Non-saturation check on rollout pairs, overall and per subsource."""
    by_subsource: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_pairs:
        by_subsource[str(r.get("subsource", "unknown"))].append(r)
    return {
        "overall": _rollout_group_stats(scored_pairs, temperature=temperature),
        "by_subsource": {k: _rollout_group_stats(v, temperature=temperature) for k, v in sorted(by_subsource.items())},
    }


def compute_parity(
    local_scores: Sequence[dict[str, Any]],
    openai_scores: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare `delta_ab` between local PyTorch PEFT and remote/GGUF OpenAI-compatible serving."""
    local_map = {str(r["pair_id"]): float(r["delta_ab"]) for r in local_scores}
    openai_map = {str(r["pair_id"]): float(r["delta_ab"]) for r in openai_scores}
    common_ids = [pid for pid in local_map if pid in openai_map]
    if not common_ids:
        return {"n": 0, "pearson_r": None, "mae": None, "max_abs_diff": None, "sign_agreement": None}

    x = np.asarray([local_map[pid] for pid in common_ids], dtype=np.float64)
    y = np.asarray([openai_map[pid] for pid in common_ids], dtype=np.float64)
    diffs = np.abs(x - y)

    if len(common_ids) >= 2 and float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12:
        pearson_r: float | None = float(np.corrcoef(x, y)[0, 1])
    else:
        pearson_r = None

    sign_agree = sum(1 for a, b in zip(x, y) if (a > 0.0) == (b > 0.0)) / len(common_ids)
    return {
        "n": len(common_ids),
        "pearson_r": pearson_r,
        "mae": float(np.mean(diffs)),
        "max_abs_diff": float(np.max(diffs)),
        "sign_agreement": sign_agree,
        "pairs": [
            {
                "pair_id": pid,
                "delta_local": float(local_map[pid]),
                "delta_openai": float(openai_map[pid]),
                "abs_diff": float(abs(local_map[pid] - openai_map[pid])),
            }
            for pid in common_ids
        ],
    }


def _fmt(val: float | None, digits: int = 4) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _metrics_table(rows: dict[str, dict[str, Any]], label_col: str) -> list[str]:
    lines = [
        f"| {label_col} | N | Acc | AUC | Brier | NLL | ECE | PosBias | |PosBias| | Flip | Sat% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rows.items():
        if not m or m.get("n", 0) == 0:
            continue
        lines.append(
            f"| {name} | {m['n']} | {_fmt(m['acc'])} | {_fmt(m['auc'])} | "
            f"{_fmt(m['brier'])} | {_fmt(m['nll'])} | {_fmt(m['ece'])} | "
            f"{_fmt(m['pos_bias_mean'], 3)} | {_fmt(m['pos_bias_abs_mean'], 3)} | "
            f"{_fmt(m['flip_rate'])} | {m['frac_saturated'] * 100:.1f}% |"
        )
    return lines


def render_calibration_readme(report: dict[str, Any]) -> str:
    """Render calibration JSON report into a human-readable Markdown summary."""
    lines: list[str] = ["# Pairwise Judge Calibration Report", ""]
    meta = report.get("meta", {})
    lines.append(f"- **Backend:** `{meta.get('backend', 'unknown')}`")
    lines.append(f"- **Model:** `{meta.get('model', 'unknown')}`")
    if meta.get("lora_path"):
        lines.append(f"- **LoRA:** `{meta['lora_path']}`")
    lines.append(f"- **Fitted temperature T:** `{_fmt(report.get('temperature'), 4)}`")
    lines.append("")

    if "val_uncalibrated" in report:
        lines.append("## Validation Split (Temperature Fit)")
        lines.append("")
        val_rows = {
            "val (T=1.0)": report["val_uncalibrated"]["overall"],
            f"val (T={_fmt(report.get('temperature'), 3)})": report["val_calibrated"]["overall"],
        }
        lines.extend(_metrics_table(val_rows, "Split"))
        lines.append("")

    if "calib_calibrated" in report:
        lines.append("## Held-Out Calibration Split")
        lines.append("")
        calib_rows = {
            "calib (T=1.0)": report["calib_uncalibrated"]["overall"],
            f"calib (T={_fmt(report.get('temperature'), 3)})": report["calib_calibrated"]["overall"],
        }
        lines.extend(_metrics_table(calib_rows, "Split"))
        q = report["calib_calibrated"]["overall"].get("p_quantiles", {})
        if q:
            lines.append("")
            lines.append(
                f"Calibrated `P(A > B)` quantiles: "
                f"p10={_fmt(q['p10'], 3)}, p25={_fmt(q['p25'], 3)}, p50={_fmt(q['p50'], 3)}, "
                f"p75={_fmt(q['p75'], 3)}, p90={_fmt(q['p90'], 3)}"
            )
        lines.append("")
        lines.append("### Calib by Bucket")
        lines.append("")
        lines.extend(_metrics_table(report["calib_calibrated"]["by_bucket"], "Bucket"))
        lines.append("")
        lines.append("### Calib by Subsource")
        lines.append("")
        lines.extend(_metrics_table(report["calib_calibrated"]["by_subsource"], "Subsource"))
        lines.append("")

    if "base_rollout" in report:
        lines.append("## Base-Rollout Non-Saturation Check")
        lines.append("")
        lines.append("| Subsource | N | Mean P | Std P | Mean |delta| | p10 | p25 | p50 | p75 | p90 | Sat% | Flip |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        groups = {"overall": report["base_rollout"]["overall"], **report["base_rollout"]["by_subsource"]}
        for name, g in groups.items():
            if not g or g.get("n", 0) == 0:
                continue
            q = g["quantiles"]
            lines.append(
                f"| {name} | {g['n']} | {_fmt(g['mean_p'], 3)} | {_fmt(g['std_p'], 3)} | "
                f"{_fmt(g['mean_abs_delta'], 3)} | {_fmt(q['p10'], 3)} | {_fmt(q['p25'], 3)} | "
                f"{_fmt(q['p50'], 3)} | {_fmt(q['p75'], 3)} | {_fmt(q['p90'], 3)} | "
                f"{g['frac_saturated'] * 100:.1f}% | {_fmt(g['flip_rate'], 3)} |"
            )
        lines.append("")

    if "parity" in report:
        p = report["parity"]
        lines.append("## GGUF vs PyTorch Parity Check")
        lines.append("")
        lines.append(f"- **Pairs compared:** {p.get('n', 0)}")
        lines.append(f"- **Pearson r:** `{_fmt(p.get('pearson_r'), 4)}`")
        lines.append(f"- **MAE (`delta_ab`):** `{_fmt(p.get('mae'), 4)}`")
        lines.append(f"- **Max |diff|:** `{_fmt(p.get('max_abs_diff'), 4)}`")
        lines.append(f"- **Sign agreement:** `{_fmt(p.get('sign_agreement'), 4)}`")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def run_calibration(
    *,
    backend: str,
    output_dir: Path | str,
    format_messages: MessageFormatter,
    val_path: Path | str | None = None,
    calib_path: Path | str | None = None,
    base_rollout_path: Path | str | None = None,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    openai_model: str = DEFAULT_OPENAI_MODEL,
    api_key: str | None = None,
    concurrency: int = 4,
    base_model: str = DEFAULT_BASE_MODEL,
    lora_path: Path | str | None = None,
    max_seq_length: int = 4096,
    batch_size: int = 4,
    fixed_temperature: float | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run full calibration suite across val, calib, and base_rollout splits."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = LogprobCache(out / f"{backend}_logprob_cache.jsonl")

    local_scorer: LocalJudgeScorer | None = None
    if backend == "local":
        local_scorer = LocalJudgeScorer(
            format_messages=format_messages,
            base_model=base_model,
            lora_path=lora_path,
            max_seq_length=max_seq_length,
        )
    elif backend != "openai":
        raise ValueError(f"Unsupported backend: {backend!r} (expected 'openai' or 'local')")

    def _score(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if backend == "openai":
            return score_pairs_openai(
                pairs,
                format_messages=format_messages,
                base_url=base_url,
                model=openai_model,
                concurrency=concurrency,
                cache=cache,
                api_key=api_key,
            )
        assert local_scorer is not None
        return local_scorer.score_pairs(pairs, batch_size=batch_size, cache=cache)

    report: dict[str, Any] = {
        "meta": {
            "backend": backend,
            "model": openai_model if backend == "openai" else base_model,
            "lora_path": str(lora_path) if lora_path else None,
            "base_url": base_url if backend == "openai" else None,
        },
        "temperature": 1.0,
    }
    temperature = float(fixed_temperature) if fixed_temperature is not None else 1.0

    if val_path is not None and Path(val_path).exists():
        val_scored = _score(load_pairs_jsonl(val_path, limit=limit))
        if fixed_temperature is None:
            temperature = fit_temperature([r["delta_ab"] for r in val_scored])
        report["temperature"] = temperature
        report["val_uncalibrated"] = summarize_split(val_scored, temperature=1.0)
        report["val_calibrated"] = summarize_split(val_scored, temperature=temperature)
        write_jsonl(out / "scores" / "val_scores.jsonl", apply_temperature(val_scored, temperature))

    if calib_path is not None and Path(calib_path).exists():
        calib_scored = _score(load_pairs_jsonl(calib_path, limit=limit))
        report["calib_uncalibrated"] = summarize_split(calib_scored, temperature=1.0)
        report["calib_calibrated"] = summarize_split(calib_scored, temperature=temperature)
        write_jsonl(out / "scores" / "calib_scores.jsonl", apply_temperature(calib_scored, temperature))

    if base_rollout_path is not None and Path(base_rollout_path).exists():
        rollout_scored = _score(load_pairs_jsonl(base_rollout_path, limit=limit))
        report["base_rollout"] = compute_rollout_stats(rollout_scored, temperature=temperature)
        write_jsonl(out / "scores" / "base_rollout_scores.jsonl", apply_temperature(rollout_scored, temperature))

    (out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(render_calibration_readme(report), encoding="utf-8")
    return report


def run_parity_check(
    *,
    pairs_path: Path | str,
    output_dir: Path | str,
    format_messages: MessageFormatter,
    base_model: str = DEFAULT_BASE_MODEL,
    lora_path: Path | str | None = None,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    openai_model: str = DEFAULT_OPENAI_MODEL,
    api_key: str | None = None,
    n_pairs: int = 20,
    max_seq_length: int = 4096,
    batch_size: int = 4,
    concurrency: int = 4,
) -> dict[str, Any]:
    """Compare `delta_ab` on `n_pairs` between local PyTorch PEFT and remote/GGUF OpenAI serving."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs_jsonl(pairs_path, limit=n_pairs)

    local_cache = LogprobCache(out / "parity_local_cache.jsonl")
    openai_cache = LogprobCache(out / "parity_openai_cache.jsonl")

    scorer = LocalJudgeScorer(
        format_messages=format_messages,
        base_model=base_model,
        lora_path=lora_path,
        max_seq_length=max_seq_length,
    )
    local_scores = scorer.score_pairs(pairs, batch_size=batch_size, cache=local_cache)
    openai_scores = score_pairs_openai(
        pairs,
        format_messages=format_messages,
        base_url=base_url,
        model=openai_model,
        concurrency=concurrency,
        cache=openai_cache,
        api_key=api_key,
    )

    parity = compute_parity(local_scores, openai_scores)
    report = {
        "meta": {
            "backend": "parity",
            "model": f"{base_model} vs {openai_model}",
            "lora_path": str(lora_path) if lora_path else None,
            "base_url": base_url,
        },
        "temperature": 1.0,
        "parity": parity,
    }
    (out / "parity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(render_calibration_readme(report), encoding="utf-8")
    return report

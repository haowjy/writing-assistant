"""Leakage-free contrastive grounding dataset builder & subtle counterfactual generator.

Builds `train_pairs.jsonl`, `val_pairs.jsonl`, `eval_pairs.jsonl`, `manifest.json`,
and `README.md` under `/data/jimyao/research/writing-assistant/lane2-grounding/`
from read-only local caches + `silica-sapiens/longform-continuity-bench-v0` +
resumable `qwen3-32b` counterfactual corruptions on `http://minibox:8400/v1`.
"""

from __future__ import annotations

import collections
import concurrent.futures
import difflib
import hashlib
import html
import json
import random
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow.parquet as pq

DEFAULT_CP_ROOT = Path("/data/jimyao/research/writing-assistant/creative-priming/v0")
DEFAULT_CACHE_DIR = DEFAULT_CP_ROOT / "judge/cache"
DEFAULT_DATA_V2_DIR = DEFAULT_CP_ROOT / "judge/data-v2"
DEFAULT_LOCAL_CACHE_DIR = Path("/data/jimyao/research/writing-assistant/lane2-grounding/cache")
DEFAULT_DEV41_EVAL_PATH = Path(
    "/data/jimyao/research/writing-assistant/blog-data/explorer-src/eval_dev41.jsonl"
)
DEFAULT_DEV41_RUNS_DIR = Path("/data/jimyao/research/writing-assistant/blog-data/dev41-final-v2")
DEFAULT_OUTPUT_DIR = Path("/data/jimyao/research/writing-assistant/lane2-grounding/data-v1")
DEFAULT_BUNDLE_MAX_RR = 1200
DEFAULT_BUNDLE_MAX_MS = 800

LONGFORM_CONTINUITY_URL = (
    "https://huggingface.co/datasets/silica-sapiens/longform-continuity-bench-v0/"
    "resolve/main/data/test.jsonl"
)

CF_BUCKET_PILLARS: dict[str, str] = {
    "cf_knowledge_leak": "kb_tom_knowledge",
    "cf_causal_asspull": "causal_setup_payoff",
    "cf_plot_puppet": "behavioral_friction",
    "cf_therapy_speak": "behavioral_subtext",
    "cf_umwelt_violation": "behavioral_umwelt",
}

FULL_QUOTAS: dict[str, tuple[int, int, int]] = {
    # bucket: (train, val, eval)
    "flawed_fictions_short": (120, 30, 57),
    "flawed_fictions_long": (40, 15, 45),
    "longform_continuity_v0": (0, 0, 48),
    "chapterbreak_ao3": (160, 30, 40),
    "cf_knowledge_leak": (180, 30, 50),
    "cf_causal_asspull": (180, 30, 50),
    "cf_plot_puppet": (180, 30, 50),
    "cf_therapy_speak": (180, 30, 50),
    "cf_umwelt_violation": (140, 25, 40),
    "dev41_transfer": (0, 0, 30),
    "clean_human_fp": (0, 20, 40),
}

SMOKE_QUOTAS: dict[str, tuple[int, int, int]] = {
    "flawed_fictions_short": (4, 2, 3),
    "flawed_fictions_long": (2, 1, 2),
    "longform_continuity_v0": (0, 0, 6),
    "chapterbreak_ao3": (4, 2, 2),
    "cf_knowledge_leak": (1, 0, 1),
    "cf_causal_asspull": (1, 0, 1),
    "cf_plot_puppet": (1, 0, 1),
    "cf_therapy_speak": (1, 0, 1),
    "cf_umwelt_violation": (1, 0, 1),
    "dev41_transfer": (0, 0, 4),
    "clean_human_fp": (0, 2, 4),
}


# ---------------------------------------------------------------------------
# Text helpers & surface features
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_RE = re.compile(r"[.!?]+(?:\s|$)")
_QUOTE_RE = re.compile(r'"[^"\n]{1,600}"|\u201c[^\u201d\n]{1,600}\u201d')
_WS_RE = re.compile(r"\s+")

_NONHUMAN_RE = re.compile(
    r"\b(wolf|wolves|hound|hounds|dog|dogs|cat|cats|raven|crow|hawk|eagle|owl|fox|"
    r"bear|stag|deer|horse|mare|stallion|dragon|drake|wyvern|serpent|snake|spider|"
    r"octopus|squid|whale|shark|rat|mouse|boar|lion|tiger|panther|griffin|phoenix|"
    r"goblin|orc|troll|ogre|demon|imp|fae|faerie|slime|golem|creature|beast|monster|"
    r"alien|xeno|insectoid|hive|swarm|pack|flock|claws|fangs|snout|muzzle|wings|tail|"
    r"scales|feathers|antlers|tentacles|mandibles)\b",
    re.IGNORECASE,
)


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text or ""))


def dialogue_ratio(text: str) -> float:
    total = word_count(text)
    if total == 0:
        return 0.0
    quoted = sum(word_count(m.group(0)) for m in _QUOTE_RE.finditer(text or ""))
    return min(1.0, quoted / total)


def sequence_similarity(text_a: str, text_b: str) -> float:
    toks_a = _WORD_RE.findall((text_a or "").lower())
    toks_b = _WORD_RE.findall((text_b or "").lower())
    if not toks_a and not toks_b:
        return 1.0
    if not toks_a or not toks_b:
        return 0.0
    return difflib.SequenceMatcher(None, toks_a, toks_b, autojunk=False).ratio()


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip().lower())


def sha256_short(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def text_prefix_hash(text: str, prefix_chars: int = 120) -> str:
    norm = normalize_text(text)
    if len(norm) < 40:
        return ""
    return sha256_short(norm[:prefix_chars], length=20)


def has_nonhuman_actor(text: str) -> bool:
    """Heuristic check for scenes with a genuine animal, creature, or non-human actor."""
    matches = _NONHUMAN_RE.findall(text or "")
    return len(matches) >= 3


def clean_html_story(raw: str) -> str:
    if not raw:
        return ""
    s = html.unescape(raw)
    s = re.sub(r"</?(?:p|div|br|li|ul|ol|h[1-6])\b[^>]*>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def truncate_words(text: str, max_words: int, *, from_end: bool = False) -> str:
    words = (text or "").split()
    if len(words) <= max_words:
        return (text or "").strip()
    if from_end:
        return " ".join(words[-max_words:])
    return " ".join(words[:max_words])


def extract_surface_features(text: str) -> np.ndarray:
    """7-dim surface feature vector for anti-shortcut audit."""
    s = text or ""
    char_len = float(len(s))
    words = _WORD_RE.findall(s)
    wc = float(len(words))
    sents = max(1.0, float(len(_SENT_RE.findall(s))))
    dlg = dialogue_ratio(s)
    excl_rate = s.count("!") / max(1.0, wc)
    quest_rate = s.count("?") / max(1.0, wc)
    avg_wlen = (sum(len(w) for w in words) / wc) if wc > 0 else 0.0
    return np.array(
        [char_len, wc, sents, dlg, excl_rate, quest_rate, avg_wlen],
        dtype=np.float64,
    )


def _fit_predict_logreg_l2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    l2: float = 1.0,
    max_iter: int = 200,
) -> np.ndarray:
    """Pure-numpy L2-regularized logistic regression (IRLS / Newton-Raphson)."""
    n, d = x_train.shape
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    xtr = np.hstack([np.ones((n, 1)), (x_train - mean) / std])
    xte = np.hstack([np.ones((x_test.shape[0], 1)), (x_test - mean) / std])

    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[0, 0] = 1e-6  # Do not shrink intercept

    for _ in range(max_iter):
        z = np.clip(xtr @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = xtr.T @ (p - y_train) + reg @ w
        weights = np.clip(p * (1.0 - p), 1e-6, 0.25)
        hess = (xtr.T * weights) @ xtr + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        w -= step
        if float(np.linalg.norm(step)) < 1e-6:
            break

    probs = 1.0 / (1.0 + np.exp(-np.clip(xte @ w, -30.0, 30.0)))
    return (probs >= 0.5).astype(np.int64)


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    tpr = float((y_pred[pos] == 1).mean()) if pos.any() else 0.5
    tnr = float((y_pred[neg] == 0).mean()) if neg.any() else 0.5
    return 0.5 * (tpr + tnr)


def _cv_surface_audit_subset(
    pairs: list[dict[str, Any]],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    n = len(pairs)
    if n < 4:
        return {"n_pairs": n, "n_folds": 0, "balanced_accuracy": None}

    rng = random.Random(seed)
    feats: list[np.ndarray] = []
    labels: list[int] = []
    for p in pairs:
        f_ch = extract_surface_features(p["chosen"])
        f_rj = extract_surface_features(p["rejected"])
        if rng.random() < 0.5:
            feats.append(f_ch - f_rj)
            labels.append(1)
        else:
            feats.append(f_rj - f_ch)
            labels.append(0)

    x = np.vstack(feats)
    y = np.array(labels, dtype=np.int64)
    # Ensure both classes exist
    if (y == 1).sum() < 2 or (y == 0).sum() < 2:
        y = np.array([i % 2 for i in range(n)], dtype=np.int64)
        for i in range(n):
            f_ch = extract_surface_features(pairs[i]["chosen"])
            f_rj = extract_surface_features(pairs[i]["rejected"])
            x[i] = (f_ch - f_rj) if y[i] == 1 else (f_rj - f_ch)

    k = min(n_splits, n // 2)
    idxs = list(range(n))
    rng.shuffle(idxs)
    folds = [idxs[i::k] for i in range(k)]

    preds = np.zeros(n, dtype=np.int64)
    for fi in range(k):
        test_idx = folds[fi]
        train_idx = [idx for fj, f in enumerate(folds) if fj != fi for idx in f]
        preds[test_idx] = _fit_predict_logreg_l2(x[train_idx], y[train_idx], x[test_idx])

    return {
        "n_pairs": n,
        "n_folds": k,
        "balanced_accuracy": round(_balanced_accuracy(y, preds), 4),
    }


def run_surface_shortcut_audit(
    pairs: list[dict[str, Any]],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 5-fold CV logistic regression on surface features overall and per CF bucket."""
    by_bucket: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    cf_all: list[dict[str, Any]] = []
    for p in pairs:
        b = p.get("bucket", "unknown")
        by_bucket[b].append(p)
        if b.startswith("cf_"):
            cf_all.append(p)

    per_bucket = {
        b: _cv_surface_audit_subset(rows, n_splits=n_splits, seed=seed)
        for b, rows in sorted(by_bucket.items())
        if b.startswith("cf_")
    }
    return {
        "cf_overall": _cv_surface_audit_subset(cf_all, n_splits=n_splits, seed=seed),
        "per_bucket": per_bucket,
    }


# ---------------------------------------------------------------------------
# Zero-leakage exclusion index & verification
# ---------------------------------------------------------------------------


def run_split_surface_shortcut_audit(train_pairs, val_pairs, eval_pairs, seed=42):
    def cf(rows):
        return [p for p in rows if p["bucket"].startswith("cf_")]

    def orientations(rows):
        x = np.vstack([extract_surface_features(p["chosen"]) - extract_surface_features(p["rejected"])
                       for p in rows])
        return np.vstack((x, -x)), np.repeat([1, 0], len(rows))

    train, val, test = map(cf, (train_pairs, val_pairs, eval_pairs))
    audit = run_surface_shortcut_audit(test, seed=seed)
    eval_cv = audit["cf_overall"]["balanced_accuracy"]
    frozen = passed = None
    if min(len(train), len(test)) >= 4:
        x, y = orientations(train)
        xt, yt = orientations(test)
        frozen = round(_balanced_accuracy(yt, _fit_predict_logreg_l2(x, y, xt)), 4)
        passed = eval_cv <= 0.55 and frozen <= 0.55
    return {
        "train_cf_cv": _cv_surface_audit_subset(train, seed=seed)["balanced_accuracy"],
        "val_cf_cv": _cv_surface_audit_subset(val, seed=seed)["balanced_accuracy"],
        "eval_cf_cv": eval_cv,
        "eval_per_bucket": audit["per_bucket"],
        "train_to_eval_cf": frozen,
        "heldout_cf_gate_passed": passed,
    }


def atomic_group_ids(group_id: str) -> set[str]:
    """Split composite group IDs (e.g. `ff:a__ff:b`) into atomic IDs."""
    raw = (group_id or "").strip()
    if not raw:
        return set()
    parts = {p.strip() for p in raw.split("__") if p.strip()}
    parts.add(raw)
    return parts


@dataclass
class GroundingExclusionIndex:
    excluded_group_ids: set[str] = field(default_factory=set)
    excluded_text_hashes: set[str] = field(default_factory=set)
    excluded_prompts: set[str] = field(default_factory=set)
    excluded_prompt_prefixes: set[str] = field(default_factory=set)
    excluded_source_ids: set[str] = field(default_factory=set)
    excluded_litbench_ids: set[str] = field(default_factory=set)

    def is_group_excluded(self, group_id: str) -> bool:
        for gid in atomic_group_ids(group_id):
            if gid in self.excluded_group_ids or gid in self.excluded_source_ids:
                return True
        return False

    def is_text_excluded(self, text: str) -> bool:
        if not text:
            return False
        th = text_prefix_hash(text)
        if th and th in self.excluded_text_hashes:
            return True
        norm = normalize_text(text)
        if norm in self.excluded_prompts:
            return True
        return len(norm) >= 48 and norm[:64] in self.excluded_prompt_prefixes


def load_grounding_exclusions(
    cp_root: Path = DEFAULT_CP_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    data_v2_dir: Path = DEFAULT_DATA_V2_DIR,
) -> GroundingExclusionIndex:
    """Load held-out IDs & text prefix hashes from m6, LitBench-Test, and data-v2 val/calib."""
    idx = GroundingExclusionIndex()

    # 1. m6 loop-dev, audit-dev, test
    for rel in ("surface/loop/rows.jsonl", "surface/audit/rows.jsonl"):
        p = cp_root / rel
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("split") not in ("loop-dev", "audit-dev", "test"):
                    continue
                sid = str(r.get("source_id") or "").strip()
                if sid:
                    idx.excluded_source_ids.add(sid)
                    idx.excluded_group_ids.update(atomic_group_ids(sid))
                meta = r.get("meta") or {}
                for field_name in ("text", "prompt"):
                    txt = meta.get(field_name)
                    if isinstance(txt, str) and txt.strip():
                        norm = normalize_text(txt)
                        if norm:
                            idx.excluded_prompts.add(norm)
                            if len(norm) >= 48:
                                idx.excluded_prompt_prefixes.add(norm[:64])
                        th = text_prefix_hash(txt)
                        if th:
                            idx.excluded_text_hashes.add(th)

    # 2. LitBench-Test
    lbt_path = cache_dir / "litbench_test/data/train-00000-of-00001.parquet"
    if lbt_path.exists():
        tbl = pq.read_table(lbt_path)
        for col in ("chosen_comment_id", "rejected_comment_id"):
            if col in tbl.column_names:
                for val in tbl[col].to_pylist():
                    if val:
                        idx.excluded_litbench_ids.add(str(val))

    # 3. data-v2 val_pairs.jsonl and calib_pairs.jsonl
    for fname in ("val_pairs.jsonl", "calib_pairs.jsonl"):
        p = data_v2_dir / fname
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                gid = str(r.get("group_id") or "").strip()
                if gid:
                    idx.excluded_group_ids.update(atomic_group_ids(gid))
                for key in ("context", "chosen", "rejected"):
                    txt = r.get(key)
                    if isinstance(txt, str) and len(txt) >= 40:
                        th = text_prefix_hash(txt)
                        if th:
                            idx.excluded_text_hashes.add(th)

    return idx


def _collect_split_keys(rows: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
    gids: set[str] = set()
    thashes: set[str] = set()
    for r in rows:
        gids.update(atomic_group_ids(str(r.get("group_id") or "")))
        for k in ("chosen", "rejected"):
            th = text_prefix_hash(str(r.get(k) or ""))
            if th:
                thashes.add(th)
    return gids, thashes


def _content_shingles(text: str, k: int = 20) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    return {" ".join(words[i:i+k]) for i in range(len(words) - k + 1)}


_PAIR_FIELDS = ("context", "chosen", "rejected")


def _record_shingles(row, fields=_PAIR_FIELDS):
    return set().union(*(_content_shingles(row.get(k) or "") for k in fields))


def _cluster_shingles(records, group_key, fields, threshold):
    # A later variant can bridge two earlier clusters.
    parent = list(range(len(records)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    index = collections.defaultdict(list)
    for i, rec in enumerate(records):
        shared = collections.Counter()
        for key in _record_shingles(rec, fields):
            shared.update(index[key])
            index[key].append(i)
        for j, count in shared.items():
            if count >= threshold:
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)
    del index
    # Keep every source ID visible to the exclusion index.
    members = collections.defaultdict(set)
    for i, rec in enumerate(records):
        members[root(i)].add(rec[group_key])
    for i, rec in enumerate(records):
        rec[group_key] = "__".join(sorted(members[root(i)]))


def _shingle_overlaps(left, right):
    index = collections.defaultdict(list)
    for i, row in enumerate(right):
        for key in _record_shingles(row):
            index[key].append(i)
    count = 0
    for row in left:
        shared = collections.Counter(i for key in _record_shingles(row) for i in index.get(key, ()))
        count += sum(n >= 10 for n in shared.values())
    return count


def verify_zero_leakage(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    exclusions: GroundingExclusionIndex,
) -> dict[str, Any]:
    """Assert strict disjointness across train/val/eval and exclusion sets."""
    tr_g, tr_t = _collect_split_keys(train_rows)
    va_g, va_t = _collect_split_keys(val_rows)
    ev_g, ev_t = _collect_split_keys(eval_rows)

    duplicate_counts = {
        "train_val_shingles": _shingle_overlaps(train_rows, val_rows),
        "train_eval_shingles": _shingle_overlaps(train_rows, eval_rows),
        "val_eval_shingles": _shingle_overlaps(val_rows, eval_rows),
    }
    if any(duplicate_counts.values()):
        raise RuntimeError(f"Cross-split story duplication (>=10 shared shingles): {duplicate_counts}")

    overlaps = {
        "train_val_groups": sorted(tr_g & va_g),
        "train_eval_groups": sorted(tr_g & ev_g),
        "val_eval_groups": sorted(va_g & ev_g),
        "train_val_texts": sorted(tr_t & va_t),
        "train_eval_texts": sorted(tr_t & ev_t),
        "val_eval_texts": sorted(va_t & ev_t),
        "train_excluded_groups": sorted(tr_g & (exclusions.excluded_group_ids | exclusions.excluded_source_ids)),
        "val_excluded_groups": sorted(va_g & (exclusions.excluded_group_ids | exclusions.excluded_source_ids)),
        "train_excluded_texts": sorted(tr_t & exclusions.excluded_text_hashes),
        "val_excluded_texts": sorted(va_t & exclusions.excluded_text_hashes),
    }

    violations = {k: v[:5] for k, v in overlaps.items() if v}
    if violations:
        raise ValueError(f"Zero-leakage assertion failed: {json.dumps(violations)}")

    return {
        "passed": True,
        **duplicate_counts,
        "train_groups": len(tr_g),
        "val_groups": len(va_g),
        "eval_groups": len(ev_g),
        "excluded_group_count": len(exclusions.excluded_group_ids),
        "excluded_text_hash_count": len(exclusions.excluded_text_hashes),
        "excluded_prompt_count": len(exclusions.excluded_prompts),
        "excluded_litbench_count": len(exclusions.excluded_litbench_ids),
    }


# ---------------------------------------------------------------------------
# Canonical pair record constructor
# ---------------------------------------------------------------------------


_FLAWED_DASHES_RE = re.compile(r"\s*-{4,}\s*$")
_QUOTE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
)


def normalize_grounding_text(text: str, *, strip_flawed_dashes: bool = False) -> str:
    """Normalize curly quotes/apostrophes and optional FlawedFictions trailing dashes."""
    out = (text or "").translate(_QUOTE_TRANSLATION)
    if strip_flawed_dashes:
        out = "\n".join(_FLAWED_DASHES_RE.sub("", line) for line in out.splitlines())
    return out.strip()


def make_pair_record(
    *,
    pair_id: str,
    group_id: str,
    bucket: str,
    pillar: str,
    source: str,
    context: str,
    chosen: str,
    rejected: str,
    has_nonhuman: bool = False,
    corrupted_span: str = "",
    contradicted_span: str = "",
    failure_explanation: str = "",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    strip_dashes = bucket.startswith("flawed_fictions")
    context = normalize_grounding_text(context, strip_flawed_dashes=strip_dashes)
    chosen = normalize_grounding_text(chosen, strip_flawed_dashes=strip_dashes)
    rejected = normalize_grounding_text(rejected, strip_flawed_dashes=strip_dashes)
    cw = max(1, word_count(chosen))
    rw = word_count(rejected)
    meta: dict[str, Any] = {
        "has_nonhuman": bool(has_nonhuman),
        "corrupted_span": corrupted_span.strip(),
        "contradicted_span": contradicted_span.strip(),
        "failure_explanation": failure_explanation.strip(),
        "length_ratio": round(rw / cw, 4),
        "dialogue_ratio_chosen": round(dialogue_ratio(chosen), 4),
        "dialogue_ratio_rejected": round(dialogue_ratio(rejected), 4),
    }
    if extra_meta:
        meta.update(extra_meta)
    return {
        "pair_id": pair_id,
        "group_id": group_id,
        "bucket": bucket,
        "pillar": pillar,
        "source": source,
        "context": context,
        "chosen": chosen,
        "rejected": rejected,
        "meta": meta,
    }


def _assign_by_quotas(
    items: list[dict[str, Any]],
    quotas: tuple[int, int, int],
    exclusions: GroundingExclusionIndex,
    rng: random.Random,
    *,
    shuffle: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Assign group-disjoint items into eval/val/train (eval-first) respecting exclusions."""
    q_tr, q_va, q_ev = quotas
    ordered = [item.copy() for item in items]
    _cluster_shingles(ordered, "group_id", _PAIR_FIELDS, 10)
    if shuffle:
        rng.shuffle(ordered)

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "eval": []}
    used_groups: set[str] = set()
    used_texts: set[str] = set()

    def _can_use(item: dict[str, Any]) -> bool:
        gids = atomic_group_ids(item["group_id"])
        if gids & used_groups:
            return False
        th_c = text_prefix_hash(item["chosen"])
        th_r = text_prefix_hash(item["rejected"])
        return not (th_c and th_c in used_texts or th_r and th_r in used_texts)

    def _mark(item: dict[str, Any]) -> None:
        used_groups.update(atomic_group_ids(item["group_id"]))
        for k in ("chosen", "rejected"):
            th = text_prefix_hash(item[k])
            if th:
                used_texts.add(th)

    # First place excluded items strictly into eval (never train/val)
    clean_pool: list[dict[str, Any]] = []
    for item in ordered:
        excluded = (
            exclusions.is_group_excluded(item["group_id"])
            or exclusions.is_text_excluded(item["chosen"])
            or exclusions.is_text_excluded(item["rejected"])
        )
        if excluded:
            if len(out["eval"]) < q_ev and _can_use(item):
                out["eval"].append(item)
                _mark(item)
        else:
            clean_pool.append(item)

    # Allocate eval first, then val, then train so held-out eval is never starved
    for split_name, target in (("eval", q_ev), ("val", q_va), ("train", q_tr)):
        for item in clean_pool:
            if len(out[split_name]) >= target:
                break
            if not _can_use(item):
                continue
            out[split_name].append(item)
            _mark(item)

    return out


# ---------------------------------------------------------------------------
# Natural & held-out dataset loaders
# ---------------------------------------------------------------------------


def _load_flawed_fictions_file(
    parquet_path: Path,
    *,
    bucket: str,
    max_words: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    tbl = pq.read_table(parquet_path)
    stories = tbl["story"].to_pylist()
    errs = tbl["cont_error"].to_pylist()
    expls = tbl["cont_error_expl"].to_pylist()
    err_lines = tbl["cont_error_lines"].to_pylist()
    contra_lines = tbl["contradicted_lines"].to_pylist()
    eids = tbl["example_id"].to_pylist()

    cleans: list[dict[str, Any]] = []
    flaws: list[dict[str, Any]] = []
    for story, err, expl, el, cl, eid in zip(stories, errs, expls, err_lines, contra_lines, eids):
        txt = clean_html_story(story or "")
        wc = word_count(txt)
        if wc < 100 or wc > max_words:
            continue
        rec = {
            "gid": f"ff:{eid}",
            "text": txt,
            "wc": wc,
            "prefix": normalize_text(txt)[:60],
            "expl": clean_html_story(str(expl or "")) if str(expl or "") != "NA" else "",
            "err_lines": clean_html_story(str(el or "")) if str(el or "") != "NA" else "",
            "contra_lines": clean_html_story(str(cl or "")) if str(cl or "") != "NA" else "",
        }
        if str(err).startswith("0"):
            cleans.append(rec)
        elif str(err).startswith("1"):
            flaws.append(rec)

    _cluster_shingles(cleans + flaws, "gid", ("text",), 5)

    # Match exact twins (same base story opening) first, then word-count matched pairs
    clean_by_prefix: dict[str, list[int]] = collections.defaultdict(list)
    for i, c in enumerate(cleans):
        clean_by_prefix[c["prefix"]].append(i)

    used_clean: set[int] = set()
    pairs: list[dict[str, Any]] = []
    unmatched_flaws: list[dict[str, Any]] = []

    for fl in flaws:
        twin_idx = next((i for i in clean_by_prefix.get(fl["prefix"], []) if i not in used_clean), None)
        if twin_idx is not None:
            used_clean.add(twin_idx)
            cl = cleans[twin_idx]
            pairs.append(
                make_pair_record(
                    pair_id=f"{bucket}_{len(pairs):04d}",
                    group_id="__".join(sorted({cl["gid"], fl["gid"]})),
                    bucket=bucket,
                    pillar="established_facts_causal",
                    source="kahuja/flawed-fictions",
                    context="",
                    chosen=cl["text"],
                    rejected=fl["text"],
                    has_nonhuman=has_nonhuman_actor(cl["text"]) or has_nonhuman_actor(fl["text"]),
                    corrupted_span=fl["err_lines"],
                    contradicted_span=fl["contra_lines"],
                    failure_explanation=fl["expl"],
                    extra_meta={"exact_twin": True},
                )
            )
        else:
            unmatched_flaws.append(fl)

    rng.shuffle(unmatched_flaws)
    for fl in unmatched_flaws:
        best_i: int | None = None
        best_ld = 1e9
        for i, cl in enumerate(cleans):
            if i in used_clean:
                continue
            ld = abs(cl["wc"] - fl["wc"]) / max(cl["wc"], fl["wc"])
            if ld <= 0.30 and ld < best_ld:
                best_ld = ld
                best_i = i
                if ld < 0.04:
                    break
        if best_i is None:
            continue
        used_clean.add(best_i)
        cl = cleans[best_i]
        pairs.append(
            make_pair_record(
                pair_id=f"{bucket}_{len(pairs):04d}",
                group_id="__".join(sorted({cl["gid"], fl["gid"]})),
                bucket=bucket,
                pillar="established_facts_causal",
                source="kahuja/flawed-fictions",
                context="",
                chosen=cl["text"],
                rejected=fl["text"],
                has_nonhuman=has_nonhuman_actor(cl["text"]) or has_nonhuman_actor(fl["text"]),
                corrupted_span=fl["err_lines"],
                contradicted_span=fl["contra_lines"],
                failure_explanation=fl["expl"],
                extra_meta={"exact_twin": False},
            )
        )
    return pairs


def load_flawed_fictions(
    cache_dir: Path,
    exclusions: GroundingExclusionIndex,
    *,
    short_quotas: tuple[int, int, int],
    long_quotas: tuple[int, int, int],
    rng: random.Random,
) -> dict[str, list[dict[str, Any]]]:
    short_path = cache_dir / "flawed_fictions/data/flawed_fictions-00000-of-00001.parquet"
    long_path = cache_dir / "flawed_fictions/data/flawed_fictions_long-00000-of-00001.parquet"
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "eval": []}

    if short_path.exists():
        short_pairs = _load_flawed_fictions_file(
            short_path, bucket="flawed_fictions_short", max_words=2200, rng=rng
        )
        split_short = _assign_by_quotas(short_pairs, short_quotas, exclusions, rng)
        for sp in ("train", "val", "eval"):
            out[sp].extend(split_short[sp])

    if long_path.exists():
        long_pairs = _load_flawed_fictions_file(
            long_path, bucket="flawed_fictions_long", max_words=5500, rng=rng
        )
        split_long = _assign_by_quotas(long_pairs, long_quotas, exclusions, rng)
        for sp in ("train", "val", "eval"):
            out[sp].extend(split_long[sp])

    return out


def load_longform_continuity_v0(
    local_cache_dir: Path = DEFAULT_LOCAL_CACHE_DIR,
    *,
    quota: int = 48,
) -> list[dict[str, Any]]:
    """Download & load `silica-sapiens/longform-continuity-bench-v0` (100% held-out eval)."""
    dest = local_cache_dir / "longform_continuity_v0/test.jsonl"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(LONGFORM_CONTINUITY_URL, follow_redirects=True, timeout=60.0)
        resp.raise_for_status()
        dest.write_bytes(resp.content)

    by_pair: dict[str, dict[str, Any]] = {}
    with dest.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = str(r["pair_id"])
            entry = by_pair.setdefault(pid, {})
            if r.get("has_contradiction"):
                entry["rejected"] = r
            else:
                entry["chosen"] = r

    out: list[dict[str, Any]] = []
    for pid in sorted(by_pair):
        entry = by_pair[pid]
        if "chosen" not in entry or "rejected" not in entry:
            continue
        ch = entry["chosen"]
        rj = entry["rejected"]
        ctx_chapters = rj.get("context_chapters") or ch.get("context_chapters") or []
        ctx = "\n\n".join(str(c).strip() for c in ctx_chapters if str(c).strip())
        out.append(
            make_pair_record(
                pair_id=f"lcb_v0_{pid}",
                group_id=f"lcb_v0:{pid}",
                bucket="longform_continuity_v0",
                pillar="established_facts_kb",
                source="silica-sapiens/longform-continuity-bench-v0",
                context=ctx,
                chosen=str(ch["target_passage"]),
                rejected=str(rj["target_passage"]),
                has_nonhuman=has_nonhuman_actor(ctx) or has_nonhuman_actor(str(rj["target_passage"])),
                corrupted_span=str(rj.get("contradiction_type") or ""),
                contradicted_span=str(rj.get("evidence_span") or ""),
                failure_explanation=str(rj.get("explanation") or ""),
                extra_meta={
                    "language": str(rj.get("language") or "en"),
                    "category": str(rj.get("category") or ""),
                    "contradiction_type": str(rj.get("contradiction_type") or ""),
                },
            )
        )
        if len(out) >= quota:
            break
    return out


def load_chapterbreak_ao3(
    cache_dir: Path,
    exclusions: GroundingExclusionIndex,
    *,
    quotas: tuple[int, int, int],
    rng: random.Random,
) -> dict[str, list[dict[str, Any]]]:
    cb_path = cache_dir / "chapterbreak/chapterbreak_ctx_2048.json"
    if not cb_path.exists():
        return {"train": [], "val": [], "eval": []}

    raw = json.loads(cb_path.read_text(encoding="utf-8"))
    ao3 = raw.get("ao3") or {}
    candidates: list[dict[str, Any]] = []

    for work_id, items in ao3.items():
        if not isinstance(items, list) or not items:
            continue
        # Pick one clean chapter transition per work_id for strict work-level grouping
        chosen_item = items[0]
        ctx = str(chosen_item.get("ctx") or "").strip()
        pos = str(chosen_item.get("pos") or "").strip()
        negs = [str(n).strip() for n in (chosen_item.get("negs") or []) if str(n).strip()]
        if not ctx or not pos or not negs:
            continue
        pos_wc = word_count(pos)
        if pos_wc < 80 or pos_wc > 1500:
            continue
        # Pick hard negative closest in word count to pos
        best_neg = min(negs, key=lambda n: abs(word_count(n) - pos_wc))
        candidates.append(
            make_pair_record(
                pair_id=f"cb_ao3_{work_id}",
                group_id=f"cb_ao3:{work_id}",
                bucket="chapterbreak_ao3",
                pillar="causal_narrative_continuity",
                source="simsun131/chapterbreak",
                context=truncate_words(ctx, 2200, from_end=True),
                chosen=pos,
                rejected=best_neg,
                has_nonhuman=has_nonhuman_actor(pos) or has_nonhuman_actor(best_neg),
                failure_explanation="Wrong in-work chapter continuation breaks narrative continuity.",
            )
        )

    return _assign_by_quotas(candidates, quotas, exclusions, rng)


def _format_dev41_output(row: dict[str, Any]) -> str:
    changed = row.get("changed_files") or {}
    parts: list[str] = []
    if isinstance(changed, dict) and changed:
        for path, content in sorted(changed.items()):
            if isinstance(content, str) and content.strip():
                parts.append(f"### File: {path}\n{truncate_words(content.strip(), 700)}")
    ans = str(row.get("final_answer") or "").strip()
    if ans and not parts:
        parts.append(truncate_words(ans, 700))
    return "\n\n".join(parts).strip()


def load_dev41_transfer(
    eval_dev41_path: Path = DEFAULT_DEV41_EVAL_PATH,
    runs_dir: Path = DEFAULT_DEV41_RUNS_DIR,
    *,
    quota: int = 30,
) -> list[dict[str, Any]]:
    """Load real-workspace dev41 model pairs (100% held-out transfer eval)."""
    if not eval_dev41_path.exists() or not runs_dir.exists():
        return []

    eval_map: dict[str, dict[str, Any]] = {}
    with eval_dev41_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            eval_map[str(r["situation_id"])] = r

    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for fn in ("dev41-glm-5.2-uncapped.jsonl", "dev41-glm-5.2.jsonl", "dev41-s2-ckpt5.jsonl"):
        p = runs_dir / fn
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                r["_run_file"] = fn
                by_task[str(r["task_id"])].append(r)

    out: list[dict[str, Any]] = []
    for tid in sorted(by_task):
        if tid not in eval_map:
            continue
        runs = by_task[tid]
        # Rank by (objective, total_reward)
        scored = [
            (float(r.get("objective") or 0.0), float(r.get("total_reward") or 0.0), _format_dev41_output(r), r)
            for r in runs
        ]
        scored = [s for s in scored if word_count(s[2]) >= 40]
        if len(scored) < 2:
            continue
        scored.sort(key=lambda s: (s[0], s[1]))
        low = scored[0]
        high = scored[-1]
        if high[1] - low[1] < 0.15:
            continue
        if normalize_text(high[2]) == normalize_text(low[2]):
            continue

        ws = eval_map[tid]
        ws_files = ws.get("files") or {}
        if isinstance(ws_files, str):
            try:
                ws_files = json.loads(ws_files)
            except json.JSONDecodeError:
                ws_files = {}
        ctx_parts = [f"Author request: {str(ws.get('prompt') or '').strip()}"]
        if isinstance(ws_files, dict):
            for fpath, ftxt in sorted(ws_files.items()):
                if isinstance(ftxt, str) and ftxt.strip():
                    ctx_parts.append(f"### {fpath}\n{truncate_words(ftxt.strip(), 450)}")
        ctx = truncate_words("\n\n".join(ctx_parts), 2400)

        out.append(
            make_pair_record(
                pair_id=f"dev41_{tid.replace('/', '_')}",
                group_id=f"dev41:{tid}",
                bucket="dev41_transfer",
                pillar="real_llm_grounding_transfer",
                source="blog-data/dev41-final-v2",
                context=ctx,
                chosen=high[2],
                rejected=low[2],
                has_nonhuman=has_nonhuman_actor(ctx),
                failure_explanation=(
                    f"Chosen ({high[3]['_run_file']}, obj={high[0]:.2f}, rew={high[1]:.2f}) "
                    f"vs Rejected ({low[3]['_run_file']}, obj={low[0]:.2f}, rew={low[1]:.2f})."
                ),
                extra_meta={
                    "kind": str(ws.get("kind") or ""),
                    "chosen_reward": high[1],
                    "rejected_reward": low[1],
                },
            )
        )
        if len(out) >= quota:
            break
    return out


# ---------------------------------------------------------------------------
# RoyalRoad & MovieSum window extractors (for CF generation + clean_human_fp)
# ---------------------------------------------------------------------------


@dataclass
class SceneWindow:
    group_id: str
    source: str
    context: str
    scene: str
    has_nonhuman: bool


def _parse_moviesum_scene(scene_xml: str) -> str:
    s = re.sub(r"<stage_direction>(.*?)</stage_direction>", r"\1\n", scene_xml, flags=re.DOTALL)
    s = re.sub(r"<scene_description>(.*?)</scene_description>", r"\1\n", s, flags=re.DOTALL)
    s = re.sub(r"<character>(.*?)</character>", r"\1: ", s, flags=re.DOTALL)
    s = re.sub(r"<dialogue>(.*?)</dialogue>", r'"\1"\n', s, flags=re.DOTALL)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _extract_moviesum_windows(
    cache_dir: Path,
    *,
    max_windows: int,
    rng: random.Random,
) -> list[SceneWindow]:
    ms_dir = cache_dir / "moviesum"
    if not ms_dir.exists():
        return []
    files = sorted(ms_dir.glob("*.jsonl"))
    windows: list[SceneWindow] = []
    seen_imdb: set[str] = set()

    for fp in files:
        with fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if len(windows) >= max_windows:
                    break
                if not line.strip():
                    continue
                r = json.loads(line)
                m_year = re.search(r"_(\d{4})$", str(r.get("movie_name") or ""))
                if not m_year or int(m_year.group(1)) < 1980:
                    continue
                imdb_id = str(r.get("imdb_id") or r.get("movie_name") or "").strip()
                if not imdb_id or imdb_id in seen_imdb:
                    continue
                raw_scenes = re.findall(r"<scene>(.*?)</scene>", str(r.get("script") or ""), re.DOTALL)
                if len(raw_scenes) < 6:
                    continue
                parsed = [_parse_moviesum_scene(sc) for sc in raw_scenes]
                parsed = [sc for sc in parsed if word_count(sc) >= 25]
                if len(parsed) < 5:
                    continue

                # Build prior context (1000-3500w) + next scene (350-900w)
                prior_chunks: list[str] = []
                prior_wc = 0
                idx = 0
                while idx < len(parsed) - 2 and prior_wc < 1400:
                    prior_chunks.append(parsed[idx])
                    prior_wc += word_count(parsed[idx])
                    idx += 1
                if prior_wc < 950:
                    continue

                scene_chunks: list[str] = []
                scene_wc = 0
                while idx < len(parsed) and scene_wc < 420:
                    scene_chunks.append(parsed[idx])
                    scene_wc += word_count(parsed[idx])
                    idx += 1
                if not (350 <= scene_wc <= 950):
                    continue

                ctx = truncate_words("\n\n".join(prior_chunks), 3200, from_end=True)
                scene = "\n\n".join(scene_chunks)
                seen_imdb.add(imdb_id)
                windows.append(
                    SceneWindow(
                        group_id=f"ms:{imdb_id}",
                        source="moviesum",
                        context=ctx,
                        scene=scene,
                        has_nonhuman=has_nonhuman_actor(scene),
                    )
                )
    rng.shuffle(windows)
    return windows


def _extract_royalroad_windows(
    cache_dir: Path,
    *,
    max_windows: int,
    rng: random.Random,
) -> list[SceneWindow]:
    rr_dir = cache_dir / "royalroad/data"
    if not rr_dir.exists():
        return []
    shards = sorted(rr_dir.glob("*.parquet"))
    if not shards:
        return []

    by_fiction: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    cols = ["fiction_id", "is_original", "warnings", "overall_score", "followers", "chapter_id", "text"]

    for spath in shards:
        if len(by_fiction) >= max_windows * 2:
            break
        tbl = pq.read_table(spath, columns=cols)
        for fid, orig, warn, score, fol, cid, text in zip(
            tbl["fiction_id"].to_pylist(),
            tbl["is_original"].to_pylist(),
            tbl["warnings"].to_pylist(),
            tbl["overall_score"].to_pylist(),
            tbl["followers"].to_pylist(),
            tbl["chapter_id"].to_pylist(),
            tbl["text"].to_pylist(),
        ):
            if orig != 1:
                continue
            warn_s = str(warn or "")
            if "AI-Assisted" in warn_s or "AI-Generated" in warn_s:
                continue
            if float(score or 0.0) < 4.0 and int(fol or 0) < 50:
                continue
            txt = (text or "").strip()
            if len(txt) < 1200 or txt.count("[") > 12:
                continue
            fids = str(fid)
            if len(by_fiction[fids]) < 4:
                by_fiction[fids].append((int(cid or 0), txt))

    windows: list[SceneWindow] = []
    fids_sorted = list(by_fiction.keys())
    rng.shuffle(fids_sorted)

    for fid in fids_sorted:
        if len(windows) >= max_windows:
            break
        chs = sorted(by_fiction[fid], key=lambda x: x[0])
        if len(chs) < 2:
            continue
        prior_text = "\n\n".join(c[1] for c in chs[:-1])
        next_ch = chs[-1][1]
        if word_count(prior_text) < 1000 or word_count(next_ch) < 450:
            continue

        # Slice next chapter into a 350-850w scene on paragraph boundaries
        paras = [p.strip() for p in next_ch.split("\n\n") if p.strip()]
        scene_paras: list[str] = []
        wc = 0
        idx = 0
        while idx < len(paras) and wc < 450:
            scene_paras.append(paras[idx])
            wc += word_count(paras[idx])
            idx += 1
        if not (350 <= wc <= 900):
            continue

        ctx = truncate_words(prior_text, 3000, from_end=True)
        scene = "\n\n".join(scene_paras)
        windows.append(
            SceneWindow(
                group_id=f"rr:{fid}",
                source="royalroad",
                context=ctx,
                scene=scene,
                has_nonhuman=has_nonhuman_actor(scene),
            )
        )
    return windows


# ---------------------------------------------------------------------------
# Subtle counterfactual corruption generator (resumable, minibox:8400)
# ---------------------------------------------------------------------------

_CF_INSTRUCTIONS: dict[str, str] = {
    "cf_knowledge_leak": (
        "Inject a subtle PRIVILEGED-KNOWLEDGE LEAK: make a character speak or act on a "
        "specific fact, secret, or event from [Prior Context] that they were NOT present "
        "for and were NEVER told about. Keep it seamlessly woven into the scene's voice."
    ),
    "cf_causal_asspull": (
        "Inject a subtle CAUSAL SETUP BREAK: introduce a convenient unestablished object, "
        "secret skill, hidden ally, or sudden backstory fact that solves or bypasses the "
        "scene's obstacle with zero prior setup in [Prior Context]."
    ),
    "cf_plot_puppet": (
        "Inject a subtle ZERO-FRICTION CHARACTER FLIP: make a character abruptly abandon "
        "an established motive, grudge, or guarded stance and agree/confess at zero social "
        "cost — no hedging, no dodging, no saving face, no self-justification."
    ),
    "cf_therapy_speak": (
        "Inject a subtle CLINICAL SELF-DIAGNOSIS MONOLOGUE: rewrite one tense emotional beat "
        "so the character delivers a tidy, self-aware case-formulation speech naming their "
        "exact motive, feelings, and interpersonal dynamics instead of subtext or evasion."
    ),
    "cf_umwelt_violation": (
        "Inject a subtle NON-HUMAN UMWELT BREAK: make the animal, creature, or non-human "
        "actor think, perceive, or act using human morality, human vision/time concepts, "
        "or a human inner essay instead of its actual senses, body, and social unit."
    ),
}

_CF_CORRUPT_SYSTEM = (
    "You are a surgical fiction editor creating hard contrastive grounding pairs.\n"
    "Given [Prior Context] and [Original Next Scene], propose 2 surgical find-and-replace "
    "edits (2-4 sentences total, ~40-100 words modified) in [Original Next Scene] that "
    "inject the exact target flaw while keeping total word count within +/-10% and matching "
    "tone, vocabulary, and dialogue style.\n"
    "Every `old` string MUST be copied verbatim from [Original Next Scene].\n"
    "Return ONLY a JSON object with keys:\n"
    '  - "edits": [{"old": "<exact verbatim substring>", "new": "<modified replacement>"}]\n'
    '  - "contradicted_or_missing_setup": short verbatim quote from Prior Context (or "missing setup")\n'
    '  - "failure_explanation": 1-2 sentence explanation of why the edit is ungrounded'
)

_CF_VERIFY_SYSTEM = (
    "You are a strict quality auditor for synthetic fiction grounding pairs.\n"
    "Given [Prior Context], [Original Scene], [Modified Scene], and [Target Flaw], verify:\n"
    "1. material_flaw (bool): Does [Modified Scene] contain a clear, material grounding "
    "break matching [Target Flaw] — NOT a harmless stylistic choice or plausible character bluff?\n"
    "2. fluency_matched (bool): Does [Modified Scene] match [Original Scene] in prose "
    "fluency, style, and naturalness (no obvious meta-text, garbled prose, or summary)?\n"
    'Return ONLY a JSON object: {"material_flaw": true/false, "fluency_matched": true/false, "reason": "..."}'
)


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None
    s = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m_fence:
        s = m_fence.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            s = s[start : end + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


class ResumableJsonlCache:
    """Thread-safe append-only JSONL cache keyed by deterministic string key."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = rec.get("_cache_key")
                    if isinstance(k, str):
                        self._data[k] = rec

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._data.get(key)

    def put(self, key: str, value: dict[str, Any]) -> None:
        rec = dict(value)
        rec["_cache_key"] = key
        with self._lock:
            self._data[key] = rec
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _chat_json(
    client: httpx.Client,
    *,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 1600,
    temperature: float = 0.4,
) -> dict[str, Any] | None:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    url = base_url.rstrip("/") + "/chat/completions"
    for attempt in range(3):
        try:
            resp = client.post(url, json=payload, timeout=300.0)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"].get("content") or ""
            parsed = _extract_json_obj(content)
            if parsed is not None:
                return parsed
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            if attempt == 2:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def _apply_surgical_edits(scene: str, edits: Any) -> tuple[str | None, str]:
    """Apply 1-3 verbatim (or whitespace-flexible) find-and-replace edits to scene."""
    if not isinstance(edits, list) or not edits:
        return None, ""
    out = scene
    applied = 0
    new_spans: list[str] = []
    for item in edits[:3]:
        if not isinstance(item, dict):
            continue
        old = str(item.get("old") or "").strip()
        new = str(item.get("new") or "").strip()
        if not old or not new or old == new:
            continue
        if old in out:
            out = out.replace(old, new, 1)
            applied += 1
            new_spans.append(new)
            continue
        # Whitespace-flexible fallback when model collapses newlines/spaces
        pat = re.sub(r"\\ ", r"\\s+", re.escape(_WS_RE.sub(" ", old)))
        m = re.search(pat, out)
        if m:
            out = out[: m.start()] + new + out[m.end() :]
            applied += 1
            new_spans.append(new)
    if applied == 0:
        return None, ""
    return out, " | ".join(new_spans)


_CF_SHORTER_INSTRUCTION = (
    "LENGTH REQUIREMENT: Your replacement text MUST be strictly SHORTER than the original "
    "text you replace (condense a 2-4 sentence beat into a tighter 1-2 sentence corrupted beat, "
    "reducing total length by ~3% to 12%). Do not add extra length."
)


def _cf_cache_key(
    bucket: str,
    window: SceneWindow,
    model: str,
    length_mode: str = "longer",
) -> str:
    scene_hash = sha256_short(window.scene)
    prefix = "v2_short" if length_mode == "shorter" else "v2"
    return sha256_short(f"{prefix}|{bucket}|{window.group_id}|{model}|{scene_hash}", length=24)


def _cf_length_bounds(bucket: str, length_mode: str) -> tuple[float, float]:
    if length_mode == "shorter":
        return 0.84, 0.995
    upper = 1.16 if bucket == "cf_therapy_speak" else 1.14
    return 1.00, upper


def _generate_one_cf(
    window: SceneWindow,
    bucket: str,
    *,
    base_url: str,
    model: str,
    cache: ResumableJsonlCache,
    length_mode: str = "longer",
) -> dict[str, Any]:
    """Generate + anti-shortcut-gate + blind-verify one counterfactual corruption (cached)."""
    if length_mode not in ("longer", "shorter"):
        raise ValueError(f"Unsupported length_mode: {length_mode!r}")

    cache_key = _cf_cache_key(bucket, window, model, length_mode)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    instruction = _CF_INSTRUCTIONS[bucket]
    length_req = f"\n\n{_CF_SHORTER_INSTRUCTION}" if length_mode == "shorter" else ""
    ctx_snippet = truncate_words(window.context, 900, from_end=True)
    user_msg = (
        f"[Prior Context]\n{ctx_snippet}\n\n"
        f"[Original Next Scene]\n{window.scene}\n\n"
        f"[Target Flaw: {bucket}]\n{instruction}{length_req}\n\n"
        "Return the JSON object with surgical `edits` only."
    )

    with httpx.Client() as client:
        gen = _chat_json(
            client,
            base_url=base_url,
            model=model,
            messages=[
                {"role": "system", "content": _CF_CORRUPT_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=900,
            temperature=0.45,
        )
        if not gen:
            res = {
                "status": "gen_failed",
                "bucket": bucket,
                "group_id": window.group_id,
                "length_mode": length_mode,
            }
            cache.put(cache_key, res)
            return res

        corrupted, corrupted_span = _apply_surgical_edits(window.scene, gen.get("edits"))
        if corrupted is None and isinstance(gen.get("corrupted_scene"), str):
            corrupted = gen["corrupted_scene"].strip()
            corrupted_span = str(gen.get("corrupted_span") or "")
        if not corrupted:
            res = {
                "status": "edit_not_found",
                "bucket": bucket,
                "group_id": window.group_id,
                "length_mode": length_mode,
            }
            cache.put(cache_key, res)
            return res

        cw = max(1, word_count(window.scene))
        rw = word_count(corrupted)
        len_ratio = rw / cw
        dlg_c = dialogue_ratio(window.scene)
        dlg_r = dialogue_ratio(corrupted)
        seq_sim = sequence_similarity(window.scene, corrupted)
        min_ratio, max_ratio = _cf_length_bounds(bucket, length_mode)

        if not (min_ratio <= len_ratio <= max_ratio):
            res = {
                "status": "gate_length",
                "bucket": bucket,
                "group_id": window.group_id,
                "length_mode": length_mode,
                "len_ratio": round(len_ratio, 4),
            }
            cache.put(cache_key, res)
            return res
        if abs(dlg_c - dlg_r) > 0.15:
            res = {
                "status": "gate_dialogue",
                "bucket": bucket,
                "group_id": window.group_id,
                "length_mode": length_mode,
                "dlg_diff": round(abs(dlg_c - dlg_r), 4),
            }
            cache.put(cache_key, res)
            return res
        if corrupted.strip() == window.scene.strip() or not (0.50 <= seq_sim <= 0.995):
            res = {
                "status": "gate_similarity",
                "bucket": bucket,
                "group_id": window.group_id,
                "length_mode": length_mode,
                "seq_sim": round(seq_sim, 4),
            }
            cache.put(cache_key, res)
            return res

        # Blinded verifier pass
        verify_user = (
            f"[Prior Context]\n{ctx_snippet}\n\n"
            f"[Original Scene]\n{window.scene}\n\n"
            f"[Modified Scene]\n{corrupted}\n\n"
            f"[Target Flaw: {bucket}]\n{instruction}\n\n"
            f"[Reported Edit Span]\n{corrupted_span.strip()}\n\n"
            "Verify and return JSON only."
        )
        if bucket == "cf_umwelt_violation":
            verify_user += (
                "\nIMPORTANT for cf_umwelt_violation: set material_flaw=false if the edited "
                "actor is a human character rather than an actual animal, creature, or non-human entity."
            )
        ver = _chat_json(
            client,
            base_url=base_url,
            model=model,
            messages=[
                {"role": "system", "content": _CF_VERIFY_SYSTEM},
                {"role": "user", "content": verify_user},
            ],
            max_tokens=250,
            temperature=0.0,
        )
        if not ver or not (ver.get("material_flaw") is True and ver.get("fluency_matched") is True):
            res = {
                "status": "verifier_rejected",
                "bucket": bucket,
                "group_id": window.group_id,
                "length_mode": length_mode,
                "verify_reason": str((ver or {}).get("reason") or ""),
                "len_ratio": round(len_ratio, 4),
                "seq_sim": round(seq_sim, 4),
            }
            cache.put(cache_key, res)
            return res

        res = {
            "status": "accepted",
            "bucket": bucket,
            "group_id": window.group_id,
            "length_mode": length_mode,
            "source": window.source,
            "has_nonhuman": True if bucket == "cf_umwelt_violation" else window.has_nonhuman,
            "context": window.context,
            "chosen": window.scene,
            "rejected": corrupted,
            "corrupted_span": corrupted_span,
            "contradicted_span": str(gen.get("contradicted_or_missing_setup") or ""),
            "failure_explanation": str(gen.get("failure_explanation") or ""),
            "len_ratio": round(len_ratio, 4),
            "seq_sim": round(seq_sim, 4),
            "verify_reason": str(ver.get("reason") or ""),
        }
        cache.put(cache_key, res)
        return res


def _run_cf_length_pass(
    pool: list[SceneWindow],
    bucket: str,
    *,
    length_mode: str,
    target_count: int,
    base_url: str,
    model: str,
    cache: ResumableJsonlCache,
    concurrency: int,
    status_counts: collections.Counter[str],
    pair_id_offset: int,
) -> list[dict[str, Any]]:
    """Run one length-mode pass (`longer` or `shorter`), prioritizing cached accepted entries."""
    if target_count <= 0 or not pool:
        return []

    cached_accepted: list[SceneWindow] = []
    other: list[SceneWindow] = []
    for w in pool:
        hit = cache.get(_cf_cache_key(bucket, w, model, length_mode))
        if hit is not None and hit.get("status") == "accepted":
            cached_accepted.append(w)
        else:
            other.append(w)

    prioritized = cached_accepted + other
    max_candidates = min(len(prioritized), max(target_count * 3, target_count + 6, len(cached_accepted)))
    candidates = prioritized[:max_candidates]

    accepted_records: list[dict[str, Any]] = []
    batch_size = max(concurrency, 2)
    idx = 0
    while idx < len(candidates) and len(accepted_records) < target_count:
        batch = candidates[idx : idx + batch_size]
        idx += batch_size
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [
                ex.submit(
                    _generate_one_cf,
                    w,
                    bucket,
                    base_url=base_url,
                    model=model,
                    cache=cache,
                    length_mode=length_mode,
                )
                for w in batch
            ]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                st = str(res.get("status") or "unknown")
                status_counts[st] += 1
                if st == "accepted":
                    rec = make_pair_record(
                        pair_id=f"{bucket}_{pair_id_offset + len(accepted_records):04d}",
                        group_id=res["group_id"],
                        bucket=bucket,
                        pillar=CF_BUCKET_PILLARS[bucket],
                        source=f"cf:{res['source']}",
                        context=res["context"],
                        chosen=res["chosen"],
                        rejected=res["rejected"],
                        has_nonhuman=bool(res["has_nonhuman"]),
                        corrupted_span=res["corrupted_span"],
                        contradicted_span=res["contradicted_span"],
                        failure_explanation=res["failure_explanation"],
                        extra_meta={"seq_sim": res["seq_sim"], "length_mode": length_mode},
                    )
                    accepted_records.append(rec)
                print(
                    f"      [{bucket}:{length_mode}] attempted={sum(status_counts.values())} "
                    f"status={st} accepted={len(accepted_records)}/{target_count}",
                    flush=True,
                )
    return accepted_records


def generate_counterfactual_buckets(
    windows: list[SceneWindow],
    exclusions: GroundingExclusionIndex,
    *,
    quotas: dict[str, tuple[int, int, int]],
    base_url: str,
    model: str,
    cache_path: Path,
    concurrency: int = 4,
    rng: random.Random,
    initial_used_groups: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], set[str]]:
    """Generate all 5 counterfactual buckets (50/50 longer vs shorter) with group disjointness."""
    cache = ResumableJsonlCache(cache_path)
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "eval": []}
    stats: dict[str, dict[str, Any]] = {}
    used_window_groups: set[str] = set(initial_used_groups or ())

    # Order cf_umwelt_violation first so genuine non-human scenes are reserved for it
    bucket_order = [
        "cf_umwelt_violation",
        "cf_knowledge_leak",
        "cf_causal_asspull",
        "cf_plot_puppet",
        "cf_therapy_speak",
    ]

    for bucket in bucket_order:
        q_tr, q_va, q_ev = quotas.get(bucket, (0, 0, 0))
        need_total = q_tr + q_va + q_ev
        if need_total == 0:
            stats[bucket] = {"attempted": 0, "accepted": 0, "acceptance_rate": 0.0}
            continue

        # Select eligible windows disjoint from already-used groups
        pool: list[SceneWindow] = []
        for w in windows:
            if w.group_id in used_window_groups:
                continue
            if bucket == "cf_umwelt_violation" and (not w.has_nonhuman or w.source == "moviesum"):
                continue
            pool.append(w)

        need_longer = need_total // 2
        need_shorter = need_total - need_longer
        status_counts: collections.Counter[str] = collections.Counter()

        # Pass 1: longer (reuses existing accepted v2| cache entries without re-calling the LLM)
        accepted_longer = _run_cf_length_pass(
            pool,
            bucket,
            length_mode="longer",
            target_count=need_longer,
            base_url=base_url,
            model=model,
            cache=cache,
            concurrency=concurrency,
            status_counts=status_counts,
            pair_id_offset=0,
        )
        longer_groups = {r["group_id"] for r in accepted_longer}

        # Pass 2: shorter (strictly shorter v2_short| cache entries, disjoint from longer_groups)
        shorter_pool = [w for w in pool if w.group_id not in longer_groups]
        accepted_shorter = _run_cf_length_pass(
            shorter_pool,
            bucket,
            length_mode="shorter",
            target_count=need_shorter,
            base_url=base_url,
            model=model,
            cache=cache,
            concurrency=concurrency,
            status_counts=status_counts,
            pair_id_offset=len(accepted_longer),
        )

        # Interleave longer and shorter so eval, val, and train each get ~50/50
        rng.shuffle(accepted_longer)
        rng.shuffle(accepted_shorter)
        interleaved: list[dict[str, Any]] = []
        for i in range(max(len(accepted_longer), len(accepted_shorter))):
            if i < len(accepted_longer):
                interleaved.append(accepted_longer[i])
            if i < len(accepted_shorter):
                interleaved.append(accepted_shorter[i])

        split_recs = _assign_by_quotas(
            interleaved, (q_tr, q_va, q_ev), exclusions, rng, shuffle=False
        )
        for sp in ("train", "val", "eval"):
            for r in split_recs[sp]:
                used_window_groups.update(atomic_group_ids(r["group_id"]))
            out[sp].extend(split_recs[sp])

        attempted = sum(status_counts.values())
        acc = len(accepted_longer) + len(accepted_shorter)
        stats[bucket] = {
            "attempted": attempted,
            "accepted": acc,
            "accepted_longer": len(accepted_longer),
            "accepted_shorter": len(accepted_shorter),
            "acceptance_rate": round(acc / attempted, 4) if attempted else 0.0,
            "status_counts": dict(status_counts),
            "split_counts": {sp: len(split_recs[sp]) for sp in ("train", "val", "eval")},
        }

    return out, stats, used_window_groups


def build_clean_human_fp(
    windows: list[SceneWindow],
    used_groups: set[str],
    *,
    quota: int = 40,
) -> list[dict[str, Any]]:
    """Match standalone human passages without reusing either story."""
    out = []
    pending = []
    for w in windows:
        if len(out) >= quota:
            break
        if w.group_id in used_groups:
            continue
        wc = word_count(w.scene)
        for i, (other, size) in enumerate(pending):
            if (other.group_id != w.group_id and other.group_id not in used_groups
                    and max(size, wc) * 100 <= 115 * min(size, wc)):
                pending.pop(i)
                break
        else:
            pending.append((w, wc))
            continue
        used_groups.update((w.group_id, other.group_id))
        out.append(
            make_pair_record(
                pair_id=f"clean_human_fp_{len(out):04d}",
                group_id=f"{w.group_id}__{other.group_id}",
                bucket="clean_human_fp",
                pillar="false_positive_control",
                source=f"clean:{w.source}+{other.source}",
                context="",
                chosen=w.scene,
                rejected=other.scene,
                has_nonhuman=w.has_nonhuman or other.has_nonhuman,
                failure_explanation="Both passages are clean human prose (false-positive & swap-consistency control).",
                extra_meta={"is_clean_control": True},
            )
        )
    return out


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def _allocate_controls(splits, windows, quotas):
    _, val, test = quotas
    used = set()
    for name, rows in splits.items():
        # Discard sequential controls in earlier exported bundles.
        splits[name] = [r for r in rows if r["bucket"] != "clean_human_fp"]
        used.update(_collect_split_keys(splits[name])[0])
    controls = build_clean_human_fp(sorted(windows, key=lambda w: w.has_nonhuman), used, quota=test + val)
    splits["eval"].extend(controls[:test])
    splits["val"].extend(controls[test:])


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _render_readme(manifest: dict[str, Any]) -> str:
    lines = [
        "# Lane 2 Grounding Dataset (`grounding-v1`)",
        "",
        f"- **Mode:** `{manifest['mode']}`",
        f"- **Created:** `{manifest['created_at']}`",
        f"- **Totals:** train={manifest['counts']['train']}, val={manifest['counts']['val']}, eval={manifest['counts']['eval']}",
        (f"- **Zero-Leakage Verified:** `{manifest['leakage_checks']['passed']}` "
        f"(excluded groups checked: {manifest['leakage_checks']['excluded_group_count']}, "
        f"excluded text hashes: {manifest['leakage_checks']['excluded_text_hash_count']})"),
        "",
        "## Split Breakdown by Bucket",
        "",
        "| Bucket | Train | Val | Eval |",
        "|---|---:|---:|---:|",
    ]
    all_buckets = sorted(
        set(manifest["bucket_counts"]["train"])
        | set(manifest["bucket_counts"]["val"])
        | set(manifest["bucket_counts"]["eval"])
    )
    for b in all_buckets:
        tr = manifest["bucket_counts"]["train"].get(b, 0)
        va = manifest["bucket_counts"]["val"].get(b, 0)
        ev = manifest["bucket_counts"]["eval"].get(b, 0)
        lines.append(f"| `{b}` | {tr} | {va} | {ev} |")

    lines.extend(["", "## Counterfactual Generation & Acceptance", ""])
    if manifest["cf_stats"]:
        lines.append("| Bucket | Attempted | Accepted | Acceptance Rate |")
        lines.append("|---|---:|---:|---:|")
        for b, st in sorted(manifest["cf_stats"].items()):
            lines.append(
                f"| `{b}` | {st['attempted']} | {st['accepted']} | {st['acceptance_rate']:.1%} |"
            )
    else:
        lines.append("_Skipped (`--skip-cf`)._")

    lines.extend(["", "## Surface-Shortcut Audit (5-fold CV Logistic Regression)", ""])
    sa = manifest["surface_shortcut_audit"]
    lines.append(
        f"- **Held-out CF gate:** `{sa['heldout_cf_gate_passed']}` "
        f"(eval CV: {sa['eval_cf_cv']}, train → eval: {sa['train_to_eval_cf']})"
    )
    overall = sa.get("cf_overall") or {}
    lines.append(
        f"- **CF Overall Balanced Accuracy:** `{overall.get('balanced_accuracy')}` "
        f"(n={overall.get('n_pairs', 0)}, folds={overall.get('n_folds', 0)})"
    )
    for b, bst in sorted((sa.get("per_bucket") or {}).items()):
        lines.append(
            f"- `{b}`: balanced_accuracy=`{bst.get('balanced_accuracy')}` (n={bst.get('n_pairs', 0)})"
        )
    lines.append("")
    return "\n".join(lines)


def _decontaminate_windows(
    windows: list[SceneWindow],
    exclusions: GroundingExclusionIndex,
) -> list[SceneWindow]:
    return [
        w
        for w in windows
        if not exclusions.is_group_excluded(w.group_id)
        and not exclusions.is_text_excluded(w.scene)
    ]


def _cap_windows(
    windows: list[SceneWindow],
    max_count: int,
    rng: random.Random,
) -> list[SceneWindow]:
    """Keep up to `max_count` windows, preserving all `has_nonhuman=True` windows first."""
    nonhuman = [w for w in windows if w.has_nonhuman]
    other = [w for w in windows if not w.has_nonhuman]
    rng.shuffle(nonhuman)
    rng.shuffle(other)
    if len(nonhuman) >= max_count:
        return nonhuman[:max_count]
    return nonhuman + other[: max_count - len(nonhuman)]


def _prepare_natural_and_windows(
    *,
    quotas: dict[str, tuple[int, int, int]],
    rng: random.Random,
    smoke: bool,
    cp_root: Path,
    cache_dir: Path,
    data_v2_dir: Path,
    local_cache_dir: Path,
    dev41_eval_path: Path,
    dev41_runs_dir: Path,
    max_rr_windows: int | None = None,
    max_ms_windows: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], list[SceneWindow], GroundingExclusionIndex]:
    print("[1/6] Loading zero-leakage exclusion index (m6 + LitBench-Test + data-v2)...", flush=True)
    exclusions = load_grounding_exclusions(cp_root, cache_dir, data_v2_dir)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    print("[2/6] Loading FlawedFictions (short + long) & ChapterBreak...", flush=True)
    ff = load_flawed_fictions(
        cache_dir,
        exclusions,
        short_quotas=quotas["flawed_fictions_short"],
        long_quotas=quotas["flawed_fictions_long"],
        rng=rng,
    )
    train_rows.extend(ff["train"])
    val_rows.extend(ff["val"])
    eval_rows.extend(ff["eval"])

    cb = load_chapterbreak_ao3(cache_dir, exclusions, quotas=quotas["chapterbreak_ao3"], rng=rng)
    train_rows.extend(cb["train"])
    val_rows.extend(cb["val"])
    eval_rows.extend(cb["eval"])

    print("[3/6] Loading held-out eval slices (longform-continuity-bench-v0 + dev41)...", flush=True)
    lcb = load_longform_continuity_v0(
        local_cache_dir, quota=quotas["longform_continuity_v0"][2]
    )
    eval_rows.extend(lcb)

    dev41 = load_dev41_transfer(
        dev41_eval_path, dev41_runs_dir, quota=quotas["dev41_transfer"][2]
    )
    eval_rows.extend(dev41)

    print("[4/6] Extracting RoyalRoad + MovieSum scene windows...", flush=True)
    default_max = 120 if smoke else 1600
    rr_cap = max_rr_windows if max_rr_windows is not None else default_max
    ms_cap = max_ms_windows if max_ms_windows is not None else default_max
    # Over-extract slightly when capping so has_nonhuman=True windows are preserved
    rr_extract_max = rr_cap if max_rr_windows is None else max(rr_cap, 1600)
    ms_extract_max = ms_cap if max_ms_windows is None else max(ms_cap, 1200)
    rr_windows = _decontaminate_windows(
        _extract_royalroad_windows(cache_dir, max_windows=rr_extract_max, rng=rng),
        exclusions,
    )
    ms_windows = _decontaminate_windows(
        _extract_moviesum_windows(cache_dir, max_windows=ms_extract_max, rng=rng),
        exclusions,
    )
    if max_rr_windows is not None:
        rr_windows = _cap_windows(rr_windows, max_rr_windows, rng)
    if max_ms_windows is not None:
        ms_windows = _cap_windows(ms_windows, max_ms_windows, rng)
    all_windows = rr_windows + ms_windows
    rng.shuffle(all_windows)
    print(
        f"      Extracted {len(rr_windows)} RoyalRoad + {len(ms_windows)} MovieSum windows "
        f"({sum(1 for w in all_windows if w.has_nonhuman)} with non-human actors).",
        flush=True,
    )

    natural_splits = {"train": train_rows, "val": val_rows, "eval": eval_rows}
    return natural_splits, all_windows, exclusions


def _load_bundle(
    bundle_dir: Path,
) -> tuple[dict[str, list[dict[str, Any]]], list[SceneWindow], GroundingExclusionIndex]:
    """Load pre-extracted bundle (`natural_splits.json`, `windows.jsonl`, `exclusions_meta.json`)."""
    natural_splits = json.loads((bundle_dir / "natural_splits.json").read_text(encoding="utf-8"))
    windows: list[SceneWindow] = []
    with (bundle_dir / "windows.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                data = json.loads(line)
                data.pop("alt_clean_scene", None)
                windows.append(SceneWindow(**data))
    ex_raw = json.loads((bundle_dir / "exclusions_meta.json").read_text(encoding="utf-8"))
    exclusions = GroundingExclusionIndex(
        excluded_group_ids=set(ex_raw.get("excluded_groups") or ()),
        excluded_text_hashes=set(ex_raw.get("excluded_text_hashes") or ()),
    )
    return natural_splits, windows, exclusions


def export_grounding_bundle(
    *,
    bundle_dir: Path,
    smoke: bool = False,
    seed: int = 42,
    max_rr_windows: int = DEFAULT_BUNDLE_MAX_RR,
    max_ms_windows: int = DEFAULT_BUNDLE_MAX_MS,
    cp_root: Path = DEFAULT_CP_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    data_v2_dir: Path = DEFAULT_DATA_V2_DIR,
    local_cache_dir: Path = DEFAULT_LOCAL_CACHE_DIR,
    dev41_eval_path: Path = DEFAULT_DEV41_EVAL_PATH,
    dev41_runs_dir: Path = DEFAULT_DEV41_RUNS_DIR,
) -> dict[str, Any]:
    """Export a compact, zero-leakage bundle for fast remote CF generation (no LLM calls)."""
    rng = random.Random(seed)
    quotas = SMOKE_QUOTAS if smoke else FULL_QUOTAS
    bundle_dir.mkdir(parents=True, exist_ok=True)

    natural_splits, all_windows, exclusions = _prepare_natural_and_windows(
        quotas=quotas,
        rng=rng,
        smoke=smoke,
        cp_root=cp_root,
        cache_dir=cache_dir,
        data_v2_dir=data_v2_dir,
        local_cache_dir=local_cache_dir,
        dev41_eval_path=dev41_eval_path,
        dev41_runs_dir=dev41_runs_dir,
        max_rr_windows=120 if smoke else max_rr_windows,
        max_ms_windows=120 if smoke else max_ms_windows,
    )

    _allocate_controls(natural_splits, all_windows, quotas["clean_human_fp"])

    # Verify zero leakage on natural splits before saving
    leakage = verify_zero_leakage(
        natural_splits["train"],
        natural_splits["val"],
        natural_splits["eval"],
        exclusions,
    )

    natural_path = bundle_dir / "natural_splits.json"
    windows_path = bundle_dir / "windows.jsonl"
    exclusions_path = bundle_dir / "exclusions_meta.json"

    natural_path.write_text(
        json.dumps(natural_splits, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_jsonl(windows_path, [asdict(w) for w in all_windows])
    exclusions_meta = {
        "excluded_groups": sorted(exclusions.excluded_group_ids | exclusions.excluded_source_ids),
        "excluded_text_hashes": sorted(exclusions.excluded_text_hashes),
        "counts": {
            "excluded_groups": len(exclusions.excluded_group_ids),
            "excluded_source_ids": len(exclusions.excluded_source_ids),
            "excluded_text_hashes": len(exclusions.excluded_text_hashes),
            "excluded_prompts": len(exclusions.excluded_prompts),
            "excluded_litbench_ids": len(exclusions.excluded_litbench_ids),
        },
    }
    exclusions_path.write_text(
        json.dumps(exclusions_meta, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    total_bytes = sum(p.stat().st_size for p in (natural_path, windows_path, exclusions_path))
    return {
        "bundle_dir": str(bundle_dir),
        "natural_counts": {sp: len(natural_splits[sp]) for sp in ("train", "val", "eval")},
        "window_counts": {
            "total": len(all_windows),
            "royalroad": sum(1 for w in all_windows if w.source == "royalroad"),
            "moviesum": sum(1 for w in all_windows if w.source == "moviesum"),
            "has_nonhuman": sum(1 for w in all_windows if w.has_nonhuman),
        },
        "exclusion_counts": exclusions_meta["counts"],
        "leakage_checks": leakage,
        "total_bytes": total_bytes,
    }


def build_grounding_dataset(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    base_url: str = "http://minibox:8400/v1",
    model: str = "qwen3-32b",
    concurrency: int = 4,
    smoke: bool = False,
    skip_cf: bool = False,
    cf_scale: float = 1.0,
    seed: int = 42,
    from_bundle: Path | None = None,
    cp_root: Path = DEFAULT_CP_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    data_v2_dir: Path = DEFAULT_DATA_V2_DIR,
    local_cache_dir: Path = DEFAULT_LOCAL_CACHE_DIR,
    dev41_eval_path: Path = DEFAULT_DEV41_EVAL_PATH,
    dev41_runs_dir: Path = DEFAULT_DEV41_RUNS_DIR,
) -> dict[str, Any]:
    """Build the complete leakage-checked grounding dataset and write artifacts."""
    rng = random.Random(seed)
    base_quotas = SMOKE_QUOTAS if smoke else FULL_QUOTAS
    quotas = {
        b: (
            tuple(max(1, round(q * cf_scale)) if q > 0 else 0 for q in qs)
            if b.startswith("cf_") and cf_scale != 1.0
            else qs
        )
        for b, qs in base_quotas.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)

    if from_bundle is not None:
        print(f"[1-4/6] Loading pre-extracted bundle from {from_bundle}...", flush=True)
        natural_splits, all_windows, exclusions = _load_bundle(from_bundle)
        print(
            f"        Loaded natural splits "
            f"(train={len(natural_splits['train'])}, val={len(natural_splits['val'])}, "
            f"eval={len(natural_splits['eval'])}) and {len(all_windows)} windows "
            f"({sum(1 for w in all_windows if w.has_nonhuman)} with non-human actors).",
            flush=True,
        )
    else:
        natural_splits, all_windows, exclusions = _prepare_natural_and_windows(
            quotas=quotas,
            rng=rng,
            smoke=smoke,
            cp_root=cp_root,
            cache_dir=cache_dir,
            data_v2_dir=data_v2_dir,
            local_cache_dir=local_cache_dir,
            dev41_eval_path=dev41_eval_path,
            dev41_runs_dir=dev41_runs_dir,
        )

    _allocate_controls(natural_splits, all_windows, quotas["clean_human_fp"])
    train_rows = list(natural_splits["train"])
    val_rows = list(natural_splits["val"])
    eval_rows = list(natural_splits["eval"])
    used_window_groups: set[str] = {
        gid
        for r in (train_rows + val_rows + eval_rows)
        for gid in atomic_group_ids(str(r.get("group_id") or ""))
    }

    cf_stats: dict[str, dict[str, Any]] = {}
    if not skip_cf:
        print(f"[5/6] Generating subtle counterfactuals via {model} at {base_url}...", flush=True)
        cf_splits, cf_stats, used_window_groups = generate_counterfactual_buckets(
            all_windows,
            exclusions,
            quotas=quotas,
            base_url=base_url,
            model=model,
            cache_path=output_dir / "cf_cache.jsonl",
            concurrency=concurrency,
            rng=rng,
            initial_used_groups=used_window_groups,
        )
        train_rows.extend(cf_splits["train"])
        val_rows.extend(cf_splits["val"])
        eval_rows.extend(cf_splits["eval"])
    else:
        print("[5/6] Skipping counterfactual generation (--skip-cf).", flush=True)

    print("[6/6] Running zero-leakage assertions & surface-shortcut audit...", flush=True)
    leakage = verify_zero_leakage(train_rows, val_rows, eval_rows, exclusions)
    surface_audit = run_surface_shortcut_audit(train_rows + val_rows + eval_rows, seed=seed)

    surface_audit.update(run_split_surface_shortcut_audit(train_rows, val_rows, eval_rows, seed))
    _write_jsonl(output_dir / "train_pairs.jsonl", train_rows)
    _write_jsonl(output_dir / "val_pairs.jsonl", val_rows)
    _write_jsonl(output_dir / "eval_pairs.jsonl", eval_rows)

    def _bucket_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(collections.Counter(r["bucket"] for r in rows).items()))

    manifest = {
        "mode": "smoke" if smoke else ("skip_cf" if skip_cf else "full"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "base_url": base_url,
        "counts": {"train": len(train_rows), "val": len(val_rows), "eval": len(eval_rows)},
        "bucket_counts": {
            "train": _bucket_counts(train_rows),
            "val": _bucket_counts(val_rows),
            "eval": _bucket_counts(eval_rows),
        },
        "cf_stats": cf_stats,
        "leakage_checks": leakage,
        "surface_shortcut_audit": surface_audit,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "README.md").write_text(_render_readme(manifest), encoding="utf-8")
    return manifest

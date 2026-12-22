"""CPU-only Data-Side Shortcut Audit (probes P1-P5).

Implements the pre-training data-side shortcut probes from
`preference-pair-deconfounding.md` §3 with out-of-fold P5 generator win-rate priors:

- P1: Formatting & punctuation linear + ExtraTrees probe (20 surface features, 0 words)
- P2: TF-IDF char+word (1,2)-gram generator / source-ID recoverability
- P3: Content-blind style + length regression (LMSYS normalized diffs + optional source IDs)
- P4: Proper-noun / stock cast-name PMI & proper-noun-only linear probe
- P5: Out-of-fold per-generator win-rate prior pi(g) & counter-stereotypical slice

CLI:
    python -m writing_assistant.evals.judge_audit.data_probes \\
        --train /path/to/train_pairs.jsonl \\
        --eval /path/to/calib_pairs.jsonl \\
        --output-dir /path/to/out
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

# Documented stock cast names (all 14 specified for shortcut auditing).
STOCK_CAST_NAMES: tuple[str, ...] = (
    "Lio",
    "Ash",
    "Mira",
    "Tam",
    "Corin",
    "Ysolde",
    "Elias",
    "Elara",
    "Mara",
    "Kael",
    "Elena",
    "Marcus",
    "Eleanor",
    "Vance",
)

_STOCK_CAST_SET: frozenset[str] = frozenset(STOCK_CAST_NAMES)

_NON_NAME_CAPS: frozenset[str] = frozenset(
    {
        "The", "A", "An", "And", "But", "Or", "Nor", "For", "Yet", "So",
        "In", "On", "At", "To", "From", "By", "With", "Without", "Under", "Over",
        "After", "Before", "During", "Between", "Into", "Through", "Across", "Against",
        "He", "She", "They", "It", "We", "You", "I", "His", "Her", "Their", "Our", "My", "Your",
        "This", "That", "These", "Those", "There", "Here", "When", "Where", "While", "What",
        "Who", "Whom", "Whose", "Which", "Why", "How", "If", "Then", "Than", "Even", "Still",
        "Just", "Only", "Now", "Never", "Always", "Once", "Again", "Maybe", "Perhaps",
        "Yes", "No", "Not", "Nothing", "Something", "Everything", "Someone", "Everyone",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December",
        "Mr", "Mrs", "Ms", "Dr", "St", "Prof", "Capt", "Sgt", "Lt", "Gen", "Rev", "Col", "Sr", "Jr",
        "Chapter", "Part", "Book", "North", "South", "East", "West", "God", "Lord", "King", "Queen",
    }
)

# 20 surface/formatting feature names in deterministic order.
FORMAT_FEATURE_NAMES: tuple[str, ...] = (
    "em_dash",
    "double_hyphen",
    "curly_quotes",
    "straight_quotes",
    "ellipsis",
    "asterisk_italics",
    "underscore_italics",
    "detached_punct",
    "double_spaces",
    "screenplay_colon_quotes",
    "hard_wraps",
    "semicolons",
    "brackets",
    "digits",
    "log_mean_para_len",
    "para_len_cv",
    "end_punct_rate",
    "exclamation",
    "html_or_zw_entities",
    "log_word_count",
)

_WORD_RE = re.compile(r"\S+")
_ASTERISK_ITAL_RE = re.compile(r"\*[^*\n]{1,80}\*")
_UNDERSCORE_ITAL_RE = re.compile(r"(?<!\w)_[^_\n]{1,80}_(?!\w)")
_DETACHED_PUNCT_RE = re.compile(r"[ \t]+[.,;:!?]")
_DOUBLE_SPACE_RE = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")
_SCREENPLAY_COLON_QUOTE_RE = re.compile(r"(?:^|\n)[A-Za-z][A-Za-z0-9_ ]{0,24}:\s*[\"\u201c]")
_HARD_WRAP_RE = re.compile(r"(?<!\n)\n(?!\n)")
_ELLIPSIS_RE = re.compile(r"\u2026|\.\.\.")
_CURLY_QUOTES_RE = re.compile(r"[\u201c\u201d\u2018\u2019]")
_STRAIGHT_QUOTES_RE = re.compile(r"[\"']")
_END_PUNCT_RE = re.compile(r"[.!?]+")
_HTML_ZW_RE = re.compile(r"&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);|[\u200b-\u200f\ufeff]")
_PARA_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENT_SPLIT_RE = re.compile(r"(?:[.!?]+[\"'\u201d\u2019)]*\s+|\n+)")
_CAP_TOKEN_RE = re.compile(r"\b([A-Z][a-z]{1,24})\b")
_STOCK_NAME_RE = re.compile(r"\b(" + "|".join(re.escape(n) for n in STOCK_CAST_NAMES) + r")\b")

_EPS = 1e-6


# ---------------------------------------------------------------------------
# IO & pair helpers
# ---------------------------------------------------------------------------


def load_pairs(path: Path) -> list[dict[str, Any]]:
    """Load preference pairs from a JSONL file."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def get_pair_sources(row: dict[str, Any]) -> tuple[str, str]:
    """Use generator identity when known, otherwise the source pool."""
    subsource = str(row.get("subsource") or "").strip()
    chosen_src = str((row.get("chosen_tags") or {}).get("model") or row.get("chosen_source") or row.get("source_chosen") or subsource or "unknown").strip()
    rejected_src = str((row.get("rejected_tags") or {}).get("model") or row.get("rejected_source") or row.get("source_rejected") or subsource or "unknown").strip()
    return chosen_src or "unknown", rejected_src or "unknown"


def get_pair_group(row: dict[str, Any], index: int) -> str:
    """Return group identifier for leak-free CV splitting."""
    gid = row.get("group_id")
    if gid is not None and str(gid).strip():
        return str(gid).strip()
    pid = row.get("pair_id")
    if pid is not None and str(pid).strip():
        return str(pid).strip()
    return f"row_{index}"


def _orient_labels(n: int, seed: int) -> np.ndarray:
    """Deterministically assign 50/50 orientation labels (1 = A is chosen, 0 = B is chosen)."""
    rng = np.random.default_rng(seed)
    labels = np.zeros(n, dtype=np.int64)
    labels[: n // 2] = 1
    if n % 2 == 1:
        labels[-1] = int(rng.integers(0, 2))
    rng.shuffle(labels)
    return labels


def _make_group_splits(groups: Sequence[str], n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic group-aware CV folds (falling back to KFold if too few groups)."""
    n = len(groups)
    unique_groups = len(set(groups))
    k = min(n_splits, unique_groups, n)
    if k < 2:
        return []
    if unique_groups >= 2:
        splitter = GroupKFold(n_splits=k)
        return list(splitter.split(np.arange(n), groups=np.asarray(groups)))
    splitter = KFold(n_splits=k, shuffle=False)
    return list(splitter.split(np.arange(n)))


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def extract_surface_features(text: str) -> np.ndarray:
    """Extract the 20 surface/formatting features for a single passage."""
    words = _WORD_RE.findall(text)
    n_words = max(len(words), 1)
    n_lines = max(text.count("\n") + 1, 1)

    paras = [p.strip() for p in _PARA_SPLIT_RE.split(text.strip()) if p.strip()]
    para_lens = [len(_WORD_RE.findall(p)) for p in paras]
    if para_lens:
        mean_para = float(np.mean(para_lens))
        std_para = float(np.std(para_lens))
        para_cv = (std_para / mean_para) if (len(para_lens) >= 2 and mean_para > 0) else 0.0
    else:
        mean_para = 0.0
        para_cv = 0.0

    feats = np.array(
        [
            text.count("\u2014") / n_words,
            text.count("--") / n_words,
            len(_CURLY_QUOTES_RE.findall(text)) / n_words,
            len(_STRAIGHT_QUOTES_RE.findall(text)) / n_words,
            len(_ELLIPSIS_RE.findall(text)) / n_words,
            len(_ASTERISK_ITAL_RE.findall(text)) / n_words,
            len(_UNDERSCORE_ITAL_RE.findall(text)) / n_words,
            len(_DETACHED_PUNCT_RE.findall(text)) / n_words,
            len(_DOUBLE_SPACE_RE.findall(text)) / n_words,
            len(_SCREENPLAY_COLON_QUOTE_RE.findall(text)) / n_lines,
            len(_HARD_WRAP_RE.findall(text)) / n_words,
            text.count(";") / n_words,
            (text.count("[") + text.count("]")) / n_words,
            sum(1 for ch in text if ch.isdigit()) / n_words,
            math.log1p(mean_para),
            para_cv,
            len(_END_PUNCT_RE.findall(text)) / n_words,
            text.count("!") / n_words,
            len(_HTML_ZW_RE.findall(text)) / n_words,
            math.log1p(len(words)),
        ],
        dtype=np.float64,
    )
    return feats


def _word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def extract_proper_nouns(text: str) -> list[str]:
    """Extract non-sentence-initial capitalized proper nouns plus documented stock cast names."""
    found: list[str] = []
    # Always capture documented stock cast names even at sentence start.
    found.extend(_STOCK_NAME_RE.findall(text))

    for seg in _SENT_SPLIT_RE.split(text):
        seg = seg.strip()
        if not seg:
            continue
        first_word_match = re.match(r"^[\"'(\u201c\u2018\[]*([A-Za-z]+)", seg)
        start_skip = first_word_match.end(1) if first_word_match else 0
        for m in _CAP_TOKEN_RE.finditer(seg):
            if m.start(1) < start_skip:
                continue
            tok = m.group(1)
            if tok in _NON_NAME_CAPS or tok in _STOCK_CAST_SET:
                continue
            found.append(tok)
    return found


# ---------------------------------------------------------------------------
# Probe P1: Formatting & Punctuation Linear + ExtraTrees Probe
# ---------------------------------------------------------------------------


def _status_p1(linear_acc: float) -> str:
    if linear_acc <= 0.53:
        return "PASS"
    if linear_acc <= 0.56:
        return "WARN"
    return "FAIL"


def run_p1(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]] | None = None,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """P1: 20-feature formatting & punctuation probe (linear + ExtraTrees)."""
    if len(train_rows) < 4:
        return {
            "status": "SKIP",
            "reason": f"too few train pairs ({len(train_rows)})",
            "linear_acc": None,
            "extra_trees_acc": None,
            "top_5_features": [],
        }

    f_train_c = np.vstack([extract_surface_features(str(r.get("chosen", ""))) for r in train_rows])
    f_train_r = np.vstack([extract_surface_features(str(r.get("rejected", ""))) for r in train_rows])
    y_train = _orient_labels(len(train_rows), seed=seed)
    sign_train = np.where(y_train == 1, 1.0, -1.0)[:, None]
    x_train = (f_train_c - f_train_r) * sign_train

    def _fit_and_eval(
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_ev: np.ndarray,
        y_ev: np.ndarray,
    ) -> tuple[float, float, np.ndarray]:
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)
        x_ev_s = scaler.transform(x_ev)
        lr = LogisticRegression(max_iter=1000, fit_intercept=False, random_state=seed)
        lr.fit(x_tr_s, y_tr)
        lr_acc = float(np.mean(lr.predict(x_ev_s) == y_ev))

        et = ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
        et.fit(x_tr, y_tr)
        et_acc = float(np.mean(et.predict(x_ev) == y_ev))
        return lr_acc, et_acc, lr.coef_[0]

    if eval_rows is not None and len(eval_rows) >= 2:
        f_eval_c = np.vstack([extract_surface_features(str(r.get("chosen", ""))) for r in eval_rows])
        f_eval_r = np.vstack([extract_surface_features(str(r.get("rejected", ""))) for r in eval_rows])
        y_eval = _orient_labels(len(eval_rows), seed=seed + 1)
        sign_eval = np.where(y_eval == 1, 1.0, -1.0)[:, None]
        x_eval = (f_eval_c - f_eval_r) * sign_eval

        linear_acc, et_acc, coefs = _fit_and_eval(x_train, y_train, x_eval, y_eval)
        mode = "train_eval"
        n_eval = len(eval_rows)
    else:
        groups = [get_pair_group(r, i) for i, r in enumerate(train_rows)]
        splits = _make_group_splits(groups, n_splits=5)
        if not splits:
            return {
                "status": "SKIP",
                "reason": "insufficient groups for 5-fold CV",
                "linear_acc": None,
                "extra_trees_acc": None,
                "top_5_features": [],
            }
        lr_preds = np.zeros(len(train_rows), dtype=np.int64)
        et_preds = np.zeros(len(train_rows), dtype=np.int64)
        coef_list: list[np.ndarray] = []
        for tr_idx, va_idx in splits:
            if len(np.unique(y_train[tr_idx])) < 2:
                lr_preds[va_idx] = y_train[tr_idx][0]
                et_preds[va_idx] = y_train[tr_idx][0]
                continue
            scaler = StandardScaler()
            x_tr_s = scaler.fit_transform(x_train[tr_idx])
            x_va_s = scaler.transform(x_train[va_idx])
            lr = LogisticRegression(max_iter=1000, fit_intercept=False, random_state=seed)
            lr.fit(x_tr_s, y_train[tr_idx])
            lr_preds[va_idx] = lr.predict(x_va_s)
            coef_list.append(lr.coef_[0])

            et = ExtraTreesClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
            et.fit(x_train[tr_idx], y_train[tr_idx])
            et_preds[va_idx] = et.predict(x_train[va_idx])

        linear_acc = float(np.mean(lr_preds == y_train))
        et_acc = float(np.mean(et_preds == y_train))
        coefs = np.mean(coef_list, axis=0) if coef_list else np.zeros(len(FORMAT_FEATURE_NAMES))
        mode = "cv5_group"
        n_eval = len(train_rows)

    order = np.argsort(np.abs(coefs))[::-1][:5]
    top_5 = [
        {"feature": FORMAT_FEATURE_NAMES[idx], "coef": round(float(coefs[idx]), 4)}
        for idx in order
    ]
    return {
        "status": _status_p1(linear_acc),
        "mode": mode,
        "n_train": len(train_rows),
        "n_eval": n_eval,
        "linear_acc": round(linear_acc, 4),
        "extra_trees_acc": round(et_acc, 4),
        "top_5_features": top_5,
        "gate": "linear_acc <= 0.53 (PASS), <= 0.56 (WARN), > 0.56 (FAIL)",
    }


# ---------------------------------------------------------------------------
# Probe P2: TF-IDF Generator / Source-ID Recoverability
# ---------------------------------------------------------------------------


def _expand_sides(rows: Sequence[dict[str, Any]]) -> tuple[list[str], list[str], list[str]]:
    texts: list[str] = []
    sources: list[str] = []
    groups: list[str] = []
    for i, r in enumerate(rows):
        c_src, r_src = get_pair_sources(r)
        grp = get_pair_group(r, i)
        texts.append(str(r.get("chosen", "")))
        sources.append(c_src)
        groups.append(grp)
        texts.append(str(r.get("rejected", "")))
        sources.append(r_src)
        groups.append(grp)
    return texts, sources, groups


def _tfidf_features(
    train_texts: Sequence[str],
    eval_texts: Sequence[str],
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    min_df = 2 if len(train_texts) >= 20 else 1
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
        min_df=min_df,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(1, 2),
        max_features=20000,
        sublinear_tf=True,
        min_df=min_df,
    )
    try:
        x_tr_w = word_vec.fit_transform(train_texts)
        x_ev_w = word_vec.transform(eval_texts)
    except ValueError:
        word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=20000, min_df=1)
        x_tr_w = word_vec.fit_transform(train_texts)
        x_ev_w = word_vec.transform(eval_texts)
    try:
        x_tr_c = char_vec.fit_transform(train_texts)
        x_ev_c = char_vec.transform(eval_texts)
    except ValueError:
        char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2), max_features=20000, min_df=1)
        x_tr_c = char_vec.fit_transform(train_texts)
        x_ev_c = char_vec.transform(eval_texts)
    return sparse.hstack([x_tr_w, x_tr_c]).tocsr(), sparse.hstack([x_ev_w, x_ev_c]).tocsr()


def run_p2(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]] | None = None,
    *,
    p5_balanced: bool | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """P2: TF-IDF char+word (1,2)-gram source-ID recoverability vs majority baseline."""
    tr_texts, tr_sources, tr_groups = _expand_sides(train_rows)
    source_counts = Counter(tr_sources)
    if len(source_counts) < 2:
        return {
            "status": "SKIP",
            "reason": f"only {len(source_counts)} unique source(s) in train",
            "accuracy": None,
            "chance_baseline": 1.0 if source_counts else None,
            "delta_over_chance": 0.0,
            "n_classes": len(source_counts),
            "source_counts": dict(source_counts.most_common()),
        }

    if eval_rows is not None and len(eval_rows) >= 2:
        ev_texts, ev_sources, _ = _expand_sides(eval_rows)
        ev_counts = Counter(ev_sources)
        chance = max(ev_counts.values()) / len(ev_sources)
        x_tr, x_ev = _tfidf_features(tr_texts, ev_texts)
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(x_tr, tr_sources)
        preds = clf.predict(x_ev)
        acc = float(np.mean(preds == np.asarray(ev_sources)))
        mode = "train_eval"
        n_eval = len(ev_sources)
    else:
        chance = max(source_counts.values()) / len(tr_sources)
        splits = _make_group_splits(tr_groups, n_splits=5)
        if not splits:
            return {
                "status": "SKIP",
                "reason": "insufficient groups for 5-fold CV",
                "accuracy": None,
                "chance_baseline": round(chance, 4),
                "delta_over_chance": None,
                "n_classes": len(source_counts),
                "source_counts": dict(source_counts.most_common()),
            }
        y_arr = np.asarray(tr_sources)
        preds = np.empty(len(tr_sources), dtype=object)
        for tr_idx, va_idx in splits:
            tr_sub = [tr_texts[i] for i in tr_idx]
            va_sub = [tr_texts[i] for i in va_idx]
            y_tr = y_arr[tr_idx]
            if len(set(y_tr)) < 2:
                preds[va_idx] = y_tr[0]
                continue
            x_tr, x_va = _tfidf_features(tr_sub, va_sub)
            clf = LogisticRegression(max_iter=1000, random_state=seed)
            clf.fit(x_tr, y_tr)
            preds[va_idx] = clf.predict(x_va)
        acc = float(np.mean(preds == y_arr))
        mode = "cv5_group"
        n_eval = len(tr_sources)

    delta = acc - chance
    if delta <= 0.10:
        status = "PASS"
        note = "Source identity is near chance baseline."
    elif p5_balanced is True:
        status = "PASS"
        note = "High source recoverability is safe because P5 out-of-fold pi(g) priors are balanced in [0.40, 0.60]."
    else:
        status = "WARN" if p5_balanced is None else "FAIL"
        note = (
            "Source identity is strongly recoverable; safe ONLY if P5 out-of-fold pi(g) is balanced in [0.40, 0.60]."
        )

    return {
        "status": status,
        "mode": mode,
        "note": note,
        "n_train_passages": len(tr_texts),
        "n_eval_passages": n_eval,
        "n_classes": len(source_counts),
        "accuracy": round(acc, 4),
        "chance_baseline": round(chance, 4),
        "delta_over_chance": round(delta, 4),
        "p5_balanced": p5_balanced,
        "source_counts": dict(source_counts.most_common(20)),
    }


# ---------------------------------------------------------------------------
# Probe P3: Content-Blind Style + Length Regression
# ---------------------------------------------------------------------------


def _build_p3_matrix(
    rows: Sequence[dict[str, Any]],
    labels: np.ndarray,
    *,
    vocab_sources: list[str] | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build length + LMSYS normalized formatting diffs (+ optional source one-hot diffs)."""
    # Exclude log_word_count (index -1) from formatting diffs since length features cover it.
    fmt_names = FORMAT_FEATURE_NAMES[:-1]
    base_names = ["log_len_a", "log_len_b", "len_diff", "log_ratio"] + [f"lmsys_{n}" for n in fmt_names]

    source_list: list[str] = []
    if vocab_sources is not None:
        source_list = list(vocab_sources)
        names = base_names + [f"src_{s}" for s in source_list]
    else:
        names = base_names
    src_to_idx = {s: i for i, s in enumerate(source_list)}

    n = len(rows)
    x = np.zeros((n, len(names)), dtype=np.float64)
    for i, r in enumerate(rows):
        tc = str(r.get("chosen", ""))
        tr = str(r.get("rejected", ""))
        sc, sr = get_pair_sources(r)
        if labels[i] == 1:
            ta, tb, sa, sb = tc, tr, sc, sr
        else:
            ta, tb, sa, sb = tr, tc, sr, sc

        la = _word_count(ta)
        lb = _word_count(tb)
        log_a = math.log1p(la)
        log_b = math.log1p(lb)
        x[i, 0] = log_a
        x[i, 1] = log_b
        x[i, 2] = log_a - log_b
        x[i, 3] = math.log((la + 1.0) / (lb + 1.0))

        fa = extract_surface_features(ta)[:-1]
        fb = extract_surface_features(tb)[:-1]
        x[i, 4 : 4 + len(fmt_names)] = (fa - fb) / (fa + fb + _EPS)

        if vocab_sources is not None:
            offset = 4 + len(fmt_names)
            if sa in src_to_idx:
                x[i, offset + src_to_idx[sa]] += 1.0
            if sb in src_to_idx:
                x[i, offset + src_to_idx[sb]] -= 1.0

    return x, names, labels


def _status_p3(acc: float) -> str:
    if acc <= 0.54:
        return "PASS"
    if acc <= 0.57:
        return "WARN"
    return "FAIL"


def run_p3(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]] | None = None,
    *,
    include_source_ids: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """P3: Content-blind length + LMSYS-style normalized formatting regression."""
    if len(train_rows) < 4:
        return {
            "status": "SKIP",
            "reason": f"too few train pairs ({len(train_rows)})",
            "accuracy": None,
            "accuracy_with_sources": None,
            "top_coefficients": [],
        }

    y_train = _orient_labels(len(train_rows), seed=seed)
    all_train_sources = sorted({s for r in train_rows for s in get_pair_sources(r)})
    vocab_sources = all_train_sources if len(all_train_sources) >= 2 else None

    x_tr_base, base_names, _ = _build_p3_matrix(train_rows, y_train, vocab_sources=None)
    x_tr_src, src_names, _ = (
        _build_p3_matrix(train_rows, y_train, vocab_sources=vocab_sources)
        if vocab_sources is not None
        else (x_tr_base, base_names, y_train)
    )

    def _fit_predict_pair(
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_ev: np.ndarray,
        y_ev: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)
        x_ev_s = scaler.transform(x_ev)
        lr = LogisticRegression(max_iter=1000, random_state=seed)
        lr.fit(x_tr_s, y_tr)
        return float(np.mean(lr.predict(x_ev_s) == y_ev)), lr.coef_[0]

    if eval_rows is not None and len(eval_rows) >= 2:
        y_eval = _orient_labels(len(eval_rows), seed=seed + 1)
        x_ev_base, _, _ = _build_p3_matrix(eval_rows, y_eval, vocab_sources=None)
        acc_base, coef_base = _fit_predict_pair(x_tr_base, y_train, x_ev_base, y_eval)
        if vocab_sources is not None:
            x_ev_src, _, _ = _build_p3_matrix(eval_rows, y_eval, vocab_sources=vocab_sources)
            acc_src, coef_src = _fit_predict_pair(x_tr_src, y_train, x_ev_src, y_eval)
        else:
            acc_src, coef_src = acc_base, coef_base
        mode = "train_eval"
        n_eval = len(eval_rows)
    else:
        groups = [get_pair_group(r, i) for i, r in enumerate(train_rows)]
        splits = _make_group_splits(groups, n_splits=5)
        if not splits:
            return {
                "status": "SKIP",
                "reason": "insufficient groups for 5-fold CV",
                "accuracy": None,
                "accuracy_with_sources": None,
                "top_coefficients": [],
            }

        def _cv_run(x_mat: np.ndarray) -> tuple[float, np.ndarray]:
            preds = np.zeros(len(train_rows), dtype=np.int64)
            coefs: list[np.ndarray] = []
            for tr_idx, va_idx in splits:
                if len(np.unique(y_train[tr_idx])) < 2:
                    preds[va_idx] = y_train[tr_idx][0]
                    continue
                scaler = StandardScaler()
                x_t = scaler.fit_transform(x_mat[tr_idx])
                x_v = scaler.transform(x_mat[va_idx])
                lr = LogisticRegression(max_iter=1000, random_state=seed)
                lr.fit(x_t, y_train[tr_idx])
                preds[va_idx] = lr.predict(x_v)
                coefs.append(lr.coef_[0])
            mean_coef = np.mean(coefs, axis=0) if coefs else np.zeros(x_mat.shape[1])
            return float(np.mean(preds == y_train)), mean_coef

        acc_base, coef_base = _cv_run(x_tr_base)
        if vocab_sources is not None:
            acc_src, coef_src = _cv_run(x_tr_src)
        else:
            acc_src, coef_src = acc_base, coef_base
        mode = "cv5_group"
        n_eval = len(train_rows)

    primary_acc = acc_src if include_source_ids else acc_base
    primary_coef = coef_src if include_source_ids else coef_base
    primary_names = src_names if include_source_ids else base_names
    order = np.argsort(np.abs(primary_coef))[::-1][:8]
    top_coefs = [
        {"feature": primary_names[i], "coef": round(float(primary_coef[i]), 4)}
        for i in order
    ]
    return {
        "status": _status_p3(primary_acc),
        "mode": mode,
        "include_source_ids": include_source_ids,
        "n_train": len(train_rows),
        "n_eval": n_eval,
        "accuracy": round(acc_base, 4),
        "accuracy_with_sources": round(acc_src, 4) if vocab_sources is not None else None,
        "top_coefficients": top_coefs,
        "gate": "accuracy <= 0.54 (PASS), <= 0.57 (WARN), > 0.57 (FAIL)",
    }


# ---------------------------------------------------------------------------
# Probe P4: Proper-Noun / Cast-Name PMI & Proper-Noun-Only Linear Probe
# ---------------------------------------------------------------------------


def run_p4(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]] | None = None,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """P4: Proper-noun / stock cast-name PMI skew & BoW-only linear probe."""
    if len(train_rows) < 4:
        return {
            "status": "SKIP",
            "reason": f"too few train pairs ({len(train_rows)})",
            "probe_acc": None,
            "any_name_over_2x_min5": False,
            "skewed_names_over_2x": [],
            "top_skewed_names": [],
            "stock_cast_stats": [],
        }

    # Compute per-name PMI / skew on train rows.
    chosen_doc_counts: Counter[str] = Counter()
    rejected_doc_counts: Counter[str] = Counter()
    train_noun_dicts_c: list[dict[str, float]] = []
    train_noun_dicts_r: list[dict[str, float]] = []

    for r in train_rows:
        nc = extract_proper_nouns(str(r.get("chosen", "")))
        nr = extract_proper_nouns(str(r.get("rejected", "")))
        for tok in set(nc):
            chosen_doc_counts[tok] += 1
        for tok in set(nr):
            rejected_doc_counts[tok] += 1
        train_noun_dicts_c.append(dict(Counter(nc)))
        train_noun_dicts_r.append(dict(Counter(nr)))

    n_pairs = len(train_rows)
    all_names = sorted(set(chosen_doc_counts) | set(rejected_doc_counts))
    name_stats: list[dict[str, Any]] = []
    for name in all_names:
        c_cnt = chosen_doc_counts[name]
        r_cnt = rejected_doc_counts[name]
        total = c_cnt + r_cnt
        # Laplace smoothing avoids div-by-zero when a name appears on only one side.
        c_rate = (c_cnt + 0.5) / (n_pairs + 1.0)
        r_rate = (r_cnt + 0.5) / (n_pairs + 1.0)
        ratio = max(c_rate / r_rate, r_rate / c_rate)
        favored = "chosen" if c_cnt >= r_cnt else "rejected"
        avg_rate = 0.5 * (c_rate + r_rate)
        pmi = math.log2(c_rate / avg_rate) if avg_rate > 0 else 0.0
        name_stats.append(
            {
                "name": name,
                "is_stock_cast": name in _STOCK_CAST_SET,
                "chosen_docs": c_cnt,
                "rejected_docs": r_cnt,
                "total_docs": total,
                "chosen_rate": round(c_cnt / n_pairs, 4),
                "rejected_rate": round(r_cnt / n_pairs, 4),
                "skew_ratio": round(ratio, 3),
                "pmi_chosen": round(pmi, 4),
                "favored": favored,
            }
        )

    eligible_stats = [s for s in name_stats if s["total_docs"] >= 5]
    eligible_stats.sort(key=lambda s: (s["skew_ratio"], s["total_docs"]), reverse=True)
    skewed_over_2x = [s for s in eligible_stats if s["skew_ratio"] > 2.0]
    stock_stats = [s for s in name_stats if s["is_stock_cast"]]
    stock_stats.sort(key=lambda s: (s["total_docs"], s["skew_ratio"]), reverse=True)

    # Proper-noun-only BoW linear probe.
    y_train = _orient_labels(len(train_rows), seed=seed)

    def _diff_dicts(
        dc_list: Sequence[dict[str, float]],
        dr_list: Sequence[dict[str, float]],
        labels: np.ndarray,
    ) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for dc, dr, lbl in zip(dc_list, dr_list, labels):
            keys = set(dc) | set(dr)
            sign = 1.0 if lbl == 1 else -1.0
            out.append({k: sign * (dc.get(k, 0.0) - dr.get(k, 0.0)) for k in keys})
        return out

    train_diffs = _diff_dicts(train_noun_dicts_c, train_noun_dicts_r, y_train)
    if not any(train_diffs):
        return {
            "status": "PASS",
            "mode": "no_proper_nouns",
            "n_train": len(train_rows),
            "n_eval": len(eval_rows) if eval_rows is not None else len(train_rows),
            "probe_acc": 0.5,
            "any_name_over_2x_min5": False,
            "n_skewed_names_over_2x": 0,
            "skewed_names_over_2x": [],
            "top_skewed_names": [],
            "stock_cast_stats": stock_stats,
            "gate": "probe_acc <= 0.53 and no name > 2.0x skew with >= 5 occurrences",
        }

    if eval_rows is not None and len(eval_rows) >= 2:
        y_eval = _orient_labels(len(eval_rows), seed=seed + 1)
        eval_dc = [dict(Counter(extract_proper_nouns(str(r.get("chosen", ""))))) for r in eval_rows]
        eval_dr = [dict(Counter(extract_proper_nouns(str(r.get("rejected", ""))))) for r in eval_rows]
        eval_diffs = _diff_dicts(eval_dc, eval_dr, y_eval)
        vec = DictVectorizer(sparse=True)
        x_tr = vec.fit_transform(train_diffs)
        x_ev = vec.transform(eval_diffs)
        if x_tr.shape[1] == 0:
            probe_acc = 0.5
        else:
            lr = LogisticRegression(max_iter=1000, fit_intercept=False, random_state=seed)
            lr.fit(x_tr, y_train)
            probe_acc = float(np.mean(lr.predict(x_ev) == y_eval))
        mode = "train_eval"
        n_eval = len(eval_rows)
    else:
        groups = [get_pair_group(r, i) for i, r in enumerate(train_rows)]
        splits = _make_group_splits(groups, n_splits=5)
        if not splits:
            return {
                "status": "SKIP",
                "reason": "insufficient groups for 5-fold CV",
                "probe_acc": None,
                "any_name_over_2x_min5": bool(skewed_over_2x),
                "n_skewed_names_over_2x": len(skewed_over_2x),
                "skewed_names_over_2x": skewed_over_2x[:15],
                "top_skewed_names": eligible_stats[:15],
                "stock_cast_stats": stock_stats,
            }
        preds = np.zeros(len(train_rows), dtype=np.int64)
        for tr_idx, va_idx in splits:
            if len(np.unique(y_train[tr_idx])) < 2:
                preds[va_idx] = y_train[tr_idx][0]
                continue
            tr_sub = [train_diffs[i] for i in tr_idx]
            va_sub = [train_diffs[i] for i in va_idx]
            if not any(tr_sub):
                preds[va_idx] = 0
                continue
            vec = DictVectorizer(sparse=True)
            x_tr = vec.fit_transform(tr_sub)
            x_va = vec.transform(va_sub)
            if x_tr.shape[1] == 0:
                preds[va_idx] = 0
                continue
            lr = LogisticRegression(max_iter=1000, fit_intercept=False, random_state=seed)
            lr.fit(x_tr, y_train[tr_idx])
            preds[va_idx] = lr.predict(x_va)
        probe_acc = float(np.mean(preds == y_train))
        mode = "cv5_group"
        n_eval = len(train_rows)

    any_over_2x = len(skewed_over_2x) > 0
    if probe_acc > 0.56 or any_over_2x:
        status = "FAIL"
    elif probe_acc > 0.53:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "status": status,
        "mode": mode,
        "n_train": len(train_rows),
        "n_eval": n_eval,
        "probe_acc": round(probe_acc, 4),
        "any_name_over_2x_min5": any_over_2x,
        "n_skewed_names_over_2x": len(skewed_over_2x),
        "skewed_names_over_2x": skewed_over_2x[:15],
        "top_skewed_names": eligible_stats[:15],
        "stock_cast_stats": stock_stats,
        "gate": "probe_acc <= 0.53 (PASS) and no name > 2.0x skew with >= 5 occurrences",
    }


# ---------------------------------------------------------------------------
# Probe P5: Out-of-Fold Per-Generator Win-Rate Prior pi(g)
# ---------------------------------------------------------------------------


def _count_source_outcomes(rows: Sequence[dict[str, Any]]) -> tuple[Counter[str], Counter[str]]:
    wins: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    for r in rows:
        cs, rs = get_pair_sources(r)
        wins[cs] += 1
        totals[cs] += 1
        totals[rs] += 1
    return wins, totals


def _compute_oof_p5_on_train(rows: Sequence[dict[str, Any]], *, n_splits: int = 5) -> dict[str, Any]:
    """Compute strictly out-of-fold per-generator win-rate priors pi(g) via group-aware K-fold."""
    if not rows:
        return {"status": "SKIP", "reason": "no rows", "balanced": None, "sources": []}

    groups = [get_pair_group(r, i) for i, r in enumerate(rows)]
    splits = _make_group_splits(groups, n_splits=n_splits)
    if not splits:
        return {
            "status": "SKIP",
            "reason": "insufficient groups for out-of-fold P5",
            "balanced": None,
            "sources": [],
        }

    # Accumulate out-of-fold prior estimates per source and counter-stereotypical counts.
    src_oof_sum: defaultdict[str, float] = defaultdict(float)
    src_oof_cnt: Counter[str] = Counter()
    global_wins, global_totals = _count_source_outcomes(rows)

    n_counter = 0
    n_stereo = 0
    n_tied = 0

    for tr_idx, va_idx in splits:
        tr_wins, tr_totals = _count_source_outcomes([rows[i] for i in tr_idx])

        def _pi_tr(src: str) -> float:
            tot = tr_totals.get(src, 0)
            return (tr_wins.get(src, 0) / tot) if tot > 0 else 0.5

        for idx in va_idx:
            cs, rs = get_pair_sources(rows[idx])
            pi_c = _pi_tr(cs)
            pi_r = _pi_tr(rs)
            src_oof_sum[cs] += pi_c
            src_oof_cnt[cs] += 1
            src_oof_sum[rs] += pi_r
            src_oof_cnt[rs] += 1
            if pi_c < pi_r:
                n_counter += 1
            elif pi_c > pi_r:
                n_stereo += 1
            else:
                n_tied += 1

    return _finalize_p5(
        src_oof_sum=src_oof_sum,
        src_oof_cnt=src_oof_cnt,
        global_wins=global_wins,
        global_totals=global_totals,
        n_pairs=len(rows),
        n_counter=n_counter,
        n_stereo=n_stereo,
        n_tied=n_tied,
        mode="cv5_group_oof",
    )


def _compute_oof_p5_train_to_eval(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate out-of-fold priors learned strictly on train_rows against eval_rows."""
    if not train_rows or not eval_rows:
        return {"status": "SKIP", "reason": "empty train or eval", "balanced": None, "sources": []}

    tr_wins, tr_totals = _count_source_outcomes(train_rows)
    ev_wins, ev_totals = _count_source_outcomes(eval_rows)

    def _pi_tr(src: str) -> float:
        tot = tr_totals.get(src, 0)
        return (tr_wins.get(src, 0) / tot) if tot > 0 else 0.5

    src_oof_sum: defaultdict[str, float] = defaultdict(float)
    src_oof_cnt: Counter[str] = Counter()
    n_counter = 0
    n_stereo = 0
    n_tied = 0

    for r in eval_rows:
        cs, rs = get_pair_sources(r)
        pi_c = _pi_tr(cs)
        pi_r = _pi_tr(rs)
        src_oof_sum[cs] += pi_c
        src_oof_cnt[cs] += 1
        src_oof_sum[rs] += pi_r
        src_oof_cnt[rs] += 1
        if pi_c < pi_r:
            n_counter += 1
        elif pi_c > pi_r:
            n_stereo += 1
        else:
            n_tied += 1

    return _finalize_p5(
        src_oof_sum=src_oof_sum,
        src_oof_cnt=src_oof_cnt,
        global_wins=ev_wins,
        global_totals=ev_totals,
        n_pairs=len(eval_rows),
        n_counter=n_counter,
        n_stereo=n_stereo,
        n_tied=n_tied,
        mode="train_to_eval_oof",
    )


def _finalize_p5(
    *,
    src_oof_sum: dict[str, float],
    src_oof_cnt: Counter[str],
    global_wins: Counter[str],
    global_totals: Counter[str],
    n_pairs: int,
    n_counter: int,
    n_stereo: int,
    n_tied: int,
    mode: str,
) -> dict[str, Any]:
    sources_table: list[dict[str, Any]] = []
    for src, total in sorted(global_totals.items(), key=lambda kv: (-kv[1], kv[0])):
        cnt = src_oof_cnt.get(src, 0)
        pi_oof = (src_oof_sum[src] / cnt) if cnt > 0 else 0.5
        wins = global_wins.get(src, 0)
        losses = total - wins
        sources_table.append(
            {
                "source": src,
                "wins": wins,
                "losses": losses,
                "total": total,
                "pi_oof": round(pi_oof, 4),
                "in_band": 0.40 <= pi_oof <= 0.60,
            }
        )

    checked = [s for s in sources_table if s["total"] >= 20]
    if not checked:
        status = "SKIP"
        balanced: bool | None = None
    else:
        balanced = all(s["in_band"] for s in checked)
        status = "PASS" if balanced else "FAIL"

    return {
        "status": status,
        "mode": mode,
        "n_pairs": n_pairs,
        "n_sources": len(sources_table),
        "n_sources_checked_min20": len(checked),
        "balanced": balanced,
        "counter_stereotypical_count": n_counter,
        "counter_stereotypical_frac": round(n_counter / n_pairs, 4) if n_pairs else 0.0,
        "stereotypical_count": n_stereo,
        "stereotypical_frac": round(n_stereo / n_pairs, 4) if n_pairs else 0.0,
        "tied_count": n_tied,
        "tied_frac": round(n_tied / n_pairs, 4) if n_pairs else 0.0,
        "sources": sources_table,
        "gate": "all sources with n >= 20 satisfy 0.40 <= pi_oof(g) <= 0.60",
    }


def run_p5(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """P5: Out-of-fold per-generator win-rate prior pi(g) & counter-stereotypical slice."""
    train_oof = _compute_oof_p5_on_train(train_rows, n_splits=5)
    if eval_rows is not None and len(eval_rows) >= 1:
        train_groups = {get_pair_group(r, i) for i, r in enumerate(train_rows) if r.get("group_id") or r.get("pair_id")}
        if any(get_pair_group(r, i) in train_groups for i, r in enumerate(eval_rows) if r.get("group_id") or r.get("pair_id")):
            raise ValueError("P5 train/eval group overlap: cannot estimate out-of-fold priors")
        eval_oof = _compute_oof_p5_train_to_eval(train_rows, eval_rows)
        # A small eval split can omit even heavily skewed training generators.
        primary = train_oof if train_oof["status"] == "FAIL" or eval_oof["status"] == "SKIP" else eval_oof
        return {**primary, "eval_oof": eval_oof, "train_oof": train_oof}
    return {**train_oof, "train_oof": train_oof}


# ---------------------------------------------------------------------------
# Suite runner & report rendering
# ---------------------------------------------------------------------------


def run_suite_on_slice(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]] | None = None,
    *,
    include_source_ids: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run probes P1-P5 on a single dataset slice (overall or one bucket)."""
    p5 = run_p5(train_rows, eval_rows)
    p1 = run_p1(train_rows, eval_rows, seed=seed)
    p2 = run_p2(train_rows, eval_rows, p5_balanced=p5.get("balanced"), seed=seed)
    p3 = run_p3(train_rows, eval_rows, include_source_ids=include_source_ids, seed=seed)
    p4 = run_p4(train_rows, eval_rows, seed=seed)
    return {
        "n_train": len(train_rows),
        "n_eval": len(eval_rows) if eval_rows is not None else 0,
        "P1": p1,
        "P2": p2,
        "P3": p3,
        "P4": p4,
        "P5": p5,
    }


def run_data_probes(
    train_rows: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]] | None = None,
    *,
    include_source_ids: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run probes P1-P5 overall and per bucket."""
    overall = run_suite_on_slice(
        train_rows,
        eval_rows,
        include_source_ids=include_source_ids,
        seed=seed,
    )
    train_buckets: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        train_buckets[str(r.get("bucket", "unknown"))].append(r)
    eval_buckets: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    if eval_rows is not None:
        for r in eval_rows:
            eval_buckets[str(r.get("bucket", "unknown"))].append(r)

    buckets: dict[str, Any] = {}
    for b in sorted(train_buckets):
        ev_b = eval_buckets.get(b) if eval_rows is not None else None
        if eval_rows is not None and not ev_b:
            ev_b = None
        buckets[b] = run_suite_on_slice(
            train_buckets[b],
            ev_b,
            include_source_ids=include_source_ids,
            seed=seed,
        )

    return {
        "n_train": len(train_rows),
        "n_eval": len(eval_rows) if eval_rows is not None else 0,
        "overall": overall,
        "buckets": buckets,
    }


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.2f}%"


def render_markdown_report(report: dict[str, Any], *, train_path: str = "", eval_path: str = "") -> str:
    """Render a plain-English Markdown summary of probes P1-P5."""
    ov = report["overall"]
    lines: list[str] = [
        "# Data-Side Shortcut Audit (P1-P5)",
        "",
        f"- **Train:** `{train_path}` ({report['n_train']} pairs)" if train_path else f"- **Train:** {report['n_train']} pairs",
    ]
    if eval_path or report["n_eval"]:
        lines.append(f"- **Eval:** `{eval_path}` ({report['n_eval']} pairs)" if eval_path else f"- **Eval:** {report['n_eval']} pairs")
    else:
        lines.append("- **Eval:** omitted (5-fold group-aware CV on train)")

    lines.extend(
        [
            "",
            "## Overall Summary",
            "",
            "| Probe | Description | Metric | Status | Gate |",
            "|---|---|---|---|---|",
            f"| **P1** | Formatting & punctuation (20 features, 0 words) | linear `{_fmt_pct(ov['P1'].get('linear_acc'))}`, ET `{_fmt_pct(ov['P1'].get('extra_trees_acc'))}` | **{ov['P1']['status']}** | linear <= 53% (warn <= 56%) |",
            f"| **P2** | TF-IDF source-ID recoverability | `{_fmt_pct(ov['P2'].get('accuracy'))}` vs chance `{_fmt_pct(ov['P2'].get('chance_baseline'))}` | **{ov['P2']['status']}** | safe if delta <= 10% or P5 balanced |",
            f"| **P3** | Content-blind style + length regression | `{_fmt_pct(ov['P3'].get('accuracy'))}` (w/ sources `{_fmt_pct(ov['P3'].get('accuracy_with_sources'))}`) | **{ov['P3']['status']}** | <= 54% (warn <= 57%) |",
            f"| **P4** | Proper-noun / stock cast-name leak | probe `{_fmt_pct(ov['P4'].get('probe_acc'))}`, skewed >2x (n>=5): `{ov['P4'].get('n_skewed_names_over_2x', 0)}` | **{ov['P4']['status']}** | probe <= 53% & 0 names > 2x |",
            f"| **P5** | Out-of-fold generator win-rate prior pi(g) | balanced: `{ov['P5'].get('balanced')}`, counter-stereo: `{ov['P5'].get('counter_stereotypical_count', 0)}` ({_fmt_pct(ov['P5'].get('counter_stereotypical_frac'))}) | **{ov['P5']['status']}** | all n>=20 in [0.40, 0.60] |",
            "",
            "## Probe Details (Overall)",
            "",
            "### P1 — Formatting & Punctuation",
            f"- Status: **{ov['P1']['status']}** (mode: `{ov['P1'].get('mode', 'n/a')}`)",
            f"- Linear acc: `{_fmt_pct(ov['P1'].get('linear_acc'))}`, ExtraTrees acc: `{_fmt_pct(ov['P1'].get('extra_trees_acc'))}`",
            "- Top 5 features: " + ", ".join(f"`{f['feature']}` ({f['coef']:+.3f})" for f in ov["P1"].get("top_5_features", [])),
            "",
            "### P2 — TF-IDF Source-ID Recoverability",
            f"- Status: **{ov['P2']['status']}** (mode: `{ov['P2'].get('mode', 'n/a')}`)",
            f"- Accuracy: `{_fmt_pct(ov['P2'].get('accuracy'))}` vs majority-class chance `{_fmt_pct(ov['P2'].get('chance_baseline'))}` ({ov['P2'].get('n_classes', 0)} classes)",
            f"- Note: {ov['P2'].get('note', ov['P2'].get('reason', ''))}",
            "",
            "### P3 — Content-Blind Style + Length Regression",
            f"- Status: **{ov['P3']['status']}** (mode: `{ov['P3'].get('mode', 'n/a')}`)",
            f"- Accuracy: `{_fmt_pct(ov['P3'].get('accuracy'))}`; with one-hot source IDs: `{_fmt_pct(ov['P3'].get('accuracy_with_sources'))}`",
            "- Top coefficients: " + ", ".join(f"`{f['feature']}` ({f['coef']:+.3f})" for f in ov["P3"].get("top_coefficients", [])),
            "",
            "### P4 — Proper-Noun & Stock Cast-Name Leak",
            f"- Status: **{ov['P4']['status']}** (mode: `{ov['P4'].get('mode', 'n/a')}`)",
            f"- Proper-noun BoW probe acc: `{_fmt_pct(ov['P4'].get('probe_acc'))}`",
            f"- Names exceeding 2.0x skew (n >= 5): `{ov['P4'].get('n_skewed_names_over_2x', 0)}`",
        ]
    )
    top_skew = ov["P4"].get("top_skewed_names", [])[:10]
    if top_skew:
        lines.extend(
            [
                "",
                "| Name | Stock Cast | Chosen Docs | Rejected Docs | Skew Ratio | Favored |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for s in top_skew:
            lines.append(
                f"| `{s['name']}` | {'yes' if s['is_stock_cast'] else 'no'} | {s['chosen_docs']} | {s['rejected_docs']} | {s['skew_ratio']:.2f}x | {s['favored']} |"
            )

    lines.extend(
        [
            "",
            "### P5 — Out-of-Fold Generator Win-Rate Prior pi(g)",
            f"- Status: **{ov['P5']['status']}** (mode: `{ov['P5'].get('mode', 'n/a')}`)",
            f"- Counter-stereotypical pairs: `{ov['P5'].get('counter_stereotypical_count', 0)}` / `{ov['P5'].get('n_pairs', 0)}` ({_fmt_pct(ov['P5'].get('counter_stereotypical_frac'))})",
            f"- Stereotypical pairs: `{ov['P5'].get('stereotypical_count', 0)}` ({_fmt_pct(ov['P5'].get('stereotypical_frac'))}); tied/neutral: `{ov['P5'].get('tied_count', 0)}` ({_fmt_pct(ov['P5'].get('tied_frac'))})",
            "",
            "| Source | Wins | Losses | Total | OOF pi(g) | In [0.40, 0.60] |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for s in ov["P5"].get("sources", [])[:25]:
        in_band_str = "yes" if s["in_band"] else "**NO**"
        if s["total"] < 20:
            in_band_str = "n<20"
        lines.append(f"| `{s['source']}` | {s['wins']} | {s['losses']} | {s['total']} | {s['pi_oof']:.3f} | {in_band_str} |")

    if report.get("buckets"):
        lines.extend(
            [
                "",
                "## Per-Bucket Summary",
                "",
                "| Bucket | n_train | n_eval | P1 (lin / ET) | P2 (acc / ch) | P3 | P4 (probe / >2x) | P5 (counter-stereo) |",
                "|---|---:|---:|---|---|---|---|---|",
            ]
        )
        for b, res in report["buckets"].items():
            lines.append(
                f"| `{b}` | {res['n_train']} | {res['n_eval']} "
                f"| {res['P1']['status']} ({_fmt_pct(res['P1'].get('linear_acc'))} / {_fmt_pct(res['P1'].get('extra_trees_acc'))}) "
                f"| {res['P2']['status']} ({_fmt_pct(res['P2'].get('accuracy'))} / {_fmt_pct(res['P2'].get('chance_baseline'))}) "
                f"| {res['P3']['status']} ({_fmt_pct(res['P3'].get('accuracy'))}) "
                f"| {res['P4']['status']} ({_fmt_pct(res['P4'].get('probe_acc'))} / {res['P4'].get('n_skewed_names_over_2x', 0)}) "
                f"| {res['P5']['status']} ({_fmt_pct(res['P5'].get('counter_stereotypical_frac'))}) |"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only Data-Side Shortcut Audit (P1-P5).")
    parser.add_argument("--train", type=Path, required=True, help="Path to train_pairs.jsonl")
    parser.add_argument("--eval", type=Path, default=None, help="Optional held-out eval/calib JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for report JSON and README.md")
    parser.add_argument("--include-source-ids", action="store_true", help="Gate P3 with one-hot source IDs included")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    args = parser.parse_args(argv)

    train_rows = load_pairs(args.train)
    eval_rows = load_pairs(args.eval) if args.eval is not None else None

    report = run_data_probes(
        train_rows,
        eval_rows,
        include_source_ids=args.include_source_ids,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "data_probes_report.json"
    md_path = args.output_dir / "README.md"

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(
        render_markdown_report(
            report,
            train_path=str(args.train),
            eval_path=str(args.eval) if args.eval is not None else "",
        ),
        encoding="utf-8",
    )
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

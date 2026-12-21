"""Build-time quality gates for pairwise judge datasets: source residue and 8-gram leakage."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

import numpy as np

FORMATTING_FEATURE_NAMES: tuple[str, ...] = (
    "emdash",
    "dblhyph",
    "curly",
    "straightq",
    "ellipsis",
    "*ital*",
    "_ital_",
    "detached",
    "dblspace",
    "script",
    "hardwrap",
    "semicolon",
    "brackets",
    "digits",
    "paralen",
    "paravar",
    "endpunct",
    "!",
    "entity",
    "len",
)

PROSE_BUCKETS: tuple[str, ...] = ("prose_narration", "prose_dialogue")

_WORD_RE = re.compile(r"[a-z']+")
_PARA_SPLIT_RE = re.compile(r"\n\s*\n+")
_FEAT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile("—"),
    re.compile(r"--+"),
    re.compile(r"[“”‘’]"),
    re.compile(r"[\"']"),
    re.compile(r"\.\.\.|…"),
    re.compile(r"\*[^*\n]+\*"),
    re.compile(r"_[^_\n]+_"),
    re.compile(r"\w [.,](?=\s|$)"),
    re.compile(r"[.!?]  +"),
    re.compile(r'(?m)^[A-Z][\w .\'#]{1,30}(?: \([^)]*\))?: "'),
    re.compile(r"[a-z,]\n[a-z]"),
    re.compile(r"[;:]"),
    re.compile(r"[()\[\]<>|]"),
    re.compile(r"\d"),
    re.compile(r"!"),
    re.compile(r"&\w+;|x200B"),
)


def extract_formatting_features(text: str) -> np.ndarray:
    """Extract the 20 surface/formatting features used by the linear formatting probe."""
    w = max(1, len(text.split()))
    scale = 100.0 / w
    paras = [p for p in _PARA_SPLIT_RE.split(text) if p.strip()] or [text]
    pl = [max(1, len(p.split())) for p in paras]
    mean_pl = float(np.mean(pl))
    std_pl = float(np.std(pl))
    end_punct = float(text.rstrip()[-1:] in '.!?"”*')

    counts = [len(pat.findall(text)) * scale for pat in _FEAT_PATTERNS]
    return np.array(
        [
            counts[0],   # emdash
            counts[1],   # dblhyph
            counts[2],   # curly
            counts[3],   # straightq
            counts[4],   # ellipsis
            counts[5],   # *ital*
            counts[6],   # _ital_
            counts[7],   # detached
            counts[8],   # dblspace
            counts[9],   # script
            counts[10],  # hardwrap
            counts[11],  # semicolon
            counts[12],  # brackets
            counts[13],  # digits
            float(np.log(mean_pl)),
            std_pl / mean_pl,
            end_punct,
            counts[14],  # !
            counts[15],  # entity
            float(np.log(w)),
        ],
        dtype=np.float64,
    )


def fit_formatting_probe(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    steps: int = 3000,
    lr: float = 0.3,
    l2: float = 1e-3,
) -> dict[str, Any]:
    """Train an L2-regularized linear probe on formatting diffs (`chosen - rejected`) and score on `eval_rows`."""
    if not train_rows or not eval_rows:
        return {
            "n_train": len(train_rows),
            "n_eval": len(eval_rows),
            "accuracy": None,
            "top_features": [],
        }

    x_train = np.array(
        [extract_formatting_features(r["chosen"]) - extract_formatting_features(r["rejected"]) for r in train_rows],
        dtype=np.float64,
    )
    x_eval = np.array(
        [extract_formatting_features(r["chosen"]) - extract_formatting_features(r["rejected"]) for r in eval_rows],
        dtype=np.float64,
    )
    std = x_train.std(axis=0) + 1e-6
    x_train = np.clip(x_train / std, -4.0, 4.0)
    x_eval = np.clip(x_eval / std, -4.0, 4.0)

    w = np.zeros(x_train.shape[1], dtype=np.float64)
    n = float(len(x_train))
    for _ in range(steps):
        logits = np.clip(x_train @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = ((1.0 - p) @ x_train) / n - l2 * w
        w += lr * grad

    acc = float((x_eval @ w > 0.0).mean())
    ranked = sorted(
        zip(w.tolist(), FORMATTING_FEATURE_NAMES),
        key=lambda item: -abs(item[0]),
    )
    top_features = [[name, round(weight, 3)] for weight, name in ranked[:5] if abs(weight) > 1e-4]
    return {
        "n_train": len(train_rows),
        "n_eval": len(eval_rows),
        "accuracy": round(acc, 4),
        "top_features": top_features,
    }


def _slice_key(row: dict[str, Any]) -> str:
    bkt = str(row.get("bucket") or "")
    sub = str(row.get("subsource") or "")
    if bkt in ("craft_quality", "continuity"):
        return "lamp" if sub.startswith("lamp") else sub
    return bkt


# Detect artifacts directly. Punctuation frequencies also vary between human
# authors, so probe accuracy below is diagnostic, never a cleanliness test.
_RESIDUE = {
    "double_space": re.compile(r"[ \t]{2,}"),
    "detached_punctuation": re.compile(r"""[\w*][ \t]+[.,!?](?=\s|$|["'])"""),
    "broken_title": re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Prof|Capt|Sgt|Lt|Gen|Rev|Col|Sr|Jr)\.\s*\n\s*[A-Z]"),
    "divider": re.compile(r"(?m)^[ \t]*\\?(?:[-=*_~]{3,}|—|(?:\*[ \t]+){2,}\*)[ \t]*$"),
    "entity": re.compile(r"&(?:#\d+|#[xX][\da-fA-F]+|\w+);|x200B|[\u200b-\u200d\ufeff]"),
    "hard_wrap": re.compile(r"[a-z,;—-]\n[a-z]"),
    "curly_quote": re.compile(r"[“”„‘’‚]"),
    "ellipsis": re.compile(r"…|\.\s+\.\s+\."),
    "underscore_italic": re.compile(r"(?<!\w)_[^_\n]+_(?!\w)"),
    "dash": re.compile(r"--|–|[ \t]—|—[ \t]"),
}


def check_source_residue(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """At most 1% of passages may contain each artifact, separately per split, bucket and side."""
    rates = {}
    failures = []
    for split, rows in splits.items():
        for bucket in PROSE_BUCKETS:
            subset = [r for r in rows if r["bucket"] == bucket]
            for side in ("chosen", "rejected"):
                key = f"{split}/{bucket}/{side}"
                if not subset:
                    failures.append(f"{key}: no passages")
                    continue
                rates[key] = {}
                for name, pattern in _RESIDUE.items():
                    hits = sum(bool(pattern.search(r[side])) for r in subset)
                    rates[key][name] = hits / len(subset)
                    if hits * 100 > len(subset):
                        failures.append(f"{key}/{name}: {hits}/{len(subset)}")
    return {"threshold": 0.01, "rates": rates, "passed": not failures, "failures": failures}


def _human_control(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Pair LitBench with the closest unused RoyalRoad passage within the prose length cap."""
    pool = [r for r in rows if r["chosen_source"] == "royalroad"]
    pairs = []
    for r in rows:
        if r["chosen_source"] != "litbench" or not pool:
            continue
        words = r["chosen_words"]

        def distance(other: dict[str, Any]) -> float:
            n = other["chosen_words"]
            return abs(words - n) / max(words, n)

        other = min(pool, key=distance)
        if distance(other) <= 0.15:
            pool.remove(other)
            pairs.append({"chosen": r["chosen"], "rejected": other["chosen"]})
    return pairs


def _ngrams(text: str) -> Iterable[str]:
    # sklearn's built-in char analyzer collapses whitespace runs.
    text = re.sub(r"\w+", "", text)
    for n in range(1, 6):
        for i in range(len(text) - n + 1):
            yield text[i : i + n]


def _prose_probes(train: list[dict[str, Any]], calib: list[dict[str, Any]]) -> dict[str, Any]:
    from scipy.sparse import vstack
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    result = fit_formatting_probe(train, calib)
    if not train or not calib:
        return result
    texts = [r[side] for r in train + calib for side in ("chosen", "rejected")]
    n = len(train)
    features = np.array([extract_formatting_features(t) for t in texts])
    trees = ExtraTreesClassifier(n_estimators=100, random_state=7, min_samples_leaf=4)
    trees.fit(features[: 2 * n], np.tile([1, 0], n))
    scores = trees.predict_proba(features[2 * n :])[:, 1]
    result["extra_trees"] = float(np.mean(scores[::2] > scores[1::2]))

    vec = TfidfVectorizer(analyzer=_ngrams, min_df=min(4, 2 * n))
    vec.fit(texts[: 2 * n])
    x = vec.transform(texts)
    diff = x[::2] - x[1::2]
    model = LogisticRegression(fit_intercept=False)
    model.fit(vstack([diff[:n], -diff[:n]]), np.repeat([1, 0], n))
    result["punctuation"] = float(np.mean(model.decision_function(diff[n:]) > 0))
    return result


def run_formatting_probes(train: list[dict[str, Any]], calib: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare train-to-calib source recognition with a human-only control."""
    slices = {}
    for bucket in PROSE_BUCKETS:
        tr = [r for r in train if r["bucket"] == bucket]
        ca = [r for r in calib if r["bucket"] == bucket]
        slices[bucket] = _prose_probes(tr, ca)
        slices[f"{bucket}:litbench_vs_royalroad"] = _prose_probes(_human_control(tr), _human_control(ca))

    def groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        grouped = defaultdict(list)
        for r in rows:
            if r["bucket"] in PROSE_BUCKETS:
                grouped["prose_all"].append(r)
            else:
                grouped[_slice_key(r)].append(r)
                if r["bucket"] in ("craft_quality", "continuity"):
                    grouped[r["bucket"]].append(r)
        return grouped

    train_groups = groups(train)
    for key, rows in sorted(groups(calib).items()):
        slices[key] = fit_formatting_probe(train_groups[key], rows)
    return {
        "interpretation": (
            "Punctuation rhythm can distinguish sources, even among human writers. "
            "High judge accuracy on human vs AI prose can reflect source recognition; "
            "it does not establish craft judgment."
        ),
        "slices": slices,
    }


def _word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def check_near_duplicate_leakage(
    splits: dict[str, list[dict[str, Any]]],
    *,
    ngram_n: int = 8,
    min_overlap: float = 0.30,
    max_examples: int = 20,
) -> dict[str, Any]:
    """Detect near-duplicate passages (chosen or rejected) across splits vs within a split.

    Cross-split matches with `|A ∩ B| / min(|A|, |B|) >= min_overlap` fail the gate.
    Within-split reuse is reported only.
    """
    docs: list[tuple[str, str, str, str, set[tuple[str, ...]]]] = []
    for sp, rows in splits.items():
        for r in rows:
            pid = str(r.get("pair_id") or "")
            sub = str(r.get("subsource") or "")
            for side in ("chosen", "rejected"):
                sh = _word_ngrams(str(r.get(side) or ""), n=ngram_n)
                if sh:
                    docs.append((sp, sub, pid, side, sh))

    inverted: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for idx, doc in enumerate(docs):
        for ng in doc[4]:
            inverted[ng].append(idx)

    pair_hits: Counter[tuple[int, int]] = Counter()
    for postings in inverted.values():
        k = len(postings)
        if k < 2:
            continue
        for i in range(k):
            a = postings[i]
            for j in range(i + 1, k):
                pair_hits[(a, postings[j])] += 1

    cross_split: list[dict[str, Any]] = []
    cross_by_pair: Counter[str] = Counter()
    within_by_split: Counter[str] = Counter()
    within_by_subsource: Counter[str] = Counter()

    for (i, j), shared in pair_hits.items():
        sp_a, sub_a, pid_a, side_a, sh_a = docs[i]
        sp_b, sub_b, pid_b, side_b, sh_b = docs[j]
        if sp_a == sp_b and pid_a == pid_b:
            continue
        denom = min(len(sh_a), len(sh_b))
        if denom <= 0:
            continue
        ov = shared / denom
        if ov < min_overlap:
            continue
        if sp_a != sp_b:
            pair_key = "~".join(sorted((sp_a, sp_b)))
            cross_by_pair[pair_key] += 1
            if len(cross_split) < max_examples:
                cross_split.append(
                    {
                        "split_a": sp_a,
                        "pair_a": pid_a,
                        "side_a": side_a,
                        "subsource_a": sub_a,
                        "split_b": sp_b,
                        "pair_b": pid_b,
                        "side_b": side_b,
                        "subsource_b": sub_b,
                        "overlap": round(ov, 3),
                    }
                )
        else:
            within_by_split[sp_a] += 1
            sub_key = "|".join(sorted((sub_a.split(":")[0], sub_b.split(":")[0])))
            within_by_subsource[f"{sp_a}:{sub_key}"] += 1

    cross_total = sum(cross_by_pair.values())
    within_total = sum(within_by_split.values())
    return {
        "ngram_n": ngram_n,
        "min_overlap": min_overlap,
        "passed": cross_total == 0,
        "cross_split_count": cross_total,
        "cross_split_by_splits": dict(cross_by_pair.most_common()),
        "cross_split_examples": cross_split,
        "within_split_count": within_total,
        "within_split_by_split": dict(within_by_split.most_common()),
        "within_split_top_sources": dict(within_by_subsource.most_common(15)),
    }

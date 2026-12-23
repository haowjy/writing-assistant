"""CPU-only anti-slop and corpus homogenization diagnostic metrics.

All metrics in this module are **held-out evaluation diagnostics only**. Do not wire
any of them as GRPO rewards.

Primary references:
1. Shaib POS syntactic templates & corpus diversity:
   - Shaib, Li, Rajagopal, Wallace (EMNLP 2024), "Detection and Measurement of
     Syntactic Templates in Generated Text", arXiv:2407.00211v2.
   - Shaib et al. (2024), "Standardizing the Measurement of Text Diversity",
     arXiv:2403.00553v3 (https://github.com/cshaib/diversity).
   - Shaib, Chakrabarty, Garcia-Olano, Wallace (COLM 2026), "Measuring AI 'Slop'",
     arXiv:2509.19163v3 (templates fingerprint instruct models, not binary slop).
2. Elias 11-token collapse rate:
   - Hamilton & Mimno (2026), "Elias in the Lighthouse, Again? Diagnosing Low
     Diversity in LLM Stories", arXiv:2605.26492v1 (Figure 1, Tables 5–6).
3. Single-Cluster Rate (SCR), cosine spread, and Vendi:
   - "Alignment Tax" (2026), arXiv:2603.24124v2 (Jaccard bigram SCR tau_J=0.4 and
     agglomerative cosine SCR tau_E=0.85).
   - Jiang et al. (NeurIPS 2025), "Artificial Hivemind", arXiv:2510.22954v2.
   - Schaeffer et al. (2026), "Hivemind reeval", arXiv:2609.33936v2 (different-idea
     / across-prompt null alongside same-prompt similarity).
   - Friedman & Dieng (2022), "The Vendi Score", arXiv:2210.02410v2.
4. AIStoryHub 758-entry cliché & stock-name corpus:
   - LeBlanc (2025–2026), "The Corpus of AI Cliches", v1.7 (generated 2026-07-15),
     MIT License, https://github.com/AIStoryHub/AIStoryHub_LLM_Cliche_Corpus.
"""

from __future__ import annotations

import bisect
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import spacy
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from wordfreq import zipf_frequency

from writing_assistant.evals.cpu_diagnostics.io import LoadedCorpus, StoryRecord, pair_corpora

# ---------------------------------------------------------------------------
# Constants & primary-source reference baselines
# ---------------------------------------------------------------------------

# Exact 11 Core tokens from Hamilton & Mimno (arXiv:2605.26492v1, Figure 1 & Tables 5-6).
# Human WritingPrompts (272,600 stories) PPM from Table 6; CONLIT PPM from Figure 1.
ELIAS_CORE_TOKENS: dict[str, dict[str, Any]] = {
    "lighthouse": {"category": "location", "human_wp_ppm": 2.95, "conlit_ppm": 5.5},
    "mara": {"category": "name", "human_wp_ppm": 2.82, "conlit_ppm": 3.9},
    "elias": {"category": "name", "human_wp_ppm": 1.25, "conlit_ppm": 2.7},
    "elara": {"category": "name", "human_wp_ppm": 0.03, "conlit_ppm": 0.0},
    "keeper": {"category": "profession", "human_wp_ppm": 6.47, "conlit_ppm": 7.2},
    "baker": {"category": "profession", "human_wp_ppm": 6.23, "conlit_ppm": 20.8},
    "mayor": {"category": "profession", "human_wp_ppm": 12.74, "conlit_ppm": 28.5},
    "clockmaker": {"category": "profession", "human_wp_ppm": 0.13, "conlit_ppm": 0.1},
    "fisherman": {"category": "profession", "human_wp_ppm": 2.81, "conlit_ppm": 4.2},
    "librarian": {"category": "profession", "human_wp_ppm": 4.49, "conlit_ppm": 5.3},
    "conductor": {"category": "profession", "human_wp_ppm": 2.51, "conlit_ppm": 5.0},
}

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_ELIAS_REGEXES = {
    tok: re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE)
    for tok in ELIAS_CORE_TOKENS
}

# Surface craft patterns:
# Strict "not ..., but ..." antithesis (within one clause, 1..90 chars, no sentence break)
_NOT_BUT_STRICT_RE = re.compile(
    r"\bnot\b[^.!?;:\n]{1,90},\s*but\b",
    re.IGNORECASE,
)
# Broader negative antithesis ("wasn't/isn't/never/not ..., but ...")
_NOT_BUT_BROAD_RE = re.compile(
    r"\b(?:not|never|wasn't|weren't|isn't|aren't|didn't|don't|doesn't|couldn't|wouldn't|can't)\b"
    r"[^.!?;:\n]{1,90},\s*but\b",
    re.IGNORECASE,
)
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+\S", re.MULTILINE)

# AIStoryHub 758-entry cliché & stock-name corpus path (MIT License).
_AISTORYHUB_CORPUS_PATH = Path(__file__).parent / "lexicons" / "ai_cliches_corpus.json"

# Filter verbs (standard fiction-craft "filter words") and named emotion labels.
# Reported as weak/descriptive held-out diagnostics only; tense and genre confound
# raw rates (e.g., present-tense summaries vs past-tense fiction).
FILTER_VERBS_PERCEPTION: tuple[str, ...] = (
    "feel", "feels", "felt",
    "see", "sees", "seen", "saw",
    "hear", "hears", "heard",
    "smell", "smells", "smelled", "smelt",
    "taste", "tastes", "tasted",
    "watch", "watched",
    "notice", "noticed",
    "realize", "realized",
    "sense", "sensed",
    "seem", "seemed",
    "appear", "appeared",
)

FILTER_VERBS_BROAD: tuple[str, ...] = tuple(sorted({
    *FILTER_VERBS_PERCEPTION,
    "feeling", "watches", "listen", "listens", "listened",
    "notices", "realizes", "wonder", "wonders", "wondered",
    "decide", "decides", "decided", "know", "knows", "knew",
    "seems", "appears", "remember", "remembers", "remembered",
    "think", "thinks", "thought", "believe", "believes", "believed",
    "understand", "understands", "understood", "senses",
    "spot", "spots", "spotted", "observe", "observes", "observed",
    "recognize", "recognizes", "recognized",
}))

EMOTION_LABELS: tuple[str, ...] = (
    "anger", "angry", "rage", "fury", "furious", "frustration", "frustrated",
    "irritation", "irritated", "annoyance", "annoyed", "resentment", "resentful",
    "bitterness", "bitter", "fear", "afraid", "scared", "terror", "terrified",
    "horror", "horrified", "dread", "panic", "panicked", "anxiety", "anxious",
    "nervous", "nervousness", "worry", "worried", "unease", "uneasy",
    "apprehension", "apprehensive", "sadness", "sad", "grief", "sorrow",
    "despair", "melancholy", "heartbreak", "heartbroken", "loneliness", "lonely",
    "joy", "joyful", "happiness", "happy", "elation", "elated", "relief",
    "relieved", "delight", "delighted", "excitement", "excited", "euphoria",
    "contentment", "hope", "hopeful", "hopeless", "hopelessness", "shame",
    "ashamed", "guilt", "guilty", "embarrassment", "embarrassed", "humiliation",
    "humiliated", "regret", "remorse", "pride", "proud", "jealousy", "jealous",
    "envy", "envious", "disgust", "disgusted", "contempt", "love", "affection",
    "awe", "surprise", "surprised", "shock", "shocked", "astonishment",
    "astonished", "confusion", "confused", "boredom", "bored", "determination",
    "determined", "gratitude", "grateful", "helplessness", "helpless",
    "vulnerability", "vulnerable", "exhaustion", "exhausted", "numb", "numbness",
    "overwhelmed", "conflicted",
)

_FILTER_PERC_RE = re.compile(
    r"\b(?:" + "|".join(sorted(FILTER_VERBS_PERCEPTION, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_FILTER_BROAD_RE = re.compile(
    r"\b(?:" + "|".join(sorted(FILTER_VERBS_BROAD, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_EMOTION_RE = re.compile(
    r"\b(?:" + "|".join(sorted(EMOTION_LABELS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Sentence-ending split and detachable aphorism / moral-stating closer patterns.
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\u201c\u2018])")
_MORAL_ENDING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "opening_gnomic",
        re.compile(
            r"^(?:sometimes|perhaps|after all|in the end|maybe,\s*just maybe|"
            r"one thing was (?:certain|clear|true)|"
            r"the truth (?:was|is)|"
            r"no matter how|some things\b|not everything\b|nothing ever\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "lesson_or_reminder",
        re.compile(
            r"\b(?:the lesson|a reminder that|reminded (?:him|her|them|me|us) that|"
            r"taught (?:him|her|them|me|us) that|learned that|"
            r"proved that|the price of|the cost of|"
            r"what it meant to|all that mattered|"
            r"and that was (?:enough|the point|all|something)|"
            r"would (?:never )?be the same|only the beginning|a new chapter|"
            r"ready to face whatever|the road ahead|"
            r"everything had changed|nothing would ever)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "not_about_but_about",
        re.compile(
            r"\b(?:wasn't|isn't|were not|are not|was not|is not) (?:just )?about\b"
            r"[^.!?]{1,60},?\s*(?:it was|it's|but)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "it_takes_or_to_is_to",
        re.compile(
            r"^(?:it takes\b|to [a-z]+ is to\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "abstract_gnomic_is",
        re.compile(
            r"^(?:the )?(?:life|time|love|fear|grief|silence|memory|truth|hope|trust|"
            r"change|loss|kindness|courage|power|survival|freedom|guilt|pain|home|"
            r"mercy|faith|loyalty|forgiveness|happiness|wisdom|fate|history)"
            r"\s+(?:is|isn't|was|wasn't|never|always|doesn't|has a way of|teaches|"
            r"demands|takes|leaves|waits|finds)\b",
            re.IGNORECASE,
        ),
    ),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def tokenize_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


@lru_cache(maxsize=1)
def _get_pos_tagger() -> spacy.Language:
    """Load CPU-only spaCy en_core_web_sm with PTB tagger + UD attribute_ruler active."""
    # Keep attribute_ruler enabled so tok.pos_ (UD) is populated alongside tok.tag_ (PTB).
    return spacy.load(
        "en_core_web_sm",
        disable=["parser", "ner", "lemmatizer"],
    )


def tag_pos_documents(texts: list[str]) -> tuple[list[list[str]], list[list[str]]]:
    """Tag documents once with CPU spaCy PTB tagger, skipping pure whitespace tokens."""
    nlp = _get_pos_tagger()
    docs = list(nlp.pipe(texts, batch_size=32))
    return _extract_ptb_sequences(docs)


def _extract_ptb_sequences(docs: list[Any]) -> tuple[list[list[str]], list[list[str]]]:
    doc_pos_seqs: list[list[str]] = []
    doc_tok_texts: list[list[str]] = []
    for doc in docs:
        doc_pos_seqs.append([tok.tag_ for tok in doc if not tok.is_space])
        doc_tok_texts.append([tok.text for tok in doc if not tok.is_space])
    return doc_pos_seqs, doc_tok_texts


def encode_token_sequences(word_docs: list[list[str]]) -> list[list[int]]:
    """Map tokenized documents onto shared integer token IDs for fast LCS / ROUGE-L."""
    vocab: dict[str, int] = {}
    int_docs: list[list[int]] = []
    for words in word_docs:
        encoded: list[int] = []
        for w in words:
            vid = vocab.get(w)
            if vid is None:
                vid = len(vocab)
                vocab[w] = vid
            encoded.append(vid)
        int_docs.append(encoded)
    return int_docs


def _lcs_length_fast(seq_a: list[int], seq_b: list[int]) -> int:
    """Exact LCS length via Hunt-Szymanski patience sorting (fast on prose pairs)."""
    if not seq_a or not seq_b:
        return 0
    if len(seq_a) > len(seq_b):
        seq_a, seq_b = seq_b, seq_a

    # Map each token in seq_b to its positions in descending order.
    positions: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(seq_b) - 1, -1, -1):
        positions[seq_b[idx]].append(idx)

    tails: list[int] = []
    for tok in seq_a:
        pos_list = positions.get(tok)
        if not pos_list:
            continue
        for pos in pos_list:
            i = bisect.bisect_left(tails, pos)
            if i == len(tails):
                tails.append(pos)
            else:
                tails[i] = pos
    return len(tails)


def rougel_f1(tokens_a: list[int], tokens_b: list[int]) -> float:
    """ROUGE-L F1 score between two integer-encoded token sequences."""
    if not tokens_a or not tokens_b:
        return 0.0
    lcs = _lcs_length_fast(tokens_a, tokens_b)
    if lcs == 0:
        return 0.0
    prec = lcs / len(tokens_a)
    rec = lcs / len(tokens_b)
    return 2.0 * prec * rec / (prec + rec)


def _summary_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ---------------------------------------------------------------------------
# 1. Shaib POS syntactic templates & n-gram homogenization
# ---------------------------------------------------------------------------

def compute_shaib_metrics(
    texts: list[str],
    prompt_ids: list[str] | None = None,
    *,
    pos_n: int = 5,
    min_template_count: int = 2,
    top_n_templates: int = 100,
    max_rougel_pairs: int = 2000,
    pretagged: tuple[list[list[str]], list[list[str]]] | None = None,
) -> dict[str, Any]:
    """Compute Shaib et al. (2024) POS syntactic template reuse & homogenization.

    Implements the metrics from Shaib et al. EMNLP 2024 (arXiv:2407.00211v2) and
    arXiv:2403.00553v3 using CPU spaCy PTB POS tagging (`en_core_web_sm`), gzip
    compression ratio, word-level ROUGE-L pairwise homogenization, and n-gram
    diversity (distinct-1..4).
    """
    n_docs = len(texts)
    if n_docs == 0:
        return {"n_docs": 0, "error": "empty_corpus"}

    # --- POS tagging & syntactic template extraction ---
    if pretagged is not None:
        doc_pos_seqs, doc_tok_texts = pretagged
    else:
        doc_pos_seqs, doc_tok_texts = tag_pos_documents(texts)

    pattern_total_counts: Counter[tuple[str, ...]] = Counter()
    pattern_doc_counts: Counter[tuple[str, ...]] = Counter()
    pattern_examples: dict[tuple[str, ...], list[str]] = defaultdict(list)

    for tags, toks in zip(doc_pos_seqs, doc_tok_texts):
        if len(tags) < pos_n:
            continue
        seen_in_doc: set[tuple[str, ...]] = set()
        for i in range(len(tags) - pos_n + 1):
            pat = tuple(tags[i : i + pos_n])
            pattern_total_counts[pat] += 1
            seen_in_doc.add(pat)
            if len(pattern_examples[pat]) < 3:
                span = " ".join(toks[i : i + pos_n])
                if span not in pattern_examples[pat]:
                    pattern_examples[pat].append(span)
        for pat in seen_in_doc:
            pattern_doc_counts[pat] += 1

    # Templates are POS n-grams repeating >= min_template_count times across the corpus.
    # Keep up to top_n_templates (matching cshaib/diversity default top_n=100).
    qualifying = [
        (pat, cnt)
        for pat, cnt in pattern_total_counts.most_common()
        if cnt >= min_template_count
    ]
    extracted_templates = qualifying[:top_n_templates]
    template_set = {pat for pat, _ in extracted_templates}

    # Cross-document templates (occurring in >=2 distinct documents) isolate corpus reuse
    # from intra-document refrain repetition.
    cross_doc_templates = {
        pat for pat, _ in extracted_templates if pattern_doc_counts[pat] >= 2
    }

    doc_distinct_template_counts: list[float] = []
    doc_templates_per_token: list[float] = []
    doc_cross_doc_templates_per_token: list[float] = []
    docs_with_template = 0

    for tags in doc_pos_seqs:
        n_toks = len(tags)
        if n_toks < pos_n or not template_set:
            doc_distinct_template_counts.append(0.0)
            doc_templates_per_token.append(0.0)
            doc_cross_doc_templates_per_token.append(0.0)
            continue
        matched_distinct: set[tuple[str, ...]] = set()
        matched_occ = 0
        cross_occ = 0
        for i in range(n_toks - pos_n + 1):
            pat = tuple(tags[i : i + pos_n])
            if pat in template_set:
                matched_distinct.add(pat)
                matched_occ += 1
            if pat in cross_doc_templates:
                cross_occ += 1
        if matched_occ > 0:
            docs_with_template += 1
        doc_distinct_template_counts.append(float(len(matched_distinct)))
        doc_templates_per_token.append(matched_occ / max(1, n_toks))
        doc_cross_doc_templates_per_token.append(cross_occ / max(1, n_toks))

    template_rows = [
        {
            "pos_pattern": " ".join(pat),
            "count": int(cnt),
            "doc_count": int(pattern_doc_counts[pat]),
            "examples": pattern_examples[pat],
        }
        for pat, cnt in extracted_templates
    ]

    # --- Compression ratio (gzip, Shaib et al. 2024: higher = more repetitive) ---
    joined_bytes = "\n\n".join(texts).encode("utf-8")
    if joined_bytes:
        compressed_bytes = gzip.compress(joined_bytes, compresslevel=9)
        corpus_compression_ratio = len(joined_bytes) / max(1, len(compressed_bytes))
    else:
        corpus_compression_ratio = 1.0

    per_doc_cr: list[float] = []
    for t in texts:
        b = t.encode("utf-8")
        if b:
            per_doc_cr.append(len(b) / max(1, len(gzip.compress(b, compresslevel=9))))
        else:
            per_doc_cr.append(1.0)

    # --- N-gram diversity (distinct-1..4 & Shaib sum) ---
    word_docs = [tokenize_words(t) for t in texts]
    distinct_n: dict[str, float] = {}
    for n in (1, 2, 3, 4):
        all_ngrams: list[tuple[str, ...]] = []
        for words in word_docs:
            if len(words) >= n:
                all_ngrams.extend(
                    tuple(words[i : i + n]) for i in range(len(words) - n + 1)
                )
        distinct_n[f"distinct_{n}"] = (
            len(set(all_ngrams)) / len(all_ngrams) if all_ngrams else 0.0
        )
    ngram_diversity_score = sum(distinct_n.values())

    # --- Pairwise ROUGE-L homogenization ---
    int_docs = encode_token_sequences(word_docs)

    all_pairs = [(i, j) for i in range(n_docs) for j in range(i + 1, n_docs)]
    if len(all_pairs) > max_rougel_pairs:
        rng = np.random.default_rng(42)
        chosen = rng.choice(len(all_pairs), size=max_rougel_pairs, replace=False)
        eval_pairs = [all_pairs[int(idx)] for idx in chosen]
        rougel_sampled = True
    else:
        eval_pairs = all_pairs
        rougel_sampled = False

    rougel_scores: list[float] = []
    within_prompt_rougel: list[float] = []
    across_prompt_rougel: list[float] = []

    for i, j in eval_pairs:
        score = rougel_f1(int_docs[i], int_docs[j])
        rougel_scores.append(score)
        if prompt_ids is not None:
            if prompt_ids[i] == prompt_ids[j]:
                within_prompt_rougel.append(score)
            else:
                across_prompt_rougel.append(score)

    word_counts = [float(len(w)) for w in word_docs]

    return {
        "n_docs": n_docs,
        "pos_n": pos_n,
        "min_template_count": min_template_count,
        "top_n_templates": top_n_templates,
        "word_count_stats": _summary_stats(word_counts),
        "unique_templates_total": len(qualifying),
        "extracted_templates_used": len(extracted_templates),
        "cross_doc_templates_used": len(cross_doc_templates),
        "template_doc_hit_rate": docs_with_template / n_docs,
        "template_rate": float(np.mean(doc_distinct_template_counts)),
        "templates_per_token": float(np.mean(doc_templates_per_token)),
        "cross_doc_templates_per_token": float(np.mean(doc_cross_doc_templates_per_token)),
        "compression_ratio_gzip": float(corpus_compression_ratio),
        "compressed_over_original_gzip": float(1.0 / corpus_compression_ratio),
        "per_doc_compression_ratio_gzip_mean": float(np.mean(per_doc_cr)),
        "homogenization_rougel": float(np.mean(rougel_scores)) if rougel_scores else 0.0,
        "homogenization_rougel_std": float(np.std(rougel_scores)) if rougel_scores else 0.0,
        "homogenization_rougel_within_prompt": (
            float(np.mean(within_prompt_rougel)) if within_prompt_rougel else None
        ),
        "homogenization_rougel_across_prompt": (
            float(np.mean(across_prompt_rougel)) if across_prompt_rougel else None
        ),
        "homogenization_rougel_sampled": rougel_sampled,
        "ngram_diversity_score": float(ngram_diversity_score),
        **distinct_n,
        "top_repeated_templates": template_rows[:10],
        "top_shared_templates": [row for row in template_rows if row["doc_count"] >= 2][:10],
        "cross_doc_templates_per_token_by_doc": doc_cross_doc_templates_per_token,
    }


# ---------------------------------------------------------------------------
# 2. Elias 11-token collapse rate
# ---------------------------------------------------------------------------

def compute_elias_collapse(texts: list[str]) -> dict[str, Any]:
    """Compute Elias 11-token collapse rates (Hamilton & Mimno, arXiv:2605.26492v1).

    Matches the exact 11 core tokens (Figure 1 & Tables 5–6):
      Names: elias, mara, elara
      Professions: keeper, baker, mayor, clockmaker, fisherman, librarian, conductor
      Location: lighthouse

    Reference rates from Hamilton & Mimno (2026):
      - Unconstrained LLM stories (20k stories, 4 models): 88.3% story hit rate
        (lighthouse alone 51.2%).
      - Human WritingPrompts corpus (272.6k stories, Table 6): 42.42 PPM combined.
    """
    n_stories = len(texts)
    if n_stories == 0:
        return {"n_stories": 0, "story_hit_rate": 0.0, "rate_per_1k_words": 0.0}

    total_words = 0
    stories_with_any = 0
    token_counts: Counter[str] = Counter()
    token_story_counts: Counter[str] = Counter()

    for text in texts:
        words = tokenize_words(text)
        total_words += len(words)
        hit_any = False
        for tok, regex in _ELIAS_REGEXES.items():
            hits = len(regex.findall(text))
            if hits > 0:
                token_counts[tok] += hits
                token_story_counts[tok] += 1
                hit_any = True
        if hit_any:
            stories_with_any += 1

    total_hits = sum(token_counts.values())
    denom_1k = max(total_words / 1000.0, 1e-9)
    denom_1m = max(total_words / 1_000_000.0, 1e-9)

    per_token = []
    for tok, meta in ELIAS_CORE_TOKENS.items():
        cnt = int(token_counts[tok])
        scnt = int(token_story_counts[tok])
        per_token.append(
            {
                "token": tok,
                "category": meta["category"],
                "count": cnt,
                "story_count": scnt,
                "story_hit_rate": scnt / n_stories,
                "rate_per_1k_words": cnt / denom_1k if total_words else 0.0,
                "ppm": cnt / denom_1m if total_words else 0.0,
                "human_wp_ppm_ref": meta["human_wp_ppm"],
                "conlit_ppm_ref": meta["conlit_ppm"],
            }
        )

    per_token.sort(key=lambda r: (-r["count"], -r["story_count"], r["token"]))
    triggered = [r for r in per_token if r["count"] > 0]

    return {
        "n_stories": n_stories,
        "total_words": total_words,
        "stories_with_hit": stories_with_any,
        "story_hit_rate": stories_with_any / n_stories,
        "total_hits": total_hits,
        "rate_per_1k_words": total_hits / denom_1k if total_words else 0.0,
        "ppm": total_hits / denom_1m if total_words else 0.0,
        "top_triggered_tokens": triggered,
        "all_11_tokens": per_token,
    }


# ---------------------------------------------------------------------------
# 3. Single-Cluster Rate (SCR), cosine spread, and Vendi
# ---------------------------------------------------------------------------

def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


def tfidf_cosine_matrix(texts: list[str], *, max_features: int = 25_000) -> np.ndarray:
    """Pairwise cosine similarity matrix over sublinear TF-IDF (1,2)-grams."""
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)
    vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=max_features,
        sublinear_tf=True,
    )
    try:
        mat = vec.fit_transform(texts)
    except ValueError:
        return np.eye(n, dtype=np.float64)
    sim = (mat @ mat.T).toarray().astype(np.float64)
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def _compute_tfidf_svd_embeddings(texts: list[str], n_components: int = 128) -> np.ndarray:
    """Fast CPU TF-IDF + TruncatedSVD L2-normalized embedding fallback."""
    vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=20_000,
        sublinear_tf=True,
    )
    try:
        tfidf = vec.fit_transform(texts)
    except ValueError:
        # Empty vocabulary (e.g. blank texts)
        return np.zeros((len(texts), 1), dtype=np.float32)

    n_docs, n_feats = tfidf.shape
    k = min(n_components, n_docs - 1, n_feats - 1)
    if k >= 2:
        svd = TruncatedSVD(n_components=k, random_state=42)
        dense = svd.fit_transform(tfidf)
    else:
        dense = tfidf.toarray()
    return l2_normalize_rows(np.asarray(dense, dtype=np.float32))


def _agglomerative_n_clusters(sim_matrix: np.ndarray, tau: float) -> tuple[int, float]:
    """Run average-linkage agglomerative clustering on cosine distance (1 - sim).

    Returns (n_clusters, largest_cluster_share).
    """
    n = sim_matrix.shape[0]
    if n <= 1:
        return n, 1.0 if n == 1 else 0.0
    dist = np.clip(1.0 - sim_matrix, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=max(0.0, 1.0 - tau),
    )
    labels = model.fit_predict(dist)
    counts = Counter(int(x) for x in labels)
    return len(counts), max(counts.values()) / n


def _vendi_score_from_cosine(sim_matrix: np.ndarray) -> float:
    """Vendi score = exp(H(eigenvalues(K / n))) on PSD cosine kernel."""
    n = sim_matrix.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    k_mat = 0.5 * (sim_matrix + sim_matrix.T)
    eigvals = np.linalg.eigvalsh(k_mat / float(n))
    eigvals = eigvals[eigvals > 1e-12]
    if eigvals.size == 0:
        return 1.0
    eigvals = eigvals / np.sum(eigvals)
    entropy = -float(np.sum(eigvals * np.log(eigvals)))
    return float(math.exp(entropy))


def jaccard_bigram_sim_matrix(texts: list[str]) -> np.ndarray:
    """Word-bigram Jaccard similarity matrix (Alignment Tax primary SCR baseline)."""
    bigram_sets: list[set[tuple[str, str]]] = []
    for t in texts:
        words = tokenize_words(t)
        if len(words) >= 2:
            bigram_sets.append(set(zip(words[:-1], words[1:])))
        else:
            bigram_sets.append(set((w, "") for w in words))

    n = len(texts)
    sim = np.eye(n, dtype=np.float64)
    for i in range(n):
        si = bigram_sets[i]
        for j in range(i + 1, n):
            sj = bigram_sets[j]
            union = len(si | sj)
            val = (len(si & sj) / union) if union > 0 else 0.0
            sim[i, j] = sim[j, i] = val
    return sim


def compute_scr_and_spread(
    texts: list[str],
    prompt_ids: list[str] | None = None,
    embeddings: np.ndarray | None = None,
    *,
    tau_default: float = 0.85,
    tau_sweep: tuple[float, ...] = (0.70, 0.75, 0.80, 0.85, 0.90),
    jaccard_tau: float = 0.40,
) -> dict[str, Any]:
    """Compute Single-Cluster Rate (SCR), cosine spread, and Vendi score.

    Uses precomputed embeddings (.npy/.npz, e.g. Jina) when supplied, or a fast CPU
    TF-IDF + TruncatedSVD fallback otherwise.

    Per Alignment Tax (arXiv:2603.24124v2) & Hivemind reeval (arXiv:2609.33936v2):
    - When multiple samples share a `prompt_id` (e.g. pilot-v2), computes per-prompt
      SCR alongside within-prompt vs across-prompt (different-prompt null) cosine.
    - When each story has a distinct `prompt_id` (e.g. dev41), reports corpus-level
      agglomerative cluster counts, largest-cluster share, global pairwise cosine
      spread, and Vendi score.
    """
    n = len(texts)
    if n == 0:
        return {"n_docs": 0, "error": "empty_corpus"}

    if embeddings is not None:
        if embeddings.shape[0] != n:
            raise ValueError(
                f"Embeddings count ({embeddings.shape[0]}) != texts count ({n})"
            )
        emb = l2_normalize_rows(np.asarray(embeddings, dtype=np.float32))
        embedding_source = "precomputed"
    else:
        emb = _compute_tfidf_svd_embeddings(texts)
        embedding_source = "tfidf_svd_fallback"

    sim = np.clip(emb @ emb.T, -1.0, 1.0).astype(np.float64)
    np.fill_diagonal(sim, 1.0)

    triu_i, triu_j = np.triu_indices(n, k=1)
    pair_cos = sim[triu_i, triu_j]

    if pair_cos.size > 0:
        pairwise_cosine = {
            "n_pairs": int(pair_cos.size),
            "mean": float(np.mean(pair_cos)),
            "median": float(np.median(pair_cos)),
            "std": float(np.std(pair_cos)),
            "p10": float(np.percentile(pair_cos, 10)),
            "p90": float(np.percentile(pair_cos, 90)),
            "max": float(np.max(pair_cos)),
            "frac_gt_080": float(np.mean(pair_cos > 0.80)),
        }
    else:
        pairwise_cosine = {
            "n_pairs": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "p10": 0.0,
            "p90": 0.0,
            "max": 0.0,
            "frac_gt_080": 0.0,
        }

    # Keep the requested threshold in both sweeps without rounding it into another key.
    tau_sweep = tuple(dict.fromkeys((*tau_sweep, tau_default)))

    def threshold_key(tau: float) -> str:
        return f"{tau:.2f}" if round(tau, 2) == tau else str(tau)

    # Corpus-level clustering sweep
    corpus_sweep: dict[str, dict[str, Any]] = {}
    for tau in tau_sweep:
        n_cl, largest_share = _agglomerative_n_clusters(sim, tau)
        corpus_sweep[threshold_key(tau)] = {
            "n_clusters": int(n_cl),
            "single_cluster": bool(n_cl == 1),
            "largest_cluster_share": float(largest_share),
        }

    # Multi-sample prompt grouping (when N >= 2 samples share a prompt_id)
    groups: dict[str, list[int]] = defaultdict(list)
    if prompt_ids is not None:
        for idx, pid in enumerate(prompt_ids):
            groups[pid].append(idx)
    multi_groups = {pid: idxs for pid, idxs in groups.items() if len(idxs) >= 2}

    jaccard_sim = jaccard_bigram_sim_matrix(texts)
    corpus_jaccard_n_clusters, corpus_jaccard_largest = _agglomerative_n_clusters(
        jaccard_sim, jaccard_tau
    )

    within_cos_vals: list[float] = []
    across_cos_vals: list[float] = []
    prompt_scr_sweep: dict[str, float] = {}
    prompt_jaccard_scr: float | None = None

    if multi_groups:
        for tau in tau_sweep:
            single_cnt = 0
            for idxs in multi_groups.values():
                sub = sim[np.ix_(idxs, idxs)]
                n_cl, _ = _agglomerative_n_clusters(sub, tau)
                if n_cl == 1:
                    single_cnt += 1
            prompt_scr_sweep[threshold_key(tau)] = single_cnt / len(multi_groups)

        jac_single = 0
        for idxs in multi_groups.values():
            sub_j = jaccard_sim[np.ix_(idxs, idxs)]
            n_cl_j, _ = _agglomerative_n_clusters(sub_j, jaccard_tau)
            if n_cl_j == 1:
                jac_single += 1
        prompt_jaccard_scr = jac_single / len(multi_groups)

        assert prompt_ids is not None
        for i, j in zip(triu_i, triu_j):
            val = float(sim[i, j])
            if prompt_ids[i] == prompt_ids[j]:
                within_cos_vals.append(val)
            else:
                across_cos_vals.append(val)

    default_key = threshold_key(tau_default)

    return {
        "n_docs": n,
        "embedding_source": embedding_source,
        "embedding_dim": int(emb.shape[1]),
        "tau_default": tau_default,
        "vendi_score": _vendi_score_from_cosine(sim),
        "pairwise_cosine": pairwise_cosine,
        "corpus_n_clusters_at_default": corpus_sweep[default_key]["n_clusters"],
        "corpus_single_cluster_at_default": corpus_sweep[default_key]["single_cluster"],
        "corpus_largest_cluster_share_at_default": corpus_sweep[default_key][
            "largest_cluster_share"
        ],
        "corpus_cluster_sweep": corpus_sweep,
        "n_multi_sample_prompts": len(multi_groups),
        "prompt_scr_at_default": prompt_scr_sweep.get(default_key),
        "prompt_scr_sweep": prompt_scr_sweep or None,
        "within_prompt_cosine": _summary_stats(within_cos_vals) if within_cos_vals else None,
        "across_prompt_cosine_null": (
            _summary_stats(across_cos_vals) if across_cos_vals else None
        ),
        "within_minus_across_cosine_gap": (
            float(np.mean(within_cos_vals) - np.mean(across_cos_vals))
            if (within_cos_vals and across_cos_vals)
            else None
        ),
        "jaccard_bigram_tau": jaccard_tau,
        "jaccard_bigram_prompt_scr": prompt_jaccard_scr,
        "jaccard_bigram_corpus_n_clusters": int(corpus_jaccard_n_clusters),
        "jaccard_bigram_corpus_largest_share": float(corpus_jaccard_largest),
    }


# ---------------------------------------------------------------------------
# 4. Surface craft sanity checks
# ---------------------------------------------------------------------------

def compute_surface_craft(records: list[StoryRecord]) -> dict[str, Any]:
    """Compute surface craft sanity checks: word counts, 'not ..., but ...', headings."""
    n = len(records)
    if n == 0:
        return {"n_stories": 0}

    text_word_counts: list[float] = []
    reported_word_counts: list[float] = []
    strict_not_but_total = 0
    strict_not_but_stories = 0
    broad_not_but_total = 0
    broad_not_but_stories = 0
    md_headings_total = 0
    md_headings_stories = 0

    for rec in records:
        wc = len(tokenize_words(rec.text))
        text_word_counts.append(float(wc))
        if rec.reported_prose_words is not None:
            reported_word_counts.append(float(rec.reported_prose_words))

        s_hits = len(_NOT_BUT_STRICT_RE.findall(rec.text))
        b_hits = len(_NOT_BUT_BROAD_RE.findall(rec.text))
        h_hits = len(_MD_HEADING_RE.findall(rec.text))

        strict_not_but_total += s_hits
        if s_hits > 0:
            strict_not_but_stories += 1

        broad_not_but_total += b_hits
        if b_hits > 0:
            broad_not_but_stories += 1

        md_headings_total += h_hits
        if h_hits > 0:
            md_headings_stories += 1

    total_words = sum(text_word_counts)
    denom_1k = max(total_words / 1000.0, 1e-9)

    return {
        "n_stories": n,
        "total_text_words": int(total_words),
        "text_words": _summary_stats(text_word_counts),
        "reported_prose_words": (
            _summary_stats(reported_word_counts) if reported_word_counts else None
        ),
        "not_but_strict_count": strict_not_but_total,
        "not_but_strict_story_rate": strict_not_but_stories / n,
        "not_but_strict_per_1k_words": strict_not_but_total / denom_1k if total_words else 0.0,
        "not_but_broad_count": broad_not_but_total,
        "not_but_broad_story_rate": broad_not_but_stories / n,
        "not_but_broad_per_1k_words": broad_not_but_total / denom_1k if total_words else 0.0,
        "markdown_heading_count": md_headings_total,
        "markdown_heading_story_rate": md_headings_stories / n,
        "markdown_heading_per_1k_words": md_headings_total / denom_1k if total_words else 0.0,
    }


# ---------------------------------------------------------------------------
# 5. AIStoryHub 758-entry cliché & stock-name corpus (MIT License)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_aistoryhub_matchers() -> dict[str, Any]:
    """Load and compile single-pass regex matchers for AIStoryHub v1.7 (758 entries)."""
    data = json.loads(_AISTORYHUB_CORPUS_PATH.read_text(encoding="utf-8"))
    entries = data["entries"]

    name_map: dict[str, dict[str, Any]] = {}
    phrase_map: dict[str, dict[str, Any]] = {}
    skipped_count = 0

    for entry in entries:
        term = str(entry["term"]).strip()
        cat = entry["category_key"]
        sub = entry["subcategory"]
        if cat == "names_and_personas":
            name_map[term] = entry
        elif cat == "words_and_phrases":
            if any(ch in term for ch in '"()[]'):
                skipped_count += 1
                continue
            phrase_map[term.lower()] = entry
        elif cat == "rhetorical_moves" and sub == "Fiction structural tells":
            m = re.search(r"'([^']+)'", term)
            lit = (m.group(1) if m else term).rstrip(":")
            phrase_map[lit.lower()] = entry
        else:
            skipped_count += 1

    name_re = re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in sorted(name_map, key=len, reverse=True)) + r")\b"
    )
    phrase_re = re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in sorted(phrase_map, key=len, reverse=True)) + r")\b",
        re.IGNORECASE,
    )
    return {
        "name": data["name"],
        "version": data["version"],
        "generated": data["generated"],
        "entry_count": int(data["entry_count"]),
        "name_map": name_map,
        "phrase_map": phrase_map,
        "name_re": name_re,
        "phrase_re": phrase_re,
        "skipped_count": skipped_count,
    }


def compute_aistoryhub_cliches(texts: list[str]) -> dict[str, Any]:
    """Compute AIStoryHub 758-entry cliché and stock-name hit rates.

    Source: AIStoryHub/AIStoryHub_LLM_Cliche_Corpus v1.7 (generated 2026-07-15, MIT License).
    Matches all 86 `names_and_personas` entries case-sensitively and all literal
    `words_and_phrases` + `Fiction structural tells` entries case-insensitively.
    Non-literal meta-descriptions (formatting tells, rhetorical-move templates) are skipped.
    """
    m = _load_aistoryhub_matchers()
    n_stories = len(texts)
    if n_stories == 0:
        return {
            "n_stories": 0,
            "corpus_version": m["version"],
            "corpus_entry_count": m["entry_count"],
        }

    name_map = m["name_map"]
    phrase_map = m["phrase_map"]
    name_re = m["name_re"]
    phrase_re = m["phrase_re"]

    total_words = 0
    term_counts: Counter[str] = Counter()
    term_story_counts: Counter[str] = Counter()
    term_meta: dict[str, dict[str, Any]] = {}

    buckets = {
        "all_literal": {"hits": 0, "stories": 0},
        "red_confidence": {"hits": 0, "stories": 0},
        "fiction_phrases": {"hits": 0, "stories": 0},
        "names_and_personas": {"hits": 0, "stories": 0},
    }

    for text in texts:
        total_words += len(tokenize_words(text))
        seen_terms: set[str] = set()
        hit_flags = {k: False for k in buckets}

        for match in name_re.finditer(text):
            entry = name_map[match.group(0)]
            key = f"name:{entry['term']}"
            term_counts[key] += 1
            seen_terms.add(key)
            term_meta.setdefault(key, entry)
            buckets["all_literal"]["hits"] += 1
            hit_flags["all_literal"] = True
            buckets["names_and_personas"]["hits"] += 1
            hit_flags["names_and_personas"] = True
            if entry["confidence"] == "red":
                buckets["red_confidence"]["hits"] += 1
                hit_flags["red_confidence"] = True

        for match in phrase_re.finditer(text):
            entry = phrase_map[match.group(0).lower()]
            key = f"phrase:{entry['term']}"
            term_counts[key] += 1
            seen_terms.add(key)
            term_meta.setdefault(key, entry)
            buckets["all_literal"]["hits"] += 1
            hit_flags["all_literal"] = True
            if entry["confidence"] == "red":
                buckets["red_confidence"]["hits"] += 1
                hit_flags["red_confidence"] = True
            if "fiction" in entry["subcategory"].lower():
                buckets["fiction_phrases"]["hits"] += 1
                hit_flags["fiction_phrases"] = True

        for key in seen_terms:
            term_story_counts[key] += 1
        for bname, flagged in hit_flags.items():
            if flagged:
                buckets[bname]["stories"] += 1

    denom_1k = max(total_words / 1000.0, 1e-9)

    def _pack(stats: dict[str, int]) -> dict[str, Any]:
        return {
            "total_hits": int(stats["hits"]),
            "stories_with_hit": int(stats["stories"]),
            "story_hit_rate": stats["stories"] / n_stories,
            "rate_per_1k_words": stats["hits"] / denom_1k if total_words else 0.0,
        }

    top_terms = []
    for key, cnt in term_counts.most_common(20):
        entry = term_meta[key]
        top_terms.append(
            {
                "term": entry["term"],
                "category": entry["category_key"],
                "subcategory": entry["subcategory"],
                "confidence": entry["confidence"],
                "count": int(cnt),
                "story_count": int(term_story_counts[key]),
                "rate_per_1k_words": cnt / denom_1k if total_words else 0.0,
            }
        )

    return {
        "n_stories": n_stories,
        "total_words": total_words,
        "corpus_name": m["name"],
        "corpus_version": m["version"],
        "corpus_generated": m["generated"],
        "corpus_entry_count": m["entry_count"],
        "matchable_names_count": len(name_map),
        "matchable_phrases_count": len(phrase_map),
        "skipped_meta_entries_count": m["skipped_count"],
        "all_literal": _pack(buckets["all_literal"]),
        "red_confidence": _pack(buckets["red_confidence"]),
        "fiction_phrases": _pack(buckets["fiction_phrases"]),
        "names_and_personas": _pack(buckets["names_and_personas"]),
        "top_triggered_terms": top_terms,
    }


# ---------------------------------------------------------------------------
# 6. Filter verbs & named emotion labels (weak / tense-sensitive diagnostics)
# ---------------------------------------------------------------------------

def _score_word_list(
    texts: list[str], word_counts: list[int], regex: re.Pattern[str]
) -> dict[str, Any]:
    n_stories = len(texts)
    total_words = sum(word_counts)
    total_hits = 0
    stories_with_hit = 0
    counts: Counter[str] = Counter()

    for text in texts:
        hits = [m.group(0).lower() for m in regex.finditer(text)]
        if hits:
            stories_with_hit += 1
            total_hits += len(hits)
            counts.update(hits)

    denom_1k = max(total_words / 1000.0, 1e-9)
    return {
        "total_hits": total_hits,
        "stories_with_hit": stories_with_hit,
        "story_hit_rate": stories_with_hit / n_stories if n_stories else 0.0,
        "rate_per_1k_words": total_hits / denom_1k if total_words else 0.0,
        "top_terms": [{"term": t, "count": int(c)} for t, c in counts.most_common(12)],
    }


def compute_filter_and_emotion_rates(texts: list[str]) -> dict[str, Any]:
    """Compute filter-verb and named-emotion label rates per 1,000 words.

    Held-out diagnostic only — marked weak/descriptive: tense differences
    (present-tense summaries vs past-tense fiction) strongly shift individual
    filter-verb forms, and named emotions did not separate AI above human on
    `calib_pairs.jsonl` `prose_*` (human 4.90/1k vs AI 3.60/1k).
    """
    n_stories = len(texts)
    if n_stories == 0:
        return {"n_stories": 0, "total_words": 0}

    word_counts = [len(tokenize_words(t)) for t in texts]
    return {
        "n_stories": n_stories,
        "total_words": sum(word_counts),
        "filter_verbs_perception": _score_word_list(texts, word_counts, _FILTER_PERC_RE),
        "filter_verbs_broad": _score_word_list(texts, word_counts, _FILTER_BROAD_RE),
        "named_emotions": _score_word_list(texts, word_counts, _EMOTION_RE),
    }


# ---------------------------------------------------------------------------
# 7. Moral / aphorism endings (low-recall heuristic, excerpt-limited)
# ---------------------------------------------------------------------------

def _extract_last_sentence(text: str) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    last_para = lines[-1]
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(last_para) if p.strip()]
    return parts[-1] if parts else last_para


def compute_moral_ending_rate(texts: list[str]) -> dict[str, Any]:
    """Share of passages whose last sentence matches detachable-aphorism regexes.

    Documents what regex heuristics catch: gnomic openings (`Sometimes`, `In the end`,
    `The truth was`), explicit lesson/reminder formulas (`a reminder that`, `taught him
    that`, `the road ahead`), `wasn't about X, it was Y` closers, `It takes...`/`To X
    is to Y`, and abstract-noun gnomic statements (`Grief is...`, `Silence leaves...`).
    A regex misses implicit, image-based, or ironic morals and produces false positives
    on literal phrases (e.g. `kept his eyes on the road ahead`). Unreliable on
    mid-scene excerpts.
    """
    n_stories = len(texts)
    if n_stories == 0:
        return {"n_stories": 0, "stories_with_hit": 0, "story_hit_rate": 0.0}

    stories_with_hit = 0
    pattern_counts: Counter[str] = Counter()
    matched_examples: list[dict[str, Any]] = []

    for text in texts:
        last_sent = _extract_last_sentence(text)
        stripped = last_sent.lstrip("\"'“‘—- ")
        matched_pats = [
            name for name, pat in _MORAL_ENDING_PATTERNS if pat.search(stripped)
        ]
        if matched_pats:
            stories_with_hit += 1
            pattern_counts.update(matched_pats)
            if len(matched_examples) < 10:
                matched_examples.append(
                    {
                        "patterns": matched_pats,
                        "last_sentence": last_sent[:220],
                    }
                )

    return {
        "n_stories": n_stories,
        "stories_with_hit": stories_with_hit,
        "story_hit_rate": stories_with_hit / n_stories,
        "pattern_counts": {name: int(pattern_counts[name]) for name, _ in _MORAL_ENDING_PATTERNS},
        "matched_examples": matched_examples,
    }


# ---------------------------------------------------------------------------
# 9. Zero-TTS lexical alternation (held-out rhythm / cadence diagnostic)
# ---------------------------------------------------------------------------

LEXICAL_CONTENT_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM", "INTJ"})
_CLAUSE_FINAL_PUNCT = frozenset({",", ";", ":", ".", "!", "?", "...", "\u2026"})
_CLOSING_WRAPPER_PUNCT = frozenset({")", "]", "}", '"', "\u201d", "\u2019", "'"})


def _lag1_autocorr(values: np.ndarray) -> float | None:
    if values.size < 3:
        return None
    x = values[:-1]
    y = values[1:]
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    return None if math.isnan(r) else r


def _optional_summary_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n_valid": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    return {"n_valid": len(values), **_summary_stats(values)}


def _extract_doc_lexical_alternation(doc: Any) -> dict[str, float | None]:
    is_content_seq: list[float] = []
    wordlen_seq: list[float] = []
    zipf_seq: list[float] = []
    cf_zipfs: list[float] = []

    tokens = list(doc)
    n_tok = len(tokens)
    for idx, tok in enumerate(tokens):
        if tok.is_punct or tok.is_space or not any(ch.isalnum() for ch in tok.text):
            continue
        is_content_seq.append(1.0 if tok.pos_ in LEXICAL_CONTENT_POS else 0.0)
        wordlen_seq.append(float(len(tok.text)))
        zf = float(zipf_frequency(tok.text.lower(), "en"))
        zipf_seq.append(zf)
        nxt = idx + 1
        while nxt < n_tok and tokens[nxt].text in _CLOSING_WRAPPER_PUNCT:
            nxt += 1
        if nxt < n_tok and tokens[nxt].text in _CLAUSE_FINAL_PUNCT:
            cf_zipfs.append(zf)

    if len(cf_zipfs) >= 3:
        cf_arr = np.asarray(cf_zipfs, dtype=np.float64)
        cf_cv: float | None = float(np.std(cf_arr) / (abs(float(np.mean(cf_arr))) + 1e-6))
    else:
        cf_cv = None

    # lag1_autocorr(-x) == lag1_autocorr(x) and CV(-x) == CV(x); metric names keep
    # the `negzipf_*` convention from the audiobook-prosody E1 audit for continuity.
    return {
        "content_lag1_autocorr": _lag1_autocorr(np.asarray(is_content_seq, dtype=np.float64)),
        "wordlen_lag1_autocorr": _lag1_autocorr(np.asarray(wordlen_seq, dtype=np.float64)),
        "negzipf_lag1_autocorr": _lag1_autocorr(np.asarray(zipf_seq, dtype=np.float64)),
        "clause_final_negzipf_cv": cf_cv,
    }


def compute_lexical_alternation(
    texts: list[str],
    *,
    docs: list[Any] | None = None,
) -> dict[str, Any]:
    """Compute zero-TTS lexical alternation diagnostics across a corpus.

    Measures per-document lag-1 autocorrelation of content-word class, word length,
    and Zipf frequency plus clause-final Zipf frequency dispersion. Undefined passages
    (<3 words, zero variance, or <3 clause-final words) are excluded from means rather
    than imputed as 0.0.
    """
    if docs is None:
        nlp = _get_pos_tagger()
        docs = list(nlp.pipe(texts, batch_size=32))

    buckets: dict[str, list[float]] = {
        "content_lag1_autocorr": [],
        "wordlen_lag1_autocorr": [],
        "negzipf_lag1_autocorr": [],
        "clause_final_negzipf_cv": [],
    }
    for doc in docs:
        feats = _extract_doc_lexical_alternation(doc)
        for key, val in feats.items():
            if val is not None:
                buckets[key].append(val)

    return {
        "n_stories": len(docs),
        **{key: _optional_summary_stats(vals) for key, vals in buckets.items()},
    }


# ---------------------------------------------------------------------------
# Corpus & paired comparison entry points
# ---------------------------------------------------------------------------

def score_corpus(
    corpus: LoadedCorpus,
    embeddings: np.ndarray | None = None,
    *,
    pos_n: int = 5,
    min_template_count: int = 2,
    scr_tau: float = 0.85,
) -> dict[str, Any]:
    """Run all Part A CPU diagnostics on one corpus."""
    texts = [r.text for r in corpus.records]
    prompt_ids = [r.prompt_id for r in corpus.records]
    models = sorted({r.model for r in corpus.records if r.model})

    # Tag once with spaCy and share across Shaib POS templates and lexical alternation.
    spacy_docs = list(_get_pos_tagger().pipe(texts, batch_size=32)) if texts else []
    pretagged = _extract_ptb_sequences(spacy_docs)

    return {
        "label": corpus.label,
        "source_path": corpus.source_path,
        "schema": corpus.schema,
        "text_field": corpus.text_field,
        "is_excerpt": corpus.is_excerpt,
        "models": models,
        "n_records": len(corpus.records),
        "shaib": compute_shaib_metrics(
            texts,
            prompt_ids=prompt_ids,
            pos_n=pos_n,
            min_template_count=min_template_count,
            pretagged=pretagged,
        ),
        "elias": compute_elias_collapse(texts),
        "scr": compute_scr_and_spread(
            texts,
            prompt_ids=prompt_ids,
            embeddings=embeddings,
            tau_default=scr_tau,
        ),
        "surface_craft": compute_surface_craft(corpus.records),
        "aistoryhub_cliches": compute_aistoryhub_cliches(texts),
        "filter_and_emotion": compute_filter_and_emotion_rates(texts),
        "moral_endings": compute_moral_ending_rate(texts),
        "lexical_alternation": compute_lexical_alternation(texts, docs=spacy_docs),
    }


def compare_corpora(
    left: LoadedCorpus,
    right: LoadedCorpus,
    *,
    left_embeddings: np.ndarray | None = None,
    right_embeddings: np.ndarray | None = None,
    pos_n: int = 5,
    min_template_count: int = 2,
    scr_tau: float = 0.85,
) -> dict[str, Any]:
    """Score two paired corpora and compute paired word-count and metric deltas.

    Deltas are computed as `right - left` (e.g. `after - before`, or
    `inkling - glm53`).
    """
    pairs, left_only, right_only = pair_corpora(left, right)
    if not pairs:
        raise ValueError("No matched records to compare")
    if (left_embeddings is None) != (right_embeddings is None):
        raise ValueError("Supply embeddings for both corpora or neither")

    def aligned(corpus, embeddings, records):
        if embeddings is not None:
            if embeddings.shape[0] != len(corpus.records):
                raise ValueError("Embedding row count must match the input corpus")
            indices = {r.pair_key: i for i, r in enumerate(corpus.records)}
            embeddings = embeddings[[indices[r.pair_key] for r in records]]
        return replace(corpus, records=records), embeddings

    left, left_embeddings = aligned(left, left_embeddings, [l for l, _ in pairs])
    right, right_embeddings = aligned(right, right_embeddings, [r for _, r in pairs])
    left_res = score_corpus(
        left,
        embeddings=left_embeddings,
        pos_n=pos_n,
        min_template_count=min_template_count,
        scr_tau=scr_tau,
    )
    right_res = score_corpus(
        right,
        embeddings=right_embeddings,
        pos_n=pos_n,
        min_template_count=min_template_count,
        scr_tau=scr_tau,
    )

    text_deltas: list[float] = []
    left_text_wcs: list[float] = []
    right_text_wcs: list[float] = []

    reported_deltas: list[float] = []
    left_rep_wcs: list[float] = []
    right_rep_wcs: list[float] = []

    for lrec, rrec in pairs:
        lwc = float(len(tokenize_words(lrec.text)))
        rwc = float(len(tokenize_words(rrec.text)))
        left_text_wcs.append(lwc)
        right_text_wcs.append(rwc)
        text_deltas.append(rwc - lwc)

        if lrec.reported_prose_words is not None and rrec.reported_prose_words is not None:
            lr = float(lrec.reported_prose_words)
            rr = float(rrec.reported_prose_words)
            left_rep_wcs.append(lr)
            right_rep_wcs.append(rr)
            reported_deltas.append(rr - lr)

    def _paired_wc_summary(
        lvals: list[float], rvals: list[float], deltas: list[float]
    ) -> dict[str, Any] | None:
        if not deltas:
            return None
        l_mean = float(np.mean(lvals))
        r_mean = float(np.mean(rvals))
        d_mean = float(np.mean(deltas))
        pct = (100.0 * d_mean / l_mean) if l_mean > 0 else 0.0
        return {
            "n_pairs": len(deltas),
            "left_mean": l_mean,
            "right_mean": r_mean,
            "left_median": float(np.median(lvals)),
            "right_median": float(np.median(rvals)),
            "delta_mean_right_minus_left": d_mean,
            "delta_median_right_minus_left": float(np.median(deltas)),
            "delta_pct": pct,
        }

    def _diff(a: float | None, b: float | None) -> float | None:
        if a is None or b is None:
            return None
        return float(b - a)

    deltas_summary = {
        "direction": f"{right.label} - {left.label}",
        "shaib_template_rate": _diff(
            left_res["shaib"]["template_rate"], right_res["shaib"]["template_rate"]
        ),
        "shaib_templates_per_token": _diff(
            left_res["shaib"]["templates_per_token"],
            right_res["shaib"]["templates_per_token"],
        ),
        "shaib_compression_ratio_gzip": _diff(
            left_res["shaib"]["compression_ratio_gzip"],
            right_res["shaib"]["compression_ratio_gzip"],
        ),
        "shaib_homogenization_rougel": _diff(
            left_res["shaib"]["homogenization_rougel"],
            right_res["shaib"]["homogenization_rougel"],
        ),
        "shaib_ngram_diversity_score": _diff(
            left_res["shaib"]["ngram_diversity_score"],
            right_res["shaib"]["ngram_diversity_score"],
        ),
        "elias_story_hit_rate": _diff(
            left_res["elias"]["story_hit_rate"], right_res["elias"]["story_hit_rate"]
        ),
        "elias_rate_per_1k_words": _diff(
            left_res["elias"]["rate_per_1k_words"], right_res["elias"]["rate_per_1k_words"]
        ),
        "scr_pairwise_cosine_mean": _diff(
            left_res["scr"]["pairwise_cosine"]["mean"],
            right_res["scr"]["pairwise_cosine"]["mean"],
        ),
        "scr_vendi_score": _diff(
            left_res["scr"]["vendi_score"], right_res["scr"]["vendi_score"]
        ),
        "scr_prompt_scr_at_default": _diff(
            left_res["scr"]["prompt_scr_at_default"],
            right_res["scr"]["prompt_scr_at_default"],
        ),
        "surface_not_but_strict_per_1k": _diff(
            left_res["surface_craft"]["not_but_strict_per_1k_words"],
            right_res["surface_craft"]["not_but_strict_per_1k_words"],
        ),
        "surface_not_but_broad_per_1k": _diff(
            left_res["surface_craft"]["not_but_broad_per_1k_words"],
            right_res["surface_craft"]["not_but_broad_per_1k_words"],
        ),
        "surface_markdown_heading_story_rate": _diff(
            left_res["surface_craft"]["markdown_heading_story_rate"],
            right_res["surface_craft"]["markdown_heading_story_rate"],
        ),
        "aistoryhub_red_per_1k": _diff(
            left_res["aistoryhub_cliches"]["red_confidence"]["rate_per_1k_words"],
            right_res["aistoryhub_cliches"]["red_confidence"]["rate_per_1k_words"],
        ),
        "aistoryhub_all_per_1k": _diff(
            left_res["aistoryhub_cliches"]["all_literal"]["rate_per_1k_words"],
            right_res["aistoryhub_cliches"]["all_literal"]["rate_per_1k_words"],
        ),
        "aistoryhub_fiction_per_1k": _diff(
            left_res["aistoryhub_cliches"]["fiction_phrases"]["rate_per_1k_words"],
            right_res["aistoryhub_cliches"]["fiction_phrases"]["rate_per_1k_words"],
        ),
        "aistoryhub_names_per_1k": _diff(
            left_res["aistoryhub_cliches"]["names_and_personas"]["rate_per_1k_words"],
            right_res["aistoryhub_cliches"]["names_and_personas"]["rate_per_1k_words"],
        ),
        "filter_verbs_perception_per_1k": _diff(
            left_res["filter_and_emotion"]["filter_verbs_perception"]["rate_per_1k_words"],
            right_res["filter_and_emotion"]["filter_verbs_perception"]["rate_per_1k_words"],
        ),
        "named_emotions_per_1k": _diff(
            left_res["filter_and_emotion"]["named_emotions"]["rate_per_1k_words"],
            right_res["filter_and_emotion"]["named_emotions"]["rate_per_1k_words"],
        ),
        "moral_endings_story_rate": _diff(
            left_res["moral_endings"]["story_hit_rate"],
            right_res["moral_endings"]["story_hit_rate"],
        ),
        "lexical_content_lag1_autocorr": _diff(
            left_res["lexical_alternation"]["content_lag1_autocorr"]["mean"],
            right_res["lexical_alternation"]["content_lag1_autocorr"]["mean"],
        ),
        "lexical_wordlen_lag1_autocorr": _diff(
            left_res["lexical_alternation"]["wordlen_lag1_autocorr"]["mean"],
            right_res["lexical_alternation"]["wordlen_lag1_autocorr"]["mean"],
        ),
        "lexical_negzipf_lag1_autocorr": _diff(
            left_res["lexical_alternation"]["negzipf_lag1_autocorr"]["mean"],
            right_res["lexical_alternation"]["negzipf_lag1_autocorr"]["mean"],
        ),
        "lexical_clause_final_negzipf_cv": _diff(
            left_res["lexical_alternation"]["clause_final_negzipf_cv"]["mean"],
            right_res["lexical_alternation"]["clause_final_negzipf_cv"]["mean"],
        ),
    }

    return {
        "diagnostic_only": True,
        "warning": (
            "Held-out evaluation diagnostics only. Do not wire these metrics as GRPO rewards."
        ),
        "pairing": {
            "n_paired": len(pairs),
            "left_only_count": len(left_only),
            "right_only_count": len(right_only),
            "text_word_count_delta": _paired_wc_summary(
                left_text_wcs, right_text_wcs, text_deltas
            ),
            "reported_prose_word_count_delta": _paired_wc_summary(
                left_rep_wcs, right_rep_wcs, reported_deltas
            ),
        },
        "deltas_right_minus_left": deltas_summary,
        "left": left_res,
        "right": right_res,
    }

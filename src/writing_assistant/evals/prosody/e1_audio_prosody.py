"""E1: Acoustic / Prosodic AI-Fiction Fingerprint (CPU-only TTS + MMS_FA + Wavelet CWT).

Synthesizes matched human vs. AI fiction passages with Kokoro-82M on CPU, aligns words
with torchaudio MMS_FA, extracts Continuous Wavelet Transform (CWT) prominence and
boundary contours via wavelet_prosody_toolkit, and tests whether acoustic/prosodic
features add signal beyond orthographic & surface controls.

Audio dependencies (kokoro, torch, torchaudio, tgt, soundfile, wavelet_prosody_toolkit,
yaml) are lazy-imported inside functions so this module can be imported and unit-tested
in the default repo virtualenv without audio packages installed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import inspect
import json
import math
import os
import random
import re
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constants & Feature Lists
# ---------------------------------------------------------------------------

ACOUSTIC_FEATURES: tuple[str, ...] = (
    "prom_mean",
    "prom_std",
    "prom_cv",
    "prom_iqr",
    "prom_entropy_3way",
    "prom_high_frac",
    "prom_lag1_autocorr",
    "clause_final_prom_mean",
    "clause_final_prom_cv",
    "clause_final_high_frac",
    "clause_final_minus_internal_prom",
    "bound_mean",
    "bound_std",
    "pause_rate_per_100w",
    "pause_dur_mean",
    "pause_dur_cv",
    "breath_unit_len_mean",
    "breath_unit_len_cv",
    "breath_unit_burstiness",
    "speech_rate_wps",
    "word_dur_cv",
    "f0_semitone_iqr",
)

ORTHO_FEATURES: tuple[str, ...] = (
    "word_count",
    "sent_len_words_mean",
    "sent_len_words_cv",
    "sent_len_words_burstiness",
    "sent_len_chars_burstiness",
    "comma_per_100w",
    "punct_per_100w",
    "dialogue_quote_frac",
    "gzip_ratio",
    "distinct_2",
    "content_word_frac",
)

TEXT_ALT_FEATURES: tuple[str, ...] = (
    "content_lag1_autocorr",
    "wordlen_lag1_autocorr",
    "negzipf_lag1_autocorr",
    "clause_final_negzipf_cv",
)

TEXT_ALL_FEATURES: tuple[str, ...] = ORTHO_FEATURES + TEXT_ALT_FEATURES

RESIDUAL_COVARIATES: tuple[str, ...] = TEXT_ALL_FEATURES

DEFAULT_BUCKETS: tuple[str, ...] = ("prose_narration", "prose_dialogue")
CLAUSE_FINAL_PUNCT = frozenset({",", ";", ":", ".", "!", "?"})
CONTENT_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV", "PROPN"})
ALT_CONTENT_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM", "INTJ"})
SILENCE_SYMBOLS = frozenset(
    {"#", "!pau", "<s>", "pau", "sp", "!sil", "sil", "", " ", "<p>", "<p:>", ".", ",", "?"}
)
DEFAULT_WPT_CONFIG = Path(
    "/data/jimyao/research/writing-assistant/audiobook-prosody/v0/tools/"
    "wavelet_prosody_toolkit/wavelet_prosody_toolkit/configs/libritts.yaml"
)

_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Capt|Col|Gen|Lt|Sgt|vs|etc|e\.g|i\.e)\.$",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_QUOTED_SPAN_RE = re.compile(r'"[^"\n]*"')

_SPACY_NLP: Any = None


def _get_spacy_nlp() -> Any:
    global _SPACY_NLP
    if _SPACY_NLP is None:
        import spacy

        _SPACY_NLP = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    return _SPACY_NLP


# ---------------------------------------------------------------------------
# Typography Normalization & Sentence-Aligned Prefix Truncation
# ---------------------------------------------------------------------------


def normalize_typography(text: str) -> str:
    """Normalize typography identically for human and AI passages before TTS and scoring."""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    # Strip Markdown headings at line start
    s = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", s)
    # Strip Markdown bold / italic markers without crossing newlines
    s = re.sub(r"\*\*([^\n*]+?)\*\*", r"\1", s)
    s = re.sub(r"__([^\n_]+?)__", r"\1", s)
    s = re.sub(r"\*([^\n*]+?)\*", r"\1", s)
    s = re.sub(r"(?<!\w)_([^\n_]+?)_(?!\w)", r"\1", s)
    # Normalize curly quotes and primes
    s = (
        s.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u201e", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201a", "'")
    )
    # Normalize em/en dashes and double-hyphens to spaced ASCII dash
    s = re.sub(r"\s*[\u2014\u2013]\s*", " - ", s)
    s = re.sub(r"\s*--\s*", " - ", s)
    # Normalize ellipses
    s = s.replace("\u2026", "...")
    # Collapse repeated whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_sentences(text: str) -> list[str]:
    """Split normalized prose into sentences, handling quotes and common abbreviations."""
    s = text.strip()
    if not s:
        return []
    # Split on sentence-ending punctuation (optionally followed by closing quotes/parens)
    # followed by whitespace. Rejoin if the preceding token is a common abbreviation.
    raw_parts = re.split(r"(?<=[.!?])(?=(?:[\"')\]]*)\s+)", s)
    sentences: list[str] = []
    buf = ""
    for part in raw_parts:
        # Move leading closing quotes/parens back onto previous buffer
        m = re.match(r"^([\"')\]]+)(?:\s+(.*))?$", part)
        if m and buf:
            buf += m.group(1)
            rest = (m.group(2) or "").strip()
            if _ABBREV_RE.search(buf):
                buf = (buf + " " + rest).strip() if rest else buf
                continue
            sentences.append(buf.strip())
            buf = rest
            continue
        piece = part.strip()
        if not piece:
            continue
        if buf:
            if _ABBREV_RE.search(buf):
                buf = f"{buf} {piece}"
            else:
                sentences.append(buf.strip())
                buf = piece
        else:
            buf = piece
    if buf.strip():
        sentences.append(buf.strip())
    return sentences


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def truncate_sentence_prefix(text: str, max_words: int = 150, min_words: int = 40) -> str:
    """Truncate text to a complete-sentence prefix targeting max_words.

    Keeps complete sentences while total words <= max_words. If the prefix is still
    shorter than min_words and adding the next sentence stays within 1.25 * max_words,
    includes that sentence. If even the first sentence exceeds max_words, truncates it
    at the nearest clause boundary or word limit.
    """
    sentences = split_sentences(text)
    if not sentences:
        return ""
    acc: list[str] = []
    total = 0
    for sent in sentences:
        w = count_words(sent)
        if total + w <= max_words:
            acc.append(sent)
            total += w
        elif not acc:
            # First sentence alone exceeds max_words: truncate at max_words tokens
            tokens = sent.split()
            kept: list[str] = []
            wc = 0
            for tok in tokens:
                kept.append(tok)
                wc += count_words(tok)
                if wc >= max_words:
                    break
            acc.append(" ".join(kept))
            total = wc
            break
        elif total < min_words and total + w <= int(max_words * 1.25):
            acc.append(sent)
            total += w
            break
        else:
            break
    return " ".join(acc).strip()


# ---------------------------------------------------------------------------
# Math & Orthographic Helpers
# ---------------------------------------------------------------------------


def burstiness(values: list[float] | np.ndarray) -> float:
    """Goh-Barabasi burstiness B = (sigma - mu) / (sigma + mu)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=0))
    denom = sigma + mu
    if denom <= 0.0:
        return 0.0
    return float((sigma - mu) / denom)


def safe_cv(values: list[float] | np.ndarray, *, positive_only: bool = False) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if positive_only:
        arr = arr[arr > 0.0]
    if arr.size < 2:
        return 0.0
    mu = float(np.mean(arr))
    if mu <= 0.0:
        return 0.0
    return float(np.std(arr, ddof=0) / mu)


def shannon_entropy_3way(prominences: np.ndarray) -> float:
    """Shannon entropy (bits) of Talman 3-way discretized prominence (<0.4, <1.2, >=1.2)."""
    if prominences.size == 0:
        return 0.0
    c0 = int(np.sum(prominences < 0.4))
    c1 = int(np.sum((prominences >= 0.4) & (prominences < 1.2)))
    c2 = int(np.sum(prominences >= 1.2))
    total = float(prominences.size)
    ent = 0.0
    for c in (c0, c1, c2):
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return float(ent)


def lag1_autocorr(values: np.ndarray) -> float:
    if values.size < 3:
        return 0.0
    x = values[:-1]
    y = values[1:]
    if float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    r = float(np.corrcoef(x, y)[0, 1])
    return 0.0 if math.isnan(r) else r


def _extract_text_alternation_features(doc: Any) -> dict[str, float]:
    """Compute zero-TTS text-level alternation controls from a spaCy Doc."""
    from wordfreq import zipf_frequency

    is_content_seq: list[float] = []
    wordlen_seq: list[float] = []
    negzipf_seq: list[float] = []
    cf_negzipfs: list[float] = []

    tokens = list(doc)
    for idx, tok in enumerate(tokens):
        if tok.is_punct or tok.is_space or not any(ch.isalnum() for ch in tok.text):
            continue
        is_content_seq.append(1.0 if tok.pos_ in ALT_CONTENT_POS else 0.0)
        wordlen_seq.append(float(len(tok.text)))
        nz = -float(zipf_frequency(tok.text.lower(), "en"))
        negzipf_seq.append(nz)
        if idx + 1 < len(tokens) and tokens[idx + 1].text in CLAUSE_FINAL_PUNCT:
            cf_negzipfs.append(nz)

    if len(cf_negzipfs) >= 3:
        cf_arr = np.asarray(cf_negzipfs, dtype=np.float64)
        cf_negzipf_cv = float(np.std(cf_arr) / (abs(float(np.mean(cf_arr))) + 1e-6))
    else:
        cf_negzipf_cv = 0.0

    return {
        "content_lag1_autocorr": lag1_autocorr(np.asarray(is_content_seq, dtype=np.float64)),
        "wordlen_lag1_autocorr": lag1_autocorr(np.asarray(wordlen_seq, dtype=np.float64)),
        "negzipf_lag1_autocorr": lag1_autocorr(np.asarray(negzipf_seq, dtype=np.float64)),
        "clause_final_negzipf_cv": cf_negzipf_cv,
    }


def extract_orthographic_features(text: str, *, nlp: Any | None = None) -> dict[str, float]:
    """Compute orthographic, surface, and text-alternation controls on normalized text."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    word_count = len(words)
    sentences = split_sentences(text)
    sent_word_lens = [max(1, count_words(s)) for s in sentences] if sentences else [max(1, word_count)]
    sent_char_lens = [len(s) for s in sentences] if sentences else [len(text)]

    comma_count = text.count(",")
    punct_count = sum(text.count(ch) for ch in (",", ";", ":", ".", "!", "?", "-"))
    denom_100w = max(word_count, 1) / 100.0

    quoted_chars = sum(len(m.group(0)) for m in _QUOTED_SPAN_RE.finditer(text))
    dialogue_quote_frac = min(1.0, quoted_chars / max(len(text), 1))

    raw_bytes = text.encode("utf-8")
    compressed = gzip.compress(raw_bytes)
    gzip_ratio = len(raw_bytes) / max(len(compressed), 1)

    if len(words) >= 2:
        bigrams = list(zip(words[:-1], words[1:]))
        distinct_2 = len(set(bigrams)) / len(bigrams)
    else:
        distinct_2 = 0.0

    spacy_nlp = nlp if nlp is not None else _get_spacy_nlp()
    doc = spacy_nlp(text)
    non_punct = [tok for tok in doc if not tok.is_punct and not tok.is_space]
    if non_punct:
        content_word_frac = sum(1 for tok in non_punct if tok.pos_ in CONTENT_POS) / len(non_punct)
    else:
        content_word_frac = 0.0

    text_alt = _extract_text_alternation_features(doc)

    return {
        "word_count": float(word_count),
        "sent_len_words_mean": float(np.mean(sent_word_lens)),
        "sent_len_words_cv": safe_cv(sent_word_lens),
        "sent_len_words_burstiness": burstiness(sent_word_lens),
        "sent_len_chars_burstiness": burstiness(sent_char_lens),
        "comma_per_100w": float(comma_count / denom_100w),
        "punct_per_100w": float(punct_count / denom_100w),
        "dialogue_quote_frac": float(dialogue_quote_frac),
        "gzip_ratio": float(gzip_ratio),
        "distinct_2": float(distinct_2),
        "content_word_frac": float(content_word_frac),
        **text_alt,
    }


# ---------------------------------------------------------------------------
# MMS_FA Word Tokenization & Clause-Final Mapping
# ---------------------------------------------------------------------------


def tokenize_for_alignment(text: str) -> list[tuple[str, bool]]:
    """Map normalized prose to (mms_fa_token, is_clause_final) pairs.

    Splits hyphenated words into sub-words, strips non-ASCII accents, keeps only
    a-z and internal apostrophes, and maps digit-bearing tokens to MMS_FA's
    wildcard '*' so the forced aligner never crashes on unseen characters.
    """
    out: list[tuple[str, bool]] = []
    for raw in text.split():
        # Strip outer quotes / brackets to detect clause-final punctuation
        stripped_end = raw.rstrip("\"'”’)]}")
        is_clause_final = bool(stripped_end) and (stripped_end[-1] in CLAUSE_FINAL_PUNCT)

        # Normalize accents -> ASCII
        ascii_raw = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode("ascii")
        # Split on hyphens so compound words align cleanly
        parts = [p for p in ascii_raw.split("-") if p]
        sub_tokens: list[str] = []
        for part in parts:
            low = part.lower()
            if any(ch.isdigit() for ch in low):
                sub_tokens.append("*")
                continue
            cleaned = re.sub(r"[^a-z']", "", low).strip("'")
            # Collapse repeated internal apostrophes
            cleaned = re.sub(r"'{2,}", "'", cleaned)
            if cleaned:
                sub_tokens.append(cleaned)

        if not sub_tokens:
            # Standalone punctuation token: mark preceding word as clause-final if applicable
            if is_clause_final and out:
                prev_tok, _ = out[-1]
                out[-1] = (prev_tok, True)
            continue

        for idx, tok in enumerate(sub_tokens):
            out.append((tok, is_clause_final if idx == len(sub_tokens) - 1 else False))
    return out


# ---------------------------------------------------------------------------
# Acoustic Feature Computation from Aligned Words & CWT Arrays
# ---------------------------------------------------------------------------


def compute_acoustic_features(
    word_intervals: list[tuple[float, float, str, bool]],
    word_prominences: np.ndarray,
    word_boundaries: np.ndarray,
    raw_pitch: np.ndarray,
) -> dict[str, float]:
    """Compute all 22 acoustic/CWT prosody features from aligned words and CWT outputs.

    Args:
        word_intervals: List of (start_s, end_s, word, is_clause_final) for non-silence words.
        word_prominences: 1D array of continuous CWT prominences aligned 1-to-1 with word_intervals.
        word_boundaries: 1D array of continuous CWT boundary strengths aligned 1-to-1 with word_intervals.
        raw_pitch: 1D array of extracted F0 values (Hz); voiced frames have raw_pitch > 0.
    """
    n_words = len(word_intervals)
    proms = np.asarray(word_prominences, dtype=np.float64)
    bounds = np.asarray(word_boundaries, dtype=np.float64)
    if n_words == 0 or proms.size == 0:
        return {k: 0.0 for k in ACOUSTIC_FEATURES}

    # Prominence distribution
    prom_mean = float(np.mean(proms))
    prom_std = float(np.std(proms, ddof=0))
    prom_cv = safe_cv(proms, positive_only=True)
    prom_iqr = float(np.percentile(proms, 75) - np.percentile(proms, 25))
    prom_entropy_3way = shannon_entropy_3way(proms)
    prom_high_frac = float(np.mean(proms >= 1.2))
    prom_lag1_autocorr = lag1_autocorr(proms)

    # Clause-final vs. internal prominence
    cf_mask = np.array([w[3] for w in word_intervals], dtype=bool)
    cf_proms = proms[cf_mask]
    int_proms = proms[~cf_mask]
    clause_final_prom_mean = float(np.mean(cf_proms)) if cf_proms.size > 0 else prom_mean
    clause_final_prom_cv = safe_cv(cf_proms, positive_only=True) if cf_proms.size > 0 else 0.0
    clause_final_high_frac = float(np.mean(cf_proms >= 1.2)) if cf_proms.size > 0 else 0.0
    internal_prom_mean = float(np.mean(int_proms)) if int_proms.size > 0 else prom_mean
    clause_final_minus_internal_prom = clause_final_prom_mean - internal_prom_mean

    # Boundary strengths: exclude final sentinel boundary (hardcoded 1.0 in loma.get_boundaries)
    valid_bounds = bounds[:-1] if bounds.size > 1 else bounds
    bound_mean = float(np.mean(valid_bounds)) if valid_bounds.size > 0 else 0.0
    bound_std = float(np.std(valid_bounds, ddof=0)) if valid_bounds.size > 0 else 0.0

    # Inter-word pauses & breath units
    gaps = [
        max(0.0, word_intervals[i + 1][0] - word_intervals[i][1])
        for i in range(n_words - 1)
    ]
    pauses = [g for g in gaps if g >= 0.15]
    pause_rate_per_100w = float(len(pauses) / (n_words / 100.0))
    pause_dur_mean = float(np.mean(pauses)) if pauses else 0.0
    pause_dur_cv = safe_cv(pauses) if len(pauses) >= 2 else 0.0

    breath_units: list[int] = []
    cur_len = 1
    for g in gaps:
        if g >= 0.20:
            breath_units.append(cur_len)
            cur_len = 1
        else:
            cur_len += 1
    breath_units.append(cur_len)
    breath_unit_len_mean = float(np.mean(breath_units))
    breath_unit_len_cv = safe_cv(breath_units)
    breath_unit_burstiness = burstiness(breath_units)

    # Word durations & speaking rate
    word_durs = np.array([max(1e-3, w[1] - w[0]) for w in word_intervals], dtype=np.float64)
    active_dur = float(np.sum(word_durs))
    speech_rate_wps = float(n_words / active_dur) if active_dur > 0.0 else 0.0
    word_dur_cv = safe_cv(word_durs)

    # F0 semitone IQR on voiced frames
    f0 = np.asarray(raw_pitch, dtype=np.float64)
    voiced = f0[f0 > 0.0]
    if voiced.size >= 4:
        med_f0 = float(np.median(voiced))
        semitones = 12.0 * np.log2(voiced / med_f0)
        f0_semitone_iqr = float(np.percentile(semitones, 75) - np.percentile(semitones, 25))
    else:
        f0_semitone_iqr = 0.0

    return {
        "prom_mean": prom_mean,
        "prom_std": prom_std,
        "prom_cv": prom_cv,
        "prom_iqr": prom_iqr,
        "prom_entropy_3way": prom_entropy_3way,
        "prom_high_frac": prom_high_frac,
        "prom_lag1_autocorr": prom_lag1_autocorr,
        "clause_final_prom_mean": clause_final_prom_mean,
        "clause_final_prom_cv": clause_final_prom_cv,
        "clause_final_high_frac": clause_final_high_frac,
        "clause_final_minus_internal_prom": clause_final_minus_internal_prom,
        "bound_mean": bound_mean,
        "bound_std": bound_std,
        "pause_rate_per_100w": pause_rate_per_100w,
        "pause_dur_mean": pause_dur_mean,
        "pause_dur_cv": pause_dur_cv,
        "breath_unit_len_mean": breath_unit_len_mean,
        "breath_unit_len_cv": breath_unit_len_cv,
        "breath_unit_burstiness": breath_unit_burstiness,
        "speech_rate_wps": speech_rate_wps,
        "word_dur_cv": word_dur_cv,
        "f0_semitone_iqr": f0_semitone_iqr,
    }


# ---------------------------------------------------------------------------
# CPU TTS + MMS_FA + Wavelet Prosody Toolkit Worker Pipeline (Lazy Imports)
# ---------------------------------------------------------------------------

_WORKER_STATE: dict[str, Any] = {}


def _init_worker(threads_per_worker: int, wpt_config_path: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    import torchaudio
    import yaml
    from kokoro import KPipeline

    torch.set_num_threads(threads_per_worker)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    with open(wpt_config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["duration"]["duration_tiers"] = ["words"]
    cfg["duration"]["weights"] = [1.0]

    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
    bundle = torchaudio.pipelines.MMS_FA
    align_model = bundle.get_model().to("cpu").eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    _WORKER_STATE["pipe"] = pipe
    _WORKER_STATE["align_model"] = align_model
    _WORKER_STATE["tokenizer"] = tokenizer
    _WORKER_STATE["aligner"] = aligner
    _WORKER_STATE["cfg"] = cfg
    _WORKER_STATE["nlp"] = _get_spacy_nlp()


def synthesize_align_cwt(text: str, state: dict[str, Any]) -> tuple[dict[str, float], float]:
    """Run Kokoro TTS -> MMS_FA alignment -> TextGrid -> Wavelet CWT on one passage."""
    import soundfile as sf
    import tgt
    import torch
    import torchaudio
    from wavelet_prosody_toolkit.prosody_tools import (
        cwt_utils,
        duration_processing,
        energy_processing,
        f0_processing,
        lab,
        loma,
        misc,
        smooth_and_interp,
    )

    pipe = state["pipe"]
    align_model = state["align_model"]
    tokenizer = state["tokenizer"]
    aligner = state["aligner"]
    cfg = state["cfg"]

    # 1. Kokoro TTS synthesis (24 kHz, CPU)
    chunks: list[np.ndarray] = []
    for _, _, audio in pipe(text, voice="af_heart", speed=1.0):
        arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        chunks.append(arr.astype(np.float32).reshape(-1))
    if not chunks:
        raise RuntimeError("Kokoro produced empty audio")
    wav = np.concatenate(chunks)
    sr = 24000
    total_dur = len(wav) / float(sr)

    # 2. Forced alignment with MMS_FA (16 kHz, CPU)
    aligned_tokens = tokenize_for_alignment(text)
    if len(aligned_tokens) < 2:
        raise RuntimeError(f"Too few alignable tokens: {len(aligned_tokens)}")

    wav_t = torch.from_numpy(wav).float().unsqueeze(0)
    wav16 = torchaudio.functional.resample(wav_t, sr, 16000)
    with torch.inference_mode():
        emission, _ = align_model(wav16)
    tokens = tokenizer([tok for tok, _ in aligned_tokens])
    spans = aligner(emission[0], tokens)
    ratio = wav16.shape[1] / float(emission.shape[1]) / 16000.0

    word_intervals: list[tuple[float, float, str, bool]] = []
    prev_end = 0.0
    for (tok, is_cf), word_spans in zip(aligned_tokens, spans):
        st = max(prev_end, float(word_spans[0].start) * ratio)
        en = max(st + 0.005, float(word_spans[-1].end) * ratio)
        en = min(en, total_dur)
        if en <= st:
            en = min(total_dur, st + 0.005)
        word_intervals.append((st, en, tok, is_cf))
        prev_end = en

    # 3. Build Praat TextGrid & run Wavelet Prosody Toolkit CWT in temp dir
    tg = tgt.TextGrid()
    tier = tgt.IntervalTier(start_time=0.0, end_time=max(total_dur, prev_end), name="words")
    cursor = 0.0
    for st, en, tok, _ in word_intervals:
        if st - cursor > 0.005:
            tier.add_annotation(tgt.Interval(cursor, st, ""))
        else:
            st = cursor
        if en <= st:
            en = st + 0.005
        tier.add_annotation(tgt.Interval(st, en, tok))
        cursor = en
    if tier.end_time - cursor > 0.005:
        tier.add_annotation(tgt.Interval(cursor, tier.end_time, ""))
    tg.add_tier(tier)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "utt.wav")
        tg_path = os.path.join(tmpdir, "utt.TextGrid")
        sf.write(wav_path, wav, sr, subtype="PCM_16")
        tgt.io.write_to_file(tg, tg_path, format="long")

        orig_sr, sig = misc.read_wav(wav_path)
        energy = energy_processing.extract_energy(
            sig,
            orig_sr,
            cfg["energy"]["band_min"],
            cfg["energy"]["band_max"],
            cfg["energy"]["calculation_method"],
        )
        energy = np.cbrt(energy + 1.0)
        if cfg["energy"]["smooth_energy"]:
            energy = smooth_and_interp.peak_smooth(energy, 30, 3)
            energy = smooth_and_interp.smooth(energy, 10)

        raw_pitch = f0_processing.extract_f0(
            sig,
            orig_sr,
            f0_min=cfg["f0"]["min_f0"],
            f0_max=cfg["f0"]["max_f0"],
            voicing=cfg["f0"]["voicing_threshold"],
            configuration=cfg["f0"]["pitch_tracker"],
        )
        pitch = f0_processing.process(raw_pitch)

        tiers = lab.read_textgrid(tg_path)
        dur_tiers = [tiers[level.lower()] for level in cfg["duration"]["duration_tiers"]]
        rate = duration_processing.get_duration_signal(
            dur_tiers,
            weights=cfg["duration"]["weights"],
            linear=cfg["duration"]["linear"],
            sil_symbols=cfg["duration"]["silence_symbols"],
            bump=cfg["duration"]["bump"],
        )
        if cfg["duration"]["delta_duration"]:
            rate = np.diff(rate)

        min_length = int(min(len(pitch), len(energy), len(rate)))
        pitch = pitch[:min_length]
        energy = energy[:min_length]
        rate = rate[:min_length]

        if cfg["feature_combination"]["type"] == "product":
            pitch = misc.normalize_minmax(pitch) ** cfg["feature_combination"]["weights"]["f0"]
            energy = misc.normalize_minmax(energy) ** cfg["feature_combination"]["weights"]["energy"]
            rate = misc.normalize_minmax(rate) ** cfg["feature_combination"]["weights"]["duration"]
            params = pitch * energy * rate
        else:
            params = (
                misc.normalize_std(pitch) * cfg["feature_combination"]["weights"]["f0"]
                + misc.normalize_std(energy) * cfg["feature_combination"]["weights"]["energy"]
                + misc.normalize_std(rate) * cfg["feature_combination"]["weights"]["duration"]
            )
        if cfg["feature_combination"]["detrend"]:
            params = smooth_and_interp.remove_bias(params, 800)
        params = misc.normalize_std(params)

        cwt, scales, freqs = cwt_utils.cwt_analysis(
            params,
            mother_name=cfg["wavelet"]["mother_wavelet"],
            period=cfg["wavelet"]["period"],
            num_scales=cfg["wavelet"]["num_scales"],
            scale_distance=cfg["wavelet"]["scale_distance"],
            apply_coi=False,
        )
        cwt = np.real(cwt)
        labels = tiers[cfg["labels"]["annotation_tier"].lower()]

        n_scales = int(cfg["wavelet"]["num_scales"])
        scale_dist = float(cfg["wavelet"]["scale_distance"])
        scales = (1.0 / freqs * 200.0) * 0.5
        unit_scale = int(misc.get_best_scale2(scales, labels))

        pos_start = max(0, min(n_scales - 2, unit_scale + int(cfg["loma"]["prom_start"] / scale_dist)))
        pos_end = max(pos_start + 1, min(n_scales, unit_scale + int(cfg["loma"]["prom_end"] / scale_dist)))
        neg_start = max(0, min(n_scales - 2, unit_scale + int(cfg["loma"]["boundary_start"] / scale_dist)))
        neg_end = max(neg_start + 1, min(n_scales, unit_scale + int(cfg["loma"]["boundary_end"] / scale_dist)))

        pos_loma = loma.get_loma(cwt, scales, pos_start, pos_end)
        neg_loma = loma.get_loma(-cwt, scales, neg_start, neg_end)

        max_loma = loma.get_prominences(pos_loma, labels)
        prominences = np.asarray(max_loma, dtype=np.float64)
        boundaries = np.asarray(loma.get_boundaries(max_loma, neg_loma, labels), dtype=np.float64)

    # Filter out silence intervals to match word_intervals 1-to-1
    word_idx = [i for i, lbl in enumerate(labels) if str(lbl[2]).strip() not in SILENCE_SYMBOLS]
    if len(word_idx) != len(word_intervals):
        # Fallback: align by min length if TextGrid dropped a tiny edge interval
        n = min(len(word_idx), len(word_intervals))
        word_idx = word_idx[:n]
        word_intervals = word_intervals[:n]

    word_proms = prominences[word_idx, 1]
    word_bounds = boundaries[word_idx, 1]
    feats = compute_acoustic_features(word_intervals, word_proms, word_bounds, raw_pitch)
    return feats, total_dur


def _process_one_job(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    text = job["text"]
    ortho = extract_orthographic_features(text, nlp=_WORKER_STATE["nlp"])
    acoustic, audio_dur_s = synthesize_align_cwt(text, _WORKER_STATE)
    elapsed_s = time.perf_counter() - t0
    return {
        "pair_id": job["pair_id"],
        "side": job["side"],
        "bucket": job["bucket"],
        "subsource": job["subsource"],
        "ai_family": job["ai_family"],
        "chosen_source": job["chosen_source"],
        "text": text,
        "audio_dur_s": round(audio_dur_s, 3),
        "elapsed_s": round(elapsed_s, 3),
        "features": {**ortho, **acoustic},
    }


# ---------------------------------------------------------------------------
# Dataset Selection & Stratified Sampling
# ---------------------------------------------------------------------------


def load_and_select_pairs(
    input_path: Path,
    *,
    buckets: tuple[str, ...] = DEFAULT_BUCKETS,
    n_per_bucket: int = 60,
    max_words: int = 150,
    min_words: int = 40,
    max_len_ratio: float = 1.35,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter, normalize, length-match, and stratify pairs across bucket & subsource."""
    rng = random.Random(seed)
    by_bucket_sub: dict[str, dict[str, list[dict[str, Any]]]] = {
        b: defaultdict(list) for b in buckets
    }
    stats_counts: dict[str, int] = Counter()

    with open(input_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            bucket = row.get("bucket", "")
            if bucket not in by_bucket_sub:
                continue
            stats_counts["in_target_buckets"] += 1

            h_text = truncate_sentence_prefix(
                normalize_typography(row["chosen"]), max_words=max_words, min_words=min_words
            )
            a_text = truncate_sentence_prefix(
                normalize_typography(row["rejected"]), max_words=max_words, min_words=min_words
            )
            w_h = count_words(h_text)
            w_a = count_words(a_text)
            if w_h < min_words or w_a < min_words:
                stats_counts["dropped_too_short"] += 1
                continue
            ratio = max(w_h, w_a) / float(min(w_h, w_a))
            if ratio > max_len_ratio:
                stats_counts["dropped_length_mismatch"] += 1
                continue

            stats_counts["eligible"] += 1
            subsource = str(row.get("subsource", "unknown"))
            ai_family = subsource.split(":", 1)[0] if ":" in subsource else subsource
            by_bucket_sub[bucket][subsource].append(
                {
                    "pair_id": row["pair_id"],
                    "bucket": bucket,
                    "subsource": subsource,
                    "ai_family": ai_family,
                    "chosen_source": row.get("chosen_source", "unknown"),
                    "human_text": h_text,
                    "ai_text": a_text,
                    "human_words": w_h,
                    "ai_words": w_a,
                }
            )

    selected: list[dict[str, Any]] = []
    for bucket in buckets:
        sub_map = by_bucket_sub[bucket]
        subs = sorted(sub_map.keys())
        for s in subs:
            rng.shuffle(sub_map[s])
        total_avail = sum(len(sub_map[s]) for s in subs)
        target = min(n_per_bucket, total_avail)
        if target == 0:
            continue
        # Proportional allocation across subsources, round-robin remainder
        alloc = {s: int(math.floor(target * len(sub_map[s]) / total_avail)) for s in subs}
        rem = target - sum(alloc.values())
        # Fill remainder prioritizing subsources with largest fractional surplus / availability
        order = sorted(
            subs,
            key=lambda s: (target * len(sub_map[s]) / total_avail - alloc[s], len(sub_map[s]) - alloc[s]),
            reverse=True,
        )
        for s in order:
            if rem <= 0:
                break
            if alloc[s] < len(sub_map[s]):
                alloc[s] += 1
                rem -= 1
        for s in subs:
            selected.extend(sub_map[s][: alloc[s]])

    selected.sort(key=lambda r: (r["bucket"], r["pair_id"]))
    stats_counts["selected"] = len(selected)
    return selected, dict(stats_counts)


# ---------------------------------------------------------------------------
# Statistical Analysis & Orthogonality Test
# ---------------------------------------------------------------------------


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx, p = indexed[rank_idx]
        rank = rank_idx + 1
        q = min(running_min, p * m / float(rank))
        running_min = q
        q_sorted[orig_idx] = min(1.0, max(0.0, q))
    return q_sorted


def compute_paired_feature_stats(
    paired_rows: list[dict[str, Any]],
    feature_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Compute paired mean diff, Cohen's d, Wilcoxon p, BH FDR q, and win rate."""
    results: list[dict[str, Any]] = []
    p_vals: list[float] = []
    for feat in feature_names:
        h_vals = np.array([r["human"][feat] for r in paired_rows], dtype=np.float64)
        a_vals = np.array([r["ai"][feat] for r in paired_rows], dtype=np.float64)
        mask = np.isfinite(h_vals) & np.isfinite(a_vals)
        h_vals = h_vals[mask]
        a_vals = a_vals[mask]
        diff = h_vals - a_vals
        n = int(diff.size)
        if n < 2:
            p = 1.0
            d = 0.0
            mean_diff = 0.0
            win_rate = 0.5
            h_mean = float(np.mean(h_vals)) if n else 0.0
            a_mean = float(np.mean(a_vals)) if n else 0.0
        else:
            mean_diff = float(np.mean(diff))
            sd = float(np.std(diff, ddof=1))
            d = float(mean_diff / sd) if sd > 1e-12 else 0.0
            win_rate = float(np.mean(diff > 0.0))
            h_mean = float(np.mean(h_vals))
            a_mean = float(np.mean(a_vals))
            if np.all(np.abs(diff) <= 1e-12):
                p = 1.0
            else:
                p = float(stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        p_vals.append(p)
        results.append(
            {
                "feature": feat,
                "group": (
                    "acoustic"
                    if feat in ACOUSTIC_FEATURES
                    else ("text_alternation" if feat in TEXT_ALT_FEATURES else "orthographic")
                ),
                "n_pairs": n,
                "human_mean": h_mean,
                "ai_mean": a_mean,
                "mean_diff": mean_diff,
                "cohens_d": d,
                "wilcoxon_p": p,
                "win_rate": win_rate,
            }
        )
    q_vals = benjamini_hochberg(p_vals)
    for row, q in zip(results, q_vals):
        row["fdr_q"] = q
    return results


def compute_residualized_acoustic_stats(
    paired_rows: list[dict[str, Any]],
    acoustic_features: tuple[str, ...] = ACOUSTIC_FEATURES,
    covariates: tuple[str, ...] = RESIDUAL_COVARIATES,
) -> list[dict[str, Any]]:
    """Compute paired-difference OLS regression of acoustic features on text covariates.

    Fits ``delta_y = beta_0 + delta_X @ beta + eps`` via OLS. The intercept ``beta_0`` is
    the adjusted human-AI shift at zero covariate difference. Significance of ``beta_0 = 0``
    is tested via heteroskedasticity-robust HC3 standard errors against a ``t(n - p)``
    reference (accounting for the ``p = 1 + k`` estimated parameters rather than treating
    fitted residuals as independent observations).
    """
    n = len(paired_rows)
    p_params = len(covariates) + 1
    df = n - p_params
    if df < 2:
        return []
    dx = np.column_stack(
        [
            np.array([r["human"][c] - r["ai"][c] for r in paired_rows], dtype=np.float64)
            for c in covariates
        ]
    )
    # Standardize covariate diffs for numerical stability (intercept handles shift).
    dx_std = np.std(dx, axis=0)
    dx_std[dx_std < 1e-12] = 1.0
    dx_norm = dx / dx_std
    design = np.column_stack([np.ones(n, dtype=np.float64), dx_norm])
    xtx_inv = np.linalg.pinv(design.T @ design)
    hat_diag = np.clip(np.sum((design @ xtx_inv) * design, axis=1), 0.0, 1.0 - 1e-12)

    out: list[dict[str, Any]] = []
    p_vals_hc3: list[float] = []
    p_vals_ols: list[float] = []
    for feat in acoustic_features:
        dy = np.array([r["human"][feat] - r["ai"][feat] for r in paired_rows], dtype=np.float64)
        coef, _, _, _ = np.linalg.lstsq(design, dy, rcond=None)
        eps = dy - design @ coef
        resid_shifted = dy - dx_norm @ coef[1:]
        mean_r = float(coef[0])
        sd_r = float(np.std(resid_shifted, ddof=1))
        d_r = float(mean_r / sd_r) if sd_r > 1e-12 else 0.0

        # Conventional OLS intercept t-test (df = n - p).
        s2 = float(np.dot(eps, eps) / df)
        se_ols = float(np.sqrt(max(s2 * xtx_inv[0, 0], 0.0)))
        if se_ols > 1e-12:
            t_ols = mean_r / se_ols
            p_ols = float(2.0 * stats.t.sf(abs(t_ols), df=df))
        else:
            p_ols = 1.0

        # HC3 heteroskedasticity-robust intercept t-test (df = n - p).
        w_hc3 = (eps / (1.0 - hat_diag)) ** 2
        cov_hc3 = xtx_inv @ (design.T * w_hc3) @ design @ xtx_inv
        se_hc3 = float(np.sqrt(max(cov_hc3[0, 0], 0.0)))
        if se_hc3 > 1e-12:
            t_hc3 = mean_r / se_hc3
            p_hc3 = float(2.0 * stats.t.sf(abs(t_hc3), df=df))
        else:
            p_hc3 = 1.0

        p_vals_hc3.append(p_hc3)
        p_vals_ols.append(p_ols)
        out.append(
            {
                "feature": feat,
                "n_pairs": n,
                "df": df,
                "resid_mean_diff": mean_r,
                "resid_cohens_d": d_r,
                "resid_ols_p": p_ols,
                "resid_hc3_p": p_hc3,
            }
        )
    for row, q_hc3, q_ols in zip(
        out,
        benjamini_hochberg(p_vals_hc3),
        benjamini_hochberg(p_vals_ols),
    ):
        row["resid_fdr_q"] = q_hc3
        row["resid_ols_fdr_q"] = q_ols
    return out


def _logreg_kwargs(logreg_c: float = 1.0) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"max_iter": 1000, "solver": "lbfgs"}
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        kwargs["alpha"] = 1.0 / logreg_c
    else:
        kwargs["C"] = logreg_c
    return kwargs


def _cv_pairwise_scores(
    paired_rows: list[dict[str, Any]],
    feature_names: tuple[str, ...],
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Out-of-fold P(human > ai | x_h - x_a) using symmetric paired LogisticRegression."""
    diffs = np.column_stack(
        [
            np.array([r["human"][f] - r["ai"][f] for r in paired_rows], dtype=np.float64)
            for f in feature_names
        ]
    )
    lr_kwargs = _logreg_kwargs(1.0)
    oof_probs = np.zeros(len(paired_rows), dtype=np.float64)
    for train_idx, test_idx in splits:
        x_tr = np.vstack([diffs[train_idx], -diffs[train_idx]])
        y_tr = np.concatenate(
            [np.ones(len(train_idx), dtype=np.int32), np.zeros(len(train_idx), dtype=np.int32)]
        )
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(**lr_kwargs)),
            ]
        )
        clf.fit(x_tr, y_tr)
        oof_probs[test_idx] = clf.predict_proba(diffs[test_idx])[:, 1]
    return oof_probs


def _pairwise_metrics_from_probs(probs: np.ndarray) -> tuple[float, float]:
    """Compute pairwise accuracy and symmetric ROC-AUC from out-of-fold P(y=1 | x_h - x_a)."""
    acc = float(np.mean(probs > 0.5))
    y_sym = np.concatenate([np.ones(len(probs)), np.zeros(len(probs))])
    s_sym = np.concatenate([probs, 1.0 - probs])
    auc = float(roc_auc_score(y_sym, s_sym))
    return acc, auc


def compute_confound_correlations(
    paired_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute Spearman correlations between key acoustic and text-alternation features."""
    pairs_to_check = (
        ("prom_lag1_autocorr", "content_lag1_autocorr"),
        ("prom_lag1_autocorr", "negzipf_lag1_autocorr"),
        ("prom_lag1_autocorr", "wordlen_lag1_autocorr"),
        ("clause_final_prom_cv", "clause_final_negzipf_cv"),
    )
    out: list[dict[str, Any]] = []
    for ac_feat, txt_feat in pairs_to_check:
        h_ac = np.array([r["human"][ac_feat] for r in paired_rows], dtype=np.float64)
        a_ac = np.array([r["ai"][ac_feat] for r in paired_rows], dtype=np.float64)
        h_tx = np.array([r["human"][txt_feat] for r in paired_rows], dtype=np.float64)
        a_tx = np.array([r["ai"][txt_feat] for r in paired_rows], dtype=np.float64)

        x_pool = np.concatenate([h_ac, a_ac])
        y_pool = np.concatenate([h_tx, a_tx])
        x_diff = h_ac - a_ac
        y_diff = h_tx - a_tx

        def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
            if x.size < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
                return 0.0, 1.0
            res = stats.spearmanr(x, y)
            rho = 0.0 if math.isnan(float(res.statistic)) else float(res.statistic)
            p = 1.0 if math.isnan(float(res.pvalue)) else float(res.pvalue)
            return rho, p

        rho_pool, p_pool = _spearman(x_pool, y_pool)
        rho_diff, p_diff = _spearman(x_diff, y_diff)
        out.append(
            {
                "acoustic_feature": ac_feat,
                "text_feature": txt_feat,
                "pooled_n": int(x_pool.size),
                "pooled_spearman_r": rho_pool,
                "pooled_p": p_pool,
                "paired_diff_n": int(x_diff.size),
                "paired_diff_spearman_r": rho_diff,
                "paired_diff_p": p_diff,
            }
        )
    return out


def run_orthogonality_cv(
    paired_rows: list[dict[str, Any]],
    *,
    ortho_features: tuple[str, ...] = ORTHO_FEATURES,
    text_all_features: tuple[str, ...] = TEXT_ALL_FEATURES,
    acoustic_features: tuple[str, ...] = ACOUSTIC_FEATURES,
    n_splits: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """5-fold pair-grouped CV across ortho_only, text_all, acoustic_only, and combined_all."""
    n = len(paired_rows)
    eff_splits = min(n_splits, n)
    if eff_splits < 2:
        return {"error": f"Too few pairs ({n}) for CV"}

    buckets = [r.get("bucket", "all") for r in paired_rows]
    bucket_counts = Counter(buckets)
    # Fall back to single stratum if any bucket has fewer than eff_splits items
    strat_labels = buckets if min(bucket_counts.values()) >= eff_splits else ["all"] * n
    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(np.zeros(n), strat_labels))

    p_ortho = _cv_pairwise_scores(paired_rows, ortho_features, splits)
    p_text = _cv_pairwise_scores(paired_rows, text_all_features, splits)
    p_acous = _cv_pairwise_scores(paired_rows, acoustic_features, splits)
    p_comb = _cv_pairwise_scores(paired_rows, text_all_features + acoustic_features, splits)

    acc_o, auc_o = _pairwise_metrics_from_probs(p_ortho)
    acc_t, auc_t = _pairwise_metrics_from_probs(p_text)
    acc_a, auc_a = _pairwise_metrics_from_probs(p_acous)
    acc_c, auc_c = _pairwise_metrics_from_probs(p_comb)

    rng = np.random.default_rng(seed)
    d_auc_vs_ortho = np.empty(n_boot, dtype=np.float64)
    d_acc_vs_ortho = np.empty(n_boot, dtype=np.float64)
    d_auc_vs_text = np.empty(n_boot, dtype=np.float64)
    d_acc_vs_text = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ao, uo = _pairwise_metrics_from_probs(p_ortho[idx])
        at, ut = _pairwise_metrics_from_probs(p_text[idx])
        ac, uc = _pairwise_metrics_from_probs(p_comb[idx])
        d_auc_vs_ortho[b] = uc - uo
        d_acc_vs_ortho[b] = ac - ao
        d_auc_vs_text[b] = uc - ut
        d_acc_vs_text[b] = ac - at

    return {
        "n_pairs": n,
        "n_splits": eff_splits,
        "ortho_only": {"accuracy": acc_o, "roc_auc": auc_o},
        "text_all": {"accuracy": acc_t, "roc_auc": auc_t},
        "acoustic_only": {"accuracy": acc_a, "roc_auc": auc_a},
        "combined_all": {"accuracy": acc_c, "roc_auc": auc_c},
        "delta_auc_vs_ortho": {
            "point": auc_c - auc_o,
            "ci95_low": float(np.percentile(d_auc_vs_ortho, 2.5)),
            "ci95_high": float(np.percentile(d_auc_vs_ortho, 97.5)),
        },
        "delta_accuracy_vs_ortho": {
            "point": acc_c - acc_o,
            "ci95_low": float(np.percentile(d_acc_vs_ortho, 2.5)),
            "ci95_high": float(np.percentile(d_acc_vs_ortho, 97.5)),
        },
        "delta_auc_vs_text_all": {
            "point": auc_c - auc_t,
            "ci95_low": float(np.percentile(d_auc_vs_text, 2.5)),
            "ci95_high": float(np.percentile(d_auc_vs_text, 97.5)),
        },
        "delta_accuracy_vs_text_all": {
            "point": acc_c - acc_t,
            "ci95_low": float(np.percentile(d_acc_vs_text, 2.5)),
            "ci95_high": float(np.percentile(d_acc_vs_text, 97.5)),
        },
        "oof_acoustic_probs": p_acous.tolist(),
    }


def build_full_report(
    paired_rows: list[dict[str, Any]],
    selection_stats: dict[str, int],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    all_features = TEXT_ALL_FEATURES + ACOUSTIC_FEATURES
    overall_stats = compute_paired_feature_stats(paired_rows, all_features)
    overall_resid = compute_residualized_acoustic_stats(paired_rows)
    overall_ortho = run_orthogonality_cv(paired_rows, seed=seed)
    confound_corrs = compute_confound_correlations(paired_rows)

    # Stratify by bucket
    by_bucket: dict[str, Any] = {}
    for bucket in sorted({r["bucket"] for r in paired_rows}):
        sub = [r for r in paired_rows if r["bucket"] == bucket]
        by_bucket[bucket] = {
            "n_pairs": len(sub),
            "orthogonality": run_orthogonality_cv(sub, seed=seed),
            "feature_stats": compute_paired_feature_stats(sub, all_features),
            "residualized_acoustic": compute_residualized_acoustic_stats(sub),
        }

    # Stratify by AI source family
    by_ai_family: dict[str, Any] = {}
    for fam in sorted({r["ai_family"] for r in paired_rows}):
        sub = [r for r in paired_rows if r["ai_family"] == fam]
        by_ai_family[fam] = {
            "n_pairs": len(sub),
            "orthogonality": run_orthogonality_cv(sub, seed=seed) if len(sub) >= 10 else None,
            "feature_stats": compute_paired_feature_stats(sub, all_features),
            "residualized_acoustic": compute_residualized_acoustic_stats(sub),
        }

    # Pick concrete examples: highest vs. lowest acoustic contrast (by acoustic-only OOF prob)
    examples: dict[str, list[dict[str, Any]]] = {"highest_acoustic_contrast": [], "lowest_acoustic_contrast": []}
    oof_probs = overall_ortho.get("oof_acoustic_probs")
    if oof_probs and len(oof_probs) == len(paired_rows):
        ranked = sorted(
            zip(paired_rows, oof_probs),
            key=lambda x: x[1],
            reverse=True,
        )
        for label, subset in (
            ("highest_acoustic_contrast", ranked[:2]),
            ("lowest_acoustic_contrast", ranked[-2:]),
        ):
            for r, prob in subset:
                examples[label].append(
                    {
                        "pair_id": r["pair_id"],
                        "bucket": r["bucket"],
                        "subsource": r["subsource"],
                        "chosen_source": r["chosen_source"],
                        "acoustic_oof_prob": round(float(prob), 4),
                        "human_words": int(r["human"]["word_count"]),
                        "ai_words": int(r["ai"]["word_count"]),
                        "human_snippet": r["human_text"][:320],
                        "ai_snippet": r["ai_text"][:320],
                        "human_key_metrics": {
                            k: round(float(r["human"][k]), 4)
                            for k in (
                                "prom_cv",
                                "prom_entropy_3way",
                                "breath_unit_burstiness",
                                "pause_rate_per_100w",
                                "f0_semitone_iqr",
                                "sent_len_words_burstiness",
                            )
                        },
                        "ai_key_metrics": {
                            k: round(float(r["ai"][k]), 4)
                            for k in (
                                "prom_cv",
                                "prom_entropy_3way",
                                "breath_unit_burstiness",
                                "pause_rate_per_100w",
                                "f0_semitone_iqr",
                                "sent_len_words_burstiness",
                            )
                        },
                    }
                )

    # Strip per-pair probability array from JSON headline block to keep report compact
    overall_ortho_clean = {k: v for k, v in overall_ortho.items() if k != "oof_acoustic_probs"}
    for d in list(by_bucket.values()) + list(by_ai_family.values()):
        if isinstance(d.get("orthogonality"), dict):
            d["orthogonality"].pop("oof_acoustic_probs", None)

    return {
        "selection_stats": selection_stats,
        "n_pairs": len(paired_rows),
        "bucket_counts": dict(Counter(r["bucket"] for r in paired_rows)),
        "ai_family_counts": dict(Counter(r["ai_family"] for r in paired_rows)),
        "subsource_counts": dict(Counter(r["subsource"] for r in paired_rows)),
        "overall": {
            "orthogonality": overall_ortho_clean,
            "feature_stats": overall_stats,
            "residualized_acoustic": overall_resid,
            "confound_correlations": confound_corrs,
        },
        "by_bucket": by_bucket,
        "by_ai_family": by_ai_family,
        "examples": examples,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    ov = report["overall"]
    orth = ov["orthogonality"]
    d_auc_o = orth["delta_auc_vs_ortho"]
    d_acc_o = orth["delta_accuracy_vs_ortho"]
    d_auc_t = orth["delta_auc_vs_text_all"]
    d_acc_t = orth["delta_accuracy_vs_text_all"]

    if d_auc_t["ci95_low"] > 0.0:
        verdict = (
            f"POSITIVE incremental acoustic signal beyond text_all (ortho + text-alternation): "
            f"ΔAUC(combined_all − text_all) = {d_auc_t['point']:+.4f} "
            f"(95% CI [{d_auc_t['ci95_low']:+.4f}, {d_auc_t['ci95_high']:+.4f}]); "
            f"ΔAUC(combined_all − ortho_only) = {d_auc_o['point']:+.4f} "
            f"(95% CI [{d_auc_o['ci95_low']:+.4f}, {d_auc_o['ci95_high']:+.4f}])."
        )
    elif d_auc_t["point"] > 0.0:
        verdict = (
            f"WEAK / INCONCLUSIVE incremental acoustic signal beyond text_all (ortho + text-alternation): "
            f"ΔAUC(combined_all − text_all) = {d_auc_t['point']:+.4f} "
            f"(95% CI [{d_auc_t['ci95_low']:+.4f}, {d_auc_t['ci95_high']:+.4f}]) crosses zero; "
            f"ΔAUC(combined_all − ortho_only) = {d_auc_o['point']:+.4f} "
            f"(95% CI [{d_auc_o['ci95_low']:+.4f}, {d_auc_o['ci95_high']:+.4f}])."
        )
    else:
        verdict = (
            f"NO incremental acoustic signal beyond text_all (ortho + text-alternation): "
            f"ΔAUC(combined_all − text_all) = {d_auc_t['point']:+.4f} "
            f"(95% CI [{d_auc_t['ci95_low']:+.4f}, {d_auc_t['ci95_high']:+.4f}]); "
            f"ΔAUC(combined_all − ortho_only) = {d_auc_o['point']:+.4f} "
            f"(95% CI [{d_auc_o['ci95_low']:+.4f}, {d_auc_o['ci95_high']:+.4f}])."
        )

    lines = [
        "# E1: Spoken-Rhythm AI-Fiction Fingerprint (Kokoro-82M + MMS_FA + Wavelet CWT)",
        "",
        f"**Sample:** {report['n_pairs']} length-matched human vs. AI fiction pairs "
        f"({', '.join(f'{k}: {v}' for k, v in sorted(report['bucket_counts'].items()))}; "
        f"source groups: {', '.join(f'{k}: {v}' for k, v in sorted(report['ai_family_counts'].items()))}).",
        "",
        f"**Verdict:** {verdict}",
        "",
        "## Orthogonality Test (5-Fold Pair-Grouped CV; Symmetric Pair-Difference Orientation AUC)",
        "",
        "Note: Reported AUC is symmetric pair-difference orientation AUC (`P(human > ai | x_h - x_a)`), not standalone single-passage detection AUC; bootstrap 95% CIs resample fixed out-of-fold predictions (conditional on the fitted CV run).",
        "",
        "| Feature Set | Pairwise Acc | Orientation ROC-AUC |",
        "|---|---:|---:|",
        f"| `ortho_only` (11 orthographic & surface controls) | {orth['ortho_only']['accuracy']:.3f} | {orth['ortho_only']['roc_auc']:.4f} |",
        f"| `text_all` (11 ortho + 4 text-alternation = 15) | {orth['text_all']['accuracy']:.3f} | {orth['text_all']['roc_auc']:.4f} |",
        f"| `acoustic_only` (22 CWT/acoustic prosody features) | {orth['acoustic_only']['accuracy']:.3f} | {orth['acoustic_only']['roc_auc']:.4f} |",
        f"| `combined_all` (`text_all` + `acoustic_only` = 37) | {orth['combined_all']['accuracy']:.3f} | {orth['combined_all']['roc_auc']:.4f} |",
        "",
        f"- **ΔAUC (`combined_all − ortho_only`):** `{d_auc_o['point']:+.4f}` (paired bootstrap 95% CI `[{d_auc_o['ci95_low']:+.4f}, {d_auc_o['ci95_high']:+.4f}]`)",
        f"- **ΔAcc (`combined_all − ortho_only`):** `{d_acc_o['point']:+.4f}` (paired bootstrap 95% CI `[{d_acc_o['ci95_low']:+.4f}, {d_acc_o['ci95_high']:+.4f}]`)",
        f"- **ΔAUC (`combined_all − text_all`):** `{d_auc_t['point']:+.4f}` (paired bootstrap 95% CI `[{d_auc_t['ci95_low']:+.4f}, {d_auc_t['ci95_high']:+.4f}]`)",
        f"- **ΔAcc (`combined_all − text_all`):** `{d_acc_t['point']:+.4f}` (paired bootstrap 95% CI `[{d_acc_t['ci95_low']:+.4f}, {d_acc_t['ci95_high']:+.4f}]`)",
        "",
        "## Stratified Headline Results",
        "",
        "### By Bucket",
        "",
        "| Bucket | N | `ortho_only` | `text_all` | `acoustic_only` | `combined_all` | ΔAUC vs `ortho_only` | ΔAUC vs `text_all` |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for b, bd in sorted(report["by_bucket"].items()):
        bo = bd["orthogonality"]
        dao = bo["delta_auc_vs_ortho"]
        dat = bo["delta_auc_vs_text_all"]
        lines.append(
            f"| {b} | {bd['n_pairs']} | {bo['ortho_only']['roc_auc']:.4f} | "
            f"{bo['text_all']['roc_auc']:.4f} | {bo['acoustic_only']['roc_auc']:.4f} | "
            f"{bo['combined_all']['roc_auc']:.4f} | "
            f"{dao['point']:+.4f} [{dao['ci95_low']:+.4f}, {dao['ci95_high']:+.4f}] | "
            f"{dat['point']:+.4f} [{dat['ci95_low']:+.4f}, {dat['ci95_high']:+.4f}] |"
        )

    lines.extend(
        [
            "",
            "### By Source Group (Dataset Subsource Prefix)",
            "",
            "| Source Group | N | `ortho_only` | `text_all` | `acoustic_only` | `combined_all` | ΔAUC vs `ortho_only` | ΔAUC vs `text_all` |",
            "|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for fam, fd in sorted(report["by_ai_family"].items()):
        fo = fd["orthogonality"]
        if fo is None or "error" in fo:
            lines.append(f"| {fam} | {fd['n_pairs']} | n/a | n/a | n/a | n/a | too few pairs | too few pairs |")
        else:
            dao = fo["delta_auc_vs_ortho"]
            dat = fo["delta_auc_vs_text_all"]
            lines.append(
                f"| {fam} | {fd['n_pairs']} | {fo['ortho_only']['roc_auc']:.4f} | "
                f"{fo['text_all']['roc_auc']:.4f} | {fo['acoustic_only']['roc_auc']:.4f} | "
                f"{fo['combined_all']['roc_auc']:.4f} | "
                f"{dao['point']:+.4f} [{dao['ci95_low']:+.4f}, {dao['ci95_high']:+.4f}] | "
                f"{dat['point']:+.4f} [{dat['ci95_low']:+.4f}, {dat['ci95_high']:+.4f}] |"
            )

    # Top acoustic features (raw + residualized against full text_all = 15 covariates)
    resid_map = {r["feature"]: r for r in ov["residualized_acoustic"]}
    ac_stats = sorted(
        [r for r in ov["feature_stats"] if r["group"] == "acoustic"],
        key=lambda r: abs(r["cohens_d"]),
        reverse=True,
    )
    lines.extend(
        [
            "",
            "## Acoustic / CWT Prosody Features (Paired Human − AI; Residualized vs `text_all` via HC3 OLS Intercept)",
            "",
            "| Feature | Human | AI | Cohen's d | Win% | FDR q | Resid d | Resid HC3 p | Resid HC3 q |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in ac_stats:
        rr = resid_map.get(r["feature"], {})
        rd = f"{rr['resid_cohens_d']:+.3f}" if "resid_cohens_d" in rr else "n/a"
        rp = f"{rr['resid_hc3_p']:.4f}" if "resid_hc3_p" in rr else "n/a"
        rq = f"{rr['resid_fdr_q']:.4f}" if "resid_fdr_q" in rr else "n/a"
        lines.append(
            f"| `{r['feature']}` | {r['human_mean']:.3f} | {r['ai_mean']:.3f} | "
            f"{r['cohens_d']:+.3f} | {r['win_rate']*100:.1f}% | {r['fdr_q']:.4f} | {rd} | {rp} | {rq} |"
        )

    alt_stats = sorted(
        [r for r in ov["feature_stats"] if r["group"] == "text_alternation"],
        key=lambda r: abs(r["cohens_d"]),
        reverse=True,
    )
    lines.extend(
        [
            "",
            "## Zero-TTS Text-Alternation Controls (Paired Human − AI)",
            "",
            "| Feature | Human | AI | Cohen's d | Win% | FDR q |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in alt_stats:
        lines.append(
            f"| `{r['feature']}` | {r['human_mean']:.3f} | {r['ai_mean']:.3f} | "
            f"{r['cohens_d']:+.3f} | {r['win_rate']*100:.1f}% | {r['fdr_q']:.4f} |"
        )

    conf_corrs = ov.get("confound_correlations", [])
    if conf_corrs:
        lines.extend(
            [
                "",
                "## Confound Correlations (Spearman)",
                "",
                "| Acoustic Feature | Text-Alternation Feature | Pooled ρ (p) | Paired-Diff ρ (p) |",
                "|---|---|---:|---:|",
            ]
        )
        for c in conf_corrs:
            lines.append(
                f"| `{c['acoustic_feature']}` | `{c['text_feature']}` | "
                f"{c['pooled_spearman_r']:+.3f} ({c['pooled_p']:.2e}) | "
                f"{c['paired_diff_spearman_r']:+.3f} ({c['paired_diff_p']:.2e}) |"
            )

    or_stats = sorted(
        [r for r in ov["feature_stats"] if r["group"] == "orthographic"],
        key=lambda r: abs(r["cohens_d"]),
        reverse=True,
    )
    lines.extend(
        [
            "",
            "## Orthographic & Surface Controls (Paired Human − AI)",
            "",
            "| Feature | Human | AI | Cohen's d | Win% | FDR q |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in or_stats:
        lines.append(
            f"| `{r['feature']}` | {r['human_mean']:.3f} | {r['ai_mean']:.3f} | "
            f"{r['cohens_d']:+.3f} | {r['win_rate']*100:.1f}% | {r['fdr_q']:.4f} |"
        )

    lines.extend(["", "## Concrete Paired Examples", ""])
    for section, title in (
        ("highest_acoustic_contrast", "Highest Acoustic Contrast (Classifier Most Confident Human > AI)"),
        ("lowest_acoustic_contrast", "Lowest Acoustic Contrast (Classifier Favored AI Over Human)"),
    ):
        lines.append(f"### {title}")
        lines.append("")
        for ex in report.get("examples", {}).get(section, []):
            lines.append(
                f"- **{ex['pair_id']}** (`{ex['bucket']}`, `{ex['subsource']}`, "
                f"human={ex['chosen_source']}, acoustic OOF P={ex['acoustic_oof_prob']:.3f}, "
                f"words={ex['human_words']} vs {ex['ai_words']})"
            )
            lines.append(f"  - Human metrics: `{ex['human_key_metrics']}`")
            lines.append(f"  - AI metrics: `{ex['ai_key_metrics']}`")
            lines.append(f"  - Human: > {ex['human_snippet']}...")
            lines.append(f"  - AI: > {ex['ai_snippet']}...")
            lines.append("")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Entry Point (Recoverable JSONL Cache)
# ---------------------------------------------------------------------------


def load_cache(cache_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    if not cache_path.exists():
        return cache
    with open(cache_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                cache[(rec["pair_id"], rec["side"])] = rec
            except (json.JSONDecodeError, KeyError):
                continue
    return cache


def run_e1(
    input_path: Path,
    out_dir: Path,
    *,
    n_per_bucket: int = 60,
    max_words: int = 150,
    min_words: int = 40,
    max_len_ratio: float = 1.35,
    workers: int = 4,
    threads_per_worker: int = 4,
    wpt_config: Path = DEFAULT_WPT_CONFIG,
    seed: int = 42,
) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "e1_features_cache.jsonl"

    pairs, sel_stats = load_and_select_pairs(
        input_path,
        n_per_bucket=n_per_bucket,
        max_words=max_words,
        min_words=min_words,
        max_len_ratio=max_len_ratio,
        seed=seed,
    )
    cache = load_cache(cache_path)

    jobs: list[dict[str, Any]] = []
    for p in pairs:
        for side, text_key in (("human", "human_text"), ("ai", "ai_text")):
            if (p["pair_id"], side) not in cache:
                jobs.append(
                    {
                        "pair_id": p["pair_id"],
                        "side": side,
                        "bucket": p["bucket"],
                        "subsource": p["subsource"],
                        "ai_family": p["ai_family"],
                        "chosen_source": p["chosen_source"],
                        "text": p[text_key],
                    }
                )

    print(
        f"[E1] Selected {len(pairs)} pairs ({len(pairs)*2} passages); "
        f"cached={len(cache)}, remaining={len(jobs)}, workers={workers}",
        flush=True,
    )

    t_start = time.perf_counter()
    if jobs:
        with open(cache_path, "a", encoding="utf-8") as cache_fh:
            if workers <= 1:
                _init_worker(threads_per_worker, str(wpt_config))
                for idx, job in enumerate(jobs, 1):
                    rec = _process_one_job(job)
                    cache[(rec["pair_id"], rec["side"])] = rec
                    cache_fh.write(json.dumps(rec) + "\n")
                    cache_fh.flush()
                    if idx % 10 == 0 or idx == len(jobs):
                        print(
                            f"[E1] {idx}/{len(jobs)} done "
                            f"({time.perf_counter()-t_start:.1f}s elapsed, last={rec['elapsed_s']:.1f}s)",
                            flush=True,
                        )
            else:
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_init_worker,
                    initargs=(threads_per_worker, str(wpt_config)),
                ) as pool:
                    futures = [pool.submit(_process_one_job, job) for job in jobs]
                    done = 0
                    for fut in concurrent.futures.as_completed(futures):
                        rec = fut.result()
                        cache[(rec["pair_id"], rec["side"])] = rec
                        cache_fh.write(json.dumps(rec) + "\n")
                        cache_fh.flush()
                        done += 1
                        if done % 10 == 0 or done == len(jobs):
                            print(
                                f"[E1] {done}/{len(jobs)} done "
                                f"({time.perf_counter()-t_start:.1f}s elapsed, last={rec['elapsed_s']:.1f}s)",
                                flush=True,
                            )

    backfill_count = 0
    spacy_nlp: Any = None
    paired_rows: list[dict[str, Any]] = []
    for p in pairs:
        h_rec = cache.get((p["pair_id"], "human"))
        a_rec = cache.get((p["pair_id"], "ai"))
        if h_rec is None or a_rec is None:
            continue
        for rec in (h_rec, a_rec):
            if any(k not in rec["features"] for k in TEXT_ALT_FEATURES):
                if spacy_nlp is None:
                    spacy_nlp = _get_spacy_nlp()
                ortho = extract_orthographic_features(rec["text"], nlp=spacy_nlp)
                for k in TEXT_ALT_FEATURES:
                    if k not in rec["features"]:
                        rec["features"][k] = ortho[k]
                backfill_count += 1
        paired_rows.append(
            {
                "pair_id": p["pair_id"],
                "bucket": p["bucket"],
                "subsource": p["subsource"],
                "ai_family": p["ai_family"],
                "chosen_source": p["chosen_source"],
                "human_text": h_rec["text"],
                "ai_text": a_rec["text"],
                "human": h_rec["features"],
                "ai": a_rec["features"],
            }
        )
    if backfill_count:
        print(
            f"[E1] Backfilled text-alternation features from text for {backfill_count} cached records",
            flush=True,
        )

    report = build_full_report(paired_rows, sel_stats, seed=seed)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(render_markdown_report(report), encoding="utf-8")
    print(f"[E1] Finished in {time.perf_counter()-t_start:.1f}s -> {out_dir}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="E1: Spoken-Rhythm AI-Fiction Fingerprint (CPU)")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "/data/jimyao/research/writing-assistant/creative-priming/v0/judge/data-v2/calib_pairs.jsonl"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/data/jimyao/research/writing-assistant/audiobook-prosody/v0/e1_audio_fingerprint"),
    )
    parser.add_argument("--n-per-bucket", type=int, default=60)
    parser.add_argument("--max-words", type=int, default=150)
    parser.add_argument("--min-words", type=int, default=40)
    parser.add_argument("--max-len-ratio", type=float, default=1.35)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--wpt-config", type=Path, default=DEFAULT_WPT_CONFIG)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_e1(
        args.input,
        args.out_dir,
        n_per_bucket=args.n_per_bucket,
        max_words=args.max_words,
        min_words=args.min_words,
        max_len_ratio=args.max_len_ratio,
        workers=args.workers,
        threads_per_worker=args.threads_per_worker,
        wpt_config=args.wpt_config,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

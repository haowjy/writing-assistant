"""Helsinki Prosody Corpus loader, deduplication, POS stratification, and baselines.

Corpus format (Helsinki-NLP/prosody, Talman et al. 2019):
    <file>\t<speaker>_<chapter>_<utt>_<seg>.txt
    word\tprom_disc\tbound_disc\tprom_cont\tbound_cont
    ...
Punctuation and unaligned words carry ``NA`` in prominence columns.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

CONTENT_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM", "INTJ"})
FUNCTION_POS = frozenset({"DET", "ADP", "AUX", "CCONJ", "SCONJ", "PRON", "PART"})
STRATA = ("all", "content", "function", "internal_content")

# Punctuation that attaches to the preceding token with no leading space.
_NO_SPACE_BEFORE = frozenset(".,!?;:)]}%'\"")
# Punctuation that attaches to the following token with no trailing space.
_NO_SPACE_AFTER = frozenset("([{\"")


@dataclass(frozen=True)
class HelsinkiToken:
    text: str
    prom_disc: int | None
    bound_disc: int | None
    prom_cont: float | None
    bound_cont: float | None
    is_punct: bool

    @property
    def is_labeled_word(self) -> bool:
        return (
            not self.is_punct
            and self.prom_disc is not None
            and self.prom_cont is not None
        )


@dataclass(frozen=True)
class HelsinkiUtterance:
    file_id: str
    speaker_id: str
    chapter_id: str
    tokens: tuple[HelsinkiToken, ...]
    labeled_word_indices: tuple[int, ...]

    @property
    def labeled_words(self) -> list[HelsinkiToken]:
        return [self.tokens[i] for i in self.labeled_word_indices]

    def normalized_word_sequence(self) -> tuple[str, ...]:
        """Lowercased alphanumeric word sequence used for exact-text deduplication."""
        return tuple(tok.text.lower() for tok in self.tokens if not tok.is_punct)


@dataclass(frozen=True)
class WordMeta:
    file_id: str
    speaker_id: str
    word_idx: int
    token_idx: int
    word: str
    prom_disc: int
    prom_cont: float
    pos: str
    is_content: bool
    is_function: bool
    is_utterance_final: bool
    is_pre_punct: bool
    rel_pos: float

    @property
    def is_internal_content(self) -> bool:
        return self.is_content and not self.is_utterance_final


def _parse_int_or_none(val: str) -> int | None:
    return None if val == "NA" else int(val)


def _parse_float_or_none(val: str) -> float | None:
    return None if val == "NA" else float(val)


def _is_punct_token(text: str) -> bool:
    return not any(ch.isalnum() for ch in text)


def _make_utterance(file_id: str, tokens: list[HelsinkiToken]) -> HelsinkiUtterance:
    parts = file_id.split("_")
    speaker_id = parts[0] if parts else ""
    chapter_id = parts[1] if len(parts) > 1 else ""
    labeled_indices = tuple(i for i, tok in enumerate(tokens) if tok.is_labeled_word)
    return HelsinkiUtterance(
        file_id=file_id,
        speaker_id=speaker_id,
        chapter_id=chapter_id,
        tokens=tuple(tokens),
        labeled_word_indices=labeled_indices,
    )


def load_helsinki_split(path: str | Path) -> list[HelsinkiUtterance]:
    """Parse a Helsinki Prosody Corpus ``.txt`` split file."""
    path = Path(path)
    utterances: list[HelsinkiUtterance] = []
    cur_file_id: str | None = None
    cur_tokens: list[HelsinkiToken] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if parts[0] == "<file>":
                if cur_file_id is not None:
                    utterances.append(_make_utterance(cur_file_id, cur_tokens))
                if len(parts) < 2:
                    raise ValueError(f"{path}:{line_no}: malformed <file> header: {line!r}")
                cur_file_id = parts[1].removesuffix(".txt")
                cur_tokens = []
                continue
            if len(parts) != 5:
                raise ValueError(f"{path}:{line_no}: expected 5 tab columns, got {len(parts)}: {line!r}")
            if cur_file_id is None:
                raise ValueError(f"{path}:{line_no}: token row before first <file> header")
            word, pd, bd, pc, bc = parts
            cur_tokens.append(
                HelsinkiToken(
                    text=word,
                    prom_disc=_parse_int_or_none(pd),
                    bound_disc=_parse_int_or_none(bd),
                    prom_cont=_parse_float_or_none(pc),
                    bound_cont=_parse_float_or_none(bc),
                    is_punct=_is_punct_token(word),
                )
            )

    if cur_file_id is not None:
        utterances.append(_make_utterance(cur_file_id, cur_tokens))

    return utterances


def reconstruct_utterance_text(
    utterance: HelsinkiUtterance,
) -> tuple[str, list[tuple[int, int]]]:
    """Reconstruct natural text from Helsinki tokens with exact per-token char spans.

    Returns ``(text, token_spans)`` where ``token_spans[i] == (start, end)`` and
    ``text[start:end] == utterance.tokens[i].text`` for every token ``i``.
    """
    pieces: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    prev_text = ""

    for idx, tok in enumerate(utterance.tokens):
        text = tok.text
        if idx > 0:
            need_space = True
            if text in _NO_SPACE_BEFORE or (len(text) > 1 and text[0] in ".,!?;:)]}%"):
                need_space = False
            elif prev_text in _NO_SPACE_AFTER:
                need_space = False
            elif text == "-" or prev_text == "-":
                need_space = False
            if need_space:
                pieces.append(" ")
                cursor += 1
        start = cursor
        pieces.append(text)
        cursor += len(text)
        spans.append((start, cursor))
        prev_text = text

    return "".join(pieces), spans


def deduplicate_test_utterances(
    test_utts: Sequence[HelsinkiUtterance],
    train_utts: Sequence[HelsinkiUtterance],
) -> tuple[list[HelsinkiUtterance], list[HelsinkiUtterance]]:
    """Drop test utterances whose normalized word sequence appears in ``train_utts``.

    Returns ``(kept_test_utts, dropped_test_utts)``.
    """
    train_seqs = {utt.normalized_word_sequence() for utt in train_utts}
    kept: list[HelsinkiUtterance] = []
    dropped: list[HelsinkiUtterance] = []
    for utt in test_utts:
        if utt.normalized_word_sequence() in train_seqs:
            dropped.append(utt)
        else:
            kept.append(utt)
    return kept, dropped


def _load_spacy_pos_model():
    import spacy

    return spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])


def tag_utterances_pos(
    utterances: Sequence[HelsinkiUtterance],
    *,
    nlp: Any = None,
    batch_size: int = 256,
) -> list[list[WordMeta]]:
    """POS-tag utterances with spaCy ``en_core_web_sm`` preserving 1-to-1 Helsinki tokens.

    Uses pre-tokenized ``Doc(vocab, words=...)`` so spaCy never splits contractions or
    hyphenated words out of alignment with Helsinki token indices.
    """
    from spacy.tokens import Doc

    if nlp is None:
        nlp = _load_spacy_pos_model()

    docs = [Doc(nlp.vocab, words=[t.text for t in utt.tokens]) for utt in utterances]
    tagged_docs = nlp.pipe(docs, batch_size=batch_size)

    result: list[list[WordMeta]] = []
    for utt, doc in zip(utterances, tagged_docs, strict=True):
        n_labeled = len(utt.labeled_word_indices)
        n_tokens = len(utt.tokens)
        metas: list[WordMeta] = []
        for word_idx, tok_idx in enumerate(utt.labeled_word_indices):
            tok = utt.tokens[tok_idx]
            pos = doc[tok_idx].pos_
            is_pre_punct = (tok_idx + 1 < n_tokens) and utt.tokens[tok_idx + 1].is_punct
            rel_pos = word_idx / (n_labeled - 1) if n_labeled > 1 else 0.0
            assert tok.prom_disc is not None and tok.prom_cont is not None
            metas.append(
                WordMeta(
                    file_id=utt.file_id,
                    speaker_id=utt.speaker_id,
                    word_idx=word_idx,
                    token_idx=tok_idx,
                    word=tok.text,
                    prom_disc=tok.prom_disc,
                    prom_cont=tok.prom_cont,
                    pos=pos,
                    is_content=pos in CONTENT_POS,
                    is_function=pos in FUNCTION_POS,
                    is_utterance_final=(word_idx == n_labeled - 1),
                    is_pre_punct=is_pre_punct,
                    rel_pos=rel_pos,
                )
            )
        result.append(metas)
    return result


def stratum_mask(metas: Sequence[WordMeta], stratum: str) -> np.ndarray:
    """Boolean mask selecting words in ``stratum``."""
    if stratum == "all":
        return np.ones(len(metas), dtype=bool)
    if stratum == "content":
        return np.array([m.is_content for m in metas], dtype=bool)
    if stratum == "function":
        return np.array([m.is_function for m in metas], dtype=bool)
    if stratum == "internal_content":
        return np.array([m.is_internal_content for m in metas], dtype=bool)
    raise ValueError(f"unknown stratum: {stratum!r} (expected one of {STRATA})")


def word_majority_baseline(
    train_utts: Sequence[HelsinkiUtterance],
    test_utts: Sequence[HelsinkiUtterance],
    *,
    test_metas: Sequence[Sequence[WordMeta]] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Compute per-word majority-class baseline (2-way and 3-way accuracy).

    For each lowercased word seen in ``train_utts``, predicts its most frequent
    training class (breaking ties toward lower class index); unseen words fall back
    to the global training majority class.
    """
    word_counts_3: dict[str, Counter[int]] = defaultdict(Counter)
    word_counts_2: dict[str, Counter[int]] = defaultdict(Counter)
    global_3: Counter[int] = Counter()
    global_2: Counter[int] = Counter()

    for utt in train_utts:
        for tok in utt.labeled_words:
            assert tok.prom_disc is not None
            key = tok.text.lower()
            c3 = tok.prom_disc
            c2 = 1 if c3 >= 1 else 0
            word_counts_3[key][c3] += 1
            word_counts_2[key][c2] += 1
            global_3[c3] += 1
            global_2[c2] += 1

    if not global_3:
        raise ValueError("train_utts contains no labeled words")

    def _majority(counter: Counter[int]) -> int:
        return min(counter.keys(), key=lambda k: (-counter[k], k))

    default_3 = _majority(global_3)
    default_2 = _majority(global_2)
    pred_map_3 = {w: _majority(c) for w, c in word_counts_3.items()}
    pred_map_2 = {w: _majority(c) for w, c in word_counts_2.items()}

    y3_list: list[int] = []
    p3_list: list[int] = []
    y2_list: list[int] = []
    p2_list: list[int] = []
    oov_list: list[bool] = []

    for utt in test_utts:
        for tok in utt.labeled_words:
            assert tok.prom_disc is not None
            key = tok.text.lower()
            c3 = tok.prom_disc
            c2 = 1 if c3 >= 1 else 0
            y3_list.append(c3)
            y2_list.append(c2)
            if key in pred_map_3:
                p3_list.append(pred_map_3[key])
                p2_list.append(pred_map_2[key])
                oov_list.append(False)
            else:
                p3_list.append(default_3)
                p2_list.append(default_2)
                oov_list.append(True)

    y3 = np.asarray(y3_list, dtype=np.int32)
    p3 = np.asarray(p3_list, dtype=np.int32)
    y2 = np.asarray(y2_list, dtype=np.int32)
    p2 = np.asarray(p2_list, dtype=np.int32)
    oov = np.asarray(oov_list, dtype=bool)

    def _summarize(mask: np.ndarray) -> dict[str, float | int]:
        n = int(mask.sum())
        if n == 0:
            return {"n": 0, "acc_2way": float("nan"), "acc_3way": float("nan"), "oov_rate": float("nan")}
        return {
            "n": n,
            "acc_2way": float(np.mean(y2[mask] == p2[mask])),
            "acc_3way": float(np.mean(y3[mask] == p3[mask])),
            "oov_rate": float(np.mean(oov[mask])),
        }

    out: dict[str, dict[str, float | int]] = {"all": _summarize(np.ones(len(y3), dtype=bool))}

    if test_metas is not None:
        flat_metas = [m for utt_m in test_metas for m in utt_m]
        if len(flat_metas) != len(y3):
            raise ValueError(
                f"test_metas word count ({len(flat_metas)}) != test_utts labeled words ({len(y3)})"
            )
        for s in STRATA:
            if s == "all":
                continue
            out[s] = _summarize(stratum_mask(flat_metas, s))

    return out

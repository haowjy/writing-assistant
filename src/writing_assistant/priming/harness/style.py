"""Style and writing-quality scorers: LUAR-MUD, StyleDistance, and Salesforce WQRM.

Used by Track 10 (`tracks.py`: `av-ceiling-floor`, `wqrm-calibration`, AV-GRPO) and by the
base quality-scorer validation (`flattery-probe`, Skywork vs WQRM agreement on fiction).
Torch and transformers are imported lazily so CPU-only installs can import this module freely.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from writing_assistant.priming.harness.scorers import MODELS, _device


def _unit(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype=np.float64)
    return e / np.clip(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12, None)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between rows of `a` and rows of `b`."""
    return (_unit(a) @ _unit(b).T).astype(np.float64)


def split_paragraphs(text: str, *, min_chars: int = 20, max_block_chars: int = 1200) -> list[str]:
    """Split a document into non-empty paragraphs for paragraph-level WQRM scoring."""
    s = text.strip()
    if not s:
        return []
    blocks = [p.strip() for p in re.split(r"\n\s*\n+", s) if p.strip()]
    if len(blocks) == 1 and len(blocks[0]) > max_block_chars and "\n" in blocks[0]:
        blocks = [p.strip() for p in blocks[0].splitlines() if p.strip()]
    kept = [p for p in blocks if len(p) >= min_chars]
    return kept or [s]


def mean_pairwise_cosine_distance(emb: np.ndarray) -> float:
    """Mean pairwise cosine distance (1 - cos) among rows of `emb` (0 if fewer than 2)."""
    n = len(emb)
    if n < 2:
        return 0.0
    d = np.clip(1.0 - cosine_sim(emb, emb), 0.0, 2.0)
    return float(d[np.triu_indices(n, 1)].mean())


class LuarEmbedder:
    """`rrivera1849/LUAR-MUD` author-style embedder (512-d).

    Expects 3D inputs `(episodes, docs_per_episode, tokens)`. Single passages run as 1-doc
    episodes (`embed_passages`); multi-passage author aggregates run via `embed_episodes`.
    """

    def __init__(self, device: str | None = None, batch: int = 32, max_length: int = 512) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        pin = MODELS["luar-mud"]
        self.torch, self.device, self.batch, self.max_length = torch, device or _device(), batch, max_length
        self.tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision)
        self.model = AutoModel.from_pretrained(pin.repo, revision=pin.revision, trust_remote_code=True)
        self.model.to(self.device).eval()

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_episodes([[t] for t in texts])

    def embed_episodes(self, episodes: Sequence[Sequence[str]]) -> np.ndarray:
        if not episodes:
            return np.zeros((0, 512), dtype=np.float32)
        ep_len = len(episodes[0])
        if any(len(ep) != ep_len for ep in episodes):
            raise ValueError("all episodes in one call must have the same number of passages")
        torch, rows = self.torch, []
        step = max(1, self.batch // max(1, ep_len))
        for i in range(0, len(episodes), step):
            chunk = episodes[i : i + step]
            flat = [t for ep in chunk for t in ep]
            enc = self.tok(flat, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            ids = enc["input_ids"].reshape(len(chunk), ep_len, -1).to(self.device)
            mask = enc["attention_mask"].reshape(len(chunk), ep_len, -1).to(self.device)
            with torch.inference_mode():
                out = self.model(input_ids=ids, attention_mask=mask)
            rows.append(out.float().cpu().numpy())
        return np.concatenate(rows, axis=0)


class StyleDistanceEmbedder:
    """`StyleDistance/styledistance` content-independent style embedder (RoBERTa-base, 768-d,
    mean-pooled per `1_Pooling/config.json`)."""

    def __init__(self, device: str | None = None, batch: int = 32, max_length: int = 512) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        pin = MODELS["styledistance"]
        self.torch, self.device, self.batch, self.max_length = torch, device or _device(), batch, max_length
        self.tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision)
        self.model = AutoModel.from_pretrained(pin.repo, revision=pin.revision)
        self.model.to(self.device).eval()

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        torch, rows = self.torch, []
        for i in range(0, len(texts), self.batch):
            enc = self.tok(list(texts[i : i + self.batch]), padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                h = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            rows.append(pooled.float().cpu().numpy())
        return np.concatenate(rows, axis=0)

    def embed_episodes(self, episodes: Sequence[Sequence[str]]) -> np.ndarray:
        if not episodes:
            return np.zeros((0, 768), dtype=np.float32)
        flat = [t for ep in episodes for t in ep]
        emb = _unit(self.embed_passages(flat))
        out, pos = [], 0
        for ep in episodes:
            k = len(ep)
            out.append(emb[pos : pos + k].mean(axis=0))
            pos += k
        return np.asarray(out, dtype=np.float32)


class WqrmScorer:
    """`Salesforce/WQRM` paragraph-level writing quality reward model (ModernBERT-large +
    regression head from `heads.pth`, scaled to 0-10 as in `WQRM_inference.py`)."""

    def __init__(self, device: str | None = None, batch: int = 16, max_length: int = 2048) -> None:
        import torch
        import torch.nn as nn
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        pin = MODELS["wqrm"]
        self.torch, self.device, self.batch, self.max_length = torch, device or _device(), batch, max_length
        self.tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision)
        self.nlu = AutoModel.from_pretrained(pin.repo, revision=pin.revision)
        hidden = self.nlu.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )
        heads_file = Path(hf_hub_download(repo_id=pin.repo, revision=pin.revision, filename="heads.pth"))
        state = torch.load(heads_file, map_location="cpu", weights_only=True)
        self.head.load_state_dict(state["regression_head"])
        self.nlu.to(self.device).eval()
        self.head.to(self.device).eval()
        self._sep = self.tok.sep_token_id
        self._pad = self.tok.pad_token_id
        self._none = self.tok("None", add_special_tokens=False)["input_ids"]

    def score_paragraphs(self, paragraphs: Sequence[str]) -> list[float]:
        if not paragraphs:
            return []
        torch, out = self.torch, []
        cap = self.max_length - len(self._none) - 1
        for i in range(0, len(paragraphs), self.batch):
            chunk = paragraphs[i : i + self.batch]
            seqs, spans = [], []
            for p in chunk:
                p_ids = self.tok(p, add_special_tokens=False)["input_ids"][:cap]
                if not p_ids:
                    p_ids = [self._pad]
                seqs.append(p_ids + [self._sep] + self._none)
                spans.append(len(p_ids))
            width = max(len(s) for s in seqs)
            ids = torch.tensor([s + [self._pad] * (width - len(s)) for s in seqs], device=self.device)
            mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=self.device)
            with torch.inference_mode():
                h = self.nlu(input_ids=ids, attention_mask=mask).last_hidden_state
                pooled = torch.stack([h[j, : spans[j]].mean(dim=0) for j in range(len(chunk))], dim=0)
                scores = (self.head(pooled).squeeze(-1) * 10.0).float().cpu().tolist()
            out.extend(scores if isinstance(scores, list) else [float(scores)])
        return out

    def score_documents(self, texts: Sequence[str]) -> list[float]:
        """Score each document by averaging WQRM over its paragraphs (NaN for empty text)."""
        para_lists = [split_paragraphs(t) for t in texts]
        flat = [p for ps in para_lists for p in ps]
        scored = self.score_paragraphs(flat)
        out, pos = [], 0
        for ps in para_lists:
            if not ps:
                out.append(float("nan"))
            else:
                out.append(float(np.mean(scored[pos : pos + len(ps)])))
                pos += len(ps)
        return out

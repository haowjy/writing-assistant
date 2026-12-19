"""Model-backed scorers for `metrics`: the equivalence classifier, embedders, reward models.

Torch and transformers are the `train` extra and are imported only when a scorer is built, so
the core and `bench` installs import this module freely. Every model is pinned to a Hub
revision in `MODELS`; a scorer that loads another revision is a different eval version (`Track.eval_version`).

The paper's Jina v5 is loaded in process because its task adapter (`text-matching`) is not
exposed by a generic embeddings server. Jina v5 is CC BY-NC 4.0: research evaluation only.

The writer is not pinned here: its weights are the `weights` of its models.toml endpoint,
which the serve argv and the recipe both read (`runs.py`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Pin:
    repo: str
    revision: str
    licence: str


MODELS: dict[str, Pin] = {
    "partition": Pin("yimingzhang/deberta-v3-large-generation-similarity", "4e11444c12adf9837e58ae1e598472c45b1d3bd9", "unset (NoveltyBench MIT)"),
    "partition-tokenizer": Pin("microsoft/deberta-v3-large", "64a8c8eab3e352a784c658aef62be1662607476f", "mit"),
    "jina-v5-small": Pin("jinaai/jina-embeddings-v5-text-small", "dd76d535f5447ca3897a9c893fb1e612ead98192", "cc-by-nc-4.0"),
    "qwen3-embed-0.6b": Pin("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "apache-2.0"),
    "skywork-v2-qwen3-4b": Pin("Skywork/Skywork-Reward-V2-Qwen3-4B", "fd958fef475f323f4e6b195930e3dd918485c668", "apache-2.0"),
    "skywork-v2-llama-8b": Pin("Skywork/Skywork-Reward-V2-Llama-3.1-8B", "cba2f842f3f1af2f1b2f0d35e794d789976390c5", "llama3.1"),
    "qwen3-4b": Pin("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "apache-2.0"),
    "qwen3-1.7b": Pin("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "apache-2.0"),
    "qwen3-0.6b": Pin("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "apache-2.0"),
    "luar-mud": Pin("rrivera1849/LUAR-MUD", "a811e5b7bc7d9f623f49536c18fe6d96bec26ae1", "apache-2.0"),
    "styledistance": Pin("StyleDistance/styledistance", "b7df5f0b0480773c097ba3121d83ca32b71015ca", "mit"),
    "wqrm": Pin("Salesforce/WQRM", "1fc117dcf9504fca2f9f822420db93547c139537", "mit"),
}

# NoveltyBench's classifier check: each side truncated to 128 tokens, P(equivalent) > 0.102.
PARTITION_MAX_TOKENS = 128
PARTITION_THRESHOLD = 0.102


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class DebertaEquivalence:
    """NoveltyBench's `classifier_score`, batched over the heads a response is checked against.

    Input ids are [CLS] a [SEP] b [SEP] with token types 0 through the first [SEP], 1 after.
    """

    def __init__(self, device: str | None = None, batch: int = 64) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok, model = MODELS["partition-tokenizer"], MODELS["partition"]
        self.torch, self.device, self.batch = torch, device or _device(), batch
        self.tok = AutoTokenizer.from_pretrained(tok.repo, revision=tok.revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model.repo, revision=model.revision)
        self.model.to(self.device).eval()

    def _ids(self, s: str) -> list[int]:
        return self.tok.encode(s, truncation=True, max_length=PARTITION_MAX_TOKENS, add_special_tokens=False)

    def scores(self, response: str, heads: Sequence[str]) -> list[float]:
        torch, tok = self.torch, self.tok
        out: list[float] = []
        r_ids = self._ids(response)
        for i in range(0, len(heads), self.batch):
            rows, types = [], []
            for h in heads[i : i + self.batch]:
                # NoveltyBench passes (head, response) in that order.
                a = [tok.cls_token_id, *self._ids(h), tok.sep_token_id]
                ids = a + r_ids + [tok.sep_token_id]
                rows.append(ids)
                types.append([0] * len(a) + [1] * (len(ids) - len(a)))
            width = max(map(len, rows))
            pad = tok.pad_token_id
            iids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=self.device)
            tids = torch.tensor([t + [0] * (width - len(t)) for t in types], device=self.device)
            mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=self.device)
            with torch.inference_mode():
                logits = self.model(input_ids=iids, token_type_ids=tids, attention_mask=mask).logits
            out += logits.float().softmax(-1)[:, 1].cpu().tolist()
        return out

    def __call__(self, response: str, heads: Sequence[str]) -> list[bool]:
        return [s > PARTITION_THRESHOLD for s in self.scores(response, heads)]


class JinaEmbedder:
    """The paper's evaluation embedder, `text-matching` task adapter (symmetric similarity;
    the paper does not name the task, and text-matching is the card's task for comparing two
    texts of the same kind)."""

    def __init__(self, device: str | None = None, batch: int = 16, max_length: int = 8192) -> None:
        import torch
        from transformers import AutoModel

        pin = MODELS["jina-v5-small"]
        self.device, self.batch, self.max_length = device or _device(), batch, max_length
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(pin.repo, revision=pin.revision, trust_remote_code=True, dtype=dtype)
        self.model.to(self.device).eval()

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for i in range(0, len(texts), self.batch):
            e = self.model.encode(texts=list(texts[i : i + self.batch]), task="text-matching", max_length=self.max_length)
            rows.append(np.asarray(e.float().cpu() if hasattr(e, "cpu") else e, dtype=np.float32))
        return np.concatenate(rows) if rows else np.zeros((0, 0), np.float32)


# Quality scorer status: Skywork-V2-Llama-3.1-8B passed the Flattery/List/Length bias probe
# (`preflight-flattery-probe`, 2026-12-19: flattery 5.0%, list 18.3%, padded 8.3% vs v0.2 89.5% /
# 60.1%) and stays the default idea-track coherence/prompt-following gate. Caveat: it has zero
# within-prompt agreement with WQRM on fiction (rho = -0.035) and prefers stock Qwen3-8B over
# PG-19 human literature (AUC 0.127); Track 10 uses WQRM (`harness/style.py`, AUC 0.994).
DEFAULT_QUALITY_SCORER = "skywork-v2-llama-8b"
QUALITY_SCORER_VALIDATED = True


class RewardModel:
    """A Skywork-Reward-V2 sequence classifier: the scalar reward of (prompt, response). The
    default, Llama-3.1-8B, is provisional (unvalidated on fiction until `flattery-probe` and
    `wqrm-calibration` run; see `QUALITY_SCORER_VALIDATED` and `tracks.QUALITY`)."""

    def __init__(self, name: str = DEFAULT_QUALITY_SCORER, device: str | None = None, batch: int = 8,
                 max_length: int = 16384) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        pin = MODELS[name]
        self.name, self.torch, self.batch, self.max_length = name, torch, batch, max_length
        self.device = device or _device()
        self.tok = AutoTokenizer.from_pretrained(pin.repo, revision=pin.revision)
        kw: dict[str, Any] = {"num_labels": 1, "dtype": torch.bfloat16 if self.device == "cuda" else torch.float32}
        self.model = AutoModelForSequenceClassification.from_pretrained(pin.repo, revision=pin.revision, **kw)
        self.model.to(self.device).eval()

    def __call__(self, prompt: str, responses: Sequence[str]) -> list[float]:
        torch, out = self.torch, []
        for i in range(0, len(responses), self.batch):
            chats = [[{"role": "user", "content": prompt}, {"role": "assistant", "content": r}]
                     for r in responses[i : i + self.batch]]
            text = [self.tok.apply_chat_template(c, tokenize=False) for c in chats]
            # The chat template already holds the BOS token; don't add a second.
            enc = self.tok(text, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length,
                           add_special_tokens=False).to(self.device)
            with torch.inference_mode():
                out += self.model(**enc).logits[:, 0].float().cpu().tolist()
        return out

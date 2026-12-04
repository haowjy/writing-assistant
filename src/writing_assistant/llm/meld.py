"""Opt-in MELD scoring from the local Hugging Face cache."""

from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock
from typing import TypedDict


class MeldScore(TypedDict):
    score: float
    p_ai: float
    flagged: bool
    family: str
    n_tokens: int
    flagged_phrases: list[str]


def _flagged_phrases(scorer, text: str, *, limit: int = 4, window: int = 4, floor: float = 0.5) -> list[str]:
    """Return up to `limit` non-overlapping high-scoring spans from MELD's per-token AI scores."""
    import torch

    enc = scorer.tok(text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=512)
    offsets = enc.pop("offset_mapping")[0].tolist()
    with torch.no_grad():
        _, c_tok, _ = scorer.model.token_scores(enc["input_ids"].to(scorer.device), enc["attention_mask"].to(scorer.device))
    scores = c_tok[0].cpu().tolist()
    spans = []
    for i in range(1, max(2, len(scores) - window)):
        start, _ = offsets[i]
        _, end = offsets[min(i + window - 1, len(offsets) - 2)]
        if end <= start:
            continue
        phrase = text[start:end].strip()
        avg = sum(scores[i : i + window]) / window
        if avg >= floor and len(phrase) >= 6:
            spans.append((avg, start, end, phrase))
    spans.sort(reverse=True)
    picked: list[str] = []
    used: list[tuple[int, int]] = []
    for _, start, end, phrase in spans:
        if any(not (end <= u_start or start >= u_end) for u_start, u_end in used):
            continue
        used.append((start, end))
        picked.append(phrase)
        if len(picked) >= limit:
            break
    return picked


# Serialize cold loads and forwards so concurrent rewrites don't stack GPU allocations.
_lock = Lock()


@cache
def _scorer(model_id: str, device: str, local_files_only: bool = True):
    import torch
    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(model_id, local_files_only=local_files_only)
    spec = spec_from_file_location("_wa_meld", Path(model_dir) / "meld.py")
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    scorer = module.Scorer(model_dir, device="cpu")
    if torch.device(device).type == "cuda":
        # Cast before moving weights. MELD's token_scores casts the backbone output
        # back to float32, so the projection and scoring head stay in float32.
        scorer.model.backbone.to(dtype=torch.bfloat16)
        scorer.device = torch.device(device)
        scorer.model.to(scorer.device)
    return scorer


def score_meld(
    text: str, *, model_id: str = "odeveloper/meld", device: str = "auto", local_files_only: bool = True
) -> MeldScore:
    """Score text with MELD. Use CUDA when available unless asked for CPU."""
    import torch

    if device == "auto":
        device = "cuda"
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        target = torch.device("cpu")
    if target.type not in {"cpu", "cuda"}:
        raise ValueError("MELD device must be auto, cpu, or cuda")
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    with _lock:
        # Pool all tokens as usual, but forward one window at a time to bound peak VRAM.
        scorer = _scorer(model_id, str(target), local_files_only)
        result = scorer.score(text, batch_size=1)
        phrases = _flagged_phrases(scorer, text) if result["flagged"] else []
    return {
        "score": result["score"],
        "p_ai": result["p_ai"],
        "flagged": result["flagged"],
        "family": result["family"],
        "n_tokens": result["n_tokens"],
        "flagged_phrases": phrases,
    }

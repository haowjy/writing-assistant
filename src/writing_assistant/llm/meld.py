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


# Serialize cold loads and forwards so concurrent rewrites don't stack GPU allocations.
_lock = Lock()


@cache
def _scorer(model_id: str, device: str):
    import torch
    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(model_id, local_files_only=True)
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


def score_meld(text: str, *, model_id: str = "odeveloper/meld", device: str = "auto") -> MeldScore:
    """Score text with a cached model. Use CUDA when available unless asked for CPU."""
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
        result = _scorer(model_id, str(target)).score(text, batch_size=1)
    return {
        "score": result["score"],
        "p_ai": result["p_ai"],
        "flagged": result["flagged"],
        "family": result["family"],
        "n_tokens": result["n_tokens"],
    }

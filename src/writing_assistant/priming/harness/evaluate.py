"""Score one arm's response sets against the stock references: the per-prompt table.

Inputs come from the manifest's read surface. Until Lane A's reader is merged, a prompt file
is JSONL of `{"row": <contract.Row>, "text": <prompt>}` (`load_prompts`); the assumption is
that the surface hands out rows with their text, and only this function changes if not.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from writing_assistant.priming.contract import Generation, Row
from writing_assistant.priming.harness.generate import Input
from writing_assistant.priming.harness.metrics import Equivalent, prompt_table
from writing_assistant.priming.harness.records import Score
from writing_assistant.priming.harness.tracks import TRACKS

Quality = Callable[[str, Sequence[str]], list[float]]
Embed = Callable[[Sequence[str]], np.ndarray]


def load_prompts(path: Path, split: str | None = None) -> list[Input]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            row = Row.model_validate(d["row"])
            if split is None or row.split == split:
                out.append(Input(row, d["text"]))
    return out


def score_arm(track: str, arm: str, prompts: list[Input], outs: list[list[Generation]],
              refs: list[list[Generation]], *, embed: Embed, equivalent: Equivalent,
              quality: Quality) -> list[Score]:
    """One Score per prompt (row id = the prompt row). With `outs is refs` this is the
    reference row: deviation and the filtered columns are 0 by construction."""
    version = TRACKS[track].eval_version
    scores = []
    for p, gens, ref in zip(prompts, outs, refs):
        texts, ref_texts = [g.response for g in gens], [g.response for g in ref]
        q = quality(p.text, texts)
        rq = q if gens is ref else quality(p.text, ref_texts)
        e = embed(texts)
        re_ = e if gens is ref else embed(ref_texts)
        scores.append(Score(row_id=p.row.row_id, track=track, arm=arm, eval_version=version,
                            scores=prompt_table(texts, e, q, re_, rq, equivalent)))
    return scores

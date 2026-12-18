"""Choosing a job's prompts from a read surface, and scoring one arm's response sets against
the stock references (the per-prompt table).

Prompts are manifest rows (`manifest.read`); their text is `row.meta["text"]`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from writing_assistant.priming.contract import Generation, Row, rank
from writing_assistant.priming.harness.generate import Input
from writing_assistant.priming.harness.metrics import Equivalent, prompt_table
from writing_assistant.priming.harness.records import Score
from writing_assistant.priming.harness.tracks import TRACKS

Quality = Callable[[str, Sequence[str]], list[float]]
Embed = Callable[[Sequence[str]], np.ndarray]


def select(rows: list[Row], *, source: str, split: str, subroles: tuple[str, ...] = ("",), count: int,
           stratify: str = "") -> list[Input]:
    """`count` prompts, one per group, in `contract.rank` order: the same rows on every call.
    With `stratify` (a boolean meta key such as `fiction`), half from each side."""
    by_group: dict[str, Row] = {}
    for r in rows:
        if r.source == source and r.split == split and r.subrole in subroles and "text" in r.meta:
            if r.group_id not in by_group or r.row_id < by_group[r.group_id].row_id:
                by_group[r.group_id] = r
    ranked = sorted(by_group.values(), key=lambda r: rank(r.group_id))
    if stratify:
        sides = [[r for r in ranked if bool(r.meta.get(stratify)) is side] for side in (True, False)]
        picked = sides[0][: count - count // 2] + sides[1][: count // 2]
    else:
        picked = ranked[:count]
    if len(picked) < count:
        raise ValueError(f"{source}/{split}/{subroles}: {len(picked)} groups, {count} asked")
    return [Input(r, r.meta["text"]) for r in picked]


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

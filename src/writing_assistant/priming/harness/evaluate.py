"""Choosing a job's prompts from a read surface, and scoring one arm's response sets against
the stock references (the per-prompt table).

Prompts are manifest rows (`manifest.read`); their text is `row.meta["text"]`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from writing_assistant.priming.contract import Generation, Row, rank
from writing_assistant.priming.harness.generate import Input
from writing_assistant.priming.harness.metrics import Equivalent, prompt_table
from writing_assistant.priming.harness.records import Score
from writing_assistant.priming.harness.tracks import TRACKS

class Quality(Protocol):
    """(prompt, responses) -> one quality score each; `name` is recorded on every Score."""

    name: str

    def __call__(self, prompt: str, responses: Sequence[str], /) -> list[float]: ...


Embed = Callable[[Sequence[str]], np.ndarray]


def _select_one(rows: list[Row], *, source: str, split: str, subroles: tuple[str, ...], count: int,
                stratify: str, allow_unstratified: bool = False) -> list[Input]:
    by_group: dict[str, Row] = {}
    for r in rows:
        if r.source == source and r.split == split and r.subrole in subroles and "text" in r.meta:
            if r.group_id not in by_group or r.row_id < by_group[r.group_id].row_id:
                by_group[r.group_id] = r
    ranked = sorted(by_group.values(), key=lambda r: rank(r.group_id))
    if stratify:
        sides = [[r for r in ranked if bool(r.meta.get(stratify)) is side] for side in (True, False)]
        if sides[0] and sides[1]:
            picked = sides[0][: count - count // 2] + sides[1][: count // 2]
        elif allow_unstratified:
            picked = ranked[:count]
        else:
            picked = sides[0][: count - count // 2] + sides[1][: count // 2]
    else:
        picked = ranked[:count]
    if len(picked) < count:
        raise ValueError(f"{source}/{split}/{subroles}: {len(picked)} groups, {count} asked")
    return [Input(r, r.meta["text"]) for r in picked]


def select(rows: list[Row], *, source: str | Sequence[str], split: str, subroles: tuple[str, ...] = ("",),
           count: int, stratify: str = "") -> list[Input]:
    """`count` prompts, one per group, in `contract.rank` order: the same rows on every call.

    `source` may be one source name or a sequence of source names (divided evenly, with remainder
    to the first sources). With `stratify` (a boolean meta key such as `fiction`), each source
    that contains both sides is split half and half; a single-sided source (such as
    `writingprompts`, which is all fiction) is taken in rank order when combined with others.
    """
    sources = (source,) if isinstance(source, str) else tuple(source)
    if len(sources) == 1:
        return _select_one(rows, source=sources[0], split=split, subroles=subroles, count=count, stratify=stratify)
    base, rem = divmod(count, len(sources))
    out: list[Input] = []
    for i, src in enumerate(sources):
        n = base + (1 if i < rem else 0)
        if n:
            out.extend(_select_one(rows, source=src, split=split, subroles=subroles, count=n,
                                   stratify=stratify, allow_unstratified=True))
    return out


def score_arm(track: str, arm: str, prompts: list[Input], outs: list[list[Generation]],
              refs: list[list[Generation]], *, run: str, seed: int, embed: Embed, equivalent: Equivalent,
              quality: Quality, fiction_equivalent: Equivalent | None = None) -> list[Score]:
    """One Score per prompt (row id = the prompt row), tagged with `run` (the queue job id) and
    the arm's generation `seed`. With `outs is refs` this is the
    reference row: deviation and the filtered columns are 0 by construction. `quality` is the
    grader (`scorers.grader()`). A fiction prompt (`row.meta["fiction"]`) is partitioned by
    `fiction_equivalent` when given (a full-context judge), recorded as `partition_full_context`."""
    version = TRACKS[track].eval_version
    scores = []
    excluded = 0
    insufficient = 0
    for p, gens, ref in zip(prompts, outs, refs):
        texts, ref_texts = [g.response for g in gens], [g.response for g in ref]
        q = quality(p.text, texts)
        rq = q if gens is ref else quality(p.text, ref_texts)
        e = embed(texts)
        re_ = e if gens is ref else embed(ref_texts)
        full = fiction_equivalent is not None and bool(p.row.meta.get("fiction"))
        tbl = prompt_table(texts, e, q, ref_texts, re_, rq, fiction_equivalent if full else equivalent
                           ) | {"partition_full_context": float(full)}
        excluded += int(tbl["refs_excluded"])
        insufficient += int(tbl["refs_insufficient"])
        scores.append(Score(row_id=p.row.row_id, track=track, arm=arm, eval_version=version, scores=tbl,
                            grader=quality.name, run=run, split=p.row.split, seed=seed,
                            generations=[g.row.row_id for g in gens]))
    if excluded or insufficient:
        print(json.dumps({"phase": "score_arm", "track": track, "arm": arm, "prompts": len(prompts),
                          "refs_excluded": excluded, "refs_insufficient": insufficient}), flush=True)
    return scores

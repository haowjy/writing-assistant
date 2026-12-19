"""Training data: the one way rows reach a trainer (`priming.train`).

`generations` reads a track's records through `Records.generations(track, "train")` (stock
writers and train rows only); `prompts` reads train prompts from the loop surface. Both walk
every row's ancestors with `manifest.check_lineage` against the target (train, subrole), write
the JSONL, and write `<data>.receipt.json` beside it naming the data's sha256, the target and
the recipes it came from. `train()` refuses a data file without a receipt that matches it.

The caller turns each row into a trainer row (`messages`, `prompt`/`chosen`/`rejected`,
`prompt`); the exporter decides what may go in. A trainer row often draws on more than its own
generation (a DPO pair's rejected response, a paired reference, the prompt text): the callback
reads every other row through `Drawn`, and each row it read is checked like the primary one.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from writing_assistant.priming.contract import Generation, Row, sha256
from writing_assistant.priming.harness.records import REFS, Records, now
from writing_assistant.priming.harness.tracks import HARNESS_VERSION

TrainRow = dict[str, Any]


class Drawn:
    """What a `to_row` callback may read besides its own generation: train prompt rows and the
    train generations of the tracks it draws on. Every id read is recorded for the lineage check."""

    def __init__(self, rows: dict[str, Row], gens: dict[str, Generation]) -> None:
        self.rows, self.gens, self.used = rows, gens, set[str]()

    def row(self, row_id: str) -> Row:
        self.used.add(row_id)
        return self.gens[row_id].row if row_id in self.gens else self.rows[row_id]

    def generation(self, row_id: str) -> Generation:
        self.used.add(row_id)
        return self.gens[row_id]


def generations(track: str, out: Path, to_row: Callable[[Generation, Drawn], TrainRow | None], *,
                subrole: str = "fit", records: Records | None = None,
                draws_on: tuple[str, ...] = (REFS,)) -> dict[str, Any]:
    """One trainer row per train generation of `track` that `to_row` keeps. The callback reads
    any other row (a parent's prompt text, a rejected response, a reference) through `Drawn`,
    from the train prompts and the train generations of `track` and `draws_on`; the generation
    and every row it read must pass `manifest.check_lineage` for (train, subrole)."""
    from writing_assistant.priming import manifest

    records = records or Records("loop")
    gens = {t: list(records.generations(t, "train")) for t in dict.fromkeys((track, *draws_on))}
    drawn = Drawn({r.row_id: r for r in manifest.read("loop", splits=["train"])},
                  {g.row.row_id: g for gs in gens.values() for g in gs})
    known = drawn.rows | {i: g.row for i, g in drawn.gens.items()}
    kept, recipes = [], {}
    for g in gens[track]:
        drawn.used = set()
        if (row := to_row(g, drawn)) is None:
            continue
        manifest.check_lineage([g.row, *(known[i] for i in sorted(drawn.used))], known, ("train", subrole))
        kept.append(row)
        for i in (g.row.row_id, *drawn.used):
            if i in drawn.gens:
                recipe = drawn.gens[i].recipe
                recipes[recipe.key()] = recipe.model_dump(mode="json")
    return _write(out, kept, track=track, subrole=subrole, recipes=recipes)


def prompts(track: str, out: Path, rows: Iterable[Row], to_row: Callable[[Row], TrainRow], *,
            subrole: str = "fit") -> dict[str, Any]:
    """One trainer row per manifest prompt row (GRPO's prompts), which must come from the
    loop surface's train split."""
    from writing_assistant.priming import manifest

    rows = list(rows)
    known = {r.row_id: r for r in manifest.read("loop", splits=["train"])}
    manifest.check_lineage(rows, known, ("train", subrole))
    return _write(out, [to_row(r) for r in rows], track=track, subrole=subrole, recipes={})


def _write(out: Path, rows: list[TrainRow], **receipt: Any) -> dict[str, Any]:
    if not rows:
        raise ValueError(f"{out}: nothing to export")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, out)
    receipt |= {"data": out.name, "sha256": sha256(data), "rows": len(rows), "harness_version": HARNESS_VERSION,
                "at": now()}
    receipt_path(out).write_text(json.dumps(receipt, indent=1))
    return receipt


def receipt_path(data: Path) -> Path:
    return data.with_name(data.name + ".receipt.json")

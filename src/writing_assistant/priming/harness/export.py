"""Training data: the one way rows reach a trainer (`priming.train`).

`generations` reads a track's records through `Records.generations(track, "train")` (stock
writers and train rows only); `prompts` reads train prompts from the loop surface. Both walk
every row's ancestors with `manifest.check_lineage` against the target (train, subrole), write
the JSONL, and write `<data>.receipt.json` beside it naming the data's sha256, the target and
the recipes it came from. `train()` refuses a data file without a receipt that matches it.

The caller turns each row into a trainer row (`messages`, `prompt`/`chosen`/`rejected`,
`prompt`); the exporter decides what may go in.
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


def generations(track: str, out: Path, to_row: Callable[[Generation, dict[str, Row]], TrainRow | None], *,
                subrole: str = "fit", records: Records | None = None) -> dict[str, Any]:
    """One trainer row per train generation of `track` that `to_row` keeps (it gets the
    generation and every known row by id, to read the prompt text of a parent)."""
    from writing_assistant.priming import manifest

    records = records or Records("loop")
    gens = list(records.generations(track, "train"))
    known = {r.row_id: r for r in manifest.read("loop", splits=["train"])}
    # Parents may be generations too: a writer's primer, a reference.
    for t in {track, REFS}:
        known |= {g.row.row_id: g.row for g in records.generations(t, "train")}
    kept = [(g, row) for g in gens if (row := to_row(g, known)) is not None]
    manifest.check_lineage([g.row for g, _ in kept], known, ("train", subrole))
    recipes = {g.recipe.key(): g.recipe.model_dump(mode="json") for g, _ in kept}
    return _write(out, [row for _, row in kept], track=track, subrole=subrole, recipes=recipes)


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

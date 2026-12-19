"""Grade exact misses with a separate tag-pair judge, blind to predictor identity."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

from ..contract import sha256
from .jepa import _pin
from .matrix import log, write_json
from .qwen_rerank import MODELS
from .review_examples import read
from .tag_kinds import classifier

JUDGE = "qwen3-4b"
CODES = {"A": "near-synonym", "B": "related", "C": "unrelated"}
PROMPT = """Compare one predicted fiction tag to a list of hidden tags. Judge the best match.
A: near-synonym, a spelling/wording variant or substantially the same specific story idea.
B: materially related but distinct ideas, e.g. "Break Up" vs "Past Relationship(s)".
C: no meaningful match. Merely sharing a broad genre, emotional tone or a fandom is not enough. Labels about different named characters, events or universes are unrelated unless they denote the same thing.
Use only the terms provided. Reply with a single letter A, B or C.
"""
BATCH, SHARD = 48, 480


def items(rows):
    unique = {}
    members = {}
    for r in rows:
        for method, ranked in r["methods"].items():
            for rank, pred in enumerate(ranked, 1):
                term = pred["term"]
                key = (
                    sha256(json.dumps([r["group"], sorted(r["hidden"]), term], ensure_ascii=False))
                    if not pred["hit"] else None
                )
                members.setdefault(method, []).append((r["group"], rank, term, key))
                if key is not None:
                    unique[key] = {"prediction": term, "hidden": r["hidden"]}
    return unique, members


def rate(path, out):
    unique, members = items(read(path))
    out.mkdir(parents=True, exist_ok=True)
    ready = out / "labels.json"
    _pin(out / "recipe.json", {"model": list(MODELS[JUDGE]), "prompt": PROMPT, "codes": CODES,
                               "input": sha256(path.read_text()), "shard": SHARD, "batch": BATCH})
    if not ready.exists():
        grade = classifier(JUDGE, PROMPT, CODES)
        ordered = sorted(unique)
        labels = {}
        for start in range(0, len(ordered), SHARD):
            shard = out / f"{start:07d}.json"
            if not shard.exists():
                result = {}
                for i in range(start, min(start + SHARD, len(ordered)), BATCH):
                    batch = ordered[i:min(i + BATCH, start + SHARD)]
                    result.update(zip(batch, grade([json.dumps(unique[k], ensure_ascii=False)
                                                    for k in batch]), strict=True))
                write_json(shard, result)
                log(out, judged=start + len(result), total=len(unique))
            labels.update(read(shard))
        write_json(ready, labels)
    labels = read(ready)
    if set(labels) != set(unique):
        raise ValueError("judge labels do not match input pairs")
    output = {}
    for method, packed in members.items():
        counts = Counter({"exact": 0, **dict.fromkeys(CODES.values(), 0)})
        examples = {label: [] for label in CODES.values()}
        for group, rank, term, key in packed:
            result = labels[key] if key else "exact"
            counts[result] += 1
            if key and len(examples[result]) < 4:
                examples[result].append({"group": group, "rank": rank, **unique[key]})
        output[method] = {"counts": counts, "guesses": len(packed), "examples": examples}
    write_json(out / "summary.json", output)
    lines = [
        "# How close were the missed guesses?", "",
        "Each method ranks the same works. Exact matches are checked against the hidden labels; "
        "Qwen3-4B sees only a missed guess and the hidden tags, not the method or the visible tags. "
        "A near-synonym describes essentially the same idea. A related guess overlaps in meaning "
        "but names a different idea. None of these judgments changes exact recall.", "",
        "The counts below are guesses, not hidden targets. Compare methods on the same sample, "
        "checking the blind hand audit before using small differences to rank them.", "",
    ]
    for method, entry in output.items():
        counts = entry["counts"]
        lines.append(f"- **{method}**, of {entry['guesses']:,} guesses: {counts['exact']:,} exact; "
                     f"{counts['near-synonym']:,} near-synonym; {counts['related']:,} related; "
                     f"{counts['unrelated']:,} unrelated.")
    lines.extend(["", "Examples of each grade and the method's rank are in `summary.json`.", ""])
    for method, entry in output.items():
        examples = entry["examples"]
        pair = next(iter(examples["near-synonym"] or examples["related"]), None)
        if pair:
            lines.append(f"- {method} guessed **{pair['prediction']}** with "
                         f"{'; '.join(pair['hidden'])} hidden.")
    (out / "README.md").write_text("\n".join(lines) + "\n")


def audit(path, gold, labels, n):
    unique, _ = items(read(path))
    if not gold.exists():
        with gold.open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["key", "prediction", "hidden", "hand_label"])
            for key in sorted(unique, key=lambda k: sha256("near-hand-v1:" + k))[:n]:
                writer.writerow([key, unique[key]["prediction"], "; ".join(unique[key]["hidden"]), ""])
        return
    truth = list(csv.DictReader(gold.open(), delimiter="\t"))
    if any(r["hand_label"] not in CODES.values() for r in truth):
        raise ValueError("finish the blind hand labels first")
    predicted = read(labels)
    data = [{**r, "judge_label": predicted[r["key"]]} for r in truth]
    write_json(gold.with_suffix(".json"), {"agreement": sum(r["hand_label"] == r["judge_label"] for r in data),
                                          "n": len(data), "labels": data})


def main():
    p = ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gold", type=Path)
    p.add_argument("--sample", type=int, default=30)
    a = p.parse_args()
    if a.gold:
        audit(a.input, a.gold, a.out / "labels.json", a.sample)
    else:
        rate(a.input, a.out)


if __name__ == "__main__":
    main()

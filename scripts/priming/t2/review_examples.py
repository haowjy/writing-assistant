"""Inspect validation-selected v2 ranks on the frozen loop masks."""
from argparse import ArgumentParser
import re

import torch

from writing_assistant.priming.contract import sha256
from writing_assistant.priming.tags import review_qwen as qwen
from writing_assistant.priming.tags.jepa_bands import _mask_metadata
from writing_assistant.priming.tags.jepa_contrast import ContrastiveSet, _predictor
from writing_assistant.priming.tags.review_baselines import Counts
from writing_assistant.priming.tags.review_contrast import ranks
from writing_assistant.priming.tags.matrix import read_json
from writing_assistant.priming.tags.review_protocol import add_paths, loop_report, paths, prepare


def contrast(out, fit, name):
    dim = int(name.removeprefix("dim-"))
    state = torch.load(out / f"contrast-{dim}/selected.pt", weights_only=True)
    model = ContrastiveSet(state["n"], dim).eval()
    model.load_state_dict(state["model"])
    return _predictor(fit[0][:state["n"]], model)


def qwen_scores(source, cache_root, rows):
    cached = qwen._read(cache_root / source / "candidates.jsonl.gz")
    if [(r["group"], r["visible"]) for r in rows] != [(r["group"], r["visible"]) for r in cached]:
        raise ValueError("Qwen cache does not match requested masks")
    return cached, qwen.score_rows(cache_root, source, "qwen3-8b", cached)


EXPLICIT = re.compile(
    r"\b(smut|erotica|porn\w*|sex|orgasm\w*|nsfw|penis|cock|blowjob\w*|"
    r"deepthroat\w*|prostate|genital\w*|kink\w*|masturbat\w*)\b|"
    r"^(top|bottom|dom|sub) ", re.I
)


def work_section(source, cap, title, row, ranked, labels):
    def term(t):
        return labels[t]["term"].replace("\n", " ")

    lines = [f"### {source} · {cap:,} fit-group cap · {title}", "",
             f"Group: `{row['group']}`", "",
             "Visible: " + "; ".join(map(term, row["visible"])),
             "Hidden: " + "; ".join(map(term, row["masked"])), ""]
    for method, rank in ranked.items():
        lines.extend([f"**{method}**", ""])
        for i, t in enumerate(rank[:10], 1):
            mark = " **hit**" if t in row["masked"] else ""
            lines.append(f"{i}. {term(t)}{mark}")
        if len(rank) < 10:
            lines.extend(["", "This method supplied fewer than ten candidates."])
        lines.append("")
    return lines


def examples(root, matrix_root):
    lines = ["# What the tag predictors guessed", "",
             "Each method sees only the visible tags. A hit is an exact match to one of the "
             "hidden tags, not a judgment that the guess is useful. Method settings here "
             "were picked for overall seen recall on a train-fold slice.", "",
             "The sample uses a fixed hash of the frozen loop-dev groups within each source "
             "and tag-count range. AO3 works with mostly explicit tags are skipped; some "
             "guesses can still contain mature labels. The showcase section is deliberately "
             "selected for learned-only wins, not a representative sample.", ""]
    wins = []
    for source, cap in (("ao3", 200_000), ("tvtropes", 20_000)):
        matrix, out, fit, _ = prepare(source, cap, matrix_root=matrix_root, run_dir=root)
        rows = _mask_metadata(matrix)
        labels = read_json(matrix / "loop-dev/vocab.json")
        config = read_json(out / "baseline-selected.json")
        names = {settings["seen"]: family for family, settings in config["families"].items()}
        ranked = Counts(*fit).rank(rows, names)
        bar = config["bar"]["seen"]
        name = read_json(out / "contrast-selected.json")["seen"]
        ranked[name] = ranks(contrast(out, fit, name), rows)
        if (out / "qwen-selected.json").exists():
            choices = [x["seen"].split("/")[1] for x in read_json(out / "qwen-selected.json")["families"].values()]
            cached, scores = qwen_scores(source, root / "qwen-loop", rows)
            ranked.update({f"qwen3-8b/{k}": v for k, v in qwen.fused(cached, scores, choices).items()})
        # Reconcile the full replay with the saved reports before publishing individual trials.
        actual = loop_report(matrix, rows, ranked)
        for p in out.glob("*-loop-dev.json"):
            saved = read_json(p)["recall"]
            for k in saved.keys() & ranked.keys():
                if saved[k] != actual["recall"][k]:
                    raise ValueError(f"replay differs from {p.name}: {k}")
        order = sorted(range(len(rows)), key=lambda i: sha256("round3-examples-v1:" + rows[i]["group"]))
        order = [i for i in order if sum(bool(EXPLICIT.search(labels[t]["term"]))
                 for t in rows[i]["visible"] + rows[i]["masked"]) * 2
                 <= len(rows[i]["visible"]) + len(rows[i]["masked"])]
        selected = set()
        for lo, hi in ((2, 5), (6, 11), (12, float("inf"))):
            picks = [i for i in order if lo <= len(rows[i]["visible"]) + len(rows[i]["masked"]) <= hi][:2]
            for i in picks:
                selected.add(i)
                lines.extend(work_section(source, cap, "hash sample", rows[i],
                                          {k: v[i] for k, v in ranked.items()}, labels))
        kinds = out / "hit-kinds-labelled.json"
        if kinds.exists():
            portable = {(e["group"], e["tag_id"])
                        for bands in read_json(kinds).values() for b in bands.values()
                        for e in b["all_hits"] if e["kind"] == "idea"}
            for i in order:
                if i in selected:
                    continue
                hidden = {t for t in rows[i]["masked"] if (rows[i]["group"], t) in portable}
                found = sorted(hidden - set(ranked[bar][i][:10]) &
                               {t for k, v in ranked.items() if k.startswith(("qwen", "dim-")) for t in v[i][:10]})
                if found:
                    wins.append(work_section(source, cap,
                                "learned-only hit: " + ", ".join(labels[t]["term"] for t in found),
                                rows[i], {k: v[i] for k, v in ranked.items()}, labels))
                if len(wins) >= 3:
                    break
    if wins:
        lines.extend(["## Selected learned-only examples", "",
                      "The earlier tag-kind audit provisionally labelled these hits portable. "
                      "They were missed by the overall-selected baseline.", ""])
        for section in wins:
            lines.extend(section)
    path = root / "EXAMPLES.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(path)
    print(path)


def main():
    parser = ArgumentParser()
    add_paths(parser)
    args = parser.parse_args()
    paths(parser, args)
    torch.set_num_threads(2)
    examples(args.run_dir, args.matrix_root)


if __name__ == "__main__":
    main()

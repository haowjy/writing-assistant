"""Grade exact misses with a separate tag-pair judge, blind to predictor identity."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
import re
from pathlib import Path

from writing_assistant.priming.contract import sha256
from writing_assistant.priming.tags.jepa import _pin
from writing_assistant.priming.tags.matrix import log, write_json, read_json
from writing_assistant.priming.tags.qwen_rerank import MODELS

JUDGE = "qwen3-4b"
CODES = {"A": "near-synonym", "B": "related", "C": "unrelated"}
PROMPT = """Compare one predicted fiction tag to a list of hidden tags. Judge the best match.
A: near-synonym, a spelling/wording variant or substantially the same specific story idea.
B: materially related but distinct ideas, e.g. "Break Up" vs "Past Relationship(s)".
C: no meaningful match. Merely sharing a broad genre, emotional tone or a fandom is not enough. Labels about different named characters, events or universes are unrelated unless they denote the same thing.
Use only the terms provided. Reply with a single letter A, B or C.
"""
BATCH, SHARD = 48, 480
THINKING = "qwen3-8b"
THINK_PROMPT = """Compare the predicted tag with the closest hidden tag. Think briefly, then answer with one letter.
A: essentially the same specific idea, e.g. Secret Identity vs Hidden Identity.
B: meaningfully related but different, e.g. Fake Marriage vs Marriage of Convenience.
C: only a broad theme/tone/fandom in common, or no match. E.g. POV Katara vs Avatar Setting; Hogwarts vs Bending.
Do not infer a scene or event that isn't in the tags. The last line must be A, B or C.
"""
UNSCORED = "ungraded"


def _quick_judge(model_name, prompt, codes, device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo, revision = MODELS[model_name]
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True, padding_side="left")
    tokens = [tok.encode(c, add_special_tokens=False) for c in codes]
    if any(len(t) != 1 for t in tokens):
        raise ValueError("label codes must each be a single token")
    positions = [t[0] for t in tokens]
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, local_files_only=True,
                                               dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()

    @torch.inference_mode()
    def classify(items):
        texts = [tok.apply_chat_template(
            [{"role": "system", "content": prompt}, {"role": "user", "content": item}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for item in items]
        encoded = tok(texts, padding=True, return_tensors="pt").to(device)
        hidden = model.model(**encoded, use_cache=False).last_hidden_state[:, -1]
        winner = (hidden @ model.lm_head.weight[positions].T).argmax(dim=1).tolist()
        return [tuple(codes.values())[i] for i in winner]

    return classify

def thinking_judge():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo, rev = MODELS[THINKING]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=rev, local_files_only=True, dtype=torch.bfloat16,
    ).to("cuda").eval()

    @torch.inference_mode()
    def grade(items):
        answers = []
        for start in range(0, len(items), 8):
            texts = [tok.apply_chat_template(
                [{"role": "system", "content": THINK_PROMPT}, {"role": "user", "content": item}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            ) for item in items[start:start + 8]]
            encoded = tok(texts, return_tensors="pt", padding=True).to("cuda")
            output = model.generate(**encoded, max_new_tokens=320, do_sample=False)
            for text in tok.batch_decode(output[:, encoded.input_ids.shape[1]:], skip_special_tokens=False):
                parts = text.partition("</think>")
                final = parts[2].split("<|im_end|>", 1)[0].strip()
                match = re.fullmatch(r"([ABC])\.?", final)
                answers.append(CODES[match[1]] if match else UNSCORED)
        return answers

    return grade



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
    unique, members = items(read_json(path))
    out.mkdir(parents=True, exist_ok=True)
    ready = out / "labels.json"
    _pin(out / "recipe.json", {"model": list(MODELS[JUDGE]), "prompt": PROMPT, "codes": CODES,
                               "input": sha256(path.read_text()), "shard": SHARD, "batch": BATCH})
    if not ready.exists():
        grade = _quick_judge(JUDGE, PROMPT, CODES)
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
            labels.update(read_json(shard))
        write_json(ready, labels)
    labels = read_json(ready)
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


def judge_quality(data):
    scores = {}
    for kind in CODES.values():
        gold = sum(r["hand_label"] == kind for r in data)
        guessed = sum(r["judge_label"] == kind for r in data)
        correct = sum(r["hand_label"] == r["judge_label"] == kind for r in data)
        scores[kind] = {"hand": gold, "judge": guessed, "correct": correct,
                        "precision": correct / guessed if guessed else None,
                        "recall": correct / gold if gold else None}
    defined = [r["recall"] for r in scores.values() if r["recall"] is not None]
    return {"n": len(data), "agreement": sum(r["hand_label"] == r["judge_label"] for r in data),
            "balanced_accuracy": sum(defined) / len(defined) if defined else None, "by_kind": scores,
            "ungraded": sum(r["judge_label"] == UNSCORED for r in data), "labels": data}


def audit(path, gold, labels, n, exclude_gold=None, contrast_first=False):
    unique, members = items(read_json(path))
    if not gold.exists():
        excluded = {r["key"] for r in gold_rows(exclude_gold)} if exclude_gold else set()
        pool = sorted(unique.keys() - excluded, key=lambda k: sha256("near-hand-v1:" + k))
        contrast = {r[3] for m, rs in members.items() if m == "round2" or m.startswith("dim-") for r in rs}
        preferred = [k for k in pool if k in contrast][:n // 2] if contrast_first else []
        control = [k for k in pool if not contrast_first or k not in contrast]
        picked = preferred + control[:n - len(preferred)]
        if len(picked) != n:
            raise ValueError("not enough misses in the requested hand sample")
        with gold.open("w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["key", "prediction", "hidden", "hand_label"])
            for key in picked:
                writer.writerow([key, unique[key]["prediction"], "; ".join(unique[key]["hidden"]), ""])
        return
    truth = gold_rows(gold)
    predicted = read_json(labels)
    data = [{**r, "judge_label": predicted[r["key"]]} for r in truth]
    write_json(gold.with_suffix(".json"), judge_quality(data))


def gold_rows(path):
    with path.open(newline="") as f:
        truth = list(csv.DictReader(f, delimiter="\t"))
    if any(r["hand_label"] not in CODES.values() for r in truth):
        raise ValueError("finish the blind hand labels first")
    return truth


def check_thinking(path, gold, out):
    unique, _ = items(read_json(path))
    truth = gold_rows(gold)
    pairs = [json.dumps(unique[r["key"]], ensure_ascii=False) for r in truth]
    out.mkdir(parents=True, exist_ok=True)
    labels = out / "labels.json"
    _pin(out / "recipe.json", {"model": list(MODELS[THINKING]), "prompt": THINK_PROMPT,
                               "max_new_tokens": 320, "gold": sha256(gold.read_text())})
    if not labels.exists():
        answer = thinking_judge()(pairs)
        write_json(labels, dict(zip((r["key"] for r in truth), answer, strict=True)))
    predicted = read_json(labels)
    write_json(out / "hand-agreement.json",
               judge_quality([{**r, "judge_label": predicted[r["key"]]} for r in truth]))


def main():
    p = ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gold", type=Path)
    p.add_argument("--sample", type=int, default=30)
    p.add_argument("--exclude-gold", type=Path)
    p.add_argument("--contrast-first", action="store_true")
    p.add_argument("--check-thinking", action="store_true")
    a = p.parse_args()
    if a.check_thinking:
        if not a.gold:
            p.error("--check-thinking requires --gold")
        check_thinking(a.input, a.gold, a.out)
    elif a.gold:
        audit(a.input, a.gold, a.out / "labels.json", a.sample, a.exclude_gold, a.contrast_first)
    else:
        rate(a.input, a.out)


if __name__ == "__main__":
    main()

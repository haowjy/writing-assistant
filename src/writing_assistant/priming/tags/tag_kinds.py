"""Tag-name-only vocabulary annotation for the Track 2 idea slice."""
from argparse import ArgumentParser
import csv
import json
from collections import Counter
from pathlib import Path

from ..contract import sha256
from .jepa import SOURCES, _pin
from .matrix import write_json
from .qwen_rerank import MODELS
from .review_protocol import bands, vocabulary

KINDS = {
    "A": "idea",
    "B": "character-bound",
    "C": "franchise-specific",
    "D": "meta",
    "E": "explicit",
    "F": "unclear",
}
PROMPT = """Label a fiction tag as written. Reply with just A, B, C, D, E or F.
A: a portable idea. A different novel could use the entire tag unchanged: Common Cold, Ancient China, Rival Witches, Unplanned Pregnancy, Body Swap.
B: the tag names a particular person, character, actor, character's state or pairing. Even if the trope underneath is portable, the tag is B: Sick Jack, Protective Jane Smith, Witch John Watson, Anna Jones/Harry Evans, Jealous Peter Parker.
C: a particular franchise's object, world, work, named plot event or continuity: Battle of Hogwarts, The TARDIS, Post-Season 2 Finale.
D: medium index, audience demographic, production/editorial device, publishing or fandom logistics: Horror Films, Shonen Demographic, Sci-Fi Webcomics, Title Drop, Stock Footage, Died During Production, Schedule Slip.
E: explicit act or explicit-content label: Erotica, Top Peter Parker, Anal Sex.
F: wording is too unclear to tell. A is not the default. Ask whether the WHOLE tag depends on a named character or franchise before picking A.
"""
LABEL_MODEL = "qwen3-4b"
BATCH = 32
SHARD = 2048


def sample(matrix, n, salt):
    vocab = vocabulary(matrix)
    band = bands({t: v["train_support"] for t, v in vocab.items()})
    for b in ("head", "torso", "tail"):
        ids = sorted((t for t in vocab if band[t] == b),
                     key=lambda t: sha256(salt + ":" + t))[:n]
        for t in ids:
            print(t, b, vocab[t]["term"].replace("\t", " ").replace("\n", " "), sep="\t")


def classifier(model_name, prompt, codes, device="cuda"):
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


def label(matrix, out):
    vocab = vocabulary(matrix)
    ids = sorted(vocab)
    repo, revision = MODELS[LABEL_MODEL]
    out.mkdir(parents=True, exist_ok=True)
    _pin(out / "recipe.json", {"repo": repo, "revision": revision, "prompt": PROMPT,
                               "codes": KINDS, "shard": SHARD, "batch": BATCH,
                               "vocab_hash": sha256(json.dumps(vocab, sort_keys=True))})
    done = out / "labels.json"
    if done.exists():
        return
    classify = classifier(LABEL_MODEL, PROMPT, KINDS)
    labels = {}
    for start in range(0, len(ids), SHARD):
        path = out / f"{start:07d}.json"
        if not path.exists():
            shard = {}
            for begin in range(start, min(start + SHARD, len(ids)), BATCH):
                batch = ids[begin:min(begin + BATCH, start + SHARD)]
                shard.update(zip(batch, classify([json.dumps(vocab[t]["term"], ensure_ascii=False)
                                                  for t in batch]), strict=True))
            write_json(path, shard)
            with (out / "build.log").open("a") as log:
                print(f"labeled={start + len(shard)} total={len(ids)}", file=log)
        labels.update(json.loads(path.read_text()))
    if set(labels) != set(ids):
        raise ValueError("vocabulary label coverage differs")
    write_json(done, labels)


def check_gold(gold, labels, out):
    with gold.open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    by_band = {}
    result = []
    for row in rows:
        hand, predicted = row["hand_label"], labels[row["tag_id"]]
        if hand not in KINDS.values():
            raise ValueError(f"missing or invalid hand label: {row['tag_id']}")
        counter = by_band.setdefault(row["band"], Counter())
        counter["tags"] += 1
        counter["kind_agree"] += hand == predicted
        counter["idea_agree"] += (hand == "idea") == (predicted == "idea")
        counter["false_idea"] += predicted == "idea" and hand != "idea"
        counter["missed_idea"] += hand == "idea" and predicted != "idea"
        result.append({**row, "predicted": predicted})
    write_json(out, {"by_band": by_band, "sample": result})



def main():
    p = ArgumentParser()
    p.add_argument("source", choices=SOURCES)
    p.add_argument("--matrix-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sample", type=int)
    p.add_argument("--gold", type=Path)
    p.add_argument("--sample-salt", default="round3-blind-kinds-v1")
    args = p.parse_args()
    matrix = args.matrix_root / SOURCES[args.source]
    if args.sample:
        sample(matrix, args.sample, args.sample_salt)
    elif args.gold:
        labels = json.loads((args.out / args.source / "labels.json").read_text())
        check_gold(args.gold, labels, args.out / f"{args.source}-agreement.json")
    else:
        label(matrix, args.out / args.source)


if __name__ == "__main__":
    main()

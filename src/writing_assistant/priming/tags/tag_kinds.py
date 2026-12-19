"""Tag-name-only vocabulary annotation for the Track 2 idea slice."""
from argparse import ArgumentParser
import json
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
PROMPT = """Classify one fiction tag by its meaning. Reply A, B, C, D, E or F.
A: reusable story idea, premise, action, trope, theme, genre, setting, situation or general character/relationship dynamic. Includes real eras and places (Ancient China), ordinary problems (Common Cold), and general relationships (Rivals to Lovers).
B: specific named character, character description, pairing or actor/person.
C: particular work, franchise-specific location, object, plot event or continuity.
D: publication, media index or demographic, production trope, fandom event, format, author commentary, or canon/translation status. Examples: Horror Films (film index), Shonen Demographic, Sci-Fi Webcomics, Title Drop, Stock Footage, Died During Production, Schedule Slip.
E: specifically an explicit sexual act or explicit-content label.
F: unintelligible or too ambiguous to classify. Do not assume a term is a character name just because it is capitalized.
"""
SHARD = 2048


def sample(matrix, n):
    vocab = vocabulary(matrix)
    band = bands({t: v["train_support"] for t, v in vocab.items()})
    for b in ("head", "torso", "tail"):
        ids = sorted((t for t in vocab if band[t] == b),
                     key=lambda t: sha256("round3-blind-kinds-v1:" + t))[:n]
        for t in ids:
            print(t, b, vocab[t]["term"].replace("\t", " ").replace("\n", " "), sep="\t")


def classifier(model_name, prompt, codes):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo, revision = MODELS[model_name]
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True, padding_side="left")
    tokens = [tok.encode(c, add_special_tokens=False) for c in codes]
    if any(len(t) != 1 for t in tokens):
        raise ValueError("label codes must each be a single token")
    positions = [t[0] for t in tokens]
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, local_files_only=True,
                                               dtype=torch.bfloat16).to("cuda").eval()

    @torch.inference_mode()
    def classify(items):
        texts = [tok.apply_chat_template(
            [{"role": "system", "content": prompt}, {"role": "user", "content": item}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for item in items]
        encoded = tok(texts, padding=True, return_tensors="pt").to("cuda")
        hidden = model.model(**encoded, use_cache=False).last_hidden_state[:, -1]
        winner = (hidden @ model.lm_head.weight[positions].T).argmax(dim=1).tolist()
        return [tuple(codes.values())[i] for i in winner]

    return classify


def label(matrix, out):
    vocab = vocabulary(matrix)
    ids = sorted(vocab)
    repo, revision = MODELS["qwen3-1.7b"]
    out.mkdir(parents=True, exist_ok=True)
    _pin(out / "recipe.json", {"repo": repo, "revision": revision, "prompt": PROMPT,
                               "codes": KINDS, "shard": SHARD, "batch": 64,
                               "vocab_hash": sha256(json.dumps(vocab, sort_keys=True))})
    done = out / "labels.json"
    if done.exists():
        return
    classify = classifier("qwen3-1.7b", PROMPT, KINDS)
    labels = {}
    for start in range(0, len(ids), SHARD):
        path = out / f"{start:07d}.json"
        if not path.exists():
            shard = {}
            for begin in range(start, min(start + SHARD, len(ids)), 64):
                batch = ids[begin:min(begin + 64, start + SHARD)]
                shard.update(zip(batch, classify([json.dumps(vocab[t]["term"], ensure_ascii=False)
                                                  for t in batch]), strict=True))
            write_json(path, shard)
            with (out / "build.log").open("a") as log:
                print(f"labeled={start + len(shard)} total={len(ids)}", file=log)
        labels.update(json.loads(path.read_text()))
    if set(labels) != set(ids):
        raise ValueError("vocabulary label coverage differs")
    write_json(done, labels)


def main():
    p = ArgumentParser()
    p.add_argument("source", choices=SOURCES)
    p.add_argument("--matrix-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sample", type=int)
    args = p.parse_args()
    matrix = args.matrix_root / SOURCES[args.source]
    if args.sample:
        sample(matrix, args.sample)
    else:
        label(matrix, args.out / args.source)


if __name__ == "__main__":
    main()

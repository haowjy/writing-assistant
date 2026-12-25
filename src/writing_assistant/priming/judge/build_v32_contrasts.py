"""Build the train-only data-v3.2 extension. No generation unless --backend tinker is explicit.

--dry-run emits generation requests on stdout. Return JSONL with passage_id, model_id
and text for each request via --passages-jsonl (repeatable, including retries). Use
only free generators and keep each premise on one model. --generate-only stops at
the append log for review; --assemble-only never contacts a provider.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from writing_assistant.append_log import append_jsonl_record, read_records
from writing_assistant.judges.constraint_gates import (
    check_craft_screening, normalize_passage_formatting, validate_length_sanity,
)
from writing_assistant.judges.fiction_taxonomy import (
    CWS_PSYCHOLOGY_CONTRAST_FAMILIES, CWS_STYLE_PROFILES, ELIAS_11_RE, STOCK_CAST_NAMES_RE,
)
from writing_assistant.judges.layer0_gate import check_layer0_veto
from writing_assistant.judges.pairwise.calibration import write_jsonl
from writing_assistant.judges.probe_premises import CONSTRAINT_PREMISES, PSYCHOLOGY_PREMISES, STYLE_PREMISES
from writing_assistant.judges.tinker_free import InklingClient, TINKER_FREE_MODEL_ID

from .build_deconfounded_prose import DEFAULT_HELDOUT_PROMPT_PATHS, classify_prose_bucket
from .corruptions import normalize_typography, strip_leading_headings
from .gates import _RESIDUE, _word_ngrams, check_source_residue
from .sources import DEFAULT_CP_ROOT, DEFAULT_DATA_ROOT, dialogue_stats, normalize_prompt, word_count
from .v32_premises import PREMISES

JUDGE_DIR = DEFAULT_CP_ROOT / "judge"
PROBE = DEFAULT_DATA_ROOT / "judge-audits/cws-style-probe-v1/passages/passages.jsonl"
FROZEN = ("val_pairs.jsonl", "calib_pairs.jsonl", "eval_challenges.jsonl")
CONSTRAINTS = {
    "pov": {"first_person": "First person, past tense.", "close_third": "Close third person, past tense."},
    "tense": {"past": "Close third person, past tense.", "present": "Close third person, present tense."},
    "dialogue_density": {"low": "Little or no dialogue.", "high": "Carry it mostly in dialogue."},
}
PRIOR = ("wry_comic", "dialogue_heavy_subtext")


@dataclass(frozen=True)
class Request:
    passage_id: str
    prompt: str
    validators: dict[str, str]


@dataclass
class Scene:
    group_id: str
    family: str
    premise: str
    requests: dict[str, Request]
    opponents: dict[str, str]

    @property
    def category(self) -> str:
        if self.family in CONSTRAINTS:
            return "constraint"
        return "style" if self.family == "style" else "psychology"

    def context(self, variant: str) -> str:
        if self.category == "psychology":
            return self.premise
        cue = (CWS_STYLE_PROFILES[variant]["instruction_cue"] if self.category == "style"
               else CONSTRAINTS[self.family][variant])
        return f"{self.premise}\n\n{cue}"


def build_scenes() -> list[Scene]:
    scenes = []
    for family, lines in PREMISES.items():
        for index, premise in enumerate(lines.splitlines()):
            if STOCK_CAST_NAMES_RE.search(premise) or ELIAS_11_RE.search(premise):
                raise ValueError(f"Stock premise: {premise}")
            group = f"v32__{family}__{index:02}"
            validators = {}
            opponents = {}
            if family in CONSTRAINTS:
                briefs = CONSTRAINTS[family]
                a, b = briefs
                opponents = {a: b, b: a}
                for variant in briefs:
                    validators[variant] = {family: variant}
                    if family == "pov":
                        validators[variant]["tense"] = "past"
                    if family == "tense":
                        validators[variant]["pov"] = "close_third"
            elif family == "style":
                briefs = {key: profile["generation_brief"] for key, profile in CWS_STYLE_PROFILES.items()}
                for i, key in enumerate(briefs):
                    # For each underrepresented winner: 9 against each prior, 4 against each other.
                    pool = [other for other in briefs if other != key]
                    if key not in PRIOR:
                        pool = pool * 4 + list(PRIOR) * 5
                    opponents[key] = pool[(index + i) % len(pool)]
            else:
                cues = CWS_PSYCHOLOGY_CONTRAST_FAMILIES[family]
                briefs = {side: cues[f"{side}_cue"] for side in ("grounded", "anti_pattern")}
                opponents = {"grounded": "anti_pattern"}

            requests = {
                key: Request(
                    f"{group}__{key}",
                    "Write a complete fiction scene. Return only plain prose, without a title or commentary. "
                    f'Use double quotes for speech.\n\n{premise}\n\n{brief}',
                    validators.get(key, {}),
                )
                for key, brief in briefs.items()
            }
            scenes.append(Scene(group, family, premise, requests, opponents))
    if len({normalize_prompt(scene.premise) for scene in scenes}) != 240:
        raise ValueError("Expected 240 distinct premises")
    return scenes


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        yield from _strings(list(value.values()))
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _rows(path: Path) -> Iterator[dict]:
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


class HeldOut:
    def __init__(self, paths: list[Path]):
        self.premises = set()
        self.grams = set()
        self.digests = {}
        for path in paths:
            self.digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            count = 0
            for row in _rows(path):
                for text in _strings(row):
                    self.add(text)
                count += 1
            if not count:
                raise ValueError(f"Empty held-out file: {path}")
        for bank in (CONSTRAINT_PREMISES, STYLE_PREMISES, *PSYCHOLOGY_PREMISES.values()):
            for item in bank:
                self.add(item["premise"])

    def add(self, text: str) -> None:
        self.premises.add(normalize_prompt(text))
        self.grams.update(_word_ngrams(text))

    def overlap(self, text: str) -> str | None:
        if normalize_prompt(text) in self.premises:
            return "held-out premise"
        if not self.grams.isdisjoint(_word_ngrams(text)):
            return "held-out 8-gram"
        return None


@dataclass(frozen=True)
class Candidate:
    text: str
    words: int


def screen(raw: str, request: Request, held: HeldOut) -> Candidate:
    text = strip_leading_headings(normalize_typography(normalize_passage_formatting(raw)))
    if not check_craft_screening(raw)["passed"]:
        raise ValueError("drafting_leak")
    veto = check_layer0_veto(text, prompt=request.prompt, check_craft=True, **request.validators)
    if not veto["passed"]:
        raise ValueError(", ".join(veto["reasons"]))
    if not validate_length_sanity(text)["ok"]:
        raise ValueError("short passage")
    if any(pattern.search(text) for pattern in _RESIDUE.values()):
        raise ValueError("source residue")
    if reason := held.overlap(text):
        raise ValueError(reason)
    return Candidate(text, word_count(text))


def pair_record(scene: Scene, winner: str, model: str, a: Candidate, b: Candidate) -> dict:
    loser = scene.opponents[winner]
    dr_a, dr_b = dialogue_stats(a.text)[0], dialogue_stats(b.text)[0]
    return {
        "pair_id": scene.requests[winner].passage_id, "group_id": scene.group_id,
        "kind": "prose", "bucket": classify_prose_bucket(dr_a, dr_b),
        "pillar": "v32_contrasts", "subsource": scene.family, "category": scene.category,
        "premise": scene.premise, "context": scene.context(winner),
        "chosen": a.text, "rejected": b.text, "chosen_words": a.words, "rejected_words": b.words,
        "chosen_dialogue_ratio": dr_a, "rejected_dialogue_ratio": dr_b, "delta_words": a.words - b.words,
        "chosen_source": "v32_generated", "rejected_source": "v32_generated",
        "chosen_model": model, "rejected_model": model, "chosen_variant": winner, "rejected_variant": loser,
    }


class Candidates:
    """Index valid attempts once; never mix models within a scene, even on retry."""

    def __init__(self, scenes: list[Scene], held: HeldOut):
        self.held = held
        self.requests = {r.passage_id: r for scene in scenes for r in scene.requests.values()}
        self.by_model = defaultdict(lambda: defaultdict(list))
        self.attempts = Counter()
        self.errors = {}

    def add(self, row: dict, *, cached: bool = False) -> None:
        pid, model = row["passage_id"], row["model_id"]
        request = self.requests[pid]
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"Missing model_id for {pid}")
        if row.get("prompt", request.prompt) != request.prompt or (cached and model != TINKER_FREE_MODEL_ID):
            raise ValueError(f"Incompatible request for {pid}")
        if cached:
            self.attempts[pid] += 1
        try:
            candidate = screen(row["text"], request, self.held)
        except ValueError as exc:
            self.errors[pid] = str(exc)
            print(f"{pid}: {exc}", file=sys.stderr)
            return
        self.errors.pop(pid, None)
        self.by_model[model][pid].append(candidate)

    def match(self, scene: Scene, *, generating: bool) -> tuple[list[dict], set[str]]:
        pending = set(scene.requests)
        for model, passages in self.by_model.items():
            variants = {key: passages.get(req.passage_id, []) for key, req in scene.requests.items()}
            pairs = []
            unmatched = set()
            for x, y in scene.opponents.items():
                # Both directions must use the same attempt, including equal-distance ties.
                left, right = sorted((x, y))
                options = (
                    (a, b) for a in variants[left] for b in variants[right]
                    if a.text != b.text and abs(math.log(a.words / b.words)) <= 0.25
                )
                best = min(options, key=lambda ab: abs(math.log(ab[0].words / ab[1].words)), default=None)
                if best is None:
                    if not variants[x] or not variants[y]:
                        unmatched.update(k for k in (x, y) if not variants[k])
                    else:
                        unmatched.update((x, y))
                else:
                    a, b = best if x == left else best[::-1]
                    pairs.append(pair_record(scene, x, model, a, b))
            if not unmatched:
                return pairs, set()
            if model == TINKER_FREE_MODEL_ID:
                pending = unmatched
        return [], pending if generating else set(scene.requests)


async def collect(scenes: list[Scene], candidates: Candidates, args: argparse.Namespace) -> list[dict]:
    cache = args.out_dir / "passages.jsonl"
    generate = args.backend == "tinker" and not args.assemble_only
    for path in args.passages_jsonl:
        for row in _rows(path):
            candidates.add(row)
    if cache.resolve() not in {p.resolve() for p in args.passages_jsonl}:
        for _, row in read_records(cache, repair=generate):
            candidates.add(row, cached=True)

    client = InklingClient(model_id=TINKER_FREE_MODEL_ID, effort=0.7) if generate else None
    initialized = False
    sem = asyncio.Semaphore(args.concurrency)

    async def generate_one(pid: str) -> None:
        request = candidates.requests[pid]
        async with sem:
            text = await client.sample_text([{"role": "user", "content": request.prompt}])
            record = {**asdict(request), "model_id": client.model_id, "text": text}
            append_jsonl_record(cache, record, sync=True)
            candidates.add(record, cached=True)

    while True:
        pairs, pending, failures = [], [], []
        for scene in scenes:
            rows, needed = candidates.match(scene, generating=generate)
            pairs.extend(rows)
            for key in sorted(needed):
                pid = scene.requests[key].passage_id
                if generate and candidates.attempts[pid] <= args.max_retries:
                    pending.append(pid)
                else:
                    failures.append(f"{pid}: {candidates.errors.get(pid, 'missing same-model length match')}")
        if not pending:
            if failures:
                raise ValueError("\n".join(failures))
            return pairs
        if not initialized:
            await client.initialize()
            initialized = True
        print(f"{len(pairs)} pairs ready; requesting {len(pending)} passages", file=sys.stderr)
        await asyncio.gather(*(generate_one(pid) for pid in pending))


def assemble(base: Path, out: Path, held: HeldOut, pairs: list[dict]) -> None:
    counts = Counter(pair["category"] for pair in pairs)
    if counts != {"constraint": 180, "style": 180, "psychology": 120}:
        raise ValueError(f"Wrong contrast budget: {counts}")
    residue = check_source_residue({"train": pairs})
    if not residue["passed"]:
        raise ValueError(residue["failures"])
    train = list(_rows(base / "train_pairs.jsonl"))
    if len(train) != 4728:
        raise ValueError(f"Expected 4728 base pairs, found {len(train)}")

    out.mkdir(parents=True, exist_ok=True)
    for name in FROZEN:
        data = (base / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != held.digests[name]:
            raise ValueError(f"Frozen split changed during generation: {name}")
        (out / name).write_bytes(data)
    write_jsonl(out / "v32_contrasts_only.jsonl", pairs)
    write_jsonl(out / "train_pairs.jsonl", train + pairs)
    manifest = {
        "base_dir": str(base), "train_pairs": len(train) + len(pairs), "contrasts": counts,
        "heldout_sha256": held.digests, "source_residue": residue,
        "models": Counter(row["chosen_model"] for row in pairs),
        "families": Counter(row["subsource"] for row in pairs),
    }
    examples = []
    for family in PREMISES:
        row = next(p for p in pairs if p["subsource"] == family)
        examples.append(
            f"### {family} ({row['pair_id']})\n\n{row['context']}\n\n"
            f"Chosen ({row['chosen_variant']}): {row['chosen'][:240]}…\n\n"
            f"Rejected ({row['rejected_variant']}): {row['rejected'][:240]}…"
        )
    (out / "README.md").write_text(
        "# data-v3.2-deconfounded\n\n"
        "Train: 4,728 v3.1 pairs plus 480 in v32_contrasts_only.jsonl. Train in both orders "
        "(960 additional examples). Val, calibration and challenges are unchanged; hashes in manifest.json.\n\n"
        "180 constraint pairs reverse the instruction on identical passages. Each of six styles wins "
        "30 times; four less favored styles each beat wry comic and dialogue-heavy nine times apiece. "
        "120 psychology pairs show only the premise to the judge. Spot-check both sides before training.\n\n"
        "Each contrast uses one generator, identical formatting cleanup and an absolute log word ratio "
        "at most 0.25. Layer 0, drafting, source residue and frozen premise/8-gram checks run before export.\n\n"
        + "\n\n".join(examples) + "\n"
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("external_jsonl", "tinker"), default="external_jsonl")
    parser.add_argument("--passages-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--base-dir", type=Path, default=JUDGE_DIR / "data-v3.1-deconfounded")
    parser.add_argument("--out-dir", type=Path, default=JUDGE_DIR / "data-v3.2-deconfounded")
    parser.add_argument("--prose-jsonl", type=Path, default=DEFAULT_HELDOUT_PROMPT_PATHS[0])
    parser.add_argument("--cowriter-jsonl", type=Path, default=DEFAULT_HELDOUT_PROMPT_PATHS[1])
    parser.add_argument("--probe-jsonl", type=Path, default=PROBE)
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--max-retries", type=int, default=6)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--assemble-only", action="store_true")
    modes.add_argument("--generate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.concurrency < 1 or args.max_retries < 0 or args.base_dir.resolve() == args.out_dir.resolve():
        parser.error("Use positive concurrency, nonnegative retries and a separate output directory")
    scenes = build_scenes()
    if args.dry_run:
        for scene in scenes:
            for request in scene.requests.values():
                print(json.dumps(asdict(request), ensure_ascii=False))
        return
    held = HeldOut([*(args.base_dir / name for name in FROZEN),
                    args.prose_jsonl, args.cowriter_jsonl, args.probe_jsonl])
    for scene in scenes:
        for text in (scene.premise, *map(scene.context, scene.opponents)):
            if reason := held.overlap(text):
                raise ValueError(f"{scene.group_id}: {reason}")
    pairs = asyncio.run(collect(scenes, Candidates(scenes, held), args))
    if not args.generate_only:
        assemble(args.base_dir, args.out_dir, held, pairs)


if __name__ == "__main__":
    main()

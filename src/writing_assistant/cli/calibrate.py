"""Run the offline world ladder, five-check ladder, or rebuild_kb probe."""

import argparse
import asyncio
import json
import logging
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from writing_assistant.cli import load_dotenv
from writing_assistant.episode import Episode
from writing_assistant.episode.segments import Store
from writing_assistant.episode.store import read_jsonl
from writing_assistant.run.calibration import CalibrationClient, save_json, save_labels
from writing_assistant.run.check_ladder import check_ladder
from writing_assistant.run.rebuild_probe import Excerpt, rebuild_probe
from writing_assistant.run.world_ladder import HumanWorld, WorldCase, human_agreement, human_pairs, world_ladder
from writing_assistant.suites.situations.world import DEFAULT_MIN_WORDS


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EpisodeRef(_Input):
    store: Path
    episode: str

    def load(self, directory: Path) -> Episode:
        with Store(directory / self.store, readonly=True) as store:
            episode = store.load(self.episode)
        # Library roots are saved as starts, not closed rollouts.
        if episode.suite == "root":
            episode = replace(episode, status="completed")
        return episode


class _World(_Input):
    world: EpisodeRef
    start_texts: tuple[str, ...]
    source_names: tuple[str, ...] = ()
    source_text: str = ""
    source_summary: str = ""
    min_words: int = DEFAULT_MIN_WORDS


class _Candidate(_Input):
    world: EpisodeRef
    start: str
    builder: str


class _WorldInputs(_Input):
    ladder: list[_World]
    human: list[_Candidate] = []


class _Rollout(_Input):
    rollout: EpisodeRef
    actor: str

    def load(self, directory: Path) -> tuple[Episode, str]:
        return self.rollout.load(directory), self.actor


class _CheckInputs(_Input):
    ladder: list[_Rollout]
    natural: list[_Rollout] = []


class _Excerpt(_Input):
    story: EpisodeRef
    base_kb: EpisodeRef
    dense_paraphrase: str | None = None


def _distinct(episodes: list[Episode]) -> None:
    if len({ep.ep_id for ep in episodes}) != len(episodes):
        raise ValueError("manifest repeats an episode ID")


async def _run(args: argparse.Namespace) -> dict:
    load_dotenv(Path(".env"))
    client = CalibrationClient(args.models, args.out)
    content = args.manifest.read_text(encoding="utf-8")
    directory = args.manifest.parent
    try:
        match args.command:
            case "world":
                inputs = _WorldInputs.model_validate_json(content)
                cases = [WorldCase(row.world.load(directory), **row.model_dump(exclude={"world"}))
                         for row in inputs.ladder]
                if len(cases) != 10:
                    raise ValueError("the world ladder needs ten starts")
                _distinct([case.world for case in cases])
                report = await world_ladder(client, maker=args.maker, auditor=args.auditor, task_maker=args.task_maker,
                                            preference=args.preference, cases=cases)
                save_json(args.out / "summary.json", report)
                return report["summary"]
            case "world-pairs":
                inputs = _WorldInputs.model_validate_json(content)
                candidates = [HumanWorld(row.start, row.builder, row.world.load(directory)) for row in inputs.human]
                rows = await human_pairs(client, args.task_maker, args.preference, candidates)
                save_labels(args.out / "opening-pairs.jsonl", rows)
                return {"pairs": len(rows), "unscored": sum(r.get("model") is None for r in rows)}
            case "checks":
                inputs = _CheckInputs.model_validate_json(content)
                ladder = [row.load(directory) for row in inputs.ladder]
                if len(ladder) != 10:
                    raise ValueError("the check ladder needs ten completed rollouts")
                _distinct([ep for ep, _ in ladder])
                report, quotes = await check_ladder(
                    client, args.maker, args.judge, ladder, [r.load(directory) for r in inputs.natural],
                )
                save_json(args.out / "summary.json", report)
                for check, rows in quotes.items():
                    save_labels(args.out / f"{check}.jsonl", rows)
                return report["summary"]
            case "rebuild-kb":
                inputs = TypeAdapter(list[_Excerpt]).validate_json(content)
                excerpts = []
                for row in inputs:
                    story, base = row.story.load(directory), row.base_kb.load(directory)
                    if story.split != base.split:
                        raise ValueError(f"{story.ep_id}: story and base KB must share a split")
                    if base.status != "completed":
                        raise ValueError(f"{base.ep_id}: the base KB rollout must be completed")
                    excerpts.append(Excerpt(story, base.files, row.dense_paraphrase))
                report = await rebuild_probe(client, args.reader, excerpts, builder=args.builder,
                                             matcher=args.matcher, max_ratio=args.max_ratio)
                save_json(args.out / "summary.json", report)
                return {key: value for key, value in report.items() if key != "excerpts"}
    finally:
        await client.aclose()
    raise AssertionError(args.command)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def runner(name: str, description: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=description)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--models", type=Path, default=Path("models.toml"))
        return p

    world = runner("world", "score damaged worlds and their originals")
    for role in ("maker", "auditor", "task-maker", "preference"):
        world.add_argument("--" + role, required=True, help="models.toml endpoint")
    human = runner("world-pairs", "score and export 49 human pairs and six repeats")
    for role in ("task-maker", "preference"):
        human.add_argument("--" + role, required=True, help="models.toml endpoint")
    agreement = sub.add_parser("world-agreement", help="apply world preference's human gate to labeled pairs")
    agreement.add_argument("--file", type=Path, required=True)
    checks = runner("checks", "score damaged rollout lines and export quote labels")
    for role in ("maker", "judge"):
        checks.add_argument("--" + role, required=True, help="models.toml endpoint")
    rebuild = runner("rebuild-kb", "score four KBs per excerpt")
    rebuild.add_argument("--reader", required=True, help="models.toml endpoint")
    rebuild.add_argument("--builder", help="generate missing question keys and dense paraphrases")
    rebuild.add_argument("--matcher", help="verify answer meaning (defaults to reader endpoint)")
    rebuild.add_argument("--max-ratio", required=True, type=float, help="KB word cap as a fraction of source words")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = human_agreement(read_jsonl(args.file)) if args.command == "world-agreement" else asyncio.run(_run(args))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""CLI for building worlds, proposing situations and growing a world."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path

from pydantic_ai.exceptions import UnexpectedModelBehavior

from writing_assistant.episode.library import Library
from writing_assistant.episode.store import append_jsonl
from writing_assistant.makers.batch_build import RESEARCH_LEVELS, build_worlds
from writing_assistant.makers.grow import grow
from writing_assistant.makers.propose import propose
from writing_assistant.makers.seed import SEED_SPLITS, seed_world
from writing_assistant.makers.taxonomy import MODES, Work, read_works
from writing_assistant.llm.client import AccountError
from writing_assistant.run.control import Settings, Unplayed
from writing_assistant.run.directory import services_for
from writing_assistant.suites.situations.world import DEPTHS


def add_parser(sub: argparse._SubParsersAction) -> None:
    s = sub.add_parser("seed-world", help="create a fictional world midway through its story")
    s.add_argument("name", metavar="NAME")
    s.add_argument("--endpoint", required=True, metavar="EP")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", choices=SEED_SPLITS, default="dev")
    s.add_argument("--tags", nargs="+", default=[])
    s.add_argument("--mode", choices=MODES, default="original",
                   help="original: fiction genre, trope and conflict with real-world texture; real-world: no genre")
    s.add_argument("--inspire", action="append", default=[], metavar="TITLE", help="a work to take inspiration from")
    s.add_argument("--inspire-file", type=Path, metavar="JSONL",
                   help='works ({"title", "synopsis", "tags"} per line); with --inspire, more than two are a pool '
                        "the seed draws one or two from")
    s.add_argument("--culture", metavar="NAME", help="draw the suggested names from this culture or language")
    s.add_argument("--world-premise", metavar="NAME", help="set the story inside this existing fictional world")
    s.add_argument("--synopsis", default="", help="the --world-premise world's synopsis")
    s.add_argument("--premise-tags", default="", metavar="A,B", help="the --world-premise world's tags")
    b = sub.add_parser("build-worlds", help="play idea starts into a library with a mix of models")
    b.add_argument("--count", required=True, type=int)
    b.add_argument("--endpoints", required=True, nargs="+", metavar="EP")
    b.add_argument("--split", choices=SEED_SPLITS, default="train")
    b.add_argument("--prefix", required=True, help="world names are PREFIX-000, PREFIX-001, …")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--concurrency", type=int, default=4, help="maximum worlds in flight")
    b.add_argument("--library", type=Path, help="default: WA_LIBRARY")
    b.add_argument("--models", type=Path, default=argparse.SUPPRESS)
    b.add_argument("--mode", choices=(*MODES, "mixed"), default="original",
                   help="mixed alternates original and real-world across passes")
    b.add_argument("--depth", choices=(*DEPTHS, "mixed"), default="mixed",
                   help="mixed balances rich and minimal starts across endpoints, modes and pool packs")
    b.add_argument("--research-level", choices=(*RESEARCH_LEVELS, "mixed"), default="mixed",
                   help="references fetched into the project before the build: none, light (2 pages), deep (3); "
                        "mixed is 20%% none, 30%% light, 50%% deep (none with --no-web-search)")
    b.add_argument("--rewrite-endpoints", nargs="+", metavar="ENDPOINT", default=[],
                   help="rotate author prompt rewrites across these chat endpoints")
    b.add_argument("--meld-best-of", type=int, default=1, metavar="N",
                   help="with --rewrite-endpoints, keep the lowest local MELD score of N rewrites (default: off)")
    b.add_argument("--nudge-endpoint", metavar="ENDPOINT",
                   help="judge each build turn as its author and write the follow-ups (default: --rewrite-endpoints)")
    b.add_argument("--max-nudges", type=int, default=3, metavar="N",
                   help="follow-ups after the first build turn; without a judge, one canned follow-up (default: 3)")
    b.add_argument("--embed-endpoint", metavar="ENDPOINT", help="reject author requests too similar to earlier starts")
    b.add_argument("--export-sft", type=Path, metavar="PATH",
                   help="export completed open-weight build traces that passed the gate")
    b.add_argument("--inspire-file", type=Path, metavar="JSONL", help="reference works in seed-world's JSONL format")
    b.add_argument("--skills", type=Path, action="append", default=[],
                   help="Markdown file or directory of Markdown files for the offline World Maker (repeatable)")
    b.add_argument("--skills-pool", type=Path, action="append", default=[], metavar="PATH",
                   help="workspace packs (a directory's Markdown files or subdirectories, or a file; repeatable): "
                        "world i adds pack i mod N to --skills, and the pack's author-hint line to its request")
    b.add_argument("--web-search", action=argparse.BooleanOptionalAction, default=True,
                   help="let the World Maker search and read public references (default: on)")
    b.add_argument("--propose", action="store_true", help="save Seed Card situations on each completed world")
    b.add_argument("--propose-endpoint", metavar="ENDPOINT",
                   help="Task Maker endpoint (implies --propose; default: World Maker endpoint)")
    b.add_argument("--propose-count", type=int, default=4, help="situations per completed world (default: 4)")
    b.add_argument("--propose-skills", type=Path, action="append", default=[],
                   help="Markdown file or directory for the Task Maker (repeatable)")
    b.add_argument("--export-jsonl", type=Path, help="replace this file with completed starts and saved proposals")
    b.add_argument("--notify-chat", metavar="CHAT_ID",
                   help="send Meridian notifications on failures, gate fails, and completion")
    p = sub.add_parser("propose", help="generate situations at a closed checkpoint")
    g = sub.add_parser("grow", help="play candidate continuations and follow the story across checkpoints")
    for parser in (p, g):
        parser.add_argument("--world", required=True, metavar="NAME")
        parser.add_argument("--at", required=True, metavar="EP_ID")
        parser.add_argument("--endpoint", required=True, metavar="EP")
        parser.add_argument("--seed", type=int, default=0)
    p.add_argument("--count", required=True, type=int)
    p.add_argument("--target-bucket", choices=("short", "long"),
                   help="bias which actions are rolled; the stored bucket is still estimated from the world and turns")
    p.add_argument("--skills", type=Path, action="append", default=[],
                   help="Markdown file or directory of Markdown files for the task maker (repeatable; optional resources/<action>.md)")
    p.add_argument("--out", type=Path, help="append task rows to this JSONL file instead of stdout")
    p.add_argument("--situate", action="store_true", help="also save each task to the world")
    g.add_argument("--task-maker-endpoint", metavar="EP", help="default: use the same endpoint for the Task Maker and cast")
    g.add_argument("--generations", required=True, type=int)
    g.add_argument("--candidates", type=int, default=2)
    g.add_argument("--situations-per-gen", type=int, default=0)
    g.add_argument("--out", required=True, type=Path, metavar="RUNS_DIR", help="reuse this directory and flags to resume")


async def cmd_makers(args: argparse.Namespace) -> int:
    lib = Library(getattr(args, "library", None))
    services = services_for(args.models, "none")
    try:
        references = []
        if args.cmd in {"seed-world", "build-worlds"} and args.inspire_file:
            try:
                references = read_works(args.inspire_file)
            except (OSError, ValueError) as exc:
                sys.exit(f"--inspire-file: {exc}")
        if args.cmd == "build-worlds":
            failures = await build_worlds(
                lib, services, args.endpoints, count=args.count, split=args.split, prefix=args.prefix,
                seed=args.seed, concurrency=args.concurrency, models=args.models, skills=args.skills, skills_pool=args.skills_pool,
                mode=args.mode, inspirations=references, depth=args.depth, research_level=args.research_level,
                rewrite_endpoints=args.rewrite_endpoints, embed_endpoint=args.embed_endpoint, export_sft=args.export_sft,
                meld_best_of=args.meld_best_of, nudge_endpoint=args.nudge_endpoint, max_nudges=args.max_nudges,
                web_search=args.web_search, propose_situations=args.propose, propose_endpoint=args.propose_endpoint,
                propose_count=args.propose_count, propose_skills=args.propose_skills, export_jsonl=args.export_jsonl,
                notify_chat=args.notify_chat,
            )
            return int(bool(failures))
        if args.cmd == "seed-world":
            works = [Work(title=t) for t in args.inspire] + references
            premise = Work(title=args.world_premise, synopsis=args.synopsis,
                           tags=[t for t in args.premise_tags.split(",") if t.strip()]) if args.world_premise else None
            ep = await seed_world(lib, args.name, services.llm, args.endpoint, seed=args.seed, split=args.split,
                                  tags=args.tags, mode=args.mode, inspirations=works, pre_existing=premise,
                                  culture=args.culture)
            print(f"{ep.ep_id} ({ep.split}): {', '.join(sorted(ep.files))}")
            print(f"Closed: {', '.join(ep.state['file_acl'])}")
        elif args.cmd == "grow":
            await grow(lib, args.world, args.at, services, Settings(args.endpoint, None, models=args.models, runs=args.out),
                       task_maker_endpoint=args.task_maker_endpoint, generations=args.generations, candidates=args.candidates,
                       situations_per_gen=args.situations_per_gen, seed=args.seed)
        else:
            rows = await propose(lib, args.world, args.at, services, args.endpoint, args.count,
                                 seed=args.seed, save=args.situate, target_bucket=args.target_bucket,
                                 skills=args.skills)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                append_jsonl(args.out, map(asdict, rows))
                print(f"{args.out}: wrote {len(rows)} situations", file=sys.stderr)
            else:
                for row in rows:
                    print(json.dumps(asdict(row), ensure_ascii=False))
    except (LookupError, ValueError, OSError, sqlite3.Error, AccountError, Unplayed, UnexpectedModelBehavior) as exc:
        sys.exit(f"{args.cmd}: {exc}")
    finally:
        await services.llm.aclose()
    return 0

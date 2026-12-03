"""CLI for proposing situations and growing a world."""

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
from writing_assistant.gm.grow import grow
from writing_assistant.gm.propose import KINDS, propose
from writing_assistant.gm.seed import SEED_SPLITS, seed_world
from writing_assistant.gm.taxonomy import MODES, Work, read_works
from writing_assistant.llm.client import AccountError
from writing_assistant.run.control import Settings, Unplayed
from writing_assistant.run.directory import services_for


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
    p = sub.add_parser("propose", help="generate situations at a closed checkpoint")
    g = sub.add_parser("grow", help="play candidate continuations and follow the story across checkpoints")
    for parser in (p, g):
        parser.add_argument("--world", required=True, metavar="NAME")
        parser.add_argument("--at", required=True, metavar="EP_ID")
        parser.add_argument("--endpoint", required=True, metavar="EP")
        parser.add_argument("--seed", type=int, default=0)
    p.add_argument("--count", required=True, type=int)
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--out", type=Path, help="append task rows to this JSONL file instead of stdout")
    p.add_argument("--situate", action="store_true", help="also save each task to the world")
    g.add_argument("--gm-endpoint", metavar="EP", help="default: use the same endpoint for the GM and cast")
    g.add_argument("--generations", required=True, type=int)
    g.add_argument("--candidates", type=int, default=2)
    g.add_argument("--situations-per-gen", type=int, default=0)
    g.add_argument("--out", required=True, type=Path, metavar="RUNS_DIR", help="reuse this directory and flags to resume")


async def cmd_gm(args: argparse.Namespace) -> int:
    lib = Library()
    services = services_for(args.models, "none")
    try:
        if args.cmd == "seed-world":
            works = [Work(title=t) for t in args.inspire]
            try:
                works += read_works(args.inspire_file) if args.inspire_file else []
            except (OSError, ValueError) as exc:
                sys.exit(f"--inspire-file: {exc}")
            premise = Work(title=args.world_premise, synopsis=args.synopsis,
                           tags=[t for t in args.premise_tags.split(",") if t.strip()]) if args.world_premise else None
            ep = await seed_world(lib, args.name, services.llm, args.endpoint, seed=args.seed, split=args.split,
                                  tags=args.tags, mode=args.mode, inspirations=works, pre_existing=premise,
                                  culture=args.culture)
            print(f"{ep.ep_id} ({ep.split}): {', '.join(sorted(ep.files))}")
            print(f"Closed: {', '.join(ep.state['file_acl'])}")
        elif args.cmd == "grow":
            await grow(lib, args.world, args.at, services, Settings(args.endpoint, None, models=args.models, runs=args.out),
                       gm_endpoint=args.gm_endpoint, generations=args.generations, candidates=args.candidates,
                       situations_per_gen=args.situations_per_gen, seed=args.seed)
        else:
            rows = await propose(lib, args.world, args.at, services, args.endpoint, args.count,
                                 kinds=args.kinds, seed=args.seed, save=args.situate)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                append_jsonl(args.out, map(asdict, rows))
                print(f"{args.out}: wrote {len(rows)} situations", file=sys.stderr)
            else:
                for row in rows:
                    print(json.dumps(asdict(row), ensure_ascii=False))
    except (LookupError, ValueError, sqlite3.Error, AccountError, Unplayed, UnexpectedModelBehavior) as exc:
        sys.exit(f"{args.cmd}: {exc}")
    finally:
        await services.llm.aclose()
    return 0

"""`wa-bench cp-manifest`: the creative-priming split manifest (`priming/manifest.py`).

    cp-manifest build [--name N] [--parent P]  import, dedup, assign (preserving P's splits; default: highest m<N>); write CP/manifest/N once, then the surfaces
    cp-manifest check [--name N]               rebuild N beside itself with its recorded parent and compare bytes
    cp-manifest surfaces [--name N]            rewrite CP/surface/{loop,audit} (after new tag shards)
"""

from __future__ import annotations

import argparse
import json


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("cp-manifest", help="creative-priming split manifest: build, check, surfaces")
    cmd = p.add_subparsers(dest="cp_cmd", required=True)
    b = cmd.add_parser("build")
    b.add_argument("--name", default=None)
    b.add_argument("--parent", default="latest",
                   help="parent manifest whose splits are preserved (default: highest m<N>; 'none' for a fresh root)")
    for name in ("check", "surfaces"):
        c = cmd.add_parser(name)
        c.add_argument("--name", default=None)


def cmd_cp_manifest(args: argparse.Namespace) -> int:
    from writing_assistant.priming import manifest

    name = args.name or manifest.NAME
    if args.cp_cmd == "build":
        manifest.build(name, parent=args.parent)
        manifest.surfaces(name)
    elif args.cp_cmd == "check":
        differ = manifest.check(name)
        print(json.dumps({"manifest": name, "identical": not differ, "differ": differ}))
        return 1 if differ else 0
    else:
        manifest.surfaces(name)
    return 0

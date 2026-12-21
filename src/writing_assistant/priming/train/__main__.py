"""`python -m writing_assistant.priming.train --config run.json [key=value ...]`: one training run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m writing_assistant.priming.train")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("overrides", nargs="*", help="key=value, JSON values (e.g. max_steps=20)")
    a = ap.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    for kv in a.overrides:
        k, _, v = kv.partition("=")
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    # Unsloth must be imported before transformers and trl to patch them.
    import unsloth  # noqa: F401

    from writing_assistant.priming.train.scaffold import Run, train

    print(json.dumps(train(Run.model_validate(cfg))), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

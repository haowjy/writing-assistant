"""Pinned MIT asset manager for StoryScope and ConStory-Bench.

Downloads and verifies exact pinned commits under a local cache directory
(default: `/data/jimyao/research/writing-assistant/eval-assets/`):
- `jenna-russell/storyscope` @ `b82d93534ab25dbf20dfe902c21e77d0b0602ca1` (MIT)
- `Picrew/ConStory-Bench` @ `3f4195adda94d977ad9bd56f58ec51eaf1a1cd93` (MIT)

Usage:
    python -m writing_assistant.evals.longform_structural.assets --ensure
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_ASSETS_ROOT = Path("/data/jimyao/research/writing-assistant/eval-assets")

STORYSCOPE_REPO = "https://github.com/jenna-russell/storyscope.git"
STORYSCOPE_COMMIT = "b82d93534ab25dbf20dfe902c21e77d0b0602ca1"

CONSTORY_REPO = "https://github.com/Picrew/ConStory-Bench.git"
CONSTORY_COMMIT = "3f4195adda94d977ad9bd56f58ec51eaf1a1cd93"


@dataclass(frozen=True)
class StoryScopeAssets:
    root: Path
    taxonomy_path: Path
    binary_narrative_model_path: Path
    prompts_dir: Path
    features_parquet_path: Path


@dataclass(frozen=True)
class ConStoryAssets:
    root: Path
    prompts_dir: Path


def _ensure_git_checkout(repo_url: str, dest: Path, commit: str, *, download: bool = True) -> None:
    if not (dest / ".git").exists():
        if not download:
            raise FileNotFoundError(
                f"Missing {dest}; run python -m writing_assistant.evals.longform_structural.assets --ensure"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", repo_url, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", commit], check=True)
    git = ["git", "-C", str(dest)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise ValueError(f"Expected {repo_url} at {commit} in {dest}; use a fresh --assets-dir")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "data", "prompts"], check=True)


def resolve_storyscope_assets(
    assets_root: str | Path = DEFAULT_ASSETS_ROOT,
    *,
    download_if_missing: bool = False,
) -> StoryScopeAssets:
    """Resolve local StoryScope asset paths (optionally cloning pinned commit)."""
    root = Path(assets_root) / "storyscope"
    _ensure_git_checkout(STORYSCOPE_REPO, root, STORYSCOPE_COMMIT, download=download_if_missing)

    assets = StoryScopeAssets(
        root=root,
        taxonomy_path=root / "data" / "taxonomy.json",
        binary_narrative_model_path=root / "data" / "models" / "binary_narrative.json",
        prompts_dir=root / "storyscope" / "prompts",
        features_parquet_path=root / "data" / "storyscope_features.parquet",
    )
    for req in (assets.taxonomy_path, assets.binary_narrative_model_path):
        if not req.exists():
            raise FileNotFoundError(
                f"Missing StoryScope asset {req}. Run "
                "`python -m writing_assistant.evals.longform_structural.assets --ensure` first."
            )
    return assets


def resolve_constory_assets(
    assets_root: str | Path = DEFAULT_ASSETS_ROOT,
    *,
    download_if_missing: bool = False,
) -> ConStoryAssets:
    """Resolve local ConStory-Bench asset paths (optionally cloning pinned commit)."""
    root = Path(assets_root) / "constory-bench"
    _ensure_git_checkout(CONSTORY_REPO, root, CONSTORY_COMMIT, download=download_if_missing)

    assets = ConStoryAssets(
        root=root,
        prompts_dir=root / "prompts",
    )
    if not assets.prompts_dir.exists():
        raise FileNotFoundError(
            f"Missing ConStory-Bench prompts at {assets.prompts_dir}. Run "
            "`python -m writing_assistant.evals.longform_structural.assets --ensure` first."
        )
    return assets


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify pinned MIT StoryScope and ConStory-Bench assets."
    )
    parser.add_argument(
        "--assets-dir",
        default=str(DEFAULT_ASSETS_ROOT),
        help=f"Local asset cache directory (default: {DEFAULT_ASSETS_ROOT})",
    )
    parser.add_argument(
        "--ensure",
        action="store_true",
        help="Clone and checkout pinned commits if missing",
    )
    args = parser.parse_args(argv)

    ss = resolve_storyscope_assets(args.assets_dir, download_if_missing=args.ensure)
    cs = resolve_constory_assets(args.assets_dir, download_if_missing=args.ensure)
    print(f"StoryScope OK ({STORYSCOPE_COMMIT[:7]}): {ss.root}")
    print(f"  taxonomy: {ss.taxonomy_path}")
    print(f"  xgboost:  {ss.binary_narrative_model_path}")
    print(f"ConStory-Bench OK ({CONSTORY_COMMIT[:7]}): {cs.root}")
    print(f"  prompts:  {cs.prompts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

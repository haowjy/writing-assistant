from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

from ..contract import CP, DATA, Receipt
from .fiction import ao3, scoped_goodreads, tvtropes
from .matrix import LEGACY_MATRIX_ROOT, file_stamp, importer, log, publish

FICTION = {
    "ao3": ("archive-dl/ao3/20210226-stats.zip",
            "https://media.archiveofourown.org/ao3/stats/2021/02/26/20210226-stats.zip",
            "2021-02-26", "No explicit licence recorded", "Organization for Transformative Works"),
    "goodreads": ("archive-dl/goodreads/goodreads_books.json.gz",
                  "https://mengtingwan.github.io/data/goodreads.html",
                  "UCSD Book Graph 2017", "Academic use only; no redistribution", "Mengting Wan and Julian McAuley"),
    "tvtropes": ("archive-dl/tvtropes/tvtropes.tar.gz",
                 "https://huggingface.co/datasets/charsiu/tvtropes",
                 "December 2023 crawl", "Underlying TV Tropes content CC BY-NC-SA 3.0",
                 "TV Tropes contributors; charsiu/tvtropes archive"),
}


def build_fiction(source):
    archive, url, revision, licence, attribution = FICTION[source]
    path = DATA / archive
    out = CP / "tags-v2" / source
    out.mkdir(parents=True, exist_ok=True)
    files = {path.name: file_stamp(path)}
    labels = {}
    train_group_support = None
    if source == "ao3":
        rows = ao3(path, files[path.name]["sha256"], labels)
    elif source == "goodreads":
        train_group_support = {}
        rows = scoped_goodreads(path, out, train_group_support)
    else:
        vocab_file = DATA / "taxonomy/tvtropes/tvtropes_pages.csv"
        files[vocab_file.name] = file_stamp(vocab_file)
        rows = tvtropes(path, vocab_file, labels, out)
    schema_version = {"ao3": "3", "tvtropes": "4", "goodreads": "5"}[source]
    notes = (
        "Local Track 2 tag-set fitting/evaluation (v2 regrouped; rebuilt in place after p24060 "
        "to accept comma-less '(Series #N)' titles and keep works attached to canonical authors "
        "while dropping >=3-author series from cross-author linking); no underlying text retained."
        if source == "goodreads" else
        "Local Track 2 tag-set fitting/evaluation (v2 regrouped); no underlying text retained."
    )
    receipt = Receipt(source=source, url=url, revision=revision, licence=licence, attribution=attribution,
                      fetched_at=datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
                      files=files, importer=importer(), private=True, schema_version=schema_version,
                      purpose={"local": True, "eval": True, "train": True, "release": False},
                      notes=notes)
    publish(out, receipt, rows, labels, train_group_support)
    if source == "ao3":
        from .dates import ao3_dates
        ao3_dates(path, out, files[path.name])
    if source == "tvtropes":
        (out / "checkpoints/trope-rows.jsonl.gz").unlink(missing_ok=True)
    if source == "goodreads":
        (out / "checkpoints/goodreads-candidates.jsonl.gz").unlink(missing_ok=True)


def main():
    parser = ArgumentParser()
    parser.add_argument("command", choices=("build", "baseline"))
    parser.add_argument("source", choices=(*FICTION, "games", "wikidata", "ifdb", "steam", "bgg"))
    parser.add_argument("--matrix-root", type=Path, help="matrix input version for baseline (default: original tags)")
    args = parser.parse_args()
    if args.command != "baseline" and args.matrix_root is not None:
        parser.error("--matrix-root applies only to baseline")
    try:
        if args.command == "baseline":
            from .baseline import baseline
            baseline(args.source, matrix_root=args.matrix_root or LEGACY_MATRIX_ROOT)
        elif args.source in FICTION:
            build_fiction(args.source)
        else:
            from .games import build_games
            build_games(args.source)
    except Exception as error:
        root = (args.matrix_root or LEGACY_MATRIX_ROOT) if args.command == "baseline" else CP / "tags-v2"
        target = root / (args.source if args.source in FICTION else "games")
        target.mkdir(parents=True, exist_ok=True)
        log(target, status="error", source=args.source, error=str(error))
        raise


if __name__ == "__main__":
    main()

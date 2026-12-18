from argparse import ArgumentParser
from datetime import UTC, datetime

from ..contract import CP, DATA, Receipt
from .fiction import ao3, goodreads, tvtropes
from .matrix import file_stamp, importer, log, publish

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
    out = CP / "tags" / source
    out.mkdir(parents=True, exist_ok=True)
    files = {path.name: file_stamp(path)}
    labels = {}
    if source == "ao3":
        rows = ao3(path, files[path.name]["sha256"], labels)
    elif source == "goodreads":
        rows = goodreads(path)
    else:
        vocab_file = DATA / "taxonomy/tvtropes/tvtropes_pages.csv"
        files[vocab_file.name] = file_stamp(vocab_file)
        rows = tvtropes(path, vocab_file, labels, out)
    receipt = Receipt(source=source, url=url, revision=revision, licence=licence, attribution=attribution,
                      fetched_at=datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
                      files=files, importer=importer(), private=True, schema_version="3" if source == "tvtropes" else "2",
                      purpose={"local": True, "eval": True, "train": True, "release": False},
                      notes="Local Track 2 tag-set fitting/evaluation only; no underlying text retained.")
    publish(out, receipt, rows, labels)
    if source == "tvtropes":
        (out / "checkpoints/trope-rows.jsonl.gz").unlink(missing_ok=True)


def main():
    parser = ArgumentParser()
    parser.add_argument("command", choices=("build", "baseline"))
    parser.add_argument("source", choices=(*FICTION, "games", "wikidata", "ifdb", "steam", "bgg"))
    args = parser.parse_args()
    try:
        if args.command == "baseline":
            from .baseline import baseline
            baseline(args.source)
        elif args.source in FICTION:
            build_fiction(args.source)
        else:
            from .games import build_games
            build_games(args.source)
    except Exception as error:
        target = CP / "tags" / (args.source if args.source in FICTION else "games")
        target.mkdir(parents=True, exist_ok=True)
        log(target, status="error", source=args.source, error=str(error))
        raise


if __name__ == "__main__":
    main()

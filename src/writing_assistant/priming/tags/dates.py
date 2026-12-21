import fcntl
import gzip
from itertools import islice
import json
from zipfile import ZipFile

from ..contract import TAG_EDGES
from .fiction import zip_csv
from .matrix import log, write_json


def ao3_dates(path, out, archive_stamp):
    source_receipt = json.loads((out / "receipt.json").read_text())
    if source_receipt["files"][path.name] != archive_stamp:
        raise ValueError("AO3 date sidecar must use the matrix's original dump")
    done = out / "dates.json"
    if done.exists():
        return
    with (out / "dates.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if done.exists():
            return
        for split in TAG_EDGES:
            (out / split / "dates").mkdir(exist_ok=True)
        first = 1
        with ZipFile(path) as archive, zip_csv(archive, "works-20210226.csv") as rows:
            for shard in sorted((out / "checkpoints").glob("*.json")):
                counts = json.loads(shard.read_text())["counts"]
                dates = [row["creation date"] for row in islice(rows, counts["input"])]
                for split in TAG_EDGES:
                    target = out / split / "dates" / (shard.stem + ".jsonl.gz")
                    if target.exists():
                        continue
                    matrix = out / split / target.name
                    tmp = target.with_suffix(".tmp")
                    with (gzip.open(matrix, "rt", encoding="utf-8") as records,
                          gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as sidecar):
                        for line in records:
                            work = json.loads(line)["work"]
                            index = int(work.rsplit(":", 1)[-1]) - first
                            if not 0 <= index < len(dates):
                                raise ValueError(f"AO3 ordinal outside its source shard: {work}")
                            sidecar.write(json.dumps({"work": work, "creation_date": dates[index]},
                                                     separators=(",", ":")) + "\n")
                    tmp.replace(target)
                first += len(dates)
        if first - 1 != source_receipt["counts"]["input"]:
            raise ValueError("AO3 date scan did not reach the expected row count")
        totals = {s: source_receipt["counts"][s] for s in TAG_EDGES}
        write_json(done, {"source_sha256": archive_stamp["sha256"], "counts": totals})
        log(out, status="dates_finished", **totals)

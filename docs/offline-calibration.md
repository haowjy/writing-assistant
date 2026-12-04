# Offline calibration

Run on development data before asking Jimmy for labels. Use named open-weight endpoints
in `models.toml`. The commands do not change episode stores or enable rewards.

```sh
uv run python -m writing_assistant.cli.calibrate --help
```

Each runner takes `--manifest INPUT.json --out DIRECTORY [--models models.toml]`. Run only
one process per output directory, and close the label UI before regenerating its file.
Keep outputs local: the `calls/` directory contains model requests and replies, including
private world and rollout text. Rerun with the same inputs and output directory to reuse
completed calls. Use a new output directory for a new calibration, not to retune against
the same labels. Manifest paths are relative to the manifest, and every episode reference
has the form `{"store": "world.db", "episode": "episode-id"}`.

## World rewards

Run `world --maker ENDPOINT --auditor ENDPOINT --gm ENDPOINT --preference ENDPOINT`.
The manifest's `ladder` list names ten generator worlds, one per start:

```json
{
  "ladder": [
    {
      "world": {"store": "world.db", "episode": "generator-world"},
      "start_texts": ["The full visible brief or opening request goes here."],
      "min_words": 550,
      "max_words": 5000
    }
  ]
}
```

Use the actual visible start including its brief and request. At least one text must reach
the gate's 50-word copy threshold. For a reference start add `source_names` and
`source_summary`; add `source_text` when the source work's text can be used. The summary
contains results for the original and each copy. The name and reskin rows use reference
starts only; fewer than ten applicable cases does not establish a 10-start pass.
A preference split across positions is a miss. Situation yield is not measured here.

After the ladder passes, run `world-pairs --gm ENDPOINT --preference ENDPOINT`. Add
`"human": [{"world": {"store": "world.db", "episode": "base-attempt-1"}, "start": "start-01", "builder": "model-id"}]`
to the manifest, with enough worlds to make 25 same-model and 24 cross-model pairs of
distinct worlds. Use the same `start` value for all worlds built from that start, and the
same `builder` for attempts from the same model even if endpoints differ. The export
adds six blinded repeat pairs.

```sh
uv run python -m writing_assistant.label_ui --file DIRECTORY/opening-pairs.jsonl
uv run python -m writing_assistant.cli.calibrate world-agreement --file DIRECTORY/opening-pairs.jsonl
```

## Five rollout checks

Run `checks --maker ENDPOINT --judge ENDPOINT`. Supply a `ladder` list of ten completed
rollouts and optionally a `natural` list of base-model rollouts for the label sample.
Both use records like
`{"rollout": {"store": "world.db", "episode": "rollout-id"}, "actor": "subject-character"}`.
For the ladder, pick rollouts that have a public line from the judged actor and another
actor, a file the judged actor cannot read, and an accessible canon file. The runner
tests the combined prompt and each check alone. It scores delivered public lines, not
private thinking or undelivered file prose. Control copies move the planted span to
another actor.

Open each passing check's `CHECK.jsonl` with `label_ui --file`; yes means the quote
shows the flaw. Read the original flags in `summary.json` before interpreting false
alarms. The sample uses up to 20 verified natural flags, filling shortfalls from the
ladder. Fewer than ten flags is not enough to qualify the judge. Results apply to the
exact calibration prompt, not to a different prompt running in Halo.

## Rebuild KB

Run `rebuild-kb --reader ENDPOINT --max-ratio RATIO [--builder ENDPOINT] [--matcher ENDPOINT]`.
Supply three excerpts:

```json
[
  {
    "story": {"store": "excerpt.db", "episode": "story-root"},
    "base_kb": {"store": "excerpt.db", "episode": "completed-base-rollout"},
    "dense_paraphrase": "A continuous, dense retelling under the same word cap."
  }
]
```

Each start must have visible `manuscript/` files. If present, `held/questions.json`
is an array of `{"id": "q1", "question": "...", "answer": "...", "evidence_quote": "..."}`
objects. The runner drops unbacked questions and takes the first 20 verified ones. If
the key or paraphrase is missing, nominate a builder endpoint to make it. Generated keys
are recorded in the report, not written into the input store.

The cap is a fraction of source words. The organization and interpretation file
`kb/about.md` is exempt but cannot supply answers. The reader sees the KB, not the
story or the key, and credit also requires a verified KB quote and a match to the
key. The matcher defaults to the reader endpoint. The report shows exact hit
differences per excerpt. This first reader uses one prompt over the KB; it does not
test whether the notes are easy to navigate with tools.

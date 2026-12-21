# Writing prompts v2

Two suites, kept in separate files so that a prose score never includes a notes task.

- **`prose.jsonl`**: 48 single-turn fiction prompts, written by `build_prose.py`. Edit the rows there and
  rerun it. Each of 8 genres has one prompt in each of 6 tones, 3 first-person, 2 close-third and
  1 omniscient, 4 past and 2 present, and an even split of low, mid and high dialogue.
  Lengths: 24 scenes (500–1,500 words), 16 short stories (3,000–5,000), 8 novel excerpts
  (1,500–2,500; opening, middle or ending). No prompt asks for more than 5,000 words.
- **Co-writer suite**: 33 tasks over existing story projects, built from `eval_dev41.jsonl` by
  `build_cowriter.py` and stored outside the repo at
  `/data/jimyao/research/writing-assistant/prompts-v2/cowriter.jsonl`. `task_type` says what each
  one produces: `prose` 13, `notes` 9, `roleplay` 7, `advice` 4. Score `prose` rows apart from the rest.

Scores on the co-writer suite are not comparable with scores on `eval_dev41`: 8 tasks are gone, and
7 have reworded follow-ups.

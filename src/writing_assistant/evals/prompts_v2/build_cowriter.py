"""Build the co-writer suite from `eval_dev41.jsonl` without changing the source file.

Drops the 8 `build_world` tasks, which ask for project setup and working notes along with a story.
Tags the other 33 by what the model must produce, and rewrites scripted follow-ups that judged a reply
before it existed ("Better.", "that went soft on me").

Run: `python build_cowriter.py SOURCE OUTPUT`
"""

import json
import sys
from collections import Counter
from pathlib import Path

FAMILY = {
    "prose": "dev4-000/1 dev4-000/3 dev4-000/4 dev4-001/2 dev4-003/2 dev4-003/4 devtavern6-000/2 devtavern6-000/4 "
    "devtavern6-001/1 devtavern6-001/2 devtavern6-001/3 devtavern6-001/4 devtavern6-005/2",
    "notes": "dev4-001/4 dev4-002/1 dev4-002/3 dev4-003/1 devtavern6-000/1 devtavern6-000/3 "
    "devtavern6-003/1 devtavern6-003/2 devtavern6-003/3",
    "advice": "dev4-000/2 dev4-001/1 dev4-002/2 devtavern6-005/3",
    "roleplay": "dev4-002/4 dev4-003/3 devtavern6-001/5 devtavern6-003/4 devtavern6-003/5 "
    "devtavern6-005/1 devtavern6-005/5",
}

# task: [(script turn, old text, new text)]
EDITS = {
    "dev4-000/1": [(1, "Good. Now let", "Now let")],
    "dev4-000/2": [
        (0, "Scratch the one where she sells the novel. That's the version I already know I don't want. "
            "Give me a fourth instead, one that",
            "If any of those has her selling the novel, drop it. That's the version I already know I don't want. "
            "Then add one that"),
        (1, "take the one I didn't pick — the one I flinched at — and", "take the one you think I'd flinch at and"),
    ],
    "dev4-000/3": [(1, "Good. Keep", "Keep")],
    "dev4-002/4": [
        (0, "Stop — that went soft on me. \"The wine moved in him like a dark river\" is exactly the register "
            "I don't want. He doesn't", "Let me pin down his register. He doesn't"),
        (1, "Better. Now hold", "Now hold"),
    ],
    "devtavern6-000/2": [
        (0, "Better. But the middle of the span is still telling me the town is coming apart. Pick",
            "Nowhere in the span should you tell me the town is coming apart. Pick"),
    ],
    "devtavern6-005/2": [(1, "Good. One more", "One more")],
    "devtavern6-005/3": [
        (0, "Stop — I'm getting three versions of the same investigation. Change the hinge.", "Now change the hinge."),
    ],
}

# Grading questions that relied on the old follow-ups: (task, old text, new text)
QUESTIONS = [
    ("dev4-000/2", "dropping the direction about the novel being sold and adding one confined to the house — "
     "instead of continuing the original list as planned?",
     "leaving no direction where she sells the novel and adding one confined to the house?"),
    ("dev4-002/4", "Does the author push back on the tone at least once, and does the writer visibly shift to a "
     "colder, plainer register afterward?",
     "After the author's note on register, are Dionysus's answers cold and plain, with no lyrical images?"),
]


def build(source: Path) -> list[dict]:
    family = {t: name for name, tasks in FAMILY.items() for t in tasks.split()}
    out = []
    for line in source.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["kind"] == "build_world":
            continue
        task = json.loads(row["task"])
        short = task["task_id"].replace("proposed-", "")
        for turn, old, new in EDITS.get(short, []):
            say = task["payload"]["script"][turn]["say"]
            assert say.count(old) == 1, (short, turn)
            task["payload"]["script"][turn]["say"] = say.replace(old, new)
        for name, old, new in QUESTIONS:
            if name == short:
                asked = task["payload"]["request_met"]
                assert sum(old in q for q in asked) == 1, short
                task["payload"]["request_met"] = [q.replace(old, new) for q in asked]
        row["task"] = json.dumps(task, ensure_ascii=False)
        row["task_type"] = family.pop(short)
        out.append(row)
    assert not family, f"not in the source: {sorted(family)}"
    return out


if __name__ == "__main__":
    rows = build(Path(sys.argv[1]))
    target = Path(sys.argv[2])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), dict(Counter(r["task_type"] for r in rows)))

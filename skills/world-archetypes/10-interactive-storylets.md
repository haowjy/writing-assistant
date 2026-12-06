<!-- author-hint: It's interactive fiction: branching scenes with choices, and some state to track so later scenes react. -->
# Workspace: interactive fiction

The file is the branching. Scenes carry choices and the state they change; there is no
single chapter order.

```
state-model.md                # every variable or quality: what it means, its range
storylets.tsv                 # id | requires | changes | where it can appear
scenes/
  arrival.ink                 # knots, choices, diverts
  the-bargain.ink
  fallout.ink
endings.md                    # which states lead to which endings
```

## Habits

- Write in Ink: `=== knot_name ===` for a scene, `* [choice text]` for a choice (`+` for
  sticky), `-> knot` to divert, `~ trust += 1` to change state, `{trust > 2: ...}` to gate.
  ChoiceScript (`*choice`, `#option`, `*set`, `*goto`) is fine instead if the author prefers.
- Every variable in the scenes is listed in `state-model.md`, and every row of
  `storylets.tsv` says what must be true for it to appear.
- Choices should change something a later scene reads, not only the next line.
- Prose inside a knot is real prose: the reader sees it.

## What a start looks like

One scene written in full with several choices and the state they set, two shorter scenes
that read that state, the state model, a storylet table for planned scenes, and a note on
how the endings split.

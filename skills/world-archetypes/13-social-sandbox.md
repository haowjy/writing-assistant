<!-- author-hint: I'm building an ensemble social sandbox: connected places where people cross paths or overhear each other, each character's daily routine and private beliefs, an asymmetric relationship sheet, hidden triggers, and an opening scene where those beliefs collide. -->
# Workspace: ensemble social sandbox

A living cast in shared spaces. Drama comes from routines colliding and characters acting
on different beliefs, not from an omniscient summary.

```
map/
  places.md                   # connected rooms or districts, who has access, who can overhear whom
cast/
  <name>.md                   # daily routine, public mask, private belief & blind spots, what breaks their loop
relations.tsv                 # from | to | public_stance | private_belief | live_friction
triggers.md                   # hidden clocks or overseer conditions: what fires if X learns Y or nobody acts
scenes/
  day-01-<event>.md           # the opening collision scene in full prose (500+ words)
```

## Habits

- Keep `relations.tsv` directed and asymmetric: A trusting B while B suspects A is two
  rows, never one mutual label.
- Each character file separates what they *believe* is true from what actually happened, so
  misunderstandings and leaks stay concrete.
- `map/places.md` notes sightlines, doors, and bottlenecks where rumors travel or characters
  cross paths by routine.
- `triggers.md` holds concrete state changes and off-screen consequences, not vague tone
  notes.

## What a start looks like

A connected place map, three to five cast files with routines and blind spots, an asymmetric
`relations.tsv`, a short `triggers.md` of hidden escalation rules, and a full opening scene
(`scenes/day-01-<event>.md`, 500 words or more) where at least two characters act on
conflicting beliefs.

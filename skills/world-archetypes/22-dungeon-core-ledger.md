<!-- author-hint: It's a dungeon-core story: the dungeon is the narrator, it earns and spends mana by the rules, it builds floors and monsters, adventurers and the nearby town have their own plans, and I want the first chapter written out. -->
# Workspace: dungeon core ledger

A dungeon-core serial where the narrator is the dungeon. Growth is an economy, and the
people who walk in are not just loot.

```
core/
  rules.md                    # how mana is earned and spent, what the core can and cannot build, how it dies
  ledger.md                   # mana in and out by day, with what each line bought
floors/
  floor-<nn>.md               # layout, traps, monsters, what the floor is for
monsters.tsv                  # creature | cost | upkeep | behaviour | weakness
surface/
  <town-or-guild>.md          # who lives above, what they need from the dungeon, who wants it destroyed
chapters/
  ch-001-<title>.md           # chapter one, in prose, from the core's point of view
```

## Habits

- Every build is paid for in the ledger, and the ledger balances with the chapters.
- The core does not know what the surface says about it; it learns from who walks in.
- Adventurers have names, reasons and families; killing one changes the town's plans.
- A rule in `core/rules.md` limits the core in a way the story will test.
- The dungeon, the town, its guilds and its creatures are invented here, not borrowed from published serials.

## What a start looks like

The core's rules, a ledger, one or two floors, a monster sheet, two surface files with
conflicting plans for the dungeon, and chapter one in full, 500 words or more, where the
core has to spend mana it can't spare.

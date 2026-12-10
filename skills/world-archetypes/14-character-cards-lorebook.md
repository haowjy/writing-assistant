<!-- author-hint: I'm setting this up the way I'd run it in SillyTavern: a character card for each main character with a first message and example dialogue, my own persona, a lorebook of small keyword-triggered entries, a short author's note, and the start of the chat written out. -->
# Workspace: character cards and lorebook

A roleplay set up as cards and a lorebook. What is always true of a character lives on the
card; what a scene only sometimes needs lives in a keyed entry.

```
cards/
  <char>.md                   # description, personality, scenario, first message, example dialogue
persona.md                    # who {{user}} plays: look, history, what others assume about them
lorebook/
  <entry>.md                  # a keys: line of trigger words, then one fact block
authors-note.md               # a few lines of standing direction: tone, pacing, what to avoid
chat/
  001-<where-it-starts>.md    # the opening exchange, written out
```

## Habits

- Cards stay lean. Backstory a scene rarely needs moves to a lorebook entry with its keys.
- Each lorebook entry covers one place, faction, object or secret, in under 150 words. A
  secret's entry names who knows it.
- Example dialogue is the character talking, in their own words, not a summary of their voice.
- The first message drops {{user}} into a situation with a choice in it, not a greeting.
- The author's note stays short: it is sent every turn, so it carries only what every turn needs.
- The chat file is prose: the persona goes by their name or "you", never `{{user}}`, and
  speech sits inside paragraphs, not on `**Name:**` lines.

## What a start looks like

Two or three cards with first messages and example dialogue, a persona, six to ten lorebook
entries (places, factions, at least one secret), a short author's note, and the opening of
the chat in full prose, 500 words or more, where a card character and the persona both act.

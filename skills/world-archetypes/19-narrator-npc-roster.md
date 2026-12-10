<!-- author-hint: It's an open sandbox run from one narrator card: a city or station with a big roster of NPCs I can run into, where to find each one and what they know, a few hidden identities, today's date and what moves off-screen, and the last session written out. -->
# Workspace: narrator card with an NPC roster

One narrator runs a whole place and everyone in it. The roster is wide and shallow; a
person gets a full file once they matter.

```
narrator-card.md              # the narrator: voice, setting rules, what {{user}} sees versus what's true
persona.md                    # who {{user}} plays: name, look, why they're here
roster.tsv                    # 12-20 NPCs: name | found | wants | knows | attitude
npcs/
  <name>.md                   # full files for the handful who matter now
districts/
  <district>.md               # what's there, who runs it, what it costs to get in
identities.md                 # who is secretly who; for the narrator only
world-clock.md                # date, time, and what happens off-screen each day
log/
  <date>-<what-happened>.md   # the last session, in full prose
```

## Habits

- Roster rows stay short. The `knows` column names something specific: a person, a place, an event.
- A hidden identity lives in `identities.md` and never in a roster row.
- `world-clock.md` lists what happens off-screen whether or not {{user}} goes there.
- When an NPC starts to matter, they get a file in `npcs/` and their roster row stays as the index.
- The session log is prose: the persona goes by their name or "you", never `{{user}}`, and
  speech sits inside paragraphs, not on `**Name:**` lines.

## What a start looks like

A narrator card, a persona, a roster of at least twelve NPCs, three to five full NPC files, two or three
districts, an identities sheet with at least two hidden identities, a world clock, and the
last session in full prose, 500 words or more, where the persona deals with at least two roster NPCs.

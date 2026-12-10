<!-- author-hint: It's a group chat with a narrator and several characters who all want something from my character and won't just go along with me. Everyone has an agenda, leverage, a line they won't cross, and what happens to me if I fail. Write the opening round of the chat out. -->
# Workspace: group chat with agendas

A narrator and a group of characters around {{user}}, none of them on {{user}}'s side by
default. The world pushes back, and kindness has to be earned.

```
narrator.md                   # the narrator: voice, what it shows and withholds, how outcomes are decided
persona.md                    # {{user}}'s character: name, reputation, obligations, old friction
members/
  <char>.md                   # agenda, leverage over {{user}}, the line they won't cross, when they turn
agendas.tsv                   # char | wants | offers | opposes | turns_if
consequences.md               # what the world does when {{user}} fails, stalls or picks a side
chat/
  round-01-<where>.md         # the opening round: narrator and members take turns, written out
```

## Habits

- No member's agenda is to help {{user}}. Each wants something that costs another member or {{user}}.
- Consequences are concrete and they land: an injury, a lost ally, a door that closes for good.
- A member who forgives or helps has a reason written in their file, and a price.
- Members talk to and scheme against each other, not only answer {{user}}.
- The narrator states outcomes plainly and does not soften them after the fact.
- The round is prose: the persona goes by their name or "you", never `{{user}}`, and
  speech sits inside paragraphs, not on `**Name:**` lines.

## What a start looks like

A narrator file, a persona, three to five members whose agendas pull against each other, the
agenda sheet, a consequences list, and the opening round in full prose, 500 words or more,
where at least one member works against the persona and the cost shows on the page.

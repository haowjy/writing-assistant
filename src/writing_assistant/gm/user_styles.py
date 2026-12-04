"""Voices for an author's first message to a co-writer."""

import random
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class UserStyle:
    name: str
    length: Literal["short", "medium", "messy_notes"]
    voice: str
    casual_noise: bool = False


USER_STYLES = (
    UserStyle("phone draft", "short", "lowercase, quick clauses, as if typed with one thumb on the bus", casual_noise=True),
    UserStyle("beat sheet", "messy_notes", "a few bullets sorted by what stays and what's still up in the air"),
    UserStyle("kitchen table", "medium", "chatty and warm; talks through the idea as if telling a friend over coffee", casual_noise=True),
    UserStyle("scrap pile", "messy_notes", "half-thoughts, a crossed-out possibility in parentheses, one note to self", casual_noise=True),
    UserStyle("quiet pitch", "medium", "starts with an image and trusts it to suggest the mood"),
    UserStyle("one line", "short", "one plain sentence with a concrete request; no preamble"),
    UserStyle("systems notebook", "medium", "thinks through a rule and follows it to the person it puts in a bind"),
    UserStyle("research handoff", "medium", "says what led to the idea, then asks what story might be hiding in it"),
    UserStyle("skeptical editor", "short", "names the easy version they don't want; asks for the harder version"),
    UserStyle("overheard line", "short", "starts with a scrap of possible dialogue, then asks who'd say it and why"),
    UserStyle("voice memo", "medium", "an audible change of mind halfway through; conversational, not polished", casual_noise=True),
    UserStyle("postcard", "short", "gives one very local detail before making the ask"),
    UserStyle("marginalia", "messy_notes", "short questions in the margin of a thought; leaves one unanswered", casual_noise=True),
    UserStyle("character first", "medium", "talks about the main character as if puzzling over someone they know"),
    UserStyle("late-night idea", "messy_notes", "urgent fragments; the ideas that'd be forgotten by morning go first", casual_noise=True),
    UserStyle("dry humor", "short", "a deadpan aside, then a direct ask"),
    UserStyle("letter to collaborator", "medium", "measured and collegial; candid about where they could use a second pair of eyes"),
    UserStyle("either-or", "messy_notes", "pitches two alternate takes in fragments, with a tentative favorite", casual_noise=True),
    UserStyle("stage directions", "messy_notes", "starts with who is in the room and what they're doing; little exposition"),
    UserStyle("genre reader", "medium", "talks like an avid reader: what they enjoy about this kind of story and where to swerve"),
    UserStyle("plainspoken", "short", "favor everyday words and active verbs; asks straight out"),
    UserStyle("personal borrow", "medium", "mentions an ordinary remembered detail they want to lend the fiction"),
    UserStyle("slow start", "medium", "deliberate and unhurried; cares about what should stay unsaid for now"),
    UserStyle("index cards", "messy_notes", "each fragment stands on its own; a last card asks what might connect them", casual_noise=True),
    UserStyle("constraint game", "short", "turns a possibility into a playful what-if"),
    UserStyle("discord dm", "short", "rapid-fire, unpunctuated chat message, like messaging a friend on Discord", casual_noise=True),
    UserStyle("comp pitch", "short", "pitches the story as an 'X meets Y' mashup with a quick twist"),
    UserStyle("wall of text", "messy_notes", "over-caffeinated run-on brainstorm full of mid-sentence pivots like 'wait actually' and 'oh also'", casual_noise=True),
    UserStyle("map first", "medium", "worldbuilding lore nerd who leads with geography, a trade route, or a weird law, with no cast yet"),
    UserStyle("gm prep", "messy_notes", "thinks like a tabletop GM: factions, competing motives, rumors, and ticking clocks"),
    UserStyle("cold open", "short", "opens with a two-sentence visual shot or scene beat and asks to build outward from it"),
    UserStyle("anti cliche", "short", "admits the idea feels a bit generic right now and asks for help making it weirder or sharper", casual_noise=True),
    UserStyle("voice-to-text ramble", "messy_notes", "dictated in a rush; run-on clauses and a spoken self-correction", casual_noise=True),
    UserStyle("tangent spiral", "messy_notes", "keeps interrupting the main thought with related asides, then circles back to the ask", casual_noise=True),
    UserStyle("stream of consciousness", "messy_notes", "one unbroken rush of associations, with abrupt pivots rather than tidy transitions"),
    UserStyle("half-remembered dream", "messy_notes", "jots down the pieces that stuck, unsure about their order or which ones belong together"),
    UserStyle("scattered bullets", "messy_notes", "unordered scraps typed as they occur; switches between questions and fragments", casual_noise=True),
    UserStyle("plain esl", "medium", "clear, vivid ideas in straightforward, slightly non-native English cadence without literary polish"),
)


_BUCKETS = tuple(tuple(style for style in USER_STYLES if style.length == length)
                 for length in ("messy_notes", "short", "medium"))


def pick_user_style(seed: int) -> UserStyle:
    rng = random.Random(seed)
    bucket, = rng.choices(_BUCKETS, weights=(5, 3, 2))
    return rng.choice(bucket)

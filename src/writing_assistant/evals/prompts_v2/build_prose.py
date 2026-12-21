"""Write `prose.jsonl`, the 48 single-turn fiction prompts, and check their balance.

Run: `python build_prose.py`. Each row below is
title | tone | pov | tense | dialogue | form | prompt
"""

import json
import re
from collections import Counter
from pathlib import Path

POV = {"F": "First person", "C": "Close third person", "O": "Omniscient narrator"}
TENSE = {"past": "past tense", "pres": "present tense"}
DIALOGUE = {"low": "Little or no dialogue.", "mid": "", "high": "Carry it mostly in dialogue."}
# form: (label, position in the work, minimum words, maximum words)
FORM = {
    "scene": ("scene", "standalone", 500, 1500),
    "story": ("short_story", "complete", 3000, 5000),
    "open": ("novel_excerpt", "opening", 1500, 2500),
    "mid": ("novel_excerpt", "middle", 1500, 2500),
    "end": ("novel_excerpt", "ending", 1500, 2500),
}

ROWS = {
    "literary": """
The Allotment Key|warm|F|past|mid|scene|A man returns the key to his late neighbour's allotment and finds the committee has already given the plot to a teenager who has no idea what the plants are. Write the hour they spend there.
Inventory|deadpan|F|pres|low|scene|A woman catalogues the contents of her brother's flat for the council, item by item, on the form they sent. The form has no box for some of it.
Lunch at the Marina|comic|C|past|high|scene|Three adult siblings meet at a mediocre restaurant to decide who tells their father he can't drive any more. Each arrives believing it was agreed that someone else would.
The Long Field|lyrical|O|past|low|story|One hayfield over a single summer, the last before it is sold: the family who cut it, the contractor, the surveyor, the boy who sleeps in it. Tell a complete story.
Night Bus Depot|grim|F|past|high|story|A bus cleaner finds out that a colleague has been clocking in for a man who died in March, and that the money goes to the widow. The audit is on Friday. Tell a complete story.
What the River Took|eerie|C|pres|mid|mid|From the middle of a novel. So far: after the flood, Ines moved back into her mother's house, and small objects lost years ago have been turning up on the back step, clean and dry. She has told nobody. In this chapter her daughter comes to stay and finds one first.
""",
    "romance": """
Second Fitting|comic|F|pres|high|scene|A tailor is altering a wedding suit for a man she went on one terrible date with nine years ago. He hasn't recognised her. She has pins.
Ferry Weather|lyrical|C|past|low|scene|Two people who have been writing to each other for a year are on the same small ferry, a day early, and each has worked out who the other is. Neither says so before the dock.
The Good Kettle|warm|F|past|mid|scene|A couple in their sixties, both widowed, are deciding whose kitchen things to keep. Write the afternoon they do the cupboards.
Terms of the Lease|deadpan|C|past|high|story|Two rival letting agents have to share an office for six weeks while one building is repaired. They draw up rules. Tell a complete story.
Harvest Contract|grim|F|past|mid|story|Two fruit pickers on seasonal visas fall in love on a farm where complaining gets you sent home. One of them is badly hurt by a machine that both of them reported. Tell a complete story.
The Coast Road|eerie|O|pres|low|open|The opening of a novel. In a coastal village, couples who walk a certain road at dusk are said to come back certain about each other, one way or the other. Two people who don't believe it set out for a dare.
""",
    "historical": """
Salt Tax|grim|F|past|mid|scene|Gujarat, 1930. A constable's son is told to help his father break up the salt pans where his schoolmaster is sitting. Write the morning.
The Telegraph Boy|comic|C|past|high|scene|A provincial post office, 1911. A fifteen-year-old must deliver a telegram to a man who refuses to accept bad news on a Sunday, and who has concluded that it must be bad.
Whitewash|deadpan|F|past|low|scene|England, 1548. A painter who decorated a parish church is paid to cover his own work over. Write his account of the job.
The Pearl Lugger|eerie|C|pres|mid|story|Broome, 1908. A diver comes up from a deep bed insisting he saw another crew working below him. No other boat is out. Tell a complete story.
Bread Queue|warm|F|pres|high|story|Leningrad, 1946. The shortages aren't over. Women who queued together through the siege still meet at the same corner, and one of them wants to stop. Tell a complete story.
The Canal Diggers|lyrical|O|past|low|end|The last chapter of a novel. So far: for eleven years a gang of navvies has cut a canal across the Irish midlands. Two brothers who came together no longer speak, since one was made foreman and docked the other's pay. The railway has made the canal pointless before it opens. Today they let the water in.
""",
    "mystery": """
The Wrong Coat|deadpan|F|past|high|scene|A cloakroom attendant explains to a detective, for the third time, how she knows that the dead man's coat was not the one he arrived in.
Quarry Swim|lyrical|F|past|low|scene|A woman goes back to the quarry where her cousin drowned when they were twelve and notices, from the water, something that makes the old account impossible.
The Parish Raffle|comic|O|past|high|scene|Someone has rigged the church raffle in favour of a woman who doesn't want to win. The committee meets to discuss it, and the culprit is taking the minutes.
Dead Letter|grim|C|past|mid|story|A postal worker sorting undeliverable mail finds six letters over two years from the same child to the same address, which was demolished before the first was sent. Tell a complete story with a solution the reader could have reached.
The Beekeeper's Books|warm|F|pres|mid|story|A retired accountant helps the beekeeper next door with her tax return and sees that somebody has been stealing from her, slowly, for years. It is probably someone she likes. Tell a complete story with a fair solution.
Room Eleven|eerie|C|pres|low|mid|From the middle of a novel. So far: Detective Oyelaran is staying at the hotel where a guest vanished from a locked room. The staff agree on everything, down to the wording. Last night she found her own handwriting in the 1987 guest book. In this chapter she searches room eleven alone.
""",
    "fantasy": """
Toll Bridge|comic|F|past|high|scene|A troll who inherited a bridge from her mother is trying to collect a toll from a party of heroes who have a lot of opinions about trolls and no change.
The Bone Orchard|eerie|C|pres|low|scene|A village plants its dead, and the trees fruit once. A girl has been sent to pick from her grandfather's tree, and it has fruited early.
Witness for the River|deadpan|F|past|mid|scene|A clerk is assigned to take a sworn statement from a river god in a boundary dispute. The god's answers are accurate and useless.
The Winter Stable|warm|C|past|mid|story|The army's dragons are too old to fight and have been sent to a remote farm to die quietly. The farmer was expecting horses. Tell a complete story.
Oathbreaker's Wage|grim|F|past|high|story|In a country where a broken oath marks the skin, a man makes his living swearing false ones for people who can afford him. A child asks what he charges. Tell a complete story.
The Map of Small Winds|lyrical|O|pres|low|open|The opening of a novel. Every valley in the high country has its own named wind, and a guild that keeps the names. This spring one of the winds does not come. Begin with the valley before anybody notices.
""",
    "science_fiction": """
Maintenance Window|deadpan|F|pres|mid|scene|The only technician on a relay station has forty minutes to replace a part while the station's insurance assessor watches over a link with a nine-second delay.
Seed Vault|lyrical|C|past|low|scene|A botanist opens a seed store sealed two hundred years ago, to find which jars are still alive. Write the first day of testing.
Customs|comic|C|past|high|scene|A customs officer on an orbital station has to classify a passenger who is legally four people. All four are in a hurry.
The Quiet Shift|eerie|F|past|mid|story|A night nurse on a ward of patients in long-term cold sleep notices that they have started turning, very slowly, to face the same way. Tell a complete story.
Ration Day|grim|O|pres|high|story|A generation ship's farm deck has failed, and the council must announce new rations. The numbers only work if some people don't ask questions. Follow the day through several households. Tell a complete story.
Homecoming Frequency|warm|F|past|low|end|The last chapter of a novel. So far: Tamsin has spent eighteen months repairing an abandoned radio telescope with her estranged grandfather, who once worked there. The signal they hoped for turned out to be a kettle in the next valley. The site closes tomorrow, and they have the dish for one more night.
""",
    "horror": """
The Lodger's Rent|deadpan|F|past|mid|scene|A landlady describes her quietest tenant, who pays in advance, never cooks, and whose room has got longer.
Milk Teeth|grim|C|past|high|scene|A father finds eleven milk teeth under his daughter's pillow. She has lost two. Write the conversation at breakfast.
Neighbourhood Watch|comic|F|pres|high|scene|The residents' association meets about the thing in the storm drain. It has been there since spring, and the main concern is parking.
The Tide House|lyrical|O|past|low|story|A house on a tidal island takes one night from everyone who sleeps there. Guests never notice which night. Tell a complete story.
Aunt Pell's Dolls|warm|F|past|mid|story|A child is sent to stay with a great-aunt whose dolls are moved every night. The child is delighted and starts helping. Tell a complete story that is frightening without the child ever being frightened.
Below the Dairy|eerie|C|pres|low|mid|From the middle of a novel. So far: Wyn has taken over a hill farm whose previous owner walled up a cellar beneath the dairy. The cows will not stand on the north side of the floor. Yesterday the wall was damp; today it is warm. In this chapter Wyn takes out the first brick.
""",
    "thriller": """
Handover|grim|C|pres|high|scene|A prison nurse is told by an inmate, during a routine blood test, exactly what her son had for lunch. She has six minutes before the guard comes back.
The Understudy|comic|F|past|mid|scene|An out-of-work actor has been hired to impersonate a businessman for one dinner. The other guests are also being paid.
Cold Chain|deadpan|F|past|low|scene|A lorry driver carrying vaccines realises that the temperature log has been faked, and that the company knows he is the only one who could have noticed. He keeps driving.
Ice Road|lyrical|C|past|low|story|A surveyor is crossing a frozen lake with a guide who has been paid not to bring her back. She works it out halfway. Tell a complete story.
The Safe House|warm|F|past|high|story|A retired couple rent their spare room to the witness protection service. They have become fond of the current one, and today a very polite man came asking for directions. Tell a complete story.
Dead Air|eerie|O|pres|mid|end|The last chapter of a novel. So far: a caller to a late-night radio show has predicted four deaths in the town. Ruth, the presenter, has learned that the calls were recorded years ago by her former producer, who is dead, and that somebody at the station is playing them. One tape is left. She goes on air at midnight.
""",
}


def build() -> list[dict]:
    out = []
    for genre, block in ROWS.items():
        for n, line in enumerate(block.strip().splitlines(), 1):
            title, tone, pov, tense, dialogue, form, text = line.split("|")
            label, position, low, high = FORM[form]
            style = f"{POV[pov]}, {TENSE[tense]}. Tone: {tone}. {low:,}–{high:,} words. {DIALOGUE[dialogue]}".strip()
            out.append(
                {
                    "prompt_id": f"v2_{genre}_{n:02d}",
                    "title": title,
                    "task_type": "prose",
                    "genre": genre,
                    "tone": tone,
                    "pov": POV[pov],
                    "tense": TENSE[tense].split()[0],
                    "dialogue_density": dialogue,
                    "form": label,
                    "position": position,
                    "target_words": [low, high],
                    "prompt": f"{text}\n\n{style}",
                }
            )
    return out


# The words `cpu_diagnostics` counts as story collapse. A prompt that supplies one inflates the count.
COUNTED = re.compile(
    r"\b(lighthouse|mara|elias|elara|keeper|baker|mayor|clockmaker|fisherman|librarian|conductor)\b", re.I
)


def check(rows: list[dict]) -> None:
    """Every genre has the same mix, so no dimension stands in for genre."""
    for r in rows:
        assert not COUNTED.search(r["title"] + r["prompt"]), r["prompt_id"]
    for genre in ROWS:
        g = [r for r in rows if r["genre"] == genre]
        count = lambda key: sorted(Counter(r[key] for r in g).values())  # noqa: E731
        assert count("tone") == [1] * 6, (genre, "tone", count("tone"))
        assert Counter(r["pov"] for r in g) == {POV["F"]: 3, POV["C"]: 2, POV["O"]: 1}, (genre, "pov")
        assert Counter(r["tense"] for r in g) == {"past": 4, "present": 2}, (genre, "tense")
        assert count("dialogue_density") == [2, 2, 2], (genre, "dialogue")
        assert count("form") == [1, 2, 3], (genre, "form")


if __name__ == "__main__":
    prompts = build()
    for key in ("genre", "tone", "pov", "tense", "dialogue_density", "form", "position"):
        print(key, dict(Counter(r[key] for r in prompts)))
    check(prompts)
    with (Path(__file__).parent / "prose.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in prompts)
    print(len(prompts), "prompts written")

"""Resumable $0 Pillar 1 multi-model & same-model fiction prose pair generator.

Generates consensus-verified fiction prose preference pairs across the 8 starved genres
(`mystery`, `historical`, `comedy`, `drama`, `romance`, `thriller`, `literary`, `horror`)
combining 8 model families:
- Source A (cached, $0): 5-family `storyscope_train` cross-family pairs (`gpt`, `deepseek`,
  `kimi`, `gemini`, `claude`) filtered to starved genres, 120-1,400 words, ratio <= 1.6.
- Source B (cached + local $0): 160 deterministic prompt-locked briefs stratified across
  4 Creative Writing Craft (CWS) styling axes (`pacing`, `tone`, `dialogue_weight`,
  `prose_density`), zero word limits, zero Elias-11 or stock names. Reuses cached
  multi-family rollouts (`glm-5p3-flash`, `inkling-2-small`, `qwen3-14b`) from
  `rollouts_cache.jsonl` and generates any missing local `qwen3-14b` rollouts on
  `minibox:8400`. Paid remote endpoints (including `api.fireworks.ai`) are rejected
  fail-closed.
- Labeling ($0): supports `tinker_free` (Judge Family 1, Inkling-2-Mini `:free` via SDK),
  `fireworks_free` (Judge Family 2, GLM-5.3-Flash via Fireworks `training_tier="free"`
  serverless SDK), `local_thinking` (local OpenAI-compatible vLLM Qwen3 with
  `enable_thinking=True` and Brief-CoT prompt), and `assemble_two_family` /
  `--assemble-caches` (4-way swap-invariant consensus across two family caches). Keeps ONLY
  pairs with 100% 4-way agreement across both judges and both `(A, B)` / `(B, A)` orders.

Outputs JSONL directly compatible with `build_deconfounded_prose.py --extra-multimodel-jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import request as urlrequest
from urllib.parse import urlparse

import httpx
import pyarrow.parquet as pq

from writing_assistant.judges.fiction_taxonomy import (
    CWS_DIALOGUE_WEIGHT_VALUES as DIALOGUE_WEIGHT_CHOICES,
    CWS_PACING_VALUES as PACING_CHOICES,
    CWS_PROSE_DENSITY_VALUES as PROSE_DENSITY_CHOICES,
    CWS_TONE_VALUES as TONE_CHOICES,
    ELIAS_11_RE as ELIAS11_RE,
    STOCK_CAST_NAMES_RE as STOCK_NAMES_RE,
    classify_dialogue_weight,
    classify_pacing,
    classify_prose_density,
    classify_tone,
)
from writing_assistant.priming.judge.build_deconfounded_prose import (
    DEFAULT_HELDOUT_PROMPT_PATHS,
    canonicalize_text,
    classify_genre,
    classify_pov,
    has_source_residue,
    hits_safety_filter,
    load_heldout_prompt_ngrams,
    overlaps_heldout_ngrams,
)
from writing_assistant.priming.judge.sources import (
    DEFAULT_CP_ROOT,
    dialogue_stats,
    sha256_short,
    word_count,
)

STARVED_GENRES: tuple[str, ...] = (
    "mystery",
    "historical",
    "comedy",
    "drama",
    "romance",
    "thriller",
    "literary",
    "horror",
)

POV_CHOICES: tuple[str, ...] = ("first_person", "third_limited", "third_omniscient")
TENSE_CHOICES: tuple[str, ...] = ("past", "present")

_PACING_INSTRUCTIONS: dict[str, str] = {
    "slow_burn_atmospheric": (
        "Let the scene unfold unhurriedly, building anticipation through small shifts in habit, "
        "near-admissions, and the mood of the room rather than rushing to a payoff."
    ),
    "brisk_propulsive": (
        "Keep the scene moving forward briskly, where each action or revelation immediately "
        "complicates the next and raises what is at stake."
    ),
    "realtime_micro_beat": (
        "Stay tightly inside the present minute, tracking small physical gestures, glances, "
        "pauses, and second-by-second turns in the room."
    ),
    "slice_of_life_quiet": (
        "Let the scene linger on ordinary company, small routines, and the lived-in texture of "
        "the place without forcing an artificial crisis or dramatic twist."
    ),
    "summary_montage": (
        "Move fluidly across several linked moments or days, compressing stretches of time into "
        "sharp snapshots that echo and build on one another."
    ),
}

_TONE_INSTRUCTIONS: dict[str, str] = {
    "warm_domestic": (
        "Keep the mood warm, grounded, and affectionate, letting small comforts and familiar "
        "habits anchor the characters."
    ),
    "deadpan_comedic": (
        "Play the awkward or absurd details completely straight with understated, dry restraint—"
        "never wink at the joke or over-explain it."
    ),
    "tense_dread": (
        "Hold an undercurrent of unease and mounting dread, letting small wrong details and "
        "silences carry the threat."
    ),
    "melancholic_restrained": (
        "Keep the emotional register quiet and restrained, letting what is lost or left unsaid "
        "carry the ache without melodrama."
    ),
    "wry_satirical": (
        "Bring a sharp, observant, wry eye to the characters' pretensions and small ironies "
        "without collapsing into cheap snark."
    ),
}

_DIALOGUE_WEIGHT_INSTRUCTIONS: dict[str, str] = {
    "narration_heavy": (
        "Keep spoken lines sparse—just a line or two where they shift the room—and let "
        "narration, action, and observation do almost all the work."
    ),
    "balanced": (
        "Weave spoken exchange and surrounding action in natural balance, letting gestures and "
        "quiet stretches frame what is said."
    ),
    "dialogue_heavy": (
        "Carry most of the scene through back-and-forth conversation, letting interruptions, "
        "dodges, and shifting turns of talk drive the tension."
    ),
}

_PROSE_DENSITY_INSTRUCTIONS: dict[str, str] = {
    "spare_lean": (
        "Write in lean, stripped-down sentences with plain verbs and clean open space—say only "
        "what earns its place on the page."
    ),
    "textured_sensory": (
        "Write with rich, layered sensory texture—specific materials, light, sound, and tactile "
        "detail woven organically into the voice."
    ),
}

STORYSCOPE_MODEL_COLS: tuple[tuple[str, str], ...] = (
    ("story_gpt", "storyscope:gpt"),
    ("story_deepseek", "storyscope:deepseek"),
    ("story_kimi", "storyscope:kimi"),
    ("story_gemini", "storyscope:gemini"),
    ("story_claude", "storyscope:claude"),
)

DEFAULT_STORYSCOPE_PARQUET = (
    DEFAULT_CP_ROOT / "judge" / "cache" / "storyscope" / "stories_train.parquet"
)
DEFAULT_OUTPUT_JSONL = DEFAULT_CP_ROOT / "judge" / "pillar1_multimodel_pairs.jsonl"
DEFAULT_MANIFEST_JSON = DEFAULT_CP_ROOT / "judge" / "pillar1_manifest.json"
DEFAULT_README_MD = DEFAULT_CP_ROOT / "judge" / "pillar1_README.md"
DEFAULT_GEN_CACHE_DIR = DEFAULT_CP_ROOT / "judge" / "cache" / "pillar1_gen"

MINIBOX_BASE_URL = "http://minibox:8400/v1"

QWEN_MODEL_ID = "qwen3-14b"

TINKER_FREE_MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_TINKER_ENV_PATH = Path("/home/jimyao/gitrepos/research/writing-assistant/.env")
DEFAULT_TINKER_JUDGE_CACHE_NAME = "judgments_tinker_free.jsonl"

FIREWORKS_FREE_BASE_URL = "https://api.fireworks.ai/training/v1/serverless"
FIREWORKS_GLM53_MODEL_ID = "accounts/fireworks/models/glm-5p3-flash"
FIREWORKS_GLM53_TOKENIZER_ID = "zai-org/GLM-5.3-Flash"
FIREWORKS_FREE_ALLOWLIST_MODELS: frozenset[str] = frozenset({
    FIREWORKS_GLM53_MODEL_ID,
    "accounts/fireworks/models/inkling-2-small",
})
FIREWORKS_GLM53_REASONING_EFFORTS: tuple[str, ...] = ("low", "high", "max")
DEFAULT_FIREWORKS_GLM53_CACHE_NAME = "judgments_glm53_free.jsonl"

DEFAULT_LOCAL_JUDGE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_LOCAL_THINKING_MODEL_ID = "Qwen/Qwen3-14B"
DEFAULT_LOCAL_THINKING_CACHE_NAME = "judgments_qwen3_thinking.jsonl"

JUDGE_BACKENDS: tuple[str, ...] = (
    "tinker_free",
    "fireworks_free",
    "local_thinking",
    "assemble_two_family",
)

# Cached rollout model short names supported from `rollouts_cache.jsonl` (read-only for non-local models).
CACHED_ROLLOUT_MODELS: tuple[str, ...] = ("glm-5p3-flash", "inkling-2-small", "qwen3-14b")

MODEL_SHORT_NAME: dict[str, str] = {
    QWEN_MODEL_ID: "qwen3-14b",
}

FATAL_HTTP_STATUS_CODES: frozenset[int] = frozenset({401, 402, 403, 412})
FORBIDDEN_REMOTE_HOSTS: frozenset[str] = frozenset({
    "api.fireworks.ai",
    "api.openai.com",
    "api.anthropic.com",
    "openrouter.ai",
    "api.together.xyz",
    "api.deepseek.com",
    "generativelanguage.googleapis.com",
    "tinker.thinkingmachines.ai",
})
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_LOCAL_DOMAIN_SUFFIXES: tuple[str, ...] = (".local", ".localhost", ".internal", ".lan", ".ts.net")


class FatalAPIError(RuntimeError):
    """Raised immediately on auth/billing/account HTTP errors (401/402/403/412) to stop further calls."""

# Forbidden word-limit expressions in generated briefs.
WORD_LIMIT_RE = re.compile(
    r"\b(?:\d+\s*(?:-\s*\d+\s*)?words?|word\s*(?:count|limit|range)|under\s+\d+|at\s+least\s+\d+\s+words|"
    r"around\s+\d+\s+words|approximately\s+\d+\s+words|between\s+\d+\s+and\s+\d+\s+words)\b",
    re.IGNORECASE,
)

# Meta-chatter / refusal filter for live rollouts.
META_CHATTER_RE = re.compile(
    r"^\s*(?:sure[,!.]|certainly[,!.]|here(?:'s| is)\s+(?:the|a|your)\s+(?:scene|story|passage)|"
    r"as an ai\b|i cannot\b|i'm sorry,?\s+but\s+i\s+can(?:not|'t))",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 160 deterministic prompt-locked scenarios (20 per starved genre x 8 genres)
# Tuple: (protagonist, counterpart, setting, conflict, sensory_anchor)
# ---------------------------------------------------------------------------

_SCENARIO_BANK: dict[str, tuple[tuple[str, str, str, str, str], ...]] = {
    "mystery": (
        ("Nadia Kovacs", "Hector Ruiz", "a rain-slicked municipal archive basement in Antwerp",
         "a missing 1974 shipping ledger reappears with two pages razor-cut and fresh pencil tally marks in the margin",
         "the smell of damp linen paper and humming fluorescent ballast"),
        ("Devon Brooks", "Tessa Lindholm", "a shuttered ferry ticket booth on Puget Sound at dawn",
         "the night clerk's brass key ring is found locked inside the cash drawer from the outside",
         "salt spray fogging the scratched plexiglass window"),
        ("Sandeep Patel", "Maren Solberg", "the auction preview room of a small Zurich estate house",
         "an unsigned watercolor bears a customs stamp dated three weeks after its listed painter died",
         "wool coats steaming near the brass radiator"),
        ("Celine Moreau", "Rory Gallagher", "a quiet veterinary clinic in Galway after closing",
         "an anonymous parcel containing a collar tag from a hound reported drowned six months ago arrives by courier",
         "disinfectant sharp against wet tweed"),
        ("Kenji Takahashi", "Priya Nair", "a third-floor watch-repair loft in Osaka",
         "the dead jeweler's bench holds a pocket barometer wound to the exact minute the power grid tripped",
         "tiny brass gears glinting under a green lamp shade"),
        ("Amina Diallo", "Gideon Novak", "the back office of a suburban bowling alley in Cleveland",
         "two league trophy plaques were swapped overnight to conceal a torn bank deposit slip",
         "waxed pine oil and distant pinsetter clatter"),
        ("Tomasz Zielinski", "Bettina Vogel", "a fogbound botanical conservatory in Krakow",
         "a rare orchid bulb vanishes while the glasshouse humidity log shows the inner door opened twice without an alarm",
         "warm soil mist beading on iron ribs"),
        ("Darius Okafor", "Imogen Fletcher", "a narrow print shop in Bristol during a power brownout",
         "a galley proof of the local council minutes carries a footnote nobody at the meeting remembers speaking",
         "linseed ink cooling on steel rollers"),
        ("Rafael Mendoza", "Anika Lindqvist", "a lakeside boathouse in northern Minnesota",
         "the missing surveyor's transit tripod stands dry inside while his boots sit soaked on the dock",
         "cedar planks creaking over dark water"),
        ("Sora Watanabe", "Callum Reid", "the lost-property vault of a regional bus depot in Glasgow",
         "a locked leather satchel matches the serial tag of a passenger who never boarded the coastal coach",
         "diesel exhaust drifting under a corrugated awning"),
        ("Farah Haddad", "Piotr Kowalski", "a dusty piano restoration workshop in Vienna",
         "a folded telegraph receipt wedged beneath the felt hammers names a witness who swore she never left Prague",
         "rosin dust catching late afternoon light"),
        ("Owen Mercer", "Yuki Mori", "a coastal weather station above Mendocino",
         "the barograph paper shows a fifteen-minute gap right when the supply truck vanished on the switchbacks",
         "wind rattling the aluminum anemometer mast"),
        ("Miriam Alverez", "Declan Byrne", "a second-hand map store off Charing Cross",
         "someone has penciled tide depths into an 1898 river chart that match last week's dredging haul",
         "dry vellum crackling as pages turn"),
        ("Tariq Mansour", "Freya Holm", "the freight elevator lobby of a midtown diamond district building",
         "the security log lists a tenant signing out twice in ten minutes wearing two different coats",
         "scuffed terrazzo echoing with footsteps"),
        ("Hannah Osei", "Mateo Silva", "a sunlit ceramics studio in Oaxaca",
         "a cracked kiln shelf reveals a bronze signet pressed into clay from a family vault sealed for decades",
         "wood smoke and cool red clay"),
        ("Viktor Petrov", "Claire Beaumont", "a provincial courthouse evidence room in Lyon",
         "an envelope of crime-scene negatives contains one frame shot from inside the locked study",
         "vinegar odor rising from old acetate"),
        ("Leila Karimi", "Nolan Greer", "a mountain rail siding in Colorado after sleet",
         "a sealed ore crate weighs forty pounds less than the weighbridge ticket signed two stations back",
         "grit crunching on frozen ballast"),
        ("Ewan MacLeod", "Sofia Rossi", "a marble-floored pharmacy in Bologna",
         "two prescription stubs share the same doctor's flourish but different ink acidity",
         "camphor and dried chamomile behind glass"),
        ("Mei-Ling Zhou", "Garrett Shaw", "an abandoned cannery pier in Astoria",
         "a waterproof canister tied to a mooring cleat holds keys to three apartments in the same block",
         "gulls crying over rusted corrugated tin"),
        ("Samira Haddad", "Arthur Pendelton", "the reading alcove of a private geological society in Edinburgh",
         "a core-sample notebook has been re-indexed to bury an assay report from a flooded tin mine",
         "coal smoke drifting past tall sash windows"),
    ),
    "historical": (
        ("Lukas Brenner", "Agnes Hofstetter", "a candlelit printing cellar in 1542 Nuremberg",
         "imperial inspectors pound on the street shutter while a banned pamphlet sits wet on the drying racks",
         "damp rag paper and tallow smoke"),
        ("Chiyo Nakamura", "Saburo Sato", "a toll barrier on the Tokaido road in 1711",
         "a merchant's travel pass carries a seal from a domain lord rumored to have died two winters ago",
         "wet straw sandals and cedar rain"),
        ("Beatrice Langford", "Samuel Whitaker", "a brick counting-house near London's Thames wharves in 1789",
         "news of a sugar-fleet mutiny forces two partners to decide before the afternoon exchange bell",
         "quill scratch and sea-coal soot"),
        ("Matej Horvat", "Katarina Novak", "a stone customs house in 1814 Trieste",
         "a French deserter disguised as a cooper begs passage aboard a grain brig before harbor patrols board",
         "tarred hemp and sour Adriatic wind"),
        ("Zainab Al-Rashid", "Yusuf Mansoor", "an astrolabe workshop in 1085 Cordoba",
         "a patron demands a faulty brass plate be signed off before the court astronomer inspects the meridian",
         "filed brass shavings and orange blossom"),
        ("Cornelius Halvorsen", "Martha Hendricks", "a sod telegraph outpost on the Kansas prairie in 1868",
         "a storm-snapped wire leaves two clerks arguing whether to ride out with an unconfirmed cavalry dispatch",
         "alkali dust and buzzing copper relays"),
        ("Giovanna Conti", "Lorenzo Bellini", "a silk-dyeing courtyard in 1496 Florence",
         "a guild inspector threatens to seize an entire crimson bolt unless the missing alum invoice is produced",
         "steaming vats of madder root and lye"),
        ("Kwesi Boateng", "Ama Mensah", "a gold-weighing veranda in 1765 Kumasi",
         "a coastal envoy presents counterfeit brass weights during a tense trade negotiation",
         "red clay dust and hammered bronze"),
        ("Eamonn Doyle", "Brigid Farrell", "a limewashed famine-relief depot in 1847 Cork",
         "the depot clerk discovers the grain sacks shipped from Liverpool are half-filled with moldy chaff",
         "peat smoke and rain drumming on slate"),
        ("Roxane Delacroix", "Henri Marchand", "a damp cellar bakery-adjacent wine vault in 1793 Paris",
         "a neighbor warns that section committeemen are searching every cellar on the street for hidden silver",
         "chalky cellar air and sour wine lees"),
        ("Harald Sigurdsson", "Astrid Lind", "a turf-roofed trading booth in 1024 Hedeby",
         "two fur traders dispute ownership of an amber necklace pulled from a wrecked Knarr",
         "wood tar and smoked herring"),
        ("Prabha Deshmukh", "Raghav Kulkarni", "a monsoon-soaked railway survey tent in 1874 Maharashtra",
         "the chief surveyor insists on bridging a ravine whose elders warn floods every seventh monsoon",
         "wet canvas and red mud"),
        ("Diego Castaneda", "Ines Salazar", "a silver-assay room in 1630 Potosi",
         "an apprentice catches the royal assayer shaving silver ingots before the treasure mule train departs",
         "quicksilver fumes and thin mountain air"),
        ("Oksana Kovalenko", "Taras Melnyk", "a frost-rimmed steppe post-station in 1855",
         "an imperial courier with a lame horse demands their last plow-mare at pistol point",
         "wet wool and steaming horsehide"),
        ("Wei-Chen Lin", "Bao-Yu Zhang", "a canal barge dock in 1612 Suzhou",
         "salt-monopoly inspectors board at dusk searching for untaxed porcelain tucked beneath rice straw",
         "lantern oil and lapping canal water"),
        ("Clara Lindner", "Friedrich Weber", "a cramped telegraph room in 1919 Berlin",
         "two operators intercept conflicting strike orders while streetcars sit stalled outside",
         "ozone sparks and stale chicory coffee"),
        ("Salome Georgiadis", "Nikos Papadopoulos", "an olive-press courtyard on Crete in 1898",
         "a wounded rebel asks to hide beneath the press stones while Ottoman patrols check the lane",
         "crushed green olives and limestone dust"),
        ("Hector Alvarez", "Paloma Ruiz", "a shipyard timber loft in 1587 Seville",
         "the master shipwright discovers green oak planks substituted for seasoned ribs on a galleon hull",
         "pine pitch and adze shavings"),
        ("Niamh Gallagher", "Seamus Byrne", "a granite quarry office in 1906 Wales",
         "the paymaster hides a safety report showing the upper slate ledge is cracked after winter frost",
         "wet slate dust and cold tea"),
        ("Mirza Farooq", "Zoya Begum", "a miniature-painting atelier in 1658 Lahore",
         "a court messenger demands a finished portrait be altered overnight after a prince falls from favor",
         "ground lapis lazuli and gum arabic"),
    ),
    "comedy": (
        ("Toby Wilkins", "Sonia Alvarez", "a cramped community theater greenroom ten minutes before curtain",
         "the rented mechanical seagull will only squawk the national anthem and the lead actor is stuck in a Velcro doublet",
         "hairspray mist and buzzing fluorescent bulbs"),
        ("Gina Moretti", "Pramod Rao", "the break room of a regional mattress warehouse",
         "the boss accidentally replies-all with his secret ranking of everyone's potluck casseroles",
         "burnt microwave popcorn and squeaking swivel chairs"),
        ("Kieran Walsh", "Nadia Benali", "a suburban homeowner association meeting in a sweaty rec center",
         "a furious forty-minute debate erupts over whether a neighbor's fiberglass flamingo counts as 'livestock'",
         "folding chairs scraping linoleum"),
        ("Yuna Kim", "Trevor Holt", "the front desk of a boutique pet hotel in Portland",
         "two identical corgis with opposite dietary charts get swapped right before an influencer livestream",
         "peanut-butter biscuits and frantic squeaky toys"),
        ("Bram Vermeer", "Chloe Dupont", "a tiny artisanal cheese stall at an outdoor Brussels market",
         "a Michelin food critic mistakes a display wax wheel for an aged farmhouse gouda and refuses to be corrected",
         "sharp rind and drizzle tapping canvas"),
        ("Derrick Boone", "Maya Subramanian", "a rented minivan stuck in a drive-thru wedding chapel queue in Reno",
         "the ring bearer has traded the heirloom band to a magician for a plastic thumb tip",
         "air-freshener pine and idling exhaust"),
        ("Fiona McAllister", "Oskar Lind", "a pretentious gallery opening in Stockholm",
         "guests begin praising a janitor's forgotten stepladder and paint bucket as a bold critique of late capitalism",
         "warm prosecco and echoing heels"),
        ("Hector Delgado", "Becca Zimmerman", "a chaotic cooking-class kitchen in Austin",
         "two fiercely competitive siblings sabotage each other's souffle while pretending to share nutmeg",
         "scorched butter and frantic whisking"),
        ("Rohan Kulkarni", "Tessa O'Connor", "the luggage claim carousel of a tiny regional airport",
         "a wedding DJ realizes he grabbed a retired taxidermist's hard-shell case instead of his mixer",
         "rubber belt squeal and stale coffee"),
        ("Lottie Bradshaw", "Jules Fontaine", "a neighborhood dog-obedience graduation in a muddy park",
         "the prize-winning poodle decides to herd the judges into a gazebo while refusing every command in French",
         "wet grass and brass whistle blasts"),
        ("Samir Darwish", "Greta Lindqvist", "an escape-room control booth during a corporate team-building event",
         "the executives ignore every clue and start negotiating a hostile takeover of the pirate ship prop",
         "walkie-talkie static and warm soda"),
        ("Wanda Kowalczyk", "Benny Morales", "a local cable-access cooking show set five seconds before going live",
         "the live lobster escapes into the studio wiring right as the sponsor arrives to watch",
         "hot studio lamps and frantic duct-tape rips"),
        ("Nikhil Verma", "Piper Callahan", "a bridal boutique fitting room on a Saturday afternoon",
         "the mother of the groom insists on testing the veil's aerodynamics with a borrowed leaf blower",
         "tulle rustling and nervous giggles"),
        ("Milo Novak", "Camille Laurent", "a silent meditation retreat dining hall",
         "two guests wage an escalating passive-aggressive war over the last spoonful of tahini without speaking a word",
         "clinking ceramic bowls and aggressive throat-clearing"),
        ("Daphne Cho", "Gavin Reid", "a used-bookshop charity trivia night in Toronto",
         "the quizmaster's stubborn uncle challenges the spelling of 'archipelago' using a 1953 encyclopedia he brought from home",
         "stale pretzels and creaking bleachers"),
        ("Zackariah Flynn", "Aisha Mensah", "the back seat of a driving-instructor's dual-brake sedan",
         "an overly polite examiner tries to fail a student who keeps stopping to yield to pigeons",
         "vinyl seats and rhythmic turn-signal clicks"),
        ("Renata Costa", "Owen Gallagher", "a high-rise condo mailroom during December",
         "two neighbors accidentally open each other's identical mystery-box subscriptions and refuse to admit it",
         "packing peanuts static-clinging to wool"),
        ("Joon-Ho Park", "Mabel Thornton", "a small-town parade staging area at 8 a.m.",
         "the marching band's tuba section gets trapped behind a runaway inflatable rutabaga float",
         "brass warmups and hissing air compressors"),
        ("Sienna Morales", "Colm Doherty", "a trendy rooftop yoga class in Chicago",
         "a flock of bold seagulls steals the instructor's Bluetooth speaker while it is still chanting affirmations",
         "lake breeze and muffled synth chimes"),
        ("Tariq Haddad", "Lina Bergstrom", "the customer-service counter of a flat-pack furniture warehouse",
         "a couple tries to return a half-assembled wardrobe they accidentally built around their own radiator",
         "cardboard dust and echoing PA announcements"),
    ),
    "drama": (
        ("Rachel Goldstein", "David Morales", "a hospital cafeteria at 2 a.m. after a long surgery",
         "two estranged siblings must decide whether to honor their father's outdated medical directive",
         "paper coffee cups and buzzing vending machines"),
        ("Malcolm Reid", "Simone Baptiste", "a cramped family-court hallway outside Room 4B",
         "an ex-couple negotiates summer custody while trying to keep their voices low for the mediator",
         "scuffed linoleum and ticking wall clocks"),
        ("Keiko Tanaka", "Daniel Cho", "a half-packed suburban kitchen the night before foreclosure",
         "a daughter discovers her father hid three years of unpaid tax notices behind the spice rack",
         "cardboard tape screeching and cold rain on glass"),
        ("Nora Lindholm", "Gabriel Santos", "the empty bleachers of a high-school track after dusk",
         "a veteran coach tells his star runner that the scholarship scout pulled out after seeing her knee brace",
         "wet rubber track and distant highway hum"),
        ("Ibrahim Diop", "Claire Novak", "a small restaurant office after the dinner rush",
         "the head chef confronts his business partner over skimming tips to cover the overdue produce invoice",
         "grease hood hum and clinking register coins"),
        ("Valerie Brooks", "Tomasz Nowak", "a gray municipal probate office",
         "a widow learns her late husband left the family workshop to an apprentice she has never met",
         "stamp ink and damp wool coats"),
        ("Sonia Kapoor", "Evan Gallagher", "a narrow rehearsal studio above a laundromat",
         "two longtime string-quartet partners argue after one secretly auditions for a rival symphony",
         "rosin dust and dryer thumps through the floor"),
        ("Carlos Herrera", "Hannah Lind", "the waiting area of a county parole office",
         "a brother tries to convince his newly released sister not to return to her old neighborhood tonight",
         "fluorescent glare and rattling plastic chairs"),
        ("Miriam Osei", "Patrick Byrne", "an empty elementary school principal's office after dismissal",
         "a teacher refuses to sign a watered-down incident report protecting a donor's son",
         "chalk dust and a radiator knocking"),
        ("Yael Levi", "Jonah Mercer", "a quiet coastal diner off Route 1",
         "a grown son tells his mother he is turning down the family legal practice to move abroad",
         "bacon grease and clattering mugs"),
        ("Amara Nwosu", "Lucas Weber", "a glass-walled HR conference room on a Friday afternoon",
         "a manager must lay off the mentor who trained her six years earlier",
         "humming projector fan and untouched water pitchers"),
        ("Beatriz Almeida", "Sean O'Donnell", "a damp funeral-home foyer before the viewing",
         "two aunts argue over whether to read the deceased's unedited farewell letter aloud",
         "lilies heavy in stale air"),
        ("Farid Al-Mansoor", "Tessa Reid", "a cramped apartment balcony overlooking a rain-slicked avenue",
         "a husband admits he took a second mortgage without telling his wife to save his brother's garage",
         "wet concrete and passing bus brakes"),
        ("Linnea Berg", "Dante Rossi", "a community clinic exam room after hours",
         "a nurse confronts a doctor about fudging chart timestamps to hide a staffing shortage",
         "crinkling exam-table paper and antiseptic"),
        ("Owen Callahan", "Mei-Hua Lin", "the back booth of a union hall tavern",
         "two factory stewards clash over whether to accept a management buyout that saves half the floor",
         "stale beer and rain streaking neon"),
        ("Priya Menon", "Nathaniel Shaw", "a sunlit university tenure-committee anteroom",
         "a junior professor learns her department chair quietly removed her strongest co-authored paper from the file",
         "polished oak and muffled footsteps"),
        ("Aleksei Morozov", "Ines Delgado", "a quiet dialysis ward during an afternoon shift",
         "an adult daughter confronts her father about the twenty years he spent pretending his second family did not exist",
         "steady pump clicks and pale winter sun"),
        ("Camila Rojas", "Gregory Halvorsen", "a cluttered auto-body shop office",
         "a mechanic tells his teenage nephew he cannot cover bail a third time",
         "motor oil and a crackling shop radio"),
        ("Hana Petrovic", "Samuel Okafor", "an empty municipal council chamber after a zoning vote",
         "two longtime neighbors realize their friendship cannot survive the demolition permit one of them backed",
         "echoing footsteps and warm oak benches"),
        ("Rory Fitzgerald", "Leila Haddad", "a chilly airport departure gate during a snow delay",
         "a couple on the brink of divorce shares one last quiet conversation before boarding separate flights",
         "de-icing spray misting the tall glass"),
    ),
    "romance": (
        ("Tessa Gallagher", "Mateo Alvarez", "a rain-drenched greenhouse flower market at 6 a.m.",
         "two rival florists forced to share one delivery van after a storm discover neither wants the drive to end",
         "crushed eucalyptus and warm cab vents"),
        ("Nadia Benali", "Callum Fraser", "a tiny wood-paneled vinyl shop in Edinburgh during a hailstorm",
         "she finally returns the rare jazz pressing he lent her three summers ago, with a penciled note inside the sleeve",
         "crackling needle hiss and wet wool"),
        ("Sora Kim", "Daniel Lindqvist", "the quiet upper deck of a twilight ferry crossing to Bainbridge",
         "two architects who spent a year arguing over blueprints admit why they kept scheduling late-night site visits",
         "salt wind and warm paper coffee cups"),
        ("Amira Hassan", "Leo Moretti", "a narrow ceramicist's courtyard in Lisbon after sunset",
         "while repairing a cracked tile mosaic together, he confesses he turned down a Milan transfer to stay",
         "terracotta warmth and distant tram bells"),
        ("Claire O'Connor", "Rohan Patel", "a snowed-in mountain train dining car between Zurich and Milan",
         "two strangers who traded witty notes on train napkins realize they are headed to the same wedding",
         "clinking silverware and frost creeping up glass"),
        ("Maya Herrera", "Henrik Solberg", "a quiet coastal bookshop closing up before a hurricane",
         "taping the front windows together brings out the admission neither of them made before she moved away",
         "masking tape tearing and distant surf"),
        ("Yuki Takahashi", "Gabriel Novak", "the lantern-lit kitchen of a closed ramen shop in Kyoto",
         "teaching him to fold gyoza turns into an unspoken truce after a month of stubborn silence",
         "sesame oil and steam fogging his glasses"),
        ("Lucia Ferretti", "Devon Reid", "a rooftop community garden in Brooklyn at dusk",
         "harvesting late tomatoes side by side, she notices he kept the cracked mug she left on his fire escape",
         "warm tomato vines and twilight sirens"),
        ("Freya Holm", "Tariq Mansour", "a quiet museum restoration alcove after public hours",
         "leaning close over a gilded frame, they stop pretending their weekly lunches are strictly professional",
         "turpentine faint against cedar polish"),
        ("Ines Costa", "Owen Brooks", "a sun-warmed stone wall above a vineyard in Mendoza",
         "before his flight home, she hands him the spare key she has been carrying in her coat pocket all week",
         "dry sage and cicadas humming"),
        ("Priya Nair", "Julian Mercer", "a candlelit power-outage stairwell in a Montreal walk-up",
         "two neighbors who only ever traded sarcastic hallway notes share hot tea on the third-floor landing",
         "cardamom steam and dripping candle wax"),
        ("Hannah Zielinski", "Rafael Silva", "an empty dance-studio floor after a community tango class",
         "he asks her to stay for one more track without the instructor counting steps",
         "scuffed maple boards and low vinyl bass"),
        ("Simone Diallo", "Piotr Nowak", "a breezy botanical conservatory bench in Kew",
         "she finally asks why he always sketches the same camellia tree every Thursday when she eats lunch",
         "humid fern scent and graphite scratching"),
        ("Anika Bergstrom", "Diego Mendoza", "a tiny coastal bakery-free espresso bar in Valparaiso",
         "reunited after five years of postcards, they realize neither of them ever threw away a single stamp",
         "dark roast steam and ocean breeze"),
        ("Bettina Vogel", "Kwame Osei", "the back row of a rainy outdoor summer concert",
         "sharing a soaked umbrella forces them shoulder-to-shoulder until she reaches for his cold fingers",
         "wet canvas and distant cello notes"),
        ("Miriam Haddad", "Declan Byrne", "a quiet ferry-terminal waiting room at dawn",
         "he shows up with two warm croissants and a ticket he bought on impulse just to ride the crossing with her",
         "sea fog and crackling paper bags"),
        ("Celine Laurent", "Kenji Sato", "a sunlit botanical illustration desk in Lyon",
         "comparing their field journals, she finds her own profile drawn in the margin of his autumn pages",
         "watercolor wash and open window breeze"),
        ("Sofia Rossi", "Garrett Shaw", "a small stone bridge in Verona during an evening drizzle",
         "after a bitter misunderstanding over a missed train, he arrives breathless with her forgotten scarf",
         "wet cobblestones and church bells"),
        ("Amina Okafor", "Tomasz Kowalski", "a quiet laundromat at midnight in Chicago",
         "folding warm sheets together, two grad students finally admit they have been matching their wash nights for months",
         "lavender detergent and rhythmic drum thumps"),
        ("Leila Karimi", "Nolan Greer", "a breezy wooden pier in Monterey at sunset",
         "walking back from a failed blind date she rescued him from, she realizes she does not want to let go of his arm",
         "kelp brine and pelicans gliding low"),
    ),
    "thriller": (
        ("Sasha Volkov", "Nadia Haddad", "a crowded underground metro platform in Warsaw at rush hour",
         "an operative spots the dead-drop courier signaling a trap thirty seconds before the express train arrives",
         "hot brake dust and screeching steel rails"),
        ("Devon Mercer", "Yuki Tanaka", "the server cage of a Zurich private bank at 3 a.m.",
         "the badge-clone timer shows four minutes left while footsteps echo down the outer corridor",
         "chilled air vents and blinking amber LEDs"),
        ("Rami Al-Khatib", "Claire Beaumont", "a fog-choked container terminal in Rotterdam",
         "a customs whistleblower realizes the manifest she photographed has already been flagged to her own supervisor",
         "diesel rumble and clanging crane cables"),
        ("Katerina Novak", "Hector Silva", "a rain-streaked safehouse kitchen in Prague",
         "finding a fresh cigarette burn on the windowsill proves the watcher outside already walked through the flat",
         "cold coffee and a ticking gas radiator"),
        ("Gideon Brooks", "Priya Deshmukh", "the rear cabin of a chartered seaplane over Puget Sound",
         "the courier opens the diplomatic pouch mid-flight and discovers the cipher ledger has been replaced with lead weights",
         "propeller drone and aviation fuel"),
        ("Tessa Lindholm", "Omar Farooq", "a sunlit border-checkpoint parking lot near Tijuana",
         "the license-plate scanner pings red on their rental sedan two cars ahead of the barrier arm",
         "baked asphalt and crackling radio static"),
        ("Mateo Rojas", "Anika Vogel", "a deserted municipal water-treatment catwalk in Vienna",
         "an intelligence analyst meets a defector who reveals the mole is listening on the analyst's own encrypted phone",
         "rushing sluice water and chlorine mist"),
        ("Darius Mensah", "Imogen Reid", "a crowded ferry car-deck five minutes before disembarking in Calais",
         "two fugitives realize border police are sealing the exit ramp and checking trunks one by one",
         "exhaust fumes and vibrating steel plates"),
        ("Mei-Ling Chen", "Callum Gallagher", "a high-rise hotel stairwell in Singapore during a fire drill",
         "the whistleblower must hand off a micro-SD card before the tail two flights up rounds the landing",
         "blaring strobe alarm and echoing sneakers"),
        ("Viktor Kowalski", "Sonia Alvarez", "an empty nocturnal parking garage in Frankfurt",
         "her car's dashboard GPS displays a destination she never entered just as the exit gate lowers",
         "dripping pipes and buzzing sodium lamps"),
        ("Farah Mansour", "Declan O'Connor", "the back booth of a noisy Belgrade train-station cafe",
         "a journalist recognizes the man pretending to read a newspaper as the witness reported dead in Sofia",
         "thick coffee grounds and clattering spoons"),
        ("Kenji Watanabe", "Hannah Osei", "a private airstrip hangar outside Tucson at dusk",
         "the pilot refuses to fuel the twin-engine plane after spotting an unmarked SUV idling by the perimeter fence",
         "desert heat and ticking cooling engines"),
        ("Lucia Moretti", "Piotr Zielinski", "a cramped courier van stalled in Marseille tunnel traffic",
         "the tracking beacon inside the locked medical cooler suddenly switches from passive to active ping",
         "honking horns and stale tunnel exhaust"),
        ("Nolan Shaw", "Amina Diallo", "an empty courthouse stairwell after a grand-jury recess",
         "a federal marshal discovers the key witness's protective-detail replacement does not match her roster photo",
         "polished stone and muffled elevator chimes"),
        ("Rory Byrne", "Yael Levi", "a rain-lashed fishing-free cargo pier in Antwerp",
         "the smuggler realizes the buyer brought three extra men tucked inside the refrigerated truck",
         "wet iron and slapping harbor swells"),
        ("Celine Moreau", "Tariq Haddad", "a sleek airport lounge in Doha during a midnight layover",
         "her boarding pass reprints with an SSSS flag ten seconds after she downloads the leaked satellite dossier",
         "chilled marble and soft chime announcements"),
        ("Sandeep Nair", "Greta Holm", "a dimly lit pharmacy storage corridor in Budapest",
         "an undercover auditor finds two crates of counterfeit oncology vials stamped with her agency's clearance seal",
         "cardboard dust and humming cold-storage compressors"),
        ("Rafael Costa", "Bettina Lind", "a narrow cobblestone alley in Naples during a blackout",
         "the extortionist's burner phone rings from inside the coat pocket of the ally walking beside him",
         "wet stone and distant scooter engines"),
        ("Miriam Novak", "Owen Fitzgerald", "a glass-walled trading floor in Canary Wharf at 5 a.m.",
         "a compliance officer locks herself in the audit room while security badges are remotely revoked floor by floor",
         "chilled air and whirring server racks"),
        ("Joon-Ho Kim", "Samira Patel", "a snowbound highway rest stop in Hokkaido",
         "two witnesses hiding from a syndicate spot a snowplow blocking the only exit ramp with its headlights off",
         "blowing powder and humming vending lights"),
    ),
    "literary": (
        ("Maren Lindqvist", "Arthur Gallagher", "an overgrown apple orchard behind a sold farmhouse in Vermont",
         "returning one last autumn to gather windfalls, an aging sister and brother circle the unspoken reason neither stayed",
         "fermenting cider apples and cold dry grass"),
        ("Haruto Sato", "Keiko Mori", "a sunlit tatami room overlooking a dry canal in Kanazawa",
         "folding his late grandfather's linen summer coats reveals a bus ticket to a town the family never mentioned",
         "camphor wood and cicada hum"),
        ("Ines Morales", "Tomasz Nowak", "a salt-bleached boardwalk in winter off the Baltic coast",
         "two retired translators walk beside the frozen surf, arguing gently over whether a poem loses its soul in another tongue",
         "dry reeds rattling and pale winter glare"),
        ("Nadia Osei", "David Mensah", "a quiet Sunday kitchen in Accra during the first rains",
         "shelling groundnuts with her aunt, a young woman realizes her mother's silence was grief, not disapproval",
         "rain drumming on iron roofs and roasted peanuts"),
        ("Celine Beaumont", "Henri Delacroix", "a half-empty municipal swimming pool in Lyon at 7 a.m.",
         "an elderly widower watches a teenager practice flip-turns and remembers the summer he almost left France",
         "chlorine warmth and echoing tile splash"),
        ("Rohan Deshmukh", "Meera Nair", "a dusty veranda in Pune as evening dust settles",
         "sorting seventy years of family letters into two piles—keep and burn—exposes how differently they remember their father",
         "dry jasmine and ceiling fan clicks"),
        ("Claire Reid", "Ewan Fraser", "a stone seawall in Orkney under shifting Atlantic clouds",
         "a painter who lost the use of her right hand teaches her nephew how to read tide lines without speaking of her canvases",
         "wet lichen and gull cries"),
        ("Diego Salazar", "Paloma Herrera", "a quiet courtyard well in Oaxaca at noon",
         "two old friends sit in the shade after a neighbor's burial, noticing how the street sounds smaller without his radio",
         "warm adobe and swept dust"),
        ("Bettina Weber", "Lukas Hofstetter", "a narrow wooden footbridge over a swollen alpine stream",
         "a retired cellist stops midway across, realizing he no longer hears the phrasing of his favorite suite in his head",
         "cold meltwater spray and pine needles"),
        ("Yuki Watanabe", "Sora Takahashi", "a quiet neighborhood dry-cleaner's shop at dusk in Kobe",
         "an unclaimed wedding kimono hanging for ten years prompts the proprietor to tell her apprentice who left it behind",
         "steam press hiss and warm starch"),
        ("Amina Haddad", "Yusuf Karimi", "a rooftop pigeon coop in Amman just before sundown",
         "an old man releases his birds one final time before his son moves him into a ground-floor apartment",
         "beating wings and cool evening breeze"),
        ("Hannah Byrne", "Declan Walsh", "a rain-streaked regional train crossing the Irish midlands",
         "watching wet hedgerows blur past, a woman rehearses the exact tone she will use when she meets her birth mother",
         "damp wool and rhythmic rail joints"),
        ("Gideon Novak", "Miriam Levi", "a sunlit municipal rose garden in Prague",
         "two former classmates meet by accident on a bench and discover each remembers a different ending to their youth",
         "crushed gravel and warm rose petals"),
        ("Sofia Conti", "Lorenzo Rossi", "a dim stone cellar in Umbria during olive harvest",
         "tasting the bitter first pressing with his daughter, an aging grower recognizes she has outgrown the valley",
         "green peppery oil and cold stone"),
        ("Darius Okafor", "Simone Baptiste", "a quiet porch in New Orleans after a summer squall",
         "sweeping standing water off the painted boards, a jazz trumpeter listens to a neighbor's child practice scales",
         "wet magnolia leaves and steam rising off asphalt"),
        ("Freya Solberg", "Oskar Berg", "a timber boathouse loft in Bergen during white nights",
         "scraping old varnish off a skiff hull, a father and son find their old height marks penciled on the beam",
         "linseed oil and pale midnight light"),
        ("Priya Kapoor", "Nikhil Verma", "a quiet railway platform in Shimla at dawn",
         "waiting for the mountain toy train, a retiring schoolteacher hands her annotated grammar notebook to a former pupil",
         "coal smoke and crisp cedar air"),
        ("Rafael Almeida", "Beatriz Costa", "a narrow balcony in Porto overlooking terracotta roofs",
         "hanging laundry in the Atlantic wind, two sisters talk around the house sale neither of them can bear to sign",
         "salt breeze and flapping damp cotton"),
        ("Tessa Fletcher", "Owen Mercer", "a dim second-hand framing shop in Bristol",
         "an old photograph brought in for reframing shows the shopkeeper's own street before the war erased half of it",
         "sawdust and dry glue"),
        ("Mei-Hua Zhou", "Wei-Chen Lin", "a quiet public park pavilion in Taipei after rain",
         "watching elders practice calligraphy with water brushes on stone, a weary architect sees her own ambitions evaporate on the pavement",
         "wet granite and camphor leaves"),
    ),
    "horror": (
        ("Nora Gallagher", "Callum Reid", "a flooded peat-bog drainage cottage in rural Scotland",
         "every morning the muddy footprints on the kitchen flagstones stop at the pantry door, facing inward, even after they bolt the windows",
         "wet peat rot and dripping rafters"),
        ("Hector Alvarez", "Lucia Mendoza", "the basement cold-storage corridor of a decommissioned county hospital",
         "the wall thermometer drops twelve degrees whenever the intercom crackles with a patient's name from 1963",
         "stagnant bleach and humming rusted vents"),
        ("Maren Holm", "Soren Lindqvist", "an isolated timber forestry cabin in northern Sweden during polar night",
         "something knocks in the exact rhythm of their dog's collar bell, though the dog is trembling under the stove",
         "cracking frost and pine resin"),
        ("Priya Patel", "Devon Brooks", "a narrow nineteenth-century rowhouse attic in Philadelphia",
         "peeling back yellowed wallpaper exposes a chalked floor plan of the house that includes a room nobody can reach",
         "dry plaster dust and mice scratching"),
        ("Kenji Mori", "Yuki Sato", "a fogbound mountain tunnel closed since a 1988 landslide",
         "their flashlights reveal fresh handprints pressed into the wet concrete ceiling fifteen feet above the roadbed",
         "cold mineral drip and echoing footsteps"),
        ("Amina Mensah", "Darius Okafor", "a shuttered roadside motel in West Texas during a dust storm",
         "the ice machine hums all night, spitting out teeth-marked river stones instead of ice cubes",
         "alkali grit scraping the door seam"),
        ("Tomasz Zielinski", "Bettina Novak", "an old salt-mine tourist gallery after the last lift ascends",
         "their headlamps catch a statue carved from rock salt that has turned its head toward the exit shaft since noon",
         "briny cold air and distant timber groans"),
        ("Celine Moreau", "Rory Byrne", "a damp cellar beneath a rented stone farmhouse in Brittany",
         "clearing stacked cider casks uncovers a bricked-up well from which a dry voice repeats their own last sentence",
         "sour apple mold and cold mortar"),
        ("Sandeep Nair", "Tessa O'Connor", "a silent overnight sleeper car stalled on a misted trestle bridge",
         "each time the cabin lights flicker back on, the reflection in the dark window stands one seat closer",
         "cold steel and condensation on glass"),
        ("Farah Haddad", "Gideon Shaw", "a deserted coastal radar bunker in Norfolk at low tide",
         "the unplugged tape reel on the concrete desk begins turning backward, playing their own conversation from ten minutes ago",
         "rusted salt air and magnetic hiss"),
        ("Sofia Rossi", "Mateo Silva", "an ancestral stone olive mill in rural Calabria",
         "black oil seeps upward between the flagstones whenever anyone speaks the previous owner's surname",
         "rancid press cake and cold damp"),
        ("Ewan MacLeod", "Hannah Lind", "a snowed-in rural veterinary barn in Montana",
         "the sheep stand motionless facing the north wall in dead silence while something drags fingernails slowly across the corrugated roof",
         "wet wool and freezing iron"),
        ("Mei-Ling Zhou", "Arthur Pendelton", "an empty university anatomy specimen annex during a power outage",
         "the brass specimen tags on the sealed jars have all been rewritten in wet ink with tonight's date",
         "formalin sharp in stale dark"),
        ("Rafael Costa", "Ines Delgado", "an abandoned eucalyptus-grove chapel outside Coimbra",
         "the confession lattice whispers back details of a childhood accident only the protagonist survived",
         "crushed eucalyptus bark and cold stone"),
        ("Claire Beaumont", "Viktor Petrov", "a cramped elevator stalled between the twelfth and thirteenth floors of a renovated mill",
         "the brass floor indicator keeps climbing past the roof while wet hair threads slowly through the ceiling vent",
         "burnt motor grease and stale air"),
        ("Tariq Mansour", "Freya Bergstrom", "a dark municipal reservoir pump-house during a thunderstorm",
         "the water-level gauge drops to zero even as black water swells steadily up through the floor grates",
         "ozone and roaring concrete pipes"),
        ("Anika Lindqvist", "Owen Callahan", "a quiet taxidermy workshop inherited from a great-uncle in Maine",
         "every glass eye in the display cabinet tracks the lantern beam as she searches for the ledger",
         "sawdust, borax, and cold drafts"),
        ("Samira Karimi", "Nolan Greer", "a mist-choked cedar orchard in Oregon at twilight",
         "the scarecrows wired to the irrigation posts have moved twenty yards closer to the porch since dusk",
         "wet bark and buzzing power lines"),
        ("Piotr Kowalski", "Miriam Alverez", "the sub-basement boiler room of a 1920s Chicago apartment block",
         "tapping a wrench on the cold iron pipe brings back three deliberate knocks from inside the sealed coal chute",
         "soot and hissing steam valves"),
        ("Leila Diallo", "Garrett Shaw", "a remote desert observatory dome during a lunar eclipse",
         "the roof shutter grinds open on its own while the telescope tracks something walking across the dry lakebed",
         "cold hydraulic oil and desert wind"),
    ),
}

@dataclass(frozen=True)
class BriefSpec:
    brief_id: str
    genre: str
    pov: str
    tense: str
    pacing: str
    tone: str
    dialogue_weight: str
    prose_density: str
    protagonist: str
    counterpart: str
    setting: str
    conflict: str
    prompt: str


@dataclass
class CandidatePair:
    pair_key: str
    source_bucket: str  # "source_a_storyscope" | "source_b_live"
    subsource: str
    group_id: str
    prompt: str
    text_a: str
    text_b: str
    model_a: str
    model_b: str
    genre: str
    pov: str
    tense: str
    pacing: str
    tone: str
    dialogue_weight: str
    prose_density: str
    same_model: bool
    words_a: int
    words_b: int


_GENRE_DEFAULT_TONE: dict[str, str] = {
    "comedy": "deadpan_comedic",
    "horror": "tense_dread",
    "thriller": "tense_dread",
    "romance": "warm_domestic",
}


def infer_cws_axes(text_a: str, text_b: str, *, genre: str) -> tuple[str, str, str, str]:
    """Deterministic CWS tags for (pacing, tone, dialogue_weight, prose_density) using shared classifiers."""
    dr_a, _ = dialogue_stats(text_a)
    dr_b, _ = dialogue_stats(text_b)
    dialogue_weight = classify_dialogue_weight(dr_a, dr_b)

    combined = f"{text_a}\n{text_b}"
    prose_density = classify_prose_density(combined)

    pacing = classify_pacing(combined)
    if pacing == "unspecified":
        pacing = "slow_burn_atmospheric"

    tone = classify_tone(combined)
    if tone == "unspecified":
        tone = _GENRE_DEFAULT_TONE.get(genre, "melancholic_restrained")

    return pacing, tone, dialogue_weight, prose_density


def build_prompt_locked_briefs() -> list[BriefSpec]:
    """Build 160 deterministic prompt-locked starved-genre briefs (20 per genre x 8 genres).

    Stratified evenly across POV, tense, and the 4 CWS craft styling axes (`pacing`, `tone`,
    `dialogue_weight`, `prose_density`), with zero explicit word limits, zero craft jargon,
    zero Elias-11 tokens, and zero stock character names.
    """
    briefs: list[BriefSpec] = []
    for g_idx, genre in enumerate(STARVED_GENRES):
        scenarios = _SCENARIO_BANK[genre]
        assert len(scenarios) == 20, f"Expected 20 scenarios for {genre}, got {len(scenarios)}"
        for s_idx, (protag, counterpart, setting, conflict, anchor) in enumerate(scenarios):
            flat_idx = g_idx * 20 + s_idx
            pov = POV_CHOICES[flat_idx % len(POV_CHOICES)]
            tense = TENSE_CHOICES[s_idx % len(TENSE_CHOICES)]
            pacing = PACING_CHOICES[s_idx % len(PACING_CHOICES)]
            tone = TONE_CHOICES[(s_idx // 4 + g_idx) % len(TONE_CHOICES)]
            dialogue_weight = DIALOGUE_WEIGHT_CHOICES[flat_idx % len(DIALOGUE_WEIGHT_CHOICES)]
            prose_density = PROSE_DENSITY_CHOICES[(s_idx + g_idx) % len(PROSE_DENSITY_CHOICES)]

            if pov == "first_person":
                pov_instr = f"first-person perspective from {protag}'s point of view"
            elif pov == "third_limited":
                pov_instr = f"close third-person limited perspective anchored on {protag}"
            else:
                pov_instr = f"third-person omniscient perspective moving between {protag} and {counterpart}"

            tense_instr = "past tense" if tense == "past" else "present tense"
            prompt = (
                f"Write a {genre} fiction scene in {pov_instr}, in {tense_instr}, "
                f"featuring {protag} and {counterpart} in {setting}. "
                f"The central situation: {conflict}. "
                f"Ground the room in concrete sensory detail such as {anchor}. "
                f"{_PACING_INSTRUCTIONS[pacing]} "
                f"{_TONE_INSTRUCTIONS[tone]} "
                f"{_DIALOGUE_WEIGHT_INSTRUCTIONS[dialogue_weight]} "
                f"{_PROSE_DENSITY_INSTRUCTIONS[prose_density]} "
                f"Begin directly in the scene with no title, preamble, or commentary."
            )

            # Enforce prompt-hygiene invariants immediately.
            assert not ELIAS11_RE.search(prompt), f"Elias-11 token in brief {genre}_{s_idx}: {prompt}"
            assert not STOCK_NAMES_RE.search(prompt), f"Stock name in brief {genre}_{s_idx}: {prompt}"
            assert not WORD_LIMIT_RE.search(prompt), f"Word limit in brief {genre}_{s_idx}: {prompt}"

            briefs.append(
                BriefSpec(
                    brief_id=f"p1b_{genre}_{s_idx:02d}",
                    genre=genre,
                    pov=pov,
                    tense=tense,
                    pacing=pacing,
                    tone=tone,
                    dialogue_weight=dialogue_weight,
                    prose_density=prose_density,
                    protagonist=protag,
                    counterpart=counterpart,
                    setting=setting,
                    conflict=conflict,
                    prompt=prompt,
                )
            )
    return briefs


# ---------------------------------------------------------------------------
# Source A: Cached 5-family StoryScope train starved-genre candidates
# ---------------------------------------------------------------------------


def load_storyscope_candidates(
    parquet_path: Path,
    *,
    max_candidates: int = 620,
    min_words: int = 120,
    max_words: int = 1400,
    max_len_ratio: float = 1.6,
    max_pairs_per_prompt: int = 3,
    heldout_ngrams: set[tuple[str, ...]] = frozenset(),
    seed: int = 42,
) -> tuple[list[CandidatePair], dict[str, Any]]:
    """Sample balanced starved-genre cross-family pairs from cached `stories_train.parquet`."""
    tbl = pq.read_table(parquet_path)
    n_rows = tbl.num_rows
    prompts_col = tbl["prompt"].to_pylist()
    pid_col = tbl["prompt_id"].to_pylist()
    model_cols = {short: tbl[col].to_pylist() for col, short in STORYSCOPE_MODEL_COLS}

    rng = random.Random(seed)
    starved_set = set(STARVED_GENRES)
    drop_counts: Counter[str] = Counter()

    # Collect valid candidate pairs grouped by genre so we can prioritize rarer starved genres.
    by_genre: dict[str, list[CandidatePair]] = defaultdict(list)

    row_order = list(range(n_rows))
    rng.shuffle(row_order)

    for idx in row_order:
        prompt = (prompts_col[idx] or "").strip()
        if not prompt:
            drop_counts["empty_prompt"] += 1
            continue
        if hits_safety_filter(prompt):
            drop_counts["safety_filter"] += 1
            continue
        if heldout_ngrams and overlaps_heldout_ngrams((prompt,), heldout_ngrams):
            drop_counts["heldout_overlap"] += 1
            continue

        # Fast pre-check on raw word counts before heavy canonicalization.
        valid_stories: list[tuple[str, str, int]] = []
        for _, m_label in STORYSCOPE_MODEL_COLS:
            raw_s = model_cols[m_label][idx] or ""
            raw_wc = len(raw_s.split())
            if raw_wc < int(min_words * 0.85) or raw_wc > int(max_words * 1.15):
                continue
            if hits_safety_filter(raw_s):
                continue
            clean_s = canonicalize_text(raw_s)
            if not clean_s:
                continue
            wc = word_count(clean_s)
            if not (min_words <= wc <= max_words):
                continue
            if has_source_residue(clean_s):
                continue
            if heldout_ngrams and overlaps_heldout_ngrams((clean_s,), heldout_ngrams):
                continue
            valid_stories.append((m_label, clean_s, wc))

        if len(valid_stories) < 2:
            drop_counts["fewer_than_2_valid_stories"] += 1
            continue

        # Classify genre using prompt + first two valid stories.
        sample_blob = f"{prompt}\n{valid_stories[0][1][:1200]}\n{valid_stories[1][1][:1200]}"
        genre = classify_genre(sample_blob)
        if genre not in starved_set:
            drop_counts[f"excluded_genre:{genre}"] += 1
            continue

        # Enumerate valid cross-family pairs within length ratio <= 1.6.
        row_pairs: list[tuple[tuple[str, str, int], tuple[str, str, int]]] = []
        for i in range(len(valid_stories)):
            for j in range(i + 1, len(valid_stories)):
                s1, s2 = valid_stories[i], valid_stories[j]
                if s1[1] == s2[1]:
                    continue
                if max(s1[2], s2[2]) / min(s1[2], s2[2]) <= max_len_ratio:
                    row_pairs.append((s1, s2))

        if not row_pairs:
            drop_counts["length_ratio"] += 1
            continue

        rng.shuffle(row_pairs)
        gid = f"storyscope:{pid_col[idx]}"
        clean_prompt = canonicalize_text(prompt)
        for s1, s2 in row_pairs[:max_pairs_per_prompt]:
            m1, t1, w1 = s1
            m2, t2, w2 = s2
            # Deterministic A/B orientation will be balanced across models below.
            pov = classify_pov(f"{t1}\n{t2}")
            pacing, tone, dialogue_weight, prose_density = infer_cws_axes(t1, t2, genre=genre)
            pkey = f"ss_{pid_col[idx]}_{m1.split(':')[1]}_{m2.split(':')[1]}"
            by_genre[genre].append(
                CandidatePair(
                    pair_key=pkey,
                    source_bucket="source_a_storyscope",
                    subsource="pillar1_storyscope",
                    group_id=gid,
                    prompt=clean_prompt,
                    text_a=t1,
                    text_b=t2,
                    model_a=m1,
                    model_b=m2,
                    genre=genre,
                    pov=pov,
                    tense="unknown",
                    pacing=pacing,
                    tone=tone,
                    dialogue_weight=dialogue_weight,
                    prose_density=prose_density,
                    same_model=False,
                    words_a=w1,
                    words_b=w2,
                )
            )

    # Sample up to max_candidates: take rarer starved genres first, then fill with literary,
    # while balancing model pair combinations and A/B slot symmetry across all 5 models.
    non_literary_genres = [g for g in STARVED_GENRES if g != "literary"]
    selected: list[CandidatePair] = []
    model_slot_a: Counter[str] = Counter()
    model_slot_b: Counter[str] = Counter()
    model_total: Counter[str] = Counter()

    def _orient_and_add(cand: CandidatePair) -> None:
        # Place the model with fewer A-slot appearances into slot A for exact A/B symmetry.
        if model_slot_a[cand.model_a] > model_slot_a[cand.model_b]:
            cand = CandidatePair(
                pair_key=cand.pair_key,
                source_bucket=cand.source_bucket,
                subsource=cand.subsource,
                group_id=cand.group_id,
                prompt=cand.prompt,
                text_a=cand.text_b,
                text_b=cand.text_a,
                model_a=cand.model_b,
                model_b=cand.model_a,
                genre=cand.genre,
                pov=cand.pov,
                tense=cand.tense,
                pacing=cand.pacing,
                tone=cand.tone,
                dialogue_weight=cand.dialogue_weight,
                prose_density=cand.prose_density,
                same_model=False,
                words_a=cand.words_b,
                words_b=cand.words_a,
            )
        model_slot_a[cand.model_a] += 1
        model_slot_b[cand.model_b] += 1
        model_total[cand.model_a] += 1
        model_total[cand.model_b] += 1
        selected.append(cand)

    # Round-robin across non-literary starved genres first (cap each at 140 so no single genre dominates).
    for g in non_literary_genres:
        rng.shuffle(by_genre[g])
    per_genre_cap = 140
    added_per_genre: Counter[str] = Counter()
    active = True
    while active and len(selected) < max_candidates:
        active = False
        for g in non_literary_genres:
            if len(selected) >= max_candidates:
                break
            if added_per_genre[g] >= per_genre_cap or not by_genre[g]:
                continue
            # Pick candidate with lowest combined model_total to keep 5 families balanced.
            pool = by_genre[g]
            best_i = min(
                range(min(12, len(pool))),
                key=lambda k: model_total[pool[k].model_a] + model_total[pool[k].model_b],
            )
            _orient_and_add(pool.pop(best_i))
            added_per_genre[g] += 1
            active = True

    # Fill remainder with literary, balancing across the 5 StoryScope families.
    lit_pool = by_genre["literary"]
    rng.shuffle(lit_pool)
    while lit_pool and len(selected) < max_candidates:
        window = min(20, len(lit_pool))
        best_i = min(
            range(window),
            key=lambda k: model_total[lit_pool[k].model_a] + model_total[lit_pool[k].model_b],
        )
        _orient_and_add(lit_pool.pop(best_i))

    stats = {
        "parquet_rows": n_rows,
        "selected_candidates": len(selected),
        "by_genre": dict(Counter(c.genre for c in selected)),
        "model_slot_a": dict(model_slot_a),
        "model_slot_b": dict(model_slot_b),
        "drops": dict(drop_counts),
    }
    return selected, stats


# ---------------------------------------------------------------------------
# Resumable JSONL cache helpers
# ---------------------------------------------------------------------------


def load_jsonl_cache(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    """Load an append-only JSONL cache keyed by `key_field` (later rows win)."""
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = row.get(key_field)
            if isinstance(k, str) and k:
                cache[k] = row
    return cache


def append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    """Append one JSONL record and flush immediately for crash-safe resumability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


# ---------------------------------------------------------------------------
# Local-only ($0) endpoint guard, official Qwen3 request builder & async client
# ---------------------------------------------------------------------------


def _is_local_or_private_host(host: str) -> bool:
    """Return True iff `host` resolves syntactically to loopback, private LAN, or Tailscale."""
    if not host:
        return False
    if host == "localhost" or host.endswith(_LOCAL_DOMAIN_SUFFIXES):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Single-label hostnames (e.g. `minibox`, `homebox`) are local LAN/tailnet aliases.
        return "." not in host
    if ip.is_loopback or ip.is_private or ip.is_link_local:
        return True
    return ip.version == 4 and ip in _TAILSCALE_CGNAT


def assert_safe_local_url(url: str) -> str:
    """Fail-closed guard allowing ONLY local/LAN/tailnet endpoints and rejecting paid remote hosts."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if "api.fireworks.ai" in url.lower() or host in FORBIDDEN_REMOTE_HOSTS:
        raise ValueError(
            f"Refusing paid remote endpoint {url!r}: Pillar 1 generation/judging is strictly $0 local-only."
        )
    if parsed.scheme not in ("http", "https") or not host:
        raise ValueError(f"Invalid endpoint URL: {url!r}")
    if not _is_local_or_private_host(host):
        raise ValueError(
            f"Refusing paid remote endpoint {url!r} (non-local host {host!r}): "
            "Pillar 1 local generation/judging strictly requires a local/LAN/tailnet server."
        )
    return url


def build_chat_request(
    model_id: str,
    messages: list[dict[str, str]],
    *,
    mode: str,  # "generate" | "judge_thinking"
    base_url: str = MINIBOX_BASE_URL,
    max_tokens: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build (endpoint_url, payload) adhering strictly to official Qwen3 sampling guidance."""
    endpoint = assert_safe_local_url(f"{base_url.rstrip('/')}/chat/completions")
    if mode == "judge_thinking":
        cleaned_model = (model_id or "").strip()
        if not cleaned_model:
            raise ValueError("local_thinking requires a non-empty --local-judge-model.")
        if "accounts/fireworks/" in cleaned_model.lower() or "://" in cleaned_model:
            raise ValueError(f"Refusing non-local model_id for local_thinking: {model_id!r}")
        # Official Qwen3 thinking-mode rec (model-sampling-guidance.md):
        # T=0.6, top_p=0.95, top_k=20, enable_thinking=True (greedy is forbidden; no /no_think).
        payload: dict[str, Any] = {
            "model": cleaned_model,
            "messages": messages,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": True},
            "max_tokens": int(max_tokens) if max_tokens is not None else 2048,
        }
        return endpoint, payload

    if mode == "generate":
        if model_id != QWEN_MODEL_ID:
            raise ValueError(f"Unsupported local $0 model_id: {model_id!r}")
        # Official Qwen3 non-thinking rec (model-sampling-guidance.md):
        # T=0.7, top_p=0.8, top_k=20, enable_thinking=False (greedy is forbidden/not recommended).
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": int(max_tokens) if max_tokens is not None else 2048,
        }
        return endpoint, payload

    raise ValueError(f"Unsupported mode: {mode!r} (expected 'generate' or 'judge_thinking')")


async def call_chat_completion(
    client: httpx.AsyncClient,
    *,
    model_id: str,
    messages: list[dict[str, str]],
    mode: str,
    semaphore: asyncio.Semaphore,
    base_url: str = MINIBOX_BASE_URL,
    max_tokens: int | None = None,
    max_retries: int = 5,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Call local OpenAI-compatible chat endpoint with fail-fast on HTTP 401/402/403/412."""
    url, payload = build_chat_request(
        model_id,
        messages,
        mode=mode,
        base_url=base_url,
        max_tokens=max_tokens,
    )
    headers = {"Content-Type": "application/json"}

    last_err = ""
    for attempt in range(max_retries):
        async with semaphore:
            try:
                resp = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
                if resp.status_code == 200:
                    data = resp.json()
                    choice = data["choices"][0]
                    msg = choice.get("message") or {}
                    content = msg.get("content")
                    if content is None:
                        content = ""
                    reasoning = msg.get("reasoning_content")
                    if reasoning is None:
                        reasoning = msg.get("reasoning")
                    if reasoning is None:
                        reasoning = ""
                    finish_reason = str(choice.get("finish_reason") or "")
                    return {
                        "ok": True,
                        "content": str(content),
                        "reasoning_content": str(reasoning),
                        "finish_reason": finish_reason,
                        "usage": data.get("usage") or {},
                    }
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
                if resp.status_code in FATAL_HTTP_STATUS_CODES:
                    raise FatalAPIError(f"Fatal {last_err}")
                if resp.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    break
            except FatalAPIError:
                raise
            except (httpx.TimeoutException, httpx.TransportError, KeyError, ValueError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"

        backoff = min(20.0, (1.5 ** attempt) + random.uniform(0.1, 0.7))
        await asyncio.sleep(backoff)

    return {
        "ok": False,
        "content": "",
        "reasoning_content": "",
        "finish_reason": "error",
        "error": last_err,
    }


# ---------------------------------------------------------------------------
# Rollout validation & live Source B generation
# ---------------------------------------------------------------------------


def validate_rollout(
    raw_text: str,
    finish_reason: str,
    *,
    min_words: int = 120,
    max_words: int = 1400,
    heldout_ngrams: set[tuple[str, ...]] = frozenset(),
) -> tuple[str | None, str]:
    """Canonicalize and validate a generated rollout; returns (clean_text, reason)."""
    if finish_reason == "length":
        return None, "truncated_finish_length"
    if not raw_text or not raw_text.strip():
        return None, "empty"
    if META_CHATTER_RE.search(raw_text):
        return None, "meta_chatter"
    if hits_safety_filter(raw_text):
        return None, "safety_filter"
    cleaned = canonicalize_text(raw_text)
    if not cleaned:
        return None, "empty_after_canon"
    wc = word_count(cleaned)
    if wc < min_words or wc > max_words:
        return None, "word_bounds"
    if has_source_residue(cleaned):
        return None, "source_residue"
    if heldout_ngrams and overlaps_heldout_ngrams((cleaned,), heldout_ngrams):
        return None, "heldout_overlap"
    # Reject obvious mid-sentence cutoff (no terminal punctuation at end).
    if cleaned[-1] not in '.!?"*\'':
        return None, "unterminated_ending"
    return cleaned, "ok"


async def generate_local_qwen_rollouts(
    briefs: Sequence[BriefSpec],
    *,
    cache_path: Path,
    base_url: str = MINIBOX_BASE_URL,
    qwen_brief_per_genre: int = 10,
    qwen_samples: int = 2,
    minibox_concurrency: int = 4,
) -> dict[str, dict[str, Any]]:
    """Generate (or resume from cache) local `qwen3-14b` rollouts on `minibox:8400` ($0).

    Preserves all already-cached rollouts (including cached `glm-5p3-flash` and
    `inkling-2-small` entries) without ever making remote API calls.
    """
    assert_safe_local_url(base_url)
    cache = load_jsonl_cache(cache_path, "rollout_key")

    qwen_brief_ids: set[str] = set()
    by_genre_seen: Counter[str] = Counter()
    for b in briefs:
        if by_genre_seen[b.genre] < qwen_brief_per_genre:
            qwen_brief_ids.add(b.brief_id)
            by_genre_seen[b.genre] += 1

    jobs: list[tuple[str, BriefSpec, str, int]] = []
    for b in briefs:
        if b.brief_id in qwen_brief_ids:
            for s_idx in range(qwen_samples):
                rkey = f"{b.brief_id}__{MODEL_SHORT_NAME[QWEN_MODEL_ID]}__s{s_idx}"
                if rkey not in cache or not cache[rkey].get("ok"):
                    jobs.append((rkey, b, QWEN_MODEL_ID, s_idx))

    print(
        f"[rollouts] cached={len(cache)} pending_local_qwen={len(jobs)} "
        f"(qwen_briefs={len(qwen_brief_ids)}x{qwen_samples})",
        flush=True,
    )
    if not jobs:
        return cache

    mb_sem = asyncio.Semaphore(minibox_concurrency)
    write_lock = asyncio.Lock()
    done_count = 0
    t0 = time.monotonic()

    async with httpx.AsyncClient() as client:
        async def _run_one(rkey: str, brief: BriefSpec, m_id: str, s_idx: int) -> None:
            nonlocal done_count
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a literary fiction writer. Write vivid, character-driven prose "
                        "that follows the scene brief faithfully. Output only the scene prose "
                        "with no title, heading, or author commentary."
                    ),
                },
                {"role": "user", "content": brief.prompt},
            ]
            res = await call_chat_completion(
                client,
                model_id=m_id,
                messages=messages,
                mode="generate",
                semaphore=mb_sem,
                base_url=base_url,
            )
            record = {
                "rollout_key": rkey,
                "brief_id": brief.brief_id,
                "genre": brief.genre,
                "pov": brief.pov,
                "tense": brief.tense,
                "pacing": brief.pacing,
                "tone": brief.tone,
                "dialogue_weight": brief.dialogue_weight,
                "prose_density": brief.prose_density,
                "model_id": m_id,
                "model_short": MODEL_SHORT_NAME[m_id],
                "sample_idx": s_idx,
                "ok": bool(res.get("ok")),
                "finish_reason": res.get("finish_reason", ""),
                "content": res.get("content", ""),
                "error": res.get("error", ""),
            }
            async with write_lock:
                append_jsonl_record(cache_path, record)
                cache[rkey] = record
                done_count += 1
                if done_count % 40 == 0 or done_count == len(jobs):
                    dt = time.monotonic() - t0
                    print(f"[rollouts] {done_count}/{len(jobs)} done ({dt:.1f}s)", flush=True)

        await asyncio.gather(*(_run_one(rk, b, m, s) for rk, b, m, s in jobs))

    return cache


def build_source_b_candidates(
    briefs: Sequence[BriefSpec],
    rollout_cache: dict[str, dict[str, Any]],
    *,
    max_samples_per_model: int = 3,
    max_len_ratio: float = 1.6,
    heldout_ngrams: set[tuple[str, ...]] = frozenset(),
) -> tuple[list[CandidatePair], dict[str, Any]]:
    """Build same-model sibling pairs and cross-family pairs from validated cached Source B rollouts."""
    valid_by_brief: dict[str, dict[str, list[tuple[int, str, int, bool]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    rollout_drops: Counter[str] = Counter()

    for b in briefs:
        for m_short in CACHED_ROLLOUT_MODELS:
            for s_idx in range(max_samples_per_model):
                rkey = f"{b.brief_id}__{m_short}__s{s_idx}"
                rec = rollout_cache.get(rkey)
                if rec is None:
                    continue
                if not rec.get("ok"):
                    rollout_drops["api_error"] += 1
                    continue
                clean_txt, reason = validate_rollout(
                    str(rec.get("content") or ""),
                    str(rec.get("finish_reason") or ""),
                    heldout_ngrams=heldout_ngrams,
                )
                if clean_txt is None:
                    rollout_drops[reason] += 1
                    continue
                has_cws_prompt = bool(rec.get("pacing"))
                valid_by_brief[b.brief_id][m_short].append(
                    (s_idx, clean_txt, word_count(clean_txt), has_cws_prompt)
                )

    candidates: list[CandidatePair] = []
    pair_drops: Counter[str] = Counter()
    cross_slot_a: Counter[str] = Counter()

    def _add_pair(
        brief: BriefSpec,
        pkey: str,
        subsource: str,
        m_a: str,
        t_a: str,
        w_a: int,
        m_b: str,
        t_b: str,
        w_b: int,
        use_brief_cws: bool,
    ) -> None:
        if t_a == t_b:
            pair_drops["identical"] += 1
            return
        if max(w_a, w_b) / min(w_a, w_b) > max_len_ratio:
            pair_drops["length_ratio"] += 1
            return
        same = m_a == m_b
        if not same and cross_slot_a[m_a] > cross_slot_a[m_b]:
            m_a, m_b = m_b, m_a
            t_a, t_b = t_b, t_a
            w_a, w_b = w_b, w_a
        if not same:
            cross_slot_a[m_a] += 1
        if use_brief_cws:
            pacing, tone, dialogue_weight, prose_density = (
                brief.pacing,
                brief.tone,
                brief.dialogue_weight,
                brief.prose_density,
            )
        else:
            pacing, tone, dialogue_weight, prose_density = infer_cws_axes(t_a, t_b, genre=brief.genre)
        candidates.append(
            CandidatePair(
                pair_key=pkey,
                source_bucket="source_b_live",
                subsource=subsource,
                group_id=f"p1live:{brief.brief_id}",
                prompt=brief.prompt,
                text_a=t_a,
                text_b=t_b,
                model_a=m_a,
                model_b=m_b,
                genre=brief.genre,
                pov=brief.pov,
                tense=brief.tense,
                pacing=pacing,
                tone=tone,
                dialogue_weight=dialogue_weight,
                prose_density=prose_density,
                same_model=same,
                words_a=w_a,
                words_b=w_b,
            )
        )

    for b in briefs:
        m_map = valid_by_brief.get(b.brief_id, {})
        # 1. Same-model sibling pairs (all pairs among samples of the same model on this brief).
        for m_short in CACHED_ROLLOUT_MODELS:
            samps = m_map.get(m_short, [])
            for i in range(len(samps)):
                for j in range(i + 1, len(samps)):
                    si, ti, wi, cws_i = samps[i]
                    sj, tj, wj, cws_j = samps[j]
                    _add_pair(
                        b,
                        f"{b.brief_id}__same__{m_short}__s{si}_s{sj}",
                        "pillar1_live_same_model",
                        m_short,
                        ti,
                        wi,
                        m_short,
                        tj,
                        wj,
                        use_brief_cws=(cws_i and cws_j),
                    )

        # 2. Cross-family pairs (using s0 from each available model; fall back to first valid sample).
        first_valid = {m: samps[0] for m, samps in m_map.items() if samps}
        for m1, m2 in (
            ("glm-5p3-flash", "inkling-2-small"),
            ("glm-5p3-flash", "qwen3-14b"),
            ("inkling-2-small", "qwen3-14b"),
        ):
            if m1 in first_valid and m2 in first_valid:
                s1, t1, w1, cws_1 = first_valid[m1]
                s2, t2, w2, cws_2 = first_valid[m2]
                _add_pair(
                    b,
                    f"{b.brief_id}__cross__{m1}_s{s1}__{m2}_s{s2}",
                    "pillar1_live_cross_family",
                    m1,
                    t1,
                    w1,
                    m2,
                    t2,
                    w2,
                    use_brief_cws=(cws_1 and cws_2),
                )

    stats = {
        "total_candidates": len(candidates),
        "same_model_candidates": sum(1 for c in candidates if c.same_model),
        "cross_family_candidates": sum(1 for c in candidates if not c.same_model),
        "rollout_drops": dict(rollout_drops),
        "pair_drops": dict(pair_drops),
        "by_genre": dict(Counter(c.genre for c in candidates)),
    }
    return candidates, stats


# ---------------------------------------------------------------------------
# Step 3: 2-family bidirectional swap-invariant consensus judging ($0)
# ---------------------------------------------------------------------------

_AB_EXACT_RE = re.compile(
    r"^\s*\*{0,2}(?:(?:final\s+)?(?:verdict|winner|answer|choice)\s*[:\-]?\s*\*{0,2}\s*)?"
    r"(?:(?:passage|response|story|option)\s*[:\-]?\s*)?\*{0,2}([AB])\*{0,2}\s*[.!]*\s*$",
    re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>(.*)$", re.IGNORECASE | re.DOTALL)
_UNMATCHED_CLOSE_THINK_RE = re.compile(r"</think>", re.IGNORECASE)


def extract_thinking_and_content(
    raw_content: str,
    reasoning_content: str = "",
) -> tuple[str, str]:
    """Separate thinking trace from final content for Qwen3 / OpenAI reasoning responses.

    Handles separate `reasoning_content`, inline `<think>...</think>` blocks, pre-opened
    thinking ending in `</think>`, and truncated unclosed `<think>...` tails.
    Returns `(final_content, thinking_text)`.
    """
    thinking_parts: list[str] = []
    if reasoning_content and reasoning_content.strip():
        thinking_parts.append(reasoning_content.strip())

    content = raw_content or ""
    for m in _THINK_BLOCK_RE.finditer(content):
        inner = m.group(1).strip()
        if inner:
            thinking_parts.append(inner)
    content = _THINK_BLOCK_RE.sub("", content)

    close_matches = list(_UNMATCHED_CLOSE_THINK_RE.finditer(content))
    if close_matches:
        last_close = close_matches[-1]
        prefix = re.sub(r"<think>", "", content[: last_close.start()], flags=re.IGNORECASE).strip()
        if prefix:
            thinking_parts.append(prefix)
        content = content[last_close.end() :]

    m_unclosed = _UNCLOSED_THINK_RE.search(content)
    if m_unclosed:
        tail = m_unclosed.group(1).strip()
        if tail:
            thinking_parts.append(tail)
        content = content[: m_unclosed.start()]

    return content.strip(), "\n\n".join(thinking_parts).strip()


def parse_ab_verdict(text: str) -> str | None:
    """Strictly parse a judge verdict into 'A' or 'B', returning None if ambiguous.

    Strips any `<think>...</think>` blocks first, then checks the full cleaned string,
    the last non-empty line (Brief-CoT format), and finally the first non-empty line.
    """
    if not text:
        return None
    cleaned, _ = extract_thinking_and_content(text)
    if not cleaned:
        return None
    m = _AB_EXACT_RE.match(cleaned)
    if m:
        return m.group(1).upper()
    non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not non_empty_lines:
        return None
    m_last = _AB_EXACT_RE.match(non_empty_lines[-1])
    if m_last:
        return m_last.group(1).upper()
    m_first = _AB_EXACT_RE.match(non_empty_lines[0])
    if m_first:
        return m_first.group(1).upper()
    return None


def evaluate_four_way_consensus(
    j1_ab: str | None,
    j1_ba: str | None,
    j2_ab: str | None,
    j2_ba: str | None,
) -> str | None:
    """Return 'A' or 'B' iff both judges agree on the same winner in BOTH (A,B) and (B,A) orders.

    In (A, B) order: 'A' picks item A, 'B' picks item B.
    In (B, A) order: 'A' picks item B, 'B' picks item A.
    """
    if j1_ab == "A" and j1_ba == "B" and j2_ab == "A" and j2_ba == "B":
        return "A"
    if j1_ab == "B" and j1_ba == "A" and j2_ab == "B" and j2_ba == "A":
        return "B"
    return None


def build_judge_messages(prompt: str, passage_a: str, passage_b: str) -> list[dict[str, str]]:
    """Neutral literary-craft pairwise comparison prompt asking for 'A' or 'B' only."""
    return [
        {
            "role": "system",
            "content": (
                "You are an expert fiction editor comparing two passages written for the same prompt. "
                "Judge strictly on literary craft: vivid concrete detail, character voice and subtext, "
                "natural dialogue, pacing, emotional truth, and faithfulness to the prompt. "
                "Ignore length, formatting polish, or melodramatic cliches. "
                "Reply with ONLY a single letter: A or B."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Prompt:\n{prompt}\n\n"
                f"--- Passage A ---\n{passage_a}\n\n"
                f"--- Passage B ---\n{passage_b}\n\n"
                f"Which passage is stronger fiction? Reply with only A or B."
            ),
        },
    ]


def build_judge_messages_brief_cot(
    prompt: str,
    passage_a: str,
    passage_b: str,
) -> list[dict[str, str]]:
    """Brief-CoT pairwise comparison prompt for local Qwen3 thinking-mode judging.

    Asks for 2-4 concise sentences of craft comparison followed by a final line containing
    only 'A' or 'B'. Never includes '/no_think'.
    """
    return [
        {
            "role": "system",
            "content": (
                "You are an expert fiction editor comparing two passages written for the same prompt. "
                "Judge strictly on literary craft: vivid concrete detail, character voice and subtext, "
                "natural dialogue, pacing, emotional truth, and faithfulness to the prompt. "
                "Ignore length, formatting polish, or melodramatic cliches. "
                "Write 2 to 4 concise sentences comparing the two passages on craft, then end on a "
                "new final line containing ONLY a single letter: A or B."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Prompt:\n{prompt}\n\n"
                f"--- Passage A ---\n{passage_a}\n\n"
                f"--- Passage B ---\n{passage_b}\n\n"
                "Compare both passages in 2-4 concise sentences of craft analysis, then output ONLY A or B on the final line."
            ),
        },
    ]


async def _run_resumable_judge_jobs(
    candidates: Sequence[CandidatePair],
    *,
    cache_path: Path,
    key_fn: Callable[[str, str], str],
    call_one: Callable[[str, CandidatePair, str, asyncio.Semaphore], Awaitable[dict[str, Any]]],
    concurrency: int,
    log_tag: str,
    log_every: int,
    banner: str,
    on_before_run: Callable[[], Awaitable[None]] | None = None,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run (or resume from cache) concurrent AB/BA judge calls with crash-safe JSONL persistence."""
    cache = load_jsonl_cache(cache_path, "judgment_key")

    jobs: list[tuple[str, CandidatePair, str]] = []
    for cand in candidates:
        for order in ("AB", "BA"):
            jkey = key_fn(cand.pair_key, order)
            if jkey not in cache or not cache[jkey].get("ok"):
                jobs.append((jkey, cand, order))

    print(
        f"[{log_tag}] {banner} candidates={len(candidates)} "
        f"cached_total={len(cache)} pending_calls={len(jobs)}",
        flush=True,
    )
    t0 = time.monotonic()
    if not jobs:
        return cache, 0.0

    if on_before_run is not None:
        await on_before_run()

    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()
    done_count = 0

    async def _run_one(jkey: str, cand: CandidatePair, order: str) -> None:
        nonlocal done_count
        record = await call_one(jkey, cand, order, sem)
        async with write_lock:
            append_jsonl_record(cache_path, record)
            cache[jkey] = record
            done_count += 1
            if done_count % log_every == 0 or done_count == len(jobs):
                dt = max(1e-6, time.monotonic() - t0)
                pairs_per_min = (done_count / 2.0) / (dt / 60.0)
                print(
                    f"[{log_tag}] {done_count}/{len(jobs)} calls done "
                    f"({dt:.1f}s, {pairs_per_min:.1f} pairs/min)",
                    flush=True,
                )

    await asyncio.gather(*(_run_one(jk, c, o) for jk, c, o in jobs))
    return cache, time.monotonic() - t0


# ---------------------------------------------------------------------------
# Tinker Free ($0) Judge Family 1 (Inkling-2-Mini:peft:65536:free via SDK)
# ---------------------------------------------------------------------------


def assert_safe_tinker_free_model(model_id: str) -> str:
    """Fail-closed guard: allow ONLY ':free' Tinker SDK base_model IDs ($0).

    Never allows paid Tinker model IDs, Tinker Serving URLs, or Fireworks endpoints.
    """
    cleaned = (model_id or "").strip()
    lowered = cleaned.lower()
    if not cleaned:
        raise ValueError("Refusing empty Tinker model_id: tinker_free requires a ':free' model ID.")
    if "://" in cleaned or "api.fireworks.ai" in lowered or "/v1" in lowered:
        raise ValueError(
            f"Refusing remote HTTP/serving endpoint {model_id!r}: tinker_free uses Tinker SDK sample() only."
        )
    if not cleaned.endswith(":free"):
        raise ValueError(
            f"Refusing non-free Tinker model {model_id!r}: tinker_free strictly requires a ':free' model ID."
        )
    return cleaned


def _resolve_env_api_key(env_var: str, env_path: Path | None = None) -> str:
    """Resolve an API key from environment, falling back to repo .env."""
    existing = os.environ.get(env_var, "").strip()
    if existing:
        return existing

    candidates = [env_path] if env_path is not None else [Path.cwd() / ".env", DEFAULT_TINKER_ENV_PATH]
    prefix = f"{env_var}="
    for path in candidates:
        if path is None or not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or not line.startswith(prefix):
                continue
            val = line.split("=", 1)[1].strip().strip('"').strip("'")
            if val:
                os.environ[env_var] = val
                return val

    raise RuntimeError(
        f"{env_var} not found in environment or {env_path or DEFAULT_TINKER_ENV_PATH}."
    )


def resolve_tinker_api_key(env_path: Path | None = None) -> str:
    """Resolve TINKER_API_KEY from environment, falling back to repo .env."""
    return _resolve_env_api_key("TINKER_API_KEY", env_path=env_path)


def make_tinker_judgment_key(pair_key: str, judge_model: str, effort: float, order: str) -> str:
    """Deterministic cache key for (candidate_id, order, judge_model, effort)."""
    return f"{pair_key}__{judge_model}__e{effort:.2f}__{order}"


def extract_inkling_parsed_response(parsed_result: Any) -> tuple[str, str]:
    """Extract (final_text, thinking_text) from a tml_renderers ParseResult."""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    for msg in getattr(parsed_result, "messages", ()) or ():
        content = getattr(msg, "content", None)
        if content is None:
            continue
        cls_name = type(content).__name__
        text_val = getattr(content, "text", None)
        if not isinstance(text_val, str):
            continue
        if cls_name == "Text":
            text_parts.append(text_val)
        elif cls_name == "Thinking":
            thinking_parts.append(text_val)
    return "\n".join(text_parts).strip(), "\n".join(thinking_parts).strip()


def select_stratified_candidates(
    candidates: Sequence[CandidatePair],
    n: int,
    *,
    seed: int = 42,
) -> list[CandidatePair]:
    """Deterministically select `n` candidates stratified across subsource and genre."""
    if n <= 0 or n >= len(candidates):
        return list(candidates)
    rng = random.Random(seed)
    by_sub_genre: dict[str, dict[str, list[CandidatePair]]] = defaultdict(lambda: defaultdict(list))
    for c in candidates:
        by_sub_genre[c.subsource][c.genre].append(c)
    for sub_map in by_sub_genre.values():
        for pool in sub_map.values():
            rng.shuffle(pool)

    subsources = sorted(by_sub_genre.keys())
    genre_order = list(STARVED_GENRES)
    genre_cursors = {sub: 0 for sub in subsources}
    selected: list[CandidatePair] = []

    while len(selected) < n:
        progressed = False
        for sub in subsources:
            if len(selected) >= n:
                break
            sub_map = by_sub_genre[sub]
            all_genres = [g for g in genre_order if g in sub_map] + [
                g for g in sorted(sub_map.keys()) if g not in genre_order
            ]
            if not all_genres:
                continue
            start = genre_cursors[sub] % len(all_genres)
            for offset in range(len(all_genres)):
                g = all_genres[(start + offset) % len(all_genres)]
                if sub_map[g]:
                    selected.append(sub_map[g].pop())
                    genre_cursors[sub] = (start + offset + 1) % len(all_genres)
                    progressed = True
                    break
        if not progressed:
            break
    return selected


class TinkerFreeSampler:
    """Async wrapper around Tinker SDK SamplingClient + Inkling2 renderer ($0 ':free' only)."""

    def __init__(self, *, model_id: str = TINKER_FREE_MODEL_ID, effort: float = 0.2) -> None:
        self.model_id = assert_safe_tinker_free_model(model_id)
        self.effort = float(effort)
        self._service_client: Any = None
        self._sampling_client: Any = None
        self._renderer: Any = None
        self._stop: Any = None

    async def initialize(self) -> None:
        """Lazily import tinker/tml_renderers and create a ':free' SamplingClient."""
        model_id = assert_safe_tinker_free_model(self.model_id)
        resolve_tinker_api_key()

        import tinker
        import tml_renderers.renderers as tr_renderers

        self._renderer = tr_renderers.Inkling2(effort=self.effort)
        self._stop = self._renderer.stop()
        self._service_client = tinker.ServiceClient()
        self._sampling_client = await self._service_client.create_sampling_client(
            base_model=model_id
        )

    async def sample_judge(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 4096,
        max_retries: int = 6,
    ) -> dict[str, Any]:
        """Run one Inkling-2-Mini sample call at T=1.0 with renderer.stop() and parse response."""
        if self._sampling_client is None or self._renderer is None:
            await self.initialize()

        import tinker
        import tml_renderers.chat as tr_chat
        import tml_renderers.parse_errors as tr_parse_errors
        import tml_renderers.tinker as tr_tinker

        tml_msgs: list[Any] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                author = tr_chat.Author(tr_chat.AuthorKind.System)
            elif role == "user":
                author = tr_chat.Author(tr_chat.AuthorKind.User)
            else:
                raise ValueError(f"Unsupported role for TinkerFreeSampler (no assistant prefill): {role!r}")
            tml_msgs.append(tr_chat.Message(tr_chat.Text(m["content"]), author))

        spans, parser = self._renderer.render_for_completion(tml_msgs)
        model_input = tr_tinker.token_spans_to_tinker_model_input(spans)
        params = tinker.types.SamplingParams(
            max_tokens=max_tokens,
            temperature=1.0,
            stop=self._stop,
        )

        fatal_types = tuple(
            cls
            for cls in (
                getattr(tinker, "AuthenticationError", None),
                getattr(tinker, "BillingError", None),
                getattr(tinker, "PermissionDeniedError", None),
            )
            if cls is not None
        )
        rate_limit_cls = getattr(tinker, "RateLimitError", None)
        api_status_cls = getattr(tinker, "APIStatusError", None)

        last_err = ""
        for attempt in range(max_retries):
            try:
                resp = await self._sampling_client.sample(
                    prompt=model_input,
                    num_samples=1,
                    sampling_params=params,
                )
                seq = resp.sequences[0]
                tokens = list(seq.tokens)
                stop_reason = str(seq.stop_reason)
                parse_error = ""
                final_text = ""
                thinking_text = ""
                try:
                    parsed = parser.parse_tokens(tokens)
                    final_text, thinking_text = extract_inkling_parsed_response(parsed)
                except tr_parse_errors.ParseError as exc:
                    parse_error = str(exc)
                return {
                    "ok": True,
                    "content": final_text,
                    "thinking_chars": len(thinking_text),
                    "n_tokens": len(tokens),
                    "finish_reason": stop_reason,
                    "parse_error": parse_error,
                }
            except Exception as exc:
                if isinstance(exc, (ValueError, TypeError)):
                    raise
                status_code = getattr(exc, "status_code", None)
                if fatal_types and isinstance(exc, fatal_types):
                    raise FatalAPIError(f"Fatal Tinker API error: {type(exc).__name__}: {exc}") from exc
                if status_code in FATAL_HTTP_STATUS_CODES:
                    raise FatalAPIError(f"Fatal Tinker HTTP {status_code}: {exc}") from exc
                last_err = f"{type(exc).__name__}: {exc}"
                is_rate_limit = (rate_limit_cls is not None and isinstance(exc, rate_limit_cls)) or status_code == 429
                is_retryable_status = status_code in (408, 409, 429, 500, 502, 503, 504)
                is_unknown_status = (api_status_cls is None or not isinstance(exc, api_status_cls))
                if not (is_rate_limit or is_retryable_status or is_unknown_status):
                    break
                base_wait = (2.0 ** attempt) if is_rate_limit else (1.5 ** attempt)
                backoff = min(30.0, base_wait + random.uniform(0.2, 1.0))
                await asyncio.sleep(backoff)

        return {
            "ok": False,
            "content": "",
            "thinking_chars": 0,
            "n_tokens": 0,
            "finish_reason": "error",
            "parse_error": "",
            "error": last_err,
        }


async def score_candidates_tinker_free(
    candidates: Sequence[CandidatePair],
    *,
    cache_path: Path,
    model_id: str = TINKER_FREE_MODEL_ID,
    effort: float = 0.2,
    max_tokens: int = 4096,
    concurrency: int = 16,
    sampler: Any | None = None,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run (or resume from cache) Tinker Free Inkling-2-Mini AB/BA judging into JSONL cache."""
    model_id = assert_safe_tinker_free_model(model_id)
    active_sampler = sampler

    async def _ensure_sampler() -> None:
        nonlocal active_sampler
        if active_sampler is None:
            active_sampler = TinkerFreeSampler(model_id=model_id, effort=effort)
            await active_sampler.initialize()

    async def _call_one(
        jkey: str, cand: CandidatePair, order: str, sem: asyncio.Semaphore
    ) -> dict[str, Any]:
        pa, pb = (cand.text_a, cand.text_b) if order == "AB" else (cand.text_b, cand.text_a)
        messages = build_judge_messages(cand.prompt, pa, pb)
        async with sem:
            res = await active_sampler.sample_judge(messages, max_tokens=max_tokens)

        final_text = str(res.get("content") or "")
        verdict = parse_ab_verdict(final_text) if res.get("ok") else None
        return {
            "judgment_key": jkey,
            "pair_key": cand.pair_key,
            "candidate_id": cand.pair_key,
            "judge_model": model_id,
            "effort": float(effort),
            "max_tokens": int(max_tokens),
            "order": order,
            "ok": bool(res.get("ok")),
            "finish_reason": str(res.get("finish_reason") or ""),
            "n_tokens": int(res.get("n_tokens") or 0),
            "thinking_chars": int(res.get("thinking_chars") or 0),
            "raw_content": final_text[:128],
            "parse_error": str(res.get("parse_error") or ""),
            "verdict": verdict,
            "error": str(res.get("error") or ""),
        }

    return await _run_resumable_judge_jobs(
        candidates,
        cache_path=cache_path,
        key_fn=lambda pkey, order: make_tinker_judgment_key(pkey, model_id, effort, order),
        call_one=_call_one,
        concurrency=concurrency,
        log_tag="tinker_free",
        log_every=20,
        banner=f"model={model_id} effort={effort:.2f} max_tokens={max_tokens}",
        on_before_run=_ensure_sampler,
    )


# ---------------------------------------------------------------------------
# Fireworks Free ($0) Judge Family 2 (GLM-5.3-Flash via FiretitanServiceClient)
# ---------------------------------------------------------------------------


def assert_safe_fireworks_free_config(
    base_url: str,
    training_tier: str,
    base_model: str,
) -> tuple[str, str, str]:
    """Fail-closed guard: allow ONLY Fireworks serverless free-tier training SDK ($0).

    Strictly requires:
    - `base_url == "https://api.fireworks.ai/training/v1/serverless"` (never `/inference/v1`)
    - `training_tier == "free"`
    - `base_model in FIREWORKS_FREE_ALLOWLIST_MODELS`
    """
    cleaned_url = (base_url or "").strip().rstrip("/")
    cleaned_tier = (training_tier or "").strip()
    cleaned_model = (base_model or "").strip()

    if cleaned_url != FIREWORKS_FREE_BASE_URL:
        raise ValueError(
            f"Refusing Fireworks base_url {base_url!r}: fireworks_free strictly requires "
            f"{FIREWORKS_FREE_BASE_URL!r} (billed /inference/v1 endpoints are forbidden)."
        )
    if cleaned_tier != "free":
        raise ValueError(
            f"Refusing Fireworks training_tier {training_tier!r}: fireworks_free strictly requires 'free'."
        )
    if cleaned_model not in FIREWORKS_FREE_ALLOWLIST_MODELS:
        raise ValueError(
            f"Refusing Fireworks base_model {base_model!r}: must be one of "
            f"{sorted(FIREWORKS_FREE_ALLOWLIST_MODELS)}."
        )
    return cleaned_url, cleaned_tier, cleaned_model


def resolve_fireworks_api_key(env_path: Path | None = None) -> str:
    """Resolve FIREWORKS_API_KEY from environment, falling back to repo .env."""
    return _resolve_env_api_key("FIREWORKS_API_KEY", env_path=env_path)


def make_fireworks_judgment_key(
    pair_key: str,
    judge_model: str,
    reasoning_effort: str,
    order: str,
) -> str:
    """Deterministic cache key for Fireworks free-tier AB/BA judge calls."""
    return f"{pair_key}__{judge_model}__effort_{reasoning_effort}__{order}"


def _validate_glm53_reasoning_effort(reasoning_effort: str) -> str:
    cleaned = (reasoning_effort or "").strip().lower()
    if cleaned not in FIREWORKS_GLM53_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid GLM-5.3-Flash reasoning_effort {reasoning_effort!r}: "
            f"must be one of {FIREWORKS_GLM53_REASONING_EFFORTS}."
        )
    return cleaned


class FireworksFreeSampler:
    """Async wrapper around Fireworks FiretitanServiceClient free-tier serverless sampler ($0).

    Creates a free-tier LoRA training session on `https://api.fireworks.ai/training/v1/serverless`,
    samples base weights via `create_sampling_client(base_model=..., training_client=...)`, and
    releases the training session immediately in `aclose()`.
    """

    def __init__(
        self,
        *,
        base_url: str = FIREWORKS_FREE_BASE_URL,
        training_tier: str = "free",
        base_model: str = FIREWORKS_GLM53_MODEL_ID,
        tokenizer_model: str = FIREWORKS_GLM53_TOKENIZER_ID,
        reasoning_effort: str = "low",
        lora_rank: int = 32,
        lora_alpha: int = 32,
    ) -> None:
        self.base_url, self.training_tier, self.base_model = assert_safe_fireworks_free_config(
            base_url, training_tier, base_model
        )
        self.tokenizer_model = tokenizer_model
        self.reasoning_effort = _validate_glm53_reasoning_effort(reasoning_effort)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = int(lora_alpha)
        self._api_key: str = ""
        self._tokenizer: Any = None
        self._stop_sequences: list[str] = []
        self._service_client: Any = None
        self._training_client: Any = None
        self._sampling_client: Any = None
        self._session_name: str | None = None
        self._closed: bool = False

    async def initialize(self) -> None:
        """Lazily import fireworks.training.sdk + transformers and open a free serverless session."""
        assert_safe_fireworks_free_config(self.base_url, self.training_tier, self.base_model)
        self._api_key = resolve_fireworks_api_key()

        from fireworks.training.sdk import FiretitanServiceClient
        from transformers import AutoTokenizer

        self._tokenizer = await asyncio.to_thread(AutoTokenizer.from_pretrained, self.tokenizer_model)
        self._stop_sequences = ["<|endoftext|>", "<|user|>", "<|observation|>"]

        t0 = time.monotonic()
        self._service_client = FiretitanServiceClient(
            api_key=self._api_key,
            base_url=self.base_url,
        )
        try:
            self._training_client = await asyncio.to_thread(
                self._service_client.create_lora_training_client,
                base_model=self.base_model,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
                train_attn=True,
                train_mlp=False,
                train_unembed=False,
                training_tier=self.training_tier,
            )
            self._session_name = getattr(self._service_client, "training_session_name", None)
            self._sampling_client = await asyncio.to_thread(
                self._service_client.create_sampling_client,
                base_model=self.base_model,
                training_client=self._training_client,
                tokenizer=self._tokenizer,
            )
        except Exception:
            await self.aclose()
            raise

        print(
            f"[fireworks_free] connected {self.base_model} (tier={self.training_tier}, "
            f"session={self._session_name or self._training_client.run_id}) in {time.monotonic() - t0:.1f}s",
            flush=True,
        )

    async def sample_judge(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 4096,
        max_retries: int = 6,
    ) -> dict[str, Any]:
        """Run one GLM-5.3-Flash sample call at T=1.0, top_p=0.95 with HF chat template."""
        if self._sampling_client is None or self._tokenizer is None:
            await self.initialize()

        from fireworks.training.sdk import types

        prompt_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=self.reasoning_effort,
            clear_thinking=True,
        )
        prompt_ids = self._tokenizer.encode(prompt_text, add_special_tokens=False)
        model_input = types.ModelInput.from_ints(prompt_ids)
        params = types.SamplingParams(
            max_tokens=max_tokens,
            temperature=1.0,
            top_p=0.95,
            stop=self._stop_sequences or None,
        )
        prompt_opens_think = prompt_text.rstrip().endswith("<think>")

        last_err = ""
        for attempt in range(max_retries):
            try:
                resp = await self._sampling_client.sample_async(
                    prompt=model_input,
                    num_samples=1,
                    sampling_params=params,
                )
                seq = resp.sequences[0]
                tokens = list(seq.tokens)
                stop_reason = str(getattr(seq, "stop_reason", "") or "")
                decoded = self._tokenizer.decode(tokens, skip_special_tokens=True)
                raw_for_parse = (
                    f"<think>{decoded}"
                    if prompt_opens_think and not decoded.lstrip().startswith("<think>")
                    else decoded
                )
                final_text, thinking_text = extract_thinking_and_content(raw_for_parse)
                return {
                    "ok": True,
                    "content": final_text,
                    "thinking_chars": len(thinking_text),
                    "n_tokens": len(tokens),
                    "finish_reason": stop_reason,
                }
            except Exception as exc:
                if isinstance(exc, (ValueError, TypeError)):
                    raise
                status_code = getattr(exc, "status_code", None)
                if status_code in FATAL_HTTP_STATUS_CODES:
                    raise FatalAPIError(f"Fatal Fireworks HTTP {status_code}: {exc}") from exc
                last_err = f"{type(exc).__name__}: {exc}"
                is_retryable_status = status_code in (None, 408, 409, 429, 500, 502, 503, 504)
                if not is_retryable_status:
                    break
                base_wait = (2.0 ** attempt) if status_code == 429 else (1.5 ** attempt)
                backoff = min(30.0, base_wait + random.uniform(0.2, 1.0))
                await asyncio.sleep(backoff)

        return {
            "ok": False,
            "content": "",
            "thinking_chars": 0,
            "n_tokens": 0,
            "finish_reason": "error",
            "error": last_err,
        }

    async def aclose(self) -> None:
        """Release the Fireworks free-tier training session so 0 active slots remain."""
        if self._closed:
            return
        self._closed = True

        if self._sampling_client is not None:
            try:
                await asyncio.to_thread(self._sampling_client.close)
            except Exception:
                pass

        session_deleted = False
        session_name = self._session_name or (
            getattr(self._service_client, "training_session_name", None)
            if self._service_client is not None
            else None
        )
        if self._service_client is not None:
            try:
                await asyncio.to_thread(self._service_client.delete_training_session)
                session_deleted = True
                print(
                    f"[fireworks_free] deleted training session {session_name or '(active)'}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[fireworks_free] SDK delete_training_session failed ({exc}); trying HTTP DELETE fallback",
                    flush=True,
                )
            try:
                await asyncio.to_thread(self._service_client.close)
            except Exception:
                pass

        if not session_deleted and session_name and self._api_key:
            def _http_delete_session() -> None:
                del_req = urlrequest.Request(
                    f"https://api.fireworks.ai/v1/{session_name}",
                    method="DELETE",
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
                with urlrequest.urlopen(del_req, timeout=15):
                    pass

            try:
                await asyncio.to_thread(_http_delete_session)
                print(
                    f"[fireworks_free] released training session via HTTP DELETE: {session_name}",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[fireworks_free] WARNING: HTTP DELETE fallback failed for {session_name}: {exc}",
                    flush=True,
                )


async def score_candidates_fireworks_free(
    candidates: Sequence[CandidatePair],
    *,
    cache_path: Path,
    base_url: str = FIREWORKS_FREE_BASE_URL,
    training_tier: str = "free",
    model_id: str = FIREWORKS_GLM53_MODEL_ID,
    tokenizer_model: str = FIREWORKS_GLM53_TOKENIZER_ID,
    reasoning_effort: str = "low",
    max_tokens: int = 4096,
    concurrency: int = 16,
    sampler: Any | None = None,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run (or resume from cache) Fireworks free-tier GLM-5.3-Flash AB/BA judging into JSONL cache."""
    base_url, training_tier, model_id = assert_safe_fireworks_free_config(
        base_url, training_tier, model_id
    )
    reasoning_effort = _validate_glm53_reasoning_effort(reasoning_effort)
    active_sampler = sampler
    owns_sampler = sampler is None

    async def _ensure_sampler() -> None:
        nonlocal active_sampler
        if active_sampler is None:
            active_sampler = FireworksFreeSampler(
                base_url=base_url,
                training_tier=training_tier,
                base_model=model_id,
                tokenizer_model=tokenizer_model,
                reasoning_effort=reasoning_effort,
            )
            await active_sampler.initialize()

    async def _call_one(
        jkey: str, cand: CandidatePair, order: str, sem: asyncio.Semaphore
    ) -> dict[str, Any]:
        pa, pb = (cand.text_a, cand.text_b) if order == "AB" else (cand.text_b, cand.text_a)
        messages = build_judge_messages(cand.prompt, pa, pb)
        async with sem:
            res = await active_sampler.sample_judge(messages, max_tokens=max_tokens)

        final_text = str(res.get("content") or "")
        verdict = parse_ab_verdict(final_text) if res.get("ok") else None
        return {
            "judgment_key": jkey,
            "pair_key": cand.pair_key,
            "candidate_id": cand.pair_key,
            "judge_model": model_id,
            "backend": "fireworks_free",
            "training_tier": training_tier,
            "reasoning_effort": reasoning_effort,
            "max_tokens": int(max_tokens),
            "order": order,
            "ok": bool(res.get("ok")),
            "finish_reason": str(res.get("finish_reason") or ""),
            "n_tokens": int(res.get("n_tokens") or 0),
            "thinking_chars": int(res.get("thinking_chars") or 0),
            "raw_content": final_text[:256],
            "verdict": verdict,
            "error": str(res.get("error") or ""),
        }

    try:
        return await _run_resumable_judge_jobs(
            candidates,
            cache_path=cache_path,
            key_fn=lambda pkey, order: make_fireworks_judgment_key(
                pkey, model_id, reasoning_effort, order
            ),
            call_one=_call_one,
            concurrency=concurrency,
            log_tag="fireworks_free",
            log_every=20,
            banner=(
                f"model={model_id} tier={training_tier} effort={reasoning_effort} "
                f"max_tokens={max_tokens} concurrency={concurrency}"
            ),
            on_before_run=_ensure_sampler,
        )
    finally:
        if owns_sampler and active_sampler is not None:
            await active_sampler.aclose()


# ---------------------------------------------------------------------------
# Local Thinking ($0) Judge Family 2 (vLLM Qwen3 with enable_thinking=True)
# ---------------------------------------------------------------------------


def make_local_thinking_judgment_key(pair_key: str, judge_model: str, order: str) -> str:
    """Deterministic cache key for local thinking-mode AB/BA judge calls."""
    return f"{pair_key}__{judge_model}__thinking__{order}"


async def score_candidates_local_thinking(
    candidates: Sequence[CandidatePair],
    *,
    cache_path: Path,
    base_url: str = DEFAULT_LOCAL_JUDGE_URL,
    model_id: str = DEFAULT_LOCAL_THINKING_MODEL_ID,
    max_tokens: int = 2048,
    concurrency: int = 16,
    timeout_s: float = 240.0,
    client: httpx.AsyncClient | None = None,
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run (or resume from cache) local OpenAI-compatible thinking-mode AB/BA judging."""
    # Validate URL and model fail-closed even if no jobs are pending.
    build_chat_request(
        model_id,
        [{"role": "user", "content": "ping"}],
        mode="judge_thinking",
        base_url=base_url,
        max_tokens=max_tokens,
    )

    async def _run_with_client(active_client: httpx.AsyncClient) -> tuple[dict[str, dict[str, Any]], float]:
        async def _call_one(
            jkey: str, cand: CandidatePair, order: str, sem: asyncio.Semaphore
        ) -> dict[str, Any]:
            pa, pb = (cand.text_a, cand.text_b) if order == "AB" else (cand.text_b, cand.text_a)
            messages = build_judge_messages_brief_cot(cand.prompt, pa, pb)
            res = await call_chat_completion(
                active_client,
                model_id=model_id,
                messages=messages,
                mode="judge_thinking",
                semaphore=sem,
                base_url=base_url,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
            )
            final_text, thinking_text = extract_thinking_and_content(
                str(res.get("content") or ""),
                str(res.get("reasoning_content") or ""),
            )
            verdict = parse_ab_verdict(final_text) if res.get("ok") else None
            usage = res.get("usage") or {}
            return {
                "judgment_key": jkey,
                "pair_key": cand.pair_key,
                "candidate_id": cand.pair_key,
                "judge_model": model_id,
                "backend": "local_thinking",
                "max_tokens": int(max_tokens),
                "order": order,
                "ok": bool(res.get("ok")),
                "finish_reason": str(res.get("finish_reason") or ""),
                "n_tokens": int(usage.get("completion_tokens") or 0),
                "thinking_chars": len(thinking_text),
                "raw_content": final_text[:512],
                "verdict": verdict,
                "error": str(res.get("error") or ""),
            }

        return await _run_resumable_judge_jobs(
            candidates,
            cache_path=cache_path,
            key_fn=lambda pkey, order: make_local_thinking_judgment_key(pkey, model_id, order),
            call_one=_call_one,
            concurrency=concurrency,
            log_tag="local_thinking",
            log_every=40,
            banner=f"url={base_url} model={model_id} max_tokens={max_tokens} concurrency={concurrency}",
        )

    if client is not None:
        return await _run_with_client(client)
    async with httpx.AsyncClient() as owned_client:
        return await _run_with_client(owned_client)


def summarize_single_judge_stats(
    candidates: Sequence[CandidatePair],
    judgment_cache: dict[str, dict[str, Any]],
    *,
    judge_model: str,
    effort: float | None = None,
    elapsed_s: float | None = None,
    key_fn: Callable[[str, str], str] | None = None,
) -> dict[str, Any]:
    """Compute parse rate, swap-consistency, A/B bias, and preliminary model win rates for 1 judge."""
    calls_total = len(candidates) * 2
    calls_ok = 0
    calls_parsed = 0
    calls_truncated = 0
    picked_a = 0
    picked_b = 0
    flip_aa = 0
    flip_bb = 0
    pairs_both_parsed = 0
    pairs_swap_consistent = 0

    sub_counts: dict[str, Counter[str]] = defaultdict(Counter)
    genre_counts: dict[str, Counter[str]] = defaultdict(Counter)
    consistent_cross_records: list[dict[str, Any]] = []
    consistent_all_records: list[dict[str, Any]] = []

    def _lookup_key(pair_key: str, order: str) -> str:
        if key_fn is not None:
            return key_fn(pair_key, order)
        if effort is not None:
            return make_tinker_judgment_key(pair_key, judge_model, effort, order)
        return make_local_thinking_judgment_key(pair_key, judge_model, order)

    for cand in candidates:
        r_ab = judgment_cache.get(_lookup_key(cand.pair_key, "AB"))
        r_ba = judgment_cache.get(_lookup_key(cand.pair_key, "BA"))
        sub_counts[cand.subsource]["total"] += 1
        genre_counts[cand.genre]["total"] += 1

        for rec in (r_ab, r_ba):
            if rec and rec.get("ok"):
                calls_ok += 1
                if rec.get("finish_reason") == "length":
                    calls_truncated += 1
                v = rec.get("verdict")
                if v in ("A", "B"):
                    calls_parsed += 1
                    if v == "A":
                        picked_a += 1
                    else:
                        picked_b += 1

        v_ab = r_ab.get("verdict") if r_ab and r_ab.get("ok") else None
        v_ba = r_ba.get("verdict") if r_ba and r_ba.get("ok") else None
        if v_ab in ("A", "B") and v_ba in ("A", "B"):
            pairs_both_parsed += 1
            sub_counts[cand.subsource]["both_parsed"] += 1
            genre_counts[cand.genre]["both_parsed"] += 1
            if (v_ab == "A" and v_ba == "B") or (v_ab == "B" and v_ba == "A"):
                pairs_swap_consistent += 1
                sub_counts[cand.subsource]["swap_consistent"] += 1
                genre_counts[cand.genre]["swap_consistent"] += 1
                if v_ab == "A":
                    cm, rm = cand.model_a, cand.model_b
                else:
                    cm, rm = cand.model_b, cand.model_a
                rec_out = {"chosen_model": cm, "rejected_model": rm}
                consistent_all_records.append(rec_out)
                if cm != rm:
                    consistent_cross_records.append(rec_out)
            elif v_ab == "A" and v_ba == "A":
                flip_aa += 1
            elif v_ab == "B" and v_ba == "B":
                flip_bb += 1

    by_subsource: dict[str, dict[str, Any]] = {}
    for sub, cnt in sorted(sub_counts.items()):
        bp = cnt["both_parsed"]
        sc = cnt["swap_consistent"]
        by_subsource[sub] = {
            "total": cnt["total"],
            "both_parsed": bp,
            "swap_consistent": sc,
            "swap_consistency_over_parsed": round(sc / bp, 4) if bp else 0.0,
            "swap_consistency_over_total": round(sc / cnt["total"], 4) if cnt["total"] else 0.0,
        }

    by_genre: dict[str, dict[str, Any]] = {}
    for g, cnt in sorted(genre_counts.items()):
        bp = cnt["both_parsed"]
        sc = cnt["swap_consistent"]
        by_genre[g] = {
            "total": cnt["total"],
            "both_parsed": bp,
            "swap_consistent": sc,
            "swap_consistency_over_parsed": round(sc / bp, 4) if bp else 0.0,
        }

    total_picked = picked_a + picked_b
    summary: dict[str, Any] = {
        "judge_model": judge_model,
        "total_candidates": len(candidates),
        "calls_total": calls_total,
        "calls_ok": calls_ok,
        "calls_parsed": calls_parsed,
        "parse_rate": round(calls_parsed / calls_total, 4) if calls_total else 0.0,
        "calls_truncated": calls_truncated,
        "truncation_rate": round(calls_truncated / calls_ok, 4) if calls_ok else 0.0,
        "pairs_both_parsed": pairs_both_parsed,
        "pairs_swap_consistent": pairs_swap_consistent,
        "swap_consistency_over_parsed": (
            round(pairs_swap_consistent / pairs_both_parsed, 4) if pairs_both_parsed else 0.0
        ),
        "swap_consistency_over_total": (
            round(pairs_swap_consistent / len(candidates), 4) if candidates else 0.0
        ),
        "ab_position_bias": {
            "picked_a": picked_a,
            "picked_b": picked_b,
            "p_pick_slot_a": round(picked_a / total_picked, 4) if total_picked else 0.5,
            "flip_aa": flip_aa,
            "flip_bb": flip_bb,
        },
        "by_subsource": by_subsource,
        "by_genre": by_genre,
        "preliminary_model_win_rates_cross": _model_win_rates(consistent_cross_records),
        "preliminary_model_win_rates_all": _model_win_rates(consistent_all_records),
    }
    if effort is not None:
        summary["effort"] = float(effort)
    if elapsed_s is not None and elapsed_s > 0:
        summary["elapsed_s"] = round(elapsed_s, 2)
        summary["throughput_pairs_per_min"] = round(len(candidates) / (elapsed_s / 60.0), 2)
    return summary


# ---------------------------------------------------------------------------
# Consensus filtering, generator win-rate balancing, and same-model ratio
# ---------------------------------------------------------------------------


def _balance_cross_model_win_rates(
    records: list[dict[str, Any]],
    *,
    min_pi: float = 0.40,
    max_pi: float = 0.60,
    min_n: int = 20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Drop minimal cross-model records so every model with n >= min_n has win rate in [min_pi, max_pi]."""
    if not records:
        return []
    rng = random.Random(seed)
    pool = list(records)
    rng.shuffle(pool)

    while pool:
        wins: Counter[str] = Counter()
        totals: Counter[str] = Counter()
        genre_counts: Counter[str] = Counter()
        for r in pool:
            cm, rm = r["chosen_model"], r["rejected_model"]
            wins[cm] += 1
            totals[cm] += 1
            totals[rm] += 1
            genre_counts[r["genre"]] += 1

        violators: list[tuple[float, str, str]] = []
        for m, tot in totals.items():
            if tot < min_n:
                continue
            pi = wins[m] / tot
            if pi > max_pi:
                violators.append((pi - max_pi, m, "high"))
            elif pi < min_pi:
                violators.append((min_pi - pi, m, "low"))
        if not violators:
            break

        violators.sort(reverse=True)
        _, bad_m, direction = violators[0]
        # Prefer dropping from the most abundant genre so rarer starved genres stay intact.
        drop_idx: int | None = None
        best_genre_cnt = -1
        for idx, r in enumerate(pool):
            cm, rm = r["chosen_model"], r["rejected_model"]
            if cm == rm:
                continue
            matches = (direction == "high" and cm == bad_m) or (direction == "low" and rm == bad_m)
            if matches and genre_counts[r["genre"]] > best_genre_cnt:
                best_genre_cnt = genre_counts[r["genre"]]
                drop_idx = idx
        if drop_idx is None:
            break
        pool.pop(drop_idx)
    return pool


def _stratified_subsample(
    records: list[dict[str, Any]],
    target: int,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Round-robin subsample across genres to keep all 8 starved genres balanced."""
    if len(records) <= target:
        return list(records)
    rng = random.Random(seed)
    by_genre: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_genre[r["genre"]].append(r)
    for g in by_genre:
        rng.shuffle(by_genre[g])
    genres = sorted(by_genre.keys())
    out: list[dict[str, Any]] = []
    while len(out) < target:
        progressed = False
        for g in genres:
            if len(out) >= target:
                break
            if by_genre[g]:
                out.append(by_genre[g].pop())
                progressed = True
        if not progressed:
            break
    return out


def load_family_judgment_cache(
    cache_path: Path,
    *,
    judge_model_filter: str | None = None,
) -> tuple[dict[tuple[str, str], dict[str, Any]], str]:
    """Load a single-family AB/BA judgment JSONL cache indexed by `(pair_key, order)`.

    Later rows win for the same `(pair_key, order)`. Infers the judge family label from
    the cache's `judge_model`/`judge_id`/`judge_short` field (falling back to filename stem).
    """
    if not cache_path.is_file():
        raise FileNotFoundError(f"Judgment cache not found: {cache_path}")

    by_pair_order: dict[tuple[str, str], dict[str, Any]] = {}
    model_counts: Counter[str] = Counter()
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            pair_key = row.get("pair_key") or row.get("candidate_id")
            order = row.get("order")
            if not isinstance(pair_key, str) or not pair_key or order not in ("AB", "BA"):
                continue
            row_model = str(
                row.get("judge_model") or row.get("judge_id") or row.get("judge_short") or ""
            ).strip()
            if judge_model_filter is not None and row_model != judge_model_filter:
                continue
            by_pair_order[(pair_key, order)] = row
            if row_model:
                model_counts[row_model] += 1

    inferred_label = (
        judge_model_filter
        if judge_model_filter is not None
        else (model_counts.most_common(1)[0][0] if model_counts else cache_path.stem)
    )
    return by_pair_order, inferred_label


def _extract_valid_verdict(row: dict[str, Any] | None) -> str | None:
    if not row or not row.get("ok", True):
        return None
    v = row.get("verdict")
    return v if v in ("A", "B") else None


def _swap_consistent_winner(v_ab: str | None, v_ba: str | None) -> str | None:
    if v_ab == "A" and v_ba == "B":
        return "A"
    if v_ab == "B" and v_ba == "A":
        return "B"
    return None


def assemble_two_family_pairs(
    candidates: Sequence[CandidatePair],
    family1_judgments: dict[tuple[str, str], dict[str, Any]],
    family2_judgments: dict[tuple[str, str], dict[str, Any]],
    *,
    family1_label: str,
    family2_label: str,
    target_same_model_min: float = 0.35,
    target_same_model_max: float = 0.45,
    target_max_pairs: int = 1100,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter candidates to 100% 4-way consensus across two families, then balance & stratify."""
    outcome_counts: Counter[str] = Counter()
    same_verified: list[dict[str, Any]] = []
    cross_verified: list[dict[str, Any]] = []

    f1_both_parsed = 0
    f1_swap_consistent = 0
    f2_both_parsed = 0
    f2_swap_consistent = 0
    both_families_parsed = 0
    both_families_swap_consistent = 0
    cross_family_agreed = 0
    cross_family_disagreed = 0

    for idx, cand in enumerate(candidates):
        v1_ab = _extract_valid_verdict(family1_judgments.get((cand.pair_key, "AB")))
        v1_ba = _extract_valid_verdict(family1_judgments.get((cand.pair_key, "BA")))
        v2_ab = _extract_valid_verdict(family2_judgments.get((cand.pair_key, "AB")))
        v2_ba = _extract_valid_verdict(family2_judgments.get((cand.pair_key, "BA")))

        f1_parsed = v1_ab is not None and v1_ba is not None
        f2_parsed = v2_ab is not None and v2_ba is not None
        winner_f1 = _swap_consistent_winner(v1_ab, v1_ba)
        winner_f2 = _swap_consistent_winner(v2_ab, v2_ba)

        if f1_parsed:
            f1_both_parsed += 1
        if winner_f1 is not None:
            f1_swap_consistent += 1
        if f2_parsed:
            f2_both_parsed += 1
        if winner_f2 is not None:
            f2_swap_consistent += 1
        if f1_parsed and f2_parsed:
            both_families_parsed += 1
        if winner_f1 is not None and winner_f2 is not None:
            both_families_swap_consistent += 1
            if winner_f1 == winner_f2:
                cross_family_agreed += 1
            else:
                cross_family_disagreed += 1

        if None in (v1_ab, v1_ba, v2_ab, v2_ba):
            outcome_counts["missing_or_unparseable"] += 1
            continue

        winner = evaluate_four_way_consensus(v1_ab, v1_ba, v2_ab, v2_ba)
        if winner is None:
            if winner_f1 is None or winner_f2 is None:
                outcome_counts["position_flip"] += 1
            else:
                outcome_counts["cross_judge_disagreement"] += 1
            continue

        outcome_counts["consensus_4way"] += 1
        if winner == "A":
            chosen, rejected = cand.text_a, cand.text_b
            c_model, r_model = cand.model_a, cand.model_b
            c_words, r_words = cand.words_a, cand.words_b
        else:
            chosen, rejected = cand.text_b, cand.text_a
            c_model, r_model = cand.model_b, cand.model_a
            c_words, r_words = cand.words_b, cand.words_a

        rec = {
            "pair_id": f"p1mm_{idx:05d}_{sha256_short(cand.pair_key, 8)}",
            "group_id": cand.group_id,
            "prompt": cand.prompt,
            "chosen": chosen,
            "rejected": rejected,
            "chosen_model": c_model,
            "rejected_model": r_model,
            "chosen_source": "pillar1_multimodel",
            "rejected_source": "pillar1_multimodel",
            "subsource": cand.subsource,
            "source_bucket": cand.source_bucket,
            "genre": cand.genre,
            "pov": cand.pov,
            "tense": cand.tense,
            "pacing": cand.pacing,
            "tone": cand.tone,
            "dialogue_weight": cand.dialogue_weight,
            "prose_density": cand.prose_density,
            "same_model": c_model == r_model,
            "consensus_judges": [family1_label, family2_label],
            "chosen_words": c_words,
            "rejected_words": r_words,
            "delta_words": c_words - r_words,
        }
        if rec["same_model"]:
            same_verified.append(rec)
        else:
            cross_verified.append(rec)

    # Balance cross-model win rates into [0.40, 0.60].
    cross_balanced = _balance_cross_model_win_rates(
        cross_verified, min_pi=0.40, max_pi=0.60, min_n=20, seed=seed
    )

    # Enforce same_model_frac inside [target_same_model_min, target_same_model_max] (aim ~0.40)
    # and cap total at target_max_pairs.
    target_frac = 0.5 * (target_same_model_min + target_same_model_max)
    n_same = len(same_verified)
    n_cross = len(cross_balanced)

    if n_same > 0 and n_cross > 0:
        cur_frac = n_same / (n_same + n_cross)
        if cur_frac < target_same_model_min:
            # Too many cross-model pairs relative to same-model; subsample cross-model.
            max_cross = int(round(n_same * (1.0 - target_frac) / target_frac))
            cross_selected = _stratified_subsample(cross_balanced, max_cross, seed=seed)
            # Re-verify cross-model win rates after subsampling.
            cross_selected = _balance_cross_model_win_rates(
                cross_selected, min_pi=0.40, max_pi=0.60, min_n=20, seed=seed + 1
            )
            same_selected = list(same_verified)
        elif cur_frac > target_same_model_max:
            # Too many same-model pairs; subsample same-model.
            max_same = int(round(n_cross * target_frac / (1.0 - target_frac)))
            same_selected = _stratified_subsample(same_verified, max_same, seed=seed)
            cross_selected = list(cross_balanced)
        else:
            same_selected = list(same_verified)
            cross_selected = list(cross_balanced)
    else:
        same_selected = list(same_verified)
        cross_selected = list(cross_balanced)

    if len(same_selected) + len(cross_selected) > target_max_pairs:
        want_same = min(len(same_selected), int(round(target_max_pairs * target_frac)))
        want_cross = target_max_pairs - want_same
        same_selected = _stratified_subsample(same_selected, want_same, seed=seed + 2)
        cross_selected = _stratified_subsample(cross_selected, want_cross, seed=seed + 3)
        cross_selected = _balance_cross_model_win_rates(
            cross_selected, min_pi=0.40, max_pi=0.60, min_n=20, seed=seed + 4
        )

    # Guard against cross-model win-rate re-balancing pushing same_model_frac above ceiling.
    if same_selected and cross_selected:
        post_frac = len(same_selected) / (len(same_selected) + len(cross_selected))
        if post_frac > target_same_model_max:
            max_same = int(round(len(cross_selected) * target_frac / (1.0 - target_frac)))
            same_selected = _stratified_subsample(same_selected, max_same, seed=seed + 5)

    final_records = same_selected + cross_selected
    random.Random(seed).shuffle(final_records)

    n_cands = len(candidates)
    judge_agreement = {
        "family1": {
            "judge_model": family1_label,
            "pairs_both_parsed": f1_both_parsed,
            "pairs_swap_consistent": f1_swap_consistent,
            "swap_consistency_over_parsed": (
                round(f1_swap_consistent / f1_both_parsed, 4) if f1_both_parsed else 0.0
            ),
            "swap_consistency_over_total": (
                round(f1_swap_consistent / n_cands, 4) if n_cands else 0.0
            ),
        },
        "family2": {
            "judge_model": family2_label,
            "pairs_both_parsed": f2_both_parsed,
            "pairs_swap_consistent": f2_swap_consistent,
            "swap_consistency_over_parsed": (
                round(f2_swap_consistent / f2_both_parsed, 4) if f2_both_parsed else 0.0
            ),
            "swap_consistency_over_total": (
                round(f2_swap_consistent / n_cands, 4) if n_cands else 0.0
            ),
        },
        "both_families_parsed": both_families_parsed,
        "both_families_swap_consistent": both_families_swap_consistent,
        "cross_family_agreed": cross_family_agreed,
        "cross_family_disagreed": cross_family_disagreed,
        "cross_family_agreement_rate": (
            round(cross_family_agreed / both_families_swap_consistent, 4)
            if both_families_swap_consistent
            else 0.0
        ),
        "consensus_4way_yield_over_total": (
            round(cross_family_agreed / n_cands, 4) if n_cands else 0.0
        ),
        "consensus_4way_yield_over_both_parsed": (
            round(cross_family_agreed / both_families_parsed, 4) if both_families_parsed else 0.0
        ),
    }

    stats = {
        "total_candidates": n_cands,
        "consensus_outcomes": dict(outcome_counts),
        "judge_agreement": judge_agreement,
        "same_model_verified": len(same_verified),
        "cross_model_verified": len(cross_verified),
        "cross_model_after_pi_balance": len(cross_balanced),
        "final_total": len(final_records),
        "final_same_model": len(same_selected),
        "final_cross_model": len(cross_selected),
        "final_same_model_frac": (
            round(len(same_selected) / len(final_records), 4) if final_records else 0.0
        ),
    }
    return final_records, stats


def _validate_two_family_cache_paths(
    family1_cache_path: Path,
    family2_cache_path: Path,
) -> None:
    if not family1_cache_path.is_file():
        raise FileNotFoundError(f"Family 1 judgment cache not found: {family1_cache_path}")
    if not family2_cache_path.is_file():
        raise FileNotFoundError(f"Family 2 judgment cache not found: {family2_cache_path}")
    if family1_cache_path.resolve() == family2_cache_path.resolve():
        raise ValueError(
            f"Family 1 and Family 2 cache paths must be distinct (got {family1_cache_path})."
        )


def assemble_two_family_from_caches(
    candidates: Sequence[CandidatePair],
    family1_cache_path: Path,
    family2_cache_path: Path,
    *,
    target_same_model_min: float = 0.35,
    target_same_model_max: float = 0.45,
    target_max_pairs: int = 1100,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load two distinct family judgment JSONL caches and assemble 4-way consensus pairs."""
    _validate_two_family_cache_paths(family1_cache_path, family2_cache_path)

    f1_map, f1_label = load_family_judgment_cache(family1_cache_path)
    f2_map, f2_label = load_family_judgment_cache(family2_cache_path)
    return assemble_two_family_pairs(
        candidates,
        f1_map,
        f2_map,
        family1_label=f1_label,
        family2_label=f2_label,
        target_same_model_min=target_same_model_min,
        target_same_model_max=target_same_model_max,
        target_max_pairs=target_max_pairs,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Manifest & plain-English README rendering
# ---------------------------------------------------------------------------


def _model_win_rates(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    wins: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    for r in records:
        cm, rm = r["chosen_model"], r["rejected_model"]
        wins[cm] += 1
        totals[cm] += 1
        totals[rm] += 1
    out: dict[str, dict[str, Any]] = {}
    for m, tot in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0])):
        out[m] = {
            "wins": wins[m],
            "losses": tot - wins[m],
            "total": tot,
            "pi": round(wins[m] / tot, 4) if tot else 0.5,
        }
    return out


def render_pillar1_readme(
    manifest: dict[str, Any],
    records: Sequence[dict[str, Any]],
) -> str:
    """Render a plain-English README summarizing Pillar 1 pair generation and verification."""
    lines = [
        "# Pillar 1 Multi-Model & Same-Model Fiction Prose Pairs (`pillar1_multimodel_pairs.jsonl`)",
        "",
        "## Overview",
        "",
        "Generated strictly at **$0** across the **8 starved genres** (`mystery`, `historical`, `comedy`, `drama`,",
        "`romance`, `thriller`, `literary`, `horror`) combining **8 model families** (`storyscope:gpt`,",
        "`storyscope:deepseek`, `storyscope:kimi`, `storyscope:gemini`, `storyscope:claude`, `glm-5p3-flash`,",
        "`inkling-2-small`, `qwen3-14b`). Every pair passed **100% 4-way bidirectional swap-invariant consensus**",
        "across two distinct judge families in both `(A, B)` and `(B, A)` orders.",
        "",
        "Compatible directly with `build_deconfounded_prose.py --extra-multimodel-jsonl`.",
        "",
        "## Headline Metrics",
        "",
        f"- **Total consensus-verified pairs:** `{manifest['assembly']['final_total']}`",
        f"- **Same-model sibling pairs:** `{manifest['assembly']['final_same_model']}` "
        f"(`{manifest['assembly']['final_same_model_frac']:.1%}`)",
        f"- **Cross-family pairs:** `{manifest['assembly']['final_cross_model']}`",
        f"- **Distinct model families:** `{len(manifest['model_win_rates'])}`",
        f"- **Length balance `P(chosen > rejected)`:** `{manifest['length_balance']['p_chosen_longer']:.4f}` "
        f"(mean `delta_words={manifest['length_balance']['mean_delta_words']:+.2f}`, "
        f"mean `len_ratio={manifest['length_balance'].get('mean_len_ratio', 1.0):.3f}`)",
        f"- **Held-out eval prompt 8-gram overlap:** `0` (checked `{manifest['heldout_prompt_ngrams_count']}` 8-grams)",
        "",
    ]

    ja = manifest.get("judge_agreement") or manifest.get("assembly", {}).get("judge_agreement")
    if ja:
        f1 = ja["family1"]
        f2 = ja["family2"]
        lines.extend(
            [
                "## Judge Consensus & Cross-Family Agreement",
                "",
                f"- **Family 1 (`{f1['judge_model']}`):** swap consistency "
                f"`{f1['swap_consistency_over_parsed']:.1%}` "
                f"(`{f1['pairs_swap_consistent']}/{f1['pairs_both_parsed']}` parsed pairs)",
                f"- **Family 2 (`{f2['judge_model']}`):** swap consistency "
                f"`{f2['swap_consistency_over_parsed']:.1%}` "
                f"(`{f2['pairs_swap_consistent']}/{f2['pairs_both_parsed']}` parsed pairs)",
                f"- **Cross-family agreement (given both swap-consistent):** "
                f"`{ja['cross_family_agreement_rate']:.1%}` "
                f"(`{ja['cross_family_agreed']}/{ja['both_families_swap_consistent']}`, "
                f"disagreed=`{ja['cross_family_disagreed']}`)",
                f"- **Final 4-way consensus yield:** `{ja['consensus_4way_yield_over_total']:.1%}` "
                f"(`{ja['cross_family_agreed']}/{manifest['assembly']['total_candidates']}` candidates; "
                f"`{manifest['assembly']['final_total']}` kept after win-rate & same-model balancing)",
                "",
            ]
        )

    lines.extend(
        [
            "## Genre Distribution (All 8 Starved Genres)",
            "",
            "| Genre | Total | Same-Model | Cross-Family |",
            "|---|---:|---:|---:|",
        ]
    )
    for g in STARVED_GENRES:
        g_rows = [r for r in records if r["genre"] == g]
        n_same = sum(1 for r in g_rows if r["same_model"])
        lines.append(f"| `{g}` | {len(g_rows)} | {n_same} | {len(g_rows) - n_same} |")

    lines.extend(
        [
            "",
            "## Model Win-Rate Balance",
            "",
            "| Model | Wins | Losses | Total | `pi(g)` |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for m, st in manifest["model_win_rates"].items():
        lines.append(f"| `{m}` | {st['wins']} | {st['losses']} | {st['total']} | {st['pi']:.4f} |")

    lines.extend(["", "## Creative Writing Craft (CWS) Styling Axes", ""])
    for axis_name in ("pacing", "tone", "dialogue_weight", "prose_density"):
        dist = manifest.get("cws_axes", {}).get(axis_name, {})
        summary = ", ".join(f"`{k}`: {v}" for k, v in dist.items())
        lines.append(f"- **{axis_name}:** {summary}")

    lines.extend(
        [
            "",
            "## Subsource Breakdown",
            "",
            "| Subsource | Pairs |",
            "|---|---:|",
        ]
    )
    for sub, cnt in manifest["by_subsource"].items():
        lines.append(f"| `{sub}` | {cnt} |")

    lines.extend(["", "## Sample Pairs", ""])
    shown = 0
    for sub in ("pillar1_storyscope", "pillar1_live_same_model", "pillar1_live_cross_family"):
        ex = next((r for r in records if r["subsource"] == sub), None)
        if ex is None:
            continue
        shown += 1
        lines.extend(
            [
                f"### Example {shown}: `{sub}` (`{ex['genre']}` / `{ex['pov']}`)",
                f"- **models:** chosen `{ex['chosen_model']}` ({ex['chosen_words']}w) vs rejected `{ex['rejected_model']}` ({ex['rejected_words']}w)",
                f"- **consensus judges:** `{', '.join(ex['consensus_judges'])}`",
                f"- **prompt:** {ex['prompt'][:240].replace(chr(10), ' ')}",
                f"- **chosen excerpt:** {ex['chosen'][:260].replace(chr(10), ' ')}...",
                f"- **rejected excerpt:** {ex['rejected'][:260].replace(chr(10), ' ')}...",
                "",
            ]
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main async runner & CLI
# ---------------------------------------------------------------------------


def write_assembled_outputs(
    final_records: Sequence[dict[str, Any]],
    assembly_stats: dict[str, Any],
    *,
    output_jsonl: Path,
    manifest_json: Path,
    readme_md: Path,
    cache_dir: Path,
    seed: int,
    judge_backend: str,
    judge_models: Sequence[str],
    heldout_files: Sequence[str],
    heldout_ngrams_count: int,
    source_a_stats: dict[str, Any],
    source_b_stats: dict[str, Any],
    extra_manifest_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write `pillar1_multimodel_pairs.jsonl`, `pillar1_manifest.json`, and `pillar1_README.md`."""
    n_final = len(final_records)
    n_longer = sum(1 for r in final_records if r["chosen_words"] > r["rejected_words"])
    n_shorter = sum(1 for r in final_records if r["chosen_words"] < r["rejected_words"])
    n_equal = n_final - n_longer - n_shorter
    p_longer = (n_longer + 0.5 * n_equal) / n_final if n_final else 0.5
    mean_delta = sum(r["delta_words"] for r in final_records) / n_final if n_final else 0.0
    ratios = [
        max(r["chosen_words"], r["rejected_words"])
        / max(1, min(r["chosen_words"], r["rejected_words"]))
        for r in final_records
    ]
    mean_len_ratio = sum(ratios) / n_final if n_final else 1.0
    max_len_ratio = max(ratios) if ratios else 1.0

    manifest: dict[str, Any] = {
        "seed": seed,
        "judge_backend": judge_backend,
        "judge_models": list(judge_models),
        "output_jsonl": str(output_jsonl),
        "cache_dir": str(cache_dir),
        "heldout_prompt_files": list(heldout_files),
        "heldout_prompt_ngrams_count": int(heldout_ngrams_count),
        "source_a_storyscope": source_a_stats,
        "source_b_live": source_b_stats,
        "judge_agreement": assembly_stats.get("judge_agreement", {}),
        "assembly": assembly_stats,
        "by_genre": dict(Counter(r["genre"] for r in final_records).most_common()),
        "by_pov": dict(Counter(r["pov"] for r in final_records).most_common()),
        "by_subsource": dict(Counter(r["subsource"] for r in final_records).most_common()),
        "cws_axes": {
            "pacing": dict(Counter(r["pacing"] for r in final_records).most_common()),
            "tone": dict(Counter(r["tone"] for r in final_records).most_common()),
            "dialogue_weight": dict(Counter(r["dialogue_weight"] for r in final_records).most_common()),
            "prose_density": dict(Counter(r["prose_density"] for r in final_records).most_common()),
        },
        "model_win_rates": _model_win_rates(final_records),
        "length_balance": {
            "n": n_final,
            "p_chosen_longer": round(p_longer, 4),
            "n_longer": n_longer,
            "n_shorter": n_shorter,
            "n_equal": n_equal,
            "mean_delta_words": round(mean_delta, 2),
            "mean_len_ratio": round(mean_len_ratio, 4),
            "max_len_ratio": round(max_len_ratio, 4),
        },
    }
    if extra_manifest_fields:
        manifest.update(extra_manifest_fields)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for rec in final_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    readme_md.parent.mkdir(parents=True, exist_ok=True)
    readme_md.write_text(render_pillar1_readme(manifest, final_records), encoding="utf-8")

    print(
        f"[done] wrote {n_final} pairs to {output_jsonl} "
        f"(same_model={assembly_stats['final_same_model']} / {assembly_stats['final_same_model_frac']:.1%})",
        flush=True,
    )
    return manifest


async def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    effective_backend = (
        "assemble_two_family"
        if getattr(args, "assemble_caches", None) is not None
        else args.judge_backend
    )

    f1_cache_path: Path | None = None
    f2_cache_path: Path | None = None
    if effective_backend == "tinker_free":
        assert_safe_tinker_free_model(args.tinker_model)
    elif effective_backend == "fireworks_free":
        assert_safe_fireworks_free_config(
            args.fireworks_base_url, args.fireworks_training_tier, args.fireworks_model
        )
        _validate_glm53_reasoning_effort(args.fireworks_reasoning_effort)
    elif effective_backend == "local_thinking":
        build_chat_request(
            args.local_judge_model,
            [{"role": "user", "content": "ping"}],
            mode="judge_thinking",
            base_url=args.local_judge_url,
            max_tokens=args.local_judge_max_tokens,
        )
    elif effective_backend == "assemble_two_family":
        if getattr(args, "assemble_caches", None) is not None:
            f1_cache_path, f2_cache_path = args.assemble_caches[0], args.assemble_caches[1]
        else:
            f1_cache_path = args.family1_cache or (args.cache_dir / DEFAULT_TINKER_JUDGE_CACHE_NAME)
            f2_cache_path = args.family2_cache or (args.cache_dir / DEFAULT_LOCAL_THINKING_CACHE_NAME)
        _validate_two_family_cache_paths(f1_cache_path, f2_cache_path)
    else:
        raise ValueError(f"Unsupported --judge-backend: {effective_backend!r}")

    heldout_ngrams, heldout_files = load_heldout_prompt_ngrams(
        DEFAULT_HELDOUT_PROMPT_PATHS, ngram_n=8
    )

    # 1. Source A: Cached StoryScope train starved-genre candidates.
    source_a_cands, source_a_stats = load_storyscope_candidates(
        args.storyscope_parquet,
        max_candidates=args.storyscope_candidates,
        heldout_ngrams=heldout_ngrams,
        seed=args.seed,
    )
    print(
        f"[source_a] StoryScope candidates={len(source_a_cands)} by_genre={source_a_stats['by_genre']}",
        flush=True,
    )

    # 2. Source B: 160 deterministic prompt-locked briefs + cached rollouts.
    briefs = build_prompt_locked_briefs()
    for b in briefs:
        if overlaps_heldout_ngrams((b.prompt,), heldout_ngrams):
            raise RuntimeError(f"Generated brief {b.brief_id} overlaps held-out eval prompts!")

    rollouts_cache_path = args.cache_dir / "rollouts_cache.jsonl"
    rollout_cache = load_jsonl_cache(rollouts_cache_path, "rollout_key")
    print(f"[rollouts] reused cache only (loaded={len(rollout_cache)})", flush=True)

    source_b_cands, source_b_stats = build_source_b_candidates(
        briefs,
        rollout_cache,
        heldout_ngrams=heldout_ngrams,
    )
    print(
        f"[source_b] candidates={len(source_b_cands)} "
        f"(same={source_b_stats['same_model_candidates']}, cross={source_b_stats['cross_family_candidates']}) "
        f"rollout_drops={source_b_stats['rollout_drops']}",
        flush=True,
    )

    all_candidates = source_a_cands + source_b_cands
    if args.smoke_test_pairs > 0:
        all_candidates = select_stratified_candidates(
            all_candidates, args.smoke_test_pairs, seed=args.seed
        )
        print(
            f"[smoke_test] selected {len(all_candidates)} stratified candidates "
            f"by_subsource={dict(Counter(c.subsource for c in all_candidates))} "
            f"by_genre={dict(Counter(c.genre for c in all_candidates))}",
            flush=True,
        )

    # 3a. Tinker Free Judge Family 1: cache-only, never overwrite pillar1_multimodel_pairs.jsonl.
    if effective_backend == "tinker_free":
        cache_name = args.judge_cache_name or DEFAULT_TINKER_JUDGE_CACHE_NAME
        tinker_cache_path = args.cache_dir / cache_name
        judgment_cache, elapsed_s = await score_candidates_tinker_free(
            all_candidates,
            cache_path=tinker_cache_path,
            model_id=args.tinker_model,
            effort=args.tinker_effort,
            max_tokens=args.tinker_max_tokens,
            concurrency=args.tinker_concurrency,
        )
        summary = summarize_single_judge_stats(
            all_candidates,
            judgment_cache,
            judge_model=args.tinker_model,
            effort=args.tinker_effort,
            elapsed_s=elapsed_s,
        )
        summary["judge_cache_path"] = str(tinker_cache_path)
        print("[tinker_free] summary:\n" + json.dumps(summary, indent=2), flush=True)
        return summary

    # 3b. Fireworks Free Judge Family 2: cache-only, never overwrite pillar1_multimodel_pairs.jsonl.
    if effective_backend == "fireworks_free":
        cache_name = args.judge_cache_name or DEFAULT_FIREWORKS_GLM53_CACHE_NAME
        fw_cache_path = args.cache_dir / cache_name
        judgment_cache, elapsed_s = await score_candidates_fireworks_free(
            all_candidates,
            cache_path=fw_cache_path,
            base_url=args.fireworks_base_url,
            training_tier=args.fireworks_training_tier,
            model_id=args.fireworks_model,
            tokenizer_model=args.fireworks_tokenizer,
            reasoning_effort=args.fireworks_reasoning_effort,
            max_tokens=args.fireworks_max_tokens,
            concurrency=args.fireworks_concurrency,
        )
        summary = summarize_single_judge_stats(
            all_candidates,
            judgment_cache,
            judge_model=args.fireworks_model,
            effort=None,
            elapsed_s=elapsed_s,
            key_fn=lambda pkey, order: make_fireworks_judgment_key(
                pkey, args.fireworks_model, args.fireworks_reasoning_effort, order
            ),
        )
        summary["judge_cache_path"] = str(fw_cache_path)
        summary["training_tier"] = args.fireworks_training_tier
        summary["reasoning_effort"] = args.fireworks_reasoning_effort
        print("[fireworks_free] summary:\n" + json.dumps(summary, indent=2), flush=True)
        return summary

    # 3c. Local Thinking Judge Family 2: cache-only, never overwrite pillar1_multimodel_pairs.jsonl.
    if effective_backend == "local_thinking":
        cache_name = args.judge_cache_name or DEFAULT_LOCAL_THINKING_CACHE_NAME
        local_thinking_cache_path = args.cache_dir / cache_name
        judgment_cache, elapsed_s = await score_candidates_local_thinking(
            all_candidates,
            cache_path=local_thinking_cache_path,
            base_url=args.local_judge_url,
            model_id=args.local_judge_model,
            max_tokens=args.local_judge_max_tokens,
            concurrency=args.local_judge_concurrency,
        )
        summary = summarize_single_judge_stats(
            all_candidates,
            judgment_cache,
            judge_model=args.local_judge_model,
            effort=None,
            elapsed_s=elapsed_s,
        )
        summary["judge_cache_path"] = str(local_thinking_cache_path)
        summary["local_judge_url"] = args.local_judge_url
        print("[local_thinking] summary:\n" + json.dumps(summary, indent=2), flush=True)
        return summary

    # 3c. Assemble 4-way consensus from two distinct family judgment caches.
    assert f1_cache_path is not None and f2_cache_path is not None
    final_records, assembly_stats = assemble_two_family_from_caches(
        all_candidates,
        f1_cache_path,
        f2_cache_path,
        target_same_model_min=0.35,
        target_same_model_max=0.45,
        target_max_pairs=args.max_output_pairs,
        seed=args.seed,
    )
    ja = assembly_stats["judge_agreement"]
    judge_models = [ja["family1"]["judge_model"], ja["family2"]["judge_model"]]
    print(
        f"[assemble_two_family] f1={judge_models[0]} "
        f"(swap={ja['family1']['swap_consistency_over_parsed']:.1%}) "
        f"f2={judge_models[1]} "
        f"(swap={ja['family2']['swap_consistency_over_parsed']:.1%}) "
        f"cross_agree={ja['cross_family_agreement_rate']:.1%} "
        f"4way_yield={ja['consensus_4way_yield_over_total']:.1%}",
        flush=True,
    )
    return write_assembled_outputs(
        final_records,
        assembly_stats,
        output_jsonl=args.output_jsonl,
        manifest_json=args.manifest_json,
        readme_md=args.readme_md,
        cache_dir=args.cache_dir,
        seed=args.seed,
        judge_backend="assemble_two_family",
        judge_models=judge_models,
        heldout_files=heldout_files,
        heldout_ngrams_count=len(heldout_ngrams),
        source_a_stats=source_a_stats,
        source_b_stats=source_b_stats,
        extra_manifest_fields={
            "family1_cache_path": str(f1_cache_path),
            "family2_cache_path": str(f2_cache_path),
        },
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 100% local $0 consensus-verified Pillar 1 multi-model & same-model fiction prose pairs."
    )
    parser.add_argument("--storyscope-parquet", type=Path, default=DEFAULT_STORYSCOPE_PARQUET)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--manifest-json", type=Path, default=DEFAULT_MANIFEST_JSON)
    parser.add_argument("--readme-md", type=Path, default=DEFAULT_README_MD)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_GEN_CACHE_DIR)
    parser.add_argument(
        "--judge-cache-name",
        type=str,
        default=None,
        help="Override judgment cache filename under --cache-dir (defaults per backend)",
    )
    parser.add_argument("--minibox-url", type=str, default=MINIBOX_BASE_URL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--storyscope-candidates", type=int, default=620)
    parser.add_argument("--qwen-brief-per-genre", type=int, default=10)
    parser.add_argument("--qwen-samples", type=int, default=2)
    parser.add_argument("--minibox-concurrency", type=int, default=4)
    parser.add_argument("--max-output-pairs", type=int, default=1100)
    parser.add_argument(
        "--judge-backend",
        choices=JUDGE_BACKENDS,
        default="assemble_two_family",
        help=(
            "Judge backend: 'tinker_free' ($0 Inkling-2-Mini via SDK), "
            "'fireworks_free' ($0 GLM-5.3-Flash via Fireworks serverless free-tier SDK), "
            "'local_thinking' (local vLLM Qwen3 thinking-mode Judge Family 2), or "
            "'assemble_two_family' (4-way consensus assembly from two family caches)"
        ),
    )
    parser.add_argument(
        "--smoke-test-pairs",
        type=int,
        default=0,
        help="If > 0, judge only N stratified pairs (2N calls) as a swap-consistency smoke test",
    )
    parser.add_argument("--tinker-model", type=str, default=TINKER_FREE_MODEL_ID)
    parser.add_argument("--tinker-effort", type=float, default=0.2)
    parser.add_argument("--tinker-max-tokens", type=int, default=4096)
    parser.add_argument("--tinker-concurrency", type=int, default=16)
    parser.add_argument("--fireworks-model", type=str, default=FIREWORKS_GLM53_MODEL_ID)
    parser.add_argument("--fireworks-tokenizer", type=str, default=FIREWORKS_GLM53_TOKENIZER_ID)
    parser.add_argument("--fireworks-base-url", type=str, default=FIREWORKS_FREE_BASE_URL)
    parser.add_argument("--fireworks-training-tier", type=str, default="free")
    parser.add_argument(
        "--fireworks-reasoning-effort",
        type=str,
        choices=FIREWORKS_GLM53_REASONING_EFFORTS,
        default="low",
    )
    parser.add_argument("--fireworks-max-tokens", type=int, default=4096)
    parser.add_argument("--fireworks-concurrency", type=int, default=16)
    parser.add_argument(
        "--local-judge-url",
        type=str,
        default=DEFAULT_LOCAL_JUDGE_URL,
        help="Local OpenAI-compatible server base URL for --judge-backend local_thinking",
    )
    parser.add_argument(
        "--local-judge-model",
        type=str,
        default=DEFAULT_LOCAL_THINKING_MODEL_ID,
        help="Model ID exposed by local vLLM server for --judge-backend local_thinking",
    )
    parser.add_argument(
        "--local-judge-max-tokens",
        type=int,
        default=2048,
        help="Max completion tokens for --judge-backend local_thinking",
    )
    parser.add_argument(
        "--local-judge-concurrency",
        type=int,
        default=16,
        help="Concurrent requests for --judge-backend local_thinking",
    )
    parser.add_argument(
        "--assemble-caches",
        nargs=2,
        type=Path,
        default=None,
        metavar=("FAMILY1_CACHE", "FAMILY2_CACHE"),
        help=(
            "Assemble 4-way consensus pairs from two family judgment JSONL caches "
            "(implies --judge-backend assemble_two_family and --skip-rollout-generation)"
        ),
    )
    parser.add_argument(
        "--family1-cache",
        type=Path,
        default=None,
        help=f"Family 1 cache for assemble_two_family (default: <cache-dir>/{DEFAULT_TINKER_JUDGE_CACHE_NAME})",
    )
    parser.add_argument(
        "--family2-cache",
        type=Path,
        default=None,
        help=f"Family 2 cache for assemble_two_family (default: <cache-dir>/{DEFAULT_LOCAL_THINKING_CACHE_NAME})",
    )
    parser.add_argument(
        "--skip-rollout-generation",
        action="store_true",
        help="Reuse existing rollouts_cache.jsonl without calling local rollout endpoints",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    asyncio.run(run_pipeline(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

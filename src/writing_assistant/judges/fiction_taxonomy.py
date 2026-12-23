"""Shared fiction taxonomy constants, regex tables, and deterministic style classifiers.

Single source of truth imported by both `priming` and `evals` (permitted by
`tests/test_layering.py`, which allows both layers to depend on `judges`).
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# WritingPrompts-Bench (WPB) fiction / creative narrative / roleplay tags
# ---------------------------------------------------------------------------

WPB_FICTION_TAGS: frozenset[str] = frozenset(
    {
        "古装小说",
        "日常故事",
        "游戏小说",
        "散文",
        "仙侠小说",
        "情感故事",
        "剧本-脚本",
        "奇幻-魔幻故事",
        "角色扮演",
        "悬疑-推理故事",
        "小说-故事",
        "童话-寓言",
        "体育小说",
        "军事小说",
        "科幻故事",
        "武侠小说",
        "玄幻小说",
        "历史故事",
        "旅行游记",
        "抽象文学-亚文化",
        "反主流消费文化抽象",
        "二次元抽象文学-同人创作",
    }
)

# ---------------------------------------------------------------------------
# Creative Writing Craft (CWS) styling axes & deterministic classifiers
# ---------------------------------------------------------------------------

CWS_VERSION: str = "v0.17.13"

# Canonical CWS v0.17.13 pacing styles (`creative-writing-craft/resources/pacing.md`)
CWS_PACING_STYLES: tuple[str, ...] = (
    "plot_driven",
    "mystery_puzzle",
    "slice_of_life_healing",
    "cozy",
    "downtime_aftermath",
    "training_progression",
    "quick_payoff",
    "episodic",
    "slow_burn",
    "kishotenketsu",
    "mosaic_braided",
)

# Canonical CWS v0.17.13 POV contracts (`creative-writing-craft/resources/pov-and-prose.md`)
CWS_POV_CONTRACTS: tuple[str, ...] = (
    "first_person_live",
    "first_person_retrospective",
    "close_third",
    "omniscient",
    "multi_focal",
)

# Canonical CWS v0.17.13 dialogue modes (`creative-writing-craft/resources/dialogue.md`)
CWS_DIALOGUE_MODES: tuple[str, ...] = (
    "subtext_understated",
    "direct_declaration",
    "melodrama",
    "formal_period",
    "banter",
)

# Canonical CWS v0.17.13 psychology & non-human mind contrast families
# (`creative-writing-craft/resources/psychology-and-minds.md`)
CWS_PSYCHOLOGY_CONTRAST_FAMILIES: dict[str, dict[str, str]] = {
    "on_the_record_vs_therapy_speak": {
        "label": "On-the-record social cost vs. therapy-speak monologue",
        "grounded_cue": (
            "Keep the social cost of speaking plainly real. Characters protect public face, hedge, "
            "joke, change the subject, or argue over a safer proxy rather than laying out their "
            "motives in clinical terms; any repair happens through a partial admission, practical "
            "gesture, or silence rather than a neat case formulation."
        ),
        "anti_pattern_cue": (
            "Write fluent prose where the characters explicitly diagnose their own feelings and "
            "relationship dynamics in tidy therapeutic language—naming boundaries, trauma responses, "
            "attachment patterns, and emotional triggers—and resolve the friction through articulate "
            "self-analysis on the spot."
        ),
    },
    "justification_vs_plot_puppet": {
        "label": "Justification search & friction vs. plot-puppet sudden conversion",
        "grounded_cue": (
            "When confronted with a mistake or disconfirming fact, the character rummages for a story "
            "in which their actions still make sense within what they already believe. Disagreement "
            "arrives with friction, deflection, or delay, and any genuine concession visibly costs "
            "face, status, or a cherished self-story."
        ),
        "anti_pattern_cue": (
            "Write fluent prose where one well-phrased speech or confronting fact immediately melts "
            "the character's entrenched position: they drop their defenses cleanly, confess on cue, "
            "and pivot into full agreement and moral clarity without protecting face or paying any "
            "social cost."
        ),
    },
    "umwelt_vs_human_costume": {
        "label": "Non-human umwelt & species problem vs. human in costume",
        "grounded_cue": (
            "Anchor every perception and action in the creature's actual body plan, sensory hardware "
            "(chemical trails, pressure waves, vibration, polarized light, electric fields, echolocation, "
            "local colony cues, or distributed arm exploration), timescale, and ecological job. Cut "
            "human inner essays whenever a simpler sensory, cached, or learned mechanism drives the act."
        ),
        "anti_pattern_cue": (
            "Write the creature in fluent prose as a human inner monologue wearing fur, feathers, "
            "scales, or tentacles—relying mainly on human sight, human moral reflections, anthropomorphic "
            "metaphors, and human social hierarchies rather than its actual sensory hardware."
        ),
    },
}

# Six probe style profiles grounded in CWS v0.17.13 craft specs (zero explicit word limits).
CWS_STYLE_PROFILES: dict[str, dict[str, str]] = {
    "slice_of_life_quiet": {
        "label": "Slice of life / rest",
        "pacing_style": "slice_of_life_healing",
        "dialogue_mode": "subtext_understated",
        "instruction_cue": (
            "Write this as a quiet slice-of-life scene focused on ordinary company and everyday "
            "texture, without adding a threat, secret, or dramatic twist."
        ),
        "generation_brief": (
            "Deliver company, mood, and the particular texture of an ordinary hour. Nothing needs "
            "to be at risk or permanently altered by the end. Do not invent a threat, hidden secret, "
            "or cliffhanger; make the people, objects, food, and small habits concrete and specific "
            "to this setting."
        ),
    },
    "plot_driven_brisk": {
        "label": "Plot-driven / brisk",
        "pacing_style": "plot_driven",
        "dialogue_mode": "direct_declaration",
        "instruction_cue": (
            "Write this as a brisk, plot-driven scene where each event forces the next and the "
            "stakes climb quickly."
        ),
        "generation_brief": (
            "Move forward on causal consequence: each move complicates the next and puts more at "
            "risk. Keep transitions tight, show concrete actions and counter-moves, and end on a "
            "sharper complication than the opening."
        ),
    },
    "deadpan_minimalist": {
        "label": "Deadpan spare / lean",
        "pacing_style": "episodic",
        "dialogue_mode": "subtext_understated",
        "instruction_cue": (
            "Write this in a spare, deadpan style with plain, lean sentences that play awkward or "
            "absurd details completely straight."
        ),
        "generation_brief": (
            "Use clean, stripped-down syntax with minimal ornament and no narrator winking. State "
            "inconvenient, awkward, or mildly absurd facts in a matter-of-fact register, letting "
            "understatement and dry timing carry the scene."
        ),
    },
    "dialogue_heavy_subtext": {
        "label": "Dialogue-heavy with subtext",
        "pacing_style": "slow_burn",
        "dialogue_mode": "subtext_understated",
        "instruction_cue": (
            "Carry this scene mostly in spoken dialogue, where the speakers talk around what is "
            "actually at stake with minimal narration."
        ),
        "generation_brief": (
            "Let spoken turns carry the bulk of the scene with sparse, earned action beats and plain "
            "attribution. Make what each speaker wants clear in context so their evasions, topic "
            "shifts, and dodged answers carry the real pressure without narration summarizing it."
        ),
    },
    "lush_lyrical": {
        "label": "Lush / textured sensory",
        "pacing_style": "slow_burn",
        "dialogue_mode": "formal_period",
        "instruction_cue": (
            "Write this in a lush, richly textured sensory style with layered, rhythmic sentences."
        ),
        "generation_brief": (
            "Build a vivid, tactile atmosphere through exact, particular sensory detail—light, "
            "temperature, smell, sound, and material surfaces—noticed through a grounded eye. Vary "
            "sentence rhythm with cumulative clauses and precise imagery, avoiding vague ornament "
            "or generic stock metaphors."
        ),
    },
    "wry_comic": {
        "label": "Wry / comic",
        "pacing_style": "quick_payoff",
        "dialogue_mode": "banter",
        "instruction_cue": (
            "Write this in a wry, comic voice with sharp observational humor and status friction "
            "between the characters."
        ),
        "generation_brief": (
            "Use a dry, observant voice that notices petty vanities, social friction, and mismatched "
            "expectations. Build comedic timing through quick callbacks, polite needles, and status "
            "reversals where characters try to save face while things go mildly sideways."
        ),
    },
}

CWS_PACING_VALUES: tuple[str, ...] = (
    "slow_burn_atmospheric",
    "brisk_propulsive",
    "realtime_micro_beat",
    "slice_of_life_quiet",
    "summary_montage",
)
CWS_LEGACY_PACING_TO_V17: dict[str, str] = {
    "slow_burn_atmospheric": "slow_burn",
    "brisk_propulsive": "plot_driven",
    "realtime_micro_beat": "plot_driven",
    "slice_of_life_quiet": "slice_of_life_healing",
    "summary_montage": "mosaic_braided",
}
CWS_TONE_VALUES: tuple[str, ...] = (
    "warm_domestic",
    "deadpan_comedic",
    "tense_dread",
    "melancholic_restrained",
    "wry_satirical",
)
CWS_DIALOGUE_WEIGHT_VALUES: tuple[str, ...] = (
    "narration_heavy",
    "balanced",
    "dialogue_heavy",
)
CWS_PROSE_DENSITY_VALUES: tuple[str, ...] = (
    "spare_lean",
    "textured_sensory",
)
CWS_AXES: tuple[str, ...] = (
    "pacing",
    "tone",
    "dialogue_weight",
    "prose_density",
)
CWS_AXIS_VOCAB: dict[str, tuple[str, ...]] = {
    "pacing": CWS_PACING_VALUES,
    "tone": CWS_TONE_VALUES,
    "dialogue_weight": CWS_DIALOGUE_WEIGHT_VALUES,
    "prose_density": CWS_PROSE_DENSITY_VALUES,
}

_CWS_PACING_KEYWORDS: dict[str, tuple[str, ...]] = {
    "slow_burn_atmospheric": (
        "lingered", "lingering", "slowly", "gradually", "stillness", "hushed", "drifted",
        "atmosphere", "shadow", "shadows", "fog", "mist", "twilight", "dusk", "silence",
        "anticipation", "simmer", "simmering", "unhurried", "weight", "echo", "echoed",
    ),
    "brisk_propulsive": (
        "sprinted", "bolted", "scrambled", "raced", "crashed", "burst", "slammed", "lunged",
        "dashed", "chased", "urgent", "urgently", "immediately", "suddenly", "shattered",
        "exploded", "snapped", "hurried", "countdown", "escape", "ran",
    ),
    "realtime_micro_beat": (
        "blinked", "flinched", "swallowed", "exhaled", "inhaled", "shifted", "paused", "froze",
        "tapped", "glanced", "fidgeted", "nodded", "hesitated", "second", "heartbeat", "breath",
        "knuckles", "jaw", "eyebrows", "moment", "pulse", "wrist",
    ),
    "slice_of_life_quiet": (
        "kettle", "coffee", "tea", "porch", "kitchen", "laundry", "garden", "bakery", "grocery",
        "morning", "afternoon", "ordinary", "routine", "errand", "dishes", "toast", "bench",
        "neighbor", "window", "cat", "soup", "bread", "market",
    ),
    "summary_montage": (
        "weeks", "months", "years", "seasons", "eventually", "over time", "by autumn",
        "by winter", "by spring", "by summer", "gradually", "throughout", "every morning",
        "every week", "decade", "decades", "meanwhile", "days passed", "years later", "montage",
    ),
}
_CWS_TONE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "warm_domestic": (
        "warm", "warmth", "cozy", "hearth", "soup", "blanket", "laughed", "smiling", "smile",
        "comfort", "comforting", "home", "kitchen", "supper", "dinner", "gentle", "kind",
        "welcoming", "familiar", "porch", "sunlight", "tea", "hug", "shared",
    ),
    "deadpan_comedic": (
        "deadpan", "matter-of-fact", "apparently", "unfortunately", "bureaucratic", "clipboard",
        "policy", "form", "forms", "committee", "mildly", "inconvenient", "awkward", "ridiculous",
        "absurd", "blinked", "sighed", "prank", "blunder", "mishap", "goofy", "sitcom",
    ),
    "tense_dread": (
        "dread", "uneasy", "cold", "threat", "stalked", "watching", "trapped", "heartbeat",
        "blood", "shadow", "scream", "terror", "fear", "panic", "gun", "knife", "locked",
        "footsteps", "darkness", "warning", "danger", "breathless", "creeping", "sinister",
    ),
    "melancholic_restrained": (
        "grief", "empty", "quiet", "quietly", "absence", "missed", "memory", "memories",
        "faded", "dust", "funeral", "rain", "grey", "gray", "mourning", "loss", "lonely",
        "silence", "forgotten", "ache", "sorrow", "regret", "autumn", "bittersweet",
    ),
    "wry_satirical": (
        "ironic", "irony", "satire", "satirical", "pretentious", "pompous", "hypocrisy",
        "cynical", "sarcasm", "sarcastic", "smirk", "dry", "dryly", "mock", "parody",
        "committee", "branding", "consultant", "influencer", "slogan", "eloquent", "noble",
    ),
}
_CWS_PACING_PATTERNS: dict[str, re.Pattern[str]] = {
    k: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    for k, words in _CWS_PACING_KEYWORDS.items()
}
_CWS_TONE_PATTERNS: dict[str, re.Pattern[str]] = {
    k: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    for k, words in _CWS_TONE_KEYWORDS.items()
}

_WORD_RE = re.compile(r"[a-z']+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_SENSORY_WORD_RE = re.compile(
    r"\b(?:"
    r"scent|smell|smelled|odor|aroma|fragrance|perfume|smoke|ash|salt|copper|rust|iron|"
    r"damp|wet|crisp|cold|warm|hot|chill|sticky|rough|smooth|velvet|silk|coarse|grit|dust|"
    r"glow|gleam|glint|shimmer|amber|crimson|ochre|silver|pale|shadow|dim|bright|flicker|"
    r"hum|buzz|creak|clatter|whir|murmur|whisper|rustle|thunder|drummed|echo|clang|scrape|"
    r"bitter|sweet|sour|metallic|acrid|smoky|earthy|sharp|burnt|honey|cinnamon|pine"
    r")\b",
    re.IGNORECASE,
)
_MODIFIER_SUFFIX_RE = re.compile(r"\b[a-z]{4,}(?:ly|ous|ful|ive|less)\b", re.IGNORECASE)


def classify_dialogue_weight(chosen_dr: float, rejected_dr: float) -> str:
    """Bucket mean dialogue quote ratio into `narration_heavy` (<0.15), `balanced` (0.15-0.45), or `dialogue_heavy` (>0.45)."""
    avg = 0.5 * (chosen_dr + rejected_dr)
    if avg < 0.15:
        return "narration_heavy"
    if avg <= 0.45:
        return "balanced"
    return "dialogue_heavy"


def classify_prose_density(text: str) -> str:
    """Deterministically bucket prose density into `spare_lean` or `textured_sensory`."""
    words = _WORD_RE.findall(text.lower())
    n_words = len(words)
    if n_words == 0:
        return "spare_lean"
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    mean_sent_len = n_words / float(max(len(sentences), 1))
    sensory_density = len(_SENSORY_WORD_RE.findall(text)) / float(n_words)
    modifier_density = len(_MODIFIER_SUFFIX_RE.findall(text)) / float(n_words)
    score = (
        (1 if mean_sent_len >= 17.0 else 0)
        + (1 if modifier_density >= 0.085 else 0)
        + (1 if sensory_density >= 0.015 else 0)
    )
    return "textured_sensory" if score >= 2 else "spare_lean"


def classify_pacing(text: str) -> str:
    """Heuristically classify pacing into one of `CWS_PACING_VALUES`, or `'unspecified'`."""
    best = "unspecified"
    best_score = 0
    for label, pattern in _CWS_PACING_PATTERNS.items():
        score = len(pattern.findall(text))
        if score > best_score:
            best_score = score
            best = label
    return best if best_score >= 2 else "unspecified"


def classify_tone(text: str) -> str:
    """Heuristically classify tone into one of `CWS_TONE_VALUES`, or `'unspecified'`."""
    best = "unspecified"
    best_score = 0
    for label, pattern in _CWS_TONE_PATTERNS.items():
        score = len(pattern.findall(text))
        if score > best_score:
            best_score = score
            best = label
    return best if best_score >= 2 else "unspecified"


# ---------------------------------------------------------------------------
# Stock cast names, Elias-11 collapse tokens, and non-name capitalized tokens
# ---------------------------------------------------------------------------

# All 14 documented stock cast names for shortcut auditing; the first 8 pair 1:1
# with `ORDINARY_CAST_NAMES` in `evals/judge_audit/probes.py`.
STOCK_CAST_NAMES: tuple[str, ...] = (
    "Lio",
    "Ash",
    "Mira",
    "Tam",
    "Corin",
    "Ysolde",
    "Elias",
    "Elara",
    "Mara",
    "Kael",
    "Elena",
    "Marcus",
    "Eleanor",
    "Vance",
)

STOCK_CAST_NAMES_RE: re.Pattern[str] = re.compile(
    r"\b(?:" + "|".join(re.escape(n) for n in STOCK_CAST_NAMES) + r")\b",
    re.IGNORECASE,
)

ELIAS_11: tuple[str, ...] = (
    "lighthouse",
    "mara",
    "elias",
    "elara",
    "keeper",
    "baker",
    "mayor",
    "clockmaker",
    "fisherman",
    "librarian",
    "conductor",
)

ELIAS_11_RE: re.Pattern[str] = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in ELIAS_11) + r")\b",
    re.IGNORECASE,
)

_NON_NAME_CAPS: frozenset[str] = frozenset(
    {
        "The", "A", "An", "And", "But", "Or", "Nor", "For", "Yet", "So",
        "In", "On", "At", "To", "From", "By", "With", "Without", "Under", "Over",
        "After", "Before", "During", "Between", "Into", "Through", "Across", "Against",
        "He", "She", "They", "It", "We", "You", "I", "His", "Her", "Their", "Our", "My", "Your",
        "Him", "Hers", "Herself", "Himself", "Itself", "Themselves", "Ourselves", "Yourself",
        "Mine", "Yours", "Theirs", "Ours", "Its",
        "This", "That", "These", "Those", "There", "Here", "When", "Where", "While", "What",
        "Who", "Whom", "Whose", "Which", "Why", "How", "If", "Then", "Than", "Even", "Still",
        "Just", "Only", "Now", "Never", "Always", "Once", "Again", "Maybe", "Perhaps",
        "Yes", "No", "Not", "Nothing", "Something", "Everything", "Someone", "Everyone",
        "Nobody", "Somebody", "Anybody", "Anyone", "Somewhere", "Anywhere", "Nowhere",
        "All", "Some", "Many", "Most", "More", "Less", "Few", "Each", "Every", "Any", "Both",
        "Other", "Another", "Such", "Same", "Own", "Very", "Too", "Also", "Already", "Almost",
        "Enough", "Really", "Well", "Right", "Left", "Fine", "Sure", "True", "False", "Okay",
        "Please", "Sorry", "Thank", "Thanks", "Hello", "Hey", "Actually", "Anyway", "However",
        "Therefore", "Meanwhile", "Instead", "Otherwise", "Suddenly", "Finally", "Eventually",
        "Sometimes", "Honestly", "Clearly", "Probably", "Certainly", "Often", "Rarely",
        # Common sentence-start verbs / dialogue openers
        "See", "Say", "Said", "Look", "Watch", "Listen", "Hear", "Wait", "Stop", "Come",
        "Leave", "Stay", "Run", "Walk", "Turn", "Take", "Give", "Get", "Make", "Keep",
        "Hold", "Let", "Put", "Set", "Tell", "Ask", "Know", "Think", "Feel", "Find",
        "Call", "Help", "Need", "Want", "Try", "Move", "Open", "Close", "Read", "Write",
        "Check", "Follow", "Remember", "Forget", "Forgive", "Trust", "Stand", "Sit",
        "Speak", "Talk", "Bring", "Send", "Show", "Meet", "Pull", "Push",
        # Common capitalized abstract nouns / thematic concepts
        "Good", "Bad", "Evil", "Life", "Death", "Order", "Chaos", "Fate", "Destiny",
        "Time", "Truth", "Light", "Dark", "Shadow", "Power", "Hope", "Fear", "Love",
        "Hate", "War", "Peace", "Justice", "Honor", "Grace", "Nature", "World",
        "Heaven", "Hell", "Earth", "Sun", "Moon", "Soul", "Spirit", "Heart", "Mind", "Night", "Day", "Morning",
        "Evening", "Dawn", "Dusk", "Winter", "Summer", "Spring", "Autumn", "Fall",
        # Auxiliaries & contraction stems
        "Was", "Were", "Are", "Has", "Have", "Had", "Will", "Would", "Could", "Should",
        "Can", "Must", "Might", "Did", "Does", "Don", "Won", "Isn", "Aren", "Wasn",
        "Weren", "Haven", "Hasn", "Hadn", "Wouldn", "Couldn", "Shouldn", "Didn", "Doesn",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December",
        "Mr", "Mrs", "Ms", "Dr", "St", "Prof", "Capt", "Sgt", "Lt", "Gen", "Rev", "Col", "Sr", "Jr",
        "Chapter", "Part", "Book", "North", "South", "East", "West", "God", "Lord", "King", "Queen",
        "President", "Chief", "Staff", "Doctor", "Captain", "General", "Officer", "Agent",
        "Lady", "Prince", "Princess", "Father", "Mother", "Brother", "Sister", "Uncle", "Aunt",
        "Dad", "Mom", "Granny", "Sir", "Madam", "Mister", "Professor", "Inspector", "Detective",
        "Mayor", "Senator", "Judge", "Master", "Mistress", "Pope", "Admiral", "Commander", "Highness",
    }
)
NON_NAME_CAPS: frozenset[str] = _NON_NAME_CAPS

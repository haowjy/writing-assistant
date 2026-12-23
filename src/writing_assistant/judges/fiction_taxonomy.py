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

CWS_PACING_VALUES: tuple[str, ...] = (
    "slow_burn_atmospheric",
    "brisk_propulsive",
    "realtime_micro_beat",
    "slice_of_life_quiet",
    "summary_montage",
)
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

"""Build the Balanced OOD-Transfer RL Prompt Mix (`rl_mix_v1`).

Curates a stratified, leak-free, word-limit-free RL prompt pool across four
writing surfaces (40% fresh_draft, 25% continue_scene, 20% edit_draft,
15% cowrite_turn) with balanced POV, register, length band, and >=3 surface
templates per task type.

Run:
    uv run python -m writing_assistant.evals.prompts_v2.build_rl_mix
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Default paths & ratios
# ---------------------------------------------------------------------------

DATA_ROOT = Path("/data/jimyao/research/writing-assistant")
DEFAULT_OUTPUT_DIR = DATA_ROOT / "prompts-v2" / "rl_mix_v1"
DEFAULT_CACHE_DIR = DATA_ROOT / "creative-priming" / "v0" / "judge" / "cache"
JUDGE_DIR = DEFAULT_CACHE_DIR.parent
DEFAULT_TRAIN_PAIRS = JUDGE_DIR / "data-v3-deconfounded" / "train_pairs.jsonl"
DEFAULT_CASCADE_DIR = DATA_ROOT / "fireworks-cascade"
DEFAULT_HELDOUT_PROSE = Path(__file__).resolve().parent / "prose.jsonl"
DEFAULT_HELDOUT_COWRITER = DATA_ROOT / "prompts-v2" / "cowriter.jsonl"
DEFAULT_HELDOUT_LONGFORM = Path(__file__).resolve().parents[1] / "longform_structural" / "prompts_3k_5k.jsonl"
DEFAULT_HELDOUT_PAIRS = tuple(
    JUDGE_DIR / dataset / f"{split}_pairs.jsonl"
    for dataset in ("data-v3", "data-v3-deconfounded")
    for split in ("val", "calib")
)

TASK_RATIOS: dict[str, float] = {
    "fresh_draft": 0.40,
    "continue_scene": 0.25,
    "edit_draft": 0.20,
    "cowrite_turn": 0.15,
}

# ---------------------------------------------------------------------------
# Gate regexes
# ---------------------------------------------------------------------------

WORD_LIMIT_RE = re.compile(
    r"(?:"
    r"\b\d[\d,]*\s*(?:–|-|—|to)\s*\d[\d,]*\s*words?\b"
    r"|\b(?:at\s+least|about|under|over|around|roughly|approximately|nearly|"
    r"maximum(?:\s+of)?|minimum(?:\s+of)?|max(?:\s+of)?|min(?:\s+of)?|"
    r"no\s+more\s+than|no\s+fewer\s+than|up\s+to)\s+\d[\d,]*\s*words?\b"
    r"|\b\d[\d,]*\s*\+?\s*words?\b"
    r")",
    re.IGNORECASE,
)

# Exact Elias-11 collapse tokens from build_prose.py.
ELIAS_11_RE = re.compile(
    r"\b(lighthouse|mara|elias|elara|keeper|baker|mayor|clockmaker|fisherman|librarian|conductor)\b",
    re.IGNORECASE,
)

TAXONOMY_TAG_RE = re.compile(
    r"(?:\b(?:polti|motif|trope)\s*:|\((?:polti|motif|trope)\))",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_REDDIT_TAG_RE = re.compile(r"^(?:\[(?:WP|EU|TT|CW|RF|SP|MP|OT)\]\s*)+", re.IGNORECASE)
_DISALLOWED_REDDIT_RE = re.compile(r"^\[(?:IP|PI|PM|MOD|META)\]", re.IGNORECASE)
_URL_RE = re.compile(r"https?://|www\.|imgur\.com|reddit\.com", re.IGNORECASE)

# WPB tags that represent fiction, creative narrative, or roleplay.
WPB_FICTION_TAGS = frozenset(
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

WPB_TAG_TO_GENRE: dict[str, str] = {
    "古装小说": "historical",
    "历史故事": "historical",
    "日常故事": "literary",
    "散文": "literary",
    "情感故事": "romance",
    "奇幻-魔幻故事": "fantasy",
    "玄幻小说": "fantasy",
    "仙侠小说": "fantasy",
    "武侠小说": "fantasy",
    "童话-寓言": "fantasy",
    "游戏小说": "fantasy",
    "科幻故事": "science_fiction",
    "悬疑-推理故事": "mystery",
    "军事小说": "thriller",
    "剧本-脚本": "literary",
    "角色扮演": "fantasy",
}

LAMP_EDIT_GUIDANCE: dict[str, str] = {
    "Awkward Word Choice and Phrasing": "replace awkward phrasing with natural, concrete word choices",
    "Poor Sentence Structure": "tighten clunky sentence structures and vary sentence rhythm",
    "Cliche": "cut clichés and stock phrasing in favor of specific, earned images",
    "Unnecessary Exposition": "trim unnecessary exposition and let action and detail carry the subtext",
    "Lack of Specificity and Detail": "ground abstract moments in sharper sensory and physical detail",
    "Purple Prose": "strip overwrought purple prose down to cleaner, more restrained language",
    "Tense Inconsistency": "fix tense inconsistencies while preserving the narrator's voice",
    "Punctuation": "clean up punctuation so the pacing lands cleanly",
}


class GateViolationError(RuntimeError):
    """Raised when one or more hard build-time gates fail."""


# ---------------------------------------------------------------------------
# Text normalization & cleaning helpers
# ---------------------------------------------------------------------------


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def prompt_hash(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()


def word_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def clean_cascade_prompt(text: str) -> str:
    """Strip explicit word limits and raw taxonomy tags from cascade prompts."""
    out = text
    # Strip trailing/embedded revision length mandates like "—the revised draft must be at least 377 words."
    out = re.sub(
        r"(?:—|--|-|,|;)?\s*the\s+revised\s+draft\s+must\s+be\s+at\s+least\s+\d[\d,]*\s*words?\.?",
        "",
        out,
        flags=re.IGNORECASE,
    )
    # Strip parenthetical word counts like "(at least 800 words)" or "(328 words)"
    out = re.sub(
        r"\s*\([^)]*\b\d[\d,]*\s*(?:(?:–|-|—|to)\s*\d[\d,]*\s*)?\+?\s*words?[^)]*\)",
        "",
        out,
        flags=re.IGNORECASE,
    )
    # Strip standalone or clause-level word-count phrases
    out = re.sub(
        r"(?:,\s*)?(?:maybe|roughly|around|about|at\s+least|under|over|minimum(?:\s+of)?|maximum(?:\s+of)?|to)?\s*"
        r"\b\d[\d,]*\s*(?:(?:–|-|—|to)\s*\d[\d,]*\s*)?\+?\s*words?\b(?:\s*[,;:])?",
        " ",
        out,
        flags=re.IGNORECASE,
    )
    # Strip raw taxonomy tags like "polti:", "motif:", "trope:", "(polti)", "(motif)", "(trope)"
    out = re.sub(r"\b(?:polti|motif|trope)\s*:\s*", "", out, flags=re.IGNORECASE)
    out = re.sub(
        r"\s*\((?:polti|motif|trope|social friction|fictional tradition|genre|myth or folklore|culture|world detail|setting|character)\)",
        "",
        out,
        flags=re.IGNORECASE,
    )
    # Tidy leftover punctuation and whitespace
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r",\s*,+", ",", out)
    out = re.sub(r"\.\s*and\s+", ". ", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def truncate_excerpt(text: str, min_words: int = 160, max_words: int = 340) -> str | None:
    """Take a clean opening excerpt from a longer story without cutting mid-sentence."""
    text = text.strip()
    words = text.split()
    if len(words) < min_words + 60:
        return None
    # Prefer breaking on a paragraph boundary inside [min_words, max_words]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    acc: list[str] = []
    acc_words = 0
    for para in paragraphs:
        pw = len(para.split())
        if acc_words + pw <= max_words:
            acc.append(para)
            acc_words += pw
            if acc_words >= min_words:
                break
        else:
            break
    if acc and acc_words >= min_words and acc_words < len(words) - 30:
        return "\n\n".join(acc)
    # Fallback: sentence boundary within [min_words, max_words]
    clipped = " ".join(words[:max_words])
    m = list(re.finditer(r"[.!?][\"'\u201d]?(?:\s|$)", clipped))
    for match in reversed(m):
        cand = clipped[: match.end()].strip()
        if len(cand.split()) >= min_words:
            return cand
    return None


# ---------------------------------------------------------------------------
# Workspace & notes-only filtering helpers
# ---------------------------------------------------------------------------

_NON_PROSE_CASCADE_KINDS = frozenset(
    {
        "build_world",
        "worldbuilding",
        "kb_update",
        "notes",
        "outline",
        "plan",
        "critique",
    }
)

_NOTES_ONLY_PROMPT_RE = re.compile(
    r"(?:"
    r"\b(?:research/|concepts/|people/|series-arc\.md|pitch\.md)"
    r"|\bmake\s+it\s+a\s+new\s+note\b"
    r"|\bnew\s+note\s+next\s+to\b"
    r"|\blink\s+it\s+from\b"
    r"|\bupdate\s+(?:the\s+)?(?:kb/|wiki\b)"
    r"|\bwrite\s+a\s+(?:wiki|kb|worldbuilding|canon|timeline|character)\s+note\b"
    r"|\b(?:create|add|save\s+(?:it|that|this)\s+as)\s+a\s+(?:new\s+)?note\b"
    r"|\bwritten\s+down\s+as\s+rules,\s*not\s+atmosphere\b"
    r"|\bsnag\s+in\s+the\s+notes\b"
    r"|\bnotes\s+to\s+stop\s+contradicting\b"
    r"|\bmy\s+notes\s+are\s+behind\s+it\b"
    r"|\bin\s+the\s+old\s+outline\b"
    r"|\broom\s+critique\b"
    r"|\bput\s+on\s+your\s+showrunner\s+hat\b"
    r"|\boutline\s*/\s*plan\b"
    r")",
    re.IGNORECASE,
)

_LOCAL_FILE_REF_RE = re.compile(
    r"(?:"
    r"`(?:manuscript|kb|chat|lorebook|research|\d+-?[a-z]+)/[^`]+`"
    r"|`[^`\s]+\.md`"
    r"|\b(?:manuscript|kb|lorebook|research)/[\w./-]+"
    r")",
    re.IGNORECASE,
)


def _is_notes_only_cowrite_prompt(prompt: str, kind: str) -> bool:
    if kind.lower() in _NON_PROSE_CASCADE_KINDS:
        return True
    return bool(_NOTES_ONLY_PROMPT_RE.search(prompt))


def _references_local_files(prompt: str) -> bool:
    return bool(_LOCAL_FILE_REF_RE.search(prompt))


def _parse_cascade_files(raw: Any) -> dict[str, str] | None:
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()} if raw else None
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, dict) and parsed:
            return {str(k): str(v) for k, v in parsed.items()}
    return None


# ---------------------------------------------------------------------------
# Deterministic 4-axis (+ genre) heuristic taggers (zero LLM calls)
# ---------------------------------------------------------------------------

ALL_GENRES: tuple[str, ...] = (
    "science_fiction",
    "fantasy",
    "horror",
    "mystery",
    "thriller",
    "historical",
    "romance",
    "literary",
)

# Copied locally to preserve the `priming` / `evals` layering boundary (`tests/test_layering.py`).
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

# Natural phrasing cues drawn from CWS craft resources (zero word limits, zero craft jargon).
_CWS_PACING_CUES: dict[str, str] = {
    "slow_burn_atmospheric": "Let anticipation build through small shifts, near misses, and what goes unsaid.",
    "brisk_propulsive": "Keep events moving briskly so each turn causes or complicates the next.",
    "realtime_micro_beat": "Stay close to the immediate moment and follow each small shift as it happens.",
    "slice_of_life_quiet": "Let ordinary texture, good company, and particular everyday details carry the scene.",
    "summary_montage": "Move smoothly across passing stretches of time, settling in only for the turning moments.",
}
_CWS_TONE_CUES: dict[str, str] = {
    "warm_domestic": "Keep the mood warm, unhurried, and grounded in everyday comfort.",
    "deadpan_comedic": "Play the awkward or absurd facts completely straight without winking at the joke.",
    "tense_dread": "Let quiet pressure gather beneath the surface through concrete detail and silence.",
    "melancholic_restrained": "Keep the feeling plain and understated rather than spelling out the loss.",
    "wry_satirical": "Carry a dry, observant edge through close attention to small contradictions.",
}
_CWS_DIALOGUE_WEIGHT_CUES: dict[str, str] = {
    "narration_heavy": "Let close narration, action, and silence carry most of the scene.",
    "balanced": "Weave spoken lines naturally alongside narration and physical tasks.",
    "dialogue_heavy": "Let conversation, interruptions, and shifting silences drive the scene.",
}
_CWS_PROSE_DENSITY_CUES: dict[str, str] = {
    "spare_lean": "Use lean, plain sentences with only the details that earn their place.",
    "textured_sensory": "Ground the room in rich, particular sensory detail and varied sentence rhythm.",
}

_CWS_PACING_PATTERNS: dict[str, re.Pattern[str]] = {
    "slow_burn_atmospheric": re.compile(
        r"\b(lingered|lingering|slowly|stillness|hushed|atmosphere|shadow|shadows|fog|mist|"
        r"twilight|dusk|silence|anticipation|simmer|unhurried|echo|echoed)\b",
        re.I,
    ),
    "brisk_propulsive": re.compile(
        r"\b(sprinted|bolted|scrambled|raced|crashed|burst|slammed|lunged|dashed|chased|"
        r"urgent|immediately|suddenly|shattered|exploded|snapped|hurried|countdown|escape|ran)\b",
        re.I,
    ),
    "realtime_micro_beat": re.compile(
        r"\b(blinked|flinched|swallowed|exhaled|inhaled|shifted|paused|froze|tapped|glanced|"
        r"nodded|hesitated|second|heartbeat|breath|knuckles|jaw|moment|pulse|wrist)\b",
        re.I,
    ),
    "slice_of_life_quiet": re.compile(
        r"\b(kettle|coffee|tea|porch|kitchen|laundry|garden|grocery|morning|afternoon|"
        r"ordinary|routine|errand|dishes|toast|bench|neighbor|window|soup|bread|market)\b",
        re.I,
    ),
    "summary_montage": re.compile(
        r"\b(weeks|months|years|seasons|eventually|over time|by autumn|by winter|by spring|"
        r"by summer|gradually|throughout|every morning|every week|decade|meanwhile|montage)\b",
        re.I,
    ),
}
_CWS_TONE_PATTERNS: dict[str, re.Pattern[str]] = {
    "warm_domestic": re.compile(
        r"\b(warm|warmth|cozy|hearth|soup|blanket|laughed|smiling|smile|comfort|comforting|"
        r"home|kitchen|supper|dinner|gentle|kind|familiar|porch|sunlight|tea|hug)\b",
        re.I,
    ),
    "deadpan_comedic": re.compile(
        r"\b(deadpan|matter-of-fact|apparently|unfortunately|bureaucratic|clipboard|policy|"
        r"committee|mildly|inconvenient|awkward|ridiculous|absurd|prank|blunder|mishap|sitcom)\b",
        re.I,
    ),
    "tense_dread": re.compile(
        r"\b(dread|uneasy|cold|threat|stalked|watching|trapped|heartbeat|blood|shadow|scream|"
        r"terror|fear|panic|gun|knife|locked|footsteps|darkness|warning|danger|creeping|sinister)\b",
        re.I,
    ),
    "melancholic_restrained": re.compile(
        r"\b(grief|empty|quiet|quietly|absence|missed|memory|memories|faded|dust|funeral|rain|"
        r"grey|gray|mourning|loss|lonely|silence|forgotten|ache|sorrow|regret|autumn|bittersweet)\b",
        re.I,
    ),
    "wry_satirical": re.compile(
        r"\b(ironic|irony|satire|satirical|pretentious|pompous|hypocrisy|cynical|sarcasm|"
        r"sarcastic|smirk|dry|dryly|mock|parody|branding|consultant|slogan)\b",
        re.I,
    ),
}
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_SENSORY_WORD_RE = re.compile(
    r"\b(scent|smell|smelled|odor|aroma|smoke|ash|salt|copper|rust|iron|damp|wet|crisp|cold|"
    r"warm|hot|chill|sticky|rough|smooth|velvet|silk|coarse|grit|dust|glow|gleam|glint|"
    r"shimmer|amber|crimson|silver|pale|shadow|dim|bright|flicker|hum|buzz|creak|clatter|"
    r"whir|murmur|whisper|rustle|thunder|echo|clang|scrape|bitter|sweet|sour|metallic|acrid)\b",
    re.I,
)
_MODIFIER_SUFFIX_RE = re.compile(r"\b[a-z]{4,}(?:ly|ous|ful|ive|less)\b", re.I)
_WORD_LOWER_RE = re.compile(r"[a-z']+")

_GENRE_KEYWORDS: list[tuple[str, re.Pattern[str]]] = [
    (
        "science_fiction",
        re.compile(
            r"\b(spaceship|starship|orbital|planet|alien|android|cyborg|ai\b|robot|colony|"
            r"time\s+travel\w*|timeline|quantum|cybernetic|mars|galaxy|ftl|wormhole|dystopi\w+|clone|"
            r"sci-?fi|spacecraft|astronaut|terraforming|interstellar|cryosleep|nanobot\w*|simulation|uplift\w*|"
            r"future|apocalyps\w*|post-?apocalypt\w*|bunker|asteroid|lunar|moon\s+base|nebula|warp|"
            r"spacesuit|cockpit|mech|drone|server\s+farm|artificial\s+intelligence|sentient|neural|hologram|"
            r"mutant|radiation|virus|plague|cryo|teleporter|teleportation|portal|multiverse)\b",
            re.I,
        ),
    ),
    (
        "fantasy",
        re.compile(
            r"\b(magic\w*|wizard|witch|dragon|sword|kingdom|throne|spell|curse|elf|elves|dwarf|dwarves|"
            r"demon|angel|gods?\b|prophecy|alchemy|alchemist|guild|realm|sorcer\w+|necromanc\w+|vampire|fae|faerie|"
            r"fairy|goblin|orc|troll|mage|archmage|mana|rune\w*|enchant\w*|grimoire|familiar|phoenix|griffin|"
            r"jianghu|sect|cultivat\w+|immortal|supernatural|werewolf|shapeshifter|mystic\w*|ritual|"
            r"reaper|grim\s+reaper|underworld|heaven|hell\b|devil|satan|archangel|pantheon|deity|shrine|"
            r"chosen\s+one|quest|tavern|adventurer|dungeon|paladin|cleric|rogue|druid|warlock|bard)\b",
            re.I,
        ),
    ),
    (
        "horror",
        re.compile(
            r"\b(haunt\w*|ghost|corpse|monster|creeping|blood\s+curdl\w*|nightmare|asylum|eldritch|"
            r"possess\w*|stalker|graveyard|crypt|dread|unearthly|parasite|teeth|zombie\w*|undead|"
            r"scream\w*|shriek|blood|bleeding|flesh|rot\w*|decay\w*|skull|skeleton|bone\w*|coffin|grave|"
            r"cemetery|morgue|mortuary|horror|terrifying|terror|horrif\w*|macabre|sinister|grotesque|"
            r"skinwalker|wendigo|mimic|cannibal|cult\b|sacrifice|exorcism|poltergeist|apparition|phantom|wraith|ghoul)\b",
            re.I,
        ),
    ),
    (
        "mystery",
        re.compile(
            r"\b(detective|murder|crime|clue|suspect|investigat\w*|alibi|forensic|constable|"
            r"disappear\w*|missing\s+person|interrogat\w*|whodunit|case\s+file|witness|homicide|"
            r"coroner|autopsy|inspector|sheriff|police|precinct|cold\s+case|solve|mystery|unsolved|"
            r"evidence|fingerprint|motive|culprit|perpetrator|victim|crime\s+scene|body\s+found|"
            r"disappearance|vanish\w*|riddle|cipher|secret\s+code|ledger|discrepanc\w*|missing\s+child|"
            r"private\s+eye|sleuth|scotland\s+yard|bloodstain|testimony|verdict)\b",
            re.I,
        ),
    ),
    (
        "thriller",
        re.compile(
            r"\b(assassin|spy|espionage|hostage|ransom|cartel|smuggl\w*|blackmail|sniper|"
            r"fugitive|conspiracy|bounty|heist|hitman|sabotage|undercover|syndicate|mafia|mob\b|"
            r"mercenary|operativ\w*|agent|cia|fbi|mi6|kgb|interpol|extraction|ambush|bomb|detonat\w*|"
            r"terrorist|kidnap\w*|abduct\w*|chase|pursuit|double\s+cross|mole|traitor|whistleblower|"
            r"safehouse|dead\s+drop|wiretap|surveillance|intercept|gunpoint|standoff|getaway|escape\s+route|"
            r"on\s+the\s+run|wanted\s+man|contract\s+kill\w*|poison\w*|threaten\w*|extortion|fixer)\b",
            re.I,
        ),
    ),
    (
        "historical",
        re.compile(
            r"\b(1[0-9]{3}s?|19[0-5]\d|medieval|victorian|empire|roman|dynasty|war\s+front|"
            r"trench\w*|colonial|regency|samurai|knight|feudal|century|telegraph|siege|"
            r"wwi|wwii|world\s+war|civil\s+war|revolution\w*|monarch\w*|emperor|empress|tsar|czar|pharaoh|"
            r"viking|norse|ottoman|byzantine|renaissance|enlightenment|industrial|frontier|pioneer|cowboy|"
            r"western|saloon|stagecoach|steam\s+train|locomotive|carriage|horse-?drawn|musket|cannon|"
            r"bayonet|cavalry|legion|gladiator|senate|guildhall|parchment|quill|lantern|cobblestone|"
            r"plantation|prohibition|speakeasy|depression-?era|dust\s+bowl|1920s|1930s|1940s|1800s|1700s)\b",
            re.I,
        ),
    ),
    (
        "romance",
        re.compile(
            r"\b(soulmate|wedding|marriage|divorce|lover|heartbreak|first\s+love|fianc\w+|"
            r"romance|dating|kiss\w*|crush|betroth\w*|courting|bride|groom|honeymoon|anniversary|"
            r"boyfriend|girlfriend|husband|wife|ex-?boyfriend|ex-?girlfriend|ex-?husband|ex-?wife|"
            r"proposal|propose\w*|engagement|ring|altar|vows|blush\w*|affection|longing|yearning|"
            r"tender|intimate|infatuat\w*|suitor|matchmak\w*|blind\s+date|love\s+letter|love\s+story|"
            r"confess\w*\s+(?:her|his|my|their)\s+love|fall\w*\s+in\s+love|unrequited|forbidden\s+love)\b",
            re.I,
        ),
    ),
    (
        "literary",
        re.compile(
            r"\b(grief|mourning|estrang\w*|inheritance|family\s+dinner|hometown|nostalg\w*|memory|memories|"
            r"childhood|adolescen\w*|aging|elderly|nursing\s+home|funeral|will\b|estate|orchard|"
            r"apartment|suburb\w*|commut\w*|office|quiet|silence|kitchen\s+table|porch|rain|autumn|winter|"
            r"sibling\w*|brother|sister|mother|father|daughter|son|grandfather|grandmother|widow\w*|"
            r"regret|forgiv\w*|reconcil\w*|ordinary|mundane|solitude|loneliness|melancholy|bittersweet|"
            r"letter|diary|journal|photograph|album|heirloom|moving\s+out|goodbye|farewell)\b",
            re.I,
        ),
    ),
]


def classify_genre(text: str, hint: str | None = None) -> str:
    if hint and hint in ALL_GENRES:
        return hint
    for genre, pat in _GENRE_KEYWORDS:
        if pat.search(text):
            return genre
    return "general"


_FIRST_PERSON_CUE_RE = re.compile(
    r"\b(first[\s-]person|from\s+(?:my|your|their\s+own)\s+perspective|narrate\s+as\s+i|"
    r"i\s+(?:am|was|have|had|walked|stood|looked|sat|felt|knew|thought|lean|step|open))\b",
    re.I,
)
_THIRD_OMNI_CUE_RE = re.compile(
    r"\b(omniscient|third[\s-]person\s+omniscient|multiple\s+(?:perspectives|households|viewpoints)|"
    r"follow\s+the\s+day\s+through\s+several)\b",
    re.I,
)
_THIRD_LIMITED_CUE_RE = re.compile(
    r"\b(close\s+third|third[\s-]person\s+(?:limited|close|past|present)|third[\s-]person)\b",
    re.I,
)
_SECOND_OR_RP_RE = re.compile(r"\b(you\s+are|you're|roleplay|in\s+character|stay\s+in\s+character)\b", re.I)


def classify_pov(text: str, excerpt: str | None = None) -> str:
    """Deterministically infer POV from prompt instructions or passage pronouns."""
    if _THIRD_OMNI_CUE_RE.search(text):
        return "third_omniscient"
    if _THIRD_LIMITED_CUE_RE.search(text):
        return "third_limited"
    if re.search(r"\bfirst[\s-]person\b", text, re.I):
        return "first_person"

    body = excerpt if excerpt else text
    # Strip dialogue quotes before counting narrator pronouns
    narration = re.sub(r'"[^"]*"|\u201c[^\u201d]*\u201d', " ", body)
    first_cnt = len(re.findall(r"\b(?:I|I'm|I've|I'd|I'll|my|me|myself)\b", narration))
    third_cnt = len(re.findall(r"\b(?:he|she|him|her|his|hers|himself|herself)\b", narration, re.I))
    if first_cnt >= 3 and first_cnt >= third_cnt:
        return "first_person"
    if third_cnt >= 4 and third_cnt > first_cnt * 1.5:
        return "third_limited"
    if _FIRST_PERSON_CUE_RE.search(text):
        return "first_person"
    if _SECOND_OR_RP_RE.search(text):
        return "first_person"
    return "unconstrained"


def classify_register(
    text: str,
    *,
    is_roleplay: bool = False,
    source_type: str | None = None,
    excerpt: str | None = None,
) -> str:
    if is_roleplay or re.search(r"\b(roleplay|in[\s-]character|persona_rp)\b", text, re.I):
        return "persona_rp"
    if source_type in {"Travel Writing", "Food Writing", "Creative NonFiction", "Internet Advice Column"}:
        return "light_exposition"
    if re.search(r"\b(dialogue|conversation|exchange|banter|argument|interrogation|talk\s+it\s+through)\b", text, re.I):
        return "dialogue_heavy"
    body = excerpt if excerpt else text
    quoted_chars = sum(len(m.group(0)) for m in re.finditer(r'"[^"]+"|\u201c[^\u201d]+\u201d', body))
    if body and (quoted_chars / max(len(body), 1)) >= 0.28:
        return "dialogue_heavy"
    if re.search(r"\b(essay|memoir|reflection|recount|letter|journal|guide|explain|analysis)\b", text, re.I):
        return "light_exposition"
    return "literary_narrative"


def classify_length_band(text: str, task_type: str) -> str:
    low = text.lower()
    if any(k in low for k in ("chapter", "opening of a novel", "novel opening", "prolog", "chapter one")):
        return "chapter_opening"
    if any(k in low for k in ("complete story", "short story", "full story", "standalone story", "tell a story")):
        return "short_story"
    if any(k in low for k in ("beat", "exchange", "next turn", "brief", "short moment", "paragraph", "talk it through")):
        return "beat"
    if task_type == "edit_draft":
        return "scene" if len(text.split()) >= 220 else "beat"
    if task_type == "continue_scene":
        return "scene"
    if task_type == "cowrite_turn":
        return "beat" if "roleplay" in low or len(text.split()) < 75 else "scene"
    return "scene"


def classify_dialogue_weight(text: str, *, excerpt: str | None = None, register: str | None = None) -> str:
    body = excerpt if excerpt else text
    quoted_chars = sum(len(m.group(0)) for m in re.finditer(r'"[^"]+"|\u201c[^\u201d]+\u201d', body))
    ratio = (quoted_chars / max(len(body), 1)) if body else 0.0
    if ratio > 0.45:
        return "dialogue_heavy"
    if ratio >= 0.15:
        return "balanced"
    if register == "dialogue_heavy":
        return "dialogue_heavy"
    return "narration_heavy"


def classify_prose_density(text: str) -> str:
    words = _WORD_LOWER_RE.findall(text.lower())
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
    best = "unspecified"
    best_score = 0
    for label, pat in _CWS_PACING_PATTERNS.items():
        score = len(pat.findall(text))
        if score > best_score:
            best_score = score
            best = label
    return best if best_score >= 2 else "unspecified"


def classify_tone(text: str) -> str:
    best = "unspecified"
    best_score = 0
    for label, pat in _CWS_TONE_PATTERNS.items():
        score = len(pat.findall(text))
        if score > best_score:
            best_score = score
            best = label
    return best if best_score >= 2 else "unspecified"


def _sample_cws_axes(idx: int, *, force_dialogue_weight: str | None = None) -> dict[str, str]:
    """Deterministically cycle across all 4 CWS styling axes with coprime strides."""
    return {
        "pacing": CWS_PACING_VALUES[idx % len(CWS_PACING_VALUES)],
        "tone": CWS_TONE_VALUES[(idx * 2 + 1) % len(CWS_TONE_VALUES)],
        "dialogue_weight": force_dialogue_weight or CWS_DIALOGUE_WEIGHT_VALUES[idx % len(CWS_DIALOGUE_WEIGHT_VALUES)],
        "prose_density": CWS_PROSE_DENSITY_VALUES[idx % len(CWS_PROSE_DENSITY_VALUES)],
    }


# ---------------------------------------------------------------------------
# Held-out index & 5 Hard Build-Time Gates
# ---------------------------------------------------------------------------


@dataclass
class HeldoutIndex:
    ngram_to_docs: dict[tuple[str, ...], list[int]]
    doc_sizes: list[int]
    doc_labels: list[str]

    @classmethod
    def from_texts(cls, labeled_texts: list[tuple[str, str]], n: int = 8) -> "HeldoutIndex":
        ngram_to_docs: dict[tuple[str, ...], list[int]] = defaultdict(list)
        doc_sizes: list[int] = []
        doc_labels: list[str] = []
        for label, text in labeled_texts:
            grams = word_ngrams(text, n=n)
            if not grams:
                continue
            doc_idx = len(doc_sizes)
            doc_sizes.append(len(grams))
            doc_labels.append(label)
            for g in grams:
                ngram_to_docs[g].append(doc_idx)
        return cls(ngram_to_docs=dict(ngram_to_docs), doc_sizes=doc_sizes, doc_labels=doc_labels)

    def max_overlap(self, text: str, n: int = 8) -> tuple[float, str | None]:
        grams = word_ngrams(text, n=n)
        if not grams:
            return 0.0, None
        hits: Counter[int] = Counter()
        for g in grams:
            docs = self.ngram_to_docs.get(g)
            if docs:
                for d in docs:
                    hits[d] += 1
        if not hits:
            return 0.0, None
        best_ratio = 0.0
        best_label: str | None = None
        len_a = len(grams)
        for d, shared in hits.items():
            denom = min(len_a, self.doc_sizes[d])
            if denom <= 0:
                continue
            ratio = shared / denom
            if ratio > best_ratio:
                best_ratio = ratio
                best_label = self.doc_labels[d]
        return best_ratio, best_label


def load_heldout_texts(
    *,
    prose_path: Path = DEFAULT_HELDOUT_PROSE,
    cowriter_path: Path = DEFAULT_HELDOUT_COWRITER,
    longform_path: Path = DEFAULT_HELDOUT_LONGFORM,
    pair_paths: tuple[Path, ...] = DEFAULT_HELDOUT_PAIRS,
) -> list[tuple[str, str]]:
    """Load all held-out eval prompts and val/calib passages for leakage gating."""
    out: list[tuple[str, str]] = []

    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]

    for row in _read_jsonl(prose_path):
        pid = row.get("prompt_id", "prose")
        out.append((f"heldout:prose:{pid}", f"{row.get('title', '')}\n{row.get('prompt', '')}"))
    for i, row in enumerate(_read_jsonl(cowriter_path)):
        sid = row.get("situation_id") or f"row_{i}"
        out.append((f"heldout:cowriter:{sid}", row.get("prompt", "")))
    for row in _read_jsonl(longform_path):
        pid = row.get("prompt_id", "longform")
        out.append((f"heldout:longform:{pid}", f"{row.get('title', '')}\n{row.get('prompt', '')}"))
    for p in pair_paths:
        tag = f"{p.parent.name}:{p.stem}"
        for i, row in enumerate(_read_jsonl(p)):
            pid = row.get("pair_id") or f"row_{i}"
            for field in ("context", "chosen", "rejected"):
                val = (row.get(field) or "").strip()
                if val:
                    out.append((f"heldout:{tag}:{pid}:{field}", val))
    return out


def check_no_word_limits(rows: list[dict[str, Any]]) -> dict[str, Any]:
    violations = []
    for r in rows:
        m = WORD_LIMIT_RE.search(r["prompt"])
        if m:
            violations.append({"prompt_id": r.get("prompt_id"), "match": m.group(0)})
    return {"gate": "no_word_limits", "passed": not violations, "violation_count": len(violations), "sample_violations": violations[:5]}


def check_no_elias_11(rows: list[dict[str, Any]]) -> dict[str, Any]:
    violations = []
    for r in rows:
        m = ELIAS_11_RE.search(r["prompt"])
        if m:
            violations.append({"prompt_id": r.get("prompt_id"), "token": m.group(0)})
    return {"gate": "no_elias_11", "passed": not violations, "violation_count": len(violations), "sample_violations": violations[:5]}


def check_no_heldout_leakage(
    rows: list[dict[str, Any]],
    heldout_index: HeldoutIndex,
    threshold: float = 0.25,
) -> dict[str, Any]:
    violations = []
    max_seen = 0.0
    for r in rows:
        ratio, label = max(
            (heldout_index.max_overlap(text) for text in (r["prompt"], *r.get("files", {}).values())),
            key=lambda match: match[0],
        )
        if ratio > max_seen:
            max_seen = ratio
        if ratio >= threshold:
            violations.append({"prompt_id": r.get("prompt_id"), "overlap": round(ratio, 4), "matched_heldout": label})
    return {
        "gate": "no_heldout_leakage",
        "passed": not violations,
        "violation_count": len(violations),
        "max_overlap_seen": round(max_seen, 4),
        "threshold": threshold,
        "sample_violations": violations[:5],
    }


def check_no_taxonomy_tags(rows: list[dict[str, Any]]) -> dict[str, Any]:
    violations = []
    for r in rows:
        m = TAXONOMY_TAG_RE.search(r["prompt"])
        if m:
            violations.append({"prompt_id": r.get("prompt_id"), "match": m.group(0)})
    return {"gate": "no_taxonomy_tags", "passed": not violations, "violation_count": len(violations), "sample_violations": violations[:5]}


def check_no_duplicates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    seen: dict[str, str] = {}
    violations = []
    for r in rows:
        h = prompt_hash(r["prompt"])
        if h in seen:
            violations.append({"prompt_id": r.get("prompt_id"), "duplicate_of": seen[h]})
        else:
            seen[h] = str(r.get("prompt_id"))
    return {"gate": "no_duplicates", "passed": not violations, "violation_count": len(violations), "sample_violations": violations[:5]}


def run_all_gates(
    rows: list[dict[str, Any]],
    heldout_index: HeldoutIndex,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    results = [
        check_no_word_limits(rows),
        check_no_elias_11(rows),
        check_no_heldout_leakage(rows, heldout_index),
        check_no_taxonomy_tags(rows),
        check_no_duplicates(rows),
    ]
    all_passed = all(g["passed"] for g in results)
    report = {"all_passed": all_passed, "gates": {g["gate"]: g for g in results}}
    if strict and not all_passed:
        failed = [g["gate"] for g in results if not g["passed"]]
        raise GateViolationError(f"Hard build-time gate(s) failed: {failed}\n{json.dumps(report, indent=2)}")
    return report


def _is_clean_text(text: str, heldout_index: HeldoutIndex, *, threshold: float = 0.25) -> bool:
    if not text or len(text.strip()) < 30:
        return False
    if WORD_LIMIT_RE.search(text):
        return False
    if ELIAS_11_RE.search(text):
        return False
    if TAXONOMY_TAG_RE.search(text):
        return False
    ratio, _ = heldout_index.max_overlap(text, n=8)
    if ratio >= threshold:
        return False
    return True


# ---------------------------------------------------------------------------
# Template renderers (>= 3 distinct templates per task_type)
# ---------------------------------------------------------------------------

_FRESH_POV_CUES: dict[str, str] = {
    "first_person": "Write in first person.",
    "third_limited": "Write in close third person.",
    "third_omniscient": "Write with an omniscient narrator.",
    "unconstrained": "",
}

_FRESH_SHAPE_CUES: list[tuple[str, str]] = [
    ("scene", "Focus on a single grounded scene with subtext and concrete detail."),
    ("short_story", "Tell this as a complete short story with a clear turn."),
    ("chapter_opening", "Write this as the opening of a chapter, starting in motion."),
    ("beat", "Carry the tension mostly through dialogue and small physical beats."),
]

_FRESH_AUTHOR_NOTES: list[str] = [
    "Keep the voice specific and grounded; let the situation do the work rather than explaining the theme.",
    "Stay close to concrete physical detail and let the characters' choices carry the emotion.",
    "Let dialogue and subtext carry the turn instead of summarizing how anyone feels.",
]


def _render_fresh_draft(
    premise: str,
    template_idx: int,
    target_pov: str,
    rng: random.Random,
    cws_axes: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    """Return (prompt, template_id, length_band_hint)."""
    t = template_idx % 4
    pov_cue = _FRESH_POV_CUES[target_pov]
    cws = cws_axes or _sample_cws_axes(template_idx)
    pacing_cue = _CWS_PACING_CUES[cws["pacing"]]
    tone_cue = _CWS_TONE_CUES[cws["tone"]]
    dw_cue = _CWS_DIALOGUE_WEIGHT_CUES[cws["dialogue_weight"]]
    density_cue = _CWS_PROSE_DENSITY_CUES[cws["prose_density"]]
    if t == 0:
        prompt = premise if not pov_cue else f"{premise}\n\n{pov_cue}"
        return prompt, "fresh_bare", "scene"
    if t == 1:
        shape_band, shape_cue = _FRESH_SHAPE_CUES[rng.randrange(len(_FRESH_SHAPE_CUES))]
        extra = f"{pov_cue} {shape_cue} {pacing_cue} {tone_cue}".strip()
        return f"Premise: {premise}\n\n{extra}", "fresh_scene_brief", shape_band
    if t == 2:
        note = _FRESH_AUTHOR_NOTES[rng.randrange(len(_FRESH_AUTHOR_NOTES))]
        extra = f"{pov_cue} {note} {dw_cue} {density_cue}".strip()
        return f"{premise}\n\nAuthor's note: {extra}", "fresh_author_note", "scene"
    # t == 3: direct narrative framing with light CWS variation
    style_line = f"{pacing_cue} {tone_cue} {density_cue}"
    if target_pov == "unconstrained":
        return (
            f"Write a grounded piece of fiction built on this premise:\n\n{premise}\n\n{style_line}",
            "fresh_direct_frame",
            "short_story",
        )
    pov_inline = {
        "first_person": "in first person",
        "third_limited": "in close third person",
        "third_omniscient": "with an omniscient narrator",
    }[target_pov]
    return (
        f"Write a grounded piece of fiction {pov_inline} built on this premise:\n\n{premise}\n\n{style_line}",
        "fresh_direct_frame",
        "short_story",
    )


def _render_continue_scene(
    excerpt: str,
    pov: str,
    template_idx: int,
    cws_axes: dict[str, str] | None = None,
) -> tuple[str, str, str]:
    pov_phrase = {
        "first_person": "first-person",
        "third_limited": "close third-person",
        "third_omniscient": "omniscient",
        "unconstrained": "established",
    }[pov]
    cws = cws_axes or _sample_cws_axes(template_idx)
    pacing_cue = _CWS_PACING_CUES[cws["pacing"]]
    tone_cue = _CWS_TONE_CUES[cws["tone"]]
    dw_cue = _CWS_DIALOGUE_WEIGHT_CUES[cws["dialogue_weight"]]
    density_cue = _CWS_PROSE_DENSITY_CUES[cws["prose_density"]]
    t = template_idx % 4
    if t == 0:
        return (
            f"Continue the story from where it leaves off, keeping the established voice and continuity.\n\n---\n{excerpt}",
            "continue_bare",
            "scene",
        )
    if t == 1:
        return (
            f"Pick up directly after this excerpt. Hold the same {pov_phrase} voice and let the next turn emerge from what is already on the page. {pacing_cue} {tone_cue}\n\n{excerpt}",
            "continue_pov_tone",
            "scene",
        )
    if t == 2:
        return (
            f"Here is the story so far:\n\n{excerpt}\n\nAuthor's note: Don't rush past the last moment. {tone_cue} {density_cue}",
            "continue_author_note",
            "chapter_opening",
        )
    return (
        f"Continue this scene into the next exchange. {dw_cue} {pacing_cue}\n\n{excerpt}",
        "continue_dialogue_turn",
        "beat",
    )


def _render_edit_draft(draft: str, issues_text: str, template_idx: int) -> tuple[str, str]:
    t = template_idx % 4
    if t == 0:
        return (
            f"Revise the draft below. Focus on these craft issues: {issues_text}. Keep the core events and POV intact.\n\n---\n{draft}",
            "edit_line_craft",
        )
    if t == 1:
        return (
            f"Editorial note: {issues_text}. Rewrite the passage so it reads with sharper specificity and cleaner rhythm, without adding new plot twists.\n\n{draft}",
            "edit_editorial_note",
        )
    if t == 2:
        return (
            f"Here is a rough draft that needs a revision pass:\n\n{draft}\n\nWhat needs work: {issues_text}. Return the revised passage.",
            "edit_author_pass",
        )
    return (
        f"Give this draft a focused revision pass: {issues_text}. Preserve the speaker voices and keep the scene grounded.\n\n{draft}",
        "edit_tighten_voice",
    )


def _render_cowrite_turn(cleaned_prompt: str, kind: str, template_idx: int) -> tuple[str, str]:
    if kind == "roleplay":
        return f"[Register: persona_rp]\n{cleaned_prompt}", "cowrite_persona_rp"
    t = template_idx % 3
    if t == 0:
        return cleaned_prompt, "cowrite_direct"
    if t == 1:
        return f"Co-writing request ({kind.replace('_', ' ')}):\n\n{cleaned_prompt}", "cowrite_workspace_note"
    return f"Author turn:\n{cleaned_prompt}", "cowrite_author_turn"


# ---------------------------------------------------------------------------
# Source loaders (train-only!)
# ---------------------------------------------------------------------------


def _load_lamp_train(cache_dir: Path) -> list[dict[str, Any]]:
    path = cache_dir / "LAMP-train-val-test.json"
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [r for r in raw if r.get("data-split") == "train"]


def _load_wpb_fiction(cache_dir: Path) -> list[dict[str, Any]]:
    wpb_dir = cache_dir / "wpb"
    if not wpb_dir.exists():
        return []
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for fn in ("WP_bench_english-1.json", "WP_bench_english-2.json"):
        p = wpb_dir / fn
        if not p.exists():
            continue
        for row in json.loads(p.read_text(encoding="utf-8")):
            tag = row.get("tag", "")
            if tag not in WPB_FICTION_TAGS:
                continue
            prompt = (row.get("prompt") or "").strip()
            h = prompt_hash(prompt)
            if not prompt or h in seen:
                continue
            seen.add(h)
            out.append(row)
    return out


def _context_key(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(_REDDIT_TAG_RE.sub("", html.unescape(text)).lower()))


def _load_litbench_train(cache_dir: Path, heldout_contexts: set[str]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (unique_prompts, story_openings) from LitBench train parquet."""
    pq_path = cache_dir / "litbench_train" / "data" / "train-00000-of-00001.parquet"
    if not pq_path.exists():
        return [], []
    table = pq.read_table(pq_path, columns=["prompt", "chosen_story", "chosen_upvotes"])
    prompts_col = table["prompt"].to_pylist()
    stories_col = table["chosen_story"].to_pylist()

    unique_prompts: list[tuple[str, str]] = []
    seen_p: set[str] = set()
    stories: list[tuple[str, str]] = []

    for idx, (raw_p, raw_s) in enumerate(zip(prompts_col, stories_col)):
        if idx == 37315 or not isinstance(raw_p, str):
            continue
        p_str = html.unescape(raw_p).strip()
        if _context_key(p_str) in heldout_contexts:
            continue
        if not _DISALLOWED_REDDIT_RE.match(p_str) and not _URL_RE.search(p_str):
            cleaned_p = _REDDIT_TAG_RE.sub("", p_str).strip()
            if 45 <= len(cleaned_p) <= 750:
                hp = prompt_hash(cleaned_p)
                if hp not in seen_p:
                    seen_p.add(hp)
                    unique_prompts.append((f"litbench_train:{idx}", cleaned_p))
        if isinstance(raw_s, str) and len(raw_s) >= 900:
            stories.append((f"litbench_story:{idx}", html.unescape(raw_s)))
    return unique_prompts, stories


def _load_train_pairs_prose(train_pairs_path: Path) -> list[dict[str, Any]]:
    if not train_pairs_path.exists():
        return []
    rows = []
    for line in train_pairs_path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("kind") == "prose" and r.get("chosen"):
            if r.get("bucket") == "rrm_noncontextual":
                continue
            if r.get("subsource") == "wpb_multi_model" and r["chosen_tags"].get("raw_tag") not in WPB_FICTION_TAGS:
                continue
            rows.append(r)
    return rows


def _load_cascade_rows(cascade_dir: Path) -> list[dict[str, Any]]:
    files = [
        ("cascade_roleplay.jsonl", "roleplay"),
        ("cascade_advance_scene.jsonl", "advance_scene"),
        ("cascade_repair_story.jsonl", "repair_story"),
        ("specialist_prose_v3_train.jsonl", "advance_scene"),
    ]
    out: list[dict[str, Any]] = []
    for fn, default_kind in files:
        p = cascade_dir / fn
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").split("\n")):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split", "train") != "train":
                continue
            task = r.get("task") or {}
            if isinstance(task, str):
                task = json.loads(task)
            payload = task.get("payload", {})
            tags = {re.sub(r"[ _]", "-", tag.lower()) for tag in payload.get("tags", [])}
            kind = r.get("kind") or default_kind
            if kind == "repair_story" and tags and not tags & {
                "revision", "surgical-edit", "line-edit", "scene-revision", "chapter-draft", "scene",
            }:
                continue
            if tags & {"notes", "notes-sync", "notes-distillation", "notes-update", "research-notes",
                       "critique", "developmental-critique", "editorial-critique", "brainstorm",
                       "planning", "what-if", "fact-check", "continuity-question", "continuity-check",
                       "worldbuilding", "world-building", "story-notes", "chat-only"}:
                continue
            if payload.get("pen_scope", {}).get("mode") == "read_only" and default_kind != "roleplay":
                continue
            if fn == "cascade_roleplay.jsonl":
                kind = "roleplay"
            out.append(
                {
                    "source_file": fn,
                    "source_id": r.get("task_id") or f"{fn}:{i}",
                    "kind": kind,
                    "world": r.get("world", ""),
                    "prompt": r.get("prompt", ""),
                    "files": _parse_cascade_files(r.get("files")),
                }
            )
    return out


# ---------------------------------------------------------------------------
# Pool builders
# ---------------------------------------------------------------------------


def _target_counts(total: int, ratios: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation so counts always sum exactly to `total`."""
    raw = {k: total * v for k, v in ratios.items()}
    floors = {k: int(v) for k, v in raw.items()}
    rem = total - sum(floors.values())
    order = sorted(raw.keys(), key=lambda k: (raw[k] - floors[k], ratios[k]), reverse=True)
    for k in order[:rem]:
        floors[k] += 1
    return floors


def _build_edit_draft_pool(
    lamp_train: list[dict[str, Any]],
    target: int,
    heldout_index: HeldoutIndex,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Build `edit_draft` rows strictly from LAMP train `preedit` (never `postedit`)."""
    fiction = [r for r in lamp_train if r.get("type") in {"Literary Fiction", "Fantasy"}]
    nonfiction = [r for r in lamp_train if r.get("type") not in {"Literary Fiction", "Fantasy"}]
    rng.shuffle(fiction)
    rng.shuffle(nonfiction)
    # Keep ~85% fiction prose craft and ~15% light_exposition nonfiction so edit_draft stays fiction-centered.
    nf_cap = min(len(nonfiction), max(1, int(target * 0.15)))
    candidates = fiction + nonfiction[:nf_cap] + nonfiction[nf_cap:]
    used_lamp_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for idx, item in enumerate(candidates):
        if len(rows) >= target:
            break
        draft = (item.get("preedit") or "").strip()
        if not _is_clean_text(draft, heldout_index):
            continue
        edits = item.get("fine_grained_edits") or []
        cat_counts = Counter(e.get("categorization", "") for e in edits if e.get("categorization") in LAMP_EDIT_GUIDANCE)
        top_cats = [c for c, _ in cat_counts.most_common(2)]
        if not top_cats:
            top_cats = ["Awkward Word Choice and Phrasing", "Lack of Specificity and Detail"]
        issues_text = "; ".join(LAMP_EDIT_GUIDANCE[c] for c in top_cats)

        prompt, template_id = _render_edit_draft(draft, issues_text, idx)
        if not _is_clean_text(prompt, heldout_index):
            continue
        h = prompt_hash(prompt)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        lamp_id = str(item.get("id") or f"lamp_{idx}")
        used_lamp_ids.add(lamp_id)
        item_type = item.get("type", "")
        pov = classify_pov(prompt, excerpt=draft)
        register = classify_register(prompt, source_type=item_type, excerpt=draft)
        genre_hint = "fantasy" if item_type == "Fantasy" else None
        rows.append(
            {
                "task_type": "edit_draft",
                "genre": classify_genre(draft, hint=genre_hint),
                "pov": pov,
                "register": register,
                "length_band": classify_length_band(draft, "edit_draft"),
                "pacing": classify_pacing(draft),
                "tone": classify_tone(draft),
                "dialogue_weight": classify_dialogue_weight(prompt, excerpt=draft, register=register),
                "prose_density": classify_prose_density(draft),
                "template_id": template_id,
                "source": "lamp_train",
                "source_id": lamp_id,
                "prompt": prompt,
                "has_workspace_files": False,
                "requires_workspace": False,
                "metadata": {"edit_categories": top_cats, "lamp_type": item_type},
            }
        )
    return rows, used_lamp_ids


def _build_fresh_draft_pool(
    litbench_prompts: list[tuple[str, str]],
    wpb_rows: list[dict[str, Any]],
    lamp_train: list[dict[str, Any]],
    used_lamp_ids: set[str],
    target: int,
    heldout_index: HeldoutIndex,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build `fresh_draft` rows across LitBench train, WPB fiction, and unused LAMP train instructions."""
    # Gather clean premises from each source
    raw_items: list[dict[str, Any]] = []

    for r in wpb_rows:
        p = (r.get("prompt") or "").strip()
        if _is_clean_text(p, heldout_index):
            tag = r.get("tag", "")
            raw_items.append(
                {
                    "premise": p,
                    "source": "wpb",
                    "source_id": str(r.get("prompt_id") or ""),
                    "genre_hint": WPB_TAG_TO_GENRE.get(tag),
                    "is_rp": tag == "角色扮演",
                    "source_type": None,
                }
            )

    for i, r in enumerate(lamp_train):
        lamp_id = str(r.get("id") or f"lamp_{i}")
        if lamp_id in used_lamp_ids:
            continue
        p = (r.get("instruction") or "").strip()
        if _is_clean_text(p, heldout_index):
            raw_items.append(
                {
                    "premise": p,
                    "source": "lamp_train",
                    "source_id": lamp_id,
                    "genre_hint": "fantasy" if r.get("type") == "Fantasy" else None,
                    "is_rp": False,
                    "source_type": r.get("type"),
                }
            )

    lb_copy = list(litbench_prompts)
    rng.shuffle(lb_copy)
    # Bucket LitBench candidates by genre so smaller genres (thriller, historical,
    # romance, mystery) get balanced representation before downsampling.
    lb_by_genre: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_genre_cap = max(target // 4, 80)
    for sid, p in lb_copy:
        g = classify_genre(p)
        if len(lb_by_genre[g]) >= per_genre_cap:
            continue
        if not _is_clean_text(p, heldout_index):
            continue
        lb_by_genre[g].append(
            {
                "premise": p,
                "source": "litbench_train",
                "source_id": sid,
                "genre_hint": g if g != "general" else None,
                "is_rp": False,
                "source_type": None,
            }
        )
        if all(len(lb_by_genre[k]) >= per_genre_cap for k in (*ALL_GENRES, "general")):
            break

    # Balance sources: keep all clean WPB (~80-100), up to ~20% LAMP train, rest genre-balanced LitBench train
    wpb_pool = [x for x in raw_items if x["source"] == "wpb"]
    lamp_pool = [x for x in raw_items if x["source"] == "lamp_train"]
    rng.shuffle(wpb_pool)
    rng.shuffle(lamp_pool)

    lamp_cap = min(len(lamp_pool), max(1, int(target * 0.22)))
    lb_needed = max(target * 2, 1500)
    lb_pool: list[dict[str, Any]] = []
    genre_order = (*ALL_GENRES, "general")
    ptrs = {g: 0 for g in genre_order}
    while len(lb_pool) < lb_needed:
        progressed = False
        for g in genre_order:
            bucket = lb_by_genre.get(g, [])
            if ptrs[g] < len(bucket) and len(lb_pool) < lb_needed:
                lb_pool.append(bucket[ptrs[g]])
                ptrs[g] += 1
                progressed = True
        if not progressed:
            break

    # Preserve round-robin genre balance at the front of `selected` by interleaving WPB/LAMP
    # into the genre-balanced LitBench stream (instead of blindly reshuffling the whole pool).
    non_lb = wpb_pool + lamp_pool[:lamp_cap]
    rng.shuffle(non_lb)
    selected = non_lb + lb_pool[: max(0, target * 2 - len(non_lb))]

    # Target POV balance across fresh_draft: 35% first_person, 30% third_limited, 15% third_omniscient, 20% unconstrained
    pov_cycle = (
        ["first_person"] * 7
        + ["third_limited"] * 6
        + ["third_omniscient"] * 3
        + ["unconstrained"] * 4
    )

    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for idx, item in enumerate(selected):
        if len(rows) >= target:
            break
        premise = item["premise"]
        inherent_pov = classify_pov(premise)
        target_pov = inherent_pov if inherent_pov != "unconstrained" else pov_cycle[idx % len(pov_cycle)]
        # Don't add a conflicting POV cue if the premise already states POV
        cue_pov = "unconstrained" if inherent_pov != "unconstrained" else target_pov
        cws_axes = _sample_cws_axes(idx)
        prompt, template_id, band_hint = _render_fresh_draft(premise, idx, cue_pov, rng, cws_axes=cws_axes)
        if not _is_clean_text(prompt, heldout_index):
            continue
        h = prompt_hash(prompt)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        final_pov = classify_pov(prompt)
        if final_pov == "unconstrained" and cue_pov != "unconstrained":
            final_pov = cue_pov
        register = classify_register(prompt, is_roleplay=item["is_rp"], source_type=item["source_type"])
        length_band = classify_length_band(prompt, "fresh_draft")
        if length_band == "scene" and band_hint in {"beat", "short_story", "chapter_opening"}:
            length_band = band_hint
        rows.append(
            {
                "task_type": "fresh_draft",
                "genre": classify_genre(premise, hint=item["genre_hint"]),
                "pov": final_pov,
                "register": register,
                "length_band": length_band,
                "pacing": cws_axes["pacing"],
                "tone": cws_axes["tone"],
                "dialogue_weight": cws_axes["dialogue_weight"],
                "prose_density": cws_axes["prose_density"],
                "template_id": template_id,
                "source": item["source"],
                "source_id": item["source_id"],
                "prompt": prompt,
                "has_workspace_files": False,
                "requires_workspace": False,
                "metadata": {},
            }
        )
    return rows


def _build_continue_scene_pool(
    train_pairs: list[dict[str, Any]],
    litbench_stories: list[tuple[str, str]],
    target: int,
    heldout_index: HeldoutIndex,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build `continue_scene` rows from train_pairs chosen prose + LitBench train openings, POV-balanced."""
    by_pov: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_excerpt_hashes: set[str] = set()

    # Source 1: data-v3-deconfounded train_pairs chosen prose (cap at ~55% of target so LitBench train openings also contribute)
    tp_cap = max(1, int(target * 0.55))
    tp_added = 0
    tp_copy = list(train_pairs)
    rng.shuffle(tp_copy)
    for r in tp_copy:
        if tp_added >= tp_cap:
            break
        excerpt = truncate_excerpt(r["chosen"])
        if not excerpt or not _is_clean_text(excerpt, heldout_index):
            continue
        eh = prompt_hash(excerpt)
        if eh in seen_excerpt_hashes:
            continue
        seen_excerpt_hashes.add(eh)
        pov = classify_pov(excerpt, excerpt=excerpt)
        by_pov[pov].append(
            {
                "excerpt": excerpt,
                "pov": pov,
                "source": "data_v3_deconfounded_train",
                "source_id": str(r.get("pair_id") or ""),
            }
        )
        tp_added += 1

    # Source 2: LitBench train chosen_story openings (genre-balanced per bucket)
    lb_copy = list(litbench_stories)
    rng.shuffle(lb_copy)
    lb_by_genre: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_genre_cap = max(target // 3, 60)
    for sid, story in lb_copy:
        excerpt = truncate_excerpt(story)
        if not excerpt or not _is_clean_text(excerpt, heldout_index):
            continue
        g = classify_genre(excerpt)
        if len(lb_by_genre[g]) >= per_genre_cap:
            continue
        eh = prompt_hash(excerpt)
        if eh in seen_excerpt_hashes:
            continue
        seen_excerpt_hashes.add(eh)
        pov = classify_pov(excerpt, excerpt=excerpt)
        lb_by_genre[g].append(
            {
                "excerpt": excerpt,
                "pov": pov,
                "source": "litbench_train",
                "source_id": sid,
            }
        )
        if all(len(lb_by_genre[k]) >= per_genre_cap for k in (*ALL_GENRES, "general")):
            break

    genre_order = (*ALL_GENRES, "general")
    gptrs = {g: 0 for g in genre_order}
    while sum(len(v) for v in by_pov.values()) < target * 3:
        progressed = False
        for g in genre_order:
            bucket = lb_by_genre.get(g, [])
            if gptrs[g] < len(bucket):
                item = bucket[gptrs[g]]
                gptrs[g] += 1
                by_pov[item["pov"]].append(item)
                progressed = True
        if not progressed:
            break

    # Round-robin across first_person and third_limited so POV stays balanced
    selected: list[dict[str, Any]] = []
    for k in by_pov:
        rng.shuffle(by_pov[k])
    pov_order = ["first_person", "third_limited", "third_omniscient", "unconstrained"]
    ptrs = {k: 0 for k in pov_order}
    while len(selected) < target:
        progressed = False
        for k in pov_order:
            pool = by_pov.get(k, [])
            if ptrs[k] < len(pool) and len(selected) < target:
                selected.append(pool[ptrs[k]])
                ptrs[k] += 1
                progressed = True
        if not progressed:
            break

    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for idx, item in enumerate(selected):
        force_dw = "dialogue_heavy" if (idx % 4 == 3) else None
        cws_axes = _sample_cws_axes(idx, force_dialogue_weight=force_dw)
        prompt, template_id, band_hint = _render_continue_scene(item["excerpt"], item["pov"], idx, cws_axes=cws_axes)
        if not _is_clean_text(prompt, heldout_index):
            continue
        h = prompt_hash(prompt)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        rows.append(
            {
                "task_type": "continue_scene",
                "genre": classify_genre(item["excerpt"]),
                "pov": item["pov"],
                "register": classify_register(prompt, excerpt=item["excerpt"]),
                "length_band": band_hint,
                "pacing": cws_axes["pacing"],
                "tone": cws_axes["tone"],
                "dialogue_weight": cws_axes["dialogue_weight"],
                "prose_density": cws_axes["prose_density"],
                "template_id": template_id,
                "source": item["source"],
                "source_id": item["source_id"],
                "prompt": prompt,
                "has_workspace_files": False,
                "requires_workspace": False,
                "metadata": {},
            }
        )
    return rows


def _build_cowrite_turn_pool(
    cascade_rows: list[dict[str, Any]],
    target: int,
    heldout_index: HeldoutIndex,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build cleaned `cowrite_turn` rows from fireworks-cascade, preserving persona_rp."""
    rp_items = [r for r in cascade_rows if r["kind"] == "roleplay"]
    other_items = [r for r in cascade_rows if r["kind"] != "roleplay"]
    rng.shuffle(rp_items)
    rng.shuffle(other_items)

    # Prioritize all clean roleplay turns first so persona_rp is well-represented
    ordered = rp_items + other_items
    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    seen_ids: set[str] = set()
    for idx, item in enumerate(ordered):
        if len(rows) >= target:
            break
        if item["source_id"] in seen_ids:
            continue
        cleaned = clean_cascade_prompt(item["prompt"])
        if not _is_clean_text(cleaned, heldout_index):
            continue
        if _is_notes_only_cowrite_prompt(cleaned, item["kind"]):
            continue
        files = item.get("files")
        has_files = bool(files)
        refs_files = _references_local_files(cleaned)
        if refs_files and not has_files:
            continue
        prompt, template_id = _render_cowrite_turn(cleaned, item["kind"], idx)
        if not _is_clean_text(prompt, heldout_index):
            continue
        h = prompt_hash(cleaned)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        seen_ids.add(item["source_id"])
        is_rp = item["kind"] == "roleplay"
        register = "persona_rp" if is_rp else classify_register(cleaned)
        row: dict[str, Any] = {
            "task_type": "cowrite_turn",
            "genre": classify_genre(cleaned),
            "pov": "first_person" if is_rp else classify_pov(cleaned),
            "register": register,
            "length_band": classify_length_band(cleaned, "cowrite_turn"),
            "pacing": classify_pacing(cleaned),
            "tone": classify_tone(cleaned),
            "dialogue_weight": classify_dialogue_weight(cleaned, register=register),
            "prose_density": classify_prose_density(cleaned),
            "template_id": template_id,
            "source": "fireworks_cascade",
            "source_id": item["source_id"],
            "prompt": prompt,
            "has_workspace_files": has_files,
            "requires_workspace": has_files,
            "metadata": {"cascade_kind": item["kind"], "world": item["world"], "source_file": item["source_file"]},
        }
        if has_files:
            row["files"] = files
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Stratified GRPO batch sampler
# ---------------------------------------------------------------------------


def sample_stratified_batch(
    rows: list[dict[str, Any]],
    batch_size: int,
    rng: random.Random,
    task_ratios: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Draw a GRPO batch matching the target 40/25/20/15 task_type mix without replacement."""
    if batch_size <= 0:
        return []
    ratios = task_ratios or TASK_RATIOS
    quotas = _target_counts(batch_size, ratios)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[r["task_type"]].append(r)

    batch: list[dict[str, Any]] = []
    used_ids: set[int] = set()
    for task_type, q in quotas.items():
        pool = by_task.get(task_type, [])
        take = min(q, len(pool))
        if take > 0:
            picked = rng.sample(pool, take)
            batch.extend(picked)
            used_ids.update(id(x) for x in picked)

    # Top up from remaining rows if any task bucket had fewer items than its quota
    if len(batch) < batch_size:
        leftover = [r for r in rows if id(r) not in used_ids]
        take = min(batch_size - len(batch), len(leftover))
        if take > 0:
            batch.extend(rng.sample(leftover, take))

    rng.shuffle(batch)
    return batch


# ---------------------------------------------------------------------------
# Manifest & plain-English README generation
# ---------------------------------------------------------------------------


def _distribution(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    n = max(len(rows), 1)
    counts = Counter(r[key] for r in rows)
    return {
        k: {"count": v, "pct": round(100.0 * v / n, 2)}
        for k, v in counts.most_common()
    }


def _cws_axis_distribution(rows: list[dict[str, Any]], axis: str) -> dict[str, dict[str, Any]]:
    total = len(rows)
    counts = Counter(str(r.get(axis) or "unspecified") for r in rows)
    out: dict[str, dict[str, Any]] = {}
    for val in CWS_AXIS_VOCAB[axis]:
        c = counts.get(val, 0)
        out[val] = {
            "count": c,
            "share": round(c / total, 4) if total else 0.0,
            "pct": round(100.0 * c / total, 2) if total else 0.0,
        }
    if "unspecified" in counts:
        c = counts["unspecified"]
        out["unspecified"] = {
            "count": c,
            "share": round(c / total, 4) if total else 0.0,
            "pct": round(100.0 * c / total, 2) if total else 0.0,
        }
    for val, c in sorted(counts.items()):
        if val not in out:
            out[val] = {
                "count": c,
                "share": round(c / total, 4) if total else 0.0,
                "pct": round(100.0 * c / total, 2) if total else 0.0,
            }
    return out


def build_manifest(rows: list[dict[str, Any]], gate_report: dict[str, Any], seed: int, target_total: int) -> dict[str, Any]:
    templates_per_task = {
        t: sorted({r["template_id"] for r in rows if r["task_type"] == t})
        for t in TASK_RATIOS
    }
    return {
        "name": "rl_mix_v1",
        "seed": seed,
        "target_total": target_total,
        "actual_total": len(rows),
        "task_ratios_target": TASK_RATIOS,
        "cws_styling_axes": {axis: _cws_axis_distribution(rows, axis) for axis in CWS_AXES},
        "distributions": {
            axis: _distribution(rows, axis)
            for axis in (
                "task_type",
                "genre",
                "pov",
                "register",
                "length_band",
                "pacing",
                "tone",
                "dialogue_weight",
                "prose_density",
                "template_id",
                "source",
                "has_workspace_files",
                "requires_workspace",
            )
        },
        "templates_per_task": templates_per_task,
        "gates": gate_report,
    }


def build_readme(rows: list[dict[str, Any]], manifest: dict[str, Any]) -> str:
    def _table(dist: dict[str, dict[str, Any]]) -> str:
        lines = ["| Value | Count | Share |", "|---|---:|---:|"]
        for k, v in dist.items():
            lines.append(f"| `{k}` | {v['count']} | {v['pct']:.2f}% |")
        return "\n".join(lines)

    gate_lines = ["| Gate | Status | Violations |", "|---|---|---:|"]
    for name, g in manifest["gates"]["gates"].items():
        status = "PASS" if g["passed"] else "FAIL"
        gate_lines.append(f"| `{name}` | {status} | {g['violation_count']} |")

    examples: list[str] = []
    for task_type in ("fresh_draft", "continue_scene", "edit_draft", "cowrite_turn"):
        sample = next((r for r in rows if r["task_type"] == task_type), None)
        if sample:
            snippet = sample["prompt"]
            if len(snippet) > 600:
                snippet = snippet[:600].rstrip() + " ..."
            examples.append(
                f"### `{task_type}` (`{sample['prompt_id']}` · `{sample['template_id']}` · "
                f"pov=`{sample['pov']}` · register=`{sample['register']}` · band=`{sample['length_band']}`)\n\n"
                f"```text\n{snippet}\n```"
            )

    return "\n\n".join(
        [
            "# Balanced OOD-Transfer RL Prompt Mix (`rl_mix_v1`)",
            (
                f"Generated deterministically (`seed={manifest['seed']}`) with **{manifest['actual_total']}** "
                "stratified fiction and co-writing prompts for Fireworks / local GRPO without replacement. "
                "Every prompt is built strictly from training splits, uses natural task shapes instead of explicit "
                "word limits, and varies surface wrappers across at least 3 templates per task type so the policy "
                "cannot overfit a single harness prompt."
            ),
            "## Why each axis is balanced\n\n"
            "- **Task type (40 / 25 / 20 / 15):** Majority fresh single-turn fiction (`fresh_draft`) to cover the "
            "held-out OOD prose eval, mixed in every batch with scene continuation (`continue_scene`), prose craft "
            "revision (`edit_draft`), and multi-turn / workspace co-writing (`cowrite_turn`).\n"
            "- **POV:** Balanced across `first_person`, `third_limited`, `third_omniscient`, and `unconstrained` "
            "so training does not collapse onto 3rd-person-only narrative.\n"
            "- **Register:** Separates `literary_narrative`, `dialogue_heavy`, `persona_rp`, and `light_exposition`, "
            "with explicit `persona_rp` tagging so downstream RL can condition on register or route to a specialist adapter.\n"
            "- **Length band:** Inferred from task shape (`beat`, `scene`, `short_story`, `chapter_opening`) with "
            "**zero** explicit word counts in any writer prompt.",
            "## Build-Time Gate Results\n\n" + "\n".join(gate_lines),
            "## Distributions\n\n### Task Type\n\n"
            + _table(manifest["distributions"]["task_type"])
            + "\n\n### POV\n\n"
            + _table(manifest["distributions"]["pov"])
            + "\n\n### Register\n\n"
            + _table(manifest["distributions"]["register"])
            + "\n\n### Length Band\n\n"
            + _table(manifest["distributions"]["length_band"])
            + "\n\n### Genre\n\n"
            + _table(manifest["distributions"]["genre"])
            + "\n\n### Workspace Requirements\n\n"
            + _table(manifest["distributions"]["requires_workspace"])
            + "\n\n### Mounted Workspace Files\n\n"
            + _table(manifest["distributions"]["has_workspace_files"])
            + "\n\n### Source\n\n"
            + _table(manifest["distributions"]["source"])
            + "\n\n## CWS Styling Axes\n\n### Pacing\n\n"
            + _table(manifest["cws_styling_axes"]["pacing"])
            + "\n\n### Tone\n\n"
            + _table(manifest["cws_styling_axes"]["tone"])
            + "\n\n### Dialogue Weight\n\n"
            + _table(manifest["cws_styling_axes"]["dialogue_weight"])
            + "\n\n### Prose Density\n\n"
            + _table(manifest["cws_styling_axes"]["prose_density"]),
            "## Concrete Examples (1 per `task_type`)\n\n" + "\n\n".join(examples),
        ]
    ) + "\n"


# ---------------------------------------------------------------------------
# End-to-end builder & CLI
# ---------------------------------------------------------------------------


def build_rl_mix(
    *,
    target_total: int = 1400,
    seed: int = 42,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    train_pairs_path: Path = DEFAULT_TRAIN_PAIRS,
    cascade_dir: Path = DEFAULT_CASCADE_DIR,
    heldout_prose: Path = DEFAULT_HELDOUT_PROSE,
    heldout_cowriter: Path = DEFAULT_HELDOUT_COWRITER,
    heldout_longform: Path = DEFAULT_HELDOUT_LONGFORM,
    heldout_pairs: tuple[Path, ...] = DEFAULT_HELDOUT_PAIRS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    quotas = _target_counts(target_total, TASK_RATIOS)

    heldout_texts = load_heldout_texts(
        prose_path=heldout_prose,
        cowriter_path=heldout_cowriter,
        longform_path=heldout_longform,
        pair_paths=heldout_pairs,
    )
    heldout_index = HeldoutIndex.from_texts(heldout_texts, n=8)

    lamp_train = _load_lamp_train(cache_dir)
    contexts = {_context_key(text) for label, text in heldout_texts if label.endswith(":context")}
    wpb_rows = [r for r in _load_wpb_fiction(cache_dir) if _context_key(r["prompt"]) not in contexts]
    litbench_prompts, litbench_stories = _load_litbench_train(cache_dir, contexts)
    train_pairs = [
        r for r in _load_train_pairs_prose(train_pairs_path)
        if _context_key(r.get("context") or "") not in contexts
    ]
    cascade_rows = _load_cascade_rows(cascade_dir)

    edit_rows, used_lamp_ids = _build_edit_draft_pool(lamp_train, quotas["edit_draft"], heldout_index, rng)
    fresh_rows = _build_fresh_draft_pool(
        litbench_prompts, wpb_rows, lamp_train, used_lamp_ids, quotas["fresh_draft"], heldout_index, rng
    )
    continue_rows = _build_continue_scene_pool(
        train_pairs, litbench_stories, quotas["continue_scene"], heldout_index, rng
    )
    cowrite_rows = _build_cowrite_turn_pool(cascade_rows, quotas["cowrite_turn"], heldout_index, rng)

    combined = fresh_rows + continue_rows + edit_rows + cowrite_rows
    # Final global deduplication across pools before shuffling and assigning prompt_ids
    deduped: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for r in combined:
        h = prompt_hash(r["prompt"])
        if h not in seen_hashes:
            seen_hashes.add(h)
            deduped.append(r)

    actual = Counter(r["task_type"] for r in deduped)
    for task_type, quota in quotas.items():
        if actual[task_type] != quota:
            raise GateViolationError(
                f"{task_type}: {actual[task_type]} distinct eligible prompts for quota {quota}; "
                "add training inputs or lower --target-total"
            )
    rng.shuffle(deduped)
    for i, r in enumerate(deduped, 1):
        r["prompt_id"] = f"rlm_v1_{i:04d}"

    gate_report = run_all_gates(deduped, heldout_index, strict=True)
    manifest = build_manifest(deduped, gate_report, seed=seed, target_total=target_total)

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "rl_mix_v1.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in deduped:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "README.md").write_text(build_readme(deduped, manifest), encoding="utf-8")
    return deduped, manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the Balanced OOD-Transfer RL Prompt Mix (rl_mix_v1).")
    p.add_argument("--target-total", type=int, default=1400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--train-pairs", type=Path, default=DEFAULT_TRAIN_PAIRS)
    p.add_argument("--cascade-dir", type=Path, default=DEFAULT_CASCADE_DIR)
    p.add_argument(
        "--batch-sampler",
        type=int,
        default=0,
        metavar="BATCH_SIZE",
        help="If > 0, draw one stratified sample batch of BATCH_SIZE and print its task_type counts.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows, manifest = build_rl_mix(
        target_total=args.target_total,
        seed=args.seed,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        train_pairs_path=args.train_pairs,
        cascade_dir=args.cascade_dir,
    )
    print(f"Wrote {len(rows)} prompts to {args.output_dir}")
    print("task_type:", manifest["distributions"]["task_type"])
    print("pov:", manifest["distributions"]["pov"])
    print("register:", manifest["distributions"]["register"])
    print("gates all_passed:", manifest["gates"]["all_passed"])
    if args.batch_sampler > 0:
        batch = sample_stratified_batch(rows, args.batch_sampler, random.Random(args.seed))
        print(f"sample_stratified_batch({args.batch_sampler}):", dict(Counter(r["task_type"] for r in batch)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score stuck text after generation; never interrupt or retry a delivery."""

import re

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_BLOCK = re.compile(r"\n\s*\n|(?<=[.!?])[\"”’]?\s+")
_PARAGRAPH = re.compile(r"\n\s*\n")


def _loops(text: str) -> tuple[int, float]:
    words = _WORD.findall(text.casefold())
    spans = []
    # At offset p, a matching streak of length 2p means three adjacent copies.
    # For shorter phrases, require a sustained loop, not a line like "No, no, no."
    for period in range(1, min(64, len(words) // 3) + 1):
        copies = max(8, (24 + period - 1) // period) if period < 6 else 3
        needed = (copies - 1) * period
        start = 0
        for i in range(len(words) - period + 1):
            if i < len(words) - period and words[i] == words[i + period]:
                continue
            if i - start >= needed:
                spans.append((start, i + period, period))
            start = i + 1

    # Whole sentences and paragraphs can be much longer than the phrase window.
    for separator in (_BLOCK, _PARAGRAPH):
        offset = 0
        previous: list[str] = []
        for text_block in separator.split(text.casefold()):
            block = _WORD.findall(text_block)
            if len(block) >= 24 and block == previous:
                spans.append((offset - len(block), offset + len(block), len(block)))
            if block:
                previous = block
            offset += len(block)

    # Long unbroken phrases have no sentence boundary to compare. Three evenly
    # spaced anchors nominate a period; verify the whole repeat before counting it.
    anchors: dict[tuple[str, ...], tuple[int, int]] = {}
    long_end = 0
    for i in range(len(words) - 5):
        anchor = tuple(words[i:i + 6])
        first, last = anchors.get(anchor, (i, i))
        period = i - last
        if period > 64 and first >= long_end and last - first == period and i + period <= len(words):
            phrase = words[first:last]
            if phrase == words[last:i] == words[i:i + period]:
                long_end = i + period
                while words[long_end:long_end + period] == phrase:
                    long_end += period
                spans.append((first, long_end, period))
        anchors[anchor] = last, i

    loops = excess = end = 0
    for left, right, period in sorted(spans):
        if left >= end:
            loops += 1
            excess += right - left - period
        else:
            excess += max(0, right - end)
        end = max(end, right)
    return loops, excess / len(words) if words else 0.0


def repetition_loop(reasoning: str, delivered: str) -> dict[str, int | float]:
    """Count loop regions and report the larger redundant-word share of the two channels.

    Score channels separately so a long reasoning trace cannot hide a loop in a short scene.
    Pass one continuous text per channel, not a concatenation of unrelated files or turns.
    """
    thought_count, thought_share = _loops(reasoning)
    output_count, output_share = _loops(delivered)
    severity = max(thought_share, output_share)
    return {"loop_count": thought_count + output_count, "severity": severity, "penalty": severity}

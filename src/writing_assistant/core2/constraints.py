from typing import Any

from writing_assistant.evals.judge_audit.probes import split_sentences
from writing_assistant.evals.judge_audit.style_probe import (
    normalize_passage_formatting,
    strip_dialogue,
    validate_dialogue_density,
    validate_pov,
    validate_tense,
)
from writing_assistant.judges.layer0_gate import check_layer0_veto

POV_LABELS = {
    "First person": "first_person",
    "Close third person": "close_third",
    "Omniscient narrator": "omniscient",
}


def evaluate_prompt_constraints(
    text: str,
    *,
    prompt: str = "",
    pov: str | None = None,
    tense: str | None = None,
    dialogue_density: str | None = None,
) -> dict[str, Any]:
    layer0 = check_layer0_veto(text, prompt=prompt)
    checks = {}
    if pov is not None:
        checks["pov"] = validate_pov(text, POV_LABELS.get(pov, pov))
    if tense is not None:
        checks["tense"] = validate_tense(text, tense)
    if dialogue_density is not None:
        checks["dialogue_density"] = validate_dialogue_density(text, dialogue_density)
    passed = layer0["passed"] and all(check["ok"] for check in checks.values())
    return {"passed": passed, "layer0": layer0, **checks}


def measure_neat_button_endings(text: str) -> dict[str, int | float | bool]:
    """Each nonblank prose line is a paragraph. Ineligible closers aren't buttons."""
    eligible = buttons = short = 0
    final_button = False
    for line in normalize_passage_formatting(text).splitlines():
        if not line.strip():
            continue
        final_button = False
        sentences = split_sentences(line)
        if len(sentences) < 3 or not strip_dialogue(line).strip():
            continue
        eligible += 1
        lengths = [len(s.split()) for s in sentences]
        if lengths[-1] <= 7:
            short += 1
            final_button = lengths[-1] < 0.45 * sum(lengths[:-1]) / (len(lengths) - 1)
            buttons += final_button
    return {
        "eligible_paras": eligible,
        "button_paras": buttons,
        "button_para_rate": buttons / max(eligible, 1),
        "final_para_button": final_button,
        "short_final_sent_rate": short / max(eligible, 1),
    }

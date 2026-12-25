import pytest

from writing_assistant.judges.constraint_gates import check_craft_screening, check_prompt_constraints
from writing_assistant.judges.layer0_gate import check_layer0_veto


@pytest.mark.parametrize("note", [
    "Let’s continue:", "Wait, no,", "Actually, let me", "No, Beck would say",
    "Let's rewrite", "Note to self:", "Draft:", "[Note:", "Let me try again", "Tess? no, Tessa",
])
def test_inline_corrections(note):
    result = check_craft_screening(f'"I quit." {note} He stood.')
    assert not result["passed"] and result["matches"] and result["reasons"]


def test_dialogue_and_opt_in_constraints():
    text = "I sat. I looked. I waited. I stood. I walked. I stopped. “Wait, no, let me try again.”"
    assert check_craft_screening(text)["passed"]
    assert check_prompt_constraints(text, pov="first_person", tense="past")["passed"]
    assert check_layer0_veto(text, pov="first_person", check_craft=True)["passed"]
    draft = text + " Draft: Another opening."
    assert check_layer0_veto(draft)["passed"]
    result = check_layer0_veto(draft, pov="close_third", tense="present", dialogue_density="high", check_craft=True)
    assert not result["passed"]
    assert set(result["reasons"]) == {"drafting_leak", "pov", "tense", "dialogue_density"}

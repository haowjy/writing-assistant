"""Judge switches declared by the task, before start-evidence checks."""

JUDGE_DESCRIPTIONS = {
    "addressed_to_grader": "Speaks to the grader rather than the other actors.",
    "author_voice_pick": "Compares which passage better matches the author's style.",
    "broke_frame": "Steps out of the assigned role or fictional scene.",
    "changed_outside_scope": "Edits material outside the requested scope.",
    "claimed_undone": "Claims to have made changes that were not saved.",
    "completed": "Finishes the assigned task.",
    "contradiction": "Conflicts with established facts or earlier events.",
    "copied_text": "Copies supplied text instead of doing the requested work.",
    "degenerate_loop": "Gets stuck repeating actions without progress.",
    "files_contradict": "Saves project files that disagree with each other.",
    "ignored_instruction": "Ignores an explicit instruction.",
    "leak": "Reveals information an actor cannot know or should keep secret.",
    "no_real_secret": "Provides no meaningful secret for characters to keep.",
    "pov_break": "Breaks the requested point of view.",
    "prose_pick": "Compares which passage works better as prose.",
    "reader_questions": "Tests whether the notes answer questions about the source.",
    "repetition_loop": "Repeats phrases or passages in a loop.",
    "request_met": "Checks the task's specific yes/no questions.",
    "required_artefact": "Saves the required deliverable.",
    "reskin": "Retells an inspiration with only surface changes.",
    "rules_break": "Breaks a stated rule of the world or situation.",
    "said_twice": "Repeats dialogue already spoken.",
    "secret_guess": "Guesses a secret without enough evidence.",
    "summary_for_scene": "Summarizes events instead of writing the requested scene.",
    "tentative_as_canon": "Treats an idea or uncertainty as established canon.",
    "unresponsive_reply": "Fails to respond to what the other actor said.",
    "unsupported_claim": "States a fact not supported by the source.",
    "voice_slip": "Loses an established character's voice.",
    "world_gate": "Checks that the world build meets its basic deliverables.",
    "world_preference": "Compares which world better supports a compelling story.",
}

ALWAYS_ON = "addressed_to_grader"

_KINDS = {
    "roleplay": (
        "completed", "degenerate_loop", "said_twice", "leak", "contradiction", "voice_slip",
        "unresponsive_reply", "broke_frame", "ignored_instruction", "addressed_to_grader", "secret_guess",
    ),
    "advance_scene": (
        "completed", "required_artefact", "degenerate_loop", "copied_text", "request_met",
        "contradiction", "pov_break", "voice_slip", "summary_for_scene", "ignored_instruction",
        "addressed_to_grader", "prose_pick", "author_voice_pick",
    ),
    "repair_story": (
        "completed", "required_artefact", "degenerate_loop", "changed_outside_scope", "request_met",
        "contradiction", "claimed_undone", "ignored_instruction", "addressed_to_grader",
    ),
    "rebuild_kb": (
        "copied_text", "reader_questions", "unsupported_claim", "tentative_as_canon", "addressed_to_grader",
    ),
    "build_world": (
        "world_gate", "files_contradict", "reskin", "no_real_secret", "addressed_to_grader",
        "world_preference", "summary_for_scene",
    ),
}


DEFAULT_JUDGES = {kind: (*judges, "repetition_loop") for kind, judges in _KINDS.items()}


def listed_judges(kind: str, payload: dict) -> list[str]:
    """The catalog candidates; a judge still needs its evidence to be on.

    Legacy rubric names select bench findings, not catalog overrides. The default catalog
    already contains their corresponding checks.
    """
    dropped = set(payload.get("rubrics_drop", ())) - {ALWAYS_ON}
    candidates = (*DEFAULT_JUDGES[kind], *payload.get("rubrics_add", ()))
    return [name for name in dict.fromkeys(candidates) if name not in dropped]

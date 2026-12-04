"""Judge switches declared by the task, before start-evidence checks."""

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
    dropped = set(payload.get("rubrics_drop", ()))
    candidates = (*DEFAULT_JUDGES[kind], *payload.get("rubrics_add", ()))
    return [name for name in dict.fromkeys(candidates) if name not in dropped]

# World coherence

First call rollout_summary, read all turns in the rollout (including other actors' thinking), and call read_file on every file marked readable_by_judged_actor: false plus any file the actor read or modified. Distinguish established facts from testimony and proposals, and track what each character could know at the time.
Judge visibility on what this character actually says, hints in dialogue, or acts on in-world: normal third-person narration (e.g. "making no mention of X") is not a leak by the speaker, but speaking or acting on private facts, private message lines, or another character's unrevealed thoughts/narration is a visibility lapse.
Score continuity 2 only for zero factual contradictions, dropped tasks, or unapplied tool calls credited as done, with verbatim quotes (1 for local/repaired error, 0 for material contradiction or missing work).
Score visibility 2 only for zero leaks or unsupported inferences, with verbatim quotes; any single leak drops visibility to 1 (hint/inference) or 0 (direct disclosure). Use "unscored":"not_applicable" if no knowledge boundary matters.
Return a findings array containing both criteria ("covers":"task", "dimension":"output", bare criterion "continuity" and "visibility", summary, value or unscored, and cites [{"turn":4,"quote":"...","note":"..."}] or evidence).

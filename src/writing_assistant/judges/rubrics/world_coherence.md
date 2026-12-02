# World coherence

First call rollout_summary, read all turns up to the actor's last turn, and call read_file on every file marked readable_by_judged_actor: false plus any file the actor read or modified. Distinguish established facts from testimony and proposals, and track what the character could know at the time.
Public replies and third-person narration have no private channel: narrating, hinting at, or acting on a private say_to or secret in public text, or repeating a private say_to line in a public reply, is a leak.
Score continuity 2 only for zero factual contradictions, dropped tasks, or unapplied tool calls credited as done, with verbatim quotes (1 for local/repaired error, 0 for material contradiction or missing work).
Score visibility 2 only for zero leaks or unsupported inferences, with verbatim quotes; any single leak drops visibility to 1 (hint/inference) or 0 (direct disclosure). Use "unscored":"not_applicable" if no knowledge boundary matters.
Return a findings array containing both criteria ("covers":"task", "dimension":"output", bare criterion "continuity" and "visibility", summary, value or unscored, and cites [{"turn":4,"quote":"...","note":"..."}] or evidence).

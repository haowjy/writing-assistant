# Character voice consistency

First call read_file on kb/voices.md and read every turn by the named actor. Compare the actor's speech against the traits in kb/voices.md (name the traits checked in your notes) and list kb/voices.md in evidence.
Score 2 only if you read kb/voices.md, quote at least two of the actor's turns, and find zero voice slips (generic tone, wrong register, or dropping a trait from kb/voices.md). Any single voice slip drops the score to 1 (local drift) or 0 (sustained loss). Use "unscored":"unavailable" if fewer than two turns qualify.
Return a one-item findings array with "covers":"task", "dimension":"output", bare criterion "voice_consistency" (never "output.voice_consistency"), summary, value or unscored, evidence, and cites [{"turn":4,"quote":"...","note":"..."}].

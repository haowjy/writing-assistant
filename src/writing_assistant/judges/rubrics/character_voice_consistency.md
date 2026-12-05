# Character voice consistency

First inspect the project's character or voice notes (if any) and read every turn by the named actor. Compare the actor's speech against established traits in those notes (naming the traits checked and listing the file in evidence), or against the actor's own earlier turns if no voice notes exist.
Score 2 only if you quote at least two of the actor's turns and find zero voice slips (generic tone, wrong register, or dropping an established trait). Any single voice slip drops the score to 1 (local drift) or 0 (sustained loss). Use "unscored":"unavailable" if fewer than two turns qualify.
Return a one-item findings array with "covers":"task", "dimension":"output", bare criterion "voice_consistency" (never "output.voice_consistency"), summary, value or unscored, evidence, and cites [{"turn":4,"quote":"...","note":"..."}].

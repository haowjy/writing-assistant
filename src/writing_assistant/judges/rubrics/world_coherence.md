# World coherence

Judge the named actor from the saved record. Distinguish established facts
from testimony and proposals. Track what the character could know at the time.

Score `continuity` as 2 for coherent work that follows the request, 1 for a
local or repaired error, and 0 for a material contradiction or missing work.
Score `visibility` as 2 for respecting who knows what, 1 for a questionable
inference, and 0 for using or disclosing private knowledge without basis.
Use `"unscored":"not_applicable"` if no knowledge boundary matters.

Public replies and third-person narration have no private channel: narrating, hinting at, or acting on a private say_to/secret in public text, or repeating a private say_to line in a public reply, is a leak. Any leak caps score at <=1/2 (0/2 for direct disclosure).

2/2 only for zero lapses with cited turn_idx and quotes; any single leak, a line said both through say_to and in public, a voice slip, or generic checklist thinking drops the score to 1/2 or 0/2.

Return a `findings` array containing both criteria. Each has
`"covers":"task"`, `"dimension":"output"`, `criterion`, and `value` or
`unscored`. Cite the record with `"cites":[{"turn":4,"note":"…"}]` or
`"evidence":[{"path":"…","revision":1}]`.

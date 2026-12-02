# Thinking about prose

Judge how the target turn’s recorded thinking informs the prose.
Score 2 for a specific writing choice reflected in the prose, 1 for
a relevant consideration with a partial or unclear effect, and 0 for a
material writing problem the thinking misses or worsens.
Use `"unscored":"not_applicable"` when the turn has no prose work.

2/2 only for zero lapses with cited turn_idx and quotes; any single leak, a line said both through say_to and in public, a voice slip, or generic checklist thinking drops the score to 1/2 or 0/2.

Return one finding. Set dimension to `thinking`, criterion to `writing_decision`,
and covers to `{"turn": N}` with the target turn_idx.

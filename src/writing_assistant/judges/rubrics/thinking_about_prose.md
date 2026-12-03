# Thinking about prose

Judge how the target turn's recorded thinking informs the prose. Score 2 only if you quote both a specific craft choice in the turn's thinking and the matching line in the prose that carries it out. Generic checklist thinking (restating the prompt or listing plot beats without a prose choice) drops the score to 1 (partial/unclear effect) or 0 (material writing problem missed or worsened). Use "unscored":"not_applicable" when the turn has no prose work.
Return a one-item findings array with "covers":{"turn":N}, "dimension":"thinking", bare criterion "writing_decision", summary, value or unscored, and cites [{"turn":4,"quote":"...","note":"..."}] or evidence [{"path":"...","revision":1}].

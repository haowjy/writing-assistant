"""Unsloth + TRL training scaffold for the creative-priming tracks (4, 5, 6, 7, 9, 10).

`python -m writing_assistant.priming.train {sft,dpo,grpo} --config run.json`. Needs the `train`
extra (`uv sync --extra train`, or `pip install -e '.[train]'` on Colab); nothing outside this
package imports it.
"""

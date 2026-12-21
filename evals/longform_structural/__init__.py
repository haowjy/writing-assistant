"""3k–5k word short-story / chapter structural evaluation harness.

Held-out evaluation diagnostics only — never wire StoryScope features, XGBoost
p(human), or ConStory CED as GRPO rewards.

Primary references:
- Russell, Rajendhran, Pham, Iyyer, Wieting (COLM 2026), "StoryScope: Investigating
  Idiosyncrasies in AI Fiction", arXiv:2604.03136v6, MIT repo
  https://github.com/jenna-russell/storyscope @ b82d93534ab25dbf20dfe902c21e77d0b0602ca1.
- Li et al. (ACL 2026 Findings), "Lost in Stories: Consistency Bugs in Long Story
  Generation by LLMs", arXiv:2603.05890, MIT repo
  https://github.com/Picrew/ConStory-Bench @ 3f4195adda94d977ad9bd56f58ec51eaf1a1cd93.
"""

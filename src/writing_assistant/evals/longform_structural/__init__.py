"""Long-form (3k–5k word and rolling multi-chapter 15k–100k+ word) structural eval harness.

Held-out evaluation diagnostics only — never wire StoryScope features, XGBoost
p(human), ConStory CED, Curse-of-Knowledge POV leak rates, or chapter-drift metrics
as GRPO rewards.

Primary references:
- Russell, Rajendhran, Pham, Iyyer, Wieting (COLM 2026), "StoryScope: Investigating
  Idiosyncrasies in AI Fiction", arXiv:2604.03136v6, MIT repo
  https://github.com/jenna-russell/storyscope @ b82d93534ab25dbf20dfe902c21e77d0b0602ca1.
- Li et al. (ACL 2026 Findings), "Lost in Stories: Consistency Bugs in Long Story
  Generation by LLMs", arXiv:2603.05890, MIT repo
  https://github.com/Picrew/ConStory-Bench @ 3f4195adda94d977ad9bd56f58ec51eaf1a1cd93.
- Zhang (2026), "The Curse of Knowledge in Role-Playing Language Models",
  arXiv:2610.17327 (POV knowledge-boundary scoping & leak measurement).
"""

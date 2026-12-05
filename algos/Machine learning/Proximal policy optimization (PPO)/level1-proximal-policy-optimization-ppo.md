# Proximal policy optimization (PPO) — Level 1: ELI5

> **Example problems:** Balancing a cart-pole (control), Playing Atari and other video games, Fine-tuning language models with RLHF  ·  **Type:** Reinforcement learning — policy gradient (actor-critic)  ·  **Guarantee:** No global-optimum guarantee; the clipped surrogate keeps each update close to the old policy, a heuristic stand-in for TRPO's monotonic-improvement bound; O(N·T) samples per iteration
> **Used for:** Stable, simple policy-gradient training for control, games and fine-tuning language models
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine learning to balance a broom standing up on your hand. You try for a while, then think back: "when I moved my hand *this* way, the broom stayed up longer; when I moved it *that* way, it fell". Next time you do a little more of the good moves and a little less of the bad ones.

PPO is a computer learning that way, with one important rule: **change your habits only a little each time**. If you changed everything at once because of one lucky try, you might forget what was already working, so PPO keeps every change small and safe.

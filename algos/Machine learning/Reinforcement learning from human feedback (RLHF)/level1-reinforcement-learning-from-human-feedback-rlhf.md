# Reinforcement learning from human feedback (RLHF) — Level 1: ELI5

> **Example problems:** Making a chatbot helpful and harmless (InstructGPT), Summarization tuned to human judgments, Teaching a simulated robot a backflip from comparisons  ·  **Type:** Reinforcement learning — preference-based reward learning  ·  **Guarantee:** No global-optimum guarantee; a Bradley–Terry reward model fit by logistic loss, then KL-regularized policy optimization (usually PPO); over-optimizing the learned reward is a known failure (Gao et al. 2023)
> **Used for:** Aligning a model's behavior with human preferences when the goal is hard to write down as a reward
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a robot cook that wants to make food you love, but you can't explain what "yummy" means. So you taste two of its dishes and point at the one you like better, again and again. From all that pointing, the robot builds a little **taste-guesser** in its head that can guess which dish you'd pick.

Then the robot practises cooking to make the taste-guesser happy. There's one rule: it can only change its old recipes **a little bit at a time**. Otherwise it might find a silly trick, like piling on sugar, that fools the taste-guesser but isn't food you actually want.

That's how chatbots learn to give answers people like: people pick the better of two answers, and the chatbot practises pleasing a guesser that learned from those picks.

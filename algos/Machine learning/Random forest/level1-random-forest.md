# Random forest — Level 1: ELI5

> **Example problems:** Credit risk / loan default, Feature-importance ranking, Medical diagnosis  ·  **Type:** Supervised — bagging (parallel ensemble of decision trees)  ·  **Guarantee:** No optimality guarantee; generalization error converges as trees → ∞, bounded by tree strength and correlation (Breiman 2001)
> **Used for:** Robust, low-tuning classification and regression by averaging many decorrelated decision trees
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine you want to guess how many sweets are in a big jar. One friend's guess might be way too high, and another's way too low. But if you ask a whole class and take the answer most of them agree on, you usually land close to the truth, because their mistakes point in different directions and cancel out.

A random forest is **a crowd of simple question-asking helpers that vote**. Each helper learned from a slightly different pile of examples and was only allowed to look at some of the clues, so they all think a little differently. Then the most popular answer wins.

Banks use it to guess whether someone will pay back a loan: hundreds of helpers each look at the person's money habits, and the bank goes with what most of them say.

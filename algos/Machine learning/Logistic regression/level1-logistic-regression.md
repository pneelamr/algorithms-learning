# Logistic regression — Level 1: ELI5

> **Example problems:** Spam detection, Credit default prediction, Disease diagnosis (yes / no)  ·  **Type:** Supervised — probabilistic classification (linear)  ·  **Guarantee:** Convex negative log-likelihood → global optimum (unique with L2 regularization); unregularized weights diverge on separable data
> **Used for:** Predicting class probabilities with an interpretable linear model; the default baseline for binary classification
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a grown-up sorting the mail. For every letter they look for clues, like "FREE!" written in big letters or lots of shouting, and each clue makes them a little more suspicious. Lots of bad clues and they say "this is almost surely junk"; no bad clues and they say "this is almost surely a real letter"; a few clues and they say "hmm, could go either way."

Logistic regression is that **suspicion meter**. It learns from old letters how much each clue should count, and then, instead of just shouting "junk!" or "real!", it says *how sure* it is, like "I'm 9 out of 10 sure this one is junk."

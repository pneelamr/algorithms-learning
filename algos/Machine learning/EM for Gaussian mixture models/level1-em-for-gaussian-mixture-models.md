# EM for Gaussian mixture models — Level 1: ELI5

> **Example problems:** Separating overlapping populations (e.g. heights of two groups), Speaker identification, Background subtraction in video  ·  **Type:** Unsupervised — soft clustering & density estimation  ·  **Guarantee:** Each EM step never decreases likelihood; local optimum only; likelihood is unbounded if a component collapses onto one point (needs regularization)
> **Used for:** Soft clustering and density estimation with overlapping, elliptical clusters
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine two classes, the little kids and the big kids, all mixed up on one playground, and nobody is wearing a name tag. You guess how tall a typical little kid and a typical big kid are. Then you look at each child and say "probably little", "probably big", or "hmm, could be either!"

Now you fix your guesses using the children you put in each group, and look at everyone again. You keep **guessing, then fixing, then guessing again** until your guesses stop changing. That's what EM does: it finds the hidden groups inside a mixed-up crowd, even when the groups overlap.

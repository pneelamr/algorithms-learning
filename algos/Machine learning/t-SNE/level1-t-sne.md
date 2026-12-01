# t-SNE — Level 1: ELI5

> **Example problems:** Visualizing MNIST digits in 2D, Single-cell RNA-seq visualization, Word-embedding visualization  ·  **Type:** Unsupervised — nonlinear dimensionality reduction (visualization)  ·  **Guarantee:** Non-convex KL objective → local optima, run-to-run variation; preserves local neighborhoods, not global distances or cluster sizes; O(n²), O(n log n) with Barnes–Hut
> **Used for:** Visualizing high-dimensional data in 2D/3D while keeping similar points close together
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a huge pile of drawings that children made, and you have to pin them all onto one small board. You want drawings that look alike to hang right next to each other, so you keep moving them: you slide look-alike drawings together and nudge drawings that look different a little farther apart, again and again, until every look-alike group has its own patch of the board.

t-SNE does exactly that with pictures of handwritten numbers. When it's finished, all the drawings of the same number sit together in their own little island.

One thing to remember: the board only promises that **close friends end up close**. How big each island is, and how far one island sits from another, doesn't really mean anything.

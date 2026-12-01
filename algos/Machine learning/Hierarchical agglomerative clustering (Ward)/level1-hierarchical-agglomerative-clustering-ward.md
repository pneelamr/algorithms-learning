# Hierarchical agglomerative clustering (Ward) — Level 1: ELI5

> **Example problems:** Gene-expression / phylogenetic trees, Customer segmentation, Document taxonomy  ·  **Type:** Unsupervised — clustering (hierarchical)  ·  **Guarantee:** Deterministic greedy merges, each the smallest possible increase in within-cluster variance; hierarchy is not globally optimal; O(n²) memory, O(n² log n)+ time
> **Used for:** Building a tree (dendrogram) of nested clusters without choosing the number of clusters up front
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a playground full of kids and you want to make teams. First, the two kids standing closest together hold hands. Then the next closest pair, or a kid and a small group, join up, always picking the join that keeps every group snug and tight. Bit by bit the small groups join into bigger groups until everyone is holding hands in one big circle.

If you remember the order everybody joined, you get a family tree of groups. Then you can stop at any moment you like: "two big teams", "five small teams", and the groups are already made.

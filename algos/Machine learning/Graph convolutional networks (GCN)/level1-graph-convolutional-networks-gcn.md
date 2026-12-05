# Graph convolutional networks (GCN) — Level 1: ELI5

> **Example problems:** Topic classification of papers in a citation network (Cora), Fraud detection in transaction graphs, Molecular property prediction  ·  **Type:** Semi-supervised — node classification on graphs (neural network)  ·  **Guarantee:** No global-optimum guarantee (non-convex); O(|E|·F) per layer with sparse operations; message passing can distinguish at most what the 1-WL graph-isomorphism test can (Xu et al. 2019; Morris et al. 2019)
> **Used for:** Learning from graph-structured data by repeatedly mixing each node's features with its neighbors'
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a new kid joins your class and you want to guess what game they like. You don't know them yet, but you can see who they sit with. If all their friends love soccer, the new kid probably likes soccer too.

A GCN guesses things the same way. Every thing in a big web, like a science paper that points to other papers, **listens to its friends**, mixes what they say with what it already knows, and then does it again with the friends of its friends. After a couple of rounds, even a paper nobody labelled can be sorted, because its friends told it which group it belongs to.

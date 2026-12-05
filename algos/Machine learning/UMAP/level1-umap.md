# UMAP — Level 1: ELI5

> **Example problems:** Visualizing handwritten digits (MNIST), Single-cell RNA-seq maps, Exploring clusters of text embeddings  ·  **Type:** Unsupervised — visualization & dimensionality reduction (manifold learning)  ·  **Guarantee:** No global-optimum guarantee (non-convex, stochastic layout); built on an approximate k-NN graph, so it scales to millions of points; keeps more global structure than t-SNE in practice, not provably
> **Used for:** Fast 2-D/3-D maps of high-dimensional data that keep local neighborhoods, and general nonlinear dimensionality reduction
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine every kid in a huge school writes down the names of their few best friends. Then everyone goes out to the playground, and we tie a stretchy rope between each pair of friends. The ropes pull friends close, and kids who aren't friends gently push each other away until everyone settles.

UMAP does that with pictures of handwritten numbers. Each picture finds the pictures that look most like it, and then all of them are placed on a flat page so look-alikes end up in the same little group: all the 3s together, all the 7s together.

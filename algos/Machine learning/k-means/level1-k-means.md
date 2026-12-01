# k-means — Level 1: ELI5

> **Example problems:** Customer segmentation, Image color quantization, Document clustering  ·  **Type:** Unsupervised — clustering  ·  **Guarantee:** Lloyd iterations never increase the objective and terminate, but reach a local optimum only; k-means++ seeding is O(log k)-competitive in expectation
> **Used for:** Partitioning unlabeled data into k compact groups around centroids
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine three ice-cream trucks parking in a big park full of children. Every child runs to the truck **closest to them**. Then each truck drives to the **middle of its own crowd** of children, so nobody has to walk far. The children check again and switch to whichever truck is now closest, the trucks move to the middle again, and they keep doing this until nobody switches anymore.

That's k-means: **put a few meeting points down, let everything join its nearest one, move each point to the middle of its group, and repeat until the groups stop changing.** At the end, you've sorted everything into groups of things that sit close together, without anyone telling you what the groups were.

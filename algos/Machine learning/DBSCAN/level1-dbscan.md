# DBSCAN — Level 1: ELI5

> **Example problems:** Geospatial hotspot clustering (GPS points), Outlier / noise detection, Image segmentation  ·  **Type:** Unsupervised — density-based clustering  ·  **Guarantee:** No objective optimized; core-point clusters are deterministic, border points depend on visit order; O(n log n) typical with a spatial index, O(n²) worst case
> **Used for:** Finding arbitrarily shaped clusters and labeling sparse points as noise, without choosing the number of clusters
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a big playground seen from above. Some kids are huddled close together in crowds, and a few are wandering around alone.

DBSCAN finds the crowds by asking each kid one question: **"How many friends are standing right next to you?"** A kid with lots of friends close by is in the middle of a crowd. Crowds join up whenever their middle kids stand close together, so a crowd can be a round huddle or a long, wiggly line. A kid standing right beside a crowd, but without many friends of their own, counts as being on its edge. A kid with nobody nearby is just wandering alone, and DBSCAN leaves them out of every crowd.

People use it on maps: put a dot wherever a taxi picked someone up, and DBSCAN finds the busy spots and ignores the odd lonely pickup.

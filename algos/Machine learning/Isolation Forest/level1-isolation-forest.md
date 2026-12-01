# Isolation Forest — Level 1: ELI5

> **Example problems:** Credit-card fraud detection, Network intrusion detection, Sensor fault detection  ·  **Type:** Unsupervised — anomaly detection (tree ensemble)  ·  **Guarantee:** No formal accuracy guarantee; score from expected path length normalized by c(ψ); O(t·ψ log ψ) training, independent of n
> **Used for:** Unsupervised anomaly detection by how quickly random splits isolate a point
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine children playing in a big playground, most of them bunched together near the swings and one child standing all alone by the far fence. You play a game: draw a chalk line across the playground anywhere you like, then another, then another, until every child has a patch of ground to themselves.

The child by the fence gets a patch of their own after just one or two lines. The children in the crowd need lots and lots of lines before each one is alone.

Isolation Forest plays that game many times with made-up lines and asks: **who gets fenced off fastest?** Whoever is easiest to separate is the odd one out. Banks use it to spot a strange purchase hiding among millions of ordinary ones.

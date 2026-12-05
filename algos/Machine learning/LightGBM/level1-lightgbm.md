# LightGBM — Level 1: ELI5

> **Example problems:** Click-through-rate prediction for ads, Credit default prediction, Learning to rank for search  ·  **Type:** Supervised — gradient-boosted decision trees (histogram-based)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; histogram split finding costs O(#bins·d) per node instead of O(n·d); GOSS sampling comes with an approximation-error bound (Ke et al. 2017)
> **Used for:** Fast, memory-efficient gradient boosting on large tabular datasets
> **Level 1 of 6** — explain-like-I'm-5: one analogy, no jargon. See sibling files for other levels.

---

Imagine a big team of friends guessing which kids at a party will want a balloon. The first friend makes a rough guess, the next friend fixes the first friend's worst mistakes, the next fixes what's still wrong, and together they get very good.

LightGBM is that team, made **fast**. Instead of looking at every kid one by one, the friends sort the kids into a few **buckets** ("little", "middle", "big") and look at the buckets. And they spend most of their time on the kids they guessed **most wrong**, only glancing at the ones they already got right.

Websites use it to guess which ads you might tap, by learning from millions of earlier taps very quickly.

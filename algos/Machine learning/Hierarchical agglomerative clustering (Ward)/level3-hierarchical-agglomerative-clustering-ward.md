# Hierarchical agglomerative clustering (Ward) — Level 3: High-school student

> **Example problems:** Gene-expression / phylogenetic trees, Customer segmentation, Document taxonomy  ·  **Type:** Unsupervised — clustering (hierarchical)  ·  **Guarantee:** Deterministic greedy merges, each the smallest possible increase in within-cluster variance; hierarchy is not globally optimal; O(n²) memory, O(n² log n)+ time
> **Used for:** Building a tree (dendrogram) of nested clusters without choosing the number of clusters up front
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Six genes, each measured under two conditions: an activity score under **heat** stress (x) and under **drought** (y). Genes with similar scores respond alike and may work together.

| Gene | Heat x | Drought y |
|---|---|---|
| A | 0 | 2 |
| B | 2 | 4 |
| C | 4 | 5 |
| D | 6 | 4 |
| E | 6 | 5 |
| F | 8 | 4 |

**Goal:** build the full tree of nested clusters with Ward's method, then decide where to cut it.

## Step 0 — What a merge "costs"

A cluster's **spread** (SSE, the *sum of squared errors*) is the sum of squared distances from each member to the cluster's centre (its average point). A single gene has spread 0.

**Ward's rule:** merge the two clusters whose union **increases the total spread the least**. There's a shortcut for that increase:

  **cost(P, Q) = (n_P × n_Q) / (n_P + n_Q) × (distance between the centres of P and Q)²**

For two single genes, n_P = n_Q = 1, so the cost is just **(distance²) / 2**.

Squared distances between the genes (Δx² + Δy²):

| | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| **A** | · | 8 | 25 | 40 | 45 | 68 |
| **B** | | · | 5 | 16 | 17 | 36 |
| **C** | | | · | 5 | 4 | 17 |
| **D** | | | | · | **1** | 4 |
| **E** | | | | | · | 5 |
| **F** | | | | | | · |

## Step 1 — Merge D and E (cost 0.5)

The smallest squared distance is D–E = 1, so the cost is 1/2 = **0.5**. New cluster **DE** with centre ((6 + 6)/2, (4 + 5)/2) = **(6, 4.5)**. Total spread so far: 0.5.

## Step 2 — Merge B and C (cost 2.5), *not* C with DE

The cheapest candidates now:

| Candidate | Sizes | Centre distance² | Cost |
|---|---|---|---|
| B + C | 1, 1 | 5 | 5/2 = **2.5** |
| C + DE | 1, 2 | (6 − 4)² + (4.5 − 5)² = 4.25 | (2/3) × 4.25 = 2.833 |
| DE + F | 2, 1 | (8 − 6)² + (4 − 4.5)² = 4.25 | (2/3) × 4.25 = 2.833 |
| A + B | 1, 1 | 8 | 4.0 |

Notice: C is **closer** to DE's centre (4.25) than to B (5). Yet Ward merges B and C, because joining a cluster of 2 carries the size factor 2/3 instead of 1/2. Adding a point to a bigger cluster costs more. New cluster **BC**, centre **(3, 4.5)**. Total spread: 0.5 + 2.5 = 3.0.

## Step 3 — Merge DE and F (cost 2.833)

| Candidate | Cost |
|---|---|
| DE + F | (2/3) × 4.25 = **2.833** |
| BC + DE | (2·2/4) × 9 = 9.0 |
| A + BC | (2/3) × 15.25 = 10.167 |

New cluster **DEF**, centre ((6 + 6 + 8)/3, (4 + 5 + 4)/3) = **(6.67, 4.33)**. Total spread: 5.833.

## Step 4 — Merge A into BC (cost 10.167)

Three clusters are left: A, BC, DEF.

| Candidate | Sizes | Centre distance² | Size factor | Cost |
|---|---|---|---|---|
| A + BC | 1, 2 | (3 − 0)² + (4.5 − 2)² = 15.25 | 2/3 | **10.167** |
| BC + DEF | 2, 3 | 13.47 | 6/5 | 16.167 |
| A + DEF | 1, 3 | 49.89 | 3/4 | 37.417 |

Again the size factor decides. The two closest *centres* are BC and DEF (13.47), but merging two multi-gene clusters costs 6/5 of that. Ward instead absorbs the lone gene A into BC. New cluster **ABC**, centre **(2, 3.67)**. Total spread: 16.0.

## Step 5 — The final merge (cost 33.333)

ABC + DEF: sizes 3 and 3 give the factor 9/6 = 1.5; centre distance² = (6.67 − 2)² + (4.33 − 3.67)² = 22.22; cost = 1.5 × 22.22 = **33.333**. Total spread: **49.333**.

## Step 6 — The tree (dendrogram)

| Merge | Joins | Cost (height) | Total spread after | Clusters left |
|---|---|---|---|---|
| 1 | D + E | 0.5 | 0.5 | 5 |
| 2 | B + C | 2.5 | 3.0 | 4 |
| 3 | DE + F | 2.833 | 5.833 | 3 |
| 4 | A + BC | 10.167 | 16.0 | 2 |
| 5 | ABC + DEF | 33.333 | 49.333 | 1 |

Drawn with each joint at its merge cost (not to scale):

```
  cost
  33.3         ┌──────────┴───────────┐
  10.2     ┌───┴────┐                 │
   2.8     │        │             ┌───┴────┐
   2.5     │     ┌──┴──┐          │        │
   0.5     │     │     │       ┌──┴──┐     │
           A     B     C       D     E     F
```

**Check:** the spread of all six genes around their overall centre (4.33, 4) is 43.33 (in x) + 6 (in y) = **49.333**, exactly the sum of the five merge costs. Every merge adds precisely its cost to the total spread, never more and never less.

## Step 7 — Cut the tree

Read the costs from the top: 33.3, 10.2, 2.8, 2.5, 0.5. The biggest jump is from 10.2 to 33.3, so the last merge glued together two groups that really are different.

- **Cut between 10.2 and 33.3 → 2 clusters:** {A, B, C} and {D, E, F}, low-heat responders vs. high-heat responders.
- **Cut between 2.8 and 10.2 → 3 clusters:** {A}, {B, C}, {D, E, F}. Gene A is something of a loner.

No new computation is needed to switch between these answers: the tree already holds every level.

## Why it works

- **Spread only goes up, by exactly the merge cost.** Total spread starts at 0 (six singletons) and ends at the spread of the whole dataset. Each step spends the least possible amount of it, so the clusters at every level are as tight as the one-step-at-a-time rule allows.
- **The size factor n_P·n_Q/(n_P + n_Q)** makes big-with-big merges expensive. Clusters therefore tend to grow evenly, and lone points get absorbed before two established groups collide.
- **Same yardstick as k-means.** Both methods measure a clustering by its total spread. Ward builds the whole tree with that yardstick, while k-means optimizes one fixed k.

## Where it can go wrong

- **Greedy means no take-backs.** For 2 clusters, Ward's cut {A, B, C} + {D, E, F} has total spread 12.67 + 3.33 = **16.0**. Checking all 31 ways to split six genes in two, the best is {A, B} + {C, D, E, F}, with spread 4 + 9 = **13.0**. Ward can't find it, because it glued B to C in Step 2 and never reconsiders. (Its 3-cluster cut, spread 5.833, happens to be the best possible 3-way split.)
- **Scale.** If drought were measured on a 0–80 scale instead of 0–8, the y differences would dominate every distance and the tree would change. Standardize the measurements first when their units differ.
- **Round blobs only.** Ward measures spread around a centre, so a long, curved group of genes gets cut into pieces.
- **Memory.** Every pair's distance is kept: 15 pairs here, but 20,000 genes means 20,000 × 19,999 / 2 ≈ **200 million** pairs, about 1.6 GB as 8-byte numbers.
- **Ties.** If two merges cost exactly the same, the choice is arbitrary, and different software can produce different trees.

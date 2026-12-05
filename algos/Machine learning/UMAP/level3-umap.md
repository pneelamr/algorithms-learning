# UMAP — Level 3: High-school student

> **Example problems:** Visualizing handwritten digits (MNIST), Single-cell RNA-seq maps, Exploring clusters of text embeddings  ·  **Type:** Unsupervised — visualization & dimensionality reduction (manifold learning)  ·  **Guarantee:** No global-optimum guarantee (non-convex, stochastic layout); built on an approximate k-NN graph, so it scales to millions of points; keeps more global structure than t-SNE in practice, not provably
> **Used for:** Fast 2-D/3-D maps of high-dimensional data that keep local neighborhoods, and general nonlinear dimensionality reduction
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Real MNIST digits have 784 pixels. Here are six tiny **5 × 3 "digits"** (15 pixels, # = ink = 1, . = blank = 0): two 1s, two 7s, two 0s. They are the same pictures as in the t-SNE Level 3, except that 7a's top bar is one pixel shorter (that avoids a tie in Step 2).

```
  1a    1b    7a    7b    0a    0b
  .#.   .#.   .##   ###   ###   .#.
  ##.   ##.   ..#   ..#   #.#   #.#
  .#.   .#.   ..#   .#.   #.#   #.#
  .#.   .#.   .#.   .#.   #.#   #.#
  ###   .#.   .#.   .#.   ###   .#.
```

**Goal:** give each picture a dot on a page (x, y) so look-alikes sit together. UMAP never sees the labels; we use them only to check.

**Setting:** each picture keeps its **3 nearest** pictures. In the `umap-learn` library this is `n_neighbors=4`, because the library counts each point as its own first neighbor.

## Step 1 — Distances

For 0/1 pictures, the number of pixels that differ is the **squared** distance d². UMAP uses the ordinary distance d = √(d²).

| d² | 1a | 1b | 7a | 7b | 0a | 0b |
|---|---|---|---|---|---|---|
| **1a** | 0 | 2 | 8 | 7 | 10 | 10 |
| **1b** | 2 | 0 | 6 | 5 | 12 | 8 |
| **7a** | 8 | 6 | 0 | 3 | 8 | 6 |
| **7b** | 7 | 5 | 3 | 0 | 9 | 9 |
| **0a** | 10 | 12 | 8 | 9 | 0 | 4 |
| **0b** | 10 | 8 | 6 | 9 | 4 | 0 |

## Step 2 — Neighbors and each picture's own ruler

For each picture i:

- **ρ (rho)** = the distance to its nearest neighbor;
- **σ (sigma)** = a "ruler width" chosen so its 3 friendship strengths add up to **log₂(4) = 2**;
- **strength** to neighbor j = e^(−(dᵢⱼ − ρ)/σ). The nearest neighbor always gets e⁰ = **1**.

**Finding σ for 1a.** Its neighbors are 1b (d = √2 = 1.414, so ρ = 1.414), 7b (√7 = 2.646) and 7a (√8 = 2.828). The gaps beyond ρ are 1.232 and 1.414.

| σ | strength to 7b | strength to 7a | total (1 + both) |
|---|---|---|---|
| 0.5 | 0.085 | 0.059 | 1.144 |
| 1.0 | 0.292 | 0.243 | 1.535 |
| 1.5 | 0.440 | 0.390 | 1.830 |
| 2.0 | 0.540 | 0.493 | 2.033 |
| 3.0 | 0.663 | 0.624 | 2.287 |

The target 2 lies between σ = 1.5 and 2.0. Halving the interval repeatedly (a binary search) gives **σ = 1.905**, with strengths **1, 0.524, 0.476**.

All six pictures:

| Picture | 3 nearest (distance) | ρ | σ | Strengths |
|---|---|---|---|---|
| 1a | 1b (1.414), 7b (2.646), 7a (2.828) | 1.414 | 1.905 | 1, 0.524, 0.476 |
| 1b | 1a (1.414), 7b (2.236), 7a (2.449) | 1.414 | 1.334 | 1, 0.540, 0.460 |
| 7a | 7b (1.732), 1b (2.449), 0b (2.449) | 1.732 | 1.035 | 1, 0.500, 0.500 |
| 7b | 7a (1.732), 1b (2.236), 1a (2.646) | 1.732 | 0.992 | 1, 0.602, 0.398 |
| 0a | 0b (2.000), 7a (2.828), 7b (3.000) | 2.000 | 1.315 | 1, 0.533, 0.467 |
| 0b | 0a (2.000), 7a (2.449), 1b (2.828) | 2.000 | 0.893 | 1, 0.605, 0.395 |

Every picture gets the **same total**, 2, no matter how crowded its neighborhood is. The 0s are farther from everything (ρ = 2.0) than the 1s (ρ = 1.414), yet each 0 still gets a full-strength best friend. That's the "uniform" in UMAP: each point measures distance with its own ruler.

## Step 3 — Combine both directions

"i lists j" and "j lists i" can have different strengths. UMAP merges them with the **fuzzy OR**:

**w = s₁ + s₂ − s₁ × s₂** (the chance that at least one of two independent events happens).

| Pair | i → j | j → i | Combined w |
|---|---|---|---|
| 1a–1b, 7a–7b, 0a–0b | 1 | 1 | **1.000** |
| 1b–7b | 0.540 | 0.602 | **0.817** |
| 0b–7a | 0.605 | 0.500 | **0.802** |
| 1b–7a | 0.460 | 0.500 | **0.730** |
| 1a–7b | 0.524 | 0.398 | **0.714** |
| 0a–7a | 0.533 | 0 | **0.533** |
| 1a–7a | 0.476 | 0 | **0.476** |
| 0a–7b | 0.467 | 0 | **0.467** |
| 0b–1b | 0.395 | 0 | **0.395** |

There are 11 ropes. The twins are tied at full strength. The 7s are tied to both the 1s (shared stem) and the 0s (shared top bar). The 1s and 0s are joined only by one weak rope.

## Step 4 — How close is "close" on the page?

On the page, UMAP turns a distance d into a closeness

**q(d) = 1 / (1 + a·d^(2b))**, with a = 1.577 and b = 0.895.

Those two numbers come from fitting this curve to "closeness 1 up to distance `min_dist` = 0.1, then fading". We recomputed the fit and got the library's values.

| d on page | 0.1 | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| q(d) | 0.975 | 0.884 | 0.687 | 0.388 | 0.155 | 0.050 |

**The aim:** for every pair, make q on the page match w from the data. Roped pairs (w near 1) should end up close; unroped pairs (w = 0) far apart. The mismatch is measured by the **cross-entropy**

w·ln(w/q) + (1 − w)·ln((1 − w)/(1 − q)),

which is 0 when q = w and grows as they disagree.

## Step 5 — One pull and one push

Start from a scrambled layout:

| | 1a | 7b | 0a | 0b | 1b | 7a |
|---|---|---|---|---|---|---|
| (x, y) | (0, 0) | (2, 0) | (4, 0) | (0, 3) | (2, 3) | (4, 3) |

Total cross-entropy over all 15 pairs: **16.41**.

**Pull (rope 1a–1b, w = 1).** The distance is √13 = 3.606, so q = 0.060: far too weak for a full-strength rope. The library's pull is

step = −2ab·d^(2(b−1)) / (1 + a·d^(2b)) × (position of 1a − position of 1b) = −0.1294 × (−2, −3) = **(+0.259, +0.388)**.

1a moves to (0.259, 0.388) and 1b moves the opposite way to (1.741, 2.612). The new distance is 2.672 and q = 0.098. This pair's cross-entropy falls from 2.813 to 2.319.

**Push (1a against a random sample, 0a).** UMAP doesn't check every non-friend. It picks 5 random points per pull and pushes away from each:

step = 2b / ((0.001 + d²)(1 + a·d^(2b))) × (position of 1a − position of 0a).

0a is 3.761 away, so the coefficient is only 0.0071 and the step is **(−0.026, +0.003)**: a tiny nudge.

**How the forces depend on distance** (move size for a rope of strength 1, at learning rate 1):

| d | 0.1 | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| Pull | 0.45 | 0.83 | 1.12 | 1.10 | 0.76 | 0.43 |
| Push | ≥ 4 (capped) | ≥ 4 (capped) | 2.45 | 0.69 | 0.14 | 0.02 |

Pushes are huge up close and vanish far away. Pulls are moderate at every distance. So friends get pulled in from far away, and anybody who comes too close gets shoved out. (The library caps each coordinate of a step at ±4.)

## Step 6 — Run the whole loop

1. **Sample ropes by strength.** The 500 rounds (the library's default for small datasets) visit a rope of strength 1 every round, and the 0.395 rope about every 2.5 rounds (1/0.395 = 2.53).
2. **Each visit:** pull the pair together (both ends move), then push one end away from 5 random points.
3. **Cool down:** the step size (learning rate) falls in a straight line from 1 to 0 over the 500 rounds.

Our pure-Python copy of the library's loop (random seed 1) ends with cross-entropy **4.88**, down from 16.41. Shifted so the centre is at (0, 0), the layout is:

```
   y
 0.76 |                     0a
 0.39 |                            0b
 0.06 | 1b
-0.13 |            7b
-0.47 |                     7a
-0.62 |   1a
      +--------------------------------  x from −1.2 (left) to 1.2 (right)
```

- **Twins:** 1a–1b 0.71, 7a–7b 0.85, 0a–0b 0.71 apart.
- **Between digits:** the closest 1–7 pair is 0.88 apart and the closest 7–0 pair 1.03. The 1s and 0s are at least **1.8** apart.

The map is a chain **1s — 7s — 0s**, which is exactly what the pixels say: a 7 shares its stem with a 1 and its top bar with a 0.

**Randomness.** Over 10 random seeds, every 1 and every 0 always ended nearest its twin. The 7s, which really do sit between the other digits in pixel space, ended nearest their twin in 6 of the 10 runs.

## Why it works

- **Neighbors only.** Distances between dissimilar pictures (1a to 0a) are never used directly. UMAP trusts only short distances, which are the reliable ones in high dimensions, and lets long-range layout emerge from the chain of ropes.
- **Each point's own ruler** gives sparse and dense regions equal say, so unusual handwriting still gets placed next to its closest match.
- **Pull versus push.** Cross-entropy has two halves: "roped pairs should be close" (the pull) and "unroped pairs should be far" (the push). Sampling only 5 random pushes per pull makes each round cheap: the work grows with the number of ropes, not with the number of pairs.
- **min_dist** sets how tightly a group may pack. With 0.1, twins could get very close, but the random pushes and the other ropes hold them at about 0.7 here.

## Where it can go wrong

- **Tiny data, crowded neighbor lists.** Here each picture's 3 neighbors are half of the whole dataset, so cross-digit ropes are as strong as 0.8. With 70,000 MNIST digits and 15 neighbors, almost all of a picture's neighbors are the same digit, and the islands separate cleanly.
- **Distances between islands are not trustworthy.** The 1.8 between 1s and 0s comes from the chain of ropes and random pushes, not from the pixel distance 2.8–3.5.
- **Settings matter.** More neighbors means more cross-digit ropes and a more connected map; a larger `min_dist` spreads each group out.
- **Random starts and random pushes** make each run a little different (the 7s above). Fix the seed for repeatability and compare several runs before trusting fine structure.
- **The real library starts smarter.** By default it places the points using the rope network itself (a "spectral" start), not a scrambled grid, so it begins nearer a good answer.

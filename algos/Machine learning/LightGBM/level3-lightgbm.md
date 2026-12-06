# LightGBM — Level 3: High-school student

> **Example problems:** Click-through-rate prediction for ads, Credit default prediction, Learning to rank for search  ·  **Type:** Supervised — gradient-boosted decision trees (histogram-based)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; histogram split finding costs O(#bins·d) per node instead of O(n·d); GOSS sampling comes with an approximation-error bound (Ke et al. 2017)
> **Used for:** Fast, memory-efficient gradient boosting on large tabular datasets
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Twelve ad impressions, with two facts about each: the ad's **position** on the page (1 = top slot) and how many ads this user clicked in the past month (**past clicks**).

| Impression | Position | Past clicks | Clicked? |
|---|---|---|---|
| A | 1 | 0 | no |
| B | 2 | 1 | no |
| C | 1 | 2 | **yes** |
| D | 3 | 0 | no |
| E | 4 | 2 | no |
| F | 3 | 1 | no |
| G | 1 | 4 | **yes** |
| H | 1 | 7 | **yes** |
| I | 2 | 5 | **yes** |
| J | 3 | 8 | no |
| K | 4 | 3 | no |
| L | 2 | 9 | no |

**Goal:** predict the click probability for new impressions. Real ad click rates are far lower (a few percent or less); 4 clicks in 12 keeps the arithmetic visible.

**Settings.** Each tree may have **3 leaves** (LightGBM's default is 31). Each leaf needs at least 2 impressions (default 20). The learning rate is **0.5** (default 0.1), so changes show up in two rounds.

## Step 0 — Start from the overall click rate

4 of 12 clicked, so p = 1/3. Boosting works in **log-odds**: score = ln(p / (1 − p)) = ln(0.5) = **−0.693** for everyone.

The model's average **log-loss** (how surprised it is by what really happened; lower is better) starts at **0.637**.

## Step 1 — Each impression's "push"

For log-loss, two numbers per impression tell the next tree what to fix:

- **gradient g = p − y** (y = 1 if clicked): which way and how hard to push. Clicked: 0.333 − 1 = **−0.667** (push the score up). Not clicked: **+0.333** (push it down).
- **hessian h = p(1 − p)** = 0.333 × 0.667 = **0.222**: how confident the push is. Same for everyone in round 1.

## Step 2 — Bucket the facts once, then fill histograms

Before training, LightGBM sorts each fact into a few **bins** and never looks at raw values again. Position gets bins 1 | 2 | 3 | 4; past clicks gets bins 0 | 1–2 | 3–5 | 6–9 (LightGBM allows up to 255).

For each bin, add up three things: the count, the sum of gradients **G**, and the sum of hessians **H**. One pass over the 12 rows fills both histograms:

| Position bin | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Impressions | A, C, G, H | B, I, L | D, F, J | E, K |
| G | −1.667 | 0.000 | +1.000 | +0.667 |
| H | 0.889 | 0.667 | 0.667 | 0.444 |

| Past-clicks bin | 0 | 1–2 | 3–5 | 6–9 |
|---|---|---|---|---|
| Impressions | A, D | B, C, E, F | G, I, K | H, J, L |
| G | +0.667 | +0.333 | −1.000 | 0.000 |
| H | 0.444 | 0.889 | 0.667 | 0.667 |

## Step 3 — Score every boundary between bins

A split sends bins to the left or right. Its **gain** is

**gain = G_L² / H_L + G_R² / H_R − G² / H**

Big gain means the two sides want very different pushes. Here the total G is 0, so the last term is 0:

| Question | Left (G, H) | Right (G, H) | Gain |
|---|---|---|---|
| **Position = 1?** | (−1.667, 0.889) | (+1.667, 1.778) | 3.125 + 1.563 = **4.688** |
| Position ≤ 2? | (−1.667, 1.556) | (+1.667, 1.111) | 1.786 + 2.500 = 4.286 |
| Position ≤ 3? | (−0.667, 2.222) | (+0.667, 0.444) | 1.200 |
| Past clicks = 0? | (+0.667, 0.444) | (−0.667, 2.222) | 1.200 |
| Past clicks ≤ 2? | (+1.000, 1.333) | (−1.000, 1.333) | 1.500 |
| Past clicks ≤ 5? | (0.000, 2.000) | (0.000, 0.667) | 0.000 |

That's **3 + 3 = 6 boundaries**, however many impressions there are. With a billion impressions it would still be 6 per node (or 254 per fact with 255 bins). Filling the histograms still touches every row; that's the cost GOSS attacks in Step 6.

**Winner: "position = 1?"** Top slot {A, C, G, H} goes left, everything else right.

## Step 4 — Grow leaf-wise: split where it helps most

We have 2 leaves and may have 3. LightGBM finds the best split *inside each leaf* and makes only the better one:

- **Top slot {A, C, G, H}:** best is "past clicks ≤ 2?": {A, C} vs {G, H}, gain 0.25 + 4.00 − 3.125 = **1.125**.
- **Other slots (8 impressions):** best is "position ≤ 2?": {B, I, L} vs {D, E, F, J, K}, gain 0 + 2.5 − 1.5625 = **0.9375**.

1.125 > 0.9375, so only the top-slot leaf splits. A **level-wise** tree (XGBoost's classic default) would split both and have 4 leaves; leaf-wise spends the leaf budget where it buys the most.

**Histogram subtraction.** To score the two children, LightGBM builds the histogram of the *smaller* child (4 rows) and gets the bigger one by subtracting it from the parent, bin by bin. For past clicks:

| Bin | 0 | 1–2 | 3–5 | 6–9 |
|---|---|---|---|---|
| Parent (count, G) | 2, +0.667 | 4, +0.333 | 3, −1.000 | 3, 0.000 |
| − Top slot (built: A, C, G, H) | 1, +0.333 | 1, −0.667 | 1, −0.667 | 1, −0.667 |
| = Other slots (free) | 1, +0.333 | 3, +1.000 | 2, −0.333 | 2, +0.667 |

The 8-row child cost 4 subtractions per fact instead of 8 row visits.

## Step 5 — Leaf values and the update

Each leaf's correction is **−G / H**, then multiplied by the learning rate:

| Leaf | Impressions | G | H | −G/H | × 0.5 | New score | New p |
|---|---|---|---|---|---|---|---|
| Top slot, past clicks ≤ 2 | A, C | −0.333 | 0.444 | +0.75 | +0.375 | −0.318 | 0.421 |
| Top slot, past clicks ≥ 3 | G, H | −1.333 | 0.444 | +3.00 | +1.500 | +0.807 | 0.691 |
| Other slots | B, D, E, F, I, J, K, L | +1.667 | 1.778 | −0.94 | −0.469 | −1.162 | 0.238 |

Log-loss falls from 0.637 to **0.457**.

## Step 6 — Round 2 with GOSS: keep the big mistakes

New gradients (p − y): I **−0.762**, C **−0.579**, A **+0.421**, G and H −0.309, and the other seven +0.238. I (a click in slot 2) and C (a click with few past clicks) are the model's worst misses.

**Gradient-based One-Side Sampling** with a = 25% and b = 25%:

1. Keep the top 25% by |gradient|: **I, C, A** (weight 1).
2. Randomly sample 25% of all rows (3) from the other nine: say **D, E, K**.
3. Give each sampled row weight (1 − a)/b = 0.75 / 0.25 = **3**, so the three stand in for all nine small-gradient rows.

Histograms now use 6 rows instead of 12. The estimated totals are G = 1.225, H = 2.303 (true: 0.132 and 2.366): noisy, but the best question is still **"position ≤ 2?"** (estimated gain 3.43, true gain 2.33), the same one the full data picks.

How reliable is that? Over all 84 possible samples of 3 (a tie for the best question counts as a miss):

| Rows used | GOSS picks the full-data question | Plain random sample of the same size |
|---|---|---|
| 6 of 12 | 36 / 84 = **43%** | 189 / 924 = 20% |
| 9 of 12 (3 top + 6 sampled at weight 1.5) | 75 / 84 = **89%** | 122 / 220 = 55% |

Dropping the reweighting (sampled rows at weight 1) falls to 23 / 84 = 27%. Twelve rows is far too few for sampling to be safe; GOSS is meant for millions of rows, where the estimates are much tighter.

Without sampling, round 2's tree is "position ≤ 2?", then "past clicks ≤ 2?" inside slots 1–2. Its leaves add −0.060 (A, B, C), **+0.722** (G, H, I, L) and **−0.656** (D, E, F, J, K). Log-loss: 0.637 → 0.457 → **0.355** (and 0.308 after a third round).

## Step 7 — Predict new impressions

Score = −0.693 + (round-1 leaf) + (round-2 leaf), then p = 1 / (1 + e^(−score)):

- **Top slot, 4 past clicks:** −0.693 + 1.500 + 0.722 = **1.529**, so p = **0.82**.
- **Slot 3, 1 past click:** −0.693 − 0.469 − 0.656 = **−1.818**, so p = **0.14**.

## Bonus — bundling facts that never overlap

Suppose we also had three yes/no columns: *on phone*, *on tablet*, *on desktop*. Exactly one is "yes" per impression, so LightGBM's **Exclusive Feature Bundling** merges them into one column with bins phone = 1, tablet = 2, desktop = 3. Three histograms become one. With thousands of one-hot columns (one per advertiser, say), this shrinks the work enormously.

## Why it works

- **Gradients say what to fix, hessians say how much.** −G/H is a Newton step: a big, confident push where the model is badly and consistently wrong, a small one where the evidence is thin.
- **Bins lose little.** A split between "past clicks 4" and "past clicks 5" is rarely worth much more than one between "≤ 5" and "≥ 6". Scoring a few hundred boundaries per fact gets almost the same trees as scoring every distinct value.
- **Small-gradient rows carry little information.** Rows the model already predicts well barely change any gain, so sampling them (and reweighting so the totals stay right on average) costs little accuracy.
- **Leaf-wise growth spends the budget well.** With a fixed number of leaves, always splitting the most useful leaf lowers training loss fastest.

## Where it can go wrong

- **Leaf-wise overfits small data.** Our tree put a +3.0 Newton step on a leaf of just 2 impressions. On small tables, raise `min_data_in_leaf`, lower `num_leaves`, or add L2 regularization (λ, which turns −G/H into −G/(H + λ)).
- **Sampling on tiny data is noise.** Step 6 shows a 43% hit rate with 12 rows. GOSS pays off only on large datasets.
- **Bins can hide a sharp boundary.** If the true cutoff were between 4 and 5 past clicks, our 3–5 bin couldn't see it. More bins (`max_bin`) fix that, at some cost.
- **Too many rounds overfit.** Training log-loss always falls; watch held-out log-loss and stop early.
- **Rare clicks need care.** With real 1% click rates, almost all gradients are tiny; check calibration and consider `scale_pos_weight` or `is_unbalance` only if ranking (not probability) is what you need.

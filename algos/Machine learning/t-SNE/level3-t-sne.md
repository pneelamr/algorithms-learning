# t-SNE — Level 3: High-school student

> **Example problems:** Visualizing MNIST digits in 2D, Single-cell RNA-seq visualization, Word-embedding visualization  ·  **Type:** Unsupervised — nonlinear dimensionality reduction (visualization)  ·  **Guarantee:** Non-convex KL objective → local optima, run-to-run variation; preserves local neighborhoods, not global distances or cluster sizes; O(n²), O(n log n) with Barnes–Hut
> **Used for:** Visualizing high-dimensional data in 2D/3D while keeping similar points close together
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Real MNIST digits have 28 × 28 = 784 pixels. To keep the arithmetic on one page, here are six tiny **5 × 3 "digits"** (15 pixels each, # = ink = 1, . = blank = 0): two 1s, two 7s and two 0s.

```
  1a    1b    7a    7b    0a    0b
  .#.   .#.   ###   ###   ###   .#.
  ##.   ##.   ..#   ..#   #.#   #.#
  .#.   .#.   ..#   .#.   #.#   #.#
  .#.   .#.   .#.   .#.   #.#   #.#
  ###   .#.   .#.   .#.   ###   .#.
```

**Goal:** give each picture a dot on a flat page (two coordinates) so that look-alike pictures end up next to each other. t-SNE never sees the labels "1", "7", "0"; we use them only to check the answer.

## Step 1 — How different are the pictures?

Count the pixels where two pictures differ. For 0/1 pictures that count is exactly the **squared distance** d² between the two lists of 15 numbers.

| d² | 1a | 1b | 7a | 7b | 0a | 0b |
|---|---|---|---|---|---|---|
| **1a** | 0 | 2 | 9 | 7 | 10 | 10 |
| **1b** | 2 | 0 | 7 | 5 | 12 | 8 |
| **7a** | 9 | 7 | 0 | 2 | 7 | 7 |
| **7b** | 7 | 5 | 2 | 0 | 9 | 9 |
| **0a** | 10 | 12 | 7 | 9 | 0 | 4 |
| **0b** | 10 | 8 | 7 | 9 | 4 | 0 |

Same-digit pairs differ in 2–4 pixels; different digits differ in 5–12.

## Step 2 — Turn distances into "neighbor chances"

For a picture i, give every other picture j a weight from a bell curve, **e^(−d²/(2σ²))**: a small distance gives a weight near 1, a big distance a weight near 0. Divide by the total so the weights add to 1. The result, **p(j|i)**, reads "if picture i picked a neighbor at random, the chance it picks j".

σ (sigma) is the width of the bell. t-SNE picks a **separate σ for every picture** so that each one has the same effective number of neighbors, called the **perplexity**:

perplexity = 2^H, where H = −Σ p·log₂ p (the *entropy* of the chances, in bits).

We'll use perplexity **2**, "about two neighbors". (Real datasets use 5–50; scikit-learn's default is 30.) Here is the search for picture 0a:

| σ | chances for 1a, 1b, 7a, 7b, 0b | perplexity |
|---|---|---|
| 0.5 | 0.000, 0.000, 0.002, 0.000, 0.997 | 1.02 |
| 1.0 | 0.036, 0.013, 0.162, 0.060, 0.728 | 2.39 |
| 1.5 | 0.116, 0.074, 0.226, 0.145, 0.440 | 4.14 |
| 2.0 | 0.154, 0.120, 0.224, 0.175, 0.326 | 4.70 |
| 3.0 | 0.181, 0.162, 0.214, 0.191, 0.252 | 4.94 |

A narrow bell picks only the nearest picture (perplexity near 1); a very wide one treats all five others alike (perplexity near 5). Halving the search interval repeatedly lands on **σ = 0.914**, so 2σ² = 1.670:

- weights: e^(−10/1.670) = 0.0025 (1a), e^(−12/1.670) = 0.0008 (1b), e^(−7/1.670) = 0.0151 (7a), e^(−9/1.670) = 0.0046 (7b), e^(−4/1.670) = 0.0911 (0b); total 0.1141
- chances: **0.022, 0.007, 0.133, 0.040, 0.799**, entropy 1.000 bit, perplexity **2.00**

The same search gives σ = 1.070 (1a), 0.925 (1b), 0.953 (7a), 0.919 (7b), 0.914 (0a), 0.846 (0b): each bell is fitted to its own picture's surroundings.

## Step 3 — Make the chances two-way

p(j|i) and p(i|j) aren't equal (0a gives 0b a chance of 0.799, and 0b gives 0a 0.813). t-SNE averages them and spreads the total over all pairs:

**p_ij = (p(j|i) + p(i|j)) / (2 × 6)**. For example, p(0a, 0b) = (0.799 + 0.813) / 12 = **0.134**.

| p | 1a | 1b | 7a | 7b | 0a | 0b |
|---|---|---|---|---|---|---|
| **1a** | — | 0.134 | 0.005 | 0.011 | 0.004 | 0.003 |
| **1b** | 0.134 | — | 0.008 | 0.023 | 0.001 | 0.006 |
| **7a** | 0.005 | 0.008 | — | 0.135 | 0.015 | 0.013 |
| **7b** | 0.011 | 0.023 | 0.135 | — | 0.004 | 0.003 |
| **0a** | 0.004 | 0.001 | 0.015 | 0.004 | — | 0.134 |
| **0b** | 0.003 | 0.006 | 0.013 | 0.003 | 0.134 | — |

All 30 entries add to 1. This table is the target: what the page should reproduce.

## Step 4 — Scatter the dots and measure closeness on the page

Start from a deliberately scrambled layout, so no pair of look-alikes is together:

```
y = 1    1a   7a   0a
y = 0    0b   1b   7b
        x=0  x=1  x=2
```

On the page, closeness uses a **different curve**, the Student-t curve **w = 1 / (1 + distance²)**. Dividing by the total over all 30 ordered pairs (Z = 11.133 here) gives page chances **q_ij = w / Z**. For dot 1a:

| 1a to | distance² | w | q (page) | p (target) | p − q |
|---|---|---|---|---|---|
| 1b | 2 | 0.333 | 0.0299 | 0.1344 | +0.1045 |
| 7a | 1 | 0.500 | 0.0449 | 0.0047 | −0.0402 |
| 7b | 5 | 0.167 | 0.0150 | 0.0111 | −0.0038 |
| 0a | 4 | 0.200 | 0.0180 | 0.0039 | −0.0141 |
| 0b | 1 | 0.500 | 0.0449 | 0.0031 | −0.0418 |

(p − q is computed before rounding.) The page badly under-rates 1b, 1a's real look-alike, and over-rates 7a and 0b. One number scores the whole mismatch, the **KL divergence** Σ p·ln(p/q) over all pairs. At the start it is **1.171**; 0 would be a perfect match.

## Step 5 — Pull and push

Each other dot j puts a force on 1a:

**force = 4 × (p − q) × w × (arrow from 1a to j)**

Positive p − q means "should be closer": a pull. Negative means "should be farther": a push.

| from | 4(p − q)w | arrow 1a → j | force on 1a |
|---|---|---|---|
| 1b | +0.1393 | (1, −1) | (+0.1393, −0.1393) |
| 7a | −0.0805 | (1, 0) | (−0.0805, 0) |
| 7b | −0.0025 | (2, −1) | (−0.0051, +0.0025) |
| 0a | −0.0112 | (2, 0) | (−0.0225, 0) |
| 0b | −0.0836 | (0, −1) | (0, +0.0836) |
| **total** | | | **(+0.0312, −0.0532)** |

Move = step size × force. With step size 2, 1a moves by (+0.06, −0.11), from (0, 1) to **(0.06, 0.89)**. The strong pull toward 1b is mostly cancelled by pushes from 7a and 0b, its two wrong neighbors. All six dots move at once; after this first step the KL is **1.032**. (This force is exactly the downhill direction of the KL score; Level 4 derives it.)

## Step 6 — Repeat

| Steps | KL | gap inside each pair (1s, 7s, 0s) | What the page looks like |
|---|---|---|---|
| 0 | 1.171 | 1.41, 1.41, 2.24 | scrambled |
| 1 | 1.032 | 1.06, 0.94, 2.17 | barely changed |
| 10 | 0.227 | 0.04, 0.03, 0.09 | each pair has snapped together; the groups are only 2–4 apart |
| 100 | 0.105 | 0.26, 0.26, 0.23 | the three groups are drifting apart |
| 1000 | **0.016** | 1.09, 1.11, 1.08 | three tidy pairs, with the groups 5–9 apart |

The map after 1,000 steps (1a at (−3.64, −1.08), 1b (−2.58, −1.27), 7a (2.28, −0.81), 7b (1.34, −1.40), 0a (4.73, 3.45), 0b (3.87, 4.11)):

```
  4 |                                   0b
  3 |                                       0a
  2 |
  1 |
  0 |
 -1 |     1a   1b             7b  7a
    +---+---+---+---+---+---+---+---+---+---+---+
    -5  -4  -3  -2  -1  0   1   2   3   4   5   6
```

The page chances now match the targets closely: q(1a, 1b) = 0.1336 against p = 0.1344, q(7a, 7b) = 0.1310 against 0.1353, q(0a, 0b) = 0.1342 against 0.1343. The pairs did *not* stay glued together as at step 10: once the groups moved far apart, a glued pair would have had a page chance *above* its target, so each pair loosened to a gap of about 1.1.

## Why it works

- **Only neighborhoods are copied.** The targets p are close to zero for everything except each picture's few nearest look-alikes, so the page is free to put unrelated pictures anywhere that's far away.
- **The heavy tail makes room.** Compare the two curves (taking the bell as e^(−distance²)):

  | distance on the page | 1 | 2 | 3 | 5 |
  |---|---|---|---|---|
  | bell curve e^(−d²) | 0.368 | 0.0183 | 0.00012 | 0.00000000001 |
  | t curve 1/(1 + d²) | 0.500 | 0.200 | 0.100 | 0.038 |

  The t curve fades slowly, so "moderately different" pictures can sit far apart on the page while keeping a modest similarity. In 784 dimensions a picture can have many "moderately different" pictures all at about the same distance; a flat page has no room for that unless distances stretch. Older SNE used the bell on the page too and crushed groups into the middle (the **crowding problem**).
- **Forces come in equal and opposite pairs**, like Newton's third law, so the center of the map never moves: it starts at (1, 0.5) and is still exactly (1, 0.5) after 1,000 steps.

## Where it can go wrong

- **Gaps between groups are not trustworthy.** Here the 1s and 7s ended 4.9 apart (centers) and the 1s and 0s 8.9 apart, which happens to fit the pixels (a 1 is at least 5 pixels from a 7 but at least 8 from a 0). t-SNE doesn't promise that: it only fights to keep the *nearest* neighbors right.
- **Perplexity changes the picture.** Rerun with perplexity 4 (each picture now spreads its chances over more neighbors) and the groups end up only 1.8–2.5 apart, with gaps of about 0.7 inside each pair.
- **The start matters.** Starting from a different scramble gives the same three pairs, rotated and flipped (KL 0.016 again). On big datasets, different starts can also rearrange groups or split one.
- **It never quite stops.** At 2,000 steps the KL is still creeping down (0.015) as the groups keep drifting apart, so real runs stop after a fixed number of steps (scikit-learn's default is 1,000).
- **Real runs use more tricks:** step sizes in the hundreds, momentum, and an "early exaggeration" phase that multiplies every p by about 12 at first so groups form quickly (Level 4).
- **No rule for new pictures.** A seventh picture means rerunning everything (or using an extension; Level 6).

# Principal component analysis (PCA) — Level 3: High-school student

> **Example problems:** Visualizing the Iris dataset in 2D, Eigenfaces (face recognition), Gene-expression visualization  ·  **Type:** Unsupervised — dimensionality reduction  ·  **Guarantee:** Exact: top-k covariance eigenvectors give the minimum-squared-error rank-k linear projection (Eckart–Young); O(nd² + d³)
> **Used for:** Compressing many correlated features into a few uncorrelated directions for visualization, denoising, and preprocessing
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Six real flowers from the iris dataset, two from each species, with just two measurements so the arithmetic fits on a page. We'll squeeze **2 numbers per flower into 1**. The full iris plot squeezes 4 numbers into 2; it's the same move, just bigger.

| Flower | Species | Petal length (cm) | Petal width (cm) |
|---|---|---|---|
| A | setosa | 1.4 | 0.2 |
| B | setosa | 1.7 | 0.4 |
| C | versicolor | 4.7 | 1.4 |
| D | versicolor | 4.5 | 1.5 |
| E | virginica | 6.0 | 2.5 |
| F | virginica | 5.1 | 1.8 |

**Goal:** replace each flower's two numbers with one number, losing as little information as possible.

## Step 1 — Center the data

Mean length = (1.4 + 1.7 + 4.7 + 4.5 + 6.0 + 5.1) / 6 = 23.4 / 6 = **3.9**.
Mean width = (0.2 + 0.4 + 1.4 + 1.5 + 2.5 + 1.8) / 6 = 7.8 / 6 = **1.3**.

Subtract the means so the "average flower" sits at (0, 0):

| Flower | x = length − 3.9 | y = width − 1.3 |
|---|---|---|
| A | −2.5 | −1.1 |
| B | −2.2 | −0.9 |
| C | 0.8 | 0.1 |
| D | 0.6 | 0.2 |
| E | 2.1 | 1.2 |
| F | 1.2 | 0.5 |

## Step 2 — Measure the spread

**Spread** (variance) = the average of the squared distances from the middle.

- Length: (6.25 + 4.84 + 0.64 + 0.36 + 4.41 + 1.44) / 6 = 17.94 / 6 = **2.99**
- Width: (1.21 + 0.81 + 0.01 + 0.04 + 1.44 + 0.25) / 6 = 3.76 / 6 = **0.627**

Total spread = 2.99 + 0.627 = **3.617**. If we simply kept length and dropped width, we'd keep 2.99 / 3.617 = **83%**. Can a tilted direction do better?

## Step 3 — Try tilted directions

A direction at angle θ is the arrow (cos θ, sin θ). A flower's **score** along that arrow is its shadow on the line: **x·cos θ + y·sin θ**. The spread along the arrow is the average of the squared scores.

| Angle θ | Arrow (cos θ, sin θ) | Scores A, B, C, D, E, F | Spread |
|---|---|---|---|
| 0° | (1, 0) | −2.50, −2.20, 0.80, 0.60, 2.10, 1.20 | 2.99 |
| 15° | (0.966, 0.259) | −2.70, −2.36, 0.80, 0.63, 2.34, 1.29 | 3.50 |
| 25° | (0.906, 0.423) | −2.73, −2.37, 0.77, 0.63, 2.41, 1.30 | **3.60** |
| 35° | (0.819, 0.574) | −2.68, −2.32, 0.71, 0.61, 2.41, 1.27 | 3.47 |
| 45° | (0.707, 0.707) | −2.55, −2.19, 0.64, 0.57, 2.33, 1.20 | 3.15 |
| 90° | (0, 1) | −1.10, −0.90, 0.10, 0.20, 1.20, 0.50 | 0.63 |

The spread rises, peaks a little before 25°, then falls. The best direction is tilted: it uses both length *and* width.

## Step 4 — Find the exact best angle

There's a formula for the peak:

**tan 2θ = 2·Σxy / (Σx² − Σy²)**

- Σx² = 17.94 and Σy² = 3.76 (from Step 2)
- Σxy = (−2.5)(−1.1) + (−2.2)(−0.9) + (0.8)(0.1) + (0.6)(0.2) + (2.1)(1.2) + (1.2)(0.5) = 2.75 + 1.98 + 0.08 + 0.12 + 2.52 + 0.60 = **8.05**

tan 2θ = 16.10 / 14.18 = 1.135, so 2θ ≈ 48.6° and **θ ≈ 24.3°**. The arrow is **(0.911, 0.412)**.

That arrow is the **first principal component**: "0.91 parts petal length plus 0.41 parts petal width", a *petal size* axis. (The formula comes from finding where the spread stops growing as you turn the arrow; Level 4 derives the general version.)

## Step 5 — Project: one number per flower

Score = x × 0.911 + y × 0.412:

| Flower | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Score | −2.73 | −2.38 | 0.77 | 0.63 | 2.41 | 1.30 |

```
-3        -2        -1         0         1         2         3
 |---------|---------|---------|---------|---------|---------|
    A  B                             D C    F          E
```

Spread of these scores = **3.596**, which is 3.596 / 3.617 = **99.4%** of the total. The second principal component (at a right angle, θ ≈ 114.3°) holds the last 0.6% (spread 0.020). On this one line, setosa sits far left, versicolor in the middle, and virginica on the right.

## Step 6 — Check what we lost by rebuilding

To go back from one score to two numbers: **point ≈ mean + score × arrow**.

- A: (3.9 + (−2.73)(0.911), 1.3 + (−2.73)(0.412)) = **(1.41, 0.18)**; the real values are (1.4, 0.2).
- F: (3.9 + (1.30)(0.911), 1.3 + (1.30)(0.412)) = **(5.08, 1.84)**; the real values are (5.1, 1.8).

The errors are a few hundredths of a centimetre: that's the 0.6% we threw away.

## Why it works

- **The cloud is a thin, tilted cigar.** Bigger iris petals are both longer *and* wider, so the dots hug a tilted line and one number along that line describes them almost perfectly.
- **Most spread = closest fit.** For each dot, by Pythagoras: (distance from the middle)² = (shadow on the line)² + (distance to the line)². The left side is fixed, so making shadows as big as possible is the same as making the leftover distances as small as possible. The best direction to *look along* is also the best line to *fit*.
- **More measurements, same steps.** With all 4 iris measurements you do the same thing, using a 4 × 4 table of spreads instead of 2 × 2. The first two directions keep about 98% of the spread.

## Where it can go wrong

- **Units.** Record petal length in millimetres (numbers 10 times bigger) and the best angle collapses from 24.3° to about **2.6°**: PCA just chases length because its numbers are bigger. Fix: rescale every column to the same spread before PCA when units differ.
- **Outliers.** One typo (a 60 cm petal) drags the direction toward it, because squaring makes big distances count heavily.
- **Curved clouds.** A straight line can't follow a banana-shaped cloud.
- **Spread isn't the goal.** If the species differed only along a low-spread direction, PCA would rank that direction last and you might throw it away.

*Note:* statistics software divides by 5 (n − 1) instead of 6 when computing spread. Every spread changes by the same factor, so the angle and the percentages don't change.

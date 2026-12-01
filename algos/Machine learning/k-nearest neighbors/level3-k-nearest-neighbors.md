# k-nearest neighbors — Level 3: High-school student

> **Example problems:** Iris flower classification, Handwritten digit recognition, Item / user similarity for recommendations  ·  **Type:** Supervised — classification & regression (instance-based)  ·  **Guarantee:** No training step; asymptotic 1-NN error ≤ 2 × Bayes error (Cover–Hart 1967); consistent if k→∞ and k/n→0
> **Used for:** Predicting from the majority vote or average of the closest labeled examples; a simple, assumption-light baseline
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Eleven real flowers from the iris dataset (the # is the flower's row number in the dataset), with just two measurements so the arithmetic fits on a page. These are our **labeled examples**.

| Flower | Species | Petal length (cm) | Petal width (cm) |
|---|---|---|---|
| #1 | setosa | 1.4 | 0.2 |
| #6 | setosa | 1.7 | 0.4 |
| #62 | versicolor | 4.2 | 1.5 |
| #89 | versicolor | 4.1 | 1.3 |
| #90 | versicolor | 4.0 | 1.3 |
| #96 | versicolor | 4.2 | 1.2 |
| #107 | virginica | 4.5 | 1.7 |
| #115 | virginica | 5.1 | 2.4 |
| #116 | virginica | 5.3 | 2.3 |
| #101 | virginica | 6.0 | 2.5 |
| #110 | virginica | 6.1 | 2.5 |

**The mystery flower** has petal length **4.5 cm** and petal width **1.5 cm**. (It's flower #52, and its real species is versicolor, but pretend we don't know that yet.)

**Goal:** predict its species by asking its nearest neighbors.

Here's the neighborhood around it (c = versicolor, g = virginica, ? = mystery flower; the setosas and the two biggest virginicas are off the chart to the lower left and upper right):

```
petal
width
2.5 | .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
2.4 | .  .  .  .  .  .  .  .  .  .  .  .  g  .  .  .
2.3 | .  .  .  .  .  .  .  .  .  .  .  .  .  .  g  .
2.2 | .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
2.1 | .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
2.0 | .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
1.9 | .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
1.8 | .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
1.7 | .  .  .  .  .  .  g  .  .  .  .  .  .  .  .  .
1.6 | .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
1.5 | .  .  .  c  .  .  ?  .  .  .  .  .  .  .  .  .
1.4 | .  .  .  .  .  .  .  .  .  .  .  .  .  .  .  .
1.3 | .  c  c  .  .  .  .  .  .  .  .  .  .  .  .  .
1.2 | .  .  .  c  .  .  .  .  .  .  .  .  .  .  .  .
    +------------------------------------------------
     3.9   4.1   4.3   4.5   4.7   4.9   5.1   5.3      petal length
```

## Step 1 — Measure every distance

Use ordinary straight-line distance (Pythagoras): for a stored flower at (length, width),

**distance = √( (length − 4.5)² + (width − 1.5)² )**

| Flower | Species | Δlength | Δwidth | Δlength² | Δwidth² | Sum | Distance |
|---|---|---|---|---|---|---|---|
| #107 | virginica | 0.0 | +0.2 | 0.00 | 0.04 | 0.04 | **0.200** |
| #62 | versicolor | −0.3 | 0.0 | 0.09 | 0.00 | 0.09 | **0.300** |
| #96 | versicolor | −0.3 | −0.3 | 0.09 | 0.09 | 0.18 | **0.424** |
| #89 | versicolor | −0.4 | −0.2 | 0.16 | 0.04 | 0.20 | **0.447** |
| #90 | versicolor | −0.5 | −0.2 | 0.25 | 0.04 | 0.29 | **0.539** |
| #115 | virginica | +0.6 | +0.9 | 0.36 | 0.81 | 1.17 | 1.082 |
| #116 | virginica | +0.8 | +0.8 | 0.64 | 0.64 | 1.28 | 1.131 |
| #101 | virginica | +1.5 | +1.0 | 2.25 | 1.00 | 3.25 | 1.803 |
| #110 | virginica | +1.6 | +1.0 | 2.56 | 1.00 | 3.56 | 1.887 |
| #6 | setosa | −2.8 | −1.1 | 7.84 | 1.21 | 9.05 | 3.008 |
| #1 | setosa | −3.1 | −1.3 | 9.61 | 1.69 | 11.30 | 3.362 |

The table is already **sorted** from nearest to farthest. That's the only "work" k-NN does.

*Shortcut:* to rank neighbors you can skip the square root and sort by the "Sum" column; the order is the same.

## Step 2 — Vote with different values of k

| k | The k nearest | Votes | Prediction | Right? |
|---|---|---|---|---|
| 1 | #107 | virginica 1 | virginica | ✗ |
| 3 | #107, #62, #96 | versicolor 2, virginica 1 | **versicolor** | ✓ |
| 5 | … + #89, #90 | versicolor 4, virginica 1 | **versicolor** | ✓ |
| 7 | … + #115, #116 | versicolor 4, virginica 3 | versicolor | ✓ (barely) |
| 9 | … + #101, #110 | virginica 5, versicolor 4 | virginica | ✗ |
| 11 | everyone | virginica 5, versicolor 4, setosa 2 | virginica | ✗ |

Three things happened:

- **k = 1 was fooled.** The single nearest flower, #107, is an unusually small virginica that sits in versicolor territory. Trusting one neighbor means trusting its quirks.
- **k = 3 and k = 5 fixed it.** One odd neighbor gets outvoted by the crowd of versicolors around the mystery flower.
- **Large k broke it again.** At k = 9, faraway virginicas (more than 1 cm away) join the vote and outnumber the close versicolors. At k = 11 *every* flower votes, so the answer is always "virginica" (the most common species in our list) no matter what flower you ask about.

## Step 3 — A fairer vote: weight by closeness

Why should a flower 1.9 cm away get the same vote as one 0.3 cm away? Give each neighbor a vote worth **1 / distance**:

- #107 (virginica): 1 / 0.200 = **5.00**
- versicolors: 1/0.300 + 1/0.424 + 1/0.447 + 1/0.539 = 3.33 + 2.36 + 2.24 + 1.86 = **9.78**

With k = 5, versicolor wins 9.78 to 5.00. Now let all 11 flowers vote with these weights: versicolor 9.78, virginica 7.89, setosa 0.63. **Versicolor still wins**, because the far-away virginicas only add small votes (about 0.5 to 0.9 each). Weighting makes the answer much less sensitive to choosing k too big.

## Step 4 — The same idea for numbers

k-NN can predict a number too: average the neighbors' values instead of voting. Suppose we want to guess the mystery flower's **sepal length** from its petals. The 3 nearest neighbors (#107, #62, #96) have sepal lengths 4.9, 5.9 and 5.7 cm, so the guess is (4.9 + 5.9 + 5.7) / 3 = **5.5 cm**. The real value for flower #52 is 6.4 cm: petals are only a rough clue to sepal size, and k-NN can't do better than the clue allows.

## Why it works

- **Similar inputs, similar labels.** Flowers of the same species have similar petals, so the flowers near a point mostly share its species. k-NN bets on exactly that and nothing more.
- **More neighbors, less luck.** One neighbor's label is a single coin toss; the majority of several is far more reliable, as long as they're all still close.
- **More data, closer neighbors.** With 150 flowers instead of 11, the nearest neighbors sit even closer to the mystery flower, so they're even more likely to share its species. On the full dataset with all 4 measurements, hiding each flower in turn and asking the other 149, k-NN gets **96%** right with k = 1 and **96.7%** with k = 5.

## Where it can go wrong

- **Units change the answer.** Write petal width in millimetres (1.5 cm → 15 mm) but keep length in centimetres. Now the nearest flower is #62 at distance 0.3, while #107 jumps to 2.0, so k = 1 flips from virginica to versicolor. Nothing about the flowers changed; only the ruler did. Fix: put every measurement on a similar scale before measuring distances.
- **Overlapping species.** Flower #71 (versicolor) and flowers #127 and #139 (virginica) all have petals of exactly 4.8 cm × 1.8 cm. No method that looks only at petals can get all three right.
- **Ties.** With k = 2 the vote can be 1–1. For two classes, use an odd k; with three or more classes, ties can still happen and need a rule (for example, trust the closer neighbor).
- **k too large.** As Step 2 showed, the biggest class takes over. Try several values of k and check which one predicts held-out flowers best.
- **Slow at scale.** We measured 11 distances for one question. A million stored examples means a million distances for *every* question, unless you use a smart index (Level 4).

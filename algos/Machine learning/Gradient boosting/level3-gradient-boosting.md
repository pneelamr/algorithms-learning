# Gradient boosting — Level 3: High-school student

> **Example problems:** House-price regression, Click-through-rate prediction, Learning to rank (search)  ·  **Type:** Supervised — boosting (stagewise additive trees)  ·  **Guarantee:** Functional gradient descent on a differentiable loss; greedy stagewise fit, no global optimum; overfits without shrinkage or early stopping
> **Used for:** High accuracy on tabular data by adding trees that fit the current errors (negative gradients)
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Eight recent house sales, with two facts about each:

| House | Size (m²) | Age (years) | Price ($k) |
|---|---|---|---|
| A | 50 | 30 | 140 |
| B | 60 | 10 | 200 |
| C | 70 | 35 | 150 |
| D | 80 | 5 | 220 |
| E | 90 | 40 | 210 |
| F | 100 | 15 | 290 |
| G | 120 | 30 | 230 |
| H | 140 | 10 | 320 |

**Goal:** predict price from size and age, then price a new house **N: 88 m², 12 years old**.

**Settings.** Each helper is a **stump**, a tree with a single yes/no question. The **learning rate** (step size) is **ν = 0.5**: each stump's correction is applied at half strength. Mistakes are measured by **mean squared error** (MSE): the average of (actual − predicted)².

## Step 0 — Start with the average

Every house gets the same first guess: (140 + 200 + 150 + 220 + 210 + 290 + 230 + 320) / 8 = 1760 / 8 = **220**.

Training MSE = average of (price − 220)² = 26 800 / 8 = **3350**, a typical miss of √3350 ≈ **$57.9k**.

## Step 1 — Round 1: fit a stump to the leftovers

**Leftovers** (residuals) = price − current guess:

| House | A | B | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|
| Residual | −80 | −20 | −70 | 0 | −10 | +70 | +10 | +100 |

Try every yes/no question and predict each side by its **average residual**. Keep the question with the smallest leftover squared error (SSE):

| Question | "Yes" side average | "No" side average | SSE |
|---|---|---|---|
| **Size ≤ 95?** | A–E: −36.0 | F–H: +60.0 | **9 520** |
| Size ≤ 75? | A–C: −56.7 | D–H: +34.0 | 11 387 |
| Size ≤ 85? | A–D: −42.5 | E–H: +42.5 | 12 350 |
| Age ≤ 22.5? | B, D, F, H: +37.5 | A, C, E, G: −37.5 | 15 550 |

For example, −36 = (−80 − 20 − 70 + 0 − 10) / 5 and +60 = (70 + 10 + 100) / 3.

**Update at half strength:** small houses get 220 + 0.5 × (−36) = **202**, large ones 220 + 0.5 × 60 = **250**. Training MSE falls from 3350 to **1730**.

## Step 2 — Round 2: a new stump for the new leftovers

New residuals = price − current guess:

| House | A | B | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|
| Guess | 202 | 202 | 202 | 202 | 202 | 250 | 250 | 250 |
| Residual | −62 | −2 | −52 | +18 | +8 | +40 | −20 | +70 |

Now **age** wins:

| Question | "Yes" side average | "No" side average | SSE |
|---|---|---|---|
| **Age ≤ 22.5?** | B, D, F, H: +31.5 | A, C, E, G: −31.5 | **5 902** |
| Size ≤ 75? | A–C: −38.7 | D–H: +23.2 | 6 663 |

Round 1 dealt with most of the size effect, so what's left is mostly about age: the newer houses (B, D, F, H) are all under-predicted. Update by ±0.5 × 31.5 = **±15.75**:

| House | A | B | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|
| Guess | 186.25 | 217.75 | 186.25 | 217.75 | 186.25 | 265.75 | 234.25 | 265.75 |

Training MSE: **985.8**.

## Step 3 — Round 3

Residuals: A −46.25, B −17.75, C −36.25, D +2.25, E +23.75, F +24.25, G −4.25, H +54.25.

Best stump: **size ≤ 75?** (SSE 2 526), with averages −33.42 for A–C and +20.05 for D–H. After the half-strength update, the guesses are A 169.5, B 201.0, C 169.5, D 227.8, E 196.3, F 275.8, G 244.3, H 275.8, and training MSE is **483.3**.

| After round | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Training MSE | 3350 | 1730 | 985.8 | 483.3 |
| Typical miss (√MSE, $k) | 57.9 | 41.6 | 31.4 | 22.0 |

## Step 4 — Price the new house

The model after three rounds is a sum:

**price = 220 + 0.5·(size ≤ 95 ? −36 : +60) + 0.5·(age ≤ 22.5 ? +31.5 : −31.5) + 0.5·(size ≤ 75 ? −33.42 : +20.05)**

House N (88 m², 12 years): 220 − 18 + 15.75 + 10.03 = **$227.8k**. Round by round: 220 → 202 → 217.75 → 227.78. The first stump said "smallish, pull down", the second said "new, push up", and the third said "not *that* small, push up a little".

## Step 5 — How many rounds, and how big a step?

Keep going and training error heads to zero: the stumps eventually memorize all eight prices. To see what that does to *new* houses, hold out four more sales that weren't used for training: (55 m², 15 yr, $195k), (75, 28, $160k), (110, 8, $300k), (130, 38, $225k). Here's the typical miss, √MSE in $k, on those four:

| Rounds | 1 | 2 | 3 | 6 | 10 | 20 | 50 | 100 | 500 |
|---|---|---|---|---|---|---|---|---|---|
| ν = 1 (full steps) | 32.1 | **16.7** | 40.9 | 37.6 | 34.3 | 34.5 | 34.3 | 34.3 | 34.3 |
| ν = 0.5 | 35.1 | 24.8 | 16.5 | **12.3** | 16.7 | 17.0 | 15.5 | 15.1 | 15.0 |
| ν = 0.1 | 47.7 | 44.4 | 41.5 | 34.5 | 28.9 | 18.0 | 10.6 | 11.6 | **10.2** |

(Guessing $220k for everything misses by $51.6k.)

- **Full steps overfit almost immediately.** With ν = 1 the best moment is round 2; by round 3 the stumps are chasing individual houses and the held-out error jumps from 16.7 to 40.9.
- **Smaller steps need more rounds but end up better.** ν = 0.5 bottoms out at 12.3 (round 6); ν = 0.1 reaches about 10–12 after 50 rounds and stays there.
- **Stop early.** The rule in practice: watch held-out error and stop when it stops improving ("early stopping").

Four held-out houses is a tiny check, so the exact round numbers are noisy, but the pattern (small steps, many rounds, early stopping) is the standard one.

## Why it works

- **Each round attacks what's left.** Residuals are exactly the part of the price the model hasn't explained yet. Fitting a stump to them and adding it shrinks the training error every round.
- **"Residual" is the downhill direction.** For squared error, the direction that reduces (price − guess)² fastest is to move each guess toward its price, by an amount proportional to the residual. Fitting residuals is **gradient descent**, done one tree at a time. Other ways of scoring mistakes give other "leftovers" to fit, which is why the method is called *gradient* boosting.
- **Simple pieces, rich sums.** Every stump is a crude one-question rule, but a sum of size steps and age steps builds a staircase surface that bends wherever the data need it.
- **Small steps are a brake.** Applying only part of each correction keeps any single stump from dominating and lets later stumps share the work, which generalizes better (Step 5).

## Where it can go wrong

- **Too many rounds.** Training error always falls, but held-out error eventually rises (Step 5). Without early stopping, boosting memorizes noise.
- **Outliers.** Suppose H's price were mistyped as 3200 instead of 320. The starting average jumps from 220 to **580**, and the first **five** stumps all ask "size ≤ 130?", spending themselves on that one typo. Measuring mistakes without squaring (absolute error, which starts from the median, still **215**) or with a capped penalty (Huber loss) keeps one bad value from taking over.
- **Stumps can't combine features.** A stump asks one question, so the model is a sum of a size effect plus an age effect. If big *new* houses carried a special premium, you'd need trees with two levels to capture it.
- **Beyond the data.** A 300 m² house gets the same corrections as the 140 m² one, because every stump's "size > …" side is the same. Trees don't extrapolate.
- **Leakage when tuning.** If the same held-out houses are used to choose the number of rounds *and* to report accuracy, the reported accuracy is optimistic. Keep a final test set apart.

# Logistic regression — Level 3: High-school student

> **Example problems:** Spam detection, Credit default prediction, Disease diagnosis (yes / no)  ·  **Type:** Supervised — probabilistic classification (linear)  ·  **Guarantee:** Convex negative log-likelihood → global optimum (unique with L2 regularization); unregularized weights diverge on separable data
> **Used for:** Predicting class probabilities with an interpretable linear model; the default baseline for binary classification
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Six emails, each with one clue: **x = the number of "money words"** in it (free, win, cash, prize, …). We write the answer as **y = 1 for spam** and **y = 0 for not spam**.

| Email | Money words x | Spam? y |
|---|---|---|
| A | 0 | 0 (not spam) |
| B | 1 | 0 (not spam) |
| C | 3 | 1 (spam) |
| D | 3 | 1 (spam) |
| E | 4 | 0 (not spam: your bank, about a cash-back offer) |
| F | 5 | 1 (spam) |

No cut-off on x gets all six right: E has more money words than C and D but is real. That's normal for real data, and it's exactly where a probability is more honest than a hard yes/no.

**Goal:** learn a rule that turns x into **p = the chance the email is spam**.

## Step 1 — The model: score, then squash

Logistic regression has two numbers to learn, a **weight w** and a **bias b**:

- **Score:** z = w·x + b. Any number, from very negative to very positive.
- **Squash:** p = 1 / (1 + e^(−z)). This is the **sigmoid**. It turns any score into a number between 0 and 1.

| Score z | −4 | −3 | −2 | −1 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| p = sigmoid(z) | 0.018 | 0.047 | 0.119 | 0.269 | **0.5** | 0.731 | 0.881 | 0.953 | 0.982 |

A score of 0 means 50/50. Each step of +1 in the score pushes p toward 1, but p never gets there.

## Step 2 — The penalty for a guess (log loss)

For each email, the penalty is **−ln(the probability the model gave to the true answer)**: −ln p if it's spam, −ln(1 − p) if it isn't.

| Probability given to the truth | 0.99 | 0.9 | 0.5 | 0.1 | 0.01 |
|---|---|---|---|---|---|
| Penalty | 0.010 | 0.105 | 0.693 | 2.303 | **4.605** |

Being confidently right costs almost nothing. Shrugging (50%) costs 0.693. Being confidently *wrong* costs a lot. The total penalty over all emails is what we'll make small.

**Guess 1: w = 0, b = 0.** Every score is 0, so every p = 0.5. Total penalty = 6 × 0.693 = **4.159**.

**Guess 2: w = 1, b = −3** (a hand-made rule: "suspicious above 3 money words"):

| Email | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Score z = x − 3 | −3 | −2 | 0 | 0 | 1 | 2 |
| p | 0.047 | 0.119 | 0.5 | 0.5 | 0.731 | 0.881 |
| Penalty | 0.049 | 0.127 | 0.693 | 0.693 | 1.313 | 0.127 |

Total = **3.002**. Better than shrugging. E gets the biggest penalty: the rule is 73% sure the real email is spam.

## Step 3 — Improve the guess with gradient descent

Instead of guessing by hand, nudge w and b downhill. For each email compute its **error p − y** (positive if the model was too suspicious, negative if not suspicious enough). The slopes of the total penalty are beautifully simple:

- slope for w = Σ (p − y) · x
- slope for b = Σ (p − y)

Then step a little the other way: **w ← w − η·(slope for w)**, **b ← b − η·(slope for b)**, with step size **η = 0.05**.

**First step, from w = 0, b = 0.** Every p = 0.5, so the errors are +0.5 (A, B, E) and −0.5 (C, D, F).

- slope for w = 0(0.5) + 1(0.5) + 3(−0.5) + 3(−0.5) + 4(0.5) + 5(−0.5) = 0 + 0.5 − 1.5 − 1.5 + 2 − 2.5 = **−3.0**
- slope for b = 0.5 + 0.5 − 0.5 − 0.5 + 0.5 − 0.5 = **0**

So w ← 0 − 0.05 × (−3.0) = **0.15**, and b stays 0. The negative slope says "spam emails have more money words than you think; turn w up". Total penalty drops from 4.159 to **3.875**.

**Second step.** Now p = sigmoid(0.15·x) = 0.5, 0.537, 0.611, 0.611, 0.646, 0.679, the slope for w is −0.820 and the slope for b is +0.584 (the model now calls too much spam overall, so the bias goes down). New values: w = 0.191, b = −0.029, penalty 3.832.

Keep going:

| After step | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| w | 0.150 | 0.191 | 0.234 | 0.281 | 0.363 | 0.537 | 0.699 | 0.837 | 0.923 | **0.931** |
| b | 0.000 | −0.029 | −0.134 | −0.302 | −0.591 | −1.201 | −1.760 | −2.240 | −2.535 | **−2.564** |
| Penalty | 3.875 | 3.832 | 3.747 | 3.627 | 3.447 | 3.176 | 3.036 | 2.982 | 2.972 | **2.972** |

The penalty falls every step and settles at **2.972**. That is the lowest possible total for these six emails.

## Step 4 — Read the answer

**Final model: z = 0.931·x − 2.564, p = sigmoid(z).**

| Email | x | Score z | p (spam) | Call at 50% | Truth | Penalty |
|---|---|---|---|---|---|---|
| A | 0 | −2.564 | 0.071 | not spam | not spam ✓ | 0.074 |
| B | 1 | −1.633 | 0.163 | not spam | not spam ✓ | 0.178 |
| C | 3 | 0.229 | 0.557 | spam | spam ✓ | 0.585 |
| D | 3 | 0.229 | 0.557 | spam | spam ✓ | 0.585 |
| E | 4 | 1.160 | 0.761 | spam | not spam ✗ | 1.432 |
| F | 5 | 2.091 | 0.890 | spam | spam ✓ | 0.117 |

(The total is 2.972; the rounded entries add to 2.971.)

- **The dividing line.** p = 0.5 exactly when z = 0, at x = 2.564 / 0.931 = **2.75 money words**. Three or more → spam folder.
- **Five out of six right.** E is wrong, and no cut-off on x alone can fix it. The model is only 76% sure about E, though, and says so.
- **What w means.** The *odds* of spam are p / (1 − p), and they equal e^z. Each extra money word adds 0.931 to z, so it multiplies the odds by e^0.931 = **2.54**. At 3 words the odds are 1.26 to 1; at 4 words, 1.26 × 2.54 = 3.19 to 1.
- **A new email** with 2 money words: z = 0.931 × 2 − 2.564 = −0.702, so p = **0.33**, inbox. With 6 money words: z = 3.02, p = **0.95**, spam folder.

## Why it works

- **Error × clue.** Each email pushes w by (its error) × (its money-word count). An email that's wrong *and* has many money words pushes hardest. The perceptron uses the same "error times input" rule, but only on mistakes and only with ±1 errors; here every email votes, in proportion to how wrong it is.
- **The penalty is a bowl.** Plotted against w and b, the total log loss is shaped like a single bowl with one bottom (it's *convex*). Walking downhill from any starting point reaches the same bottom, so the answer doesn't depend on luck.
- **At the bottom, the counts match.** Both slopes are zero there. Slope for b = 0 means Σp = Σy: the predicted probabilities add up to 0.071 + 0.163 + 0.557 + 0.557 + 0.761 + 0.890 = 3.00, the true number of spam emails. Slope for w = 0 means the "expected" money words in spam, Σ p·x = 11.0, equals the actual Σ y·x = 3 + 3 + 5 = 11.
- **Why log loss and not "count the mistakes"?** Counting mistakes jumps in whole steps and is flat almost everywhere, so there's no downhill direction to follow. Log loss is smooth, and it rewards honest probabilities.

## Where it can go wrong

- **Data that's *too* clean.** Pretend E were spam. Then "spam if x ≥ 2" is perfect, and the method tries to become infinitely sure:

  | After step | 10 | 100 | 1,000 | 10,000 | 100,000 |
  |---|---|---|---|---|---|
  | w | 0.77 | 1.65 | 3.51 | 5.74 | 8.04 |
  | Penalty | 1.888 | 0.662 | 0.094 | 0.010 | 0.001 |

  The weight never stops growing and the probabilities race to 0 and 1. The fix is **regularization**: add a small charge for big weights, such as ½·w², to the penalty. Then the bottom is finite (here w = 1.14, b = −1.90) and the probabilities stay sensible.
- **Too big a step.** With η = 0.3 instead of 0.05, w jumps 0 → 0.90 → −0.35 → 2.31 and the penalty goes 4.16 → 5.70 → 7.02 → 12.21: it overshoots the bottom of the bowl back and forth. Smaller steps, or a smarter method (Level 4), fix it.
- **One clue isn't enough.** E needs a second clue, like "the sender is in my contacts". With more clues the same method works unchanged: one weight per clue, still one bowl.
- **Straight cut-off only.** The score is a weighted sum, so the dividing line is always straight (a single threshold here, a straight line with 2 clues, a flat plane with 3). If spam were "either very few or very many money words", one line couldn't capture it.

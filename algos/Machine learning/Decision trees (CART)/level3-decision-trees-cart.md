# Decision trees (CART) — Level 3: High-school student

> **Example problems:** Loan approval / credit risk, Titanic survival prediction, House-price regression  ·  **Type:** Supervised — classification & regression (rule-based)  ·  **Guarantee:** Greedy top-down splits, no global optimality (optimal tree learning is NP-complete, Hyafil–Rivest 1976); O(d·n log n) per level with presorting
> **Used for:** Learning interpretable if-then rules; the base learner for random forests and boosting
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Eleven past borrowers, with two facts about each and how the loan turned out:

| Applicant | Income ($ thousand/yr) | Missed payments (past 2 yrs) | Outcome |
|---|---|---|---|
| A | 22 | 1 | Default |
| B | 26 | 0 | Default |
| C | 29 | 2 | Default |
| D | 34 | 0 | Repaid |
| E | 41 | 1 | Repaid |
| F | 47 | 3 | Default |
| G | 53 | 0 | Repaid |
| H | 60 | 2 | Default |
| I | 68 | 1 | Repaid |
| J | 75 | 2 | Default |
| K | 80 | 0 | Repaid |

5 repaid, 6 defaulted. **Goal:** build a tree of yes/no questions that predicts the outcome, using the CART recipe with Gini impurity.

## Step 1 — Measure how mixed a group is

**Gini impurity** = 1 − (share repaid)² − (share defaulted)².

- All one outcome: 1 − 1² − 0² = **0** (pure).
- Half and half: 1 − 0.5² − 0.5² = **0.5** (as mixed as two outcomes get).
- All 11 borrowers: 1 − (5/11)² − (6/11)² = 1 − 25/121 − 36/121 = 60/121 = **0.496**. Very mixed.

(Gini impurity is also the chance that two borrowers picked at random, with replacement, have *different* outcomes.)

## Step 2 — List every question worth asking

For a number column, the only cut points that matter lie **between** neighbouring values; CART uses the midpoints.

- **Income** (sorted 22, 26, 29, 34, 41, 47, 53, 60, 68, 75, 80): 10 cut points, at 24, 27.5, 31.5, 37.5, 44, 50, 56.5, 64, 71.5, 77.5.
- **Missed payments** (values 0, 1, 2, 3): 3 cut points, at 0.5, 1.5, 2.5.

That's 13 candidate questions.

## Step 3 — Score every question

Score = (size of left group × its Gini + size of right group × its Gini) ÷ 11. Lower is better. Two worked in full:

**"Missed payments ≥ 2?"** (cut at 1.5)
- No: A, B, D, E, G, I, K → 5 repaid, 2 default. Gini = 1 − (5/7)² − (2/7)² = 20/49 = 0.408
- Yes: C, F, H, J → 0 repaid, 4 default. Gini = **0**
- Score = (7 × 0.408 + 4 × 0) / 11 = **0.260**

**"Income below 31.5?"**
- Yes: A, B, C → all default. Gini = **0**
- No: the other 8 → 5 repaid, 3 default. Gini = 1 − (5/8)² − (3/8)² = 30/64 = 0.469
- Score = (3 × 0 + 8 × 0.469) / 11 = **0.341**

All 13, best first:

| Question | Left group (repaid / total) | Right group (repaid / total) | Score | Drop from 0.496 |
|---|---|---|---|---|
| **Missed ≤ 1.5** | 5 / 7 | 0 / 4 | **0.260** | **0.236** |
| Income ≤ 31.5 | 0 / 3 | 5 / 8 | 0.341 | 0.155 |
| Missed ≤ 0.5 | 3 / 4 | 2 / 7 | 0.396 | 0.100 |
| Income ≤ 27.5 | 0 / 2 | 5 / 9 | 0.404 | 0.092 |
| Income ≤ 77.5 | 4 / 10 | 1 / 1 | 0.436 | 0.060 |
| Income ≤ 37.5 | 1 / 4 | 4 / 7 | 0.448 | 0.048 |
| Income ≤ 24 | 0 / 1 | 5 / 10 | 0.455 | 0.041 |
| Missed ≤ 2.5 | 5 / 10 | 0 / 1 | 0.455 | 0.041 |
| Income ≤ 50 | 2 / 6 | 3 / 5 | 0.461 | 0.035 |
| Income ≤ 64 | 3 / 8 | 2 / 3 | 0.462 | 0.034 |
| Income ≤ 44 | 2 / 5 | 3 / 6 | 0.491 | 0.005 |
| Income ≤ 56.5 | 3 / 7 | 2 / 4 | 0.494 | 0.002 |
| Income ≤ 71.5 | 4 / 9 | 1 / 2 | 0.495 | 0.001 |

The winner, by a clear margin, is **"Missed payments ≥ 2?"**.

## Step 4 — Split, then look inside each group

- **Yes branch (C, F, H, J):** all defaulted. Pure, so this becomes a leaf: **Default**.
- **No branch (A, B, D, E, G, I, K):** 5 repaid, 2 defaulted (A and B). Still mixed (Gini 0.408), so play the game again with just these seven.

## Step 5 — The second question

The incomes in the No branch are 22, 26, 34, 41, 53, 68, 80. The three best questions, plus the only missed-payments question left:

| Question (within the No branch) | Left (repaid / total) | Right (repaid / total) | Score |
|---|---|---|---|
| **Income ≤ 30** | 0 / 2 | 5 / 5 | **0.000** |
| Income ≤ 37.5 | 1 / 3 | 4 / 4 | 0.190 |
| Income ≤ 24 | 0 / 1 | 5 / 6 | 0.238 |
| Missed ≤ 0.5 | 3 / 4 | 2 / 3 | 0.405 |

"Income ≤ 30?" splits them perfectly: A and B (default) versus D, E, G, I, K (repaid). The cut sits at 30, halfway between 26 and 34.

## Step 6 — The finished tree

```
Missed payments ≥ 2?
├── yes → DEFAULT   (C, F, H, J: 4 of 4)
└── no  → Income ≤ $30k?
          ├── yes → DEFAULT   (A, B: 2 of 2)
          └── no  → REPAID    (D, E, G, I, K: 5 of 5)
```

Two questions, three leaves, and all 11 past borrowers are classified correctly.

**Using it on new applicants:**

- $45k income, 0 missed → not ≥ 2, not ≤ 30 → **Repaid**.
- $90k income, 3 missed → ≥ 2 → **Default**. The tree never looks at income here.
- $31k income, 1 missed → **Repaid**, but only just. The cut at 30 was simply the midpoint of the gap between 26 and 34, and any cut in that gap fits the old data equally well.

**A different messiness score, same answer.** Using *entropy* instead of Gini (Level 4), the first question still wins: it removes 0.445 bits of uncertainty versus 0.300 for "income ≤ 31.5".

## Why it works

- **Greedy purity.** Each question is the one that most reduces mixing right now. Splitting a group never makes the weighted Gini go up (Level 5 shows why), so every accepted split is progress on the training data.
- **Divide and conquer.** After the first split, each branch is a smaller, easier version of the same problem. That's how the tree discovered that income matters *only* for people without many missed payments.
- **Only order matters.** Cuts sit between sorted values, so measuring income in dollars, thousands or on a log scale gives the same tree.
- **Readable rules.** Every leaf is an if-then rule a person can check: "if fewer than 2 missed payments and income above $30k, then repaid".

## Where it can go wrong

- **Memorizing an unlucky case.** Add a twelfth borrower: $45k income, 0 missed payments, *defaulted* (say, a sudden illness). A fully grown tree now adds two more questions, "income ≤ 49?" and then "income ≤ 43?", to give that one person a leaf of their own. The result is the absurd rule "decline anyone earning $43k–$49k". **Pruning** removes branches like that: grow the tree, then cut back any branch that doesn't improve accuracy on cases held out from training.
- **Greedy blindness.** Suppose defaults happened when income was low *and* payments were never missed, or income was high *and* payments were missed (an "either-or" pattern). No single first question would look useful, and CART might stop or pick a poor one.
- **Instability.** Move one or two borrowers across a cut and the top question can switch from "missed payments" to "income", giving a different-looking tree. Random forests average many trees to calm this down.
- **Staircases.** If the true rule were "monthly debt more than 40% of income", a tree could only approximate that slanted boundary with many small rectangular steps.
- **Tiny data.** Eleven borrowers is a toy. With so few cases, the exact cut points (30, 1.5) are mostly luck.

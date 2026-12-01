# Random forest — Level 3: High-school student

> **Example problems:** Credit risk / loan default, Feature-importance ranking, Medical diagnosis  ·  **Type:** Supervised — bagging (parallel ensemble of decision trees)  ·  **Guarantee:** No optimality guarantee; generalization error converges as trees → ∞, bounded by tree strength and correlation (Breiman 2001)
> **Used for:** Robust, low-tuning classification and regression by averaging many decorrelated decision trees
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Twelve past borrowers. The first eleven are the borrowers from the decision-tree (CART) example, now with a third measurement: **debt ratio**, the share of monthly income that already goes to debt payments. L is a new twelfth borrower.

| Borrower | Income ($k/yr) | Missed payments | Debt ratio (%) | Outcome |
|---|---|---|---|---|
| A | 22 | 1 | 46 | Default |
| B | 26 | 0 | 43 | Default |
| C | 29 | 2 | 38 | Default |
| D | 34 | 0 | 31 | Repaid |
| E | 41 | 1 | 36 | Repaid |
| F | 47 | 3 | 24 | Default |
| G | 53 | 0 | 22 | Repaid |
| H | 60 | 2 | 33 | Default |
| I | 68 | 1 | 28 | Repaid |
| J | 75 | 2 | 19 | Default |
| K | 80 | 0 | 17 | Repaid |
| L | 45 | 0 | 44 | Default |

5 repaid, 7 defaulted. **Goal:** grow a small forest, use it to judge new applicants, and check how well it really does.

**Settings.** 3 trees, so everything fits on the page (the computer grows 500 at the end). Every question may use only **2 of the 3 measurements, picked at random**. Trees keep splitting until each group is pure, scoring questions with Gini impurity exactly as in the decision-tree example.

## Step 1 — A practice set for tree 1

Draw 12 borrowers at random, **putting each one back** after it's drawn. The draw for tree 1:

**B, L, C, I, J, L, C, D, C, K, H, G**

C was drawn three times and L twice. **A, E and F were never drawn**: they are tree 1's **out-of-bag** borrowers, which tree 1 never sees.

How often is a borrower left out? Each draw misses a particular borrower with chance 11/12, so all 12 draws miss them with chance (11/12)¹² = **0.352**. About a third of the data sits out each tree. For large datasets this approaches 1/e ≈ **0.368**.

## Step 2 — Grow tree 1, with a random choice of clues

The practice set, counting copies, has 8 defaults and 4 repaid. Gini = 1 − (8/12)² − (4/12)² = **0.444**.

The random draw says tree 1's first question may use **missed payments** and **debt ratio**, but not income. The best cut for each:

| Question | Yes group (repaid / total) | No group (repaid / total) | Score |
|---|---|---|---|
| **Debt ratio ≤ 32%?** | 4 / 5 (D, G, I, K + J) | 0 / 7 | **0.133** |
| Missed payments ≤ 1? | 4 / 7 | 0 / 5 | 0.286 |

Debt ratio wins: (5 × 0.32 + 7 × 0) / 12 = 0.133, where 0.32 = 1 − (4/5)² − (1/5)². The cut sits at 32, halfway between D's 31% and H's 33%.

The "no" group (debt above 32%) is all defaults, so it becomes a leaf. The "yes" group still holds one default, J. A second random draw again offers missed payments and debt ratio, and "missed payments ≥ 2?" separates J perfectly.

```
Tree 1:  Debt ratio > 32%?
         ├── yes → DEFAULT
         └── no  → Missed ≥ 2?
                   ├── yes → DEFAULT
                   └── no  → REPAID
```

## Step 3 — Trees 2 and 3

The same recipe with fresh random draws:

| Tree | Practice set | Never saw | Clues offered first | Rules learned |
|---|---|---|---|---|
| 1 | B L C I J L C D C K H G | A, E, F | missed, debt | debt > 32% → default; else missed ≥ 2 → default; else repaid |
| 2 | C C J D D A G D B B G F | E, H, I, K, L | income, missed | missed ≥ 1 → default; else debt > 37% → default; else repaid |
| 3 | J D K H C D A E K K E B | F, G, I, L | income, missed | income ≤ $31.5k → default; else missed ≥ 2 → default; else repaid |

The three trees start with **three different questions**. Tree 2 never saw E or I, the two borrowers who repaid despite one missed payment, so it learned the harsh rule "any missed payment → default". Tree 3 wasn't offered debt ratio at the top, so it used income instead. Each tree is a bit wrong, and **wrong in its own way**.

## Step 4 — Vote on new applicants

| Applicant | Income | Missed | Debt | Tree 1 | Tree 2 | Tree 3 | 3-tree vote | 500-tree forest |
|---|---|---|---|---|---|---|---|---|
| X | $52k | 0 | 27% | Repaid | Repaid | Repaid | **Repaid 3–0** | 83% say repaid |
| Y | $31k | 1 | 38% | Default | Default | Default | **Default 3–0** | 61% say default |
| Z | $70k | 0 | 41% | Default | Default | Repaid | **Default 2–1** | 67% say default |

The vote share carries information a single tree can't give. X is a clear "repaid". Y looked unanimous with 3 trees, but with 500 trees only 61% say default: Y's debt ratio of 38% sits right between the cut points different trees happen to choose (32%, 37%, …), so Y is a genuine borderline case.

## Step 5 — The out-of-bag report card

To test the forest fairly, ask about each borrower **only the trees that never saw them**:

| Borrower | Actual | Trees that never saw them | Their votes | Verdict |
|---|---|---|---|---|
| A | Default | 1 | Default | ✓ |
| E | Repaid | 1, 2 | Default, Default | ✗ |
| F | Default | 1, 3 | Default, Default | ✓ |
| G | Repaid | 3 | Repaid | ✓ |
| H | Default | 2 | Default | ✓ |
| I | Repaid | 2, 3 | Default, Repaid | tie |
| K | Repaid | 2 | Repaid | ✓ |
| L | Default | 2, 3 | Default, Repaid | tie |
| B, C, D, J | — | none | — | no vote yet |

With only 3 trees, four borrowers were in every practice set. With **500 trees**, each borrower sits out about 175 of them (between 159 and 194 here), and the out-of-bag score is **10 of 12** (E and J are misjudged).

Compare two scores:

- **Forest on its own training borrowers: 12 of 12.** Not a fair test, since most trees saw each borrower.
- **One full decision tree, tested fairly** (grow it on 11 borrowers, test on the 12th, repeat for all 12): **11 of 12**.

So on twelve tidy borrowers, the forest is *not* better than one tree. The data follow a simple pattern, and one tree finds it: "debt ratio > 37% or missed ≥ 2 → default".

## Step 6 — When the crowd does win

**The voting arithmetic.** Suppose each tree is right 70% of the time and the trees make their mistakes *independently*. The majority is then right:

| Trees voting | 1 | 3 | 5 | 25 |
|---|---|---|---|---|
| Majority correct | 70% | 78.4% | 83.7% | 98.3% |

(For 3 trees: all three right, 0.7³ = 0.343, plus exactly two right, 3 × 0.7² × 0.3 = 0.441, gives 0.784.) Real trees learn from the same borrowers, so their mistakes overlap and the gain is smaller. The random practice sets and random clues exist to make the mistakes overlap **less**.

**A bigger test.** Make up borrowers with the same hidden rule the twelve above follow ("default if missed ≥ 2 or debt ratio ≥ 40%"), then flip 10% of outcomes at random to mimic real life, so even a perfect method scores only about 90%. Train a single tree and a 100-tree forest (2 of 3 clues per question), test both on 300 fresh borrowers, and repeat 400 times:

| Training borrowers | Single tree | Random forest | Forest beat the tree in |
|---|---|---|---|
| 12 | 70.1% | 71.1% | 211 of 400 runs (33 ties) |
| 100 | 80.0% | **86.1%** | **397 of 400 runs** |

With 12 borrowers there's almost nothing to gain. With 100, the single tree memorizes many of the flipped outcomes, carving out little regions for them, while the forest's vote averages those regions away and gets within 4 points of the 90% ceiling.

## Step 7 — Which measurement matters?

Two ways to score importance, using a forest of 200 trees grown on 300 made-up borrowers (its accuracy on fresh borrowers is 87.8%):

| Measurement | Share of impurity reduction | Accuracy lost when that column is shuffled |
|---|---|---|
| Income | 18% | 0 points |
| Missed payments | 36% | 20 points |
| Debt ratio | 46% | 25 points |

The hidden rule **never uses income**, yet the first score gives it 18%: with many distinct values, income always offers some cut that looks helpful by luck. Shuffling a column and measuring the damage (**permutation importance**) exposes it: scrambling income costs nothing.

## Why it works

- **Averaging cancels jumpiness.** A deep tree reacts to every quirk of its data. Different trees react to different quirks, and the vote keeps only what most of them agree on.
- **Randomness keeps the crowd diverse.** Without random clues, every tree would start with the same strongest question and look alike. Hiding some measurements forces trees to explore other good questions.
- **Each tree is detailed; the vote removes the noise.** Trees are grown deep so they can capture real patterns. The vote supplies the caution a single deep tree lacks.
- **A free honest test.** The borrowers each tree didn't see give an out-of-bag score without setting data aside.

## Where it can go wrong

- **Tiny or clean data.** Step 5: with 12 tidy borrowers, one tree did as well. The forest pays off with noise and volume.
- **Trees that are too alike.** If every question may use every measurement (plain "bagging"), trees often begin identically, and the crowd adds less.
- **Misleading importance.** Impurity-based importance favours many-valued columns (Step 7). When two columns carry the same information, they split the credit and both look less important.
- **Rare outcomes.** If only 2% of borrowers default, most trees' leaves say "repaid" and the majority vote rarely says default. Look at vote shares with a lower threshold, or weight the rare class more.
- **No single flowchart.** A bank that must explain a refusal can't show 500 trees. It needs extra tools to explain individual predictions.

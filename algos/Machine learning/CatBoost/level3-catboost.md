# CatBoost — Level 3: High-school student

> **Example problems:** Customer churn prediction with categorical features, Search ranking, Demand forecasting  ·  **Type:** Supervised — gradient-boosted decision trees (ordered boosting, categorical features)  ·  **Guarantee:** Stagewise greedy boosting, no global optimum; ordered boosting and ordered target statistics remove the prediction shift of plain target encoding (Prokhorenkova et al. 2018); symmetric (oblivious) trees predict in O(depth)
> **Used for:** Gradient boosting that handles categorical features natively without target leakage
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Eight past customers of a phone company, already shuffled into a random **line** (the # column is their place in line). Two categorical columns and one number:

| # | Contract | Coupon code | Tenure (months) | Churned? |
|---|---|---|---|---|
| 1 | Monthly | K7 | 3 | 1 (yes) |
| 2 | Yearly | Q2 | 25 | 0 |
| 3 | Monthly | X9 | 8 | 1 |
| 4 | Monthly | B4 | 30 | 0 |
| 5 | Yearly | M1 | 4 | 0 |
| 6 | Monthly | T6 | 2 | 1 |
| 7 | Yearly | R3 | 14 | 1 |
| 8 | Monthly | Z5 | 20 | 0 |

Every customer has a **different** coupon code, so the code carries no real information about churn. It stands in for high-cardinality columns like customer IDs, phone models or zip codes.

**Goal:** turn the word columns into numbers without cheating, then build the first tree of the boosted model.

## Step 1 — The target statistic

Replace a category by a smoothed churn rate:

**TS = (number who churned + a·p) / (number of customers + a)**

with prior p = 0.5 and weight a = 1. The prior keeps rare categories from getting extreme values: a category seen once becomes (1 + 0.5)/2 = 0.75 or (0 + 0.5)/2 = 0.25, never 1 or 0.

## Step 2 — The greedy way, and how it cheats

"Greedy" means computing TS from **all** eight customers, including the one being encoded.

- **Contract:** Monthly has 3 churners among 5, so (3 + 0.5)/(5 + 1) = **0.583**. Yearly has 1 among 3, so (1 + 0.5)/(3 + 1) = **0.375**. That's sensible.
- **Coupon:** each code appears once, so each churner gets **0.75** and each stayer gets **0.25**.

The rule "coupon TS > 0.5 → churns" classifies **all 8 customers correctly**. No genuine feature can do that here. The best honest rule, "tenure ≤ 17 → churns", gets 7 of 8 (customer 5 is a short-tenure stayer). A tree builder would choose the coupon column first. For a new customer, the coupon code has never been seen, so it gets the prior 0.5, and the model's favourite feature tells it nothing.

This is **target leakage**: each row's own answer was baked into its feature.

## Step 3 — Leave yourself out? Still leaks

Try computing each customer's TS from everyone **except** themselves ("leave-one-out"):

| # | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Contract | M | Y | M | M | Y | M | Y | M |
| Churned | 1 | 0 | 1 | 0 | 0 | 1 | 1 | 0 |
| Leave-one-out TS | 0.500 | 0.500 | 0.500 | 0.700 | 0.500 | 0.500 | 0.167 | 0.700 |

Customer 1 sees the other four monthly customers (2 churners): (2 + 0.5)/(4 + 1) = 0.5. Customer 4 sees the other four monthly customers (3 churners): 3.5/5 = 0.7.

**Within each contract type, the value reveals the customer's own answer.** Monthly churners get 0.5 and monthly stayers get 0.7; the Yearly churner gets 0.167 and the Yearly stayers 0.5. Removing yourself shifts your number in a direction that depends on your own label, and a tree can learn to read that shift.

## Step 4 — CatBoost's way: only the customers ahead of you

**Ordered TS:** customer k's value uses only customers 1 … k−1 with the same category.

| # | Contract | Earlier same-contract customers | Churned among them | Ordered TS |
|---|---|---|---|---|
| 1 | Monthly | none | 0 of 0 | 0.5/1 = **0.500** |
| 2 | Yearly | none | 0 of 0 | **0.500** |
| 3 | Monthly | 1 | 1 of 1 | 1.5/2 = **0.750** |
| 4 | Monthly | 1, 3 | 2 of 2 | 2.5/3 = **0.833** |
| 5 | Yearly | 2 | 0 of 1 | 0.5/2 = **0.250** |
| 6 | Monthly | 1, 3, 4 | 2 of 3 | 2.5/4 = **0.625** |
| 7 | Yearly | 2, 5 | 0 of 2 | 0.5/3 = **0.167** |
| 8 | Monthly | 1, 3, 4, 6 | 3 of 4 | 3.5/5 = **0.700** |

- **No row sees its own answer**, so a high or low value isn't a hint about that row's label.
- **The coupon column becomes 0.5 for everyone**, because no code ever appears earlier in line. It is now visibly useless, and no tree will split on it.
- **The price:** early customers have little history. Customer 2, the first Yearly customer, gets the prior 0.5, which makes it look like a Monthly customer. CatBoost softens this by using several different shuffles.

**For new customers**, CatBoost uses all training rows: Monthly → 0.583, Yearly → 0.375 (the greedy values, which are fine when the row being encoded isn't in the table).

## Step 5 — One symmetric tree

**Start:** predict a 50% churn chance for everyone (4 of 8 churned), which is a score (log-odds) of 0. Each customer's **gradient** is g = (actual − predicted) = +0.5 for churners and −0.5 for stayers, and its **weight** is h = p(1 − p) = 0.25.

**Scoring a split:** for each group, add up G = Σg and H = Σh. The score is Σ G²/(H + λ) over the groups, with λ = 3 (CatBoost's default `l2_leaf_reg`); higher is better. This is the standard second-order score; CatBoost has several score functions, and we use the simplest.

**Level 1.** We try every threshold on tenure and on the ordered contract TS. The best is **tenure > 17**:
- tenure ≤ 17 (#1, 3, 5, 6, 7): G = 1.5, H = 1.25, so 2.25/4.25 = 0.529;
- tenure > 17 (#2, 4, 8): G = −1.5, H = 0.75, so 2.25/3.75 = 0.600.

Total score: **1.129**.

**Level 2.** In a symmetric tree the **same question** is asked on both sides. The best second question is **contract TS > 0.4** (any cut between 0.25 and 0.5 gives the same groups), which raises the score to **1.200**.

Each customer's box number = 2 × [tenure > 17] + 1 × [TS > 0.4]:

| Box | Rule | Customers | G | H | Leaf value w = G/(H + 3) |
|---|---|---|---|---|---|
| 0 | tenure ≤ 17, TS ≤ 0.4 | 5, 7 | 0 | 0.5 | **0** |
| 1 | tenure ≤ 17, TS > 0.4 | 1, 3, 6 | +1.5 | 0.75 | **+0.4** |
| 2 | tenure > 17, TS ≤ 0.4 | none | 0 | 0 | **0** |
| 3 | tenure > 17, TS > 0.4 | 2, 4, 8 | −1.5 | 0.75 | **−0.4** |

**Update** with learning rate 0.5 (large, so the change is visible; CatBoost picks a smaller one automatically): new score = 0 + 0.5 × w. Box 1 customers go to a churn chance of 1/(1 + e^−0.2) = **0.550**, box 3 customers to **0.450**, and box 0 stays at 0.500.

## Step 6 — Ordered boosting: grading honestly

The **next** tree will be built on the mistakes left after this one. How big are those mistakes? With **plain** boosting, customer 3's mistake is measured with the box-1 value +0.4, and that value was computed **using customer 3's own gradient**. **Ordered** boosting instead measures customer k with a leaf value built only from earlier customers in the same box.

| # | Box | Plain w | Ordered w (earlier rows only) | Plain chance | Ordered chance | Actual |
|---|---|---|---|---|---|---|
| 1 | 1 | +0.4 | 0 (nobody earlier) | 0.550 | 0.500 | 1 |
| 2 | 3 | −0.4 | 0 | 0.450 | 0.500 | 0 |
| 3 | 1 | +0.4 | 0.5/3.25 = +0.154 | 0.550 | 0.519 | 1 |
| 4 | 3 | −0.4 | −0.154 | 0.450 | 0.481 | 0 |
| 5 | 0 | 0 | 0 | 0.500 | 0.500 | 0 |
| 6 | 1 | +0.4 | 1.0/3.5 = +0.286 | 0.550 | 0.536 | 1 |
| 7 | 0 | 0 | −0.5/3.25 = −0.154 | 0.500 | 0.481 | 1 |
| 8 | 3 | −0.4 | −0.286 | 0.450 | 0.464 | 0 |

Average log-loss on these 8 customers (lower is better): **0.693** before the tree, **0.622** after it if graded plainly, **0.671** if graded the ordered way.

The plain number is flattering: each customer helped choose the value they are graded with. A brand-new customer gets no such help, so the plain residuals are smaller than the errors the model will make on new data. That mismatch is the **prediction shift**. Training the next tree on honest (ordered) residuals keeps the model from chasing its own optimism. (Building the final model, CatBoost still uses all rows for the leaf values; the ordered values are only for measuring mistakes.)

## Step 7 — Predict for new customers

A depth-2 symmetric tree is just 2 yes/no answers forming a box number:

- **Monthly, tenure 6:** TS 0.583 > 0.4, so the second bit is 1; tenure ≤ 17, so the first bit is 0. Box 1, w = +0.4, churn chance **0.550**.
- **Monthly, tenure 24:** box 3, chance **0.450**.
- **Yearly, tenure 10:** TS 0.375 ≤ 0.4, box 0, chance **0.500**.
- **Yearly, tenure 40:** box 2, which was empty in training, so w = 0 and the chance stays **0.500**.

A real model adds hundreds of such trees (each depth 6 by default, so 64 boxes), and the final score is the sum of their small corrections.

## Why it works

- **Honest features.** A feature computed from earlier rows only has the same relationship to the label on training rows as on new rows, so the tree's choice of split reflects what will work on new data.
- **Honest residuals.** Ordered boosting applies the same idea to the model's mistakes.
- **Several shuffles.** Early rows get noisy encodings in any one line. Different trees use different shuffles, so no customer is always "first in line".
- **Symmetric trees as a brake.** Forcing one question per level gives each tree fewer ways to fit noise, and prediction is a few comparisons plus a table lookup.

## Where it can go wrong

- **Tiny categories stay noisy.** A category seen twice still gets a rough estimate; the prior p and weight a matter there.
- **Real time order.** If row order is time, a random shuffle lets a January customer's encoding use December's outcomes. Tell CatBoost the data has a time order (`has_time=True`) so the line follows time.
- **New categories at prediction time** get the prior (0.5 here): the model falls back on other features.
- **Numbers that are really labels** (zip codes, product IDs stored as integers) must be marked as categorical, or they are split as if "larger" meant something.
- **Small data.** With 8 rows, everything here is illustrative. On real data the honest statistics matter most when categories are many and rows per category are few.

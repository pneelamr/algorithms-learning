# k-means — Level 3: High-school student

> **Example problems:** Customer segmentation, Image color quantization, Document clustering  ·  **Type:** Unsupervised — clustering  ·  **Guarantee:** Lloyd iterations never increase the objective and terminate, but reach a local optimum only; k-means++ seeding is O(log k)-competitive in expectation
> **Used for:** Partitioning unlabeled data into k compact groups around centroids
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Nine customers of a small shop (made-up numbers, small enough to do by hand). For each we know two things:

- **x = visits per month**
- **y = average spend per visit, in tens of dollars** (so y = 2 means $20)

| Customer | Visits / month (x) | Spend per visit (y, ×$10) |
|---|---|---|
| A | 1 | 2 |
| B | 3 | 1 |
| C | 2 | 3 |
| D | 8 | 3 |
| E | 10 | 2 |
| F | 9 | 4 |
| G | 2 | 9 |
| H | 4 | 8 |
| I | 3 | 10 |

```
spend per
visit ($)
100 | .  .  .  I  .  .  .  .  .  .  .
 90 | .  .  G  .  .  .  .  .  .  .  .
 80 | .  .  .  .  H  .  .  .  .  .  .
 70 | .  .  .  .  .  .  .  .  .  .  .
 60 | .  .  .  .  .  .  .  .  .  .  .
 50 | .  .  .  .  .  .  .  .  .  .  .
 40 | .  .  .  .  .  .  .  .  .  F  .
 30 | .  .  C  .  .  .  .  .  D  .  .
 20 | .  A  .  .  .  .  .  .  .  .  E
 10 | .  .  .  B  .  .  .  .  .  .  .
    +---------------------------------
      0  1  2  3  4  5  6  7  8  9  10   visits per month
```

Your eyes see three groups at once. The computer doesn't have eyes; it only has the numbers. **Goal:** split the customers into **k = 3** groups so that each group is tight.

**How we score a grouping.** Each group has a **centre** (the average of its customers). For every customer, square the distance to its own group's centre, then add everything up. This total is the **SSE** (sum of squared errors). Smaller SSE means tighter groups.

*Shortcut:* we only ever compare distances, so we can skip the square root and use the **squared distance** (Δx)² + (Δy)² directly.

## Step 0 — Pick starting centres

Pick 3 customers as starting centres. To make it a real test, take a careless choice: the first three on the list, **A (1, 2), B (3, 1) and C (2, 3)**. All three are in the same corner.

## Step 1 — Assign every customer to its nearest centre

Squared distance from each customer to each centre:

| Customer | to A (1, 2) | to B (3, 1) | to C (2, 3) | Joins |
|---|---|---|---|---|
| A (1, 2) | **0** | 5 | 2 | A |
| B (3, 1) | 5 | **0** | 5 | B |
| C (2, 3) | 2 | 5 | **0** | C |
| D (8, 3) | 50 | **29** | 36 | B |
| E (10, 2) | 81 | **50** | 65 | B |
| F (9, 4) | 68 | **45** | 50 | B |
| G (2, 9) | 50 | 65 | **36** | C |
| H (4, 8) | 45 | 50 | **29** | C |
| I (3, 10) | 68 | 81 | **50** | C |

For example, D to B: (8 − 3)² + (3 − 1)² = 25 + 4 = **29**.

Groups: **{A}**, **{B, D, E, F}**, **{C, G, H, I}**. SSE = 0 + 0 + 0 + 29 + 50 + 45 + 36 + 29 + 50 = **239**.

## Step 2 — Move each centre to the middle of its group

- Group 1 {A}: centre stays at **(1, 2)**.
- Group 2 {B, D, E, F}: ((3 + 8 + 10 + 9)/4, (1 + 3 + 2 + 4)/4) = **(7.5, 2.5)**.
- Group 3 {C, G, H, I}: ((2 + 2 + 4 + 3)/4, (3 + 9 + 8 + 10)/4) = **(2.75, 7.5)**.

With the same groups but the new centres, SSE drops from 239 to **65.75**. Moving a centre to its group's average always helps (see "Why it works").

## Step 3 — Assign again

| Customer | to (1, 2) | to (7.5, 2.5) | to (2.75, 7.5) | Joins |
|---|---|---|---|---|
| A | **0** | 42.5 | 33.31 | 1 |
| B | **5** | 22.5 | 42.31 | 1 (switched) |
| C | **2** | 30.5 | 20.81 | 1 (switched) |
| D | 50 | **0.5** | 47.81 | 2 |
| E | 81 | **6.5** | 82.81 | 2 |
| F | 68 | **4.5** | 51.31 | 2 |
| G | 50 | 72.5 | **2.81** | 3 |
| H | 45 | 42.5 | **1.81** | 3 |
| I | 68 | 76.5 | **6.31** | 3 |

B and C switch to group 1. Groups: **{A, B, C}**, **{D, E, F}**, **{G, H, I}**. SSE = **29.44**.

## Step 4 — Move the centres again

- {A, B, C}: ((1 + 3 + 2)/3, (2 + 1 + 3)/3) = **(2, 2)**: 2 visits, $20.
- {D, E, F}: ((8 + 10 + 9)/3, (3 + 2 + 4)/3) = **(9, 3)**: 9 visits, $30.
- {G, H, I}: ((2 + 4 + 3)/3, (9 + 8 + 10)/3) = **(3, 9)**: 3 visits, $90.

SSE = (1 + 2 + 1) + (1 + 2 + 1) + (1 + 2 + 1) = **12**.

## Step 5 — Check: does anyone switch?

Every customer's nearest centre is now its own group's centre (for example, H is 2 from (3, 9) but 40 from (2, 2) and 50 from (9, 3)). Nobody switches, so the centres don't move: **done**.

| Round | 1 assign | 1 update | 2 assign | 2 update | 3 assign |
|---|---|---|---|---|---|
| SSE | 239 | 65.75 | 29.44 | 12 | 12 (stop) |

The three groups are the ones your eye saw: **occasional, small baskets** (2 visits, $20), **regulars** (9 visits, $30) and **occasional big spenders** (3 visits, $90).

## Step 6 — A bad start that gets stuck

Start instead from **C (2, 3), D (8, 3) and E (10, 2)**. In the first assignment, C's centre collects A, B, C *and* G, H, I (G is 36 from C but 72 from D); D's centre gets D and F; E's centre gets E alone. After moving, the centres are **(2.5, 5.5)**, (8.5, 3.5) and (10, 2). Now nobody switches, so the algorithm stops, with **SSE = 84**, seven times worse than 12.

One centre sits in the empty space between the small-basket and big-spender groups, and two centres split the regulars. Each step only makes *local* moves, and from here no single reassignment helps. This is a **local optimum**.

**Fix 1 — restart.** There are 84 ways to choose 3 starting customers out of 9. Running k-means from all of them (ties going to the first-listed centre), **73 reach SSE 12** and 11 get stuck at 84, 85.5 or 87. Run several starts and keep the lowest SSE.

**Fix 2 — spread out the starts (k-means++).** Pick the first centre at random, say A. Then pick each next centre with probability proportional to its **squared distance to the nearest centre chosen so far**:

- From A, the squared distances are B 5, C 2, D 50, E 81, F 68, G 50, H 45, I 68 (total 369). The chance the second centre lands in a *different* group (D to I) is 362 / 369 = **98.1%**.
- Suppose it picks E. Each customer's squared distance to the nearer of A and E is B 5, C 2, D 5, F 5, G 50, H 45, I 68 (total 180). The chance the third centre lands among the big spenders is 163 / 180 = **90.6%**.

Far-away customers are much more likely to be picked, so the starting centres usually land in different groups.

## Step 7 — How many groups?

The best possible SSE for each k (found by checking every possible grouping):

| k | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Best SSE | 184 | 87 | **12** | 9 | 6 |

Going from 2 to 3 groups cuts SSE from 87 to 12; going from 3 to 4 only saves 3 more. That bend, the **elbow**, suggests k = 3. (SSE always shrinks as k grows; with k = 9 every customer is its own group and SSE = 0. So you can't just pick the k with the smallest SSE.)

## Why it works

- **Assigning can't make SSE worse.** Each customer moves to its nearest centre, so its squared distance can only go down or stay the same.
- **Moving a centre to the average can't make SSE worse.** For a fixed group, the point that minimizes the total squared distance is exactly the average. (Try it in one dimension: the total of (x − c)² is a parabola in c with its lowest point at the mean.)
- **So it must stop.** SSE never goes up, and there are only finitely many ways to split 9 customers into 3 groups. The algorithm can't cycle, so it eventually stops changing.
- **But "stops" isn't "best".** It stops at the first grouping where no single step helps, which can be a local optimum, as Step 6 showed.

## Where it can go wrong

- **Units.** Write spending in plain dollars (20, 10, 30, … instead of 2, 1, 3, …) and spending differences become 10 times bigger than visit differences. The best 3-group answer becomes {A, B, E}, {C, D, F}, {G, H, I}: it groups customers who spend $10–20 against those who spend $30–40 and ignores visits, so a once-a-month shopper (A) ends up grouped with a ten-times-a-month regular (E). Fix: rescale every feature to a similar range first.
- **Wrong k.** Ask for 2 groups here and the best answer lumps small-basket customers together with regulars (SSE 87).
- **Non-round groups.** k-means splits space along straight lines halfway between centres, so it can't follow curved or stretched-out groups.
- **Outliers.** One customer spending $1,000 a visit would drag a centre far away from everyone else.
- **Bad starts.** Covered in Step 6: restart and use k-means++.

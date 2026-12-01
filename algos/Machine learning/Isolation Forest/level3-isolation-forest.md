# Isolation Forest — Level 3: High-school student

> **Example problems:** Credit-card fraud detection, Network intrusion detection, Sensor fault detection  ·  **Type:** Unsupervised — anomaly detection (tree ensemble)  ·  **Guarantee:** No formal accuracy guarantee; score from expected path length normalized by c(ψ); O(t·ψ log ψ) training, independent of n
> **Used for:** Unsupervised anomaly detection by how quickly random splits isolate a point
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Eight card purchases, each described by two numbers. One of them (T8) is a stolen card, but the algorithm isn't told that; we only use it to check the answer.

| Purchase | Amount ($) | Hour of day (0–23) |
|---|---|---|
| T1 | 24 | 13 |
| T2 | 31 | 18 |
| T3 | 18 | 12 |
| T4 | 45 | 19 |
| T5 | 27 | 15 |
| T6 | 38 | 11 |
| T7 | 22 | 17 |
| T8 | 420 | 3 |

**Goal:** give every purchase a suspicion score between 0 and 1 without ever saying what a "normal" purchase looks like.

## Step 1 — One random cut

A random cut has two random choices:

1. **Which measurement:** flip a coin, amount or hour.
2. **Where:** a random spot, evenly likely anywhere between the smallest and largest value of that measurement.

What's the chance the very first cut puts T8 on its own?

- Coin says **amount** (chance ½). Amounts run from 18 to 420, a range of 402. T8 is alone if the cut lands between 45 and 420, a stretch of 375. Chance 375/402 = **93.3%**.
- Coin says **hour** (chance ½). Hours run from 3 to 19, a range of 16. T8 is alone if the cut lands between 3 and 11, a stretch of 8. Chance 8/16 = **50%**.

Total: ½ × 0.933 + ½ × 0.5 = 0.466 + 0.25 = **71.6%**. Almost three times out of four, one cut is enough.

For T5 ($27 at 3 p.m.) the chance is **0%**: it has purchases on both sides in both measurements, so no single cut can leave it alone.

## Step 2 — Grow one whole tree

Keep cutting inside each piece (each new cut is random between the smallest and largest values *in that piece*) until every purchase is alone. Here is one tree that came out of a random-number generator:

```
amount < 54.8 ?
├── no  → T8                                    depth 1
└── yes → hour < 17.7 ?
          ├── no  → hour < 18.5 ?
          │         ├── yes → T2                depth 3
          │         └── no  → T4                depth 3
          └── yes → hour < 12.5 ?
                    ├── yes → amount < 30.1 ?
                    │         ├── yes → T3      depth 4
                    │         └── no  → T6      depth 4
                    └── no  → amount < 27.0 ?
                              ├── no  → T5      depth 4
                              └── yes → hour < 16.2 ?
                                        ├── yes → T1   depth 5
                                        └── no  → T7   depth 5
```

A purchase's **depth** (or *path length*) is the number of cuts on its way down. In this tree T8 needed 1 cut; the crowd needed 3 to 5.

## Step 3 — Average over many trees

One tree could be lucky, so average the depth over many random trees. Averaging over *every* possible tree (computed exactly by a short program; 20,000 simulated trees agree to within about 0.02) gives:

| Purchase | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 |
|---|---|---|---|---|---|---|---|---|
| Average depth E[h] | 4.667 | 4.143 | 3.916 | 3.071 | 4.568 | 3.548 | 4.220 | **1.332** |

T8 stands out. T4 ($45 at 7 p.m., the biggest ordinary amount at the latest hour) and T6 ($38 at 11 a.m.) are shallower than the rest because each sits at the edge of the crowd.

## Step 4 — What depth is "typical"?

A depth of 4 means something different with 8 purchases than with 8,000. To compare, the method uses a yardstick borrowed from the study of search trees, the typical depth for a group of n points:

**c(n) = 2 × (ln(n − 1) + 0.5772) − 2(n − 1)/n**

For n = 8: c(8) = 2 × (ln 7 + 0.5772) − 2 × 7/8 = 2 × 2.5231 − 1.75 = **3.296**.

(0.5772 is Euler's constant, which turns ln(n − 1) into a good estimate of 1 + ½ + ⅓ + … + 1/(n − 1).)

## Step 5 — Turn depth into a score

**s = 2^(−E[h] / c(n))**

- T8: 2^(−1.332 / 3.296) = 2^(−0.404) = **0.756**
- T5: 2^(−4.568 / 3.296) = 2^(−1.386) = **0.383**

| Purchase | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 |
|---|---|---|---|---|---|---|---|---|
| Score s | 0.375 | 0.418 | 0.439 | 0.524 | 0.383 | 0.474 | 0.412 | **0.756** |

How to read the score:

- **Depth near 0** gives s near 1: isolated immediately, very suspicious.
- **Depth equal to c(n)** gives s = 2⁻¹ = 0.5: perfectly typical.
- **Deeper than typical** gives s below 0.5: buried in the crowd.

## Step 6 — The real algorithm's shortcut

Only short paths matter: nobody cares whether a normal purchase needed 5 cuts or 7. So the real algorithm stops growing a tree at depth log₂(n), which is 3 for 8 points. Any piece still holding m purchases at that point gets c(m) added as an estimate of the remaining cuts. With that shortcut, T8 still scores **0.756** and the others score 0.41–0.53. The ranking barely changes, and the trees are much smaller.

## Why it works

- **Cuts land in gaps in proportion to their size.** T8 sits behind a $375-wide gap in amount and an 8-hour gap in time, so random cuts find it fast. A purchase inside the crowd has only small gaps around it, and each cut usually trims just a few neighbors away.
- **"Few and different."** Anomalies are rare (so they don't form their own crowd) and different (so they sit behind big gaps). Isolation Forest uses exactly those two properties and nothing else.
- **No distances, only comparisons.** The method never computes how far apart two purchases are, so it's fast. Rescaling a measurement doesn't change anything: record amounts in cents instead of dollars and every cut simply moves with the data.
- **Averaging removes luck,** and dividing by c(n) makes scores comparable between samples of different sizes.

## Where it can go wrong

- **False alarms at the edge of the crowd.** T4 scores 0.524. With the common cut-off "flag anything above 0.5", this ordinary purchase would be flagged. Ranking and flagging only the top few avoids it here.
- **Fraud that looks ordinary.** Add a stolen-card purchase of $29 at 2 p.m. (29, 14): it scores **0.362**, the *lowest* of all nine purchases. Isolation Forest finds what is unusual in the measurements you give it, nothing more.
- **Oddballs hiding each other (masking).** Add three more fraudulent purchases near T8: (405, 2), (433, 4) and (415, 5). In trees built on all 11 purchases, the scores become 0.59 (405, 2), 0.57 (T4), 0.56 (433, 4), 0.54 (415, 5), 0.52 (T6), 0.51 (T8). Two ordinary purchases now outrank two of the frauds, because the four frauds form a little crowd of their own. Building each tree on a random handful of just **4** purchases (stopping at depth 2) gives the frauds 0.51–0.53 and every ordinary purchase at most 0.48: the four frauds are the top four again, though all scores crowd toward 0.5. That is why the real algorithm uses small random samples.
- **Straight cuts only.** Every cut is across one measurement. A purchase that is odd only as a *combination* (an amount that's normal and an hour that's normal, but never together) is hard to isolate. A later variant uses tilted cuts (Level 5).
- **Someone must choose the cut-off.** The scores rank purchases; deciding how many to send for review is a business decision.

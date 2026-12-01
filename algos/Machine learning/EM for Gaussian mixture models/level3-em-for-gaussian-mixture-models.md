# EM for Gaussian mixture models — Level 3: High-school student

> **Example problems:** Separating overlapping populations (e.g. heights of two groups), Speaker identification, Background subtraction in video  ·  **Type:** Unsupervised — soft clustering & density estimation  ·  **Guarantee:** Each EM step never decreases likelihood; local optimum only; likelihood is unbounded if a component collapses onto one point (needs regularization)
> **Used for:** Soft clustering and density estimation with overlapping, elliptical clusters
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Eight adult heights in centimetres, from two groups mixed together. We don't know who is in which group.

**156, 160, 163, 166, 172, 176, 179, 184**

**Goal:** fit two bell curves, A ("shorter group") and B ("taller group"), each with a **centre** μ, a **width** σ (standard deviation) and a **share** π of the crowd. Then say how likely each person is to belong to each group.

**Starting guess:** A centred at 160, B centred at 180, both with width 6, shares 50% / 50%.

## Step 1 — The bell curve as a "fit score"

A bell curve centred at μ with width σ gives a height x the fit

f(x) = (1 / (σ√(2π))) × e^(−(x − μ)² / (2σ²))

The e^(…) part is the **bell height**: 1 at the centre, shrinking fast as you move away. With σ = 6, the exponent is (x − μ)² / 72. For example, a person 12 cm from the centre gets e^(−144/72) = e^(−2) = 0.135 of the peak.

In this first round both bells have the same width and the same share, so the front factor and the 50/50 shares cancel when we compare A with B. The bell heights alone decide.

## Step 2 — E-step: share out each person

For each height, compare the bell heights and turn them into percentages:
**share for A = A's height ÷ (A's height + B's height)**.

| Height x | (x − 160)² | A bell height | (x − 180)² | B bell height | Share A | Share B |
|---|---|---|---|---|---|---|
| 156 | 16 | 0.8007 | 576 | 0.0003 | 1.000 | 0.000 |
| 160 | 0 | 1.0000 | 400 | 0.0039 | 0.996 | 0.004 |
| 163 | 9 | 0.8825 | 289 | 0.0181 | 0.980 | 0.020 |
| 166 | 36 | 0.6065 | 196 | 0.0657 | 0.902 | 0.098 |
| 172 | 144 | 0.1353 | 64 | 0.4111 | **0.248** | **0.752** |
| 176 | 256 | 0.0286 | 16 | 0.8007 | 0.034 | 0.966 |
| 179 | 361 | 0.0066 | 1 | 0.9862 | 0.007 | 0.993 |
| 184 | 576 | 0.0003 | 16 | 0.8007 | 0.000 | 1.000 |

Most people are clear-cut. The 172 cm person sits in the overlap: about one quarter A and three quarters B. The 166 cm person is 90% A.

## Step 3 — M-step: redraw each bell using the shares as weights

**Shares of the crowd.** Add up each column of shares:

- A's total = 1.000 + 0.996 + 0.980 + 0.902 + 0.248 + 0.034 + 0.007 + 0.000 = **4.167 people**
- B's total = **3.833 people**

So the new shares are π_A = 4.167 / 8 = **0.521** and π_B = **0.479**.

**Centres (weighted averages).** Multiply each height by its share, add, and divide by the group's total:

| Height | share A × height | share B × height | share A × (x − μ_A)² | share B × (x − μ_B)² |
|---|---|---|---|---|
| 156 | 155.93 | 0.07 | 35.07 | 0.20 |
| 160 | 159.38 | 0.62 | 3.69 | 1.21 |
| 163 | 159.73 | 3.27 | 1.14 | 4.36 |
| 166 | 149.77 | 16.23 | 14.99 | 13.47 |
| 172 | 42.60 | 129.40 | 25.15 | 24.76 |
| 176 | 6.06 | 169.94 | 6.83 | 2.91 |
| 179 | 1.20 | 177.80 | 1.95 | 1.58 |
| 184 | 0.08 | 183.92 | 0.20 | 39.21 |
| **Sum** | **674.75** | **681.25** | **89.02** | **87.70** |

- μ_A = 674.75 / 4.167 = **161.92**, and μ_B = 681.25 / 3.833 = **177.74**. Both centres moved toward the data they now "own".

**Widths (weighted spread).** The last two columns use the *new* centres:

- σ_A² = 89.02 / 4.167 = 21.36, so σ_A = **4.62**
- σ_B² = 87.70 / 3.833 = 22.88, so σ_B = **4.78**

Both bells got narrower: the starting width of 6 was too generous.

## Step 4 — Did the fit improve?

The **score** is how likely the whole list is under the model. Each person gets the mixture's fit π_A·f_A(x) + π_B·f_B(x); multiply all eight together. The product is tiny (2.6 × 10⁻¹³ for the starting guess), so we add natural logarithms instead.

| Round | μ_A | μ_B | σ_A | σ_B | π_A | Log-score |
|---|---|---|---|---|---|---|
| 0 (guess) | 160.00 | 180.00 | 6.00 | 6.00 | 0.500 | −28.971 |
| 1 | 161.92 | 177.74 | 4.62 | 4.78 | 0.521 | −28.010 |
| 2 | 161.68 | 177.80 | 4.29 | 4.58 | 0.515 | −27.957 |
| 3 | 161.53 | 177.76 | 4.11 | 4.54 | 0.509 | −27.938 |
| 4 | 161.44 | 177.71 | 4.00 | 4.55 | 0.505 | −27.931 |
| 5 | 161.38 | 177.67 | 3.93 | 4.57 | 0.501 | −27.928 |
| final | **161.30** | **177.58** | **3.85** | **4.64** | **0.496** | **−27.926** |

The score rises every round, in big steps first and then tiny ones. From round 2 on, the widths differ, so the front factor 1/(σ√(2π)) and the shares no longer cancel and must be included in the E-step.

**Final answer.** A shorter group centred at 161.3 cm and a taller group centred at 177.6 cm, about half the crowd each. The 172 cm person is now **95% B** (up from 75%), and 166 cm is 93% A. Where the two weighted bells cross, at about **168.9 cm**, is where a "best single guess" would switch from A to B.

For comparison, a **single** bell curve (centre 169.5, width 9.19) scores only **−29.10**. Two bells describe these heights better.

## Why it works

- **Each half-step is easy.** Knowing the shares, the best centre, width and share have simple formulas: weighted averages. Knowing the bells, the best shares come from comparing bell heights.
- **Each half-step can only help.** The E-step builds a "lower bound" on the score that touches it at the current guess. The M-step pushes that lower bound up, so the true score goes up at least as much. That is why the score column never decreases (Level 5 proves it).
- **Soft shares stop early mistakes from freezing.** The 172 cm person started 75% in B, not 100%, so A could still pull on them a little. Hard sorting (k-means) would have committed immediately.

## Where it can go wrong

- **Cheating by collapse.** Fit one bell to the seven other heights and centre bell B exactly on 184 cm with width 0.1 cm: the log-score jumps to **−26.01**, already "better" than our real answer. With width 0.001 it is −21.42, and it heads to infinity as the width shrinks. The bell becomes an infinitely tall spike on one person. Real software stops this by enforcing a minimum width.
- **A symmetric start goes nowhere.** Start both bells at 170 with the same width and every person splits 50/50 forever. EM settles on two identical copies of the single-bell answer (−29.10) and never separates them. Start the centres apart.
- **More bells always "win".** A third bell lifts the best score to about −27.62, though nothing suggests three groups. With only eight people, the standard penalty for extra parameters (BIC, Level 4) actually prefers **one** bell. Eight points is too few to prove there are two groups.
- **Wrong shapes.** If one group's heights were lopsided, EM would spend an extra bell imitating the lopsidedness.
- **Local hilltops.** In this example, every start we tried from two different data points ended at the same answer, but with more groups and more dimensions different starts often end at different answers.

*Note:* the widths here divide by each group's share total (4.167, 3.833), not that total minus one. That is the maximum-likelihood choice EM makes; with lots of data the difference vanishes.

# Support vector machines — Level 3: High-school student

> **Example problems:** Text classification, Handwritten digit recognition, Protein / gene classification  ·  **Type:** Supervised — maximum-margin classification & regression (kernel)  ·  **Guarantee:** Convex quadratic program → global optimum; margin-based generalization bounds; O(n²)–O(n³) training for kernel SVMs
> **Used for:** Maximum-margin classification, nonlinear via kernels; strong on small-to-medium, high-dimensional data
> **Level 3 of 6** — high-school: a worked example with real numbers, numbered steps, and why it works. See sibling files for other levels.

---

## The setup

Eight emails, each described by two counts: **money words** (*free, win, cash, prize*) and **work words** (*meeting, report, schedule*). Spam is labelled +1, real email ("ham") −1.

| Email | Money words x₁ | Work words x₂ | Label y |
|---|---|---|---|
| S1 | 2 | 1 | +1 spam |
| S2 | 4 | 1 | +1 spam |
| S3 | 4 | 2 | +1 spam |
| S4 | 6 | 2 | +1 spam |
| H1 | 0 | 2 | −1 ham |
| H2 | 0 | 4 | −1 ham |
| H3 | 0 | 6 | −1 ham |
| H4 | 4 | 5 | −1 ham |

(H4 is a busy colleague: "win the bid, free lunch at the project meeting, report due".)

**Goal:** a straight-line rule that separates spam from ham with the **widest possible safety road**.

## Step 1 — A rule is a line

Pick numbers w₁, w₂, b and compute a **score** for each email:

score = w₁·x₁ + w₂·x₂ + b. Call it spam if the score > 0 and ham if the score < 0.

The line score = 0 is the boundary. The **distance** from an email to that line is |score| / √(w₁² + w₂²) (the usual point-to-line distance formula).

## Step 2 — Measure the road for a few candidate lines

A line's **road** extends from the boundary out to the nearest email on each side. Its width is 2 × (the smallest distance from any email to the line).

| Candidate line | Separates? | Nearest email(s) | Road width |
|---|---|---|---|
| work = money + 0.5 | yes | H4 | 0.71 |
| work = 0.5·money + 1.5 | yes | H1 | 0.89 |
| work = money ("more money words than work words ⇒ spam") | yes | S1, H4 | 1.41 |
| work = 2·money | **no**: H4 lands on the spam side | — | — |

All three separating lines get the training emails right, but their roads differ a lot. A narrow road means a new email only slightly different from S1 or H4 could cross over.

## Step 3 — The widest road

The support vector machine solves for the widest road exactly (Level 4 shows how). The answer is

**score = 0.6·x₁ − 0.8·x₂ + 0.6**, i.e. the boundary is **work = 0.75·money + 0.75**.

The SVM scales w and b so that the emails at the road's edges score exactly ±1:

| Email | S1 | S2 | S3 | S4 | H1 | H2 | H3 | H4 |
|---|---|---|---|---|---|---|---|---|
| Score | **1.0** | 2.2 | 1.4 | 2.6 | **−1.0** | −2.6 | −4.2 | **−1.0** |

- Every spam scores ≥ +1 and every ham ≤ −1: everything is correct, with room to spare.
- The road's edges are the lines score = +1 and score = −1. Their distance apart is 2 / √(0.6² + 0.8²) = 2 / 1 = **2.0**, wider than any candidate in Step 2.
- The emails sitting exactly on the edges are **S1, H1 and H4**. These are the **support vectors**.

**Why can't the road be wider?** H1 = (0, 2) and H4 = (4, 5) both touch the ham edge, so that edge must pass through both. The line through them has slope 3/4, so the road must run parallel to it, and its far edge stops at S1. The distance from S1 = (2, 1) to the line 3x₁ − 4x₂ + 8 = 0 is |6 − 4 + 8| / 5 = **2**. Tilting the road to make it wider would drive one of its edges into a post.

## Step 4 — Only the posts matter

The SVM also reports a weight αᵢ for every email. Here α = 0.5 for S1, 0.4 for H1, 0.1 for H4, and **0 for the other five**. The line is built from the posts alone:

(w₁, w₂) = 0.5·(2, 1) − 0.4·(0, 2) − 0.1·(4, 5) = (1 − 0 − 0.4, 0.5 − 0.8 − 0.5) = **(0.6, −0.8)**.

(Spam posts are added and ham posts subtracted, and the weights on each side balance: 0.5 = 0.4 + 0.1.) Delete S2, S3, S4, H2 or H3 and retrain: the line doesn't move.

## Step 5 — Classify new emails

| New email (money, work) | Score | Verdict |
|---|---|---|
| (5, 3) | 0.6·5 − 0.8·3 + 0.6 = **1.2** | spam, outside the road: confident |
| (1, 3) | **−1.2** | ham, confident |
| (3, 2) | **0.8** | spam, but *inside* the road: a close call |
| (3, 3) | **0.0** | exactly on the boundary: a coin toss |

## Step 6 — Messy data: the soft margin

Suppose email (3, 2) turns out to be real: "Free pizza if we win the client, meeting at 3." Call it H5 and add it to the training set as ham. It sits between S1 = (2, 1) and S3 = (4, 2).

- **Perfect split (hard margin):** a line still exists, 2x₁ − 4x₂ + 1 = 0, but the road collapses to width **0.45**, squeezed between S1, S3 and H5.
- **Soft margin:** let emails sit inside the road or on the wrong side, but charge a penalty of C × (how far they intrude). Large C makes mistakes expensive; small C makes them cheap.

| C | Boundary (work = …) | Road width | Training mistakes | Total intrusion |
|---|---|---|---|---|
| 10 | 0.5·money + 0.25 | 0.45 | 0 | 0 |
| 1 | 0.5·money + 1 | 1.79 | 1 (H5 called spam) | 1.5 |
| 0.1 | 0.6·money + 0.6 | 3.43 | 1 (H5 called spam) | 2.6 |

With C = 1 the SVM gives up on H5 and keeps a road four times wider. Whether that's right depends on whether H5 is a one-off oddity (then the wide road generalizes better) or the first of many "free pizza" work emails (then you want large C, or better features). In practice, C is chosen by testing several values on emails held out from training.

## Step 7 — Bending the road: the kernel trick

Now a different feature, **message length** x (in tens of words). Spam is either very short ("WIN NOW!!") or very long, while real emails are medium:

| Length x | 1 | 2 | 4 | 5 | 6 | 7 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| Label | spam | spam | ham | ham | ham | ham | spam | spam |

On a number line, no single cut point works: ham is in the middle. So give each email a second coordinate, **x²**. In the (x, x²) picture the points lie on a parabola, and a straight line *does* separate them. The SVM's widest road there has

**score = 0.2·x² − 2.2·x + 4.6**:

| x | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Score | 2.6 | **1.0** | −0.2 | **−1.0** | −1.4 | −1.4 | **−1.0** | −0.2 | **1.0** | 2.6 |

The support vectors are x = 2, 4, 7, 9 (scores exactly ±1). Back on the number line, score = 0 at **x ≈ 2.81 and x ≈ 8.19**: "spam if shorter than about 28 words or longer than about 82 words". It's a straight road in the bigger picture and **two** cut points in the original one.

**The trick.** The SVM never needs the coordinates themselves, only "dot products" between pairs of emails. For the map x → (x, x²), the dot product of email a and email b is a·b + a²·b², which you can compute straight from a and b. Formulas like that, called **kernels**, let an SVM use enormous (even infinite) lists of extra coordinates at the cost of one quick calculation per pair.

## Why it works

- **A wide road is a safety margin.** New emails resemble training emails but aren't identical. The wider the road, the bigger the wobble a new email can have before it crosses the boundary. That intuition becomes a mathematical guarantee at Level 5.
- **There's exactly one widest road.** Finding it is a "bowl-shaped" (convex) problem, so there's no getting stuck in the wrong place and no luck from the starting point (contrast with neural networks).
- **Sparse answer.** The rule depends only on the support vectors, so a few examples summarize everything the classifier needs.

## Where it can go wrong

- **Units change the answer.** Count each work word as 10 points instead of 1 (say, by mixing up units) and redo Step 3. Converted back to normal counts, the widest road becomes work = 0.5·money + 1 instead of work = 0.75·money + 0.75. The posts change to S1, S3 and H1, and email (3, 3), a coin toss before, now lands on the ham side. Fix: rescale features to comparable ranges before training.
- **Wrong C.** Too large and one mislabelled email can wreck the road (Step 6). Too small and the SVM ignores real patterns.
- **Wrong kernel.** A straight road can't handle Step 7's data, and an over-bendy kernel can wrap around every single training point and fail on new ones.
- **Scores aren't probabilities.** A score of 0.8 doesn't mean "80% spam"; you need an extra calibration step for that.
- **Slow when huge.** The kernel version compares every pair of examples: 1 million emails means 10¹² pairs.

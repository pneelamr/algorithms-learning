# Isolation Forest — Level 4: Undergraduate CS

> **Example problems:** Credit-card fraud detection, Network intrusion detection, Sensor fault detection  ·  **Type:** Unsupervised — anomaly detection (tree ensemble)  ·  **Guarantee:** No formal accuracy guarantee; score from expected path length normalized by c(ψ); O(t·ψ log ψ) training, independent of n
> **Used for:** Unsupervised anomaly detection by how quickly random splits isolate a point
> **Level 4 of 6** — undergrad: precise definitions, the c(n) normalizer and score, pseudocode, Big-O, why subsampling and the height limit help, choosing parameters, evaluation, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: an unlabeled dataset X = {x₁, …, xₙ} ⊂ ℝᵈ, a number of trees t (default 100), a subsample size ψ (default 256) and a height limit l = ⌈log₂ ψ⌉.

Output: a scoring function s(x) ∈ (0, 1] for any point x, in the training set or new. Higher means more anomalous. A threshold or a top-k rule turns scores into flags.

**Isolation tree (iTree).** A proper binary tree, where every internal node has exactly two children.

- An **internal node** stores a test x_q < p, with q a uniformly random feature and p uniform on [min, max] of feature q among the node's points.
- An **external node** stores the number of training points m that reached it. A node becomes external when m ≤ 1, when all its points are identical, or when the depth reaches l.

**Path length.** h(x) = e + c(m), where e is the number of edges from the root to the external node x lands in, and c(m) estimates the depth of the subtree that was never grown.

**Normalizer.** c(n) = 2H(n − 1) − 2(n − 1)/n for n > 2, c(2) = 1, c(n) = 0 for n ≤ 1. Here H(i) is the i-th harmonic number, approximated by ln i + 0.5772 (Euler's constant). c(n) is the average path length of an unsuccessful search in a binary search tree built from n − 1 random keys (Level 5 derives it). It is the yardstick for "typical depth among n points". Values: c(4) = 1.85, c(8) = 3.30, c(256) = 10.24.

**Anomaly score** (Liu, Ting & Zhou 2008):

s(x, ψ) = 2^{−E[h(x)] / c(ψ)},

where E[h(x)] is the average of h(x) over the t trees.

- E[h] → 0 gives s → 1 (isolated at once).
- E[h] = c(ψ) gives s = 0.5 (typical).
- E[h] → ψ − 1 gives s → 0 (deep inside the data).

The paper's reading: if every point scores ≈ 0.5, the sample has no distinct anomalies.

## Pseudocode

```
iForest(X, t, ψ):
    l ← ⌈log₂ ψ⌉
    forest ← []
    for i in 1..t:
        X' ← ψ points sampled from X without replacement
        forest.append(iTree(X', 0, l))
    return forest

iTree(X', e, l):                      # e = current depth
    if e ≥ l or |X'| ≤ 1 or all points in X' identical:
        return External(size = |X'|)
    q ← uniformly random feature among those not constant on X'
    p ← Uniform(min_{x∈X'} x_q, max_{x∈X'} x_q)
    return Internal(q, p,
                    left  = iTree({x ∈ X' : x_q < p}, e + 1, l),
                    right = iTree({x ∈ X' : x_q ≥ p}, e + 1, l))

PathLength(x, T, e = 0):
    if T is External:
        return e + c(T.size)          # credit for the unbuilt subtree
    if x_{T.q} < T.p: return PathLength(x, T.left,  e + 1)
    else:             return PathLength(x, T.right, e + 1)

Score(x, forest, ψ):
    Eh ← mean over T in forest of PathLength(x, T)
    return 2^(−Eh / c(ψ))
```

## Why it works (correctness intuition)

- **Cuts find gaps.** A uniform cut on [min, max] lands in a particular gap with probability (gap width)/(range). A point sitting behind a wide gap is cut off early with high probability, and that event repeats at every level. A point inside a dense region only loses a few neighbors per cut. **Anomalies are "few and different"**: few, so they don't fill in the gaps around themselves, and different, so the gaps are wide.
- **Averaging and normalizing.** Each tree's path length is a noisy, bounded random variable. The forest average converges to E[h(x)] as t grows, and path lengths settle well before t = 100 in the original experiments. Dividing by c(ψ) makes scores comparable across sample sizes.
- **Subsampling helps accuracy, not only speed.** With all n points:
  - **swamping:** normal points near anomalies get isolated early and look anomalous;
  - **masking:** a dense group of anomalies is hard to isolate, as in Level 3, where four clustered frauds dropped to scores around 0.5–0.6.

  A small random sample thins out both the anomaly clusters and the clutter around them.
- **The height limit costs nothing that matters.** Anomalies have short paths, and l = ⌈log₂ ψ⌉ is about the average tree height. Beyond that depth the tree only distinguishes normal points from each other; the c(m) term stands in for that unbuilt part.
- **Termination.** Every split strictly shrinks the range of a non-constant feature in each child, and depth is capped at l, so each tree has at most ψ external nodes and is finite.

## Complexity

| Phase | Time | Space |
|---|---|---|
| Train one tree | O(ψ · l) = O(ψ log ψ) | O(ψ) nodes (≤ 2ψ − 1) |
| Train the forest | O(t ψ log ψ) | O(t ψ) |
| Score one point | O(t log ψ) | O(1) extra |
| Score all n points | O(n t log ψ) | O(n) for the scores |

Training cost **does not depend on n** (beyond drawing the samples); with ψ = 256, t = 100 the whole forest has at most about 51,000 nodes. Scoring is linear in n. Compare distance-based detectors: k-NN distance and LOF need neighbor search, which costs O(n²) naively and degrades in high dimension even with indexes.

## Choosing parameters

- **ψ = 256 and t = 100** are the paper's defaults and work well across many benchmarks. Larger ψ rarely helps and can hurt (masking and swamping); very small ψ makes scores noisy and compressed toward 0.5.
- **Threshold.** The method has no natural one. Options:
  - flag the top k by score, matched to review capacity;
  - flag s > 0.5 (scikit-learn's `contamination="auto"`);
  - set the threshold at an assumed anomaly rate (`contamination=0.001`).
- **Features matter more than parameters.** Cuts are invariant to rescaling a feature (multiply by a constant, add a constant), but not to nonlinear transforms. Taking log(amount) changes the gap proportions and therefore the scores. Encode categorical features thoughtfully, and drop irrelevant ones: random feature choice wastes cuts on noise features.

## Evaluating on fraud data

Fraud is extremely imbalanced. In the widely used European card dataset (Dal Pozzolo et al. 2015), 492 of 284,807 transactions are fraudulent (0.17%). Accuracy is meaningless there (predicting "not fraud" every time scores 99.8%). Use **precision at k** (how many of the top k flagged are fraud), **average precision / area under the precision–recall curve**, or recall at a fixed review budget. ROC AUC looks deceptively high under heavy imbalance. When labels exist, use them to *validate* the unsupervised scores; once enough labels accumulate, a supervised model (e.g. gradient boosting) usually wins, and the isolation score becomes one of its input features.

## In Python

```python
import numpy as np
from sklearn.ensemble import IsolationForest

# (amount $, hour) — the eight purchases from Level 3
X = np.array([[24, 13], [31, 18], [18, 12], [45, 19],
              [27, 15], [38, 11], [22, 17], [420, 3]])

clf = IsolationForest(n_estimators=100, max_samples="auto", random_state=0).fit(X)
s = -clf.score_samples(X)   # the paper's score s(x); T8 should be ≈ 0.756 (Level 3, Step 6), up to 100-tree noise
flags = clf.predict(X)      # −1 = anomaly, +1 = normal; with contamination="auto" this means s > 0.5
```

Notes on scikit-learn:

- `score_samples` returns the **negative** of the paper's score (lower = more abnormal). `decision_function` subtracts the threshold offset, so negative values mean anomalies.
- `max_samples="auto"` means min(256, n), and the height limit is ⌈log₂ max_samples⌉. With n = 8, every tree is grown on all eight points with depth limit 3, which is exactly Level 3's Step 6.
- Version history (scikit-learn API notes and release notes): `IsolationForest` was added in 0.18 (September 2016); `warm_start`, for adding trees to an existing forest, in 0.21 (May 2019); the default `contamination` changed from 0.1 to `"auto"` in 0.22 (December 2019).

## Control flow

```mermaid
flowchart TD
    A["Unlabeled data X: n points × d features"] --> B["Repeat t times: sample ψ points without replacement"]
    B --> C["Grow iTree: random feature q, random cut p in [min, max]"]
    C --> D{"Depth = l, or ≤ 1 point, or all identical?"}
    D -- no --> E["Split into x_q < p and x_q ≥ p"]
    E --> C
    D -- yes --> F["External node: store size m"]
    F --> G["Forest of t trees"]
    G --> H["For each point x: path length e + c(m) in every tree"]
    H --> I["Average: E[h(x)]"]
    I --> J["Score s = 2^(−E[h]/c(ψ))"]
    J --> K{"s above threshold or in top k?"}
    K -- yes --> L["Flag for review"]
    K -- no --> M["Treat as normal"]
```

## Where it sits

- **Decision trees (CART)** and **Random forest** (earlier in this list) supply the machinery: recursive axis-aligned splits and averaging over randomized trees. Isolation Forest drops the labels and the split criterion entirely: its splits are purely random, and the *depth* is the output.
- **k-nearest neighbors** gives the classic distance-based anomaly score (distance to the k-th neighbor). LOF refines it for regions of different density. Both are slower, but better at *local* anomalies next to dense clusters.
- **DBSCAN** labels low-density points as noise as a by-product of clustering; **EM for Gaussian mixture models** gives a likelihood-based score; **PCA** gives a reconstruction-error score; **one-class SVMs** learn a boundary around normal data.
- **Gradient boosting** takes over when fraud labels are available, often with the isolation score as an extra feature.

## One-line summary

Isolation Forest builds t random trees on small subsamples, splitting on random features at random thresholds up to depth ⌈log₂ ψ⌉, and scores each point by how short its average path is relative to c(ψ): s = 2^{−E[h]/c(ψ)}. It trains in O(tψ log ψ) independent of n, scores in O(n t log ψ), and flags points that are few and different, with no distances and no labels.

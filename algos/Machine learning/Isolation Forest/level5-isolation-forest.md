# Isolation Forest — Level 5: Graduate

> **Example problems:** Credit-card fraud detection, Network intrusion detection, Sensor fault detection  ·  **Type:** Unsupervised — anomaly detection (tree ensemble)  ·  **Guarantee:** No formal accuracy guarantee; score from expected path length normalized by c(ψ); O(t·ψ log ψ) training, independent of n
> **Used for:** Unsupervised anomaly detection by how quickly random splits isolate a point
> **Level 5 of 6** — graduate: deriving c(n), an exact 1D path-length identity, depth bounds in d dimensions, Monte Carlo error, subsampling, edge cases, implementation. See sibling files for other levels.

---

## 1. Setup and notation

Data X = {x₁, …, xₙ} ⊂ ℝᵈ. An **iTree** on a sample S (|S| = m) is generated recursively:

- **Stop** if m ≤ 1, or the depth has reached l = ⌈log₂ ψ⌉, or every feature is constant on S.
- **Otherwise** draw q uniformly from the features that are non-constant on S, draw p ~ U[min_S x_q, max_S x_q], and recurse on S_< = {x ∈ S : x_q < p} and S_≥.

For any query point x, let e(x) be the depth of the leaf x reaches and m(x) that leaf's training count. The path length is h(x) = e(x) + c(m(x)).

The forest consists of t i.i.d. trees, each grown on an independent subsample of size ψ drawn without replacement. The quantity it estimates is

h̄_ψ(x) = E_{S,T}[h(x)]  (expectation over the subsample *and* the cuts),  s(x) = 2^{−h̄_ψ(x)/c(ψ)}.

The forest reports the plug-in estimate 2^{−ĥ/c(ψ)} with ĥ = (1/t) Σᵢ hᵢ(x).

All the "exact" numbers below come from exhaustive recursion over every node a random tree can reach, in pure Python, cross-checked by simulation. They use the eight purchases of Level 3.

## 2. The normalizer c(n) is a random-BST quantity

Take the **rank-uniform random tree** on n leaves: split n into (k, n − k) with k uniform on {1, …, n − 1}, then recurse. This is the shape of a random binary search tree built from n − 1 keys, with the n leaves as its external nodes.

**Claim.** The expected depth of a uniformly chosen leaf is c(n) = 2H_{n−1} − 2(n − 1)/n = 2(H_n − 1).

*Proof (recurrence).* Let D(n) be the expected sum of leaf depths. The root split adds one edge to every leaf, so D(n) = n + (2/(n−1)) Σ_{k<n} D(k), with D(1) = 0. Multiply by n − 1, subtract the same identity at n − 1, and divide by n(n − 1). With a(n) = D(n)/n this gives a(n) = a(n − 1) + 2/n, so a(n) = 2(H_n − 1). ∎

*Proof (ancestors), which also gives per-leaf depths.* Number the n − 1 gaps between adjacent leaves. A gap g is an ancestor of leaf r exactly when g is the **first** gap split among the gaps lying between r and g (inclusive). Under rank-uniform splitting, each gap in that window is equally likely to go first. So:

- E[depth of leaf r] = H_{r−1} + H_{n−r};
- averaging over r gives (2/n) Σ_{j<n} H_j = c(n).

**The ln approximation.** Liu, Ting & Zhou write H(i) ≈ ln i + γ (γ = 0.5772). That underestimates c at small n:

| n | 2 | 4 | 8 | 256 |
|---|---|---|---|---|
| c(n), ln approximation | 0.15 → set to 1 | 1.852 | 3.296 | 10.245 |
| c(n), exact harmonics | 1 | 2.167 | 3.436 | 10.249 |

That gap is why implementations special-case c(2) = 1. The approximation is harmless at ψ = 256 but noticeable at ψ ≤ 8, where it enters both the leaf correction c(m) and the normalizer c(ψ).

## 3. An exact identity in one dimension

**Proposition (d = 1, no height limit).** Let the training points be y₁ < … < y_m, and let x be one of them. Then

E[e(x)] = Σ_{gaps g right of x} |g| / (right end of g − x) + Σ_{gaps g left of x} |g| / (x − left end of g).

*Proof.* Fix a gap g to the right of x, with right endpoint y. x and y share every node until the first cut that lands in [x, y]. Every node holding both has range ⊇ [x, y], and a uniform cut conditioned to land inside a sub-interval is uniform on it. So that first cut is uniform on [x, y].

- If it lands in g, g splits a node on x's path, so g is an ancestor of x.
- If it lands in a nearer gap, x is separated from g's left endpoint, and no later node on x's path contains g.

So P(g is an ancestor) = |g|/(y − x). The depth e(x) is the number of ancestor gaps; take expectations. Gaps on the left are symmetric. ∎

(This holds for **training** points only. A new point follows one neighbour's path, and the formula does not apply to it; the exhaustive check confirms both statements.)

**Consequences.**

- **Equal spacing:** the k-th gap away from x contributes exactly 1/k, so E[e] = H_{r−1} + H_{m−r}. This is the rank-uniform tree of §2.
- **I.i.d. uniform data:** the internal spacings are exchangeable, so the k-th gap's share of the k spacings out to it has expectation 1/k. Averaged over data *and* cuts, the depth is again H_{r−1} + H_{m−r}, and its mean over points is c(m). **c(ψ) is the exact mean depth under a uniform null.** That is the cleanest justification for using it as the normalizer.
- **Level 3 check (amount only).** T8 = $420 has gaps 375, 7, 7, 4, 3, 2, 4 below it, whose far ends lie at distances 375, 382, 389, 393, 396, 398, 402. So E[e] = 1 + 0.018 + 0.018 + 0.010 + 0.008 + 0.005 + 0.010 = **1.069**, which matches the exhaustive recursion.
- **The 0.5 threshold is uncalibrated.** Under the uniform null, an endpoint has E[e] = H_{m−1} ≈ c(m)/2, so its score tends to 2^{−1/2} ≈ 0.707 **with no anomaly present**. Exactly, for 256 equally spaced points:

  | | Endpoint score | Median score | Points with s > 0.5 |
  |---|---|---|---|
  | Full-height trees | 0.661 | 0.480 | 82 of 256 |
  | Height cap l = 8 | 0.660 | 0.483 | 96 of 256 |

  scikit-learn's `contamination="auto"` flags s > 0.5, so here it would flag about a third of perfectly uniform data. Treat 0.5 as a reference point, not a test.

## 4. Depth bounds in d dimensions

There is no closed form once feature choice couples the coordinates, but extreme points admit a clean bound.

For a point x that is the unique maximum (or minimum) of feature q on the sample, define ρ_q(x) = (outward gap between x and its nearest neighbour in q) / (range of q). Set ρ_q = 0 where x is not extreme.

**Proposition (no height limit).** E[e(x)] ≤ d / Σ_q ρ_q(x).

*Proof.* Look at any node that still contains x and other points:

- x stays extreme in every feature where it was extreme, because subsets preserve extremeness.
- Its outward gap can only grow and the node's range can only shrink, so each ρ_q only increases.
- A feature with ρ_q > 0 can't become constant while x shares the node.

So each cut isolates x with probability at least (1/d) Σ_q ρ_q. Hence e(x) is stochastically dominated by a geometric random variable with that success probability. ∎

**Check.** For T8, ρ_amount = 375/402 and ρ_hour = 8/16, so the bound is 2/1.433 = **1.396**, against the exact **1.332**.

**Corollary: irrelevant features dilute the score.** A feature on which x is ordinary has ρ = 0 but still takes its 1/d share of cuts. Exact scores after appending k uniform-noise features (values 0–100, fixed seed) to the Level 3 data:

| Noise features k | 0 | 2 | 4 | 16 |
|---|---|---|---|---|
| s(T8) | 0.756 | 0.678 | 0.605 | 0.507 |
| T8's rank | 1 | 1 | 1 | **2** (an ordinary purchase scores 0.533) |

**Interior points.** If x lies strictly inside the sample's range in every coordinate, no single cut can isolate it, so e(x) ≥ 2. Worse, a point in a **hole**, such as the centre of a ring of data, sits inside every axis projection. Its box has to be carved out cut by cut, so it looks normal however far it is from every data point. This is iForest's structural blind spot.

## 5. Design paradigm

- **A Monte Carlo estimator built from randomized recursive partitioning.** iForest belongs to the same family as random BSTs and the analysis of randomized quicksort (where c(n) comes from), random projection trees, and the Mondrian process (Roy & Teh 2008). The Mondrian process picks the split dimension in proportion to its range; Robust Random Cut Forest adopts that rule (Level 6).
- **"Isolate, don't profile."** iForest uses no density, no distance and no model of the normal data. Two invariances follow:
  - h̄ is invariant to any per-feature affine map x_q ↦ a x_q + b with a ≠ 0, and to permuting the features, because cuts are uniform on each feature's range.
  - It is **not** invariant to rotations or to nonlinear monotone maps such as a log transform.
- **Isolation as mass.** Each cut through a dense region removes roughly a fair share of points, so depth grows like the log of the local count. A cut in a sparse region removes a large share at once. Ting and colleagues formalize this as estimating *mass* rather than density (Level 6).

## 6. Two sources of randomness: Monte Carlo error

ĥ averages t i.i.d. draws of h, and 0 ≤ h ≤ l + c(ψ), which is 18.24 at ψ = 256.

**Hoeffding** gives |ĥ − h̄| ≤ ε with probability ≥ 1 − δ once t ≥ (l + c(ψ))² ln(2/δ)/(2ε²). For ε = 0.5 and δ = 0.05 that means about **2,456 trees**, which is very loose.

**Actual per-tree spreads are small.** On the Level 3 data (ψ = 8, l = 3, from 200,000 simulated trees):

| Purchase | sd(h) | SE with t = 100 | Score ± 2 SE |
|---|---|---|---|
| T8 | 0.57 | 0.057 | 0.756 ± 0.018 |
| T5 | 0.73 | 0.073 | 0.409 ± 0.013 |
| T4 | 0.95 | 0.095 | 0.526 ± 0.021 |

So whether the edge purchase T4 crosses 0.5 is decided by Monte Carlo noise. The delta method gives SE(s) ≈ s · ln 2 · SE(ĥ)/c(ψ). The plug-in estimate is biased upward by Jensen's inequality, because 2^{−u} is convex; the bias is about ½ s (ln 2/c(ψ))² Var(ĥ), which is negligible at t = 100.

## 7. Subsampling: why small ψ helps

**Swamping** means normal points near anomalies get isolated early. **Masking** means a group of anomalies shelters itself. Both need several anomalies in the *same* tree's sample. With an anomaly rate ε, the number of anomalies in a subsample is hypergeometric, ≈ Binomial(ψ, ε).

- **Card data** (ε = 492/284,807 = 0.17%) at ψ = 256: the expected count is 0.44. 64% of subsamples contain no fraud, 29% exactly one, and 7% two or more. Masking needs frauds that are both frequent and tightly clustered.
- **Level 3's masking example** (4 frauds among 11 purchases):
  - ψ = 11 puts all four frauds in every tree.
  - ψ = 4 puts 0, 1, 2, 3 or 4 of them in a tree with probability 0.106, 0.424, 0.382, 0.085 and 0.003 (expected 1.45). The frauds return to the top four, scoring 0.51–0.53 against ≤ 0.48 for ordinary purchases.

The cost of small ψ: trees are shallower (l = ⌈log₂ ψ⌉) and scores are compressed toward 0.5. Liu et al. found ψ = 2⁸ = 256 generally enough across their benchmarks, which is why 256 is the default.

## 8. Edge cases

- **Saturation outside the training range.** Every cut lies inside the training range, so a new point beyond the maximum of a feature always takes the outer branch. Exactly: (420, 3), (421, 3), (10000, 3) and (10000, −50) all score **0.756**. "How far out" is invisible beyond the sample's bounding box. (A point like (421, 4) is beyond the range in amount only, so it scores differently: 0.742.)
- **Duplicates.** Identical points can't be split. They end in a leaf of size m and get c(m) added, so they look very normal. Masses of $0 authorizations sink, and a duplicated anomaly masks itself.
- **Categorical and heavy-tailed features.** Only the gap a cut lands in matters, so integer-coding a category imposes an arbitrary order and arbitrary gap widths. A log transform of `amount` changes which points get isolated; choose the scale on which "different" is meaningful.
- **Local anomalies.** A point just off a dense cluster, but inside the range of a sparse one, is LOF's home ground, not iForest's. (Irrelevant features and holes: §4.)
- **Axis-parallel artefacts.** Score contours are axis-aligned bands. With two blobs, the "ghost" regions where their projections cross score as normal (Hariri et al.).
- **Small n and drift.** If n < 256, then ψ = n and subsampling has no effect. A fitted forest is static, so retrain on windows or go streaming (Level 6). Evaluate on later time windows, because shuffled cross-validation leaks under drift.

## 9. Optimizations and complexity derivation

**Optimizations.**

- Flatten trees into arrays and precompute each leaf's value e + c(m), so scoring is a tight loop.
- Partition an index array in place, quicksort-style, with no copies.
- Build and score trees in parallel, and score in row chunks to bound memory.
- Refresh a deployed forest by replacing its oldest trees with trees grown on recent windows. scikit-learn's `warm_start` adds trees to a fitted forest.

**Complexity.**

- **Build one tree.** Nodes at one depth hold disjoint points, so each level costs O(ψ), and there are at most l = ⌈log₂ ψ⌉ levels: **O(ψ log ψ)**. The worst case is O(ψ d log ψ), when finding a non-constant feature needs many scans.
- **Memory.** At most 2ψ − 1 nodes per tree, so **O(tψ)** for the forest, independent of n and d.
- **Scoring.** **O(n t log ψ)**, against O(n² d) for naive k-NN distance or LOF.

## 10. How the results connect

```mermaid
flowchart LR
    A["Rank-uniform random tree on n leaves"] --> B["c(n) = 2(H(n) − 1): mean leaf depth"]
    C["1D gap identity: E[e(x)] = sum of width(g) / distance to far end of g"] --> D["Equal spacing or uniform data: E[e] = H(r−1) + H(n−r)"]
    D --> B
    B --> E["Score s = 2^(−E[h]/c(ψ)), where s = 0.5 means average under the uniform null"]
    D --> F["Endpoints score → 0.707: the 0.5 cut-off is uncalibrated"]
    G["d-dim bound: E[e(x)] ≤ d / sum of ρq(x)"] --> H["Few and different ⇒ short paths; noise features dilute"]
    H --> E
```

## 11. Annotated pseudocode

```
BuildForest(X ∈ ℝⁿˣᵈ, t, ψ):
    l ← ⌈log₂ ψ⌉
    for i in 1..t:                                # independent → parallel
        I ← PartialFisherYates(n, ψ)              # ψ distinct row indices, O(ψ)
        T_i ← empty arrays feat[], thr[], left[], right[], leafval[]
        Grow(T_i, I, depth = 0)
    return T_1..T_t

Grow(T, I, e):                                    # I = slice of the index array
    m ← |I|
    if m ≤ 1 or e = l:
        return T.addLeaf(e + c(m))                # store the final path length now
    for q in random permutation of 1..d:          # first non-constant feature in a random
        lo, hi ← min, max of X[I, q]              #   order = uniform among non-constant ones
        if lo < hi: break                         # O(m) per feature tried
    if lo = hi: return T.addLeaf(e + c(m))        # every feature constant: duplicates
    p ← Uniform(lo, hi)
    k ← PartitionInPlace(I, X[·, q] < p)          # quicksort-style swaps, no copying
    v ← T.addInternal(q, p)
    T.left[v]  ← Grow(T, I[0..k), e + 1)
    T.right[v] ← Grow(T, I[k..m), e + 1)
    return v

Score(x, T_1..T_t, ψ):
    acc ← 0
    for T in T_1..T_t:                            # O(l) per tree
        v ← root
        while v is internal:
            v ← T.left[v] if x[T.feat[v]] < T.thr[v] else T.right[v]
        acc ← acc + T.leafval[v]                  # e + c(m), precomputed at build time
    return 2^(−(acc / t) / c(ψ))

ExpectedDepth1D(x, y_1 < … < y_m):                # exact E[e(x)] for a training point x (§3)
    total ← 0
    for j in 1..m−1:                              # gap (y_j, y_{j+1})
        w ← y_{j+1} − y_j
        if y_{j+1} ≤ x: total ← total + w / (x − y_j)
        if y_j ≥ x:     total ← total + w / (y_{j+1} − x)
    return total                                  # O(m); equals H(r−1) + H(m−r) for equal spacing
```

## 12. Synthesis

iForest estimates one number per point: the expected isolation depth under random axis-aligned partitioning of a small subsample, compared with c(ψ), the exact mean depth under a uniform null. The theory that exists is clean but narrow: an exact 1D identity, geometric bounds for extreme points, Monte Carlo error control, and a counting argument for why subsampling reduces masking. Nothing guarantees that the score ranks points by density or by any population notion of outlyingness. Its blind spots are structural: holes, saturation beyond the training range, dilution by irrelevant features, and an uncalibrated 0.5 threshold. The variants in Level 6 each attack one of these.

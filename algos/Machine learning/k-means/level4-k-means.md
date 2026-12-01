# k-means — Level 4: Undergraduate CS

> **Example problems:** Customer segmentation, Image color quantization, Document clustering  ·  **Type:** Unsupervised — clustering  ·  **Guarantee:** Lloyd iterations never increase the objective and terminate, but reach a local optimum only; k-means++ seeding is O(log k)-competitive in expectation
> **Used for:** Partitioning unlabeled data into k compact groups around centroids
> **Level 4 of 6** — undergrad: precise objective, Lloyd's algorithm and k-means++ in pseudocode, Big-O, termination proof, choosing k, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: points x₁, …, xₙ ∈ ℝᵈ and an integer k ≥ 1.

Output: a partition of the points into clusters C₁, …, C_k with centres μ₁, …, μ_k ∈ ℝᵈ that minimizes the **within-cluster sum of squares** (WCSS, "inertia", SSE):

  **W(C, μ) = Σⱼ Σ_{xᵢ ∈ Cⱼ} ‖xᵢ − μⱼ‖².**

Two facts make the problem easy to state and hard to solve:

- **Given the clusters**, the best centres are the means: μⱼ = (1/|Cⱼ|) Σ_{x∈Cⱼ} x.
- **Given the centres**, the best clusters assign every point to its nearest centre. The clusters are then the cells of the centres' **Voronoi diagram**, so they are convex and separated by hyperplanes halfway between centres.

Finding the global minimum is **NP-hard**: already for k = 2 in general dimension (Aloise, Deshpande, Hansen & Popat 2009; Dasgupta 2008), and in the plane when k is part of the input (Mahajan, Nimbhorkar & Varadarajan 2009). So in practice we use a heuristic.

## Lloyd's algorithm (the "k-means algorithm")

Alternate between the two easy subproblems (Lloyd, 1957 Bell Labs memo, published 1982; Forgy 1965; the name "k-means" is MacQueen's, 1967):

```
KMEANS(X ∈ ℝⁿˣᵈ, k, max_iter, tol):
    μ₁..μ_k ← SEED(X, k)                         # random points, or k-means++ (below)
    repeat for t = 1 .. max_iter:
        # Assignment step: O(nkd)
        for i ← 1 to n:
            cᵢ ← argmin_j ‖xᵢ − μⱼ‖²              # ties: lowest j
        # Update step: O(nd)
        for j ← 1 to k:
            Cⱼ ← {i : cᵢ = j}
            if Cⱼ = ∅: re-seed μⱼ (e.g. at the point farthest from its centre)
            else:      μⱼ ← mean of {xᵢ : i ∈ Cⱼ}
        if no cᵢ changed (or centres moved less than tol): break
    return c, μ, W = Σᵢ ‖xᵢ − μ_{cᵢ}‖²

KMEANS++ SEED(X, k):                              # Arthur & Vassilvitskii 2007
    μ₁ ← a data point chosen uniformly at random
    for j ← 2 to k:
        D(x) ← min over chosen centres μ of ‖x − μ‖²   (update incrementally: O(nd) per new centre)
        μⱼ ← a data point chosen with probability D(x) / Σ_y D(y)
    return μ₁..μ_k
```

**Restarts.** Run the whole thing R times from different seeds and keep the run with the smallest W.

## Why it terminates (correctness intuition)

1. **The assignment step can't increase W.** Each point switches only to a centre at least as close.
2. **The update step can't increase W.** For a fixed set S, Σ_{x∈S} ‖x − c‖² = Σ_{x∈S} ‖x − μ_S‖² + |S|·‖μ_S − c‖². The second term is ≥ 0 and is zero exactly when c = μ_S, so the mean is the unique best centre.
3. **Finitely many states.** There are at most kⁿ assignments. W never increases, and with a consistent tie rule an assignment can't repeat once W has strictly decreased. So Lloyd's algorithm stops after finitely many iterations.

**What it stops at.** A fixed point where every point is nearest its own centre and every centre is its cluster's mean. This is a *local* optimum (strictly, a stationary point). It can be arbitrarily worse than the global optimum: in Level 3 a bad start stopped at W = 84 against an optimum of 12.

**Check against Level 3.** The final centres (2, 2), (9, 3) and (3, 9) give W = 12. The total sum of squares around the overall mean (4.67, 4.67) is 184, and the **between-cluster** part Σⱼ |Cⱼ|·‖μⱼ − x̄‖² = 42.67 + 64.67 + 64.67 = 172. So 184 = 12 + 172, and the clustering "explains" 172/184 = 93.5% of the scatter.

## Complexity

| Step | Time | Space |
|---|---|---|
| k-means++ seeding | O(nkd) | O(n) for D(x) |
| One Lloyd iteration | O(nkd) assign + O(nd) update | O(nd + kd + n) |
| Full run, I iterations, R restarts | O(R · I · nkd) | same |
| Worst-case iterations | 2^Ω(n), even in the plane (Vattani 2011) | |
| Typical iterations | tens; usually stopped by `max_iter` or `tol` | |

The exponential worst case is a pathological construction. Under small random perturbations of the input, the expected number of iterations is polynomial (smoothed analysis; Arthur, Manthey & Röglin 2011). The cost per iteration is dominated by the n × k distance computations, which can be batched as a matrix multiply: ‖x − μ‖² = ‖x‖² − 2xᵀμ + ‖μ‖².

## Guarantees

- **Monotone and terminating**, as shown above. **Not globally optimal**: the result depends on the seeds.
- **k-means++.** The seeding alone (before any Lloyd step) satisfies E[W] ≤ 8(ln k + 2) · OPT (Arthur & Vassilvitskii 2007). That's an O(log k) approximation in expectation, and Lloyd iterations afterwards only lower W further.
- **Implicit model.** k-means works best when clusters are roughly spherical, of similar size and of similar spread. It is the zero-variance limit of a Gaussian mixture with shared spherical covariance σ²I (Level 5).
- **Scale dependence.** W uses Euclidean distance, so rescaling a feature changes the answer. Standardize features with different units.

## Choosing k

- **Elbow.** Plot the best W against k and look for the bend. Level 3: 184, 87, **12**, 9, 6 for k = 1 … 5, a sharp elbow at k = 3. W always decreases with k (to 0 at k = n), so the minimum W is useless as a criterion.
- **Silhouette.** For each point, s = (b − a)/max(a, b), where a is the mean distance to its own cluster and b the mean distance to the nearest other cluster. Average s over all points and pick the k that maximizes it. Level 3's best partitions score 0.476, **0.716**, 0.546 and 0.388 for k = 2, 3, 4, 5, so it also picks k = 3.
- **Gap statistic** (Tibshirani, Walther & Hastie 2001): compare log W against its expected value under a no-cluster reference distribution.
- **Domain needs.** In colour quantization, k is the palette size you can afford (16, 64, 256). In customer segmentation, it's the number of campaigns marketing can actually run.

## In Python

```python
import numpy as np
from sklearn.cluster import KMeans

X = np.array([[1, 2], [3, 1], [2, 3], [8, 3], [10, 2], [9, 4], [2, 9], [4, 8], [3, 10]])
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)   # k-means++ seeding, 10 restarts
print(km.cluster_centers_)   # (2,2), (9,3), (3,9) in some order
print(km.inertia_)           # 12.0 = W
print(km.labels_)            # cluster index per customer
```

In the scikit-learn 1.9 documentation, `KMeans` defaults to `init='k-means++'`, `n_init='auto'` and `algorithm='lloyd'`. The `'auto'` option was added in 1.2 and became the default in 1.4; with k-means++ seeding it means a single run, so pass `n_init` explicitly if you want restarts. Version 1.1 renamed `algorithm="full"` to `"lloyd"`; the other option, `"elkan"` (added in 0.18), uses the triangle inequality to skip distance computations. `MiniBatchKMeans` updates centres from small random batches; its default `batch_size` changed from 100 to 1024 in 1.0.

## Control flow

```mermaid
flowchart TD
    A["Data X (n × d), choose k"] --> B{"Features in different units?"}
    B -- yes --> C["Standardize each feature"]
    B -- no --> D["Seed k centres: random points or k-means++"]
    C --> D
    D --> E["Assign: each point to its nearest centre"]
    E --> F{"Any assignment changed?"}
    F -- no --> J["Converged: local optimum; record W"]
    F -- yes --> G["Update: each centre = mean of its points (re-seed empty clusters)"]
    G --> H{"max_iter reached?"}
    H -- no --> E
    H -- yes --> J
    J --> K{"More restarts left?"}
    K -- yes --> D
    K -- no --> L["Return the run with the smallest W"]
```

## Where it sits

- **In this registry's machine learning list**, k-means is the canonical unsupervised clustering method. Its assignment step is a 1-nearest-neighbor query against the centres; compare **k-nearest neighbors**, which is supervised and where k counts neighbors, not clusters.
- **EM for Gaussian mixture models** generalizes it with soft assignments and per-cluster covariances; k-means is its hard-assignment, equal-spherical-variance limit.
- **Hierarchical agglomerative clustering (Ward)** greedily merges clusters by the smallest increase in the *same* objective W, and is often used to initialize or sanity-check k-means.
- **DBSCAN** handles what k-means can't: arbitrary shapes, noise points, and no need to choose k.
- **PCA**: the continuous relaxation of the k-means cluster-indicator problem is solved by principal components (Ding & He 2004), and PCA is a common preprocessing step.

## One-line summary

k-means minimizes the within-cluster sum of squares by alternating "assign each point to its nearest centre" and "move each centre to its cluster's mean". Every step lowers or keeps W, so it terminates (at O(nkd) per iteration), but only at a local optimum. k-means++ seeding gives an O(log k) approximation in expectation, and restarts plus an elbow or silhouette check for k are standard practice.

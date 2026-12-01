# Hierarchical agglomerative clustering (Ward) — Level 4: Undergraduate CS

> **Example problems:** Gene-expression / phylogenetic trees, Customer segmentation, Document taxonomy  ·  **Type:** Unsupervised — clustering (hierarchical)  ·  **Guarantee:** Deterministic greedy merges, each the smallest possible increase in within-cluster variance; hierarchy is not globally optimal; O(n²) memory, O(n² log n)+ time
> **Used for:** Building a tree (dendrogram) of nested clusters without choosing the number of clusters up front
> **Level 4 of 6** — undergrad: precise objective, the merge-cost identity with proof, Lance–Williams update, naive and nearest-neighbor-chain pseudocode, Big-O, monotonicity, cutting the tree, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: n points x₁, …, xₙ ∈ ℝᵈ (Euclidean space is essential for Ward).

Output: a **dendrogram**, a rooted binary tree with the n points as leaves and n − 1 internal nodes, each internal node recording a merge (P, Q) and a merge height h(P, Q). Cutting the tree at any level gives a flat partition into k clusters, for every k from 1 to n.

**Objective at each level.** For a partition 𝒞 = {C₁, …, C_k}, the within-cluster sum of squares is

  SSE(𝒞) = Σ_C Σ_{x∈C} ‖x − μ_C‖²,  μ_C = (1/|C|) Σ_{x∈C} x,

the same quantity k-means minimizes. **Ward's method** (Ward 1963) builds the hierarchy bottom-up: starting from n singletons (SSE = 0), it repeatedly merges the pair of clusters whose union **increases SSE the least**.

## The merge-cost identity

**Claim.** For disjoint clusters P and Q with sizes n_P, n_Q and centroids μ_P, μ_Q,

  Δ(P, Q) := SSE(P ∪ Q) − SSE(P) − SSE(Q) = (n_P n_Q / (n_P + n_Q)) · ‖μ_P − μ_Q‖².

*Proof.* Let μ be the centroid of P ∪ Q. For any set S and point m, Σ_{x∈S} ‖x − m‖² = SSE(S) + |S|·‖μ_S − m‖² (expand and use Σ(x − μ_S) = 0). Apply it to P and Q with m = μ:

  SSE(P ∪ Q) = SSE(P) + n_P‖μ_P − μ‖² + SSE(Q) + n_Q‖μ_Q − μ‖².

Since μ = (n_Pμ_P + n_Qμ_Q)/(n_P + n_Q), we get μ_P − μ = (n_Q/(n_P + n_Q))(μ_P − μ_Q) and μ_Q − μ = −(n_P/(n_P + n_Q))(μ_P − μ_Q). Substituting gives n_P n_Q² + n_Q n_P² = n_P n_Q (n_P + n_Q) over (n_P + n_Q)², which simplifies to the claim. ∎

**Consequences.**

- Ward only needs **sizes and centroids** of clusters, not the points inside them.
- After m merges, total SSE = the sum of the m merge costs. The final total equals the SSE of the whole dataset (Level 3: 0.5 + 2.5 + 2.833 + 10.167 + 33.333 = 49.333).
- The factor n_P n_Q/(n_P + n_Q), half the harmonic mean of the sizes, penalizes merging two large clusters. That is the source of Ward's preference for balanced clusters.

## The Lance–Williams update

General agglomerative clustering keeps a cluster-to-cluster dissimilarity matrix D and, after merging i and j into i ∪ j, updates the row for each other cluster k by a formula in D(k,i), D(k,j), D(i,j) only (Lance & Williams 1967). For Ward, with D = 2Δ (which equals squared Euclidean distance between singletons):

  D(k, i ∪ j) = [ (n_i + n_k)·D(k, i) + (n_j + n_k)·D(k, j) − n_k·D(i, j) ] / (n_i + n_j + n_k).

**Check against Level 3:** D(F, DE) = [2·4 + 2·5 − 1·1] / 3 = 17/3 = 5.667, and indeed 2 × 2.833 = 5.667. SciPy reports merge heights on the scale √D = √(2Δ): Level 3's heights 0.5, 2.5, 2.833, 10.167, 33.333 appear as 1.000, 2.236, 2.380, 4.509, 8.165.

## Pseudocode

```
WARD-NAIVE(x₁..xₙ):
    clusters ← {{x₁}, …, {xₙ}};  size[i] ← 1;  μ[i] ← xᵢ
    D[i][j] ← ‖xᵢ − xⱼ‖²  for all i < j             # = 2Δ for singletons      O(n²d)
    tree ← []
    repeat n − 1 times:
        (i, j) ← argmin over active pairs of D[i][j]   # O(n²) scan
        append (i, j, height = D[i][j]) to tree
        for each other active k:                       # Lance–Williams, O(n)
            D[k][i∪j] ← ((size[i]+size[k])·D[k][i] + (size[j]+size[k])·D[k][j]
                         − size[k]·D[i][j]) / (size[i]+size[j]+size[k])
        size[i∪j] ← size[i] + size[j];  deactivate i, j
    return tree

WARD-NN-CHAIN(x₁..xₙ):                                 # same tree (up to ties), O(n²)
    active ← all singletons;  chain ← empty stack
    while |active| > 1:
        if chain empty: push any active cluster
        a ← top(chain)
        b ← nearest neighbour of a among active (by D; prefer the previous chain element on ties)
        if b is the element just below a on the chain:  # a and b are reciprocal nearest neighbours
            pop a and b; merge them (record height D[a][b]); update D by Lance–Williams
        else:
            push b
    return the recorded merges, sorted by height
```

**Why NN-chain is allowed.** Ward's dissimilarity satisfies **reducibility**: if D(i, j) ≤ min(D(i, k), D(j, k)), then D(i ∪ j, k) ≥ min(D(i, k), D(j, k)). Merging a pair of *reciprocal nearest neighbours* therefore never makes any other cluster's nearest neighbour closer than it was. Every reciprocal-NN pair would eventually be merged by the global-minimum algorithm anyway, so merging such pairs in any order gives the same hierarchy (up to ties) (Benzécri 1982; Murtagh 1983).

## Complexity

| Algorithm | Time | Memory |
|---|---|---|
| Naive (rescan the matrix every round) | O(n³) | O(n²) |
| Priority queues of row minima | O(n² log n) | O(n²) |
| **Nearest-neighbour chain** (SciPy's Ward) | **O(n²)** | O(n²) |
| NN-chain on centroids (store μ and sizes, compute Δ on the fly) | O(n²d) | **O(nd)** |
| Cutting a finished tree at k or at a height | O(n) | O(n) |

SciPy's documentation states that it uses the nearest-neighbours chain algorithm, O(n²) time, for `ward` (as well as `complete`, `average`, `weighted`), with O(n²) memory for all methods, following Müllner (2011). The quadratic cost is the practical limit: n = 20,000 needs a 2 × 10⁸-entry condensed matrix (~1.6 GB of float64), and n = 10⁶ is out of reach without approximations (Level 6).

## Correctness and guarantees

- **Deterministic** given a tie-breaking rule: no random restarts.
- **Locally optimal steps:** each merge is the cheapest possible increase in SSE *given the current clusters*.
- **Monotone heights (no inversions).** Merge heights never decrease, h₁ ≤ h₂ ≤ … ≤ h_{n−1}, so the dendrogram is well-formed and every horizontal cut gives a valid partition. (Centroid and median linkage lack this property.) Ward's Lance–Williams coefficients satisfy the sufficient conditions for monotonicity.
- **Not globally optimal.** The level-k partition need not minimize SSE among all k-partitions. Level 3's 2-cluster cut has SSE 16.0 while the optimum is 13.0. Exact SSE minimization for general k is NP-hard (Level 5), so no polynomial greedy scheme can promise it.
- **Euclidean only.** The identity Δ = (n_Pn_Q/(n_P + n_Q))‖μ_P − μ_Q‖² relies on centroids and squared Euclidean distance. Feeding Ward a non-Euclidean dissimilarity (Manhattan, 1 − correlation without care) produces a tree, but it no longer minimizes any SSE.

## Choosing where to cut

- **Largest gap** in successive merge heights: cut just below the first big jump. Level 3: 10.2 → 33.3, so k = 2.
- **A fixed height threshold** (`distance_threshold` in scikit-learn, `criterion="distance"` in SciPy's `fcluster`).
- **Validation indices:** silhouette width, Calinski–Harabasz (Ward's SSE makes it natural), the gap statistic.
- **Domain knowledge:** biologists often cut where clusters map to known pathways.

## In Python

```python
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

X = [[0, 2], [2, 4], [4, 5], [6, 4], [6, 5], [8, 4]]   # genes A–F (Level 3)
Z = linkage(X, method="ward")          # (n−1) × 4 rows: [child, child, height, size]
print(Z[:, 2])                         # ≈ [1.    2.236 2.38  4.509 8.165] = √(2 × merge cost)
print(fcluster(Z, t=2, criterion="maxclust"))   # {A,B,C} vs {D,E,F}, e.g. [1 1 1 2 2 2]
# dendrogram(Z, labels=list("ABCDEF"))  # draws the tree with matplotlib
```

```python
from sklearn.cluster import AgglomerativeClustering

labels = AgglomerativeClustering(n_clusters=2).fit_predict(X)   # linkage="ward" is the default
```

In SciPy's linkage matrix, row i merges clusters `Z[i,0]` and `Z[i,1]` into a new cluster numbered n + i; indices below n are original points; `Z[i,3]` is the new cluster's size. SciPy warns that `ward` (like `centroid` and `median`) is only correctly defined for Euclidean distances, so pass raw observations rather than an arbitrary precomputed distance matrix. In scikit-learn's `AgglomerativeClustering`, `distance_threshold` arrived in 0.21 (May 2019) and `compute_distances` in 0.24 (Dec 2020). The `connectivity` argument restricts merges to neighbouring samples (e.g. adjacent pixels), which both imposes spatial structure and speeds things up.

## Control flow

```mermaid
flowchart TD
    A["n points in ℝᵈ (standardize if units differ)"] --> B["n singleton clusters: size 1, centroid = point"]
    B --> C["Dissimilarity D(i,j) = ‖xᵢ − xⱼ‖² (= 2 × Ward cost)"]
    C --> D{"More than one cluster?"}
    D -- yes --> E["Find cheapest pair (global min, or reciprocal nearest neighbours via NN-chain)"]
    E --> F["Merge, record height, new size and centroid"]
    F --> G["Update D for the new cluster (Lance–Williams)"]
    G --> D
    D -- no --> H["Dendrogram: n − 1 merges with non-decreasing heights"]
    H --> I{"How to cut?"}
    I -- "largest height gap / threshold / k" --> J["Flat clusters"]
```

## Where it sits

- **k-means** (earlier in this list): the same SSE objective, but for one fixed k, optimized by Lloyd's iterations from random seeds. A common recipe runs Ward on a sample to pick k and initial centroids, then refines with k-means, which can only lower the SSE of Ward's cut.
- **Principal component analysis**: reduces gene-expression dimensionality before clustering; running Ward on the top principal components is a common recipe that cuts both noise and the O(n²d) distance cost.
- **DBSCAN** (later in the list): finds arbitrarily shaped, density-defined clusters and labels noise, where Ward finds compact blobs.
- **EM for Gaussian mixture models**: soft clustering with elliptical clusters. Ward's merge rule is exactly model-based hierarchical agglomeration under the spherical, equal-variance Gaussian model (Fraley 1998).
- **Sibling linkages:** single (nearest pair, prone to chaining; equivalent to a minimum spanning tree), complete (farthest pair), and average (UPGMA, common for phylogenetic trees). Only Ward optimizes an explicit variance criterion.

## One-line summary

Ward's method is greedy bottom-up clustering that always merges the two clusters whose union raises the within-cluster sum of squares the least, a cost equal to (n_Pn_Q/(n_P + n_Q))‖μ_P − μ_Q‖²; it yields a monotone dendrogram in O(n²) time with the nearest-neighbour chain and O(n²) memory, but its cuts are only greedily, not globally, SSE-optimal.

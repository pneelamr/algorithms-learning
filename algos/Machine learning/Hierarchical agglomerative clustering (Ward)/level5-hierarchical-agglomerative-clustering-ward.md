# Hierarchical agglomerative clustering (Ward) — Level 5: Graduate

> **Example problems:** Gene-expression / phylogenetic trees, Customer segmentation, Document taxonomy  ·  **Type:** Unsupervised — clustering (hierarchical)  ·  **Guarantee:** Deterministic greedy merges, each the smallest possible increase in within-cluster variance; hierarchy is not globally optimal; O(n²) memory, O(n² log n)+ time
> **Used for:** Building a tree (dendrogram) of nested clusters without choosing the number of clusters up front
> **Level 5 of 6** — graduate: dendrograms as ultrametrics, the Lance–Williams family, reducibility and monotonicity proofs, NN-chain correctness, Ward1 vs Ward2, relation to k-means and Gaussian models, hardness, edge cases, optimizations. See sibling files for other levels.

---

## 1. Hierarchies, dendrograms, ultrametrics

A **hierarchy** on a finite set X is a family ℋ of subsets containing X and every singleton, such that any two members are either nested or disjoint. A **dendrogram** adds a height function h: ℋ → ℝ≥0 with h({x}) = 0 and A ⊂ B ⇒ h(A) ≤ h(B).

**Theorem (Johnson 1967; Jardine & Sibson 1971).** Monotone dendrograms on X are in bijection with **ultrametrics** on X: u(x, y) = h(smallest cluster containing both), which satisfies the strong triangle inequality u(x, z) ≤ max(u(x, y), u(y, z)). This *cophenetic* distance is how a tree is compared with the input dissimilarities, e.g. by the cophenetic correlation coefficient. On Level 3's six genes, the Pearson correlation between Euclidean distances and Ward's cophenetic heights (SciPy scale √(2Δ)) is **0.62**. That is modest, because Ward's size factor inflates late merge heights. Ward is not trying to preserve distances; average linkage usually scores higher on this measure.

## 2. Ward's criterion and the Lance–Williams family

Ward (1963) proposed agglomeration under an arbitrary objective; its variance version is the one that bears his name. With clusters represented by (n_C, μ_C), the merge cost is

  Δ(P, Q) = SSE(P ∪ Q) − SSE(P) − SSE(Q) = (n_P n_Q / (n_P + n_Q)) ‖μ_P − μ_Q‖²   (Level 4).

**Lance–Williams form.** All classical linkages update a dissimilarity D after merging i and j via

  D(k, i∪j) = α_i D(k,i) + α_j D(k,j) + β D(i,j) + γ |D(k,i) − D(k,j)|.

For Ward with D = 2Δ (which equals squared Euclidean distance on singletons), the coefficients are α_i = (n_i + n_k)/N, α_j = (n_j + n_k)/N, β = −n_k/N, γ = 0, with N = n_i + n_j + n_k (Wishart 1969 showed Ward fits this scheme).

**Ward1 vs. Ward2.** The update is correct only on *squared* Euclidean dissimilarities. Running it on unsquared distances (historically common) yields a different, criterion-free hierarchy. Murtagh & Legendre (2014) document the confusion; R's `hclust` now distinguishes `"ward.D"` (the old behaviour: correct only if you pass squared distances) from `"ward.D2"` (squares internally). SciPy's `ward` works on raw observations and reports heights √(2Δ).

## 3. Reducibility and monotonicity

**Reducibility (Bruynooghe 1977).** A dissimilarity update is *reducible* if

  D(i, j) ≤ min(D(i, k), D(j, k))  ⇒  D(i∪j, k) ≥ min(D(i, k), D(j, k)).

**Lemma.** Ward's update is reducible.

*Proof.* Let m = min(D(k,i), D(k,j)) ≥ D(i,j). Then

  N·D(k, i∪j) = (n_i + n_k)D(k,i) + (n_j + n_k)D(k,j) − n_k D(i,j) ≥ (n_i + n_k)m + (n_j + n_k)m − n_k m = N·m. ∎

*Level 3 instance:* D(D,E) = 1 ≤ min(D(C,D), D(C,E)) = min(5, 4) = 4, and D(C, DE) = 17/3 ≈ 5.67 ≥ 4.

**Corollary (monotone heights, no inversions).** If (i, j) is the global-minimum pair with height h = D(i, j), every other D(·,·) ≥ h. After the merge, new entries satisfy D(i∪j, k) ≥ min(D(i,k), D(j,k)) ≥ h, and old entries are unchanged. So the next minimum is ≥ h, by induction h₁ ≤ … ≤ h_{n−1}, and the dendrogram is a valid ultrametric. Centroid and median linkage are not reducible and do produce inversions. Milligan (1979) gives sufficient conditions for monotonicity in Lance–Williams terms (roughly: α_i, α_j ≥ 0, α_i + α_j + β ≥ 1, and γ not too negative). For Ward, α_i + α_j + β = 1 and γ = 0.

## 4. The nearest-neighbour chain algorithm

**Algorithm.** Grow a chain a₁ → a₂ → … where a_{t+1} = NN(a_t) among active clusters, until the top two elements are **reciprocal nearest neighbours** (RNN); merge them and continue from the remaining chain.

**Correctness sketch.** (i) Distances strictly decrease along the chain (ties broken consistently), so it cannot cycle and must end in an RNN pair. (ii) Reducibility implies merging an RNN pair (i, j) never makes i ∪ j closer to any k than min(D(i,k), D(j,k)). So the remaining chain stays a valid NN chain, and any other RNN pair remains an RNN pair. (iii) Every RNN pair is merged by the global-minimum algorithm at the same height, because nothing can come between them. Hence the set of merges, with their heights, is the same; sorting by height gives the identical dendrogram (up to ties). (Benzécri 1982; Murtagh 1983; Müllner 2011 for a careful modern proof covering ties.)

**Cost.** Each NN query costs O(n) dissimilarity evaluations, and each of the 2n − 1 clusters is pushed onto the chain at most once (it leaves only by being merged), so there are O(n) queries in total: **O(n²)** time with a stored matrix. With the stored-data approach (keep μ and n_C, evaluate Δ in O(d)) it is O(n²d) time and **O(nd)** memory.

## 5. Relation to k-means, Gaussian models, and hardness

- **Same objective, different search.** Each Ward level is a feasible k-means solution, so SSE_k(Ward) ≥ OPT_k. Minimizing SSE exactly is NP-hard for k = 2 in general dimension (Aloise, Deshpande, Hansen & Popat 2009; Dasgupta 2008) and for general k in the plane (Mahajan, Nimbhorkar & Varadarajan 2009). A polynomial greedy scheme cannot be exact unless P = NP; Level 3 has an explicit gap (16.0 vs 13.0 at k = 2).
- **Hierarchical k-means and the price of hierarchy.** A *single* nested hierarchy cannot, in general, be optimal at every k simultaneously; the question is how close it can get uniformly over k. Worst-case approximation analyses of Ward itself are recent (Level 6).
- **Model-based view.** Under the model "each cluster is N(μ_C, σ²I) with a common σ²", the classification log-likelihood is −SSE/(2σ²) + const, so the Ward merge is the greedy maximizer of the classification likelihood. Fraley (1998) generalizes this to other covariance families (model-based hierarchical agglomeration, used to initialize EM in `mclust`).
- **Space-dilating behaviour.** Ward's heights grow with cluster size, so it favours balanced, spherical clusters and resists chaining (unlike single linkage, which is space-contracting and equals the minimum-spanning-tree hierarchy).

## 6. Edge cases

- **Ties.** Equal minimum costs make the hierarchy order-dependent. Different packages, or permuted inputs, can return different trees. *Multidendrograms* (Fernández & Gómez 2008) merge all tied pairs simultaneously to restore uniqueness.
- **Duplicate points** merge at height 0. That is harmless, but it inflates n for the O(n²) cost; deduplicate with weights (Ward only needs sizes and centroids).
- **Non-Euclidean dissimilarities.** The Lance–Williams recurrence will still run, but the result optimizes nothing. Useful exception: for profiles centred and scaled to unit norm, ‖a − b‖² = 2(1 − r), so Ward on row-standardized gene-expression profiles is exactly Ward under correlation dissimilarity.
- **Scaling and dimensionality.** Ward inherits Euclidean geometry's sensitivity to feature scales and to distance concentration in high d. Standardize, and usually reduce with PCA first.
- **Outliers** form singleton branches that merge last at large heights. They inflate the top of the tree and can mislead gap-based cutting.
- **Connectivity constraints** (merging only graph neighbours, e.g. adjacent pixels or voxels) change the search space: the result is a structured hierarchy, not the unconstrained Ward tree.

## 7. Practical optimizations

- **Use the NN-chain**: SciPy and `fastcluster` (Müllner 2013) both implement it for Ward.
- **Two-stage Ward.** Pre-cluster with k-means into m ≫ k micro-clusters, then run exact Ward on the m weighted centroids. Because Δ depends only on (n_C, μ_C), this is exact Ward *given* the micro-clusters, at O(m²) cost instead of O(n²).
- **Sparse connectivity.** Restricting merges to a k-NN or grid graph reduces candidate pairs to O(n), which makes very large image or voxel problems feasible.
- **Float precision.** Accumulate centroids in float64; Δ involves differences of close quantities late in the tree.

## 8. Complexity derivation

| Component | Cost |
|---|---|
| Initial pairwise dissimilarities | n(n−1)/2 · O(d) = O(n²d) |
| Naive: n − 1 rounds × O(n²) minimum scan | O(n³) |
| Generic with per-row priority queues | O(n² log n) |
| NN-chain: O(n) NN queries × O(n) each | O(n²) (stored matrix) or O(n²d) (stored data) |
| Memory | n(n−1)/2 floats (stored matrix) or O(nd) (stored data) |
| Cutting at k / threshold; cophenetic matrix | O(n) / O(n²) |

## 9. NN-chain as a state machine

```mermaid
stateDiagram-v2
    [*] --> Empty: all clusters active
    Empty --> Grow: push any active cluster
    Grow --> Grow: b = NN(top) is not the element below top → push b
    Grow --> Merge: b is the element below top (reciprocal NN)
    Merge --> Empty: pop both, merge, record height, update - chain now empty
    Merge --> Grow: pop both, merge, record height, update - chain non-empty
    Empty --> [*]: one cluster left → sort merges by height
```

## 10. Annotated pseudocode: stored-data NN-chain Ward

```
WARD-NNCHAIN(x₁..xₙ ∈ ℝᵈ):
    for i in 1..n: size[i] ← 1; μ[i] ← xᵢ; active[i] ← true      # O(nd) memory: no n×n matrix
    Δ(a, b) := size[a]·size[b] / (size[a]+size[b]) · ‖μ[a] − μ[b]‖²   # O(d) per call
    chain ← [];  merges ← []
    while (#active) > 1:
        if chain is empty: push any active cluster
        a ← chain[−1]
        prev ← chain[−2] if |chain| ≥ 2 else none
        # nearest active neighbour of a; prefer prev on ties so the chain must terminate
        b ← argmin_{c active, c ≠ a} Δ(a, c), ties → prev
        if b = prev:                                   # reciprocal nearest neighbours
            pop a, pop b
            new ← fresh id
            size[new] ← size[a] + size[b]
            μ[new] ← (size[a]·μ[a] + size[b]·μ[b]) / size[new]     # exact Ward needs only this
            active[a], active[b] ← false;  active[new] ← true
            merges.append((a, b, Δ(a,b) evaluated before the update))
            # the rest of the chain is still a valid NN chain (reducibility)
        else:
            push b
    sort merges by height (stable); relabel into SciPy-style (n−1)×4 linkage
    return merges
```

Total: O(n) nearest-neighbour queries × O(n) candidates × O(d) = O(n²d) time, O(nd) memory.

## 11. Synthesis

Ward's method is greedy agglomeration on the k-means objective. The identity Δ = (n_Pn_Q/(n_P + n_Q))‖μ_P − μ_Q‖² makes it a centroid-and-size computation; its Lance–Williams coefficients make it reducible, which simultaneously guarantees a monotone, ultrametric dendrogram and licenses the O(n²) nearest-neighbour chain. What it cannot give is global optimality at any fixed k: exact SSE minimization is NP-hard, a single hierarchy cannot be optimal at every level, and the input must be (or be made) Euclidean for the criterion to mean anything.

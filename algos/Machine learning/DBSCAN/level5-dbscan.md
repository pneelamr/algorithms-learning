# DBSCAN — Level 5: Graduate

> **Example problems:** Geospatial hotspot clustering (GPS points), Outlier / noise detection, Image segmentation  ·  **Type:** Unsupervised — density-based clustering  ·  **Guarantee:** No objective optimized; core-point clusters are deterministic, border points depend on visit order; O(n log n) typical with a spatial index, O(n²) worst case
> **Used for:** Finding arbitrarily shaped clusters and labeling sparse points as noise, without choosing the number of clusters
> **Level 5 of 6** — graduate: the formal cluster definition and its graph characterization, the level-set view, the HDBSCAN/single-linkage connection, complexity lower bounds, edge cases, grid + union-find implementation. See sibling files for other levels.

---

## 1. Setup and notation

D = {x₁, …, xₙ} lies in a space with a symmetric dissimilarity dist (usually a metric). Fix ε > 0 and m = minPts ≥ 1. Write N_ε(p) = {q ∈ D : dist(p, q) ≤ ε} (so p ∈ N_ε(p)), K = {p : |N_ε(p)| ≥ m} for the **core set**, and r_k(p) for the distance from p to its k-th nearest *other* point. Then

**p ∈ K ⇔ r_{m−1}(p) ≤ ε**,

which is why the k-distance plot (k = m − 1) is the natural tool for choosing ε.

**Reachability.** q is *density-reachable* from p if there is a chain p = p₁, …, p_ℓ = q with p_{i+1} ∈ N_ε(p_i) and p₁, …, p_{ℓ−1} ∈ K. For ℓ = 1, require p ∈ K. p and q are *density-connected* if both are density-reachable from some o; o is then necessarily core.

**Cluster** (Ester et al. 1996). A non-empty C ⊆ D that is *maximal* (p ∈ C and q reachable from p ⇒ q ∈ C) and *connected* (all pairs in C are density-connected).

## 2. Structure theorem: clusters = core components + attached borders

Let G_K be the **core graph** on K, with an edge pq whenever dist(p, q) ≤ ε, and let K₁, …, K_C be its connected components.

**Theorem.** The clusters are exactly the sets
C_j = K_j ∪ B_j, where B_j = {b ∉ K : N_ε(b) ∩ K_j ≠ ∅}, for j = 1, …, C.
Noise is D \ ∪_j C_j = {p ∉ K : N_ε(p) ∩ K = ∅}.

*Proof sketch.*

- (⊇) Fix a core p ∈ K_j. The points reachable from p are found by walking core-to-core edges, which stays inside K_j and reaches all of it, then taking one final step out to a non-core neighbour. That set is exactly C_j. It is maximal because reachability is transitive, and connected because every member is reachable from o = p. This is Ester et al.'s Lemma 1.
- (⊆) Any cluster C contains some q, and q is density-connected to itself through some o, which must be core. Maximality then forces C to contain everything reachable from o, and connectivity forbids anything else (Ester et al.'s Lemma 2). So C = C_j for o's component j. ∎

**Corollaries.**

1. The core parts K_j are **unique**: they're connected components, so no order or tie-breaking enters.
2. The definition allows clusters to **overlap**: a non-core b with core neighbours in two components lies in both B_j and B_{j'}. The usual algorithm outputs a *partition*, so it must put b in one of them, and which one depends on the visit order. That is the only source of non-determinism.
3. **DBSCAN\*** (Campello, Moulavi & Sander 2013) drops border points entirely, treating them as noise. It returns just the K_j and is fully order-independent.
4. Each cluster has at least m points: its core point's neighbourhood already has m members, and all of them belong to the cluster.

## 3. Design paradigm: plug-in level-set estimation

Take k = m − 1 and the k-NN density estimate f̂_k(p) = k / (n · V_d · r_k(p)^d), where V_d is the volume of the unit ball in ℝᵈ. Then

**p ∈ K ⇔ f̂_k(p) ≥ λ, where λ := (m − 1) / (n V_d εᵈ).**

So the core set is the sample's estimate of the **upper level set** L(λ) = {x : f(x) ≥ λ}. The core graph's components estimate the connected components of L(λ), which are Hartigan's (1975) "high-density clusters". DBSCAN is therefore a non-parametric plug-in estimator for one horizontal slice of the **cluster tree** (the hierarchy of level-set components over all λ). Points outside the level set are noise by construction.

Consequences:

- **Consistency.** With ε → 0 and m chosen so the density estimate concentrates, DBSCAN-type procedures consistently recover the components of L(λ), under separation and regularity conditions on f. See Sriperumbudur & Steinwart (2012), and Jiang (2017) for rates, including data on manifolds. *(The conditions differ across papers.)*
- **Why a single ε fails for mixed densities.** One (ε, m) fixes **one** λ. Clusters whose peak density is below λ disappear into noise, and clusters that are separated only at levels above λ merge. No single slice of the cluster tree may show all the clusters, which motivates hierarchical methods (§4).
- **The role of minPts.** Larger m smooths the density estimate (lower variance, more bias) and makes the level set more robust to a few stray points. It is a smoothing parameter, not a cluster count.

## 4. Single linkage, OPTICS and HDBSCAN

Define the **core distance** c(p) = r_{m−1}(p) and the **mutual reachability distance**

d_mr(p, q) = max{c(p), c(q), dist(p, q)}.

**Proposition.** For any ε, the DBSCAN\* clusters are the connected components, ignoring singletons with c(p) > ε, of the graph on D with edges {pq : d_mr(p, q) ≤ ε}. Equivalently: build the **minimum spanning tree** of the complete graph weighted by d_mr, delete edges heavier than ε, and declare points with c(p) > ε noise.

*Why.* d_mr(p, q) ≤ ε ⇔ both p and q are core (c ≤ ε) and dist(p, q) ≤ ε, which is exactly an edge of G_K. Components of a threshold graph equal the components of its MST with heavy edges removed, which is the single-linkage cut property.

Consequences:

- **m ≤ 2:** every point with any neighbour is core, and DBSCAN is single-linkage clustering cut at height ε (Level 4).
- **HDBSCAN** (Campello, Moulavi & Sander 2013; Campello, Moulavi, Zimek & Sander 2015) computes the whole d_mr-MST once, which gives DBSCAN\* for **every** ε simultaneously. It then condenses the hierarchy by a minimum cluster size and selects clusters that maximize a stability ("excess of mass") criterion. It also gives an outlier score, GLOSH.
- **OPTICS** (Ankerst, Breunig, Kriegel & Sander 1999) produces an ordering and reachability plot from which DBSCAN clusterings for every ε' ≤ ε can be read off. Valleys in the plot correspond to clusters.

## 5. Complexity: the classical claim and its limits

**Generic bound.** n range queries. Without an index that's Θ(n²) distance evaluations. With an index each query costs Q(n) + |N_ε(p)|, so the total is n·Q(n) + Σ_p |N_ε(p)|. The second term is Θ(n²) whenever ε is large enough that neighbourhoods have linear size.

**The "O(n log n)" claim.** The 1996 paper's O(n log n) assumes Q(n) = O(log n) for R*-tree range queries, which is not a worst-case guarantee. Gan & Tao (2015) prove that **for d ≥ 3, exact DBSCAN is at least as hard as unit-spherical emptiness checking**, a problem for which no algorithm much faster than n^{4/3} is known (it is "Hopcroft-hard"). So a general o(n^{4/3}) algorithm would be a breakthrough. *(Flag: the lower bound is conditional or model-specific, not unconditional.)*

**Positive results.**

- In **d = 2**, exact DBSCAN runs in O(n log n) worst case using a grid plus a Delaunay/Voronoi-based merge (Gunawan 2013; de Berg, Gunawan & Roeloffzen 2017).
- **ρ-approximate DBSCAN** (Gan & Tao 2015) runs in O(n) expected time for fixed d and ρ. Its output is "sandwiched": every cluster of exact DBSCAN at ε is contained in some approximate cluster, and every approximate cluster is contained in some exact cluster at (1 + ρ)ε.
- Schubert et al. (2017) reply that with sensible parameters (small neighbourhoods, low intrinsic dimension), index-based DBSCAN is fast in practice and rarely the bottleneck.

**Memory.** The original algorithm needs O(n) beyond the index: labels plus a seed queue. Implementations that materialize all neighbourhoods, scikit-learn among them, need Θ(Σ|N_ε(p)|).

## 6. Edge cases

- **Ties at distance exactly ε.** N_ε uses ≤, so whether a pair counts can depend on floating-point rounding. Level 3's ε = 2.5 run is decided by points at exactly 2.50.
- **Duplicates.** Each copy counts toward |N_ε|, so a point repeated m times is core on its own. Weighted variants (scikit-learn's `sample_weight`) generalize the count to a weight sum.
- **m = 1.** Every point is core, nothing is noise, and clusters are the components of the ε-graph. Singletons become their own clusters.
- **ε below the minimum spacing.** With m ≥ 2, everything is noise. With ε ≥ the diameter of D, everything is one cluster as soon as |D| ≥ m.
- **Border points between clusters.** Make the result deterministic by assigning each border point to the cluster of its **nearest** core point, or drop borders (DBSCAN\*).
- **Non-metric dissimilarities.** The definitions only use the thresholded graph, so correctness needs only symmetry. Index pruning (k-d trees, ball trees, cover trees) needs the triangle inequality.
- **Scaling and units.** The density depends on the metric, so standardize mixed-unit features. For GPS use great-circle (haversine) distance, or project to a local metric coordinate system.
- **High dimension.** Distances concentrate, so r_k(p)/r_1(p) → 1 and the k-distance plot loses its knee. Range queries also degrade toward linear scans. Reduce dimension first (PCA, UMAP) or use a task-specific metric.
- **Varying density.** This is the level-set limitation from §3. Use OPTICS or HDBSCAN, or local scaling of ε.

## 7. Practical optimizations

- **Spatial indexes.** k-d trees and ball trees in low d, R*-trees for disk-resident or geospatial data, cover trees for general metrics.
- **Grid cells of side ε/√d.** Any two points in the same cell are within ε, so a cell holding ≥ m points makes **all** its points core without any distance computation. Neighbour searches only look at the O(1) cells within ⌈√d⌉ cells in each direction. This is the backbone of the exact 2-D and the approximate algorithms.
- **Union–find instead of BFS.** Union every core pair (p, q) with dist ≤ ε, then attach borders. This is order-independent for cores, parallelizes naturally, and gives the same K_j (Patwary et al. 2012; Wang, Gu & Shun 2020 give work-efficient parallel versions).
- **Avoid redundant queries.** Once a cell or neighbourhood is known to be all core, skip queries inside it. Merge two core cells as soon as one cross pair is within ε.
- **Precomputed sparse graphs.** Compute an ε-radius neighbour graph once and reuse it for several values of m, or for every ε' ≤ ε (as OPTICS does).

## 8. Point-label state machine

```mermaid
stateDiagram-v2
    [*] --> Unvisited
    Unvisited --> Noise: queried, fewer than m neighbours
    Unvisited --> Core: queried, at least m neighbours
    Unvisited --> Border: reached from a core point, then queried and found non-core
    Noise --> Border: later reached from a core point
    Core --> Core: expands, enqueueing its neighbours
    Border --> [*]
    Core --> [*]
    Noise --> [*]
```

## 9. Annotated pseudocode: grid + union–find (order-independent cores)

```
GridDBSCAN(D ⊂ ℝᵈ, ε, m):
    s ← ε / √d                                   # cell diagonal = ε
    cells ← hash map: cell index ⌊x/s⌋ → points  # O(n) expected
    NbrCells(c) ← cells within ⌈√d⌉ steps of c in each axis   # O(1) for fixed d

    # 1. Core detection
    for each cell c:
        if |cells[c]| ≥ m: mark all points in c core            # same-cell pairs are within ε
        else: for each p in c:
                  count |N_ε(p)| by scanning NbrCells(c); mark core if ≥ m

    # 2. Connect cores: one union per core cell, then per adjacent core-cell pair
    UF ← union-find over non-empty cells that contain a core point
    for each core cell c, each core cell c' in NbrCells(c):
        if some core p ∈ c and core q ∈ c' have dist(p,q) ≤ ε:   # bichromatic closest-pair test
            UF.union(c, c')                       # cores in one cell are already mutually within ε

    # 3. Borders: deterministic tie-break
    for each non-core p:
        q* ← nearest core point within ε (scan NbrCells)
        label[p] ← q* exists ? UF.find(cell(q*)) : NOISE
    return label
```

*Cost.* With n points and fixed d, steps 1 and 3 do work proportional to the points in neighbouring cells. Step 2's closest-pair tests dominate in the worst case: in 2D they can be done in O(n log n) total, while in d ≥ 3 they run into the lower bound of §5. The ρ-approximate algorithm replaces exact closest-pair tests with approximate range counting, which gives O(n) expected time.

## 10. Synthesis

DBSCAN's declarative definition reduces to a clean combinatorial object: connected components of the ε-graph on points whose k-NN density estimate exceeds a threshold, plus attached borders. That makes it a plug-in estimator of one level of Hartigan's cluster tree, and it explains its strengths (any shape, noise, no k) and its weaknesses (one density level, sensitivity to ε, high-dimensional decay). Computationally, it is easy in low dimensions, provably subquadratic only with geometry-specific tricks, and conditionally hard beyond 2D. HDBSCAN generalizes it by computing every ε at once through the mutual-reachability MST.

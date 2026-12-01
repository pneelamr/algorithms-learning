# DBSCAN — Level 4: Undergraduate CS

> **Example problems:** Geospatial hotspot clustering (GPS points), Outlier / noise detection, Image segmentation  ·  **Type:** Unsupervised — density-based clustering  ·  **Guarantee:** No objective optimized; core-point clusters are deterministic, border points depend on visit order; O(n log n) typical with a spatial index, O(n²) worst case
> **Used for:** Finding arbitrarily shaped clusters and labeling sparse points as noise, without choosing the number of clusters
> **Level 4 of 6** — undergrad: precise definitions, the graph view, pseudocode, Big-O with and without an index, choosing eps and minPts, Python, mermaid. See sibling files for other levels.

---

## Problem statement

Input: a set D = {x₁, …, xₙ} of points with a distance function dist (Euclidean, great-circle, …), a radius **ε > 0**, and a density threshold **minPts ≥ 1**.

Output: a label for every point, either a cluster id in {1, …, C} or **noise**. C is not an input; it falls out of the data.

Definitions (Ester, Kriegel, Sander & Xu 1996):

- **ε-neighbourhood:** N_ε(p) = {q ∈ D : dist(p, q) ≤ ε}. It contains p itself.
- **Core point:** |N_ε(p)| ≥ minPts.
- **Directly density-reachable:** q is directly reachable from p if p is core and q ∈ N_ε(p). This is not symmetric: a border point is reachable from a core point, but not vice versa.
- **Density-reachable:** there is a chain p = p₁, p₂, …, p_m = q where each p_{i+1} is directly reachable from p_i. Every link except possibly the last starts at a core point.
- **Density-connected:** p and q are both density-reachable from some point o. This relation is symmetric.
- **Cluster:** a non-empty set that is *maximal* (if p is in it and q is density-reachable from p, then q is in it too) and *connected* (any two members are density-connected).
- **Noise:** points that belong to no cluster.
- **Border point:** a non-core point that belongs to a cluster, i.e. lies within ε of some core point.

## The graph view (easiest way to reason about it)

Build the **core graph**: vertices are the core points, with an edge between two cores whenever dist ≤ ε.

- The **clusters' core points** are exactly the **connected components** of the core graph.
- Each **border point** is attached to the component of some core point within ε of it.
- **Noise** points are those with no core point within ε.

So DBSCAN is connected components on a thresholded neighbour graph, with low-density points peeled off first. Level 3's map has two components: {A, B, C, D} and {G, H, I, J, K}. Borders E, F and L attach to them, and M and N are noise.

## Pseudocode

```
DBSCAN(D, ε, minPts):
    for each p in D: label[p] ← UNDEFINED
    C ← 0
    for each p in D:
        if label[p] ≠ UNDEFINED: continue
        N ← RangeQuery(D, p, ε)                 # includes p
        if |N| < minPts:
            label[p] ← NOISE                    # may be upgraded to border later
            continue
        C ← C + 1
        label[p] ← C
        S ← N \ {p}                              # seed set (a queue)
        for each q in S:                         # S grows while we iterate
            if label[q] = NOISE: label[q] ← C    # former noise becomes a border point
            if label[q] ≠ UNDEFINED: continue
            label[q] ← C
            Nq ← RangeQuery(D, q, ε)
            if |Nq| ≥ minPts:                    # q is core: keep expanding
                S ← S ∪ Nq
    return label
```

Each point is range-queried exactly once: a point is queried only while it is UNDEFINED, and it is labelled immediately after. Points first marked NOISE are never queried again, which is fine because the first query already showed they are not core.

## Complexity

The work is n range queries plus bookkeeping.

| Setting | Time | Extra space |
|---|---|---|
| No index (linear scan per query) | O(n²) distance computations | O(n) labels + queue |
| Low-dimensional data, tree index (k-d tree, R*-tree, ball tree), "reasonable" ε | ≈ O(n log n) plus output size Σ\|N_ε\| | O(n) |
| ε so large that every N_ε is Θ(n) | Θ(n²) even with an index | O(n), or O(n²) if neighbourhoods are stored |
| Precomputed neighbour lists (scikit-learn's approach) | as above | O(Σ\|N_ε(p)\|) = O(n · average neighbourhood size) |

The often-quoted **O(n log n)** assumes each range query costs O(log n), which holds for low-dimensional data with small neighbourhoods but is **not a worst-case bound**. Level 5 covers the proven lower bounds.

## Correctness and termination intuition

- **Termination.** Labels only move UNDEFINED → cluster id or UNDEFINED → NOISE → cluster id, so each point changes label at most twice. Each point is queried at most once, and S only receives points from those queries.
- **Clusters are found completely.** When expansion starts at a core point, the loop adds everything directly reachable from every core point it meets. That's a breadth-first search over the core graph, so it reaches the entire component.
- **Core labels don't depend on order.** Whatever order you visit points in, the same core points end up together: connected components are unique. Only a border point within ε of cores from *two different* components can be labelled differently; it goes to whichever cluster expands first.
- **Noise is exactly the low-density, unreachable points.** A point stays NOISE only if no core point ever had it in its neighbourhood.

## Choosing minPts and ε

- **minPts.** Use minPts ≥ d + 1 for d-dimensional data. With minPts ≤ 2 every point that has a neighbour is core, and DBSCAN reduces to single-linkage clustering cut at height ε. A common default is **minPts = 2·d** (Sander, Ester, Kriegel & Xu 1998), raised for large or noisy data.
- **ε via the k-distance plot.** Set k = minPts − 1. For every point compute the distance to its k-th nearest *other* point, sort these values, and plot them. Choose ε at the knee, where the curve turns sharply upward. Points left of the knee become core. In Level 3 (k = 3) the sorted values are 1.00, 1.41 (×8), 1.80, 2.00, 2.24, 2.50, 5.32, and the knee is after 1.41, so ε = 1.5.
- **Sanity checks** (Schubert, Sander, Ester, Kriegel & Xu 2017): if almost everything is noise, ε is too small; if one cluster swallows most of the data, ε is too large.

## In Python

```python
from sklearn.cluster import DBSCAN

# Level 3's map (units of 100 m)
pts = [(1,1),(2,1),(1,2),(2,2),(3,2),(6,5),(7,5),(7,6),(8,6),(8,7),(9,7),(9,8),(5,3.5),(1,7)]
db = DBSCAN(eps=1.5, min_samples=4).fit(pts)
print(db.labels_)               # [ 0  0  0  0  0  1  1  1  1  1  1  1 -1 -1]   (-1 = noise)
print(db.core_sample_indices_)  # [ 0  1  2  3  6  7  8  9 10]  -> A B C D G H I J K
```

For **real GPS data**, use great-circle distance. scikit-learn's `haversine` metric expects **(latitude, longitude) in radians** and returns distances on the unit sphere, so divide a radius in km by Earth's radius:

```python
import numpy as np
from sklearn.cluster import DBSCAN

latlon_deg = np.array(pickups)            # n × 2: (lat, lon) in degrees
X = np.radians(latlon_deg)
EARTH_KM = 6371.0
db = DBSCAN(eps=0.15 / EARTH_KM,           # 150 m
            min_samples=4, metric="haversine", algorithm="ball_tree").fit(X)
```

Notes on scikit-learn's `DBSCAN`:

- Defaults are `eps=0.5` and `min_samples=5`, and `min_samples` counts the point itself (the same convention as minPts here).
- It precomputes all neighbourhoods, which costs memory proportional to the total neighbourhood size. For huge data, pass a sparse precomputed radius-neighbours graph (`metric="precomputed"`) or use a smaller ε.
- Its relatives `OPTICS` (added in 0.21, May 2019) and `HDBSCAN` (added in 1.3, June 2023) remove the need for a single global ε.

## Control flow

```mermaid
flowchart TD
    A["Points D, radius ε, minPts"] --> B["Next unlabelled point p"]
    B --> C["N = all points within ε of p"]
    C --> D{"size of N ≥ minPts?"}
    D -- no --> E["Label p NOISE (may become border later)"]
    E --> B
    D -- yes --> F["Start new cluster C; seed queue = N"]
    F --> G{"Queue empty?"}
    G -- no --> H["Pop q; if NOISE or unlabelled, label q with C"]
    H --> I{"q newly labelled and core?"}
    I -- yes --> J["Add q's neighbours to the queue"]
    J --> G
    I -- no --> G
    G -- yes --> K{"Unlabelled points left?"}
    K -- yes --> B
    K -- no --> L["Output: cluster ids, NOISE = -1"]
```

## Guarantees

- **Deterministic up to border points.** The partition of core points is unique for given ε and minPts. Border assignment depends on visit order. Points that are always noise are also unique.
- **No objective function.** DBSCAN doesn't minimize anything, so there's no "local optimum" issue as in k-means. The price is that there's no score that says one (ε, minPts) is better than another.
- **Shape-agnostic.** Clusters can be any shape that's density-connected, including non-convex shapes and shapes wrapped around other clusters.
- **Invariances.** Only distances matter, so DBSCAN is unaffected by rotating or translating the data. Rescaling one feature changes the distances and therefore the answer: standardize features first if their units differ.

## Where it sits

- **k-means** and **EM for Gaussian mixtures** need the number of clusters, assume roughly convex or elliptical shapes, and assign every point, outliers included. DBSCAN needs none of that, but it needs a density scale ε instead.
- **Hierarchical agglomerative clustering**: DBSCAN with minPts ≤ 2 *is* single linkage cut at ε. HDBSCAN builds the whole hierarchy over ε and picks the most stable clusters.
- **Isolation Forest** (later in this list) is a dedicated anomaly detector. DBSCAN's noise label is a by-product of clustering, and it flags points in low-density regions as defined by ε.
- **t-SNE** and UMAP plots are often clustered with DBSCAN or HDBSCAN. Distances in t-SNE plots are distorted, so treat such clusters with care.

## One-line summary

DBSCAN marks points with at least minPts neighbours within ε as core, forms clusters as the connected components of the core-point ε-graph, attaches nearby non-core points as borders and calls the rest noise. It does this with n range queries: near O(n log n) with an index in low dimensions, O(n²) worst case.
